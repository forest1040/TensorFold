//! The GPU target: draft/iface.zig's `Target` over forward.zig, so the lanes backend drives the real model.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const iface = @import("draft/iface.zig");
const lanes = @import("lanes");
const fwd = @import("forward.zig");
const sg = @import("sessions_gpu.zig");
const batch = @import("batch.zig");
const samp = @import("sampling_gpu.zig");
const branches = @import("draft/branches.zig");
const pk = @import("serve_knobs.zig");
const ced = @import("ced.zig");
const pf = @import("forward_prefill.zig");
const gg = @import("grammar_gpu.zig");
const lp = @import("logprob_gpu.zig");
const LogRow = lanes.logprob.Row;

pub const Error = error{ TreeWindow, Sampling, Slots, NotAChain, WindowRows };

pub const GpuTarget = struct {
    f: *fwd.Forward,
    prompt_row: ?*LogRow = null,
    prompt_k: u8 = 0,
    /// rows a prefill window takes (the decode path's buckets; the forward plans buffers for them)
    prefill_rows: u32 = 16,
    /// a slot that already holds the prompt: prefill returns this choice without running the prompt again
    resume_first: ?u32 = null,
    /// the most rows a window may take: the forward's buffers are planned for its buckets (run.zig has no bounds)
    max_rows: u32 = 16,
    /// the prompt through the forward's own prefill (2,048-row segments) instead of `prefill_rows`-row decode windows
    own_prefill: bool = false,
    /// with `own_prefill`: where the prompt's last token runs (`.verify`: first decode window; `.prefill`: last row)
    prompt_tail: pk.PromptTail = .prefill,
    /// the session store over the paged pool (null: every prompt from an empty slot, nothing kept)
    sessions: ?*sg.Sessions = null,
    /// several live slots (TF_DSV41_SLOTS > 1): windows in row mode over every slot, the prompt on the activated slot
    rows: ?*batch.Batch = null,
    /// the keyed sampler (model.zig makes it on every rank): sampled choices; null refuses them (error.Sampling)
    sampler: ?*samp.GpuSampler = null,
    /// structured output (grammar_gpu.zig, every rank): masked rows staged before their picks; null refuses them
    grammar: ?*gg.Masks = null,
    /// each slot's next first token's bits (`first_mask`, taken by its prefill / finish / tail); empty: none
    first_bits: [iface.max_slots][]const u32 = @splat(&.{}),
    /// a tree window's masks (its rows') while the resolver runs its chains
    tree_masks: []const u32 = &.{},
    tree_rows: usize = 0,
    masked_trees: u64 = 0, // tree windows with a row the grammar narrows (the tree log line)
    /// draft trees (`parents`): resolved as chain windows on the slot (draft/branches.zig), the last one kept by path
    tree: branches.Resolver = .{},
    /// the DSpark pass the lanes drive: with `.verify`, the prefilled tail's taps go to it before the first window
    pass: ?iface.Pass = null,
    ingest_window: u32 = 0,
    /// each slot's next request's reply budget (`admit`, before its prefill): its pool admission's price
    max_new: [iface.max_slots]?u64 = @splat(null),
    /// the next `begin`'s admission as the round planner decided it (kv/sched.zig); null: priced at `begin`
    admission: ?Planned = null,
    /// each slot's last `prefill`'s resume point and miss account (`resumed` / `missed`, for the reply's cache stats)
    last_resumed: [iface.max_slots]u64 = @splat(0),
    last_miss: [iface.max_slots]?@import("kv").sessions.store.Miss = @splat(null),
    /// releases wait for `settleReleases` (the rounds: after the next round's admissions are decided)
    defer_release: bool = false,
    /// TF_DSV41_ENGRAM_WARM=1 (`warm`): commit and draft-end Engram warms (every rank alike)
    engram_warm: bool = false,
    releasing: [iface.max_slots]bool = @splat(false),
    abandoning: [iface.max_slots]bool = @splat(false),
    /// TF_DSV41_PIECE_RUNS: rounds whose pieces ran as one multi-segment run
    piece_runs: u64 = 0,
    /// TF_DSV41_REPLAY_RUNS: slots whose decoder replay a batched run did (`finish` / `tail` skip it), and the runs
    replayed: [iface.max_slots]bool = @splat(false),
    replay_runs: u64 = 0,
    /// Per-slot images staged by `setImages` for the next prompt (borrowed until prefill finishes; 0074).
    slot_images: [iface.max_slots][]const lanes.stream.Image = @splat(&.{}),
    /// Per-slot active vision buffers across `begin`/`piece`/`finish` (TF_DSV41_PREFILL_PIECES=1; 0077).
    slot_vision: [iface.max_slots]?SlotVision = @splat(null),
    /// Per-slot runtime PEFT LoRA activation (Phase C; true when slot runs LoRA alias or global LoRA).
    slot_lora: [iface.max_slots]bool = @splat(false),

    const SlotVision = struct {
        vid_ids: []u32,
        vrows: @import("vision_cuda.zig").Rows,
        text_end: usize,
    };

    /// A request's admission (kv/sched.zig Admission + the round's spills, with its first admission).
    pub const Planned = struct { need: u32, hit: ?@import("kv").sessions.store.Hit, spills: []const u32 = &.{}, miss: @import("kv").sessions.store.Miss = .{} };

    pub fn target(t: *GpuTarget) iface.Target {
        return .{ .ptr = t, .vtable = &vtable };
    }

    const vtable: iface.Target.VTable = .{ .prefill = prefill, .window = window, .keep = keep, .taps = taps, .release = release, .release_checked = releaseChecked, .available = available, .admit = admit, .begin = begin, .piece = piece, .finish = finish, .tail = tail, .pieces = pieces, .replays = replays, .warm = warm, .first_mask = firstMask, .resumed = resumed, .missed = missed, .scored_prompt = scoredPrompt, .prompt_rows = promptRows, .images = setImages, .lora = setLora };

    pub fn loraActiveForRequest(t: *const GpuTarget, requested: bool) bool {
        const la = t.f.lora orelse return false;
        return if (la.alias != null) requested else true;
    }

    fn setLora(p: *anyopaque, slot: u32, active: bool) void {
        const t = self_(p);
        if (slot >= t.slot_lora.len) return;
        t.slot_lora[slot] = t.loraActiveForRequest(active);
    }

    fn slotLoraActive(t: *const GpuTarget, slot: u32) bool {
        if (t.f.lora == null or slot >= t.slot_lora.len) return false;
        return t.slot_lora[slot];
    }

    fn setImages(p: *anyopaque, slot: u32, images: []const lanes.stream.Image) anyerror!void {
        const t = self_(p);
        if (slot >= t.slot_images.len) return error.Slots;
        t.slot_images[slot] = images;
    }

    fn takeImages(t: *GpuTarget, slot: u32) []const lanes.stream.Image {
        if (slot >= t.slot_images.len) return &.{};
        defer t.slot_images[slot] = &.{};
        return t.slot_images[slot];
    }

    fn clearSlotVision(t: *GpuTarget, slot: u32) void {
        if (slot >= t.slot_vision.len) return;
        if (t.slot_vision[slot]) |*sv| {
            if (t.f.vision == @as(?*anyopaque, @ptrCast(&sv.vrows))) t.f.vision = null;
            sv.vrows.deinit();
            t.f.gpa.free(sv.vid_ids);
            t.slot_vision[slot] = null;
        }
    }

    fn buildVidIds(a: std.mem.Allocator, ids: []const u32, images: []const lanes.stream.Image) ![]u32 {
        const out = try a.dupe(u32, ids);
        errdefer a.free(out);
        const vbase = @import("image_opts.zig").VBASE;
        var row_off: u32 = 0;
        for (images) |im| {
            if (@as(u64, im.at) + im.tokens > out.len) return error.BadImageSpan;
            for (0..im.tokens) |k| out[im.at + k] = vbase + row_off + @as(u32, @intCast(k));
            row_off += im.tokens;
        }
        return out;
    }

    fn admit(p: *anyopaque, slot: u32, max_new: u64) void {
        const t = self_(p);
        if (slot < t.max_new.len) t.max_new[slot] = max_new;
    }

    fn firstMask(p: *anyopaque, slot: u32, bits: []const u32) void {
        const t = self_(p);
        if (slot < t.first_bits.len) t.first_bits[slot] = bits;
    }

    fn resumed(p: *anyopaque, slot: u32) u64 {
        const t = self_(p);
        return if (slot < t.last_resumed.len) t.last_resumed[slot] else 0;
    }

    fn missed(p: *anyopaque, slot: u32) ?@import("kv").sessions.store.Miss {
        const t = self_(p);
        return if (slot < t.last_miss.len) t.last_miss[slot] else null;
    }

    /// The slot's first token's bits, once (empty: none).
    fn takeFirst(t: *GpuTarget, slot: u32) []const u32 {
        if (slot >= t.first_bits.len) return &.{};
        defer t.first_bits[slot] = &.{};
        return t.first_bits[slot];
    }

    /// Rank 0, before a forward's picks: its masked rows; none clears what an earlier forward staged.
    fn stage(t: *GpuTarget, rows: []const gg.Row) !void {
        const g = t.grammar orelse return if (rows.len > 0) error.StructuresUnsupported else {};
        try g.stage(rows);
    }

    /// Before a prompt's pick: its last row `row` drawn among `bits` (empty: unmasked).
    fn stageLast(t: *GpuTarget, row: u32, bits: []const u32) !void {
        return t.stage(if (bits.len > 0) &.{.{ .row = row, .bits = bits }} else &.{});
    }

    fn self_(p: *anyopaque) *GpuTarget {
        return @ptrCast(@alignCast(p));
    }

    fn scoredPrompt(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64, k: u8, row: *LogRow, finish_: bool) anyerror!u32 {
        const t = self_(p);
        t.prompt_row = row;
        t.prompt_k = k;
        defer t.prompt_row = null;
        return if (finish_) finish(p, slot, ids, sampling, draw) else prefill(p, slot, ids, sampling, draw);
    }

    /// Score every prompt token after the first (ids[1..]) via decode windows from position 0 (bypassing prefix cache),
    /// then emit the first reply token (`first`: its scored row with top-`first_k`).
    fn promptRows(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64, k: u8, out: *std.ArrayList(LogRow), first: ?*LogRow, first_k: u8) anyerror!u32 {
        const t = self_(p);
        if (ids.len == 0) return error.NotAChain;
        const bits = t.takeFirst(slot);
        if (!available(p, slot)) return error.SlotUnavailable;
        const imgs = t.takeImages(slot);
        if (imgs.len > 0) return error.LogprobsUnsupported;
        if (t.rows) |b| try b.beginPrefill(slot) else if (slot != 0) return error.Slots;
        if (t.f.opts.trace) try @import("layer_hash_forward.zig").begin(t.f, slot, ids);
        _ = t.takeReplayed(slot);
        const keyed = try t.keyedOf(sampling);
        t.tree.clear();
        if (slot < t.last_resumed.len) {
            t.last_resumed[slot] = 0;
            t.last_miss[slot] = null;
        }
        const max_new: ?u64 = if (slot < t.max_new.len) t.max_new[slot] else null;
        if (slot < t.max_new.len) t.max_new[slot] = null;
        errdefer if (t.sessions != null) t.abandon(slot);
        const lora_on = t.slotLoraActive(slot);
        try t.f.setLoraMask(if (lora_on) 0xFFFFFFFFFFFFFFFF else 0);
        if (t.sessions) |ss| {
            const r = try @import("request_admission.zig").freshRequest(ss, ids, max_new orelse 0);
            if (slot < t.last_miss.len) t.last_miss[slot] = r.miss;
        }
        out.clearRetainingCapacity();
        errdefer out.clearRetainingCapacity();
        const step_cap: usize = @max(@as(usize, 1), @min(@as(usize, t.prefill_rows), @min(@as(usize, t.max_rows), @min(@as(usize, t.f.planned_rows), @as(usize, 64)))));
        var at_: usize = 0;
        var choice: u32 = 0;
        var last_n: u32 = 0;
        while (at_ < ids.len) {
            const n = @min(step_cap, ids.len - at_);
            try t.f.window(ids[at_ .. at_ + n]);
            try lp.capture(t.f, 0, n);
            for (0..n) |j| {
                const pos = at_ + j;
                if (pos + 1 < ids.len) {
                    try out.append(t.f.gpa, try t.f.logprobs.captured.row(j, ids[pos + 1], k));
                }
            }
            if (at_ + n == ids.len) {
                try t.stageLast(@intCast(n - 1), bits);
                if (keyed) |s| {
                    choice = try t.pickOne(@intCast(n - 1), s, draw);
                } else {
                    var rows: [64]u32 = undefined;
                    try t.f.greedy(rows[0..n]);
                    choice = rows[n - 1];
                }
                if (first) |r| r.* = try t.f.logprobs.captured.row(n - 1, choice, first_k);
            }
            try t.f.keep(@intCast(n - 1));
            last_n = @intCast(n);
            at_ += n;
        }
        if (last_n > 0) try t.handTapsAt(slot, ids.len - last_n, last_n, 0);
        return choice;
    }

    fn prefill(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const t = self_(p);
        const bits = t.takeFirst(slot);
        if (!available(p, slot)) return error.SlotUnavailable;
        if (t.rows) |b| try b.beginPrefill(slot) else if (slot != 0) return error.Slots;
        if (t.f.opts.trace) try @import("layer_hash_forward.zig").begin(t.f, slot, ids);
        _ = t.takeReplayed(slot);
        const keyed = try t.keyedOf(sampling);
        t.tree.clear();
        if (slot < t.last_resumed.len) {
            t.last_resumed[slot] = 0;
            t.last_miss[slot] = null;
        }
        if (t.resume_first) |first| if (t.f.slot.pos == ids.len and t.f.slot.pending == null) {
            if (t.prompt_row != null) return error.LogprobsNoHeadSnapshot;
            return first;
        };
        // the request's pool pages, then a saved entry that prefixes the prompt: the slot continues, the rest prefills
        const max_new: ?u64 = if (slot < t.max_new.len) t.max_new[slot] else null;
        if (slot < t.max_new.len) t.max_new[slot] = null;
        // a failed prompt leaves the slot empty on every rank, its pages and reservation back
        errdefer if (t.sessions != null) t.abandon(slot);
        const imgs = t.takeImages(slot);
        var vid_ids_owned: ?[]u32 = null;
        defer if (vid_ids_owned) |b| t.f.gpa.free(b);
        var vrows: ?@import("vision_cuda.zig").Rows = null;
        defer {
            if (vrows) |*vr| {
                t.f.vision = null;
                vr.deinit();
            }
        }
        const eff_ids: []const u32 = if (imgs.len > 0) blk: {
            vid_ids_owned = try buildVidIds(t.f.gpa, ids, imgs);
            vrows = try @import("vision_cuda.zig").Rows.fromImages(t.f.runner.d, t.f.runner.stream, imgs, t.f.cfg.hidden);
            t.f.vision = &vrows.?;
            break :blk vid_ids_owned.?;
        } else ids;
        const text_end: usize = if (imgs.len > 0) blk: {
            var m: usize = eff_ids.len;
            for (imgs) |im| m = @min(m, @as(usize, im.at));
            break :blk m;
        } else eff_ids.len;
        const lora_on = t.slotLoraActive(slot);
        try t.f.setLoraMask(if (lora_on) 0xFFFFFFFFFFFFFFFF else 0);
        const at: usize = if (t.sessions != null and (imgs.len == 0 or text_end >= ced.session_min)) blk: {
            const probe = eff_ids[0..text_end];
            const extra: u64 = @intCast(eff_ids.len - text_end);
            const r = try @import("request_admission.zig").resumeRequest(t.sessions.?, probe, (max_new orelse 0) + extra, lora_on);
            if (slot < t.last_miss.len) t.last_miss[slot] = r.miss;
            if (t.sessions.?.takeImportedFull() and r.at + 1 == eff_ids.len and slot < t.replayed.len) t.replayed[slot] = true;
            break :blk @intCast(@min(r.at, text_end));
        } else 0;
        if (slot < t.last_resumed.len) t.last_resumed[slot] = at;
        const rest = eff_ids[at..];
        if (t.own_prefill and t.prompt_tail == .verify) {
            // the rows before the last token prefill; the last token is the pending row of the first verify window
            const sp = pk.promptSplit(rest.len, .verify);
            pf.state(t.f).taps_rows = 0; // a one-token prompt prefills nothing: no stale taps handed over
            // sessions: the prompt's snapshot at its replay point: its rows prefilled, an entry, then the rest
            const save_at: ?u64 = if (t.sessions == null) null else if (imgs.len == 0) ced.savePoint(eff_ids.len, at) else blk: {
                const s_at = ced.savePoint(text_end + 1, at) orelse break :blk null;
                break :blk if (s_at <= at + sp.prefill) s_at else null;
            };
            if (save_at) |s_at| {
                const cut: usize = @intCast(s_at);
                try t.f.prefill(eff_ids[at..cut]);
                // full mode (and cone, whose calls end full): the piece's last rows to the drafter before the snapshot
                if (pf.state(t.f).mode != .replay) try t.handTaps(slot);
                _ = try t.sessions.?.savePrompt(lora_on);
                try t.f.prefill(eff_ids[cut .. at + sp.prefill]);
            } else try t.f.prefill(rest[0..sp.prefill]);
            // the decoder replay over the prompt's tail (full mode or P18 imported full 40-layer KV: nothing)
            if (!(sp.prefill == 0 and t.takeReplayed(slot))) try t.f.finishPrompt();
            if (vrows != null) t.f.vision = null;
            try t.handTaps(slot);
            var one: [1]u32 = undefined;
            var out = [_][]u32{&one};
            try window(p, &.{.{ .slot = slot, .start = eff_ids.len - sp.window, .tokens = eff_ids[eff_ids.len - sp.window ..], .parents = null, .draws = &.{draw}, .sampling = sampling, .masks = bits, .logprobs = if (t.prompt_row != null) t.prompt_k else null, .logrows = if (t.prompt_row) |v| @as([*]LogRow, @ptrCast(v))[0..1] else &.{} }}, &out);
            return one[0];
        }
        if (t.own_prefill) {
            // the keyed choice after the prompt: the last segment's last row
            try t.f.prefill(rest);
            const seg: usize = @import("forward_prefill.zig").segmentRows(t.f);
            const last = if (rest.len % seg == 0) seg else rest.len % seg;
            if (t.prompt_row != null) try lp.capture(t.f, @intCast(last - 1), 1);
            try t.stageLast(@intCast(last - 1), bits);
            if (keyed) |s| return t.promptPicked(try t.pickOne(@intCast(last - 1), s, draw));
            const picks = try t.f.gpa.alloc(u32, last);
            defer t.f.gpa.free(picks);
            try t.f.greedy(picks);
            return t.promptPicked(picks[last - 1]);
        }
        var at_ = at;
        var choice: [1]u32 = .{0};
        while (at_ < ids.len) {
            const n = @min(@min(t.prefill_rows, t.max_rows), ids.len - at_);
            try t.f.window(ids[at_ .. at_ + n]);
            if (at_ + n == ids.len) {
                if (t.prompt_row != null) try lp.capture(t.f, @intCast(n - 1), 1);
                // the keyed choice after the prompt's last row: the last row's greedy pick, or its sampled one
                try t.stageLast(@intCast(n - 1), bits);
                if (keyed) |s| choice[0] = try t.pickOne(@intCast(n - 1), s, draw) else {
                    var rows: [64]u32 = undefined;
                    try t.f.greedy(rows[0..n]);
                    choice[0] = rows[n - 1];
                }
            }
            try t.f.keep(@intCast(n - 1));
            at_ += n;
        }
        return t.promptPicked(choice[0]);
    }

    fn promptPicked(t: *GpuTarget, token: u32) !u32 {
        if (t.prompt_row) |row| try lp.rows(t.f, 0, &.{token}, t.prompt_k, @as([*]LogRow, @ptrCast(row))[0..1]);
        return token;
    }

    /// The pieces path's slot for an operation: activated (row mode), or the one slot.
    fn onSlot(t: *GpuTarget, slot: u32) !void {
        if (t.rows) |b| try b.beginPrefill(slot) else if (slot != 0) return error.Slots;
    }

    fn begin(p: *anyopaque, slot: u32, ids: []const u32) anyerror!iface.Target.Begun {
        const t = self_(p);
        if (!available(p, slot)) return error.SlotUnavailable;
        if (!(t.own_prefill and t.prompt_tail == .verify)) return error.NoPieces;
        if (t.f.opts.trace) try @import("layer_hash_forward.zig").begin(t.f, slot, ids);
        _ = t.takeReplayed(slot); // a batched replay of a request that never finished is not this one's
        const planned = t.admission;
        t.admission = null;
        try t.onSlot(slot);
        t.tree.clear();
        const max_new: ?u64 = if (slot < t.max_new.len) t.max_new[slot] else null;
        if (slot < t.max_new.len) t.max_new[slot] = null;
        t.clearSlotVision(slot);
        errdefer {
            t.clearSlotVision(slot);
            if (t.sessions != null) t.abandon(slot);
        }
        const imgs = t.takeImages(slot);
        var text_end: usize = ids.len;
        if (imgs.len > 0) {
            const vid_ids = try buildVidIds(t.f.gpa, ids, imgs);
            errdefer t.f.gpa.free(vid_ids);
            var vrows = try @import("vision_cuda.zig").Rows.fromImages(t.f.runner.d, t.f.runner.stream, imgs, t.f.cfg.hidden);
            errdefer vrows.deinit();
            for (imgs) |im| text_end = @min(text_end, @as(usize, im.at));
            t.slot_vision[slot] = .{ .vid_ids = vid_ids, .vrows = vrows, .text_end = text_end };
        }
        pf.state(t.f).taps_rows = 0;
        const ss = t.sessions orelse return .{};
        const lora_on = t.slotLoraActive(slot);
        if (imgs.len > 0) {
            if (text_end < ced.session_min) return .{};
            const probe = ids[0..text_end];
            const extra: u64 = @intCast(ids.len - text_end);
            const before = ss.stats.damaged;
            const r = try @import("request_admission.zig").resumeRequest(ss, probe, (max_new orelse 0) + extra, lora_on);
            return .{ .at = @min(r.at, text_end), .damaged = ss.stats.damaged != before, .miss = r.miss };
        }
        if (planned) |a| {
            const r = try ss.resumePlanned(ids, a.need, a.hit, a.spills, a.miss);
            if (r.damaged) {
                _ = ss.takeImportedFull();
                try @import("request_admission.zig").afterMiss(ss, ids, max_new orelse 0);
            } else if (ss.takeImportedFull() and r.at + 1 == ids.len and slot < t.replayed.len) {
                t.replayed[slot] = true;
            }
            return .{ .at = r.at, .damaged = r.damaged, .miss = r.miss };
        }
        const before = ss.stats.damaged;
        const r = try @import("request_admission.zig").resumeRequest(ss, ids, max_new orelse 0, lora_on);
        if (ss.takeImportedFull() and r.at + 1 == ids.len and slot < t.replayed.len) t.replayed[slot] = true;
        return .{ .at = r.at, .damaged = ss.stats.damaged != before, .miss = r.miss };
    }

    fn piece(p: *anyopaque, slot: u32, ids: []const u32, start: u64, end: u64, save: bool) anyerror!void {
        const t = self_(p);
        try t.onSlot(slot);
        const lora_on = t.slotLoraActive(slot);
        try t.f.setLoraMask(if (lora_on) 0xFFFFFFFFFFFFFFFF else 0);
        const sv_opt = if (slot < t.slot_vision.len) &t.slot_vision[slot] else null;
        const eff_ids: []const u32 = if (sv_opt) |o| if (o.*) |sv| sv.vid_ids else ids else ids;
        const allow_save = save and (if (sv_opt) |o| if (o.*) |sv| end <= sv.text_end else true else true);
        if (sv_opt) |o| if (o.*) |*sv| {
            t.f.vision = &sv.vrows;
        };
        defer t.f.vision = null;
        if (start == end and allow_save) {
            // a leaving prompt's finished rows kept as they stand (the lane host: its client left mid-prompt)
            if (t.f.slot.pos != start or start < ced.session_min or end + 1 > eff_ids.len) return error.NotAChain;
            if (t.sessions) |ss| _ = try ss.savePrompt(lora_on);
            return;
        }
        if (start == end) return;
        if (t.f.slot.pos != start or start >= end or end + 1 > eff_ids.len) return error.NotAChain;
        // the next round's piece of this prompt read ahead behind this one, up to the prompt's last token
        const last = eff_ids.len - 1;
        if (end < last) try t.f.prefillAhead(eff_ids[end..@min(last, end + (end - start))]);
        t.f.prefill(eff_ids[start..end]) catch |err| {
            if (err == error.PoolExhausted) t.abandon(slot);
            return err;
        };
        const End = struct {
            target: *GpuTarget,
            slot: u32,
            lora_on: bool,
            pub fn snapshot(e: @This()) !void {
                if (e.target.sessions) |ss| _ = try ss.savePrompt(e.lora_on);
            }
            pub fn handoff(e: @This()) !void {
                try e.target.handTaps(e.slot);
            }
        };
        @import("piece_handoff.zig").finish(End{ .target = t, .slot = slot, .lora_on = lora_on }, pf.state(t.f).mode != .replay, allow_save and end >= ced.session_min) catch |err| {
            if (err == error.PoolExhausted) t.abandon(slot);
            return err;
        };
    }

    fn finish(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const t = self_(p);
        defer t.clearSlotVision(slot);
        const eff_ids: []const u32 = if (slot < t.slot_vision.len) if (t.slot_vision[slot]) |sv| sv.vid_ids else ids else ids;
        const bits = t.takeFirst(slot);
        try t.onSlot(slot);
        if (eff_ids.len == 0 or t.f.slot.pos != eff_ids.len - 1) return error.NotAChain;
        if (pf.state(t.f).mode == .replay and !t.takeReplayed(slot)) {
            // the decoder replay over the prompt's tail, its taps the drafter's context
            pf.state(t.f).taps_rows = 0;
            try t.f.finishPrompt();
            try t.handTaps(slot);
        }
        var one: [1]u32 = undefined;
        var out = [_][]u32{&one};
        try window(p, &.{.{ .slot = slot, .start = eff_ids.len - 1, .tokens = eff_ids[eff_ids.len - 1 ..], .parents = null, .draws = &.{draw}, .sampling = sampling, .masks = bits, .logprobs = if (t.prompt_row != null) t.prompt_k else null, .logrows = if (t.prompt_row) |v| @as([*]LogRow, @ptrCast(v))[0..1] else &.{} }}, &out);
        return one[0];
    }

    /// A round's pieces of several slots (TF_DSV41_PIECE_RUNS): their encoder passes in one run, then each snapshot.
    fn pieces(p: *anyopaque, list: []const iface.Target.Piece) anyerror!void {
        const t = self_(p);
        var special_slot = false;
        for (list) |q| {
            if ((q.slot < t.slot_vision.len and t.slot_vision[q.slot] != null) or t.slotLoraActive(q.slot)) {
                special_slot = true;
                break;
            }
        }
        if (!special_slot and list.len > 1 and list.len <= iface.max_slots and pf.state(t.f).mode == .replay and t.f.pf_switch != null) {
            var segs: [iface.max_slots]pf.MultiSeg = undefined;
            for (list, segs[0..list.len]) |q, *seg| {
                if (q.start >= q.end or q.end + 1 > q.ids.len) return error.NotAChain;
                seg.* = .{ .slot = q.slot, .start = q.start, .ids = q.ids[q.start..q.end] };
            }
            if (try pf.runnable(t.f, segs[0..list.len])) {
                try t.onSlot(list[0].slot); // the slots' pending windows kept (every rank), as each `piece` does
                try t.f.prefillMulti(segs[0..list.len]);
                t.piece_runs += 1;
                if (t.piece_runs == 1 or t.piece_runs % 256 == 0) std.log.scoped(.dsv41).info("piece runs: {d} (this one {d} segments in one run)", .{ t.piece_runs, list.len });
                // the session save after the round's prefill, a piece at a time
                for (list) |q| if (q.save and q.end >= ced.session_min) if (t.sessions) |ss| {
                    try t.onSlot(q.slot);
                    _ = try ss.savePrompt(t.slotLoraActive(q.slot));
                };
                return;
            }
        }
        for (list) |q| try piece(p, q.slot, q.ids, q.start, q.end, q.save);
    }

    /// Iface.Target.warm: row mode warms on every rank; one slot, this rank's reads. Off unless TF_DSV41_ENGRAM_WARM=1.
    fn warm(p: *anyopaque, asks: []const iface.Warm) void {
        const t = self_(p);
        if (!t.engram_warm or asks.len == 0) return;
        if (t.rows) |b| {
            b.warmEngram(asks) catch |e| if (!quiet) std.log.scoped(.dsv41).warn("engram warm: {t} (the windows read their own rows)", .{e});
            return;
        }
        for (asks) |a| if (a.slot == 0) t.f.prefetchEngram(a.start, a.ids);
    }

    /// TF_DSV41_ENGRAM_WARM: 0 (default) | 1.
    pub fn engramWarmEnv() !bool {
        return @import("sys").environment.read(bool, "TF_DSV41_ENGRAM_WARM", false);
    }

    /// `finish` up to the last token (TF_DSV41_TAIL_JOIN): the decoder replay and its taps, no window pending.
    fn tail(p: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!?u32 {
        _ = draw;
        const t = self_(p);
        _ = t.takeFirst(slot); // the first token comes from the round's window, its bits the lane core's
        try t.onSlot(slot);
        if (ids.len == 0 or t.f.slot.pos != ids.len - 1) return error.NotAChain;
        _ = try t.keyedOf(sampling); // refused here as `finish` would, not in the round
        if (pf.state(t.f).mode == .replay and !t.takeReplayed(slot)) {
            pf.state(t.f).taps_rows = 0;
            try t.f.finishPrompt();
            try t.handTaps(slot);
        }
        return null;
    }

    /// The releases held since the last round (`defer_release`) run now, slot by slot.
    pub fn settleReleases(t: *GpuTarget) void {
        for (&t.releasing, 0..) |*x, s| if (x.*) {
            t.completeRelease(@intCast(s)) catch |e| {
                if (!quiet) std.log.err("dsv41 deferred release {d}: {t}", .{ s, e });
            };
        };
    }

    fn window(p: *anyopaque, segments: []const iface.Segment, choices: [][]u32) anyerror!void {
        const t = self_(p);
        if (t.f.lora != null) {
            var mask: u64 = 0;
            var r0: usize = 0;
            for (segments) |seg| {
                if (t.slotLoraActive(seg.slot)) {
                    for (0..seg.tokens.len) |k| if (r0 + k < 64) {
                        mask |= (@as(u64, 1) << @intCast(r0 + k));
                    };
                }
                r0 += seg.tokens.len;
            }
            try t.f.setLoraMask(mask);
        }
        if (t.rows) |b| return b.targetWindow(segments, choices, t.sampler, t.grammar);
        if (segments.len != 1) return error.Slots;
        const s = segments[0];
        if (s.logrows.len != (if (s.logprobs != null) s.tokens.len else @as(usize, 0))) return error.LogprobRow;
        if (s.slot != 0) return error.Slots;
        if (s.parents != null) {
            t.tree_masks = s.masks;
            t.tree_rows = s.tokens.len;
            defer t.tree_masks = &.{};
            defer t.noteTree(!gg.allowsAll(s.masks)); // a row the grammar narrows (empty masks allow all)
            return t.tree.window(.{ .ptr = t, .vtable = &chains }, s, choices[0]);
        }
        t.tree.clear();
        const keyed = try t.keyedOf(s.sampling);
        // a chain window never kept keeps every row: the lanes' undrafted step sends the next row without a keep
        if (t.f.slot.pending) |w| {
            if (s.start != w.start + w.n) return error.NotAChain;
            try t.f.keep(w.n - 1);
        }
        if (s.start != t.f.slot.pos) return error.NotAChain;
        if (s.tokens.len > t.max_rows) return error.WindowRows;
        var masked: [gg.max_rows]gg.Row = undefined;
        try t.stage(try gg.segmentRows(&masked, &.{s}));
        try t.f.window(s.tokens);
        if (s.logprobs != null) try lp.capture(t.f, 0, s.tokens.len);
        if (keyed) |smp| try t.sampler.?.choose(0, @intCast(s.tokens.len), smp, s.draws, choices[0][0..s.tokens.len]) else try t.f.greedy(choices[0][0..s.tokens.len]);
        if (s.logprobs) |k| try lp.rows(t.f, 0, choices[0][0..s.tokens.len], k, s.logrows);
    }

    /// The slot's pending window (a chain window never kept), if any.
    pub fn hasPending(t: *const GpuTarget, slot: u32) bool {
        if (t.rows) |b| return slot < b.ss.n and b.pending(slot) != null;
        return slot == 0 and t.f.slot.pending != null;
    }

    /// The slot's pending window dropped on every rank, nothing committed (calibration timing).
    pub fn dropWindow(t: *GpuTarget, slot: u32) !void {
        if (t.rows) |b| return b.drop(slot);
        if (slot != 0) return error.Slots;
        t.tree.clear();
        if (t.f.slot.pending != null) try t.f.drop();
    }

    /// The prompt's prefilled tail's taps into the DSpark pass: its last `ingest_window` rows, one ingest.
    fn handTaps(t: *GpuTarget, slot: u32) !void {
        const st = pf.state(t.f);
        return t.handTapsAt(slot, st.taps_at, st.taps_rows, 0);
    }

    /// The drafter's context from "w.taps": positions [at, at + rows) at rows [base, base + rows), the last window.
    fn handTapsAt(t: *GpuTarget, slot: u32, at: u64, n: u32, base: u32) !void {
        const ps = t.pass orelse return;
        const h = ced.handoff(at, n, t.ingest_window) orelse return;
        var rows: [256]u32 = undefined;
        if (h.n > rows.len) return error.WindowRows;
        for (rows[0..h.n], 0..) |*r, i| r.* = base + h.row0 + @as(u32, @intCast(i));
        const k: u32 = @intCast(t.f.cfg.dspark_targets.items().len);
        const tp: iface.Taps = .{ .address = t.f.runner.addressOf("w.taps") orelse return error.Unbound, .rows = base + n, .stride = k * t.f.cfg.hidden };
        try ps.ingest(slot, h.start, tp, rows[0..h.n]);
    }

    /// A batched run replayed `slot`'s tail (TF_DSV41_REPLAY_RUNS): true once, and the flag cleared.
    fn takeReplayed(t: *GpuTarget, slot: u32) bool {
        if (slot >= t.replayed.len or !t.replayed[slot]) return false;
        t.replayed[slot] = false;
        return true;
    }

    /// TF_DSV41_REPLAY_RUNS: the round's finished prompts' decoder replays in one run, before their `finish` / `tail`.
    fn replays(p: *anyopaque, list: []const iface.Target.Final) anyerror!void {
        const t = self_(p);
        if (list.len < 2 or pf.state(t.f).mode != .replay or t.f.pf_switch == null) return;
        var segs: [iface.max_slots]pf.MultiSeg = undefined;
        var n: usize = 0;
        for (list) |q| {
            if (q.ids.len < 2 or n == segs.len) continue;
            if (q.slot < t.replayed.len and t.replayed[q.slot]) continue;
            const end: u64 = q.ids.len - 1;
            const tl = ced.tailOf(end);
            if (tl.m <= 32) continue;
            segs[n] = .{ .slot = q.slot, .start = tl.r0, .ids = q.ids[tl.r0..end] };
            n += 1;
        }
        if (n < 2 or !try pf.replayRunnable(t.f, segs[0..n])) return;
        try t.onSlot(segs[0].slot); // the slots' pending windows kept (every rank), as each `finish` does
        var slots: [iface.max_slots]u32 = undefined;
        for (segs[0..n], slots[0..n]) |seg, *x| x.* = seg.slot;
        var out: [iface.max_slots]pf.Replayed = undefined;
        try t.f.replayMulti(slots[0..n], &out);
        for (out[0..n]) |o| {
            t.replayed[o.slot] = true;
            try t.handTapsAt(o.slot, o.at, o.rows, o.row0);
        }
        t.replay_runs += 1;
        if (t.replay_runs == 1 or t.replay_runs % 256 == 0) std.log.scoped(.dsv41).info("replay runs: {d} (this one {d} slots' tails in one run)", .{ t.replay_runs, n });
    }

    /// T > 0: the sampling the sampler keys (null: greedy); refused without a sampler.
    fn keyedOf(t: *const GpuTarget, sampling: ?lanes.Sampling) !?lanes.Sampling {
        if (!samp.sampled(sampling)) return null;
        if (t.sampler == null) return error.Sampling;
        return sampling;
    }

    /// The keyed choice of "w.logits" row `row`, drawn at `draw`.
    fn pickOne(t: *GpuTarget, row: u32, s: lanes.Sampling, draw: u64) !u32 {
        var one: [1]u32 = undefined;
        try t.sampler.?.choose(row, 1, s, &.{draw}, &one);
        return one[0];
    }

    fn keep(p: *anyopaque, slot: u32, path: []const u32) anyerror!void {
        const t = self_(p);
        if (t.rows) |b| return b.keepPath(slot, path);
        if (slot != 0) return error.Slots;
        if (t.tree.live) return t.f.keep(try t.tree.keep(path));
        // a chain keeps rows 0..k: the forward commits row 0 + k accepted drafts
        for (path, 0..) |row, i| if (row != i) return error.NotAChain;
        if (path.len == 0) return error.NotAChain;
        try t.f.keep(@intCast(path.len - 1));
    }

    fn taps(p: *anyopaque, slot: u32) iface.Taps {
        const t = self_(p);
        if (t.rows) |b| if (b.tapsOf(slot)) |x| return .{ .address = x.address, .rows = x.rows, .stride = @intCast(t.f.cfg.dspark_targets.items().len * t.f.cfg.hidden), .map = x.map };
        const n: u32 = if (t.f.slot.pending) |w| w.n else @intCast(t.f.ids.len);
        const D: u32 = t.f.cfg.hidden;
        const k: u32 = @intCast(t.f.cfg.dspark_targets.items().len);
        return .{ .address = t.f.runner.addressOf("w.taps") orelse 0, .rows = n, .stride = k * D, .map = t.tree.map() };
    }

    /// The tree resolver's chains: a chain window through `window` (its rules and refusals), dropped on every rank.
    const chains: branches.Chains.VTable = .{ .run = chainRun, .drop = chainDrop, .scored = chainScored };

    fn chainRun(p: *anyopaque, slot: u32, start: u64, tokens: []const u32, draws: []const u64, sampling: ?lanes.Sampling, out: []u32) anyerror!void {
        const t = self_(p);
        var one = [_][]u32{out};
        const masks = try t.chainMasks(tokens.len);
        defer t.f.gpa.free(masks);
        return window(p, &.{.{ .slot = slot, .start = start, .tokens = tokens, .parents = null, .draws = draws, .sampling = sampling, .masks = masks }}, &one);
    }

    /// TF_DSV41_TREE: the tree windows so far, logged at the first, the first under a grammar and every 256th.
    fn noteTree(t: *GpuTarget, masked: bool) void {
        t.masked_trees += @intFromBool(masked);
        const st = t.tree.stats;
        if (st.trees != 1 and st.trees % 256 != 0 and !(masked and t.masked_trees == 1)) return;
        std.log.scoped(.dsv41).info("tree windows: {d} ({d} under a grammar), {d} chains, {d} rows run again", .{ st.trees, t.masked_trees, st.chains, st.rerun_rows });
    }

    /// A tree chain's bits: chain row i takes the tree row the resolver put there (empty without a grammar).
    fn chainMasks(t: *GpuTarget, n: usize) ![]u32 {
        return @import("target_masks.zig").chain(t.f.gpa, t.tree_masks, t.tree_rows, t.tree.rows[0..n]);
    }

    fn chainScored(p: *anyopaque, s: iface.Segment, out: []u32) anyerror!void {
        const t = self_(p);
        const masks = try t.chainMasks(s.tokens.len);
        defer t.f.gpa.free(masks);
        var chain = s;
        chain.masks = masks;
        var one = [_][]u32{out};
        return window(p, &.{chain}, &one);
    }

    fn chainDrop(p: *anyopaque, slot: u32) anyerror!void {
        if (slot != 0) return error.Slots;
        return self_(p).f.drop();
    }

    fn empty(t: *GpuTarget, slot: u32) !void {
        t.clearSlotVision(slot);
        t.tree.clear();
        if (t.rows) |b| return b.release(slot);
        if (slot != 0) return error.Slots;
        try t.f.release();
    }
    fn abandon(t: *GpuTarget, slot: u32) void {
        if (slot >= t.releasing.len) return;
        t.releasing[slot] = true;
        t.abandoning[slot] = true;
        t.completeRelease(slot) catch |e| {
            if (!quiet) std.log.err("dsv41 abandon {d}: {t}", .{ slot, e });
        };
    }
    fn available(p: *anyopaque, slot: u32) bool {
        const t = self_(p);
        return slot < t.releasing.len and !t.releasing[slot];
    }
    fn completeRelease(t: *GpuTarget, slot: u32) !void {
        if (t.abandoning[slot]) try t.empty(slot) else try t.releaseNow(slot);
        t.releasing[slot] = false;
        t.abandoning[slot] = false;
    }
    fn releaseChecked(p: *anyopaque, slot: u32) !void {
        const t = self_(p);
        if (slot >= t.releasing.len) return error.Slots;
        t.releasing[slot] = true;
        if (!t.defer_release) try t.completeRelease(slot);
    }
    fn release(p: *anyopaque, slot: u32) void {
        releaseChecked(p, slot) catch |e| {
            if (!quiet) std.log.err("dsv41 release {d}: {t}", .{ slot, e });
        };
    }
    fn releaseNow(t: *GpuTarget, slot: u32) !void {
        t.clearSlotVision(slot);
        const lora_on = t.slotLoraActive(slot);
        if (t.rows) |b| {
            if (t.sessions) |ss| if (!(t.own_prefill and t.prompt_tail == .verify)) {
                b.saveTurn(slot, ss, lora_on) catch {
                    try b.release(slot);
                };
                return;
            };
            return b.release(slot);
        }
        if (slot != 0) return error.Slots;
        t.tree.clear();
        if (t.sessions) |ss| {
            if (t.own_prefill and t.prompt_tail == .verify) return t.f.release();
            if (t.f.slot.pending) |w| try t.f.keep(w.n - 1);
            _ = ss.save(lora_on) catch {
                try t.f.release();
                return;
            };
            return;
        }
        try t.f.release();
    }
};
