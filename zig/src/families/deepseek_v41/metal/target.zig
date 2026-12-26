//! The lanes' verify target on Metal: a slot's prompt (prompt.zig), its windows of rows (forward.zig), keeps and reuse.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const launch_ = @import("target_launch.zig");
const scratch = @import("scratch.zig");
const forward = @import("forward.zig");
const prompt = @import("prompt.zig");
const pipelines = @import("pipelines.zig");
const snapshots = @import("snapshots.zig");
const tree_ = @import("tree.zig");
const steps = @import("prompt_steps.zig");
const picks = @import("picks.zig");
const logprob = @import("target_logprob.zig");
const Row = lanes.logprob.Row;
const vision = @import("vision.zig");
const vw = @import("vision_weights.zig");
const vt = @import("vision_tower.zig");
const vrows = @import("vision_rows.zig");
const prep = @import("vision_prep.zig");
const pick = @import("pick.zig");
const round_prof = @import("round_prof.zig");
const pool_ = @import("pool.zig");
const pool_bufs = @import("pool_bufs.zig");
const pooled = @import("target_pool.zig");
const tail_target = @import("tail_target.zig");
const lora_ = @import("lora.zig");
const soft_think = @import("soft_think.zig");
const iface = host.iface;
const lanes = host.lanes;
const Config = host.config.Config;
const Allocator = std.mem.Allocator;
const R = pipelines.max_rows;
/// The shortest system part kept on its own for later conversations.
const min_shared: usize = 256;
/// What the target reads and borrows: the device, kernels, RoPE tables, layer scratch, weights and Engram rows.
pub const Env = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    c: *const Config,
    p: *const pipelines.Pipelines,
    tables: *const rope.Tables,
    s: *const scratch.Scratch,
    model: forward.Model,
    lookup: ?forward.Lookup,
    /// the vision tower's kernels and weights (null: text only; a prompt with images is refused)
    vision: ?VisionRefs = null,
    /// optional runtime PEFT LoRA overlay (null: base weights only)
    lora: ?*const lora_.Adapter = null,
};
pub const VisionRefs = struct { kit: *const vision.Kit, w: *const vw.Weights };
pub const Options = struct {
    slots: u32,
    /// positions a slot holds (the context limit)
    limit: u32,
    prompt: prompt.Opts = .{},
    /// bytes of kept prompt states (0: no prompt cache)
    cache_bytes: u64 = 0,
    /// model/checkpoint identity for `.sioq-kv` ABI binding
    identity: u64 = 0,
    /// the weights' residency owner, which the target's own buffers join inside its load limit (null: none join)
    resident: ?*mtl.resident.Resident = null,
    pool: ?pool_.Setting = null, // TF_DSV41_POOL_TOKENS: null keeps `limit` positions per slot
    /// optional MCDMA RoCE front-stage client for 3-node disaggregated EXL3 tail serving (owned by Target once given)
    front: ?*host.front_rpc.Client = null,
    front_timing: bool = false,
};
/// The drafter's work behind a window: `queue` right after its command buffers, `drain` before the target writes.
pub const Behind = struct {
    ctx: *anyopaque,
    queue: *const fn (ctx: *anyopaque, group: []const iface.Segment, logits: mtl.Buffer, off: usize, taps: []const mtl.Buffer) void,
    drain: *const fn (ctx: *anyopaque) anyerror!void,
};
/// What the target did, for the tests and the logs; `most_between`: the most launches between two of a prompt's pieces.
pub const Stats = struct { prompts: u64 = 0, prompt_rows: u64 = 0, hits: u64 = 0, cached_rows: u64 = 0, windows: u64 = 0, rows: u64 = 0, rewinds: u64 = 0, launches: u64 = 0, history_rows: u64 = 0, pieces: u64 = 0, abandoned: u64 = 0, most_between: u64 = 0 };
pub const Slot = @import("target_slot.zig").Slot;
pub const Target = struct {
    a: Allocator,
    env: Env,
    opt: Options,
    b: forward.Bufs,
    pr: ?prompt.Prompt = null,
    front: ?*tail_target.FrontState = null,
    slots: []Slot,
    cache: snapshots.Store,
    stats: Stats = .{},
    /// TF_DSV41_ROUND_PROF: where the windows book their times (null: no clock reads)
    prof: ?*round_prof.RoundProf = null,
    /// a command buffer failed: the device state is no longer trusted (the health hook)
    failed: bool = false,
    /// the target's own buffers joined the weights' residency owner (they leave it before they are freed)
    joined: bool = false,
    /// draft trees: the branches' shadow slots and the open tree window (tree.zig)
    tree: tree_.Tree = .{},
    /// the ViT and aligner, when the environment has a tower
    tower: ?vt.Tower = null,
    /// sampled picks' float64 logits (picks.rows rows) and the ids 0 .. vocab - 1, kept between picks
    pick_vals: []f64 = &.{},
    pick_ids: []u64 = &.{},
    /// the drafter's work behind a window (null: none)
    behind: ?Behind = null,
    pool: ?pool_.Pool = null, // shared runs and buffers (null: each slot owns its rows)
    pbufs: ?pool_bufs.Bufs = null,
    max_new: []?u64 = &.{}, // each slot's next reply limit (admit), sizing its run
    /// the row a scored prompt writes once its choice is taken (null: no row asked for)
    prompt_row: ?*Row = null,
    prompt_k: u8 = 0,
    /// LatentLoop Soft Thinking runtime (inert unless `TF_DSV41_SOFT_THINK=1`)
    soft: soft_think.Runtime = .{},
    pub fn init(a: Allocator, env: Env, opt: Options) !*Target {
        const c = env.c;
        if (opt.slots == 0 or opt.limit == 0 or opt.limit > env.tables.positions) return error.BadOptions;
        _ = try prompt.check(c);
        const t = try a.create(Target);
        errdefer a.destroy(t);
        t.* = .{ .a = a, .env = env, .opt = opt, .b = undefined, .pr = null, .front = null, .slots = &.{}, .cache = .{ .a = a, .cap = opt.cache_bytes } };
        t.cache.openDisk(c, opt.identity);
        t.b = try forward.Bufs.init(env.device, c);
        errdefer t.b.deinit();
        if (opt.front) |client| {
            t.front = try tail_target.FrontState.init(a, client, opt.front_timing);
        } else {
            t.pr = try prompt.Prompt.initWith(env.device, c, opt.prompt, opt.limit, env.p.tfq6 != null);
            if (t.pr) |*p| p.initAne(a, env.device, env.queue, c, env.model.layers);
        }
        errdefer if (t.pr) |*p| p.deinit();
        errdefer if (t.front) |fs| fs.deinit();
        t.pick_vals = try a.alloc(f64, picks.rows * @as(usize, c.vocab));
        errdefer a.free(t.pick_vals);
        t.pick_ids = try a.alloc(u64, c.vocab);
        errdefer a.free(t.pick_ids);
        for (t.pick_ids, 0..) |*id, i| id.* = i;
        try pooled.init(t);
        errdefer pooled.deinit(t);
        const slots = try a.alloc(Slot, opt.slots);
        errdefer a.free(slots);
        var made: usize = 0;
        errdefer for (slots[0..made]) |*s| s.deinit(a);
        const cap: u32 = if (t.front != null) 1 else try prompt.tailRows(c, opt.prompt);
        const ptb = @max(4, @as(usize, ringRows(c)) * tapWidth(c) * 2);
        for (slots) |*s| {
            var st = if (t.front != null)
                try kv.Slot.initTail(a, env.device, c, opt.limit, env.model.first_layer)
            else if (t.pbufs) |*pb|
                try kv.Slot.initShared(a, env.device, c, pb.shared())
            else
                try kv.Slot.init(a, env.device, c, opt.limit);
            errdefer st.deinit();
            var tail = try prompt.Tail.init(env.device, c, cap);
            errdefer tail.deinit();
            const ptaps = try env.device.buffer(ptb, mtl.ResourceOptions.shared);
            errdefer ptaps.deinit();
            const ring = try a.alloc(u16, @as(usize, ringRows(c)) * tapWidth(c));
            @memset(ring, 0);
            s.* = .{ .kv = st, .tail = tail, .ring = ring, .ptaps = ptaps };
            made += 1;
        }
        t.slots = slots;
        t.soft = try soft_think.Runtime.init(env.device, c, env.model.top.embed, opt.slots);
        errdefer t.soft.deinit();
        if (env.vision) |v| t.tower = vt.Tower.init(a, env.device, env.queue, v.kit, v.w);
        t.joinResident() catch {};
        return t;
    }
    /// Every buffer the target binds besides the weights joins their residency owner, so none waits to be mapped.
    fn joinResident(t: *Target) !void {
        const r = t.opt.resident orelse return;
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(t.a);
        try t.ownBuffers(&bufs);
        var bytes: u64 = 0;
        for (bufs.items) |b| bytes += b.length();
        // the owner refuses (and logs) buffers that would take it past its load limit
        t.joined = r.tryAddNow(bufs.items);
        if (t.joined) {
            for (t.slots) |*s| s.kv.resident = true;
            std.log.info("dsv41 target: {d:.1} GiB of buffers joined the weights' residency set", .{mtl.ResidencySet.gibs(bytes)});
        }
    }
    fn ownBuffers(t: *const Target, out: *std.ArrayList(mtl.Buffer)) !void {
        try out.appendSlice(t.a, &.{ t.b.buf, t.env.s.buf, t.env.tables.window, t.env.tables.compressed });
        if (t.pr) |p| {
            try out.appendSlice(t.a, &.{ p.s.buf, p.b.buf });
            if (p.ane) |sh| try sh.appendBuffers(t.a, out);
        }
        if (t.soft.buf) |sb| try out.append(t.a, sb);
        try pooled.appendBuffers(t, out);
        for (t.slots) |*s| try s.appendBuffers(t.a, out);
    }
    pub fn deinit(t: *Target) void {
        t.tree.deinit(t);
        if (t.joined) {
            var bufs: std.ArrayList(mtl.Buffer) = .empty;
            defer bufs.deinit(t.a);
            t.ownBuffers(&bufs) catch {};
            for (bufs.items) |b| t.opt.resident.?.remove(b);
        }
        if (t.tower) |*w| w.deinit();
        for (t.slots) |*s| s.deinit(t.a);
        t.a.free(t.slots);
        pooled.deinit(t);
        t.cache.deinit();
        if (t.pr) |*p| p.deinit();
        if (t.front) |fs| fs.deinit();
        t.soft.deinit();
        t.b.deinit();
        t.a.free(t.pick_vals);
        t.a.free(t.pick_ids);
        t.a.destroy(t);
    }

    /// The taps ring's rows: matches `kv.windowSlots` (window + max_rows = 160) so Tier-1 LCP rewind (<= 32 tok) is bit-exact.
    fn ringRows(c: *const Config) u32 {
        return kv.windowSlots(c);
    }
    /// Values in a taps row: every target layer's hidden.
    fn tapWidth(c: *const Config) usize {
        return c.dspark_targets.len * c.hidden;
    }

    pub const full_vtable: iface.Target.VTable = .{ .prefill = prefill, .window = window, .keep = keep, .taps = taps, .release = release, .resumed = resumedFn, .history = history, .begin = steps.begin, .piece = steps.piece, .finish = steps.finish, .images = imagesFn, .lora = loraFn, .admit = pooled.admit, .warm = warmFn, .first_mask = firstMask, .scored_prompt = scoredPrompt, .prompt_rows = promptRows, .skip_draft = skipDraftFn, .hold_copies = holdCopiesFn, .arm_allowed = armAllowedFn };
    const tail_vtable: iface.Target.VTable = .{ .prefill = prefill, .window = window, .keep = keep, .taps = taps, .release = release, .resumed = resumedFn, .history = history, .images = imagesFn, .lora = loraFn };

    fn skipDraftFn(ptr: *anyopaque, slot: u32, path: []const u32) bool {
        const t = self(ptr);
        if (slot >= t.slots.len) return false;
        const s = &t.slots[slot];
        return s.soft.shouldSkipDraft(t.env.c, if (s.open and path.len > 0) path[path.len - 1] else null);
    }

    fn holdCopiesFn(ptr: *anyopaque, slot: u32, path: []const u32) bool {
        const t = self(ptr);
        if (slot >= t.slots.len) return false;
        const s = &t.slots[slot];
        return s.soft.shouldHoldCopies(t.env.c, if (s.open and path.len > 0) path[path.len - 1] else null);
    }

    fn armAllowedFn(ptr: *anyopaque, slot: u32) bool {
        const t = self(ptr);
        return slot >= t.slots.len or t.slots[slot].soft.armAllowed();
    }

    fn warmFn(ptr: *anyopaque, items: []const iface.Warm) void {
        const t = self(ptr);
        if (t.env.lookup) |l| launch_.prefetchWarm(t, l, items);
    }
    pub fn target(t: *Target) iface.Target {
        return .{ .ptr = t, .vtable = if (t.front != null) &tail_vtable else &full_vtable };
    }
    pub fn self(ptr: *anyopaque) *Target {
        return @ptrCast(@alignCast(ptr));
    }

    /// The drafter's queued work done before the target writes what it reads.
    fn drainBehind(t: *Target) !void {
        if (t.behind) |b| try b.drain(b.ctx);
    }

    /// The device buffer and offset of an address a `taps` named (the pass's ingest reads it there).
    pub fn bufferOf(t: *const Target, address: u64) ?struct { buf: mtl.Buffer, off: usize } {
        for (t.slots) |s| {
            const bufs = [_]?mtl.Buffer{ s.ptaps, s.kv.taps };
            for (bufs) |ob| if (ob) |b| {
                const lo = @intFromPtr(b.contents());
                if (address >= lo and address < lo + b.length()) return .{ .buf = b, .off = @intCast(address - lo) };
            };
        }
        return null;
    }

    // prompts ------------------------------------------------------------------------------------------------------

    /// The images of the slot's next prompt, their pixels borrowed until `prefill` returns.
    pub fn setImages(t: *Target, slot: u32, images: []const vrows.Image) !void {
        if (slot >= t.slots.len) return error.NoSlot;
        const s = &t.slots[slot];
        if (images.len > 0 and t.tower == null) return error.NoVision;
        const copy = try t.a.dupe(vrows.Image, images);
        t.a.free(s.images);
        s.images = copy;
    }
    fn imagesFn(ptr: *anyopaque, slot: u32, images: []const vrows.Image) anyerror!void {
        return self(ptr).setImages(slot, images);
    }

    pub fn baseAdapterTag(t: *const Target, s: *const Slot) u64 {
        if (!s.lora_on) return 0;
        return if (t.env.lora) |la| la.cache_tag else 0;
    }

    pub fn slotAdapterTag(t: *const Target, s: *const Slot) u64 {
        const lora_tag = t.baseAdapterTag(s);
        const soft_tag = s.soft.cfg.cacheTag();
        if (soft_tag == 0) return lora_tag;
        if (lora_tag == 0) return soft_tag;
        var h = std.hash.XxHash64.init(0xD541_50F7_10DA_0001);
        h.update(std.mem.asBytes(&lora_tag));
        h.update(std.mem.asBytes(&soft_tag));
        const out = h.final();
        return if (out == 0 or out == lora_tag) out ^ 1 else out;
    }

    fn loraFn(ptr: *anyopaque, slot: u32, active: bool) void {
        const t = self(ptr);
        if (slot >= t.slots.len) return;
        const la = t.env.lora orelse {
            t.slots[slot].lora_on = false;
            return;
        };
        // If no alias is configured, LoRA applies to every request; with an alias, only matching requests activate it.
        t.slots[slot].lora_on = if (la.alias != null) active else true;
    }

    fn firstMask(ptr: *anyopaque, slot: u32, bits: []const u32) void {
        const t = self(ptr);
        if (slot < t.slots.len) t.slots[slot].first_mask = bits;
    }

    fn resumedFn(ptr: *anyopaque, slot: u32) u64 {
        const t = self(ptr);
        if (slot >= t.slots.len) return 0;
        const s = &t.slots[slot];
        return s.callerPos(s.resumed);
    }

    fn validateHit(t: *const Target, slot: u32, h: snapshots.Store.Hit, ids_len: usize, images: []const vrows.Image) ?snapshots.Store.Hit {
        if (h.aliased) {
            const eff_i: i64 = @as(i64, @intCast(h.kv_len)) + @as(i64, @intCast(ids_len)) - @as(i64, @intCast(h.len));
            if (images.len > 0 or eff_i <= 0 or eff_i >= t.opt.limit) return null;
            // Hidden rows must not consume the caller's generation budget.
            if (t.max_new[slot]) |budget| {
                const physical: u64 = @intCast(eff_i);
                if (physical > ids_len and budget > t.opt.limit - physical) return null;
            }
            return h;
        }
        for (images) |im| {
            if (h.len > im.at and h.len < im.at + im.tokens) return null;
        }
        return h;
    }

    /// `ids` with each image position replaced by its virtual id (the prompt cache's and the Engram hash's view of it).
    fn withVids(t: *Target, ids: []const u32, images: []const vrows.Image) ![]u32 {
        const out = try t.a.dupe(u32, ids);
        errdefer t.a.free(out);
        for (images) |im| {
            if (@as(u64, im.at) + im.tokens > ids.len) return error.BadImageSpan;
            for (0..im.tokens) |p| out[im.at + p] = prep.vid(im.hash, @intCast(p));
        }
        return out;
    }
    fn scoredPrompt(p: *anyopaque, slot: u32, ids: []const u32, smp: ?lanes.Sampling, draw: u64, k: u8, r: *Row, finish_: bool) anyerror!u32 {
        const t = self(p);
        t.prompt_row = r;
        t.prompt_k = k;
        defer t.prompt_row = null;
        return if (finish_) steps.finish(p, slot, ids, smp, draw) else prefill(p, slot, ids, smp, draw);
    }
    fn promptRows(p: *anyopaque, slot: u32, ids: []const u32, smp: ?lanes.Sampling, draw: u64, k: u8, out: *std.ArrayList(Row), first: ?*Row, first_k: u8) anyerror!u32 {
        return @import("prompt_rows.zig").run(self(p), slot, ids, smp, draw, k, out, first, first_k);
    }
    fn prefill(ptr: *anyopaque, slot: u32, ids: []const u32, smp: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const t = self(ptr);
        if (t.front) |fs| return tail_target.prefill(t, fs, slot, ids, smp, draw);
        const st = try t.startPrompt(slot, ids);
        errdefer pooled.giveBackAll(t, slot);
        const s = st.s;
        const prompt_ids = s.hist.items; // image positions carry their virtual ids
        if (st.hit) |h| if (h.exact and h.len == ids.len) return t.endPrompt(s, h.entry.logits.?, smp, draw);
        // states later prompts can resume from that share less than all of this one (kept as the prompt passes them)
        for (t.keepPoints(prompt_ids, s.resumed)) |end| if (end > 0) try t.keepAt(s, end);
        t.pr.?.run(t.promptEnvFor(s), &s.kv, &s.tail, prompt_ids) catch |e| return t.fail(e);
        return t.endPrompt(s, null, smp, draw);
    }

    pub const Started = struct { s: *Slot, hit: ?snapshots.Store.Hit };

    /// A prompt's start on a free slot: a kept state that starts it (restored), else the slot cleared; ids recorded.
    pub fn startPrompt(t: *Target, slot: u32, ids: []const u32) !Started {
        return t.startFrom(slot, ids, false);
    }

    /// `own`: only a kept state of these very tokens, and none that soft thinking mixed (a KV export's rows).
    fn startFrom(t: *Target, slot: u32, ids_in: []const u32, own: bool) !Started {
        if (slot >= t.slots.len) return error.NoSlot;
        try t.drainBehind();
        const s = &t.slots[slot];
        const c = t.env.c;
        if (s.live or s.filling) return error.SlotLive;
        if (ids_in.len == 0) return error.EmptyPrompt;
        if (ids_in.len >= t.opt.limit) return error.PastLimit;
        try prompt.checkReplayLen(c, t.opt.prompt, ids_in.len);
        t.soft.beginPrompt(&s.soft);
        const images = s.images;
        s.images = &.{};
        defer t.a.free(images);
        var vids: ?[]u32 = null;
        defer if (vids) |v| t.a.free(v);
        if (images.len > 0) {
            if (t.tower == null) return error.NoVision;
            vids = try t.withVids(ids_in, images);
        }
        const ids: []const u32 = vids orelse ids_in;
        for (ids) |id| if (id >= c.vocab and !prep.isVid(id)) return error.BadToken;
        t.tree.forget(slot);
        // before the pool places the slot, since an alias changes its length; tag 0 last, as a lookup may evict a hit
        const use_cache = t.cache.on() and !s.prompt_rows_mode;
        const base_tag = t.baseAdapterTag(s);
        const active_tag = if (own) base_tag else t.slotAdapterTag(s);
        const aliases = t.cache.think_alias and !own;
        var hit: ?snapshots.Store.Hit = null;
        if (use_cache) {
            if (t.cache.bestOf(ids, active_tag, aliases)) |ah| {
                hit = t.validateHit(slot, ah, ids.len, images);
            }
            if (hit == null and active_tag != base_tag) {
                if (t.cache.bestOf(ids, base_tag, aliases)) |bh| {
                    hit = t.validateHit(slot, bh, ids.len, images);
                }
            }
        }
        s.resumed_from_soft = if (hit) |h| (h.entry.adapter_tag != base_tag) else false;
        const effective_len: usize = if (hit) |h|
            if (h.aliased) @intCast(@as(i64, @intCast(h.kv_len)) + @as(i64, @intCast(ids.len)) - @as(i64, @intCast(h.len))) else ids.len
        else
            ids.len;
        try pooled.place(t, slot, effective_len);
        errdefer pooled.giveBackAll(t, slot);
        s.whole = false;
        s.open = false;
        s.rows = 0;
        s.hit_on = false;
        t.pr.?.forget(&s.tail);
        t.stats.prompts += 1;
        const at: u32 = if (hit) |h| @intCast(if (h.aliased) h.kv_len else h.len) else 0;
        if (hit) |h| {
            t.cache.restoreHit(c, h, &s.kv, s.high, s.ring);
            t.stats.hits += 1;
            t.stats.cached_rows += h.len;
        } else snapshots.clear(c, &s.kv, s.high);
        // rows a failed whole prompt left are freed; the shared prompt runner reads this slot's rows, or none
        if (s.image_rows) |*r| r.deinit();
        s.image_rows = null;
        if (images.len > 0) s.image_rows = try vrows.Rows.build(t.a, t.env.device, &t.tower.?, images, @intCast(ids.len), t.opt.prompt.chunk, at);
        t.pr.?.images = if (s.image_rows) |*r| r else null;
        s.resumed = at;
        s.alias_delta = @as(i64, @intCast(effective_len)) - @as(i64, @intCast(ids.len));
        s.tail.end = at;
        s.tail.done = at;
        s.hist.clearRetainingCapacity();
        if (hit) |h| {
            if (h.aliased) {
                try s.hist.appendSlice(t.a, h.entry.ids);
                try s.hist.appendSlice(t.a, ids[h.len..]);
            } else {
                try s.hist.appendSlice(t.a, ids);
            }
        } else {
            try s.hist.appendSlice(t.a, ids);
        }
        s.high = @max(at, s.hist.items.len);
        return .{ .s = s, .hit = hit };
    }

    /// The prompt's rows to `end`, short of its end, with the decoder's cone there: its taps and that state kept.
    pub fn keepAt(t: *Target, s: *Slot, end: u32) !void {
        t.pr.?.run(t.promptEnvFor(s), &s.kv, &s.tail, s.hist.items[0..end]) catch |e| return t.fail(e);
        t.ringTaps(s, end);
        const tag = if (s.resumed_from_soft) t.slotAdapterTag(s) else t.baseAdapterTag(s);
        if (t.cache.on() and !s.prompt_rows_mode) t.cache.save(t.env.c, &s.kv, s.hist.items[0..end], s.ring, null, tag) catch {};
    }

    /// The taps rows the last prompt run wrote, its rows before `end`, into the ring.
    pub fn ringTaps(t: *const Target, s: *Slot, end: u32) void {
        const c = t.env.c;
        const p = &t.pr.?;
        const tr = p.tapRows(c);
        for (0..p.taps) |i| t.ringPut(s, end - p.taps + i, tr[i * tapWidth(c) ..][0..tapWidth(c)]);
    }

    /// The prompt's rows are in (`hit`: a kept state's logits, else the prompt head's): taps, choice, the slot live.
    pub fn endPrompt(t: *Target, s: *Slot, hit: ?[]const f32, smp: ?lanes.Sampling, draw: u64) !u32 {
        const c = t.env.c;
        t.pr.?.images = null;
        if (s.image_rows) |*r| r.deinit();
        s.image_rows = null;
        const n: u32 = @intCast(s.hist.items.len);
        t.stats.prompt_rows += n - s.resumed;
        const V: usize = c.vocab;
        var logits: []const f32 = undefined;
        if (hit) |l| logits = l else {
            const p = &t.pr.?;
            const all = p.logits(c);
            logits = all[(p.head - 1) * V ..][0..V];
            t.ringTaps(s, n);
        }
        t.fillPromptTaps(s, n);
        const mask = s.first_mask;
        s.first_mask = &.{};
        const choice = try pick.chooseMasked(t, logits, mask, draw, smp);
        try logprob.promptRow(t.prompt_row, t.prompt_k, logits, choice);
        s.base = n;
        s.live = true;
        s.whole = true;
        if (s.soft.cfg.enabled) {
            s.soft.setSamplingTemp(smp);
            const slot_idx: u32 = @intCast((@intFromPtr(s) - @intFromPtr(t.slots.ptr)) / @sizeOf(Slot));
            t.soft.observePromptEnd(&s.soft, slot_idx, c, t.env.model.top.embed, s.hist.items, logits, choice);
        }
        // a thinking prompt is kept short of its <think> instead (keepPoints)
        const save_ok = t.cache.on() and !s.prompt_rows_mode;
        const tag = if (s.resumed_from_soft) t.slotAdapterTag(s) else t.baseAdapterTag(s);
        if (save_ok and s.resumed < n and !endsWithThink(c, s.hist.items)) t.cache.save(c, &s.kv, s.hist.items, s.ring, logits, tag) catch {};
        return choice;
    }

    fn endsWithThink(c: *const Config, ids: []const u32) bool {
        return ids.len >= 2 and ids[ids.len - 1] == c.think_open and ids[ids.len - 2] == c.assistant;
    }

    /// Extra kept states (0: none): system+tools boundary, subsequent user turn boundaries, 4096-tok landmarks, and before closing <think>.
    pub fn keepPoints(t: *const Target, ids: []const u32, at: u32) [16]u32 {
        const c = t.env.c;
        const n = ids.len;
        var out: [16]u32 = @splat(0);
        if (!t.cache.on() or n == 0) return out;
        var count: usize = 0;
        var last: usize = at;
        const think_cut: usize = if (endsWithThink(c, ids)) n - 1 else 0;
        const cap_limit: usize = if (think_cut > 0) think_cut else n;

        // 1. Turn landmarks: first user turn (>= min_shared) + subsequent user turns spaced >= 512 tokens (for subagents, compaction, mid-chat edits!)
        var pos: usize = 0;
        var first_done = false;
        while (pos < cap_limit and count < 12) {
            const rel = std.mem.indexOfScalar(u32, ids[pos..cap_limit], c.user) orelse break;
            const u = pos + rel;
            pos = u + 1;
            if (!first_done) {
                first_done = true;
                if (u >= min_shared and u > last) {
                    out[count] = @intCast(u);
                    count += 1;
                    last = u;
                }
            } else if (u >= last + 512) {
                out[count] = @intCast(u);
                count += 1;
                last = u;
            }
        }
        // 2. Periodic landmarks for long single-turn prompts (opt-in via TF_DSV41_LANDMARK_STEP; default 0 avoids running full decoder cones on intermediate chunks of single-turn prompts)
        const landmark_step: usize = blk: {
            if (std.c.getenv("TF_DSV41_LANDMARK_STEP")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(usize, s, 10)) |v| break :blk v else |_| {}
            }
            break :blk 0;
        };
        if (landmark_step > 0 and cap_limit >= landmark_step * 2 and count < 15) {
            var mark: usize = ((last + landmark_step) / landmark_step) * landmark_step;
            while (mark + 1024 < cap_limit and count < 15) : (mark += landmark_step) {
                if (mark > last) {
                    out[count] = @intCast(mark);
                    count += 1;
                    last = mark;
                }
            }
        }
        // 3. Before closing <think>
        if (think_cut > last and count < 16) {
            out[count] = @intCast(think_cut);
        }
        return out;
    }
    pub fn promptEnv(t: *const Target) prompt.Env {
        const e = t.env;
        const always_lora = if (e.lora) |la| la.alias == null else false;
        return .{ .c = e.c, .p = e.p, .tables = e.tables, .model = e.model, .lookup = e.lookup, .queue = e.queue, .lora = e.lora, .lora_on = always_lora };
    }

    pub fn promptEnvFor(t: *const Target, s: *const Slot) prompt.Env {
        const e = t.env;
        return .{ .c = e.c, .p = e.p, .tables = e.tables, .model = e.model, .lookup = e.lookup, .queue = e.queue, .lora = e.lora, .lora_on = s.lora_on };
    }
    fn ringPut(t: *const Target, s: *Slot, pos: u64, row: []const u16) void {
        const w = tapWidth(t.env.c);
        if (w == 0) return;
        const at: usize = @intCast(pos % ringRows(t.env.c));
        @memcpy(s.ring[at * w ..][0..w], row);
    }

    /// The taps of the prompt's last rows (the ring's, up to `ring rows`) in order, for `taps` after a prefill.
    pub fn fillPromptTaps(t: *const Target, s: *Slot, n: u32) void {
        const c = t.env.c;
        const w = tapWidth(c);
        s.after_prompt = true;
        s.ptaps_rows = if (w == 0) 0 else @min(n, c.window);
        const out = s.ptaps.slice(u16, @as(usize, s.ptaps_rows) * w);
        for (0..s.ptaps_rows) |i| {
            const pos = n - s.ptaps_rows + i;
            @memcpy(out[i * w ..][0..w], s.ring[(pos % ringRows(c)) * w ..][0..w]);
        }
    }

    pub fn fail(t: *Target, e: anyerror) anyerror {
        if (e == error.CommandBufferFailed) t.failed = true;
        return e;
    }

    // windows ------------------------------------------------------------------------------------------------------

    /// A round's windows: slots' rows share a launch (up to R rows, a slot once), each launch one forward.
    fn window(ptr: *anyopaque, segments: []const iface.Segment, choices: [][]u32) anyerror!void {
        const t = self(ptr);
        try t.drainBehind();
        // the tree windows (parents not one chain) run first, together: their branches on shadow slots
        try t.tree.window(t, segments, choices);
        var from: usize = 0;
        while (from < segments.len) {
            if (tree_.branched(segments[from])) {
                from += 1;
                continue;
            }
            var rows: usize = 0;
            var to = from;
            while (to < segments.len) : (to += 1) {
                const g = segments[to];
                if (g.slot >= t.slots.len) return error.NoSlot;
                if (tree_.branched(g)) break;
                if (to > from and (rows + g.tokens.len > R or dup(segments[from..to], g.slot))) break;
                rows += g.tokens.len;
            }
            try t.windowGroup(segments[from..to], choices[from..to]);
            from = to;
        }
    }

    const dup = launch_.duplicateSlot;

    /// One launch over the rows of these segments (distinct slots, at most R rows in all).
    fn windowGroup(t: *Target, group: []const iface.Segment, choices: [][]u32) !void {
        if (t.front) |fs| return tail_target.windowGroup(t, fs, group, choices);
        const c = t.env.c;
        const V: usize = c.vocab;
        var total: u32 = 0;
        for (group, choices) |g, out| {
            const s = &t.slots[g.slot];
            const n = g.tokens.len;
            const phys_start = s.physPos(g.start);
            if (!s.live) return error.SlotNotLive;
            if (phys_start != s.hist.items.len) return error.PositionMismatch;
            if (n == 0 or total + n > R or g.draws.len != n or out.len < n) return error.BadRows;
            if (phys_start + n > s.kv.limit) return error.PastLimit;
            // the decode forward runs consecutive positions: a tree's rows must be one chain
            if (g.parents) |ps| for (ps, 0..) |q, r| if (q != @as(i32, @intCast(r)) - 1) return error.TreeWindow;
            if (g.masks.len > 0 and g.masks.len % n != 0) return error.InvalidGrammarMasks;
            for (g.tokens) |id| if (id >= c.vocab) return error.BadToken;
            total += @intCast(n);
        }
        var rec: ?round_prof.Round = if (t.prof) |p| p.begin(@intCast(group.len), total) else null;
        for (group) |g| {
            const s = &t.slots[g.slot];
            t.tree.close(g.slot);
            if (s.open) t.commitTaps(s, s.rows); // a window never kept keeps all its rows
            s.whole = false;
            try s.hist.appendSlice(t.a, g.tokens);
            s.high = @max(s.high, s.hist.items.len);
        }
        t.soft.prepareLaunch(t.slots, group);
        t.launch(group, if (rec) |*r| r else null) catch |e| return t.fail(e);
        const lg = t.b.logitsOf(c, total);
        var tasks: [R]picks.RowTask = undefined;
        var n_tasks: usize = 0;
        var r0: usize = 0;
        for (group, choices) |g, out| {
            const s = &t.slots[g.slot];
            const n = g.tokens.len;
            const sampled = if (g.sampling) |smp| smp.temperature > 0 else false;
            const words: usize = if (g.masks.len > 0) g.masks.len / n else 0;
            if (sampled) {
                for (0..n) |r| {
                    const row_mask: []const u32 = if (words > 0) g.masks[r * words ..][0..words] else &.{};
                    tasks[n_tasks] = .{ .row = lg[(r0 + r) * V ..][0..V], .mask = row_mask, .draw = g.draws[r], .s = g.sampling.?, .out = &out[r] };
                    n_tasks += 1;
                }
            } else {
                for (0..n) |r| {
                    const row_mask: []const u32 = if (words > 0) g.masks[r * words ..][0..words] else &.{};
                    out[r] = pick.argmaxMasked(lg[(r0 + r) * V ..][0..V], row_mask);
                }
            }
            s.base = s.physPos(g.start);
            s.rows = @intCast(n);
            s.open = true;
            s.after_prompt = false;
            s.tail.end = @intCast(s.hist.items.len);
            s.tail.done = s.tail.end;
            s.whole = true;
            t.stats.windows += 1;
            t.stats.rows += n;
            r0 += n;
        }
        if (n_tasks == 1) {
            tasks[0].out.* = try pick.chooseMasked(t, tasks[0].row, tasks[0].mask, tasks[0].draw, tasks[0].s);
        } else if (n_tasks > 1) {
            try picks.keyedBatch(tasks[0..n_tasks], t.pick_vals, t.pick_ids);
        }
        r0 = 0;
        for (group, choices) |g, out| {
            const ss = &t.slots[g.slot].soft;
            ss.setSamplingTemp(g.sampling);
            const n = g.tokens.len;
            t.soft.observeWindowSegment(ss, g.slot, c, t.env.model.top.embed, g.tokens, lg[r0 * V ..][0 .. n * V], g.masks, out[0..n]);
            ss.markStops(g.stops);
            try logprob.windowRows(lg, r0, V, g, out[0..n]); // the rows' final choices: drawn, then the early exit's
            r0 += n;
        }
        t.stats.launches += 1;
        if (rec) |*r| {
            r.lap(.choose);
            r.end();
        }
        // each slot's next window starts with the pick after the drafts its picks accept: batch all slots' Engram reads now
        if (t.env.lookup) |l| launch_.prefetchNextBatch(t, l, group, choices);
    }

    /// One launch of the decode forward over the segments' rows, each slot's ids at its positions from `start`.
    fn launch(t: *Target, group: []const iface.Segment, rec: ?*round_prof.Round) !void {
        const look = t.env.c.engram_max_ngram - 1;
        var runs: [R]Run = undefined;
        for (group, runs[0..group.len]) |g, *r| {
            const s = &t.slots[g.slot];
            const phys_start: usize = @intCast(s.physPos(g.start));
            r.* = .{ .kv = &s.kv, .ids = g.tokens, .start = @intCast(phys_start), .lookback = s.hist.items[phys_start -| look..phys_start], .lora_on = s.lora_on };
        }
        return launch_.run(t, runs[0..group.len], group, rec);
    }

    pub const Run = launch_.Run;

    pub fn launchRuns(t: *Target, runs: []const Run, rec: ?*round_prof.Round) !void {
        return launch_.run(t, runs, &.{}, rec);
    }

    /// Keep the window's first rows (a chain from row 0): later rows' ids go, the compressor's carry rewinds.
    fn keep(ptr: *anyopaque, slot: u32, path: []const u32) anyerror!void {
        const t = self(ptr);
        if (t.front) |fs| return tail_target.keep(t, fs, slot, path);
        if (slot >= t.slots.len) return error.NoSlot;
        const s = &t.slots[slot];
        if (!s.open) return error.NoWindow;
        // a tree window's path: its branch's chain, taken from its shadow slot first when not the main one
        if (t.tree.pending(slot)) try t.tree.keep(t, slot, path) else for (path, 0..) |r, i| if (r != i) return error.NotAPath;
        if (path.len == 0 or path.len > s.rows) return error.NotAPath;
        s.open = false;
        const m: u32 = @intCast(path.len);
        t.soft.keepTo(&s.soft, t.env.c, path[path.len - 1]);
        t.commitTaps(s, m);
        if (m == s.rows) return;
        const len = s.base + m;
        s.hist.shrinkRetainingCapacity(@intCast(len));
        for (s.kv.regions) |*r| kv.rewindCarry(r, t.env.c, s.base, m);
        s.tail.end = @intCast(len);
        s.tail.done = s.tail.end;
        t.stats.rewinds += 1;
    }

    /// The ring takes the first `m` rows of the slot's last window (its kept rows); rows not kept never land in it.
    pub fn commitTaps(t: *const Target, s: *Slot, m: u32) void {
        const tb = s.kv.taps orelse return;
        const w = tapWidth(t.env.c);
        for (0..m) |r| t.ringPut(s, s.base + r, tb.slice(u16, @as(usize, s.rows) * w)[r * w ..][0..w]);
    }

    /// Committed rows' taps [start, start + rows) from the ring, in order, in the prompt-taps buffer.
    fn history(ptr: *anyopaque, slot: u32, start: u64, rows: u32) ?iface.Taps {
        const t = self(ptr);
        if (slot >= t.slots.len) return null;
        // the rows land in the prompt-taps buffer a queued ingest may still read
        t.drainBehind() catch return null;
        const s = &t.slots[slot];
        const c = t.env.c;
        const w = tapWidth(c);
        const end: u64 = if (s.open) s.base else s.hist.items.len;
        const phys_start = s.physPos(start);
        if (w == 0 or s.after_prompt or rows == 0 or phys_start + rows > end or phys_start + ringRows(c) < end) return null;
        const out = s.ptaps.slice(u16, @as(usize, rows) * w);
        for (0..rows) |i| @memcpy(out[i * w ..][0..w], s.ring[((phys_start + i) % ringRows(c)) * w ..][0..w]);
        t.stats.history_rows += rows;
        return .{ .address = @intFromPtr(s.ptaps.contents()), .rows = rows, .stride = @intCast(w) };
    }

    fn taps(ptr: *anyopaque, slot: u32) iface.Taps {
        const t = self(ptr);
        const s = &t.slots[slot];
        const w: u32 = @intCast(tapWidth(t.env.c));
        if (s.after_prompt) return .{ .address = @intFromPtr(s.ptaps.contents()), .rows = s.ptaps_rows, .stride = w };
        const tb = s.kv.taps orelse return .{ .address = 0, .rows = 0, .stride = w };
        return .{ .address = @intFromPtr(tb.contents()), .rows = s.rows, .stride = w, .map = t.tree.map(slot) };
    }

    /// The request ended: its state is kept (the prompt cache) when every launch of it completed.
    fn release(ptr: *anyopaque, slot: u32) void {
        const t = self(ptr);
        if (t.front) |fs| return tail_target.release(t, fs, slot);
        if (slot >= t.slots.len) return;
        const s = &t.slots[slot];
        s.first_mask = &.{};
        defer s.prompt_rows_mode = false;
        if (s.filling) steps.abandon(t, s, slot);
        defer pooled.giveBack(t, slot);
        if (!s.live) return;
        t.tree.forget(slot);
        s.live = false;
        t.soft.finishPrompt(&s.soft, slot);
        if (s.open) t.commitTaps(s, s.rows);
        s.open = false;
        const is_soft_state = s.soft.had_soft_step or s.resumed_from_soft;
        const save_ok = t.cache.on() and !s.prompt_rows_mode and (!is_soft_state or s.soft.cfg.cacheTag() != 0);
        const save_tag = if (is_soft_state) t.slotAdapterTag(s) else t.baseAdapterTag(s);
        if (s.whole and save_ok) t.cache.save(t.env.c, &s.kv, s.hist.items, s.ring, null, save_tag) catch {};
    }

    /// The serial reference without lanes: the prompt, then one row a step, each drawn at its own position.
    pub fn serial(t: *Target, slot: u32, ids: []const u32, n: usize, smp: ?lanes.Sampling) ![]u32 {
        return launch_.serial(t, slot, ids, n, smp);
    }

    /// P18: Prefill (or reuse cached) `ids` on an idle slot and pack a cross-backend `SIQKV002` blob.
    pub fn exportSioqKv(t: *Target, gpa: Allocator, ids: []const u32, lora_active: bool, compact_fp8: bool) !host.api.KvXferExport {
        if (t.front != null or t.pr == null) return error.Unsupported;
        if (ids.len == 0 or ids.len >= t.opt.limit) return error.BadShape;
        const c = t.env.c;
        const slot_idx: u32 = blk: {
            for (t.slots, 0..) |*sl, i| {
                if (!sl.live and !sl.filling) break :blk @intCast(i);
            }
            return error.Busy;
        };
        const s = &t.slots[slot_idx];
        const prev_lora = s.lora_on;
        s.lora_on = if (t.env.lora) |la| (if (la.alias != null) lora_active else true) else false;
        const adapter_tag = t.baseAdapterTag(s);
        defer s.lora_on = prev_lora;

        const t0 = @import("prompt_prof.zig").now();
        const st = try t.startFrom(slot_idx, ids, true);
        defer {
            s.live = false;
            s.open = false;
            s.whole = false;
            s.hist.clearRetainingCapacity();
            pooled.giveBackAll(t, slot_idx);
        }
        const cache_hit = if (st.hit) |h| (h.exact and h.len == ids.len) else false;
        if (!cache_hit) {
            t.pr.?.run(t.promptEnvFor(s), &s.kv, &s.tail, s.hist.items) catch |e| return t.fail(e);
            if (t.cache.on() and !s.prompt_rows_mode) {
                const p = &t.pr.?;
                const all = p.logits(c);
                const logits = all[(p.head - 1) * @as(usize, c.vocab) ..][0..c.vocab];
                t.ringTaps(s, @intCast(ids.len));
                t.cache.save(c, &s.kv, s.hist.items, s.ring, logits, adapter_tag) catch {};
            }
        }
        const t_prefill = @import("prompt_prof.zig").now();

        var win_slices: [64][]const u8 = undefined;
        for (0..c.layers) |l| {
            const wb = s.kv.regions[l].window;
            win_slices[l] = wb.contents()[0..wb.length()];
        }
        var src_views: [8]host.sioq_kv_xfer.MetalSourceView = undefined;
        for (c.kv_sources.items(), 0..) |src_layer, si| {
            const r = &s.kv.regions[src_layer];
            const ratio = c.compressRatio(src_layer);
            const rows: usize = ids.len / ratio;
            src_views[si] = .{
                .layer = src_layer,
                .pool_bf16 = kv.poolBytes(r, rows * @as(usize, c.head_dim) * 2),
                .keys_fp4 = kv.keysBytes(r, rows * kv.index_key_bytes),
                .carry_metal = if (r.carry) |cb| cb.contents()[0..cb.length()] else &.{},
            };
        }
        const blob = try host.sioq_kv_xfer.packFromMetal(gpa, c, .{
            .windows = win_slices[0..c.layers],
            .window_slots = kv.windowSlots(c),
            .sources = src_views[0..c.kv_sources.len],
            .tokens = ids,
            .adapter_tag = adapter_tag,
            .compact_fp8 = compact_fp8,
        });
        const t_pack = @import("prompt_prof.zig").now();
        return .{
            .data = blob,
            .token_count = @intCast(ids.len),
            .prefill_ns = t_prefill - t0,
            .pack_ns = t_pack - t_prefill,
            .adapter_tag = adapter_tag,
            .cache_hit = cache_hit,
        };
    }
};
