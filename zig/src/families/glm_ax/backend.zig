//! GLM-5.3 (affine) behind the lane engine's backend: windows of the pending token and the MTP layer's drafts, a cache a stream.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;
const draft_cost = @import("draft_cost.zig");
const mtp_confidence = @import("mtp_confidence.zig");
const chain_adapter = @import("chain_adapter.zig");
const snapshot = @import("snapshot.zig");
const serial_span = @import("serial_span.zig");
const draw = @import("draw.zig").draw;

fn now() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

fn secs(a: i128, b: i128) f64 {
    return @as(f64, @floatFromInt(b - a)) / 1e9;
}

/// A backend call's start for the round profile: the gap since this stream's last call ended.
fn profStart(c: *st.Cache) i128 {
    const t = now();
    if (c.prof.last_end != 0) c.prof.gap += secs(c.prof.last_end, t);
    return t;
}
const be = lanes.backend;

/// The longest context a stream may take, the streams at once, and the bytes every stream's caches may hold.
pub const Options = struct { capacity: usize, streams: u32 = 4, budget: u64, prompt_rows: usize = st.prompt_rows };

/// One MTP layer can be chained up to the storage reserved for held tokens.
pub const max_drafts = 8;
const default_drafts = 3;

/// Keep the upstream three-draft default for ordinary callers.
fn depthCap() usize {
    const v = std.c.getenv("GLM_AX_DRAFT_DEPTH") orelse return default_drafts;
    const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return default_drafts;
    return @max(1, @min(n, max_drafts));
}

fn adaptiveChain() bool {
    return std.c.getenv("GLM_AX_ADAPTIVE_CHAIN") != null and confidenceFloor() != null;
}

fn confidenceFloor() ?f64 {
    const raw = std.c.getenv("GLM_AX_MTP_CONFIDENCE") orelse return null;
    const floor = std.fmt.parseFloat(f64, std.mem.span(raw)) catch return null;
    return if (floor >= 0 and floor <= 1) floor else null;
}

/// The prompt cache's room beside the streams: its kept states fit in `bytes`, never evicting `restoring`.
pub const Room = struct { ctx: *anyopaque, fit: *const fn (ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void };

pub const Metal = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    scratch: st.Scratch, // decode rounds
    prompt: st.Scratch, // prompt chunks
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    follow: ?mtl.ResidencySet.Follow = null,
    held: u64 = 0, // bytes the streams' caches hold
    room: ?Room = null, // the prompt cache, which takes what the streams leave of the budget
    ahead: fwd.Pending = .{}, // the next decode row of `ahead_stream`, encoded while the GPU ran the last one
    ahead_stream: ?*lanes.Stream = null,
    verify_ahead: usize = 0,
    verify_candidates: [20]fwd.Pending = @splat(.{}),
    verify_stream: ?*lanes.Stream = null,
    verify_greedy: bool = false,
    verify_sampled: bool = false,
    window_prices: [max_drafts + 1]lanes.config.Cost = undefined,
    priced_widths: usize = 0,
    mtp_ms: f64 = 0,
    cost_policy: u8 = 0,
    suffix_minimum: usize = 0,
    ngram_strength: f64 = 0,
    teach_draft: bool = false,
    draft_neighbors: u8 = 0,
    chain_blend: f32 = 0,
    confidence_table: ?*mtp_confidence.Table = null,
    draft_vocab: usize,
    tail_draft: bool = false,
    inspect_ready_pair: bool = false,
    tail_audit: bool = false,
    rescore_below: f64 = 0,
    use_prompt_vocab: bool,
    vocab_extra: usize = 0,
    vocab_seed: ?[]u32,
    // Immutable model data, constructed without access to a request or its cache.
    seed_projection: ?@import("draft_vocab.zig").Packed = null,
    seed_members: ?[]bool = null,

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        if (std.c.getenv("GLM_AX_SERIAL_SPAN_GUARD") != null) {
            std.log.info("glm_ax serial span guard enabled: topk={d} normal_splits={d} tuned={}", .{
                model.config.i_topk, st.attn_blocks, model.tune_sparse,
            });
        }
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        var scratch = try st.Scratch.init(model.device, &model.config, options.capacity, st.window_rows);
        errdefer scratch.deinit();
        const vocab: usize = model.config.vocab;
        const draft_vocab = if (std.c.getenv("GLM_AX_DRAFT_VOCAB")) |raw| blk: {
            const n = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
            if (n == 0 or n % 8 != 0 or n > vocab) return error.InvalidDraftVocabulary;
            std.log.info("glm_ax: restricted draft output to {d} of {d} vocabulary rows", .{ n, vocab });
            break :blk n;
        } else vocab;
        const seed = if (std.c.getenv("GLM_AX_DRAFT_ID_FILE")) |path|
            try @import("draft_vocab.zig").readSeed(gpa, path, draft_vocab, vocab)
        else
            null;
        errdefer if (seed) |ids| gpa.free(ids);
        if (seed) |ids| std.log.info("glm_ax: loaded {d} library-ranked draft IDs", .{ids.len});
        var cost_policy: u8 = 0;
        if (std.c.getenv("GLM_AX_DRAFT_COST_POLICY")) |raw| {
            cost_policy = try std.fmt.parseInt(u8, std.mem.span(raw), 10);
            if ((cost_policy < 1 or cost_policy > 6) or !adaptiveChain() or (confidenceFloor() orelse return error.InvalidDraftCostPolicy) != 0 or std.c.getenv("GLM_AX_PRICE_WINDOWS") == null) return error.InvalidDraftCostPolicy;
        }
        const inspect_ready_pair = std.c.getenv("GLM_AX_INSPECT_READY_PAIR") != null;
        if (inspect_ready_pair and (model.device_draft != 3 or cost_policy != 3)) return error.InvalidReadyPairPolicy;
        const suffix_minimum = if (std.c.getenv("GLM_AX_DRAFT_SUFFIX")) |raw| try std.fmt.parseInt(usize, std.mem.span(raw), 10) else 0;
        const rescore_below = if (std.c.getenv("GLM_AX_RESCORE_BELOW")) |raw| try std.fmt.parseFloat(f64, std.mem.span(raw)) else 0;
        if (!(rescore_below >= 0 and rescore_below <= 1) or (rescore_below > 0 and
            (cost_policy < 2 or draft_vocab == vocab or suffix_minimum != 0 or std.c.getenv("GLM_AX_FAST_CONFIDENCE") == null)))
            return error.InvalidDraftRescore;
        if (suffix_minimum != 0 and (cost_policy != 2 or suffix_minimum < 3 or suffix_minimum > 24)) return error.InvalidDraftSuffix;
        const neighbors = if (std.c.getenv("GLM_AX_DRAFT_NEIGHBORS")) |raw| try std.fmt.parseInt(u8, std.mem.span(raw), 10) else 0;
        if (neighbors > 2) return error.InvalidDraftNeighbors;
        if (neighbors != 0 and (cost_policy != 2 or draft_vocab != vocab or suffix_minimum != 0 or model.config.hidden != 6144)) return error.InvalidDraftNeighbors;
        const ngram_strength = if (std.c.getenv("GLM_AX_DRAFT_NGRAM")) |raw| try std.fmt.parseFloat(f64, std.mem.span(raw)) else 0;
        if (!(ngram_strength >= 0 and ngram_strength <= 1) or (ngram_strength > 0 and
            (cost_policy < 2 or model.device_draft != 0 or suffix_minimum != 0 or neighbors != 0 or
                draft_vocab != vocab or std.c.getenv("GLM_AX_PROMPT_VOCAB") != null))) return error.InvalidNgramDraft;
        const teach_draft = std.c.getenv("GLM_AX_TEACH_DRAFT") != null;
        if (teach_draft and (cost_policy < 2 or model.device_draft != 0 or suffix_minimum != 0 or
            neighbors != 0 or ngram_strength != 0 or draft_vocab != vocab or std.c.getenv("GLM_AX_PROMPT_VOCAB") != null)) return error.InvalidDraftTeacher;
        const blend = if (std.c.getenv("GLM_AX_CHAIN_BLEND")) |raw| try std.fmt.parseFloat(f32, std.mem.span(raw)) else 0;
        if (!(blend >= 0 and blend <= 1) or (blend > 0 and model.config.hidden != chain_adapter.width)) return error.InvalidChainBlend;
        if (model.device_draft != 0 and (cost_policy < 2 or blend != 0 or
            neighbors != 0 or suffix_minimum != 0 or rescore_below != 0 or
            (vocab + 511) / 512 * 12 > st.window_rows * model.config.experts * 4)) return error.InvalidDeviceDraft;
        const confidence_table = if (std.c.getenv("GLM_AX_FAST_CONFIDENCE") != null) allocated: {
            const table = try gpa.create(mtp_confidence.Table);
            mtp_confidence.init(table);
            break :allocated table;
        } else null;
        errdefer if (confidence_table) |table| gpa.destroy(table);
        const verify_ahead = if (std.c.getenv("GLM_AX_VERIFY_AHEAD")) |raw| try std.fmt.parseInt(usize, std.mem.span(raw), 10) else 0;
        if (verify_ahead > 2 or (verify_ahead != 0 and options.streams != 1)) return error.InvalidVerifyAhead;
        if (std.c.getenv("GLM_AX_MTP_TAIL_AUDIT") != null and
            (std.c.getenv("GLM_AX_MTP_TAIL") == null or model.device_draft != 0 or draft_vocab != vocab)) return error.InvalidTailAudit;
        const vocab_extra = if (std.c.getenv("GLM_AX_VOCAB_EXTRA")) |raw| try std.fmt.parseInt(usize, std.mem.span(raw), 10) else 0;
        if (vocab_extra > 4096 or vocab_extra % 8 != 0 or (vocab_extra > 0 and
            (std.c.getenv("GLM_AX_PROMPT_VOCAB") == null or draft_vocab >= vocab or rescore_below > 0 or suffix_minimum != 0 or options.streams != 1))) return error.InvalidDynamicVocabulary;
        out.* = .{ .teach_draft = teach_draft, .ngram_strength = ngram_strength, .verify_ahead = verify_ahead, .draft_neighbors = neighbors, .suffix_minimum = suffix_minimum, .confidence_table = confidence_table, .cost_policy = cost_policy, .chain_blend = blend, .vocab_seed = seed, .use_prompt_vocab = std.c.getenv("GLM_AX_PROMPT_VOCAB") != null, .draft_vocab = draft_vocab, .gpa = gpa, .model = model, .options = options, .scratch = scratch, .prompt = try st.Scratch.init(model.device, &model.config, options.capacity, options.prompt_rows) };
        errdefer out.prompt.deinit();
        if (out.use_prompt_vocab and seed != null and draft_vocab % 8 == 0 and vocab_extra == 0 and std.c.getenv("GLM_AX_STATIC_SEED_PROJECTION") != null) {
            const head = model.weights.head orelse return error.GlmHasNoHead;
            const head_tail = model.weights.head_hi4;
            const total_v = head.n + (if (head_tail) |t| t.n else 0);
            const limit = @import("draft_vocab.zig").Packed.reserveBytes(head, head_tail, draft_vocab, 0);
            if (limit + total_v > out.options.budget) return error.GlmCachesFull;
            const members = try gpa.alloc(bool, total_v);
            errdefer gpa.free(members);
            @memset(members, false);
            for (seed.?) |id| members[id] = true;
            const immutable = try @import("draft_vocab.zig").Packed.init(gpa, model.device, head, head_tail, draft_vocab, seed, &.{}, 0);
            out.seed_projection = immutable;
            out.seed_members = members;
            out.options.budget -= immutable.storage.length() + members.len;
        }
        out.vocab_extra = vocab_extra;
        out.rescore_below = rescore_below;
        out.tail_draft = std.c.getenv("GLM_AX_MTP_TAIL") != null;
        out.inspect_ready_pair = inspect_ready_pair;
        out.tail_audit = std.c.getenv("GLM_AX_MTP_TAIL_AUDIT") != null;
        return out;
    }

    pub fn deinit(self: *Metal) void {
        self.dropVerifyCandidates();
        self.setResident(null);
        var it = self.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            self.gpa.destroy(cache.*);
        }
        self.caches.deinit(self.gpa);
        self.scratch.deinit();
        self.prompt.deinit();
        if (self.seed_projection) |v| v.storage.deinit();
        if (self.seed_members) |members| self.gpa.free(members);
        if (self.vocab_seed) |ids| self.gpa.free(ids);
        if (self.confidence_table) |table| self.gpa.destroy(table);
        self.gpa.destroy(self);
    }

    pub fn setResident(self: *Metal, hook: ?mtl.ResidencySet.Follow) void {
        if (self.follow) |f| {
            mtl.resident.fields.apply(&self.scratch, f, false);
            mtl.resident.fields.apply(&self.prompt, f, false);
            if (self.seed_projection) |v| f.leave(f.ctx, v.storage);
        }
        self.follow = hook;
        if (hook) |f| {
            mtl.resident.fields.apply(&self.scratch, f, true);
            mtl.resident.fields.apply(&self.prompt, f, true);
            if (self.seed_projection) |v| f.join(f.ctx, v.storage);
        }
        var it = self.caches.valueIterator();
        while (it.next()) |cache| cache.*.setResident(hook);
    }

    pub fn createCache(self: *Metal, capacity: usize) !*st.Cache {
        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try st.Cache.init(self.model.device, &self.model.config, capacity);
        cache.setResident(self.follow);
        return cache;
    }

    pub fn facts(self: *const Metal) lanes.Model {
        // rows are independent in every kernel of a decode window, so any width to 16 gives one-row steps' bits
        const mtp = self.model.config.mtp > 0;
        const floor = if (mtp) confidenceFloor() else null;
        const first_copy: u32 = if (std.c.getenv("GLM_AX_FIRST_COPY_ROWS")) |raw|
            @min(st.window_rows, std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0)
        else
            0;
        const copies = std.c.getenv("GLM_AX_DISABLE_COPY") == null;
        return .{ .exact_width = st.window_rows, .first_copy_rows = first_copy, .copy_drafts = copies, .copy_guard = std.c.getenv("GLM_AX_PRICE_COPIES") != null, .mtp = mtp, .speculate = mtp, .speculate_early = false, .drafts = if (mtp) @intCast(depthCap()) else 1, .max_streams = self.options.streams, .streams_exact = true, .draft_confidence = floor, .draft_probabilities = floor != null, .floor_rates = floor != null and !adaptiveChain(), .window_costs = self.window_prices[0..self.priced_widths], .mtp_step_ms = self.mtp_ms };
    }

    pub fn backend(self: *Metal) be.Backend {
        return .{ .ptr = self, .variable_draft_depth = adaptiveChain(), .vtable = &.{ .prefill = prefillFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .first_row = firstRowFn, .held = heldFn, .probabilities = chancesFn, .prepare_features = prepareFn, .features = featuresFn } };
    }

    fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    fn prepareFn(ptr: *anyopaque, layers: []const u32) !void {
        const self = cast(ptr);
        if (self.verify_ahead != 0 or !self.model.df_loaded) return error.InvalidExternalDraftMode;
        try self.model.setTaps(layers);
    }

    fn tapBytes(self: *const Metal) usize {
        return @as(usize, self.model.config.hidden) * self.model.taps * 2;
    }

    fn featuresFn(ptr: *anyopaque, stream: *lanes.Stream, layers: []const u32, start: u64, count: u32) !be.Features {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        const storage = cache.taps orelse return error.UnpreparedGlmTaps;
        if (layers.len != self.model.taps or count == 0 or start + count > cache.len) return error.GlmTapsNotHeld;
        const bytes = self.tapBytes();
        return .{ .buffer = @intFromPtr(storage.id), .offset = start * bytes, .rows = count, .row_bytes = @intCast(bytes), .space = .device, .dtype = .bf16 };
    }

    fn cacheOf(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        return self.caches.get(stream) orelse error.UnknownGlmStream;
    }

    fn logits(self: *Metal, cache: *st.Cache) []const u16 {
        return cache.logits.slice(u16, self.model.config.vocab);
    }

    /// Run `ids` at the cache's end, MTP absorbing rows with a known next; a stream's pass keeps at its marks.
    fn sha(bytes: []const u8) [64]u8 {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
        return std.fmt.bytesToHex(digest, .lower);
    }

    /// Copy only rows written by this chunk. MTP has one fewer key on the final chunk.
    fn checkChunkCache(self: *Metal, cache: *st.Cache, start: usize, n: usize, mtp_rows: usize) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const count = self.model.weights.main + @as(usize, @intFromBool(mtp_rows != 0));
        const bytes = try self.model.device.buffer(count * n * (st.key_bytes + st.indexBytes()), mtl.ResourceOptions.shared);
        defer bytes.deinit();
        const cb = self.model.queue.commandBuffer();
        const enc = cb.blit();
        var off: usize = 0;
        for (0..count) |layer| {
            const rows = if (layer == self.model.weights.main) mtp_rows else n;
            const len = rows * st.key_bytes;
            enc.copy(cache.kv, cache.keys(layer) + start * st.key_bytes, bytes, off, len);
            off += len;
            if (self.model.config.full.isSet(layer)) {
                const idx_len = rows * st.indexBytes();
                enc.copy(cache.index, cache.indexKeys(layer) + start * st.indexBytes(), bytes, off, idx_len);
                off += idx_len;
            }
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.PromptCacheReadFailed;
        std.log.info("prompt_cache rows={d} mtp_rows={d} bytes={d} sha256={s}", .{ n, mtp_rows, off, sha(bytes.slice(u8, off)) });
    }

    // Compare the same logical rows even when the candidate changes the physical chunk.
    fn auditEnd(start: usize, end: usize) usize {
        for ([_]usize{ 2048, 4094, 4096 }) |cut| if (start < cut and cut < end) return cut;
        return end;
    }

    fn feed(self: *Metal, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream) !void {
        const c = &self.model.config;
        const base = cache.len;
        const profile = stream != null and std.c.getenv("GLM_AX_PROMPT_PHASES") != null;
        const audit = stream != null and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null;
        const keys_only = stream != null and std.c.getenv("GLM_AX_PROMPT_MTP_KEYS_ONLY") != null;
        const prompt_experts: fwd.PromptExperts = if (stream == null) .control else if (std.c.getenv("GLM_AX_PROMPT_SORT_FUSED") != null) .sorted_fused else if (std.c.getenv("GLM_AX_PROMPT_FUSED") != null) .fused else .control;
        var ready_at: ?usize = null;
        var at: usize = 0;
        while (at < ids.len) {
            var end = @min(ids.len, at + self.options.prompt_rows);
            if (stream) |sm| {
                if (sm.isCancelled()) return error.Cancelled;
                for (sm.chunks) |x| if (x > base + at and x < base + end) {
                    end = x - base;
                };
                for (sm.reuse.marks) |x| if (x > base + at and x < base + end) {
                    end = x - base;
                };
            }
            const s = if (end - at > st.window_rows) &self.prompt else &self.scratch;
            const n = end - at;
            if (stream != null and std.c.getenv("GLM_AX_PROMPT_CHUNK_LOG") != null)
                std.log.info("prefill_chunk start={d} rows={d} partial={}", .{ base + at, n, fwd.partialPromptRows(s, n) });
            const trace = std.c.getenv("GLM_AX_TRACE") != null;
            var t0: std.c.timespec = undefined;
            if (trace) _ = std.c.clock_gettime(.MONOTONIC, &t0);
            const stages = stream != null and n > st.window_rows and std.c.getenv("GLM_AX_PROMPT_LAYER_TIMING") != null;
            const samples = if (stages) try mtl.counters.SampleBuffer.init(self.model.device, 2 * fwd.PromptTiming.capacity) else null;
            defer if (samples) |sb| sb.deinit();
            const pass = if (stages) try mtl.counters.ComputePass.initWithDispatch(.concurrent) else null;
            defer if (pass) |v| v.deinit();
            var timing: fwd.PromptTiming = undefined;
            if (stages) timing = .{ .samples = samples.?, .pass = pass.? };
            const before = if (stages) mtl.counters.sampleClocks(self.model.device) else undefined;
            const begin = if (profile) now() else 0;
            const tail_start = (at == 0 and cache.len == 0) or
                (std.c.getenv("GLM_AX_HISTORY_PAIRED_TAIL") != null and cache.len == base + at);
            var pair_tail = std.c.getenv("GLM_AX_PROMPT_PAIRED_TAIL") != null and !stages and tail_start and
                (n == 4094 or fwd.partialPromptRows(s, n)) and ids.len - end == 2 and cache.taps == null and keys_only;
            if (stream) |sm| {
                if (sm.reuse.hook != null) pair_tail = false;
                for (sm.chunks) |mark| if (mark > base + end and mark < base + ids.len) {
                    pair_tail = false;
                };
                for (sm.reuse.marks) |mark| if (mark > base + end and mark < base + ids.len) {
                    pair_tail = false;
                };
            } else pair_tail = false;
            if (pair_tail) {
                ready_at = end;
                if (audit) std.log.info("prompt_paired_bulk rows={d} tail_rows={d}", .{ n, ids.len - end });
            }
            const joined_keys = pair_tail and c.mtp > 0 and self.chain_blend == 0 and
                cache.chain_adapter == null and cache.neighbors == null and
                std.c.getenv("GLM_AX_PROMPT_JOIN_SUCCESSORS") != null;
            if (audit and joined_keys) std.log.info("prompt_joined_successors rows={d}", .{n});
            try fwd.run(self.model, s, cache, ids[at..end], .{ .hidden = .{ .buf = s.hid }, .prompt_experts = prompt_experts, .prompt_mtp_successors = if (joined_keys) ids[at + 1 .. end + 1] else null, .prompt_tail = if (pair_tail) .{ .scratch = &self.scratch, .ids = ids[end..] } else null, .tail_layers_ready = ready_at == at, .prompt_timing = if (stages) &timing else null });
            const target_end = if (profile) now() else 0;
            if (stages) {
                const after = mtl.counters.sampleClocks(self.model.device);
                if (after.gpu <= before.gpu or after.cpu <= before.cpu) return error.InvalidPromptClock;
                try timing.report(@as(f64, @floatFromInt(after.cpu - before.cpu)) / @as(f64, @floatFromInt(after.gpu - before.gpu)) * 1e-6);
            }
            if (audit) {
                var lo = cache.len;
                while (lo < cache.len + n) {
                    const hi = auditEnd(lo, cache.len + n);
                    const hidden = s.hid.slice(u8, n * c.hidden * 2);
                    std.log.info("prompt_hidden start={d} rows={d} sha256={s}", .{ lo, hi - lo, sha(hidden[(lo - cache.len) * c.hidden * 2 .. (hi - cache.len) * c.hidden * 2]) });
                    lo = hi;
                }
            }
            if (trace) {
                var t1: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.MONOTONIC, &t1);
                std.log.info("glm_ax trace: prompt rows {d}..{d} ({d}) in {d:.1} ms", .{ cache.len, cache.len + (end - at), end - at, @as(f64, @floatFromInt((t1.sec - t0.sec) * 1_000_000_000 + (t1.nsec - t0.nsec))) / 1e6 });
            }
            const start = cache.len;
            cache.len += n;
            const last: [*]const u8 = s.hid.contents() + (n - 1) * c.hidden * 2;
            @memcpy(cache.hidden.contents()[0 .. c.hidden * 2], last[0 .. c.hidden * 2]);
            const known = if (end < ids.len) n else n - 1; // rows whose next token is in ids
            const mtp_begin = if (profile) now() else 0;
            const has_mtp = c.mtp > 0 and cache.taps == null and known > 0;
            if (has_mtp) {
                if (self.chain_blend > 0 and stream != null and cache.chain_adapter == null)
                    cache.chain_adapter = try chain_adapter.Adapter.create(self.gpa, self.chain_blend);
                const saved = if (cache.chain_adapter) |adapter| try adapter.capture(s.hid.slice(u16, n * c.hidden), n) else null;
                defer if (saved) |teacher| self.gpa.free(teacher);
                const successors = ids[at + 1 .. at + 1 + known];
                if (keys_only and cache.chain_adapter == null and cache.neighbors == null) {
                    if (!joined_keys) try fwd.mtpPromptKeys(self.model, s, cache, .{ .buf = s.hid }, successors, start);
                } else {
                    try fwd.mtp(self.model, s, cache, .{ .buf = s.hid }, successors, start, self.draft_vocab);
                }
                if (cache.neighbors) |memory| {
                    const features = @import("draft_neighbors.zig");
                    const hidden = s.hid.slice(u16, known * c.hidden);
                    const labeled = @min(known, (ids.len - at) -| 2);
                    for (0..labeled) |j| {
                        memory.store(features.signature(hidden[j * c.hidden ..][0..c.hidden]), ids[at + j + 1], ids[at + j + 2]);
                    }
                }
                if (saved) |teacher| cache.chain_adapter.?.train(teacher, s.hid.slice(u16, known * c.hidden));
            }
            if (profile) std.log.info("prompt_phase start={d} rows={d} target_s={d:.7} mtp_s={d:.7} keys_only={any}", .{
                start, n, secs(begin, target_end), if (has_mtp) secs(mtp_begin, now()) else 0, keys_only and has_mtp and cache.chain_adapter == null and cache.neighbors == null,
            });
            if (audit) {
                var lo = start;
                while (lo < start + n) {
                    const hi = auditEnd(lo, start + n);
                    try self.checkChunkCache(cache, lo, hi - lo, if (has_mtp) @min(hi - lo, (start + known) -| lo) else 0);
                    lo = hi;
                }
            }
            if (stream) |sm| lanes.prefill_widths.completed(self.gpa, sm, end - at);
            at = end;
            if (stream) |sm| if (std.mem.indexOfScalar(u32, sm.reuse.marks, @intCast(cache.len)) != null) if (sm.reuse.hook) |k| k.at(k.ptr, sm, @intCast(cache.len));
        }
    }

    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const self = cast(ptr);
        self.dropAhead();
        const profile = std.c.getenv("GLM_AX_PROMPT_PHASES") != null;
        const begin = if (profile) now() else 0;
        const ids = stream.prompt();
        if (ids.len == 0 or ids.len + stream.max_new > self.options.capacity or self.caches.contains(stream)) return error.InvalidGlmPrompt;
        const capacity = ids.len + stream.max_new + 1;
        const pack = @import("draft_vocab.zig").Packed;
        const can_borrow = known: {
            const members = self.seed_members orelse break :known false;
            for (ids) |id| if (id >= members.len or !members[id]) break :known false;
            break :known true;
        };
        const reserve = if (self.use_prompt_vocab and !can_borrow) pack.reserveBytes(self.model.weights.head orelse return error.GlmHasNoHead, self.model.weights.head_hi4, self.draft_vocab, self.vocab_extra) else 0;
        const need = st.cacheBytes(&self.model.config, capacity) + reserve + capacity * self.tapBytes();
        if (self.held + need > self.options.budget) {
            std.log.warn("glm_ax: a {d}-token stream needs {d:.1} GiB of caches; {d:.1} of {d:.1} GiB are held", .{ capacity, gib(need), gib(self.held), gib(self.options.budget) });
            return error.GlmCachesFull;
        }
        self.held += need;
        errdefer { // as releaseFn: the bytes back and the prompt cache's room fitted to them (it was fitted short below)
            self.held -= need;
            if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, null, &.{});
        }
        if (stream.reuse.saved) |saved| { // a state the stream cannot hold beside its caches: freed now, no restore
            const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
            if (self.held + snap.bytes > self.options.budget) snap.free();
        }
        // kept states give way first
        if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, stream.reuse.saved, ids);
        const cache = try self.createCache(capacity);
        errdefer self.gpa.destroy(cache);
        errdefer cache.deinit();
        if (self.model.taps != 0) {
            const buffer = try self.model.device.buffer(capacity * self.tapBytes(), mtl.ResourceOptions.private);
            cache.taps = buffer;
            if (cache.follow) |hook| hook.join(hook.ctx, buffer);
        }
        if (self.draft_neighbors != 0) {
            const memory = try self.gpa.create(@import("draft_neighbors.zig").Memory);
            memory.* = .{ .allocator = self.gpa, .wide = self.draft_neighbors == 2 };
            cache.neighbors = memory;
        }
        if (self.teach_draft) cache.teacher = try @import("draft_teacher.zig").Teacher.init(self.gpa, self.model.config.vocab);
        try self.caches.put(self.gpa, stream, cache); // a mark's save finds it there
        errdefer _ = self.caches.remove(stream);
        const pack_begin = if (profile) now() else 0;
        if (self.use_prompt_vocab) {
            const v = if (can_borrow) borrowed: {
                var immutable = self.seed_projection.?;
                immutable.owns_storage = false;
                break :borrowed immutable;
            } else try pack.init(self.gpa, self.model.device, self.model.weights.head.?, self.model.weights.head_hi4, self.draft_vocab, self.vocab_seed, ids, self.vocab_extra);
            cache.prompt_vocab = v;
            cache.vocab_reserve = reserve;
            if (v.owns_storage) if (cache.follow) |f| f.join(f.ctx, v.storage);
            std.log.info("glm_ax: packed {d} original vocabulary rows for this prompt", .{v.ids.len});
        }
        const pack_end = if (profile) now() else 0;
        stream.cached = 0;
        if (stream.reuse.saved) |saved| { // a kept state of this prompt's prefix: the pass starts there
            const snap: *const snapshot.Snap = @ptrCast(@alignCast(saved));
            if (snap.at < ids.len) {
                if (snapshot.restore(self.model.queue, &self.model.config, snap, cache)) stream.cached = snap.at else |_| stream.reuse_failed = true;
            } else stream.reuse_failed = true;
        }
        const feed_begin = if (profile) now() else 0;
        try self.feed(cache, ids[cache.len..], stream);
        if (profile) {
            const end = now();
            std.log.info("prompt_request rows={d} begin_ns={d} end_ns={d} setup_s={d:.7} vocab_s={d:.7} feed_s={d:.7}", .{
                ids.len, begin, end, secs(begin, pack_begin) + secs(pack_end, feed_begin), secs(pack_begin, pack_end), secs(feed_begin, end),
            });
        }
    }

    /// Price a short verifier window on real GLM-generated continuations at a 4K offset.
    fn warmCodeWindows(self: *Metal, text: []const u8) !void {
        var prompt_ids: [4096]u32 = undefined;
        var numbers = std.mem.tokenizeScalar(u8, text, ',');
        for (&prompt_ids) |*id| {
            id.* = try std.fmt.parseInt(u32, numbers.next() orelse return error.ShortPricingPrompt, 10);
            if (id.* >= self.model.config.vocab) return error.InvalidGlmToken;
        }
        if (numbers.next() != null or self.options.capacity < 4160) return error.InvalidPricingPrompt;
        if (self.model.config.mtp == 0 or std.c.getenv("GLM_AX_PRICE_WINDOWS") == null) return error.InvalidPricingMode;
        var cache = try st.Cache.init(self.model.device, &self.model.config, 4160);
        defer cache.deinit();
        try self.feed(&cache, &prompt_ids, null);
        var continuation: [48]u32 = undefined;
        for (&continuation) |*id| {
            const scores = cache.logits.slice(u16, self.model.config.vocab);
            var highest: f32 = -std.math.inf(f32);
            id.* = 0;
            for (scores, 0..) |bits, j| {
                const v: f32 = @bitCast(@as(u32, bits) << 16);
                if (v > highest) {
                    highest = v;
                    id.* = @intCast(j);
                }
            }
            try fwd.mtp(self.model, &self.scratch, &cache, .{ .buf = cache.hidden }, &.{id.*}, cache.len - 1, self.draft_vocab);
            try fwd.run(self.model, &self.scratch, &cache, &.{id.*}, .{ .hidden = .{ .buf = cache.hidden } });
            cache.len += 1;
        }
        self.priced_widths = depthCap() + 1;
        var wall: [max_drafts + 1][5]f64 = undefined;
        var draft: [5]f64 = undefined;
        for (0..6) |trial| {
            const at = 7 * trial;
            cache.len = prompt_ids.len + at;
            for (0..self.priced_widths) |j| {
                const index = (j + trial) % self.priced_widths;
                const width = index + 1;
                const start = now();
                try fwd.run(self.model, &self.scratch, &cache, continuation[at..][0..width], .{ .all = true, .hidden = .{ .buf = cache.hidden } });
                if (trial > 0) wall[index][trial - 1] = 1000 * secs(start, now());
            }
            // Restore the exact anchor and use its real hidden state for the MTP price.
            try fwd.run(self.model, &self.scratch, &cache, continuation[at..][0..1], .{ .hidden = .{ .buf = cache.hidden } });
            const start = now();
            try fwd.mtp(self.model, &self.scratch, &cache, .{ .buf = cache.hidden }, continuation[at + 1 ..][0..1], cache.len, self.draft_vocab);
            if (trial > 0) draft[trial - 1] = 1000 * secs(start, now());
            // Replace the measured window with serial KV entries for the next anchor.
            if (trial < 5) {
                for (continuation[at .. at + 7]) |id| {
                    try fwd.run(self.model, &self.scratch, &cache, &.{id}, .{});
                    cache.len += 1;
                }
            }
        }
        var previous: f64 = 0;
        for (self.window_prices[0..self.priced_widths], 0..) |*price, i| {
            std.mem.sort(f64, &wall[i], {}, std.sort.asc(f64));
            previous = @max(previous, wall[i][2]);
            price.* = .{ .width = @intCast(i + 1), .ms = previous };
            std.log.info("glm_ax: calibrated {d} verifier rows at {d:.2} ms (4K code)", .{ i + 1, previous });
        }
        std.mem.sort(f64, &draft, {}, std.sort.asc(f64));
        self.mtp_ms = draft[2];
        std.log.info("glm_ax: calibrated MTP step at {d:.2} ms (4K code)", .{self.mtp_ms});
    }

    /// A prompt chunk, a decode row, the MTP layers and the tower once: the first request skips the GPU's first touch.
    pub fn warm(self: *Metal) !void {
        if (std.c.getenv("GLM_AX_CODE_PRICING_IDS")) |raw| return self.warmCodeWindows(std.mem.span(raw));
        const c = &self.model.config;
        var cache = try st.Cache.init(self.model.device, c, st.prompt_rows + st.window_rows + 2);
        defer cache.deinit();
        var ids: [st.prompt_rows]u32 = undefined;
        for (&ids, 0..) |*t, i| t.* = @intCast(1000 + i * 37 % 20000);
        try self.feed(&cache, &ids, null);
        try fwd.run(self.model, &self.scratch, &cache, &.{ids[0]}, .{ .all = true, .hidden = .{ .buf = cache.hidden } });
        if (c.mtp > 0 and std.c.getenv("GLM_AX_PRICE_WINDOWS") != null) {
            self.priced_widths = depthCap() + 1;
            // Every trial starts at the same cache offset. Vary the tokens to
            // exercise different expert routes, and leave the warm cache local.
            var previous: f64 = 0;
            for (self.window_prices[0..self.priced_widths], 1..) |*price, width| {
                var total: f64 = 0;
                for (0..3) |trial| {
                    const at = trial * 127;
                    const start = now();
                    try fwd.run(self.model, &self.scratch, &cache, ids[at..][0..width], .{ .all = true, .hidden = .{ .buf = cache.hidden } });
                    if (trial != 0) total += secs(start, now()) * 1000;
                }
                previous = @max(previous, total / 2);
                price.* = .{ .width = @intCast(width), .ms = previous };
                std.log.info("glm_ax: calibrated {d} verifier rows at {d:.2} ms", .{ width, previous });
            }
            for (0..3) |trial| {
                const start = now();
                try fwd.mtp(self.model, &self.scratch, &cache, .{ .buf = cache.hidden }, ids[trial..][0..1], cache.len, self.draft_vocab);
                if (trial != 0) self.mtp_ms += 500 * secs(start, now());
            }
            std.log.info("glm_ax: calibrated MTP step at {d:.2} ms", .{self.mtp_ms});
        }
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len) return error.InvalidGlmPosition;
        return try draw(self.gpa, self.logits(cache), stream.sampling, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len) return error.InvalidGlmPosition;
        return try draw(self.gpa, self.logits(cache), stream.sampling, position, mask);
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, f: be.Feed, position: u64) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len + 1) return error.InvalidGlmPosition;
        const token: u32 = switch (f) {
            .value => |v| v,
            .handle => |h| @intCast(h),
        };
        if (token >= self.model.config.vocab) return error.InvalidGlmToken;
        // this step: encoded ahead by the last call when it was this stream's next row, else encoded now
        var cur: fwd.Pending = .{};
        if (self.ahead.live and self.ahead_stream == stream and self.ahead.start == cache.len and !self.ahead.all) {
            cur = self.ahead;
            self.ahead = .{};
        } else {
            self.dropAhead();
            try fwd.run(self.model, &self.scratch, cache, &.{token}, .{ .hidden = .{ .buf = cache.hidden }, .pending = &cur });
        }
        cur.commit(&.{token});
        // the next row encoded while the GPU runs this one: its own ids and rows table, committed by the next call
        if (cache.len + 2 <= cache.capacity and std.c.getenv("GLM_AX_NO_AHEAD") == null) {
            self.scratch.flip();
            fwd.run(self.model, &self.scratch, cache, &.{0}, .{ .hidden = .{ .buf = cache.hidden }, .pending = &self.ahead, .start = cache.len + 1 }) catch self.dropAhead();
            self.ahead_stream = stream;
        }
        try cur.wait();
        cache.len += 1;
        return try draw(self.gpa, self.logits(cache), stream.sampling, position, &.{});
    }

    /// One plain decode row through verify: the row encoded ahead by the last round when it is this stream's next,
    /// committed with the pending token; the following row encoded while the GPU runs it.
    fn verifyOne(self: *Metal, w: be.Window, o: be.Verified) !void {
        const c = &self.model.config;
        const words = (c.vocab + 31) / 32;
        if (o.sampled.len != 1 or o.drafts.len != 0) return error.UnsupportedGlmWindow;
        const cache = try self.cacheOf(w.stream);
        if (w.positions[0] != cache.len + 1) return error.InvalidGlmPosition;
        if (w.pending >= c.vocab) return error.InvalidGlmToken;
        const t_start = profStart(cache);
        var cur: fwd.Pending = .{};
        if (self.ahead.live and self.ahead_stream == w.stream and self.ahead.start == cache.len and self.ahead.all) {
            cur = self.ahead;
            self.ahead = .{};
        } else {
            self.dropAhead();
            try fwd.run(self.model, &self.scratch, cache, &.{w.pending}, .{ .all = true, .hidden = .{ .buf = cache.hidden }, .pending = &cur });
        }
        cur.commit(&.{w.pending});
        if (cache.len + 2 <= cache.capacity and std.c.getenv("GLM_AX_NO_AHEAD") == null) {
            self.scratch.flip();
            fwd.run(self.model, &self.scratch, cache, &.{0}, .{ .all = true, .hidden = .{ .buf = cache.hidden }, .pending = &self.ahead, .start = cache.len + 1 }) catch self.dropAhead();
            self.ahead_stream = w.stream;
        }
        try cur.wait();
        cache.len += 1;
        cache.nheld = 0;
        cache.prof.verify += 1;
        cache.prof.verify_gpu += cur.gpu;
        defer {
            cache.prof.last_end = now();
            cache.prof.verify_wall += secs(t_start, cache.prof.last_end);
        }
        const l = self.scratch.logits_all.slice(u16, c.vocab);
        const mask = if (w.masks.len >= words) w.masks[0..words] else &.{};
        o.sampled[0] = try draw(self.gpa, l, w.stream.sampling, w.positions[0], mask);
        if (self.cost_policy == 4) {
            self.observeVerifier(cache, 1, cur.gpu);
            if (cache.declined) |d| {
                if (d.start + 1 == cache.len and d.pending == w.pending) {
                    const hit = d.guess == o.sampled[0];
                    cache.draft_history.label(0, d.p, hit);
                    cache.plain_labeled += 1;
                    cache.plain_hits += @intFromBool(hit);
                }
                cache.declined = null;
            }
        }
        if (o.rows.len == 1) o.rows[0] = row(l, o.sampled[0], w.stream.logprobs orelse 0);
        if (std.c.getenv("GLM_AX_WINDOW_TRACE") != null) traceWindow(cache.len - 1, &.{w.pending}, o.sampled, cur.gpu);
        @memcpy(cache.logits.slice(u16, c.vocab), l);
    }

    /// Give up the step encoded ahead (another call is about to use the scratch or the stream's cache).
    fn dropAhead(self: *Metal) void {
        self.ahead.drop();
        self.ahead_stream = null;
    }

    fn firstRowFn(ptr: *anyopaque, stream: *lanes.Stream) !lanes.LogprobRow {
        const self = cast(ptr);
        const l = self.logits(try self.cacheOf(stream));
        return row(l, @intCast(argmax(l)), stream.logprobs orelse 0);
    }

    fn readFn(ptr: *anyopaque, handle: u64) !u32 {
        if (handle >= cast(ptr).model.config.vocab) return error.InvalidGlmToken;
        return @intCast(handle);
    }

    fn traceWindow(start: usize, ids: []const u32, picks: []const u32, gpu: f64) void {
        std.log.info("glm_window start={d} gpu={d:.7} ids={any} picks={any}", .{ start, gpu, ids, picks });
    }

    fn dropVerifyCandidates(self: *Metal) void {
        for (&self.verify_candidates) |*item| item.drop();
        self.verify_stream = null;
    }

    fn makeGpuSample(sampling: ?lanes.Sampling, start: usize, n: usize) ?fwd.GpuSample {
        const s = sampling orelse return null;
        if (!(s.temperature > 0) or start + n > std.math.maxInt(i32)) return null;
        const rule = lanes.gpu_rule.rule(s);
        var gs: fwd.GpuSample = .{
            .seed_halves = rule.seedHalves(),
            .cfg = rule.cfg(),
            .top_k = rule.top_k,
            .positions = @splat(0),
        };
        for (0..n) |r| gs.positions[r] = @intCast(start + r + 1);
        return gs;
    }

    // Encode commands with fixed geometry and positions while the preceding
    // verifier occupies the GPU. Only the selected packet receives real IDs and
    // a row table. Unselected packets never touch the model, scratch or KV.
    fn verifyAhead(self: *Metal, cache: *st.Cache, stream: *lanes.Stream, ids: []const u32, use_gpu_max: bool, use_gpu_sample: bool) !void {
        var current: fwd.Pending = .{};
        defer current.drop();
        var hit = false;
        if (self.verify_stream == stream and self.verify_greedy == use_gpu_max and self.verify_sampled == use_gpu_sample) {
            for (&self.verify_candidates) |*candidate| {
                if (candidate.live and candidate.start == cache.len and candidate.n == ids.len) {
                    current = candidate.*;
                    candidate.* = .{};
                    hit = true;
                    break;
                }
            }
        }
        const hidden: fwd.B = .{ .buf = cache.hidden };
        const cur_gs = if (use_gpu_sample) makeGpuSample(stream.sampling, cache.len, ids.len) else null;
        if (!hit) try fwd.run(self.model, &self.scratch, cache, ids, .{
            .all = true,
            .greedy_ids = use_gpu_max,
            .gpu_sample = cur_gs,
            .hidden = hidden,
            .pending = &current,
            .late_positions = true,
        });
        current.commit(ids);
        self.dropVerifyCandidates();
        cache.packet_hits += @intFromBool(hit);
        cache.packet_passes += 1;
        const dummy: [8]u32 = @splat(0);
        const minimum: usize = if (self.verify_ahead == 2 and ids.len <= 8) (if (ids.len > 5) ids.len - 4 else 1) else ids.len;
        const n_lo: usize = if (ids.len >= 5) @min(ids.len - 2, 5) else 2;
        const n_hi: usize = @min(n_lo + 4, 9);
        var count: usize = 0;
        self.verify_stream = stream;
        self.verify_greedy = use_gpu_max;
        self.verify_sampled = use_gpu_sample;
        for (minimum..ids.len + 1) |accepted| {
            const next = cache.len + accepted;
            for (n_lo..n_hi) |n| {
                if (count >= self.verify_candidates.len or next + n > cache.capacity) continue;
                const cand_gs = if (use_gpu_sample) makeGpuSample(stream.sampling, next, n) else null;
                fwd.run(self.model, &self.scratch, cache, dummy[0..n], .{
                    .all = true,
                    .greedy_ids = use_gpu_max,
                    .gpu_sample = cand_gs,
                    .hidden = hidden,
                    .pending = &self.verify_candidates[count],
                    .late_positions = true,
                    .start = next,
                }) catch {
                    cache.packet_encode_errors += 1;
                    continue;
                };
                count += 1;
            }
        }
        cache.packet_encoded += count;
        try current.wait();
        self.scratch.last_gpu = current.gpu;
        if (hit and cache.packet_checks < 16 and std.c.getenv("GLM_AX_PACKET_PARITY") != null) {
            const logits_words = self.scratch.logits_all.slice(u16, ids.len * self.model.config.vocab);
            const hidden_words = cache.hidden.slice(u16, ids.len * self.model.config.hidden);
            const first_scores = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(logits_words));
            const first_hidden = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(hidden_words));
            try fwd.run(self.model, &self.scratch, cache, ids, .{ .all = true, .hidden = hidden });
            if (first_scores != std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(logits_words)) or
                first_hidden != std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(hidden_words))) return error.PacketOutputsDiffer;
            cache.packet_checks += 1;
        }
    }

    /// A copied/forced window can bypass the draft-depth cap. Compute its
    /// actual submitted rows in serial order, writing every row's true KV,
    /// hidden and logits before the lane engine chooses and keeps a prefix.
    /// This is a target forward, not a correction to sampled tokens afterward.
    fn verifySerialSpan(self: *Metal, cache: *st.Cache, ids: []const u32, use_gpu_max: bool) !void {
        const c = &self.model.config;
        const s = &self.scratch;
        const all_logits = try self.gpa.alloc(u16, ids.len * c.vocab);
        defer self.gpa.free(all_logits);
        var picks: [st.window_rows]u32 = undefined;
        var total_gpu: f64 = 0;
        for (ids, 0..) |_, r| {
            try fwd.run(self.model, s, cache, ids[r .. r + 1], .{
                .all = true,
                .greedy_ids = use_gpu_max,
                .hidden = .{ .buf = cache.hidden, .off = r * @as(usize, c.hidden) * 2 },
                .start = cache.len + r,
            });
            @memcpy(all_logits[r * c.vocab ..][0..c.vocab], s.logits_all.slice(u16, c.vocab));
            if (use_gpu_max) picks[r] = s.verify_ids.slice(u32, 1)[0];
            total_gpu += s.last_gpu;
        }
        @memcpy(s.logits_all.slice(u16, all_logits.len), all_logits);
        if (use_gpu_max) @memcpy(s.verify_ids.slice(u32, ids.len), picks[0..ids.len]);
        s.last_gpu = total_gpu;
        std.log.info("glm_ax serial span fallback: start={d} rows={d} first_span={d} last_span={d} gpu_ms={d:.4}", .{
            cache.len,                                                                        ids.len,
            serial_span.span(c.i_topk, cache.len, 1, self.model.tune_sparse, st.attn_blocks), serial_span.span(c.i_topk, cache.len + ids.len - 1, 1, self.model.tune_sparse, st.attn_blocks),
            total_gpu * 1000,
        });
    }

    /// Each window's pending token and drafts in one forward, every row drawn and kept until `keep` rolls back.
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const self = cast(ptr);
        // a plain decode round (one stream, its pending token alone): the step-ahead path
        if (windows.len == 1 and out.len == 1 and windows[0].rows() == 1 and windows[0].parents == null and windows[0].held == 0) return self.verifyOne(windows[0], out[0]);
        self.dropAhead();
        const c = &self.model.config;
        const words = (c.vocab + 31) / 32;
        if (windows.len != out.len) return error.InvalidGlmWindows;
        for (windows, out) |w, o| {
            const rows = w.rows();
            if (rows > st.window_rows or w.parents != null or o.sampled.len != rows or o.drafts.len != rows - 1) return error.UnsupportedGlmWindow;
            const cache = try self.cacheOf(w.stream);
            const serial_fallback = std.c.getenv("GLM_AX_SERIAL_SPAN_GUARD") != null and
                serial_span.needsSerialFallback(c.i_topk, cache.len, rows, self.model.tune_sparse, st.attn_blocks);
            if (w.held > cache.nheld) return error.GlmDraftsNotHeld;
            for (w.positions, 0..) |p, r| if (p != cache.len + r + 1) return error.InvalidGlmPosition;
            var ids: [st.window_rows]u32 = undefined;
            ids[0] = w.pending;
            @memcpy(ids[1..][0..w.held], cache.held[0..w.held]);
            @memcpy(ids[1 + w.held ..][0..w.tokens.len], w.tokens);
            const t_start = profStart(cache);
            const use_gpu_max = self.model.verify_max[0] != null and
                (if (w.stream.sampling) |settings| settings.temperature <= 0 else true);
            const use_gpu_sample = !use_gpu_max and !serial_fallback and self.model.sample_full != null and
                w.masks.len == 0 and
                (if (w.stream.sampling) |settings| settings.temperature > 0 else false) and
                w.positions[rows - 1] <= std.math.maxInt(i32);
            const gpu_sample: ?fwd.GpuSample = if (use_gpu_sample) blk: {
                const rule = lanes.gpu_rule.rule(w.stream.sampling.?);
                var gs: fwd.GpuSample = .{
                    .seed_halves = rule.seedHalves(),
                    .cfg = rule.cfg(),
                    .top_k = rule.top_k,
                    .positions = @splat(0),
                };
                for (w.positions, 0..) |p, r| gs.positions[r] = @intCast(p);
                break :blk gs;
            } else null;
            if (serial_fallback) {
                self.dropVerifyCandidates();
                try self.verifySerialSpan(cache, ids[0..rows], use_gpu_max);
            } else if (self.verify_ahead != 0 and windows.len == 1) {
                try self.verifyAhead(cache, w.stream, ids[0..rows], use_gpu_max, use_gpu_sample);
            } else try fwd.run(self.model, &self.scratch, cache, ids[0..rows], .{ .all = true, .greedy_ids = use_gpu_max, .gpu_sample = gpu_sample, .hidden = .{ .buf = cache.hidden } });
            cache.prof.verify += 1;
            cache.prof.verify_gpu += self.scratch.last_gpu;
            defer {
                cache.prof.last_end = now();
                cache.prof.verify_wall += secs(t_start, cache.prof.last_end);
            }
            cache.len += rows;
            cache.nheld = 0;
            // every draft counts as accepted here; keep (called only when a window is cut) takes back the rejected
            cache.drafted += rows - 1;
            cache.accepted += rows - 1;
            for (0..@min(rows - 1, 8)) |j| {
                cache.drafted_at[j] += 1;
                cache.accepted_at[j] += 1;
            }
            @memcpy(o.drafts, ids[1..rows]);
            const all = self.scratch.logits_all.slice(u16, rows * c.vocab);
            for (0..rows) |r| {
                const l = all[r * c.vocab ..][0..c.vocab];
                const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                if (use_gpu_max or use_gpu_sample) {
                    const gpu_id = self.scratch.verify_ids.slice(u32, rows)[r];
                    if (gpu_id >= c.vocab) return error.NonfiniteLogits;
                    cache.verify_device_rows += 1;
                    if (mask.len == 0 or lanes.grammar.allows(mask, gpu_id)) {
                        o.sampled[r] = gpu_id;
                    } else {
                        o.sampled[r] = try draw(self.gpa, l, w.stream.sampling, w.positions[r], mask);
                        cache.verify_mask_fallbacks += 1;
                    }
                    if (use_gpu_max and std.c.getenv("GLM_AX_VERIFY_MAX_AUDIT") != null) {
                        const before = now();
                        const expected = try draw(self.gpa, l, w.stream.sampling, w.positions[r], mask);
                        cache.verify_scan_ms += 1000 * secs(before, now());
                        if (expected != o.sampled[r]) return error.TargetDeviceChoiceMismatch;
                        cache.verify_checked_rows += 1;
                    }
                } else o.sampled[r] = try draw(self.gpa, l, w.stream.sampling, w.positions[r], mask);
                if (o.rows.len == rows) o.rows[r] = row(l, o.sampled[r], w.stream.logprobs orelse 0);
            }
            if (self.vocab_extra > 0) {
                if (cache.prompt_vocab) |*v| {
                    const head = self.model.weights.head.?;
                    const head_tail = self.model.weights.head_hi4;
                    for (o.sampled, 0..) |pick, off| {
                        if (off < w.held and cache.learned_proposal[off]) {
                            v.reached += 1;
                            v.hits += @intFromBool(ids[off + 1] == pick);
                        }
                        v.learn(head, head_tail, pick);
                        if (off + 1 == rows or ids[off + 1] != pick) {
                            v.learnAlternatives(head, head_tail, all[off * c.vocab ..][0..c.vocab], pick);
                            break;
                        }
                    }
                }
            }
            if (self.cost_policy != 0) {
                self.observeVerifier(cache, rows, self.scratch.last_gpu);
                // After a mismatch, later target scores belong to a discarded context.
                for (0..w.held) |j| {
                    const matched = ids[j + 1] == o.sampled[j];
                    if (self.rescore_below > 0 and cache.shortlist_ids[j] != ids[j + 1]) {
                        cache.shortlist_gain += @intFromBool(matched);
                        cache.shortlist_loss += @intFromBool(cache.shortlist_ids[j] == o.sampled[j]);
                    }
                    if (cache.neighbors) |memory| memory.observe(j, ids[j + 1], o.sampled[j]);
                    if (cache.teacher) |*teacher| teacher.observe(j, all[j * c.vocab ..][0..c.vocab], o.sampled[j]);
                    if (self.ngram_strength > 0 and cache.ngram_original[j] != ids[j + 1]) {
                        cache.ngram_labeled += 1;
                        cache.ngram_gains += @intFromBool(matched);
                        cache.ngram_losses += @intFromBool(cache.ngram_original[j] == o.sampled[j]);
                    }
                    if (j >= cache.suffix_stats.first_copy) {
                        cache.suffix_stats.observe(j - cache.suffix_stats.first_copy, matched);
                    } else cache.draft_history.label(j, cache.draft_chances[j], matched);
                    if (!matched) break;
                }
            }
            if (std.c.getenv("GLM_AX_WINDOW_TRACE") != null) traceWindow(cache.len - rows, ids[0..rows], o.sampled, self.scratch.last_gpu);
            // the last kept row's logits are the next first draw's (the lane core keeps every row here)
            @memcpy(cache.logits.slice(u16, c.vocab), all[(rows - 1) * c.vocab ..][0..c.vocab]);
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        self.dropAhead();
        for (windows, paths) |w, path| {
            const cache = try self.cacheOf(w.stream);
            for (path, 0..) |r, i| if (r != i) return error.UnsupportedGlmTree;
            if (path.len == 0 or path.len > w.rows() or w.rows() > cache.len) return error.UnsupportedGlmWindow;
            cache.len = cache.len - w.rows() + path.len;
            // verify counted every draft as accepted; the rows past the kept path were not
            cache.accepted -= w.rows() - path.len;
            // positions past the 8 counted are not tracked; a window longer than 9 rows (copy drafts) cut past them
            const end: usize = @min(w.rows() - 1, 8);
            for (@min(path.len - 1, end)..end) |j| cache.accepted_at[j] -= 1;
        }
    }

    fn observeVerifier(self: *const Metal, cache: *st.Cache, rows: usize, gpu_s: f64) void {
        const ms = 1.1 + gpu_s * 1000;
        cache.draft_history.observeVerify(rows, ms);
        if (rows > 0 and rows <= self.priced_widths and std.c.getenv("GLM_AX_CONTEXT_PRICE") != null)
            cache.draft_history.observePrice(rows, ms, self.window_prices[rows - 1].ms);
    }

    fn requestOpportunity(self: *const Metal, cache: *const st.Cache) f64 {
        if (self.priced_widths == 0) return draft_cost.reference_rate;
        const prior_width_index = @min(@as(usize, 3), self.priced_widths -| 1);
        const p = cache.prof;
        const elapsed_ms = (p.verify_wall + p.draft_wall + p.gap) * 1000;
        return draft_cost.requestRate(p.verify, cache.accepted, elapsed_ms, self.window_prices[prior_width_index].ms);
    }

    fn submitDraft(self: *Metal, cache: *st.Cache, hidden: fwd.B, tokens: []const u32, pos: usize, pair: bool, audit: bool, late: bool) !void {
        const s = &self.scratch;
        const vocab = if (cache.prompt_vocab) |packed_rows| packed_rows.ids.len else self.draft_vocab;
        const checks = if (late) &cache.late_pair_checks else &cache.device_pair_checks;
        const check = pair and audit and checks.* < 16;
        var hashes: [2]u64 = undefined;
        if (check) {
            try fwd.mtpSubmit(self.model, s, cache, hidden, tokens, pos, vocab, 0, false, self.tail_draft);
            const words = s.logits_all.slice(u16, vocab);
            hashes[0] = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(words));
            const best = argmax(words);
            const id: u32 = if (cache.prompt_vocab) |packed_rows| packed_rows.ids[best] else @intCast(best);
            const last = (tokens.len - 1) * self.model.config.hidden * 2;
            try fwd.mtp(self.model, s, cache, .{ .buf = s.hid, .off = last }, &.{id}, pos + tokens.len, vocab);
            hashes[1] = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(words));
        }
        try fwd.mtpSubmit(self.model, s, cache, hidden, tokens, pos, vocab, self.model.device_draft, pair, self.tail_draft);
        cache.prof.draft_gpu += s.last_gpu;
        if (pair) {
            cache.device_pairs += 1;
            cache.late_pairs += @intFromBool(late);
        }
        if (check) {
            const words = s.logits_all.slice(u16, 2 * vocab);
            for (hashes, 0..) |expected, j| {
                if (std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(words[j * vocab ..][0..vocab])) != expected)
                    return error.PairedDraftLogitMismatch;
            }
            checks.* += 1;
        }
    }

    /// MTP layer 0 absorbs the kept rows and drafts from the last; further drafts chain the next layers, greedy.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const self = cast(ptr);
        self.dropAhead();
        const c = &self.model.config;
        const s = &self.scratch;
        const adaptive = adaptiveChain();
        for (requests) |r| {
            const cache = try self.cacheOf(r.stream);
            const trace_first = !cache.first_prompt_draft_audited and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null;
            defer cache.first_prompt_draft_audited = true;
            if (trace_first)
                std.log.info("prompt_first_draft input_hidden_sha256={s}", .{sha(cache.hidden.slice(u8, c.hidden * 2))});
            cache.nheld = 0;
            if (adaptive) r.stream.proposal_depth = 0;
            if (c.mtp == 0) {
                if (r.depth != 0) return error.GlmCheckpointHasNoMtp;
                continue;
            }
            var follow: [st.window_rows]u32 = undefined;
            var kept: usize = 1;
            if (r.rows) |rows| {
                kept = rows.len;
                for (rows, 0..) |x, i| if (x != i) return error.UnsupportedGlmTree;
                if (kept == 0 or kept > st.window_rows or r.follow.len < kept) return error.UnsupportedGlmWindow;
                @memcpy(follow[0..kept], r.follow[0..kept]);
            } else if (r.follow.len > 0) {
                follow[0] = r.follow[r.follow.len - 1];
            } else {
                const f = r.first orelse return error.NoFirstToken;
                follow[0] = switch (f) {
                    .value => |v| v,
                    .handle => |h| @intCast(h),
                };
            }
            // kept row i sits at position (r.position - 1 - kept) + i, its residual in cache.hidden's row i
            const first: usize = @intCast(r.position - 1 - kept);
            const t_start = profStart(cache);
            defer {
                cache.prof.draft += 1;
                cache.prof.last_end = now();
                cache.prof.draft_wall += secs(t_start, cache.prof.last_end);
            }
            const narrow = self.cost_policy == 6 and cache.regime.begin(first + kept, t_start) == 0;
            const policy = if (self.cost_policy == 6) @as(u8, if (narrow) 2 else 3) else self.cost_policy;
            var depth = @min(r.depth, if (narrow) @as(usize, 3) else depthCap());
            if (std.c.getenv("GLM_AX_SERIAL_SPAN_GUARD") != null and depth > 0) {
                // The first verifier row is the pending token at first+kept.
                // Cap the drafts before they are offered to lanes, so cache
                // writes, acceptance accounting and keepFn all use real rows.
                const start = first + kept;
                const safe = serial_span.safeRows(c.i_topk, start, depth + 1, self.model.tune_sparse, st.attn_blocks);
                if (safe < depth + 1) {
                    std.log.info("glm_ax serial span guard: start={d} offered={d} safe={d} span={d} topk={d} tuned={}", .{ start, depth + 1, safe, serial_span.span(c.i_topk, start, safe, self.model.tune_sparse, st.attn_blocks), c.i_topk, self.model.tune_sparse });
                    depth = @intCast(safe - 1);
                }
            }
            const device_mode = self.model.device_draft;
            const pair = device_mode >= 2 and depth >= 2 and first + kept < cache.capacity;
            const audit = device_mode != 0 and std.c.getenv("GLM_AX_DRAFT_PARITY") != null;
            var second_at: ?usize = if (pair) 1 else null;
            const check_tail = self.tail_audit and kept > 1 and cache.tail_audits[kept - 1] < 3;
            var old_keys: u64 = 0;
            var old_scores: u64 = 0;
            var old_best: usize = 0;
            var old_gpu: f64 = 0;
            if (check_tail) {
                try fwd.mtp(self.model, s, cache, .{ .buf = cache.hidden }, follow[0..kept], first, self.draft_vocab);
                old_gpu = s.last_gpu;
                const full = s.logits_all.slice(u16, c.vocab);
                old_best = argmax(full);
                old_scores = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(full));
                old_keys = try fwd.auditMtpKeys(self.model, cache, first, kept, true);
            }
            try self.submitDraft(cache, .{ .buf = cache.hidden }, follow[0..kept], first, pair, audit, false);
            if (check_tail) {
                if (try fwd.auditMtpKeys(self.model, cache, first, kept, false) != old_keys) return error.MtpTailCacheMismatch;
                const full = s.logits_all.slice(u16, c.vocab);
                std.log.info("glm_ax: MTP tail rows={d} keys_equal=true logits_equal={} pick_equal={} gpu_ms={d:.4}/{d:.4}", .{
                    kept, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(full)) == old_scores, argmax(full) == old_best, old_gpu * 1000, s.last_gpu * 1000,
                });
                cache.tail_audits[kept - 1] += 1;
            }
            const with_confidence = confidenceFloor() != null;
            var pos = first + kept - 1;
            var k: usize = 0;
            var prefix_chance: f64 = 1;
            var window: draft_cost.Window = .{ .opportunity_rate = if (policy < 3) 0 else if (cache.len >= 16384 and std.c.getenv("GLM_AX_CONTEXT_PRICE") != null) self.requestOpportunity(cache) else draft_cost.reference_rate };
            cache.suffix_stats.first_copy = max_drafts;
            const priced = adaptive and policy != 0 and self.priced_widths >= depth + 1;
            cache.declined = null;
            if (priced and policy == 4) window.includePlain(cache.draft_history.cost(1, self.window_prices[0].ms, 0));
            while (k < depth) : (k += 1) {
                const row_index: usize = @intFromBool(second_at == k);
                const vocab = if (cache.prompt_vocab) |v| v.ids.len else self.draft_vocab;
                const scores = s.logits_all.slice(u16, (row_index + 1) * vocab)[row_index * vocab ..];
                const summary = if (device_mode != 0) s.draft_result.slice(fwd.DraftSummary, 2)[row_index] else null;
                const winner = if (summary) |result| result.id else if (self.confidence_table != null)
                    (try lanes.sampling_row.scan(scores, &.{})).best orelse return error.EmptyDraftLogits
                else
                    argmax(scores);
                if (audit) {
                    const reference_id = argmax(scores);
                    const error_abs = @abs(mtp_confidence.reference(scores, reference_id) - summary.?.probability);
                    if (winner != reference_id or !(error_abs <= 0.00001)) return error.DeviceDraftReductionMismatch;
                    cache.device_checks += 1;
                    cache.device_max_error = @max(cache.device_max_error, error_abs);
                }
                var d: u32 = if (cache.prompt_vocab) |v| v.ids[winner] else @intCast(winner);
                if (self.vocab_extra > 0) {
                    if (cache.prompt_vocab) |*v| {
                        cache.learned_proposal[k] = v.present[d] == 2;
                        v.proposals += @intFromBool(cache.learned_proposal[k]);
                    }
                }
                if (with_confidence) {
                    cache.draft_chances[k] = if (summary) |result| result.probability else if (self.confidence_table) |table|
                        mtp_confidence.probability(table, scores, winner)
                    else
                        mtp_confidence.reference(scores, winner);
                    if (self.rescore_below > 0) {
                        cache.shortlist_steps += 1;
                        cache.shortlist_ids[k] = d;
                        if (cache.draft_chances[k] < self.rescore_below) {
                            const short_logit = scores[winner];
                            try fwd.rescoreDraft(self.model, s, if (k == 0) kept - 1 else 0);
                            cache.prof.draft_gpu += s.last_gpu;
                            const full = s.logits_all.slice(u16, c.vocab);
                            cache.shortlist_logit_changes += @intFromBool(full[d] != short_logit);
                            const best = (try lanes.sampling_row.scan(full, &.{})).best orelse return error.EmptyDraftLogits;
                            cache.shortlist_rescores += 1;
                            cache.shortlist_changes += @intFromBool(d != best);
                            d = @intCast(best);
                            cache.draft_chances[k] = mtp_confidence.probability(self.confidence_table.?, full, best);
                        }
                    }
                    if (cache.neighbors) |memory| {
                        const feature = @import("draft_neighbors.zig");
                        const last_row = if (k == 0) kept - 1 else 0;
                        const hidden = s.hid.slice(u16, (last_row + 1) * c.hidden)[last_row * c.hidden ..];
                        const input = if (k == 0) follow[kept - 1] else cache.held[k - 1];
                        d = memory.choose(k, feature.signature(hidden), input, scores, d, &cache.draft_chances[k]);
                    }
                    if (self.ngram_strength > 0) {
                        cache.ngram_original[k] = d;
                        const vote = @import("draft_ngram.zig").choose(r.stream.context.items, first + 1, follow[0..kept], cache.held[0..k], scores, d, cache.draft_chances[k], self.ngram_strength);
                        cache.ngram_matched += @intFromBool(vote.matched);
                        cache.ngram_changed += @intFromBool(d != vote.token);
                        d = vote.token;
                        cache.draft_chances[k] = vote.probability;
                    }
                    if (cache.teacher) |*teacher| d = teacher.propose(k, scores, d, &cache.draft_chances[k]);
                    prefix_chance *= cache.draft_chances[k];
                }
                cache.held[k] = d;
                if (trace_first) {
                    std.log.info("prompt_first_draft_pick position={d} token={d} shortlist_index={d}", .{ k, d, winner });
                }
                cache.nheld = k + 1;
                if (priced) {
                    const p = cache.draft_chances[k];
                    const h = &cache.draft_history;
                    if (k != 0) {
                        h.observeNext(k - 1, cache.draft_chances[k - 1], p);
                        if (policy == 5) h.observeOutcome(k - 1, cache.draft_chances[k - 1], p);
                    }
                    h.generated += 1;
                    const count = k + 1;
                    const calibrated = policy >= 2;
                    const remaining_draft_ms = if (policy >= 3) 0 else self.mtp_ms;
                    window.add(count, h.chance(k, p, calibrated), h.cost(count + 1, self.window_prices[count].ms, remaining_draft_ms));
                    if (self.suffix_minimum != 0 and count < depth) {
                        const history = r.stream.context.items[0..@min(r.stream.context.items.len, first + kept + 1)];
                        if (@import("draft_suffix.zig").find(history, follow[0..kept], cache.held[0..count], first + 1, self.suffix_minimum, depth - count)) |match| {
                            var copied = window;
                            const stats = &cache.suffix_stats;
                            const bucket: usize = @intFromBool(match.length >= 8);
                            for (match.tokens, 0..) |_, offset| {
                                const offers = count + offset + 1;
                                const price = h.cost(offers + 1, self.window_prices[offers].ms, 0) + @as(f64, @floatFromInt(count)) * self.mtp_ms;
                                copied.add(offers, stats.chance(bucket, offset), price);
                            }
                            if (copied.best_score > window.best_score * 1.02 and copied.best_count > count) {
                                const extra = copied.best_count - count;
                                @memcpy(cache.held[count..copied.best_count], match.tokens[0..extra]);
                                for (cache.draft_chances[count..copied.best_count], 0..) |*prob, offset| prob.* = stats.chance(bucket, offset);
                                stats.first_copy = count;
                                stats.bucket = bucket;
                                stats.windows += 1;
                                stats.copied += extra;
                                window = copied;
                                break;
                            }
                        }
                    }
                    const extend = window.extend(h, count, depth, p, &self.window_prices, self.mtp_ms, calibrated);
                    if (policy == 5) {
                        const inspect = window.inspect(h, count, @min(depth, count + 3), p, &self.window_prices, self.mtp_ms) > window.best_score;
                        h.inspected_extra += @intFromBool(inspect and !extend);
                        h.stopped_early += @intFromBool(extend and !inspect);
                        if (!inspect) break;
                    } else if (!extend) {
                        // A paired command already produced this second distribution. Inspecting it costs no extra GPU step.
                        if (!(self.inspect_ready_pair and second_at == count)) break;
                    }
                } else if (adaptive) {
                    r.stream.proposal_depth = @intCast(cache.nheld);
                    r.stream.held_levels = @intCast(cache.nheld);
                    // Later conditional probabilities cannot increase the probability of this prefix.
                    if (prefix_chance < confidenceFloor().?) break;
                }
                if (k + 1 == depth) break;
                pos += 1;
                if (second_at == k + 1) {
                    cache.late_used += @intFromBool(k > 0);
                    cache.device_pairs_used += 1;
                    continue;
                }
                const last_row = if (k == 0) kept - 1 else 0;
                const predicted = s.hid.slice(u16, (last_row + 1) * c.hidden)[last_row * c.hidden ..];
                const chain = s.chain.slice(u16, c.hidden);
                if (cache.chain_adapter) |adapter| {
                    const previous = if (k == 0) cache.hidden.slice(u16, kept * c.hidden)[last_row * c.hidden ..] else chain;
                    adapter.apply(chain, predicted, previous);
                } else @memcpy(chain, predicted);
                const next_pair = device_mode == 3 and k + 2 < depth and pos + 1 < cache.capacity and
                    cache.draft_chances[k] >= 0.80 and window.best_count == k + 1;
                second_at = if (next_pair) k + 2 else null;
                try self.submitDraft(cache, .{ .buf = s.chain }, &.{d}, pos, next_pair, audit, true);
            }
            if (priced and depth != 0) {
                if (policy == 4 and window.best_count == 0) {
                    cache.declined = .{ .start = first + kept, .pending = follow[kept - 1], .guess = cache.held[0], .p = cache.draft_chances[0] };
                }
                cache.nheld = window.best_count;
                cache.draft_history.offered += cache.nheld;
                r.stream.proposal_depth = @intCast(cache.nheld);
                r.stream.held_levels = @intCast(cache.nheld);
            }
            if (trace_first) std.log.info("prompt_first_draft_offer count={d} sha256={s}", .{
                cache.nheld, sha(std.mem.sliceAsBytes(cache.held[0..cache.nheld])),
            });
        }
    }

    fn chancesFn(ptr: *anyopaque, stream: *lanes.Stream, out: []f64) !bool {
        if (confidenceFloor() == null) return false;
        const cache = try cast(ptr).cacheOf(stream);
        if (cache.nheld == 0) return false;
        cache.confidence_windows += 1;
        const n = @min(out.len, cache.nheld);
        var prefix: f64 = 1;
        for (out[0..n], cache.draft_chances[0..n]) |*p, step| {
            prefix *= step;
            p.* = prefix;
        }
        @memset(out[n..], 0);
        return true;
    }

    /// The held drafts in window order, for a grammar to walk.
    fn heldFn(ptr: *anyopaque, stream: *lanes.Stream, out: []u32) !void {
        const cache = try cast(ptr).cacheOf(stream);
        if (out.len > cache.nheld) return error.GlmDraftsNotHeld;
        @memcpy(out, cache.held[0..out.len]);
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const self = cast(ptr);
        self.dropAhead();
        if (self.verify_stream == stream) self.dropVerifyCandidates();
        if (self.caches.fetchRemove(stream)) |entry| {
            const cc = entry.value;
            if (self.vocab_extra > 0) {
                if (cc.prompt_vocab) |v| std.log.info("glm_ax: dynamic draft vocabulary fixed={d} spare={d} inserted={d} learned_winners={d} reached={d} hits={d}", .{
                    v.fixed, v.ids.len - v.fixed, v.inserted, v.proposals, v.reached, v.hits,
                });
            }
            if (self.rescore_below > 0) std.log.info("glm_ax: shortlist steps={d} rescored={d} changed={d} gained={d} lost={d} logit_drift={d}", .{
                cc.shortlist_steps, cc.shortlist_rescores, cc.shortlist_changes, cc.shortlist_gain, cc.shortlist_loss, cc.shortlist_logit_changes,
            });
            if (cc.chain_adapter) |adapter| {
                if (adapter.validation > 0) {
                    std.log.info("glm_ax: MTP chain blend={d:.2} train={d} validation={d} relative_mse={d:.4} applied={d}", .{
                        adapter.blend,                                         adapter.samples, adapter.validation,
                        adapter.mapped_error / @max(adapter.raw_error, 1e-20), adapter.applied,
                    });
                } else std.log.info("glm_ax: MTP chain train={d} validation=0 identity", .{adapter.samples});
            }
            if (self.cost_policy == 6) {
                for (cc.regime.arms, 0..) |arm, i| std.log.info("glm_ax: width regime {d} passes={d} committed={d} wall_ms={d:.2}", .{ i, arm.trials, arm.tokens, arm.ms });
            }
            if (self.cost_policy == 5) std.log.info("glm_ax: draft inspection expanded={d} stopped_early={d}", .{ cc.draft_history.inspected_extra, cc.draft_history.stopped_early });
            if (self.cost_policy == 4) std.log.info("glm_ax: plain verification checked={d} declined_matches={d}", .{ cc.plain_labeled, cc.plain_hits });
            if (cc.teacher) |t| std.log.info("glm_ax: target teaching decisions={d} labeled={d} opportunities={d} changed={d} gained={d} lost={d}", .{
                t.decisions, t.labeled, t.opportunities, t.changed, t.gains, t.losses,
            });
            if (self.ngram_strength > 0) std.log.info("glm_ax: ngram matches={d} changed={d} labeled_changes={d} gained={d} lost={d}", .{
                cc.ngram_matched, cc.ngram_changed, cc.ngram_labeled, cc.ngram_gains, cc.ngram_losses,
            });
            if (cc.neighbors) |memory| std.log.info("glm_ax: draft neighbors records={d} boosted={d} changed={d} gained={d} lost={d} alternatives={d} recoverable={d}", .{
                memory.written, memory.decisions, memory.changed, memory.gains, memory.losses, memory.alternatives, memory.recoverable,
            });
            if (self.suffix_minimum != 0) {
                var hits: usize = 0;
                var trials: usize = 0;
                for (cc.suffix_stats.bins) |group| for (group) |bin| {
                    hits += bin.hits;
                    trials += bin.trials;
                };
                std.log.info("glm_ax: seeded suffix windows={d} proposed={d} labeled={d} matched={d}", .{ cc.suffix_stats.windows, cc.suffix_stats.copied, trials, hits });
            }
            if (self.verify_ahead != 0) std.log.info("glm_ax: verify packets hits={d} passes={d} built={d} errors={d} parity={d}", .{
                cc.packet_hits, cc.packet_passes, cc.packet_encoded, cc.packet_encode_errors, cc.packet_checks,
            });
            if (self.model.device_draft != 0) std.log.info("glm_ax: device draft pairs={d} used={d} checked_logits_pairs={d} checked_choices={d} max_probability_error={d:.9}", .{
                cc.device_pairs, cc.device_pairs_used, cc.device_pair_checks, cc.device_checks, cc.device_max_error,
            });
            if (self.model.verify_max[0] != null) std.log.info("glm_ax: GPU target rows={d} mask_fallbacks={d} checked={d} host_draw_ms={d:.3}", .{
                cc.verify_device_rows, cc.verify_mask_fallbacks, cc.verify_checked_rows, cc.verify_scan_ms,
            });
            if (self.model.device_draft == 3) std.log.info("glm_ax: recurrent pairs built={d} used={d} checked={d}", .{
                cc.late_pairs, cc.late_used, cc.late_pair_checks,
            });
            if (self.cost_policy != 0) std.log.info("glm_ax: measured draft policy {d}, computed={d} offered={d} labeled={d}", .{ self.cost_policy, cc.draft_history.generated, cc.draft_history.offered, cc.draft_history.labeled });
            if (cc.drafted > 0) std.log.info("glm_ax: request done at {d} tokens: drafts accepted {d} of {d} ({d:.1}%)", .{ cc.len, cc.accepted, cc.drafted, 100.0 * @as(f64, @floatFromInt(cc.accepted)) / @as(f64, @floatFromInt(cc.drafted)) });
            if (cc.drafted > 0) std.log.info("glm_ax: by position: 1st {d}/{d}, 2nd {d}/{d}, 3rd {d}/{d}", .{ cc.accepted_at[0], cc.drafted_at[0], cc.accepted_at[1], cc.drafted_at[1], cc.accepted_at[2], cc.drafted_at[2] });
            if (depthCap() > 3 and cc.drafted > 0) std.log.info("glm_ax: extended MTP accepted {any} proposed {any}", .{ cc.accepted_at, cc.drafted_at });
            if (confidenceFloor()) |floor| std.log.info("glm_ax: MTP confidence floor {d:.2} evaluated {d} windows", .{ floor, cc.confidence_windows });
            const p = cc.prof;
            if (p.verify > 0) std.log.info("glm_ax: rounds: {d} verify passes {d:.2} ms wall / {d:.2} ms GPU each, {d} draft passes {d:.2} ms wall / {d:.2} ms GPU each, {d:.2} ms a pass between calls", .{ p.verify, 1000 * p.verify_wall / @as(f64, @floatFromInt(p.verify)), 1000 * p.verify_gpu / @as(f64, @floatFromInt(p.verify)), p.draft, if (p.draft > 0) 1000 * p.draft_wall / @as(f64, @floatFromInt(p.draft)) else 0, if (p.draft > 0) 1000 * p.draft_gpu / @as(f64, @floatFromInt(p.draft)) else 0, 1000 * p.gap / @as(f64, @floatFromInt(p.verify)) });
            self.held -= st.cacheBytes(&self.model.config, entry.value.capacity) + entry.value.vocab_reserve + entry.value.capacity * self.tapBytes();
            entry.value.deinit();
            self.gpa.destroy(entry.value);
            if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, null, &.{});
        }
    }

    /// The prompt cache's Snapshots functions: a stream's caches at a mark, copied on the GPU.
    pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        return snapshot.bytes(&cast(ptr).model.config, at);
    }

    pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const self = cast(ptr);
        const cache = try self.cacheOf(@ptrCast(@alignCast(owner orelse return error.NoStream)));
        if (cache.len != at) return error.SnapshotOutOfStep;
        const snap = try self.gpa.create(snapshot.Snap);
        errdefer self.gpa.destroy(snap);
        var t0: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &t0);
        snap.* = try snapshot.save(self.model.device, self.model.queue, &self.model.config, cache);
        if (std.c.getenv("GLM_AX_TRACE") != null) {
            var t1: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &t1);
            std.log.info("glm_ax trace: prompt state saved at {d} ({d:.2} GB) in {d:.1} ms", .{ at, @as(f64, @floatFromInt(snap.bytes)) / 1e9, @as(f64, @floatFromInt((t1.sec - t0.sec) * 1_000_000_000 + (t1.nsec - t0.nsec))) / 1e6 });
        }
        return snap;
    }

    pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores; // the prompt pass restores, before its first chunk
    }

    pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
        const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
        snap.free();
        cast(ptr).gpa.destroy(snap);
    }
};

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

fn logit(word: u16) f32 {
    return @bitCast(@as(u32, word) << 16);
}

fn argmax(l: []const u16) usize {
    var best: usize = 0;
    for (l, 0..) |w, i| if (logit(w) > logit(l[best])) {
        best = i;
    };
    return best;
}

/// The logprob row of bf16 logits `l` for `pick`: an fp64 normalizer, `count` best ids, ties to the lower id.
pub fn row(l: []const u16, pick: u32, count: u8) lanes.LogprobRow {
    const top = lanes.logprob.max_top;
    var most: f64 = -std.math.inf(f64);
    for (l) |w| most = @max(most, logit(w));
    var sum: f64 = 0;
    for (l) |w| sum += @exp(@as(f64, logit(w)) - most);
    const lse: f32 = @floatCast(most + @log(sum));
    var r: lanes.LogprobRow = .{ .token = pick, .logprob = logit(l[pick]) - lse, .count = top };
    var filled: usize = 0;
    for (l, 0..) |w, id| {
        const x = logit(w);
        if (filled == top and x <= r.logprobs[top - 1] + lse) continue;
        var at = @min(filled, top - 1);
        while (at > 0 and x > r.logprobs[at - 1] + lse) : (at -= 1) {
            r.ids[at] = r.ids[at - 1];
            r.logprobs[at] = r.logprobs[at - 1];
        }
        r.ids[at] = @intCast(id);
        r.logprobs[at] = x - lse;
        filled = @min(filled + 1, top);
    }
    r.count = @min(count, top);
    return r;
}

test "a logprob row: the normalizer, the best ids in order, ties to the lower id" {
    var l: [40]u16 = undefined;
    for (&l, 0..) |*w, i| w.* = @intCast(@as(u32, @bitCast(@as(f32, @floatFromInt(i % 7)))) >> 16);
    const r = row(&l, 6, 20);
    try std.testing.expectEqual(@as(u32, 6), r.ids[0]);
    try std.testing.expectEqual(@as(u32, 13), r.ids[1]);
    try std.testing.expect(r.logprobs[0] == r.logprob and r.logprobs[19] <= r.logprobs[18]);
}
