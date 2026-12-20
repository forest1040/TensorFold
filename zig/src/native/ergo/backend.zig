//! Native Ergo `lanes.Backend` adapter: single-host greedy decoding + chunked prefill
//! over `SIOQ0001 v0.9.8` `Ergo` packs (`3.4bpw-nax`, `1M-nax`, `DynaMoE-nax`).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("tensorfold").lanes;
const be = lanes.backend;
const st = @import("state.zig");
const layer = @import("layer.zig");
const Model = @import("model.zig").Model;

pub const Options = struct {
    capacity: usize,
    streams: u32 = 1,
    budget: u64 = 0,
};

const ring_cap: usize = 4096;

pub const Metal = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    scratch: st.Scratch,
    prompt: st.Scratch,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    follow: ?mtl.ResidencySet.Follow = null,
    held: u64 = 0,
    tokens: [ring_cap]u32 = undefined,
    puts: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        var scratch = try st.Scratch.init(model.device, model.config, st.window_rows);
        errdefer scratch.deinit();
        var prompt = try st.Scratch.init(model.device, model.config, st.prompt_rows);
        errdefer prompt.deinit();
        out.* = .{
            .gpa = gpa,
            .model = model,
            .options = options,
            .scratch = scratch,
            .prompt = prompt,
        };
        return out;
    }

    pub fn deinit(self: *Metal) void {
        self.setResident(null);
        var it = self.caches.valueIterator();
        while (it.next()) |cp| {
            cp.*.deinit();
            self.gpa.destroy(cp.*);
        }
        self.caches.deinit(self.gpa);
        self.scratch.deinit();
        self.prompt.deinit();
        self.gpa.destroy(self);
    }

    pub fn setResident(self: *Metal, hook: ?mtl.ResidencySet.Follow) void {
        if (self.follow) |f| {
            var list: std.ArrayList(mtl.Buffer) = .empty;
            defer list.deinit(self.gpa);
            self.scratch.appendBuffers(self.gpa, &list) catch {};
            self.prompt.appendBuffers(self.gpa, &list) catch {};
            for (list.items) |b| f.leave(f.ctx, b);
        }
        self.follow = hook;
        if (hook) |f| {
            var list: std.ArrayList(mtl.Buffer) = .empty;
            defer list.deinit(self.gpa);
            self.scratch.appendBuffers(self.gpa, &list) catch {};
            self.prompt.appendBuffers(self.gpa, &list) catch {};
            for (list.items) |b| f.join(f.ctx, b);
        }
        var it = self.caches.valueIterator();
        while (it.next()) |cp| cp.*.setResident(hook);
    }

    pub fn appendBuffers(self: *const Metal, list: *std.ArrayList(mtl.Buffer)) !void {
        try self.model.appendBuffers(self.gpa, list);
        try self.scratch.appendBuffers(self.gpa, list);
        try self.prompt.appendBuffers(self.gpa, list);
        var it = self.caches.valueIterator();
        while (it.next()) |cp| try cp.*.appendBuffers(self.gpa, list);
    }

    pub fn facts(self: *const Metal) lanes.Model {
        return .{
            .exact_width = 1,
            .gpu_tokens = false,
            .hidden_rows = true,
            .batch_rows = 1,
            .mtp = false,
            .speculate = false,
            .speculate_early = false,
            .drafts = 1,
            .max_streams = self.options.streams,
            .streams_exact = true,
        };
    }

    pub fn backend(self: *Metal) be.Backend {
        return .{
            .ptr = self,
            .vtable = &.{
                .prefill = prefillFn,
                .first = firstFn,
                .queue = queueFn,
                .read = readFn,
                .verify = verifyFn,
                .keep = keepFn,
                .draft = draftFn,
                .release = releaseFn,
                .reports_fill = true,
            },
        };
    }

    fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    fn put(self: *Metal, tok: u32) u64 {
        const h = self.puts;
        self.tokens[h % ring_cap] = tok;
        self.puts += 1;
        return h;
    }

    fn cacheOf(self: *Metal, s: *lanes.Stream) !*st.Cache {
        return self.caches.get(s) orelse error.UnknownErgoStream;
    }

    fn runStep(self: *Metal, cache: *st.Cache, s: *const st.Scratch, ids: []const u32, start_pos: u32, want_logits: bool) !u32 {
        const rows: u32 = @intCast(ids.len);
        const ids_buf = s.ids.slice(u32, rows);
        const pos_buf = s.positions.slice(u32, rows);
        for (ids, 0..) |tok, i| {
            ids_buf[i] = tok;
            pos_buf[i] = start_pos + @as(u32, @intCast(i));
        }
        s.ids.didModifyAll();
        s.positions.didModifyAll();

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = self.model.queue.commandBuffer();
        const enc = cb.compute(.serial);
        try layer.encodeForward(enc, self.model, cache, s, rows, want_logits);
        enc.end();
        cb.commit();
        try cb.waitWithin(600_000);
        if (cb.failure()) |msg| {
            std.log.err("ergo metal command buffer failed: {s}", .{msg});
            return error.MetalCommandFailed;
        }
        cache.len = start_pos + rows;
        if (!want_logits) return 0;
        return cache.argmax_out.slice(u32, 1)[0];
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const self = cast(ptr);
        if (s.sampling) |p| if (p.temperature > 0) return error.GreedyOnly;
        const prompt = s.prompt();
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len + s.max_new + 1 > self.options.capacity) return error.ContextFull;

        const kv_bytes = st.kvCacheBytes(self.model.config, self.options.capacity, self.model.kv_is_q8);
        if (self.options.budget > 0 and self.held + kv_bytes > self.options.budget) return error.OutOfMemory;

        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try st.Cache.init(self.gpa, self.model.device, self.model.config, self.options.capacity, self.model.kv_is_q8);
        errdefer cache.deinit();
        cache.setResident(self.follow);
        try self.caches.put(self.gpa, s, cache);
        self.held += kv_bytes;

        s.cached = 0;
        s.fill_at.store(0, .monotonic);
        var at: usize = 0;
        while (at < prompt.len) {
            const take = @min(st.prompt_rows, prompt.len - at);
            const is_last = (at + take == prompt.len);
            const scr = if (take <= st.window_rows) &self.scratch else &self.prompt;
            _ = try self.runStep(cache, scr, prompt[at .. at + take], @intCast(at), is_last);
            at += take;
            s.cached = @intCast(at);
            s.fill_at.store(@intCast(at), .monotonic);
        }
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(s);
        if (position != cache.len) return error.PositionMismatch;
        return self.put(cache.argmax_out.slice(u32, 1)[0]);
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(s);
        if (position != cache.len) return error.PositionMismatch;
        const tok: u32 = switch (feed) {
            .value => |t| t,
            .handle => |h| self.tokens[h % ring_cap],
        };
        const next_tok = try self.runStep(cache, &self.scratch, &.{tok}, @intCast(position), true);
        return self.put(next_tok);
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const self = cast(ptr);
        if (handle >= self.puts or self.puts - handle > ring_cap) return error.StaleHandle;
        return self.tokens[handle % ring_cap];
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const self = cast(ptr);
        for (windows, 0..) |w, i| {
            const cache = try self.cacheOf(w.stream);
            const n_rows = w.rows();
            if (n_rows == 0 or w.positions.len < n_rows) return error.BadWindow;
            // Row 0 is w.pending; subsequent rows come from w.tokens (held drafts are unused since drafts=1, exact_width=1).
            var last_tok: u32 = 0;
            for (0..n_rows) |r| {
                const feed_tok: u32 = if (r == 0) w.pending else w.tokens[r - 1];
                const next_tok = try self.runStep(cache, &self.scratch, &.{feed_tok}, @intCast(w.positions[r]), true);
                if (r < out[i].sampled.len) out[i].sampled[r] = next_tok;
                last_tok = next_tok;
            }
            if (out[i].drafts.len > 0) out[i].drafts[0] = last_tok;
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const self = cast(ptr);
        for (windows, 0..) |w, i| {
            const cache = try self.cacheOf(w.stream);
            const kept = if (i < paths.len) paths[i].len else w.rows();
            if (w.positions.len > 0) {
                cache.len = @intCast(w.positions[0] + kept);
            }
        }
    }

    fn draftFn(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {}

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = cast(ptr);
        if (self.caches.fetchRemove(s)) |kv| {
            const kv_bytes = st.kvCacheBytes(self.model.config, kv.value.capacity, kv.value.kv_is_q8);
            self.held -|= kv_bytes;
            kv.value.deinit();
            self.gpa.destroy(kv.value);
        }
    }
};
