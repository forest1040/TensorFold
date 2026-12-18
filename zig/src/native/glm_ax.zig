//! GLM-5.3 on MLX affine weights served by the lane host on one Mac, contexts as far as its cache budget reaches.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const s5 = tf.glm_ax;
const lanes = tf.lanes;
const Resident = @import("resident.zig").Resident;

const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *s5.Model,
    metal: *s5.backend.Metal,
    warm: mtl.keepalive.Target = undefined, // the residency set's, or the bare queue's, for the lane host's idle ticker
    resident: ?Resident = null, // weights and scratch kept wired between requests, inside the load limit
    limit: ?u64 = null, // GLM_AX_LOAD_LIMIT_GB's bytes, when set: the residency set's ceiling
    config: lanes.Config,
    dspark: ?*s5.dspark.Drafter,
    dflash2: ?*s5.dflash2.Drafter,
    wrap: ?lanes.drafted.Drafted,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null, // kept prompt states, in what the streams' caches leave of the budget
    cache_cap: u64 = 0, // --prompt-cache-gib's bytes (the budget when unset)

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        h.config.deinit(h.gpa);
        s5.residency.drop(h);
        if (h.wrap) |*w| w.deinit();
        if (h.dspark) |d| d.deinit();
        if (h.dflash2) |d| d.deinit();
        h.metal.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }
};

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    const prompt_rows: u32 = if (std.c.getenv("GLM_AX_PREFILL_ROWS")) |raw| rows: {
        const value = std.mem.span(raw);
        if (std.mem.eql(u8, value, "8192")) break :rows 8192;
        if (std.mem.eql(u8, value, "4096")) break :rows 4096;
        if (std.mem.eql(u8, value, "2048")) break :rows s5.state.prompt_rows;
        problem.* = "GLM_AX_PREFILL_ROWS supports 2048, 4096 or 8192";
        return null;
    } else s5.state.prompt_rows;
    if (std.c.getenv("GLM_AX_PROMPT_SCORE_STRIPE") != null and
        s5.state.promptStripe() != 64 and s5.state.promptStripe() != 128)
    {
        problem.* = "GLM_AX_PROMPT_SCORE_STRIPE supports 64 or 128 query rows";
        return null;
    }
    if (std.c.getenv("GLM_AX_PACK_EXPERT_LAYERS") != null and o.lanes > 1) {
        problem.* = "the packed expert coefficient workspace requires --parallel 1";
        return null;
    }
    if (std.c.getenv("GLM_AX_PROMPT_NEIGHBOR_KV") != null and
        (s5.state.promptStripe() == 0 or std.c.getenv("GLM_AX_PROMPT_SPLIT_SCORES") == null))
    {
        problem.* = "neighbor KV packing requires split prompt scores and a 64- or 128-row stripe";
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const model = s5.Model.load(gpa, io, o.dir, .{ .mtp = o.drafts, .require_mtp = o.drafts }) catch |err| {
        problem.* = if (err == error.GlmMtpHeadMissing) try std.fmt.allocPrint(a, "drafts are on but {s} has no GLM-5.3 MTP head under mtp.* names: serve it with --no-drafts, or the folder that holds the head", .{o.dir}) else try std.fmt.allocPrint(a, "the native GLM-5.3 (MLX affine) engine cannot load this checkpoint ({s})", .{@errorName(err)});
        return null;
    };
    errdefer model.deinit();
    var ram: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    const text: ?[]const u8 = if (std.c.getenv("GLM_AX_LOAD_LIMIT_GB")) |v| std.mem.span(v) else null;
    const c = &model.config; // the decode window's and the prompt chunk's buffers, scores sized for the context
    const want: usize = @as(usize, @intCast(@max(1, @min(o.context orelse 16384, s5.config.max_context)))) + s5.state.window_rows + 2;
    const prompt_scratch = s5.state.scratchBytes(c, want, prompt_rows);
    const scratch: u64 = s5.state.scratchBytes(c, want, s5.state.window_rows) + prompt_scratch;
    std.log.info("glm_ax: prefill chunk {d} rows, prompt scratch {d} bytes at capacity {d}", .{ prompt_rows, prompt_scratch, want });
    const packed_meta_bytes: usize = if (model.weights.packed_meta) |buf| buf.length() else 0;
    const budget = s5.budget.caches(ram, model.device.maxWorkingSet(), text, model.checkpoint.residentBytes() + model.prompt_output_bytes + packed_meta_bytes + scratch) catch {
        model.deinit();
        problem.* = "GLM_AX_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0 and at most this Mac's RAM, or unset it for 75% of RAM";
        return null;
    };
    // prefillFn reserves one extra position for the verification window.
    const fits = s5.budget.longest(c, budget, s5.config.max_context + 1) -| 1;
    const window: i64 = o.context orelse @intCast(@min(fits, 16384));
    if (window < 1 or window > s5.config.max_context) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside the GLM-5.3 window of 1 through {d} tokens", .{ window, s5.config.max_context });
        model.deinit();
        return null;
    }
    if (window > fits) {
        const required = s5.state.cacheBytes(c, @as(usize, @intCast(window)) + 1);
        problem.* = try std.fmt.allocPrint(a, "--context {d}: BF16 stream cache requires {d} bytes, {d} bytes available under the load limit (at most {d} tokens before draft vocabulary). Weights {d} bytes, scratch {d} bytes, Metal working set {d} bytes", .{ window, required, budget, fits, model.checkpoint.residentBytes(), scratch, model.device.maxWorkingSet() });
        model.deinit(); // after the message, so a failed allocation leaves the model to the errdefer
        return null;
    }
    std.log.info("glm_ax: GLM-5.3 (MLX 4-bit) loaded in {d:.1} s, {d:.1} GiB of weights, {d:.1} GiB for caches, context up to {d} tokens, MTP head {s}", .{ model.load_seconds, @as(f64, @floatFromInt(model.checkpoint.residentBytes())) / (1 << 30), @as(f64, @floatFromInt(budget)) / (1 << 30), window, if (model.config.mtp > 0) "on" else "off" });
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.resident = null;
    h.limit = if (text != null) (s5.budget.limit(ram, model.device.maxWorkingSet(), text) catch null) else null;
    h.metal = try s5.backend.Metal.init(gpa, model, .{ .capacity = want, .streams = @max(o.lanes, 1), .budget = budget, .prompt_rows = prompt_rows });
    errdefer h.metal.deinit();
    try h.metal.warm();
    h.dspark = null;
    h.dflash2 = null;
    h.wrap = null;
    const dspark = std.c.getenv("GLM_AX_DSPARK");
    const dflash = std.c.getenv("GLM_AX_DFLASH2");
    if (dspark != null and dflash != null) return error.AmbiguousGlmDrafter;
    if (dspark != null or dflash != null) {
        if (!o.drafts or o.prompt_cache_gib != 0) return error.NativeDrafterRequiresColdPrompts;
        model.window_costs = h.metal.window_prices[0..h.metal.priced_widths];
    }
    if (dspark) |dir| h.dspark = try s5.dspark.Drafter.init(gpa, io, model, std.mem.span(dir));
    errdefer if (h.dspark) |d| d.deinit();
    if (dflash) |dir| h.dflash2 = try s5.dflash2.Drafter.init(gpa, io, model, std.mem.span(dir));
    errdefer if (h.dflash2) |d| d.deinit();
    inline for (.{ h.dspark, h.dflash2 }) |optional| {
        if (optional) |d| {
            var auxiliary_bytes = d.ckpt.residentBytes() + d.laneBytes() * h.metal.options.streams;
            for (d.s) |buf| auxiliary_bytes += buf.length();
            if (auxiliary_bytes >= budget) return error.GlmDrafterExceedsBudget;
            h.metal.options.budget -= auxiliary_bytes;
        }
    }
    const helper = if (h.dspark) |d| d.drafter() else if (h.dflash2) |d| d.drafter() else null;
    if (helper) |head| h.wrap = try lanes.drafted.Drafted.init(gpa, h.metal.backend(), head);
    errdefer if (h.wrap) |*w| w.deinit();
    const target_facts = h.metal.facts();
    h.config = try lanes.Config.init(gpa, if (h.wrap) |*w| w.facts(target_facts) else target_facts, s5.state.window_rows, s5.state.window_rows - 1);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, if (h.wrap) |*w| w.backend() else h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = o.lanes, .context_window = @intCast(window), .prefill_step = prompt_rows, .decode_share = o.decode_share, .structures = true, .logprobs = true });
    h.cache = null;
    h.cache_cap = if (o.prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else budget;
    if (h.cache_cap > 0) {
        const M = s5.backend.Metal;
        // the MTP head keys row at-1 with token at; prompt chunks change arithmetic with their rows
        const rules: api.prompt_cache.Rules = .{ .lookahead = @intFromBool(model.config.mtp > 0), .planned = true, .grid = prompt_rows, .min_prompt = 0 };
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h.metal, .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop } }, rules, @min(h.cache_cap, budget));
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
        h.metal.room = .{ .ctx = h, .fit = fitCache };
    }
    errdefer if (h.cache) |*store| store.deinit();
    try s5.residency.hold(h);
    errdefer s5.residency.drop(h);
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

/// Metal.room's fit: the kept states' budget is what the streams leave, at most the cap; the least valuable go first.
fn fitCache(ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void {
    const h: *Host = @ptrCast(@alignCast(ctx));
    const store = if (h.cache) |*owned| owned else return;
    store.budget = @min(h.cache_cap, bytes);
    const Left = struct {
        s: *const api.prompt_cache.Store,
        pub fn fits(l: @This()) bool {
            return l.s.held <= l.s.budget;
        }
    };
    _ = store.giveBack(restoring, prompt, Left{ .s = store });
}
