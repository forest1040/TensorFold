//! Native Metal host adapter for Amazon-FMR/Ergo (`model_type == "ergo"`, `SIOQ0001 v0.9.8`).
//!
//! Opens real `SIOQ0001 v0.9.8` `Ergo` packs (`3.4bpw-nax`, `1M-nax`, `DynaMoE-nax`) via
//! zero-copy `mmap` + `newBufferWithBytesNoCopy`, selects BF16 or Q8 hybrid KV cache
//! automatically from host RAM headroom, holds weights/scratch in a Metal residency set,
//! and serves requests through `lanes.Backend` (`ergo/{state,model,layer,backend}.zig`).
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const ergo = @import("ergo");
const ergo_state = @import("ergo/state.zig");
const ergo_model = @import("ergo/model.zig");
const ergo_layer = @import("ergo/layer.zig");
const ergo_backend = @import("ergo/backend.zig");
const A = std.mem.Allocator;
const GiB: u64 = 1 << 30;
const runtime_reserve_bytes: u64 = 24 * GiB;

const Host = struct {
    gpa: A,
    model: *ergo_model.Model,
    metal: *ergo_backend.Metal,
    resident: ?mtl.resident.Resident = null,
    warm: mtl.keepalive.Target = undefined,
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        h.core.deinit();
        h.config.deinit(h.gpa);
        h.metal.setResident(null);
        if (h.resident) |*r| r.deinit();
        h.metal.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }
};

fn explainErr(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.GreedyOnly => "Ergo: native SIOQ0001 v0.9.8 Metal backend decodes greedily only (send temperature 0)",
        error.ContextFull => "Ergo: prompt + max_tokens exceed the configured --context window",
        else => null,
    };
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.vision != null) return "Ergo: image input is not supported by this text adapter";
    if (o.prompt_int8) return "Ergo: --prompt-int8 is not supported by this adapter";
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off)
        return "Ergo: learned states and on-disk prompt states are not implemented";
    if (o.speed_up != null) return "Ergo: single-host SIOQ0001 v0.9.8 Metal serving only; --speed-up is not yet wired";
    if (o.loops != null) return "Ergo: --loops is for a looped model, not Ergo's fixed 64-layer graph";
    return null;
}

fn inferSku(payload_bytes: u64) ergo.forward_plan.SkuKind {
    // 3.4bpw-nax is ~437.4 GiB; 1M-nax targets ~350-380 GiB; smaller packs default to DynaMoE.
    if (payload_bytes >= 400 * GiB) return .nax_3p4bpw;
    if (payload_bytes >= 300 * GiB) return .nax_1m;
    return .nax_dynamoe;
}

pub fn open(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    const cfg_path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(4 << 20)) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Ergo: cannot read {s} ({s})", .{ cfg_path, @errorName(err) });
        return null;
    };
    defer a.free(cfg_bytes);
    const cfg = ergo.serving_config.Config.parse(gpa, cfg_bytes) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Ergo: invalid config.json ({s})", .{@errorName(err)});
        return null;
    };
    if (!ergo.sioq_v098.hasV098Container(io, o.dir)) {
        problem.* = "Ergo: expected a SIOQ0001 v0.9.8 NAX container (model-00000.sioq); BF16/TFQ5 Metal serving is not yet wired";
        return null;
    }
    var mf = ergo.sioq_v098.openManifest(gpa, io, o.dir, cfg) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Ergo: invalid SIOQ0001 v0.9.8 container ({s})", .{@errorName(err)});
        return null;
    };
    var owns_mf = true;
    errdefer if (owns_mf) mf.deinit(gpa);
    if (!mf.isComplete(cfg)) {
        problem.* = "Ergo: SIOQ0001 v0.9.8 manifest is incomplete (missing embeddings, norms, lm_head, or layer tensors)";
        return null;
    }

    var ram: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (platform.sysctlByName("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    const sku = inferSku(mf.total_payload_bytes);
    const ctx_tokens: u32 = @intCast(@max(1, @min(o.context orelse 32768, cfg.max_position_embeddings)));
    var kv_is_q8: bool = o.kv8;
    var kv_budget_bytes: u64 = 0;
    if (ram > 0) {
        if (!kv_is_q8) {
            const b_bf16 = ergo.forward_plan.planKvBudget(cfg, sku, mf.total_payload_bytes, ram, ctx_tokens, .bf16, runtime_reserve_bytes);
            if (!b_bf16.fits) kv_is_q8 = true;
        }
        const kv_dt: ergo.forward_plan.KvDtype = if (kv_is_q8) .q8 else .bf16;
        const b = ergo.forward_plan.planKvBudget(cfg, sku, mf.total_payload_bytes, ram, ctx_tokens, kv_dt, runtime_reserve_bytes);
        if (!b.fits) {
            problem.* = try std.fmt.allocPrint(a, "Ergo: {d:.2} GiB weights + {d:.2} GiB {s} KV + 24 GiB reserve exceed {d:.2} GiB RAM at --context {d}", .{
                @as(f64, @floatFromInt(mf.total_payload_bytes)) / GiB,
                @as(f64, @floatFromInt(b.kv_bytes)) / GiB,
                if (kv_is_q8) "Q8" else "BF16",
                @as(f64, @floatFromInt(ram)) / GiB,
                ctx_tokens,
            });
            return null;
        }
        kv_budget_bytes = b.kv_bytes + @as(u64, @intCast(@max(b.headroom_bytes, 0)));
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    // Transfer ownership of `mf` into `ergo_model.Model` (prevents double-free on Model.load error).
    owns_mf = false;
    const model = ergo_model.Model.load(gpa, io, o.dir, cfg, mf, kv_is_q8) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Ergo: cannot load SIOQ0001 v0.9.8 Metal runtime ({s})", .{@errorName(err)});
        return null;
    };
    errdefer model.deinit();

    const capacity: usize = @intCast(ctx_tokens);
    const streams: u32 = @intCast(@max(1, o.lanes));
    const metal = ergo_backend.Metal.init(gpa, model, .{
        .capacity = capacity,
        .streams = streams,
        .budget = kv_budget_bytes,
    }) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Ergo: cannot initialize Metal backend ({s})", .{@errorName(err)});
        return null;
    };
    errdefer metal.deinit();

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.model = model;
    h.metal = metal;
    h.config = try lanes.Config.init(gpa, metal.facts(), 1, 0);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .name = "ergo-sioq-v098",
        .lanes = streams,
        .context_window = ctx_tokens,
        .prefill_step = ergo_state.prompt_rows,
        .decode_share = o.decode_share,
        .greedy_only = true,
    });
    h.host.explain = .{ .text = explainErr };

    var list: std.ArrayList(mtl.Buffer) = .empty;
    defer list.deinit(gpa);
    try metal.appendBuffers(&list);
    h.resident = try mtl.resident.Resident.hold(gpa, io, model.device, model.queue, list.items, "ergo");
    if (h.resident) |*r| {
        metal.setResident(r.follow());
        h.warm = r.target();
    } else h.warm = .{ .queue = model.queue };
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };

    try h.host.start();
    errdefer h.host.stop();
    std.log.info(
        "Ergo (SIOQ0001 v0.{d}.{d}, {s}) loaded in {d:.1} s, {d} shards, {d:.2} GiB payload, {s} KV, context {d} tokens, {d} stream(s)",
        .{
            model.manifest.version_major,
            model.manifest.version_minor,
            @tagName(sku),
            model.load_seconds,
            model.manifest.shard_count,
            @as(f64, @floatFromInt(model.totalBytes())) / GiB,
            if (kv_is_q8) "Q8" else "BF16",
            ctx_tokens,
            streams,
        },
    );
    _ = ergo_layer;
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

test "Ergo native adapter: refuses unsupported options before reading config.json" {
    var why: []const u8 = "";
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, .{ .dir = "missing", .model_type = "ergo", .vision = .{} }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "Ergo: image input");
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, .{ .dir = "missing", .model_type = "ergo", .prompt_int8 = true }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "Ergo: --prompt-int8");
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, .{ .dir = "missing", .model_type = "ergo", .speed_up = "pair.json" }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "Ergo: single-host");
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, .{ .dir = "missing", .model_type = "ergo", .learn = "/x" }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "Ergo: learned states");
    // --kv8 is now accepted (passes refusal check and fails on missing config.json instead).
    try std.testing.expect(refusal(.{ .dir = "missing", .model_type = "ergo", .kv8 = true }) == null);
}
