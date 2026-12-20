//! Muse-Glimmer-1.5-30B native HIP family registry adapter for `native/hip.zig`.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const api = @import("engine_api");
const serve = @import("hip_serve");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kern = @import("hip_kernels.zig");
const wts = @import("hip_weights.zig");
const kv_mod = @import("hip_kv.zig");
const sioq_mod = @import("hip_sioq.zig");
const fwd = @import("hip_forward.zig");
const be = @import("hip_backend.zig");
const vision_mod = @import("hip_vision.zig");

pub const VisionHandle = struct {
    io: std.Io,
    tower: *vision_mod.VisionTower,
    c: struct { image_token: u32 },
    markers: [3]u32,
    limits: struct { image_tokens: u32, max_images: u32 },

    pub fn prepare(self: *VisionHandle, a: Allocator, bytes: []const u8, max_tokens: u32) !vision_mod.media.PreparedImage {
        return vision_mod.media.prepareImage(self.io, a, &self.tower.cfg, bytes, max_tokens);
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.VisionNotEnabled => "Muse-Glimmer-1.5-30B vision on HIP requires --vision and loaded vision tower weights",
            error.MissingVisionConfig => "Muse-Glimmer-1.5-30B --vision requires a vision_config object in config.json",
            error.InvalidVisionGrid, error.InvalidVisionPixels, error.UnsupportedVisionHeadDim => "image/video grid or vision_config geometry does not match Muse-Glimmer-1.5 50L ViT (head_dim=96, merge=2)",
            else => null,
        };
    }
};

const Allocator = std.mem.Allocator;

pub const model_type = cfg_mod.model_type;
pub const also_model_types: []const []const u8 = &.{cfg_mod.text_type};
pub const formats: []const []const u8 = &.{"sioq"};
pub const default_context: i64 = 32768;
pub const prefill_step: u32 = @intCast(be.prompt_rows);
pub const slide_refusal = "--slide: Muse-Glimmer-1.5-30B does not learn on HIP";
pub const confidence_refusal = "--mtp-confidence: Muse-Glimmer-1.5-30B has no built-in draft head";
pub const reasoning = true;
pub const supports_kv_host = false;

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1) return "--tp: Muse-Glimmer-1.5-30B runs on one HIP GPU; serve with --tp 1";
    return null;
}

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    streams: usize,
    startup: []const u8,
    offer: serve.Offer,
};

const Owned = struct {
    gpa: Allocator,
    r: hip.Runtime,
    ctx: hip.Context,
    ops: kern.Ops,
    stream: hip.Stream,
    weights: wts.Weights,
    blas: ?hip.blas.Blas = null,
    vision_tower: ?vision_mod.VisionTower = null,
    vision_handle: ?VisionHandle = null,
    sioq_runner: sioq_mod.Runner,
    kv: kv_mod.KvCache,
    engine: fwd.Engine,
    served: be.MuseGlimmer,
    startup: []const u8,
};

fn refuse(a: Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) error{Refused} {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}

fn release(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    own.served.deinit();
    own.engine.deinit();
    own.kv.deinit();
    own.sioq_runner.deinit();
    if (own.vision_tower) |*vt| vt.deinit();
    if (own.blas) |*b| b.close();
    own.weights.deinit();
    own.stream.deinit();
    own.ops.unload();
    own.ctx.deinit();
    own.r.close();
    own.gpa.free(own.startup);
    own.gpa.destroy(own);
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: serve.Options, problem: *[]const u8) anyerror!Loaded {
    if (o.world > 1) return refuse(a, problem, "--tp {d}: Muse-Glimmer-1.5-30B runs on one HIP GPU", .{o.world});
    if (o.drafter != null) return refuse(a, problem, "--drafter: Muse-Glimmer-1.5-30B on HIP has no external drafter yet", .{});

    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;

    own.r = hip.Runtime.open() catch |err|
        return refuse(a, problem, "cannot open HIP runtime ({s})", .{@errorName(err)});
    errdefer own.r.close();

    own.ctx = hip.Context.init(&own.r, dev.index) catch |err|
        return refuse(a, problem, "cannot open HIP device {d} ({s})", .{ dev.index, @errorName(err) });
    errdefer own.ctx.deinit();

    own.ops = kern.Ops.load(&own.r) catch |err|
        return refuse(a, problem, "cannot load Muse-Glimmer HIP kernels ({s})", .{@errorName(err)});
    errdefer own.ops.unload();

    own.stream = try hip.Stream.init(&own.r);
    errdefer own.stream.deinit();

    const load_vision = (o.vision != null);
    own.weights = wts.loadWithVision(gpa, io, &own.r, dir, load_vision) catch |err|
        return refuse(a, problem, "cannot load Muse-Glimmer SiOQ v0.9.8 weights from {s} ({s})", .{ dir, @errorName(err) });
    errdefer own.weights.deinit();

    own.blas = null;
    errdefer if (own.blas) |*b| b.close();
    own.vision_tower = null;
    errdefer if (own.vision_tower) |*vt| vt.deinit();
    own.vision_handle = null;
    if (o.vision) |vo| {
        own.blas = hip.blas.Blas.open(own.stream) catch |err|
            return refuse(a, problem, "cannot open rocBLAS for Muse-Glimmer vision tower ({s})", .{@errorName(err)});
        own.vision_tower = vision_mod.VisionTower.init(gpa, io, &own.r, dir, &own.weights.sioq_pack) catch |err|
            return refuse(a, problem, "cannot load Muse-Glimmer 50L vision tower from {s} ({s})", .{ dir, @errorName(err) });
        const vt = &own.vision_tower.?;
        const max_toks: u32 = if (vo.image_tokens_set) vo.image_tokens else vt.cfg.max_image_tokens;
        own.vision_handle = .{
            .io = io,
            .tower = vt,
            .c = .{ .image_token = vt.cfg.image_token_id },
            .markers = .{ 200080, vt.cfg.image_token_id, 200081 },
            .limits = .{ .image_tokens = max_toks, .max_images = vo.max_images },
        };
    }

    const context = @min(@as(usize, o.window), own.weights.config.max_position);
    if (context == 0) return refuse(a, problem, "--context must be positive", .{});
    const chunk_rows: usize = @min(be.prompt_rows, context);

    const max_k = @max(own.weights.sioq_max_k, @as(u32, @intCast(own.weights.config.intermediate)));
    const max_n = @max(own.weights.sioq_max_n, @as(u32, @intCast(own.weights.config.intermediate)));
    own.sioq_runner = sioq_mod.Runner.init(
        &own.r,
        @intCast(chunk_rows),
        max_k,
        max_n,
        @intCast(layout.max_logit_rows),
        @intCast(own.weights.config.vocab),
    ) catch |err| return refuse(a, problem, "cannot initialize Muse-Glimmer SiOQ v0.9.8 HIP runner ({s})", .{@errorName(err)});
    errdefer own.sioq_runner.deinit();

    const pool = hip.admission.budget(gpa, io, own.ctx) catch |err|
        return refuse(a, problem, "cannot read HIP memory budget ({s})", .{@errorName(err)});
    const used_now = hip.usage(false).device;
    const room: u64 = pool.room(@intCast(used_now));
    const scratch = try layout.scratchBytes(&own.weights.config, chunk_rows);
    const kv_plan = try layout.kvPlanForChunk(&own.weights.config, context, chunk_rows);
    const per_slot_logits: u64 = be.MuseGlimmer.openBytes(own.weights.config.vocab, 1);
    const per_stream_total = try std.math.add(u64, kv_plan.stream_bytes, per_slot_logits);
    if (scratch >= room) {
        return refuse(a, problem, "HIP memory fits no Muse-Glimmer-1.5-30B stream after {d:.2} GiB weights", .{@as(f64, @floatFromInt(used_now)) / (1 << 30)});
    }
    const max_fit: usize = @intCast((room - scratch) / per_stream_total);
    if (max_fit == 0) {
        return refuse(a, problem, "HIP memory fits no Muse-Glimmer-1.5-30B stream at context {d}; lower --context", .{context});
    }
    const asked: usize = @intCast(std.math.clamp(o.streams, 1, be.round_rows));
    if (o.fixed and max_fit < asked) {
        return refuse(a, problem, "--parallel {d}: HIP memory fits at most {d} streams at context {d}", .{ asked, max_fit, context });
    }
    const streams = @min(asked, max_fit);

    own.kv = try kv_mod.KvCache.init(gpa, &own.r, own.stream, &own.weights.config, context, streams, chunk_rows);
    errdefer own.kv.deinit();

    own.engine = try fwd.Engine.initForDevice(gpa, &own.r, own.stream, &own.ops, &own.weights, &own.kv, &own.sioq_runner, chunk_rows, dev.index);
    if (own.blas) |*b| own.engine.blas = b;
    if (own.vision_tower) |*vt| own.engine.vision = vt;
    errdefer own.engine.deinit();

    own.served = try be.MuseGlimmer.init(gpa, &own.r, &own.engine);
    errdefer own.served.deinit();

    own.startup = try std.fmt.allocPrint(
        gpa,
        "muse_glimmer sioq-v0.9.8 hip={s} ctx={d} streams={d} weights={d:.2}GiB kv={d:.2}GiB skipped_vision={d} text_only={s}",
        .{
            hip.kernels.arch,
            context,
            streams,
            @as(f64, @floatFromInt(own.weights.device_bytes)) / (1 << 30),
            @as(f64, @floatFromInt(own.kv.totalBytes())) / (1 << 30),
            own.weights.ignored_vision_tensors,
            if (own.vision_tower != null) "false" else "true",
        },
    );
    std.debug.print("[tensorfold] {s}\n", .{own.startup});

    const vh_ptr: ?*VisionHandle = if (own.vision_handle) |*vh| vh else null;
    return .{
        .backend = own.served.backend(),
        .facts = own.served.facts(),
        .rows = @intCast(be.max_window),
        .ctx = own,
        .deinit = release,
        .streams = streams,
        .startup = own.startup,
        .offer = .{
            .window = @intCast(context),
            .vision = blk: {
                var v = serve.vision.offer(vh_ptr);
                if (v) |*vis| vis.wrap = .{ 200080, 200081 };
                break :blk v;
            },
        },
    };
}

pub fn follow(a: Allocator, _: Allocator, _: std.Io, _: hip.Device, _: []const u8, _: serve.Options, problem: *[]const u8) anyerror!void {
    return refuse(a, problem, "Muse-Glimmer-1.5-30B runs on one HIP GPU (--tp 1)", .{});
}
