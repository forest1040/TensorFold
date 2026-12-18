//! Kimi-K3.1-Pro DSpark Drafter (Inferact/Kimi-K3.1-Pro-DSpark, Speculators DSparkDraftModel):
//!   - 5 Qwen3 dense sliding-window (2048) GQA layers (96 Q / 16 KV, head_dim 64, hidden 7168, ffn 14336)
//!   - Zero-copy mmap of model.safetensors (~4.62 GiB BF16) + reuses target's embed_tokens & pre-interleaved lm_head
//!   - Rank-512 vanilla Markov head over top-32 base logits + confidence head
//!   - Plugs directly into lanes.drafted.Drafted with prefill_warm_last_row = true
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("safetensors");
const kernels = @import("kernels.zig");
const Graph = @import("graph.zig").Graph;
const Kernels = kernels.Kernels;
const Ref = kernels.Ref;
const dr = lanes.drafter;
const Stream = lanes.Stream;

pub const max_block: u32 = 8;
pub const max_blocks: u32 = 8;
const absorb_rows: usize = 64;
const top_k: u32 = 32;

pub const Config = struct {
    layers: u32 = 5,
    heads: u32 = 96,
    kv_heads: u32 = 16,
    head_dim: u32 = 64,
    hidden: u32 = 7168,
    ffn: u32 = 14336,
    window: u32 = 2048,
    block: u32 = 7,
    mask: u32 = 163839,
    rank: u32 = 512,
    vocab: u32 = 163840,
    taps: [5]u32 = .{ 75, 79, 83, 87, 91 },
    theta: f32 = 10000.0,
    eps: f32 = 1e-5,

    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 << 20));
        defer gpa.free(bytes);
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.BadDSparkConfig;
        const o = doc.value.object;
        const tl = o.get("transformer_layer_config") orelse return error.BadDSparkConfig;
        if (tl != .object) return error.BadDSparkConfig;
        const tc = tl.object;

        const getInt = struct {
            fn f(m: std.json.ObjectMap, k: []const u8) !u32 {
                const v = m.get(k) orelse return error.BadDSparkConfig;
                if (v != .integer or v.integer <= 0) return error.BadDSparkConfig;
                return @intCast(v.integer);
            }
            fn fl(v: ?std.json.Value) !f32 {
                return switch (v orelse return error.BadDSparkConfig) {
                    .integer => |i| @floatFromInt(i),
                    .float => |q| @floatCast(q),
                    else => error.BadDSparkConfig,
                };
            }
        };

        const rope = tc.get("rope_parameters") orelse return error.BadDSparkConfig;
        if (rope != .object) return error.BadDSparkConfig;

        var c = Config{
            .layers = try getInt.f(tc, "num_hidden_layers"),
            .heads = try getInt.f(tc, "num_attention_heads"),
            .kv_heads = try getInt.f(tc, "num_key_value_heads"),
            .head_dim = try getInt.f(tc, "head_dim"),
            .hidden = try getInt.f(tc, "hidden_size"),
            .ffn = try getInt.f(tc, "intermediate_size"),
            .window = try getInt.f(tc, "sliding_window"),
            .vocab = try getInt.f(tc, "vocab_size"),
            .block = try getInt.f(o, "block_size"),
            .mask = try getInt.f(o, "mask_token_id"),
            .rank = try getInt.f(o, "markov_rank"),
            .theta = try getInt.fl(rope.object.get("rope_theta")),
            .eps = try getInt.fl(tc.get("rms_norm_eps")),
        };

        const tap_off: i64 = blk: {
            const v = std.c.getenv("TF_K3_DSPARK_TAP_OFFSET") orelse break :blk 1;
            break :blk std.fmt.parseInt(i64, std.mem.span(v), 10) catch 1;
        };
        const ids = o.get("aux_hidden_state_layer_ids") orelse return error.BadDSparkConfig;
        if (ids != .array or ids.array.items.len != c.taps.len) return error.UnsupportedDSpark;
        for (ids.array.items, &c.taps) |x, *y| {
            if (x != .integer or x.integer < tap_off) return error.BadDSparkConfig;
            y.* = @intCast(x.integer - tap_off);
        }
        if (c.head_dim != 64 or c.layers > 8 or c.block > max_block or c.heads % c.kv_heads != 0 or c.rank % 32 != 0)
            return error.UnsupportedDSpark;
        return c;
    }
};

const Mat = struct {
    ref: Ref,
    scale: ?Ref = null,
    is_q4: bool = false,
};

const Layer = struct {
    in_norm: Ref,
    post_norm: Ref,
    q_norm: Ref,
    k_norm: Ref,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
};

const Weights = struct {
    map: mtl.MappedFile,
    buf: mtl.Buffer,
    fc: Mat,
    hidden_norm: Ref,
    norm: Ref,
    w1: Ref,
    w2: Ref,
    cw: Ref,
    cb: Ref,
    layers: [8]Layer,

    fn load(gpa: std.mem.Allocator, device: mtl.Device, dir: []const u8, c: *const Config) !Weights {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const map = blk: {
            if (std.c.getenv("TF_K3_DSPARK_WEIGHTS")) |env_name| {
                const p = try std.fs.path.join(a, &.{ dir, std.mem.span(env_name) });
                break :blk try mtl.MappedFile.open(try a.dupeSentinel(u8, p, 0));
            }
            const sioq_p = try std.fs.path.join(a, &.{ dir, "model_sioq.safetensors" });
            if (mtl.MappedFile.open(try a.dupeSentinel(u8, sioq_p, 0))) |m| {
                break :blk m;
            } else |_| {}
            const path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
            break :blk try mtl.MappedFile.open(try a.dupeSentinel(u8, path, 0));
        };
        errdefer map.deinit();
        if (map.size < 8) return error.BadSafetensors;
        const hlen = try st.headerSize(std.mem.readInt(u64, map.bytes[0..8], .little), map.size);
        const data = 8 + hlen;
        const parsed = try st.parseHeaderPrefix(a, map.bytes[8..data], map.size - data, "");
        const buf = try device.bufferNoCopy(map.bytes.ptr, map.size, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer buf.deinit();

        const get = struct {
            fn f(p: @TypeOf(parsed), b: mtl.Buffer, d_off: usize, name: []const u8, expect_elems: usize) !Ref {
                const e = p.get(name) orelse {
                    std.log.err("kimi dspark missing tensor {s}", .{name});
                    return error.MissingDSparkTensor;
                };
                if (e.dtype != .bf16 or (e.end - e.begin) != expect_elems * 2) {
                    std.log.err("kimi dspark bad tensor {s} (bytes={d}, expect={d})", .{ name, e.end - e.begin, expect_elems * 2 });
                    return error.UnexpectedDSparkTensor;
                }
                return .{ .buf = b, .off = d_off + e.begin };
            }
            fn mat(alloc: std.mem.Allocator, p: @TypeOf(parsed), b: mtl.Buffer, d_off: usize, name: []const u8, rows_n: usize, cols_k: usize) !Mat {
                const q4w_name = try std.fmt.allocPrint(alloc, "{s}.q4_w", .{name});
                const q4s_name = try std.fmt.allocPrint(alloc, "{s}.q4_s", .{name});
                if (p.get(q4w_name)) |ew| {
                    const es = p.get(q4s_name) orelse return error.MissingDSparkTensor;
                    if (ew.dtype != .u8 or es.dtype != .f16 or (ew.end - ew.begin) != rows_n * (cols_k / 2) or (es.end - es.begin) != rows_n * (cols_k / 32) * 2)
                        return error.UnexpectedDSparkTensor;
                    return .{ .ref = .{ .buf = b, .off = d_off + ew.begin }, .scale = .{ .buf = b, .off = d_off + es.begin }, .is_q4 = true };
                }
                const q8w_name = try std.fmt.allocPrint(alloc, "{s}.q8_w", .{name});
                const q8s_name = try std.fmt.allocPrint(alloc, "{s}.q8_s", .{name});
                if (p.get(q8w_name)) |ew| {
                    const es = p.get(q8s_name) orelse return error.MissingDSparkTensor;
                    if (ew.dtype != .i8 or es.dtype != .f16 or (ew.end - ew.begin) != rows_n * cols_k or (es.end - es.begin) != rows_n * (cols_k / 64) * 2)
                        return error.UnexpectedDSparkTensor;
                    return .{ .ref = .{ .buf = b, .off = d_off + ew.begin }, .scale = .{ .buf = b, .off = d_off + es.begin }, .is_q4 = false };
                }
                return .{ .ref = try f(p, b, d_off, name, rows_n * cols_k) };
            }
        };

        const h: usize = c.hidden;
        const qw: usize = @as(usize, c.heads) * c.head_dim;
        const kvw: usize = @as(usize, c.kv_heads) * c.head_dim;
        var w: Weights = .{
            .map = map,
            .buf = buf,
            .fc = try get.mat(a, parsed, buf, data, "fc.weight", h, h * c.taps.len),
            .hidden_norm = try get.f(parsed, buf, data, "hidden_norm.weight", h),
            .norm = try get.f(parsed, buf, data, "norm.weight", h),
            .w1 = try get.f(parsed, buf, data, "markov_head.markov_w1.weight", @as(usize, c.vocab) * c.rank),
            .w2 = try get.f(parsed, buf, data, "markov_head.markov_w2.weight", @as(usize, c.vocab) * c.rank),
            .cw = try get.f(parsed, buf, data, "confidence_head.proj.weight", h + c.rank),
            .cb = try get.f(parsed, buf, data, "confidence_head.proj.bias", 1),
            .layers = undefined,
        };
        for (0..c.layers) |i| {
            var nb: [128]u8 = undefined;
            const nm = struct {
                fn s(b_: []u8, li: usize, tail: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(b_, "layers.{d}.{s}", .{ li, tail });
                }
            }.s;
            w.layers[i] = .{
                .in_norm = try get.f(parsed, buf, data, try nm(&nb, i, "input_layernorm.weight"), h),
                .post_norm = try get.f(parsed, buf, data, try nm(&nb, i, "post_attention_layernorm.weight"), h),
                .q_norm = try get.f(parsed, buf, data, try nm(&nb, i, "self_attn.q_norm.weight"), c.head_dim),
                .k_norm = try get.f(parsed, buf, data, try nm(&nb, i, "self_attn.k_norm.weight"), c.head_dim),
                .q = try get.mat(a, parsed, buf, data, try nm(&nb, i, "self_attn.q_proj.weight"), qw, h),
                .k = try get.mat(a, parsed, buf, data, try nm(&nb, i, "self_attn.k_proj.weight"), kvw, h),
                .v = try get.mat(a, parsed, buf, data, try nm(&nb, i, "self_attn.v_proj.weight"), kvw, h),
                .o = try get.mat(a, parsed, buf, data, try nm(&nb, i, "self_attn.o_proj.weight"), h, qw),
                .gate = try get.mat(a, parsed, buf, data, try nm(&nb, i, "mlp.gate_proj.weight"), c.ffn, h),
                .up = try get.mat(a, parsed, buf, data, try nm(&nb, i, "mlp.up_proj.weight"), c.ffn, h),
                .down = try get.mat(a, parsed, buf, data, try nm(&nb, i, "mlp.down_proj.weight"), h, c.ffn),
            };
        }
        return w;
    }

    fn deinit(w: *Weights) void {
        w.buf.deinit();
        w.map.deinit();
    }
};

const Lane = struct {
    k: [8]mtl.Buffer,
    v: [8]mtl.Buffer,
    end: u64 = 0,
    from: u64 = 0,
    held: [max_block]u32 = @splat(0),
    chance: [max_block]f64 = @splat(0),
    held_len: u32 = 0,
};

const Scratch = struct {
    ids: mtl.Buffer,
    resid: mtl.Buffer,
    x: mtl.Buffer,
    qkv: mtl.Buffer,
    q: mtl.Buffer,
    attn: mtl.Buffer,
    y: mtl.Buffer,
    gu: mtl.Buffer,
    act: mtl.Buffer,
    logits: mtl.Buffer,
    part: mtl.Buffer,
    pm: mtl.Buffer,
    pl: mtl.Buffer,
    po: mtl.Buffer,
    tv: mtl.Buffer,
    ti: mtl.Buffer,
    tv2: mtl.Buffer,
    ti2: mtl.Buffer,
    uv: mtl.Buffer,
    ui: mtl.Buffer,
    seq: mtl.Buffer,
    conf: mtl.Buffer,
    fcx: mtl.Buffer,
    hctx: mtl.Buffer,
    kv: mtl.Buffer,

    fn init(device: mtl.Device, c: *const Config) !Scratch {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const r: usize = @as(usize, max_block) * max_blocks;
        const h: usize = c.hidden;
        const qw: usize = @as(usize, c.heads) * c.head_dim;
        const kvw: usize = @as(usize, c.kv_heads) * c.head_dim;
        const nblk: usize = c.ring() / 128 + 1;
        const vocab: usize = c.vocab;
        const chunks: usize = (vocab + 2047) / 2048;
        return .{
            .ids = try device.buffer(r * 4, opts),
            .resid = try device.buffer(r * h * 4, opts),
            .x = try device.buffer(r * h * 2, opts),
            .qkv = try device.buffer(r * (qw + 2 * kvw) * 2, opts),
            .q = try device.buffer(r * qw * 2, opts),
            .attn = try device.buffer(r * qw * 2, opts),
            .y = try device.buffer(r * h * 2, opts),
            .gu = try device.buffer(r * 2 * @as(usize, c.ffn) * 2, opts),
            .act = try device.buffer(r * @as(usize, c.ffn) * 2, opts),
            .logits = try device.buffer(r * vocab * 2, opts),
            .part = try device.buffer(kernels.partFloats(@intCast(r)) * 4, opts),
            .pm = try device.buffer(@as(usize, c.heads) * max_block * nblk * 4, opts),
            .pl = try device.buffer(@as(usize, c.heads) * max_block * nblk * 4, opts),
            .po = try device.buffer(@as(usize, c.heads) * max_block * nblk * 64 * 4, opts),
            .tv = try device.buffer(r * chunks * 32 * 4, opts),
            .ti = try device.buffer(r * chunks * 32 * 4, opts),
            .tv2 = try device.buffer(r * 64 * 4, opts),
            .ti2 = try device.buffer(r * 64 * 4, opts),
            .uv = try device.buffer(r * 32 * 4, opts),
            .ui = try device.buffer(r * 32 * 4, opts),
            .seq = try device.buffer(@as(usize, max_blocks) * 16 * 4, opts),
            .conf = try device.buffer(@as(usize, max_blocks) * 16 * 4, opts),
            .fcx = try device.buffer(absorb_rows * h * 2, opts),
            .hctx = try device.buffer(absorb_rows * h * 2, opts),
            .kv = try device.buffer(absorb_rows * @as(usize, c.layers) * 2 * kvw * 2, opts),
        };
    }

    fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |f| @field(s, f).deinit();
    }

    fn addBuffers(s: *const Scratch, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |f| try out.append(gpa, @field(s, f));
    }
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const Kernels,
    graph: *const Graph,
    config: Config,
    w: Weights,
    sc: Scratch,
    resident: mtl.ResidencySet,
    lanes: std.AutoHashMapUnmanaged(*Stream, *Lane) = .empty,
    pending: ?mtl.CommandBuffer = null,
    step_ms: f64 = 0,
    floor: ?f64 = null,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, k: *const Kernels, graph: *const Graph, dir: []const u8) !*Drafter {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cfg = try Config.read(gpa, io, dir);
        if (cfg.hidden != graph.c.hidden or cfg.vocab != graph.c.vocab or cfg.mask >= graph.c.vocab)
            return error.DSparkForAnotherTarget;
        for (cfg.taps) |tl| if (tl >= graph.c.layers) return error.DSparkForAnotherTarget;

        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        var w = try Weights.load(gpa, device, dir, &cfg);
        errdefer w.deinit();
        var sc = try Scratch.init(device, &cfg);
        errdefer sc.deinit();

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(gpa);
        try bufs.append(gpa, w.buf);
        try sc.addBuffers(&bufs, gpa);
        const res = try device.residencySet(bufs.items.len);
        errdefer res.deinit();
        for (bufs.items) |b_| res.add(b_);
        res.commit();
        queue.addResidencySet(res);

        var floor: ?f64 = null;
        if (std.c.getenv("TF_K3_DSPARK_FLOOR")) |v| floor = std.fmt.parseFloat(f64, std.mem.span(v)) catch null;

        d.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .k = k,
            .graph = graph,
            .config = cfg,
            .w = w,
            .sc = sc,
            .resident = res,
            .floor = floor,
        };
        try d.warm();
        std.log.info(
            "kimi_k3: DSpark drafter loaded from {s}: {d}L GQA {d}/{d}x{d}, block={d}, taps={any}, {d:.2} GiB; block={d:.2} ms (step={d:.2} ms)",
            .{ dir, cfg.layers, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.block, cfg.taps, @as(f64, @floatFromInt(w.map.size)) / (1 << 30), d.step_ms * @as(f64, @floatFromInt(cfg.block)), d.step_ms },
        );
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        d.settle() catch {};
        var it = d.lanes.valueIterator();
        while (it.next()) |l| d.dropLane(l.*);
        d.lanes.deinit(d.gpa);
        d.queue.removeResidencySet(d.resident);
        d.resident.deinit();
        d.sc.deinit();
        d.w.deinit();
        d.gpa.destroy(d);
    }

    pub fn laneBytes(d: *const Drafter) usize {
        const c = &d.config;
        return @as(usize, c.layers) * 2 * c.ring() * c.kv_heads * c.head_dim * 2;
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{
            .kind = "DSpark",
            .fresh_only = true,
            .ptr = d,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = absorbFn,
                .hold = holdFn,
                .held = heldFn,
                .release = releaseFn,
                .chances = chancesFn,
            },
        };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return &cast(ptr).config.taps;
    }

    fn depthCap(d: *const Drafter) u32 {
        const most = d.config.block;
        const v = std.c.getenv("TF_K3_DSPARK_DEPTH") orelse return most;
        const n = std.fmt.parseInt(u32, std.mem.span(v), 10) catch return most;
        return @max(1, @min(n, most));
    }

    const dspark_prior = [_]f64{ 0.80, 0.64, 0.50, 0.39, 0.30, 0.23, 0.17 };

    // Measured Kimi-K3.1-Pro-SiOQ Round 6 (13-bit half4 lut4 + combineNorm + RES_DELTA2 + float4 KDA + Q4_0 dense + NAX) ms on M5 Ultra:
    const dspark_window_costs = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 77.5 },
        .{ .width = 2, .ms = 92.7 },
        .{ .width = 3, .ms = 104.5 },
        .{ .width = 4, .ms = 116.2 },
        .{ .width = 5, .ms = 129.0 },
        .{ .width = 6, .ms = 141.6 },
        .{ .width = 7, .ms = 154.0 },
        .{ .width = 8, .ms = 166.3 },
    };

    const dspark_shared_costs = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 77.5 },
        .{ .width = 2, .ms = 92.7 },
        .{ .width = 4, .ms = 116.2 },
        .{ .width = 8, .ms = 166.3 },
        .{ .width = 16, .ms = 287.8 },
        .{ .width = 32, .ms = 510.8 },
        .{ .width = 64, .ms = 883.4 },
    };

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        return .{
            .depth = d.depthCap(),
            .step_ms = d.step_ms,
            .prior = &dspark_prior,
            .plain_guard = true,
            .batched = true,
            .stream_bytes = d.laneBytes(),
            .fixed_block = true,
            .prefill_warm_last_row = true,
            .window_costs = &dspark_window_costs,
            .lane_costs = &dspark_window_costs,
            .shared_costs = &dspark_shared_costs,
            .chances = d.floor != null,
            .confidence_floor = d.floor,
        };
    }

    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = cast(ptr);
        if (d.floor == null) return false;
        const l = d.lanes.get(s) orelse return error.DraftStreamUnknown;
        for (out, 0..) |*o, i| o.* = if (i < l.held_len) l.chance[i] else 0;
        return true;
    }

    fn newLane(d: *Drafter) !*Lane {
        const l = try d.gpa.create(Lane);
        errdefer d.gpa.destroy(l);
        l.* = .{ .k = undefined, .v = undefined };
        const bytes = @as(usize, d.config.ring()) * d.config.kv_heads * d.config.head_dim * 2;
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        };
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        for (0..d.config.layers) |i| {
            l.k[i] = try d.device.buffer(bytes, opts);
            l.v[i] = d.device.buffer(bytes, opts) catch |e| {
                l.k[i].deinit();
                return e;
            };
            @memset(l.k[i].contents()[0..bytes], 0);
            @memset(l.v[i].contents()[0..bytes], 0);
            made += 1;
        }
        return l;
    }

    fn dropLane(d: *Drafter, l: *Lane) void {
        for (0..d.config.layers) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        }
        d.gpa.destroy(l);
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.lanes.contains(s)) return error.DraftStreamOpen;
        const l = try d.newLane();
        errdefer d.dropLane(l);
        try d.lanes.put(d.gpa, s, l);
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const d = cast(ptr);
        d.settle() catch {};
        if (d.lanes.fetchRemove(s)) |e| d.dropLane(e.value);
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |s, o| {
            const l = d.lanes.get(s) orelse return error.DraftStreamUnknown;
            if (o.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(o, l.held[0..o.len]);
        }
    }

    fn gemm(d: *const Drafter, e: mtl.ComputeEncoder, x: Ref, w: Mat, y: Ref, m: usize, n: usize, k_dim: usize, ld: usize) void {
        if (w.scale) |sr| {
            const ra = kernels.RowsArgs{
                .K = @intCast(k_dim),
                .N = @intCast(n),
                .rows = @intCast(m),
                .x_stride = @intCast(k_dim),
                .y_stride = @intCast(ld),
            };
            if (w.is_q4) {
                d.k.rowsQ4(e, x, w.ref, sr, y, .{ .buf = d.sc.part }, false, ra);
            } else {
                d.k.rowsQ8(e, x, w.ref, sr, y, .{ .buf = d.sc.part }, false, ra);
            }
            return;
        }
        const args = kernels.DsparkGemvArgs{
            .rows = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k_dim),
            .ld = @intCast(ld),
        };
        if (m <= 8) {
            e.setPipeline(d.k.dspark_gemv);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(w.ref.buf, w.ref.off, 1);
            e.setBuffer(y.buf, y.off, 2);
            e.setValue(args, 3);
            e.dispatchGroups(mtl.Size.of((n + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(d.k.dspark_gemm_mma);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(w.ref.buf, w.ref.off, 1);
            e.setBuffer(y.buf, y.off, 2);
            e.setValue(args, 3);
            e.dispatchGroups(mtl.Size.of((n + 31) / 32, (m + 31) / 32, 1), mtl.Size.of(128, 1, 1));
        }
    }

    fn absorbRows(d: *const Drafter, e: mtl.ComputeEncoder, l: *const Lane, src: Ref, p0: u64, n: usize) void {
        const c = &d.config;
        const h: usize = c.hidden;
        const kvw: usize = @as(usize, c.kv_heads) * c.head_dim;
        const ld: usize = @as(usize, c.layers) * 2 * kvw;
        d.gemm(e, src, d.w.fc, .{ .buf = d.sc.fcx }, n, h, h * c.taps.len, h);
        e.barrier();
        e.setPipeline(d.k.dspark_norm16);
        e.setBuffer(d.sc.fcx, 0, 0);
        e.setBuffer(d.w.hidden_norm.buf, d.w.hidden_norm.off, 1);
        e.setBuffer(d.sc.hctx, 0, 2);
        e.setValue(kernels.DsparkNormArgs{ .rows = @intCast(n), .width = c.hidden, .eps = c.eps, .add = 0 }, 3);
        e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        const par = n < kernels.mma_rows;
        for (0..c.layers) |i| {
            d.gemm(e, .{ .buf = d.sc.hctx }, d.w.layers[i].k, .{ .buf = d.sc.kv, .off = (i * 2 * kvw) * 2 }, n, kvw, h, ld);
            if (!par) e.barrier();
            d.gemm(e, .{ .buf = d.sc.hctx }, d.w.layers[i].v, .{ .buf = d.sc.kv, .off = (i * 2 * kvw + kvw) * 2 }, n, kvw, h, ld);
            if (!par and i + 1 < c.layers) e.barrier();
        }
        e.barrier();
        for (0..c.layers) |i| {
            const pa = kernels.DsparkPrepArgs{
                .rows = @intCast(n),
                .heads = 0,
                .kv_heads = c.kv_heads,
                .pos0 = @intCast(p0),
                .stride = @intCast(ld),
                .q_off = 0,
                .k_off = @intCast(i * 2 * kvw),
                .v_off = @intCast(i * 2 * kvw + kvw),
                .ring = c.ring(),
                .eps = c.eps,
                .theta = c.theta,
            };
            e.setPipeline(d.k.dspark_prep64);
            e.setBuffer(d.sc.kv, 0, 0);
            e.setBuffer(d.w.layers[i].q_norm.buf, d.w.layers[i].q_norm.off, 1);
            e.setBuffer(d.w.layers[i].k_norm.buf, d.w.layers[i].k_norm.off, 2);
            e.setBuffer(d.sc.q, 0, 3);
            e.setBuffer(l.k[i], 0, 4);
            e.setBuffer(l.v[i], 0, 5);
            e.setValue(pa, 6);
            e.dispatchGroups(mtl.Size.of(c.kv_heads, n, 1), mtl.Size.of(32, 1, 1));
        }
        e.barrier();
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        const c = &d.config;
        try d.settle();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        const width: usize = c.taps.len * c.hidden * 2;
        for (items) |it| {
            const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            const f = it.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != width) return error.DraftFeaturesUnsupported;
            if (it.rows != null) return error.UnsupportedDSparkTree;
            if (it.start > l.end) l.from = it.start;
            const src_buf = mtl.Buffer{ .id = @ptrFromInt(f.buffer) };
            const end = it.start + f.rows;
            const keep_from = if (it.prompt) @max(it.start, (it.stream.prompt_len -| (c.window + c.block))) else it.start;
            var at: u64 = keep_from;
            while (at < end) {
                const n: usize = @intCast(@min(absorb_rows, end - at));
                d.absorbRows(e, l, .{ .buf = src_buf, .off = @intCast(f.offset + (at - it.start) * width) }, at, n);
                at += n;
            }
            l.end = end;
            l.held_len = 0;
        }
        e.end();
        cb.commit();
        d.pending = cb.retain();
    }

    fn settle(d: *Drafter) !void {
        const cb = d.pending orelse return;
        d.pending = null;
        defer cb.release();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("kimi dspark absorb failed: {s}", .{msg});
            return error.GpuFailed;
        }
    }

    const Blk = struct { lane: *const Lane, pending: u32, anchor: u64 };

    fn attend(d: *const Drafter, e: mtl.ComputeEncoder, k_: Blk, i: usize, row: usize) void {
        const c = &d.config;
        const l = k_.lane;
        const L = &d.w.layers[i];
        const n: usize = c.block;
        const qw: usize = @as(usize, c.heads) * c.head_dim;
        const kvw: usize = @as(usize, c.kv_heads) * c.head_dim;
        const stride = qw + 2 * kvw;
        const lo = @max((k_.anchor + 1) -| c.window, l.from);
        const hi = k_.anchor + n;
        const first = lo / 128;
        const blocks = (hi - 1) / 128 - first + 1;

        const pa = kernels.DsparkPrepArgs{
            .rows = @intCast(n),
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .pos0 = @intCast(k_.anchor),
            .stride = @intCast(stride),
            .q_off = 0,
            .k_off = @intCast(qw),
            .v_off = @intCast(qw + kvw),
            .ring = c.ring(),
            .eps = c.eps,
            .theta = c.theta,
        };
        const q_off = row * qw * 2;
        e.setPipeline(d.k.dspark_prep64);
        e.setBuffer(d.sc.qkv, row * stride * 2, 0);
        e.setBuffer(L.q_norm.buf, L.q_norm.off, 1);
        e.setBuffer(L.k_norm.buf, L.k_norm.off, 2);
        e.setBuffer(d.sc.q, q_off, 3);
        e.setBuffer(l.k[i], 0, 4);
        e.setBuffer(l.v[i], 0, 5);
        e.setValue(pa, 6);
        e.dispatchGroups(mtl.Size.of(c.heads + c.kv_heads, n, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        const va = kernels.DsparkVecArgs{
            .rows = @intCast(n),
            .pos0 = @intCast(k_.anchor),
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .blocks = @intCast(blocks),
            .first = @intCast(first),
            .hi = @intCast(hi),
            .window = c.window,
            .ring = c.ring(),
            .scale = 1.0 / 8.0,
            .causal = 1,
        };
        e.setPipeline(d.k.dspark_vec64);
        e.setBuffer(d.sc.q, q_off, 0);
        e.setBuffer(l.k[i], 0, 1);
        e.setBuffer(l.v[i], 0, 2);
        e.setBuffer(d.sc.pm, 0, 3);
        e.setBuffer(d.sc.pl, 0, 4);
        e.setBuffer(d.sc.po, 0, 5);
        e.setValue(va, 6);
        e.dispatchGroups(mtl.Size.of(c.kv_heads, n, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
        e.barrier();

        const ma = kernels.DsparkMergeArgs{ .rows = @intCast(n), .heads = c.heads, .blocks = @intCast(blocks) };
        e.setPipeline(d.k.dspark_merge64);
        e.setBuffer(d.sc.pm, 0, 0);
        e.setBuffer(d.sc.pl, 0, 1);
        e.setBuffer(d.sc.po, 0, 2);
        e.setBuffer(d.sc.attn, q_off, 3);
        e.setValue(ma, 4);
        e.dispatchGroups(mtl.Size.of(c.heads, n, 1), mtl.Size.of(32, 1, 1));
        e.barrier();
    }

    fn encodeBlocks(d: *const Drafter, e: mtl.ComputeEncoder, blocks: []const Blk) void {
        const c = &d.config;
        const n: usize = c.block;
        const rows: usize = blocks.len * n;
        const h: usize = c.hidden;
        const qw: usize = @as(usize, c.heads) * c.head_dim;
        const kvw: usize = @as(usize, c.kv_heads) * c.head_dim;
        const qkv_stride = qw + 2 * kvw;

        const ids = d.sc.ids.slice(u32, rows);
        const seq = d.sc.seq.slice(u32, @as(usize, max_blocks) * 16);
        for (blocks, 0..) |bk, s| {
            ids[s * n] = bk.pending;
            @memset(ids[s * n + 1 ..][0 .. n - 1], c.mask);
            seq[s * 16] = bk.pending;
        }

        // Embed block tokens using target's lossless BF16 embed_tokens -> FP32 resid
        e.setPipeline(d.k.dspark_embed);
        e.setBuffer(d.sc.ids, 0, 0);
        e.setBuffer(d.graph.head.embed.ref.buf, d.graph.head.embed.ref.off, 1);
        e.setBuffer(d.sc.resid, 0, 2);
        e.setValue(kernels.DsparkEmbedArgs{ .rows = @intCast(rows), .hidden = c.hidden }, 3);
        e.dispatchThreads(mtl.Size.of(h, rows, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        for (0..c.layers) |i| {
            const L = &d.w.layers[i];
            e.setPipeline(d.k.dspark_norm);
            e.setBuffer(d.sc.resid, 0, 0);
            e.setBuffer(d.sc.y, 0, 1);
            e.setBuffer(L.in_norm.buf, L.in_norm.off, 2);
            e.setBuffer(d.sc.x, 0, 3);
            e.setValue(kernels.DsparkNormArgs{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = @intFromBool(i > 0) }, 4);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            const par = rows < kernels.mma_rows;
            d.gemm(e, .{ .buf = d.sc.x }, L.q, .{ .buf = d.sc.qkv, .off = 0 }, rows, qw, h, qkv_stride);
            if (!par) e.barrier();
            d.gemm(e, .{ .buf = d.sc.x }, L.k, .{ .buf = d.sc.qkv, .off = qw * 2 }, rows, kvw, h, qkv_stride);
            if (!par) e.barrier();
            d.gemm(e, .{ .buf = d.sc.x }, L.v, .{ .buf = d.sc.qkv, .off = (qw + kvw) * 2 }, rows, kvw, h, qkv_stride);
            e.barrier();

            for (blocks, 0..) |bk, s| d.attend(e, bk, i, s * n);

            d.gemm(e, .{ .buf = d.sc.attn }, L.o, .{ .buf = d.sc.y }, rows, h, qw, h);
            e.barrier();

            e.setPipeline(d.k.dspark_norm);
            e.setBuffer(d.sc.resid, 0, 0);
            e.setBuffer(d.sc.y, 0, 1);
            e.setBuffer(L.post_norm.buf, L.post_norm.off, 2);
            e.setBuffer(d.sc.x, 0, 3);
            e.setValue(kernels.DsparkNormArgs{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 1 }, 4);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            d.gemm(e, .{ .buf = d.sc.x }, L.gate, .{ .buf = d.sc.gu, .off = 0 }, rows, c.ffn, h, 2 * @as(usize, c.ffn));
            if (!par) e.barrier();
            d.gemm(e, .{ .buf = d.sc.x }, L.up, .{ .buf = d.sc.gu, .off = @as(usize, c.ffn) * 2 }, rows, c.ffn, h, 2 * @as(usize, c.ffn));
            e.barrier();

            e.setPipeline(d.k.dspark_silu);
            e.setBuffer(d.sc.gu, 0, 0);
            e.setBuffer(d.sc.act, 0, 1);
            e.setValue(kernels.DsparkSiluArgs{ .rows = @intCast(rows), .width = c.ffn }, 2);
            e.dispatchThreads(mtl.Size.of(c.ffn, rows, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            d.gemm(e, .{ .buf = d.sc.act }, L.down, .{ .buf = d.sc.y }, rows, h, c.ffn, h);
            e.barrier();
        }

        // Final norm -> target's pre-interleaved lm_head!
        e.setPipeline(d.k.dspark_norm);
        e.setBuffer(d.sc.resid, 0, 0);
        e.setBuffer(d.sc.y, 0, 1);
        e.setBuffer(d.w.norm.buf, d.w.norm.off, 2);
        e.setBuffer(d.sc.x, 0, 3);
        e.setValue(kernels.DsparkNormArgs{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 1 }, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        const lma = kernels.RowsArgs{
            .K = c.hidden,
            .N = c.vocab,
            .rows = @intCast(rows),
            .x_stride = c.hidden,
            .y_stride = c.vocab,
        };
        if (d.graph.head.lm_head.scale_ref) |sr| {
            d.k.rowsQ8(e, .{ .buf = d.sc.x }, d.graph.head.lm_head.ref, sr, .{ .buf = d.sc.logits }, .{ .buf = d.sc.part }, false, lma);
        } else {
            d.k.rows(e, .{ .buf = d.sc.x }, d.graph.head.lm_head.ref, .{ .buf = d.sc.logits }, .{ .buf = d.sc.part }, false, lma);
        }
        e.barrier();

        // 3-stage bitonic top-32 over 163,840 vocab -> rank-512 Markov walk + confidence head
        const vocab: u32 = c.vocab;
        const chunks: u32 = (vocab + 2047) / 2048;
        const second: u32 = (chunks * 32 + 2047) / 2048;

        e.setPipeline(d.k.dspark_topk);
        e.setBuffer(d.sc.logits, 0, 0);
        e.setBuffer(d.sc.tv, 0, 1);
        e.setBuffer(d.sc.ti, 0, 2);
        e.setBuffer(d.sc.tv, 0, 3);
        e.setBuffer(d.sc.ti, 0, 4);
        e.setValue(kernels.DsparkTopkArgs{ .n = vocab, .stride = vocab, .chunks = chunks, .from_ids = 0 }, 5);
        e.dispatchGroups(mtl.Size.of(chunks, rows, 1), mtl.Size.of(1024, 1, 1));
        e.barrier();

        e.setBuffer(d.sc.tv2, 0, 3);
        e.setBuffer(d.sc.ti2, 0, 4);
        e.setValue(kernels.DsparkTopkArgs{ .n = chunks * 32, .stride = chunks * 32, .chunks = second, .from_ids = 1 }, 5);
        e.dispatchGroups(mtl.Size.of(second, rows, 1), mtl.Size.of(1024, 1, 1));
        e.barrier();

        e.setBuffer(d.sc.tv2, 0, 1);
        e.setBuffer(d.sc.ti2, 0, 2);
        e.setBuffer(d.sc.uv, 0, 3);
        e.setBuffer(d.sc.ui, 0, 4);
        e.setValue(kernels.DsparkTopkArgs{ .n = second * 32, .stride = second * 32, .chunks = 1, .from_ids = 1 }, 5);
        e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(1024, 1, 1));
        e.barrier();

        e.setPipeline(d.k.dspark_mwalk);
        for (0..blocks.len) |s| {
            const r0 = s * n;
            e.setBuffer(d.sc.uv, r0 * 32 * 4, 0);
            e.setBuffer(d.sc.ui, r0 * 32 * 4, 1);
            e.setBuffer(d.sc.x, r0 * h * 2, 2);
            e.setBuffer(d.w.w1.buf, d.w.w1.off, 3);
            e.setBuffer(d.w.w2.buf, d.w.w2.off, 4);
            e.setBuffer(d.w.cw.buf, d.w.cw.off, 5);
            e.setBuffer(d.w.cb.buf, d.w.cb.off, 6);
            e.setBuffer(d.sc.seq, s * 16 * 4, 7);
            e.setBuffer(d.sc.conf, s * 16 * 4, 8);
            e.setValue(kernels.DsparkWalkArgs{
                .slots = @intCast(n),
                .rank = c.rank,
                .top = top_k,
                .vocab = vocab,
                .stride = 32,
                .hidden = c.hidden,
            }, 9);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        const c = &d.config;
        try d.settle();
        var at: usize = 0;
        while (at < items.len) {
            const count = @min(items.len - at, max_blocks);
            const pass = items[at..][0..count];
            var blocks: [max_blocks]Blk = undefined;
            for (pass, blocks[0..count]) |it, *bk| {
                const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
                if (it.depth == 0 or it.depth > c.block or it.position == 0) return error.DraftDepth;
                const anchor = it.position - 1;
                if (l.end != anchor) return error.DraftContextGap;
                bk.* = .{ .lane = l, .pending = it.pending, .anchor = anchor };
            }
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBuffer();
            const e = cb.compute(.concurrent);
            d.encodeBlocks(e, blocks[0..count]);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("kimi dspark hold failed: {s}", .{msg});
                return error.GpuFailed;
            }
            const seq = d.sc.seq.slice(u32, @as(usize, max_blocks) * 16);
            const conf = d.sc.conf.slice(f32, @as(usize, max_blocks) * 16);
            for (pass, 0..) |it, s| {
                const l = d.lanes.get(it.stream).?;
                var run: f64 = 1.0;
                for (0..it.depth) |j| {
                    const tok = seq[s * 16 + 1 + j];
                    if (tok >= c.vocab) return error.DraftNonfinite;
                    l.held[j] = tok;
                    run *= conf[s * 16 + j];
                    l.chance[j] = run;
                }
                l.held_len = it.depth;
            }
            at += count;
        }
    }

    fn warm(d: *Drafter) !void {
        const l = try d.newLane();
        defer d.dropLane(l);
        var ms: f64 = 0;
        for (0..3) |run| {
            const t0 = mtl.clock.seconds();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBuffer();
            const e = cb.compute(.concurrent);
            d.encodeBlocks(e, &.{.{ .lane = l, .pending = 2, .anchor = 0 }});
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("kimi dspark warm failed: {s}", .{msg});
                return error.GpuFailed;
            }
            if (run == 2) ms = (mtl.clock.seconds() - t0) * 1000.0;
        }
        d.step_ms = ms / @as(f64, @floatFromInt(d.config.block));
    }
};
