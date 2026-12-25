//! One layer over a prompt chunk's rows: window keys from row k, the rest from row o, as layer.zig and attn.zig do.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const ps = @import("prompt_scratch.zig");
const lora_ = @import("lora.zig");
const sioq_dynamoe = @import("sioq_dynamoe.zig");
const ane_shared = @import("ane_shared.zig");

const Ref = ctx_.Ref;
const g = pipelines.glue;
const mv_mma = pipelines.mv_mma;
const cl = @import("calls.zig");
const cp = pipelines.compress;
const attn = pipelines.attn;
const ix = pipelines.index;
const cand = pipelines.cand;
const ex = pipelines.experts;
const xm = pipelines.xmma;
const mma = pipelines.fp8_mma;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;
const back = ps.back;

var small_proj_cache = std.atomic.Value(u8).init(0);
var moe_concurrent_cache = std.atomic.Value(u8).init(0);
var m3_tile_max_cache = std.atomic.Value(u32).init(std.math.maxInt(u32));

/// P8 (splash #1095): row ceiling for routing non-NAX (M3 Ultra Metal 3.2) small/65-128-row prompt projections
/// onto decode's 16-row `fp8_tile` / `fp8_rows` kernels (`TF_DSV41_M3_TILE_MAX`, default 0 = off until A/B proven).
pub fn m3TileMaxRows() u32 {
    if (!@import("builtin").is_test) {
        const v = m3_tile_max_cache.load(.acquire);
        if (v != std.math.maxInt(u32)) return v;
    }
    const val: u32 = blk: {
        const raw = std.c.getenv("TF_DSV41_M3_TILE_MAX") orelse break :blk 0;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.fmt.parseInt(u32, s, 10) catch 0;
    };
    if (!@import("builtin").is_test) {
        m3_tile_max_cache.store(val, .release);
    }
    return val;
}

/// Parse `TF_DSV41_PREFILL_MOE_CONCURRENT` (default true; =0/false/off disables).
/// Promoted default-ON after Phase 2 alternating A/B/B/A on M5 Ultra: +10.5% p128, +7.6% p512, +4.0% p2k,
/// +2.8% p8k, +1.9% p16k with 0-byte exact parity and zero decode regression.
pub fn parsePrefillMoeConcurrent(raw: ?[]const u8) bool {
    const s = std.mem.trim(u8, raw orelse return true, " \t\r\n");
    if (s.len == 0) return true;
    return !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or
        std.ascii.eqlIgnoreCase(s, "no") or std.ascii.eqlIgnoreCase(s, "off"));
}

/// TF_DSV41_PREFILL_MOE_CONCURRENT (default true; =0 disables): use a `.concurrent` compute command encoder
/// for the prefill MoE section with explicit barriers so the shared expert overlaps routed experts.
pub fn prefillMoeConcurrent() bool {
    if (!@import("builtin").is_test) {
        const v = moe_concurrent_cache.load(.acquire);
        if (v != 0) return v == 2;
    }
    const raw = if (std.c.getenv("TF_DSV41_PREFILL_MOE_CONCURRENT")) |p| std.mem.span(p) else null;
    const on = parsePrefillMoeConcurrent(raw);
    if (!@import("builtin").is_test) {
        moe_concurrent_cache.store(if (on) 2 else 1, .release);
    }
    return on;
}

/// Eligibility gate for concurrent prefill MoE encoder overlap (P13 `omlx #6480`: preserved under active LoRA!).
pub fn canUseConcurrentMoe(
    enabled: bool,
    has_chunk: bool,
    has_stage_prof: bool,
    has_stop: bool,
    is_exl3: bool,
    expert_loop: bool,
    lora_active: bool,
) bool {
    _ = lora_active;
    return enabled and has_chunk and !has_stage_prof and !has_stop and !is_exl3 and !expert_loop;
}

/// TF_DSV41_PROMPT_SMALL_PROJ (default on; =0 disables): route small/tail prompt projections (rows <= 64)
/// to decode's fp8_tile/fp8_rows kernels and batch all G=8 wo_a groups into a single dispatch.
fn promptSmallProj() bool {
    if (!@import("builtin").is_test) {
        const v = small_proj_cache.load(.acquire);
        if (v != 0) return v == 2;
    }
    const on = blk: {
        const raw = std.c.getenv("TF_DSV41_PROMPT_SMALL_PROJ") orelse break :blk true;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len == 0) break :blk true;
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) break :blk false;
        break :blk true;
    };
    if (!@import("builtin").is_test) {
        small_proj_cache.store(if (on) 2 else 1, .release);
    }
    return on;
}

/// A chunk's shared state: row r of every buffer (scratch and streams) is position a + r, for positions [a, b).
pub const Px = struct {
    c: *const Config,
    p: *const pipelines.Pipelines,
    s: *const ps.Scratch,
    slot: *const kv.Slot,
    tables: *const rope.Tables,
    a: u32,
    b: u32,
    /// routed experts on the decode row kernels, expert_rows a launch (the reference for the grouped kernels)
    expert_loop: bool = false,
    /// a timing harness's cut: encode stops with `error.Stopped` once this stage is encoded
    stop: Stage = .none,
    /// optional runtime PEFT LoRA adapter (applied iff lora != null and lora_on)
    lora: ?*const lora_.Adapter = null,
    lora_on: bool = false,
    /// optional SiOQ v0.9.2 POP25 + SIOQHI01 DynaMoE runtime
    dynamoe: ?*sioq_dynamoe.DynaMoE = null,
    /// Optional P16 SIQKVMN1 per-channel KV means `[layers][head_dim] f32` (null: 0-ULP no-op)
    kv_mean: ?mtl.Buffer = null,
    /// optional per-stage GPU profiler (TF_DSV41_STAGE_PROF=1)
    stage_prof: ?*StageProf = null,
    /// owning prompt chunk (enables opt-in `.concurrent` MoE encoder switching)
    chunk: ?*@import("prompt_chunk.zig").Chunk = null,
    /// P10: cross-layer gathered compressed-KV reuse state (shared across layers in one prompt chunk/decoder pass)
    kv_gather: ?*ctx_.KvGatherState = null,
    /// Optional Stage D Apple Neural Engine parallel Shared Expert runner (`TF_DSV41_ANE_SHARED=1`)
    ane: ?*ane_shared.SharedAne = null,
    /// Owning prompt queue for ANE command-buffer handoffs
    queue: ?mtl.Queue = null,

    /// Position `pos`'s row of a buffer of `bytes` a row.
    pub fn at(x: *const Px, r: Ref, pos: u32, bytes: usize) Ref {
        return plus(r, @as(usize, pos - x.a) * bytes);
    }

    /// Position `pos`'s record in the run starting at int `base` (a ratio's run: base + (ratio - 1) * rows).
    pub fn rec(x: *const Px, base: usize, pos: u32) Ref {
        return x.s.metaAt(base + pos - x.a);
    }

    pub fn byRatio(x: *const Px, base: usize, ratio: u32, pos: u32) Ref {
        return x.rec(base + (ratio - 1) * x.s.rows, pos);
    }

    pub fn table(x: *const Px, layer: u32) Ref {
        return .{ .buf = x.tables.of(if (x.c.compressRatio(layer) > 0) .compressed else .window) };
    }

    /// A dense FP8 projection by the prompt MMA tiles (dispatches exact, optimized BF16-direct, or opt-in INT8 per-block-128 NAX).
    /// When `TF_DSV41_PROMPT_SMALL_PROJ` is enabled (default on) and `rows <= 64` (non-exact), routes to decode's `fp8_tile` / `fp8_rows`.
    /// On non-NAX GPUs (M3 Ultra), `TF_DSV41_M3_TILE_MAX` allows routing small/65-128-row chunks to decode-tile GEMV (`fp8_tile`).
    fn proj(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, rows: u32, op_bit: u32) !void {
        // an EXL3 layer's FP8 fields are empty: a launch that reaches one is refused, never run on them
        if (w.n == 0 or w.k == 0) return error.UnwiredExl3Projection;
        const fp8 = pipelines.fp8;
        const m3_tile_cap: u32 = if (!x.s.units) m3TileMaxRows() else 0;
        const use_small = (promptSmallProj() and x.p.prefill_mode != .exact and rows > 0 and rows <= 64) or
            (m3_tile_cap > 0 and rows > 0 and rows <= m3_tile_cap);
        if (use_small and w.k % 32 == 0 and w.n % 32 == 0 and fp8.tilesOf(w.k, fp8.splitOf(w.k)) <= fp8.max_tiles) {
            return x.projSmall(e, in, w, out, rows, .{}, op_bit);
        }
        return x.projMma(e, in, w, out, rows, op_bit);
    }

    fn projMma(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, rows: u32, op_bit: u32) !void {
        const call: mma.Call = .{ .k = w.k, .n = w.n, .rows = rows, .out = .bf16 };
        if (x.p.prefill_mode == .exact) {
            try mma.encode(&x.p.mma, e, cv(mma.Ref, in), cv(mma.Ref, w.w), cv(mma.Ref, w.s), cv(mma.Ref, out), call);
            return;
        }
        const i8_cfg = xm.int8Config(x.p.prefill_mode);
        if (i8_cfg.allow(op_bit, rows) and x.s.units and w.k <= 8192) {
            try mma.encodeInt8MinRows(&x.p.mma, e, cv(mma.Ref, in), cv(mma.Ref, w.w), cv(mma.Ref, w.s), cv(mma.Ref, out), cv(mma.Ref, x.s.xcodes), cv(mma.Ref, x.s.xscales), cv(mma.Ref, x.s.w_tmp), call, i8_cfg.min_rows);
        } else if (x.s.units and w.k <= 8192) {
            try mma.encodeFast(&x.p.mma, e, cv(mma.Ref, in), cv(mma.Ref, w.w), cv(mma.Ref, w.s), cv(mma.Ref, out), cv(mma.Ref, x.s.xcodes), cv(mma.Ref, x.s.w_tmp), call);
        } else {
            try mma.encode(&x.p.mma, e, cv(mma.Ref, in), cv(mma.Ref, w.w), cv(mma.Ref, w.s), cv(mma.Ref, out), call);
        }
    }

    /// Small-row (`rows <= 64`) dense/batched FP8 projection mirroring `Ctx.projBatch` (`ctx.zig:99-132`).
    fn projSmall(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, rows: u32, b: pipelines.fp8.Batch, op_bit: u32) !void {
        if (w.n == 0 or w.k == 0) return error.UnwiredExl3Projection;
        const fp8 = pipelines.fp8;
        const t = pipelines.fp8_tile;
        const tc_all: t.Call = .{ .k = w.k, .n = w.n, .rows = rows, .out = .bf16 };
        if (t.takesNax(&x.p.tile, tc_all)) {
            t.encodeNax(&x.p.tile, e, cv(t.Ref, in), cv(t.Ref, w.w), cv(t.Ref, w.s), cv(t.Ref, out), tc_all, .{ .n = b.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys });
            return;
        }
        if (rows > fp8.max_rows) {
            const m3_chunk = !x.s.units and m3TileMaxRows() >= rows;
            if (b.n == 1 and !m3_chunk) return x.projMma(e, in, w, out, rows, op_bit);
            var r0: u32 = 0;
            while (r0 < rows) : (r0 += fp8.max_rows) {
                const chunk: u32 = @min(fp8.max_rows, rows - r0);
                const ci = plus(in, @as(usize, r0) * w.k * 2);
                const co = plus(out, @as(usize, r0) * w.n * 2);
                const tc: t.Call = .{ .k = w.k, .n = w.n, .rows = chunk, .out = .bf16 };
                if (t.takesOpt(tc, b.n, x.p.m3_opt)) {
                    try t.encode(&x.p.tile, e, cv(t.Ref, ci), cv(t.Ref, w.w), cv(t.Ref, w.s), cv(t.Ref, co), tc, .{ .n = b.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys });
                } else {
                    const call: fp8.Call = .{ .k = w.k, .n = w.n, .rows = chunk, .split = fp8.splitOf(w.k), .out = .bf16 };
                    try fp8.encodeWhole(&x.p.fp8, e, cv(fp8.Ref, ci), cv(fp8.Ref, w.w), cv(fp8.Ref, w.s), cv(fp8.Ref, co), call, b);
                }
            }
            return;
        }
        if (t.takesOpt(tc_all, b.n, x.p.m3_opt)) {
            return t.encode(&x.p.tile, e, cv(t.Ref, in), cv(t.Ref, w.w), cv(t.Ref, w.s), cv(t.Ref, out), tc_all, .{ .n = b.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys });
        }
        const call: fp8.Call = .{ .k = w.k, .n = w.n, .rows = rows, .split = fp8.splitOf(w.k), .out = .bf16 };
        try fp8.encodeWhole(&x.p.fp8, e, cv(fp8.Ref, in), cv(fp8.Ref, w.w), cv(fp8.Ref, w.s), cv(fp8.Ref, out), call, b);
    }

    fn linOpBit(comptime f: ctx_.Lin) u32 {
        return switch (f) {
            .wq_a, .wkv, .wq_b, .wo_b => xm.Int8Op.attn,
            .ix_wq_b => xm.Int8Op.other,
        };
    }

    /// A layer's dense linear `f` of `rows` rows: its EXL3 group on an EXL3 pack, else its FP8 projection.
    fn lin(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: ctx_.Lin, out: Ref, rows: u32) !void {
        if (w.x3) |*m| {
            try x.x3Proj(e, ctx_.exl3Of(m, f) orelse return error.MissingProjection, in, out, rows, false);
        } else {
            try x.proj(e, in, ctx_.fp8Of(w, f) orelse return error.MissingProjection, out, rows, linOpBit(f));
        }
        if (x.lora) |la| if (x.lora_on) la.apply(&x.p.lora, e, w.layer, lora_.Slot.fromLin(f), in, out, rows, false, 0xFFFFFFFF, false);
    }

    /// An EXL3 pack's linear of `rows` rows, 16 a launch (each row's bits those of the decode launch).
    pub fn x3Proj(x: *const Px, e: mtl.ComputeEncoder, m: weights.X3Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool) !void {
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        try pipelines.exl3.proj(p, e, m, in, out, rows, f32_out, x.s.x3);
    }

    /// A bf16-weight prompt matvec: MMA tiles at >= 16 rows and K >= 32 (bit-equal to glue.mv), else glue.mv.
    pub fn mv(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: Ref, out: Ref, rows: u32, k: u32, n: u32, f32_out: bool) !void {
        if (rows == 0) return;
        if (rows >= 16 and k >= 32) {
            return mv_mma.encode(&x.p.mv_mma, e, cv(mv_mma.Ref, in), cv(mv_mma.Ref, w), cv(mv_mma.Ref, out), .{ .k = k, .n = n, .rows = rows, .out = if (f32_out) .f32 else .bf16 });
        }
        return g.mv(&x.p.glue, e, in, w, out, rows, k, n, f32_out);
    }
};

/// The points a timing harness may cut a layer at; each is the end of the stage it names.
pub const Stage = enum { none, attn_in, kv, q, ix_proj, ix_score, ix_select, core, out, ffn_in, route, xe_plan, xe_up, xe_down, experts, shared };

pub const StageProf = struct {
    q: mtl.Queue,
    ch: *@import("prompt_chunk.zig").Chunk,
    prev_gpu_s: f64 = 0,
    times_ms: [16]f64 = @splat(0),
    post_ms: f64 = 0,
};

fn cut(x: *const Px, e: *mtl.ComputeEncoder, st: Stage) !void {
    if (x.stage_prof) |sp| {
        sp.ch.close();
        try sp.ch.flush();
        const now_s = sp.ch.gpuSeconds();
        sp.times_ms[@backingInt(st)] += (now_s - sp.prev_gpu_s) * 1e3;
        sp.prev_gpu_s = now_s;
        sp.ch.open(sp.q);
        e.* = sp.ch.e;
    }
    if (x.stop == st) return error.Stopped;
}

/// A layer's streams, row r at position a + r: x [4][hidden] bf16 and pre [4] fp32 in, and the same out.
pub const Io = struct { x: Ref, pre: Ref, x_out: Ref, pre_out: Ref };

/// Window keys of positions [k, b), everything else for [o, b) (k <= o); `wmin`: lowest valid window row.
pub const Rows = struct { k: u32, o: u32, wmin: u32 = 0, compress: bool = true };

fn hc(c: *const Config) cl.Hc {
    return .{ .dim = c.hc_mult * c.hidden, .iters = c.hc_sinkhorn_iters, .eps = c.eps, .hc_eps = c.hc_eps, .alpha = c.hc_post_alpha };
}

/// The attention input of rows [from, b): the layer's mixes, hc pre and the norm into hn.
fn attnInput(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, from: u32) void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const n = x.b - from;
    const mix = [3]Ref{ x.at(s.mix_a[0], from, 16), x.at(s.mix_a[1], from, 16), x.at(s.mix_a[2], from, 64) };
    cl.hcmix(x.p, e, x.at(io.x, from, 8 * H), w.hc_attn, mix, n, hc(c));
    cl.hcpre(x.p, e, x.at(io.x, from, 8 * H), x.at(io.pre, from, 16), x.at(s.h, from, 2 * H), n, H);
    e.barrier();
    g.rmsnorm(&x.p.glue, e, x.at(s.h, from, 2 * H), w.attn_norm, x.at(s.hn, from, 2 * H), n, H, c.eps);
    e.barrier();
}

/// hc pre, attention, hc post, hc pre, MoE, hc post for rows [o, b); window keys for [k, b).
pub fn encode(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, rows: Rows) !void {
    var ce = e;
    return encodeMut(x, &ce, w, io, rows);
}

pub fn encodeMut(x: *const Px, e: *mtl.ComputeEncoder, w: *const weights.Layer, io: Io, rows: Rows) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const H = c.hidden;
    if (rows.k > rows.o or rows.o > x.b or rows.k < x.a or rows.k >= x.b) return error.BadRows;
    if (x.b > x.slot.limit or x.b > x.tables.positions) return error.PastLimit;
    attnInput(x, e.*, w, io, rows.k);
    try cut(x, e, .attn_in);
    try attention(x, e, w, rows);
    const o = rows.o;
    const n = x.b - o;
    if (n == 0) return;
    cl.hcpost(x.p, e.*, x.at(s.aout, o, 2 * H), x.at(io.x, o, 8 * H), x.at(s.mix_a[1], o, 16), x.at(s.mix_a[2], o, 64), x.at(s.x1, o, 8 * H), n, H);
    const mix = [3]Ref{ x.at(io.pre_out, o, 16), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64) };
    cl.hcmix(x.p, e.*, x.at(s.x1, o, 8 * H), w.hc_ffn, mix, n, hc(c));
    cl.hcpre(x.p, e.*, x.at(s.x1, o, 8 * H), x.at(s.mix_a[0], o, 16), x.at(s.h2, o, 2 * H), n, H);
    g.rmsnorm(gp, e.*, x.at(s.h2, o, 2 * H), w.ffn_norm, x.at(s.hn2, o, 2 * H), n, H, c.eps);
    try cut(x, e, .ffn_in);
    try moe(x, e, w, o);
    cl.hcpost(x.p, e.*, x.at(s.mout, o, 2 * H), x.at(s.x1, o, 8 * H), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64), x.at(io.x_out, o, 8 * H), n, H);
    if (x.stage_prof) |sp| {
        sp.ch.close();
        try sp.ch.flush();
        const now_s = sp.ch.gpuSeconds();
        sp.post_ms += (now_s - sp.prev_gpu_s) * 1e3;
        sp.prev_gpu_s = now_s;
        sp.ch.open(sp.q);
        e.* = sp.ch.e;
    }
}

/// The KV source's publish for every chunk row: its attention input and compressor (pool rows and index keys).
pub fn publish(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io) !void {
    const ratio = x.c.compressRatio(w.layer);
    if (!x.c.isKvSource(w.layer)) return error.NotKvSource;
    attnInput(x, e, w, io, x.a);
    try compress(x, e, w, ratio, x.a);
}

/// q for rows [o, b), window keys for [k, b) through the linear window, compressor, indexer, attention, output.
fn attention(x: *const Px, e: *mtl.ComputeEncoder, w: *const weights.Layer, rows: Rows) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const l = w.layer;
    const D = c.head_dim;
    const H = c.hidden;
    const k = rows.k;
    const o = rows.o;
    const nk = x.b - k;
    const no = x.b - o;
    const table = x.table(l);
    const pos = x.s.rec.pos;
    try cl.actqRows(x.p, e.*, x.at(s.hn, k, 2 * H), x.at(s.hq, k, 2 * H), nk, H);
    // the window: the ring's positions before k, then the keys of [k, b), all at row back + t - a
    const region = &x.slot.regions[l];
    const nw = kv.windowSlots(c);
    const g0 = @max(k -| back, rows.wmin);
    if (k > g0) g.scatter(gp, e.*, plus(whole(region.window), @as(usize, g0 % nw) * D * 2), s.lin, s.metaAt(s.rec.iota + back + g0 - x.a), k - g0, D * 2, 1);
    try x.lin(e.*, x.at(s.hq, k, 2 * H), w, .wkv, x.at(s.kv, k, 2 * D), nk);
    g.rmsnorm(gp, e.*, x.at(s.kv, k, 2 * D), w.kv_norm, x.at(s.kvn, k, 2 * D), nk, D, c.eps);
    try g.rope(gp, e.*, x.at(s.kvn, k, 2 * D), x.at(s.kvr, k, 2 * D), x.rec(pos, k), table, nk, 1, D, @intCast(x.tables.positions));
    const lin = plus(s.lin, @as(usize, back) * D * 2);
    try cl.actqRows(x.p, e.*, x.at(s.kvr, k, 2 * D), x.at(lin, k, 2 * D), nk, D);
    // the last window slots' worth of keys into both mirror slots of the ring
    const m = @min(nk, nw);
    g.scatter(gp, e.*, x.at(lin, x.b - m, 2 * D), whole(region.window), x.s.metaAt(s.rec.wdest + 2 * (x.b - m - x.a)), 2 * m, D * 2, 2);
    const ratio = c.compressRatio(l);
    if (ratio > 0 and c.isKvSource(l) and rows.compress) try compress(x, e.*, w, ratio, k);
    try cut(x, e, .kv);
    if (no == 0) return;
    // q: wq_a, q_norm, wq_b and RoPE on each head's last 64 dims
    try x.lin(e.*, x.at(s.hq, o, 2 * H), w, .wq_a, x.at(s.qa, o, 2 * c.q_lora), no);
    try cl.normq(x.p, e.*, x.at(s.qa, o, 2 * c.q_lora), w.q_norm, x.at(s.qr, o, 2 * c.q_lora), x.at(s.qrq, o, 2 * c.q_lora), no, c.q_lora, c.eps);
    const QH = c.heads * D;
    try x.lin(e.*, x.at(s.qrq, o, 2 * c.q_lora), w, .wq_b, x.at(s.q, o, 2 * QH), no);
    try g.rope(gp, e.*, x.at(s.q, o, 2 * QH), x.at(s.qrope, o, 2 * QH), x.rec(pos, o), table, no, c.heads, D, @intCast(x.tables.positions));
    try cut(x, e, .q);
    if (ratio > 0 and c.isIndexSource(l)) try indexer(x, e, w, ratio, o);
    try attnCoreAndOut(x, e, w, ratio, o);
}

pub fn attnCoreAndOut(x: *const Px, e: *mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const l = w.layer;
    const D = c.head_dim;
    const no = x.b - o;
    const QH = c.heads * D;
    const src = x.slot.source(c, l);
    const region = &x.slot.regions[l];
    const table = x.table(l);
    const q5_kv = kv.q5Enabled();
    if (q5_kv and ratio > 0 and src != null) {
        const ix_id = c.indexSource(l).?;
        const kv_id = c.kvSource(l).?;
        const mu: ?Ref = if (x.kv_mean) |km| .{ .buf = km, .off = @as(usize, kv_id) * D * 4 } else null;
        if (no <= s.kv_gather_cap) {
            var sel_ref: Ref = x.at(s.sel, o, 4 * attn.max_selected);
            var reused = false;
            if (x.kv_gather) |kvg| if (kvg.enabled and kvg.matchesPrefill(ix_id, kv_id, o, x.b)) {
                kvg.reuses += 1;
                sel_ref = plus(s.kv_gsel, @as(usize, o - kvg.o_base) * attn.max_selected * 4);
                reused = true;
            };
            if (!reused) {
                g.gatherKvQ5(gp, e.*, kv.poolRef(src.?), whole(src.?.sink.?), sel_ref, s.kv_gather, s.kv_gsel, mu, no, attn.max_selected, D, kv.q5_sink_rows);
                if (x.kv_gather) |kvg| if (kvg.enabled) kvg.setPrefill(ix_id, kv_id, o, x.b);
                sel_ref = s.kv_gsel;
            }
            const b: attn.Bind = .{
                .q = cv(attn.Ref, x.at(s.qrope, o, 2 * QH)),
                .w = cv(attn.Ref, s.lin),
                .c = cv(attn.Ref, s.kv_gather),
                .i = cv(attn.Ref, sel_ref),
                .m = cv(attn.Ref, s.metaAt(s.rec.comp + 8 * (o - x.a))),
                .sk = cv(attn.Ref, w.sink),
                .cs = cv(attn.Ref, table),
                .o = cv(attn.Ref, x.at(s.o, o, 2 * QH)),
            };
            try dispatchPromptAttn(x, e.*, b, .{ .rows = no, .heads = c.heads, .out = .bf16 });
        } else {
            if (x.kv_gather) |kvg| kvg.reset();
            var off: u32 = 0;
            while (off < no) : (off += s.kv_gather_cap) {
                const sub = @min(s.kv_gather_cap, no - off);
                g.gatherKvQ5(gp, e.*, kv.poolRef(src.?), whole(src.?.sink.?), x.at(s.sel, o + off, 4 * attn.max_selected), s.kv_gather, s.kv_gsel, mu, sub, attn.max_selected, D, kv.q5_sink_rows);
                const b: attn.Bind = .{
                    .q = cv(attn.Ref, x.at(s.qrope, o + off, 2 * QH)),
                    .w = cv(attn.Ref, s.lin),
                    .c = cv(attn.Ref, s.kv_gather),
                    .i = cv(attn.Ref, s.kv_gsel),
                    .m = cv(attn.Ref, s.metaAt(s.rec.comp + 8 * (o + off - x.a))),
                    .sk = cv(attn.Ref, w.sink),
                    .cs = cv(attn.Ref, table),
                    .o = cv(attn.Ref, x.at(s.o, o + off, 2 * QH)),
                };
                try dispatchPromptAttn(x, e.*, b, .{ .rows = sub, .heads = c.heads, .out = .bf16 });
            }
        }
    } else {
        var comp_ref: Ref = if (src) |r| kv.poolRef(r) else whole(region.window);
        var sel_ref: Ref = x.at(s.sel, o, 4 * attn.max_selected);
        // P10: Cross-layer gathered compressed-KV reuse for small/tail prefill (`no <= kv_gather_cap`, `keys > 512`, 0-ULP exact).
        if (ratio > 0 and src != null and no > 0 and no <= s.kv_gather_cap and (x.b / ratio) > attn.max_selected) {
            if (x.kv_gather) |kvg| if (kvg.enabled) {
                const ix_id = c.indexSource(l).?;
                const kv_id = c.kvSource(l).?;
                if (kvg.matchesPrefill(ix_id, kv_id, o, x.b)) {
                    kvg.reuses += 1;
                    comp_ref = s.kv_gather;
                    sel_ref = plus(s.kv_gsel, @as(usize, o - kvg.o_base) * attn.max_selected * 4);
                } else {
                    g.gatherKv(gp, e.*, kv.poolRef(src.?), sel_ref, s.kv_gather, s.kv_gsel, no, attn.max_selected, D / 2);
                    kvg.setPrefill(ix_id, kv_id, o, x.b);
                    comp_ref = s.kv_gather;
                    sel_ref = s.kv_gsel;
                }
            };
        }
        const b: attn.Bind = .{
            .q = cv(attn.Ref, x.at(s.qrope, o, 2 * QH)),
            .w = cv(attn.Ref, s.lin),
            .c = cv(attn.Ref, comp_ref),
            .i = cv(attn.Ref, sel_ref),
            .m = cv(attn.Ref, s.metaAt((if (ratio > 0) s.rec.comp else s.rec.swa) + 8 * (o - x.a))),
            .sk = cv(attn.Ref, w.sink),
            .cs = cv(attn.Ref, table),
            .o = cv(attn.Ref, x.at(s.o, o, 2 * QH)),
        };
        try dispatchPromptAttn(x, e.*, b, .{ .rows = no, .heads = c.heads, .out = .bf16 });
    }
    try cut(x, e, .core);
    try output(x, e, w, o);
}

fn dispatchPromptAttn(x: *const Px, e: mtl.ComputeEncoder, b: attn.Bind, call: attn.Call) !void {
    if (x.p.attn.nax_pipes) |*np| {
        if (attn.nax.eligible(call.heads)) {
            try attn.nax.encodePrompt(np, e, attn.naxBind(b), attn.naxCall(call));
        } else {
            try attn.encodePrompt(&x.p.attn, e, b, call);
        }
    } else if (x.p.attn.sgmm_pipes) |*sp| {
        try attn.sgmm.encodeSingle(sp, e, attn.sgmmBind(b), attn.sgmmCall(call));
    } else {
        try attn.encodePrompt(&x.p.attn, e, b, call);
    }
}

/// The release's bf16 linear `f` (comp_wkv, comp_wgate, ix_wk) of `rows` rows, or an EXL3 pack's trellis group of it.
fn half(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: []const u8, out: Ref, rows: u32, k: u32, n: u32, f32_out: bool) !void {
    if (w.x3) |*m| if (@field(m.m, f)) |gx| return x.x3Proj(e, gx, in, out, rows, f32_out);
    return x.mv(e, in, @field(w, f) orelse return error.MissingProjection, out, rows, k, n, f32_out);
}

/// The KV source's compressor over rows [from, b): pooled latents, the index keys and the FP4 pool rows.
fn compress(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, from: u32) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const n = x.b - from;
    const D = c.head_dim;
    const H = c.hidden;
    const region = &x.slot.regions[w.layer];
    const hn = x.at(s.hn, from, 2 * H);
    const lat = x.at(s.lat, from, 2 * D);
    if (ratio == 1) {
        try half(x, e, hn, w, "comp_wkv", lat, n, H, D, false);
        e.barrier();
    } else {
        try half(x, e, hn, w, "comp_wkv", x.at(s.cf, from, 4 * D), n, H, D, true);
        if (w.x3 != null) e.barrier();
        try half(x, e, hn, w, "comp_wgate", x.at(s.cg, from, 4 * D), n, H, D, true);
        e.barrier();
        cp.pool2(&x.p.compress, e, x.at(s.cf, from, 4 * D), x.at(s.cg, from, 4 * D), whole(region.carry.?), x.rec(s.rec.pos, from), lat, n, D);
        e.barrier();
    }
    const latn = x.at(s.latn, from, 2 * D);
    g.rmsnorm(gp, e, lat, w.comp_norm.?, latn, n, D, c.eps);
    e.barrier();
    const cpos = x.byRatio(s.rec.cpos, ratio, from);
    const dest = x.byRatio(s.rec.dest, ratio, from);
    const table = x.table(w.layer);
    const IXD = c.index_dim;
    try half(x, e, latn, w, "ix_wk", x.at(s.ik, from, 2 * IXD), n, D, IXD, false);
    try g.rope(gp, e, latn, x.at(s.latr, from, 2 * D), cpos, table, n, 1, D, @intCast(x.tables.positions));
    e.barrier();
    g.rmsnorm(gp, e, x.at(s.ik, from, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, from, 2 * IXD), n, IXD, c.eps);
    const keys = kv.keysRef(region);
    if (kv.q5Enabled()) {
        const mu: ?Ref = if (x.kv_mean) |km| .{ .buf = km, .off = @as(usize, w.layer) * D * 4 } else null;
        cp.q5Pack(&x.p.compress, e, x.at(s.latr, from, 2 * D), kv.poolRef(region), whole(region.sink.?), dest, mu, n, D, kv.q5_sink_rows);
    } else {
        cp.fp4rt(&x.p.compress, e, x.at(s.latr, from, 2 * D), kv.poolRef(region), dest, n, D);
    }
    e.barrier();
    try g.rope(gp, e, x.at(s.ikn, from, 2 * IXD), x.at(s.ikr, from, 2 * IXD), cpos, table, n, 1, IXD, @intCast(x.tables.positions));
    e.barrier();
    cp.fp4pack(&x.p.compress, e, x.at(s.ikr, from, 2 * IXD), keys, keys, n, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
    e.barrier();
}

/// The selection of rows [o, b): FP4 queries and weights, then scores, candidates and the top-512 a few rows at a time.
fn indexer(x: *const Px, e: *mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const n = x.b - o;
    const IX = c.index_heads * c.index_dim;
    try x.lin(e.*, x.at(s.qrq, o, 2 * c.q_lora), w, .ix_wq_b, x.at(s.ixq, o, 2 * IX), n);
    try g.rope(gp, e.*, x.at(s.ixq, o, 2 * IX), x.at(s.ixqr, o, 2 * IX), x.rec(s.rec.pos, o), x.table(w.layer), n, c.index_heads, c.index_dim, @intCast(x.tables.positions));
    cp.fp4pack(&x.p.compress, e.*, x.at(s.ixqr, o, 2 * IX), x.at(s.ixqc, o, IX / 2), x.at(s.ixqs, o, IX / 32), n, .{ .blocks = IX / 32, .in_stride = IX, .code_row = IX / 2, .scale_row = IX / 32 });
    try x.mv(e.*, x.at(s.hn, o, 2 * c.hidden), w.ix_wp.?, x.at(s.ixw, o, 2 * c.index_heads), n, c.hidden, c.index_heads, false);
    const src = x.slot.source(c, w.layer).?;
    const masked = c.usesCandidates(w.layer);
    try cut(x, e, .ix_proj);
    var t = o;
    while (t < x.b) : (t += s.ix_rows) {
        const rows = @min(s.ix_rows, x.b - t);
        const keys = (t + rows) / ratio;
        if (keys > s.keys) return error.PastLimit;
        const vis = x.byRatio(s.rec.vis, ratio, t);
        // Layer 20 writes every row's candidate mask; layers 24/28/32/36 read it, so cmask is not a ring.
        const cmask = x.at(s.cmask, t, s.blocks);
        if (keys > 0) {
            try ix.encode(&x.p.index, e.*, cv(ix.Ref, x.at(s.ixqc, t, IX / 2)), cv(ix.Ref, x.at(s.ixqs, t, IX / 32)), cv(ix.Ref, x.at(s.ixw, t, 2 * c.index_heads)), cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, s.scores), cv(ix.Ref, if (masked) cmask else s.scores), .{
                .rows = rows,
                .keys = keys,
                .start = t + 1,
                .ratio = ratio,
                .mask_stride = if (masked) s.blocks else 0,
            });
            if (c.isCandidateSource(w.layer)) cand.encode(x.p.cand, e.*, s.scores, vis, s.bscore, cmask, rows, keys, s.blocks, c.candidate_blocks);
        }
        if (x.stop != .ix_score) g.topk512(x.p.topk512, e.*, s.scores, vis, x.at(s.sel, t, 4 * attn.max_selected), rows, @max(keys, 1));
    }
    try cut(x, e, .ix_score);
    try cut(x, e, .ix_select);
}

/// o [rows][heads][512] of rows [o, b) to aout: act_quant per group, wo_a group by group, act_quant, then wo_b.
fn output(x: *const Px, e: *mtl.ComputeEncoder, w: *const weights.Layer, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    const ol = c.o_lora;
    try cl.actq(x.p, e.*, x.at(s.o, o, 2 * c.heads * c.head_dim), s.oq, .{ .k = kg, .nb = R, .na = G, .sa = kg, .sb = c.heads * c.head_dim, .ta = R * kg, .tb = kg });
    const fp8 = pipelines.fp8;
    const m3_tile_cap: u32 = if (!x.s.units) m3TileMaxRows() else 0;
    const use_small_woa = (promptSmallProj() and x.p.prefill_mode != .exact and R > 0 and R <= 64) or
        (m3_tile_cap > 0 and R > 0 and R <= m3_tile_cap);
    if (w.x3 == null and use_small_woa and
        kg % 32 == 0 and ol % 32 == 0 and fp8.tilesOf(kg, fp8.splitOf(kg)) <= fp8.max_tiles)
    {
        const wg: weights.Fp8 = .{ .w = w.wo_a.w, .s = w.wo_a.s, .k = kg, .n = ol };
        try x.projSmall(e.*, s.oq, wg, s.oa, R, .{
            .n = G,
            .xs = @as(i64, R) * kg * 2,
            .ws = @as(i64, ol) * kg,
            .ss = @as(i64, ol / 32) * (kg / 32),
            .ys = @as(i64, R) * ol * 2,
        }, xm.Int8Op.attn);
    } else {
        for (0..G) |gi| {
            const in = plus(s.oq, gi * R * kg * 2);
            const out = plus(s.oa, gi * R * ol * 2);
            // an EXL3 pack holds each group of wo_a as its own matrix
            if (w.x3) |*m| {
                try x.x3Proj(e.*, m.m.wo_a[gi] orelse return error.MissingProjection, in, out, R, false);
                continue;
            }
            const wg: weights.Fp8 = .{ .w = plus(w.wo_a.w, gi * ol * kg), .s = plus(w.wo_a.s, gi * ol / 32 * (kg / 32)), .k = kg, .n = ol };
            try x.proj(e.*, in, wg, out, R, xm.Int8Op.attn);
        }
    }
    try cl.actq(x.p, e.*, s.oa, s.ob, .{ .k = ol, .nb = R, .na = G, .sa = R * ol, .sb = ol, .ta = ol, .tb = G * ol });
    try x.lin(e.*, s.ob, w, .wo_b, x.at(s.aout, o, 2 * c.hidden), R);
    try cut(x, e, .out);
}

/// The MoE of rows [o, b): the route, the routed experts, the shared expert, the join.
fn moe(x: *const Px, e: *mtl.ComputeEncoder, w: *const weights.Layer, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const hn2 = x.at(s.hn2, o, 2 * H);
    if (x.ane) |sh| {
        if (x.queue != null and sh.canRun(R, x.chunk != null, x.stage_prof != null, x.stop != .none, w.x3 != null, x.expert_loop, x.lora != null and x.lora_on)) {
            return moeAne(x, e, w, o, sh, x.chunk.?, x.queue.?);
        }
    }
    try x.mv(e.*, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    g.route(x.p.route, e.*, .{ .logits = x.at(s.logits, o, 4 * c.experts), .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = x.at(s.image, o, 1), .picks = x.at(s.picks, o, 4 * K), .weights = x.at(s.wts, o, 4 * K) }, R, K, c.routed_scale);
    try cut(x, e, .route);
    if (w.has_pop25_moe and x.dynamoe == null) return error.MissingDynaMoE;
    const run_hot_moe = !w.has_pop25_moe or (if (x.dynamoe) |dm| (dm.has_hi and dm.mode != .off) else true);
    if (run_hot_moe) ex.use(e.*, w.backing());
    if (w.x3) |*m| return moeExl3(x, e, w.layer, m, o);
    const table: ex.Ref = .{ .buf = w.table };
    // Compute act_quant(hn2) -> s.hq2 once up front so both fast BF16/INT8 routed experts and shared experts reuse it!
    try cl.actqRows(x.p, e.*, hn2, x.at(s.hq2, o, 2 * H), R, H);
    const lora_fits = if (x.lora) |la| (!x.lora_on or (R <= la.scratch_rows and la.getExpertBank(w.layer) == null)) else true;
    if (lora_fits and canUseConcurrentMoe(prefillMoeConcurrent(), x.chunk != null, x.stage_prof != null, x.stop != .none, false, x.expert_loop, x.lora != null and x.lora_on)) {
        try moeConcurrent(x, e, w, o, table, x.chunk.?);
        try cut(x, e, .shared);
        return;
    }
    if (w.tfq6) |*m| {
        try expertsTfq6(x, e, o, m);
    } else if (w.has_pop25_moe and x.dynamoe != null) {
        try expertsPop25Mma(x, e, w, o, table, x.dynamoe.?);
    } else if (x.expert_loop) try expertsLoop(x, e.*, o, table) else try expertsMma(x, e, o, table);
    try cut(x, e, .experts);
    try x.proj(e.*, x.at(s.hq2, o, 2 * H), w.shared[0], x.at(s.sg, o, 2 * W), R, xm.Int8Op.shared);
    if (x.lora) |la| if (x.lora_on) la.apply(&x.p.lora, e.*, w.layer, .shared_w1, x.at(s.hq2, o, 2 * H), x.at(s.sg, o, 2 * W), R, false, 0xFFFFFFFF, false);
    try x.proj(e.*, x.at(s.hq2, o, 2 * H), w.shared[2], x.at(s.su, o, 2 * W), R, xm.Int8Op.shared);
    if (x.lora) |la| if (x.lora_on) la.apply(&x.p.lora, e.*, w.layer, .shared_w3, x.at(s.hq2, o, 2 * H), x.at(s.su, o, 2 * W), R, false, 0xFFFFFFFF, false);
    cl.swiglu(x.p, e.*, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
    try x.proj(e.*, x.at(s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R, xm.Int8Op.shared);
    if (x.lora) |la| if (x.lora_on) la.apply(&x.p.lora, e.*, w.layer, .shared_w2, x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false, 0xFFFFFFFF, false);
    cl.join(x.p, e.*, x.at(s.yr, o, 4 * H), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), R * H);
    try cut(x, e, .shared);
}

/// Opt-in Stage D Hybrid Prefill MoE (`TF_DSV41_ANE_SHARED=1`): dispatches the Shared Expert FFN onto the
/// 32-core Apple Neural Engine while the GPU executes `gate_w + route + routed experts` concurrently.
fn moeAne(
    x: *const Px,
    e: *mtl.ComputeEncoder,
    w: *const weights.Layer,
    o: u32,
    sh: *ane_shared.SharedAne,
    ch: *@import("prompt_chunk.zig").Chunk,
    queue: mtl.Queue,
) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const K = c.topk;
    const hn2 = x.at(s.hn2, o, 2 * H);
    if (w.has_pop25_moe and x.dynamoe == null) return error.MissingDynaMoE;

    // 1. Pack `hn2` into IOSurface FP16 planes and signal the ANE worker thread immediately.
    const sig_out = try sh.submit(ch, e, queue, w.layer, hn2.buf, hn2.off, R, H);

    // 2. Run router + routed experts on all GPU cores in parallel with ANE Shared Expert.
    const run_hot_moe = !w.has_pop25_moe or (if (x.dynamoe) |dm| (dm.has_hi and dm.mode != .off) else true);
    if (run_hot_moe) ex.use(e.*, w.backing());
    try x.mv(e.*, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    g.route(x.p.route, e.*, .{ .logits = x.at(s.logits, o, 4 * c.experts), .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = x.at(s.image, o, 1), .picks = x.at(s.picks, o, 4 * K), .weights = x.at(s.wts, o, 4 * K) }, R, K, c.routed_scale);
    const xp = &x.p.xmma;
    const i8_cfg = xm.int8Config(x.p.prefill_mode);
    const use_i8 = i8_cfg.allow(xm.Int8Op.experts, R) and xp.xbf != null and xp.xi8 != null and (H % 128) == 0 and (c.expert_width % 128) == 0;
    const use_bf16 = !use_i8 and x.p.prefill_mode != .exact and xp.xbf != null and (H % 64) == 0 and (c.expert_width % 64) == 0;
    if (use_bf16 or use_i8 or w.tfq6 != null) {
        try cl.actqRows(x.p, e.*, hn2, x.at(s.hq2, o, 2 * H), R, H);
    }
    const table: ex.Ref = .{ .buf = w.table };
    if (w.tfq6) |*m| {
        try expertsTfq6(x, e, o, m);
    } else if (w.has_pop25_moe and x.dynamoe != null) {
        try expertsPop25Mma(x, e, w, o, table, x.dynamoe.?);
    } else {
        try expertsMma(x, e, o, table);
    }

    // 3. Commit GPU routed experts, wait on ANE completion event, and fuse `yr + ane_plane -> mout`.
    const yr = x.at(s.yr, o, 4 * H);
    const mout = x.at(s.mout, o, 2 * H);
    try sh.waitAndJoin(ch, e, queue, sig_out, yr.buf, yr.off, mout.buf, mout.off, R, H);
    try cut(x, e, .shared);
}

/// Opt-in concurrent prefill MoE (`TF_DSV41_PREFILL_MOE_CONCURRENT=1`): overlaps the shared expert
/// (`shared[0]`, `shared[2]`, `swiglu`, `shared[1]`) with routed experts on a `.concurrent` encoder
/// bracketed by explicit memory barriers, preserving exact numerical semantics.
fn moeConcurrent(x: *const Px, e: *mtl.ComputeEncoder, w: *const weights.Layer, o: u32, table: ex.Ref, ch: *@import("prompt_chunk.zig").Chunk) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const R = x.b - o;
    const is_pop25 = w.has_pop25_moe and x.dynamoe != null;
    const run_hot = !is_pop25 or (x.dynamoe.?.has_hi and x.dynamoe.?.mode != .off);
    const call: xm.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts };
    if (run_hot) try xm.check(call);
    if (is_pop25) try x.dynamoe.?.ensureScratch(R);

    const route: ex.Route = .{
        .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)),
        .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)),
        .slots = cv(ex.Ref, s.plan[0]),
        .nslots = cv(ex.Ref, s.plan[1]),
        .pairs = cv(ex.Ref, s.plan[2]),
        .where = cv(ex.Ref, s.plan[3]),
    };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts };
    const hn2 = x.at(s.hn2, o, 2 * H);
    const hn2_ex = cv(ex.Ref, hn2);
    const hq2 = x.at(s.hq2, o, 2 * H);
    const sg = x.at(s.sg, o, 2 * W);
    const su = x.at(s.su, o, 2 * W);
    const sact = x.at(s.sact, o, 2 * W);
    const sactq = x.at(s.sactq, o, 2 * W);
    const sout = x.at(s.sout, o, 2 * H);

    const xp = &x.p.xmma;
    const i8_cfg = xm.int8Config(x.p.prefill_mode);
    const use_i8 = run_hot and i8_cfg.allow(xm.Int8Op.experts, R) and xp.xbf != null and xp.xi8 != null and (H % 128) == 0 and (W % 128) == 0;
    const use_bf16 = run_hot and !use_i8 and x.p.prefill_mode != .exact and xp.xbf != null and (H % 64) == 0 and (W % 64) == 0;
    // When shared projections use INT8 they share `s.w_tmp`/`s.xcodes`/`s.xscales`, so serialize w1/w3 across waves.
    const shared_uses_i8 = x.p.prefill_mode != .exact and i8_cfg.allow(xm.Int8Op.shared, R) and x.s.units and (!promptSmallProj() or R > 64);

    ch.setDispatch(.concurrent);
    e.* = ch.e;
    errdefer {
        ch.setDispatch(.serial);
        e.* = ch.e;
    }
    e.*.barrier();

    // Wave 1: route plan (+ cold FWHT / exact quant) alongside shared w1 (and shared w3 when not sharing INT8 scratch) + fused dual LoRA A!
    const active_lora: ?*const lora_.Adapter = if (x.lora_on) x.lora else null;
    ex.plan(&x.p.experts, e.*, route, dcall);
    if (is_pop25) {
        const dm = x.dynamoe.?;
        dm.useColdResources(e.*, w.layer);
        if (dm.needsFwhtX(w.layer)) dm.encodeFwhtX(e.*, w.layer, hn2_ex, R);
    }
    if (run_hot and !use_bf16 and !use_i8) {
        xm.quant(xp, e.*, cv(xm.Ref, hn2), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
    }
    try x.proj(e.*, hq2, w.shared[0], sg, R, xm.Int8Op.shared);
    if (!shared_uses_i8) {
        try x.proj(e.*, hq2, w.shared[2], su, R, xm.Int8Op.shared);
    }
    const la_up = if (active_lora) |la| la.applyAPair(&x.p.lora, e.*, w.layer, .shared_w1, .shared_w3, true, hq2, R, 0xFFFFFFFF) else lora_.PairActive{};
    e.*.barrier();

    // Wave 2: routed tiles + gather/quant (+ cold tally when prefill promotion/dump is enabled) alongside shared SwiGLU / LoRA B / shared w3
    if (is_pop25 and x.dynamoe.?.shouldTallyPrefill()) {
        x.dynamoe.?.encodeTally(e.*, w.layer, route.slots, route.nslots);
    }
    if (run_hot) {
        if (use_bf16) {
            xm.tiles64(xp, e.*, route, cv(xm.Ref, s.xtiles));
            xm.gatherBf16(xp, e.*, cv(xm.Ref, hq2), route, cv(xm.Ref, s.xgath), call);
        } else if (use_i8) {
            xm.tiles64(xp, e.*, route, cv(xm.Ref, s.xtiles));
            xm.quantGatherI8(xp, e.*, cv(xm.Ref, hq2), route, cv(xm.Ref, s.xgath), call);
        } else {
            xm.tiles(xp, e.*, route, cv(xm.Ref, s.xtiles));
        }
    }
    const swiglu_in_wave3 = shared_uses_i8 or la_up.any();
    if (!shared_uses_i8) {
        if (la_up.any()) {
            const la = active_lora.?;
            if (la_up.first) la.applyB(&x.p.lora, e.*, w.layer, .shared_w1, sg, R, false, 0xFFFFFFFF, 0);
            if (la_up.second) la.applyB(&x.p.lora, e.*, w.layer, .shared_w3, su, R, false, 0xFFFFFFFF, 1);
        } else {
            cl.swiglu(x.p, e.*, sg, su, sact, sactq, R * W, c.swiglu_limit);
        }
    } else {
        try x.proj(e.*, hq2, w.shared[2], su, R, xm.Int8Op.shared);
        if (la_up.first) active_lora.?.applyB(&x.p.lora, e.*, w.layer, .shared_w1, sg, R, false, 0xFFFFFFFF, 0);
    }
    e.*.barrier();

    // Wave 3: routed up alongside shared w2 / SwiGLU / shared_w3 LoRA B (when shared_uses_i8 + w3 LoRA)
    if (run_hot) {
        if (use_bf16) {
            xm.upBf16(xp, e.*, cv(xm.Ref, s.xgath), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        } else if (use_i8) {
            xm.upI8(xp, e.*, cv(xm.Ref, s.xgath), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        } else {
            xm.up(xp, e.*, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        }
    }
    if (is_pop25) {
        x.dynamoe.?.encodeUp(e.*, w.layer, w.table, route, hn2_ex, cv(ex.Ref, s.act), R, true);
    }
    var la_w2 = false;
    const swiglu_in_wave4 = shared_uses_i8 and la_up.second;
    if (!swiglu_in_wave3) {
        try x.proj(e.*, sactq, w.shared[1], sout, R, xm.Int8Op.shared);
        if (active_lora) |la| la_w2 = la.applyA(&x.p.lora, e.*, w.layer, .shared_w2, sactq, R, 0xFFFFFFFF, 0);
    } else if (!swiglu_in_wave4) {
        cl.swiglu(x.p, e.*, sg, su, sact, sactq, R * W, c.swiglu_limit);
    } else {
        active_lora.?.applyB(&x.p.lora, e.*, w.layer, .shared_w3, su, R, false, 0xFFFFFFFF, 1);
    }
    e.*.barrier();

    // Wave 4: routed down alongside shared w2 (+ LoRA A) / shared w2 LoRA B / deferred SwiGLU
    const amort_w2 = is_pop25 and x.dynamoe.?.canAmortizeDownRot(w.layer, run_hot);
    if (run_hot) {
        if (use_bf16) {
            xm.downBf16(xp, e.*, cv(xm.Ref, s.act), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        } else if (use_i8) {
            xm.downI8(xp, e.*, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        } else {
            xm.down(xp, e.*, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        }
    }
    if (is_pop25) {
        x.dynamoe.?.encodeDown(e.*, w.layer, w.table, route, cv(ex.Ref, s.eout), R, true, amort_w2);
    }
    if (!swiglu_in_wave3) {
        if (la_w2) {
            active_lora.?.applyB(&x.p.lora, e.*, w.layer, .shared_w2, sout, R, false, 0xFFFFFFFF, 0);
            la_w2 = false;
        }
    } else if (!swiglu_in_wave4) {
        try x.proj(e.*, sactq, w.shared[1], sout, R, xm.Int8Op.shared);
        if (active_lora) |la| la_w2 = la.applyA(&x.p.lora, e.*, w.layer, .shared_w2, sactq, R, 0xFFFFFFFF, 0);
    } else {
        cl.swiglu(x.p, e.*, sg, su, sact, sactq, R * W, c.swiglu_limit);
    }
    e.*.barrier();

    // Wave 5: routed combine (+ optional inverse FWHT) alongside shared_w2 LoRA B (or deferred shared_w2 + LoRA A)
    ex.combine(&x.p.experts, e.*, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
    if (swiglu_in_wave4) {
        try x.proj(e.*, sactq, w.shared[1], sout, R, xm.Int8Op.shared);
        if (active_lora) |la| la_w2 = la.applyA(&x.p.lora, e.*, w.layer, .shared_w2, sactq, R, 0xFFFFFFFF, 0);
    } else if (la_w2) {
        active_lora.?.applyB(&x.p.lora, e.*, w.layer, .shared_w2, sout, R, false, 0xFFFFFFFF, 0);
        la_w2 = false;
    }
    if (amort_w2 or la_w2) {
        e.*.barrier();
        if (amort_w2) x.dynamoe.?.encodeInvFwhtYr(e.*, w.layer, cv(ex.Ref, x.at(s.yr, o, 4 * H)), R);
        if (la_w2) active_lora.?.applyB(&x.p.lora, e.*, w.layer, .shared_w2, sout, R, false, 0xFFFFFFFF, 0);
    }
    e.*.barrier();

    ch.setDispatch(.serial);
    e.* = ch.e;
    cl.join(x.p, e.*, x.at(s.yr, o, 4 * H), sout, x.at(s.mout, o, 2 * H), R * H);
}

/// The routed and shared experts of rows [o, b) on an EXL3 pack, 16 rows a launch: each reads act_quant(hn2).
fn moeExl3(x: *const Px, e: *mtl.ComputeEncoder, layer: u32, m: *const weights.X3, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    try cl.actqRows(x.p, e.*, x.at(s.hn2, o, 2 * H), x.at(s.hq2, o, 2 * H), R, H);
    const sh = m.m.shared;
    if (p.tensorops_moe != null) {
        if (R >= 16 and pipelines.exl3.canTensorOpsMoE(p, m.experts, H, W, K, R)) {
            try pipelines.exl3.gateUp(p, e.*, sh[0], sh[2], x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
            try x.x3Proj(e.*, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
            // one call: encodeMoE chunks rows by itself, so a short tail never re-enters the exact path
            if (try pipelines.exl3.expertsTensorOps(p, e.*, x.at(s.hq2, o, 2 * H), m.experts, x.at(s.picks, o, 4 * K), x.at(s.wts, o, 4 * K), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), s.act, s.eout, s.moe_scratch, R, H, W, K, c.swiglu_limit, true)) {
                try cut(x, e, .shared);
                return;
            }
        }
        pipelines.exl3.noteMoeFallback();
    }
    if (!x.expert_loop) if (p.fast) |*fp| {
        const chunk_cap = pipelines.exl3.fastMaxRows(K);
        if (pipelines.exl3.canFastExperts(m.experts, H, W, K, @min(chunk_cap, R))) {
            try pipelines.exl3.gateUp(p, e.*, sh[0], sh[2], x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
            try x.x3Proj(e.*, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
            if (x.lora) |la| if (x.lora_on) la.apply(&x.p.lora, e.*, layer, .shared_w2, x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false, 0xFFFFFFFF, false);
            var t = o;
            while (t < x.b) : (t += chunk_cap) {
                const rows = @min(chunk_cap, x.b - t);
                try pipelines.exl3.expertsFast(fp, e.*, x.at(s.hq2, t, 2 * H), m.experts, x.at(s.picks, t, 4 * K), x.at(s.wts, t, 4 * K), x.at(s.sout, t, 2 * H), x.at(s.mout, t, 2 * H), s.x3, rows, H, W, K, c.swiglu_limit, true);
            }
            try cut(x, e, .shared);
            return;
        }
    };
    try exactExpertCalls(ExactExpert{ .x = x, .e = e.*, .m = m }, o, x.b, .{ .rows = 0, .k = H, .n = W, .experts = c.experts, .topk = K });
    try cut(x, e, .experts);
    try pipelines.exl3.gateUp(p, e.*, sh[0], sh[2], x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
    try x.x3Proj(e.*, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
    if (x.lora) |la| if (x.lora_on) la.apply(&x.p.lora, e.*, layer, .shared_w2, x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false, 0xFFFFFFFF, false);
    cl.join(x.p, e.*, x.at(s.yr, o, 4 * H), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), R * H);
    try cut(x, e, .shared);
}

/// The production fallback's expert Calls; a recorder can consume the same calls without a device.
pub fn exactExpertCalls(consumer: anytype, start: u32, end: u32, shape: ex.Call) !void {
    var t = start;
    while (t < end) : (t += pipelines.exl3.xe_max_rows) {
        var call = shape;
        call.rows = @min(pipelines.exl3.xe_max_rows, end - t);
        try consumer.emit(t, call);
    }
}

const ExactExpert = struct {
    x: *const Px,
    e: mtl.ComputeEncoder,
    m: *const weights.X3,

    pub fn emit(z: @This(), t: u32, call: ex.Call) !void {
        const x = z.x;
        const e = z.e;
        const s = x.s;
        const H = call.k;
        const K = call.topk;
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        try pipelines.exl3.experts(p, e, x.at(s.hq2, t, 2 * H), z.m.experts, route, s.act, s.eout, s.x3, call, x.c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
};

test "EXL3 exact prompt caller: fast-disabled and rejected-layout segments use expert-sized Calls" {
    const Recorder = struct {
        next: u32,
        calls: usize = 0,
        pub fn emit(r: *@This(), at: u32, call: ex.Call) !void {
            try std.testing.expectEqual(r.next, at);
            try ex.check(call);
            try std.testing.expect(call.rows >= 1 and call.rows <= 16);
            r.next += call.rows;
            r.calls += 1;
        }
    };
    for ([_]u32{ 17, 33, 256, 257 }) |rows| for ([_]u32{ 0, 19 }) |offset| {
        var r: Recorder = .{ .next = offset };
        try exactExpertCalls(&r, offset, offset + rows, .{ .rows = 0 });
        try std.testing.expectEqual(offset + rows, r.next);
        try std.testing.expectEqual(@as(usize, (rows + 15) / 16), r.calls);
    };
}

/// Routed experts of rows [o, b) on Metal 4 NAX grouped TFQ kernels (R > 64) or decode kernels.
fn expertsTfq6(x: *const Px, e: *mtl.ComputeEncoder, o: u32, m: *const @import("weights_tfq6.zig").Layer) !void {
    const tp = if (x.p.tfq6) |*q| q else return error.TfqPipelinesMissing;
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const R = x.b - o;
    if (pipelines.tfq6.canUsePrefillNax(m, R, tp)) {
        const call: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e.*, route, call);
        e.barrier();
        pipelines.tfq6.encodePrefillTiles(tp, e.*, route, s.xtiles);
        e.barrier();
        try cut(x, e, .xe_plan);
        pipelines.tfq6.encodePrefillGuNax(tp, e.*, m, x.at(s.hq2, o, 2 * H), route, s.xtiles, s.act, call, c.swiglu_limit);
        e.barrier();
        try cut(x, e, .xe_up);
        pipelines.tfq6.encodePrefillDownNax(tp, e.*, m, s.xtiles, s.act, s.eout, call, c.swiglu_limit);
        e.barrier();
        try cut(x, e, .xe_down);
        ex.combine(&x.p.experts, e.*, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, call);
        e.barrier();
        return;
    }
    const step: u32 = 512;
    var t = o;
    while (t < x.b) : (t += step) {
        const call: ex.Call = .{ .rows = @min(step, x.b - t), .k = H, .n = W, .experts = c.experts };
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e.*, route, call);
        e.barrier();
        pipelines.tfq6.encodeRouted(tp, e.*, m, x.at(s.hq2, t, 2 * H), route, s.tfq6, s.eout, call, c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e.*, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
}

/// Routed experts of rows [o, b) on the decode row kernels, ps.expert_rows a launch.
fn expertsLoop(x: *const Px, e: mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    var t = o;
    while (t < x.b) : (t += ps.expert_rows) {
        const call: ex.Call = .{ .rows = @min(ps.expert_rows, x.b - t), .k = H, .n = W, .experts = c.experts };
        try ex.check(call);
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        ex.up(&x.p.experts, e, cv(ex.Ref, x.at(s.hn2, t, 2 * H)), table, route, cv(ex.Ref, s.act), call);
        e.barrier();
        ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
}

/// Routed experts of rows [o, b) in one grouped MXFP4 pass: plan, tiles, act_quant, gate and up, down, combine.
fn expertsMma(x: *const Px, e: *mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const K = c.topk;
    const R = x.b - o;
    const call: xm.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    ex.plan(&x.p.experts, e.*, route, dcall);
    const xp = &x.p.xmma;
    const i8_cfg = xm.int8Config(x.p.prefill_mode);
    const use_i8 = i8_cfg.allow(xm.Int8Op.experts, R) and xp.xbf != null and xp.xi8 != null and (H % 128) == 0 and (c.expert_width % 128) == 0;
    const use_bf16 = !use_i8 and x.p.prefill_mode != .exact and xp.xbf != null and (H % 64) == 0 and (c.expert_width % 64) == 0;
    if (use_bf16) {
        xm.tiles64(xp, e.*, route, cv(xm.Ref, s.xtiles));
        xm.gatherBf16(xp, e.*, cv(xm.Ref, x.at(s.hq2, o, 2 * H)), route, cv(xm.Ref, s.xgath), call);
        try cut(x, e, .xe_plan);
        xm.upBf16(xp, e.*, cv(xm.Ref, s.xgath), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        try cut(x, e, .xe_up);
        xm.downBf16(xp, e.*, cv(xm.Ref, s.act), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        try cut(x, e, .xe_down);
    } else if (use_i8) {
        xm.tiles64(xp, e.*, route, cv(xm.Ref, s.xtiles));
        xm.quantGatherI8(xp, e.*, cv(xm.Ref, x.at(s.hq2, o, 2 * H)), route, cv(xm.Ref, s.xgath), call);
        try cut(x, e, .xe_plan);
        xm.upI8(xp, e.*, cv(xm.Ref, s.xgath), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        try cut(x, e, .xe_up);
        xm.downI8(xp, e.*, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        try cut(x, e, .xe_down);
    } else {
        xm.tiles(xp, e.*, route, cv(xm.Ref, s.xtiles));
        xm.quant(xp, e.*, cv(xm.Ref, x.at(s.hn2, o, 2 * H)), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
        try cut(x, e, .xe_plan);
        xm.up(xp, e.*, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        try cut(x, e, .xe_up);
        xm.down(xp, e.*, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        try cut(x, e, .xe_down);
    }
    ex.combine(&x.p.experts, e.*, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
}

/// Dual-tier prefill MoE: hot experts via native MXFP4 MMA (`table[e].w1p != 0`), cold experts via batched POP25/MMA (`table[e].w1p == 0`).
fn expertsPop25Mma(x: *const Px, e: *mtl.ComputeEncoder, w: *const weights.Layer, o: u32, table: ex.Ref, dm: *sioq_dynamoe.DynaMoE) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const K = c.topk;
    const R = x.b - o;
    const run_hot = dm.has_hi and dm.mode != .off;
    const call: xm.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    if (run_hot) try xm.check(call);
    try dm.ensureScratch(R);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    const hn2 = cv(ex.Ref, x.at(s.hn2, o, 2 * H));
    ex.plan(&x.p.experts, e.*, route, dcall);
    if (dm.shouldTallyPrefill()) dm.encodeTally(e.*, w.layer, route.slots, route.nslots);
    dm.useColdResources(e.*, w.layer);
    const xp = &x.p.xmma;
    const i8_cfg = xm.int8Config(x.p.prefill_mode);
    const hot_i8 = run_hot and i8_cfg.allow(xm.Int8Op.experts, R) and xp.xbf != null and xp.xi8 != null and (H % 128) == 0 and (c.expert_width % 128) == 0;
    const hot_bf16 = run_hot and !hot_i8 and x.p.prefill_mode != .exact and xp.xbf != null and (H % 64) == 0 and (c.expert_width % 64) == 0;
    if (run_hot) {
        if (hot_bf16) {
            xm.tiles64(xp, e.*, route, cv(xm.Ref, s.xtiles));
            xm.gatherBf16(xp, e.*, cv(xm.Ref, x.at(s.hq2, o, 2 * H)), route, cv(xm.Ref, s.xgath), call);
        } else if (hot_i8) {
            xm.tiles64(xp, e.*, route, cv(xm.Ref, s.xtiles));
            xm.quantGatherI8(xp, e.*, cv(xm.Ref, x.at(s.hq2, o, 2 * H)), route, cv(xm.Ref, s.xgath), call);
        } else {
            xm.tiles(xp, e.*, route, cv(xm.Ref, s.xtiles));
            xm.quant(xp, e.*, cv(xm.Ref, x.at(s.hn2, o, 2 * H)), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
        }
    }
    if (dm.needsFwhtX(w.layer)) dm.encodeFwhtX(e.*, w.layer, hn2, R);
    try cut(x, e, .xe_plan);
    if (run_hot) {
        if (hot_bf16) {
            xm.upBf16(xp, e.*, cv(xm.Ref, s.xgath), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        } else if (hot_i8) {
            xm.upI8(xp, e.*, cv(xm.Ref, s.xgath), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        } else {
            xm.up(xp, e.*, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        }
    }
    dm.encodeUp(e.*, w.layer, w.table, route, hn2, cv(ex.Ref, s.act), R, true);
    try cut(x, e, .xe_up);
    const amort_w2 = dm.canAmortizeDownRot(w.layer, run_hot);
    if (run_hot) {
        if (hot_bf16) {
            xm.downBf16(xp, e.*, cv(xm.Ref, s.act), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        } else if (hot_i8) {
            xm.downI8(xp, e.*, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        } else {
            xm.down(xp, e.*, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        }
    }
    dm.encodeDown(e.*, w.layer, w.table, route, cv(ex.Ref, s.eout), R, true, amort_w2);
    try cut(x, e, .xe_down);
    ex.combine(&x.p.experts, e.*, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
    if (amort_w2) {
        e.*.barrier();
        dm.encodeInvFwhtYr(e.*, w.layer, cv(ex.Ref, x.at(s.yr, o, 4 * H)), R);
    }
}

test "dsv41 prompt_layer: TF_DSV41_PREFILL_MOE_CONCURRENT defaults on with =0 rollback and gates eligibility cleanly" {
    const t = std.testing;
    try t.expect(parsePrefillMoeConcurrent(null));
    try t.expect(parsePrefillMoeConcurrent(""));
    try t.expect(!parsePrefillMoeConcurrent("0"));
    try t.expect(!parsePrefillMoeConcurrent("false"));
    try t.expect(!parsePrefillMoeConcurrent("off"));
    try t.expect(!parsePrefillMoeConcurrent("no"));
    try t.expect(parsePrefillMoeConcurrent("1"));
    try t.expect(parsePrefillMoeConcurrent("true"));
    try t.expect(parsePrefillMoeConcurrent("ON"));
    try t.expect(parsePrefillMoeConcurrent(" yes "));

    // Eligibility requires opt-in enabled, chunk handle, no stage_prof/stop, non-EXL3, non-loop, no active LoRA
    try t.expect(canUseConcurrentMoe(true, true, false, false, false, false, false));
    try t.expect(!canUseConcurrentMoe(false, true, false, false, false, false, false));
    try t.expect(!canUseConcurrentMoe(true, false, false, false, false, false, false));
    try t.expect(!canUseConcurrentMoe(true, true, true, false, false, false, false));
    try t.expect(!canUseConcurrentMoe(true, true, false, true, false, false, false));
    try t.expect(!canUseConcurrentMoe(true, true, false, false, true, false, false));
    try t.expect(!canUseConcurrentMoe(true, true, false, false, false, true, false));
    // P13 (`omlx #6480`): concurrent prefill MoE overlap stays active under runtime LoRA!
    try t.expect(canUseConcurrentMoe(true, true, false, false, false, false, true));
}
