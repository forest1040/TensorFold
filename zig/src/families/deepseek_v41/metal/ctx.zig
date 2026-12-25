//! What a layer's encoders share in one launch: the config, kernels, buffers, the slot's state and the rows' geometry.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const pipelines = @import("pipelines.zig");
const scratch = @import("scratch.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const weights = @import("weights.zig");
const lora_ = @import("lora.zig");
const sioq_dynamoe = @import("sioq_dynamoe.zig");

pub const Ref = pipelines.glue.Ref;
const fp8 = pipelines.fp8;

/// One slot's rows of a launch: its state, first position and row count; rows follow in order from row `r0`.
pub const Seg = struct { slot: *const kv.Slot, p0: u32, r0: u32, n: u32 };

/// P10: Cross-layer gathered compressed-KV reuse tracker (`38 -> 8` gathers per step across `.reuse` layers).
pub const KvGatherState = struct {
    enabled: bool = true,
    ix_src: ?u32 = null,
    kv_src: ?u32 = null,
    rows: u32 = 0,
    o_base: u32 = 0,
    b_end: u32 = 0,
    gathers: u32 = 0,
    reuses: u32 = 0,

    pub fn reset(g: *KvGatherState) void {
        g.ix_src = null;
        g.kv_src = null;
        g.rows = 0;
        g.o_base = 0;
        g.b_end = 0;
    }

    pub fn matchesDecode(g: *const KvGatherState, ix_src: u32, kv_src: u32, rows: u32) bool {
        return g.ix_src == ix_src and g.kv_src == kv_src and g.rows == rows;
    }

    pub fn setDecode(g: *KvGatherState, ix_src: u32, kv_src: u32, rows: u32) void {
        g.ix_src = ix_src;
        g.kv_src = kv_src;
        g.rows = rows;
        g.gathers += 1;
    }

    pub fn matchesPrefill(g: *const KvGatherState, ix_src: u32, kv_src: u32, o: u32, b: u32) bool {
        return g.ix_src == ix_src and g.kv_src == kv_src and o >= g.o_base and b == g.b_end;
    }

    pub fn setPrefill(g: *KvGatherState, ix_src: u32, kv_src: u32, o: u32, b: u32) void {
        g.ix_src = ix_src;
        g.kv_src = kv_src;
        g.o_base = o;
        g.b_end = b;
        g.rows = b - o;
        g.gathers += 1;
    }
};

var kv_gather_env_cache: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);

/// P10: `TF_DSV41_KV_REUSE_GATHER` (default on; `=0` disables): cross-layer gathered compressed-KV reuse (`38 -> 8`).
pub fn kvReuseGatherEnabled() bool {
    if (!@import("builtin").is_test) {
        const v = kv_gather_env_cache.load(.acquire);
        if (v != 0) return v == 2;
    }
    const on = blk: {
        const raw = std.c.getenv("TF_DSV41_KV_REUSE_GATHER") orelse break :blk true;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len == 0) break :blk true;
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) break :blk false;
        break :blk true;
    };
    if (!@import("builtin").is_test) kv_gather_env_cache.store(if (on) 2 else 1, .release);
    return on;
}

pub const Ctx = struct {
    c: *const Config,
    p: *const pipelines.Pipelines,
    s: *const scratch.Scratch,
    slot: *const kv.Slot,
    tables: *const rope.Tables,
    /// the launch's first position and its row count (consecutive positions of one stream)
    p0: u32,
    rows: u32,
    /// rows of several slots, one segment each in row order (empty: the launch is one stream's `p0`, `rows`)
    segs: []const Seg = &.{},
    /// first row of this context inside the launch's buffers (nonzero only in a segment's context of `parts`)
    r0: u32 = 0,
    /// optional runtime PEFT LoRA adapter and per-row active bitmask (0 = no LoRA active on any row)
    lora: ?*const lora_.Adapter = null,
    lora_mask: u32 = 0,
    /// true when weights + all slot KV buffers in this launch are already in the queue's MTLResidencySet
    resident: bool = false,
    /// optional SiOQ v0.9.2 POP25 + SIOQHI01 DynaMoE runtime
    dynamoe: ?*sioq_dynamoe.DynaMoE = null,
    /// Optional P16 SIQKVMN1 per-channel KV means `[layers][head_dim] f32` (null: 0-ULP no-op)
    kv_mean: ?mtl.Buffer = null,
    /// P10: cross-layer gathered compressed-KV reuse state (shared across layers in one forward round)
    kv_gather: ?*KvGatherState = null,
    /// P8 (inkspeed bd00817): true strictly for 8-bit DSpark drafter block passes (never 4-bit target decode)
    is_dspark: bool = false,
    /// Optional LatentLoop Soft Thinking launch descriptor (`null` = untouched discrete `g.embed`)
    soft_embed: ?*const @import("soft_think.zig").Launch = null,

    /// Total rows of the launch.
    pub fn total(x: *const Ctx) u32 {
        return if (x.segs.len == 0) x.rows else x.segs[x.segs.len - 1].r0 + x.segs[x.segs.len - 1].n;
    }

    /// The contexts of the slot-bound stages: one a segment, each over its rows only (just this one without segments).
    pub fn parts(x: *const Ctx, out: *[pipelines.max_rows]Ctx) []const Ctx {
        if (x.segs.len == 0) {
            out[0] = x.*;
            return out[0..1];
        }
        for (x.segs, 0..) |sg, i| {
            out[i] = x.*;
            out[i].slot = sg.slot;
            out[i].p0 = sg.p0;
            out[i].rows = sg.n;
            out[i].r0 = sg.r0;
            out[i].segs = &.{};
        }
        return out[0..x.segs.len];
    }

    /// A row-indexed buffer at this context's first row, `bytes` a row.
    pub fn row(x: *const Ctx, r: Ref, bytes: usize) Ref {
        return plus(r, @as(usize, x.r0) * bytes);
    }

    /// The row records at Meta index `at`, `stride` entries a row, from this context's first row.
    pub fn metaRow(x: *const Ctx, at: usize, stride: usize) Ref {
        return x.s.metaAt(at + stride * x.r0);
    }

    /// A dense FP8 projection of the launch's rows: x [rows][k] bf16 to y [rows][n].
    pub fn proj(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, f32_out: bool) !void {
        try x.projBatch(e, in, w, out, f32_out, .{});
    }

    /// A layer's dense linear `f` without inline LoRA (caller encodes split `lora.applyA` / `applyB` across wave barrier).
    pub fn linBase(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: Lin, out: Ref) !void {
        if (w.x3) |*m| {
            try x.x3Proj(e, exl3Of(m, f) orelse return error.MissingProjection, in, out, false);
        } else {
            try x.proj(e, in, fp8Of(w, f) orelse return error.MissingProjection, out, false);
        }
    }

    /// A layer's dense linear `f` of the launch's rows: its EXL3 group on an EXL3 pack, else its FP8 projection.
    pub fn lin(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: Lin, out: Ref) !void {
        try x.linBase(e, in, w, f, out);
        if (x.lora) |la| if (x.lora_mask != 0) la.apply(&x.p.lora, e, w.layer, lora_.Slot.fromLin(f), in, out, x.rows, false, x.lora_mask, true);
    }

    /// An EXL3 pack's linear `m` of the launch's rows: x [rows][k] bf16 to y [rows][n] (bf16 or fp32).
    pub fn x3Proj(x: *const Ctx, e: mtl.ComputeEncoder, m: weights.X3Matrix, in: Ref, out: Ref, f32_out: bool) !void {
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        try pipelines.exl3.proj(p, e, m, in, out, x.rows, f32_out, x.s.x3);
    }

    /// `x3Proj` inside a wave the caller closes with a barrier: EXL3 launches overlap, FP8 projections keep their path.
    pub fn x3ProjWave(x: *const Ctx, e: mtl.ComputeEncoder, m: weights.X3Matrix, in: Ref, out: Ref, f32_out: bool) !void {
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        try pipelines.exl3.projWave(p, e, m, in, out, x.rows, f32_out, x.s.x3);
    }

    /// `lin` for a wave the caller closes with a barrier.
    pub fn linWave(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: Lin, out: Ref) !void {
        if (w.x3) |*m| return x.x3ProjWave(e, exl3Of(m, f) orelse return error.MissingProjection, in, out, false);
        return x.proj(e, in, fp8Of(w, f) orelse return error.MissingProjection, out, false);
    }

    /// One projection of a wave the caller closes: its matrix, its input and the output it lands in.
    pub const Wave = pipelines.exl3.Wave;

    /// A wave of one to eight EXL3 projections: every sums launch back to back, one barrier, every rotate_out.
    pub fn x3ProjWaveBatch(x: *const Ctx, e: mtl.ComputeEncoder, items: []const Wave, trail_barrier: bool) !void {
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        try pipelines.exl3.projWaveBatch(p, e, items, x.rows, x.s.x3, trail_barrier);
    }

    /// `proj` over a batch of same-shape launches in one dispatch; the kernel by row count, a row's bits the same.
    pub fn projBatch(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, f32_out: bool, b: fp8.Batch) !void {
        // an EXL3 layer's FP8 fields are empty: a launch that reaches one is refused, never run on them
        if (w.n == 0 or w.k == 0) return error.UnwiredExl3Projection;
        const t = pipelines.fp8_tile;
        const tc_all: t.Call = .{ .k = w.k, .n = w.n, .rows = x.rows, .out = if (f32_out) .f32 else .bf16 };
        if (t.takesNax(&x.p.tile, tc_all)) {
            t.encodeNax(&x.p.tile, e, cv(t.Ref, in), cv(t.Ref, w.w), cv(t.Ref, w.s), cv(t.Ref, out), tc_all, .{ .n = b.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys });
            return;
        }
        if (x.rows > fp8.max_rows) {
            if (b.n == 1) {
                const m = pipelines.fp8_mma;
                return m.encode(&x.p.mma, e, cv(m.Ref, in), cv(m.Ref, w.w), cv(m.Ref, w.s), cv(m.Ref, out), .{ .k = w.k, .n = w.n, .rows = x.rows, .out = if (f32_out) .f32 else .bf16 });
            }
            const out_bytes: usize = if (f32_out) 4 else 2;
            var r0: u32 = 0;
            while (r0 < x.rows) : (r0 += fp8.max_rows) {
                const chunk: u32 = @min(fp8.max_rows, x.rows - r0);
                const ci = plus(in, @as(usize, r0) * w.k * 2);
                const co = plus(out, @as(usize, r0) * w.n * out_bytes);
                const tc: t.Call = .{ .k = w.k, .n = w.n, .rows = chunk, .out = if (f32_out) .f32 else .bf16 };
                if (t.takesOpt(tc, b.n, x.p.m3_opt) or (x.is_dspark and t.takesDspark(&x.p.tile, tc, b.n))) {
                    try t.encode(&x.p.tile, e, cv(t.Ref, ci), cv(t.Ref, w.w), cv(t.Ref, w.s), cv(t.Ref, co), tc, .{ .n = b.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys });
                } else {
                    const call: fp8.Call = .{ .k = w.k, .n = w.n, .rows = chunk, .split = fp8.splitOf(w.k), .out = if (f32_out) .f32 else .bf16 };
                    try fp8.encodeWhole(&x.p.fp8, e, cv(fp8.Ref, ci), cv(fp8.Ref, w.w), cv(fp8.Ref, w.s), cv(fp8.Ref, co), call, b);
                }
            }
            return;
        }
        if (t.takesOpt(tc_all, b.n, x.p.m3_opt) or (x.is_dspark and t.takesDspark(&x.p.tile, tc_all, b.n))) return t.encode(&x.p.tile, e, cv(t.Ref, in), cv(t.Ref, w.w), cv(t.Ref, w.s), cv(t.Ref, out), tc_all, .{ .n = b.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys });
        const call: fp8.Call = .{ .k = w.k, .n = w.n, .rows = x.rows, .split = fp8.splitOf(w.k), .out = if (f32_out) .f32 else .bf16 };
        try fp8.encodeWhole(&x.p.fp8, e, cv(fp8.Ref, in), cv(fp8.Ref, w.w), cv(fp8.Ref, w.s), cv(fp8.Ref, out), call, b);
    }

    /// The row records of a compress ratio (1 or 2) at Meta index `base`.
    pub fn byRatio(x: *const Ctx, base: usize, ratio: u32) Ref {
        return x.s.metaAt(base + (ratio - 1) * pipelines.max_rows + x.r0);
    }

    pub fn meta(x: *const Ctx, at: usize) Ref {
        return x.s.metaAt(at + x.r0);
    }

    pub fn table(x: *const Ctx, layer: u32) Ref {
        return .{ .buf = x.tables.of(if (x.c.compressRatio(layer) > 0) .compressed else .window) };
    }

    /// Keys the launch's last row reaches at a compress ratio.
    pub fn keys(x: *const Ctx, ratio: u32) u32 {
        return (x.p0 + x.rows) / ratio;
    }
};

/// The layer's dense linears `Ctx.lin` takes, by the forward's names.
pub const Lin = enum { wq_a, wkv, wq_b, wo_b, ix_wq_b };

pub fn fp8Of(w: *const weights.Layer, comptime f: Lin) ?weights.Fp8 {
    return @field(w, @tagName(f));
}

pub fn exl3Of(m: *const weights.X3, comptime f: Lin) ?weights.X3Matrix {
    return @field(m.m, @tagName(f));
}

/// A buffer place as another helper's Ref type.
pub fn cv(comptime T: type, r: Ref) T {
    return .{ .buf = r.buf, .off = r.off };
}

/// A buffer at an offset from a place.
pub fn plus(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

pub fn whole(b: mtl.Buffer) Ref {
    return .{ .buf = b };
}

test "a launch's keys follow its last row" {
    const c: Config = .{};
    var x: Ctx = undefined;
    x.c = &c;
    x.p0 = 9;
    x.rows = 4;
    try std.testing.expectEqual(@as(u32, 13), x.keys(1));
    try std.testing.expectEqual(@as(u32, 6), x.keys(2));
}

test "P10 metal KvGatherState reduces 38 compressed layers to 8 gathers and handles shrinking decoder cones" {
    const c: Config = .{};
    var kvg: KvGatherState = .{ .enabled = true };
    // Full 40-layer decode schedule: 38 compressed layers -> exactly 8 gathers + 30 reuses.
    for (0..c.layers) |i| {
        const l: u32 = @intCast(i);
        if (c.compressRatio(l) == 0) continue;
        const ix_id = c.indexSource(l).?;
        const kv_id = c.kvSource(l).?;
        if (kvg.matchesDecode(ix_id, kv_id, 4)) {
            kvg.reuses += 1;
        } else {
            kvg.setDecode(ix_id, kv_id, 4);
        }
    }
    try std.testing.expectEqual(@as(u32, 8), kvg.gathers);
    try std.testing.expectEqual(@as(u32, 30), kvg.reuses);

    // Shrinking decoder cone (e.g. L36..L39): L36 gathers [100..164), L37..L39 reuse at offsets (o - 100) * 512.
    kvg = .{ .enabled = true };
    const cone_starts = [_]u32{ 100, 116, 132, 148 };
    for (36..40, cone_starts) |l_usize, o| {
        const l: u32 = @intCast(l_usize);
        const ix_id = c.indexSource(l).?;
        const kv_id = c.kvSource(l).?;
        if (kvg.matchesPrefill(ix_id, kv_id, o, 164)) {
            kvg.reuses += 1;
            try std.testing.expectEqual(o - 100, o - kvg.o_base);
        } else {
            kvg.setPrefill(ix_id, kv_id, o, 164);
        }
    }
    try std.testing.expectEqual(@as(u32, 1), kvg.gathers);
    try std.testing.expectEqual(@as(u32, 3), kvg.reuses);
}
