//! Rows through every layer in one command buffer: row kernels to 16 rows, tensor-unit matmuls for prompt chunks.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("engine_config.zig");
const st = @import("state.zig");
const wts = @import("weights.zig");
const rows = @import("../../core/row_projection.zig");
const route = @import("../../core/moe_route.zig");
const mm_groups = @import("../glm/mm_groups.zig");
const affine_mm = @import("../../core/affine_mm.zig");
const Model = @import("model.zig").Model;
const Glue = @import("model.zig").Glue;
const Own = @import("model.zig").Own;

/// step5's glue kernels' constants (step5/glue.metal's s5_args).
const Args = extern struct { rows: u32 = 0, width: u32 = 0, heads: u32 = 0, dim: u32 = 0, span: u32 = 0, pos: u32 = 0, stride: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 = 0, theta: f32 = 0, limit: f32 = 0, ring: u32 = 0 };
/// This family's kernels' constants (glm_ax.metal's gx_args).
pub const GArgs = extern struct { rows: u32 = 0, heads: u32 = 0, width: u32 = 0, stride: u32 = 0, score_stride: u32 = 0, in_stride: u32 = 0, pad0: u32 = 0, pad1: u32 = 0, eps: f32 = 0, scale: f32 = 0, key_scale: f32 = 0, head_scale: f32 = 0 };

/// SwiGLU has no clamp in GLM-5.3: the shared kernel's limit past every bf16 value.
const no_limit: f32 = 3.0e38;
/// A row's norm kernels run 1024 threads: a row is 6144 wide and one threadgroup takes it (a 256-thread group was
/// latency-bound on the MoE sum, 9 loads an element).
const norm_threads = 1024;
/// glm_ax_sparse.metal's gx_score_args.
/// glm_ax_moe.metal's gx_moe_set_args.
const SlotArgs = extern struct { rows: u32, topk: u32, slots: u32, pad0: u32 = 0 };
const SetArgs = extern struct { rows: u32, topk: u32, cap: u32, pad0: u32 = 0 };
const ScoreArgs = extern struct { p0: u32, q_stride: u32, w_stride: u32, s_stride: u32, rows: u32, wscale: f32, pad0: u32 = 0, pad1: u32 = 0 };
/// The MLA and indexer norms' epsilon (the layer norms take the config's).
const mla_eps: f32 = 1e-6;

pub fn partialPromptRows(s: *const st.Scratch, n: usize) bool {
    return (s.rows == 4096 or s.rows == 8192) and n > st.window_rows and n != 4094 and n < s.rows and
        std.c.getenv("GLM_AX_PROMPT_PARTIAL_ROWS") != null;
}

fn packedPromptRows(s: *const st.Scratch, n: usize) bool {
    return n == 4094 or ((n == 4096 or n == 8192) and std.c.getenv("GLM_AX_PROMPT_FULL_ROWS") != null) or partialPromptRows(s, n);
}

// Word offsets into dead attention scratch. Retry scores reuse the regular
// score allocation after sampled cutoffs have been consumed.
const FilterPlan = extern struct {
    p0: u32,
    rows: u32,
    pitch: u32,
    sample_pitch: u32,
    cut: u32,
    count: u32,
    retry: u32,
    pairs: u32,
    slow_rows: u32,
    fast_ids: u32,
    audit: u32,

    fn init(first: usize, n: usize, full_pitch: usize, available: usize, audit: bool) ?FilterPlan {
        if (n == 0 or n > 2048 or full_pitch > 1052672 or first + n > full_pitch) return null;
        const flags = 2 * n;
        const pairs = std.mem.alignForward(usize, flags + (n + 63) / 64, 4);
        const shadow = pairs + n * 4096 * 2;
        const fast = shadow + n * 4;
        if (fast + n * 2048 > available / 4) return null;
        return .{ .p0 = @intCast(first), .rows = @intCast(n), .pitch = @intCast(full_pitch), .sample_pitch = @intCast((full_pitch + 15) / 16), .cut = 0, .count = @intCast(n), .retry = @intCast(flags), .pairs = @intCast(pairs), .slow_rows = @intCast(shadow), .fast_ids = @intCast(fast), .audit = @intFromBool(audit) };
    }
};

test "index filter workspace respects both capacities and aligned shadow rows" {
    const p = FilterPlan.init(62000, 1024, 65536, 64 * 1024 * 1024, true).?;
    try std.testing.expect(p.pairs % 4 == 0 and p.slow_rows % 4 == 0 and p.audit == 1);
    try std.testing.expect(FilterPlan.init(62000, 1024, 65536, 1024, false) == null);
    try std.testing.expect(FilterPlan.init(65536, 1, 65536, 128 * 1024, false) == null);
    try std.testing.expect(FilterPlan.init(1052672, 1, 1052672 + 64, 128 * 1024 * 1024, false) == null);
}

pub const B = struct { buf: mtl.Buffer = undefined, off: usize = 0, args: bool = false };
fn b(buf: mtl.Buffer) B {
    return .{ .buf = buf };
}
fn bo(buf: mtl.Buffer, off: usize) B {
    return .{ .buf = buf, .off = off };
}
fn t(x: wts.Tensor) B {
    return .{ .buf = x.buffer, .off = x.offset };
}
const A = B{ .args = true };

/// A matrix as affine_mm takes it.
fn mat(w: wts.Linear) struct { w: B, s: B, b: B, n: u32, k: u32 } {
    return .{ .w = bo(w.w, w.w_off), .s = bo(w.scales, w.s_off), .b = bo(w.biases, w.b_off), .n = @intCast(w.n), .k = @intCast(w.k) };
}

/// Stage timing: with a profile, each stage runs in its own command buffer and its GPU time is added to its slot.
pub const Stage = enum { embed, norm, proj_x, prep, proj_q, index, absorb, attend, unembed, o_proj, route, experts, shared, dense, moe_add, head };
pub const Profile = struct {
    gpu: [@typeInfo(Stage).@"enum".field_names.len]f64 = @splat(0),
    wall: f64 = 0,
    runs: usize = 0,
    // decode rows: distinct routed experts summed over MoE layers, and the layers counted (read once a stage's
    // command buffer has finished, so profile runs only)
    distinct: usize = 0,
    moe_layers: usize = 0,
};

/// Sample the stages in one layer of an otherwise ordinary single-command-buffer pass.
pub const LayerTiming = struct {
    layer: usize,
    samples: mtl.counters.SampleBuffer,
    pass: mtl.counters.ComputePass,
    stages: [32]Stage = undefined,
    work: [32]usize = undefined,
    count: usize = 0,
    active: bool = false,
    initial_dispatches: usize = 0,

    fn begin(v: *LayerTiming, cb: mtl.CommandBuffer, stage: Stage, dispatched: usize) !mtl.ComputeEncoder {
        if (v.count == v.stages.len) return error.TooManySampledStages;
        const i = v.count;
        v.stages[i] = stage;
        v.count += 1;
        v.active = true;
        v.initial_dispatches = dispatched;
        return v.pass.compute(cb, v.samples, 2 * i, 2 * i + 1);
    }
};

pub const PromptTiming = struct {
    pub const capacity: usize = 384;
    samples: mtl.counters.SampleBuffer,
    pass: mtl.counters.ComputePass,
    names: [capacity][]const u8 = undefined,
    layers: [capacity]usize = undefined,
    initial: [capacity]usize = undefined,
    final_dispatches: usize = 0,
    count: usize = 0,

    fn begin(timer: *PromptTiming, x: *Enc, name: []const u8) !void {
        if (timer.count >= capacity) return error.TooManyPromptStages;
        x.e.end();
        const sample = timer.count * 2;
        x.e = try timer.pass.compute(x.cb, timer.samples, sample, sample + 1);
        timer.names[timer.count] = name;
        timer.layers[timer.count] = x.layer_index;
        timer.initial[timer.count] = x.dispatches.*;
        timer.count += 1;
    }

    pub fn report(timer: *PromptTiming, scale_ms: f64) !void {
        // Keep count machine-width through multiplication, also for a completely full buffer.
        const sample_count: usize = try std.math.mul(usize, timer.count, 2);
        const resolved = try timer.samples.resolveCompleted(sample_count);
        defer resolved.deinit();
        const ticks = resolved.values();
        for (timer.names[0..timer.count], 0..) |name, i| {
            const end_count = if (i + 1 < timer.count) timer.initial[i + 1] else timer.final_dispatches;
            if (end_count == timer.initial[i]) continue;
            const lo = ticks[2 * i].timestamp;
            const hi = ticks[2 * i + 1].timestamp;
            if (hi < lo or lo == mtl.counters.error_value or hi == mtl.counters.error_value)
                return error.InvalidPromptTimestamp;
            std.log.info("prompt_stage name={s} layer={d} begin={d} end={d} gpu_ms={d:.6}", .{
                name, timer.layers[i], lo, hi, @as(f64, @floatFromInt(hi - lo)) * scale_ms,
            });
        }
    }
};

const Enc = struct {
    e: mtl.ComputeEncoder,
    cb: mtl.CommandBuffer,
    m: *const Model,
    s: *st.Scratch,
    prof: ?*Profile = null,
    prompt_experts: PromptExperts = .control,
    expert_mode: ExpertMode = .stock,
    /// The stage the next dispatches belong to; with `only`, the others are not encoded (the kernel bench).
    cur: Stage = .embed,
    layer_index: usize = std.math.maxInt(usize),
    only: ?Stage = null,
    diagnostic_ids: ?mtl.Buffer = null,
    layer_timing: ?*LayerTiming = null,
    prompt_timing: ?*PromptTiming = null,

    dispatches: *usize,
    /// The encoder is concurrent: a dispatch waits for every earlier one (a barrier) unless `join` is set, which
    /// lets the next dispatch run beside the last (it reads and writes nothing the last writes).
    join: *bool,
    barrier_mode: usize = 0,
    mtp_last_only: bool = false,
    x_rot_ready: bool = false,

    fn on(x: *const Enc) bool {
        if (x.only) |o| if (o != x.cur) return false;
        x.dispatches.* += 1;
        if (x.join.*) x.join.* = false else if (x.barrier_mode != 2 and x.barrier_mode != 4) x.e.barrier();
        return true;
    }

    // Publish only the buffers produced by the preceding independent MoE work.
    // The following dispatch consumes this barrier through the ordinary join flag.
    fn depend(x: *const Enc, buffers: []const mtl.Buffer) void {
        if (x.barrier_mode == 5) {
            x.e.barrierBuffers(buffers);
            x.join.* = true;
        }
    }

    /// The next dispatch may run beside the last one.
    fn beside(x: *const Enc) void {
        if (x.only == null and x.expert_mode != .tensor_units and x.expert_mode != .dense_tensor) x.join.* = true;
    }

    /// The dispatches from here on are stage `next`'s; with a profile, the stage before ends its own command buffer.
    fn mark(x: *Enc, next: Stage) !void {
        defer x.cur = next;
        if (x.layer_timing) |timing| {
            const sampled = timing.layer == x.layer_index;
            if (sampled or timing.active) {
                x.e.end();
                if (timing.active) timing.work[timing.count - 1] = x.dispatches.* - timing.initial_dispatches;
                timing.active = false;
                x.e = if (sampled) try timing.begin(x.cb, next, x.dispatches.*) else x.cb.compute(.concurrent);
            }
        }
        const p = x.prof orelse return;
        x.e.end();
        x.cb.commit();
        x.cb.wait();
        if (x.cb.failure()) |msg| {
            std.log.err("glm_ax forward ({s}): {s}", .{ @tagName(x.cur), msg });
            return error.GpuFailed;
        }
        p.gpu[@backingInt(x.cur)] += x.cb.gpuSeconds();
        x.cb = x.m.queue.commandBuffer();
        x.e = x.cb.compute(.concurrent);
    }

    fn bindAll(x: Enc, args: anytype, bufs: []const B) void {
        var slot: usize = 0;
        for (bufs) |r| {
            if (r.args) x.e.setValue(args, slot) else x.e.setBuffer(r.buf, r.off, slot);
            slot += 1;
        }
    }

    fn filterDispatch(x: Enc, pipe: mtl.Pipeline, plan: FilterPlan, bufs: []const B, groups: usize, threads: usize) void {
        if (!x.on()) return;
        x.e.setPipeline(pipe);
        x.bindAll(plan, bufs);
        x.e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(threads, 1, 1));
    }

    fn filterScores(x: Enc, pipe: mtl.Pipeline, inputs: [3]B, scores: mtl.Buffer, orig: ScoreArgs, p: FilterPlan, sample: bool, ref: bool) void {
        if (!x.on()) return;
        x.e.setPipeline(pipe);
        for (inputs, 0..) |buf, slot| x.e.setBuffer(buf.buf, buf.off, slot);
        x.e.setBuffer(scores, 0, 3);
        var args = orig;
        if (sample) args.s_stride = p.sample_pitch;
        x.e.setValue(args, 4);
        if (!ref) {
            x.e.setBuffer(x.s.partial, 0, 5);
            x.e.setValue(p, 6);
        }
        const step: usize = if (sample) 1024 else 64;
        x.e.dispatchGroups(mtl.Size.of((@as(usize, p.p0) + p.rows + step - 1) / step, (p.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
    }

    fn filterPanel(x: *Enc, q: [3]B, scores: mtl.Buffer, table: B, score: ScoreArgs, args: GArgs, p: FilterPlan) void {
        const m = x.m;
        const s = x.s;
        const work = b(s.partial);
        const stats = b(s.filter_stats);
        x.filterScores(m.filter[0].?, q, scores, score, p, true, false);
        x.filterDispatch(m.filter[1].?, p, &.{ b(scores), work, A }, p.rows, 256);
        x.filterScores(m.filter[2].?, q, scores, score, p, false, false);
        x.filterDispatch(m.filter[3].?, p, &.{ work, table, stats, A }, p.rows, 1024);
        x.filterDispatch(m.filter[4].?, p, &.{ work, A }, (p.rows + 63) / 64, 32);
        x.filterScores(m.filter[5].?, q, scores, score, p, false, false);
        const shadow = bo(s.partial, @as(usize, p.slow_rows) * 4);
        x.own(.index_both_scans, args, &.{ b(scores), shadow, A, b(s.keys) }, .{ p.rows, 1, 1 }, .{ 1024, 1, 1 }, true);
        const publish: []const B = &.{ work, table, b(s.keys), stats, A };
        x.filterDispatch(m.filter[6].?, p, publish, p.rows, 256);
        if (p.audit != 0) {
            x.filterScores(m.index_nax, q, scores, score, p, false, true);
            x.own(.index_both_scans, args, &.{ b(scores), table, A, b(s.keys) }, .{ p.rows, 1, 1 }, .{ 1024, 1, 1 }, true);
            x.filterDispatch(m.filter[7].?, p, publish, p.rows, 256);
        }
    }

    fn decodeFilterScores(x: Enc, pipe: mtl.Pipeline, inputs: [3]B, scores: mtl.Buffer, orig: ScoreArgs, p: FilterPlan, sample: bool) void {
        if (!x.on()) return;
        x.e.setPipeline(pipe);
        for (inputs, 0..) |buf, slot| x.e.setBuffer(buf.buf, buf.off, slot);
        x.e.setBuffer(scores, 0, 3);
        var args = orig;
        if (sample) args.s_stride = p.sample_pitch;
        x.e.setValue(args, 4);
        x.e.setBuffer(x.s.partial, 0, 5);
        x.e.setValue(p, 6);
        const step: usize = if (sample) 1024 else 64;
        x.e.dispatchGroups(mtl.Size.of((@as(usize, p.p0) + p.rows + step - 1) / step, 1, 1), mtl.Size.of(64, 1, 1));
    }

    fn decodeFilterPanel(x: *Enc, q: [3]B, scores: mtl.Buffer, table: B, score: ScoreArgs, args: GArgs, p: FilterPlan, absorb_overlap: bool, embed_q: wts.Linear, nh: usize, qk: usize, qw: usize) void {
        const m = x.m;
        const s = x.s;
        const work = b(s.partial);
        const stats = b(s.filter_stats);
        x.decodeFilterScores(m.decode_filter[1].?, q, scores, score, p, true);
        if (absorb_overlap) {
            x.beside();
            emitAbsorb(x, embed_q, p.rows, nh, qk, qw);
        }
        x.filterDispatch(m.filter[1].?, p, &.{ b(scores), work, A }, p.rows, 256);
        x.decodeFilterScores(m.decode_filter[2].?, q, scores, score, p, false);
        x.filterDispatch(m.filter[3].?, p, &.{ work, table, stats, A }, p.rows, 1024);
        x.filterDispatch(m.filter[4].?, p, &.{ work, A }, 1, 32);
        x.decodeFilterScores(m.decode_filter[3].?, q, scores, score, p, false);
        const shadow = bo(s.partial, @as(usize, p.slow_rows) * 4);
        x.own(.index_both_scans, args, &.{ b(scores), shadow, A, b(s.keys) }, .{ p.rows, 1, 1 }, .{ 1024, 1, 1 }, true);
        const publish: []const B = &.{ work, table, b(s.keys), stats, A };
        x.filterDispatch(m.filter[6].?, p, publish, p.rows, 256);
    }

    fn glue(x: Enc, g: Glue, args: Args, bufs: []const B, grid: [3]usize, group: [3]usize, groups: bool) void {
        if (!x.on()) return;
        x.e.setPipeline(x.m.pipe(g));
        x.bindAll(args, bufs);
        const g3 = mtl.Size.of(grid[0], grid[1], grid[2]);
        const t3 = mtl.Size.of(group[0], group[1], group[2]);
        if (groups) x.e.dispatchGroups(g3, t3) else x.e.dispatchThreads(g3, t3);
    }

    fn own(x: Enc, g: Own, args: GArgs, bufs: []const B, grid: [3]usize, group: [3]usize, groups: bool) void {
        if (!x.on()) return;
        x.e.setPipeline(x.m.kernel(g));
        x.bindAll(args, bufs);
        const g3 = mtl.Size.of(grid[0], grid[1], grid[2]);
        const t3 = mtl.Size.of(group[0], group[1], group[2]);
        if (groups) x.e.dispatchGroups(g3, t3) else x.e.dispatchThreads(g3, t3);
    }

    fn bindRows(x: Enc, pipeline: mtl.Pipeline, w: wts.Linear, input: mtl.Buffer, input_off: usize, out: mtl.Buffer, out_off: usize, n: usize) void {
        x.e.setPipeline(pipeline);
        x.e.setBuffer(input, input_off, 0);
        x.e.setBuffer(w.w, w.w_off, 1);
        x.e.setBuffer(w.scales, w.s_off, 2);
        x.e.setBuffer(w.biases, w.b_off, 3);
        x.e.setBuffer(out, out_off, 4);
        x.e.setValue([2]u32{ @intCast(n), @intCast(w.n) }, 5);
    }

    fn windowRows(x: Enc, w: wts.Linear, input: mtl.Buffer, input_off: usize, out: mtl.Buffer, out_off: usize, n: usize) void {
        const id = x.m.window_plan - 1;
        const k_index: usize = switch (w.k) {
            2048 => 0,
            6144 => 1,
            16384 => 2,
            else => unreachable,
        };
        const cols = @as(usize, 1) << @intCast(id % 3);
        const tile: usize = if (id < 3) 8 else 16;
        x.bindRows(x.m.window_kernels[k_index * 3 + id % 3].?, w, input, input_off, out, out_off, n);
        x.e.dispatchGroups(mtl.Size.of(w.n / tile, 1, 1), mtl.Size.of(tile / cols * 32, 1, 1));
    }

    fn verifyRows(x: Enc, pipe: mtl.Pipeline, w: wts.Linear, input: mtl.Buffer, input_off: usize, out: mtl.Buffer, out_off: usize, n: usize) void {
        x.bindRows(pipe, w, input, input_off, out, out_off, n);
        x.e.dispatchGroups(mtl.Size.of(w.n / 8, 1, 1), mtl.Size.of(128, 1, 1));
    }

    fn verifyFragments(x: Enc, w: wts.Linear, tiles: mtl.Buffer, in: B, out: B, n: usize, ready_sums: ?mtl.Buffer) !void {
        const parts = x.m.verify_frag_parts;
        const elements = n * w.n;
        if (parts * elements * @sizeOf(f32) > x.s.po.length()) return error.VerifyFragScratchTooSmall;
        // q_b and the indexer may otherwise dispatch concurrently and reuse the same partial scratch.
        x.e.barrier();
        if (ready_sums == null) affine_mm.rowSums(x.e, x.m.mm, 64, in, b(x.s.sums), @intCast(n), @intCast(w.k));
        x.e.barrier();
        x.e.setPipeline(x.m.verify_frag[0].?);
        x.e.setBuffer(in.buf, in.off, 0);
        x.e.setBuffer(tiles, 0, 1);
        x.e.setBuffer(ready_sums orelse x.s.sums, 0, 4);
        x.e.setValue(affine_mm.Args{ .rows = @intCast(n), .n = @intCast(w.n), .k = @intCast(w.k), .experts = @intCast(parts) }, 5);
        x.e.setBuffer(x.s.po, 0, 6);
        x.e.dispatchGroups(mtl.Size.of(w.n / 64, parts, 1), mtl.Size.of(64, 1, 1));
        x.e.barrier();
        x.e.setPipeline(x.m.verify_frag[1].?);
        x.e.setBuffer(x.s.po, 0, 0);
        x.e.setBuffer(out.buf, out.off, 1);
        x.e.setValue([2]u32{ @intCast(elements), @intCast(parts) }, 2);
        x.e.dispatchThreads(mtl.Size.of(elements, 1, 1), mtl.Size.of(256, 1, 1));
        x.e.barrier();
    }

    fn plannedRows(x: Enc, pipeline: mtl.Pipeline, plan: usize, w: wts.Linear, input: mtl.Buffer, input_off: usize, out: mtl.Buffer, out_off: usize, n: usize) void {
        const id = plan - 1;
        const block: usize = if (id < 3) 1 else 2;
        const blocks = (n + block - 1) / block;
        const cols = @as(usize, 1) << @intCast(id % 3);
        const same_group = id >= 6;
        var selected = pipeline;
        if (x.m.unpack_mask & 4 != 0 and n >= 2 and n <= 4 and (x.m.unpack_rows == 0 or x.m.unpack_rows == n)) {
            const index: ?usize = switch (w.k) {
                2048 => if (plan == 5 or plan == 8) 1 + @as(usize, @intFromBool(plan == 8)) else null,
                6144 => if (plan == 5 or plan == 8) 3 + @as(usize, @intFromBool(plan == 8)) else null,
                16384 => if (plan == 5 or plan == 9) 5 + @as(usize, @intFromBool(plan == 9)) else null,
                else => null,
            };
            if (index) |i| selected = x.m.unpack_kernels[i].?;
        }
        x.bindRows(selected, w, input, input_off, out, out_off, n);
        x.e.dispatchGroups(mtl.Size.of(w.n / 8 * (if (same_group) @as(usize, 1) else blocks), 1, 1), mtl.Size.of(256 / cols * (if (same_group) blocks else @as(usize, 1)), 1, 1));
    }

    fn project(x: Enc, w: wts.Linear, in: mtl.Buffer, in_off: usize, out: mtl.Buffer, out_off: usize, n_rows: usize) !void {
        if (!x.on()) return;
        if (x.m.sioq) |*sq| {
            sq.project(x.e, w, in, in_off, out, out_off, n_rows);
            return;
        }
        if (n_rows > st.window_rows or x.expert_mode == .tensor_units or (x.expert_mode == .dense_tensor and w.n % 64 == 0)) {
            // a prompt chunk: each group's row sums, then the tensor-unit product (each weight read once a chunk)
            affine_mm.rowSums(x.e, x.m.mm, @intCast(w.group), bo(in, in_off), b(x.s.sums), @intCast(n_rows), @intCast(w.k));
            if (x.m.prompt_linear_pack) |pack| {
                // The grouped expert path never gathers input rows into xs.
                // This is one stream's scratch and is separate from its two-row tail.
                const bytes = w.n * w.k / 4096 * 640 * 4;
                if (x.prompt_experts != .control and packedPromptRows(x.s, n_rows) and w.bits == 4 and w.group == 64 and
                    w.k % 64 == 0 and w.n % 64 == 0 and w.n <= 32768 and w.k <= 16384 and bytes <= x.s.xs.length())
                {
                    if (x.layer_index == 0 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
                        std.log.info("prompt_stream_fragments rows={d} k={d} n={d}", .{ n_rows, w.k, w.n });
                    const cached = x.m.cachedLinear(w);
                    if (cached == null) {
                        x.e.barrierBuffers(&.{x.s.xs});
                        x.e.setPipeline(pack);
                        x.e.setBuffer(w.w, w.w_off, 0);
                        x.e.setBuffer(w.scales, w.s_off, 1);
                        x.e.setBuffer(w.biases, w.b_off, 2);
                        x.e.setBuffer(x.s.xs, 0, 3);
                        x.e.setValue(@as(u32, @intCast(w.k)), 4);
                        x.e.dispatchThreads(mtl.Size.of(w.k * w.n / 8, 1, 1), mtl.Size.of(256, 1, 1));
                    }
                    x.e.barrier();
                    x.e.setPipeline(x.m.prompt_output_pipe.?);
                    x.e.setBuffer(in, in_off, 0);
                    x.e.setBuffer(cached orelse x.s.xs, 0, 1);
                    x.e.setBuffer(x.s.sums, 0, 4);
                    x.e.setValue(affine_mm.Args{ .rows = @intCast(n_rows), .n = @intCast(w.n), .k = @intCast(w.k), .experts = 0 }, 5);
                    x.e.setBuffer(out, out_off, 6);
                    x.e.dispatchGroups(mtl.Size.of(((n_rows + 31) / 32) * (w.n / 64), 1, 1), mtl.Size.of(128, 1, 1));
                    return;
                }
            }
            x.e.barrier();
            if (x.prompt_experts != .control and w.k >= mm_groups.dense_from) if (x.m.prompt_groups) |pipes| {
                mm_groups.dense(x.e, pipes, bo(in, in_off), b(x.s.sums), mat(w), bo(out, out_off), @intCast(n_rows), .{ .x_row = @intCast(w.k), .y_row = @intCast(std.mem.alignForward(usize, w.n, 64)) });
                return;
            };
            affine_mm.dense(x.e, x.m.mm, bo(in, in_off), b(x.s.sums), mat(w), bo(out, out_off), @intCast(n_rows));
            return;
        }
        if (n_rows >= 4 and n_rows <= 8 and w.bits == 4 and w.group == 64 and denseFamily(w) != null) {
            if (x.m.verify_wide[@intFromBool(w.k == 6144)]) |pipe| {
                x.verifyRows(pipe, w, in, in_off, out, out_off, n_rows);
                return;
            }
        }
        if (x.m.static_verify and n_rows >= 4 and n_rows <= 8) {
            if (x.m.cachedLinear(w)) |tiles| {
                try x.verifyFragments(w, tiles, bo(in, in_off), bo(out, out_off), n_rows, null);
                return;
            }
        }
        if (x.m.window_plan != 0 and n_rows >= 2 and n_rows <= 4 and w.bits == 4 and w.group == 64 and denseFamily(w) != null) {
            x.windowRows(w, in, in_off, out, out_off, n_rows);
            return;
        }
        const wide_dense = x.m.wide_stages & 1 != 0 and n_rows >= 5 and n_rows <= 8 and x.m.dense_by_shape and denseFamily(w) != null;
        const plan: usize = if (wide_dense) x.m.wide_plans[n_rows - 5] else if (x.m.dense_by_shape and n_rows <= 4) blk: {
            const family = denseFamily(w) orelse break :blk 0;
            break :blk x.m.dense_table[family][n_rows - 1];
        } else x.m.dense_plan;
        if (plan != 0 and (n_rows <= 4 or wide_dense) and w.bits == 4 and w.group == 64 and w.n % 8 == 0 and w.n < x.m.config.vocab and (w.k == 2048 or w.k == 6144)) {
            const base: usize = if (w.k == 6144) 9 else 0;
            x.plannedRows(x.m.dense_plans[base + plan - 1].?, plan, w, in, in_off, out, out_off, n_rows);
            return;
        }
        if (x.m.split_k[0] != null and n_rows >= 2 and n_rows <= 4 and w.bits == 4 and w.group == 64) {
            const query = w.k == 2048 and w.n == 16384;
            const output = w.k == 16384 and w.n == 6144 and n_rows == 3;
            if (query or output) {
                const pair = query and n_rows == 2;
                const id: usize = if (output) 2 else if (pair) 0 else 1;
                x.e.setPipeline(x.m.split_k[id].?);
                x.e.setBuffer(in, in_off, 0);
                x.e.setBuffer(w.w, w.w_off, 1);
                x.e.setBuffer(w.scales, w.s_off, 2);
                x.e.setBuffer(w.biases, w.b_off, 3);
                x.e.setBuffer(out, out_off, 4);
                x.e.dispatchGroups(mtl.Size.of(w.n / 4, if (pair) 1 else n_rows, 1), mtl.Size.of(if (output) 64 else 128, 1, 1));
                return;
            }
        }
        var call = try rows.call(&x.m.rows, w, n_rows, false);
        if (x.expert_mode == .dense_narrow or (x.m.narrow_decode and n_rows >= 8)) call.pipeline = (try rows.call(&x.m.rows, w, 1, false)).pipeline;
        if (x.m.dense_tile) |pipeline| {
            if (n_rows >= 2 and n_rows <= 4 and w.n < x.m.config.vocab) {
                call.pipeline = if (n_rows == 3) x.m.three_row_tile orelse pipeline else pipeline;
                call.threads = 128;
            }
        }
        x.e.setPipeline(call.pipeline);
        x.e.setBuffer(in, in_off, 0);
        x.e.setBuffer(w.w, w.w_off, 1);
        x.e.setBuffer(w.scales, w.s_off, 2);
        x.e.setBuffer(w.biases, w.b_off, 3);
        x.e.setValue(call.dims, 4);
        x.e.setBuffer(out, out_off, 5);
        x.e.dispatchGroups(mtl.Size.of(call.groups, 1, 1), mtl.Size.of(call.threads, 1, 1));
    }

    fn bulkProjection(x: Enc, w: wts.Linear, input: B, sums: B, out: B, rows_count: usize) void {
        if (x.prompt_experts != .control and w.k >= mm_groups.dense_from) if (x.m.prompt_groups) |pipes| {
            mm_groups.dense(x.e, pipes, input, sums, mat(w), out, @intCast(rows_count), .{ .x_row = @intCast(w.k), .y_row = @intCast(std.mem.alignForward(usize, w.n, 64)) });
            return;
        };
        affine_mm.dense(x.e, x.m.mm, input, sums, mat(w), out, @intCast(rows_count));
    }

    fn prepareExpertInput(x: Enc, input: mtl.Buffer, elements: usize) void {
        if (!x.on()) return;
        // The attention partials buffer is dead throughout the feed-forward block.
        const blocks = elements / 16;
        std.debug.assert(blocks * 20 * 4 <= x.s.partial.length());
        x.e.setPipeline(x.m.prepared_kernels[0].?);
        x.e.setBuffer(input, 0, 0);
        x.e.setBuffer(x.s.partial, 0, 1);
        x.e.dispatchThreads(mtl.Size.of(blocks, 1, 1), mtl.Size.of(128, 1, 1));
    }

    fn pairedExperts(x: Enc, e: wts.Moe, ids: mtl.Buffer, slots: usize) void {
        if (!x.on()) return;
        const cols = x.m.pair_columns;
        x.e.setPipeline(x.m.pair_kernels[std.math.log2_int(usize, cols)].?);
        x.e.setBuffer(x.s.x, 0, 0);
        inline for (.{ e.gate.one, e.up.one }, 0..) |w, i| {
            x.e.setBuffer(w.w, w.w_off, 1 + 3 * i);
            x.e.setBuffer(w.scales, w.s_off, 2 + 3 * i);
            x.e.setBuffer(w.biases, w.b_off, 3 + 3 * i);
        }
        x.e.setBuffer(ids, 0, 7);
        x.e.setBuffer(x.s.ea, 0, 8);
        x.e.setValue(@as(u32, @intCast(slots)), 9);
        x.e.dispatchGroups(mtl.Size.of(2048 / 8, slots, 1), mtl.Size.of(256 / cols, 1, 1));
    }

    fn pairedDictExperts(x: Enc, e: wts.Moe, ids: mtl.Buffer, slots: usize) void {
        if (!x.on()) return;
        const pipe = if (slots > 32) x.m.pair_dict[1].? else x.m.pair_dict[0].?;
        const gp = e.pairs[0].?;
        const up = e.pairs[1].?;
        x.e.setPipeline(pipe);
        x.e.setBuffer(x.s.x, 0, 0);
        x.e.setBuffer(e.gate.one.w, e.gate.one.w_off, 1);
        x.e.setBuffer(gp.buffer, 0, 2);
        x.e.setBuffer(gp.buffer, gp.table_offset, 3);
        x.e.setBuffer(e.up.one.w, e.up.one.w_off, 4);
        x.e.setBuffer(up.buffer, 0, 5);
        x.e.setBuffer(up.buffer, up.table_offset, 6);
        x.e.setBuffer(ids, 0, 7);
        x.e.setBuffer(x.s.ea, 0, 8);
        x.e.setValue(@as(u32, @intCast(slots)), 9);
        x.e.dispatchGroups(mtl.Size.of(2048 / 8, slots, 1), mtl.Size.of(128, 1, 1));
    }

    fn recordOwners(x: Enc, n: usize) bool {
        return x.m.owner_layout != 0 and n >= 2 and n <= 4 and x.m.config.topk == 8 and
            x.m.config.experts == 256 and x.m.config.hidden == 6144 and x.m.config.moe_inter == 2048 and
            x.m.short_router & 2 != 0 and x.m.compact_geometry == 0 and !x.m.pair_four and
            x.diagnostic_ids == null and x.only == null and x.expert_mode == .stock;
    }

    fn experts(x: Enc, w: rows.Experts, pairs: ?wts.AffinePairs, in: mtl.Buffer, out: mtl.Buffer, ids: mtl.Buffer, slots: usize) !void {
        if (!x.on()) return;
        var call = try rows.callIndexed(&x.m.rows, w, slots, false);
        if (x.m.expert_tile) |pipeline| {
            if (slots >= 2 * x.m.config.topk and slots <= 4 * x.m.config.topk) {
                const groups: usize = if (x.m.expert_columns == 2) 4 else 2;
                call.pipeline = pipeline;
                call.groups = w.one.n / (x.m.expert_columns * groups);
                call.threads = 32 * groups;
            }
        }
        if (x.m.wide_members != 0 and slots >= 40 and slots <= 64 and x.m.config.topk == 8 and
            w.one.bits == 4 and w.one.group == 64 and (w.repeat == 1 or w.repeat == 8))
        {
            call.pipeline = x.m.wide_kernels[x.m.wide_members - 1].?;
            call.threads = 128;
            call.groups = w.one.n / 8;
        }
        const projection_mask: usize = if (w.repeat == 1) 2 else 1;
        const single_dict = slots == 8 and x.m.pair_dict[0] != null and pairs != null;
        if (x.m.member_mode & projection_mask != 0 and ((slots >= 16 and slots <= 32) or single_dict)) {
            call.pipeline = if (x.m.owner_cap == 0) x.m.member_pipeline.? else x.m.capped_members[x.m.owner_cap - 2].?;
            if (x.m.owner_cap == 0 and x.m.unpack_mask & projection_mask != 0 and (x.m.unpack_rows == 0 or slots == x.m.unpack_rows * x.m.config.topk)) call.pipeline = x.m.unpack_kernels[0].?;
            if (x.m.pair_four) call.dims[4] = -call.dims[4];
            call.threads = 128;
            call.groups = w.one.n / 8;
        }
        if (x.m.fixed_geometry != 0 and slots <= 32 and w.one.bits == 4 and w.one.group == 64) {
            const down = w.one.k == 2048 and w.one.n == 6144 and w.repeat == 1;
            const gate = w.one.k == 6144 and w.one.n == 2048 and w.repeat == 8;
            if (gate or down) {
                const geom = x.m.fixed_geometry;
                const index: usize = switch (geom) {
                    1 => 0,
                    2 => 2,
                    4 => 4,
                    else => unreachable,
                };
                call.pipeline = x.m.fixed_pipelines[index + @intFromBool(down)].?;
                call.groups = w.one.n / 8;
                call.threads = 256 / geom;
            }
        }
        const compact = x.m.compact_geometry != 0 and slots >= 16 and slots <= 32 and
            x.diagnostic_ids == null and std.c.getenv("GLM_AX_PICKS_ONLY") == null;
        if (compact) {
            const geom = x.m.compact_geometry;
            const index: usize = switch (geom) {
                1 => 0,
                2 => 2,
                4 => 4,
                else => unreachable,
            };
            call.pipeline = x.m.compact_pipelines[index + @intFromBool(w.repeat == 1)].?;
            call.groups = w.one.n / 8;
            call.threads = 256 / geom;
        }
        const prepared = x.m.prepared_mask & projection_mask != 0 and slots >= 16 and slots <= 32;
        if (prepared) {
            call.pipeline = x.m.prepared_kernels[1].?;
            call.groups = w.one.n / 8;
            call.threads = 128;
        }
        var group_x = call.groups;
        var group_z: usize = 1;
        if (x.m.expert_stripe != 0 and x.m.expert_columns == 2 and slots >= 16 and slots <= 32) {
            const stripe = x.m.expert_stripe;
            const index: usize = switch (stripe) {
                1 => 0,
                8 => 1,
                32 => 2,
                128 => 3,
                else => unreachable,
            };
            if (call.groups % stripe == 0) {
                call.pipeline = x.m.stripe_pipelines[index].?;
                group_x = stripe;
                group_z = call.groups / stripe;
            }
        }
        const wide_dict = slots >= 40 and slots <= 64 and x.m.wide_members == 3 and
            x.m.wide_dictionary != null and x.m.config.topk == 8 and w.one.bits == 4 and
            w.one.group == 64 and (w.repeat == 1 or w.repeat == 8);
        const dictionary = pairs != null and x.m.dictionary_mask & x.m.member_mode & projection_mask != 0 and
            (wide_dict or (slots >= 16 and slots <= 32) or single_dict) and !prepared and !compact and x.m.owner_cap == 0 and
            x.m.expert_stripe == 0 and x.m.fixed_geometry == 0 and x.m.owner_parts == 0;
        const records = dictionary and x.recordOwners(slots / x.m.config.topk);
        const tile = if (dictionary and !records and x.m.config.topk == 8 and slots >= 16 and slots % 8 == 0)
            x.m.dict_tiles[slots / 8 - 2]
        else
            0;
        const is_down = w.repeat == 1 and w.one.k == 2048 and w.one.n == 6144;
        const gate_up = w.repeat == 8 and w.one.k == 6144 and w.one.n == 2048;
        if (tile != 0 and (is_down or gate_up)) {
            const geometry: usize = if (is_down) (tile - 1) % 3 else (tile - 1) / 3;
            const index = 6 * @as(usize, @intFromBool(wide_dict)) + 3 * @as(usize, @intFromBool(is_down)) + geometry;
            x.e.setPipeline(x.m.dict_pipelines[index].?);
            call.threads = @as(usize, 256) >> @intCast(geometry);
        } else x.e.setPipeline(if (records) x.m.owner_projection.? else if (dictionary and wide_dict) x.m.wide_dictionary.? else if (dictionary) x.m.dictionary_kernel.? else call.pipeline);
        x.e.setBuffer(if (prepared) x.s.partial else in, 0, 0);
        x.e.setBuffer(w.one.w, w.one.w_off, 1);
        if (dictionary) {
            x.e.setBuffer(pairs.?.buffer, 0, 2);
            x.e.setBuffer(pairs.?.buffer, pairs.?.table_offset, 3);
        } else {
            x.e.setBuffer(w.one.scales, w.one.s_off, 2);
            x.e.setBuffer(w.one.biases, w.one.b_off, 3);
        }
        x.e.setValue(call.dims, 4);
        x.e.setBuffer(out, 0, 5);
        if (compact) {
            x.e.setBuffer(x.s.route[0], 0, 6);
            x.e.setBuffer(x.s.route[1], 0, 7);
            x.e.setBuffer(x.s.route[2], 0, 8);
        } else x.e.setBuffer(if (records) x.s.route[0] else ids, 0, 6);
        if (records and x.m.owner_layout == 3) {
            x.e.dispatchIndirect(x.s.route[1], if (w.repeat == 1) 12 else 0, mtl.Size.of(call.threads, 1, 1));
            return;
        }
        const grid = mtl.Size.of(group_x, slots, group_z);
        const group = mtl.Size.of(call.threads, 1, 1);
        if (x.m.owner_parts != 0 and slots >= 16 and slots <= 32 and !prepared and !compact and
            x.m.fixed_geometry == 0 and x.m.expert_stripe == 0 and x.m.member_mode & projection_mask != 0)
        {
            const mask = 1 + (x.m.owner_parts - 1) / 3;
            if (mask & projection_mask != 0) {
                const parts: []const usize = switch ((x.m.owner_parts - 1) % 3) {
                    0 => &.{ 0, 1 },
                    1 => &.{ 2, 3 },
                    else => &.{ 0, 4, 3 },
                };
                for (parts) |index| {
                    x.e.setPipeline(x.m.owner_part_kernels[index].?);
                    x.e.dispatchGroups(grid, group);
                }
                return;
            }
        }
        x.e.dispatchGroups(grid, group);
    }

    /// `batch` matrices [n, k] back to back in w, one a head: y[r, head] = x[r, head, :k] W_head^T on the tensor units.
    fn heads(x: Enc, w: wts.Linear, in: mtl.Buffer, in_stride: usize, out: mtl.Buffer, out_stride: usize, n_rows: usize, batch: usize, sums_ready: bool) bool {
        if (!x.on()) return false;
        if (x.m.sioq) |*sq| {
            sq.heads(x.e, w, in, in_stride, out, out_stride, n_rows, batch);
            return false;
        }
        if (n_rows <= st.window_rows) {
            // decode rows: each head's weights read once for every row, one launch (gx_heads_gemv)
            const geom = if (w.bits == 4 and w.group == 64 and batch == 64 and w.n == 256 and w.k == 512 and in_stride == 512 and out_stride == 256 and (n_rows <= 4 or (x.m.wide_stages & 2 != 0 and n_rows <= 8))) x.m.head_geometry else 0;
            const cols = geomColumns(geom);
            x.e.setPipeline(if (geom > 0) x.m.head_kernels[std.math.log2_int(usize, cols)].? else x.m.kernel(.heads_gemv));
            x.e.setBuffer(in, 0, 0);
            x.e.setBuffer(w.w, w.w_off, 1);
            x.e.setBuffer(w.scales, w.s_off, 2);
            x.e.setBuffer(w.biases, w.b_off, 3);
            x.e.setValue(GArgs{ .rows = @intCast(n_rows), .heads = @intCast(batch), .width = @intCast(w.k), .stride = @intCast(w.n), .in_stride = @intCast(in_stride), .score_stride = @intCast(out_stride) }, 4);
            x.e.setBuffer(out, 0, 5);
            if (geom > 0) {
                x.e.setBuffer(x.s.rowtab, 0, 6);
                x.e.setBuffer(x.m.inv, 0, 7);
            }
            x.e.dispatchGroups(mtl.Size.of(w.n / (4 * cols), batch, if (geom > 4) n_rows else 1), mtl.Size.of(128, 1, 1));
            return false;
        }
        const rows_: u32 = @intCast(n_rows);
        const bt: u32 = @intCast(batch);
        if (!sums_ready) affine_mm.rowSumsAt(x.e, x.m.mm, @intCast(w.group), b(in), b(x.s.sums), rows_ * bt, @intCast(w.k), @intCast(in_stride));
        x.e.barrier();
        const strides = affine_mm.Strides{
            .x_row = @intCast(batch * in_stride),
            .y_row = @intCast(batch * out_stride),
            .sums_row = @intCast(batch),
            .x_batch = @intCast(in_stride),
            .y_batch = @intCast(out_stride),
            .sums_batch = 1,
            .w_batch = @intCast(w.n),
        };
        const grouped = packedPromptRows(x.s, n_rows) and batch == 64 and w.bits == 4 and w.group == 64 and
            ((w.k == 192 and w.n == 512) or (w.k == 512 and w.n == 256));
        if (grouped and x.m.prompt_heads_group != null) {
            if (x.layer_index == 3 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
                std.log.info("prompt_grouped_heads rows={d} k={d} n={d}", .{ n_rows, w.k, w.n });
            const row_tiles = (rows_ + 63) / 64;
            const make_sums = sums_ready and w.k == 512 and w.n == 256 and x.m.prompt_head_sums != null;
            if (make_sums) {
                // Keep the input group sums untouched while other workgroups finish reading.
                x.e.setBuffer(x.s.eu, 0, 8);
                if (x.layer_index == 3 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
                    std.log.info("prompt_head_sums rows={d} heads={d} width={d}", .{ n_rows, batch, w.n });
            }
            affine_mm.denseBatchGrid(x.e, if (make_sums) x.m.prompt_head_sums.? else x.m.prompt_heads_group.?, b(in), b(x.s.sums), mat(w), b(out), rows_, strides, mtl.Size.of(w.n * row_tiles, 1, 1));
            return make_sums;
        } else affine_mm.denseBatch(x.e, x.m.mm, b(in), b(x.s.sums), mat(w), b(out), rows_, bt, strides);
        return false;
    }

    fn norm(x: Enc, resid: B, w: wts.Tensor, out: B, n: usize, in_stride: usize, out_stride: usize) void {
        const c = &x.m.config;
        x.own(.norm, .{ .rows = @intCast(n), .width = c.hidden, .stride = @intCast(out_stride), .in_stride = @intCast(in_stride), .eps = c.eps }, &.{ resid, t(w), A, out }, .{ n, 1, 1 }, .{ norm_threads, 1, 1 }, true);
    }

    fn add(x: Enc, y: mtl.Buffer, n: usize) void {
        const c = &x.m.config;
        x.own(.add, .{ .rows = @intCast(n), .width = c.hidden }, &.{ b(x.s.resid), b(y), A }, .{ c.hidden, n, 1 }, .{ 256, 1, 1 }, false);
    }
};

/// Beyond the cache: every row's logits (s.logits_all) or the last's, the rows after the final norm (`hidden`, bf16).
pub const ExpertMode = enum { stock, fused, grouped, tensor_units, dense_narrow, dense_tensor };

pub const PromptExperts = enum { control, fused, sorted_fused };

pub const GpuSample = struct {
    seed_halves: [2]u32,
    cfg: [4]f32,
    top_k: u32,
    positions: [st.window_rows]u32,
};

pub const Out = struct {
    // A cold prompt can issue its independent narrow scratch alongside each bulk layer.
    // The tail head still runs at the original chunk boundary.
    prompt_tail: ?struct { scratch: *st.Scratch, ids: []const u32 } = null,
    tail_layers_ready: bool = false,
    prompt_mtp_successors: ?[]const u32 = null,
    prompt_experts: PromptExperts = .control,
    expert_mode: ExpertMode = .stock,
    /// A caller-owned vocabulary output for replay windows wider than the native serving buffer.
    all_logits: ?mtl.Buffer = null,
    greedy_ids: bool = false,
    gpu_sample: ?GpuSample = null,
    /// Optional six raw residuals consumed by the full GLM DFlash2 checkpoint,
    /// packed as [position, tap, hidden] in a caller-owned shared Metal buffer.
    dflash_taps: ?mtl.Buffer = null,
    all: bool = false,
    hidden: ?B = null,
    head: bool = true,
    profile: ?*Profile = null,
    only: ?Stage = null,
    diagnostic_ids: ?mtl.Buffer = null,
    layer_timing: ?*LayerTiming = null,
    prompt_timing: ?*PromptTiming = null,

    dispatches: ?*usize = null,
    gpu: ?*f64 = null,
    /// Encode only: the step's command buffer, retained and not committed, into `pending`; its ids are written by
    /// `Pending.commit` (positions from `start`).
    pending: ?*Pending = null,
    late_positions: bool = false,
    start: ?usize = null,
};

/// A decode step encoded ahead: its command buffer (retained) and the ids buffer its embed reads.
pub const Pending = struct {
    cb: mtl.CommandBuffer = undefined,
    ids: mtl.Buffer = undefined,
    late_table: ?mtl.Buffer = null,
    list_stride: usize = 0,
    start: usize = 0,
    n: usize = 0,
    /// Encoded with every row's logits (a verify window's) rather than the last row's into the cache.
    all: bool = false,
    /// The GPU seconds once waited.
    gpu: f64 = 0,
    live: bool = false,

    /// Write the step's tokens and commit it.
    pub fn commit(p: *Pending, tokens: []const u32) void {
        std.debug.assert(p.live and tokens.len == p.n);
        if (p.late_table) |buf| fillRowTable(buf, p.list_stride, p.start, p.n);
        @memcpy(p.ids.slice(u32, p.n), tokens);
        p.cb.commit();
    }

    /// Wait for a committed step; the buffer is released.
    pub fn wait(p: *Pending) !void {
        defer p.drop();
        p.cb.wait();
        p.gpu = p.cb.gpuSeconds();
        if (p.cb.failure()) |msg| {
            std.log.err("glm_ax forward: {s}", .{msg});
            return error.GpuFailed;
        }
    }

    /// Give up an encoded step (never committed, or done).
    pub fn drop(p: *Pending) void {
        if (p.live) p.cb.release();
        p.live = false;
    }
};

fn rowTable(s: *st.Scratch, c: *const cfg.Config, start: usize, n: usize) void {
    fillRowTable(s.rowtab, c.i_topk, start, n);
}

fn fillRowTable(buf: mtl.Buffer, stride: usize, start: usize, n: usize) void {
    for (buf.slice(st.Row, n), 0..) |*r, i| r.* = .{ .pos = @intCast(start + i), .list = @intCast(i * stride) };
}

/// `ids` at positions cache.len.. through the model: keys into the cache (len unmoved), logits out.
pub fn run(m: *const Model, s: *st.Scratch, cache: *st.Cache, ids: []const u32, out: Out) !void {
    const c = &m.config;
    const n = ids.len;
    const start = out.start orelse cache.len;
    if (n == 0 or n > s.rows or (out.all and n > st.window_rows and out.all_logits == null)) return error.GlmRowsExceeded;
    if (start + n > cache.capacity or cache.capacity > s.capacity) return error.GlmContextFull;
    for (ids) |id| if (id >= c.vocab) return error.InvalidGlmToken;
    const filter_stats = n > st.window_rows and m.filter[0] != null;
    if (filter_stats) @memset(s.filter_stats.slice(u32, 5), 0);
    if (out.pending == null) @memcpy(s.ids.slice(u32, n), ids);
    if (out.pending == null or !out.late_positions) rowTable(s, c, start, n);
    const h: usize = c.hidden;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const mode = if (n <= 8 and out.profile == null and out.layer_timing == null and out.only == null and (out.pending == null or m.encoder_mode == 5)) m.encoder_mode else 0;
    const cb = if (out.pending == null and (mode == 3 or mode == 4)) m.queue.commandBufferUnretained() else m.queue.commandBuffer();
    var count: usize = 0;
    var join = false;
    var x = Enc{ .e = cb.compute(if (mode == 1 or mode == 2 or mode == 4) .serial else .concurrent), .barrier_mode = mode, .cb = cb, .m = m, .s = s, .prompt_experts = out.prompt_experts, .prof = out.profile, .prompt_timing = out.prompt_timing, .only = out.only, .diagnostic_ids = out.diagnostic_ids, .layer_timing = out.layer_timing, .dispatches = out.dispatches orelse &count, .join = &join, .expert_mode = out.expert_mode };
    const W = m.weights;
    // One prefix submission lets the GPU start while the host encodes later layers.
    var early_cb: ?mtl.CommandBuffer = null;
    errdefer if (early_cb) |early| early.wait();
    const early_submit = out.prompt_tail != null and std.c.getenv("GLM_AX_PROMPT_EARLY_SUBMIT") != null;
    var tail_enc = x;
    var tail_join = false;
    if (out.prompt_tail) |tail| {
        std.debug.assert(tail.ids.len == 2 and cache.taps == null and out.prompt_timing == null);
        for (tail.ids) |id| if (id >= c.vocab) return error.InvalidGlmToken;
        if (start + n + tail.ids.len > cache.capacity) return error.GlmContextFull;
        @memcpy(tail.scratch.ids.slice(u32, tail.ids.len), tail.ids);
        rowTable(tail.scratch, c, start + n, tail.ids.len);
        tail_enc.s = tail.scratch;
        tail_enc.join = &tail_join;
        embed(tail_enc, tail.ids.len);
    }
    if (!out.tail_layers_ready) embed(x, n);
    for (W.layers[0..if (out.tail_layers_ready) 0 else W.main], 0..) |l, i| {
        x.layer_index = i;
        if (out.prompt_timing) |timer| try timer.begin(&x, "attention");
        try layer(&x, cache, l, i, start, n, i > 0, if (i + 1 < W.main) W.layers[i + 1].input_norm else null);
        if (out.prompt_tail) |tail| {
            // Target cache writes for this layer precede the tail's reads. Scratch is disjoint.
            x.e.barrier();
            tail_join = false;
            tail_enc.layer_index = i;
            try layer(&tail_enc, cache, l, i, start + n, tail.ids.len, i > 0, if (i + 1 < W.main) W.layers[i + 1].input_norm else null);
            x.e.barrier();
            join = false;
        }
        if (early_submit and i == 3) {
            x.e.end();
            x.cb.commit();
            early_cb = x.cb;
            x.cb = m.queue.commandBuffer();
            x.e = x.cb.compute(.concurrent);
            tail_enc.cb = x.cb;
            tail_enc.e = x.e;
            join = false;
            tail_join = false;
        }
        if (cache.taps) |tb| if (m.tap_at[i] >= 0 and x.on()) {
            x.e.barrier();
            x.e.setPipeline(m.df[@backingInt(@import("dflash2.zig").Kernel.tap)]);
            x.e.setBuffer(s.resid, 0, 0);
            x.e.setValue([4]u32{ @intCast(n), c.hidden, m.taps, @intCast(m.tap_at[i]) }, 1);
            x.e.setBuffer(tb, start * @as(usize, c.hidden) * m.taps * 2, 2);
            x.e.dispatchThreads(mtl.Size.of(c.hidden, n, 1), mtl.Size.of(256, 1, 1));
            x.e.barrier();
        };
        if (out.dflash_taps) |taps| {
            const tap: ?usize = switch (i) {
                5 => 0,
                19 => 1,
                33 => 2,
                47 => 3,
                61 => 4,
                75 => 5,
                else => null,
            };
            if (tap) |slot| x.glue(.copy32, .{ .rows = @intCast(n), .width = c.hidden, .stride = 6 * c.hidden }, &.{ b(s.resid), A, bo(taps, slot * h * 4) }, .{ h, n, 1 }, .{ 256, 1, 1 }, false);
        }
    }
    x.layer_index = W.main;
    if (out.prompt_timing) |timer| try timer.begin(&x, "head");
    try x.mark(.head);
    // the rows after the final norm: the head's input, and the draft head's (kept in `hidden` when asked for)
    const normed = out.hidden orelse b(s.hid);
    if (out.head or out.hidden != null) {
        const w = W.norm orelse return error.GlmHasNoHead;
        if (out.all or out.hidden != null) x.norm(b(s.resid), w, normed, n, 0, 0) else x.norm(bo(s.resid, (n - 1) * h * 4), w, bo(normed.buf, normed.off + (n - 1) * h * 2), 1, 0, 0);
    }
    if (out.head) {
        const head = W.head orelse return error.GlmHasNoHead;
        if (W.head_hi4) |head_hi4| {
            if (m.sioq) |*sq| {
                if (out.all) {
                    if (x.on()) sq.projectSplitHead(x.e, head, head_hi4, normed.buf, normed.off, out.all_logits orelse s.logits_all, 0, n);
                    x.depend(&.{out.all_logits orelse s.logits_all});
                } else {
                    if (x.on()) sq.projectSplitHead(x.e, head, head_hi4, normed.buf, normed.off + (n - 1) * h * 2, cache.logits, 0, 1);
                    x.depend(&.{cache.logits});
                }
            } else {
                if (out.all) try x.project(head, normed.buf, normed.off, out.all_logits orelse s.logits_all, 0, n) else try x.project(head, normed.buf, normed.off + (n - 1) * h * 2, cache.logits, 0, 1);
            }
        } else {
            if (out.all) try x.project(head, normed.buf, normed.off, out.all_logits orelse s.logits_all, 0, n) else try x.project(head, normed.buf, normed.off + (n - 1) * h * 2, cache.logits, 0, 1);
        }
    }
    if (out.greedy_ids) {
        std.debug.assert(out.all and out.all_logits == null and out.head and n <= st.window_rows);
        const blocks = (c.vocab + 511) / 512;
        std.debug.assert(n * blocks * 8 <= s.partial.length());
        x.e.barrier();
        x.e.setPipeline(m.verify_max[0].?);
        x.e.setBuffer(s.logits_all, 0, 0);
        x.e.setBuffer(s.partial, 0, 1);
        x.e.setValue(@as(u32, @intCast(c.vocab)), 2);
        x.e.dispatchGroups(mtl.Size.of(blocks, n, 1), mtl.Size.of(32, 1, 1));
        x.e.barrier();
        x.e.setPipeline(m.verify_max[1].?);
        x.e.setBuffer(s.partial, 0, 0);
        x.e.setBuffer(s.verify_ids, 0, 1);
        x.e.setValue(@as(u32, @intCast(blocks)), 2);
        x.e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(32, 1, 1));
    } else if (out.gpu_sample) |gs| {
        std.debug.assert(out.all and out.all_logits == null and out.head and n <= st.window_rows and m.sample_full != null);
        var seeds: [2 * st.window_rows]u32 = undefined;
        var cfgs: [4 * st.window_rows]f32 = undefined;
        var caps: [st.window_rows]u32 = undefined;
        for (0..n) |r| {
            seeds[2 * r ..][0..2].* = gs.seed_halves;
            cfgs[4 * r ..][0..4].* = gs.cfg;
            caps[r] = gs.top_k;
        }
        const v: u32 = @intCast(c.vocab);
        x.e.barrier();
        x.e.setPipeline(m.sample_full.?);
        x.e.setBuffer(s.logits_all, 0, 0);
        x.e.setBytes(std.mem.sliceAsBytes(seeds[0 .. 2 * n]), 1);
        x.e.setBytes(std.mem.sliceAsBytes(gs.positions[0..n]), 2);
        x.e.setBytes(std.mem.sliceAsBytes(cfgs[0 .. 4 * n]), 3);
        x.e.setBytes(std.mem.sliceAsBytes(caps[0..n]), 4);
        x.e.setBuffer(s.verify_ids, 0, 5);
        x.e.setBuffer(s.verify_ids, 0, 6);
        x.e.setBytes(std.mem.asBytes(&v), 7);
        x.e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
    }
    x.layer_index = std.math.maxInt(usize);
    try x.mark(.embed);
    if (out.pending) |p| {
        x.e.end();
        p.* = .{ .cb = x.cb.retain(), .ids = s.ids, .late_table = if (out.late_positions) s.rowtab else null, .list_stride = c.i_topk, .start = start, .n = n, .all = out.all, .live = true };
        return;
    }
    if (out.prompt_timing) |timer| timer.final_dispatches = count;
    if (out.prompt_mtp_successors) |successors| {
        std.debug.assert(out.prompt_tail != null and successors.len == n and out.hidden != null);
        // The target's embed and index passes still own the first ID/row tables.
        // Bind the second tables for MTP while the target commands are in flight.
        s.flip();
        defer s.flip();
        @memcpy(s.ids.slice(u32, n), successors);
        rowTable(s, c, start, n);
        var draft = x;
        draft.prompt_experts = .control;
        draft.layer_index = m.weights.main;
        draft.prompt_timing = null;
        draft.e.barrier();
        join = false;
        try encodeMtp(&draft, cache, out.hidden.?, n, start, 0, 0, true);
    }
    try finish(x);
    if (early_cb) |early| {
        early.wait();
        if (early.failure() != null) return error.GpuFailed;
        s.last_gpu += early.gpuSeconds();
        if (out.gpu) |g| g.* += early.gpuSeconds();
    }
    if (filter_stats) {
        const counts = s.filter_stats.slice(u32, 5);
        if (counts[0] + counts[1] + counts[2] > 0)
            std.log.info("filtered_index start={d} rows={d} fast={d} under={d} over={d} audit_rows={d} mismatches={d}", .{ start, n, counts[0], counts[1], counts[2], counts[3], counts[4] });
        if (counts[4] != 0) return error.IndexFilterMismatch;
    }
    if (out.gpu) |g| g.* += x.cb.gpuSeconds();
    if (out.profile) |p| p.runs += 1;
}

/// The MTP layer on `tokens` and the normed bf16 `hidden` rows before them: its rows after the shared head norm into
/// s.hid (the next draft's hidden), the last row's logits in s.logits_all.
pub fn mtp(m: *const Model, s: *st.Scratch, cache: *st.Cache, hidden: B, tokens: []const u32, start: usize, draft_vocab: usize) !void {
    return mtpSubmit(m, s, cache, hidden, tokens, start, draft_vocab, 0, false, false);
}

pub const DraftSummary = extern struct { id: u32, probability: f32 };

/// Optionally issue the next greedy MTP step in the same command buffer.
pub fn mtpSubmit(m: *const Model, s: *st.Scratch, cache: *st.Cache, hidden: B, tokens: []const u32, start: usize, draft_vocab: usize, device_mode: usize, pair: bool, last_only: bool) !void {
    return submitMtpWork(m, s, cache, hidden, tokens, start, draft_vocab, device_mode, pair, last_only, false);
}

/// Known prompt successors need persistent MTP keys for the first decode window.
pub fn mtpPromptKeys(m: *const Model, s: *st.Scratch, cache: *st.Cache, hidden: B, tokens: []const u32, start: usize) !void {
    return submitMtpWork(m, s, cache, hidden, tokens, start, 0, 0, false, false, true);
}

fn submitMtpWork(m: *const Model, s: *st.Scratch, cache: *st.Cache, hidden: B, tokens: []const u32, start: usize, draft_vocab: usize, device_mode: usize, pair: bool, last_only: bool, comptime keys_only: bool) !void {
    const c = &m.config;
    const n = tokens.len;
    if (n == 0 or n > s.rows) return error.GlmRowsExceeded;
    if (start + n > cache.capacity) return error.GlmContextFull;
    @memcpy(s.ids.slice(u32, n), tokens);
    rowTable(s, c, start, n);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    var count: usize = 0;
    var join = false;
    var x = Enc{ .e = cb.compute(.concurrent), .cb = cb, .m = m, .s = s, .dispatches = &count, .join = &join };
    x.mtp_last_only = last_only and n > 1;
    try encodeMtp(&x, cache, hidden, n, start, draft_vocab, 0, keys_only);
    if (device_mode != 0) {
        draftSummary(&x, cache, draft_vocab, 0);
        if (pair) {
            if (start + n >= cache.capacity or s.rows < 2) return error.GlmContextFull;
            // The first GPU reduction writes ids2. The second row table lives in
            // different storage so its CPU initialization cannot race the GPU.
            x.mtp_last_only = false;
            s.flip();
            defer s.flip();
            rowTable(s, c, start + n, 1);
            try encodeMtp(&x, cache, bo(s.hid, (n - 1) * c.hidden * 2), 1, start + n, draft_vocab, 1, false);
            draftSummary(&x, cache, draft_vocab, 1);
        }
    }
    try finish(x);
}

/// Read the exact MTP cache range. In the paired diagnostic, clear it before the
/// second writer so a skipped write cannot inherit the reference bytes.
pub fn auditMtpKeys(m: *const Model, cache: *st.Cache, start: usize, n: usize, clear: bool) !u64 {
    const layer_id = m.weights.main;
    const latent = n * st.key_bytes;
    const indexed = m.config.full.isSet(layer_id);
    const total = latent + (if (indexed) n * st.indexBytes() else 0);
    const storage = try m.device.buffer(2 * total, mtl.ResourceOptions.shared);
    defer storage.deinit();
    const bytes = storage.slice(u8, 2 * total);
    @memset(bytes[total..], 0);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    const e = cb.blit();
    const key_offset = cache.keys(layer_id) + start * st.key_bytes;
    e.copy(cache.kv, key_offset, storage, 0, latent);
    if (clear) e.copy(storage, total, cache.kv, key_offset, latent);
    if (indexed) {
        const index_offset = cache.indexKeys(layer_id) + start * st.indexBytes();
        e.copy(cache.index, index_offset, storage, latent, total - latent);
        if (clear) e.copy(storage, total + latent, cache.index, index_offset, total - latent);
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return std.hash.Wyhash.hash(0, bytes[0..total]);
}

/// Rescore one already-normalized MTP hidden row without advancing its KV cache.
pub fn rescoreDraft(m: *const Model, s: *st.Scratch, last_row: usize) !void {
    const head = m.weights.head orelse return error.GlmHasNoHead;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    var count: usize = 0;
    var join = false;
    const x = Enc{ .e = cb.compute(.concurrent), .cb = cb, .m = m, .s = s, .dispatches = &count, .join = &join };
    try x.project(head, s.hid, last_row * m.config.hidden * 2, s.logits_all, 0, 1);
    try finish(x);
}

fn draftSummary(x: *Enc, cache: *const st.Cache, vocab: usize, index: usize) void {
    const blocks = (vocab + 511) / 512;
    x.e.barrier();
    x.e.setPipeline(x.m.draft_pipelines[0].?);
    x.e.setBuffer(x.s.logits_all, index * vocab * 2, 0);
    x.e.setBuffer(x.s.logits32, 0, 1);
    x.e.setValue(@as(u32, @intCast(vocab)), 2);
    x.e.dispatchGroups(mtl.Size.of(blocks, 1, 1), mtl.Size.of(32, 1, 1));
    x.e.barrier();
    x.e.setPipeline(x.m.draft_pipelines[1].?);
    x.e.setBuffer(x.s.logits32, 0, 0);
    x.e.setBuffer(x.s.draft_result, index * @sizeOf(DraftSummary), 1);
    x.e.setBuffer(x.s.ids2, 0, 2);
    x.e.setValue(@as(u32, @intCast(blocks)), 3);
    if (cache.prompt_vocab) |v| {
        const offset = @intFromPtr(v.ids.ptr) - @intFromPtr(v.storage.contents());
        x.e.setBuffer(v.storage, offset, 4);
    } else x.e.setBuffer(x.s.ids, 0, 4);
    x.e.setValue(@as(u32, @intFromBool(cache.prompt_vocab != null)), 5);
    x.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

fn encodeMtp(x: *Enc, cache: *st.Cache, hidden: B, n: usize, start: usize, draft_vocab: usize, output_row: usize, comptime keys_only: bool) !void {
    const m = x.m;
    const s = x.s;
    const c = &m.config;
    const h: usize = c.hidden;
    const nr: u32 = @intCast(n);
    const head = m.weights.mtp orelse return error.GlmHasNoMtp;
    embed(x.*, n);
    x.norm(b(s.resid), head.enorm, b(s.cat), n, 0, 2 * h);
    x.own(.norm16, .{ .rows = nr, .width = c.hidden, .stride = @intCast(2 * h), .eps = c.eps }, &.{ hidden, t(head.hnorm), A, bo(s.cat, h * 2) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
    try x.project(head.eh, s.cat, 0, s.y, 0, n);
    x.glue(.widen, Args{ .rows = nr, .width = c.hidden }, &.{ b(s.resid), b(s.y), A }, .{ h, n, 1 }, .{ 256, 1, 1 }, false);
    const i = m.weights.main;
    if (keys_only) {
        const l = m.weights.layers[i];
        try x.mark(.norm);
        x.norm(b(s.resid), l.input_norm, b(s.x), n, 0, 0);
        if (n > st.window_rows and l.attn.x.bits == 4 and l.attn.x.group == 64 and
            std.c.getenv("GLM_AX_PROMPT_MTP_KEY_COLUMNS") != null)
        {
            // The full MTP query and index weights have no consumer in the known-successor pass.
            // Keep the projection tile and reduction order for every retained output column.
            var projection = l.attn.x;
            projection.w_off += wts.kv_col * projection.k / 2;
            projection.s_off += wts.kv_col * (projection.k / 64) * 2;
            projection.b_off += wts.kv_col * (projection.k / 64) * 2;
            const key_end: @TypeOf(projection.n) = if (l.attn.indexer != null) wts.wp_col else wts.wk_col;
            projection.n = key_end - wts.kv_col;
            std.debug.assert(projection.n % 64 == 0);
            try x.project(projection, s.x, 0, s.qa, 0, n);
            const a = GArgs{ .rows = nr, .in_stride = @intCast(projection.n), .eps = mla_eps };
            x.own(.mtp_cache_key, a, &.{ b(s.qa), t(l.attn.kv_norm), b(m.inv), b(s.rowtab), A, bo(cache.kv, cache.keys(c.layers)) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
            if (l.attn.indexer) |ix| {
                x.beside();
                x.own(.index_key, a, &.{ bo(s.qa, (wts.wk_col - wts.kv_col) * 2), t(ix.k_norm), t(ix.k_bias), b(m.inv), b(s.rowtab), A, bo(cache.index, cache.indexKeys(c.layers)) }, .{ n, 1, 1 }, .{ 32, 1, 1 }, true);
            }
            if (std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
                std.log.info("prompt_mtp_key_columns rows={d} columns={d}", .{ n, projection.n });
        } else _ = try attentionInputs(x, cache, l.attn, c.layers, n);
        return;
    }
    try layer(x, cache, m.weights.layers[i], c.layers, start, n, false, null);
    if (x.mtp_last_only) {
        x.norm(b(s.resid), head.norm, bo(s.hid, (n - 1) * h * 2), 1, 0, 0);
    } else x.norm(b(s.resid), head.norm, b(s.hid), n, 0, 0);
    // Affine vocabulary rows are contiguous in each of the three checkpoint buffers.
    // Only the auxiliary head uses this view. Target verification always reads the complete head.
    if (cache.prompt_vocab) |v| {
        try x.project(v.projection, s.hid, (n - 1) * h * 2, s.logits_all, output_row * draft_vocab * 2, 1);
    } else if (m.weights.head_hi4) |head_hi4| {
        const head_hi8 = m.weights.head orelse return error.GlmHasNoHead;
        var h8 = head_hi8;
        var h4 = head_hi4;
        if (draft_vocab <= h8.n) {
            h8.n = @intCast(draft_vocab);
            h4.n = 0;
        } else {
            h4.n = @intCast(draft_vocab - h8.n);
        }
        if (m.sioq) |*sq| {
            if (x.on()) sq.projectSplitHead(x.e, h8, h4, s.hid, (n - 1) * h * 2, s.logits_all, output_row * draft_vocab * 2, 1);
            x.depend(&.{s.logits_all});
        } else {
            try x.project(h8, s.hid, (n - 1) * h * 2, s.logits_all, output_row * draft_vocab * 2, 1);
        }
    } else {
        var projection = m.weights.head orelse return error.GlmHasNoHead;
        projection.n = @intCast(draft_vocab);
        try x.project(projection, s.hid, (n - 1) * h * 2, s.logits_all, output_row * draft_vocab * 2, 1);
    }
}

/// Embeddings of s.ids's first n into the fp32 residual.
fn embed(x: Enc, n: usize) void {
    const c = &x.m.config;
    const E = x.m.weights.embed;
    if (x.m.sioq) |*sq| {
        if (!x.on()) return;
        sq.embed(x.e, E, x.s.ids, x.s.resid, n);
        return;
    }
    const args = Args{ .rows = @intCast(n), .width = c.hidden, .bits = E.bits, .group = @intCast(E.group) };
    x.glue(.embed, args, &.{ b(x.s.ids), bo(E.w, E.w_off), bo(E.scales, E.s_off), bo(E.biases, E.b_off), A, b(x.s.resid) }, .{ c.hidden, n, 1 }, .{ 256, 1, 1 }, false);
}

fn finish(x: Enc) !void {
    x.e.end();
    x.cb.commit();
    x.cb.wait();
    x.s.last_gpu = x.cb.gpuSeconds();
    if (x.cb.failure()) |msg| {
        std.log.err("glm_ax forward: {s}", .{msg});
        return error.GpuFailed;
    }
}

fn expandPairMetadata(x: *Enc, e: wts.Moe, picks: ?mtl.Buffer, slots: usize, bank_limit: usize) !void {
    if (!e.compressed or bank_limit == 0) return;
    const c = &x.m.config;
    const count: u32 = @intCast(@as(usize, c.experts) * c.moe_inter * c.hidden / 64);
    const per_expert: u32 = count / c.experts;
    x.e.barrier();
    x.join.* = false;
    const pipeline = if (picks != null) x.m.packed_expand_selected else x.m.packed_expand;
    const all_banks = [_]rows.Experts{ e.gate, e.up, e.down };
    for (all_banks[0..bank_limit], 0..) |bank, j| {
        const pair = e.pairs[j] orelse return error.MissingPairBank;
        x.e.setPipeline(pipeline orelse return error.MissingPairExpansion);
        x.e.setBuffer(pair.buffer, 0, 0);
        x.e.setBuffer(pair.buffer, pair.table_offset, 1);
        x.e.setBuffer(bank.one.scales, bank.one.s_off, 2);
        x.e.setBuffer(bank.one.biases, bank.one.b_off, 3);
        if (picks) |ids| {
            x.e.setValue(per_expert, 4);
            x.e.setBuffer(ids, 0, 5);
            x.e.setValue(@as(u32, @intCast(slots)), 6);
            x.e.dispatchGroups(mtl.Size.of((per_expert + 255) / 256, slots, 1), mtl.Size.of(256, 1, 1));
        } else {
            x.e.setValue(count, 4);
            x.e.dispatchGroups(mtl.Size.of((count + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
        }
    }
    x.e.barrier();
}

/// Decoder layer `l` with cache slot `i` over rows at positions start..: attention, then the MLP or the experts.
/// `normed`: s.x already holds the rows after this layer's input norm (the layer before fused it); `next`: the
/// following layer's input norm, fused into this layer's last residual add (null: a plain add).
fn layer(x: *Enc, cache: *st.Cache, l: wts.Layer, i: usize, start: usize, input_rows: usize, normed: bool, next: ?wts.Tensor) !void {
    const m = x.m;
    const s = x.s;
    const c = &m.config;
    const h: usize = c.hidden;
    const last = if (x.mtp_last_only) input_rows - 1 else 0;
    const n = input_rows - last;
    const nr: u32 = @intCast(n);
    try x.mark(.norm);
    if (!normed) x.norm(b(s.resid), l.input_norm, b(s.x), input_rows, 0, 0);
    try attention(x, cache, l.attn, i, start, input_rows);
    if (x.prompt_timing) |timer| try timer.begin(x, "ffn");
    try x.mark(.norm);
    if (last != 0) {
        x.glue(.copy32, .{ .rows = 1, .width = c.hidden, .stride = c.hidden }, &.{ bo(s.resid, last * h * 4), A, b(s.resid) }, .{ h, 1, 1 }, .{ 256, 1, 1 }, false);
    }
    // A layer reusing another layer's index list retains the original attention row layout.
    const attn_last = if (l.attn.indexer == null) last else 0;
    const sioq_post_fast = m.sioq != null and n <= st.window_rows and h == 6144 and x.only == null and !x.mtp_last_only and x.expert_mode == .stock;
    var moe_h128_ready = false;
    var dense_hwide_ready = false;
    if (sioq_post_fast) {
        const sq = &m.sioq.?;
        if (l.ffn == .moe) {
            // Unify 1-pass 24-partial variance across all R=1..16 -> faster at R=1,4 AND guarantees 0-byte MTP parity with NAX_MIN_R=9!
            if (x.on()) sq.addNormH128OnePass(x.e, s.resid, s.y, attn_last * h * 2, l.post_norm, s.x, sq.xrot_f32, n, c.eps);
            x.depend(&.{ s.resid, s.x, sq.xrot_f32 });
            moe_h128_ready = true;
        } else {
            if (x.on()) sq.addPartials(x.e, s.resid, s.y, attn_last * h * 2, s.partial, n);
            x.depend(&.{ s.resid, s.partial });
            if (x.on()) sq.moeNormalizeRot(x.e, s.resid, s.partial, l.post_norm, s.x, sq.xrot_f32, n, c.eps);
            x.depend(&.{ s.x, sq.xrot_f32 });
            dense_hwide_ready = true;
        }
    } else {
        x.own(.add_norm, .{ .rows = nr, .width = c.hidden, .eps = c.eps }, &.{ b(s.resid), bo(s.y, attn_last * h * 2), t(l.post_norm), A, b(s.x) }, .{ n, 1, 1 }, .{ norm_threads, 1, 1 }, true);
    }
    switch (l.ffn) {
        .dense => |d| {
            try x.mark(.dense);
            try mlp(x.*, d, s, s.y, n, c.dense_inter, dense_hwide_ready);
            if (next) |w| {
                if (sioq_post_fast) {
                    const sq = &m.sioq.?;
                    if (x.on()) sq.addPartials(x.e, s.resid, s.y, 0, s.partial, n);
                    x.depend(&.{ s.resid, s.partial });
                    if (x.on()) sq.moeNormalizeRot(x.e, s.resid, s.partial, w, s.x, sq.xrot_f32, n, c.eps);
                    x.depend(&.{ s.x, sq.xrot_f32 });
                    x.x_rot_ready = true;
                } else {
                    x.own(.add_norm, .{ .rows = nr, .width = c.hidden, .eps = c.eps }, &.{ b(s.resid), b(s.y), t(w), A, b(s.x) }, .{ n, 1, 1 }, .{ norm_threads, 1, 1 }, true);
                }
            } else x.add(s.y, n);
        },
        .moe => |e| {
            try x.mark(.route);
            if (n > st.window_rows) {
                const p_grouped = x.prompt_experts == .sorted_fused and mm_groups.fits(mat(e.gate.one), mat(e.down.one)) and m.prompt_groups != null;
                const p_sched = p_grouped and packedPromptRows(s, n) and c.experts == 256 and c.topk == 8 and e.gate.one.n == 2048 and
                    e.down.one.n == 6144 and m.prompt_scheduled[0] != null;
                const p_seg128 = p_sched and x.prompt_experts != .control and m.prompt_seg128[0] != null and
                    e.pairs[0] != null and e.pairs[1] != null and e.pairs[2] != null;
                const p_dict_down = p_seg128 or (p_sched and m.prompt_dictionary_down != null and e.pairs[2] != null);
                const p_dict_glu = p_seg128 or (p_sched and x.prompt_experts != .control and m.prompt_dictionary_glu != null and
                    e.pairs[0] != null and e.pairs[1] != null and e.prompt_params[0] != null and e.prompt_params[1] != null);
                if (!(p_dict_glu and p_dict_down))
                    try expandPairMetadata(x, e, null, 0, if (p_dict_down) 2 else 3);
            }
            if (n > st.window_rows and x.on()) {
                // a prompt chunk: every row's logits in one bf16 tensor-unit GEMM, then every row's top-k at once
                x.dispatches.* += 1;
                const E: usize = c.experts;
                const H: usize = c.hidden;
                const tn = (E + 127) / 128;
                const tm = (n + 63) / 64;
                x.e.setPipeline(m.gemm[@as(usize, @intFromBool(n % 64 == 0)) * 2 + @intFromBool(E % 128 == 0)]);
                x.e.setBuffer(s.x, 0, 0);
                x.e.setBuffer(e.gate_w.buffer, e.gate_w.offset, 1);
                var p: [16]i32 = @splat(0);
                for ([_]usize{ n, E, H, H, H, E, tn, tm, 2, H / 256 }, 0..) |v, j| p[j] = @intCast(v);
                x.e.setBytes(std.mem.asBytes(&p), 2);
                x.e.setBuffer(s.logits16, 0, 3);
                x.e.dispatchThreads(mtl.Size.of(tn * 4 * 32, (tm + 3) / 4 * 4, 2), mtl.Size.of(32, 4, 2));
                x.own(.route_rows, .{ .width = c.experts, .heads = c.topk, .scale = c.routed_scale }, &.{ b(s.logits16), b(e.bias), A, b(s.pick), b(s.wts) }, .{ n, 1, 1 }, .{ c.experts, 1, 1 }, true);
            }
            // GLM_AX_MOE_FUSED=1, decode: the nine experts' gate/up/SwiGLU in one launch and their down in another
            const by_slot = m.sioq == null and n <= 4 and std.c.getenv("GLM_AX_SLOT_FUSION") != null;
            const fused = m.sioq == null and (by_slot or (n <= st.window_rows and (x.expert_mode == .fused or std.c.getenv("GLM_AX_MOE_FUSED") != null)));
            const combine_shared = packedPromptRows(s, n) and c.hidden == 6144 and c.moe_inter == 2048 and c.topk == 8 and
                x.prompt_experts == .sorted_fused and m.prompt_groups != null and
                e.shared.gate_up.n == 2 * c.moe_inter and e.shared.gate_up.group == 64 and e.shared.gate_up.bits == 4 and
                std.c.getenv("GLM_AX_PROMPT_SHARED_EXPERT") != null;
            const grouped = n > st.window_rows or x.expert_mode == .grouped or x.expert_mode == .tensor_units;
            // decode with no stage filter: the shared expert's three launches run beside the routed path's
            const interleave = n <= st.window_rows and x.only == null and !fused and !grouped;
            var r0: usize = 0;
            while (n <= st.window_rows and r0 < n and x.on()) : (r0 += st.window_rows) { // decode: 16-row launches
                x.dispatches.* += 1;
                const blk: u32 = @intCast(@min(st.window_rows, n - r0));
                const at = r0 * c.topk * 4;
                const router = if (m.short_router & 1 != 0 and blk <= 3 and c.hidden == 6144 and c.experts == 256)
                    m.router_kernels[blk - 1].?
                else
                    m.route[0];
                route.logits(x.e, router, .{ .hidden = c.hidden, .experts = c.experts, .topk = c.topk }, bo(s.x, r0 * h * 2), b(e.router), b(s.logits32), blk);
                if (interleave) {
                    if (m.sioq) |*sq| {
                        // Overlap H128(s.x -> xrot_f32) (if not already fused in addNormH128) AND shared.gate_up (using xrot_alt) beside route.logits!
                        // NOTE: Do NOT call x.beside() here because sq.* does not call x.on() to clear x.join!
                        if (!moe_h128_ready) sq.actRotH128(x.e, s.x, c.hidden, n);
                        sq.projectAlt(x.e, e.shared.gate_up, s.x, 0, s.gate, 0, n);
                    } else {
                        // the shared expert's gate/up beside the router's logits (both read s.x only)
                        x.beside();
                        try x.project(e.shared.gate_up, s.x, 0, s.gate, 0, n);
                    }
                }
                if (x.barrier_mode == 5 and interleave) {
                    if (m.sioq) |*sq| x.e.barrierBuffers(&.{ s.logits32, s.gate, sq.xrot_f32, sq.xrot_alt }) else x.e.barrierBuffers(&.{ s.logits32, s.gate });
                } else x.e.barrier();
                if ((by_slot or !fused) and (std.c.getenv("GLM_AX_PICKS_ONLY") != null or (m.short_router & 2 != 0 and (n <= 4 or (m.wide_stages & 2 != 0 and n <= 8)) and !grouped and m.compact_geometry == 0))) {
                    const records = x.recordOwners(n);
                    x.e.setPipeline(if (records) m.owner_selector.? else m.route[2]);
                    x.e.setBuffer(s.logits32, 0, 0);
                    x.e.setBuffer(e.bias, 0, 1);
                    x.e.setValue(c.routed_scale, 2);
                    x.e.setBuffer(s.pick, at, 3);
                    x.e.setBuffer(s.wts, at, 4);
                    if (records) {
                        x.e.setBuffer(s.route[0], 0, 5);
                        x.e.setBuffer(s.route[1], 0, 6);
                        x.e.setValue(@as(u32, @intCast(m.owner_layout)), 7);
                        x.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32 * blk, 1, 1));
                    } else x.e.dispatchGroups(mtl.Size.of(blk, 1, 1), mtl.Size.of(32, 1, 1));
                } else route.select(x.e, m.route[1], b(s.logits32), b(e.bias), c.routed_scale, blk, .{ 0, c.experts }, .{
                    .pick = bo(s.pick, at),
                    .wts = bo(s.wts, at),
                    .ids = b(s.route[0]),
                    .members = b(s.route[1]),
                    .count = b(s.route[2]),
                    .mine = b(s.route[3]),
                    .theirs = b(s.route[4]),
                    .counts = b(s.route[5]),
                    .word = b(s.route[6]),
                });
                if (interleave) {
                    if (m.sioq) |*sq| {
                        // Fused SwiGLU + Wide-FWHT(s.gate -> xrot_alt) beside route.select (do NOT set x.beside()!)
                        sq.swigluRotAlt(x.e, s.gate, e.shared.down, n);
                    } else {
                        x.beside();
                        x.own(.swiglu, .{ .rows = @intCast(n), .width = c.moe_inter }, &.{ b(s.gate), A, b(s.act) }, .{ c.moe_inter, n, 1 }, .{ 256, 1, 1 }, false);
                    }
                }
            }
            try x.mark(.experts);
            const slots = n * c.topk;
            // The diagnostic changes only the input indices of the stock per-slot projections.
            const expert_ids = x.diagnostic_ids orelse s.pick;
            // Under these conservative geometry conditions, all three routed
            // projections dispatch dictionary-aware kernels and never read BF16
            // coefficient scratch. Other decode paths stage just picked experts.
            const single_dict_ok = n == 1 and m.pair_dict[0] != null and c.topk == 8 and h == 6144 and
                c.moe_inter == 2048 and e.gate.one.bits == 4 and e.gate.one.group == 64;
            const wide_dict_ok = n >= 5 and n <= 8 and m.wide_members == 3 and m.wide_dictionary != null and
                c.topk == 8 and e.gate.one.bits == 4 and e.gate.one.group == 64;
            const dictionary_only = e.compressed and (single_dict_ok or (n >= 2 and n <= 4) or wide_dict_ok) and x.only == null and
                x.expert_mode == .stock and m.member_mode == 3 and m.dictionary_mask == 3 and
                e.pairs[0] != null and e.pairs[1] != null and e.pairs[2] != null and
                m.prepared_mask == 0 and m.compact_geometry == 0 and m.owner_cap == 0 and
                m.expert_stripe == 0 and m.fixed_geometry == 0 and m.owner_parts == 0 and
                m.pair_columns == 0 and std.c.getenv("GLM_AX_MOE_FUSED") == null and
                std.c.getenv("GLM_AX_SLOT_FUSION") == null;
            if (e.compressed and n <= st.window_rows and !dictionary_only)
                try expandPairMetadata(x, e, expert_ids, slots, 3);
            if (x.prof) |p| if (n <= st.window_rows) {
                var seen: [512]bool = @splat(false);
                var k: usize = 0;
                for (expert_ids.slice(u32, slots)) |ex| if (ex < seen.len and !seen[ex]) {
                    seen[ex] = true;
                    k += 1;
                };
                p.distinct += k;
                p.moe_layers += 1;
            };
            if (fused) {
                // by expert: each distinct routed expert of the window (the route's list) and the shared one, its
                // weights read once for every member row (glm_ax_moe.metal, on core/row_projection's reduction)
                const cap: u32 = @intCast(@min(n * c.topk, c.experts));
                const sa = SetArgs{ .rows = nr, .topk = c.topk, .cap = cap };
                const slot_args = SlotArgs{ .rows = nr, .topk = c.topk, .slots = c.topk + 1 };
                const work = if (by_slot) n * (c.topk + 1) else cap + 1;
                const bank_start: usize = if (by_slot) 2 else 4;
                if (x.on()) {
                    x.e.setPipeline(m.moe_rows[if (by_slot) 0 else 2]);
                    x.e.setBuffer(s.x, 0, 0);
                    if (by_slot) {
                        x.e.setBuffer(s.pick, 0, 1);
                    } else {
                        x.e.setBuffer(s.route[0], 0, 1);
                        x.e.setBuffer(s.route[1], 0, 2);
                        x.e.setBuffer(s.route[2], 0, 3);
                    }
                    inline for (.{ e.gate.one, e.up.one, e.shared.gate_up }, 0..) |w, j| {
                        x.e.setBuffer(w.w, w.w_off, bank_start + 0 + 3 * j);
                        x.e.setBuffer(w.scales, w.s_off, bank_start + 1 + 3 * j);
                        x.e.setBuffer(w.biases, w.b_off, bank_start + 2 + 3 * j);
                    }
                    if (by_slot) x.e.setValue(slot_args, bank_start + 9) else x.e.setValue(sa, bank_start + 9);
                    x.e.setBuffer(s.ea, 0, bank_start + 10);
                    x.e.dispatchGroups(mtl.Size.of(c.moe_inter / 8, work, 1), mtl.Size.of(64, 1, 1));
                }
                if (x.on()) {
                    x.e.setPipeline(m.moe_rows[if (by_slot) 1 else 3]);
                    x.e.setBuffer(s.ea, 0, 0);
                    if (by_slot) {
                        x.e.setBuffer(s.pick, 0, 1);
                    } else {
                        x.e.setBuffer(s.route[0], 0, 1);
                        x.e.setBuffer(s.route[1], 0, 2);
                        x.e.setBuffer(s.route[2], 0, 3);
                    }
                    inline for (.{ e.down.one, e.shared.down }, 0..) |w, j| {
                        x.e.setBuffer(w.w, w.w_off, bank_start + 0 + 3 * j);
                        x.e.setBuffer(w.scales, w.s_off, bank_start + 1 + 3 * j);
                        x.e.setBuffer(w.biases, w.b_off, bank_start + 2 + 3 * j);
                    }
                    if (by_slot) x.e.setValue(slot_args, bank_start + 6) else x.e.setValue(sa, bank_start + 6);
                    x.e.setBuffer(s.ey, 0, bank_start + 7);
                    x.e.setBuffer(s.shared, 0, bank_start + 8);
                    x.e.dispatchGroups(mtl.Size.of(c.hidden / 8, work, 1), mtl.Size.of(64, 1, 1));
                }
            } else if (grouped) {
                try expertsByExpert(x.*, e, n, combine_shared);
            } else if (m.sioq) |*sq| {
                if (interleave) {
                    x.depend(&.{ s.pick, s.wts, sq.xrot_alt });
                    if (x.on()) {
                        // Zero act_rot launches & zero barriers: xrot_f32 & xrot_alt were overlapped with routing!
                        sq.moeDecodePreRotatedWithShared(x.e, e, expert_ids, s.ea, s.ey, e.shared.down, s.shared, n, c.topk);
                    }
                } else {
                    if (x.on()) sq.moeDecode(x.e, e, s.x, expert_ids, s.ea, s.ey, n, c.topk);
                }
            } else {
                var gate = e.gate;
                gate.repeat = c.topk;
                var up = e.up;
                up.repeat = c.topk;
                if (m.prepared_mask & 1 != 0 and n >= 2 and n <= 4) x.prepareExpertInput(s.x, n * h);
                if (interleave and m.compact_geometry == 0 and m.prepared_mask == 0) {
                    if (x.recordOwners(n)) x.depend(&.{ s.pick, s.wts, s.act, s.route[0], s.route[1] }) else x.depend(&.{ s.pick, s.wts, s.act });
                }
                const pair_dict = dictionary_only and m.pair_dict[0] != null and (n == 1 or m.pair_dict[1] != null) and
                    n <= 8 and c.topk == 8 and h == 6144 and c.moe_inter == 2048 and gate.one.bits == 4 and up.one.bits == 4 and
                    gate.one.group == 64 and up.one.group == 64;
                const paired = !pair_dict and m.pair_columns != 0 and n <= 4 and c.topk == 8 and h == 6144 and c.moe_inter == 2048 and
                    gate.one.bits == 4 and up.one.bits == 4 and gate.one.group == 64 and up.one.group == 64 and m.prepared_mask == 0;
                if (pair_dict) {
                    x.pairedDictExperts(e, expert_ids, slots);
                } else if (paired) {
                    x.pairedExperts(e, expert_ids, slots);
                } else {
                    try x.experts(gate, e.pairs[0], s.x, s.eg, expert_ids, slots);
                    x.beside();
                    try x.experts(up, e.pairs[1], s.x, s.eu, expert_ids, slots);
                }
                if (interleave) {
                    // the shared expert's down beside the routed gate and up
                    x.beside();
                    try x.project(e.shared.down, s.act, 0, s.shared, 0, n);
                }
                if (!paired and !pair_dict) {
                    if (interleave) x.depend(&.{ s.eg, s.eu, s.shared });
                    x.glue(.swiglu, Args{ .rows = @intCast(slots), .width = c.moe_inter, .limit = no_limit }, &.{ b(s.eg), b(s.eu), A, b(s.ea) }, .{ c.moe_inter, slots, 1 }, .{ 256, 1, 1 }, false);
                }
                if (m.prepared_mask & 2 != 0 and n >= 2 and n <= 4) x.prepareExpertInput(s.ea, slots * c.moe_inter);
                if (interleave and m.prepared_mask == 0) x.depend(&.{s.ea});
                try x.experts(e.down, e.pairs[2], s.ea, s.ey, expert_ids, slots);
            }
            try x.mark(.shared);
            if (!interleave and !fused and !combine_shared) try mlp(x.*, e.shared, s, s.shared, n, c.moe_inter, false);
            try x.mark(.moe_add);
            if (interleave) x.depend(&.{ s.ey, s.shared, s.wts, s.resid });
            if (next) |w| {
                if (m.norm_tile != 0 and h == 6144 and c.topk == 8 and (n <= 4 or (m.wide_stages & 2 != 0 and n <= 8))) {
                    const group = [3]usize{ m.norm_tile, 1, 1 };
                    // The prior attention block and expert projections have finished using partial.
                    x.own(.moe_partials, .{}, &.{ b(s.resid), b(s.ey), b(s.wts), b(s.shared), b(s.partial) }, .{ 1024, n, 1 }, group, false);
                    x.depend(&.{ s.resid, s.partial });
                    if (sioq_post_fast) {
                        const sq = &m.sioq.?;
                        if (x.on()) sq.moeNormalizeRot(x.e, s.resid, s.partial, w, s.x, sq.xrot_f32, n, c.eps);
                        x.depend(&.{ s.x, sq.xrot_f32 });
                        x.x_rot_ready = true;
                    } else {
                        x.own(.moe_normalize, .{ .eps = c.eps }, &.{ b(s.resid), b(s.partial), t(w), A, b(s.x) }, .{ 6144, n, 1 }, group, false);
                    }
                } else x.own(.moe_add_norm, .{ .rows = nr, .width = c.hidden, .heads = c.topk, .eps = c.eps }, &.{ b(s.resid), b(s.ey), b(s.wts), b(s.shared), t(w), A, b(s.x) }, .{ n, 1, 1 }, .{ norm_threads, 1, 1 }, true);
            } else x.glue(.moe_add, Args{ .rows = nr, .width = c.hidden, .heads = c.topk }, &.{ b(s.resid), b(s.ey), b(s.wts), b(s.shared), A }, .{ h, n, 1 }, .{ 256, 1, 1 }, false);
        },
    }
}

/// A chunk's routed experts by expert (each expert's weights read once): sorted, gate/up, SwiGLU, down back to s.ey.
fn sharedPacked(x: Enc, index: usize, tiles: B, input: B, sums: B, target: B, nrows: usize, w: wts.Linear) void {
    const glu = index == 0;
    const cols = if (glu) w.n / 2 else w.n;
    x.e.setPipeline(x.m.shared_pipes[index].?);
    x.e.setBuffer(input.buf, input.off, 0);
    x.e.setBuffer(tiles.buf, tiles.off, 1);
    x.e.setBuffer(sums.buf, sums.off, 4);
    x.e.setValue(affine_mm.Args{ .rows = @intCast(nrows), .n = @intCast(cols), .k = @intCast(w.k), .experts = 0 }, 5);
    x.e.setBuffer(target.buf, target.off, 6);
    x.e.setValue(no_limit, 7);
    const tile_cols = cols / @as(usize, if (glu) 32 else 64);
    x.e.dispatchGroups(mtl.Size.of((nrows + 31) / 32 * tile_cols, 1, 1), mtl.Size.of(128, 1, 1));
}

// Both immutable shared products fit in the unused gather scratch. Their
// temporary layout is private to this stream and lives through the down projection.
fn stageShared(x: Enc, w: wts.Linear, dest: B, glu: bool) void {
    const n = w.n / @as(usize, if (glu) 2 else 1);
    const split = if (glu) n * w.k else 0;
    std.debug.assert(dest.off + w.n * w.k / 4096 * 576 * 4 <= dest.buf.length());
    x.e.setPipeline(x.m.shared_pipes[2].?);
    x.e.setBuffer(w.w, w.w_off, 0);
    x.e.setBuffer(w.scales, w.s_off, 1);
    x.e.setBuffer(w.biases, w.b_off, 2);
    x.e.setBuffer(w.w, w.w_off + split / 2, 3);
    x.e.setBuffer(w.scales, w.s_off + split / 64 * 2, 4);
    x.e.setBuffer(w.biases, w.b_off + split / 64 * 2, 5);
    x.e.setBuffer(dest.buf, dest.off, 6);
    x.e.setValue([2]u32{ @intCast(w.k), @intFromBool(glu) }, 7);
    x.e.dispatchThreads(mtl.Size.of(w.n * w.k / 8, 1, 1), mtl.Size.of(256, 1, 1));
}

fn expertsByExpert(x: Enc, e: wts.Moe, n: usize, combine_shared: bool) !void {
    if (!x.on()) return;
    const c = &x.m.config;
    const s = x.s;
    const slots: u32 = @intCast(n * c.topk);
    const p = x.m.mm;
    const ex: u32 = c.experts;
    const grouped = if (x.prompt_experts == .sorted_fused and mm_groups.fits(mat(e.gate.one), mat(e.down.one))) x.m.prompt_groups else null;
    if (x.prompt_experts == .sorted_fused) {
        // The fused path leaves eg unused. Its first ex integers hold immutable counts.
        const shape = Args{ .rows = slots, .width = ex };
        if (ex == 256 and std.c.getenv("GLM_AX_PROMPT_ROUTE_BLOCKS") != null) {
            const blocks = (slots + 255) / 256;
            const counts = slots * @sizeOf(u32);
            const totals = counts + blocks * ex * @sizeOf(u32);
            std.debug.assert(totals + ex * @sizeOf(u32) <= s.eg.length());
            x.glue(.route_tile, shape, &.{ b(s.pick), A, b(s.eg), bo(s.eg, counts) }, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, true);
            x.glue(.route_prefix, shape, &.{ bo(s.eg, counts), A, bo(s.eg, totals) }, .{ ex, 1, 1 }, .{ 32, 1, 1 }, true);
            x.glue(.route_scatter, shape, &.{ b(s.pick), A, b(s.eg), bo(s.eg, counts), bo(s.eg, totals), b(s.offsets), b(s.order) }, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, true);
        } else {
            x.glue(.route_counts, shape, &.{ b(s.pick), A, b(s.eg) }, .{ ex, 1, 1 }, .{ 32, 1, 1 }, true);
            x.glue(.route_order, shape, &.{ b(s.pick), A, b(s.eg), b(s.offsets), b(s.order) }, .{ ex, 1, 1 }, .{ 32, 1, 1 }, true);
        }
    } else {
        x.glue(.sort, Args{ .rows = slots, .width = ex }, &.{ b(s.pick), A, b(s.offsets), b(s.order) }, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, true);
    }
    if (x.m.sioq) |*sq| {
        x.e.barrier();
        sq.moePrefill(x.e, e, s.x, s.offsets, s.order, s.ea, s.ey, n, ex, c.topk);
        return;
    }
    const schedule = grouped != null and packedPromptRows(s, n) and ex == 256 and c.topk == 8 and e.gate.one.n == 2048 and
        e.down.one.n == 6144 and x.m.prompt_scheduled[0] != null;
    if (schedule) {
        // jobs[0], jobs[2048], and jobs[8192] hold the 64-, 32-, and 128-row counts.
        const wide_limit = (slots + 63) / 64 + ex - 1;
        const narrow_limit = (slots + 31) / 32 + ex - 1;
        const seg128_limit = (slots + 127) / 128 + ex - 1;
        if (wide_limit >= 2048 or narrow_limit >= 6143 or 8193 + seg128_limit > s.partial.length() / 16)
            return error.RouteTileScratchTooSmall;
        if (x.layer_index == 3 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
            std.log.info("prompt_expert_tile_jobs rows={d} slots={d} reserved_bytes={d}", .{
                n, slots, @as(u32, if (std.c.getenv("GLM_AX_PROMPT_EXPERT_RESIDENCY") != null) 12288 else 0),
            });
        x.e.barrier();
        if (x.layer_index == 3 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null and std.c.getenv("GLM_AX_PROMPT_SHUFFLE_GLU") != null)
            std.log.info("prompt_shuffle_glu rows={d} gate_tile=32 down_tile=64 weight_lookahead=1 half_shuffle=1", .{n});
        x.e.setPipeline(x.m.prompt_scheduled[0].?);
        x.e.setBuffer(s.offsets, 0, 0);
        x.e.setBuffer(s.partial, 0, 1);
        x.e.setBuffer(s.eg, 0, 2);
        x.e.setValue(slots, 3);
        x.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }
    const stream_shared = combine_shared and schedule and x.m.shared_pipes[2] != null;
    const static_shared = stream_shared and e.shared_packed[0] != null and e.shared_packed[1] != null;
    const shared_gate_up_buf = if (static_shared) b(e.shared_packed[0].?) else b(s.xs);
    const shared_down = if (static_shared) b(e.shared_packed[1].?) else bo(s.xs, 16 * 1024 * 1024);
    if (stream_shared and !static_shared) {
        if (x.layer_index == 3 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
            std.log.info("prompt_stream_shared rows={d} intermediate={d}", .{ n, c.moe_inter });
        x.e.barrierBuffers(&.{s.xs});
        stageShared(x, e.shared.gate_up, b(s.xs), true);
        stageShared(x, e.shared.down, shared_down, false);
    }
    const jobs = if (schedule) b(s.partial) else b(s.offsets);
    const seg_use = schedule and x.prompt_experts != .control and x.m.prompt_seg_mode != 0 and grouped != null;
    const seg_use64 = seg_use and (x.m.prompt_seg_mode == 2 or (x.m.prompt_seg_mode == 1 and n <= 4096));
    if (x.prompt_experts != .control) {
        if (!seg_use or combine_shared) {
            affine_mm.rowSums(x.e, p, @intCast(e.gate.one.group), b(s.x), b(s.sums), @intCast(n), c.hidden);
        }
        x.e.barrier();
        if (grouped) |pipes| {
            var gate = mat(e.gate.one);
            var up = mat(e.up.one);
            if (seg_use) {
                const seg_pairs = e.pairs[0] != null and e.pairs[1] != null;
                if (seg_pairs) {
                    const gdict = e.pairs[0].?;
                    const udict = e.pairs[1].?;
                    gate.s = b(gdict.buffer);
                    gate.b = bo(gdict.buffer, gdict.table_offset);
                    up.s = b(udict.buffer);
                    up.b = bo(udict.buffer, udict.table_offset);
                }
                const seg_pipe = if (seg_use64) x.m.prompt_seg64[if (seg_pairs) 1 else 0].? else x.m.prompt_seg128[if (seg_pairs) 1 else 0].?;
                mm_groups.gatherGluScheduled(x.e, pipes, b(s.x), b(s.sums), gate, up, jobs, b(s.order), b(s.ea), slots, ex, c.topk, no_limit, .{ .pipe = seg_pipe, .args = s.eg, .offset = if (seg_use64) 60 else 36, .threads = if (seg_use64) 128 else 256 });
            } else {
                const glu_pairs = schedule and x.m.prompt_dictionary_glu != null and
                    e.pairs[0] != null and e.pairs[1] != null and e.prompt_params[0] != null and e.prompt_params[1] != null;
                if (glu_pairs) {
                    gate.s = b(e.pairs[0].?.buffer);
                    gate.b = b(e.prompt_params[0].?);
                    up.s = b(e.pairs[1].?.buffer);
                    up.b = b(e.prompt_params[1].?);
                }
                mm_groups.gatherGluScheduled(x.e, pipes, b(s.x), b(s.sums), gate, up, jobs, b(s.order), b(s.ea), slots, ex, c.topk, no_limit, if (schedule) .{ .pipe = if (glu_pairs) x.m.prompt_dictionary_glu.? else x.m.prompt_scheduled[1].?, .args = s.eg, .offset = 0 } else null);
            }
        } else affine_mm.gatherGlu(x.e, p, b(s.x), b(s.sums), mat(e.gate.one), mat(e.up.one), b(s.offsets), b(s.order), b(s.ea), slots, ex, c.topk, no_limit);
    } else {
        x.glue(.rows_by_order, Args{ .rows = slots, .width = c.hidden, .heads = c.topk }, &.{ b(s.x), b(s.order), A, b(s.xs) }, .{ c.hidden, slots, 1 }, .{ 256, 1, 1 }, false);
        x.e.barrier();
        affine_mm.rowSums(x.e, p, @intCast(e.gate.one.group), b(s.xs), b(s.sums), slots, c.hidden);
        x.e.barrier();
        affine_mm.gather(x.e, p, b(s.xs), b(s.sums), mat(e.gate.one), b(s.offsets), b(s.eg), slots, ex);
        affine_mm.gather(x.e, p, b(s.xs), b(s.sums), mat(e.up.one), b(s.offsets), b(s.eu), slots, ex);
        x.glue(.swiglu, Args{ .rows = slots, .width = c.moe_inter, .limit = no_limit }, &.{ b(s.eg), b(s.eu), A, b(s.ea) }, .{ c.moe_inter, slots, 1 }, .{ 256, 1, 1 }, false);
    }
    // The expert-sorted activations occupy the first slots rows. The shared
    // expert uses identity order and writes the following n rows, so its GLU
    // may execute beside the routed GLU and consume the same input sums.
    const shared_start = @as(usize, slots) * c.moe_inter;
    if (combine_shared) {
        var gate = mat(e.shared.gate_up);
        gate.n = c.moe_inter;
        var up = gate;
        up.w.off += @as(usize, gate.n) * gate.k / 2;
        up.s.off += @as(usize, gate.n) * (gate.k / 64) * 2;
        up.b.off += @as(usize, gate.n) * (gate.k / 64) * 2;
        std.debug.assert(shared_start * 2 + n * c.moe_inter * 2 <= s.ea.length());
        if (stream_shared) sharedPacked(x, 0, shared_gate_up_buf, b(s.x), b(s.sums), bo(s.ea, shared_start * 2), n, e.shared.gate_up) else mm_groups.gatherGlu(x.e, grouped.?, b(s.x), b(s.sums), gate, up, b(s.identity_rows), b(s.identity_rows), bo(s.ea, shared_start * 2), @intCast(n), 1, 1, no_limit);
    }
    x.e.barrier();
    if (seg_use) {
        if (combine_shared) {
            affine_mm.rowSums(x.e, p, @intCast(e.down.one.group), bo(s.ea, shared_start * 2), bo(s.sums, shared_start / 64 * 4), @intCast(n), c.moe_inter);
            x.e.barrier();
        }
        var down = mat(e.down.one);
        const seg_down_pairs = e.pairs[2] != null;
        if (seg_down_pairs) {
            const dict = e.pairs[2].?;
            down.s = b(dict.buffer);
            down.b = bo(dict.buffer, dict.table_offset);
        }
        const seg_dpipe = if (seg_use64) x.m.prompt_seg64[if (seg_down_pairs) 3 else 2].? else x.m.prompt_seg128[if (seg_down_pairs) 3 else 2].?;
        mm_groups.gatherToScheduled(x.e, grouped.?, b(s.ea), b(s.sums), down, jobs, b(s.ey), b(s.order), slots, ex, .{ .pipe = seg_dpipe, .args = s.eg, .offset = if (seg_use64) 12 else 48, .threads = if (seg_use64) 128 else 256 });
    } else {
        affine_mm.rowSums(x.e, p, @intCast(e.down.one.group), b(s.ea), b(s.sums), slots + if (combine_shared) @as(u32, @intCast(n)) else 0, c.moe_inter);
        x.e.barrier();
        if (grouped) |pipes| {
            var down = mat(e.down.one);
            const pairs = schedule and x.m.prompt_dictionary_down != null and e.pairs[2] != null;
            if (pairs) {
                const dict = e.pairs[2].?;
                down.s = b(dict.buffer);
                down.b = if (e.prompt_params[2]) |table| b(table) else bo(dict.buffer, dict.table_offset);
                if (e.prompt_params[2] != null and x.layer_index == 3 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
                    std.log.info("prompt_wide_down rows={d} threads=256 entries={d}", .{ n, dict.count });
                if (x.layer_index == 3 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
                    std.log.info("prompt_dictionary_down rows={d} entries={d}", .{ n, dict.count });
            }
            mm_groups.gatherToScheduled(x.e, pipes, b(s.ea), b(s.sums), down, jobs, b(s.ey), b(s.order), slots, ex, if (schedule) .{ .pipe = if (pairs) x.m.prompt_dictionary_down.? else x.m.prompt_scheduled[2].?, .args = s.eg, .offset = if (pairs and e.prompt_params[2] != null) 24 else 12, .threads = if (pairs and e.prompt_params[2] != null) 256 else 128 } else null);
        } else affine_mm.gatherTo(x.e, p, b(s.ea), b(s.sums), mat(e.down.one), b(s.offsets), b(s.ey), b(s.order), slots, ex);
    }
    if (combine_shared) {
        if (stream_shared) sharedPacked(x, 1, shared_down, bo(s.ea, shared_start * 2), bo(s.sums, shared_start / 64 * 4), b(s.shared), n, e.shared.down) else mm_groups.gatherTo(x.e, grouped.?, bo(s.ea, shared_start * 2), bo(s.sums, shared_start / 64 * 4), mat(e.shared.down), b(s.identity_rows), b(s.shared), b(s.identity_rows), @intCast(n), 1);
    }
}

/// gate and up from s.x, SwiGLU, down into `out`.
fn mlp(x: Enc, w: wts.Mlp, s: *st.Scratch, out: mtl.Buffer, n: usize, inter: u32, pre_rotated: bool) !void {
    if (pre_rotated) {
        if (x.on()) x.m.sioq.?.projectPreRotated(x.e, w.gate_up, s.gate, 0, n);
    } else {
        try x.project(w.gate_up, s.x, 0, s.gate, 0, n);
    }
    if (x.m.sioq) |*sq| {
        if (n <= st.window_rows and x.only == null) {
            x.depend(&.{s.gate});
            if (x.on()) sq.swigluRotAlt(x.e, s.gate, w.down, n);
            x.depend(&.{sq.xrot_alt});
            if (x.on()) sq.projectPreRotatedAlt(x.e, w.down, out, 0, n);
            return;
        }
    }
    x.own(.swiglu, .{ .rows = @intCast(n), .width = inter }, &.{ b(s.gate), A, b(s.act) }, .{ inter, n, 1 }, .{ 256, 1, 1 }, false);
    try x.project(w.down, s.act, 0, out, 0, n);
}

fn emitAbsorb(x: *Enc, we: wts.Linear, n: usize, nh: usize, qk: usize, qw: usize) void {
    const m = x.m;
    const s = x.s;
    if (m.sioq) |*sq| {
        if (x.on()) {
            sq.heads(x.e, we, s.q, qk, s.qlat, qw, n, nh);
            x.beside();
            const rga = GArgs{ .rows = @intCast(n), .heads = @intCast(nh), .width = @intCast(we.k), .stride = @intCast(we.n), .in_stride = @intCast(qk), .score_stride = @intCast(qw) };
            x.own(.qrope, rga, &.{ b(s.q), b(s.rowtab), b(m.inv), A, b(s.qlat) }, .{ nh * m.config.rope / 2, n, 1 }, .{ 256, 1, 1 }, false);
        }
        return;
    }
    if (x.on()) {
        const geom = if (we.bits == 4 and we.group == 64 and nh == 64 and we.n == 512 and we.k == 192 and qk == 256 and qw == 576 and (n <= 4 or (m.wide_stages & 2 != 0 and n <= 8))) m.head_geometry else 0;
        const cols = geomColumns(geom);
        x.e.setPipeline(if (geom > 0) m.head_kernels[3 + std.math.log2_int(usize, cols)].? else m.kernel(.absorb));
        x.e.setBuffer(s.q, 0, 0);
        x.e.setBuffer(we.w, we.w_off, 1);
        x.e.setBuffer(we.scales, we.s_off, 2);
        x.e.setBuffer(we.biases, we.b_off, 3);
        x.e.setValue(GArgs{ .rows = @intCast(n), .heads = @intCast(nh), .width = @intCast(we.k), .stride = @intCast(we.n), .in_stride = @intCast(qk), .score_stride = @intCast(qw) }, 4);
        x.e.setBuffer(s.qlat, 0, 5);
        x.e.setBuffer(s.rowtab, 0, 6);
        x.e.setBuffer(m.inv, 0, 7);
        x.e.dispatchGroups(mtl.Size.of(we.n / (4 * cols) + 1, nh, if (geom > 4) n else 1), mtl.Size.of(128, 1, 1));
    }
}

// Rows of the M5 Ultra schedule cover the query, index query, stacked input,
// shared gate/up, and shared down projections. Columns are verifier widths 1–4.
fn denseFamily(w: wts.Linear) ?usize {
    if (w.k == 2048) return switch (w.n) {
        16384 => 0,
        4096 => 1,
        6144 => 4,
        else => null,
    };
    if (w.k == 6144) return switch (w.n) {
        2624, 2816 => 2,
        4096 => 3,
        else => null,
    };
    return null;
}

fn geomColumns(geom: usize) usize {
    return switch (geom) {
        2, 6 => 2,
        4, 8 => 4,
        else => 1,
    };
}

/// Original stacked projection and fused cache writes, shared by target and prompt MTP.
fn attentionInputs(x: *Enc, cache: *st.Cache, w: wts.Attention, i: usize, input_rows: usize) !GArgs {
    const m = x.m;
    const s = x.s;
    const c = &m.config;
    const qk = c.qHead();
    const keys = bo(cache.kv, cache.keys(i));
    try x.mark(.proj_x);
    // q_a, kv_a and a full layer's wk and weights_proj in one product: a row of px columns
    const use_pre_rot = x.x_rot_ready and m.sioq != null and input_rows <= st.window_rows and x.only == null and !x.mtp_last_only;
    x.x_rot_ready = false;
    if (use_pre_rot) {
        if (x.on()) m.sioq.?.projectPreRotated(x.e, w.x, s.qa, 0, input_rows);
    } else {
        try x.project(w.x, s.x, 0, s.qa, 0, input_rows);
    }
    const px: usize = std.mem.alignForward(usize, w.x.n, if (input_rows > st.window_rows) 64 else 1);
    const ga = GArgs{ .rows = @intCast(input_rows), .heads = c.heads, .in_stride = @intCast(px), .eps = mla_eps, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(qk))), .score_stride = @intCast(s.capacity), .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
    try x.mark(.prep);
    const sioq_prep_rot = m.sioq != null and input_rows <= st.window_rows and !x.mtp_last_only and x.only == null;
    if (sioq_prep_rot) {
        if (x.on()) m.sioq.?.prepRot(x.e, s.qa, wts.kv_col * 2, w.q_norm, w.kv_norm, m.inv, s.rowtab, s.qr, keys.buf, keys.off, input_rows, px, mla_eps);
    } else {
        x.own(.prep, ga, &.{ b(s.qa), bo(s.qa, wts.kv_col * 2), t(w.q_norm), t(w.kv_norm), b(m.inv), b(s.rowtab), A, b(s.qr), keys }, .{ input_rows, 1, 1 }, .{ 256, 1, 1 }, true);
    }
    if (w.indexer != null) x.beside();
    if (w.indexer) |ix| x.own(.index_key, ga, &.{ bo(s.qa, wts.wk_col * 2), t(ix.k_norm), t(ix.k_bias), b(m.inv), b(s.rowtab), A, bo(cache.index, cache.indexKeys(i)) }, .{ input_rows, 1, 1 }, .{ 32, 1, 1 }, true);
    return ga;
}

/// MLA of the normed rows s.x into s.y: keys into the layer's cache, a full layer's key lists, attention in latent
/// space over each row's list, the per-head output maps and o_proj.
fn attention(x: *Enc, cache: *st.Cache, w: wts.Attention, i: usize, first_pos: usize, input_rows: usize) !void {
    const m = x.m;
    const s = x.s;
    const c = &m.config;

    const nh: usize = c.heads;
    const qk: usize = c.qHead();
    const rt = @sizeOf(st.Row);
    const keys = bo(cache.kv, cache.keys(i));
    var ga = try attentionInputs(x, cache, w, i, input_rows);
    const px: usize = ga.in_stride;
    // Every confirmed row needs its MTP cache keys. Only the final query produces a draft.
    const offset = if (x.mtp_last_only and w.indexer != null) input_rows - 1 else 0;
    const n = input_rows - offset;
    const nr: u32 = @intCast(n);
    const start = first_pos + offset;
    ga.rows = nr;
    if (offset != 0) {
        std.mem.swap(mtl.Buffer, &s.rowtab, &s.draft_tail_row);
        fillRowTable(s.rowtab, c.i_topk, start, 1);
    }
    defer if (offset != 0) {
        std.mem.swap(mtl.Buffer, &s.rowtab, &s.draft_tail_row);
    };
    try x.mark(.proj_q);
    if (m.sioq != null and input_rows <= st.window_rows and !x.mtp_last_only and x.only == null) {
        // prepRot already computed HWIDE-2048(s.qr -> sq.xrot_f32)! Zero act_rot & zero barrier for BOTH q_b and ix.wq_b!
        if (x.on()) m.sioq.?.projectPreRotated(x.e, w.q_b, s.q, 0, n);
    } else {
        try x.project(w.q_b, s.qr, offset * c.q_lora * 2, s.q, 0, n);
    }
    // decode rows only: overlap indexer wq_b beside q_b (SiOQ uses separate xrot_alt buffer!)
    if (w.indexer != null and n <= st.window_rows) x.beside();
    // Causal lists are implicit until the first score block reaches top-k.
    // Retain all cache keys and use the identical bulk matmul on live queries.
    const bulk_shapes = std.c.getenv("GLM_AX_HISTORY_BULK_SHAPES") != null;
    const trimmed = (n == 4094 or (n > c.i_topk and (partialPromptRows(s, n) or (bulk_shapes and packedPromptRows(s, n))))) and start == 0 and c.i_topk == 2048 and
        w.indexer != null and std.c.getenv("GLM_AX_PROMPT_INDEX_SUFFIX") != null;
    const skip: usize = if (trimmed) (c.i_topk / st.score_rows) * st.score_rows else 0;
    if (w.indexer) |ix| {
        if (trimmed) {
            if (m.sioq != null) {
                try x.project(ix.wq_b, s.qr, skip * ix.wq_b.k * 2, s.iq, skip * ix.wq_b.n * 2, n - skip);
            } else {
                std.debug.assert(w.q_b.group == ix.wq_b.group and w.q_b.k == ix.wq_b.k);
                if (x.on()) x.bulkProjection(ix.wq_b, bo(s.qr, skip * ix.wq_b.k * 2), bo(s.sums, skip * (ix.wq_b.k / ix.wq_b.group) * 4), bo(s.iq, skip * ix.wq_b.n * 2), n - skip);
            }
        } else if (m.sioq != null and n <= st.window_rows) {
            // w.q_b already rotated s.qr (k=2048, rw=2048) into xrot_f32 and barriered on it — reuse directly!
            if (x.on()) m.sioq.?.projectPreRotated(x.e, ix.wq_b, s.iq, 0, n);
        } else try x.project(ix.wq_b, s.qr, offset * c.q_lora * 2, s.iq, 0, n);
    }
    const qw: usize = c.kv_lora + c.rope; // a head's query row: its latent query, then its roped 64
    // decode rows: embed_q and the rope in one launch (gx_absorb), unless GLM_AX_UNFUSED
    const fuse = n <= st.window_rows and std.c.getenv("GLM_AX_UNFUSED") == null;
    const fuse_unembed = m.sioq == null and fuse and (std.c.getenv("GLM_AX_FUSE_UNEMBED") != null or (m.combine_tile != 0 and n <= 4));
    // A full indexer's score and top-k do not consume qlat. Absorb reads the
    // already projected q and row positions. The next attention dispatch joins both.
    const overlap = if (fuse and (n <= 4 or (m.wide_stages & 2 != 0 and n <= 8)) and start >= c.i_topk and w.indexer != null and x.prof == null and x.layer_timing == null and x.only == null and x.expert_mode == .stock) m.index_overlap else 0;
    if (w.indexer != null) {
        try x.mark(.index);
        const decode_batch = m.decode_filter[0] != null and n <= 8 and start >= 16384 and c.i_topk == 2048;
        const matrix_tile = !decode_batch and m.index_head_tiles != null and n <= 8 and start >= 16384;
        const head_tile = !decode_batch and !matrix_tile and n <= st.window_rows and m.index_heads != null and start >= m.index_heads_from;
        const q_stride = c.i_heads * (c.i_dim + @as(u32, if (head_tile and m.index_residual) 64 else 0));
        const iq_row: usize = @as(usize, q_stride) * 2;
        var rope_args = ga;
        rope_args.stride = q_stride;
        const nax = (n > st.window_rows or head_tile or matrix_tile or decode_batch) and start + n > c.i_topk;
        rope_args.rows = @intCast(n - skip);
        if (nax) x.own(.index_qrope, rope_args, &.{ bo(s.iq, skip * iq_row), bo(s.rowtab, skip * rt), b(m.inv), A, bo(s.iqr, skip * iq_row) }, .{ c.i_heads * 64, n - skip, 1 }, .{ 256, 1, 1 }, false);
        // Score storage is dead before the target sparse attention starts.
        // A full panel lets all query tiles share one indexed-score dispatch.
        const panel_pitch = std.mem.alignForward(usize, start + n, 64);
        const history_panel = n > st.window_rows and c.i_topk == 2048 and
            std.c.getenv("GLM_AX_HISTORY_INDEX_PANEL") != null and (trimmed or start + n > c.i_topk);
        const first_panel = !history_panel and trimmed and
            std.c.getenv("GLM_AX_PROMPT_INDEX_PANEL") != null and
            s.partial.length() / (panel_pitch * 4) >= c.i_topk;
        const scores = if (first_panel) s.partial else s.score;
        const panel = history_panel or first_panel;
        // A power-of-two panel keeps the first implicit 2,048 keys on a tile boundary.
        const span: usize = if (panel) std.math.floorPowerOfTwo(usize, @min(@as(usize, c.i_topk), scores.length() / (panel_pitch * 4))) else st.score_rows;
        const pitch: usize = if (panel) panel_pitch else s.capacity;
        if (panel and i == 0 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
            std.log.info("prompt_index_panel rows={d} first_scored={d}", .{ n, skip });
        if (panel) std.debug.assert(scores.length() >= span * pitch * 4);
        var r0: usize = 0;
        while (r0 < n) : (r0 += span) {
            const blk: usize = @min(span, n - r0);
            const last = start + r0 + blk - 1;
            var a = ga;
            a.rows = @intCast(blk);
            a.score_stride = @intCast(pitch);
            if (history_panel and nax and m.filter[0] != null and start + r0 >= m.filter_from) {
                if (FilterPlan.init(start + r0, blk, pitch, s.partial.length(), m.filter_audit and i == 6)) |plan| {
                    const score = ScoreArgs{ .p0 = plan.p0, .q_stride = q_stride, .w_stride = @intCast(px), .s_stride = plan.pitch, .rows = plan.rows, .wscale = ga.head_scale * ga.key_scale };
                    x.filterPanel(.{ bo(s.iqr, r0 * iq_row), bo(s.qa, ((r0 + offset) * px + wts.wp_col) * 2), bo(cache.index, cache.indexKeys(i)) }, scores, bo(s.rowtab, r0 * rt), score, a, plan);
                    continue;
                }
            }
            if (decode_batch and m.filter[1] != null and start + r0 >= 32768) {
                const decode_pitch = std.mem.alignForward(usize, start + n, 64);
                if (blk * decode_pitch * 4 <= scores.length()) {
                    if (FilterPlan.init(start + r0, blk, decode_pitch, s.partial.length(), false)) |plan| {
                        var da = a;
                        da.score_stride = @intCast(decode_pitch);
                        const score = ScoreArgs{ .p0 = plan.p0, .q_stride = q_stride, .w_stride = @intCast(px), .s_stride = plan.pitch, .rows = plan.rows, .wscale = ga.head_scale * ga.key_scale };
                        x.decodeFilterPanel(.{ bo(s.iqr, r0 * iq_row), bo(s.qa, ((r0 + offset) * px + wts.wp_col) * 2), bo(cache.index, cache.indexKeys(i)) }, scores, bo(s.rowtab, r0 * rt), score, da, plan, overlap >= 2, w.embed_q, nh, qk, qw);
                        continue;
                    }
                }
            }
            // a threadgroup scores 256 keys: every key to the block's last position
            if (last >= c.i_topk and nax) {
                if (x.on()) {
                    x.e.setPipeline(if (decode_batch) m.decode_filter[0].? else if (matrix_tile) m.index_head_tiles.? else if (head_tile) m.index_heads.? else m.index_nax);
                    x.e.setBuffer(s.iqr, r0 * iq_row, 0);
                    x.e.setBuffer(s.qa, ((r0 + offset) * px + wts.wp_col) * 2, 1);
                    x.e.setBuffer(cache.index, cache.indexKeys(i), 2);
                    x.e.setBuffer(scores, 0, 3);
                    x.e.setValue(ScoreArgs{ .p0 = @intCast(start + r0), .q_stride = q_stride, .w_stride = @intCast(px), .s_stride = @intCast(pitch), .rows = @intCast(blk), .wscale = ga.head_scale * ga.key_scale }, 4);
                    // 4 simdgroups: 64 rows a threadgroup, the block's rows in one row tile
                    if (decode_batch) {
                        x.e.dispatchGroups(mtl.Size.of(last / 64 + 1, 1, 1), mtl.Size.of(64, 1, 1));
                    } else if (matrix_tile and m.index_head_tiles_v2) {
                        x.e.dispatchGroups(mtl.Size.of(last / 64 + 1, 1, 1), mtl.Size.of(128, 1, 1));
                    } else if (matrix_tile) {
                        x.e.dispatchGroups(mtl.Size.of(last / 128 + 1, blk, 1), mtl.Size.of(128, 1, 1));
                    } else if (head_tile) {
                        x.e.dispatchGroups(mtl.Size.of(last / 32 + 1, blk, 1), mtl.Size.of(64, 1, 1));
                    } else x.e.dispatchGroups(mtl.Size.of(last / 64 + 1, (blk + 63) / 64, 1), mtl.Size.of(128, 1, 1));
                }
            } else if (last >= c.i_topk) x.own(.index_scores, a, &.{ bo(s.iq, r0 * iq_row), bo(s.qa, ((r0 + offset) * px + wts.wp_col) * 2), bo(cache.index, cache.indexKeys(i)), bo(s.rowtab, r0 * rt), A, b(scores), b(m.inv) }, .{ last / 256 + 1, blk, 1 }, .{ 128, 1, 1 }, true);
            if (overlap >= 2) {
                x.beside();
                emitAbsorb(x, w.embed_q, n, nh, qk, qw);
                if (overlap == 3) {
                    x.e.barrierBuffers(&.{s.score});
                    x.beside();
                }
            }
            const topk: Own = if (panel) .index_both_scans else if (n > 4 and (m.wide_stages & 2 == 0 or n > 8)) .index_topk else switch (m.index_scan) {
                1 => .index_select_scan,
                2 => .index_write_scan,
                3 => .index_both_scans,
                else => .index_topk,
            };
            const tiles = last / 4096 + 1;
            const use_radix = ((n > st.window_rows and std.c.getenv("GLM_AX_RADIX_PREFILL") != null and
                start + r0 >= 32768 and !first_panel) or
                (n <= st.window_rows and std.c.getenv("GLM_AX_RADIX_TOPK") != null and last >= 32768)) and
                tiles <= 512 and blk <= s.partial.length() / (tiles * 256 * 4) and blk <= s.pick.length() / 8;
            if (use_radix) {
                var ra = a;
                ra.pad0 = @intCast(tiles);
                const buffers: []const B = &.{ b(scores), bo(s.rowtab, r0 * rt), A, b(s.pick), b(s.partial), b(s.keys) };
                for (0..4) |pass| {
                    ra.pad1 = @intCast(pass);
                    x.own(.radix_hist, ra, buffers, .{ tiles, blk, 1 }, .{ 256, 1, 1 }, true);
                    x.own(.radix_choose, ra, buffers, .{ blk, 1, 1 }, .{ 256, 1, 1 }, true);
                }
                x.own(.radix_counts, ra, buffers, .{ tiles, blk, 1 }, .{ 256, 1, 1 }, true);
                x.own(.radix_offsets, ra, buffers, .{ blk, 1, 1 }, .{ 256, 1, 1 }, true);
                x.own(.radix_write, ra, buffers, .{ tiles, blk, 1 }, .{ 256, 1, 1 }, true);
            } else x.own(topk, a, &.{ b(scores), bo(s.rowtab, r0 * rt), A, b(s.keys) }, .{ blk, 1, 1 }, .{ 1024, 1, 1 }, true);
        }
    }
    // each head's latent query (embed_q of its 192 nope dims) and its roped 64
    try x.mark(.absorb);
    if (fuse) {
        if (overlap == 1) x.beside();
        if (overlap <= 1) emitAbsorb(x, w.embed_q, n, nh, qk, qw);
    } else {
        _ = x.heads(w.embed_q, s.q, qk, s.qlat, qw, n, nh, false);
        x.beside();
        x.own(.qrope, ga, &.{ b(s.q), b(s.rowtab), b(m.inv), A, b(s.qlat) }, .{ nh * c.rope / 2, n, 1 }, .{ 256, 1, 1 }, false);
    }
    try x.mark(.attend);
    var sums_ready = false;
    // A 4,094-row chunk can follow a full chunk when a final two-row reply marker splits an 8K prompt.
    const bulk_history = n == 4096 or n == 8192 or partialPromptRows(s, n) or (bulk_shapes and n == 4094);
    if (n > st.window_rows) {
        if (m.prompt_fused_mla != null and nh == 64 and c.i_topk == 2048 and c.kv_lora == 512 and c.rope == 64) {
            if (x.on()) {
                x.e.setPipeline(m.prompt_fused_mla.?);
                x.e.setBuffer(s.qlat, 0, 0);
                x.e.setBuffer(keys.buf, keys.off, 1);
                x.e.setBuffer(s.keys, 0, 2);
                x.e.setValue(ga.scale, 3);
                x.e.setValue([4]i32{ @intCast(c.i_topk), @intCast(start + n), @intCast(start), 0 }, 4);
                x.e.setBuffer(s.olat, 0, 5);
                x.e.setBuffer(s.sums, 0, 6);
                x.e.dispatchGroups(mtl.Size.of(n, nh / 32, 1), mtl.Size.of(256, 1, 1));
                sums_ready = true;
            }
        } else {
            // a prompt chunk: each row's listed keys on the tensor units, 16 heads a threadgroup (glm_ax_sparse.metal)
            const history_split = bulk_history and m.prompt_value_sums and std.c.getenv("GLM_AX_PROMPT_HISTORY_SPLIT") != null;
            const split = m.prompt_split[0] != null and ((start == 0 and n == 4094) or history_split) and nh == 64 and c.i_topk == 2048;
            // The top-k list and its exact rank map survive through the layers sharing this indexer.
            const neighbor = split and m.neighbor[0] != null and start + n <= 65536;
            if (neighbor and w.indexer != null and x.on()) {
                x.e.setPipeline(m.neighbor[0].?);
                x.e.setBuffer(s.keys, 0, 0);
                x.e.setBuffer(s.neighbor_counts, 0, 1);
                x.e.setBuffer(s.neighbor_ids, 0, 2);
                x.e.setBuffer(s.neighbor_ranks, 0, 3);
                x.e.setValue([2]u32{ @intCast(n), @intCast(start) }, 4);
                x.e.dispatchGroups(mtl.Size.of((n + 15) / 16, 1, 1), mtl.Size.of(256, 1, 1));
            }
            const configured_stripe = if (split) st.promptStripe() else 0;
            const stripe = if (configured_stripe == 0) n else @min(n, configured_stripe);
            var first: usize = 0;
            while (first < n) : (first += stripe) {
                const stripe_rows = @min(stripe, n - first);
                const pos = start + first;
                if (neighbor and x.on()) {
                    x.e.setPipeline(m.neighbor[1].?);
                    x.e.setBuffer(keys.buf, keys.off, 0);
                    x.e.setBuffer(s.neighbor_counts, first / 16 * 4, 1);
                    x.e.setBuffer(s.neighbor_ids, first / 16 * 4096 * 4, 2);
                    x.e.setBuffer(s.neighbor_kv, 0, 3);
                    x.e.dispatchGroups(mtl.Size.of(4096 / 4, (stripe_rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                }
                if (split and x.on()) {
                    std.debug.assert(s.partial.length() >= stripe_rows * nh * c.i_topk * 4);
                    x.e.setPipeline(if (neighbor) m.neighbor[2].? else m.prompt_split[0].?);
                    if (neighbor) {
                        x.e.setBuffer(s.neighbor_kv, 0, 6);
                        x.e.setBuffer(s.neighbor_counts, first / 16 * 4, 7);
                        x.e.setBuffer(s.neighbor_ranks, first * c.i_topk * 4, 8);
                    }
                    x.e.setBuffer(s.qlat, first * nh * qw * 2, 0);
                    x.e.setBuffer(keys.buf, keys.off, 1);
                    x.e.setBuffer(s.keys, first * c.i_topk * 4, 2);
                    x.e.setValue(ga.scale, 3);
                    x.e.setBuffer(s.partial, 0, 4);
                    x.e.setValue(@as(u32, @intCast(pos + stripe_rows)), 5);
                    x.e.dispatchGroups(mtl.Size.of(16, 4, stripe_rows), mtl.Size.of(128, 1, 1));
                }
                if (x.on()) {
                    x.e.setPipeline(if (neighbor) m.neighbor[3].? else if (split) m.prompt_split[1].? else m.sparse_nax);
                    if (neighbor) {
                        x.e.setBuffer(s.neighbor_kv, 0, 8);
                        x.e.setBuffer(s.neighbor_counts, first / 16 * 4, 9);
                        x.e.setBuffer(s.neighbor_ranks, first * c.i_topk * 4, 10);
                    }
                    if (split) x.e.setBuffer(s.partial, 0, 6);
                    if (split and m.prompt_value_sums) {
                        x.e.setBuffer(s.sums, first * nh * (c.kv_lora / 64) * 4, 7);
                        sums_ready = true;
                        if (first == 0 and i == 3 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null)
                            std.log.info("prompt_value_sums rows={d} heads={d} groups={d} stripe={d}", .{ n, nh, c.kv_lora / 64, stripe });
                    }
                    x.e.setBuffer(s.qlat, first * nh * qw * 2, 0);
                    x.e.setBuffer(keys.buf, keys.off, 1);
                    x.e.setBuffer(s.keys, first * c.i_topk * 4, 2);
                    x.e.setValue(ga.scale, 3);
                    x.e.setValue([4]i32{ @intCast(c.i_topk), @intCast(pos + stripe_rows), @intCast(pos), 0 }, 4);
                    x.e.setBuffer(s.olat, first * nh * c.kv_lora * 2, 5);
                    x.e.dispatchGroups(mtl.Size.of(nh / 16, stripe_rows, 1), mtl.Size.of(if (split and m.prompt_value_tiles) 256 else 128, 1, 1));
                }
            }
        }
    } else if (std.c.getenv("GLM_AX_OLD_ATTN") == null) {
        // decode rows: each row's key list in attn_blocks blocks on the tensor units, then the blocks merged
        const width: usize = @min(c.i_topk, start + n); // the longest list a row of the window has
        const splits: usize = if (!m.tune_sparse) st.attn_blocks else if (n == 1) 32 else if (n >= 5) 8 else 16;
        const span: usize = @max(32, std.mem.alignForward(usize, (width + splits - 1) / splits, 32));
        const blocks: usize = (width + span - 1) / span;
        // With a full causal list every one of the 2048 indices is valid.
        const full_list = n <= 4 and start >= 2048 and c.i_topk == 2048 and nh == 64;
        const packed_probs = m.value_simds >= 10;
        const value_simds = if (!full_list or (m.value_four_only and n != 4)) 0 else if (!packed_probs) m.value_simds else if (span == 64 or span == 128) m.value_simds - 10 else 0;
        const producer: usize = if (packed_probs) 4 else 0;
        const wide_bank = m.wide_stages & 2 != 0 and n >= 5 and n <= 8 and start >= 2048 and c.i_topk == 2048 and nh == 64 and m.head_bank == 4;
        const bank = if ((full_list or wide_bank) and value_simds == 0) m.head_bank else 0;
        if (value_simds != 0 and x.on()) {
            std.debug.assert(n * 4 * 64 * 32 * @as(usize, if (packed_probs) 22 else 16) * 4 <= s.partial.length());
            x.e.setPipeline(m.score_value_kernels[producer].?);
            x.e.setBuffer(s.qlat, 0, 0);
            x.e.setBuffer(keys.buf, keys.off, 1);
            x.e.setBuffer(s.keys, 0, 2);
            x.e.setValue(ga.scale, 3);
            x.e.setBuffer(s.partial, 0, 4);
            x.e.setValue(@as(u32, @intCast(span / 32)), 5);
            x.e.dispatchGroups(mtl.Size.of(16, 4, n), mtl.Size.of(128, 1, 1));
        }
        const gathered = bank == 2 or bank == 3 or bank == 6;
        const tiles: usize = if (bank == 1 or bank == 3 or bank == 5) 2 else 1;
        const transpose = bank >= 4;
        if (gathered and x.on()) {
            std.debug.assert(n * 2048 * 576 * 2 <= s.partial.length());
            x.e.setPipeline(m.bank_kernels[0].?);
            x.e.setBuffer(keys.buf, keys.off, 0);
            x.e.setBuffer(s.keys, 0, 1);
            x.e.setBuffer(s.partial, 0, 2);
            x.e.dispatchThreads(mtl.Size.of(2048 * 144, n, 1), mtl.Size.of(256, 1, 1));
        }
        if (x.on()) {
            const value_id: usize = switch (value_simds) {
                1 => 1,
                2 => 2,
                4 => 3,
                else => 0,
            };
            x.e.setPipeline(if (value_simds != 0) m.score_value_kernels[producer + value_id].? else if (bank != 0) m.bank_kernels[bank].? else if (m.sparse_local != 0 and n <= 4) m.local_splits[m.sparse_local - 1].? else m.sparse_split);
            x.e.setBuffer(s.qlat, 0, 0);
            x.e.setBuffer(if (gathered) s.partial else keys.buf, if (gathered) 0 else keys.off, 1);
            x.e.setBuffer(s.keys, 0, 2);
            x.e.setValue(ga.scale, 3);
            x.e.setValue([4]i32{ @intCast(c.i_topk), @intCast(start + n), @intCast(span), @intCast(start) }, 4);
            x.e.setBuffer(s.po, 0, 5);
            x.e.setBuffer(s.pm, 0, 6);
            x.e.setBuffer(s.pl, 0, 7);
            if (value_simds != 0) x.e.setBuffer(s.partial, 0, 8);
            const heads = if (value_simds != 0) nh / (4 * value_simds) else nh / (16 * tiles);
            const threads = if (value_simds != 0) 32 * value_simds else 128 * tiles;
            x.e.dispatchGroups(mtl.Size.of(if (transpose) blocks else heads, if (transpose) heads else blocks, n), mtl.Size.of(threads, 1, 1));
        }
        if (fuse_unembed) {
            // the blocks merged and each head's unembed in one launch (gx_combine_unembed): s.o directly. Opt-in
            // (GLM_AX_FUSE_UNEMBED=1): bit-identical but ~0.5 ms a step slower, 64 threadgroups a row too few
            const wu = w.unembed;
            const tile: usize = if (m.combine_tile != 0) @min(m.combine_tile, wu.n) else wu.n;
            if (x.on()) {
                x.e.setPipeline(m.combine_unembed);
                x.e.setBuffer(s.po, 0, 0);
                x.e.setBuffer(s.pm, 0, 1);
                x.e.setBuffer(s.pl, 0, 2);
                x.e.setValue([4]i32{ @intCast(blocks), @intCast(wu.n), @intCast(tile), 0 }, 3);
                x.e.setBuffer(wu.w, wu.w_off, 4);
                x.e.setBuffer(wu.scales, wu.s_off, 5);
                x.e.setBuffer(wu.biases, wu.b_off, 6);
                x.e.setBuffer(s.o, 0, 7);
                x.e.dispatchGroups(mtl.Size.of(nh, n, (wu.n + tile - 1) / tile), mtl.Size.of(256, 1, 1));
            }
        } else if (x.on()) {
            x.e.setPipeline(m.sparse_combine);
            x.e.setBuffer(s.po, 0, 0);
            x.e.setBuffer(s.pm, 0, 1);
            x.e.setBuffer(s.pl, 0, 2);
            x.e.setValue(@as(i32, @intCast(blocks)), 3);
            x.e.setBuffer(s.olat, 0, 4);
            x.e.dispatchGroups(mtl.Size.of(nh, n, 1), mtl.Size.of(128, 1, 1));
        }
    } else {
        var r0: usize = 0;
        while (r0 < n) : (r0 += st.attend_rows) {
            const blk: usize = @min(st.attend_rows, n - r0);
            var a = ga;
            a.rows = @intCast(blk);
            x.own(.attend, a, &.{ bo(s.qlat, r0 * nh * qw * 2), b(s.qlat), bo(s.rowtab, r0 * rt), b(s.keys), keys, A, b(s.partial) }, .{ (nh + 3) / 4, 16, blk }, .{ 128, 1, 1 }, true);
            x.own(.merge, a, &.{ b(s.partial), bo(s.rowtab, r0 * rt), A, bo(s.olat, r0 * nh * c.kv_lora * 2) }, .{ nh, blk, 1 }, .{ 256, 1, 1 }, true);
        }
    }
    try x.mark(.unembed);
    const fused_unembed = fuse_unembed and std.c.getenv("GLM_AX_OLD_ATTN") == null;
    const output_sums = !fused_unembed and x.heads(w.unembed, s.olat, c.kv_lora, s.o, c.v_dim, n, nh, sums_ready);
    try x.mark(.o_proj);
    const packed_output = (n == 4094 and first_pos == 0) or
        (bulk_history and std.c.getenv("GLM_AX_PROMPT_HISTORY_SPLIT") != null);
    if (packed_output and i < m.weights.main and m.prompt_output_pipe != null and x.on()) {
        if (!output_sums) affine_mm.rowSums(x.e, m.mm, 64, b(s.o), b(s.sums), @intCast(n), @intCast(w.o.k));
        x.e.barrier();
        if (i == 0 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null and
            std.c.getenv("GLM_AX_PROMPT_PAIRED_OUTPUT_CODES") != null)
            std.log.info("prompt_paired_output_codes rows={d} k={d} n={d}", .{ n, w.o.k, w.o.n });
        if (i == 0 and std.c.getenv("GLM_AX_PROMPT_STATE_AUDIT") != null and std.c.getenv("GLM_AX_PROMPT_FRAGMENT_OUTPUT") != null)
            std.log.info("prompt_fragment_output rows={d} columns_per_panel=8", .{n});
        x.e.setPipeline(m.prompt_output_pipe.?);
        x.e.setBuffer(s.o, 0, 0);
        x.e.setBuffer(m.prompt_output_tiles[i].?, 0, 1);
        x.e.setBuffer(if (output_sums) s.eu else s.sums, 0, 4);
        x.e.setValue(affine_mm.Args{ .rows = @intCast(n), .n = @intCast(w.o.n), .k = @intCast(w.o.k), .experts = 0 }, 5);
        x.e.setBuffer(s.y, 0, 6);
        x.e.dispatchGroups(mtl.Size.of(((n + 31) / 32) * (w.o.n / 64), 1, 1), mtl.Size.of(128, 1, 1));
    } else if (m.verify_frag[0] != null and n >= 4 and n <= 8 and i < m.weights.main and w.o.k == 16384 and w.o.n == 6144) {
        if (x.on()) try x.verifyFragments(w.o, m.prompt_output_tiles[i].?, b(s.o), b(s.y), n, if (output_sums) s.eu else null);
    } else if (m.verify_wide[2] != null and n >= 4 and n <= 8 and w.o.k == 16384 and w.o.n == 6144 and w.o.bits == 4 and w.o.group == 64) {
        if (x.on()) x.verifyRows(m.verify_wide[2].?, w.o, s.o, 0, s.y, 0, n);
    } else if (m.window_plan != 0 and n >= 2 and n <= 4 and w.o.k == 16384 and w.o.n == 6144 and w.o.bits == 4 and w.o.group == 64) {
        if (x.on()) x.windowRows(w.o, s.o, 0, s.y, 0, n);
    } else if (m.output_plan != 0 and n >= 2 and (n <= 4 or (m.wide_stages & 1 != 0 and n <= 8)) and w.o.n == 6144 and w.o.k == 16384 and w.o.bits == 4 and w.o.group == 64) {
        if (x.on()) {
            // Plan 10 uses the fastest measured schedule for each width on the 80-core M5 Ultra.
            const plans = [_]usize{ 9, 9, 5 };
            const plan: usize = if (n > 4) m.wide_plans[n - 5] else if (m.output_plan == 10) plans[n - 2] else m.output_plan;
            x.plannedRows(m.plan_kernels[plan - 1].?, plan, w.o, s.o, 0, s.y, 0, n);
        }
    } else if (m.output_columns != 0 and n >= 2 and n <= 4 and i < m.weights.main) {
        if (x.on()) {
            const columns = m.output_columns;
            const index = (n - 2) * 3 + switch (columns) {
                1 => @as(usize, 0),
                2 => @as(usize, 1),
                4 => @as(usize, 2),
                else => unreachable,
            };
            x.e.setPipeline(m.output_kernels[index].?);
            x.e.setBuffer(s.o, 0, 0);
            x.e.setBuffer(m.output_tiles[i].?, 0, 1);
            x.e.setBuffer(s.y, 0, 2);
            x.e.dispatchGroups(mtl.Size.of(6144 / 8, 1, 1), mtl.Size.of(256 / columns, 1, 1));
        }
    } else try x.project(w.o, s.o, 0, s.y, 0, n);
}
