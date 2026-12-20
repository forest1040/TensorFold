//! DeepSeek V4.1 routed experts on Metal: experts_kimi's plan, chains and combine, the V4.1 act_quant, up and down.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const hidden = 5120;
pub const width = 2304;
pub const experts = 384;
pub const topk = 6;
pub const swiglu_limit: f32 = 10.0;
/// Combine's canonical groups: eight groups of 48 experts, summed in a tree over the groups.
pub const per_group = experts / 8;
pub const up_rows = [_]u32{ 1, 2, 4 };
/// Maximum active (token, expert) pairs eligible for the unsorted all-16 & Split-K fast path.
pub const small_unsorted_max_pairs: u32 = 16;
/// Maximum Split-K partial buffer bytes: max(up: 4*16*3072*8 = 1.5 MiB, down: 4*16*5120*4 = 1.25 MiB).
pub const max_splitk_bytes: usize = 4 * small_unsorted_max_pairs * 3072 * 8;
pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

/// An expert's six checkpoint tensors by GPU address (Kimi's layout: w1, w3 [width, hidden], w2 [hidden, width]).
pub const ExpertPtrs = extern struct { w1p: u64, w1s: u64, w3p: u64, w3s: u64, w2p: u64, w2s: u64 };
const PlanArgs = extern struct { pairs: u32, experts: u32, first: u32, last: u32 };
const XpArgs = extern struct { K: u32, N: u32, topk: u32, rows_max: u32, beta: f32 = 0, lin: f32 = 0 };
const UpArgs = extern struct { K: u32, N: u32, topk: u32, rows_max: u32, limit: f32 };
const UnsortedArgs = extern struct { K: u32, N: u32, topk: u32, pairs: u32, experts: u32, split_k: u32, limit: f32 = 0 };

/// Valid dynamic Split-K factor for inner dimension `k` given requested `TF_DSV41_MOE_SPLIT_K` (0/1=off, 2 or 4).
pub fn splitKFor(k: u32, requested: u32) u32 {
    if ((requested == 2 or requested == 4) and k % (128 * requested) == 0) return requested;
    return 1;
}

fn envBool(name: [*:0]const u8, default: bool) bool {
    const raw = std.c.getenv(name) orelse return default;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "yes") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "no") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    return default;
}

fn envU32(name: [*:0]const u8, default: u32) u32 {
    const raw = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(u32, std.mem.span(raw), 10) catch default;
}

/// The V4.1 kernels' source: `head` before it (a TF_CTL define), `edits` applied to the copy's text (planted controls).
pub fn source(a: std.mem.Allocator, head: []const u8, edits: []const [2][]const u8) ![]u8 {
    var kimi: []const u8 = sources.dsv41.experts_kimi;
    var owned = false;
    for (edits) |e| {
        const next = try std.mem.replaceOwned(u8, a, kimi, e[0], e[1]);
        if (owned) a.free(kimi);
        kimi = next;
        owned = true;
    }
    const body = try std.mem.replaceOwned(u8, a, sources.dsv41.experts, "#include \"../core/mxfp4_experts.h\"\n", kimi);
    defer a.free(body);
    if (owned) a.free(kimi);
    return std.mem.concat(a, u8, &.{ head, body });
}

pub const Pipelines = struct {
    plan: mtl.Pipeline,
    up: [3]mtl.Pipeline,
    /// act_quant of the rows once, and the gate/up over its values (the decode layers'): slots of one row, of more
    quant: mtl.Pipeline,
    upc: [2]mtl.Pipeline,
    upc_c: mtl.Pipeline,
    /// Kimi's down for the slots of one row, and of 2 to 16 (one weight decode for every row of a pass)
    down: [2]mtl.Pipeline,
    down_c: mtl.Pipeline,
    /// Unsorted small-batch (P <= 16) and deterministic Split-K MoE fast-path kernels
    up_unsorted_p16: mtl.Pipeline,
    down_unsorted_p16: mtl.Pipeline,
    up_unsorted_splitk: mtl.Pipeline,
    up_unsorted_reduce: mtl.Pipeline,
    down_unsorted_splitk: mtl.Pipeline,
    down_unsorted_reduce: mtl.Pipeline,
    combine: mtl.Pipeline,
    combine_f32: mtl.Pipeline,
    /// TF_DSV41_MOE_SMALL_UNSORTED (default false for A-B-B-A verification)
    small_unsorted: bool = false,
    /// TF_DSV41_MOE_SPLIT_K (0 = off [default], 2 or 4 = Split-K factor when P <= 16 and K % (128 * split_k) == 0)
    split_k: u32 = 0,
    /// Dedicated GPU-private partial-sum buffer allocated only when `split_k >= 2`
    splitk_buf: ?mtl.Buffer = null,

    pub fn load(a: std.mem.Allocator, device: mtl.Device) !Pipelines {
        const m3_opt = @import("sys").environment.read(bool, "TF_DSV41_M3_OPT", true) catch true;
        const small_unsorted = envBool("TF_DSV41_MOE_SMALL_UNSORTED", false);
        const split_k_raw = envU32("TF_DSV41_MOE_SPLIT_K", 0);
        const split_k: u32 = if (split_k_raw == 2 or split_k_raw == 4) split_k_raw else 0;
        const text = try source(a, if (m3_opt) "#define TF_DSV41_M3_OPT 1\n" else "", &.{});
        defer a.free(text);
        var p = try loadSource(device, text);
        errdefer p.deinit();
        p.small_unsorted = small_unsorted;
        p.split_k = split_k;
        if (split_k >= 2) {
            p.splitk_buf = try device.buffer(max_splitk_bytes, mtl.ResourceOptions.private);
        }
        return p;
    }

    /// The same kernels from other text: the contract's planted controls edit it.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.small_unsorted = false;
        p.split_k = 0;
        p.splitk_buf = null;
        p.plan = try mtl.Pipeline.init(device, lib, "tf_dsv41_route_plan", false);
        p.combine = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_combine", false);
        p.combine_f32 = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_combine_f32", false);
        inline for (up_rows, 0..) |r, i| p.up[i] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_dsv41_xp_up_r{d}", .{r}), false);
        p.quant = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_quant", false);
        inline for (.{ "one", "rows" }, 0..) |k, i| p.upc[i] = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_upc_" ++ k, false);
        p.upc_c = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_upc_rows_c", false);
        p.down = .{ try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_down_one", false), try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_down_rows", false) };
        p.down_c = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_down_rows_c", false);
        p.up_unsorted_p16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_up_unsorted_p16", false);
        p.down_unsorted_p16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_down_unsorted_p16", false);
        p.up_unsorted_splitk = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_up_unsorted_splitk", false);
        p.up_unsorted_reduce = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_up_unsorted_reduce", false);
        p.down_unsorted_splitk = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_down_unsorted_splitk", false);
        p.down_unsorted_reduce = try mtl.Pipeline.init(device, lib, "tf_dsv41_xp_down_unsorted_reduce", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.plan.deinit();
        p.combine.deinit();
        p.combine_f32.deinit();
        for (p.up) |x| x.deinit();
        p.quant.deinit();
        for (p.upc) |x| x.deinit();
        p.upc_c.deinit();
        for (p.down) |x| x.deinit();
        p.down_c.deinit();
        p.up_unsorted_p16.deinit();
        p.down_unsorted_p16.deinit();
        p.up_unsorted_splitk.deinit();
        p.up_unsorted_reduce.deinit();
        p.down_unsorted_splitk.deinit();
        p.down_unsorted_reduce.deinit();
        if (p.splitk_buf) |b| b.deinit();
    }
};

/// The routing buffers of one layer's call, all on the GPU: ids and weights [rows][topk], then the plan's outputs.
pub const Route = struct { ids: Ref, weights: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref };

/// `topk` and `experts` are the layer's (a DSpark block's differ); the combine's groups are eighths of the ids.
pub const Call = struct { rows: u32, k: u32 = hidden, n: u32 = width, experts: u32 = experts, topk: u32 = topk };

pub fn perGroup(c: Call) u32 {
    return c.experts / 8;
}

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.rows > 64 or c.k % 32 != 0 or c.k == 0 or c.k > 5120 or c.n % 32 != 0 or c.n == 0) return error.BadExpertShape;
    if (c.topk == 0 or c.topk > topk or c.experts % 8 != 0 or c.experts < c.topk or c.experts > 1024) return error.BadExpertShape;
}

/// Bytes of scratch a call needs, by buffer: slots, nslots, pairs, where, act (bf16), out (bf16).
pub fn bytes(c: Call) [6]usize {
    const pairs = @as(usize, c.rows) * c.topk;
    return .{ 12 * pairs, 4, 4 * pairs, 4 * pairs, 2 * pairs * c.n, 2 * pairs * c.k };
}

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

/// Declare every buffer an expert table points into in one batched Metal call.
pub fn use(e: mtl.ComputeEncoder, backing: []const mtl.Buffer) void {
    if (backing.len == 0) return;
    var ids: [64]mtl.objc.Id = undefined;
    var at: usize = 0;
    while (at < backing.len) {
        const take = @min(ids.len, backing.len - at);
        for (0..take) |i| ids[i] = backing[at + i].id;
        e.useResources(ids[0..take], mtl.ResourceUsage.read);
        at += take;
    }
}

pub fn plan(p: *const Pipelines, e: mtl.ComputeEncoder, r: Route, c: Call) void {
    e.setPipeline(p.plan);
    bind(e, &.{ r.ids, r.slots, r.nslots, r.pairs, r.where });
    e.setValue(PlanArgs{ .pairs = c.rows * c.topk, .experts = c.experts, .first = 0, .last = c.experts }, 5);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
}

fn groups(c: Call, n: u32) mtl.Size {
    return mtl.Size.of(n / 32, @min(c.experts, c.rows * c.topk), 1);
}

/// Gate/up with the clamped SwiGLU into act [pair position][width] (bf16, act_quant already applied).
pub fn up(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, table: Ref, r: Route, act: Ref, c: Call) void {
    e.setPipeline(p.up[if (c.rows == 1) 0 else if (c.rows == 2) 1 else 2]);
    bind(e, &.{ x, table, r.slots, r.nslots, r.pairs, act });
    e.setValue(UpArgs{ .K = c.k, .N = c.n, .topk = c.topk, .rows_max = c.rows, .limit = swiglu_limit }, 6);
    e.setBuffer(r.weights.buf, r.weights.off, 7);
    e.dispatchGroups(groups(c, c.n), mtl.Size.of(256, 1, 1));
}

/// act_quant of x [rows][k] bf16 once: E4M3 values as fp16 [rows][k], fp32 block scales [rows][k / 32], for `upCoded`.
pub fn quant(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, codes: Ref, scales: Ref, c: Call) void {
    e.setPipeline(p.quant);
    bind(e, &.{ x, codes, scales });
    e.setValue(UpArgs{ .K = c.k, .N = c.n, .topk = c.topk, .rows_max = c.rows, .limit = swiglu_limit }, 3);
    e.dispatchThreads(mtl.Size.of(c.k / 32, c.rows, 1), mtl.Size.of(32, 1, 1));
}

/// `up` over `quant`'s output (after a barrier): slots of one row, then of more; a row's bits are the same in either.
pub fn upCoded(p: *const Pipelines, e: mtl.ComputeEncoder, codes: Ref, scales: Ref, table: Ref, r: Route, act: Ref, c: Call) void {
    for (p.upc[0..if (c.rows > 1) 2 else 1]) |pipe| {
        e.setPipeline(pipe);
        bind(e, &.{ codes, table, r.slots, r.nslots, r.pairs, act });
        e.setValue(UpArgs{ .K = c.k, .N = c.n, .topk = c.topk, .rows_max = c.rows, .limit = swiglu_limit }, 6);
        e.setBuffer(r.weights.buf, r.weights.off, 7);
        e.setBuffer(scales.buf, scales.off, 8);
        e.dispatchGroups(groups(c, c.n), mtl.Size.of(256, 1, 1));
    }
}

/// `upCoded` using GPU-computed compact indirect dispatch grids from `gatePlan256Indirect`.
pub fn upCodedIndirect(p: *const Pipelines, e: mtl.ComputeEncoder, codes: Ref, scales: Ref, table: Ref, r: Route, act: Ref, c: Call) void {
    const pipes = [2]mtl.Pipeline{ p.upc[0], p.upc_c };
    const offs = [2]usize{ 16, 32 };
    for (0..if (c.rows > 1) @as(usize, 2) else @as(usize, 1)) |i| {
        e.setPipeline(pipes[i]);
        bind(e, &.{ codes, table, r.slots, r.nslots, r.pairs, act });
        e.setValue(UpArgs{ .K = c.k, .N = c.n, .topk = c.topk, .rows_max = c.rows, .limit = swiglu_limit }, 6);
        e.setBuffer(r.weights.buf, r.weights.off, 7);
        e.setBuffer(scales.buf, scales.off, 8);
        e.dispatchIndirect(r.nslots.buf, r.nslots.off + offs[i], mtl.Size.of(256, 1, 1));
    }
}

/// Kimi's down: act [pair position][width] to out [pair position][hidden] (bf16); the slots of one row, then of more.
pub fn down(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, r: Route, out: Ref, c: Call) void {
    for (p.down[0..if (c.rows > 1) 2 else 1]) |pipe| {
        e.setPipeline(pipe);
        bind(e, &.{ act, table, r.slots, r.nslots, r.pairs, out });
        e.setValue(XpArgs{ .K = c.n, .N = c.k, .topk = c.topk, .rows_max = c.rows }, 6);
        e.dispatchGroups(groups(c, c.k), mtl.Size.of(256, 1, 1));
    }
}

/// `down` using GPU-computed compact indirect dispatch grids from `gatePlan256Indirect`.
pub fn downIndirect(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, r: Route, out: Ref, c: Call) void {
    const pipes = [2]mtl.Pipeline{ p.down[0], p.down_c };
    const offs = [2]usize{ 48, 64 };
    for (0..if (c.rows > 1) @as(usize, 2) else @as(usize, 1)) |i| {
        e.setPipeline(pipes[i]);
        bind(e, &.{ act, table, r.slots, r.nslots, r.pairs, out });
        e.setValue(XpArgs{ .K = c.n, .N = c.k, .topk = c.topk, .rows_max = c.rows }, 6);
        e.dispatchIndirect(r.nslots.buf, r.nslots.off + offs[i], mtl.Size.of(256, 1, 1));
    }
}

/// Kimi's combine over canonical groups of `per_group` experts; the up already applied the route weights: pass ones.
pub fn combine(p: *const Pipelines, e: mtl.ComputeEncoder, out: Ref, r: Route, weights: Ref, y: Ref, f32_out: bool, c: Call) void {
    e.setPipeline(if (f32_out) p.combine_f32 else p.combine);
    bind(e, &.{ out, r.where, weights, y, r.ids });
    e.setValue(XpArgs{ .K = c.n, .N = c.k, .topk = c.topk, .rows_max = c.rows }, 5);
    e.setValue([3]u32{ perGroup(c), 0, 8 }, 6);
    e.dispatchThreads(mtl.Size.of(c.k, c.rows, 1), mtl.Size.of(256, 1, 1));
}

/// True when the unsorted all-16 (or Split-K) fast path is active for `c` (`P = rows * topk <= 16`).
pub fn useSmallUnsorted(p: *const Pipelines, c: Call) bool {
    return (p.small_unsorted or p.split_k >= 2) and (c.rows * c.topk <= small_unsorted_max_pairs);
}

/// Unsorted small-batch gate/up (`P <= 16`): reads `r.ids[pair_idx]` directly, writes `act[pair_idx, :]` and
/// identity/NOWHERE into `r.where[pair_idx]`. 0-ULP bit-identical to `route_plan` + `upCoded`.
pub fn upUnsortedP16(p: *const Pipelines, e: mtl.ComputeEncoder, codes: Ref, scales: Ref, table: Ref, r: Route, act: Ref, c: Call) void {
    const pairs = c.rows * c.topk;
    std.debug.assert(pairs <= small_unsorted_max_pairs);
    e.setPipeline(p.up_unsorted_p16);
    bind(e, &.{ codes, table, r.ids, r.weights, act, r.where });
    e.setValue(UnsortedArgs{ .K = c.k, .N = c.n, .topk = c.topk, .pairs = pairs, .experts = c.experts, .split_k = 1, .limit = swiglu_limit }, 6);
    e.setBuffer(scales.buf, scales.off, 7);
    e.dispatchGroups(mtl.Size.of(c.n / 32, pairs, 1), mtl.Size.of(256, 1, 1));
}

/// Effective Split-K factor for `upUnsorted` (1 when Split-K is disabled, ineligible, or scratch unallocated).
pub fn upSplitKFactor(p: *const Pipelines, c: Call) u32 {
    if (p.splitk_buf == null) return 1;
    return splitKFor(c.k, p.split_k);
}

/// Effective Split-K factor for `downUnsorted` (1 when Split-K is disabled, ineligible, or scratch unallocated).
pub fn downSplitKFactor(p: *const Pipelines, c: Call) u32 {
    if (p.splitk_buf == null) return 1;
    return splitKFor(c.n, p.split_k);
}

/// Split-K unsorted gate/up stage 1 only: writes FP32 gate/up partials per K-slice and identity/NOWHERE `r.where`.
pub fn upUnsortedSplitKStage1(p: *const Pipelines, e: mtl.ComputeEncoder, codes: Ref, scales: Ref, table: Ref, r: Route, partials: Ref, c: Call, split_k: u32) void {
    const pairs = c.rows * c.topk;
    std.debug.assert(pairs <= small_unsorted_max_pairs);
    std.debug.assert((split_k == 2 or split_k == 4) and c.k % (128 * split_k) == 0);
    const args = UnsortedArgs{ .K = c.k, .N = c.n, .topk = c.topk, .pairs = pairs, .experts = c.experts, .split_k = split_k, .limit = swiglu_limit };
    e.setPipeline(p.up_unsorted_splitk);
    bind(e, &.{ codes, table, r.ids, partials, r.where });
    e.setValue(args, 5);
    e.setBuffer(scales.buf, scales.off, 6);
    e.dispatchGroups(mtl.Size.of(c.n / 32, pairs, split_k), mtl.Size.of(256, 1, 1));
}

/// Split-K unsorted gate/up stage 2 only: reduces partials in deterministic order `0..split_k-1` into `act`.
pub fn upUnsortedSplitKReduce(p: *const Pipelines, e: mtl.ComputeEncoder, table: Ref, r: Route, partials: Ref, act: Ref, c: Call, split_k: u32) void {
    const pairs = c.rows * c.topk;
    std.debug.assert(pairs <= small_unsorted_max_pairs);
    std.debug.assert((split_k == 2 or split_k == 4) and c.k % (128 * split_k) == 0);
    const args = UnsortedArgs{ .K = c.k, .N = c.n, .topk = c.topk, .pairs = pairs, .experts = c.experts, .split_k = split_k, .limit = swiglu_limit };
    e.setPipeline(p.up_unsorted_reduce);
    bind(e, &.{ partials, table, r.ids, r.weights, act });
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of((c.n / 32 + 3) / 4, pairs, 1), mtl.Size.of(128, 1, 1));
}

/// Split-K unsorted small-batch gate/up (`P <= 16`, `split_k in {2, 4}`, `K % (128 * split_k) == 0`):
/// stage 1 writes FP32 gate/up partials per K-slice; stage 2 reduces deterministically in order `0..split_k-1`.
pub fn upUnsortedSplitK(p: *const Pipelines, e: mtl.ComputeEncoder, codes: Ref, scales: Ref, table: Ref, r: Route, partials: Ref, act: Ref, c: Call, split_k: u32) void {
    upUnsortedSplitKStage1(p, e, codes, scales, table, r, partials, c, split_k);
    e.barrier();
    upUnsortedSplitKReduce(p, e, table, r, partials, act, c, split_k);
}

/// Unsorted gate/up dispatcher: uses Split-K when `TF_DSV41_MOE_SPLIT_K` is eligible for `c.k`, else `upUnsortedP16`.
pub fn upUnsorted(p: *const Pipelines, e: mtl.ComputeEncoder, codes: Ref, scales: Ref, table: Ref, r: Route, act: Ref, c: Call) void {
    const sk = upSplitKFactor(p, c);
    if (sk >= 2) {
        upUnsortedSplitK(p, e, codes, scales, table, r, .{ .buf = p.splitk_buf.?, .off = 0 }, act, c, sk);
        return;
    }
    upUnsortedP16(p, e, codes, scales, table, r, act, c);
}

/// Unsorted small-batch down (`P <= 16`): reads `r.ids[pair_idx]` and `act[pair_idx, :]` directly into `out[pair_idx, :]`.
/// 0-ULP bit-identical to `route_plan` + `down`.
pub fn downUnsortedP16(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, r: Route, out: Ref, c: Call) void {
    const pairs = c.rows * c.topk;
    std.debug.assert(pairs <= small_unsorted_max_pairs);
    e.setPipeline(p.down_unsorted_p16);
    bind(e, &.{ act, table, r.ids, out });
    e.setValue(UnsortedArgs{ .K = c.n, .N = c.k, .topk = c.topk, .pairs = pairs, .experts = c.experts, .split_k = 1 }, 4);
    e.dispatchGroups(mtl.Size.of(c.k / 32, pairs, 1), mtl.Size.of(256, 1, 1));
}

/// Split-K unsorted down stage 1 only: writes FP32 partials per K-slice.
pub fn downUnsortedSplitKStage1(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, r: Route, partials: Ref, c: Call, split_k: u32) void {
    const pairs = c.rows * c.topk;
    std.debug.assert(pairs <= small_unsorted_max_pairs);
    std.debug.assert((split_k == 2 or split_k == 4) and c.n % (128 * split_k) == 0);
    const args = UnsortedArgs{ .K = c.n, .N = c.k, .topk = c.topk, .pairs = pairs, .experts = c.experts, .split_k = split_k };
    e.setPipeline(p.down_unsorted_splitk);
    bind(e, &.{ act, table, r.ids, partials });
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(c.k / 32, pairs, split_k), mtl.Size.of(256, 1, 1));
}

/// Split-K unsorted down stage 2 only: reduces partials in deterministic order `0..split_k-1` to BF16.
pub fn downUnsortedSplitKReduce(p: *const Pipelines, e: mtl.ComputeEncoder, table: Ref, r: Route, partials: Ref, out: Ref, c: Call, split_k: u32) void {
    const pairs = c.rows * c.topk;
    std.debug.assert(pairs <= small_unsorted_max_pairs);
    std.debug.assert((split_k == 2 or split_k == 4) and c.n % (128 * split_k) == 0);
    const args = UnsortedArgs{ .K = c.n, .N = c.k, .topk = c.topk, .pairs = pairs, .experts = c.experts, .split_k = split_k };
    e.setPipeline(p.down_unsorted_reduce);
    bind(e, &.{ partials, table, r.ids, out });
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of((c.k + 255) / 256, pairs, 1), mtl.Size.of(256, 1, 1));
}

/// Split-K unsorted small-batch down (`P <= 16`, `split_k in {2, 4}`, `c.n % (128 * split_k) == 0`):
/// stage 1 writes FP32 partials per K-slice; stage 2 reduces deterministically in order `0..split_k-1` to BF16.
pub fn downUnsortedSplitK(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, r: Route, partials: Ref, out: Ref, c: Call, split_k: u32) void {
    downUnsortedSplitKStage1(p, e, act, table, r, partials, c, split_k);
    e.barrier();
    downUnsortedSplitKReduce(p, e, table, r, partials, out, c, split_k);
}

/// Unsorted down dispatcher: uses Split-K when `TF_DSV41_MOE_SPLIT_K` is eligible for `c.n`, else `downUnsortedP16`.
pub fn downUnsorted(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, r: Route, out: Ref, c: Call) void {
    const sk = downSplitKFactor(p, c);
    if (sk >= 2) {
        downUnsortedSplitK(p, e, act, table, r, .{ .buf = p.splitk_buf.?, .off = 0 }, out, c, sk);
        return;
    }
    downUnsortedP16(p, e, act, table, r, out, c);
}

fn bf16FromF32(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

test "dsv41 experts unsorted small-batch and splitKFor gating rules" {
    try std.testing.expectEqual(@as(u32, 1), splitKFor(5120, 0));
    try std.testing.expectEqual(@as(u32, 1), splitKFor(5120, 1));
    try std.testing.expectEqual(@as(u32, 2), splitKFor(5120, 2));
    try std.testing.expectEqual(@as(u32, 4), splitKFor(5120, 4));
    try std.testing.expectEqual(@as(u32, 1), splitKFor(5120, 3));
    try std.testing.expectEqual(@as(u32, 2), splitKFor(2304, 2));
    try std.testing.expectEqual(@as(u32, 1), splitKFor(2304, 4)); // 2304 % 512 != 0
    try std.testing.expectEqual(@as(u32, 4), splitKFor(2048, 4));

    var pipes: Pipelines = undefined;
    pipes.small_unsorted = false;
    pipes.split_k = 0;
    try std.testing.expect(!useSmallUnsorted(&pipes, .{ .rows = 1, .topk = 6 }));
    pipes.small_unsorted = true;
    try std.testing.expect(useSmallUnsorted(&pipes, .{ .rows = 1, .topk = 6 }));
    try std.testing.expect(useSmallUnsorted(&pipes, .{ .rows = 2, .topk = 6 }));
    try std.testing.expect(!useSmallUnsorted(&pipes, .{ .rows = 3, .topk = 6 })); // 18 > 16
    try std.testing.expect(useSmallUnsorted(&pipes, .{ .rows = 4, .topk = 4 })); // 16 <= 16
    pipes.small_unsorted = false;
    pipes.split_k = 2;
    try std.testing.expect(useSmallUnsorted(&pipes, .{ .rows = 2, .topk = 6 }));
    try std.testing.expect(!useSmallUnsorted(&pipes, .{ .rows = 3, .topk = 6 }));
}

test "dsv41 experts GPU parity: unsorted all-16 (0-ULP) and Split-K=2/4 vs route_plan on M=1 (P=6) and M=2 (P=12 dup experts)" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    var pipes = try Pipelines.load(std.testing.allocator, dev);
    defer pipes.deinit();

    const Case = struct {
        label: []const u8,
        rows: u32,
        k: u32,
        n: u32,
        e_count: u32,
        tk: u32,
        picks: []const u32,
        check_timing: bool = false,
    };
    const cases = [_]Case{
        // M=1, P=6 at full release dimensions (K=5120, N=2304)
        .{ .label = "M1_P6_5120x2304", .rows = 1, .k = 5120, .n = 2304, .e_count = 16, .tk = 6, .picks = &.{ 1, 4, 7, 10, 12, 15 }, .check_timing = true },
        // M=2, P=12 at full release dimensions with duplicate experts across tokens (experts 2, 5, 7 collide!)
        .{ .label = "M2_P12_dup_5120x2304", .rows = 2, .k = 5120, .n = 2304, .e_count = 16, .tk = 6, .picks = &.{ 0, 2, 5, 7, 11, 14, 2, 5, 1, 7, 13, 15 }, .check_timing = true },
        // M=2, P=12 with N=2048 so Split-K=4 runs on BOTH up (K=5120) and down (K=2048), plus an invalid pick (-1)
        .{ .label = "M2_P12_dup_5120x2048_split4both", .rows = 2, .k = 5120, .n = 2048, .e_count = 16, .tk = 6, .picks = &.{ 3, 6, 6, 9, 12, 0xFFFF_FFFF, 6, 3, 9, 0, 14, 15 }, .check_timing = false },
    };

    var prng = std.Random.DefaultPrng.init(0xD541_A116);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared;

    // Allocate shared weight bank once for 16 experts at max dims (5120 x 2304) so test runs fast on GPU.
    const max_e: usize = 16;
    const max_k: usize = 5120;
    const max_n: usize = 2304;
    const w_up_p_bytes = max_n * (max_k / 2);
    const w_up_s_bytes = max_n * (max_k / 32);
    const w_dn_p_bytes = max_k * (max_n / 2);
    const w_dn_s_bytes = max_k * (max_n / 32);

    const w1p_buf = try dev.buffer(max_e * w_up_p_bytes, opts);
    defer w1p_buf.deinit();
    const w1s_buf = try dev.buffer(max_e * w_up_s_bytes, opts);
    defer w1s_buf.deinit();
    const w3p_buf = try dev.buffer(max_e * w_up_p_bytes, opts);
    defer w3p_buf.deinit();
    const w3s_buf = try dev.buffer(max_e * w_up_s_bytes, opts);
    defer w3s_buf.deinit();
    const w2p_buf = try dev.buffer(max_e * w_dn_p_bytes, opts);
    defer w2p_buf.deinit();
    const w2s_buf = try dev.buffer(max_e * w_dn_s_bytes, opts);
    defer w2s_buf.deinit();

    // Fill packed MXFP4 nibbles and realistic small E8M0 exponents (2^-9 .. 2^-7 => 118..120) matching unit-variance MLP weights.
    for ([_]mtl.Buffer{ w1p_buf, w3p_buf, w2p_buf }) |b| rng.bytes(b.contents()[0..b.length()]);
    for ([_]mtl.Buffer{ w1s_buf, w3s_buf, w2s_buf }) |b| {
        const dst = b.contents()[0..b.length()];
        for (dst) |*sc| sc.* = 118 + rng.uintLessThan(u8, 3);
    }

    const backing = [_]mtl.Buffer{ w1p_buf, w1s_buf, w3p_buf, w3s_buf, w2p_buf, w2s_buf };
    const partials_buf = try dev.buffer(max_splitk_bytes, mtl.ResourceOptions.private);
    defer partials_buf.deinit();

    for (cases) |tc| {
        const call: Call = .{ .rows = tc.rows, .k = tc.k, .n = tc.n, .experts = tc.e_count, .topk = tc.tk };
        try check(call);
        const P: usize = @as(usize, tc.rows) * tc.tk;
        const K: usize = tc.k;
        const N: usize = tc.n;

        const table_buf = try dev.buffer(tc.e_count * @sizeOf(ExpertPtrs), opts);
        defer table_buf.deinit();
        const tbl = table_buf.slice(ExpertPtrs, tc.e_count);
        const up_p_e = N * (K / 2);
        const up_s_e = N * (K / 32);
        const dn_p_e = K * (N / 2);
        const dn_s_e = K * (N / 32);
        for (0..tc.e_count) |ei| {
            tbl[ei] = .{
                .w1p = w1p_buf.gpuAddress() + ei * up_p_e,
                .w1s = w1s_buf.gpuAddress() + ei * up_s_e,
                .w3p = w3p_buf.gpuAddress() + ei * up_p_e,
                .w3s = w3s_buf.gpuAddress() + ei * up_s_e,
                .w2p = w2p_buf.gpuAddress() + ei * dn_p_e,
                .w2s = w2s_buf.gpuAddress() + ei * dn_s_e,
            };
        }

        const x_buf = try dev.buffer(tc.rows * K * 2, opts);
        defer x_buf.deinit();
        const x_u16 = x_buf.slice(u16, tc.rows * K);
        for (x_u16) |*v| v.* = bf16FromF32((rng.float(f32) * 2.0 - 1.0) * 0.5);

        const xq_buf = try dev.buffer(tc.rows * K * 2, opts);
        defer xq_buf.deinit();
        const xqs_buf = try dev.buffer(tc.rows * (K / 32) * 4, opts);
        defer xqs_buf.deinit();

        const ids_buf = try dev.buffer(P * 4, opts);
        defer ids_buf.deinit();
        @memcpy(ids_buf.slice(u32, P), tc.picks);

        const wts_buf = try dev.buffer(P * 4, opts);
        defer wts_buf.deinit();
        const wts_f = wts_buf.slice(f32, P);
        for (0..tc.rows) |r| {
            var sum: f32 = 0;
            for (0..tc.tk) |k| {
                const v = 0.2 + rng.float(f32);
                wts_f[r * tc.tk + k] = v;
                sum += v;
            }
            for (0..tc.tk) |k| wts_f[r * tc.tk + k] /= sum;
        }
        const ones_buf = try dev.buffer(P * 4, opts);
        defer ones_buf.deinit();
        @memset(ones_buf.slice(f32, P), 1.0);

        const bsz = bytes(call);
        const slots_buf = try dev.buffer(@max(bsz[0], 256), opts);
        defer slots_buf.deinit();
        const nslots_buf = try dev.buffer(256, opts);
        defer nslots_buf.deinit();
        const pairs_buf = try dev.buffer(@max(bsz[2], 256), opts);
        defer pairs_buf.deinit();
        const where_ref_buf = try dev.buffer(@max(bsz[3], 256), opts);
        defer where_ref_buf.deinit();
        const where_uns_buf = try dev.buffer(@max(bsz[3], 256), opts);
        defer where_uns_buf.deinit();
        const act_ref_buf = try dev.buffer(bsz[4], opts);
        defer act_ref_buf.deinit();
        const act_test_buf = try dev.buffer(bsz[4], opts);
        defer act_test_buf.deinit();
        const eout_ref_buf = try dev.buffer(bsz[5], opts);
        defer eout_ref_buf.deinit();
        const eout_test_buf = try dev.buffer(bsz[5], opts);
        defer eout_test_buf.deinit();
        const y_ref_buf = try dev.buffer(tc.rows * K * 4, opts);
        defer y_ref_buf.deinit();
        const y_ref_r1_buf = try dev.buffer(tc.rows * K * 4, opts);
        defer y_ref_r1_buf.deinit();
        const y_uns_buf = try dev.buffer(tc.rows * K * 4, opts);
        defer y_uns_buf.deinit();
        const y_sk2_buf = try dev.buffer(tc.rows * K * 4, opts);
        defer y_sk2_buf.deinit();
        const y_sk2_rep_buf = try dev.buffer(tc.rows * K * 4, opts);
        defer y_sk2_rep_buf.deinit();
        const y_sk4_buf = try dev.buffer(tc.rows * K * 4, opts);
        defer y_sk4_buf.deinit();
        const y_sk4_rep_buf = try dev.buffer(tc.rows * K * 4, opts);
        defer y_sk4_rep_buf.deinit();

        const r_ref: Route = .{
            .ids = .{ .buf = ids_buf },
            .weights = .{ .buf = wts_buf },
            .slots = .{ .buf = slots_buf },
            .nslots = .{ .buf = nslots_buf },
            .pairs = .{ .buf = pairs_buf },
            .where = .{ .buf = where_ref_buf },
        };
        const r_uns: Route = .{
            .ids = .{ .buf = ids_buf },
            .weights = .{ .buf = wts_buf },
            .slots = .{ .buf = slots_buf },
            .nslots = .{ .buf = nslots_buf },
            .pairs = .{ .buf = pairs_buf },
            .where = .{ .buf = where_uns_buf },
        };

        // 1) Reference A: route_plan + quant + upCoded + down + combine (f32)
        {
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            use(enc, &backing);
            plan(&pipes, enc, r_ref, call);
            quant(&pipes, enc, .{ .buf = x_buf }, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, call);
            upCoded(&pipes, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = table_buf }, r_ref, .{ .buf = act_ref_buf }, call);
            down(&pipes, enc, .{ .buf = act_ref_buf }, .{ .buf = table_buf }, r_ref, .{ .buf = eout_ref_buf }, call);
            combine(&pipes, enc, .{ .buf = eout_ref_buf }, r_ref, .{ .buf = ones_buf }, .{ .buf = y_ref_buf }, true, call);
            enc.end();
            cb.commit();
            cb.wait();
        }
        // 1b) Reference B: route_plan + xp_up_r{1,2} + down + combine (f32)
        {
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            use(enc, &backing);
            plan(&pipes, enc, r_ref, call);
            up(&pipes, enc, .{ .buf = x_buf }, .{ .buf = table_buf }, r_ref, .{ .buf = act_ref_buf }, call);
            down(&pipes, enc, .{ .buf = act_ref_buf }, .{ .buf = table_buf }, r_ref, .{ .buf = eout_ref_buf }, call);
            combine(&pipes, enc, .{ .buf = eout_ref_buf }, r_ref, .{ .buf = ones_buf }, .{ .buf = y_ref_r1_buf }, true, call);
            enc.end();
            cb.commit();
            cb.wait();
        }
        // 2) Unsorted All-16 (split_k=1): NO route_plan!
        @memset(where_uns_buf.contents()[0..where_uns_buf.length()], 0xAA);
        {
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            use(enc, &backing);
            upUnsortedP16(&pipes, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = act_test_buf }, call);
            downUnsortedP16(&pipes, enc, .{ .buf = act_test_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = eout_test_buf }, call);
            combine(&pipes, enc, .{ .buf = eout_test_buf }, r_uns, .{ .buf = ones_buf }, .{ .buf = y_uns_buf }, true, call);
            enc.end();
            cb.commit();
            cb.wait();
        }

        const y_ref = y_ref_buf.slice(f32, tc.rows * K);
        const y_ref_r1 = y_ref_r1_buf.slice(f32, tc.rows * K);
        const y_uns = y_uns_buf.slice(f32, tc.rows * K);

        // Verify 0-ULP (0-byte) exact parity for unsorted all-16 vs BOTH upCoded and xp_up_r*!
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_ref), std.mem.sliceAsBytes(y_uns));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_ref_r1), std.mem.sliceAsBytes(y_uns));

        // 3) Split-K = 2 (run twice to verify exact bit determinism!)
        const sk2_up = splitKFor(tc.k, 2);
        const sk2_dn = splitKFor(tc.n, 2);
        try std.testing.expectEqual(@as(u32, 2), sk2_up);
        try std.testing.expectEqual(@as(u32, 2), sk2_dn);
        for ([_]mtl.Buffer{ y_sk2_buf, y_sk2_rep_buf }) |out_y| {
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            use(enc, &backing);
            upUnsortedSplitK(&pipes, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = partials_buf }, .{ .buf = act_test_buf }, call, sk2_up);
            downUnsortedSplitK(&pipes, enc, .{ .buf = act_test_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = partials_buf }, .{ .buf = eout_test_buf }, call, sk2_dn);
            combine(&pipes, enc, .{ .buf = eout_test_buf }, r_uns, .{ .buf = ones_buf }, .{ .buf = out_y }, true, call);
            enc.end();
            cb.commit();
            cb.wait();
        }
        const y_sk2 = y_sk2_buf.slice(f32, tc.rows * K);
        const y_sk2_rep = y_sk2_rep_buf.slice(f32, tc.rows * K);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_sk2), std.mem.sliceAsBytes(y_sk2_rep));
        var max_err_sk2: f32 = 0;
        var diff_sk2: usize = 0;
        for (y_ref, y_sk2) |a, b| {
            try std.testing.expect(std.math.isFinite(b));
            const d = @abs(a - b);
            if (d > 0) diff_sk2 += 1;
            max_err_sk2 = @max(max_err_sk2, d);
        }

        // 4) Split-K = 4 (run twice to verify exact bit determinism!)
        const sk4_up = splitKFor(tc.k, 4);
        const sk4_dn = splitKFor(tc.n, 4);
        try std.testing.expectEqual(@as(u32, 4), sk4_up);
        for ([_]mtl.Buffer{ y_sk4_buf, y_sk4_rep_buf }) |out_y| {
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            use(enc, &backing);
            upUnsortedSplitK(&pipes, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = partials_buf }, .{ .buf = act_test_buf }, call, sk4_up);
            if (sk4_dn >= 2) {
                downUnsortedSplitK(&pipes, enc, .{ .buf = act_test_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = partials_buf }, .{ .buf = eout_test_buf }, call, sk4_dn);
            } else {
                downUnsortedP16(&pipes, enc, .{ .buf = act_test_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = eout_test_buf }, call);
            }
            combine(&pipes, enc, .{ .buf = eout_test_buf }, r_uns, .{ .buf = ones_buf }, .{ .buf = out_y }, true, call);
            enc.end();
            cb.commit();
            cb.wait();
        }
        const y_sk4 = y_sk4_buf.slice(f32, tc.rows * K);
        const y_sk4_rep = y_sk4_rep_buf.slice(f32, tc.rows * K);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_sk4), std.mem.sliceAsBytes(y_sk4_rep));
        var max_err_sk4: f32 = 0;
        var diff_sk4: usize = 0;
        for (y_ref, y_sk4) |a, b| {
            try std.testing.expect(std.math.isFinite(b));
            const d = @abs(a - b);
            if (d > 0) diff_sk4 += 1;
            max_err_sk4 = @max(max_err_sk4, d);
        }

        std.debug.print(
            "[dsv41_experts_parity] {s}: unsorted_p16=0-ULP exact | split_k=2(up={d},dn={d}) max_err={e:.3} ({d}/{d} diff) | split_k=4(up={d},dn={d}) max_err={e:.3} ({d}/{d} diff)\n",
            .{ tc.label, sk2_up, sk2_dn, max_err_sk2, diff_sk2, y_ref.len, sk4_up, sk4_dn, max_err_sk4, diff_sk4, y_ref.len },
        );
        try std.testing.expect(max_err_sk2 < 1e-4);
        try std.testing.expect(max_err_sk4 < 1e-4);

        // Interleaved GPU micro-timing on release-shape cases (eliminates GPU clock ramp bias).
        if (tc.check_timing) {
            const warmup: usize = 10;
            const iters: usize = 40;
            const Mode = enum { sorted, unsorted_p16, split_k2, split_k4 };
            const modes = [_]Mode{ .sorted, .unsorted_p16, .split_k2, .split_k4 };
            var us: [4]f64 = .{ 0, 0, 0, 0 };
            for (0..warmup + iters) |it| {
                inline for (modes, 0..) |mode, mi| {
                    const cb = q.commandBuffer();
                    const enc = cb.compute(.serial);
                    use(enc, &backing);
                    switch (mode) {
                        .sorted => {
                            plan(&pipes, enc, r_ref, call);
                            upCoded(&pipes, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = table_buf }, r_ref, .{ .buf = act_ref_buf }, call);
                            down(&pipes, enc, .{ .buf = act_ref_buf }, .{ .buf = table_buf }, r_ref, .{ .buf = eout_ref_buf }, call);
                            combine(&pipes, enc, .{ .buf = eout_ref_buf }, r_ref, .{ .buf = ones_buf }, .{ .buf = y_ref_buf }, true, call);
                        },
                        .unsorted_p16 => {
                            upUnsortedP16(&pipes, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = act_test_buf }, call);
                            downUnsortedP16(&pipes, enc, .{ .buf = act_test_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = eout_test_buf }, call);
                            combine(&pipes, enc, .{ .buf = eout_test_buf }, r_uns, .{ .buf = ones_buf }, .{ .buf = y_uns_buf }, true, call);
                        },
                        .split_k2 => {
                            upUnsortedSplitK(&pipes, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = partials_buf }, .{ .buf = act_test_buf }, call, 2);
                            downUnsortedSplitK(&pipes, enc, .{ .buf = act_test_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = partials_buf }, .{ .buf = eout_test_buf }, call, 2);
                            combine(&pipes, enc, .{ .buf = eout_test_buf }, r_uns, .{ .buf = ones_buf }, .{ .buf = y_sk2_buf }, true, call);
                        },
                        .split_k4 => {
                            upUnsortedSplitK(&pipes, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = partials_buf }, .{ .buf = act_test_buf }, call, 4);
                            downUnsortedP16(&pipes, enc, .{ .buf = act_test_buf }, .{ .buf = table_buf }, r_uns, .{ .buf = eout_test_buf }, call);
                            combine(&pipes, enc, .{ .buf = eout_test_buf }, r_uns, .{ .buf = ones_buf }, .{ .buf = y_sk4_buf }, true, call);
                        },
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (it >= warmup) us[mi] += cb.gpuSeconds() * 1e6;
                }
            }
            for (&us) |*v| v.* /= @as(f64, @floatFromInt(iters));
            std.debug.print(
                "[dsv41_experts_timing] {s} (interleaved GPU avg over {d} runs): sorted={d:.1}us | unsorted_p16={d:.1}us | split_k=2={d:.1}us | split_k=4={d:.1}us\n",
                .{ tc.label, iters, us[0], us[1], us[2], us[3] },
            );
        }
    }
}

test "dsv41 metal experts E8M0 top-3 LUT 0-ULP GPU parity (singleton + multi-row + outliers)" {
    const e8m0_lut = @import("e8m0_lut.zig");
    const t = std.testing;
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const queue = try dev.queue();
    defer queue.deinit();
    var p = try Pipelines.load(t.allocator, dev);
    defer p.deinit();

    const opts = mtl.ResourceOptions.shared;
    const K: usize = 512;
    const N: usize = 256;
    const E: usize = 8;
    const tk: usize = 2;
    const rows: usize = 4; // exercises both singleton (count=1) and multi-row (count=3) slots!
    const P: usize = rows * tk;
    const call: Call = .{ .rows = rows, .k = K, .n = N, .experts = E, .topk = tk };
    try check(call);

    var prng = std.Random.DefaultPrng.init(0xE800_1819);
    const rng = prng.random();
    const up_p_e = N * (K / 2);
    const up_s_e = N * (K / 32);
    const dn_p_e = K * (N / 2);
    const dn_s_e = K * (N / 32);

    const w1p = try dev.buffer(E * up_p_e, opts);
    defer w1p.deinit();
    const w3p = try dev.buffer(E * up_p_e, opts);
    defer w3p.deinit();
    const w2p = try dev.buffer(E * dn_p_e, opts);
    defer w2p.deinit();
    const w1s_raw = try dev.buffer(E * up_s_e, opts);
    defer w1s_raw.deinit();
    const w3s_raw = try dev.buffer(E * up_s_e, opts);
    defer w3s_raw.deinit();
    const w2s_raw = try dev.buffer(E * dn_s_e, opts);
    defer w2s_raw.deinit();

    for ([_]mtl.Buffer{ w1p, w3p, w2p }) |b| rng.bytes(b.contents()[0..b.length()]);
    for ([_]mtl.Buffer{ w1s_raw, w3s_raw, w2s_raw }) |b| {
        const s = b.contents()[0..b.length()];
        for (s) |*v| {
            const r = rng.uintLessThan(u32, 1000);
            // ~98% top-3 {120, 121, 119}, ~2% outliers including edge exponents {0, 1, 117, 122, 123, 240}
            v.* = if (r < 650) 120 else if (r < 950) 121 else if (r < 980) 119 else switch (r % 6) {
                0 => 0,
                1 => 1,
                2 => 117,
                3 => 122,
                4 => 123,
                else => 240,
            };
        }
    }

    // Encode LUT-compressed scale buffers for every expert and matrix
    const lut_stride = std.mem.alignForward(usize, up_s_e, 256);
    const w1s_lut = try dev.buffer(E * lut_stride, opts);
    defer w1s_lut.deinit();
    const w3s_lut = try dev.buffer(E * lut_stride, opts);
    defer w3s_lut.deinit();
    const w2s_lut = try dev.buffer(E * lut_stride, opts);
    defer w2s_lut.deinit();
    for (0..E) |ei| {
        _ = try e8m0_lut.encode(w1s_raw.contents()[ei * up_s_e ..][0..up_s_e], w1s_lut.contents()[ei * lut_stride ..][0..lut_stride], up_s_e);
        _ = try e8m0_lut.encode(w3s_raw.contents()[ei * up_s_e ..][0..up_s_e], w3s_lut.contents()[ei * lut_stride ..][0..lut_stride], up_s_e);
        _ = try e8m0_lut.encode(w2s_raw.contents()[ei * dn_s_e ..][0..dn_s_e], w2s_lut.contents()[ei * lut_stride ..][0..lut_stride], dn_s_e);
    }

    const tbl_raw = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer tbl_raw.deinit();
    const tbl_lut = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer tbl_lut.deinit();
    for (0..E) |ei| {
        tbl_raw.slice(ExpertPtrs, E)[ei] = .{
            .w1p = w1p.gpuAddress() + ei * up_p_e,
            .w1s = w1s_raw.gpuAddress() + ei * up_s_e,
            .w3p = w3p.gpuAddress() + ei * up_p_e,
            .w3s = w3s_raw.gpuAddress() + ei * up_s_e,
            .w2p = w2p.gpuAddress() + ei * dn_p_e,
            .w2s = w2s_raw.gpuAddress() + ei * dn_s_e,
        };
        tbl_lut.slice(ExpertPtrs, E)[ei] = .{
            .w1p = w1p.gpuAddress() + ei * up_p_e,
            .w1s = (w1s_lut.gpuAddress() + ei * lut_stride) | 1,
            .w3p = w3p.gpuAddress() + ei * up_p_e,
            .w3s = (w3s_lut.gpuAddress() + ei * lut_stride) | 1,
            .w2p = w2p.gpuAddress() + ei * dn_p_e,
            .w2s = (w2s_lut.gpuAddress() + ei * lut_stride) | 1,
        };
    }

    const x_buf = try dev.buffer(rows * K * 2, opts);
    defer x_buf.deinit();
    for (x_buf.slice(u16, rows * K)) |*v| v.* = bf16FromF32((rng.float(f32) * 2.0 - 1.0) * 0.5);
    const xq_buf = try dev.buffer(rows * K * 2, opts);
    defer xq_buf.deinit();
    const xqs_buf = try dev.buffer(rows * (K / 32) * 4, opts);
    defer xqs_buf.deinit();

    // Picks: expert 0 gets 3 pairs (multi-row upc_rows/down_rows), experts 1,2,3,4,5 get 1 pair each (upc_one/down_one)
    const ids_buf = try dev.buffer(P * 4, opts);
    defer ids_buf.deinit();
    @memcpy(ids_buf.slice(u32, P), &[_]u32{ 0, 1, 0, 2, 0, 3, 4, 5 });
    const wts_buf = try dev.buffer(P * 4, opts);
    defer wts_buf.deinit();
    for (wts_buf.slice(f32, P)) |*w| w.* = 0.5;

    const bsz = bytes(call);
    const slots_buf = try dev.buffer(@max(bsz[0], 256), opts);
    defer slots_buf.deinit();
    const nslots_buf = try dev.buffer(256, opts);
    defer nslots_buf.deinit();
    const pairs_buf = try dev.buffer(@max(bsz[2], 256), opts);
    defer pairs_buf.deinit();
    const where_buf = try dev.buffer(@max(bsz[3], 256), opts);
    defer where_buf.deinit();
    const act_raw = try dev.buffer(bsz[4], opts);
    defer act_raw.deinit();
    const out_raw = try dev.buffer(bsz[5], opts);
    defer out_raw.deinit();
    const act_lut = try dev.buffer(bsz[4], opts);
    defer act_lut.deinit();
    const out_lut = try dev.buffer(bsz[5], opts);
    defer out_lut.deinit();

    const route: Route = .{
        .ids = .{ .buf = ids_buf },
        .weights = .{ .buf = wts_buf },
        .slots = .{ .buf = slots_buf },
        .nslots = .{ .buf = nslots_buf },
        .pairs = .{ .buf = pairs_buf },
        .where = .{ .buf = where_buf },
    };
    const all_backing = [_]mtl.Buffer{ w1p, w3p, w2p, w1s_raw, w3s_raw, w2s_raw, w1s_lut, w3s_lut, w2s_lut };

    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    use(enc, &all_backing);
    plan(&p, enc, route, call);
    quant(&p, enc, .{ .buf = x_buf }, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, call);
    // Raw path
    upCoded(&p, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = tbl_raw }, route, .{ .buf = act_raw }, call);
    down(&p, enc, .{ .buf = act_raw }, .{ .buf = tbl_raw }, route, .{ .buf = out_raw }, call);
    // LUT path
    upCoded(&p, enc, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = tbl_lut }, route, .{ .buf = act_lut }, call);
    down(&p, enc, .{ .buf = act_lut }, .{ .buf = tbl_lut }, route, .{ .buf = out_lut }, call);
    enc.end();
    cb.commit();
    cb.wait();

    try t.expectEqualSlices(u16, act_raw.slice(u16, P * N), act_lut.slice(u16, P * N));
    try t.expectEqualSlices(u16, out_raw.slice(u16, P * K), out_lut.slice(u16, P * K));
}
