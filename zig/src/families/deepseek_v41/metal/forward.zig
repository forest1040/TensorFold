//! The decode forward on Metal: embed into four streams, every layer (Engram lookups, DSpark taps), hc head, logits.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const layer = @import("layer.zig");
const segs = @import("segs.zig");
const sioq_dynamoe = @import("sioq_dynamoe.zig");

const Config = host.config.Config;
const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const g = pipelines.glue;
const cl = @import("calls.zig");
const round_prof = @import("round_prof.zig");
const round_clock_prof = @import("round_clock_prof.zig");
const eng = pipelines.engram;
const cv = ctx_.cv;
const R = pipelines.max_rows;

/// The weights a forward reads: the model's top tensors and the backbone layers starting at `first_layer`.
pub const Model = struct {
    top: *const weights.Top,
    layers: []const weights.Layer,
    first_layer: u32 = 0,
    dynamoe: ?*sioq_dynamoe.DynaMoE = null,
    /// Optional P16 SIQKVMN1 per-channel KV means `[layers][head_dim] f32` (null: 0-ULP no-op).
    kv_mean: ?mtl.Buffer = null,
    /// Optional certified zero-KLD `lm_head` screening query (null: full BF16; greedy/CERT/bounded top-K <= 64 eligible).
    head_screen_query: ?host.p2_head_markov.shortlist.ScreenQuery = null,
};

/// Where Engram rows come from: the family's hashes over the token history, then a row source (null: index rows).
pub const Lookup = struct { a: std.mem.Allocator, host: *const host.engram_host.Host, source: ?host.engram_host.Source, stats: ?*const host.engram_rows.Stats = null };

/// The Engram call of a launch's rows: hash columns of 256 values in, a key per stream and one value out.
pub fn engramCall(c: *const Config, rows: u32) eng.Call {
    return .{ .rows = rows, .cols = c.hashCols(), .n = (c.hc_mult + 1) * c.hidden, .dim = c.hidden, .eps = c.eps };
}

/// A launch's buffers beside the layer scratch: ids, the ping-pong streams, the Engram stages and the head's.
pub const Bufs = struct {
    buf: mtl.Buffer = undefined,
    ids: Ref = undefined,
    streams: [2]Ref = undefined,
    pres: [2]Ref = undefined,
    /// each Engram layer's rows [rows][cols * 256] bf16, staged by `prepare`
    rows: [4]Ref = undefined,
    emb: Ref = undefined,
    ekv: Ref = undefined,
    gate: Ref = undefined,
    roots: Ref = undefined,
    mask: Ref = undefined,
    hf: Ref = undefined,
    hfn: Ref = undefined,
    /// [rows][vocab] fp32
    logits: Ref = undefined,

    pub fn init(device: mtl.Device, c: *const Config) !Bufs {
        var b: Bufs = .{};
        const size = b.layout(c);
        b.buf = try device.buffer(size, mtl.ResourceOptions.shared);
        @memset(b.buf.contents()[0..size], 0);
        _ = b.layout(c);
        // text only: every row's Engram gate is open (image rows shut it; the prompt path sets them)
        @memset(b.bytes(b.mask, R), 1);
        return b;
    }

    pub fn deinit(b: *Bufs) void {
        b.buf.deinit();
    }

    fn layout(b: *Bufs, c: *const Config) usize {
        var off: usize = 0;
        const L = struct {
            fn take(bb: *Bufs, o: *usize, len: usize) Ref {
                const at = std.mem.alignForward(usize, o.*, 256);
                o.* = at + @max(len, 4);
                return .{ .buf = bb.buf, .off = at };
            }
        };
        const H: usize = c.hidden;
        const call = engramCall(c, R);
        const K: usize = @as(usize, call.cols) * eng.head;
        b.ids = L.take(b, &off, R * 4);
        for (&b.streams) |*s| s.* = L.take(b, &off, R * 4 * H * 2);
        for (&b.pres) |*s| s.* = L.take(b, &off, R * 4 * 4);
        for (b.rows[0..c.engram_layers.len]) |*s| s.* = L.take(b, &off, R * K * 2);
        b.emb = L.take(b, &off, R * K * 2);
        b.ekv = L.take(b, &off, R * @as(usize, call.n) * 2);
        b.gate = L.take(b, &off, R * 4 * 4);
        b.roots = L.take(b, &off, eng.fp8Scratch(call));
        b.mask = L.take(b, &off, R);
        b.hf = L.take(b, &off, R * H * 2);
        b.hfn = L.take(b, &off, R * H * 2);
        b.logits = L.take(b, &off, R * @as(usize, c.vocab) * 4);
        return off;
    }

    pub fn bytes(b: *const Bufs, r: Ref, n: usize) []u8 {
        return (b.buf.contents() + r.off)[0..n];
    }

    /// The launch's logits, row r at [r * vocab].
    pub fn logitsOf(b: *const Bufs, c: *const Config, rows: usize) []const f32 {
        return @alignCast(std.mem.bytesAsSlice(f32, b.bytes(b.logits, rows * c.vocab * 4)));
    }
};

/// Before the encode: the ids, each Engram layer's rows; `lookback`: the ids before, oldest first (short: start).
pub fn prepare(b: *const Bufs, c: *const Config, ids: []const u32, lookback: []const u32, lk: ?Lookup) !void {
    return prepareSegs(b, c, &.{.{ .ids = ids, .lookback = lookback }}, lk);
}

/// One slot's ids of a launch and the ids before them (oldest first; short: the slot's start).
pub const Piece = struct { ids: []const u32, lookback: []const u32 };

/// `prepare` for several slots' rows, pieces one after another in row order.
pub fn prepareSegs(b: *const Bufs, c: *const Config, pieces: []const Piece, lk: ?Lookup) !void {
    const l = try prepareIds(b, c, pieces, lk) orelse return;
    for (0..c.engram_layers.len) |li| try fillRows(b, c, pieces, l, li);
}

/// The launch's ids, checked, pieces one after another in row order; the Engram lookup its rows need (null: none).
pub fn prepareIds(b: *const Bufs, c: *const Config, pieces: []const Piece, lk: ?Lookup) !?Lookup {
    var n: usize = 0;
    for (pieces) |pc| {
        if (pc.ids.len == 0) return error.BadRows;
        for (pc.ids) |id| if (id >= c.vocab) return error.BadToken;
        n += pc.ids.len;
    }
    if (n > R) return error.BadRows;
    const all: []u32 = @alignCast(std.mem.bytesAsSlice(u32, b.bytes(b.ids, 4 * n)));
    var at: usize = 0;
    for (pieces) |pc| {
        @memcpy(all[at..][0..pc.ids.len], pc.ids);
        at += pc.ids.len;
    }
    if (c.engram_layers.len == 0) return null;
    return lk orelse error.EngramLookupMissing;
}

/// Cross-slot batched Engram indices for a launch: single hash pass across all layers & slots (zero heap allocs!).
pub const FlatEngram = struct {
    pub const max_layers = 4;
    pub const max_cols = 32;
    idx: [max_layers][R * max_cols]i64 = undefined,
    rows: usize = 0,
    cols: usize = 0,
    layers: usize = 0,
    valid: bool = false,
};

/// Hashes all `pieces` once via `shardIndexAll` into contiguous per-layer index arrays `flat.idx[li][0..rows*cols]`.
pub fn buildEngramIndices(c: *const Config, pieces: []const Piece, l: Lookup, flat: *FlatEngram) bool {
    const L = l.host.layer_ids.len;
    const C = l.host.cols();
    const sh = l.host.headShard(0, 1);
    if (L == 0 or L > FlatEngram.max_layers or C > FlatEngram.max_cols or sh[1] != C) return false;
    if (L != c.engram_layers.len) return false;
    var total_rows: usize = 0;
    for (pieces) |pc| total_rows += pc.ids.len;
    if (total_rows == 0 or total_rows > R) return false;
    var hashes_buf: [R * FlatEngram.max_layers * FlatEngram.max_cols]i64 = undefined;
    var r0: usize = 0;
    for (pieces) |pc| {
        const nr = pc.ids.len;
        var out_slices: [FlatEngram.max_layers][]i64 = undefined;
        for (0..L) |li| out_slices[li] = flat.idx[li][r0 * C ..][0 .. nr * C];
        l.host.shardIndexAll(pc.ids, pc.lookback, 0, 1, hashes_buf[0 .. nr * L * C], out_slices[0..L]) catch return false;
        r0 += nr;
    }
    flat.rows = total_rows;
    flat.cols = C;
    flat.layers = L;
    flat.valid = true;
    return true;
}

/// Starts reading every Engram layer's rows across ALL slots in 1 batched `issue` per layer (no serial per-slot lock!).
pub fn prefetchFlat(l: Lookup, flat: *const FlatEngram) void {
    const s = l.source orelse return;
    if (!flat.valid) return;
    const n_idx = flat.rows * flat.cols;
    for (0..flat.layers) |li| {
        s.vtable.issue(s.ptr, li, flat.idx[li][0..n_idx]) catch {};
    }
}

/// Fills Engram layer `li` across ALL slots in ONE single batched NVMe `rows()` call (1 sort, 1 wait across 32 threads!).
pub fn fillRowsFlat(b: *const Bufs, c: *const Config, l: Lookup, li: usize, flat: *const FlatEngram) !void {
    const K = c.hashCols() * c.engram_head_dim;
    const out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, b.bytes(b.rows[li], 2 * flat.rows * K)));
    const idx = flat.idx[li][0 .. flat.rows * flat.cols];
    if (l.source) |s| {
        return s.vtable.rows(s.ptr, li, idx, c.engram_head_dim, out);
    }
    @import("dsv41").engram_host.indexRows(idx, c.engram_head_dim, out);
}

/// Engram layer index `li`'s rows of the pieces into rows[li] (a source's reads in flight are waited for).
pub fn fillRows(b: *const Bufs, c: *const Config, pieces: []const Piece, l: Lookup, li: usize) !void {
    var flat: FlatEngram = .{};
    if (buildEngramIndices(c, pieces, l, &flat)) {
        return fillRowsFlat(b, c, l, li, &flat);
    }
    const K = c.hashCols() * c.engram_head_dim;
    var n: usize = 0;
    for (pieces) |pc| n += pc.ids.len;
    const out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, b.bytes(b.rows[li], 2 * n * K)));
    var r0: usize = 0;
    for (pieces) |pc| {
        try l.host.windowRows(l.a, l.source, pc.ids, pc.lookback, c.engram_layers.items()[li], 0, 1, c.engram_head_dim, out[r0 * K ..][0 .. pc.ids.len * K]);
        r0 += pc.ids.len;
    }
}

/// Starts reading every Engram layer's rows of the pieces from the source (batched across all pieces in 1 hash pass!).
pub fn prefetchRows(pieces: []const Piece, l: Lookup) void {
    const s = l.source orelse return;
    const L = l.host.layer_ids.len;
    const C = l.host.cols();
    const sh = l.host.headShard(0, 1);
    var total_rows: usize = 0;
    for (pieces) |pc| total_rows += pc.ids.len;
    if (L > 0 and L <= FlatEngram.max_layers and C <= FlatEngram.max_cols and sh[1] == C and total_rows > 0 and total_rows <= R) {
        var idx_buf: [FlatEngram.max_layers][R * FlatEngram.max_cols]i64 = undefined;
        var hashes_buf: [R * FlatEngram.max_layers * FlatEngram.max_cols]i64 = undefined;
        var r0: usize = 0;
        var ok = true;
        for (pieces) |pc| {
            const nr = pc.ids.len;
            var out_slices: [FlatEngram.max_layers][]i64 = undefined;
            for (0..L) |li| out_slices[li] = idx_buf[li][r0 * C ..][0 .. nr * C];
            l.host.shardIndexAll(pc.ids, pc.lookback, 0, 1, hashes_buf[0 .. nr * L * C], out_slices[0..L]) catch {
                ok = false;
                break;
            };
            r0 += nr;
        }
        if (ok) {
            for (0..L) |li| s.vtable.issue(s.ptr, li, idx_buf[li][0 .. total_rows * C]) catch {};
            return;
        }
    }
    for (pieces) |pc| l.host.prefetch(l.a, l.source, pc.ids, pc.lookback, 0, 1);
}

/// The tokens' embedding rows into all four streams of streams[0], and the one-hot pre mix.
pub fn encodeEmbed(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs) !void {
    if (x.soft_embed) |se| {
        return se.encode(e, m.top.embed, b.ids, b.streams[0], b.pres[0], x.rows, x.c.hidden, x.c.vocab);
    }
    try g.embed(&x.p.glue, e, m.top.embed, b.ids, b.streams[0], b.pres[0], x.rows, x.c.hidden, x.c.vocab);
}

/// Layer i: Engram into streams[i % 2], its DSpark tap, then the layer from streams[i % 2] into the other pair.
pub fn encodeLayer(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs, i: usize) !void {
    return encodeLayerFused(x, e, m, b, i, false, null);
}

fn encodeLayerFused(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs, i: usize, pre_done: bool, next_attn_norm: ?Ref) !void {
    const c = x.c;
    const w = &m.layers[i];
    if (w.layer != m.first_layer + i) return error.LayerOrder;
    const a = i % 2;
    if (std.mem.indexOfScalar(u32, c.engram_layers.items(), w.layer)) |li| {
        try engram(x, e, b, w, li, b.streams[a]);
    }
    if (std.mem.indexOfScalar(u32, c.dspark_targets.items(), w.layer)) |t| {
        const T: u32 = @intCast(c.dspark_targets.len);
        var buf: [R]Ctx = undefined;
        for (x.parts(&buf)) |*px| {
            const taps = px.slot.taps orelse return error.TapsMissing;
            const streams = ctx_.plus(b.streams[a], @as(usize, px.r0) * 4 * c.hidden * 2);
            g.hcmean(&x.p.glue, e, streams, .{ .buf = taps, .off = t * c.hidden * 2 }, px.rows, c.hidden, T * c.hidden);
        }
    }
    try layer.encodeFused(x, e, w, .{ .x = b.streams[a], .pre = b.pres[a], .x_out = b.streams[1 - a], .pre_out = b.pres[1 - a] }, pre_done, next_attn_norm);
}

/// Engram's step on bf16 rows (the values engram's embed makes): act_quant first, then the projection; adds in place.
fn engram(x: *const Ctx, e: mtl.ComputeEncoder, b: *const Bufs, l: *const weights.Layer, li: usize, streams: Ref) !void {
    const w = l.engram orelse return error.EngramWeightsMissing;
    const p = &x.p.engram;
    const call = engramCall(x.c, x.rows);
    // an EXL3 pack's wkv is a trellis group, its dense sibling bf16, the release's an FP8 projection
    const x3: ?weights.X3Matrix = if (l.x3) |*m| m.m.engram_wkv else null;
    const bf16: ?weights.DenseHalf = if (l.x3 != null) w.wkv_bf16 else null;
    if (l.x3 != null and x3 == null and bf16 == null) return error.EngramWeightsMissing;
    if (x3 != null and bf16 != null) return error.BadEngramShape;
    if ((x3 != null or bf16 != null) and (w.wkv.n != 0 or w.wkv.k != 0)) return error.BadEngramShape;
    const kn = if (x3) |v| [2]usize{ v.k, v.n } else if (bf16) |v| [2]usize{ v.k, v.n } else [2]usize{ w.wkv.k, w.wkv.n };
    if (kn[0] != call.cols * eng.head or kn[1] != call.n) return error.BadEngramShape;
    try eng.encodeAq(p, e, cv(eng.Ref, b.rows[li]), cv(eng.Ref, b.emb), call);
    e.barrier();
    if (x3) |v| {
        try x.x3ProjWave(e, v, b.emb, b.ekv, false);
    } else if (bf16) |v| {
        try g.mv(&x.p.glue, e, b.emb, v.w, b.ekv, x.rows, v.k, v.n, false);
    } else {
        // Route through x.proj so M5 uses NAX decode (c=5..64) and M3 uses tiled/MMA FP8 (c=6..64).
        try x.proj(e, b.emb, w.wkv, b.ekv, false);
    }
    e.barrier();
    try eng.encodeGate(p, e, cv(eng.Ref, streams), cv(eng.Ref, b.ekv), cv(eng.Ref, w.q), cv(eng.Ref, w.k), cv(eng.Ref, b.mask), cv(eng.Ref, b.gate), call);
    e.barrier();
    try eng.encodeAdd(p, e, cv(eng.Ref, streams), cv(eng.Ref, b.ekv), cv(eng.Ref, b.gate), cv(eng.Ref, streams), call);
    e.barrier();
}

/// The streams after the last layer collapsed by its pre mix, the final norm, the head: logits [rows][vocab] fp32.
pub fn encodeHead(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs) !void {
    const c = x.c;
    const gp = &x.p.glue;
    const last = m.layers.len % 2;
    cl.hcpre(x.p, e, b.streams[last], b.pres[last], b.hf, x.rows, c.hidden);
    e.barrier();
    g.rmsnorm(gp, e, b.hf, m.top.norm, b.hfn, x.rows, c.hidden, c.eps);
    e.barrier();
    if (m.top.head_x3) |h| return x.x3Proj(e, h, b.hfn, b.logits, true);
    if (m.top.head_lbf11) |hl| if (x.p.lbf11) |*lb| if (x.rows <= 16) {
        lb.encode(e, b.hfn.buf, b.hfn.off, hl, b.logits.buf, b.logits.off, x.rows, c.hidden, c.vocab, 0, 0, 1, true, false);
        return;
    };
    if (m.top.head_screen) |hs| if (m.head_screen_query) |q| if (q.requiredK()) |k_req| {
        const o = pipelines.fold;
        o.headI8ScreenRescore(
            &x.p.fold,
            e,
            cv(o.Ref, b.hfn),
            cv(o.Ref, hs.q_codes),
            cv(o.Ref, hs.scales),
            cv(o.Ref, hs.c_bounds),
            cv(o.Ref, m.top.head),
            cv(o.Ref, b.logits),
            x.rows,
            c.hidden,
            c.vocab,
            @intCast(k_req),
            1024,
        );
        return;
    };
    const mma_call: pipelines.mv_mma.Call = .{ .k = c.hidden, .n = c.vocab, .rows = x.rows, .out = .f32 };
    if (pipelines.mv_mma.takesNax(&x.p.mv_mma, mma_call) or (x.rows >= 9 and c.hidden >= 32)) {
        return pipelines.mv_mma.encode(&x.p.mv_mma, e, cv(pipelines.mv_mma.Ref, b.hfn), cv(pipelines.mv_mma.Ref, m.top.head), cv(pipelines.mv_mma.Ref, b.logits), mma_call);
    }
    try g.mv(gp, e, b.hfn, m.top.head, b.logits, x.rows, c.hidden, c.vocab, true);
}

/// The whole decode forward in one encoder (serial or concurrent), after `prepare` and the scratch's row records.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs) !void {
    if (m.first_layer + m.layers.len != x.c.layers) return error.LayerOrder;
    if (x.rows == 0 or x.rows > R or x.rows != x.total()) return error.BadRows;
    var kvg: ctx_.KvGatherState = .{ .enabled = ctx_.kvReuseGatherEnabled() };
    var x_run = x.*;
    if (x_run.kv_gather == null) x_run.kv_gather = &kvg;
    if (x_run.kv_mean == null) x_run.kv_mean = m.kv_mean;
    segs.declare(&x_run, e);
    if (m.first_layer == 0) {
        try encodeEmbed(&x_run, e, m, b);
        e.barrier();
    }
    for (0..m.layers.len) |i| try encodeLayer(&x_run, e, m, b, i);
    try encodeHead(&x_run, e, m, b);
}

/// Command buffers a round of `run` is cut into: 3 CBs aligned to Engram layers (L0 | L1..13 | L14..42+head)
/// so CB0 submits in <50us with ZERO Engram wait while Engram L1 & L14 overlap GPU execution, cutting 2 CB seams!
pub const buffers = 3;
/// Layers in a round's first command buffer: L0 only so GPU starts immediately before Engram L1 lands.
pub const first_layers = 1;

/// The end of the command buffer starting at layer `lo` of `n`: aligned to Engram L1 (lo=1) and L14 (lo=14).
pub fn chunkEnd(lo: usize, n: usize) usize {
    if (lo == 0) return @min(first_layers, n);
    if (lo == first_layers and n > 14) return 14;
    return n;
}

/// The decode forward in about `buffers` command buffers, each committed once encoded; waits for the last.
pub fn run(x: *const Ctx, q: mtl.Queue, m: Model, b: *const Bufs) !void {
    return runWith(x, q, m, b, .{ .ctx = undefined });
}

/// A forward's side work: Engram rows written just before the buffer that reads them, work queued after the last.
pub const Hooks = struct {
    ctx: *anyopaque,
    rows: ?*const fn (ctx: *anyopaque, li: usize) anyerror!void = null,
    then: ?*const fn (ctx: *anyopaque) void = null,
};

/// `run` with `h`'s Engram rows and queued work.
pub fn runWith(x: *const Ctx, q: mtl.Queue, m: Model, b: *const Bufs, h: Hooks) !void {
    return runTimed(x, q, m, b, h, null);
}

pub fn runTimed(x: *const Ctx, q: mtl.Queue, m: Model, b: *const Bufs, h: Hooks, rec: ?*round_prof.Round) !void {
    return runTail(x, q, m, b, h, rec, true);
}

/// Tail-capable forward runner: runs `m.first_layer .. c.layers` and optionally skips the output head (CED replay).
pub fn runTail(x: *const Ctx, q: mtl.Queue, m: Model, b: *const Bufs, h: Hooks, rec: ?*round_prof.Round, run_head: bool) !void {
    if (m.first_layer + m.layers.len != x.c.layers) return error.LayerOrder;
    if (x.rows == 0 or x.rows > R or x.rows != x.total()) return error.BadRows;
    var cbs: [max_buffers]mtl.CommandBuffer = undefined;
    var n: usize = 0;
    defer for (cbs[0..n]) |cb| cb.release();
    const t0 = round_clock_prof.begin();
    var name: [24]u8 = undefined;
    q.roundBegin(std.fmt.bufPrint(&name, "decode {d} rows", .{x.rows}) catch "decode");
    var committed: [max_buffers]u64 = undefined;
    var engram_held = (h.rows != null and m.dynamoe != null);
    if (engram_held) m.dynamoe.?.setEngramBusy(true);
    defer if (engram_held) m.dynamoe.?.setEngramBusy(false);
    var kvg: ctx_.KvGatherState = .{ .enabled = ctx_.kvReuseGatherEnabled() };
    var x_run = x.*;
    if (x_run.kv_gather == null) x_run.kv_gather = &kvg;
    if (x_run.kv_mean == null) x_run.kv_mean = m.kv_mean;
    var lo: usize = 0;
    while (true) {
        const hi = chunkEnd(lo, m.layers.len);
        if (n == max_buffers) return error.TooManyBuffers;
        const cb = q.commandBufferUnretained();
        const e = cb.compute(.concurrent);
        segs.declareRange(&x_run, e, m.first_layer + lo, m.first_layer + hi);
        const ok = encodeRange(&x_run, e, m, b, lo, hi, run_head);
        e.end();
        ok catch |err| {
            if (n > 0) cbs[n - 1].wait();
            return err;
        };
        if (h.rows) |f| for (x.c.engram_layers.items(), 0..) |id, li| if (id >= m.first_layer + lo and id < m.first_layer + hi) f(h.ctx, li) catch |err| {
            if (n > 0) cbs[n - 1].wait();
            return err;
        };
        if (rec) |r| committed[n] = r.now();
        cb.commit();
        cbs[n] = cb.retain();
        n += 1;
        if (hi == m.layers.len) break;
        lo = hi;
    }
    if (engram_held) {
        m.dynamoe.?.setEngramBusy(false);
        engram_held = false;
    }
    if (rec) |r| r.lap(.encode);
    if (h.then) |f| f(h.ctx);
    cbs[n - 1].wait();
    q.roundEnd();
    if (m.dynamoe) |dm| dm.stepAndCommit(m.layers, false);
    if (t0) |t| round_clock_prof.end(t, x.rows, cbs[0], cbs[n - 1]);
    if (rec) |r| {
        r.lap(.wait);
        bookBuffers(r, cbs[0..n], committed[0..n]);
        r.skip();
    }
    for (cbs[0..n]) |cb| if (cb.failure()) |msg| {
        std.debug.print("dsv41 metal window failed: {s}\n", .{msg});
        return error.CommandBufferFailed;
    };
}

const max_buffers = round_prof.max_cbs;

/// Each buffer's span on the GPU's clock, the idle time between them, and its wall time from commit to now.
fn bookBuffers(r: *round_prof.Round, cbs: []const mtl.CommandBuffer, committed: []const u64) void {
    const done = r.now();
    var prev_end: f64 = 0;
    for (cbs, committed, 0..) |cb, at, i| {
        const t0 = cb.gpuStart();
        const t1 = cb.gpuEnd();
        r.buffer(done -| at, secondsNs(t1 - t0));
        r.book(.gpu, secondsNs(t1 - t0));
        if (i > 0) r.book(.gap, secondsNs(t0 - prev_end));
        prev_end = t1;
    }
    r.book(.commit_done, done -| committed[0]);
}

const secondsNs = round_prof.secondsNs;

/// Layers lo .. hi of the forward, the embedding before layer 0 (full model only) and the head after the last.
fn encodeRange(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs, lo: usize, hi: usize, run_head: bool) !void {
    if (lo == 0 and m.first_layer == 0) {
        try encodeEmbed(x, e, m, b);
        e.barrier();
    }
    const can_fuse = layer.wide(x.c.hidden) and x.rows >= 5;
    for (lo..hi) |i| {
        const cur_eng = std.mem.indexOfScalar(u32, x.c.engram_layers.items(), m.layers[i].layer) != null;
        const prev_ok = i > lo and m.layers[i - 1].x3 == null;
        const pre_done = can_fuse and prev_ok and !cur_eng;
        const next_w: ?Ref = if (can_fuse and i + 1 < hi and m.layers[i].x3 == null and std.mem.indexOfScalar(u32, x.c.engram_layers.items(), m.layers[i + 1].layer) == null)
            m.layers[i + 1].attn_norm
        else
            null;
        try encodeLayerFused(x, e, m, b, i, pre_done, next_w);
    }
    if (run_head and hi == m.layers.len) try encodeHead(x, e, m, b);
}

test "a round's command buffers: one layer, then two parts (split at second Engram layer 14)" {
    var lo: usize = 0;
    var ends: [8]usize = undefined;
    var n: usize = 0;
    while (lo < 43) : (n += 1) {
        lo = chunkEnd(lo, 43);
        ends[n] = lo;
    }
    try std.testing.expectEqualSlices(usize, &.{ 1, 14, 43 }, ends[0..n]);
    try std.testing.expectEqual(@as(usize, 1), chunkEnd(0, 1));
}

test "an Engram call of the release: 24 hash columns, a key per stream and the value" {
    const c: Config = .{};
    const call = engramCall(&c, 3);
    try std.testing.expectEqual(@as(u32, 24), call.cols);
    try std.testing.expectEqual(@as(u32, 25600), call.n);
}
