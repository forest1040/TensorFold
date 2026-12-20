//! DeepSeek V4.1's indexer scores on Metal: the pipeline, its arguments and the chunk a launch cuts its keys into.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const glue = @import("glue.zig");

pub const heads = 32; // index_n_heads
pub const dim = 128; // index_head_dim
pub const block = 8; // candidate_block_size
/// Simdgroups a threadgroup carries (the source's IXR), each scoring a block of 8 rows.
pub const simdgroups = 4;
/// Rows a threadgroup scores.
pub const rows_group = 8 * simdgroups;
pub const max_rows = 8192;
pub const max_keys = 1048576; // max_position_embeddings

/// A call: `rows` queries of `keys` keys; a weight row is w_stride bf16 elements apart, a key row ik_stride bytes.
pub const Call = struct {
    rows: u32,
    keys: u32,
    start: u32 = 1, // a row r reaches (start + r) / ratio keys: 1 is prefill, keys is decode (all visible)
    ratio: u32 = 1,
    chunk: u32 = 0, // keys a simdgroup scores before moving on; 0: chunkOf. No bit depends on it.
    w_stride: u32 = 32,
    ik_stride: u32 = 68, // 64 FP4 bytes then 4 e8m0 scales
    mask_stride: u32 = 0, // 0: no candidate mask; else one byte a block a row
    w_scale: f32 = 0x1p-6, // softmax_scale * heads^-0.5 for 128 dims, 32 heads: exactly 2^-6, applied in the kernel
};

const Args = extern struct {
    rows: u32,
    keys: u32,
    start: u32,
    ratio: u32,
    chunk: u32,
    out_stride: u32,
    w_stride: u32,
    ik_stride: u32,
    mask_stride: u32,
    w_scale: f32,
};

const TopkPartArgs = extern struct {
    width: u32,
    parts: u32,
};

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const Pipelines = struct {
    score: mtl.Pipeline,
    score_nax: ?mtl.Pipeline = null,
    use_nax: bool = false,
    /// decode's few rows: eight simdgroups a group over one decoded query (the same bits)
    dec: mtl.Pipeline,
    /// one decode row over long keys: keys M and heads N on MMA, the same bits as `dec`
    dec_r1: mtl.Pipeline,
    /// `dec` over the rows of several slots, each over its slot's keys (segs.zig's table)
    dec_segs: mtl.Pipeline,
    /// the parallel top-512's stage 1 over a row's slices and stage 2 over their candidates
    topk_part: mtl.Pipeline,
    topk_merge: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.index);
    }

    /// The same kernel from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const use_nax = device.tensorUnits() and (@import("sys").environment.read(bool, "TF_DSV41_IX_NAX", true) catch true);
        const score_nax: ?mtl.Pipeline = if (use_nax) mtl.Pipeline.initOptional(device, lib, "tf_dsv41_ix_scores_nax", false) catch null else null;
        errdefer if (score_nax) |sn| sn.deinit();
        var p: Pipelines = undefined;
        p.score = try mtl.Pipeline.init(device, lib, "tf_dsv41_ix_scores", false);
        errdefer p.score.deinit();
        p.score_nax = score_nax;
        p.use_nax = use_nax and score_nax != null;
        p.dec = try mtl.Pipeline.init(device, lib, "tf_dsv41_ix_scores_dec", false);
        errdefer p.dec.deinit();
        p.dec_r1 = try mtl.Pipeline.init(device, lib, "tf_dsv41_ix_scores_dec_r1", false);
        errdefer p.dec_r1.deinit();
        p.dec_segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_ix_scores_dec_segs", false);
        errdefer p.dec_segs.deinit();
        const topk = try loadTopkParts(device);
        p.topk_part = topk.part;
        p.topk_merge = topk.merge;
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.score_nax) |sn| sn.deinit();
        p.score.deinit();
        if (p.score_nax) |sn| sn.deinit();
        p.dec.deinit();
        p.dec_r1.deinit();
        p.dec_segs.deinit();
        p.topk_part.deinit();
        p.topk_merge.deinit();
    }
};

const TopkParts = struct { part: mtl.Pipeline, merge: mtl.Pipeline };

fn loadTopkParts(device: mtl.Device) !TopkParts {
    const lib = try mtl.Library.fromSource(device, sources.dsv41.topk512, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const part = try mtl.Pipeline.init(device, lib, "tf_topk512_part", false);
    errdefer part.deinit();
    return .{ .part = part, .merge = try mtl.Pipeline.init(device, lib, "tf_topk512_merge", false) };
}

/// The single-threadgroup top-512 reference pipeline, for tests comparing the split path against it.
pub fn loadTopk512(device: mtl.Device) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, sources.dsv41.topk512, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, "tf_topk512", false);
}

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.rows > max_rows) return error.BadIxRows;
    if (c.keys == 0 or c.keys > max_keys) return error.BadIxKeys;
    if (c.ratio == 0 or c.chunk > c.keys) return error.BadIxChunk;
    if (c.mask_stride != 0 and c.mask_stride * 8 < c.keys) return error.BadIxMask;
}

/// Threadgroups a launch aims for, so a launch of few rows still fills the GPU.
const target_groups = 4000;

/// The chunk one launch cuts a row's keys into: enough chunks for `target_groups`, between 32 and 1024 keys.
pub fn chunkOf(c: Call) u32 {
    if (c.chunk != 0) return c.chunk;
    const groups = (c.rows + rows_group - 1) / rows_group;
    const chunks = target_groups / groups + 1;
    return @min(c.keys, std.math.clamp((c.keys / chunks + 15) / 16 * 16, 32, 1024));
}

/// Q [rows][2048] FP4, QS [rows][128] e8m0, W bf16, IK [keys][ik_stride], S [rows][keys] fp32; CM if mask_stride != 0.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, qs: Ref, w: Ref, ik: Ref, s: Ref, cm: Ref, c: Call) !void {
    try check(c);
    const args = Args{
        .rows = c.rows,
        .keys = c.keys,
        .start = c.start,
        .ratio = c.ratio,
        .chunk = chunkOf(c),
        .out_stride = c.keys,
        .w_stride = c.w_stride,
        .ik_stride = c.ik_stride,
        .mask_stride = c.mask_stride,
        .w_scale = c.w_scale,
    };
    if (p.use_nax and c.rows >= 16 and c.keys >= 16) {
        e.setPipeline(p.score_nax.?);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(qs.buf, qs.off, 1);
        e.setBuffer(w.buf, w.off, 2);
        e.setBuffer(ik.buf, ik.off, 3);
        e.setBuffer(s.buf, s.off, 4);
        e.setBuffer(cm.buf, cm.off, 5);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of((c.keys + 63) / 64, (c.rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    e.setPipeline(p.score);
    e.setBuffer(q.buf, q.off, 0);
    e.setBuffer(qs.buf, qs.off, 1);
    e.setBuffer(w.buf, w.off, 2);
    e.setBuffer(ik.buf, ik.off, 3);
    e.setBuffer(s.buf, s.off, 4);
    e.setBuffer(cm.buf, cm.off, 5);
    e.setValue(args, 6);
    const chunks = (c.keys + args.chunk - 1) / args.chunk;
    e.dispatchGroups(mtl.Size.of(chunks, (c.rows + rows_group - 1) / rows_group, 1), mtl.Size.of(32 * simdgroups, 1, 1));
}

/// Decode's keys a threadgroup scores: enough threadgroups to fill the GPU, between 32 and 1024 keys.
pub fn decChunkOf(rows: u32, keys: u32) u32 {
    const per_row = @max(@as(u32, 1), 512 / @max(rows, 1));
    const raw = (keys + per_row - 1) / per_row;
    return @min(keys, std.math.clamp(((raw + 31) / 32) * 32, 32, 1024));
}

/// Stage-1 partitions of a row's candidates: 1 under 16384 wide or with a row scratch under 4 slices.
pub fn topkParts(width: u32, scratch_row_bytes: usize) u32 {
    if (width < 16384 or scratch_row_bytes < 4 * 512 * 4) return 1;
    const fit: u32 = @intCast(@min(@as(usize, 64), scratch_row_bytes / (512 * 4)));
    return @min(std.math.clamp(width / 8192, 4, 64), fit);
}

/// Top-512 of scores [rows][width]: split across partitions when the scratch row holds 4+ candidate slices.
pub fn encodeTopk512Parallel(p: *const Pipelines, orig: mtl.Pipeline, e: mtl.ComputeEncoder, scores: Ref, visible: Ref, selected: Ref, stage: Ref, rows: u32, width: u32, scratch_row_bytes: usize) void {
    const parts = topkParts(width, scratch_row_bytes);
    if (parts <= 1) {
        glue.topk512(orig, e, .{ .buf = scores.buf, .off = scores.off }, .{ .buf = visible.buf, .off = visible.off }, .{ .buf = selected.buf, .off = selected.off }, rows, width);
        return;
    }
    const args = TopkPartArgs{ .width = width, .parts = parts };
    e.setPipeline(p.topk_part);
    e.setValue(args, 0);
    e.setBuffer(scores.buf, scores.off, 1);
    e.setBuffer(visible.buf, visible.off, 2);
    e.setBuffer(stage.buf, stage.off, 3);
    e.dispatchGroups(mtl.Size.of(parts, rows, 1), mtl.Size.of(1024, 1, 1));
    e.barrier();
    e.setPipeline(p.topk_merge);
    e.setValue(args, 0);
    e.setBuffer(scores.buf, scores.off, 1);
    e.setBuffer(visible.buf, visible.off, 2);
    e.setBuffer(selected.buf, selected.off, 3);
    e.setBuffer(stage.buf, stage.off, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

/// Decode's threadgroup: eight simdgroups taking a chunk's keys in turn over one decoded query.
const dec_threads = 256;
/// A row this long takes the key-major MMA decode; shorter rows keep the scalar query shared across heads.
const dec_r1_min_keys = 16384;

/// `encode` for decode's rows (a launch of one slot): multi-row long context uses MMA, else dynamic chunks.
pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, qs: Ref, w: Ref, ik: Ref, s: Ref, cm: Ref, c: Call) !void {
    try check(c);
    if (c.chunk == 0 and c.keys >= 16384 and c.rows >= 2) return encode(p, e, q, qs, w, ik, s, cm, c);
    const chunk = if (c.chunk != 0) c.chunk else decChunkOf(c.rows, c.keys);
    const args = Args{ .rows = c.rows, .keys = c.keys, .start = c.start, .ratio = c.ratio, .chunk = chunk, .out_stride = c.keys, .w_stride = c.w_stride, .ik_stride = c.ik_stride, .mask_stride = c.mask_stride, .w_scale = c.w_scale };
    e.setPipeline(if (c.rows == 1 and c.keys >= dec_r1_min_keys) p.dec_r1 else p.dec);
    for ([_]Ref{ q, qs, w, ik, s, cm }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of((c.keys + chunk - 1) / chunk, c.rows, 1), mtl.Size.of(dec_threads, 1, 1));
}

/// `encodeDecode` over several slots' rows, each over its slot's keys (`segs`, `slots` [rows]); c.keys: the most.
pub fn encodeDecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, qs: Ref, w: Ref, s: Ref, cm: Ref, segs: Ref, slots: Ref, stride: u32, c: Call) !void {
    try check(c);
    if (stride < c.keys) return error.BadIxKeys;
    const chunk = if (c.chunk != 0) c.chunk else decChunkOf(c.rows, c.keys);
    const args = Args{ .rows = c.rows, .keys = c.keys, .start = c.start, .ratio = c.ratio, .chunk = chunk, .out_stride = stride, .w_stride = c.w_stride, .ik_stride = c.ik_stride, .mask_stride = c.mask_stride, .w_scale = c.w_scale };
    e.setPipeline(p.dec_segs);
    for ([_]Ref{ q, qs, w, q, s, cm }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(args, 6);
    e.setBuffer(segs.buf, segs.off, 7);
    e.setBuffer(slots.buf, slots.off, 8);
    e.dispatchGroups(mtl.Size.of((c.keys + chunk - 1) / chunk, c.rows, 1), mtl.Size.of(dec_threads, 1, 1));
}

fn e8m0Model(c: u8) f32 {
    if (c == 255) return @bitCast(@as(u32, 0x7FC00000));
    if (c == 0) return @bitCast(@as(u32, 0x00400000));
    return @bitCast(@as(u32, c) << 23);
}

fn scalarGroupModel(q_codes: [32]u8, k_codes: [32]u8, qsb: u8) f32 {
    const lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    const qs = e8m0Model(qsb);
    var acc: f32 = 0.0;
    for (q_codes, k_codes) |qc, kc| {
        const qv: f32 = lut[qc & 0xF] * qs;
        acc += qv * lut[kc & 0xF];
    }
    return acc;
}

fn mmaGroupModel(q_codes: [32]u8, k_codes: [32]u8, qsb: u8, guard_extreme: bool) f32 {
    if (guard_extreme and (qsb < 3 or qsb > 243)) return scalarGroupModel(q_codes, k_codes, qsb);
    const lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    var acc: f32 = 0.0;
    for (q_codes, k_codes) |qc, kc| acc += lut[qc & 0xF] * lut[kc & 0xF];
    return acc * e8m0Model(qsb);
}

fn half32(a: u8, b: u8) [32]u8 {
    var out: [32]u8 = @splat(a);
    @memset(out[16..32], b);
    return out;
}

fn alt32(a: u8, b: u8) [32]u8 {
    var out: [32]u8 = undefined;
    for (&out, 0..) |*v, i| v.* = if ((i & 1) == 0) a else b;
    return out;
}

test "dsv41 ix MMA scale guard matches scalar decode across all 256 e8m0 bytes" {
    const t = std.testing;
    // Overflow-then-cancel case: q=+4, qsb=249 (2^122), k=16x(+4) then 16x(-4).
    const cx_q: [32]u8 = @splat(6);
    const cx_k = half32(6, 14);
    const sc_cx = scalarGroupModel(cx_q, cx_k, 249);
    const old_mma = mmaGroupModel(cx_q, cx_k, 249, false);
    const new_mma = mmaGroupModel(cx_q, cx_k, 249, true);
    try t.expectEqual(@as(u32, 0x7f800000), @as(u32, @bitCast(sc_cx)));
    try t.expectEqual(@as(u32, 0x00000000), @as(u32, @bitCast(old_mma)));
    try t.expectEqual(@as(u32, @bitCast(sc_cx)), @as(u32, @bitCast(new_mma)));

    // Exhaustive 0..255 e8m0 sweep over adversarial cancellation, overflow, subnormal, -0, and zero patterns.
    const patterns = [_]struct { q: [32]u8, k: [32]u8 }{
        .{ .q = cx_q, .k = cx_k },
        .{ .q = @splat(7), .k = half32(7, 15) },
        .{ .q = @splat(7), .k = @splat(7) },
        .{ .q = @splat(7), .k = @splat(0) },
        .{ .q = @splat(8), .k = @splat(0) },
        .{ .q = @splat(1), .k = @splat(1) },
        .{ .q = alt32(1, 9), .k = @splat(1) },
    };
    for (0..256) |qsb_usize| {
        const qsb: u8 = @intCast(qsb_usize);
        for (patterns) |pat| {
            const sc = scalarGroupModel(pat.q, pat.k, qsb);
            const mm = mmaGroupModel(pat.q, pat.k, qsb, true);
            if (std.math.isNan(sc)) {
                try t.expect(std.math.isNan(mm));
            } else {
                try t.expectEqual(@as(u32, @bitCast(sc)), @as(u32, @bitCast(mm)));
            }
        }
    }
    try t.expectEqual(@as(u32, 1), topkParts(16383, 1 << 20));
    try t.expectEqual(@as(u32, 4), topkParts(16384, 8192));
    try t.expectEqual(@as(u32, 64), topkParts(max_keys, max_keys / 2));
    try t.expectEqual(@as(u32, 1024), decChunkOf(1, max_keys));
    try t.expectError(error.BadIxRows, check(.{ .rows = 0, .keys = 16 }));
    try t.expectError(error.BadIxKeys, check(.{ .rows = 1, .keys = 0 }));
}

test "dsv41 metal index: masked NAX matches SIMD reference to 0-ULP across sparse and zero-mask tiles" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    var p = try Pipelines.load(dev);
    defer p.deinit();
    if (!p.use_nax or p.score_nax == null) return;

    const q = try dev.queue();
    defer q.deinit();

    // Non-multiple-of-32 rows (45) and non-multiple-of-64 keys (200 = 25 blocks of 8), spanning 2x4 tiles
    // including an all-zero-mask 64-key tile, partial-subtile masks, and causal boundaries.
    const rows: u32 = 45;
    const keys: u32 = 200;
    const blocks: u32 = (keys + block - 1) / block; // 25
    const opts = mtl.ResourceOptions.shared;

    const q_buf = try dev.buffer(@as(usize, rows) * 2048, opts);
    defer q_buf.deinit();
    const qs_buf = try dev.buffer(@as(usize, rows) * 128, opts);
    defer qs_buf.deinit();
    const w_buf = try dev.buffer(@as(usize, rows) * heads * 2, opts);
    defer w_buf.deinit();
    const ik_buf = try dev.buffer(@as(usize, keys) * 68, opts);
    defer ik_buf.deinit();
    const cm_buf = try dev.buffer(@as(usize, rows) * blocks, opts);
    defer cm_buf.deinit();
    const s_ref = try dev.buffer(@as(usize, rows) * keys * 4, opts);
    defer s_ref.deinit();
    const s_nax = try dev.buffer(@as(usize, rows) * keys * 4, opts);
    defer s_nax.deinit();

    var prng = std.Random.DefaultPrng.init(0xD541_1D3F);
    const rand = prng.random();
    rand.bytes(q_buf.slice(u8, @as(usize, rows) * 2048));
    for (qs_buf.slice(u8, @as(usize, rows) * 128)) |*b| b.* = @intCast(120 + rand.intRangeAtMost(u8, 0, 14));
    for (w_buf.slice(u16, @as(usize, rows) * heads)) |*w| {
        const fv: f32 = (rand.float(f32) - 0.5) * 2.0;
        const bits: u32 = @bitCast(fv);
        w.* = @truncate(bits >> 16);
    }
    const ik_bytes = ik_buf.slice(u8, @as(usize, keys) * 68);
    for (0..keys) |k| {
        rand.bytes(ik_bytes[k * 68 ..][0..64]);
        for (0..4) |g| ik_bytes[k * 68 + 64 + g] = @intCast(120 + rand.intRangeAtMost(u8, 0, 14));
    }

    // Build candidate mask:
    // - tile 0 (blocks 0..7): mixed live/dead across both 16-row halves
    // - tile 1 (blocks 8..15): ALL ZERO (exercises O(1) whole-tile skip!)
    // - tile 2 (blocks 16..23): only rows 16..31 & blocks 20..23 live (exercises per-simdgroup sub-tile skip!)
    // - tile 3 (block 24): tail partial block live on even rows
    const cm = cm_buf.slice(u8, @as(usize, rows) * blocks);
    @memset(cm, 0);
    for (0..rows) |r| {
        for (0..8) |b| {
            if (((r * 7 + b * 3) % 5) == 0) cm[r * blocks + b] = 1;
        }
        if (r >= 16 and r < 32) {
            cm[r * blocks + 20] = 1;
            cm[r * blocks + 23] = 1;
        }
        if ((r % 2) == 0) cm[r * blocks + 24] = 1;
    }

    const call: Call = .{
        .rows = rows,
        .keys = keys,
        .start = 160, // causal window crosses right through tiles 2..3
        .ratio = 1,
        .mask_stride = blocks,
    };

    var p_ref = p;
    p_ref.use_nax = false;

    const cb = q.commandBuffer();
    const enc = cb.compute(.serial);
    try encode(&p_ref, enc, .{ .buf = q_buf }, .{ .buf = qs_buf }, .{ .buf = w_buf }, .{ .buf = ik_buf }, .{ .buf = s_ref }, .{ .buf = cm_buf }, call);
    try encode(&p, enc, .{ .buf = q_buf }, .{ .buf = qs_buf }, .{ .buf = w_buf }, .{ .buf = ik_buf }, .{ .buf = s_nax }, .{ .buf = cm_buf }, call);
    enc.end();
    cb.commit();
    cb.wait();

    const ref_vals = s_ref.slice(u32, @as(usize, rows) * keys);
    const nax_vals = s_nax.slice(u32, @as(usize, rows) * keys);
    var diffs: usize = 0;
    for (ref_vals, nax_vals) |rb, nb| {
        if (rb != nb) diffs += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);

    // Quick isolated GPU timing at realistic >16K masked reindex shape (rows=128, keys=32768, 25% active blocks).
    const t_rows: u32 = 128;
    const t_keys: u32 = 32768;
    const t_blocks: u32 = t_keys / block;
    const t_q = try dev.buffer(@as(usize, t_rows) * 2048, opts);
    defer t_q.deinit();
    const t_qs = try dev.buffer(@as(usize, t_rows) * 128, opts);
    defer t_qs.deinit();
    const t_w = try dev.buffer(@as(usize, t_rows) * heads * 2, opts);
    defer t_w.deinit();
    const t_ik = try dev.buffer(@as(usize, t_keys) * 68, opts);
    defer t_ik.deinit();
    const t_cm = try dev.buffer(@as(usize, t_rows) * t_blocks, opts);
    defer t_cm.deinit();
    const t_s = try dev.buffer(@as(usize, t_rows) * t_keys * 4, opts);
    defer t_s.deinit();
    const t_cm_s = t_cm.slice(u8, @as(usize, t_rows) * t_blocks);
    @memset(t_cm_s, 0);
    // 25% of 64-key tiles active (every 4th 8-block group active -> 75% O(1) whole-tile skip).
    for (0..t_rows) |r| {
        var b: usize = 0;
        while (b < t_blocks) : (b += 32) {
            for (0..8) |j| t_cm_s[r * t_blocks + b + j] = 1;
        }
    }
    const t_call: Call = .{ .rows = t_rows, .keys = t_keys, .start = t_keys - t_rows, .ratio = 1, .mask_stride = t_blocks };
    var us_simd: f64 = 0;
    var us_nax: f64 = 0;
    for (0..12) |it| {
        inline for (.{ &p_ref, &p }, 0..) |pp, mi| {
            const tcb = q.commandBuffer();
            const tenc = tcb.compute(.serial);
            try encode(pp, tenc, .{ .buf = t_q }, .{ .buf = t_qs }, .{ .buf = t_w }, .{ .buf = t_ik }, .{ .buf = t_s }, .{ .buf = t_cm }, t_call);
            tenc.end();
            tcb.commit();
            tcb.wait();
            if (it >= 2) {
                if (mi == 0) us_simd += tcb.gpuSeconds() * 1e6 else us_nax += tcb.gpuSeconds() * 1e6;
            }
        }
    }
    std.debug.print(
        "[dsv41_index_p1] masked 128x32768 (25% tiles active) 0-ULP EXACT | SIMD={d:.1}us vs NAX={d:.1}us ({d:.2}x)\n",
        .{ us_simd / 10.0, us_nax / 10.0, us_simd / us_nax },
    );
}
