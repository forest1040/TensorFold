//! The MTP head on the drafting rank: its forward over (residual streams, next token) rows, and greedy draft chains.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const mixers = @import("mixers.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;

pub const Out = forward.Out;

/// The head's caches: one sparse layer at the whole model's heads.
pub fn caches(
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    h: *const model.Head,
    cap: usize,
    act: model.Kind,
    eos: i64,
) !cache.Caches {
    return cachesQ8(gpa, d, h, cap, act, eos, false);
}

pub fn cachesQ8(
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    h: *const model.Head,
    cap: usize,
    act: model.Kind,
    eos: i64,
    kv_q8: bool,
) !cache.Caches {
    return cache.Caches.initQ8(gpa, d, h.dims, &.{false}, cap, act, eos, kv_q8);
}

/// The head's caches under explicit `host_kv`: mapped host sparse KV when true, device VRAM otherwise.
pub fn cachesWith(
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    l: *const hip.Launcher,
    stream: hip.Stream,
    h: *const model.Head,
    cap: usize,
    act: model.Kind,
    eos: i64,
    host_kv: bool,
) !cache.Caches {
    if (host_kv) return cache.Caches.initHost(gpa, d, l, stream, h.dims, &.{false}, cap, act, eos, 0);
    return caches(gpa, d, h, cap, act, eos);
}

/// `segs`' tokens over `streams` from each segment's `pos`; `prompt`: a chunk's rows, caches only, outputs unread.
pub fn run(
    ops: Ops,
    prompt: bool,
    m: *const model.Model,
    host: *forward.Host,
    segs: []const forward.Seg,
    streams: Tensor,
    ones: hip.DeviceBuffer,
) !Out {
    var o = ops;
    o.window = !prompt;
    o.prefill = prompt;
    const w = &m.mtp.?;
    const d = w.dims;
    var rows: usize = 0;
    for (segs) |g| rows += g.tokens.len;
    if (rows * d.streams * m.act.size() > ones.len) return error.HeadRowsPastOnes;
    const ids = try host.gpa.alloc(i32, rows);
    defer host.gpa.free(ids);
    const at_pos = try host.gpa.alloc(i32, rows);
    defer host.gpa.free(at_pos);
    var at: usize = 0;
    for (segs) |g| {
        for (g.tokens, 0..) |t, r| {
            if (t >= d.vocab) return error.InvalidToken; // embed reads the table at id unchecked
            ids[at + r] = @intCast(t);
            at_pos[at + r] = @intCast(g.pos + r);
        }
        g.c.pooled = @min(g.c.pooled, g.pos / d.index_ratio);
        at += g.tokens.len;
    }
    const dev_ids = try host.put(o, std.mem.sliceAsBytes(ids));
    const dev_pos = try host.put(o, std.mem.sliceAsBytes(at_pos));
    const emb = try take(o, m.act, rows * d.hidden);
    try o.embedRows(m.embed, dev_ids, rows, emb);
    const en = try take(o, m.act, rows * d.hidden);
    try o.rms(emb, w.e_norm, en, rows, d.hidden, d.eps);
    const e = try o.project(en, w.fc_e, rows, false);
    const hn = try take(o, m.act, rows * d.wide());
    const waves = try take(o, .f32, rows * hip.Launcher.fn_wide_waves);
    try o.l.fn_rms_wide(
        @ptrFromInt(streams.ptr),
        @ptrFromInt(w.h_norm),
        @ptrFromInt(hn.ptr),
        @ptrFromInt(waves.ptr),
        @backingInt(m.act),
        @intCast(rows),
        @intCast(d.wide()),
        d.eps,
        o.stream,
    );
    const h = try o.project(hn, w.fc_h, rows * d.streams, false);
    const x = try take(o, m.act, rows * d.wide());
    const l = w.layer;
    // the embedding broadcast over the streams: h += round(e * 1) per stream, then the layer's first norm
    try forward.hcNorm(o, m, h, e, .{ .ptr = ones.base(), .kind = m.act }, x, l.ahc.scale, rows);
    const inject = try take(o, m.act, rows * d.streams);
    const mixed = try forward.hcPre(o, m, l.ahc, x, rows, inject);
    if (prompt) {
        // a prompt's rows: only the layer's caches are read later (its first draw runs the last row as a window)
        try mixers.sparseKeys(o, m, d, l.mixer.sparse, segs, 0, mixed, rows, dev_pos);
        for (segs) |g| g.c.pooled = (g.pos + g.tokens.len) / d.index_ratio;
        return .{ .mixed = x, .streams = h };
    }
    const branch = try mixers.sparse(o, m, d, l.mixer.sparse, segs, 0, mixed, rows, dev_pos, host, null);
    try forward.hcNorm(o, m, h, branch, inject, x, l.mhc.scale, rows);
    const mixed2 = try forward.hcPre(o, m, l.mhc, x, rows, inject);
    const y = try hip.moe.run(o, m.act, l.moe, mixed2, rows, prompt);
    try forward.hcNorm(o, m, h, y, inject, x, w.mix.scale, rows);
    for (segs) |g| g.c.pooled = (g.pos + g.tokens.len) / d.index_ratio;
    return .{ .mixed = try forward.hcPre(o, m, w.mix, x, rows, null), .streams = h };
}

/// Adaptive script-range draft-vocabulary prefix limit (omlx #6260 / TF_FLASHNEXT_HIP_DRAFT_VOCAB).
/// - "auto": picks smallest prefix tier covering `max_token_id` (32768 -> 65536 -> 131072 -> full),
///   shrinking the MTP lm_head GEMV by 4-7.5x on ASCII/code/Latin while preserving 0-byte greedy parity!
/// - integer N: fixed prefix N (with fallback_full -> full_n when a round emits > N).
pub fn draftVocabLimitForMax(full_n: u32, max_token_id: u32, fallback_full: bool) u32 {
    if (fallback_full) return full_n;
    const raw = std.c.getenv("TF_FLASHNEXT_HIP_DRAFT_VOCAB") orelse return full_n;
    const s = std.mem.span(raw);
    if (s.len == 0) return full_n;
    if (std.mem.eql(u8, s, "auto")) {
        const tiers = [_]u32{ 32768, 65536, 131072 };
        for (tiers) |tier| {
            if (tier < full_n and max_token_id < tier) return tier;
        }
        return full_n;
    }
    const v = std.fmt.parseInt(u32, s, 10) catch return full_n;
    if (v == 0 or v >= full_n) return full_n;
    return v;
}

pub fn draftVocabLimit(full_n: u32, fallback_full: bool) u32 {
    return draftVocabLimitForMax(full_n, 0, fallback_full);
}

/// Each mixed row's greedy draft token and probability; `window` for a shared round's rows, else a prompt's.
pub fn draws(
    ops: Ops,
    m: *const model.Model,
    host: *forward.Host,
    s: hip.Stream,
    mixed: Tensor,
    rows: usize,
    ids: []const u32,
    out: []u32,
    probs: []f32,
    window: bool,
) !void {
    return drawsAdaptive(ops, m, host, s, mixed, rows, ids, out, probs, window, false);
}

pub fn drawsAdaptive(
    ops: Ops,
    m: *const model.Model,
    host: *forward.Host,
    s: hip.Stream,
    mixed: Tensor,
    rows: usize,
    ids: []const u32,
    out: []u32,
    probs: []f32,
    window: bool,
    fallback_full: bool,
) !void {
    return drawsAdaptiveTier(ops, m, host, s, mixed, rows, ids, out, probs, window, 0, fallback_full);
}

pub fn drawsAdaptiveTier(
    ops: Ops,
    m: *const model.Model,
    host: *forward.Host,
    s: hip.Stream,
    mixed: Tensor,
    rows: usize,
    ids: []const u32,
    out: []u32,
    probs: []f32,
    window: bool,
    max_token_id: u32,
    fallback_full: bool,
) !void {
    const got = try drawQueuedAdaptiveTier(ops, m, host, s, mixed, rows, window, max_token_id, fallback_full);
    return finishDraws(s, got, ids, out, probs);
}

pub const Drawn = struct { bytes: []u8, rows: usize };

/// The original draw kernels and download queued together; the caller owns the staging until finishDraws.
pub fn drawQueued(ops: Ops, m: *const model.Model, host: *forward.Host, s: hip.Stream, mixed: Tensor, rows: usize, window: bool) !Drawn {
    return drawQueuedAdaptiveTier(ops, m, host, s, mixed, rows, window, 0, false);
}

pub fn drawQueuedAdaptive(ops: Ops, m: *const model.Model, host: *forward.Host, s: hip.Stream, mixed: Tensor, rows: usize, window: bool, fallback_full: bool) !Drawn {
    return drawQueuedAdaptiveTier(ops, m, host, s, mixed, rows, window, 0, fallback_full);
}

pub fn drawQueuedAdaptiveTier(ops: Ops, m: *const model.Model, host: *forward.Host, s: hip.Stream, mixed: Tensor, rows: usize, window: bool, max_token_id: u32, fallback_full: bool) !Drawn {
    var o = ops;
    o.window = window;
    const w = &m.mtp.?;
    var draft_mat = w.draft;
    draft_mat.n = draftVocabLimitForMax(w.draft.n, max_token_id, fallback_full);
    const logits = try o.project(mixed, draft_mat, rows, false);
    const arg = try o.arena.of(i32, 2 * rows);
    try o.argmaxRows(logits, rows, draft_mat.n, arg);
    try o.tokenProb(logits, rows, draft_mat.n, arg, arg + rows * 4);
    const at = std.mem.alignForward(usize, host.used, 16);
    const bytes = host.staging.bytes[at..][0 .. 2 * rows * 4];
    try hip.runtime.check(host.d.api.hipMemcpyDtoHAsync(bytes.ptr, @ptrFromInt(arg), 2 * rows * 4, s.handle));
    return .{ .bytes = bytes, .rows = rows };
}

pub fn finishDraws(s: hip.Stream, got: Drawn, ids: []const u32, out: []u32, probs: []f32) !void {
    try s.synchronize();
    const bytes = got.bytes;
    const rows = got.rows;
    const words = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(bytes)));
    for (out[0..rows], probs[0..rows], words[0..rows], words[rows..]) |*t, *p, i, f| {
        t.* = ids[i];
        p.* = @bitCast(f);
    }
}
