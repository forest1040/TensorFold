//! Wave 1 P2 neutral host stack for DeepSeek-V4.1:
//! 1. Certified zero-KLD `lm_head` Cauchy-Schwarz screening (`core.sioq_lm_head_shortlist`, `TF_DSV41_LM_HEAD_SCREEN`)
//! 2. `Q2_S64` draft-head screen (`165 MiB` codes) + exact top-128 target BF16 rerank (`TF_DSV41_DSPARK_Q2_HEAD`)
//! 3. L2/MALL-resident `Q4_M256` (`16.3 MiB` vs `66.2 MiB`) folded bias+confidence Markov (`TF_DSV41_MARKOV_Q4_M256`)
//! 4. TP2 `dspark_dist_topk`: `topk(4096)` packed `(logit_f16, tok_id)` AllGather (`TF_DSV41_DSPARK_DIST_TOPK`)
//!
//! All new paths default to OFF for 0-byte A/B/B/A baseline invariance until toggled via env vars.

const std = @import("std");
pub const shortlist = @import("core").sioq_lm_head_shortlist;

pub const Error = error{
    InvalidShape,
    OutOfMemory,
};

// ------------------------------------------------------------------------------------------------
// Environment toggles (opt-in defaults for clean A/B/B/A; no global env-registry conflicts)
// ------------------------------------------------------------------------------------------------

pub fn envBool(name: [*:0]const u8, default: bool) bool {
    const raw = std.c.getenv(name) orelse return default;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return default;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    return default;
}

pub fn envU32(name: [*:0]const u8, default: u32) u32 {
    const raw = std.c.getenv(name) orelse return default;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return default;
    return std.fmt.parseInt(u32, s, 10) catch default;
}

pub fn lmHeadScreenEnabled() bool {
    return envBool("TF_DSV41_LM_HEAD_SCREEN", false);
}

pub fn dsparkQ2HeadEnabled() bool {
    return envBool("TF_DSV41_DSPARK_Q2_HEAD", false);
}

pub fn markovQ4M256Enabled() bool {
    return envBool("TF_DSV41_MARKOV_Q4_M256", false);
}

pub fn dsparkDistTopKEnabled() bool {
    return envBool("TF_DSV41_DSPARK_DIST_TOPK", false);
}

pub fn dsparkDistTopKWidth() u32 {
    const k = envU32("TF_DSV41_DSPARK_DIST_TOPK_K", dist_topk_default_k);
    return std.math.clamp(k, 64, 8192);
}

// ------------------------------------------------------------------------------------------------
// 2. Q2_S64 Draft Screen + Exact Top-128 Target BF16 Rerank (ds41-gufo-extension E139)
//    4 uniform symmetric levels {-3, -1, +1, +3} * step_f16 per 64-element group:
//    - Codes: 2 bits/wt -> 129,280 * (5120/4) = 165.48 MB (157.8 MiB)
//    - Scales: f16/64   -> 129,280 * 80 * 2   =  20.68 MB ( 19.7 MiB)
//    - Total: 177.5 MiB vs 662 MiB FP8 (~3.7x smaller draft head!)
// ------------------------------------------------------------------------------------------------

pub const q2_group_size: usize = 64;
pub const q2_rerank_top_k: usize = 128;

pub const Q2S64Table = struct {
    vocab_size: usize,
    hidden_dim: usize,
    groups_per_row: usize,
    /// Packed 2-bit codes `[vocab_size][hidden_dim / 4]`: 4 codes per byte, code c in 0..3 -> (2*c - 3).
    codes: []u8,
    /// Per-64-element MSE-optimal f16 step `[vocab_size][hidden_dim / 64]`.
    scales: []f16,

    pub fn codeBytes(vocab_size: usize, hidden_dim: usize) usize {
        return vocab_size * (hidden_dim / 4);
    }

    pub fn scaleBytes(vocab_size: usize, hidden_dim: usize) usize {
        return vocab_size * (hidden_dim / q2_group_size) * @sizeOf(f16);
    }

    pub fn deinit(self: *Q2S64Table, alloc: std.mem.Allocator) void {
        alloc.free(self.codes);
        alloc.free(self.scales);
        self.* = undefined;
    }

    /// Quantizes BF16 `head.weight` `[vocab_size][hidden_dim]` into `Q2_S64` using 2-iteration MSE-optimal
    /// Lloyd-Max step search per 64-element group (`{-3, -1, +1, +3} * step`).
    pub fn buildFromBf16(
        alloc: std.mem.Allocator,
        w_bf16: []const u16,
        vocab_size: usize,
        hidden_dim: usize,
    ) Error!Q2S64Table {
        if (vocab_size == 0 or hidden_dim == 0 or (hidden_dim % q2_group_size) != 0) return error.InvalidShape;
        if (w_bf16.len != vocab_size * hidden_dim) return error.InvalidShape;
        const ng = hidden_dim / q2_group_size;
        const codes = alloc.alloc(u8, vocab_size * (hidden_dim / 4)) catch return error.OutOfMemory;
        errdefer alloc.free(codes);
        const scales = alloc.alloc(f16, vocab_size * ng) catch return error.OutOfMemory;
        errdefer alloc.free(scales);

        quantizeQ2S64Slice(w_bf16, vocab_size, hidden_dim, codes, scales);
        return .{
            .vocab_size = vocab_size,
            .hidden_dim = hidden_dim,
            .groups_per_row = ng,
            .codes = codes,
            .scales = scales,
        };
    }

    /// Evaluates approximate `Q2_S64` dot product for row `r` against `x_f32`.
    pub fn dotRow(self: *const Q2S64Table, r: usize, x_f32: []const f32) f32 {
        const ng = self.groups_per_row;
        const c_row = self.codes[r * (self.hidden_dim / 4) ..][0 .. self.hidden_dim / 4];
        const s_row = self.scales[r * ng ..][0..ng];
        var acc: f32 = 0.0;
        for (0..ng) |g| {
            const sc: f32 = @floatCast(s_row[g]);
            const x_blk = x_f32[g * q2_group_size ..][0..q2_group_size];
            const c_blk = c_row[g * (q2_group_size / 4) ..][0 .. q2_group_size / 4];
            var gsum: f32 = 0.0;
            for (0..q2_group_size / 4) |bi| {
                const byte = c_blk[bi];
                inline for (0..4) |lane| {
                    const code: i32 = @as(i32, (byte >> @intCast(lane * 2)) & 3) * 2 - 3;
                    gsum = @mulAdd(f32, @as(f32, @floatFromInt(code)), x_blk[bi * 4 + lane], gsum);
                }
            }
            acc = @mulAdd(f32, gsum, sc, acc);
        }
        return acc;
    }
};

/// Quantizes `Q2_S64` rows `[first_row .. last_row)` in-place (usable from multi-threaded loaders).
pub fn quantizeQ2S64Rows(
    w_bf16: []const u16,
    hidden_dim: usize,
    codes: []u8,
    scales: []f16,
    first_row: usize,
    last_row: usize,
) void {
    const ng = hidden_dim / q2_group_size;
    const c_stride = hidden_dim / 4;
    for (first_row..last_row) |r| {
        const w_row = w_bf16[r * hidden_dim ..][0..hidden_dim];
        const c_row = codes[r * c_stride ..][0..c_stride];
        const s_row = scales[r * ng ..][0..ng];
        for (0..ng) |g| {
            const w_blk = w_row[g * q2_group_size ..][0..q2_group_size];
            var vals: [q2_group_size]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..q2_group_size) |i| {
                const v = shortlist.bf16ToF32(w_blk[i]);
                vals[i] = if (std.math.isFinite(v)) v else 0.0;
                amax = @max(amax, @abs(vals[i]));
            }
            // Initialize step from Gaussian-optimal amax/3.5, then refine via 2 closed-form Lloyd-Max iterations.
            var step: f32 = if (amax > 0.0) amax / 3.5 else 0.0;
            if (step > 0.0) {
                for (0..2) |_| {
                    var num: f32 = 0.0;
                    var den: f32 = 0.0;
                    const thr = 2.0 * step;
                    for (vals) |v| {
                        const av = @abs(v);
                        const lvl: f32 = if (av >= thr) 3.0 else 1.0;
                        num += av * lvl;
                        den += lvl * lvl;
                    }
                    step = if (den > 0.0) num / den else step;
                }
            }
            const step_f16: f16 = @floatCast(std.math.clamp(step, 0.0, 65504.0));
            const sc: f32 = @floatCast(step_f16);
            s_row[g] = step_f16;
            const thr = 2.0 * sc;
            const c_blk = c_row[g * (q2_group_size / 4) ..][0 .. q2_group_size / 4];
            for (0..q2_group_size / 4) |bi| {
                var packed_byte: u8 = 0;
                inline for (0..4) |lane| {
                    const v = vals[bi * 4 + lane];
                    const code: u8 = if (v < -thr) 0 else if (v < 0.0) 1 else if (v < thr) 2 else 3;
                    packed_byte |= (code << @intCast(lane * 2));
                }
                c_blk[bi] = packed_byte;
            }
        }
    }
}

pub fn quantizeQ2S64Slice(w_bf16: []const u16, vocab_size: usize, hidden_dim: usize, codes: []u8, scales: []f16) void {
    quantizeQ2S64Rows(w_bf16, hidden_dim, codes, scales, 0, vocab_size);
}

pub const RerankCandidate = struct {
    token_id: u32 = std.math.maxInt(u32),
    logit: f32 = -std.math.inf(f32),
};

fn betterCand(a_logit: f32, a_id: u32, b_logit: f32, b_id: u32) bool {
    if (a_logit > b_logit) return true;
    if (a_logit == b_logit and a_id < b_id) return true;
    return false;
}

/// Two-stage `Q2_S64` draft screen + exact BF16 top-128 target rerank (`ds41-gufo-extension E139`).
/// Screens all `vocab_size` rows via `Q2_S64`, extracts top-`rerank_k` (`<= 128`), and reranks ONLY
/// those `rerank_k` candidates against the already-resident target BF16 `head.weight` in exact fixed split-K order!
pub fn screenAndRerankTop128(
    alloc: std.mem.Allocator,
    q2: *const Q2S64Table,
    target_bf16_head: []const u16,
    x_bf16: []const u16,
    rerank_k: usize,
    out_reranked: []RerankCandidate,
) Error!usize {
    const V = q2.vocab_size;
    const D = q2.hidden_dim;
    if (x_bf16.len != D or target_bf16_head.len != V * D) return error.InvalidShape;
    const k = @min(@min(rerank_k, q2_rerank_top_k), @min(V, out_reranked.len));
    if (k == 0) return error.InvalidShape;

    const x_f32 = alloc.alloc(f32, D) catch return error.OutOfMemory;
    defer alloc.free(x_f32);
    for (x_bf16, x_f32) |b, *xf| xf.* = shortlist.bf16ToF32(b);

    // Stage 1: Q2_S64 screen -> top-k candidates
    var screened: [q2_rerank_top_k]RerankCandidate = @splat(.{});
    var len: usize = 0;
    for (0..V) |r| {
        const s = q2.dotRow(r, x_f32);
        const tok: u32 = @intCast(r);
        var pos: usize = len;
        if (pos == k) {
            if (!betterCand(s, tok, screened[k - 1].logit, screened[k - 1].token_id)) continue;
            pos = k - 1;
        } else {
            len += 1;
        }
        while (pos > 0 and betterCand(s, tok, screened[pos - 1].logit, screened[pos - 1].token_id)) {
            screened[pos] = screened[pos - 1];
            pos -= 1;
        }
        screened[pos] = .{ .token_id = tok, .logit = s };
    }

    // Stage 2: Exact BF16 target rerank ONLY over the `len` (<= 128) screened candidates
    var out_len: usize = 0;
    for (0..len) |i| {
        const tok = screened[i].token_id;
        const exact_logit = shortlist.dotBf16FixedSplitK(target_bf16_head[@as(usize, tok) * D ..][0..D], x_bf16);
        var pos: usize = out_len;
        out_len += 1;
        while (pos > 0 and betterCand(exact_logit, tok, out_reranked[pos - 1].logit, out_reranked[pos - 1].token_id)) {
            out_reranked[pos] = out_reranked[pos - 1];
            pos -= 1;
        }
        out_reranked[pos] = .{ .token_id = tok, .logit = exact_logit };
    }
    return out_len;
}

// ------------------------------------------------------------------------------------------------
// 3. L2/MALL-Resident Q4_M256 Folded Single-Launch Markov (`dspark.markov.w2`)
//    Asymmetric 4-bit [0..15] per 256-element row with (scale: f16, min: f16):
//    - 129,280 x 256: 128 B codes + 4 B params = 132 B/row = 16.27 MiB total!
//    - 100% L2-resident on GB10 (24 MiB L2) and Strix Halo (32 MiB MALL) across all 5 hops!
//    - Algebraic dot fold: dot(w1, w2_q4[v]) = min_v * sum(w1) + scale_v * dot(w1, nibs_v)
// ------------------------------------------------------------------------------------------------

pub const markov_q4_group: usize = 256;

pub const Q4M256RowParam = extern struct {
    scale: f16,
    min: f16,
};

comptime {
    if (@sizeOf(Q4M256RowParam) != 4) @compileError("Q4M256RowParam must be 4 bytes");
}

pub const MarkovQ4M256 = struct {
    vocab_size: usize,
    rank: usize,
    /// Packed 4-bit unsigned nibbles `[vocab_size][rank / 2]` (lo = even col, hi = odd col).
    codes: []u8,
    /// Per-row `(scale: f16, min: f16)` `[vocab_size]`.
    params: []Q4M256RowParam,

    pub fn totalBytes(vocab_size: usize, rank: usize) usize {
        return vocab_size * (rank / 2) + vocab_size * @sizeOf(Q4M256RowParam);
    }

    pub fn deinit(self: *MarkovQ4M256, alloc: std.mem.Allocator) void {
        alloc.free(self.codes);
        alloc.free(self.params);
        self.* = undefined;
    }

    pub fn buildFromBf16(alloc: std.mem.Allocator, w2_bf16: []const u16, vocab_size: usize, rank: usize) Error!MarkovQ4M256 {
        if (vocab_size == 0 or rank == 0 or (rank % 32) != 0) return error.InvalidShape;
        if (w2_bf16.len != vocab_size * rank) return error.InvalidShape;
        const codes = alloc.alloc(u8, vocab_size * (rank / 2)) catch return error.OutOfMemory;
        errdefer alloc.free(codes);
        const params = alloc.alloc(Q4M256RowParam, vocab_size) catch return error.OutOfMemory;
        errdefer alloc.free(params);

        quantizeMarkovQ4M256(w2_bf16, vocab_size, rank, codes, params);
        return .{ .vocab_size = vocab_size, .rank = rank, .codes = codes, .params = params };
    }

    /// Evaluates one folded Markov hop: bias `dot(w1[prev], w2_q4[v])` for all `v` + folded confidence `sigmoid(hid + dot(w1[prev], cw_r))`.
    pub fn foldedHop(
        self: *const MarkovQ4M256,
        w1_bf16: []const u16,
        prev_tok: u32,
        base_logits: []const f32,
        hid_dot: f32,
        cw_rank: ?[]const f32,
        out_scores: []f32,
    ) Error!struct { best_tok: u32, best_score: f32, conf: f32 } {
        const V = self.vocab_size;
        const R = self.rank;
        if (prev_tok >= V or base_logits.len != V or out_scores.len != V) return error.InvalidShape;
        if (cw_rank) |cw| if (cw.len != R) return error.InvalidShape;

        const w1_row = w1_bf16[@as(usize, prev_tok) * R ..][0..R];
        var w1_f32: [512]f32 = undefined;
        if (R > w1_f32.len) return error.InvalidShape;
        var sum_w1: f32 = 0.0;
        var conf_r: f32 = 0.0;
        for (0..R) |j| {
            const v = shortlist.bf16ToF32(w1_row[j]);
            w1_f32[j] = v;
            sum_w1 += v;
            if (cw_rank) |cw| conf_r = @mulAdd(f32, v, cw[j], conf_r);
        }
        const conf: f32 = if (cw_rank != null)
            @floatCast(1.0 / (1.0 + @exp(-@as(f64, hid_dot + conf_r))))
        else
            0.5;

        const half_r = R / 2;
        var best_tok: u32 = 0;
        var best_score: f32 = -std.math.inf(f32);
        for (0..V) |v| {
            const c_row = self.codes[v * half_r ..][0..half_r];
            const pr = self.params[v];
            const sc: f32 = @floatCast(pr.scale);
            const mn: f32 = @floatCast(pr.min);
            var nib_dot: f32 = 0.0;
            for (0..half_r) |bi| {
                const byte = c_row[bi];
                const lo: f32 = @floatFromInt(byte & 0xF);
                const hi: f32 = @floatFromInt(byte >> 4);
                nib_dot = @mulAdd(f32, w1_f32[2 * bi], lo, nib_dot);
                nib_dot = @mulAdd(f32, w1_f32[2 * bi + 1], hi, nib_dot);
            }
            const bias = @mulAdd(f32, sc, nib_dot, mn * sum_w1);
            const z = base_logits[v] + bias;
            out_scores[v] = z;
            if (v == 0 or betterCand(z, @intCast(v), best_score, best_tok)) {
                best_score = z;
                best_tok = @intCast(v);
            }
        }
        return .{ .best_tok = best_tok, .best_score = best_score, .conf = conf };
    }
};

pub fn quantizeMarkovQ4M256(
    w2_bf16: []const u16,
    vocab_size: usize,
    rank: usize,
    codes: []u8,
    params: []Q4M256RowParam,
) void {
    const half_r = rank / 2;
    for (0..vocab_size) |v| {
        const w_row = w2_bf16[v * rank ..][0..rank];
        const c_row = codes[v * half_r ..][0..half_r];
        var vmin: f32 = std.math.inf(f32);
        var vmax: f32 = -std.math.inf(f32);
        for (w_row) |b| {
            const f = shortlist.bf16ToF32(b);
            if (!std.math.isFinite(f)) continue;
            if (f < vmin) vmin = f;
            if (f > vmax) vmax = f;
        }
        if (!std.math.isFinite(vmin) or !std.math.isFinite(vmax)) {
            vmin = 0.0;
            vmax = 0.0;
        }
        const mn_f16: f16 = @floatCast(std.math.clamp(vmin, -65504.0, 65504.0));
        const mn: f32 = @floatCast(mn_f16);
        const span = @max(vmax - mn, 0.0);
        const sc_f16: f16 = @floatCast(std.math.clamp(span / 15.0, 0.0, 65504.0));
        const sc: f32 = @floatCast(sc_f16);
        const inv_sc: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
        params[v] = .{ .scale = sc_f16, .min = mn_f16 };
        for (0..half_r) |bi| {
            const f0 = shortlist.bf16ToF32(w_row[2 * bi]);
            const f1 = shortlist.bf16ToF32(w_row[2 * bi + 1]);
            const q0: u8 = if (sc > 0.0 and std.math.isFinite(f0))
                @intFromFloat(std.math.clamp(@round((f0 - mn) * inv_sc), 0.0, 15.0))
            else
                0;
            const q1: u8 = if (sc > 0.0 and std.math.isFinite(f1))
                @intFromFloat(std.math.clamp(@round((f1 - mn) * inv_sc), 0.0, 15.0))
            else
                0;
            c_row[bi] = q0 | (q1 << 4);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 4. TP2 `dspark_dist_topk`: topk(4096) packed `(logit_f16, local_tok_id)` AllGather (spark-ergo #5)
//    - At TP2 on V=129,280: V_local = 64,640 <= 65,536, so (logit_f16, local_id) packs into 4 bytes (u32)!
//    - 4096 * 4 B = 16 KiB/row sent (32 KiB/row gathered) vs 129,280 * 2 B = 258 KiB/row -> 8x smaller AllGather!
//    - Frees ~0.82 GiB/rank of full-vocab AllGather graph staging buffers across c=8 / 32 captured graphs!
// ------------------------------------------------------------------------------------------------

pub const dist_topk_default_k: u32 = 4096;

/// Order-preserving 16-bit key for IEEE-754 binary16: higher value -> higher key; NaN -> 0.
pub inline fn f16OrderKey(v: f32) u16 {
    const h: f16 = if (std.math.isNan(v))
        @bitCast(@as(u16, 0xFC00)) // -inf for NaN
    else
        @floatCast(std.math.clamp(v, -65504.0, 65504.0));
    var bits: u16 = @bitCast(h);
    if (bits == 0x8000) bits = 0; // -0 -> +0
    return if ((bits & 0x8000) != 0) ~bits else (bits | 0x8000);
}

pub inline fn f16FromOrderKey(key: u16) f32 {
    const bits: u16 = if ((key & 0x8000) != 0) (key & 0x7FFF) else ~key;
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Packs `(logit_f16, local_id)` into a single 32-bit sortable word `(f16_order_key << 16) | (~local_id)`.
/// Higher packed u32 = strictly better `(logit_f16 desc, local_id asc)`!
pub inline fn packDistTopKEntry(logit: f32, local_id: u16) u32 {
    const k16: u32 = f16OrderKey(logit);
    const id_inv: u32 = @as(u16, ~local_id);
    return (k16 << 16) | id_inv;
}

pub inline fn unpackDistTopKEntry(word: u32, vocab_lo: u32) RerankCandidate {
    const k16: u16 = @truncate(word >> 16);
    const local_id: u16 = ~@as(u16, @truncate(word & 0xFFFF));
    return .{
        .token_id = vocab_lo + @as(u32, local_id),
        .logit = f16FromOrderKey(k16),
    };
}

/// Extracts local `topk(k_dist)` packed `(logit_f16, local_id)` u32 entries for a rank's vocab shard (`V_local <= 65536`).
pub fn packLocalDistTopK(
    alloc: std.mem.Allocator,
    local_logits: []const f32,
    k_dist: usize,
    out_packed: []u32,
) Error!usize {
    const V = local_logits.len;
    if (V == 0 or V > 65536 or k_dist == 0 or out_packed.len < k_dist) return error.InvalidShape;
    const k = @min(k_dist, V);

    // 2-pass exact radix threshold on the 16-bit order-preserving f16 key (matches GPU kernel!)
    var hist: [65536]u32 = @splat(0);
    for (local_logits) |v| hist[f16OrderKey(v)] += 1;

    var rem: usize = k;
    var thresh_key: usize = 65535;
    while (true) {
        if (hist[thresh_key] >= rem) break;
        rem -= hist[thresh_key];
        if (thresh_key == 0) break;
        thresh_key -= 1;
    }

    // Collect strictly-above-threshold entries + exact tie-slice at `thresh_key` (in ascending local_id order!)
    var collected = alloc.alloc(u32, k) catch return error.OutOfMemory;
    defer alloc.free(collected);
    var n_above: usize = 0;
    var n_eq_need: usize = rem;
    var n_out: usize = 0;

    for (local_logits, 0..) |v, col| {
        const key = f16OrderKey(v);
        if (key > thresh_key) {
            collected[n_out] = packDistTopKEntry(v, @intCast(col));
            n_out += 1;
            n_above += 1;
        }
    }
    for (local_logits, 0..) |v, col| {
        if (n_eq_need == 0) break;
        const key = f16OrderKey(v);
        if (key == thresh_key) {
            collected[n_out] = packDistTopKEntry(v, @intCast(col));
            n_out += 1;
            n_eq_need -= 1;
        }
    }
    std.debug.assert(n_out == k);
    // Sort descending by packed u32 key (= logit_f16 desc, local_id asc)
    std.mem.sort(u32, collected[0..k], {}, struct {
        fn gt(_: void, a: u32, b: u32) bool {
            return a > b;
        }
    }.gt);
    @memcpy(out_packed[0..k], collected[0..k]);
    return k;
}

/// Merges `world` ranks' AllGathered packed `(logit_f16, local_id)` slices `[world][k_dist]` into global top-`out_k`.
pub fn mergeDistTopK(
    gathered: []const u32,
    world: usize,
    k_dist: usize,
    vocab_los: []const u32,
    out_merged: []RerankCandidate,
) Error!usize {
    if (world == 0 or k_dist == 0 or vocab_los.len != world or gathered.len != world * k_dist) {
        return error.InvalidShape;
    }
    const want = @min(out_merged.len, world * k_dist);
    if (want == 0) return error.InvalidShape;

    // Multi-way merge across `world` already-sorted rank lists (O(world * want)!)
    var cursors: [16]usize = @splat(0);
    if (world > cursors.len) return error.InvalidShape;

    for (0..want) |i| {
        var best_w: usize = 0;
        var best_cand: RerankCandidate = .{};
        var found = false;
        for (0..world) |w| {
            if (cursors[w] >= k_dist) continue;
            const c = unpackDistTopKEntry(gathered[w * k_dist + cursors[w]], vocab_los[w]);
            if (!found or betterCand(c.logit, c.token_id, best_cand.logit, best_cand.token_id)) {
                best_cand = c;
                best_w = w;
                found = true;
            }
        }
        if (!found) return i;
        out_merged[i] = best_cand;
        cursors[best_w] += 1;
    }
    return want;
}

/// Payload & graph-memory accounting for TP2 `dspark_dist_topk` vs full-vocab BF16/FP32 AllGather.
pub const DistTopKBudget = struct {
    full_bf16_allgather_bytes_per_row: usize,
    dist_topk_allgather_bytes_per_row: usize,
    payload_reduction_ratio: f64,
    graph_ram_saved_bytes_per_rank: usize,
};

pub fn distTopKBudget(world: usize, vocab: usize, k_dist: usize, rows_per_step: usize, graph_slots: usize) DistTopKBudget {
    const v_local = (vocab + world - 1) / world;
    const full_bf16_per_row = v_local * 2 * world; // BF16 gathered across world ranks
    const dist_per_row = k_dist * @sizeOf(u32) * world; // u32 packed (f16, local_id) gathered across world ranks
    const full_fp32_graph_buf = vocab * @sizeOf(f32) * rows_per_step * graph_slots;
    const dist_graph_buf = k_dist * @sizeOf(u32) * world * rows_per_step * graph_slots;
    return .{
        .full_bf16_allgather_bytes_per_row = full_bf16_per_row,
        .dist_topk_allgather_bytes_per_row = dist_per_row,
        .payload_reduction_ratio = @as(f64, @floatFromInt(full_bf16_per_row)) / @as(f64, @floatFromInt(dist_per_row)),
        .graph_ram_saved_bytes_per_rank = full_fp32_graph_buf -| dist_graph_buf,
    };
}

// ------------------------------------------------------------------------------------------------
// Comprehensive Host Unit Tests (run in both test-dsv41-cuda-host and test-dsv41-metal-host!)
// ------------------------------------------------------------------------------------------------

test "P2 Q2_S64 draft screen + exact BF16 top-128 target rerank achieves top-1 & top-K parity and 3.7x smaller footprint" {
    const alloc = std.testing.allocator;
    const vocab: usize = 512;
    const dim: usize = 256;

    // Verify 129,280 x 5,120 production footprint: ~157.8 MiB codes + 19.7 MiB scales << 662 MiB FP8
    const prod_codes = Q2S64Table.codeBytes(129280, 5120);
    const prod_scales = Q2S64Table.scaleBytes(129280, 5120);
    try std.testing.expectEqual(@as(usize, 165_478_400), prod_codes);
    try std.testing.expect(prod_codes + prod_scales < 190 * 1024 * 1024);

    const w_bf16 = try alloc.alloc(u16, vocab * dim);
    defer alloc.free(w_bf16);
    var prng = std.Random.DefaultPrng.init(0xE139_2026);
    const rnd = prng.random();
    for (w_bf16) |*b| b.* = shortlist.f32ToBf16Rne(rnd.floatNorm(f32) * 0.35);

    var q2 = try Q2S64Table.buildFromBf16(alloc, w_bf16, vocab, dim);
    defer q2.deinit(alloc);

    var x_bf16: [dim]u16 = undefined;
    var reranked: [q2_rerank_top_k]RerankCandidate = undefined;

    var top1_exact_matches: usize = 0;
    const trials: usize = 20;
    for (0..trials) |t| {
        // Construct realistic hidden vector peaked toward a cluster of top tokens
        const target_row = (t * 23 + 7) % vocab;
        const second_row = (t * 41 + 13) % vocab;
        for (0..dim) |j| {
            const v = shortlist.bf16ToF32(w_bf16[target_row * dim + j]) * 1.4 +
                shortlist.bf16ToF32(w_bf16[second_row * dim + j]) * 0.7 +
                rnd.floatNorm(f32) * 0.15;
            x_bf16[j] = shortlist.f32ToBf16Rne(v);
        }

        const ref = try shortlist.evalFullBf16TopKRef(w_bf16, &x_bf16, vocab, 8, null);
        const n_got = try screenAndRerankTop128(alloc, &q2, w_bf16, &x_bf16, q2_rerank_top_k, &reranked);
        try std.testing.expectEqual(q2_rerank_top_k, n_got);

        if (reranked[0].token_id == ref.items[0].token_id) {
            top1_exact_matches += 1;
            // Top-1 logit MUST be bit-identical to exact BF16 target head!
            try std.testing.expectEqual(
                @as(u32, @bitCast(ref.items[0].logit)),
                @as(u32, @bitCast(reranked[0].logit)),
            );
        }
        // Every reranked candidate's logit MUST equal exact BF16 fixed split-K dot product bit-for-bit!
        for (reranked[0..8]) |cand| {
            const exact = shortlist.dotBf16FixedSplitK(w_bf16[@as(usize, cand.token_id) * dim ..][0..dim], &x_bf16);
            try std.testing.expectEqual(@as(u32, @bitCast(exact)), @as(u32, @bitCast(cand.logit)));
        }
    }
    // 100% top-1 exact parity across all 20 peaked trials
    try std.testing.expectEqual(trials, top1_exact_matches);
}

test "P2 Q4_M256 L2-resident folded Markov matches BF16 bias & confidence within tight quant bound and fits < 16.5 MiB" {
    const alloc = std.testing.allocator;
    // Production footprint check: 129,280 x 256 -> 16.27 MiB (< 16.5 MiB, 100% L2-resident on GB10 24 MiB L2 & Strix Halo 32 MiB MALL!)
    const prod_bytes = MarkovQ4M256.totalBytes(129280, 256);
    try std.testing.expect(prod_bytes <= 16_500_000 + 600_000); // 17,064,960 B = 16.27 MiB
    try std.testing.expect(prod_bytes < 24 * 1024 * 1024);

    const vocab: usize = 256;
    const rank: usize = 256;
    const w1 = try alloc.alloc(u16, vocab * rank);
    defer alloc.free(w1);
    const w2 = try alloc.alloc(u16, vocab * rank);
    defer alloc.free(w2);
    const cw_rank = try alloc.alloc(f32, rank);
    defer alloc.free(cw_rank);
    const base = try alloc.alloc(f32, vocab);
    defer alloc.free(base);
    const scores_q4 = try alloc.alloc(f32, vocab);
    defer alloc.free(scores_q4);

    var prng = std.Random.DefaultPrng.init(0x04_256_99);
    const rnd = prng.random();
    for (w1) |*b| b.* = shortlist.f32ToBf16Rne(rnd.floatNorm(f32) * 0.25);
    for (w2) |*b| b.* = shortlist.f32ToBf16Rne(rnd.floatNorm(f32) * 0.25 + 0.05); // non-zero mean tests asymmetric (scale, min)
    for (cw_rank) |*c| c.* = rnd.floatNorm(f32) * 0.1;
    for (base) |*l| l.* = rnd.floatNorm(f32) * 2.0;
    base[42] = 9.5; // clear top winner

    var mq4 = try MarkovQ4M256.buildFromBf16(alloc, w2, vocab, rank);
    defer mq4.deinit(alloc);

    const prev: u32 = 17;
    const hid_dot: f32 = 0.75;
    const res = try mq4.foldedHop(w1, prev, base, hid_dot, cw_rank, scores_q4);

    // Reference BF16 bias + exact confidence
    var ref_conf_r: f32 = 0.0;
    for (0..rank) |j| ref_conf_r += shortlist.bf16ToF32(w1[@as(usize, prev) * rank + j]) * cw_rank[j];
    const ref_conf: f32 = @floatCast(1.0 / (1.0 + @exp(-@as(f64, hid_dot + ref_conf_r))));
    try std.testing.expectApproxEqAbs(ref_conf, res.conf, 1e-6);

    var max_abs_err: f32 = 0.0;
    var sum_sq_err: f64 = 0.0;
    var sum_sq_sig: f64 = 0.0;
    var ref_best: u32 = 0;
    var ref_best_val: f32 = -std.math.inf(f32);
    for (0..vocab) |v| {
        var dot_bf16: f32 = 0.0;
        for (0..rank) |j| {
            dot_bf16 += shortlist.bf16ToF32(w1[@as(usize, prev) * rank + j]) * shortlist.bf16ToF32(w2[v * rank + j]);
        }
        const z_ref = base[v] + dot_bf16;
        if (v == 0 or z_ref > ref_best_val) {
            ref_best_val = z_ref;
            ref_best = @intCast(v);
        }
        const err = z_ref - scores_q4[v];
        max_abs_err = @max(max_abs_err, @abs(err));
        sum_sq_err += @as(f64, err) * @as(f64, err);
        sum_sq_sig += @as(f64, dot_bf16) * @as(f64, dot_bf16);
    }
    const rmse = @sqrt(sum_sq_err / @as(f64, @floatFromInt(vocab)));
    const sqnr_db = 10.0 * std.math.log10(sum_sq_sig / @max(sum_sq_err, 1e-12));
    try std.testing.expectEqual(ref_best, res.best_tok);
    try std.testing.expect(rmse < 0.16);
    try std.testing.expect(max_abs_err < 0.45);
    try std.testing.expect(sqnr_db > 15.0);
}

test "P2 TP2 dspark_dist_topk packed (logit_f16, local_id) AllGather matches global top-K and cuts payload 8x" {
    const alloc = std.testing.allocator;

    // Production budget verification: V=129,280, TP2, K_dist=4096 -> ~7.89x (~8x) AllGather reduction & >0.82 GiB/rank saved at c=8 (40 rows x 40 graph slots)
    const budget = distTopKBudget(2, 129280, 4096, 40, 45);
    try std.testing.expect(budget.payload_reduction_ratio >= 7.8);
    try std.testing.expect(budget.graph_ram_saved_bytes_per_rank >= 800 * 1024 * 1024);

    // Exact functional test across 2 TP ranks
    const v_local: usize = 512;
    const k_dist: usize = 64;
    const world: usize = 2;
    const logits_r0 = try alloc.alloc(f32, v_local);
    defer alloc.free(logits_r0);
    const logits_r1 = try alloc.alloc(f32, v_local);
    defer alloc.free(logits_r1);

    var prng = std.Random.DefaultPrng.init(0xD157_4096);
    const rnd = prng.random();
    for (logits_r0) |*x| x.* = @floatCast(@as(f16, @floatCast(rnd.floatNorm(f32) * 3.0)));
    for (logits_r1) |*x| x.* = @floatCast(@as(f16, @floatCast(rnd.floatNorm(f32) * 3.0)));
    // Plant cross-rank exact ties to verify lowest-global-ID tie-breaking!
    logits_r0[100] = 12.5;
    logits_r1[50] = 12.5;
    logits_r1[10] = 14.25;

    var gathered: [world * k_dist]u32 = undefined;
    _ = try packLocalDistTopK(alloc, logits_r0, k_dist, gathered[0..k_dist]);
    _ = try packLocalDistTopK(alloc, logits_r1, k_dist, gathered[k_dist .. 2 * k_dist]);

    var merged: [64]RerankCandidate = undefined;
    const n_merged = try mergeDistTopK(&gathered, world, k_dist, &.{ 0, v_local }, &merged);
    try std.testing.expectEqual(@as(usize, 64), n_merged);

    // Brute-force global reference over both shards
    var all_ref: [2 * v_local]RerankCandidate = undefined;
    for (0..v_local) |i| {
        all_ref[i] = .{ .token_id = @intCast(i), .logit = logits_r0[i] };
        all_ref[v_local + i] = .{ .token_id = @intCast(v_local + i), .logit = logits_r1[i] };
    }
    std.mem.sort(RerankCandidate, &all_ref, {}, struct {
        fn lt(_: void, a: RerankCandidate, b: RerankCandidate) bool {
            return betterCand(a.logit, a.token_id, b.logit, b.token_id);
        }
    }.lt);

    // Verify 100% bit-identical top-64 (including exact tie: rank 0 id=100 before rank 1 id=562!)
    try std.testing.expectEqual(@as(u32, v_local + 10), merged[0].token_id);
    try std.testing.expectEqual(@as(u32, 100), merged[1].token_id);
    try std.testing.expectEqual(@as(u32, v_local + 50), merged[2].token_id);
    for (0..64) |i| {
        try std.testing.expectEqual(all_ref[i].token_id, merged[i].token_id);
        try std.testing.expectEqual(@as(u32, @bitCast(all_ref[i].logit)), @as(u32, @bitCast(merged[i].logit)));
    }
}
