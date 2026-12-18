//! SiOQ CVQ W7: Provably Exact (0-ULP, Class A) Cauchy-Schwarz SLC-Resident `lm_head` Shortlist Verifier.
//!
//! Pairs with `SIOQ_TIER_I8_HEAD (12)` (per-32 INT8 + Cauchy-Schwarz `err_l2`) and
//! `SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP (1)` (frequency-ordered hot-prefix vocab permutation):
//! - Hot prefix `[0 .. shortlist_len)` stays warm in SLC / GPU L2 (`~32K..48K` frequent rows).
//! - On greedy decode (`temperature == 0.0`), evaluates the hot shortlist first and checks the exact
//!   Cauchy-Schwarz upper bound:
//!       top1_shortlist > max_tail_norm * ||h||_2
//!   (and optional block-level upper bounds `block_max_norms[b] * ||h||_2` for cold blocks).
//! - Whenever the strict inequality holds (with conservative IEEE-754 upward rounding margins),
//!   skipping the remaining cold rows is mathematically guaranteed to yield the exact `0-ULP`
//!   identical greedy argmax (including lowest-canonical-ID tie-breaking!).
//! - Fails closed to full-vocabulary evaluation whenever `temperature > 0`, non-finite inputs appear,
//!   or the Cauchy-Schwarz margin does not strictly hold.

const std = @import("std");

pub const Error = error{
    InvalidArg,
    OutOfMemory,
};

/// Conservative upward rounding factor for IEEE-754 dot-product & L2-norm rounding error.
/// Guarantees `upper_bound >= exact_mathematical_dot(W_v, h)` even under worst-case rounding.
fn roundUpFactor(dim: usize) f64 {
    // 1 + (dim + 8) * eps_f32 gives an airtight mathematical envelope over f32 FMA/dot accumulation.
    const eps_f32: f64 = 1.1920928955078125e-7; // 2^-23
    return 1.0 + @as(f64, @floatFromInt(dim + 8)) * eps_f32;
}

/// Computes a mathematically conservative upper bound on `||h||_2` in `f64` (returns `NaN` on non-finite `h`).
pub fn hNorm2Upper(h: []const f32) f64 {
    var sum_sq: f64 = 0.0;
    for (h) |v| {
        if (!std.math.isFinite(v)) return std.math.nan(f64);
        const d: f64 = @floatCast(v);
        sum_sq += d * d;
    }
    if (!std.math.isFinite(sum_sq)) return std.math.inf(f64);
    const norm = @sqrt(sum_sq);
    return norm * roundUpFactor(h.len);
}

/// Precomputed L2-norm envelope over the cold vocabulary tail `[shortlist_len .. vocab_size)`.
pub const TailEnvelope = struct {
    vocab_size: usize,
    shortlist_len: usize,
    /// Global conservative upper bound `>= max_{v in [shortlist_len, vocab_size)} ||W_v||_2`.
    max_tail_norm: f32,
    /// Optional block size (rows per cold block) when `block_max_norms` is populated.
    block_rows: usize = 0,
    /// Optional per-cold-block conservative upper bounds `block_max_norms[b] >= max_{v in block b} ||W_v||_2`.
    block_max_norms: []const f32 = &.{},

    pub fn validate(self: TailEnvelope) Error!void {
        if (self.vocab_size == 0 or self.shortlist_len == 0 or self.shortlist_len > self.vocab_size) {
            return error.InvalidArg;
        }
        if (!std.math.isFinite(self.max_tail_norm) or self.max_tail_norm < 0.0) return error.InvalidArg;
        if (self.block_max_norms.len > 0) {
            if (self.block_rows == 0) return error.InvalidArg;
            const cold = self.vocab_size - self.shortlist_len;
            const expected_blocks = (cold + self.block_rows - 1) / self.block_rows;
            if (self.block_max_norms.len != expected_blocks) return error.InvalidArg;
            for (self.block_max_norms) |bn| {
                if (!std.math.isFinite(bn) or bn < 0.0) return error.InvalidArg;
            }
        }
    }
};

/// Builds a conservative global + block-level `TailEnvelope` from dense `f32` `lm_head` rows `[vocab_size][hidden_dim]`.
pub fn buildTailEnvelope(
    alloc: std.mem.Allocator,
    weights: []const f32,
    vocab_size: usize,
    hidden_dim: usize,
    shortlist_len: usize,
    block_rows: usize,
) Error!struct { envelope: TailEnvelope, owned_blocks: []f32 } {
    if (vocab_size == 0 or hidden_dim == 0 or shortlist_len == 0 or shortlist_len > vocab_size) {
        return error.InvalidArg;
    }
    const need = std.math.mul(usize, vocab_size, hidden_dim) catch return error.InvalidArg;
    if (weights.len != need) return error.InvalidArg;

    const cold = vocab_size - shortlist_len;
    const n_blocks = if (block_rows > 0 and cold > 0) (cold + block_rows - 1) / block_rows else 0;
    const blocks = if (n_blocks > 0)
        alloc.alloc(f32, n_blocks) catch return error.OutOfMemory
    else
        alloc.alloc(f32, 0) catch return error.OutOfMemory;
    errdefer alloc.free(blocks);
    @memset(blocks, 0.0);

    var global_max: f64 = 0.0;
    const guard = roundUpFactor(hidden_dim);
    var v: usize = shortlist_len;
    while (v < vocab_size) : (v += 1) {
        const row = weights[v * hidden_dim ..][0..hidden_dim];
        var sq: f64 = 0.0;
        for (row) |w| {
            if (!std.math.isFinite(w)) return error.InvalidArg;
            const wd: f64 = @floatCast(w);
            sq += wd * wd;
        }
        // Round conservatively UP to f32 so the stored bound never underestimates ||W_v||_2.
        const norm_up: f64 = @sqrt(sq) * guard;
        const norm_f32: f32 = std.math.nextAfter(f32, @floatCast(norm_up), std.math.inf(f32));
        if (@as(f64, norm_f32) > global_max) global_max = @floatCast(norm_f32);
        if (n_blocks > 0) {
            const b = (v - shortlist_len) / block_rows;
            if (norm_f32 > blocks[b]) blocks[b] = norm_f32;
        }
    }

    return .{
        .envelope = .{
            .vocab_size = vocab_size,
            .shortlist_len = shortlist_len,
            .max_tail_norm = @floatCast(global_max),
            .block_rows = if (n_blocks > 0) block_rows else 0,
            .block_max_norms = blocks,
        },
        .owned_blocks = blocks,
    };
}

/// Validates a `SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP` permutation table (`permuted_row -> canonical_token_id`).
/// Enforces exact bijection over `0 .. vocab_size - 1` so no token is duplicated or lost.
pub fn validateDraftVocabMap(alloc: std.mem.Allocator, vocab_map: []const u32, vocab_size: usize) Error!void {
    if (vocab_size == 0 or vocab_map.len != vocab_size) return error.InvalidArg;
    const seen = alloc.alloc(bool, vocab_size) catch return error.OutOfMemory;
    defer alloc.free(seen);
    @memset(seen, false);
    for (vocab_map) |tok| {
        if (tok >= vocab_size or seen[tok]) return error.InvalidArg;
        seen[tok] = true;
    }
}

/// Strict Cauchy-Schwarz early-exit decision for greedy (`temperature == 0.0`) decode.
/// Returns `true` ONLY when skipping `[shortlist_len .. vocab_size)` is mathematically provably `0-ULP` exact:
/// - `temperature == 0.0` (any `T > 0`, `T < 0`, or non-finite fails closed to full-vocab!)
/// - `top1_shortlist`, `h_norm2_upper`, `max_tail_norm` are all finite and `max_tail_norm >= 0`
/// - `top1_shortlist > max_tail_norm * h_norm2_upper` strictly (ties fall back for exact lowest-ID tie rule!).
pub fn canSkipColdTail(
    top1_shortlist: f32,
    h_norm2_upper: f64,
    max_tail_norm: f32,
    temperature: f32,
) bool {
    if (!std.math.isFinite(temperature) or temperature != 0.0) return false;
    if (!std.math.isFinite(top1_shortlist) or !std.math.isFinite(h_norm2_upper) or !std.math.isFinite(max_tail_norm)) {
        return false;
    }
    if (h_norm2_upper < 0.0 or max_tail_norm < 0.0) return false;
    const upper_tail: f64 = @as(f64, @floatCast(max_tail_norm)) * h_norm2_upper;
    if (!std.math.isFinite(upper_tail)) return false;
    return @as(f64, @floatCast(top1_shortlist)) > upper_tail;
}

/// Cauchy-Schwarz certification for `SIOQ_TIER_I8_HEAD (12)` quantized shortlist logits:
/// given quantized top-1 `(s1, err1)` and runner-up `(s2, err2)` (with `err_v >= ||W_v - W_hat_v||_2`),
/// certifies that exact BF16/FP32 argmax MUST equal quantized top-1 when `s1 - err1*||h||_2 > s2 + err2*||h||_2`.
pub fn certifyI8HeadTop1(
    top1_quant_logit: f32,
    top1_err_l2: f32,
    runner_up_quant_logit: f32,
    runner_up_err_l2: f32,
    h_norm2_upper: f64,
    temperature: f32,
) bool {
    if (!std.math.isFinite(temperature) or temperature != 0.0) return false;
    if (!std.math.isFinite(top1_quant_logit) or !std.math.isFinite(runner_up_quant_logit) or
        !std.math.isFinite(top1_err_l2) or !std.math.isFinite(runner_up_err_l2) or
        !std.math.isFinite(h_norm2_upper)) return false;
    if (top1_err_l2 < 0.0 or runner_up_err_l2 < 0.0 or h_norm2_upper < 0.0) return false;
    const lo_top1: f64 = @as(f64, @floatCast(top1_quant_logit)) - @as(f64, @floatCast(top1_err_l2)) * h_norm2_upper;
    const hi_top2: f64 = @as(f64, @floatCast(runner_up_quant_logit)) + @as(f64, @floatCast(runner_up_err_l2)) * h_norm2_upper;
    if (!std.math.isFinite(lo_top1) or !std.math.isFinite(hi_top2)) return false;
    return lo_top1 > hi_top2;
}

pub const ShortlistResult = struct {
    /// Winning canonical token ID (matches brute-force full-vocab greedy argmax bit-for-bit!).
    token_id: u32,
    /// Exact winning logit value.
    logit: f32,
    /// Number of cold tail rows actually evaluated (`0` when global Cauchy-Schwarz bound succeeds).
    cold_rows_scanned: usize,
    /// Number of cold blocks pruned by block-level envelope.
    cold_blocks_pruned: usize,
    /// Whether full-vocab scan was forced (e.g., `temperature > 0` or non-finite guard).
    full_scan_forced: bool,
};

fn dotF32(row: []const f32, h: []const f32) f32 {
    var acc: f32 = 0.0;
    for (row, h) |w, x| {
        acc = @mulAdd(f32, w, x, acc);
    }
    return acc;
}

fn betterCandidate(logit: f32, tok: u32, best_logit: f32, best_tok: u32) bool {
    if (logit > best_logit) return true;
    if (logit == best_logit and tok < best_tok) return true;
    return false;
}

/// Evaluates greedy argmax over `weights[vocab_size][hidden_dim]` using the hot SLC shortlist `[0..K)`
/// + exact Cauchy-Schwarz global & block-level cold-tail pruning.
/// When `temperature > 0` (or non-finite), fails closed to scanning all rows (full vocabulary).
/// If `vocab_map` is provided (`SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP`), maps row `r -> vocab_map[r]`
/// and preserves exact lowest-canonical-ID tie-breaking!
pub fn evalGreedyShortlist(
    weights: []const f32,
    h: []const f32,
    env: TailEnvelope,
    vocab_map: ?[]const u32,
    temperature: f32,
) Error!ShortlistResult {
    try env.validate();
    const hidden_dim = h.len;
    if (hidden_dim == 0) return error.InvalidArg;
    const need = std.math.mul(usize, env.vocab_size, hidden_dim) catch return error.InvalidArg;
    if (weights.len != need) return error.InvalidArg;
    if (vocab_map) |vm| if (vm.len != env.vocab_size) return error.InvalidArg;

    const h_norm_up = hNorm2Upper(h);

    // 1. Always evaluate hot SLC shortlist [0 .. shortlist_len)
    var best_logit: f32 = -std.math.inf(f32);
    var best_tok: u32 = std.math.maxInt(u32);
    for (0..env.shortlist_len) |r| {
        const s = dotF32(weights[r * hidden_dim ..][0..hidden_dim], h);
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        if (r == 0 or betterCandidate(s, tok, best_logit, best_tok)) {
            best_logit = s;
            best_tok = tok;
        }
    }

    // 2. Global Cauchy-Schwarz fast-path check (provably 0-ULP exact!)
    if (env.shortlist_len == env.vocab_size or canSkipColdTail(best_logit, h_norm_up, env.max_tail_norm, temperature)) {
        return .{
            .token_id = best_tok,
            .logit = best_logit,
            .cold_rows_scanned = 0,
            .cold_blocks_pruned = env.block_max_norms.len,
            .full_scan_forced = false,
        };
    }

    const force_full = !std.math.isFinite(temperature) or temperature != 0.0 or !std.math.isFinite(h_norm_up) or !std.math.isFinite(best_logit);

    // 3. Fallback: block-level Cauchy-Schwarz pruning (if greedy & finite), else full cold scan
    var cold_scanned: usize = 0;
    var blocks_pruned: usize = 0;
    if (!force_full and env.block_max_norms.len > 0) {
        const cold = env.vocab_size - env.shortlist_len;
        for (env.block_max_norms, 0..) |bn, b| {
            const r0 = env.shortlist_len + b * env.block_rows;
            const r1 = @min(env.vocab_size, env.shortlist_len + @min(cold, (b + 1) * env.block_rows));
            if (canSkipColdTail(best_logit, h_norm_up, bn, 0.0)) {
                blocks_pruned += 1;
                continue;
            }
            var r = r0;
            while (r < r1) : (r += 1) {
                const s = dotF32(weights[r * hidden_dim ..][0..hidden_dim], h);
                const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
                if (betterCandidate(s, tok, best_logit, best_tok)) {
                    best_logit = s;
                    best_tok = tok;
                }
                cold_scanned += 1;
            }
        }
    } else {
        var r = env.shortlist_len;
        while (r < env.vocab_size) : (r += 1) {
            const s = dotF32(weights[r * hidden_dim ..][0..hidden_dim], h);
            const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
            if (betterCandidate(s, tok, best_logit, best_tok)) {
                best_logit = s;
                best_tok = tok;
            }
            cold_scanned += 1;
        }
    }

    return .{
        .token_id = best_tok,
        .logit = best_logit,
        .cold_rows_scanned = cold_scanned,
        .cold_blocks_pruned = blocks_pruned,
        .full_scan_forced = force_full,
    };
}

/// Brute-force reference greedy argmax across all `vocab_size` rows (for 0-ULP verification).
pub fn evalFullRef(weights: []const f32, h: []const f32, vocab_size: usize, vocab_map: ?[]const u32) struct { token_id: u32, logit: f32 } {
    const d = h.len;
    var best_logit: f32 = -std.math.inf(f32);
    var best_tok: u32 = std.math.maxInt(u32);
    for (0..vocab_size) |r| {
        const s = dotF32(weights[r * d ..][0..d], h);
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        if (r == 0 or betterCandidate(s, tok, best_logit, best_tok)) {
            best_logit = s;
            best_tok = tok;
        }
    }
    return .{ .token_id = best_tok, .logit = best_logit };
}

// ------------------------------------------------------------------------------------------------
// P2 Extension: Per-Row Cauchy-Schwarz INT8 Shadow Screening + Exact BF16 Fixed Split-K Rescore
// Supports greedy (T=0, k=1), CERT=1 top-2 margins (k=2), and bounded T>0 top-K (k <= 64).
// ------------------------------------------------------------------------------------------------

/// Maximum bounded top-K supported for certified zero-KLD screening (above this, fail closed to full BF16).
pub const max_certified_top_k: usize = 64;
/// Group size for `SIOQ_TIER_I8_HEAD (12)` per-group symmetric INT8 shadow weights.
pub const i8_group_size: usize = 32;
/// Fixed split-K lane width matching Metal `mv.metal` and CUDA fixed-order BF16 rescore.
pub const split_k_lanes: usize = 32;

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16Rne(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

/// Exact fixed split-K order BF16 dot product (32 lane chains of FMA + deterministic binary tree reduction).
/// Bit-identical to Metal `tf_dsv41_mv` (`mv.metal`) and CUDA `dsv41_head_bf16_rescore`.
pub fn dotBf16FixedSplitK(row_bf16: []const u16, x_bf16: []const u16) f32 {
    std.debug.assert(row_bf16.len == x_bf16.len);
    var lanes: [split_k_lanes]f32 = @splat(0.0);
    var i: usize = 0;
    while (i < row_bf16.len) : (i += 1) {
        const lane = i & (split_k_lanes - 1);
        lanes[lane] = @mulAdd(f32, bf16ToF32(x_bf16[i]), bf16ToF32(row_bf16[i]), lanes[lane]);
    }
    // Deterministic butterfly tree reduction (stride 1, 2, 4, 8, 16) matching simd_shuffle_xor / __shfl_xor_sync.
    var stride: usize = 1;
    while (stride < split_k_lanes) : (stride <<= 1) {
        var j: usize = 0;
        while (j < split_k_lanes) : (j += stride * 2) {
            lanes[j] = lanes[j] + lanes[j + stride];
        }
    }
    return lanes[0];
}

/// Sampling query descriptor determining whether certified zero-KLD screening is eligible.
pub const ScreenQuery = struct {
    temperature: f32 = 0.0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
    /// When true (e.g. `CERT=1` margin verification), certifies at least top-2 exact BF16 logits & margin.
    need_top2_margin: bool = false,

    /// Returns the exact certified `k` (`1..=64`) if certified screening is mathematically zero-KLD exact,
    /// or `null` when unbounded tail logits are required (forces fail-closed full BF16 evaluation).
    pub fn requiredK(q: ScreenQuery) ?usize {
        if (!std.math.isFinite(q.temperature) or q.temperature < 0.0) return null;
        if (!std.math.isFinite(q.top_p) or !std.math.isFinite(q.min_p)) return null;
        if (q.temperature == 0.0) {
            return if (q.need_top2_margin) 2 else 1;
        }
        // T > 0: certified zero-KLD ONLY when top_k is explicitly bounded in [1, 64].
        // Unbounded top_k == 0 or top_k > 64 (or pure top_p / min_p over the full tail) MUST fail closed!
        if (q.top_k == 0 or q.top_k > max_certified_top_k) return null;
        const k: usize = q.top_k;
        return if (q.need_top2_margin and k < 2) 2 else k;
    }
};

/// `SIOQ_TIER_I8_HEAD (12)` per-32 symmetric INT8 shadow head + conservative per-row Cauchy-Schwarz error bounds `c_r`.
/// `c_r >= ||W_bf16[r] - W_q[r]||_2 + max(2^-10, 2*(D+16)*eps_f32) * ||W_bf16[r]||_2` (rounded strictly UP to f32).
pub const I8ShadowHead = struct {
    vocab_size: usize,
    hidden_dim: usize,
    groups_per_row: usize,
    /// Per-32 symmetric INT8 quantized shadow weights `[vocab_size][hidden_dim]`.
    q_codes: []i8,
    /// Per-32 group scales `[vocab_size][groups_per_row]` (`amax / 127.0`).
    scales: []f32,
    /// Conservative per-row Cauchy-Schwarz error bound `c_r` `[vocab_size]` (always finite, >= 0, rounded UP).
    c_bounds: []f32,

    pub fn deinit(self: *I8ShadowHead, alloc: std.mem.Allocator) void {
        alloc.free(self.q_codes);
        alloc.free(self.scales);
        alloc.free(self.c_bounds);
        self.* = undefined;
    }

    /// Quantizes BF16 `head.weight` `[vocab_size][hidden_dim]` once at load into `I8ShadowHead`
    /// with mathematically airtight per-row Cauchy-Schwarz bounds `c_r`.
    pub fn buildFromBf16(
        alloc: std.mem.Allocator,
        w_bf16: []const u16,
        vocab_size: usize,
        hidden_dim: usize,
    ) Error!I8ShadowHead {
        if (vocab_size == 0 or hidden_dim == 0) return error.InvalidArg;
        const need = std.math.mul(usize, vocab_size, hidden_dim) catch return error.InvalidArg;
        if (w_bf16.len != need) return error.InvalidArg;
        const groups_per_row = (hidden_dim + i8_group_size - 1) / i8_group_size;

        const q_codes = alloc.alloc(i8, need) catch return error.OutOfMemory;
        errdefer alloc.free(q_codes);
        const scales = alloc.alloc(f32, vocab_size * groups_per_row) catch return error.OutOfMemory;
        errdefer alloc.free(scales);
        const c_bounds = alloc.alloc(f32, vocab_size) catch return error.OutOfMemory;
        errdefer alloc.free(c_bounds);

        // Slack absorbs worst-case FP32 dot rounding differences between exact BF16 fixed split-K and INT8 shadow.
        const eps_f32: f64 = 1.1920928955078125e-7; // 2^-23
        const two_neg_10: f64 = 1.0 / 1024.0; // 2^-10
        const fp_slack: f64 = @max(two_neg_10, 2.0 * @as(f64, @floatFromInt(hidden_dim + 16)) * eps_f32);
        const guard = roundUpFactor(hidden_dim);

        for (0..vocab_size) |r| {
            const w_row = w_bf16[r * hidden_dim ..][0..hidden_dim];
            const q_row = q_codes[r * hidden_dim ..][0..hidden_dim];
            const s_row = scales[r * groups_per_row ..][0..groups_per_row];

            var err_sq: f64 = 0.0;
            var w_sq: f64 = 0.0;

            for (0..groups_per_row) |g| {
                const j0 = g * i8_group_size;
                const j1 = @min(hidden_dim, j0 + i8_group_size);
                var amax: f32 = 0.0;
                for (j0..j1) |j| {
                    const wf = bf16ToF32(w_row[j]);
                    if (!std.math.isFinite(wf)) return error.InvalidArg;
                    amax = @max(amax, @abs(wf));
                }
                const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                s_row[g] = sc;
                const inv_sc: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                for (j0..j1) |j| {
                    const wf = bf16ToF32(w_row[j]);
                    const qi_f = if (sc > 0.0) @round(wf * inv_sc) else 0.0;
                    const qi_clamped: i8 = @intFromFloat(std.math.clamp(qi_f, -127.0, 127.0));
                    q_row[j] = qi_clamped;
                    const wq: f64 = @as(f64, @floatFromInt(qi_clamped)) * @as(f64, @floatCast(sc));
                    const wd: f64 = @floatCast(wf);
                    const diff = wd - wq;
                    err_sq += diff * diff;
                    w_sq += wd * wd;
                }
            }

            const c_f64 = (@sqrt(err_sq) + fp_slack * @sqrt(w_sq)) * guard;
            // Round strictly UP to f32 so the stored bound never underestimates c_r.
            const c_f32: f32 = std.math.nextAfter(f32, @floatCast(c_f64), std.math.inf(f32));
            c_bounds[r] = c_f32;
        }

        return .{
            .vocab_size = vocab_size,
            .hidden_dim = hidden_dim,
            .groups_per_row = groups_per_row,
            .q_codes = q_codes,
            .scales = scales,
            .c_bounds = c_bounds,
        };
    }

    /// Validates pre-packed `SIOQ_TIER_I8_HEAD (12)` buffers (copied into owned storage).
    pub fn buildFromPrepacked(
        alloc: std.mem.Allocator,
        q_codes: []const i8,
        scales: []const f32,
        c_bounds: []const f32,
        vocab_size: usize,
        hidden_dim: usize,
    ) Error!I8ShadowHead {
        if (vocab_size == 0 or hidden_dim == 0) return error.InvalidArg;
        const need = std.math.mul(usize, vocab_size, hidden_dim) catch return error.InvalidArg;
        const groups_per_row = (hidden_dim + i8_group_size - 1) / i8_group_size;
        if (q_codes.len != need or scales.len != vocab_size * groups_per_row or c_bounds.len != vocab_size) {
            return error.InvalidArg;
        }
        for (c_bounds) |cb| if (!std.math.isFinite(cb) or cb < 0.0) return error.InvalidArg;
        for (scales) |sc| if (!std.math.isFinite(sc) or sc < 0.0) return error.InvalidArg;
        const qc = alloc.dupe(i8, q_codes) catch return error.OutOfMemory;
        errdefer alloc.free(qc);
        const sc = alloc.dupe(f32, scales) catch return error.OutOfMemory;
        errdefer alloc.free(sc);
        const cb = alloc.dupe(f32, c_bounds) catch return error.OutOfMemory;
        return .{
            .vocab_size = vocab_size,
            .hidden_dim = hidden_dim,
            .groups_per_row = groups_per_row,
            .q_codes = qc,
            .scales = sc,
            .c_bounds = cb,
        };
    }
};

/// Computes the INT8 shadow dot product for one row against `x_f32`.
pub fn dotI8Shadow(q_row: []const i8, s_row: []const f32, x_f32: []const f32) f32 {
    const d = q_row.len;
    const ng = s_row.len;
    var acc: f32 = 0.0;
    for (0..ng) |g| {
        const j0 = g * i8_group_size;
        const j1 = @min(d, j0 + i8_group_size);
        var gsum: f32 = 0.0;
        for (j0..j1) |j| {
            gsum = @mulAdd(f32, @as(f32, @floatFromInt(q_row[j])), x_f32[j], gsum);
        }
        acc = @mulAdd(f32, gsum, s_row[g], acc);
    }
    return acc;
}

pub const TopKItem = struct {
    token_id: u32 = std.math.maxInt(u32),
    logit: f32 = -std.math.inf(f32),
};

pub const TopKScreenResult = struct {
    /// Exact BF16 top-K items sorted by `(logit desc, token_id asc)` in `[0..k)`.
    items: [max_certified_top_k]TopKItem = @splat(.{}),
    /// Number of certified exact top-K entries (`1..=64`).
    k: usize = 0,
    /// Number of rows actually evaluated in exact BF16 (`k` initial seeds + surviving candidates).
    survivors_rescored: usize = 0,
    /// Number of vocabulary rows mathematically pruned without touching BF16 weights.
    rows_pruned: usize = 0,
    /// True if query was unbounded, non-finite, or exceeded `max_survivors` (full BF16 scan used).
    fell_back_full: bool = false,
    /// Exact BF16 top-1 minus top-2 logit margin (`NaN` if `k < 2`).
    top2_margin: f32 = std.math.nan(f32),
};

fn insertTopK(buf: []TopKItem, len: *usize, cap: usize, cand: TopKItem) void {
    // Keep buf[0..len.*] sorted descending by (logit, lower token_id).
    var pos: usize = len.*;
    if (pos == cap) {
        if (!betterCandidate(cand.logit, cand.token_id, buf[cap - 1].logit, buf[cap - 1].token_id)) return;
        pos = cap - 1;
    } else {
        len.* += 1;
    }
    while (pos > 0 and betterCandidate(cand.logit, cand.token_id, buf[pos - 1].logit, buf[pos - 1].token_id)) {
        buf[pos] = buf[pos - 1];
        pos -= 1;
    }
    buf[pos] = cand;
}

/// Brute-force reference exact BF16 top-K using identical `dotBf16FixedSplitK` order (for 0-ULP verification).
pub fn evalFullBf16TopKRef(
    w_bf16: []const u16,
    x_bf16: []const u16,
    vocab_size: usize,
    k: usize,
    vocab_map: ?[]const u32,
) Error!TopKScreenResult {
    const d = x_bf16.len;
    if (vocab_size == 0 or d == 0 or k == 0 or k > max_certified_top_k or k > vocab_size) return error.InvalidArg;
    if (w_bf16.len != vocab_size * d) return error.InvalidArg;
    if (vocab_map) |vm| if (vm.len != vocab_size) return error.InvalidArg;

    var res: TopKScreenResult = .{ .k = k, .survivors_rescored = vocab_size, .rows_pruned = 0, .fell_back_full = true };
    var len: usize = 0;
    for (0..vocab_size) |r| {
        const s = dotBf16FixedSplitK(w_bf16[r * d ..][0..d], x_bf16);
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        insertTopK(res.items[0..k], &len, k, .{ .token_id = tok, .logit = s });
    }
    res.top2_margin = if (k >= 2) res.items[0].logit - res.items[1].logit else std.math.nan(f32);
    return res;
}

/// Certified zero-KLD `lm_head` screening + exact BF16 fixed split-K survivor rescore!
/// - Computes `dot_q[r]` via `I8ShadowHead`, finds the `k` initial seeds, rescores those `k` rows in exact BF16
///   to obtain the exact lower threshold `tau_k`, prunes every row with `dot_q[r] + ||x||_2 * c_r < tau_k` strictly,
///   and rescores ONLY the survivors in exact BF16 with fixed split-K order!
/// - Mathematically guarantees **0 missed top-k items (`0.0000` KLD / exact bit-identical argmax, top-K, & top-2 margins)**!
/// - Fails safely back to full BF16 when `query` is unbounded (`T > 0` with `top_k == 0` or `top_k > 64`), non-finite,
///   or when survivors exceed `max_survivors` (pass `0` for unlimited survivors).
pub fn evalCertifiedTopK(
    alloc: std.mem.Allocator,
    shadow: *const I8ShadowHead,
    w_bf16: []const u16,
    x_bf16: []const u16,
    query: ScreenQuery,
    vocab_map: ?[]const u32,
    max_survivors: usize,
) Error!TopKScreenResult {
    const V = shadow.vocab_size;
    const D = shadow.hidden_dim;
    if (x_bf16.len != D or w_bf16.len != V * D) return error.InvalidArg;
    if (vocab_map) |vm| if (vm.len != V) return error.InvalidArg;

    const k_opt = query.requiredK();
    if (k_opt == null) {
        // Unbounded query (e.g. T > 0 without top_k <= 64, or invalid temp): fail closed to full BF16!
        const fallback_k: usize = @min(V, if (query.need_top2_margin) @as(usize, 2) else @as(usize, 1));
        return evalFullBf16TopKRef(w_bf16, x_bf16, V, fallback_k, vocab_map);
    }
    const k = @min(k_opt.?, V);

    // Convert x_bf16 -> f32 and compute conservative ||x||_2 upper bound
    const x_f32 = alloc.alloc(f32, D) catch return error.OutOfMemory;
    defer alloc.free(x_f32);
    for (x_bf16, x_f32) |b, *xf| xf.* = bf16ToF32(b);
    const x_norm_up = hNorm2Upper(x_f32);
    if (!std.math.isFinite(x_norm_up)) {
        return evalFullBf16TopKRef(w_bf16, x_bf16, V, k, vocab_map);
    }

    // Pass 1: INT8 shadow dot products + track top-k seed row indices by (dot_q desc, canonical_id asc)
    const dot_q = alloc.alloc(f32, V) catch return error.OutOfMemory;
    defer alloc.free(dot_q);
    var seed_items: [max_certified_top_k]TopKItem = @splat(.{});
    var seed_rows: [max_certified_top_k]usize = @splat(0);
    var seed_len: usize = 0;

    for (0..V) |r| {
        const dq = dotI8Shadow(
            shadow.q_codes[r * D ..][0..D],
            shadow.scales[r * shadow.groups_per_row ..][0..shadow.groups_per_row],
            x_f32,
        );
        dot_q[r] = dq;
        if (!std.math.isFinite(dq)) {
            return evalFullBf16TopKRef(w_bf16, x_bf16, V, k, vocab_map);
        }
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        // Track row index alongside TopKItem in sorted order
        var pos: usize = seed_len;
        if (pos == k) {
            if (!betterCandidate(dq, tok, seed_items[k - 1].logit, seed_items[k - 1].token_id)) continue;
            pos = k - 1;
        } else {
            seed_len += 1;
        }
        while (pos > 0 and betterCandidate(dq, tok, seed_items[pos - 1].logit, seed_items[pos - 1].token_id)) {
            seed_items[pos] = seed_items[pos - 1];
            seed_rows[pos] = seed_rows[pos - 1];
            pos -= 1;
        }
        seed_items[pos] = .{ .token_id = tok, .logit = dq };
        seed_rows[pos] = r;
    }

    // Pass 2: Rescore the `k` initial seeds in exact BF16 fixed split-K order to obtain tight exact threshold `tau_k`.
    var res: TopKScreenResult = .{ .k = k, .fell_back_full = false };
    var exact_len: usize = 0;
    for (0..seed_len) |si| {
        const r = seed_rows[si];
        const exact_s = dotBf16FixedSplitK(w_bf16[r * D ..][0..D], x_bf16);
        if (!std.math.isFinite(exact_s)) {
            return evalFullBf16TopKRef(w_bf16, x_bf16, V, k, vocab_map);
        }
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        insertTopK(res.items[0..k], &exact_len, k, .{ .token_id = tok, .logit = exact_s });
    }
    const tau_k: f64 = @floatCast(res.items[exact_len - 1].logit);

    // Pass 3: Cauchy-Schwarz pruning — prune row r ONLY when `dot_q[r] + ||x||_2 * c_r < tau_k` strictly!
    // Rescore ONLY surviving non-seed rows in exact BF16 fixed split-K order.
    var rescored: usize = seed_len;
    var pruned: usize = 0;
    const cap_limit = if (max_survivors == 0) V else max_survivors;

    for (0..V) |r| {
        // Skip already-rescored seed rows
        var is_seed = false;
        for (0..seed_len) |si| {
            if (seed_rows[si] == r) {
                is_seed = true;
                break;
            }
        }
        if (is_seed) continue;

        const ub: f64 = @as(f64, @floatCast(dot_q[r])) + x_norm_up * @as(f64, @floatCast(shadow.c_bounds[r]));
        // Strict `<` guarantees exact ties are NEVER pruned!
        if (std.math.isFinite(ub) and ub < tau_k) {
            pruned += 1;
            continue;
        }
        rescored += 1;
        if (rescored > cap_limit and cap_limit < V) {
            return evalFullBf16TopKRef(w_bf16, x_bf16, V, k, vocab_map);
        }
        const exact_s = dotBf16FixedSplitK(w_bf16[r * D ..][0..D], x_bf16);
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        insertTopK(res.items[0..k], &exact_len, k, .{ .token_id = tok, .logit = exact_s });
    }

    res.survivors_rescored = rescored;
    res.rows_pruned = pruned;
    res.top2_margin = if (k >= 2) res.items[0].logit - res.items[1].logit else std.math.nan(f32);
    return res;
}

test "sioq_lm_head_shortlist: certified INT8 Cauchy-Schwarz screen has 0 missed top-k across adversarial, heavy-tailed, CERT=1 top-2, bounded T>0, and fail-closed unbounded cases" {
    const alloc = std.testing.allocator;
    const vocab: usize = 512;
    const dim: usize = 128;

    const w_bf16 = try alloc.alloc(u16, vocab * dim);
    defer alloc.free(w_bf16);
    var x_bf16: [dim]u16 = undefined;

    var prng = std.Random.DefaultPrng.init(0xC5_41_7091);
    const rnd = prng.random();

    // Build adversarial mixed matrix: Gaussian rows + heavy-tailed Cauchy/outlier-channel rows + near-ties!
    for (0..vocab) |r| {
        for (0..dim) |j| {
            var v: f32 = rnd.floatNorm(f32) * 0.25;
            if (r % 17 == 0) {
                // Heavy-tailed outlier channel (stresses INT8 quantization error!)
                if (j == (r * 7) % dim) v = (if ((r & 1) == 0) @as(f32, 1.0) else -1.0) * 18.5;
            } else if (r >= 400 and r < 420) {
                // Heavy-tailed Cauchy-like ratio
                const denom = @max(@abs(rnd.floatNorm(f32)), 0.05);
                v = std.math.clamp(rnd.floatNorm(f32) / denom * 0.3, -12.0, 12.0);
            }
            w_bf16[r * dim + j] = f32ToBf16Rne(v);
        }
    }
    // Plant exact ties between two distant rows (row 10 and row 480) to test lowest-ID tie-breaking!
    @memcpy(w_bf16[480 * dim ..][0..dim], w_bf16[10 * dim ..][0..dim]);
    // Plant near-tie (differing by 1 BF16 ULP in one coordinate) between row 11 and row 481!
    @memcpy(w_bf16[481 * dim ..][0..dim], w_bf16[11 * dim ..][0..dim]);
    w_bf16[481 * dim + 3] +%= 1;

    var shadow = try I8ShadowHead.buildFromBf16(alloc, w_bf16, vocab, dim);
    defer shadow.deinit(alloc);

    var vmap: [vocab]u32 = undefined;
    for (0..vocab) |r| vmap[r] = @intCast((r * 257 + 19) % vocab);
    try validateDraftVocabMap(alloc, &vmap, vocab);

    // 1. Greedy T=0 (k=1), CERT=1 top-2 margins (k=2), and bounded T>0 top-K (k=8, 32, 64) across 40 queries
    const test_queries = [_]ScreenQuery{
        .{ .temperature = 0.0, .need_top2_margin = false }, // greedy k=1
        .{ .temperature = 0.0, .need_top2_margin = true }, // CERT=1 k=2
        .{ .temperature = 0.7, .top_k = 8, .top_p = 0.9, .min_p = 0.05 }, // bounded top_k=8
        .{ .temperature = 1.0, .top_k = 32, .top_p = 0.95 }, // bounded top_k=32
        .{ .temperature = 0.8, .top_k = 64, .need_top2_margin = true }, // max bounded top_k=64
    };

    var total_pruned: usize = 0;
    var total_checked: usize = 0;

    for (0..25) |trial| {
        if (trial == 0) {
            // Peaked vector aligned with tied row 10 (exact tie with row 480!)
            @memcpy(&x_bf16, w_bf16[10 * dim ..][0..dim]);
        } else if (trial == 1) {
            // Peaked vector aligned with near-tied row 11 (1-ULP difference vs row 481!)
            @memcpy(&x_bf16, w_bf16[11 * dim ..][0..dim]);
        } else if (trial == 2) {
            // Peaked vector aligned with heavy-tailed outlier row 34
            @memcpy(&x_bf16, w_bf16[34 * dim ..][0..dim]);
        } else {
            // Random & peaked hidden vectors
            const boost_row = rnd.uintLessThan(usize, vocab);
            for (0..dim) |j| {
                const base = rnd.floatNorm(f32) * 0.4 + bf16ToF32(w_bf16[boost_row * dim + j]) * 1.5;
                x_bf16[j] = f32ToBf16Rne(base);
            }
        }

        for (test_queries) |q| {
            const k = q.requiredK().?;
            const ref = try evalFullBf16TopKRef(w_bf16, &x_bf16, vocab, k, &vmap);
            const got = try evalCertifiedTopK(alloc, &shadow, w_bf16, &x_bf16, q, &vmap, 0);
            try std.testing.expect(!got.fell_back_full);
            try std.testing.expectEqual(ref.k, got.k);
            // Assert 0 missed top-k items & bit-identical exact BF16 logits!
            for (0..k) |i| {
                try std.testing.expectEqual(ref.items[i].token_id, got.items[i].token_id);
                try std.testing.expectEqual(
                    @as(u32, @bitCast(ref.items[i].logit)),
                    @as(u32, @bitCast(got.items[i].logit)),
                );
            }
            if (k >= 2) {
                try std.testing.expectEqual(
                    @as(u32, @bitCast(ref.top2_margin)),
                    @as(u32, @bitCast(got.top2_margin)),
                );
            }
            total_pruned += got.rows_pruned;
            total_checked += vocab;
        }
    }
    // Verify substantial pruning actually occurred (> 60% of rows pruned on average!)
    try std.testing.expect(total_pruned * 100 > total_checked * 60);

    // 2. Unbounded T>0 queries MUST fail closed to full BF16!
    const unbounded_queries = [_]ScreenQuery{
        .{ .temperature = 0.7, .top_k = 0, .top_p = 0.95 }, // pure top_p needs full tail
        .{ .temperature = 0.7, .top_k = 65, .top_p = 1.0 }, // k > 64 exceeds cap
        .{ .temperature = 1.0, .top_k = 0, .min_p = 0.05 }, // min_p without bounded top_k
        .{ .temperature = -0.1, .top_k = 8 }, // invalid negative T
        .{ .temperature = std.math.nan(f32), .top_k = 8 }, // NaN T
    };
    for (unbounded_queries) |uq| {
        try std.testing.expectEqual(@as(?usize, null), uq.requiredK());
        const res = try evalCertifiedTopK(alloc, &shadow, w_bf16, &x_bf16, uq, &vmap, 0);
        try std.testing.expect(res.fell_back_full);
        try std.testing.expectEqual(vocab, res.survivors_rescored);
        try std.testing.expectEqual(@as(usize, 0), res.rows_pruned);
    }

    // 3. Non-finite x fails closed cleanly to full BF16
    var bad_x = x_bf16;
    bad_x[7] = 0x7fc0; // BF16 NaN
    const bad_res = try evalCertifiedTopK(alloc, &shadow, w_bf16, &bad_x, .{ .temperature = 0.0 }, &vmap, 0);
    try std.testing.expect(bad_res.fell_back_full);

    // 4. Prepacked SIOQ_TIER_I8_HEAD round-trip produces identical results
    var pre = try I8ShadowHead.buildFromPrepacked(alloc, shadow.q_codes, shadow.scales, shadow.c_bounds, vocab, dim);
    defer pre.deinit(alloc);
    const r1 = try evalCertifiedTopK(alloc, &shadow, w_bf16, &x_bf16, .{ .temperature = 0.0, .need_top2_margin = true }, &vmap, 0);
    const r2 = try evalCertifiedTopK(alloc, &pre, w_bf16, &x_bf16, .{ .temperature = 0.0, .need_top2_margin = true }, &vmap, 0);
    try std.testing.expectEqual(r1.items[0].token_id, r2.items[0].token_id);
    try std.testing.expectEqual(@as(u32, @bitCast(r1.top2_margin)), @as(u32, @bitCast(r2.top2_margin)));
}

test "sioq_lm_head_shortlist: 0-ULP exactness on peaked, adversarial cold-tail, exact-tie, block-pruned, and T>0 cases" {
    const alloc = std.testing.allocator;
    const vocab: usize = 256;
    const dim: usize = 32;
    const shortlist: usize = 64;
    const block_rows: usize = 24; // 192 cold rows -> 8 cold blocks

    const weights = try alloc.alloc(f32, vocab * dim);
    defer alloc.free(weights);

    // Deterministic pseudo-random matrix with controlled norms:
    // - Hot shortlist [0..64): norm ~ 2.0 (row 5 has strong norm ~ 5.0)
    // - Cold blocks 0..6 [64..232): small norm ~ 0.35
    // - Cold block 7 [232..256): row 245 has larger adversarial norm ~ 2.5
    var rng: u32 = 0x510C_7777;
    for (0..vocab) |r| {
        const scale: f32 = if (r == 5)
            0.90
        else if (r == 245)
            0.45
        else if (r < shortlist)
            0.25
        else
            0.05;
        for (0..dim) |j| {
            rng = rng *% 1664525 +% 1013904223;
            const u: f32 = (@as(f32, @floatFromInt(rng >> 8)) / 16777216.0) * 2.0 - 1.0;
            weights[r * dim + j] = u * scale;
        }
    }

    // Build frequency-ordered DRAFT_VOCAB_MAP permutation (bijection over 0..255)
    var vmap: [vocab]u32 = undefined;
    for (0..vocab) |r| vmap[r] = @intCast((r * 131 + 17) % vocab);
    try validateDraftVocabMap(alloc, &vmap, vocab);

    const built = try buildTailEnvelope(alloc, weights, vocab, dim, shortlist, block_rows);
    defer alloc.free(built.owned_blocks);
    const env = built.envelope;

    // Case 1: Peaked hidden vector aligned with hot row 5 -> skips ENTIRE cold tail (0 cold rows scanned!)
    var h_hot: [dim]f32 = undefined;
    @memcpy(&h_hot, weights[5 * dim ..][0..dim]);
    const ref_hot = evalFullRef(weights, &h_hot, vocab, &vmap);
    const fast_hot = try evalGreedyShortlist(weights, &h_hot, env, &vmap, 0.0);
    try std.testing.expectEqual(ref_hot.token_id, fast_hot.token_id);
    try std.testing.expectEqual(@as(u32, @bitCast(ref_hot.logit)), @as(u32, @bitCast(fast_hot.logit)));
    try std.testing.expectEqual(@as(usize, 0), fast_hot.cold_rows_scanned);
    try std.testing.expect(!fast_hot.full_scan_forced);

    // Case 2: Adversarial cold-tail winner aligned with cold row 245 -> Cauchy-Schwarz triggers fallback,
    // prunes low-norm cold blocks 0..6, scans cold block 7, and recovers the EXACT 0-ULP cold winner!
    var h_cold: [dim]f32 = undefined;
    @memcpy(&h_cold, weights[245 * dim ..][0..dim]);
    const ref_cold = evalFullRef(weights, &h_cold, vocab, &vmap);
    const fast_cold = try evalGreedyShortlist(weights, &h_cold, env, &vmap, 0.0);
    try std.testing.expectEqual(ref_cold.token_id, fast_cold.token_id);
    try std.testing.expectEqual(@as(u32, @bitCast(ref_cold.logit)), @as(u32, @bitCast(fast_cold.logit)));
    try std.testing.expectEqual(vmap[245], fast_cold.token_id);
    try std.testing.expect(fast_cold.cold_rows_scanned > 0);
    try std.testing.expect(fast_cold.cold_blocks_pruned >= 1);

    // Case 3: Temperature > 0 ALWAYS forces full-vocab scan even when hot shortlist margin is huge!
    const sampled = try evalGreedyShortlist(weights, &h_hot, env, &vmap, 0.001);
    try std.testing.expect(sampled.full_scan_forced);
    try std.testing.expectEqual(vocab - shortlist, sampled.cold_rows_scanned);
    try std.testing.expectEqual(ref_hot.token_id, sampled.token_id);

    // Case 4: Exact tie boundary between a hot row (higher canonical ID) and a cold row (lower canonical ID):
    // strict `>` forces fallback so the lowest-canonical-ID tie-breaking rule is 100% preserved!
    var tie_w = try alloc.alloc(f32, 4 * 4);
    defer alloc.free(tie_w);
    @memset(tie_w, 0.0);
    tie_w[0 * 4 + 0] = 1.0; // hot row 0 -> canonical ID 3
    tie_w[2 * 4 + 0] = 1.0; // cold row 2 -> canonical ID 1 (same dot product = 2.0, LOWER canonical ID!)
    const tie_map = [_]u32{ 3, 2, 1, 0 };
    const tie_built = try buildTailEnvelope(alloc, tie_w, 4, 4, 2, 2);
    defer alloc.free(tie_built.owned_blocks);
    const h_tie = [_]f32{ 2.0, 0.0, 0.0, 0.0 };
    const ref_tie = evalFullRef(tie_w, &h_tie, 4, &tie_map);
    const fast_tie = try evalGreedyShortlist(tie_w, &h_tie, tie_built.envelope, &tie_map, 0.0);
    try std.testing.expectEqual(@as(u32, 1), ref_tie.token_id);
    try std.testing.expectEqual(ref_tie.token_id, fast_tie.token_id);
    try std.testing.expect(fast_tie.cold_rows_scanned > 0);

    // Case 5: Non-finite inputs fail closed; I8_HEAD err_l2 certification respects strict margin
    try std.testing.expect(!canSkipColdTail(std.math.nan(f32), 1.0, 0.1, 0.0));
    try std.testing.expect(!canSkipColdTail(10.0, std.math.inf(f64), 0.1, 0.0));
    try std.testing.expect(!canSkipColdTail(10.0, 1.0, 0.1, -0.1));
    try std.testing.expect(certifyI8HeadTop1(12.0, 0.1, 10.0, 0.1, 5.0, 0.0)); // 12 - 0.5 > 10 + 0.5
    try std.testing.expect(!certifyI8HeadTop1(11.0, 0.1, 10.0, 0.1, 5.0, 0.0)); // 11 - 0.5 == 10 + 0.5 -> fail closed!
    try std.testing.expect(!certifyI8HeadTop1(12.0, 0.1, 10.0, 0.1, 5.0, 0.7)); // T > 0 -> fail closed!

    // Case 6: Duplicate entry in DRAFT_VOCAB_MAP rejected fail-closed
    var bad_map = vmap;
    bad_map[1] = bad_map[0];
    try std.testing.expectError(error.InvalidArg, validateDraftVocabMap(alloc, &bad_map, vocab));
}
