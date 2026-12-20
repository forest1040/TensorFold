//! Lossless greedy and sampled speculative decoding loops for Amazon-FMR/Ergo-dspark.
const owner_mod = @import("ergo_dspark.zig");
const std = owner_mod.std;
const spec_mod = owner_mod.spec_mod;
const samp_mod = owner_mod.samp_mod;
const DraftProposal = owner_mod.DraftProposal;
const ErgoDsparkDecoder = owner_mod.ErgoDsparkDecoder;
const RecallCorpus = owner_mod.RecallCorpus;
const SamLookup = owner_mod.sam_mod.SamLookup;
const nowMs = owner_mod.nowMs;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn contextCopyEnabled() bool {
    if (getenv("MLX_TF_RECALL")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        return true;
    }
    if (getenv("MLX_TF_ERGO_COPY")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        return true;
    }
    return true;
}

fn recallMinMatch() usize {
    if (getenv("TF_RECALL_MIN_MATCH")) |raw| {
        if (std.fmt.parseInt(usize, std.mem.span(raw), 10)) |v| {
            if (v >= 4 and v <= 32) return v;
        } else |_| {}
    }
    return 8;
}

fn recallMaxDraft() usize {
    if (getenv("TF_RECALL_SHORT_MAX")) |raw| {
        if (std.fmt.parseInt(usize, std.mem.span(raw), 10)) |v| {
            if (v >= 4 and v <= 15) return v;
        } else |_| {}
    }
    return 8;
}

fn dsparkTimingEnabled() bool {
    const raw = getenv("MLX_TF_DSPARK_TIMING") orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

fn matchSliceTail(haystack: []const u32, needle: []const u32, exclude_tail: usize, max_drafts: usize, out: *DraftProposal) bool {
    const ngram = needle.len;
    if (haystack.len <= ngram + exclude_tail + 3 or max_drafts < 4) return false;
    const search_end = haystack.len - ngram - exclude_tail - 1;
    const search_start = if (search_end > 16384) search_end - 16384 else 0;
    const last_tok = needle[ngram - 1];

    var pos: usize = search_end;
    while (true) {
        if (haystack[pos + ngram - 1] == last_tok and std.mem.eql(u32, haystack[pos .. pos + ngram], needle)) {
            const cont_start = pos + ngram;
            const avail = (haystack.len - exclude_tail) - cont_start;
            const k = @min(max_drafts, avail);
            if (k >= 4) {
                out.len = k + 1;
                out.tokens[0] = last_tok;
                for (0..k) |j| out.tokens[1 + j] = haystack[cont_start + j];
                return true;
            }
        }
        if (pos == search_start) break;
        pos -= 1;
    }
    return false;
}

/// Fast zero-GPU-cost short-match Recall (`TensorFold #6700` pattern):
/// Searches both current request history AND cross-request prior corpus for an exact
/// `min_match`-token suffix match (default 8) and proposes up to `max_drafts` target-verified tokens.
/// Uses a stricter cross-request match length (`min_match + 4`) near the prompt/reply boundary
/// (`emitted < min_match`) so identical chat-template headers never trigger false cross-request hits.
pub fn proposeRecall(history: []const u32, corpus: []const u32, emitted: usize, min_match: usize, max_drafts: usize, out: *DraftProposal) bool {
    const eff_min = if (emitted < min_match) min_match + 4 else min_match;
    if (history.len < eff_min or max_drafts < 4) return false;
    // 1. Check cross-request prior recall corpus
    if (corpus.len >= eff_min + 4) {
        const needle = history[history.len - eff_min ..];
        if (matchSliceTail(corpus, needle, 0, max_drafts, out)) return true;
    }
    // 2. Check current request history with stricter match (>= 12) so short repeated phrases never preempt Ergo-dspark
    const self_min = @max(min_match + 4, 12);
    if (history.len >= self_min + 5) {
        const needle_self = history[history.len - self_min ..];
        if (matchSliceTail(history, needle_self, 1, max_drafts, out)) return true;
    }
    return false;
}

pub fn proposeNgramCopy(history: []const u32, max_drafts: usize, out: *DraftProposal) bool {
    return proposeRecall(history, &.{}, 16, 8, @min(max_drafts, 15), out);
}

pub fn proposeRecallSam(
    history: []const u32,
    history_sam: ?*const SamLookup,
    corpus: *const RecallCorpus,
    emitted: usize,
    min_match: usize,
    max_drafts: usize,
    out: *DraftProposal,
) bool {
    const eff_min = if (emitted < min_match) min_match + 4 else min_match;
    if (history.len < eff_min or max_drafts < 4) return false;
    // 1. O(1) cross-request SamLookup (< 5 us)
    if (corpus.matchContinuation(history, eff_min, max_drafts, out)) return true;
    // 2. O(1) in-request SamLookup (min_match >= 12) for code/JSON edit bursts
    const self_min = @max(min_match + 4, 12);
    if (history_sam) |hs| {
        if (history.len >= self_min + 5) {
            var buf: [15]u32 = undefined;
            const kmax = @min(max_drafts, buf.len);
            const res = hs.matchContinuation(history, @intCast(self_min), buf[0..kmax]);
            if (res.draft_len >= 4) {
                out.len = res.draft_len + 1;
                out.tokens[0] = history[history.len - 1];
                for (0..res.draft_len) |j| out.tokens[1 + j] = buf[j];
                return true;
            }
        }
    }
    return false;
}

pub const Methods = struct {
    pub fn generate(
        self: *ErgoDsparkDecoder,
        prompt: []const u32,
        max_new_tokens: usize,
        stop_on_eos: bool,
        out_tokens: ?*std.ArrayList(u32),
        alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        const m = self.drafter.target;
        m.reset();
        self.drafter.reset();
        m.ane_dspark_active = (self.drafter.ane_handle != null);
        defer m.ane_dspark_active = false;

        var stats = spec_mod.SpecStats{};
        if (prompt.len == 0 or max_new_tokens == 0) return stats;

        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(alloc);
        try history.ensureTotalCapacity(alloc, prompt.len + @min(max_new_tokens, 2048));
        try history.appendSlice(alloc, prompt);
        const use_copy = contextCopyEnabled();
        var history_sam: ?SamLookup = if (use_copy) SamLookup.init(alloc, 16384) catch null else null;
        defer if (history_sam) |*hs| hs.deinit();
        if (history_sam) |*hs| {
            // Seed suffix automaton with prompt tail (up to 16K tokens, < 200 us)
            const seed = if (prompt.len > 14000) prompt[prompt.len - 14000 ..] else prompt;
            hs.appendTokens(seed);
        }

        const prefill_chunk: usize = @min(@as(usize, m.max_rows), @as(usize, self.drafter.ring_cap));
        var off: usize = 0;
        var pending: u32 = 0;
        while (off < prompt.len) {
            const n = @min(prompt.len - off, prefill_chunk);
            const is_last = (off + n == prompt.len);
            pending = try m.forwardCommitChain(prompt[off .. off + n], is_last, is_last);
            self.drafter.absorbContiguous(n);
            try self.drafter.flushBacklog();
            off += n;
        }

        const td0 = nowMs();
        const want_timing = dsparkTimingEnabled();
        var t_propose_ms: f64 = 0;
        var t_verify_ms: f64 = 0;
        var t_commit_ms: f64 = 0;
        var t_absorb_ms: f64 = 0;
        var sum_verify_len: usize = 0;
        var emitted: usize = 0;
        if (stop_on_eos and m.c.isEos(pending)) return stats;
        if (out_tokens) |lst| try lst.append(alloc, pending);
        if (on_token) |cb| cb(cb_ctx, pending);
        try history.append(alloc, pending);
        if (history_sam) |*hs| hs.extend(pending);
        emitted += 1;

        var keep_rows: [16]u32 = undefined;
        var copy_cooldown: usize = 0;
        var recall_streak: usize = 0;
        while (emitted < max_new_tokens and m.pos + 1 < m.max_context) {
            const rem_toks = max_new_tokens - emitted;
            const rem_ctx: usize = @as(usize, m.max_context) - m.pos;
            if (rem_toks <= 1 or rem_ctx < 2) {
                pending = try m.step(pending);
                self.drafter.absorbContiguous(1);
                try self.drafter.flushBacklog();
                stats.rounds += 1;
                if (stop_on_eos and m.c.isEos(pending)) break;
                if (out_tokens) |lst| try lst.append(alloc, pending);
                if (on_token) |cb| cb(cb_ctx, pending);
                try history.append(alloc, pending);
                emitted += 1;
                break;
            }

            const tp0 = nowMs();
            var prop = DraftProposal{};
            const base_rec_max = recallMaxDraft();
            const eff_rec_max: usize = if (recall_streak >= 1) @min(base_rec_max + 4, 14) else base_rec_max;
            const got_copy = use_copy and copy_cooldown == 0 and proposeRecallSam(
                history.items,
                if (history_sam) |*hs| hs else null,
                &self.drafter.recall_corpus,
                emitted,
                recallMinMatch(),
                @min(rem_toks - 1, eff_rec_max),
                &prop,
            );
            if (!got_copy) {
                if (copy_cooldown > 0) copy_cooldown -= 1;
                prop = try self.drafter.proposeBlock(pending, self.drafter.opts.confidence_threshold);
            }
            const tv0 = nowMs();
            const prop_ms = tv0 - tp0;
            if (want_timing) t_propose_ms += prop_ms;
            const verify_len = @max(@as(usize, 1), @min(prop.len, @min(rem_toks, rem_ctx)));
            sum_verify_len += verify_len;
            const picks = try m.verifyChainGreedy(prop.tokens[0..verify_len]);
            const tc0 = nowMs();
            const ver_ms = tc0 - tv0;
            if (want_timing) t_verify_ms += ver_ms;
            stats.rounds += 1;
            stats.drafts_proposed += verify_len - 1;

            var accepted_drafts: usize = 0;
            while (accepted_drafts + 1 < verify_len and picks[accepted_drafts] == prop.tokens[accepted_drafts + 1]) {
                accepted_drafts += 1;
            }
            if (got_copy) {
                if (accepted_drafts + 1 >= verify_len or accepted_drafts >= 6) {
                    recall_streak += 1;
                } else {
                    recall_streak = 0;
                    if (accepted_drafts < 4) copy_cooldown = 4;
                }
            } else {
                recall_streak = 0;
                self.drafter.depth_ctrl.observe(prop_ms, ver_ms, verify_len, accepted_drafts, self.drafter.last_used_ext);
            }
            stats.drafts_accepted += accepted_drafts;

            const keep_len = accepted_drafts + 1;
            for (0..keep_len) |i| keep_rows[i] = @intCast(i);
            try m.commitKeep(keep_rows[0..keep_len]);
            const ta0 = if (want_timing) nowMs() else 0;
            if (want_timing) t_commit_ms += ta0 - tc0;
            self.drafter.absorbContiguous(keep_len);
            if (self.drafter.committed_end - self.drafter.ctx_end >= 128) {
                try self.drafter.flushBacklog();
            }
            if (want_timing) t_absorb_ms += nowMs() - ta0;

            var hit_eos = false;
            for (0..keep_len) |i| {
                const tok = picks[i];
                if (stop_on_eos and m.c.isEos(tok)) {
                    hit_eos = true;
                    break;
                }
                if (out_tokens) |lst| try lst.append(alloc, tok);
                if (on_token) |cb| cb(cb_ctx, tok);
                try history.append(alloc, tok);
                if (history_sam) |*hs| hs.extend(tok);
                emitted += 1;
                if (emitted >= max_new_tokens) break;
            }
            if (hit_eos) break;
            pending = picks[keep_len - 1];
        }

        if (use_copy and history.items.len > 0) {
            self.drafter.recall_corpus.appendTokens(self.drafter.a, history.items);
        }
        stats.tokens_generated = emitted;
        stats.decode_ms = nowMs() - td0;
        if (want_timing and stats.rounds > 0) {
            const rf: f64 = @floatFromInt(stats.rounds);
            std.debug.print("[DSPARK_TIMING] toks={d} rounds={d} avg_vlen={d:.2} | propose={d:.2}ms/rd ({d:.1}%) verify={d:.2}ms/rd ({d:.1}%) commit={d:.2}ms/rd absorb={d:.2}ms/rd | tot={d:.1}ms ({d:.2} tok/s)\n", .{
                emitted,
                stats.rounds,
                @as(f64, @floatFromInt(sum_verify_len)) / rf,
                t_propose_ms / rf,
                100.0 * t_propose_ms / stats.decode_ms,
                t_verify_ms / rf,
                100.0 * t_verify_ms / stats.decode_ms,
                t_commit_ms / rf,
                t_absorb_ms / rf,
                stats.decode_ms,
                @as(f64, @floatFromInt(emitted)) * 1000.0 / stats.decode_ms,
            });
        }
        return stats;
    }

    pub fn generateSampled(
        self: *ErgoDsparkDecoder,
        prompt: []const u32,
        max_new_tokens: usize,
        stop_on_eos: bool,
        sp: samp_mod.SamplingParams,
        out_tokens: ?*std.ArrayList(u32),
        alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        if (sp.temperature <= 1e-6) {
            return self.generate(prompt, max_new_tokens, stop_on_eos, out_tokens, alloc, on_token, cb_ctx);
        }
        const m = self.drafter.target;
        m.reset();
        self.drafter.reset();
        m.ane_dspark_active = (self.drafter.ane_handle != null);
        defer m.ane_dspark_active = false;

        var stats = spec_mod.SpecStats{};
        if (prompt.len == 0 or max_new_tokens == 0) return stats;
        var rng = samp_mod.Rng.init(sp.seed);

        const prefill_chunk_s: usize = @min(@as(usize, m.max_rows), @as(usize, self.drafter.ring_cap));
        var off: usize = 0;
        while (off < prompt.len) {
            const n = @min(prompt.len - off, prefill_chunk_s);
            const is_last = (off + n == prompt.len);
            _ = try m.forwardCommitChain(prompt[off .. off + n], is_last, is_last);
            self.drafter.absorbContiguous(n);
            try self.drafter.flushBacklog();
            off += n;
        }
        var pending = try m.sampleRow(0, sp, &rng);

        const td0 = nowMs();
        var emitted: usize = 0;
        if (stop_on_eos and m.c.isEos(pending)) return stats;
        if (out_tokens) |lst| try lst.append(alloc, pending);
        if (on_token) |cb| cb(cb_ctx, pending);
        emitted += 1;

        var keep_rows: [16]u32 = undefined;
        const vocab = m.c.vocab_size;
        while (emitted < max_new_tokens and m.pos + 1 < m.max_context) {
            const rem_toks = max_new_tokens - emitted;
            const rem_ctx: usize = @as(usize, m.max_context) - m.pos;
            if (rem_toks <= 1 or rem_ctx < 2) {
                _ = try m.stepWithLogits(pending);
                self.drafter.absorbContiguous(1);
                pending = try m.sampleRow(0, sp, &rng);
                stats.rounds += 1;
                if (stop_on_eos and m.c.isEos(pending)) break;
                if (out_tokens) |lst| try lst.append(alloc, pending);
                if (on_token) |cb| cb(cb_ctx, pending);
                emitted += 1;
                break;
            }

            const prop = try self.drafter.proposeBlock(pending, self.drafter.opts.confidence_threshold);
            const verify_len = @min(prop.len, @min(rem_toks, rem_ctx));
            _ = try m.verifyChain(prop.tokens[0..verify_len]);
            stats.rounds += 1;
            stats.drafts_proposed += verify_len - 1;

            // Lossless Leviathan/Chen speculative verification using SparseDist + sampleResidual:
            // Draft proposal is a deterministic point mass Q(d) = 1, accepted with probability P(d),
            // and on rejection resampled from norm(max(0, P(v) - Q(v))) so marginal == P exactly.
            const all_logits = m.logits_buf.slice(u16, verify_len * vocab);
            const greedy_picks = m.out_tok_buf.slice(u32, verify_len);
            const max_vals = m.out_val_buf.slice(f32, verify_len);
            var accepted_drafts: usize = 0;
            var emitted_tokens: [16]u32 = undefined;
            var n_emit: usize = 0;

            while (accepted_drafts + 1 < verify_len) {
                const draft_tok = prop.tokens[accepted_drafts + 1];
                const row_logits = all_logits[accepted_drafts * vocab ..][0..vocab];
                var p_dist = try samp_mod.SparseDist.build(alloc, row_logits, greedy_picks[accepted_drafts], max_vals[accepted_drafts], sp);
                defer p_dist.deinit(alloc);
                const p_t = p_dist.probOf(draft_tok);
                if (rng.nextF32() < p_t) {
                    emitted_tokens[n_emit] = draft_tok;
                    n_emit += 1;
                    accepted_drafts += 1;
                } else {
                    var q_dist = samp_mod.SparseDist{};
                    defer q_dist.deinit(alloc);
                    try q_dist.cands.append(alloc, .{ .id = draft_tok, .prob = 1.0 });
                    emitted_tokens[n_emit] = samp_mod.sampleResidual(&p_dist, &q_dist, &rng);
                    n_emit += 1;
                    break;
                }
            }
            if (n_emit == accepted_drafts) {
                const bonus = try m.sampleRow(accepted_drafts, sp, &rng);
                emitted_tokens[n_emit] = bonus;
                n_emit += 1;
            }

            stats.drafts_accepted += accepted_drafts;
            const keep_len = accepted_drafts + 1;
            for (0..keep_len) |i| keep_rows[i] = @intCast(i);
            try m.commitKeep(keep_rows[0..keep_len]);
            self.drafter.absorbContiguous(keep_len);
            if (self.drafter.committed_end - self.drafter.ctx_end >= 128) {
                try self.drafter.flushBacklog();
            }

            var hit_eos = false;
            for (0..n_emit) |i| {
                const tok = emitted_tokens[i];
                if (stop_on_eos and m.c.isEos(tok)) {
                    hit_eos = true;
                    break;
                }
                if (out_tokens) |lst| try lst.append(alloc, tok);
                if (on_token) |cb| cb(cb_ctx, tok);
                emitted += 1;
                if (emitted >= max_new_tokens) break;
            }
            if (hit_eos) break;
            pending = emitted_tokens[n_emit - 1];
        }

        stats.tokens_generated = emitted;
        stats.decode_ms = nowMs() - td0;
        return stats;
    }
};
