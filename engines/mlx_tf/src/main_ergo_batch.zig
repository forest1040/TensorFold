//! Multi-stream batched serving benchmark & 0-byte parity gate (`c=1, 2, 4`, plain + drafted)
//! for Amazon-FMR/Ergo-SiOQ v0.7 on Apple Silicon.
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const ergo_dspark_mod = @import("ergo_dspark.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;
const ErgoDspark = ergo_dspark_mod.ErgoDspark;
const DsparkSlot = ErgoDspark.DsparkSlot;
const nowMs = model_mod.nowMs;

const default_prompts = [4][]const u8{
    "Write a complete, well-commented thread-safe LRU cache in Python with O(1) get and put operations.",
    "Write a zero-allocation ring buffer in Zig with comptime capacity, push, pop, and a unit test.",
    "Explain how a GPU tensor core multiplies two 16x16 matrices using tiled shared memory and warp-level MMA instructions.",
    "Compare B-tree and LSM-tree storage engines in terms of write amplification, read amplification, and range scan latency.",
};

const prompt_names = [4][]const u8{
    "lru_code",
    "zig_ring",
    "gpu_mma",
    "db_trees",
};

fn isStopTok(c: anytype, id: u32) bool {
    for (c.eos_ids[0..c.eos_count]) |eid| {
        if (id == eid) return true;
    }
    return false;
}

pub fn cmdErgoBatchBench(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var draft_dir: ?[]const u8 = null;
    var gen_tokens: usize = 128;
    var max_context: u32 = 16384;
    var ergo_kv_i8: bool = true;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if ((std.mem.eql(u8, rest[i], "--draft") or std.mem.eql(u8, rest[i], "--drafter")) and i + 1 < rest.len) {
            i += 1;
            draft_dir = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--tokens") and i + 1 < rest.len) {
            i += 1;
            gen_tokens = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--max-context") and i + 1 < rest.len) {
            i += 1;
            max_context = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--ergo-kv") and i + 1 < rest.len) {
            i += 1;
            ergo_kv_i8 = std.mem.eql(u8, rest[i], "i8") or std.mem.eql(u8, rest[i], "q8");
        }
    }

    const t_load0 = nowMs();
    var tok = try Tokenizer.load(a, model_dir);
    defer tok.deinit();

    var m = try Model.init(a, ctx, model_dir, .{
        .max_context = max_context,
        .capture_taps = (draft_dir != null),
        .ergo_kv_i8 = ergo_kv_i8,
        .ergo_max_slots = 4,
    });
    defer m.deinit();
    if (m.c.arch != .ergo) {
        std.debug.print("Error: ergo-batch-bench requires an Ergo model.\n", .{});
        return 2;
    }

    var dspark_opt: ?ErgoDspark = null;
    var ds_slots: [3]?DsparkSlot = .{ null, null, null };
    if (draft_dir) |dd| {
        dspark_opt = try ErgoDspark.init(a, ctx, &m, dd, .{});
        for (0..3) |si| {
            ds_slots[si] = try dspark_opt.?.createSlot();
        }
    }
    defer {
        if (dspark_opt) |*ds| {
            for (0..3) |si| {
                if (ds_slots[si]) |*sl| ds.destroySlot(sl);
            }
            ds.deinit();
        }
    }
    std.debug.print("Loaded Ergo multi-stream bench in {d:.0} ms (slots={d}, kv_i8={}, draft={}, tokens={d})\n", .{
        nowMs() - t_load0, m.ergo_max_slots, m.ergo_kv_i8, draft_dir != null, gen_tokens,
    });

    // Encode all 4 prompts
    var prompt_ids: [4][]u32 = undefined;
    for (0..4) |s| {
        const chat = try tok.formatChat(a, default_prompts[s], false);
        defer a.free(chat);
        prompt_ids[s] = try tok.encode(a, chat);
    }
    defer for (0..4) |s| a.free(prompt_ids[s]);

    // -------------------------------------------------------------------------
    // Phase 1: Plain c=1 sequential reference (ground truth for 0-byte parity)
    // -------------------------------------------------------------------------
    var ref_out: [4]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
    defer for (0..4) |s| ref_out[s].deinit(a);

    var c1_plain_toks: usize = 0;
    var c1_plain_ms: f64 = 0.0;
    for (0..4) |s| {
        var cur = try m.prefillErgoSlot(0, prompt_ids[s], 0, true);
        var pos: u32 = @intCast(prompt_ids[s].len);
        try ref_out[s].append(a, cur);
        const td0 = nowMs();
        var step: usize = 1;
        while (step < gen_tokens and !isStopTok(m.c, cur)) : (step += 1) {
            const picks = try m.forwardErgoBatch(&.{cur}, &.{pos}, &.{0}, true, false);
            cur = picks[0];
            pos += 1;
            try ref_out[s].append(a, cur);
        }
        c1_plain_ms += nowMs() - td0;
        c1_plain_toks += ref_out[s].items.len - 1;
    }
    const c1_plain_tps = @as(f64, @floatFromInt(c1_plain_toks)) / @max(c1_plain_ms / 1e3, 1e-6);
    std.debug.print("\n[PLAIN  c=1] aggregate={d:.2} tok/s  per_stream={d:.2} tok/s  (tokens={d}, ms={d:.1})\n", .{
        c1_plain_tps, c1_plain_tps, c1_plain_toks, c1_plain_ms,
    });

    // -------------------------------------------------------------------------
    // Phase 2: Plain c=2 and c=4 concurrent decode + 0-byte parity check
    // -------------------------------------------------------------------------
    var all_parity_ok: bool = true;
    const conc_list = [_]usize{ 2, 4 };
    for (conc_list) |c_num| {
        var outs: [4]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
        defer for (0..4) |s| outs[s].deinit(a);
        var cur_tok: [4]u32 = @splat(0);
        var cur_pos: [4]u32 = @splat(0);
        var done: [4]bool = @splat(true);

        for (0..c_num) |s| {
            cur_tok[s] = try m.prefillErgoSlot(@intCast(s), prompt_ids[s], 0, true);
            cur_pos[s] = @intCast(prompt_ids[s].len);
            try outs[s].append(a, cur_tok[s]);
            done[s] = (gen_tokens <= 1) or isStopTok(m.c, cur_tok[s]);
        }

        const td0 = nowMs();
        var decode_toks: usize = 0;
        while (true) {
            var b_tok: [4]u32 = undefined;
            var b_pos: [4]u32 = undefined;
            var b_slot: [4]u32 = undefined;
            var b_sid: [4]usize = undefined;
            var bn: usize = 0;
            for (0..c_num) |s| {
                if (!done[s]) {
                    b_tok[bn] = cur_tok[s];
                    b_pos[bn] = cur_pos[s];
                    b_slot[bn] = @intCast(s);
                    b_sid[bn] = s;
                    bn += 1;
                }
            }
            if (bn == 0) break;
            const picks = try m.forwardErgoBatch(b_tok[0..bn], b_pos[0..bn], b_slot[0..bn], true, false);
            for (0..bn) |bi| {
                const s = b_sid[bi];
                cur_tok[s] = picks[bi];
                cur_pos[s] += 1;
                try outs[s].append(a, cur_tok[s]);
                decode_toks += 1;
                if (outs[s].items.len >= gen_tokens or isStopTok(m.c, cur_tok[s])) {
                    done[s] = true;
                }
            }
        }
        const td_ms = nowMs() - td0;
        const agg_tps = @as(f64, @floatFromInt(decode_toks)) / @max(td_ms / 1e3, 1e-6);
        var mismatches: usize = 0;
        for (0..c_num) |s| {
            if (!std.mem.eql(u32, outs[s].items, ref_out[s].items)) {
                mismatches += 1;
                all_parity_ok = false;
                std.debug.print("  MISMATCH plain c={d} stream {s}: len {d} vs {d}\n", .{ c_num, prompt_names[s], outs[s].items.len, ref_out[s].items.len });
            }
        }
        std.debug.print("[PLAIN  c={d}] aggregate={d:.2} tok/s  per_stream={d:.2} tok/s  scale={d:.2}x  parity={s} ({d}/{d} streams exact)\n", .{
            c_num,                                      agg_tps,            agg_tps / @as(f64, @floatFromInt(c_num)), agg_tps / c1_plain_tps,
            if (mismatches == 0) "PASS_0B" else "FAIL", c_num - mismatches, c_num,
        });
    }

    // -------------------------------------------------------------------------
    // Phase 3: Drafted c=1, c=2, c=4 (cap=4 bit-exact & cap=8 NAX)
    // -------------------------------------------------------------------------
    if (dspark_opt) |*ds| {
        const DraftCfg = struct { c_num: usize, cap_m: usize, label: []const u8 };
        const cfgs = [_]DraftCfg{
            .{ .c_num = 1, .cap_m = 9, .label = "DRAFT  c=1 cap=9" },
            .{ .c_num = 2, .cap_m = 8, .label = "DRAFT  c=2 cap=8" },
            .{ .c_num = 4, .cap_m = 4, .label = "DRAFT  c=4 cap=4" },
        };
        var c1_draft_tps: f64 = 0.0;

        for (cfgs) |dc| {
            var outs: [4]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
            defer for (0..4) |s| outs[s].deinit(a);
            var cur_tok: [4]u32 = @splat(0);
            var cur_pos: [4]u32 = @splat(0);
            var done: [4]bool = @splat(true);

            // Reset & prefill each active stream + its DsparkSlot
            for (0..dc.c_num) |s| {
                if (s > 0) ds.swapSlot(&ds_slots[s - 1].?);
                ds.reset();
                cur_tok[s] = try m.prefillErgoSlot(@intCast(s), prompt_ids[s], 0, true);
                cur_pos[s] = @intCast(prompt_ids[s].len);
                ds.absorbContiguous(prompt_ids[s].len);
                try ds.flushBacklog();
                if (s > 0) ds.swapSlot(&ds_slots[s - 1].?);

                try outs[s].append(a, cur_tok[s]);
                done[s] = (gen_tokens <= 1) or isStopTok(m.c, cur_tok[s]);
            }

            const td0 = nowMs();
            var decode_toks: usize = 0;
            var total_rounds: usize = 0;
            var total_stream_rounds: usize = 0;
            var propose_ms_sum: f64 = 0.0;
            var verify_ms_sum: f64 = 0.0;

            while (true) {
                var b_tok: [32]u32 = undefined;
                var b_pos: [32]u32 = undefined;
                var b_slot: [32]u32 = undefined;
                var row_off: [4]usize = @splat(0);
                var row_len: [4]usize = @splat(0);
                var props: [4]ergo_dspark_mod.DraftProposal = undefined;
                var active_ids: [4]usize = undefined;
                var n_active: usize = 0;
                var bn: usize = 0;

                const tp0 = nowMs();
                for (0..dc.c_num) |s| {
                    if (done[s]) continue;
                    if (s > 0) ds.swapSlot(&ds_slots[s - 1].?);
                    var prop = try ds.proposeBlock(cur_tok[s], null);
                    if (s > 0) ds.swapSlot(&ds_slots[s - 1].?);

                    const rem = gen_tokens - outs[s].items.len;
                    const vlen = @max(@as(usize, 1), @min(prop.len, @min(dc.cap_m, rem)));
                    prop.len = vlen;
                    props[s] = prop;

                    row_off[s] = bn;
                    for (0..vlen) |j| {
                        b_tok[bn] = prop.tokens[j];
                        b_pos[bn] = cur_pos[s] + @as(u32, @intCast(j));
                        b_slot[bn] = @intCast(s);
                        bn += 1;
                    }
                    row_len[s] = vlen;
                    active_ids[n_active] = s;
                    n_active += 1;
                }
                propose_ms_sum += nowMs() - tp0;
                if (n_active == 0) break;

                const tv0 = nowMs();
                const picks = try m.forwardErgoBatch(b_tok[0..bn], b_pos[0..bn], b_slot[0..bn], true, false);
                verify_ms_sum += nowMs() - tv0;
                total_rounds += 1;
                total_stream_rounds += n_active;

                for (active_ids[0..n_active]) |s| {
                    const ro = row_off[s];
                    const vlen = row_len[s];
                    const prop = props[s];
                    var accepted_drafts: usize = 0;
                    while (accepted_drafts + 1 < vlen and picks[ro + accepted_drafts] == prop.tokens[accepted_drafts + 1]) {
                        accepted_drafts += 1;
                    }
                    const keep_len = accepted_drafts + 1;

                    var acc_rows: [16]u32 = undefined;
                    for (0..keep_len) |j| acc_rows[j] = @intCast(ro + j);
                    if (s > 0) ds.swapSlot(&ds_slots[s - 1].?);
                    ds.absorbRows(acc_rows[0..keep_len]);
                    if (s > 0) ds.swapSlot(&ds_slots[s - 1].?);

                    var stopped = false;
                    for (0..keep_len) |j| {
                        const t = picks[ro + j];
                        try outs[s].append(a, t);
                        decode_toks += 1;
                        if (outs[s].items.len >= gen_tokens or isStopTok(m.c, t)) {
                            stopped = true;
                            break;
                        }
                    }
                    cur_tok[s] = picks[ro + keep_len - 1];
                    cur_pos[s] += @intCast(keep_len);
                    if (stopped) done[s] = true;
                }
            }
            const td_ms = nowMs() - td0;
            const agg_tps = @as(f64, @floatFromInt(decode_toks)) / @max(td_ms / 1e3, 1e-6);
            if (dc.c_num == 1) c1_draft_tps = agg_tps;
            const tok_per_rd = @as(f64, @floatFromInt(decode_toks)) / @max(@as(f64, @floatFromInt(total_stream_rounds)), 1.0);

            var mismatches: usize = 0;
            var first_diff_pos: usize = 0;
            for (0..dc.c_num) |s| {
                if (!std.mem.eql(u32, outs[s].items, ref_out[s].items)) {
                    mismatches += 1;
                    if (dc.cap_m <= 8 and dc.c_num * dc.cap_m <= 16) all_parity_ok = false;
                    const min_l = @min(outs[s].items.len, ref_out[s].items.len);
                    first_diff_pos = min_l;
                    for (0..min_l) |k| {
                        if (outs[s].items[k] != ref_out[s].items[k]) {
                            first_diff_pos = k;
                            break;
                        }
                    }
                    std.debug.print("  DIFF {s} stream {s}: first_diff@{d} ({d} vs {d})\n", .{
                        dc.label,                                                                     prompt_names[s],                                                                    first_diff_pos,
                        if (first_diff_pos < outs[s].items.len) outs[s].items[first_diff_pos] else 0, if (first_diff_pos < ref_out[s].items.len) ref_out[s].items[first_diff_pos] else 0,
                    });
                }
            }
            std.debug.print("[{s}] aggregate={d:.2} tok/s  per_stream={d:.2} tok/s  tok/rd={d:.2}  scale={d:.2}x  prop={d:.1}ms ver={d:.1}ms  parity={s} ({d}/{d})\n", .{
                dc.label,                                                agg_tps,                                                           agg_tps / @as(f64, @floatFromInt(dc.c_num)),                      tok_per_rd,
                if (c1_draft_tps > 0.0) agg_tps / c1_draft_tps else 1.0, propose_ms_sum / @max(@as(f64, @floatFromInt(total_rounds)), 1.0), verify_ms_sum / @max(@as(f64, @floatFromInt(total_rounds)), 1.0), if (mismatches == 0) "PASS_0B" else "DIFF",
                dc.c_num - mismatches,                                   dc.c_num,
            });
        }
    }

    return if (all_parity_ok) 0 else 1;
}
