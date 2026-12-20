const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next (Qwen4-35B-A3B) external DFlash2 drafter on CUDA: 5-layer GQA + dynamic convs + top-16 selector.
        const std = @import("std");
        const core = @import("core");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const ranks = @import("cuda_rank_engine.zig").NS(S);
        const window_graph = @import("cuda_window_graph.zig").NS(S);
        const verify_mod = @import("cuda_dflash2_verify.zig").NS(S);
        const state_mod = @import("cuda_dflash2_state.zig").NS(S);
        const cfg = @import("cuda_dflash2_config.zig");
        const weights_mod = @import("cuda_dflash2_weights.zig");
        const ops = @import("cuda_dflash2_ops.zig");

        pub const config_mod = cfg;
        pub const weights = weights_mod;
        pub const Scratch = state_mod.Scratch;
        pub const Lane = state_mod.Lane;
        pub const scratchBytes = state_mod.scratchBytes;
        pub const qmmPartBytes = state_mod.qmmPartBytes;
        pub const fixedBytes = state_mod.fixedBytes;
        pub const ringBytes = state_mod.ringBytes;
        pub const tapRows = state_mod.tapRows;
        pub const laneBytes = state_mod.laneBytes;

        const absorb_rows = state_mod.absorb_rows;
        const max_chunks = state_mod.max_chunks;
        const tap_row_bytes = state_mod.tap_row_bytes;
        const keep_window: usize = cfg.window_size + cfg.block_size; // 2056
        pub const max_timed_windows: usize = mtp.base_rows;
        pub const draft_prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55 };

        fn nowMs(io: std.Io) f64 {
            return @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds())) / 1e6;
        }

        /// Allocate verify-only target state and DFlash2 KV ring for one stream lane.
        pub fn openLane(gpa: std.mem.Allocator, e: *prompt.Engine, stream: cuda.Stream, cap: usize, draft_slot: *?mtp.Draft, dflash_slot: *?Lane) !void {
            draft_slot.* = try mtp.Draft.initVerifyOnly(gpa, e.driver, stream, cap, e.heads);
            dflash_slot.* = try Lane.init(e.driver, e.chunk);
        }

        pub const AbsorbKey = state_mod.AbsorbKey;
        pub const AbsorbGraphs = state_mod.AbsorbGraphs;

        pub const Drafter = struct {
            gpa: std.mem.Allocator,
            config: cfg.Config,
            quant_mode: weights_mod.QuantMode = .bf16,
            loaded: weights_mod.Weights,
            draft_head: ?@import("cuda_projection.zig").Projection = null,
            vocab_map: ?cuda.DeviceBuffer = null,
            draft_vocab: usize = cfg.vocab,
            ascii_vocab: usize = 0,
            non_ascii_bits: ?[]u64 = null,
            confidence: f64 = 0.0,
            conf_sampled: f64 = 0.0,
            probs_enabled: bool = false,
            plain_guard_enabled: bool = false,
            beta: f64 = 1.0,
            top_k: u32 = cfg.top_k,
            batch_enabled: bool = true,
            gumbel_enabled: bool = true,
            gumbel_margin: bool = false,
            ngram_len: usize = 4,
            kernels: ops.Kernels,
            scratch: Scratch,
            verify_ops: verify_mod.Verify,
            absorb_graphs: AbsorbGraphs = .{},
            chunk_cap: usize = mtp.base_rows,
            batch_graphs: *[ops.max_batch_lanes]BatchGraph,
            // Load-time measured costs for core/lanes depth & shared-round pricing.
            step_ms: f64 = 0,
            window_costs: [max_timed_windows]lanes.config.Cost = undefined,
            timed_windows: usize = 0,
            warm_state: ?WarmState = null,

            pub const WarmState = struct {
                engine: *prompt.Engine,
                stream: cuda.Stream,
                seq: prompt.Seq,
                draft: mtp.Draft,
                lane: Lane,
            };

            const BatchGraph = struct {
                exec: ?cuda.graph.Exec = null,
                key: u32 = 0,
                fn clear(bg: *BatchGraph) void {
                    if (bg.exec) |*ex| ex.deinit();
                    bg.exec = null;
                    bg.key = 0;
                }
            };

            fn envUsize(comptime key: [:0]const u8, default: usize) usize {
                const raw = std.c.getenv(key) orelse return default;
                const s = std.mem.span(raw);
                if (s.len == 0) return default;
                return std.fmt.parseInt(usize, s, 10) catch default;
            }

            fn envF64(comptime key: [:0]const u8, default: f64) f64 {
                const raw = std.c.getenv(key) orelse return default;
                const s = std.mem.span(raw);
                if (s.len == 0) return default;
                return std.fmt.parseFloat(f64, s) catch default;
            }

            fn envBool(comptime key: [:0]const u8, default: bool) bool {
                const raw = std.c.getenv(key) orelse return default;
                const s = std.mem.span(raw);
                if (s.len == 0) return default;
                return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
            }

            fn bitsToMode(bits: u8) weights_mod.QuantMode {
                return switch (bits) {
                    4 => .nvfp4,
                    8 => .mxfp8,
                    else => .bf16,
                };
            }

            /// Classify GPT-2 byte-level BPE tokens from tokenizer.json: bit set iff token decodes to any byte >= 128.
            fn loadNonAsciiBits(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8) ?[]u64 {
                const tok_path = std.fs.path.join(gpa, &.{ model_dir, "tokenizer.json" }) catch return null;
                defer gpa.free(tok_path);
                const bytes = std.Io.Dir.cwd().readFileAlloc(io, tok_path, gpa, .limited(64 << 20)) catch return null;
                defer gpa.free(bytes);
                const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return null;
                defer parsed.deinit();
                if (parsed.value != .object) return null;
                const model = parsed.value.object.get("model") orelse return null;
                if (model != .object) return null;
                const vocab_v = model.object.get("vocab") orelse return null;
                if (vocab_v != .object) return null;
                const words = (cfg.vocab + 63) / 64;
                const bits = gpa.alloc(u64, words) catch return null;
                @memset(bits, 0);
                var it = vocab_v.object.iterator();
                while (it.next()) |entry| {
                    if (entry.value_ptr.* != .integer) continue;
                    const id_i = entry.value_ptr.integer;
                    if (id_i < 0 or id_i >= cfg.vocab) continue;
                    const id: usize = @intCast(id_i);
                    var has_non_ascii = false;
                    var view = std.unicode.Utf8View.init(entry.key_ptr.*) catch {
                        has_non_ascii = true;
                        bits[id / 64] |= (@as(u64, 1) << @intCast(id % 64));
                        continue;
                    };
                    var cp_it = view.iterator();
                    while (cp_it.nextCodepoint()) |cp| {
                        // GPT-2 bytes_to_unicode maps ASCII 0x00..0x7F exclusively to 0x21..0x7E and 0x0100..0x0121.
                        const is_bpe_ascii = (cp >= 0x21 and cp <= 0x7E) or (cp >= 0x0100 and cp <= 0x0121);
                        if (!is_bpe_ascii) {
                            has_non_ascii = true;
                            break;
                        }
                    }
                    if (has_non_ascii) bits[id / 64] |= (@as(u64, 1) << @intCast(id % 64));
                }
                return bits;
            }

            fn isTokenNonAscii(bits: ?[]const u64, tok: u32) bool {
                const b = bits orelse return false;
                if (tok >= cfg.vocab) return false;
                return ((b[tok / 64] >> @intCast(tok % 64)) & 1) != 0;
            }

            /// Qwen4 special-token block (`<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, etc.) at 248044..248076.
            /// In sorted `draft_vocab_default.txt`, these sit at the tail (lines 79559..79591) and would be dropped
            /// when slicing `vocab_req < 79591` (e.g. `v65k`) unless explicitly preserved.
            pub const special_base: u32 = 248044;
            pub const special_count: usize = 33;

            pub fn isQwen4Special(tok: u32) bool {
                return tok >= special_base and tok < special_base + special_count;
            }

            /// Build a 128-aligned bounded hot vocab of `vocab_req` IDs from `base_ids`, optionally reserving the tail
            /// for all 33 Qwen4 special tokens (`248044..248076`) with zero duplicates (Volta V5 `v65k` fix).
            pub fn buildBoundedVocabIds(gpa: std.mem.Allocator, base_ids: []const u32, vocab_req: usize, keep_specials: bool) ![]u32 {
                const target_v = (@min(vocab_req, cfg.vocab) / 128) * 128;
                if (target_v < 128) return gpa.alloc(u32, 0);
                const seen = try gpa.alloc(bool, cfg.vocab);
                defer gpa.free(seen);
                @memset(seen, false);
                const out = try gpa.alloc(u32, target_v);
                errdefer gpa.free(out);
                const reserve: usize = if (keep_specials and target_v > special_count) special_count else 0;
                const regular_cap = target_v - reserve;
                var filled: usize = 0;
                for (base_ids) |id| {
                    if (filled >= regular_cap) break;
                    if (id >= cfg.vocab or seen[id]) continue;
                    if (reserve > 0 and isQwen4Special(id)) continue;
                    seen[id] = true;
                    out[filled] = id;
                    filled += 1;
                }
                var tok: u32 = 0;
                while (filled < regular_cap and tok < cfg.vocab) : (tok += 1) {
                    if (seen[tok]) continue;
                    if (reserve > 0 and isQwen4Special(tok)) continue;
                    seen[tok] = true;
                    out[filled] = tok;
                    filled += 1;
                }
                if (reserve > 0) {
                    for (0..special_count) |si| {
                        const sp = special_base + @as(u32, @intCast(si));
                        if (sp < cfg.vocab and !seen[sp] and filled < target_v) {
                            seen[sp] = true;
                            out[filled] = sp;
                            filled += 1;
                        }
                    }
                }
                return out;
            }

            fn loadDraftHead(gpa: std.mem.Allocator, io: std.Io, driver: *const cuda.Driver, e: *prompt.Engine, head_bits: u8, vocab_req: usize, script_vocab: bool, keep_specials: bool) !struct { head: ?@import("cuda_projection.zig").Projection, map: ?cuda.DeviceBuffer, vocab: usize, ascii_vocab: usize, non_ascii_bits: ?[]u64 } {
                if (head_bits == 0) return .{ .head = null, .map = null, .vocab = cfg.vocab, .ascii_vocab = 0, .non_ascii_bits = null };
                const head_mode = bitsToMode(head_bits);
                const head_t = try e.store.tensor("language_model.lm_head.weight");
                var ids_buf: ?[]u32 = null;
                defer if (ids_buf) |b| gpa.free(b);
                var ids_slice: ?[]const u32 = null;
                var v_take: usize = cfg.vocab;
                var v_ascii: usize = 0;
                var non_ascii_bits: ?[]u64 = null;
                errdefer if (non_ascii_bits) |b| gpa.free(b);
                if (vocab_req > 0 and vocab_req < cfg.vocab) {
                    const base_ids = try mtp.draftIds(gpa);
                    defer gpa.free(base_ids);
                    const all_ids = try buildBoundedVocabIds(gpa, base_ids, vocab_req, keep_specials);
                    ids_buf = all_ids;
                    v_take = all_ids.len;
                    if (v_take >= 128) {
                        if (script_vocab) {
                            if (loadNonAsciiBits(gpa, io, e.store.dir)) |bits| {
                                non_ascii_bits = bits;
                                const reordered = try gpa.alloc(u32, v_take);
                                var ascii_n: usize = 0;
                                for (all_ids[0..v_take]) |id| {
                                    // Keep Qwen4 special tokens in the ASCII fast-path prefix so `<|im_end|>`/`<think>` remain reachable.
                                    if (!isTokenNonAscii(bits, id) or (keep_specials and isQwen4Special(id))) {
                                        reordered[ascii_n] = id;
                                        ascii_n += 1;
                                    }
                                }
                                var tail_n: usize = ascii_n;
                                for (all_ids[0..v_take]) |id| {
                                    if (isTokenNonAscii(bits, id) and !(keep_specials and isQwen4Special(id))) {
                                        reordered[tail_n] = id;
                                        tail_n += 1;
                                    }
                                }
                                // Round ASCII prefix up to a 128-row tile boundary so it is a zero-copy qmmf.Weight prefix!
                                const ascii_aligned = @min(v_take, ((ascii_n + 127) / 128) * 128);
                                if (ascii_aligned >= 128 and ascii_aligned < v_take) {
                                    @memcpy(all_ids[0..v_take], reordered);
                                    v_ascii = ascii_aligned;
                                }
                                gpa.free(reordered);
                            }
                        }
                        ids_slice = all_ids[0..v_take];
                    } else {
                        v_take = cfg.vocab;
                    }
                }
                const rows_u16: []u16 = blk: {
                    if (head_t.dtype == .bf16) {
                        const out = try gpa.alloc(u16, v_take * cfg.hidden);
                        errdefer gpa.free(out);
                        if (ids_slice) |ids| {
                            for (ids, 0..) |id, oi| {
                                const src = head_t.bytes[@as(usize, id) * cfg.hidden * 2 ..][0 .. cfg.hidden * 2];
                                @memcpy(std.mem.sliceAsBytes(out[oi * cfg.hidden ..][0..cfg.hidden]), src);
                            }
                        } else {
                            @memcpy(std.mem.sliceAsBytes(out), head_t.bytes[0 .. v_take * cfg.hidden * 2]);
                        }
                        break :blk out;
                    } else if (head_t.dtype == .f8_e4m3 or head_t.dtype == .u8) {
                        break :blk try @import("cuda_projection_load.zig").NS(S).dequantRowsBf16(gpa, &e.store, "language_model.lm_head", wt.vocab, wt.dims, ids_slice);
                    } else {
                        if (non_ascii_bits) |b| gpa.free(b);
                        return .{ .head = null, .map = null, .vocab = cfg.vocab, .ascii_vocab = 0, .non_ascii_bits = null };
                    }
                };
                defer gpa.free(rows_u16);
                var proj = try weights_mod.quantizeBf16Rows(gpa, driver, std.mem.sliceAsBytes(rows_u16), v_take, cfg.hidden, head_mode);
                errdefer proj.free();
                var map_buf: ?cuda.DeviceBuffer = null;
                if (ids_slice) |ids| {
                    map_buf = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(ids));
                }
                return .{ .head = proj, .map = map_buf, .vocab = v_take, .ascii_vocab = v_ascii, .non_ascii_bits = non_ascii_bits };
            }

            pub fn init(gpa: std.mem.Allocator, io: std.Io, driver: *const cuda.Driver, e: *prompt.Engine, dir: []const u8) !*Drafter {
                return initWithBits(gpa, io, driver, e, dir, 0);
            }

            pub fn initWithBits(gpa: std.mem.Allocator, io: std.Io, driver: *const cuda.Driver, e: *prompt.Engine, dir: []const u8, drafter_bits: u8) !*Drafter {
                const head_bits: u8 = @intCast(@min(@as(usize, 8), envUsize("TF_FLASHNEXT_DFLASH2_HEAD_BITS", drafter_bits)));
                if (wt.dims != cfg.hidden or wt.vocab != cfg.vocab or !e.table.dense or (e.head_q.native == null and head_bits == 0)) return error.UnsupportedDFlash2Target;
                var config = try cfg.readConfig(gpa, io, dir);
                // Block-diffusion DFlash2 attends bidirectionally across the draft block (A/B verified +10 t/s over causal).
                config.causal = envBool("TF_FLASHNEXT_DFLASH2_CAUSAL", false);
                const quant_mode = bitsToMode(drafter_bits);
                const vocab_req = envUsize("TF_FLASHNEXT_DFLASH2_VOCAB", if (head_bits != 0) 147456 else cfg.vocab);
                const default_conf: f64 = 0.0;
                const default_conf_sampled: f64 = 0.0;
                const conf = envF64("TF_FLASHNEXT_DFLASH2_CONF", default_conf);
                const conf_sampled = envF64("TF_FLASHNEXT_DFLASH2_CONF_SAMPLED", default_conf_sampled);
                const probs_on = envBool("TF_FLASHNEXT_DFLASH2_PROBS", cuda.kernels.built_sm == 70);
                const plain_guard_on = envBool("TF_FLASHNEXT_DFLASH2_PLAIN_GUARD", cuda.kernels.built_sm == 70);
                const beta_raw = envF64("TF_FLASHNEXT_DFLASH2_BETA", 1.0);
                const beta = if (beta_raw > 0.0 and std.math.isFinite(beta_raw)) beta_raw else 1.0;
                const default_top_k: usize = if (cuda.kernels.built_sm == 70) ops.max_top_k else config.top_k;
                const top_k_req = envUsize("TF_FLASHNEXT_DFLASH2_TOPK", default_top_k);
                const top_k: u32 = @intCast(std.math.clamp(top_k_req, 1, ops.max_top_k));
                const batch_on = envBool("TF_FLASHNEXT_DFLASH2_BATCH", true);
                const gumbel_on = envBool("TF_FLASHNEXT_DFLASH2_GUMBEL", true);
                const gumbel_margin = envBool("TF_FLASHNEXT_DFLASH2_GUMBEL_MARGIN", true);
                const script_vocab = envBool("TF_FLASHNEXT_DFLASH2_SCRIPT_VOCAB", cuda.kernels.built_sm == 70);
                const keep_specials = envBool("TF_FLASHNEXT_DFLASH2_HOT_SPECIALS", cuda.kernels.built_sm == 70);
                const ngram_len = envUsize("TF_FLASHNEXT_DFLASH2_NGRAM", 4);
                var ck = try core.Checkpoint.openModel(gpa, io, dir);
                defer ck.close();
                defer ck.release();
                var loaded = try weights_mod.Weights.loadWithMode(gpa, driver, &ck, quant_mode);
                errdefer loaded.deinit();
                var dh = try loadDraftHead(gpa, io, driver, e, head_bits, vocab_req, script_vocab, keep_specials);
                errdefer {
                    if (dh.head) |*h| h.free();
                    if (dh.map) |*m| m.free();
                    if (dh.non_ascii_bits) |b| gpa.free(b);
                }
                var kernels = try ops.Kernels.load(driver);
                errdefer kernels.unload();
                var scratch = try Scratch.init(driver, !e.batch_k.native_lane.clusters);
                errdefer scratch.deinit();
                var verify_ops = try verify_mod.Verify.init(gpa, driver);
                errdefer verify_ops.deinit(gpa);
                const batch_graphs = try gpa.create([ops.max_batch_lanes]BatchGraph);
                batch_graphs.* = @splat(.{});
                errdefer gpa.destroy(batch_graphs);
                const self = try gpa.create(Drafter);
                self.* = .{
                    .gpa = gpa,
                    .config = config,
                    .quant_mode = quant_mode,
                    .loaded = loaded,
                    .draft_head = dh.head,
                    .vocab_map = dh.map,
                    .draft_vocab = dh.vocab,
                    .ascii_vocab = dh.ascii_vocab,
                    .non_ascii_bits = dh.non_ascii_bits,
                    .confidence = conf,
                    .conf_sampled = conf_sampled,
                    .probs_enabled = probs_on,
                    .plain_guard_enabled = plain_guard_on,
                    .beta = beta,
                    .top_k = top_k,
                    .batch_enabled = batch_on,
                    .gumbel_enabled = gumbel_on,
                    .gumbel_margin = gumbel_margin,
                    .ngram_len = ngram_len,
                    .kernels = kernels,
                    .scratch = scratch,
                    .verify_ops = verify_ops,
                    .chunk_cap = e.chunk,
                    .batch_graphs = batch_graphs,
                };
                std.log.info("flashnext CUDA DFlash2: loaded {s} (mode={s}, head_bits={d}, draft_vocab={d}, ascii_vocab={d}, hot_specials={}, ngram={d}, conf={d:.2}/{d:.2}, probs={}, plain_guard={}, beta={d:.2}, margin={}, batch={}, gumbel={}, block={d}, top_k={d}, taps={any})", .{ dir, @tagName(quant_mode), head_bits, dh.vocab, dh.ascii_vocab, keep_specials, ngram_len, conf, conf_sampled, probs_on, plain_guard_on, beta, gumbel_margin, batch_on, gumbel_on, config.block, top_k, config.taps });
                return self;
            }

            pub fn deinit(self: *Drafter) void {
                if (self.warm_state) |w| {
                    cuda.completion.drain(w.stream.d, w.stream, "DFlash2 warm-up cleanup did not complete");
                    self.clearWarm();
                }
                self.absorb_graphs.clear(self.gpa);
                for (self.batch_graphs) |*bg| bg.clear();
                self.gpa.destroy(self.batch_graphs);
                self.verify_ops.deinit(self.gpa);
                self.scratch.deinit();
                self.kernels.unload();
                if (self.non_ascii_bits) |b| self.gpa.free(b);
                if (self.vocab_map) |*m| m.free();
                if (self.draft_head) |*h| h.free();
                self.loaded.deinit();
                self.gpa.destroy(self);
            }

            /// Model facts for a Flash Next CUDA engine serving with this DFlash2 drafter.
            pub fn facts(self: *const Drafter, exact_width: usize, batch_rows: usize, max_streams: u32) lanes.Model {
                const width = @min(exact_width, self.chunk_cap);
                return .{
                    .exact_width = @intCast(width),
                    .first_copy_rows = @min(cfg.block_size, width),
                    .gpu_tokens = false,
                    .mtp = true,
                    .speculate = true,
                    .speculate_early = false,
                    .fixed_draft_block = true,
                    .draft_prior = &draft_prior,
                    .window_costs = self.window_costs[0..self.timed_windows],
                    .shared_heads = self.timed_windows > 0, // short contexts skip warm
                    .mtp_step_ms = self.step_ms,
                    .drafts = cfg.draft_rows,
                    .draft_probabilities = self.probs_enabled,
                    .plain_guard = self.plain_guard_enabled,
                    .streams_exact = true,
                    .hidden_rows = true,
                    .batch_rows = @intCast(@min(batch_rows, self.chunk_cap)),
                    .max_streams = max_streams,
                    .draft_streams = self.batch_enabled,
                };
            }

            pub fn linear(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, w: cuda.qmmf.Weight, x: u64, out: u64, rows: usize) !void {
                const need = e.batch_k.native_lane.partBytes(rows, w);
                if (need > self.scratch.qmm_part.len) return error.DFlash2Shape;
                try e.batch_k.nativeMatmul(stream, x, w.k, rows, w, out, self.scratch.qmm_part.ptr, .bf16);
            }

            fn linearF16(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, w: cuda.qmmf.Weight, x: u64, x_f16: u64, out: u64, rows: usize) !void {
                const need = e.batch_k.native_lane.partBytes(rows, w);
                if (need > self.scratch.qmm_part.len) return error.DFlash2Shape;
                try e.batch_k.nativeMatmulF16(stream, x, x_f16, w.k, rows, w, out, self.scratch.qmm_part.ptr, .bf16);
            }

            fn linearMany2(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, w0: cuda.qmmf.Weight, out0: u64, w1: cuda.qmmf.Weight, out1: u64, x: u64, rows: usize) !void {
                const parts_arr = [_]cuda.qmmf.Many{ .{ .w = w0, .out = out0 }, .{ .w = w1, .out = out1 } };
                const sm70_fuse = if (e.batch_k.native_lane.sm70_cublas) |sc| sc.fuse_bf16_cast else false;
                if ((rows <= 128 and cuda.qmmf.manyEligible(e.batch_k.native_lane, rows, &parts_arr)) or (sm70_fuse and rows <= cuda.qmmf.Sm70Cublas.f16_max_rows)) {
                    return e.batch_k.native_lane.matmulMany(stream, x, w0.k, rows, &parts_arr, self.scratch.qmm_part.ptr);
                }
                try self.linear(e, stream, w0, x, out0, rows);
                try self.linear(e, stream, w1, x, out1, rows);
            }

            fn linearMany3(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, w0: cuda.qmmf.Weight, out0: u64, w1: cuda.qmmf.Weight, out1: u64, w2: cuda.qmmf.Weight, out2: u64, x: u64, rows: usize) !void {
                const parts_arr = [_]cuda.qmmf.Many{ .{ .w = w0, .out = out0 }, .{ .w = w1, .out = out1 }, .{ .w = w2, .out = out2 } };
                const sm70_fuse = if (e.batch_k.native_lane.sm70_cublas) |sc| sc.fuse_bf16_cast else false;
                if ((rows <= 128 and cuda.qmmf.manyEligible(e.batch_k.native_lane, rows, &parts_arr)) or (sm70_fuse and rows <= cuda.qmmf.Sm70Cublas.f16_max_rows)) {
                    return e.batch_k.native_lane.matmulMany(stream, x, w0.k, rows, &parts_arr, self.scratch.qmm_part.ptr);
                }
                try self.linear(e, stream, w0, x, out0, rows);
                try self.linear(e, stream, w1, x, out1, rows);
                try self.linear(e, stream, w2, x, out2, rows);
            }

            fn absorbRows(self: *Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *Lane, taps_ptr: u64, start: u64, rows: usize) !void {
                return state_mod.runAbsorb(self, e, stream, lane, taps_ptr, start, rows, window_graph.enabled());
            }

            /// CUDA-graphed batched multi-stream absorb over staged rows and ring pointers.
            pub fn absorbBatch(self: *Drafter, e: *const prompt.Engine, stream: cuda.Stream, rows_meta: []const ops.AbsorbRow, rings_meta: []const ops.AbsorbRings) !void {
                if (rows_meta.len == 0) return;
                if (rows_meta.len > absorb_rows or rings_meta.len == 0 or rings_meta.len > ops.max_absorb_lanes) return error.DFlash2Shape;
                try self.scratch.absorb_rows_dev.uploadAsync(0, std.mem.sliceAsBytes(rows_meta), stream.handle);
                try self.scratch.absorb_rings_dev.uploadAsync(0, std.mem.sliceAsBytes(rings_meta), stream.handle);
                return state_mod.runAbsorb(self, e, stream, null, 0, 0, rows_meta.len, window_graph.enabled());
            }

            /// Absorb `rows` rows of target taps from `start` (prompts skip before `prompt_len - keep_window`).
            pub fn absorb(self: *Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *Lane, taps_ptr: u64, start: u64, rows: usize, prompt_len: u64, is_prompt: bool) !void {
                if (rows == 0) return;
                if (start < lane.end) return error.DraftContextGap;
                if (start > lane.end) lane.from = start;
                const end = start + rows;
                const keep_from = if (is_prompt) @max(start, prompt_len -| keep_window) else start;
                if (keep_from > lane.from and keep_from > lane.end) lane.from = keep_from;
                var pos = keep_from;
                while (pos < end) {
                    const n: usize = @intCast(@min(absorb_rows, end - pos));
                    const off = @as(usize, @intCast(pos - start)) * tap_row_bytes;
                    try self.absorbRows(e, stream, lane, taps_ptr + off, pos, n);
                    pos += n;
                }
                lane.end = end;
            }

            /// Prefill one prompt chunk `[at, stop)`: captures & absorbs taps when intersecting the trailing window.
            pub fn prefillChunk(self: *Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, lane: *Lane, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark) !void {
                return self.prefillChunkRanks(Tri, tri, null, e, stream, seq, lane, ids, at, stop, marks);
            }

            pub fn prefillChunkRanks(self: *Drafter, comptime Tri: type, tri: Tri, ranks_opt: ?*ranks.Session, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, lane: *Lane, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark) !void {
                if (stop <= at or stop - at > lane.taps_cap) return error.PromptTooLong;
                const last = stop == ids.len;
                const keep_from = ids.len -| keep_window;
                const want_taps = stop > keep_from;
                const hooks: batch.Hooks = .{
                    .logits = if (last) .last else .none,
                    .taps = if (want_taps) self.config.tapSpec(lane.taps.ptr) else .{},
                    .prompt = true,
                    .marks = marks,
                };
                if (ranks_opt) |r| {
                    try r.forward(Tri, tri, seq, ids[at..stop], hooks);
                } else {
                    try e.forward(Tri, tri, seq, ids[at..stop], hooks);
                }
                if (self.ngram_len >= 3) {
                    lane.syncHistoryPos(@intCast(at));
                    lane.pushTokens(ids[at..stop]);
                }
                if (want_taps) {
                    const tail_from = if (stop > at + 64) stop - 64 else at;
                    for (ids[tail_from..stop]) |tid| lane.observeToken(isTokenNonAscii(self.non_ascii_bits, tid));
                    try self.absorb(e, stream, lane, lane.taps.ptr, @intCast(at), stop - at, @intCast(ids.len), true);
                } else {
                    lane.from = @intCast(stop);
                    lane.end = @intCast(stop);
                }
            }

            /// Prefill one chunk for a lane that may or may not have drafting enabled.
            pub fn prefillLane(self: *Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, lane_opt: *?Lane, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark, last: bool) !void {
                return self.prefillLaneRanks(Tri, tri, null, e, stream, seq, lane_opt, ids, at, stop, marks, last);
            }

            pub fn prefillLaneRanks(self: *Drafter, comptime Tri: type, tri: Tri, ranks_opt: ?*ranks.Session, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, lane_opt: *?Lane, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark, last: bool) !void {
                if (lane_opt.*) |*dl| return self.prefillChunkRanks(Tri, tri, ranks_opt, e, stream, seq, dl, ids, at, stop, marks);
                if (ranks_opt) |r| return r.forward(Tri, tri, seq, ids[at..stop], .{ .logits = if (last) .last else .none, .prompt = true });
                return e.forward(Tri, tri, seq, ids[at..stop], .{ .logits = if (last) .last else .none, .prompt = true, .marks = marks });
            }

            pub fn flushLate(e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft) !void {
                return verify_mod.flushLate(e, stream, seq, d);
            }

            pub fn verify(self: *const Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft, lane: *Lane, ids: []const u32) !void {
                if (ids.len > lane.taps_cap or ids.len > e.chunk) return error.WindowTooWide;
                return verify_mod.verifyWithTail(Tri, tri, e, stream, seq, d, self.config.tapSpec(lane.taps.ptr), ids, &self.verify_ops);
            }

            pub fn verifyMany(self: *const Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, lanes_in: []const *Lane, idss: []const []const u32, out: u64) !void {
                return self.verifyManyBest(Tri, tri, e, stream, seqs, ds, lanes_in, idss, out, null);
            }

            pub fn verifyManyBest(self: *const Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, lanes_in: []const *Lane, idss: []const []const u32, out: u64, greedy_best: ?@import("cuda_head_screen.zig").NS(S).GreedyBestOut) !void {
                for (lanes_in, idss) |lane, ids| {
                    if (ids.len > lane.taps_cap or ids.len > e.chunk) return error.WindowTooWide;
                }
                const taps_ptrs = try e.gpa.alloc(u64, lanes_in.len);
                defer e.gpa.free(taps_ptrs);
                for (lanes_in, taps_ptrs) |lane, *dst| dst.* = lane.taps.ptr;
                return verify_mod.verifyManyBest(Tri, tri, e, stream, seqs, ds, taps_ptrs, self.config.tapSpec(0), idss, out, greedy_best);
            }

            pub fn rollback(e: *prompt.Engine, st: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft, keep: usize) !void {
                return verify_mod.rollback(e, st, seq, d, keep);
            }

            /// Idempotently absorb kept taps `[d.fed0, d.fed0 + keep)` into `lane` after verify/rollback.
            pub fn absorbKept(self: *Drafter, e: *const prompt.Engine, stream: cuda.Stream, d: *const mtp.Draft, lane: *Lane, keep: usize) !void {
                if (keep == 0 or keep > d.rows) return error.CannotRewind;
                const want_end: u64 = @intCast(d.fed0 + keep);
                if (lane.end == want_end) return;
                if (lane.end > want_end) return error.DraftContextGap;
                if (lane.end > d.fed0) {
                    const done: usize = @intCast(lane.end - d.fed0);
                    return self.absorb(e, stream, lane, lane.taps.ptr + done * tap_row_bytes, lane.end, keep - done, 0, false);
                }
                return self.absorb(e, stream, lane, lane.taps.ptr, @intCast(d.fed0), keep, 0, false);
            }

            /// Rollback target verify state to `keep` rows and absorb kept taps into DFlash2 if present.
            pub fn keepLane(self: *Drafter, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft, dl_opt: *?Lane, keep: usize) !void {
                try Drafter.rollback(e, stream, seq, d, keep);
                if (dl_opt.*) |*dl| try self.absorbKept(e, stream, d, dl, keep);
            }

            pub fn keepLaneRanks(self: *Drafter, comptime Tri: type, tri: Tri, ranks_opt: ?*ranks.Session, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft, dl_opt: *?Lane, keep: usize) !void {
                if (ranks_opt) |r| {
                    try r.keep(Tri, tri, seq, d, keep);
                } else {
                    try Drafter.rollback(e, stream, seq, d, keep);
                }
                if (dl_opt.*) |*dl| try self.absorbKept(e, stream, d, dl, keep);
            }

            pub fn draws(self: *const Drafter, stream: cuda.Stream, d: *mtp.Draft, sm: ?mtp.Sampling, masks: []const u32, out: []u32) !void {
                return self.verify_ops.draws(self.gpa, stream, d, sm, masks, out);
            }

            pub fn drawsMany(self: *const Drafter, stream: cuda.Stream, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32) !void {
                return self.verify_ops.drawsMany(self.gpa, stream, scores, ds, sms, masks, outs);
            }

            pub fn drawsManyReady(self: *const Drafter, stream: cuda.Stream, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32, ready: bool) !void {
                return self.verify_ops.drawsManyReady(self.gpa, stream, scores, ds, sms, masks, outs, ready);
            }

            fn sampleMetaFor(self: *const Drafter, sm_opt: ?mtp.Sampling, pos0: u64) ops.SampleMeta {
                if (!self.gumbel_enabled) return .{};
                const sm = sm_opt orelse return .{};
                if (!(sm.temperature > 0.0)) return .{};
                const t = @max(sm.temperature * self.beta, 1e-6);
                return .{
                    .seed = sm.seed,
                    .pos0 = pos0,
                    .inv_temp = @floatCast(1.0 / t),
                    .top_p = @floatCast(sm.top_p),
                    .min_log = @floatCast(sm.minLog()),
                    .top_k = sm.top_k | (if (self.gumbel_margin) @as(u32, 0x8000_0000) else 0),
                };
            }

            fn activeHead(self: *const Drafter, e: *const prompt.Engine, use_ascii: bool) struct { w: cuda.qmmf.Weight, vocab: usize } {
                if (self.draft_head) |h| {
                    var w = h.native.?;
                    if (use_ascii and self.ascii_vocab >= 128 and self.ascii_vocab < self.draft_vocab) {
                        w.n = @intCast(self.ascii_vocab);
                        // Preserve w.npad: physical row stride to the QPN6 E2M3 hi-2-bit plane!
                        return .{ .w = w, .vocab = self.ascii_vocab };
                    }
                    return .{ .w = w, .vocab = self.draft_vocab };
                }
                return .{ .w = e.head_q.native.?, .vocab = self.draft_vocab };
            }

            /// Graph-capturable body of the 5-layer block-8 draft pass, quantized/trimmed draft lm_head, and top-16 selector walk.
            fn encodeBlockBody(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *const Lane, chunk_count: u32, use_ascii: bool) !void {
                const s = &self.scratch;
                try ops.embed(&self.kernels, stream, s.ids.ptr, e.table.w.ptr, s.resid.ptr, cfg.block_size);
                const a: ops.AttendArgs = .{
                    .rows = cfg.block_size,
                    .window = cfg.window_size,
                    .ring = cfg.ring_size,
                    .chunks = chunk_count,
                    .scale = 1.0 / @sqrt(128.0),
                    .causal = @intFromBool(self.config.causal),
                };
                for (self.loaded.layers, 0..) |layer, i| {
                    try ops.norm(&self.kernels, stream, s.resid.ptr, s.yc.ptr, layer.in_norm, s.x.ptr, cfg.block_size, i > 0, &self.config);
                    try self.linear(e, stream, layer.attn_conv.proj.native.?, s.x.ptr, s.dyn.ptr, cfg.block_size);
                    try ops.conv(&self.kernels, stream, s.x.ptr, s.dyn.ptr, layer.attn_conv.base, s.xc.ptr, cfg.block_size, 0);
                    try self.linearMany3(e, stream, layer.q_proj.native.?, s.q_raw.ptr, layer.k_proj.native.?, s.k_raw.ptr, layer.v_proj.native.?, s.v_raw.ptr, s.xc.ptr, cfg.block_size);
                    try ops.blockQkv(&self.kernels, stream, s.q_raw.ptr, s.k_raw.ptr, s.v_raw.ptr, layer.q_norm, layer.k_norm, s.meta.ptr, s.q.ptr, s.kb.ptr, s.vb.ptr, &self.config);
                    try ops.attend(&self.kernels, stream, s.q.ptr, s.kb.ptr, s.vb.ptr, lane.k[i].ptr, lane.v[i].ptr, s.meta.ptr, s.part.ptr, s.attn.ptr, a);
                    try self.linear(e, stream, layer.o_proj.native.?, s.attn.ptr, s.y.ptr, cfg.block_size);
                    try ops.conv(&self.kernels, stream, s.y.ptr, s.dyn.ptr, layer.attn_conv.base, s.yc.ptr, cfg.block_size, 1);
                    try ops.norm(&self.kernels, stream, s.resid.ptr, s.yc.ptr, layer.post_norm, s.x.ptr, cfg.block_size, true, &self.config);
                    try self.linear(e, stream, layer.mlp_conv.proj.native.?, s.x.ptr, s.dyn.ptr, cfg.block_size);
                    try ops.conv(&self.kernels, stream, s.x.ptr, s.dyn.ptr, layer.mlp_conv.base, s.xc.ptr, cfg.block_size, 0);
                    try self.linearMany2(e, stream, layer.gate_proj.native.?, s.gate.ptr, layer.up_proj.native.?, s.up.ptr, s.xc.ptr, cfg.block_size);
                    try ops.silu(&self.kernels, stream, s.gate.ptr, s.up.ptr, s.act.ptr, cfg.block_size * cfg.intermediate);
                    try self.linear(e, stream, layer.down_proj.native.?, s.act.ptr, s.y.ptr, cfg.block_size);
                    try ops.conv(&self.kernels, stream, s.y.ptr, s.dyn.ptr, layer.mlp_conv.base, s.yc.ptr, cfg.block_size, 1);
                }
                try ops.norm(&self.kernels, stream, s.resid.ptr, s.yc.ptr, self.loaded.norm, s.x.ptr, cfg.block_size, true, &self.config);
                const x_draft = s.x.ptr + cfg.hidden * 2;
                const ah = self.activeHead(e, use_ascii);
                const map_ptr: u64 = if (self.vocab_map) |m| m.ptr else 0;
                try self.linearMany2(e, stream, ah.w, s.logits.ptr, self.loaded.hidden_proj.native.?, s.hid.ptr, x_draft, cfg.draft_rows);
                try ops.topkMapK(&self.kernels, stream, s.logits.ptr, map_ptr, ah.vocab, s.tval.ptr, s.tid.ptr, cfg.draft_rows, self.top_k);
                try ops.walkBatchK(&self.kernels, stream, s.tval.ptr, s.tid.ptr, s.hid.ptr, self.loaded.pred_cb, self.loaded.succ_cb, s.smeta.ptr, s.seq.ptr, s.probs.ptr, 1, self.top_k, &self.config);
            }

            /// Drains `stream` before freeing a lane's held block graph; keeps it held if completion fails.
            pub fn drainClearGraph(stream: cuda.Stream, lane: anytype) !void {
                if (lane.graph_exec == null) return;
                const d = cuda.keyed_graph.drain(stream);
                if (d.drained) lane.clearGraph();
                if (d.err) |err| return err;
            }

            /// The lane owns an upload before it starts; zero chunks prevent replay until cleanup succeeds.
            pub fn uploadGraph(stream: cuda.Stream, lane: *Lane, graph: cuda.graph.Graph, chunks: u32) !void {
                std.debug.assert(lane.graph_exec == null and chunks != 0);
                lane.graph_chunks = 0;
                lane.graph_exec = try graph.instantiate();
                lane.graph_exec.?.upload(stream) catch |err| {
                    try drainClearGraph(stream, lane);
                    return err;
                };
                lane.graph_chunks = chunks;
            }

            /// Batched multi-lane DFlash2 pass over `lanes_n` (2..8) lanes in one weight sweep.
            fn encodeBlockBatch(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, batch_lanes: []const *Lane, pendings: []const u32, anchors: []const u64, samplings: []const ?mtp.Sampling) !void {
                const b = batch_lanes.len;
                const rows = b * cfg.block_size;
                const s = &self.scratch;
                var ids: [ops.max_batch_rows]u32 = undefined;
                var seq_init: [ops.max_batch_rows]u32 = @splat(0);
                var metas: [ops.max_batch_lanes]ops.DraftMeta = undefined;
                var smetas: [ops.max_batch_lanes]ops.SampleMeta = undefined;
                var k_rings_host: [cfg.layers_n * ops.max_batch_lanes]u64 = undefined;
                var v_rings_host: [cfg.layers_n * ops.max_batch_lanes]u64 = undefined;
                var max_chunks_n: u32 = 1;
                for (batch_lanes, pendings, anchors, samplings, 0..) |lane, pending, anchor, sm, bi| {
                    if (anchor > std.math.maxInt(u32) - cfg.block_size or lane.from > anchor) return error.DraftContextGap;
                    @memset(ids[bi * cfg.block_size ..][0..cfg.block_size], self.config.mask);
                    ids[bi * cfg.block_size] = pending;
                    seq_init[bi * cfg.block_size] = pending;
                    const lo = @max(lane.from, (anchor + 1) -| cfg.window_size);
                    const retained: u32 = @intCast(anchor - lo);
                    const keys: u32 = retained + @as(u32, cfg.block_size);
                    const cc = try ops.chunks(keys);
                    if (cc > max_chunks_n) max_chunks_n = cc;
                    metas[bi] = .{
                        .anchor = @intCast(anchor),
                        .from = @intCast(lane.from),
                        .lo = @intCast(lo),
                        .retained = retained,
                        .keys = keys,
                    };
                    smetas[bi] = self.sampleMetaFor(sm, anchor + 1);
                    for (0..cfg.layers_n) |li| {
                        k_rings_host[li * ops.max_batch_lanes + bi] = lane.k[li].ptr;
                        v_rings_host[li * ops.max_batch_lanes + bi] = lane.v[li].ptr;
                    }
                }
                try s.ids.uploadAsync(0, std.mem.sliceAsBytes(ids[0..rows]), stream.handle);
                try s.seq.uploadAsync(0, std.mem.sliceAsBytes(seq_init[0..rows]), stream.handle);
                try s.meta.uploadAsync(0, std.mem.sliceAsBytes(metas[0..b]), stream.handle);
                try s.smeta.uploadAsync(0, std.mem.sliceAsBytes(smetas[0..b]), stream.handle);
                try s.k_rings.uploadAsync(0, std.mem.sliceAsBytes(&k_rings_host), stream.handle);
                try s.v_rings.uploadAsync(0, std.mem.sliceAsBytes(&v_rings_host), stream.handle);
                var all_ascii = self.ascii_vocab >= 128;
                for (batch_lanes, pendings) |lane, pending| {
                    lane.observeToken(isTokenNonAscii(self.non_ascii_bits, pending));
                    if (lane.hasNonAscii()) all_ascii = false;
                }
                const graph_key: u32 = max_chunks_n | (if (all_ascii) @as(u32, 0x8000_0000) else 0);
                if (!window_graph.enabled()) return self.encodeBlockBatchBody(e, stream, b, max_chunks_n, all_ascii);
                const bg = &self.batch_graphs[b - 1];
                if (bg.exec == null or bg.key != graph_key) {
                    bg.clear();
                    try cuda.graph.beginCapture(stream, .thread_local);
                    self.encodeBlockBatchBody(e, stream, b, max_chunks_n, all_ascii) catch |err| {
                        if (cuda.graph.endCapture(stream)) |g| {
                            var discarded = g;
                            discarded.deinit();
                        } else |_| {}
                        return err;
                    };
                    var graph = try cuda.graph.endCapture(stream);
                    defer graph.deinit();
                    bg.exec = try graph.instantiate();
                    errdefer bg.clear();
                    try bg.exec.?.upload(stream);
                    bg.key = graph_key;
                }
                try bg.exec.?.launchOn(stream);
            }

            fn encodeBlockBatchBody(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, b: usize, max_chunks_n: u32, all_ascii: bool) !void {
                const rows = b * cfg.block_size;
                const drows = b * cfg.draft_rows;
                const s = &self.scratch;
                try ops.embed(&self.kernels, stream, s.ids.ptr, e.table.w.ptr, s.resid.ptr, rows);
                const a: ops.AttendArgs = .{
                    .rows = @intCast(rows),
                    .window = cfg.window_size,
                    .ring = cfg.ring_size,
                    .chunks = max_chunks_n,
                    .scale = 1.0 / @sqrt(128.0),
                    .causal = @intFromBool(self.config.causal),
                };
                for (self.loaded.layers, 0..) |layer, i| {
                    try ops.norm(&self.kernels, stream, s.resid.ptr, s.yc.ptr, layer.in_norm, s.x.ptr, rows, i > 0, &self.config);
                    try self.linear(e, stream, layer.attn_conv.proj.native.?, s.x.ptr, s.dyn.ptr, rows);
                    try ops.conv(&self.kernels, stream, s.x.ptr, s.dyn.ptr, layer.attn_conv.base, s.xc.ptr, rows, 0);
                    try self.linearMany3(e, stream, layer.q_proj.native.?, s.q_raw.ptr, layer.k_proj.native.?, s.k_raw.ptr, layer.v_proj.native.?, s.v_raw.ptr, s.xc.ptr, rows);
                    try ops.blockQkvBatch(&self.kernels, stream, s.q_raw.ptr, s.k_raw.ptr, s.v_raw.ptr, layer.q_norm, layer.k_norm, s.meta.ptr, s.q.ptr, s.kb.ptr, s.vb.ptr, rows, &self.config);
                    const ring_off: u64 = @intCast(i * ops.max_batch_lanes * 8);
                    try ops.attendBatch(&self.kernels, stream, s.q.ptr, s.kb.ptr, s.vb.ptr, s.k_rings.ptr + ring_off, s.v_rings.ptr + ring_off, s.meta.ptr, s.part.ptr, s.attn.ptr, a);
                    try self.linear(e, stream, layer.o_proj.native.?, s.attn.ptr, s.y.ptr, rows);
                    try ops.conv(&self.kernels, stream, s.y.ptr, s.dyn.ptr, layer.attn_conv.base, s.yc.ptr, rows, 1);
                    try ops.norm(&self.kernels, stream, s.resid.ptr, s.yc.ptr, layer.post_norm, s.x.ptr, rows, true, &self.config);
                    try self.linear(e, stream, layer.mlp_conv.proj.native.?, s.x.ptr, s.dyn.ptr, rows);
                    try ops.conv(&self.kernels, stream, s.x.ptr, s.dyn.ptr, layer.mlp_conv.base, s.xc.ptr, rows, 0);
                    try self.linearMany2(e, stream, layer.gate_proj.native.?, s.gate.ptr, layer.up_proj.native.?, s.up.ptr, s.xc.ptr, rows);
                    try ops.silu(&self.kernels, stream, s.gate.ptr, s.up.ptr, s.act.ptr, rows * cfg.intermediate);
                    try self.linear(e, stream, layer.down_proj.native.?, s.act.ptr, s.y.ptr, rows);
                    try ops.conv(&self.kernels, stream, s.y.ptr, s.dyn.ptr, layer.mlp_conv.base, s.yc.ptr, rows, 1);
                }
                try ops.norm(&self.kernels, stream, s.resid.ptr, s.yc.ptr, self.loaded.norm, s.x.ptr, rows, true, &self.config);
                try ops.packDraftX(&self.kernels, stream, s.x.ptr, s.x_draft.ptr, b);
                const ah = self.activeHead(e, all_ascii);
                const map_ptr: u64 = if (self.vocab_map) |m| m.ptr else 0;
                try self.linearMany2(e, stream, ah.w, s.logits.ptr, self.loaded.hidden_proj.native.?, s.hid.ptr, s.x_draft.ptr, drows);
                try ops.topkMapK(&self.kernels, stream, s.logits.ptr, map_ptr, ah.vocab, s.tval.ptr, s.tid.ptr, drows, self.top_k);
                try ops.walkBatchK(&self.kernels, stream, s.tval.ptr, s.tid.ptr, s.hid.ptr, self.loaded.pred_cb, self.loaded.succ_cb, s.smeta.ptr, s.seq.ptr, s.probs.ptr, b, self.top_k, &self.config);
            }

            /// Run the 5-layer block-8 DFlash2 draft pass, target lm_head, and selector walk (graphed per lane).
            fn encodeBlock(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *Lane, pending: u32, anchor: u64, sm: ?mtp.Sampling) !void {
                if (lane.graph_exec != null and lane.graph_chunks == 0) try drainClearGraph(stream, lane);
                if (anchor > std.math.maxInt(u32) - cfg.block_size or lane.from > anchor) return error.DraftContextGap;
                const s = &self.scratch;
                var ids: [cfg.block_size]u32 = @splat(self.config.mask);
                ids[0] = pending;
                const lo = @max(lane.from, (anchor + 1) -| cfg.window_size);
                const retained: u32 = @intCast(anchor - lo);
                const keys: u32 = retained + @as(u32, cfg.block_size);
                const raw_chunks = try ops.chunks(keys);
                // Bucketize chunk_count on sm_70 so DFlash2 doesn't re-instantiate CUDA graphs every 128 tokens!
                const chunk_count: u32 = if (cuda.kernels.built_sm == 70)
                    (if (raw_chunks <= 4) 4 else if (raw_chunks <= 8) 8 else if (raw_chunks <= 17) 17 else raw_chunks)
                else
                    raw_chunks;
                const meta: ops.DraftMeta = .{
                    .anchor = @intCast(anchor),
                    .from = @intCast(lane.from),
                    .lo = @intCast(lo),
                    .retained = retained,
                    .keys = keys,
                };
                const smeta = self.sampleMetaFor(sm, anchor + 1);
                try s.ids.uploadAsync(0, std.mem.sliceAsBytes(&ids), stream.handle);
                try s.seq.uploadAsync(0, std.mem.asBytes(&pending), stream.handle);
                try s.meta.uploadAsync(0, std.mem.asBytes(&meta), stream.handle);
                try s.smeta.uploadAsync(0, std.mem.asBytes(&smeta), stream.handle);
                lane.observeToken(isTokenNonAscii(self.non_ascii_bits, pending));
                const use_ascii = self.ascii_vocab >= 128 and !lane.hasNonAscii();
                const graph_key: u32 = chunk_count | (if (use_ascii) @as(u32, 0x8000_0000) else 0);
                if (!window_graph.enabled()) return self.encodeBlockBody(e, stream, lane, chunk_count, use_ascii);
                if (lane.graph_exec == null or lane.graph_chunks != graph_key) {
                    try drainClearGraph(stream, lane);
                    try cuda.graph.beginCapture(stream, .thread_local);
                    self.encodeBlockBody(e, stream, lane, chunk_count, use_ascii) catch |err| {
                        if (cuda.graph.endCapture(stream)) |g| {
                            var discarded = g;
                            discarded.deinit();
                        } else |_| {}
                        return err;
                    };
                    var graph = try cuda.graph.endCapture(stream);
                    defer graph.deinit();
                    try uploadGraph(stream, lane, graph, graph_key);
                }
                try lane.graph_exec.?.launchOn(stream);
            }

            /// Drains `stream` (or its context) before clearing warm-up graphs and freeing temporary buffers.
            pub fn drainWarmCleanup(stream: cuda.Stream, absorb_graphs: anytype, graphs: anytype, round_graph: anytype, graph_gpa: std.mem.Allocator, seq_gpa: std.mem.Allocator, lane: anytype, draft_buf: anytype, seq: anytype) cuda.keyed_graph.Drain {
                const drained = cuda.keyed_graph.drain(stream);
                if (drained.drained) {
                    absorb_graphs.clear(seq_gpa);
                    graphs.clear(graph_gpa);
                    round_graph.clear();
                    lane.deinit();
                    draft_buf.deinit();
                    seq.deinit(seq_gpa);
                }
                return drained;
            }

            fn clearWarm(self: *Drafter) void {
                const w = &self.warm_state.?;
                self.absorb_graphs.clear(self.gpa);
                w.engine.graphs.clear(w.engine.gpa);
                w.engine.round_graph.clear();
                w.lane.deinit();
                w.draft.deinit();
                w.seq.deinit(self.gpa);
                self.warm_state = null;
            }

            /// Failed completion keeps every temporary resource on the drafter for retry or terminal teardown.
            pub fn drainWarm(self: *Drafter) cuda.keyed_graph.Drain {
                const w = &self.warm_state.?;
                const drained = cuda.keyed_graph.drain(w.stream);
                if (drained.drained) self.clearWarm();
                return drained;
            }

            /// Loader unwind requires completion; an unverified owner survives until process exit.
            pub fn finishWarm(self: *Drafter, result: anyerror!void) !void {
                const drained = self.drainWarm();
                if (!drained.drained) {
                    std.debug.print("DFlash2 warm-up cleanup failed ({s}); loader unwind requires completion\n", .{@errorName(drained.err.?)});
                    const w = &self.warm_state.?;
                    cuda.completion.drain(w.stream.d, w.stream, "DFlash2 warm-up did not drain before loader unwind");
                    self.clearWarm();
                }
                if (drained.err) |err| return err;
                try result;
            }

            /// Load-time warmup and timing of block-8 draft + absorb + verify widths for core/lanes depth pricing.
            pub fn warm(self: *Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream) !void {
                if (self.warm_state != null) return error.DFlash2WarmPending;
                const cap: usize = 256;
                var seq = try e.newSeq(cap);
                var d = mtp.Draft.initVerifyOnly(self.gpa, e.driver, stream, cap, e.heads) catch |err| {
                    seq.deinit(self.gpa);
                    return err;
                };
                const lane = Lane.init(e.driver, e.chunk) catch |err| {
                    d.deinit();
                    seq.deinit(self.gpa);
                    return err;
                };
                self.warm_state = .{ .engine = e, .stream = stream, .seq = seq, .draft = d, .lane = lane };
                return self.finishWarm(self.measureWarm(Tri, tri, e, stream));
            }

            fn measureWarm(self: *Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream) !void {
                const prompt_len: usize = 96;
                const timed = @min(@min(mtp.window(), max_timed_windows), e.chunk);
                const seq = &self.warm_state.?.seq;
                const d = &self.warm_state.?.draft;
                const lane = &self.warm_state.?.lane;
                var prompt_ids: [prompt_len]u32 = undefined;
                for (&prompt_ids, 0..) |*t, i| t.* = @intCast(1000 + (i * 7919) % 200_000);
                var at: usize = 0;
                while (at < prompt_len) {
                    const stop = @min(prompt_len, at + e.chunk);
                    try self.prefillChunk(Tri, tri, e, stream, seq, lane, &prompt_ids, at, stop, .{ .{}, .{} });
                    at = stop;
                }
                try stream.synchronize();

                var chain: mtp.Chain = .{};
                var block_ms: f64 = std.math.inf(f64);
                for (0..4) |run| {
                    const t0 = nowMs(e.io);
                    try self.draft(e, stream, lane, 1000, prompt_len + 1, cfg.draft_rows, null, &chain);
                    const dt = nowMs(e.io) - t0;
                    if (run > 0) block_ms = @min(block_ms, dt);
                }
                var absorb_ms: f64 = std.math.inf(f64);
                for (0..4) |run| {
                    const t0 = nowMs(e.io);
                    try self.absorbRows(e, stream, lane, lane.taps.ptr, prompt_len, 4);
                    try stream.synchronize();
                    const dt = nowMs(e.io) - t0;
                    if (run > 0) absorb_ms = @min(absorb_ms, dt);
                }
                self.step_ms = (block_ms + absorb_ms) / @as(f64, @floatFromInt(cfg.draft_rows));

                var probe_ids: [max_timed_windows]u32 = undefined;
                for (&probe_ids, 0..) |*t, i| t.* = @intCast(2000 + i * 13);
                var sampled: [max_timed_windows]u32 = undefined;
                for (0..timed) |wi| {
                    const w = wi + 1;
                    var best_ms: f64 = std.math.inf(f64);
                    for (0..4) |run| {
                        const t0 = nowMs(e.io);
                        try self.verify(Tri, tri, e, stream, seq, d, lane, probe_ids[0..w]);
                        try self.draws(stream, d, null, &.{}, sampled[0..w]);
                        const dt = nowMs(e.io) - t0;
                        try Drafter.rollback(e, stream, seq, d, 1);
                        if (run > 0) best_ms = @min(best_ms, dt);
                    }
                    self.window_costs[wi] = .{ .width = @intCast(w), .ms = best_ms };
                }
                self.timed_windows = timed;
                const c1 = self.window_costs[0].ms;
                const c2 = if (timed >= 2) self.window_costs[1].ms else c1;
                const c4 = if (timed >= 4) self.window_costs[3].ms else c2;
                const c8 = if (timed >= 8) self.window_costs[7].ms else c4;
                const c16 = if (timed >= 16) self.window_costs[15].ms else c8;
                std.log.info("flashnext CUDA DFlash2: timed block={d:.2}ms absorb4={d:.2}ms (step={d:.3}ms); verify+draw 1={d:.2} 2={d:.2} 4={d:.2} 8={d:.2} 16={d:.2}ms", .{ block_ms, absorb_ms, self.step_ms, c1, c2, c4, c8, c16 });
            }

            /// Rank-0-local TP2 warmup: times DFlash2 block-8 + absorb without syncing Rank 1, populating window_costs for full K=7 drafting.
            pub fn warmTp2Fallback(self: *Drafter, e: *prompt.Engine, stream: cuda.Stream) !void {
                const timed = @min(@min(mtp.window(), max_timed_windows), e.chunk);
                var lane = try Lane.init(e.driver, e.chunk);
                defer lane.deinit();
                try stream.d.check(stream.d.api.cuMemsetD8Async(lane.taps.ptr, 0, 96 * tap_row_bytes, stream.handle), "cuMemsetD8Async");
                try self.absorb(e, stream, &lane, lane.taps.ptr, 0, 96, 96, true);
                try stream.synchronize();

                var chain: mtp.Chain = .{};
                var block_ms: f64 = std.math.inf(f64);
                for (0..4) |run| {
                    const t0 = nowMs(e.io);
                    try self.draft(e, stream, &lane, 1000, 97, cfg.draft_rows, null, &chain);
                    const dt = nowMs(e.io) - t0;
                    if (run > 0) block_ms = @min(block_ms, dt);
                }
                var absorb_ms: f64 = std.math.inf(f64);
                for (0..4) |run| {
                    const t0 = nowMs(e.io);
                    try self.absorbRows(e, stream, &lane, lane.taps.ptr, 96, 4);
                    try stream.synchronize();
                    const dt = nowMs(e.io) - t0;
                    if (run > 0) absorb_ms = @min(absorb_ms, dt);
                }
                self.step_ms = (block_ms + absorb_ms) / @as(f64, @floatFromInt(cfg.draft_rows));
                for (0..timed) |wi| {
                    self.window_costs[wi] = .{ .width = @intCast(wi + 1), .ms = 16.0 + 0.10 * @as(f64, @floatFromInt(wi)) };
                }
                self.timed_windows = timed;
                std.log.info("flashnext CUDA DFlash2 (TP2 local warm): block={d:.2}ms absorb4={d:.2}ms (step={d:.3}ms, timed_windows={d})", .{ block_ms, absorb_ms, self.step_ms, timed });
            }

            fn logitProb(p: f64) f64 {
                const c = std.math.clamp(p, 0.01, 0.99);
                return @log(c / (1.0 - c));
            }

            fn fillChain(self: *const Drafter, seq: []const u32, probs: []const f32, depth: usize, sampled: bool, out: *mtp.Chain) void {
                out.n = 0;
                const c_thresh = if (sampled) self.conf_sampled else self.confidence;
                var stop: mtp.Stop = .{ .c = c_thresh };
                for (0..depth) |j| {
                    const tok = seq[1 + j];
                    if (tok >= cfg.vocab) break;
                    const p_live: f64 = if (probs[j] > 0.0 and probs[j] <= 1.0) @floatCast(probs[j]) else draft_prior[j];
                    // Log-odds blend matching ninfer-volta Tier S (0.35 prior + 0.65 live confidence)
                    const p: f64 = if (self.probs_enabled or c_thresh != 0.0)
                        1.0 / (1.0 + @exp(-(0.35 * logitProb(draft_prior[j]) + 0.65 * logitProb(p_live))))
                    else
                        p_live;
                    if (c_thresh != 0.0) {
                        const st = stop.take(j, p);
                        if (!st.propose) break;
                        out.tokens[out.n] = tok;
                        out.probs[out.n] = p;
                        out.n += 1;
                        if (!st.more) break;
                    } else {
                        out.tokens[out.n] = tok;
                        out.probs[out.n] = p;
                        out.n += 1;
                    }
                }
            }

            /// Draft up to `count` tokens (at most 7) into `out` at `position` with anchor `pending`.
            pub fn draft(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *Lane, pending: u32, position: u64, count: usize, sm: ?mtp.Sampling, out: *mtp.Chain) !void {
                return self.draftWithSampling(e, stream, lane, pending, position, count, sm, out);
            }

            pub fn draftWithSampling(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *Lane, pending: u32, position: u64, count: usize, sm: ?mtp.Sampling, out: *mtp.Chain) !void {
                out.n = 0;
                const depth = @min(count, cfg.draft_rows);
                if (depth == 0 or position == 0) return;
                const anchor = position - 1;
                if (lane.end != anchor) return error.DraftContextGap;
                if (pending >= cfg.vocab) return error.DraftToken;
                const is_sampled = if (sm) |s| s.temperature > 0.0 else false;
                if (self.ngram_len >= 3) lane.syncHistoryPos(anchor);
                if (self.ngram_len >= 3 and !is_sampled) {
                    var ng_toks: [cfg.draft_rows]u32 = undefined;
                    const min_ng: usize = @min(@as(usize, 2), depth);
                    const ng_n = lane.matchNgram(pending, self.ngram_len, depth, &ng_toks);
                    if (ng_n >= min_ng) {
                        for (0..ng_n) |j| {
                            out.tokens[j] = ng_toks[j];
                            out.probs[j] = draft_prior[j];
                        }
                        out.n = ng_n;
                        lane.observeToken(isTokenNonAscii(self.non_ascii_bits, pending));
                        lane.pushToken(pending);
                        return;
                    }
                }
                try self.encodeBlock(e, stream, lane, pending, anchor, sm);
                try stream.synchronize();
                var seq: [cfg.block_size]u32 = undefined;
                var probs: [cfg.draft_rows]f32 = undefined;
                try self.scratch.seq.download(0, std.mem.sliceAsBytes(&seq));
                try self.scratch.probs.download(0, std.mem.sliceAsBytes(&probs));
                self.fillChain(&seq, &probs, depth, is_sampled, out);
                if (self.ngram_len >= 3) lane.pushToken(pending);
            }

            fn draftOne(self: *const Drafter, owner: anytype, l: anytype, dl: *Lane, pending: u32, r: lanes.backend.DraftRequest) !void {
                if (r.position != l.seq.fed + 1) return error.PositionMismatch;
                const count = @min(@min(r.depth, cfg.draft_rows), @import("cuda_lanes_draft.zig").NS(S).roomAfter(l.seq.cap, l.seq.fed));
                try self.draftWithSampling(owner.engine, owner.stream, dl, pending, r.position, count, r.stream.sampling, &l.chain);
            }

            /// Rows to absorb when `r.rows` is null and `d.open` is false (matches the single-lane guard).
            pub fn closedKeepRows(rows: usize, fed0: u64, dl_end: u64, seq_fed: u64) usize {
                return if (rows > 0 and dl_end < fed0 + rows and seq_fed == fed0 + rows) rows else 0;
            }

            /// Service a batch of lane draft requests: rollback kept prefix, absorb kept taps, and run block-8 draft (batched when >= 2 lanes).
            pub fn draftRequests(self: *Drafter, owner: anytype, requests: []const lanes.backend.DraftRequest) !void {
                if (requests.len == 0) return;
                if (requests.len == 1 or !self.batch_enabled) {
                    for (requests) |r| {
                        if (r.lanes != null) return error.TreesNotBuilt;
                        const l = try owner.lane(r.stream);
                        const d = if (l.draft) |*x| x else return error.NoDraftHead;
                        const dl = if (l.dflash) |*x| x else return error.NoDraftHead;
                        const pending: u32 = if (r.rows) |path| blk: {
                            for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                            if (r.follow.len < path.len) return error.PositionMismatch;
                            try self.keepLaneRanks(@TypeOf(owner.tri()), owner.tri(), owner.ranks, owner.engine, owner.stream, &l.seq, d, &l.dflash, path.len);
                            if (path.len > 1) {
                                for (r.follow[0 .. path.len - 1]) |tok| dl.observeToken(isTokenNonAscii(self.non_ascii_bits, tok));
                                if (self.ngram_len >= 3) {
                                    dl.syncHistoryPos(@intCast(l.seq.fed - (path.len - 1)));
                                    dl.pushTokens(r.follow[0 .. path.len - 1]);
                                }
                            }
                            break :blk r.follow[path.len - 1];
                        } else blk: {
                            if (d.open) {
                                try self.keepLaneRanks(@TypeOf(owner.tri()), owner.tri(), owner.ranks, owner.engine, owner.stream, &l.seq, d, &l.dflash, d.rows);
                            } else if (Drafter.closedKeepRows(d.rows, d.fed0, dl.end, l.seq.fed) > 0) {
                                try self.absorbKept(owner.engine, owner.stream, d, dl, d.rows);
                            }
                            break :blk owner.value(r.first orelse return error.NoFirstToken);
                        };
                        try self.draftOne(owner, l, dl, pending, r);
                    }
                    return;
                }
                var at: usize = 0;
                while (at < requests.len) {
                    const take = @min(ops.max_batch_lanes, requests.len - at);
                    var b_dls: [ops.max_batch_lanes]*Lane = undefined;
                    var b_chains: [ops.max_batch_lanes]*mtp.Chain = undefined;
                    var b_pend: [ops.max_batch_lanes]u32 = undefined;
                    var b_anc: [ops.max_batch_lanes]u64 = undefined;
                    var b_depth: [ops.max_batch_lanes]usize = undefined;
                    var b_sm: [ops.max_batch_lanes]?mtp.Sampling = undefined;
                    var b_n: usize = 0;
                    for (requests[at..][0..take]) |r| {
                        if (r.lanes != null) return error.TreesNotBuilt;
                        const l = try owner.lane(r.stream);
                        const d = if (l.draft) |*x| x else return error.NoDraftHead;
                        const dl = if (l.dflash) |*x| x else return error.NoDraftHead;
                        const pending: u32 = if (r.rows) |path| blk: {
                            for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                            if (r.follow.len < path.len) return error.PositionMismatch;
                            try self.keepLaneRanks(@TypeOf(owner.tri()), owner.tri(), owner.ranks, owner.engine, owner.stream, &l.seq, d, &l.dflash, path.len);
                            if (path.len > 1) {
                                for (r.follow[0 .. path.len - 1]) |tok| dl.observeToken(isTokenNonAscii(self.non_ascii_bits, tok));
                                if (self.ngram_len >= 3) {
                                    dl.syncHistoryPos(@intCast(l.seq.fed - (path.len - 1)));
                                    dl.pushTokens(r.follow[0 .. path.len - 1]);
                                }
                            }
                            break :blk r.follow[path.len - 1];
                        } else blk: {
                            if (d.open) {
                                try self.keepLaneRanks(@TypeOf(owner.tri()), owner.tri(), owner.ranks, owner.engine, owner.stream, &l.seq, d, &l.dflash, d.rows);
                            } else if (Drafter.closedKeepRows(d.rows, d.fed0, dl.end, l.seq.fed) > 0) {
                                try self.absorbKept(owner.engine, owner.stream, d, dl, d.rows);
                            }
                            break :blk owner.value(r.first orelse return error.NoFirstToken);
                        };
                        if (r.position != l.seq.fed + 1) return error.PositionMismatch;
                        const count = @min(@min(r.depth, cfg.draft_rows), @import("cuda_lanes_draft.zig").NS(S).roomAfter(l.seq.cap, l.seq.fed));
                        l.chain.n = 0;
                        if (count == 0 or r.position == 0) continue;
                        const anchor = r.position - 1;
                        if (dl.end != anchor) return error.DraftContextGap;
                        if (pending >= cfg.vocab) return error.DraftToken;
                        const is_sampled = if (r.stream.sampling) |smv| smv.temperature > 0.0 else false;
                        if (self.ngram_len >= 3) dl.syncHistoryPos(anchor);
                        if (self.ngram_len >= 3 and !is_sampled) {
                            var ng_toks: [cfg.draft_rows]u32 = undefined;
                            const min_ng: usize = @min(@as(usize, 2), count);
                            const ng_n = dl.matchNgram(pending, self.ngram_len, count, &ng_toks);
                            if (ng_n >= min_ng) {
                                for (0..ng_n) |j| {
                                    l.chain.tokens[j] = ng_toks[j];
                                    l.chain.probs[j] = draft_prior[j];
                                }
                                l.chain.n = ng_n;
                                dl.observeToken(isTokenNonAscii(self.non_ascii_bits, pending));
                                dl.pushToken(pending);
                                continue;
                            }
                        }
                        b_dls[b_n] = dl;
                        b_chains[b_n] = &l.chain;
                        b_pend[b_n] = pending;
                        b_anc[b_n] = anchor;
                        b_depth[b_n] = count;
                        b_sm[b_n] = r.stream.sampling;
                        b_n += 1;
                    }
                    if (b_n == 1) {
                        try self.draftWithSampling(owner.engine, owner.stream, b_dls[0], b_pend[0], b_anc[0] + 1, b_depth[0], b_sm[0], b_chains[0]);
                    } else if (b_n >= 2) {
                        try self.encodeBlockBatch(owner.engine, owner.stream, b_dls[0..b_n], b_pend[0..b_n], b_anc[0..b_n], b_sm[0..b_n]);
                        try owner.stream.synchronize();
                        var seq_all: [ops.max_batch_rows]u32 = undefined;
                        var probs_all: [ops.max_batch_draft_rows]f32 = undefined;
                        try self.scratch.seq.download(0, std.mem.sliceAsBytes(seq_all[0 .. b_n * cfg.block_size]));
                        try self.scratch.probs.download(0, std.mem.sliceAsBytes(probs_all[0 .. b_n * cfg.draft_rows]));
                        for (0..b_n) |bi| {
                            const is_sampled = if (b_sm[bi]) |smv| smv.temperature > 0.0 else false;
                            self.fillChain(seq_all[bi * cfg.block_size ..][0..cfg.block_size], probs_all[bi * cfg.draft_rows ..][0..cfg.draft_rows], b_depth[bi], is_sampled, b_chains[bi]);
                            if (self.ngram_len >= 3) b_dls[bi].pushToken(b_pend[bi]);
                        }
                    }
                    at += take;
                }
            }
        };

        test {
            _ = cfg;
            _ = weights_mod;
            _ = ops;
            _ = verify_mod;
            _ = @import("cuda_dflash2_test.zig").NS(S);
        }
    };
}
