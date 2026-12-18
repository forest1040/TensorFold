const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Scratch and per-stream KV ring/tap state for Flash Next's external DFlash2 CUDA drafter.
        const std = @import("std");
        const cuda = @import("cuda");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const mtp_bytes = @import("cuda_mtp_bytes.zig").NS(S);
        const draw_batch = @import("cuda_draw_batch.zig").NS(S);
        const cfg = @import("cuda_dflash2_config.zig");
        const weights_mod = @import("cuda_dflash2_weights.zig");

        pub const max_batch_lanes: usize = 8;
        pub const absorb_rows: usize = 256;
        pub const max_chunks: usize = (cfg.window_size + cfg.block_size + 127) / 128; // 17
        pub const tap_row_bytes: usize = cfg.taps_n * cfg.hidden * 2; // 20,480 B
        pub const layer_ring_bytes: usize = cfg.ring_size * cfg.kv_width * 2;

        const scratch_fields = [_][]const u8{
            "ids",  "meta", "smeta", "resid", "x",  "x_draft", "xc",     "dyn", "q_raw", "k_raw", "v_raw", "q",     "kb",      "vb",      "part",
            "attn", "y",    "yc",    "gate",  "up", "act",     "logits", "hid", "tval",  "tid",   "seq",   "probs", "k_rings", "v_rings", "fcx",
            "hctx", "ck",   "cv",
        };

        pub fn scratchSizes() [scratch_fields.len]usize {
            const n = cfg.block_size * max_batch_lanes;
            const d = cfg.draft_rows * max_batch_lanes;
            const a = absorb_rows;
            const bf = 2;
            return .{
                n * 4,
                max_batch_lanes * 32,
                max_batch_lanes * 32,
                n * cfg.hidden * 4,
                n * cfg.hidden * bf,
                d * cfg.hidden * bf,
                n * cfg.hidden * bf,
                n * cfg.dyn_width * bf,
                n * cfg.query_width * bf,
                n * cfg.kv_width * bf,
                n * cfg.kv_width * bf,
                n * cfg.query_width * bf,
                n * cfg.kv_width * bf,
                n * cfg.kv_width * bf,
                n * cfg.q_heads * max_chunks * 132 * 4,
                n * cfg.query_width * bf,
                n * cfg.hidden * bf,
                n * cfg.hidden * bf,
                n * cfg.intermediate * bf,
                n * cfg.intermediate * bf,
                n * cfg.intermediate * bf,
                d * cfg.vocab * bf,
                d * cfg.rank * bf,
                d * 24 * 4,
                d * 24 * 4,
                n * 4,
                d * 4,
                cfg.layers_n * max_batch_lanes * 8,
                cfg.layers_n * max_batch_lanes * 8,
                a * cfg.hidden * bf,
                a * cfg.hidden * bf,
                a * cfg.kv_width * bf,
                a * cfg.kv_width * bf,
            };
        }

        pub fn scratchBytes() u64 {
            var total: u64 = 0;
            for (scratchSizes()) |size| total += size;
            return total;
        }

        /// Worst-case qmmf slice-reduction scratch on non-cluster SMs (sm_80/86/89: fc at rows < fused_rows, sk = 8).
        pub fn qmmPartBytes() usize {
            return 8 * (absorb_rows - 1) * cfg.hidden * 4;
        }

        /// Fixed device bytes of the drafter weights + scratch + non-cluster qmmf reduction + verify reduction helpers.
        pub fn fixedBytes() u64 {
            return weights_mod.Weights.deviceBytes() + scratchBytes() + qmmPartBytes() + mtp_bytes.split_bytes + draw_batch.bytes;
        }

        /// Per-stream DFlash2 sliding-window KV ring bytes across all 5 layers (K + V).
        pub fn ringBytes() usize {
            return cfg.layers_n * 2 * layer_ring_bytes;
        }

        /// Tap staging rows per stream: covers prompt chunks, block-8 draft, and full verify/copy windows.
        pub fn tapRows(chunk: usize) usize {
            return @max(chunk, @max(mtp.bufferRows(), cfg.block_size));
        }

        /// Per-stream DFlash2 KV ring + tap capture buffer bytes (constant in context length).
        pub fn laneBytes(chunk: usize) usize {
            return ringBytes() + tapRows(chunk) * tap_row_bytes;
        }

        pub const Scratch = struct {
            ids: cuda.DeviceBuffer,
            meta: cuda.DeviceBuffer,
            smeta: cuda.DeviceBuffer,
            resid: cuda.DeviceBuffer,
            x: cuda.DeviceBuffer,
            x_draft: cuda.DeviceBuffer,
            xc: cuda.DeviceBuffer,
            dyn: cuda.DeviceBuffer,
            q_raw: cuda.DeviceBuffer,
            k_raw: cuda.DeviceBuffer,
            v_raw: cuda.DeviceBuffer,
            q: cuda.DeviceBuffer,
            kb: cuda.DeviceBuffer,
            vb: cuda.DeviceBuffer,
            part: cuda.DeviceBuffer,
            attn: cuda.DeviceBuffer,
            y: cuda.DeviceBuffer,
            yc: cuda.DeviceBuffer,
            gate: cuda.DeviceBuffer,
            up: cuda.DeviceBuffer,
            act: cuda.DeviceBuffer,
            logits: cuda.DeviceBuffer,
            hid: cuda.DeviceBuffer,
            tval: cuda.DeviceBuffer,
            tid: cuda.DeviceBuffer,
            seq: cuda.DeviceBuffer,
            probs: cuda.DeviceBuffer,
            k_rings: cuda.DeviceBuffer,
            v_rings: cuda.DeviceBuffer,
            fcx: cuda.DeviceBuffer,
            hctx: cuda.DeviceBuffer,
            ck: cuda.DeviceBuffer,
            cv: cuda.DeviceBuffer,
            qmm_part: cuda.DeviceBuffer,

            pub fn init(d: *const cuda.Driver, need_qmm_part: bool) !Scratch {
                @setEvalBranchQuota(10_000);
                var s: Scratch = undefined;
                var made: usize = 0;
                errdefer inline for (scratch_fields, 0..) |name, i| if (i < made) @field(s, name).free();
                inline for (scratch_fields, scratchSizes()) |name, size| {
                    @field(s, name) = try cuda.DeviceBuffer.alloc(d, size);
                    made += 1;
                }
                s.qmm_part = if (need_qmm_part) try cuda.DeviceBuffer.alloc(d, qmmPartBytes()) else .{ .d = d, .ptr = 0, .len = 0, .borrowed = true };
                return s;
            }

            pub fn deinit(s: *Scratch) void {
                s.qmm_part.free();
                inline for (scratch_fields) |name| @field(s, name).free();
                s.* = undefined;
            }
        };

        /// Per-stream DFlash2 sliding-window KV ring + tap staging buffer + cached block-8 CUDA graph.
        pub const Lane = struct {
            pub const hist_cap: usize = 2048;

            k: [cfg.layers_n]cuda.DeviceBuffer,
            v: [cfg.layers_n]cuda.DeviceBuffer,
            taps: cuda.DeviceBuffer,
            taps_cap: usize,
            from: u64 = 0,
            end: u64 = 0,
            graph_exec: ?cuda.graph.Exec = null,
            graph_chunks: u32 = 0,
            recent_non_ascii: u64 = 0,
            /// Host ring buffer of committed tokens for zero-cost N-gram copy drafting (TF_FLASHNEXT_DFLASH2_NGRAM).
            hist: [hist_cap]u32 = @splat(0),
            hist_count: usize = 0,
            hist_pos: u64 = 0,

            pub fn observeToken(l: *Lane, non_ascii: bool) void {
                l.recent_non_ascii = (l.recent_non_ascii << 1) | @as(u64, @intFromBool(non_ascii));
            }

            pub fn hasNonAscii(l: *const Lane) bool {
                return l.recent_non_ascii != 0;
            }

            /// Self-heal N-gram history across plain 1-token rounds, keep/rewind, or prefix-cache jumps.
            pub fn syncHistoryPos(l: *Lane, expected_pos: u64) void {
                if (l.hist_pos != expected_pos) {
                    l.hist_count = 0;
                    l.hist_pos = expected_pos;
                }
            }

            pub fn pushToken(l: *Lane, tok: u32) void {
                l.hist[l.hist_count & (hist_cap - 1)] = tok;
                l.hist_count += 1;
                l.hist_pos += 1;
            }

            pub fn pushTokens(l: *Lane, toks: []const u32) void {
                for (toks) |tok| l.pushToken(tok);
            }

            /// Zero-cost suffix N-gram lookup: matches `[hist_tail(n-1), pending]` against earlier positions in `hist`
            /// (most recent match with usable continuation wins; skips 1-token tail matches when `max_out >= 2`)
            /// and copies up to `max_out` continuation tokens into `out`.
            pub fn matchNgram(l: *const Lane, pending: u32, n: usize, max_out: usize, out: []u32) usize {
                const limit = @min(max_out, out.len);
                if (n < 3 or limit == 0 or l.hist_count < n) return 0;
                const live = @min(l.hist_count, hist_cap);
                if (live <= n) return 0;
                const base = l.hist_count - live;
                const prefix_n = n - 1;
                const min_avail: usize = @min(@as(usize, 2), limit);
                // Search backwards from newest valid start so the most recent matching context wins.
                // Start `s` must satisfy s + n < l.hist_count (at least 1 continuation token after the matched n-gram).
                var s: usize = l.hist_count - n - 1;
                while (true) {
                    if (l.hist[(s + prefix_n) & (hist_cap - 1)] == pending) {
                        var ok = true;
                        for (0..prefix_n) |j| {
                            const h_idx = (l.hist_count - prefix_n + j) & (hist_cap - 1);
                            if (l.hist[(s + j) & (hist_cap - 1)] != l.hist[h_idx]) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            const avail = l.hist_count - (s + n);
                            if (avail >= min_avail) {
                                const take = @min(limit, avail);
                                for (0..take) |k| {
                                    out[k] = l.hist[(s + n + k) & (hist_cap - 1)];
                                }
                                return take;
                            }
                        }
                    }
                    if (s == base) break;
                    s -= 1;
                }
                return 0;
            }

            pub fn init(d: *const cuda.Driver, chunk: usize) !Lane {
                var l: Lane = undefined;
                l.from = 0;
                l.end = 0;
                l.graph_exec = null;
                l.graph_chunks = 0;
                l.recent_non_ascii = 0;
                l.hist = @splat(0);
                l.hist_count = 0;
                l.hist_pos = 0;
                l.taps_cap = tapRows(chunk);
                var made: usize = 0;
                errdefer for (0..made) |i| {
                    l.k[i].free();
                    l.v[i].free();
                };
                for (0..cfg.layers_n) |i| {
                    l.k[i] = try cuda.DeviceBuffer.alloc(d, layer_ring_bytes);
                    errdefer l.k[i].free();
                    l.v[i] = try cuda.DeviceBuffer.alloc(d, layer_ring_bytes);
                    errdefer l.v[i].free();
                    made += 1;
                }
                l.taps = try cuda.DeviceBuffer.alloc(d, l.taps_cap * tap_row_bytes);
                return l;
            }

            pub fn clearGraph(l: *Lane) void {
                if (l.graph_exec) |*g| g.deinit();
                l.graph_exec = null;
                l.graph_chunks = 0;
            }

            pub fn deinit(l: *Lane) void {
                l.clearGraph();
                l.taps.free();
                for (0..cfg.layers_n) |i| {
                    l.k[i].free();
                    l.v[i].free();
                }
                l.* = undefined;
            }

            pub fn resetAt(l: *Lane, pos: u64) void {
                l.from = pos;
                l.end = pos;
                l.recent_non_ascii = 0;
                l.hist_count = 0;
                l.hist_pos = pos;
            }

            /// Copy all 5 DFlash2 K/V rings into `dst` (ringBytes()) on `stream`.
            pub fn saveRings(l: *const Lane, stream: cuda.Stream, dst: u64) !void {
                var off: u64 = 0;
                for (0..cfg.layers_n) |i| {
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst + off, l.k[i].ptr, layer_ring_bytes, stream.handle), "cuMemcpyDtoDAsync");
                    off += layer_ring_bytes;
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst + off, l.v[i].ptr, layer_ring_bytes, stream.handle), "cuMemcpyDtoDAsync");
                    off += layer_ring_bytes;
                }
            }

            /// Restore all 5 DFlash2 K/V rings from `src` (ringBytes()) and set `[from, end)`.
            pub fn restoreRings(l: *Lane, stream: cuda.Stream, src: u64, from: u64, end: u64) !void {
                var off: u64 = 0;
                for (0..cfg.layers_n) |i| {
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(l.k[i].ptr, src + off, layer_ring_bytes, stream.handle), "cuMemcpyDtoDAsync");
                    off += layer_ring_bytes;
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(l.v[i].ptr, src + off, layer_ring_bytes, stream.handle), "cuMemcpyDtoDAsync");
                    off += layer_ring_bytes;
                }
                l.from = from;
                l.end = end;
                l.recent_non_ascii = 0;
                l.hist_count = 0;
                l.hist_pos = end;
            }
        };
    };
}
