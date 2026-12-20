//! Geometry-aware launches reuse Flash Next's maintained QSA kernels, without changing their arithmetic or images.
const std = @import("std");
const cfg = @import("config.zig");
const wo = @import("core").weight_only;
const kv_asym = @import("core").sioq_kv_asym;
pub const Geometry = struct {
    heads: usize,
    kv: usize,
    index_heads: usize,
    index_dim: usize,
    rotary: usize,
    ratio: usize,
    top: usize,
    pub fn of(c: *const cfg.Config, p: *cfg.Problem) !Geometry {
        if (c.head_dim != 256) return p.reject("head_dim");
        if (c.heads / c.kv_heads > 16) return p.reject("num_key_value_heads");
        if (c.index_dim != 128) return p.reject("indexer_head_dim");
        if (c.index_heads > 8) return p.reject("indexer_n_heads");
        if (c.index_ratio > 1024) return p.reject("indexer_compress_ratio");
        const out: Geometry = .{ .heads = c.heads, .kv = c.kv_heads, .index_heads = c.index_heads, .index_dim = c.index_dim, .rotary = c.rotary, .ratio = c.index_ratio, .top = c.index_budget / c.index_ratio };
        try out.validate();
        return out;
    }
    pub fn validate(g: Geometry) !void {
        if (g.heads == 0 or g.kv == 0 or g.heads % g.kv != 0 or g.heads / g.kv > 16 or g.index_heads == 0 or g.index_heads > 8 or g.index_dim != 128 or g.rotary > 128 or g.rotary % 2 != 0 or g.ratio == 0 or g.ratio > 1024 or g.top == 0) return error.Qwen4AttentionShape;
        if (g.heads > std.math.maxInt(c_int) / 512 or g.kv > std.math.maxInt(c_int) / 256) return error.Qwen4AttentionShape;
        _ = try std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio);
    }
    pub fn projectionWidth(g: Geometry) usize {
        return 2 * (g.heads + g.kv) * 256 + (g.index_heads + 1) * g.index_dim;
    }
    fn inputWidth(g: Geometry, cache_only: bool) usize {
        return if (cache_only) g.projectionWidth() - 512 * g.heads else g.projectionWidth();
    }
    pub fn ids(g: Geometry) !usize {
        return std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio);
    }
};
pub const Call = struct {
    rows: usize,
    start: usize,
    capacity: usize,
    eps: f32,
    gate: bool = true,
    cache_only: bool = false,
    phase_scratch: bool = false,
    retain_scratch: bool = false,
};
const shared: u32 = (16 + 32) * (256 + 8) * 2 + 16 * (32 + 8) * 2;
pub const default_chunk_size: usize = 512;
pub const min_split_chunk_size: usize = 64;
pub const max_qsa_splits: usize = 16;

var cached_qsa_splits: std.atomic.Value(u32) = std.atomic.Value(u32).init(std.math.maxInt(u32));

/// Parses `TF_QWEN4_QSA_SPLITS` (or `QWEN4_QSA_SPLITS`): target sequence splits for low-M decode
/// (`rows <= 16`) to saturate GB10 SMs (0/1/unset -> legacy 512-token chunks; clamped to 0..16).
pub fn parseQsaSplits(raw: ?[]const u8) usize {
    const text = raw orelse return 0;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return 0;
    const v = std.fmt.parseInt(usize, trimmed, 10) catch return 0;
    if (v <= 1) return 0;
    return @min(v, max_qsa_splits);
}

pub fn qsaSplitsEnv() usize {
    const cur = cached_qsa_splits.load(.acquire);
    if (cur != std.math.maxInt(u32)) return cur;
    const raw: ?[]const u8 = if (std.c.getenv("TF_QWEN4_QSA_SPLITS")) |s|
        std.mem.span(s)
    else if (std.c.getenv("QWEN4_QSA_SPLITS")) |s|
        std.mem.span(s)
    else
        null;
    const parsed = parseQsaSplits(raw);
    cached_qsa_splits.store(@intCast(parsed), .release);
    return parsed;
}

pub const Sizes = struct { bytes: [23]usize, score_stride: usize, chunks: usize, chunk_size: usize = default_chunk_size, sparse: bool };
fn mul(values: []const usize) !usize {
    var n: usize = 1;
    for (values) |v| n = try std.math.mul(usize, n, v);
    return n;
}
pub fn sizes(g: Geometry, p: Call) !Sizes {
    return sized(g, p, true, qsaSplitsEnv(), kv_asym.envEnabled());
}
pub fn sizesFor(g: Geometry, p: Call, use_asym: bool) !Sizes {
    return sized(g, p, true, qsaSplitsEnv(), use_asym);
}
pub fn sizesWithSplits(g: Geometry, p: Call, qsa_splits: usize) !Sizes {
    return sized(g, p, true, @min(qsa_splits, max_qsa_splits), kv_asym.envEnabled());
}
/// Metal retains its existing capacity-sized buffers and unconditional selection dispatch.
pub fn capacitySizes(g: Geometry, p: Call) !Sizes {
    return sized(g, p, false, 0, false);
}
fn chooseChunkSize(span: usize, rows: usize, live_context: bool, qsa_splits: usize) usize {
    if (!live_context or qsa_splits <= 1 or rows > 16 or span < min_split_chunk_size) return default_chunk_size;
    // Mirror brane-cuda step_batch.cu: full splits for M <= 8, capped at 4 for 9..16.
    const want_splits: usize = if (rows <= 8) qsa_splits else @min(qsa_splits, 4);
    const raw_ch = (span + want_splits - 1) / want_splits;
    // FlashNext attn_chunks iterates TK=32 tiles per chunk; round up to a 32-token multiple in [64, 512].
    const aligned = ((raw_ch + 31) / 32) * 32;
    return @min(default_chunk_size, @max(min_split_chunk_size, aligned));
}
fn sized(g: Geometry, p: Call, live_context: bool, qsa_splits: usize, use_asym: bool) !Sizes {
    try g.validate();
    if (p.rows == 0 or p.rows > 8192 or p.capacity == 0 or p.start > p.capacity or p.rows > p.capacity - p.start or p.capacity > std.math.maxInt(c_int) or !std.math.isFinite(p.eps) or p.eps <= 0) return error.Qwen4AttentionShape;
    const live = if (live_context) p.start + p.rows else p.capacity;
    const stride = @max(@as(usize, 1), live / g.ratio);
    if (try mul(&.{ p.rows, g.projectionWidth() }) > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    if (try mul(&.{ p.rows, g.heads, 256 }) > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    const limit = try std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio - 1);
    const sparse = !live_context or live > limit;
    const span = @min(live, limit);
    const chunk_size = chooseChunkSize(span, p.rows, live_context, qsa_splits);
    const chunks = (try std.math.add(usize, span, chunk_size - 1)) / chunk_size;
    const idw = try g.ids();
    if (idw > std.math.maxInt(c_int) or g.projectionWidth() > std.math.maxInt(c_int) or g.top > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    const query = try mul(&.{ p.rows, g.heads, 256, 2 });
    const key = if (use_asym) try kv_asym.keyBufferBytes(p.capacity, g.kv, 256) else try mul(&.{ p.capacity, g.kv, 256, 2 });
    const value = if (use_asym) try kv_asym.valueBufferBytes(p.capacity, g.kv, 256) else key;
    const part = try mul(&.{ p.rows, g.heads, chunks, 4 });
    return .{ .score_stride = stride, .chunks = chunks, .chunk_size = chunk_size, .sparse = sparse, .bytes = .{
        try mul(&.{ p.rows, g.inputWidth(p.cache_only), 2 }), 4,                                    1024,                          1024,                                                 g.index_dim * 4,                           g.index_dim * 4,                                                          @max(@as(usize, 4), g.rotary * 2),
        query,                                                key,                                  value,                         try mul(&.{ p.rows, g.index_heads, g.index_dim, 2 }), try mul(&.{ p.capacity, g.index_dim, 2 }), @max(@as(usize, 2), try mul(&.{ p.capacity / g.ratio, g.index_dim, 2 })), if (sparse) try mul(&.{ p.rows, stride, 4 }) else 4,
        if (sparse) try mul(&.{ p.rows, idw, 4 }) else 4,     if (sparse) p.rows * 4 else 4,        if (sparse) p.rows * 4 else 4, try std.math.mul(usize, part, 256),                   part,                                      part,                                                                     query,
        query,                                                try mul(&.{ p.rows, g.heads, 8, 4 }),
    } };
}
pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: *const cuda.DeviceBuffer, offset: usize = 0, len: usize };
        pub const names = [_][:0]const u8{ "fn_attn_prep", "fn_qsa_pool", "fn_qsa_scores", "fn_qsa_select", "fn_attn_chunks_one", "fn_attn_merge", "fn_attn_gate" };
        attention: cuda.Module,
        batch: cuda.Module,
        asym_module: ?cuda.Module = null,
        asym_prep: ?cuda.Function = null,
        asym_chunks: ?cuda.Function = null,
        f: [names.len]cuda.Function = undefined,
        pub fn load(d: *const cuda.Driver, attention: []const u8, batch: []const u8) !Self {
            var a = try cuda.Module.load(d, attention);
            errdefer a.unload();
            var b = try cuda.Module.load(d, batch);
            errdefer b.unload();
            var out: Self = .{ .attention = a, .batch = b };
            errdefer if (out.asym_module) |*m| m.unload();
            const threads = [_]usize{ 256, 128, 256, 1024, 128, 256, 256 };
            for (names, threads, 0..) |name, n, i| {
                out.f[i] = try (if (i == 3) b else a).function(name);
                if (try out.f[i].attribute(.max_threads_per_block) < n) return error.Qwen4AttentionThreads;
            }
            try out.f[4].allowDynamicShared(shared);
            if (comptime @hasDecl(cuda, "kernels")) {
                if (kv_asym.envEnabled()) {
                    if (!cuda.kernels.available or cuda.kernels.sioq_kv_asym.len == 0) return error.BuiltWithoutKernels;
                    var am = try cuda.Module.load(d, cuda.kernels.sioq_kv_asym);
                    errdefer am.unload();
                    const ap = try am.function("tf_sioq_qwen4_attn_prep_asym");
                    const ac = try am.function("tf_sioq_qwen4_attn_chunks_asym");
                    if (try ap.attribute(.max_threads_per_block) < 256 or try ac.attribute(.max_threads_per_block) < 256) return error.Qwen4AttentionThreads;
                    out.asym_module = am;
                    out.asym_prep = ap;
                    out.asym_chunks = ac;
                }
            }
            return out;
        }
        pub fn close(k: *Self, s: cuda.Stream) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            try s.synchronize();
            if (k.asym_module) |*m| m.unload();
            k.batch.unload();
            k.attention.unload();
            k.* = undefined;
        }
        fn go(k: *const Self, s: cuda.Stream, index: usize, grid: [3]usize, threads: u32, args: *cuda.Args) !void {
            try cuda.launch.launch(k.f[index], .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = if (index == 4) shared else 0 }, s, args);
        }
        fn goRaw(f: cuda.Function, s: cuda.Stream, grid: [3]usize, threads: u32, args: *cuda.Args) !void {
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = 0 }, s, args);
        }
        fn ints(a: *cuda.Args, values: []const usize) void {
            for (values) |v| a.add(@as(c_int, @intCast(v)));
        }
        fn ptrs(a: *cuda.Args, pointers: []const u64) void {
            for (pointers) |v| a.add(v);
        }
        pub fn encode(k: *const Self, s: cuda.Stream, g: Geometry, p: Call, views: [23]View) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            const use_asym = k.asym_prep != null and k.asym_chunks != null;
            const z = try sized(g, p, true, qsaSplitsEnv(), use_asym);
            const scratch = @import("cuda_scratch.zig");
            const planned = try scratch.layout(z, p);
            var pointers: [23]u64 = undefined;
            var ranges: [23]wo.Range = undefined;
            for (views, z.bytes, 0..) |v, need, i| {
                if (p.phase_scratch and !scratch.active(i, z, p)) {
                    pointers[i] = 0;
                    ranges[i] = .{ .address = 0, .len = 0 };
                    continue;
                }
                if (v.buffer.d != s.d) return error.Qwen4AttentionContext;
                if (v.offset > v.buffer.len or v.len > v.buffer.len - v.offset or v.len < need) return error.Qwen4AttentionBuffer;
                const ptr = try std.math.add(usize, @intCast(v.buffer.ptr), v.offset);
                const align_to: usize = if (i >= 7 and i <= 12) 16 else if (i == 17) 8 else if (i == 0 or i == 20 or i == 21) 2 else 4;
                if (ptr == 0 or ptr % align_to != 0) return error.Qwen4AttentionAlignment;
                _ = try std.math.add(usize, ptr, v.len);
                ranges[i] = .{ .address = ptr, .len = v.len };
                pointers[i] = ptr;
            }
            for (7..23) |i| for (0..i) |j| {
                if (p.phase_scratch) {
                    if (!scratch.active(i, z, p) or !scratch.active(j, z, p)) continue;
                    if (scratch.slot(i)) |a_slot| if (scratch.slot(j)) |b_slot| {
                        if (!planned.requests[a_slot].intersects(planned.requests[b_slot])) continue;
                    };
                }
                const x = ranges[i];
                const y = ranges[j];
                if (if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len) return error.Qwen4AttentionAlias;
            };
            var a: cuda.Args = .{};
            ptrs(&a, &.{ pointers[0], pointers[1], pointers[2], pointers[3], pointers[4], pointers[6], pointers[7], pointers[8], pointers[9], pointers[10], pointers[11] });
            a.add(p.eps);
            // With zero query heads, fn_attn_prep reads [K, V, index] and writes the same cache rows.
            const heads = if (p.cache_only) 0 else g.heads;
            ints(&a, &.{ g.inputWidth(p.cache_only), heads, g.kv, g.index_heads, g.index_dim, g.rotary / 2 });
            if (use_asym) {
                ints(&a, &.{p.rows});
                try goRaw(k.asym_prep.?, s, .{ p.rows, heads + g.kv + g.index_heads + 1, 1 }, 256, &a);
            } else {
                try k.go(s, 0, .{ p.rows, heads + g.kv + g.index_heads + 1, 1 }, 256, &a);
            }
            a = .{};
            ptrs(&a, &.{ pointers[11], pointers[12], pointers[1], pointers[5], pointers[6] });
            a.add(p.eps);
            ints(&a, &.{ p.rows, g.index_dim, g.rotary / 2, g.ratio });
            try k.go(s, 1, .{ p.rows / g.ratio + 2, 1, 1 }, 128, &a);
            if (p.cache_only) return;
            if (z.sparse) {
                a = .{};
                ptrs(&a, &.{ pointers[10], pointers[12], pointers[1], pointers[13] });
                ints(&a, &.{ z.score_stride, g.index_heads, g.ratio, g.top });
                try k.go(s, 2, .{ p.rows, (z.score_stride + 63) / 64, 1 }, 256, &a);
                a = .{};
                ptrs(&a, &.{ pointers[13], pointers[1], pointers[14], pointers[15], pointers[16] });
                ints(&a, &.{ z.score_stride, try g.ids(), g.top, g.ratio });
                try k.go(s, 3, .{ p.rows, 1, 1 }, 1024, &a);
            }
            a = .{};
            ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], pointers[1], pointers[17], pointers[18], pointers[19], pointers[14], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, g.heads / g.kv, z.chunk_size, z.chunks });
            const zb = kv_asym.calibrateZen(0.0625, 0.0);
            a.add(@as(f32, if (use_asym) zb.alpha else 0.0625));
            ints(&a, &.{ try g.ids(), @intFromBool(z.sparse) });
            if (use_asym) {
                ints(&a, &.{p.rows});
                a.add(zb.beta);
                try goRaw(k.asym_chunks.?, s, .{ p.rows, g.kv, z.chunks }, 256, &a);
            } else {
                try k.go(s, 4, .{ p.rows, g.kv, z.chunks }, 128, &a);
            }
            a = .{};
            ptrs(&a, &.{ pointers[17], pointers[18], pointers[19], pointers[1], pointers[20], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, g.heads / g.kv, z.chunk_size, z.chunks, @intFromBool(z.sparse) });
            try k.go(s, 5, .{ p.rows, g.heads, 1 }, 256, &a);
            if (!p.gate) return;
            a = .{};
            ptrs(&a, &.{ pointers[20], pointers[0], pointers[21], pointers[22] });
            ints(&a, &.{ g.projectionWidth(), g.heads });
            try k.go(s, 6, .{ p.rows, (g.heads * 256 + 255) / 256, 1 }, 256, &a);
        }
    };
}

pub fn traceIndexed(g: anytype, layer: usize, geometry: Geometry, p: Call, z: Sizes, base_pos: usize, rows: usize, out_width: usize, views: anytype) !void {
    try g.note(layer, "self_attn", "rotary_frequencies", views[6], 1, @max(@as(usize, 1), g.c.rotary / 2), .f32, 0);
    try g.note(layer, "self_attn", "position_base", views[1], 1, 1, .i32, 0);
    try g.note(layer, "self_attn", "query", views[7], rows, g.c.heads * 256, .bf16, 0);
    var key = views[8];
    key.offset += base_pos * g.c.kv_heads * 256 * 2;
    try g.note(layer, "self_attn", "key", key, rows, g.c.kv_heads * 256, .bf16, 0);
    var value = views[9];
    value.offset += base_pos * g.c.kv_heads * 256 * 2;
    try g.note(layer, "self_attn", "value", value, rows, g.c.kv_heads * 256, .bf16, 0);
    try g.note(layer, "self_attn", "index_query", views[10], rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
    const plan = try @import("attention_plan.zig").Plan.init(geometry, p);
    for (0..plan.pool_count) |i| {
        var pooled = views[12];
        pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
        try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
    }
    for (0..rows) |r| if (plan.needs_scores and plan.sparse[r] != 0) {
        var scores = views[13];
        scores.offset += r * z.score_stride * 4;
        try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
    };
    try g.note(layer, "self_attn", "parts_output", views[17], rows, g.c.heads * z.chunks * 256, .f32, 0);
    try g.note(layer, "self_attn", "parts_max", views[18], rows, g.c.heads * z.chunks, .f32, 0);
    try g.note(layer, "self_attn", "parts_denominator", views[19], rows, g.c.heads * z.chunks, .f32, 0);
    try g.note(layer, "self_attn", "attention", views[20], rows, out_width, .bf16, 0);
}

test "Qwen4 CUDA QSA_SPLITS=8: low-M decode saturates GB10 SMs while default and prefill preserve 512-token chunks" {
    const t = std.testing;
    const g: Geometry = .{ .heads = 16, .kv = 2, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 16, .top = 128 };
    // Default (splits=0/1): legacy 512-token chunks unchanged
    const base = try sizesWithSplits(g, .{ .rows = 1, .start = 2047, .capacity = 4096, .eps = 1e-6 }, 0);
    try t.expectEqual(@as(usize, 512), base.chunk_size);
    try t.expectEqual(@as(usize, 4), base.chunks);

    // QSA_SPLITS=8 at decode M=1, live=2048: 256-token chunks -> 8 splits (16 CTAs vs 8)
    const s8_2k = try sizesWithSplits(g, .{ .rows = 1, .start = 2047, .capacity = 4096, .eps = 1e-6 }, 8);
    try t.expectEqual(@as(usize, 256), s8_2k.chunk_size);
    try t.expectEqual(@as(usize, 8), s8_2k.chunks);

    // QSA_SPLITS=8 at decode M=1, live=512: 64-token chunks -> 8 splits (16 CTAs vs 2)
    const s8_512 = try sizesWithSplits(g, .{ .rows = 1, .start = 511, .capacity = 4096, .eps = 1e-6 }, 8);
    try t.expectEqual(@as(usize, 64), s8_512.chunk_size);
    try t.expectEqual(@as(usize, 8), s8_512.chunks);

    // M=12 (9..16): capped at 4 splits; live=1024 -> 256-token chunks -> 4 splits
    const s8_m12 = try sizesWithSplits(g, .{ .rows = 12, .start = 1012, .capacity = 4096, .eps = 1e-6 }, 8);
    try t.expectEqual(@as(usize, 256), s8_m12.chunk_size);
    try t.expectEqual(@as(usize, 4), s8_m12.chunks);

    // Prefill M=32 (>16): stays on 512-token chunks
    const s8_m32 = try sizesWithSplits(g, .{ .rows = 32, .start = 2016, .capacity = 4096, .eps = 1e-6 }, 8);
    try t.expectEqual(@as(usize, 512), s8_m32.chunk_size);
    try t.expectEqual(@as(usize, 4), s8_m32.chunks);

    // Env parser validation
    try t.expectEqual(@as(usize, 0), parseQsaSplits(null));
    try t.expectEqual(@as(usize, 0), parseQsaSplits("1"));
    try t.expectEqual(@as(usize, 8), parseQsaSplits("8"));
    try t.expectEqual(@as(usize, 16), parseQsaSplits("32"));
    try t.expectEqual(@as(usize, 0), parseQsaSplits("invalid"));
}

test "Qwen4 CUDA sizesFor: TF_SIOQ_KV_ASYM K/V buffer bytes match state_layout exactly" {
    const t = std.testing;
    const g: Geometry = .{ .heads = 16, .kv = 2, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 16, .top = 128 };
    const p: Call = .{ .rows = 1, .start = 65535, .capacity = 524288, .eps = 1e-6 };
    const bf16 = try sizesFor(g, p, false);
    const asym = try sizesFor(g, p, true);
    try t.expectEqual(@as(usize, 524288 * 2 * 256 * 2), bf16.bytes[8]);
    try t.expectEqual(bf16.bytes[8], bf16.bytes[9]);
    try t.expectEqual(try kv_asym.keyBufferBytes(524288, 2, 256), asym.bytes[8]);
    try t.expectEqual(try kv_asym.valueBufferBytes(524288, 2, 256), asym.bytes[9]);
    try t.expect(asym.bytes[8] + asym.bytes[9] < bf16.bytes[8] + bf16.bytes[9]);
    // Indexer and transient scratch remain lossless and identical.
    try t.expectEqual(bf16.bytes[11], asym.bytes[11]);
    try t.expectEqual(bf16.bytes[12], asym.bytes[12]);
    try t.expectEqual(bf16.chunks, asym.chunks);
}
