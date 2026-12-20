const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Layer 2's n-gram table: the hash of each token's row ids, and the mapped table a pass gathers its rows from.

        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");
        const embed = @import("cuda_embed.zig");
        const hc = @import("cuda_hc.zig");
        const ple_pool = @import("cuda_ple_pool.zig");
        const ple_reader = @import("cuda_ple_reader.zig").NS(S);
        const ple_fp8 = @import("cuda_ple_fp8.zig").NS(S);

        const golden: u64 = 0x9E3779B97F4A7C15;
        const mix1: u64 = 0xBF58476D1CE4E5B9;
        const mix2: u64 = 0x94D049BB133111EB;
        const prime_step: u64 = 10007;
        pub const max_n: usize = 8;
        pub const max_heads: usize = 64;
        const max_shards: usize = 128;
        pub const layer: usize = 1;

        const Tensor = core.safetensors.Tensor;

        pub const Hash = struct {
            n: usize,
            per: usize,
            heads: usize,
            eos: i64,
            dh: usize,
            shards: usize,
            sizes: [max_heads]i64 = undefined,
            offsets: [max_heads]i64 = undefined,
            mult: [max_n]i64 = undefined,
            starts: [max_shards + 1]i64 = undefined,

            pub fn init(args: struct {
                vocab: u64,
                ngram: usize,
                per: usize,
                base: u64,
                divisor: u64,
                shards: usize,
                seed: u64,
                eos: i64,
                ple_dim: usize,
                ple_index: usize,
            }) !Hash {
                if (args.ngram < 2 or args.ngram > max_n or args.per == 0 or args.shards == 0 or args.shards > max_shards) return error.UnexpectedTensor;
                if (args.base < 2 or args.divisor == 0) return error.UnexpectedTensor;
                const heads = (args.ngram - 1) * args.per;
                if (heads > max_heads or args.ple_dim == 0 or args.ple_dim % heads != 0) return error.UnexpectedTensor;
                var h = Hash{ .n = args.ngram, .per = args.per, .heads = heads, .eos = args.eos, .dh = args.ple_dim / heads, .shards = args.shards };
                var total: i64 = 0;
                for (0..heads) |head| {
                    const size: i64 = @intCast(nthPrimeAfter(args.base - 1, args.ple_index * heads + head + 1));
                    h.sizes[head] = size;
                    h.offsets[head] = total;
                    total += size;
                }
                const divisor: i64 = @intCast(args.divisor);
                const shard_n: i64 = @intCast(args.shards);
                const padded = divCeil(total, divisor) * divisor;
                const base: i64 = @divFloor(padded, shard_n);
                const extra: usize = @intCast(@mod(padded, shard_n));
                var acc: i64 = 0;
                for (0..args.shards) |i| {
                    h.starts[i] = acc;
                    acc += base + @as(i64, @intFromBool(i < extra));
                }
                h.starts[args.shards] = acc;
                const half: u64 = @max(1, (((1 << 63) - 1) / @max(args.vocab, 1)) / 2);
                const seed = args.seed +% prime_step *% @as(u64, @intCast(args.ple_index));
                for (0..args.ngram) |i| {
                    const mixed = splitmix64(seed +% golden *% @as(u64, @intCast(i + 1)));
                    h.mult[i] = @intCast(2 * (mixed % half) + 1);
                }
                return h;
            }

            pub fn locate(h: Hash, row: i64) !struct { shard: usize, local: usize } {
                if (row < 0 or row >= h.starts[h.shards]) return error.UnexpectedTensor;
                var lo: usize = 0;
                var hi = h.shards;
                while (lo + 1 < hi) {
                    const mid = (lo + hi) / 2;
                    if (h.starts[mid] <= row) lo = mid else hi = mid;
                }
                return .{ .shard = lo, .local = @intCast(row - h.starts[lo]) };
            }
        };

        fn splitmix64(value: u64) u64 {
            var v = value +% golden;
            v = (v ^ (v >> 30)) *% mix1;
            v = (v ^ (v >> 27)) *% mix2;
            return v ^ (v >> 31);
        }

        fn isPrime(value: u64) bool {
            if (value < 2) return false;
            if (value % 2 == 0) return value == 2;
            var d: u64 = 3;
            while (d <= value / d) : (d += 2) if (value % d == 0) return false;
            return true;
        }

        fn nthPrimeAfter(start: u64, count: usize) u64 {
            var prime = start;
            for (0..count) |_| {
                prime += 1;
                while (!isPrime(prime)) prime += 1;
            }
            return prime;
        }

        fn divCeil(a: i64, b: i64) i64 {
            return @divFloor(a + b - 1, b);
        }

        /// Row ids of one new token after `history` (n - 1 ids). A fresh decode window is n - 1 copies of eos.
        pub fn lastIds(h: Hash, history: []const i64, token: i64, out: []i64) !void {
            if (history.len != h.n - 1 or out.len != h.heads) return error.UnexpectedTensor;
            var seq: [max_n]i64 = undefined;
            for (history, 0..) |v, i| seq[i] = v;
            seq[history.len] = token;
            const width = h.n;
            var eos_at: [max_n]i64 = undefined;
            for (0..width) |i| eos_at[i] = if (seq[i] == h.eos) @intCast(i) else -1;
            var acc: [max_n]i64 = undefined;
            acc[0] = eos_at[0];
            for (1..width) |i| acc[i] = @max(acc[i - 1], eos_at[i]);
            var before: [max_n]i64 = undefined;
            before[0] = -1;
            for (1..width) |i| before[i] = acc[i - 1];
            var shifted: [max_n]i64 = undefined;
            const pos: i64 = @intCast(width - 1);
            const in_segment = pos - (before[width - 1] + 1);
            for (0..h.n) |shift| {
                const source = pos - @as(i64, @intCast(shift));
                const taken = seq[@intCast(@max(source, 0))];
                const keep = in_segment >= @as(i64, @intCast(shift)) and source >= 0;
                shifted[shift] = if (keep) taken else h.eos;
            }
            var at: usize = 0;
            var ngram: usize = 2;
            while (ngram <= h.n) : (ngram += 1) {
                var mixed = shifted[0] *% h.mult[0];
                for (1..ngram) |p| mixed = mixed ^ (shifted[p] *% h.mult[p]);
                for (0..h.per) |_| {
                    out[at] = @mod(mixed, h.sizes[at]) + h.offsets[at];
                    at += 1;
                }
            }
        }

        pub const toBf16 = core.bf16_round.bits;

        pub fn sumGroups(row: []const u16, out: []f32) void {
            const groups = row.len / 32;
            for (0..groups) |g| {
                const src: @Vector(32, u16) = row[g * 32 ..][0..32].*;
                const wide: @Vector(32, u32) = @as(@Vector(32, u32), src) << @splat(16);
                const v32: @Vector(32, f32) = @bitCast(wide);
                // Exact pairwise tree reduction matching scalar sumGroups bit-for-bit (0-ULP).
                const even16 = @shuffle(f32, v32, undefined, [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30 });
                const odd16 = @shuffle(f32, v32, undefined, [16]i32{ 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31 });
                const s16 = even16 + odd16;
                const even8 = @shuffle(f32, s16, undefined, [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 });
                const odd8 = @shuffle(f32, s16, undefined, [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 });
                const s8 = even8 + odd8;
                const even4 = @shuffle(f32, s8, undefined, [4]i32{ 0, 2, 4, 6 });
                const odd4 = @shuffle(f32, s8, undefined, [4]i32{ 1, 3, 5, 7 });
                const s4 = even4 + odd4;
                const s2_0 = s4[0] + s4[1];
                const s2_1 = s4[2] + s4[3];
                out[g] = s2_0 + s2_1;
            }
        }

        /// One mapped shard (core.safetensors.File) with a typed lookup.
        pub const Open = struct {
            file: core.safetensors.File,
            io: std.Io,

            pub fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Open {
                return .{ .file = try core.safetensors.File.open(gpa, io, path), .io = io };
            }

            pub fn close(self: *Open, gpa: std.mem.Allocator) void {
                _ = gpa;
                self.file.close(self.io);
            }

            pub fn tensor(self: *const Open, name: []const u8, dtype: core.safetensors.DType) !Tensor {
                const t = self.file.get(name) orelse return error.MissingTensor;
                if (t.dtype != dtype) return error.UnexpectedTensor;
                return t;
            }
        };

        pub fn readI64(t: Tensor, out: []i64) !void {
            if (t.dtype != .i64 or t.rank != 1 or t.dim(0) != out.len or t.bytes.len != out.len * 8) return error.UnexpectedTensor;
            for (out, 0..) |*o, i| o.* = std.mem.readInt(i64, t.bytes[8 * i ..][0..8], .little);
        }

        pub fn weightName(buf: []u8, shard: usize, nested: bool) ![]const u8 {
            return if (nested)
                std.fmt.bufPrint(buf, "language_model.model.layers.{d}.ple.ple_embedding.ngram_embedding.shards.{d}.weight", .{ layer, shard })
            else
                std.fmt.bufPrint(buf, "language_model.model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer, shard });
        }

        pub fn partName(buf: []u8, shard: usize, nested: bool, part: []const u8) ![]const u8 {
            return partNameFor(buf, shard, nested, part, false);
        }

        pub fn partNameFor(buf: []u8, shard: usize, nested: bool, part: []const u8, modelopt: bool) ![]const u8 {
            const prefix = if (modelopt) "model.language_model" else "language_model.model";
            return if (nested)
                std.fmt.bufPrint(buf, "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shards.{d}.{s}", .{ prefix, layer, shard, part })
            else
                std.fmt.bufPrint(buf, "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.{s}", .{ prefix, layer, shard, part });
        }

        pub fn findOpen(opened: []Open, path: []const u8) ?*Open {
            for (opened) |*o| if (std.mem.eql(u8, o.file.path, path)) return o;
            return null;
        }

        pub fn copyRow(file: *const Open, shard: usize, nested: bool, local: usize, dh: usize, words: []u8, scales: []u8, biases: []u8) !void {
            var name: [180]u8 = undefined;
            const w = try file.tensor(try partName(&name, shard, nested, "weight"), .u32);
            const s = try file.tensor(try partName(&name, shard, nested, "scales"), .bf16);
            const b = try file.tensor(try partName(&name, shard, nested, "biases"), .bf16);
            const words_w = dh / 8;
            const groups = dh / 32;
            if (w.dim(1) != words_w or s.dim(1) != groups or b.dim(1) != groups or local >= w.dim(0)) return error.UnexpectedTensor;
            const wb = words_w * 4;
            const gb = groups * 2;
            @memcpy(words, w.bytes[local * wb ..][0..wb]);
            @memcpy(scales, s.bytes[local * gb ..][0..gb]);
            @memcpy(biases, b.bytes[local * gb ..][0..gb]);
        }

        pub fn tableScale(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, wm: std.json.ObjectMap) !f32 {
            return readScale(gpa, io, dir, wm, "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", false);
        }

        fn readScale(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, wm: std.json.ObjectMap, name: []const u8, required: bool) !f32 {
            const file = wm.get(name) orelse return if (required) error.MissingTensor else 1;
            const path = try std.fs.path.join(gpa, &.{ dir, file.string });
            defer gpa.free(path);
            var opened = try Open.load(gpa, io, path);
            defer opened.close(gpa);
            const t = opened.file.get(name) orelse return error.MissingTensor;
            if (t.numel() != 1) return error.UnexpectedTensor;
            return switch (t.dtype) {
                .f32 => @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little)),
                .f64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, t.bytes[0..8], .little)))),
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[0..2], .little)) << 16),
                else => error.UnexpectedTensor,
            };
        }

        fn jsonU64(v: std.json.Value) !u64 {
            if (v != .integer or v.integer < 0) return error.UnexpectedTensor;
            return @intCast(v.integer);
        }

        fn optU64(o: std.json.ObjectMap, name: []const u8, default: u64) !u64 {
            const v = o.get(name) orelse return default;
            if (v == .null) return default;
            return jsonU64(v);
        }

        const NgramSpec = struct {
            vocab: u64,
            ngram: usize,
            per: usize,
            base: u64,
            divisor: u64,
            shards: usize,
            seed: u64,
            eos: i64,
            ple_dim: usize,
            ple_index: usize,
        };

        /// `ple_layer_ids` value 2 is decoder layer 1. The eos id is the text config's, which the hash mixes in.
        pub fn readSpec(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !NgramSpec {
            const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
            defer gpa.free(path);
            const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
            defer gpa.free(bytes);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
            defer parsed.deinit();
            const root = parsed.value.object;
            const text = if (root.get("text_config")) |v| if (v == .object and v.object.count() > 0) v.object else root else root;
            const layers = try jsonU64(text.get("num_hidden_layers") orelse return error.MissingTensor);
            if (layers <= layer) return error.UnexpectedTensor;
            const hidden = try jsonU64(text.get("hidden_size") orelse return error.MissingTensor);
            const ids = text.get("ple_layer_ids") orelse return error.MissingTensor;
            if (ids != .array) return error.UnexpectedTensor;
            var seen: [512]bool = @splat(false);
            var ple_index: usize = 0;
            var found = false;
            for (ids.array.items) |item| {
                const id = try jsonU64(item);
                if (id == 0 or id > layers or id > seen.len) return error.UnexpectedTensor;
                if (id == layer + 1) found = true;
                if (!seen[id - 1] and id - 1 < layer) ple_index += 1;
                seen[id - 1] = true;
            }
            if (!found) return error.UnexpectedTensor;
            const eos: i64 = if (text.get("eos_token_id")) |v| blk: {
                if (v == .null) break :blk 0;
                if (v == .array) {
                    if (v.array.items.len == 0) return error.UnexpectedTensor;
                    break :blk @intCast(try jsonU64(v.array.items[0]));
                }
                break :blk @intCast(try jsonU64(v));
            } else 0;
            return .{
                .vocab = try jsonU64(text.get("vocab_size") orelse return error.MissingTensor),
                .ngram = @intCast(try optU64(text, "ngram_size", 3)),
                .per = @intCast(try optU64(text, "heads_per_ngram", 8)),
                .base = try optU64(text, "ngram_vocab_size_base", 20_000_000),
                .divisor = try optU64(text, "make_ngram_vocab_size_divisible_by", 128),
                .shards = @intCast(try optU64(text, "split_ngram_parts", 128)),
                .seed = try optU64(text, "seed", 1234),
                .eos = eos,
                .ple_dim = @intCast(try optU64(text, "ple_embed_dim", hidden)),
                .ple_index = ple_index,
            };
        }

        /// The text config's eos id, which a fresh n-gram window repeats.
        pub fn eosOf(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8) !i64 {
            const cfg = try readSpec(gpa, io, model_dir);
            return cfg.eos;
        }

        /// A table's row format: MLX affine, NVFP4 codes with scales, or FP8 rows.
        pub const Format = enum { mlx, nvfp4, fp8 };

        /// Lock-free (trylock) direct-mapped decoded-BF16 PLE row cache (33 MiB for 128K x 128 BF16 rows).
        pub const RowCache = struct {
            pub const num_slots: usize = 1 << 17; // 131,072 slots
            const mask: usize = num_slots - 1;
            const locked_tag: i64 = -2;
            const empty_tag: i64 = -1;

            dh: usize,
            tags: []std.atomic.Value(i64),
            data: []u16,

            fn slotOf(id: i64) usize {
                var x: u64 = @bitCast(id);
                x ^= x >> 30;
                x *%= 0xBF58476D1CE4E5B9;
                x ^= x >> 27;
                x *%= 0x94D049BB133111EB;
                return @intCast((x ^ (x >> 31)) & mask);
            }

            pub fn create(gpa: std.mem.Allocator, dh: usize) !*RowCache {
                const self = try gpa.create(RowCache);
                errdefer gpa.destroy(self);
                const tags = try gpa.alloc(std.atomic.Value(i64), num_slots);
                errdefer gpa.free(tags);
                const data = try gpa.alloc(u16, num_slots * dh);
                errdefer gpa.free(data);
                for (tags) |*t| t.* = std.atomic.Value(i64).init(empty_tag);
                self.* = .{ .dh = dh, .tags = tags, .data = data };
                return self;
            }

            pub fn destroy(self: *RowCache, gpa: std.mem.Allocator) void {
                gpa.free(self.data);
                gpa.free(self.tags);
                gpa.destroy(self);
            }

            pub fn get(self: *RowCache, id: i64, dst: []u16) bool {
                if (id < 0) return false;
                const idx = slotOf(id);
                if (self.tags[idx].load(.monotonic) != id) return false;
                if (self.tags[idx].cmpxchgStrong(id, locked_tag, .acquire, .monotonic) != null) return false;
                @memcpy(dst, self.data[idx * self.dh ..][0..self.dh]);
                self.tags[idx].store(id, .release);
                return true;
            }

            pub fn put(self: *RowCache, id: i64, src: []const u16) void {
                if (id < 0) return;
                const idx = slotOf(id);
                const cur = self.tags[idx].load(.monotonic);
                if (cur == locked_tag or cur == id) return;
                if (self.tags[idx].cmpxchgStrong(cur, locked_tag, .acquire, .monotonic) != null) return;
                @memcpy(self.data[idx * self.dh ..][0..self.dh], src);
                self.tags[idx].store(id, .release);
            }
        };

        /// The n-gram table held open for an engine's life: hash, scale, shards.
        pub const Ngram = struct {
            gpa: std.mem.Allocator,
            hash: Hash,
            scale: f32,
            files: std.ArrayList(Open) = .empty,
            w: [max_shards][]const u8 = undefined,
            s: [max_shards][]const u8 = undefined,
            b: [max_shards][]const u8 = undefined,
            bits: [max_shards]u8 = @splat(4),
            format: Format = .mlx,
            tables: [max_shards]core.nvfp4_rows.Table = undefined,
            tables8: [max_shards]ple_fp8.Table = undefined,
            readers: [max_shards]ple_reader.Reader = undefined,
            readers_opened: usize = 0,
            read_mode: ple_reader.Mode = .mmap,
            warm_ahead: bool = false,
            warm_async: bool = false,
            row_cache: ?*RowCache = null,
            pool: ?*ple_pool.Pool = null, // the gather's parked workers (null: every row on the caller's thread)
            warmer: ?std.Thread = null, // warm's read-ahead thread until joined (waitWarm, deinit)
            ahead: ?std.Thread = null, // warmAsync's scoped read-ahead thread until joined (Ahead.join, deinit)

            pub fn init(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8) !Ngram {
                const cfg = try readSpec(gpa, io, model_dir);
                var g: Ngram = .{ .gpa = gpa, .hash = try Hash.init(.{
                    .vocab = cfg.vocab,
                    .ngram = cfg.ngram,
                    .per = cfg.per,
                    .base = cfg.base,
                    .divisor = cfg.divisor,
                    .shards = cfg.shards,
                    .seed = cfg.seed,
                    .eos = cfg.eos,
                    .ple_dim = cfg.ple_dim,
                    .ple_index = cfg.ple_index,
                }), .scale = 1 };
                errdefer g.deinit();
                const text = try core.safetensors.index.readIndexRequired(gpa, io, model_dir);
                defer gpa.free(text);
                const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
                defer parsed.deinit();
                const wm = try core.safetensors.index.weightMap(parsed.value);
                const first = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
                const modelopt = wm.contains(first);
                g.format = if (modelopt) try ple_fp8.format(gpa, io, model_dir, wm, first) else .mlx;
                if (modelopt) {
                    const direct_on = blk: {
                        const raw = std.c.getenv("TF_FLASHNEXT_PLE_DIRECT") orelse break :blk false;
                        const s = std.mem.span(raw);
                        break :blk std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
                    };
                    if (direct_on) {
                        g.read_mode = .direct;
                    } else {
                        const k = try @import("sys").environment.read(?u32, "TF_FLASHNEXT_PLE_IO", null);
                        g.read_mode = if (k) |i| switch (i) {
                            0 => .mmap,
                            1 => .pread,
                            else => unreachable,
                        } else if (@import("builtin").os.tag == .linux) .pread else .mmap;
                    }
                }
                g.warm_ahead = try @import("sys").environment.read(bool, "TF_FLASHNEXT_WARM_AHEAD", false);
                g.warm_async = try @import("sys").environment.read(bool, "TF_FLASHNEXT_WARM_ASYNC", false);
                g.scale = switch (g.format) {
                    .mlx => try tableScale(gpa, io, model_dir, wm),
                    .nvfp4 => try readScale(gpa, io, model_dir, wm, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2", true),
                    .fp8 => try readScale(gpa, io, model_dir, wm, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", true),
                };
                const dh = g.hash.dh;
                var key: [180]u8 = undefined;
                for (0..g.hash.shards) |shard| {
                    var nested = false;
                    const mapped = if (wm.get(try partNameFor(&key, shard, false, "weight", modelopt))) |v|
                        v.string
                    else blk: {
                        nested = true;
                        break :blk (wm.get(try partNameFor(&key, shard, true, "weight", modelopt)) orelse return error.MissingTensor).string;
                    };
                    const path = try std.fs.path.join(gpa, &.{ model_dir, mapped });
                    defer gpa.free(path);
                    const file = findOpen(g.files.items, path) orelse file: {
                        var o = try Open.load(gpa, io, path);
                        errdefer o.close(gpa);
                        if (@import("builtin").os.tag != .windows) std.posix.madvise(o.file.map.memory.ptr, o.file.map.memory.len, std.posix.MADV.RANDOM) catch {};
                        try g.files.append(gpa, o);
                        break :file &g.files.items[g.files.items.len - 1];
                    };
                    const dtype: core.safetensors.DType = switch (g.format) {
                        .mlx => .u32,
                        .nvfp4 => .u8,
                        .fp8 => .f8_e4m3,
                    };
                    const w = try file.tensor(try partNameFor(&key, shard, nested, "weight", modelopt), dtype);
                    const expected_rows: usize = @intCast(g.hash.starts[shard + 1] - g.hash.starts[shard]);
                    if (w.rank != 2 or w.dim(0) != expected_rows) return error.UnexpectedTensor;
                    if (modelopt) {
                        try ple_fp8.openShard(&g, file, shard, nested, w);
                        g.readers_opened = shard + 1;
                    } else {
                        const sc = try file.tensor(try partNameFor(&key, shard, nested, "scales", false), .bf16);
                        const bias = try file.tensor(try partNameFor(&key, shard, nested, "biases", false), .bf16);
                        const b: u8 = if (w.dim(1) == dh * 3 / 32) 3 else if (w.dim(1) == dh / 8) 4 else if (w.dim(1) == dh / 4) 8 else return error.UnexpectedTensor;
                        if (!sc.is(.bf16, &.{ expected_rows, dh / 32 }) or !bias.is(.bf16, &.{ expected_rows, dh / 32 })) return error.UnexpectedTensor;
                        g.w[shard] = w.bytes;
                        g.s[shard] = sc.bytes;
                        g.b[shard] = bias.bytes;
                        g.bits[shard] = b;
                    }
                }
                if (g.format == .nvfp4) {
                    const cache_on = blk: {
                        const raw = std.c.getenv("TF_FLASHNEXT_PLE_CACHE") orelse break :blk true;
                        const s = std.mem.span(raw);
                        if (s.len == 0) break :blk true;
                        break :blk !(std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false"));
                    };
                    if (cache_on) g.row_cache = try RowCache.create(gpa, dh);
                }
                g.pool = try ple_pool.Pool.create(gpa, io);
                return g;
            }

            pub fn deinit(g: *Ngram) void {
                g.waitWarm();
                @import("cuda_ple_ahead.zig").NS(S).wait(g);
                if (g.pool) |p| p.destroy();
                if (g.row_cache) |c| c.destroy(g.gpa);
                for (0..g.readers_opened) |shard| g.readers[shard].closeDirect();
                for (g.files.items) |*o| o.close(g.gpa);
                g.files.deinit(g.gpa);
            }

            /// Values a row's embedding holds (heads x head width).
            pub fn width(g: *const Ngram) usize {
                return g.hash.heads * g.hash.dh;
            }

            /// With TF_FLASHNEXT_TABLE_WARM=1, the table read ahead into the page cache.
            pub fn warm(g: *Ngram) void {
                // the startup check refused every malformed value already, so a plain default stands here
                const on = @import("sys").environment.read(bool, "TF_FLASHNEXT_TABLE_WARM", false) catch false;
                if (@import("builtin").os.tag != .linux or !on) return;
                g.warmer = std.Thread.spawn(.{}, warmMain, .{g.*}) catch null;
            }

            /// Returns once warm's read-ahead is queued.
            pub fn waitWarm(g: *Ngram) void {
                if (g.warmer) |t| t.join();
                g.warmer = null;
            }

            fn warmMain(g: Ngram) void {
                var bytes: usize = 0;
                for (0..g.hash.shards) |shard| switch (g.format) {
                    .nvfp4 => bytes += advise(g.tables[shard].codes) + advise(g.tables[shard].scales),
                    .mlx => bytes += advise(g.w[shard]) + advise(g.s[shard]) + advise(g.b[shard]),
                    .fp8 => bytes += advise(g.tables8[shard].codes),
                };
                std.debug.print("n-gram table: {d:.1} GiB read ahead into the page cache\n", .{@as(f64, @floatFromInt(bytes)) / (1 << 30)});
            }

            /// MADV_WILLNEED over the pages of `bytes`, a 128 KiB window a call.
            fn advise(bytes: []const u8) usize {
                if (bytes.len == 0) return 0;
                const page = std.heap.pageSize();
                const step = 128 << 10;
                const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
                const hi = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
                var at = lo;
                while (at < hi) : (at += step) _ = std.os.linux.madvise(@ptrFromInt(at), @min(step, hi - at), std.os.linux.MADV.WILLNEED);
                return bytes.len;
            }

            /// Rows [lo, hi) of a chunk's token-major row ids `ids`, each dequantized into its head's slice of `out`.
            pub fn fill(g: *const Ngram, ids: []const i64, out: []u16, lo: usize, hi: usize) !void {
                const dh = g.hash.dh;
                for (lo..hi) |i| {
                    const id = ids[i];
                    const row = out[i * dh ..][0..dh];
                    const loc = try g.hash.locate(id);
                    const cache_key: i64 = id ^ @as(i64, @bitCast(g.readers[loc.shard].codes_at));
                    if (g.row_cache) |c| {
                        if (c.get(cache_key, row)) continue;
                    }
                    switch (g.format) {
                        .mlx => try @import("cuda_tfq3.zig").NS(S).dequantPleRow(g.bits[loc.shard], g.w[loc.shard], g.s[loc.shard], g.b[loc.shard], dh, loc.local, row),
                        .nvfp4, .fp8 => if (g.read_mode == .pread or g.read_mode == .direct)
                            try g.readers[loc.shard].read(g.gpa, loc.local, row)
                        else if (g.format == .fp8)
                            try g.tables8[loc.shard].gather(&.{loc.local}, row)
                        else
                            try g.tables[loc.shard].gather(&.{loc.local}, row),
                    }
                    if (g.row_cache) |c| c.put(cache_key, row);
                }
            }

            /// One call's rows split into `parts` equal ranges, part i filling [i * per, (i + 1) * per).
            pub const Split = struct {
                g: *const Ngram,
                ids: []const i64,
                out: []u16,
                per: usize,

                pub fn part(ctx: *const anyopaque, i: usize) anyerror!void {
                    const s: *const Split = @ptrCast(@alignCast(ctx));
                    const lo = @min(s.ids.len, i * s.per);
                    try s.g.fill(s.ids, s.out, lo, @min(s.ids.len, lo + s.per));
                }
            };

            pub const warmAhead = @import("cuda_ple_ahead.zig").NS(S).warm;
            /// Borrows immutable Ngram readers and tokens on a helper thread; callers must defer join() before return.
            pub fn warmAsync(g: *Ngram, tokens: []const u32, from: usize, to: usize) @import("cuda_ple_ahead.zig").NS(S).Ahead {
                return @import("cuda_ple_ahead.zig").NS(S).warmAsync(g, tokens, from, to);
            }

            /// `embedding` for each token after `history` into out and xs.
            pub fn rows(g: *const Ngram, history: []i64, tokens: []const u32, out: []u16, xs: []f32) !void {
                const heads = g.hash.heads;
                const w = g.width();
                if (history.len != g.hash.n - 1 or out.len != tokens.len * w or xs.len != out.len / 32) return error.UnexpectedTensor;
                const items = tokens.len * heads;
                const ids = try g.gpa.alloc(i64, items);
                defer g.gpa.free(ids);
                var hist: [max_n]i64 = undefined;
                @memcpy(hist[0..history.len], history);
                for (tokens, 0..) |token, t| {
                    try lastIds(g.hash, hist[0..history.len], @intCast(token), ids[t * heads ..][0..heads]);
                    for (0..history.len - 1) |i| hist[i] = hist[i + 1];
                    hist[history.len - 1] = token;
                }
                const n_threads = @min(ple_pool.max_parts, items / 4);
                if (g.format != .mlx and items > 1) {
                    try @import("cuda_ple_gather.zig").run(g, ids, out);
                } else if (n_threads <= 1 or g.pool == null) {
                    try g.fill(ids, out, 0, items);
                } else {
                    const split: Split = .{ .g = g, .ids = ids, .out = out, .per = (items + n_threads - 1) / n_threads };
                    try g.pool.?.run(n_threads, .{ .ctx = &split, .run = Split.part });
                }
                for (0..tokens.len) |t| {
                    const row = out[t * w ..][0..w];
                    if (g.format == .mlx and g.scale != 1) {
                        for (row) |*v| {
                            const f: f32 = @bitCast(@as(u32, v.*) << 16);
                            v.* = toBf16(f * g.scale);
                        }
                    }
                    sumGroups(row, xs[t * (w / 32) ..][0 .. w / 32]);
                }
                @memcpy(history, hist[0..history.len]);
            }
        };

        test {
            _ = @import("cuda_ple_gather_lanes.zig").NS(S);
            _ = @import("cuda_ple_nvfp4_test.zig").NS(S);
            _ = @import("cuda_ple_pool.zig");
            _ = @import("cuda_ple_pool_gather_test.zig").NS(S);
            _ = @import("cuda_ple_test.zig").NS(S);
            _ = @import("cuda_ple_gather.zig");
            _ = ple_reader;
            _ = ple_fp8;
            _ = @import("cuda_ple_ahead.zig").NS(S);
            _ = @import("cuda_ple_next.zig").NS(S);
        }
    };
}
