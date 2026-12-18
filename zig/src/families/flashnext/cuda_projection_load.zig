const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Projection loading preserves dense BF16 bits and MXFP8 codes/scales.
        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const projection = @import("cuda_projection.zig");
        const Cut = @import("cuda_modelopt_experts.zig").NS(S).Cut;

        pub const Micro = struct {
            n: usize,
            k: usize,
            codes: []u8,
            scales: []u8,

            pub fn deinit(self: *Micro, a: std.mem.Allocator) void {
                a.free(self.codes);
                a.free(self.scales);
                self.* = undefined;
            }
        };

        /// Own each plane before the store advances to a possibly different mapped shard.
        pub fn readMicro(a: std.mem.Allocator, store: anytype, prefix: []const u8) !Micro {
            var buf: [512]u8 = undefined;
            const w = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
            if (w.dtype != .f8_e4m3 or w.rank != 2 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 64 != 0)
                return error.UnexpectedTensor;
            const n = w.dim(0);
            const k = w.dim(1);
            const count = try std.math.mul(usize, n, k);
            if (w.bytes.len != count) return error.UnexpectedTensor;
            const codes = try a.dupe(u8, w.bytes);
            errdefer a.free(codes);
            const s = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{prefix}));
            if (!s.is(.u8, &.{ n, k / 32 }) or s.bytes.len != count / 32) return error.UnexpectedTensor;
            return .{ .n = n, .k = k, .codes = codes, .scales = try a.dupe(u8, s.bytes) };
        }

        /// Concatenate output rows of compatible projections without converting or recalibrating either plane.
        pub fn readStitched(a: std.mem.Allocator, store: anytype, prefix: []const u8, names: []const []const u8) !Micro {
            if (names.len == 0 or names.len > 6) return error.UnexpectedTensor;
            var parts: [6]Micro = undefined;
            var held: usize = 0;
            defer for (parts[0..held]) |*part| part.deinit(a);
            var n: usize = 0;
            var k: usize = 0;
            var buf: [512]u8 = undefined;
            for (names) |name| {
                parts[held] = try readMicro(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
                held += 1;
                const part = parts[held - 1];
                if (k != 0 and k != part.k) return error.UnexpectedTensor;
                k = part.k;
                n = try std.math.add(usize, n, part.n);
            }
            const count = try std.math.mul(usize, n, k);
            const codes = try a.alloc(u8, count);
            errdefer a.free(codes);
            const scales = try a.alloc(u8, count / 32);
            var row: usize = 0;
            for (parts[0..held]) |part| {
                @memcpy(codes[row * k ..][0..part.codes.len], part.codes);
                @memcpy(scales[row * (k / 32) ..][0..part.scales.len], part.scales);
                row += part.n;
            }
            return .{ .n = n, .k = k, .codes = codes, .scales = scales };
        }

        fn uploadMicro(a: std.mem.Allocator, d: *const cuda.Driver, value: Micro) !wt.Q4 {
            return projection.mxfp8(a, d, .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ value.n, value.k, 1, 1, 1 }, .bytes = value.codes }, .{ .dtype = .u8, .rank = 2, .shape = .{ value.n, value.k / 32, 1, 1, 1 }, .bytes = value.scales });
        }

        pub const E2m3 = struct {
            n: usize,
            k: usize,
            codes: []u8,
            scales: []u8,
            fp6_split_4_2: bool = false,

            pub fn deinit(self: *E2m3, a: std.mem.Allocator) void {
                a.free(self.codes);
                a.free(self.scales);
                self.* = undefined;
            }
        };

        /// True when `prefix` stores pre-packed SiOQ row-major FP6 E2M3 (`[n, k*3/4]` U8 + `[n, k/32]` UE8M0).
        pub fn isE2m3(store: anytype, prefix: []const u8, w: core.safetensors.Tensor) !bool {
            if (w.dtype != .u8 or w.rank != 2 or w.dim(0) == 0 or w.dim(1) == 0) return false;
            var buf: [512]u8 = undefined;
            const s = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{prefix}));
            return (s.dtype == .u8 or s.dtype == .f8_e8m0) and s.rank == 2 and s.dim(0) == w.dim(0) and s.dim(1) > 0 and w.dim(1) == s.dim(1) * 24;
        }

        pub fn readE2m3(a: std.mem.Allocator, store: anytype, prefix: []const u8) !E2m3 {
            var buf: [512]u8 = undefined;
            const w = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
            if (w.dtype != .u8 or w.rank != 2 or w.dim(0) == 0 or w.dim(1) == 0) return error.UnexpectedTensor;
            const n = w.dim(0);
            const row_bytes = w.dim(1);
            if (w.bytes.len != try std.math.mul(usize, n, row_bytes)) return error.UnexpectedTensor;
            const codes = try a.dupe(u8, w.bytes);
            errdefer a.free(codes);
            const s = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{prefix}));
            if (s.rank != 2 or (s.dtype != .u8 and s.dtype != .f8_e8m0) or s.dim(0) != n or s.dim(1) == 0)
                return error.UnexpectedTensor;
            const k = try std.math.mul(usize, s.dim(1), 32);
            if (k % 64 != 0 or row_bytes != (k / 4) * 3 or s.bytes.len != try std.math.mul(usize, n, k / 32))
                return error.UnexpectedTensor;
            return .{ .n = n, .k = k, .codes = codes, .scales = try a.dupe(u8, s.bytes), .fp6_split_4_2 = w.fp6_split_4_2 };
        }

        pub fn readStitchedE2m3(a: std.mem.Allocator, store: anytype, prefix: []const u8, names: []const []const u8) !E2m3 {
            if (names.len == 0 or names.len > 6) return error.UnexpectedTensor;
            var parts: [6]E2m3 = undefined;
            var held: usize = 0;
            defer for (parts[0..held]) |*part| part.deinit(a);
            var n: usize = 0;
            var k: usize = 0;
            var split_flag: bool = false;
            var buf: [512]u8 = undefined;
            for (names) |name| {
                parts[held] = try readE2m3(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
                held += 1;
                const part = parts[held - 1];
                if (k != 0) {
                    if (k != part.k or split_flag != part.fp6_split_4_2) return error.UnexpectedTensor;
                } else {
                    k = part.k;
                    split_flag = part.fp6_split_4_2;
                }
                n = try std.math.add(usize, n, part.n);
            }
            const row_bytes = (k / 4) * 3;
            const codes = try a.alloc(u8, try std.math.mul(usize, n, row_bytes));
            errdefer a.free(codes);
            const scales = try a.alloc(u8, try std.math.mul(usize, n, k / 32));
            var row: usize = 0;
            for (parts[0..held]) |part| {
                @memcpy(codes[row * row_bytes ..][0..part.codes.len], part.codes);
                @memcpy(scales[row * (k / 32) ..][0..part.scales.len], part.scales);
                row += part.n;
            }
            return .{ .n = n, .k = k, .codes = codes, .scales = scales, .fp6_split_4_2 = split_flag };
        }

        pub fn cutE2m3(a: std.mem.Allocator, v: E2m3, cut: Cut, axis: Axis) !E2m3 {
            if (v.n == 0 or v.k == 0 or v.k % 64 != 0) return error.UnexpectedTensor;
            const row_bytes = (v.k / 4) * 3;
            if (v.codes.len != try std.math.mul(usize, v.n, row_bytes) or v.scales.len != try std.math.mul(usize, v.n, v.k / 32))
                return error.UnexpectedTensor;
            const lim = if (axis == .rows) v.n else v.k;
            if (cut.from >= cut.to or cut.to > lim) return error.UnexpectedTensor;
            const w = cut.width();
            const rows = if (axis == .rows) w else v.n;
            const cols = if (axis == .rows) v.k else w;
            if (axis == .cols and (w % 64 != 0 or cut.from % 32 != 0)) return error.UnexpectedTensor;
            const out_row_bytes = (cols / 4) * 3;
            const codes = try a.alloc(u8, try std.math.mul(usize, rows, out_row_bytes));
            errdefer a.free(codes);
            const scales = try a.alloc(u8, try std.math.mul(usize, rows, cols / 32));
            switch (axis) {
                .rows => {
                    @memcpy(codes, v.codes[cut.from * row_bytes ..][0 .. w * row_bytes]);
                    @memcpy(scales, v.scales[cut.from * (v.k / 32) ..][0 .. w * (v.k / 32)]);
                },
                .cols => for (0..v.n) |r| {
                    if (v.fp6_split_4_2) {
                        const in_lo = r * row_bytes;
                        const in_hi = in_lo + v.k / 2;
                        const out_lo = r * out_row_bytes;
                        const out_hi = out_lo + w / 2;
                        @memcpy(codes[out_lo..][0 .. w / 2], v.codes[in_lo + cut.from / 2 ..][0 .. w / 2]);
                        @memcpy(codes[out_hi..][0 .. w / 4], v.codes[in_hi + cut.from / 4 ..][0 .. w / 4]);
                    } else {
                        @memcpy(codes[r * out_row_bytes ..][0..out_row_bytes], v.codes[r * row_bytes + (cut.from / 4) * 3 ..][0..out_row_bytes]);
                    }
                    @memcpy(scales[r * (w / 32) ..][0 .. w / 32], v.scales[r * (v.k / 32) + cut.from / 32 ..][0 .. w / 32]);
                },
            }
            return .{ .n = rows, .k = cols, .codes = codes, .scales = scales, .fp6_split_4_2 = v.fp6_split_4_2 };
        }

        pub fn stitchCutE2m3(a: std.mem.Allocator, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize) !E2m3 {
            if (parts.len == 0 or parts.len != ranges.len or k % 64 != 0) return error.UnexpectedTensor;
            const row_bytes = (k / 4) * 3;
            const codes = try a.alloc(u8, try std.math.mul(usize, n, row_bytes));
            errdefer a.free(codes);
            const scales = try a.alloc(u8, try std.math.mul(usize, n, k / 32));
            errdefer a.free(scales);
            var buf: [512]u8 = undefined;
            var cat: usize = 0;
            var sat: usize = 0;
            var split_flag: ?bool = null;
            for (parts, ranges) |name, kept| {
                var v = try readE2m3(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
                defer v.deinit(a);
                if (v.k != k) return error.UnexpectedTensor;
                if (split_flag) |sf| {
                    if (sf != v.fp6_split_4_2) return error.UnexpectedTensor;
                } else {
                    split_flag = v.fp6_split_4_2;
                }
                cat += try copyRanges(codes[cat..], v.codes, row_bytes, kept);
                sat += try copyRanges(scales[sat..], v.scales, k / 32, kept);
            }
            if (cat != codes.len or sat != scales.len) return error.UnexpectedTensor;
            return .{ .n = n, .k = k, .codes = codes, .scales = scales, .fp6_split_4_2 = split_flag orelse false };
        }

        fn uploadE2m3(a: std.mem.Allocator, d: *const cuda.Driver, value: E2m3) !wt.Q4 {
            return projection.e2m3(a, d, .{ .dtype = .u8, .rank = 2, .shape = .{ value.n, (value.k / 4) * 3, 1, 1, 1 }, .bytes = value.codes, .fp6_split_4_2 = value.fp6_split_4_2 }, .{ .dtype = .u8, .rank = 2, .shape = .{ value.n, value.k / 32, 1, 1, 1 }, .bytes = value.scales });
        }

        pub const Nvfp4 = struct {
            n: usize,
            k: usize,
            codes: []u8,
            scales: []u8,
            global_scale: f32,

            pub fn deinit(self: *Nvfp4, a: std.mem.Allocator) void {
                a.free(self.codes);
                a.free(self.scales);
                self.* = undefined;
            }
        };

        pub fn readNvfp4(a: std.mem.Allocator, store: anytype, prefix: []const u8) !Nvfp4 {
            var buf: [512]u8 = undefined;
            const w = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
            if (w.dtype != .u8 or w.rank != 2 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 32 != 0)
                return error.UnexpectedTensor;
            const n = w.dim(0);
            const k = w.dim(1) * 2;
            if (w.bytes.len != n * (k / 2)) return error.UnexpectedTensor;
            const codes = try a.dupe(u8, w.bytes);
            errdefer a.free(codes);
            const s = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{prefix}));
            if (!s.is(.f8_e4m3, &.{ n, k / 16 }) or s.bytes.len != n * (k / 16)) return error.UnexpectedTensor;
            const scales = try a.dupe(u8, s.bytes);
            errdefer a.free(scales);
            const s2 = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{prefix}));
            if (s2.dtype != .f32 or s2.bytes.len != 4) return error.UnexpectedTensor;
            const gs: f32 = @bitCast(std.mem.readInt(u32, s2.bytes[0..4], .little));
            if (!std.math.isFinite(gs)) return error.UnexpectedTensor;
            return .{ .n = n, .k = k, .codes = codes, .scales = scales, .global_scale = gs };
        }

        pub const Nvfp4Part = struct { value: Nvfp4, whole_n: usize };

        /// Joined NVFP4 parts preserving each part's stored codes, scales and weight_scale_2 without recalibration.
        pub const Nvfp4Parts = struct {
            items: [6]Nvfp4Part = undefined,
            len: usize = 0,
            n: usize = 0,
            k: usize = 0,
            same_scale: bool = true,

            pub fn deinit(self: *Nvfp4Parts, a: std.mem.Allocator) void {
                for (self.items[0..self.len]) |*it| it.value.deinit(a);
                self.len = 0;
            }

            pub fn join(self: Nvfp4Parts, a: std.mem.Allocator) !Nvfp4 {
                if (self.len == 0 or !self.same_scale) return error.UnexpectedTensor;
                const codes = try a.alloc(u8, try std.math.mul(usize, self.n, self.k / 2));
                errdefer a.free(codes);
                const scales = try a.alloc(u8, try std.math.mul(usize, self.n, self.k / 16));
                var row: usize = 0;
                for (self.items[0..self.len]) |it| {
                    @memcpy(codes[row * (self.k / 2) ..][0..it.value.codes.len], it.value.codes);
                    @memcpy(scales[row * (self.k / 16) ..][0..it.value.scales.len], it.value.scales);
                    row += it.value.n;
                }
                return .{ .n = self.n, .k = self.k, .codes = codes, .scales = scales, .global_scale = self.items[0].value.global_scale };
            }
        };

        /// Read joined NVFP4 parts keeping each part's own weight_scale_2; same_scale is true when all match.
        pub fn readNvfp4Parts(a: std.mem.Allocator, store: anytype, prefix: []const u8, names: []const []const u8) !Nvfp4Parts {
            if (names.len == 0 or names.len > 6) return error.UnexpectedTensor;
            var out: Nvfp4Parts = .{};
            errdefer out.deinit(a);
            var buf: [512]u8 = undefined;
            for (names) |name| {
                const part = try readNvfp4(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
                out.items[out.len] = .{ .value = part, .whole_n = part.n };
                if (out.len > 0) {
                    if (out.k != part.k) {
                        out.len += 1;
                        return error.UnexpectedTensor;
                    }
                    if (out.items[0].value.global_scale != part.global_scale) out.same_scale = false;
                } else out.k = part.k;
                out.len += 1;
                out.n = try std.math.add(usize, out.n, part.n);
            }
            return out;
        }

        /// Concatenate output rows of NVFP4 projections that share a single qmmf global scale (weight_scale_2).
        pub fn readStitchedNvfp4(a: std.mem.Allocator, store: anytype, prefix: []const u8, names: []const []const u8) !Nvfp4 {
            var parts = try readNvfp4Parts(a, store, prefix, names);
            defer parts.deinit(a);
            return parts.join(a);
        }

        fn uploadNvfp4(a: std.mem.Allocator, d: *const cuda.Driver, value: Nvfp4) !wt.Q4 {
            return projection.nvfp4(a, d, .{ .dtype = .u8, .rank = 2, .shape = .{ value.n, value.k / 2, 1, 1, 1 }, .bytes = value.codes }, .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ value.n, value.k / 16, 1, 1, 1 }, .bytes = value.scales }, value.global_scale);
        }

        fn uploadNvfp4Parts(a: std.mem.Allocator, d: *const cuda.Driver, parts: Nvfp4Parts, pin_sk: ?u32) !wt.Q4 {
            if (parts.same_scale) {
                var joined = try parts.join(a);
                defer joined.deinit(a);
                var p = try uploadNvfp4(a, d, joined);
                if (pin_sk) |sk| p.native.?.sk = sk;
                return p;
            }
            var p = wt.Q4.empty(d);
            p.n = parts.n;
            p.k = parts.k;
            p.native = .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 0, .k = @intCast(parts.k), .npad = 0 };
            errdefer p.free();
            for (parts.items[0..parts.len], 0..) |item, i| {
                const sub = try uploadNvfp4(a, d, item.value);
                var w = sub.native.?;
                if (pin_sk != null) w.sk = cuda.qmmf.splitK(item.whole_n, parts.k);
                p.parts[i] = .{ .w = sub.w, .s = sub.s, .weight = w };
                p.parts_len = @intCast(i + 1);
            }
            return p;
        }

        pub fn load(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, n: usize, k: usize) !wt.Q4 {
            var buf: [512]u8 = undefined;
            const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
            try projection.recodable(prefix, t.dtype);
            switch (t.dtype) {
                .bf16 => {
                    if (!t.is(.bf16, &.{ n, k })) return error.UnexpectedTensor;
                    return projection.denseFor(prefix, a, d, t);
                },
                .f8_e4m3 => {
                    var value = try readMicro(a, store, prefix);
                    defer value.deinit(a);
                    if (value.n != n or value.k != k) return error.UnexpectedTensor;
                    return uploadMicro(a, d, value);
                },
                .u8 => {
                    if (try isE2m3(store, prefix, t)) {
                        var value = try readE2m3(a, store, prefix);
                        defer value.deinit(a);
                        if (value.n != n or value.k != k) return error.UnexpectedTensor;
                        return uploadE2m3(a, d, value);
                    }
                    var value = try readNvfp4(a, store, prefix);
                    defer value.deinit(a);
                    if (value.n != n or value.k != k) return error.UnexpectedTensor;
                    return uploadNvfp4(a, d, value);
                },
                .u32 => {
                    if (t.is(.u32, &.{ n, k / 4 })) return @import("cuda_tfq3.zig").NS(S).loadMlx8Dense(a, d, store, prefix, n, k);
                    if (!t.is(.u32, &.{ n, k / 8 })) return error.UnexpectedTensor;
                    const planes = try wt.join3(a, store, &buf, prefix, "");
                    defer a.free(planes.w);
                    defer a.free(planes.s);
                    defer a.free(planes.b);
                    return wt.uploadQ4(a, d, planes.w, planes.s, planes.b, n, k / 8);
                },
                else => return error.UnsupportedQuantization,
            }
        }

        pub fn loadStitched(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, names: []const []const u8, n: usize, k: usize) !wt.Q4 {
            if (names.len == 0) return error.UnexpectedTensor;
            var buf: [512]u8 = undefined;
            const first = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, names[0] }));
            try projection.recodable(prefix, first.dtype);
            if (first.dtype == .f8_e4m3) {
                var value = try readStitched(a, store, prefix, names);
                defer value.deinit(a);
                if (value.n != n or value.k != k) return error.UnexpectedTensor;
                return uploadMicro(a, d, value);
            }
            if (first.dtype == .u8) {
                if (names.len > 6) return error.UnexpectedTensor;
                var part_e2m3: [6]bool = @splat(false);
                var any_e2m3 = false;
                var all_e2m3 = true;
                for (names, 0..) |name, i| {
                    const part_prefix = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name });
                    const pt = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, name }));
                    const e2 = try isE2m3(store, part_prefix, pt);
                    part_e2m3[i] = e2;
                    if (e2) any_e2m3 = true else all_e2m3 = false;
                }
                if (all_e2m3) {
                    var value = try readStitchedE2m3(a, store, prefix, names);
                    defer value.deinit(a);
                    if (value.n != n or value.k != k) return error.UnexpectedTensor;
                    return uploadE2m3(a, d, value);
                }
                if (!any_e2m3) {
                    var parts = try readNvfp4Parts(a, store, prefix, names);
                    defer parts.deinit(a);
                    if (parts.n != n or parts.k != k) return error.UnexpectedTensor;
                    return uploadNvfp4Parts(a, d, parts, null);
                }
                // Mixed E2M3 + NVFP4 stitched parts (e.g. GDN in_proj_{qkv,z} NVFP4 + in_proj_{b,a} E2M3):
                // contiguous E2M3 parts merge into one part; NVFP4 parts preserve their own weight_scale_2.
                var p = wt.Q4.empty(d);
                p.n = n;
                p.k = k;
                p.native = .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 0, .k = @intCast(k), .npad = 0 };
                errdefer p.free();
                var idx: usize = 0;
                var total_n: usize = 0;
                while (idx < names.len) {
                    if (p.parts_len >= p.parts.len) return error.UnexpectedTensor;
                    if (part_e2m3[idx]) {
                        var end = idx + 1;
                        while (end < names.len and part_e2m3[end]) : (end += 1) {}
                        var v = try readStitchedE2m3(a, store, prefix, names[idx..end]);
                        defer v.deinit(a);
                        if (v.k != k) return error.UnexpectedTensor;
                        const sub = try uploadE2m3(a, d, v);
                        p.parts[p.parts_len] = .{ .w = sub.w, .s = sub.s, .weight = sub.native.? };
                        p.parts_len += 1;
                        total_n += v.n;
                        idx = end;
                    } else {
                        const part_prefix = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, names[idx] });
                        var v = try readNvfp4(a, store, part_prefix);
                        defer v.deinit(a);
                        if (v.k != k) return error.UnexpectedTensor;
                        const sub = try uploadNvfp4(a, d, v);
                        p.parts[p.parts_len] = .{ .w = sub.w, .s = sub.s, .weight = sub.native.? };
                        p.parts_len += 1;
                        total_n += v.n;
                        idx += 1;
                    }
                }
                if (total_n != n) return error.UnexpectedTensor;
                return p;
            }
            if (first.dtype == .bf16) {
                const bytes = try a.alloc(u8, try std.math.mul(usize, try std.math.mul(usize, n, k), 2));
                defer a.free(bytes);
                var at: usize = 0;
                for (names) |name| {
                    const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, name }));
                    if (t.dtype != .bf16 or t.rank != 2 or t.dim(1) != k or t.bytes.len != t.dim(0) * k * 2 or t.bytes.len > bytes.len - at)
                        return error.UnexpectedTensor;
                    @memcpy(bytes[at..][0..t.bytes.len], t.bytes);
                    at += t.bytes.len;
                }
                if (at != bytes.len) return error.UnexpectedTensor;
                return projection.denseFor(prefix, a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = bytes });
            }
            if (first.dtype != .u32) return error.UnsupportedQuantization;
            if (first.rank == 2 and first.dim(1) == k / 4) return @import("cuda_tfq3.zig").NS(S).loadMlx8StitchedDense(a, d, store, prefix, names, n, k);
            const planes = try wt.stitch(a, store, prefix, names);
            defer a.free(planes.w);
            defer a.free(planes.s);
            defer a.free(planes.b);
            if (planes.w.len != n * (k / 8) * 4) return error.UnexpectedTensor;
            return wt.uploadQ4(a, d, planes.w, planes.s, planes.b, n, k / 8);
        }

        /// What a rank's cut of a projection keeps: output rows, or each row's input columns.
        pub const Axis = enum { rows, cols };

        /// A rank's own BF16 [cut, k] rows or [n, cut] input columns, copied before the store moves on.
        pub fn cutBytes(a: std.mem.Allocator, t: core.safetensors.Tensor, cut: Cut, axis: Axis) ![]u8 {
            if (t.dtype != .bf16 or t.rank != 2 or t.dim(0) == 0 or t.dim(1) == 0) return error.UnexpectedTensor;
            const n = t.dim(0);
            const k = t.dim(1);
            if (t.bytes.len != try std.math.mul(usize, try std.math.mul(usize, n, k), 2)) return error.UnexpectedTensor;
            if (cut.from >= cut.to or cut.to > (if (axis == .rows) n else k)) return error.UnexpectedTensor;
            const w = cut.width();
            switch (axis) {
                .rows => return a.dupe(u8, t.bytes[cut.from * k * 2 ..][0 .. w * k * 2]),
                .cols => {
                    if (w % 64 != 0) return error.UnexpectedTensor;
                    const out = try a.alloc(u8, n * w * 2);
                    for (0..n) |row| @memcpy(out[row * w * 2 ..][0 .. w * 2], t.bytes[(row * k + cut.from) * 2 ..][0 .. w * 2]);
                    return out;
                },
            }
        }

        /// One rank's cut of an MXFP8 [n, k] projection along output rows or input columns.
        pub fn cutMicro(a: std.mem.Allocator, v: Micro, cut: Cut, axis: Axis) !Micro {
            if (v.n == 0 or v.k == 0 or v.k % 64 != 0) return error.UnexpectedTensor;
            if (v.codes.len != try std.math.mul(usize, v.n, v.k) or v.scales.len != v.codes.len / 32) return error.UnexpectedTensor;
            const lim = if (axis == .rows) v.n else v.k;
            if (cut.from >= cut.to or cut.to > lim) return error.UnexpectedTensor;
            const w = cut.width();
            const rows = if (axis == .rows) w else v.n;
            const cols = if (axis == .rows) v.k else w;
            if (axis == .cols and (w % 64 != 0 or cut.from % 32 != 0)) return error.UnexpectedTensor;
            const codes = try a.alloc(u8, try std.math.mul(usize, rows, cols));
            errdefer a.free(codes);
            const scales = try a.alloc(u8, codes.len / 32);
            switch (axis) {
                .rows => {
                    @memcpy(codes, v.codes[cut.from * v.k ..][0 .. w * v.k]);
                    @memcpy(scales, v.scales[cut.from * (v.k / 32) ..][0 .. w * (v.k / 32)]);
                },
                .cols => for (0..v.n) |r| {
                    @memcpy(codes[r * w ..][0..w], v.codes[r * v.k + cut.from ..][0..w]);
                    @memcpy(scales[r * (w / 32) ..][0 .. w / 32], v.scales[r * (v.k / 32) + cut.from / 32 ..][0 .. w / 32]);
                },
            }
            return .{ .n = rows, .k = cols, .codes = codes, .scales = scales };
        }

        /// One rank's cut of an NVFP4 [n, k] projection along output rows or input columns.
        pub fn cutNvfp4(a: std.mem.Allocator, v: Nvfp4, cut: Cut, axis: Axis) !Nvfp4 {
            if (v.n == 0 or v.k == 0 or v.k % 64 != 0) return error.UnexpectedTensor;
            if (v.codes.len != try std.math.mul(usize, v.n, v.k / 2) or v.scales.len != try std.math.mul(usize, v.n, v.k / 16))
                return error.UnexpectedTensor;
            const lim = if (axis == .rows) v.n else v.k;
            if (cut.from >= cut.to or cut.to > lim) return error.UnexpectedTensor;
            const w = cut.width();
            const rows = if (axis == .rows) w else v.n;
            const cols = if (axis == .rows) v.k else w;
            if (axis == .cols and (w % 64 != 0 or cut.from % 16 != 0)) return error.UnexpectedTensor;
            const codes = try a.alloc(u8, try std.math.mul(usize, rows, cols / 2));
            errdefer a.free(codes);
            const scales = try a.alloc(u8, try std.math.mul(usize, rows, cols / 16));
            switch (axis) {
                .rows => {
                    @memcpy(codes, v.codes[cut.from * (v.k / 2) ..][0 .. w * (v.k / 2)]);
                    @memcpy(scales, v.scales[cut.from * (v.k / 16) ..][0 .. w * (v.k / 16)]);
                },
                .cols => for (0..v.n) |r| {
                    @memcpy(codes[r * (w / 2) ..][0 .. w / 2], v.codes[r * (v.k / 2) + cut.from / 2 ..][0 .. w / 2]);
                    @memcpy(scales[r * (w / 16) ..][0 .. w / 16], v.scales[r * (v.k / 16) + cut.from / 16 ..][0 .. w / 16]);
                },
            }
            return .{ .n = rows, .k = cols, .codes = codes, .scales = scales, .global_scale = v.global_scale };
        }

        /// A BF16, MXFP8 or NVFP4 [n, k] projection's cut on this rank, packed as `load` packs a whole one.
        pub fn loadCut(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, n: usize, k: usize, cut: Cut, axis: Axis) !wt.Q4 {
            var buf: [512]u8 = undefined;
            const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
            const rows = if (axis == .rows) cut.width() else n;
            const cols = if (axis == .rows) k else cut.width();
            switch (t.dtype) {
                .bf16 => {
                    if (!t.is(.bf16, &.{ n, k })) return error.UnexpectedTensor;
                    const bytes = try cutBytes(a, t, cut, axis);
                    defer a.free(bytes);
                    var value = try projection.denseFor(prefix, a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ rows, cols, 1, 1, 1 }, .bytes = bytes });
                    if (axis == .rows) value.native.?.sk = cuda.qmmf.splitK(n, k);
                    return value;
                },
                .f8_e4m3 => {
                    var v = try readMicro(a, store, prefix);
                    defer v.deinit(a);
                    if (v.n != n or v.k != k) return error.UnexpectedTensor;
                    var sliced = try cutMicro(a, v, cut, axis);
                    defer sliced.deinit(a);
                    var value = try uploadMicro(a, d, sliced);
                    if (axis == .rows) value.native.?.sk = cuda.qmmf.splitK(n, k);
                    return value;
                },
                .u8 => {
                    if (try isE2m3(store, prefix, t)) {
                        var v = try readE2m3(a, store, prefix);
                        defer v.deinit(a);
                        if (v.n != n or v.k != k) return error.UnexpectedTensor;
                        var sliced = try cutE2m3(a, v, cut, axis);
                        defer sliced.deinit(a);
                        var value = try uploadE2m3(a, d, sliced);
                        if (axis == .rows) value.native.?.sk = cuda.qmmf.splitK(n, k);
                        return value;
                    }
                    var v = try readNvfp4(a, store, prefix);
                    defer v.deinit(a);
                    if (v.n != n or v.k != k) return error.UnexpectedTensor;
                    var sliced = try cutNvfp4(a, v, cut, axis);
                    defer sliced.deinit(a);
                    var value = try uploadNvfp4(a, d, sliced);
                    if (axis == .rows) value.native.?.sk = cuda.qmmf.splitK(n, k);
                    return value;
                },
                else => return error.UnsupportedQuantization,
            }
        }

        /// Up to four [from, to) output-row ranges kept of one stitched part, copied in order.
        pub const Ranges = struct {
            cuts: [4]Cut = undefined,
            len: usize = 0,

            pub fn of(cuts: []const Cut) Ranges {
                std.debug.assert(cuts.len <= 4);
                var out: Ranges = .{ .len = cuts.len };
                @memcpy(out.cuts[0..cuts.len], cuts);
                return out;
            }

            pub fn items(self: *const Ranges) []const Cut {
                return self.cuts[0..self.len];
            }

            pub fn rows(self: Ranges) usize {
                var n: usize = 0;
                for (self.items()) |c| n += c.width();
                return n;
            }
        };

        /// Copy `kept` rows of a row-major `src` into the front of `dst`, in order; returns the bytes written.
        pub fn copyRanges(dst: []u8, src: []const u8, row_bytes: usize, kept: Ranges) !usize {
            var at: usize = 0;
            for (kept.items()) |c| {
                if (c.from >= c.to or try std.math.mul(usize, c.to, row_bytes) > src.len) return error.UnexpectedTensor;
                const len = c.width() * row_bytes;
                if (len > dst.len - at) return error.UnexpectedTensor;
                @memcpy(dst[at..][0..len], src[c.from * row_bytes ..][0..len]);
                at += len;
            }
            return at;
        }

        /// One rank's BF16 [n, k] rows of a stitched projection, in order.
        pub fn stitchCut(a: std.mem.Allocator, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize) ![]u8 {
            if (parts.len == 0 or parts.len != ranges.len) return error.UnexpectedTensor;
            const out = try a.alloc(u8, try std.math.mul(usize, try std.math.mul(usize, n, k), 2));
            errdefer a.free(out);
            var buf: [512]u8 = undefined;
            var at: usize = 0;
            for (parts, ranges) |name, kept| {
                const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, name }));
                if (t.dtype != .bf16) return error.UnsupportedQuantization;
                if (t.rank != 2 or t.dim(0) == 0 or t.dim(1) != k or t.bytes.len != try std.math.mul(usize, t.dim(0) * k, 2))
                    return error.UnexpectedTensor;
                at += try copyRanges(out[at..], t.bytes, k * 2, kept);
            }
            if (at != out.len) return error.UnexpectedTensor;
            return out;
        }

        pub fn stitchCutMicro(a: std.mem.Allocator, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize) !Micro {
            if (parts.len == 0 or parts.len != ranges.len or k % 64 != 0) return error.UnexpectedTensor;
            const codes = try a.alloc(u8, try std.math.mul(usize, n, k));
            errdefer a.free(codes);
            const scales = try a.alloc(u8, codes.len / 32);
            errdefer a.free(scales);
            var buf: [512]u8 = undefined;
            var cat: usize = 0;
            var sat: usize = 0;
            for (parts, ranges) |name, kept| {
                var v = try readMicro(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
                defer v.deinit(a);
                if (v.k != k) return error.UnexpectedTensor;
                cat += try copyRanges(codes[cat..], v.codes, k, kept);
                sat += try copyRanges(scales[sat..], v.scales, k / 32, kept);
            }
            if (cat != codes.len or sat != scales.len) return error.UnexpectedTensor;
            return .{ .n = n, .k = k, .codes = codes, .scales = scales };
        }

        /// One rank sliced NVFP4 parts preserving each part weight_scale_2 and whole rows for K-slice pin.
        pub fn cutNvfp4Parts(a: std.mem.Allocator, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize) !Nvfp4Parts {
            if (parts.len == 0 or parts.len > 6 or parts.len != ranges.len or k % 64 != 0) return error.UnexpectedTensor;
            var out: Nvfp4Parts = .{ .k = k };
            errdefer out.deinit(a);
            var buf: [512]u8 = undefined;
            for (parts, ranges) |name, kept| {
                var v = try readNvfp4(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
                defer v.deinit(a);
                if (v.k != k) return error.UnexpectedTensor;
                const rn = kept.rows();
                if (rn == 0) return error.UnexpectedTensor;
                const codes = try a.alloc(u8, try std.math.mul(usize, rn, k / 2));
                errdefer a.free(codes);
                const scales = try a.alloc(u8, try std.math.mul(usize, rn, k / 16));
                errdefer a.free(scales);
                if (try copyRanges(codes, v.codes, k / 2, kept) != codes.len or try copyRanges(scales, v.scales, k / 16, kept) != scales.len)
                    return error.UnexpectedTensor;
                if (out.len > 0 and out.items[0].value.global_scale != v.global_scale) out.same_scale = false;
                out.items[out.len] = .{ .value = .{ .n = rn, .k = k, .codes = codes, .scales = scales, .global_scale = v.global_scale }, .whole_n = v.n };
                out.len += 1;
                out.n = try std.math.add(usize, out.n, rn);
            }
            if (out.n != n) return error.UnexpectedTensor;
            return out;
        }

        /// One rank's NVFP4 rows across stitched parts sharing a single qmmf global scale (weight_scale_2).
        pub fn stitchCutNvfp4(a: std.mem.Allocator, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize) !Nvfp4 {
            var sliced = try cutNvfp4Parts(a, store, prefix, parts, ranges, n, k);
            defer sliced.deinit(a);
            return sliced.join(a);
        }

        /// `stitchCut` packed as `loadStitched` packs, its K slices pinned to `sk`.
        pub fn loadStitchedCut(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize, sk: u32) !wt.Q4 {
            if (parts.len == 0 or parts.len != ranges.len) return error.UnexpectedTensor;
            // the pin is checked on the shape before anything is read, so a bad one never reaches the driver
            const view = try cuda.qmmf.pinned(cuda.modelopt.bf16Weight(0, n, k), sk);
            var buf: [512]u8 = undefined;
            const first = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, parts[0] }));
            switch (first.dtype) {
                .bf16 => {
                    const bytes = try stitchCut(a, store, prefix, parts, ranges, n, k);
                    defer a.free(bytes);
                    var p = try projection.denseFor(prefix, a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = bytes });
                    p.native.?.sk = view.sk;
                    return p;
                },
                .f8_e4m3 => {
                    var v = try stitchCutMicro(a, store, prefix, parts, ranges, n, k);
                    defer v.deinit(a);
                    var p = try uploadMicro(a, d, v);
                    p.native.?.sk = view.sk;
                    return p;
                },
                .u8 => {
                    if (parts.len > 6) return error.UnexpectedTensor;
                    var part_e2m3: [6]bool = @splat(false);
                    var any_e2m3 = false;
                    var all_e2m3 = true;
                    for (parts, 0..) |name, i| {
                        const part_prefix = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name });
                        const pt = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, name }));
                        const e2 = try isE2m3(store, part_prefix, pt);
                        part_e2m3[i] = e2;
                        if (e2) any_e2m3 = true else all_e2m3 = false;
                    }
                    if (all_e2m3) {
                        var v = try stitchCutE2m3(a, store, prefix, parts, ranges, n, k);
                        defer v.deinit(a);
                        var p = try uploadE2m3(a, d, v);
                        p.native.?.sk = view.sk;
                        return p;
                    }
                    if (!any_e2m3) {
                        var sliced = try cutNvfp4Parts(a, store, prefix, parts, ranges, n, k);
                        defer sliced.deinit(a);
                        return uploadNvfp4Parts(a, d, sliced, view.sk);
                    }
                    var p = wt.Q4.empty(d);
                    p.n = n;
                    p.k = k;
                    p.native = .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 0, .k = @intCast(k), .npad = 0 };
                    errdefer p.free();
                    var idx: usize = 0;
                    var total_n: usize = 0;
                    while (idx < parts.len) {
                        if (p.parts_len >= p.parts.len) return error.UnexpectedTensor;
                        if (part_e2m3[idx]) {
                            var end = idx + 1;
                            var run_n: usize = ranges[idx].rows();
                            while (end < parts.len and part_e2m3[end]) : (end += 1) run_n += ranges[end].rows();
                            var v = try stitchCutE2m3(a, store, prefix, parts[idx..end], ranges[idx..end], run_n, k);
                            defer v.deinit(a);
                            const sub = try uploadE2m3(a, d, v);
                            var w = sub.native.?;
                            w.sk = cuda.qmmf.splitK(run_n, k);
                            p.parts[p.parts_len] = .{ .w = sub.w, .s = sub.s, .weight = w };
                            p.parts_len += 1;
                            total_n += run_n;
                            idx = end;
                        } else {
                            var sliced = try cutNvfp4Parts(a, store, prefix, parts[idx .. idx + 1], ranges[idx .. idx + 1], ranges[idx].rows(), k);
                            defer sliced.deinit(a);
                            const sub = try uploadNvfp4(a, d, sliced.items[0].value);
                            var w = sub.native.?;
                            w.sk = cuda.qmmf.splitK(sliced.items[0].whole_n, k);
                            p.parts[p.parts_len] = .{ .w = sub.w, .s = sub.s, .weight = w };
                            p.parts_len += 1;
                            total_n += sliced.items[0].value.n;
                            idx += 1;
                        }
                    }
                    if (total_n != n) return error.UnexpectedTensor;
                    return p;
                },
                else => return error.UnsupportedQuantization,
            }
        }
        /// Dequantize all rows (ids == null) or selected rows of an MXFP8 or NVFP4 projection into BF16 u16s.
        pub fn dequantRowsBf16(a: std.mem.Allocator, store: anytype, prefix: []const u8, n: usize, k: usize, ids: ?[]const u32) ![]u16 {
            var buf: [512]u8 = undefined;
            const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
            switch (t.dtype) {
                .f8_e4m3 => {
                    var v = try readMicro(a, store, prefix);
                    defer v.deinit(a);
                    if (v.n != n or v.k != k) return error.UnexpectedTensor;
                    return projection.dequantMicroBf16(a, v.codes, v.scales, n, k, ids);
                },
                .u8 => {
                    if (try isE2m3(store, prefix, t)) {
                        var v = try readE2m3(a, store, prefix);
                        defer v.deinit(a);
                        if (v.n != n or v.k != k) return error.UnexpectedTensor;
                        return projection.dequantE2m3Bf16(a, v.codes, v.scales, n, k, ids, v.fp6_split_4_2);
                    }
                    var v = try readNvfp4(a, store, prefix);
                    defer v.deinit(a);
                    if (v.n != n or v.k != k) return error.UnexpectedTensor;
                    return projection.dequantNvfp4Bf16(a, v.codes, v.scales, v.global_scale, n, k, ids);
                },
                else => return error.UnsupportedQuantization,
            }
        }

        pub fn loadHead(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, vocab: usize, dims: usize, world: usize, rank: usize) !wt.Q4 {
            return if (try @import("cuda_head.zig").enabled())
                loadCut(a, d, store, "language_model.lm_head", vocab, dims, try Cut.init(vocab, world, rank), .rows)
            else
                load(a, d, store, "language_model.lm_head", vocab, dims);
        }

        pub fn loadNativeHc(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, inject: bool) !wt.HcW {
            var buf: [200]u8 = undefined;
            const n = wt.low + if (inject) wt.streams else @as(usize, 0);
            const down_inj = [_][]const u8{ ".input_mix_weight_down", ".block_inject_weight" };
            const down_one = [_][]const u8{".input_mix_weight_down"};
            var dq = try loadStitched(a, d, store, prefix, if (inject) &down_inj else &down_one, n, wt.wide);
            errdefer dq.free();
            var uq = try load(a, d, store, try std.fmt.bufPrint(&buf, "{s}.input_mix_weight_up", .{prefix}), wt.wide, wt.low);
            errdefer uq.free();
            const gamma = try store.normScale(a, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.hc_norm.weight", .{prefix})));
            defer a.free(gamma);
            if (gamma.len != wt.wide) return error.UnexpectedTensor;
            return .{ .scale = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(gamma)), .down = dq, .up = uq, .n_down = n, .has_inj = @intFromBool(inject) };
        }

        test {
            _ = @import("cuda_projection_load_test.zig").NS(S);
        }
    };
}
