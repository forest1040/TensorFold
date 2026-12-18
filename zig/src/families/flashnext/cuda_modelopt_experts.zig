const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Routed experts: NVFP4 (whole experts a rank at --tp), or block FP8 at world 1.
        const std = @import("std");
        const core = @import("core");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const ex = cuda.experts.Nvfp4Experts;
        const slice = core.nvfp4_slice;
        const threads = @import("cuda_modelopt_threads.zig").NS(S);
        const fp8 = @import("cuda_fp8_experts_load.zig").NS(S);

        pub const Cut = struct {
            from: usize,
            to: usize,

            pub fn init(total_width: usize, world: usize, rank: usize) !Cut {
                if (world == 0 or rank >= world or total_width == 0 or total_width % world != 0) return error.UnevenExpertSplit;
                const part = total_width / world;
                if (part % 32 != 0) return error.UnevenExpertSplit;
                return .{ .from = rank * part, .to = (rank + 1) * part };
            }

            pub fn width(self: Cut) usize {
                return self.to - self.from;
            }
        };

        /// A rank's routed experts at --tp: `count / world` whole ones from `first`.
        pub const Experts = struct {
            first: usize,
            count: usize,

            pub fn init(total: usize, world: usize, rank: usize) !Experts {
                if (world == 0 or rank >= world or total == 0 or total % world != 0) return error.UnevenExpertSplit;
                return .{ .first = rank * (total / world), .count = total / world };
            }
        };

        pub const Owned = struct {
            up: cuda.DeviceBuffer,
            down: cuda.DeviceBuffer,
            up_scale: cuda.DeviceBuffer,
            down_scale: cuda.DeviceBuffer,
            width: usize,
            dims: usize,
            count: usize,
            /// The global id of the rank's first expert (0 at world 1); `count` experts from it are this rank's.
            first: usize = 0,
            /// NVFP4 with projection scales, FP6 E2M3 with per-32 UE8M0 scales, FP8 with block scales, or unscaled BF16.
            format: cuda.experts.Format = .nvfp4,
            /// Optional SiOQ v0.9 FWHT-128 activation rotation seeds (0 = unrotated).
            rot_up_seed: u64 = 0,
            rot_dn_seed: u64 = 0,

            pub fn free(self: *Owned) void {
                self.up.free();
                self.down.free();
                self.up_scale.free();
                self.down_scale.free();
                self.* = undefined;
            }

            pub fn view(self: *const Owned) cuda.experts.Layer {
                return .{ .format = self.format, .up = self.up.ptr, .down = self.down.ptr, .up_scale = self.up_scale.ptr, .down_scale = self.down_scale.ptr, .width = self.width, .dims = self.dims, .experts = self.count, .swiglu = self.format == .bf16 };
            }
        };

        /// Own only the selected rectangle; the exclusive loader store releases every borrowed plane before return.
        pub fn readPart(a: std.mem.Allocator, store: anytype, name: []const u8, cut: Cut, down: bool, dims: usize, full_width: usize) !slice.Linear {
            defer store.release();
            var buf: [512]u8 = undefined;
            const w = try store.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}));
            const n = if (down) dims else full_width;
            const k = if (down) full_width else dims;
            if (!w.is(.u8, &.{ n, k / 2 })) return error.UnexpectedTensor;
            var linear = try slice.read(store, a, name, .{ .from = if (down) 0 else cut.from, .to = if (down) dims else cut.to }, .{ .from = if (down) cut.from else 0, .to = if (down) cut.to else dims });
            errdefer linear.deinit(a);
            if (!std.math.isFinite(linear.global) or linear.global <= 0) return error.UnsupportedQuantization;
            return linear;
        }

        /// Fused BF16 gate/up and down matrices, split at whole expert boundaries.
        pub fn loadBf16(d: *const cuda.Driver, stream: cuda.Stream, store: *wt.Store, prefix: []const u8, world: usize, rank: usize) !Owned {
            const Pack = cuda.experts.Bf16Experts;
            const own = try Experts.init(wt.experts_n, world, rank);
            defer store.release();
            var name: [256]u8 = undefined;
            const gu = try store.get(try std.fmt.bufPrint(&name, "{s}.experts.gate_up_proj", .{prefix}));
            const dw = try store.get(try std.fmt.bufPrint(&name, "{s}.experts.down_proj", .{prefix}));
            if (!gu.is(.bf16, &.{ wt.experts_n, 2 * wt.moe_w, wt.dims }) or
                !dw.is(.bf16, &.{ wt.experts_n, wt.dims, wt.moe_w })) return error.UnexpectedTensor;
            const up_bytes = Pack.bytes(1, 2 * wt.moe_w, wt.dims);
            const down_bytes = Pack.bytes(1, wt.dims, wt.moe_w);

            var up = try cuda.DeviceBuffer.alloc(d, own.count * up_bytes);
            errdefer up.free();
            var down = try cuda.DeviceBuffer.alloc(d, own.count * down_bytes);
            errdefer down.free();
            const batch = @min(16, own.count);
            var stage = try cuda.DeviceBuffer.alloc(d, batch * @max(up_bytes, down_bytes));
            defer stage.free();
            var packer = try Pack.load(d, 1);
            defer packer.unload();
            errdefer cuda.completion.drain(d, stream, "BF16 expert repack did not drain");
            const matrices = .{
                .{ gu.bytes, up.ptr, up_bytes, 2 * wt.moe_w, wt.dims },
                .{ dw.bytes, down.ptr, down_bytes, wt.dims, wt.moe_w },
            };
            inline for (matrices) |m| {
                const source, const destination, const bytes, const n, const k = m;
                var from: usize = 0;
                while (from < own.count) {
                    const count = @min(batch, own.count - from);
                    const start = (own.first + from) * bytes;
                    try stage.upload(0, source[start..][0 .. count * bytes]);
                    try packer.pack(stream, stage.ptr, .{ .stride = n * k, .ld = k, .in_out = false }, destination + from * bytes, count, n, k);
                    try stream.synchronize();
                    from += count;
                }
            }
            const empty: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
            return .{ .up = up, .down = down, .up_scale = empty, .down_scale = empty, .width = wt.moe_w, .dims = wt.dims, .count = own.count, .first = own.first, .format = .bf16 };
        }

        /// Pack one expert at a time with BF16 activations (W4A16); input_scale is validated as metadata.
        pub fn load(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize) !Owned {
            return loadShape(a, d, store, prefix, world, rank, wt.dims, wt.moe_w, wt.experts_n);
        }

        fn tp2TensorShardEnabled() bool {
            if (std.c.getenv("TF_FLASHNEXT_TP2_MOE_SHARD")) |raw| {
                const s = std.mem.span(raw);
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
                if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
            }
            return cuda.kernels.built_sm != null and cuda.kernels.built_sm.? == 70;
        }

        pub fn loadShape(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, world: usize, rank: usize, dims: usize, full_width: usize, count: usize) !Owned {
            const tensor_shard = world == 2 and tp2TensorShardEnabled() and (full_width % (world * 32) == 0);
            const cut = if (tensor_shard) try Cut.init(full_width, world, rank) else try Cut.init(full_width, 1, 0);
            const own = if (tensor_shard) try Experts.init(count, 1, 0) else try Experts.init(count, world, rank);
            if (dims == 0 or dims % 32 != 0 or count == 0) return error.UnexpectedTensor;
            // F8_E4M3 and SiOQ FP6_E2M3 weights load in their own loops; U8 (NVFP4) goes on to the threaded or one-expert paths below
            const fmt = try formatOf(store, prefix, dims);
            const rot = try readRotSeeds(store, prefix);
            if (fmt == .fp8g) return fp8.load(a, d, store, prefix, world, dims, full_width, count);
            if (fmt == .e2m3) {
                var owned = try loadE2m3(a, d, store, prefix, dims, cut.width(), own.first, own.count);
                owned.rot_up_seed = rot[0];
                owned.rot_dn_seed = rot[1];
                return owned;
            }
            // pack this rank's routed experts on threads (cuda_modelopt_threads.zig) for both TP=1 and TP=2
            if (comptime @typeInfo(@TypeOf(store)).pointer.child == wt.Store) {
                const n = try threads.configured();
                if (n > 1) {
                    var owned = try threads.loadCutRange(a, d, store, prefix, dims, full_width, cut.from, cut.width(), own.first, own.count, n);
                    owned.rot_up_seed = rot[0];
                    owned.rot_dn_seed = rot[1];
                    return owned;
                }
            }
            const width = cut.width();
            const up_bytes = try packedBytes(width, dims, 2);
            const down_bytes = try packedBytes(dims, width, 1);
            const up_total = std.math.mul(usize, own.count, up_bytes) catch return error.UnexpectedTensor;
            const down_total = std.math.mul(usize, own.count, down_bytes) catch return error.UnexpectedTensor;
            const globals_count = std.math.mul(usize, own.count, 2) catch return error.UnexpectedTensor;
            var up = try cuda.DeviceBuffer.alloc(d, up_total);
            errdefer up.free();
            var down = try cuda.DeviceBuffer.alloc(d, down_total);
            errdefer down.free();
            const up_globals = try a.alloc(f32, globals_count);
            defer a.free(up_globals);
            const down_globals = try a.alloc(f32, own.count);
            defer a.free(down_globals);
            const packed_up = try a.alloc(u32, up_bytes / 4);
            defer a.free(packed_up);
            const packed_down = try a.alloc(u32, down_bytes / 4);
            defer a.free(packed_down);
            var buf: [512]u8 = undefined;
            for (0..own.count) |i| {
                const e = own.first + i;
                var gate = try readPart(a, store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_proj", .{ prefix, e }), cut, false, dims, full_width);
                defer gate.deinit(a);
                var value = try readPart(a, store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.up_proj", .{ prefix, e }), cut, false, dims, full_width);
                defer value.deinit(a);
                if (cuda.kernels.built_sm != null and cuda.kernels.built_sm.? == 70) {
                    ex.packGateUpQpn2(packed_up, .{ gate.codes, gate.scales }, .{ value.codes, value.scales }, width, dims);
                } else {
                    ex.packGateUp(packed_up, .{ gate.codes, gate.scales }, .{ value.codes, value.scales }, width, dims);
                }
                try up.upload(i * up_bytes, std.mem.sliceAsBytes(packed_up));
                up_globals[i * 2] = gate.global;
                up_globals[i * 2 + 1] = value.global;
                var output = try readPart(a, store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj", .{ prefix, e }), cut, true, dims, full_width);
                defer output.deinit(a);
                if (cuda.kernels.built_sm != null and cuda.kernels.built_sm.? == 70) {
                    ex.packOneQpn2(packed_down, output.codes, output.scales, dims, width);
                } else {
                    ex.packOne(packed_down, output.codes, output.scales, dims, width);
                }
                try down.upload(i * down_bytes, std.mem.sliceAsBytes(packed_down));
                down_globals[i] = output.global;
            }
            var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_globals));
            errdefer us.free();
            const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_globals));
            return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = own.count, .first = own.first, .rot_up_seed = rot[0], .rot_dn_seed = rot[1] };
        }

        /// Optional SiOQ v0.9 FWHT-128 rotation seeds stored as a 16-byte tensor `{prefix}.experts.sioq_rot_seeds`.
        fn readRotSeeds(store: anytype, prefix: []const u8) ![2]u64 {
            if (comptime !@hasDecl(std.meta.Child(@TypeOf(store)), "has")) return .{ 0, 0 };
            var buf: [512]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "{s}.experts.sioq_rot_seeds", .{prefix});
            if (!store.has(key)) return .{ 0, 0 };
            defer store.release();
            const t = try store.get(key);
            if (t.bytes.len != 16) return error.UnexpectedTensor;
            return .{
                std.mem.readInt(u64, t.bytes[0..8], .little),
                std.mem.readInt(u64, t.bytes[8..16], .little),
            };
        }

        /// Multi-threaded loader for SiOQ v0.9 row-major OCP FP6 E2M3 (6.25 bpw) routed experts.
        fn loadE2m3(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, dims: usize, width: usize, first: usize, count: usize) !Owned {
            const E2 = cuda.experts.E2M3Experts;
            const up_bytes = E2.bytes(1, width, dims, 2);
            const down_bytes = E2.bytes(1, dims, width, 1);
            const up_total = std.math.mul(usize, count, up_bytes) catch return error.UnexpectedTensor;
            const down_total = std.math.mul(usize, count, down_bytes) catch return error.UnexpectedTensor;
            const up_row_bytes = (dims / 4) * 3;
            const down_row_bytes = (width / 4) * 3;

            const View = struct {
                gc: []const u8,
                gs: []const u8,
                uc: []const u8,
                us: []const u8,
                dc: []const u8,
                ds: []const u8,
                g_split: bool,
                u_split: bool,
                d_split: bool,
            };
            const views = try a.alloc(View, count);
            defer a.free(views);
            defer store.release();

            var buf: [512]u8 = undefined;
            const hold_fn = comptime @hasDecl(std.meta.Child(@TypeOf(store)), "holdAhead");
            for (0..count) |i| {
                const e = first + i;
                const gw = if (hold_fn) try store.holdAhead(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_proj.weight", .{ prefix, e })) else try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_proj.weight", .{ prefix, e }));
                const gs = if (hold_fn) try store.holdAhead(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_proj.weight_scale", .{ prefix, e })) else try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_proj.weight_scale", .{ prefix, e }));
                const uw = if (hold_fn) try store.holdAhead(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.up_proj.weight", .{ prefix, e })) else try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.up_proj.weight", .{ prefix, e }));
                const us = if (hold_fn) try store.holdAhead(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.up_proj.weight_scale", .{ prefix, e })) else try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.up_proj.weight_scale", .{ prefix, e }));
                const dw = if (hold_fn) try store.holdAhead(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj.weight", .{ prefix, e })) else try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj.weight", .{ prefix, e }));
                const ds = if (hold_fn) try store.holdAhead(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj.weight_scale", .{ prefix, e })) else try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj.weight_scale", .{ prefix, e }));
                if (!gw.is(.u8, &.{ width, up_row_bytes }) or !gs.is(.u8, &.{ width, dims / 32 })) return error.UnexpectedTensor;
                if (!uw.is(.u8, &.{ width, up_row_bytes }) or !us.is(.u8, &.{ width, dims / 32 })) return error.UnexpectedTensor;
                if (!dw.is(.u8, &.{ dims, down_row_bytes }) or !ds.is(.u8, &.{ dims, width / 32 })) return error.UnexpectedTensor;
                views[i] = .{
                    .gc = gw.bytes,
                    .gs = gs.bytes,
                    .uc = uw.bytes,
                    .us = us.bytes,
                    .dc = dw.bytes,
                    .ds = ds.bytes,
                    .g_split = gw.fp6_split_4_2,
                    .u_split = uw.fp6_split_4_2,
                    .d_split = dw.fp6_split_4_2,
                };
            }

            var up = try cuda.DeviceBuffer.alloc(d, up_total);
            errdefer up.free();
            var down = try cuda.DeviceBuffer.alloc(d, down_total);
            errdefer down.free();

            const n_threads = @max(1, @min(try threads.configured(), count, 16));
            const Work = struct {
                views: []const View,
                up_out: []u32,
                down_out: []u32,
                up_words: usize,
                down_words: usize,
                width: usize,
                dims: usize,
                lo: usize,
                hi: usize,
                fn run(w: *@This()) void {
                    for (w.lo..w.hi) |i| {
                        const v = w.views[i];
                        if (v.g_split and v.u_split) {
                            E2.packGateUpSplit42(w.up_out[i * w.up_words ..][0..w.up_words], .{ v.gc, v.gs }, .{ v.uc, v.us }, w.width, w.dims);
                        } else {
                            E2.packGateUp(w.up_out[i * w.up_words ..][0..w.up_words], .{ v.gc, v.gs }, .{ v.uc, v.us }, w.width, w.dims);
                        }
                        if (v.d_split) {
                            E2.packOneSplit42(w.down_out[i * w.down_words ..][0..w.down_words], v.dc, v.ds, w.dims, w.width);
                        } else {
                            E2.packOne(w.down_out[i * w.down_words ..][0..w.down_words], v.dc, v.ds, w.dims, w.width);
                        }
                    }
                }
            };

            const has_pinned = comptime @hasDecl(std.meta.Child(@TypeOf(store)), "pinned");
            if (has_pinned) {
                // Chunked double-buffered pinned DMA overlapped with multi-threaded E2M3 packing (0 B residual, no 700 MiB heap churn).
                const one_bytes = up_bytes + down_bytes;
                const half_cap: usize = @max(one_bytes, 64 << 20);
                const chunk = @max(1, @min(count, half_cap / one_bytes));
                const slot_bytes = chunk * one_bytes;
                var copy_stream: cuda.abi.Stream = null;
                var ev: [2]cuda.abi.Event = .{ null, null };
                var async_ready = false;
                if (!@import("builtin").is_test and count > chunk) {
                    if (d.api.cuStreamCreate(&copy_stream, 1) == 0 and
                        d.api.cuEventCreate(&ev[0], 2) == 0 and d.api.cuEventCreate(&ev[1], 2) == 0)
                    {
                        async_ready = true;
                    }
                }
                defer {
                    if (copy_stream != null) {
                        _ = d.api.cuStreamSynchronize(copy_stream);
                        if (ev[0] != null) _ = d.api.cuEventDestroy_v2(ev[0]);
                        if (ev[1] != null) _ = d.api.cuEventDestroy_v2(ev[1]);
                        _ = d.api.cuStreamDestroy_v2(copy_stream);
                    } else {
                        if (ev[0] != null) _ = d.api.cuEventDestroy_v2(ev[0]);
                        if (ev[1] != null) _ = d.api.cuEventDestroy_v2(ev[1]);
                    }
                }
                const stage_all = try store.pinned(d, if (async_ready) 2 * slot_bytes else slot_bytes);
                var slot_busy: [2]bool = .{ false, false };
                var lo: usize = 0;
                var k: usize = 0;
                while (lo < count) : ({
                    lo += chunk;
                    k += 1;
                }) {
                    const m = @min(chunk, count - lo);
                    const slot = if (async_ready) (k & 1) else 0;
                    if (async_ready and slot_busy[slot]) {
                        try d.check(d.api.cuEventSynchronize(ev[slot]), "cuEventSynchronize pinned e2m3");
                        slot_busy[slot] = false;
                    }
                    const stage = stage_all[slot * slot_bytes ..][0 .. m * one_bytes];
                    const up_words: []u32 = @alignCast(std.mem.bytesAsSlice(u32, stage[0 .. m * up_bytes]));
                    const down_words: []u32 = @alignCast(std.mem.bytesAsSlice(u32, stage[m * up_bytes ..][0 .. m * down_bytes]));
                    const nt = @max(1, @min(n_threads, m));
                    const per = (m + nt - 1) / nt;
                    var works: [16]Work = undefined;
                    var handles: [16]?std.Thread = @splat(null);
                    for (0..nt) |t| {
                        works[t] = .{
                            .views = views[lo..][0..m],
                            .up_out = up_words,
                            .down_out = down_words,
                            .up_words = up_bytes / 4,
                            .down_words = down_bytes / 4,
                            .width = width,
                            .dims = dims,
                            .lo = @min(m, t * per),
                            .hi = @min(m, (t + 1) * per),
                        };
                        handles[t] = std.Thread.spawn(.{}, Work.run, .{&works[t]}) catch blk: {
                            works[t].run();
                            break :blk null;
                        };
                    }
                    for (handles[0..nt]) |h| if (h) |th| th.join();
                    if (async_ready) {
                        try d.check(d.api.cuMemcpyHtoDAsync_v2(try up.at(lo * up_bytes), stage.ptr, m * up_bytes, copy_stream), "cuMemcpyHtoDAsync pinned e2m3");
                        try d.check(d.api.cuMemcpyHtoDAsync_v2(try down.at(lo * down_bytes), stage.ptr + m * up_bytes, m * down_bytes, copy_stream), "cuMemcpyHtoDAsync pinned e2m3");
                        try d.check(d.api.cuEventRecord(ev[slot], copy_stream), "cuEventRecord pinned e2m3");
                        slot_busy[slot] = true;
                    } else {
                        try d.check(d.api.cuMemcpyHtoD_v2(try up.at(lo * up_bytes), stage.ptr, m * up_bytes), "cuMemcpyHtoD pinned e2m3");
                        try d.check(d.api.cuMemcpyHtoD_v2(try down.at(lo * down_bytes), stage.ptr + m * up_bytes, m * down_bytes), "cuMemcpyHtoD pinned e2m3");
                    }
                }
                if (async_ready) {
                    try d.check(d.api.cuStreamSynchronize(copy_stream), "cuStreamSynchronize pinned e2m3");
                }
            } else {
                const packed_up = try a.alloc(u32, up_total / 4);
                defer a.free(packed_up);
                const packed_down = try a.alloc(u32, down_total / 4);
                defer a.free(packed_down);
                var works: [16]Work = undefined;
                var handles: [16]?std.Thread = @splat(null);
                const per = (count + n_threads - 1) / n_threads;
                for (0..n_threads) |t| {
                    works[t] = .{
                        .views = views,
                        .up_out = packed_up,
                        .down_out = packed_down,
                        .up_words = up_bytes / 4,
                        .down_words = down_bytes / 4,
                        .width = width,
                        .dims = dims,
                        .lo = @min(count, t * per),
                        .hi = @min(count, (t + 1) * per),
                    };
                    handles[t] = std.Thread.spawn(.{}, Work.run, .{&works[t]}) catch blk: {
                        works[t].run();
                        break :blk null;
                    };
                }
                for (handles[0..n_threads]) |h| if (h) |th| th.join();
                try up.upload(0, std.mem.sliceAsBytes(packed_up));
                try down.upload(0, std.mem.sliceAsBytes(packed_down));
            }
            const empty: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
            return .{ .up = up, .down = down, .up_scale = empty, .down_scale = empty, .width = width, .dims = dims, .count = count, .first = first, .format = .e2m3 };
        }

        /// The layer's format from its first expert's gate weight dtype and shape; the loader's next release returns the borrow.
        fn formatOf(store: anytype, prefix: []const u8, dims: usize) !cuda.experts.Format {
            var buf: [512]u8 = undefined;
            const w = try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.0.gate_proj.weight", .{prefix}));
            errdefer store.release(); // a refused dtype returns the borrow here; the loaders return it otherwise
            return switch (w.dtype) {
                .u8 => if (w.rank == 2 and w.dim(1) == (dims / 4) * 3) .e2m3 else .nvfp4,
                .f8_e4m3 => .fp8g,
                else => error.UnsupportedQuantization,
            };
        }

        test "expert-parallel ranges give each rank whole experts and cover every expert once" {
            const a = try Experts.init(512, 2, 0);
            const b = try Experts.init(512, 2, 1);
            try std.testing.expectEqual(@as(usize, 0), a.first);
            try std.testing.expectEqual(a.count, b.first);
            try std.testing.expectEqual(@as(usize, 512), b.first + b.count);
            try std.testing.expectEqual(Experts{ .first = 0, .count = 512 }, try Experts.init(512, 1, 0));
            try std.testing.expectError(error.UnevenExpertSplit, Experts.init(512, 2, 2));
            try std.testing.expectError(error.UnevenExpertSplit, Experts.init(511, 2, 0));
        }

        test "intermediate-channel cuts cover the source once and preserve 32-input kernel groups" {
            const a = try Cut.init(640, 2, 0);
            const b = try Cut.init(640, 2, 1);
            try std.testing.expectEqual(@as(usize, 0), a.from);
            try std.testing.expectEqual(@as(usize, 320), a.to);
            try std.testing.expectEqual(a.to, b.from);
            try std.testing.expectEqual(@as(usize, 640), b.to);
            try std.testing.expectEqual(a.width(), b.width());
            try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 0, 0));
            try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 2, 2));
            try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 3, 0));
            try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 32, 0));
        }

        pub fn packedBytes(n: usize, k: usize, parts: usize) !usize {
            var size = std.math.mul(usize, n / ex.cols, k / 32) catch return error.UnexpectedTensor;
            for ([_]usize{ parts, ex.words, 4 }) |factor| size = std.math.mul(usize, size, factor) catch return error.UnexpectedTensor;
            return size;
        }

        test "expert packed extents reject overflow before device allocation" {
            try std.testing.expectEqual(ex.bytes(1, 320, 2560, 2), try packedBytes(320, 2560, 2));
            try std.testing.expectError(error.UnexpectedTensor, packedBytes(std.math.maxInt(usize), std.math.maxInt(usize), 2));
        }
    };
}
