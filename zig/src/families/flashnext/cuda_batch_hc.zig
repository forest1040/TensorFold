const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A layer's writeback with its read-out's normalize in one launch, and the native read-out.
        const std = @import("std");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const tiles = @import("cuda_tiles.zig").NS(S);

        const dims = wt.dims;
        const streams = wt.streams;
        const wide = wt.wide;
        const low = wt.low;
        const eps = wt.eps;
        const pss_n = (dims / 256) * streams;

        /// On by default (same bits either way); TF_FLASHNEXT_HC_FUSE=0: two launches.
        pub fn on() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_HC_FUSE", true) catch true;
        }

        /// Whether hc_w's read-out takes its normed rows from the writeback.
        pub fn fuses(pass: anytype, hc_w: wt.HcW, n: usize, keep: parts.HcKeep) bool {
            const min_rows: usize = if (dims == 2048) 1 else 64;
            return n >= min_rows and hc_w.down.isNative() and std.meta.eql(keep, parts.HcKeep{}) and (dims == 2560 or dims == 2048) and
                streams == 4 and pass.tri.writebackOwned() and pass.k.forms.hc_fuse and !promptFused(pass, hc_w, n);
        }

        /// Whether a prompt pass's rows take tiles.readoutFused.
        pub fn promptFused(pass: anytype, hc_w: wt.HcW, n: usize) bool {
            return pass.k.forms.readout_fused and pass.hooks.prompt and n >= tiles.fused_rows and tiles.nativeFused(hc_w);
        }

        /// The pass's pending writeback with hc_w's normalize in the same launch: the normed rows readoutNative reads.
        pub fn writebackNorm(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) !void {
            const s = pass.s;
            const dummy = s.dummy;
            const h = s.h + r0 * wide * 2;
            const pss = s.pss + r0 * pss_n * 4;
            const inj = s.inj + r0 * streams * 2;
            const norm = s.norm + r0 * wide * 2;
            const rs = pass.rows * dims;
            const scale = hc_w.scale.ptr;
            const use_sm70 = (dims == 2048 and streams == 4 and pass.k.native_lane.sm70_cublas != null);
            const norm_f16: u64 = if (use_sm70 and pass.k.native_lane.sm70_cublas.?.w6_f16 and r0 == 0 and n <= 32) pass.k.native_lane.sm70_cublas.?.f16Norm() else 0;
            if (pass.pending == null) {
                if (use_sm70) return pass.k.native_lane.sm70_cublas.?.runHcWbNorm(pass.stream, 0, h, h, pss, dummy, dummy, dummy, dummy, scale, norm, norm_f16, rs, eps, 1, 1, 1, n);
                return pass.tri.hcWritebackNorm(h, h, pss, dummy, dummy, dummy, dummy, scale, norm, eps, rs, n, dims, streams, 0, 1, 1, 1);
            }
            pass.pending = null;
            if (pass.pending_f32) {
                pass.pending_f32 = false;
                if (use_sm70) return pass.k.native_lane.sm70_cublas.?.runHcWbNorm(pass.stream, 4, h, h, pss, s.moe_f32 + r0 * dims * 4, inj, dummy, dummy, scale, norm, norm_f16, rs, eps, 1, 1, 1, n);
                return pass.tri.hcWritebackNorm(h, h, pss, s.moe_f32 + r0 * dims * 4, inj, dummy, dummy, scale, norm, eps, rs, n, dims, streams, 4, 1, 1, 1);
            }
            const y = s.y + r0 * s.slots * dims * 4;
            const wts = s.wts + r0 * s.slots * 4;
            if (use_sm70) return pass.k.native_lane.sm70_cublas.?.runHcWbNorm(pass.stream, 2, h, h, pss, dummy, inj, y, wts, scale, norm, norm_f16, rs, eps, s.slots - 1, s.slots, 1, n);
            try pass.tri.hcWritebackNorm(h, h, pss, dummy, inj, y, wts, scale, norm, eps, rs, n, dims, streams, 2, s.slots - 1, s.slots, 1);
        }

        /// Execute a multi-part NVFP4/mixed projection preserving each part's own weight_scale_2 without recalibration.
        pub fn laneParts(pass: anytype, x: u64, w: wt.Q4, out: u64, m: usize, sk: usize) !usize {
            return lanePartsF16(pass, x, 0, w, out, m, sk);
        }

        pub fn lanePartsF16(pass: anytype, x: u64, x_f16: u64, w: wt.Q4, out: u64, m: usize, sk: usize) !usize {
            const K = derefType(@TypeOf(pass.k));
            if (sk != 1 or w.parts_len == 0 or w.parts_len > w.parts.len) return error.UnexpectedTensor;
            var col_off: usize = 0;
            for (w.parts[0..w.parts_len]) |p| {
                if (m == 1) {
                    if (@hasDecl(K, "nativeMatmulF16") and x_f16 != 0) {
                        try pass.k.nativeMatmulF16(pass.stream, x, x_f16, w.k, 1, p.weight, out + col_off * 2, pass.s.native_part, .bf16);
                    } else {
                        try pass.k.nativeMatmul(pass.stream, x, w.k, 1, p.weight, out + col_off * 2, pass.s.native_part, .bf16);
                    }
                } else {
                    // s.y holds (cap + 1) * slots * dims * 4 bytes and is idle once writeback has run before readout.
                    if (p.weight.n * 2 > pass.s.slots * dims * 4) return error.UnexpectedTensor;
                    if (@hasDecl(K, "nativeMatmulF16") and x_f16 != 0) {
                        try pass.k.nativeMatmulF16(pass.stream, x, x_f16, w.k, m, p.weight, pass.s.y, pass.s.native_part, .bf16);
                    } else {
                        try pass.k.nativeMatmul(pass.stream, x, w.k, m, p.weight, pass.s.y, pass.s.native_part, .bf16);
                    }
                    try pass.copyCols(pass.s.y, p.weight.n, out + col_off * 2, w.n, p.weight.n, m);
                }
                col_off += p.weight.n;
            }
            return 1;
        }

        fn derefType(comptime T: type) type {
            return if (@typeInfo(T) == .pointer) @typeInfo(T).pointer.child else T;
        }

        fn hasSmallTiles(comptime K: type) bool {
            const T = derefType(K);
            return @hasField(T, "tiles") and @hasField(T, "native_lane");
        }

        /// Whether small-M MXFP8 up+mix can skip XSM: a layer readout, no loop, and every layer projection native.
        pub fn elideXsm(pass: anytype, hc_w: wt.HcW) bool {
            if (hc_w.has_inj != 1) return false; // an EXL3 expert kit says nothing of the readers
            const P = derefType(@TypeOf(pass));
            if (@hasField(P, "m")) {
                const M = derefType(@TypeOf(pass.m));
                if (@hasField(M, "loop") and pass.m.loop != null) return false;
                if (@hasField(M, "layers")) {
                    if (pass.m.layers.len == 0) return false;
                    for (pass.m.layers) |lw| if (!lw.proj.isNative()) return false;
                    return true;
                }
            }
            return false;
        }

        /// A native read-out over rows [r0, r0 + n) whose normed rows are in: down, act and gates, up, the mix.
        pub fn readoutNative(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) !void {
            return readoutNativeF16(pass, hc_w, r0, n, false);
        }

        pub fn readoutNativeF16(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize, norm_is_f16: bool) !void {
            const s = pass.s;
            const inj = s.inj + r0 * streams * 2;
            const norm = s.norm + r0 * wide * 2;
            const act = s.act + r0 * low * 2;
            const xs_act = s.xs_act + r0 * (low / 32) * 4;
            if (!hc_w.down.isNative() or !hc_w.up.isNative()) return error.UnexpectedTensor;
            if (n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor; // one slice within hc_part (hcPartRows)
            const K = derefType(@TypeOf(pass.k));
            const P = derefType(@TypeOf(pass));
            const sm70 = if (@hasField(K, "native_lane")) pass.k.native_lane.sm70_cublas else null;
            const norm_f16_ptr: u64 = if (sm70) |sc| (if (sc.w6_f16 and norm_is_f16 and r0 == 0 and n <= 32) sc.f16Norm() else 0) else 0;
            const inj_ptr = if (hc_w.has_inj == 1) inj else act;
            const down_native = if (!hc_w.down.isSplitParts()) hc_w.down.native else null;
            const up_native = hc_w.up.native;
            var act_f16_ptr: u64 = 0;
            var small_down_done = false;
            if (comptime hasSmallTiles(@TypeOf(pass.k))) {
                if (sm70 == null and down_native != null and up_native != null and tiles.smallMxfp8DownEligible(down_native.?, n, hc_w.n_down, hc_w.has_inj, s.hc_part_bytes)) {
                    try tiles.downActSmallMxfp8(pass.k.tiles.hcn_down_act_2w_sk8, pass.k.native_lane.pdl, pass.stream, norm, down_native.?, s.hc_part, pass.k.tiles.hc_cnt.ptr, act, inj_ptr, n, hc_w.has_inj);
                    small_down_done = true;
                }
            }
            if (!small_down_done) {
                if (hc_w.down.isSplitParts()) {
                    try downSplitParts(pass, hc_w, norm, norm_f16_ptr, n);
                } else {
                    if (@hasDecl(K, "projectionMatmulF16") and norm_f16_ptr != 0) {
                        try pass.k.projectionMatmulF16(pass.stream, norm, norm_f16_ptr, wide, n, hc_w.down, s.hc_part, s.native_part, .f32);
                    } else {
                        try pass.k.projectionMatmul(pass.stream, norm, wide, n, hc_w.down, s.hc_part, s.native_part, .f32);
                    }
                }
                if (sm70) |sc| {
                    if (sc.w6_f16 and dims == 2048 and streams == 4 and low <= 384 and (low % 32) == 0 and r0 == 0 and n <= 32) {
                        act_f16_ptr = sc.f16Act();
                        try sc.runHcReduceActF16(pass.stream, s.hc_part, act, act_f16_ptr, xs_act, inj_ptr, n, streams, low, hc_w.has_inj, hc_w.n_down);
                    } else {
                        try pass.tri.hcReduceAct(s.hc_part, act, xs_act, inj_ptr, 1, n, streams, low, hc_w.n_down, hc_w.has_inj);
                    }
                } else {
                    try pass.tri.hcReduceAct(s.hc_part, act, xs_act, inj_ptr, 1, n, streams, low, hc_w.n_down, hc_w.has_inj);
                }
            }
            if (comptime hasSmallTiles(@TypeOf(pass.k))) {
                if (sm70 == null and up_native != null and tiles.smallMxfp8UpEligible(up_native.?, n)) {
                    if (@hasField(P, "mixed_f16")) pass.mixed_f16 = false;
                    if (elideXsm(pass, hc_w)) {
                        return tiles.upMixSmallMxfp8N16(pass.k.tiles.hcn_up_mix_dec16_k4_n16, pass.k.native_lane.pdl, pass.stream, act, up_native.?, norm, s.mixed + r0 * dims * 2, n);
                    }
                    return tiles.upMixSmallMxfp8(pass.k.tiles.hcn_up_mix_dec16_k4, pass.k.native_lane.pdl, pass.stream, act, up_native.?, norm, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, n);
                }
            }
            if (@hasDecl(K, "projectionMatmulF16") and act_f16_ptr != 0) {
                try pass.k.projectionMatmulF16(pass.stream, act, act_f16_ptr, low, n, hc_w.up, s.hc_up, s.native_part, .bf16);
            } else {
                try pass.k.projectionMatmul(pass.stream, act, low, n, hc_w.up, s.hc_up, s.native_part, .bf16);
            }
            if (sm70) |sc| {
                if (dims == 2048 and streams == 4) {
                    const emit_f16 = (sc.w6_f16 and r0 == 0 and n <= 32);
                    try sc.runHcDenseMix8(pass.stream, s.hc_up, norm, s.mixed + r0 * dims * 2, if (emit_f16) sc.f16Mixed() else 0, s.xsm + r0 * (dims / 32) * 4, n);
                    if (@hasField(P, "mixed_f16")) pass.mixed_f16 = emit_f16;
                    return;
                }
            }
            try pass.tri.hcDenseMix(s.hc_up, norm, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, n, dims, streams);
            if (@hasField(P, "mixed_f16")) pass.mixed_f16 = false;
        }

        fn downSplitParts(pass: anytype, hc_w: wt.HcW, norm: u64, norm_f16_ptr: u64, n: usize) !void {
            const s = pass.s;
            const K = derefType(@TypeOf(pass.k));
            if (hc_w.down.parts_len == 0 or hc_w.down.parts_len > hc_w.down.parts.len) return error.UnexpectedTensor;
            var col_off: usize = 0;
            for (hc_w.down.parts[0..hc_w.down.parts_len]) |p| {
                if (n == 1) {
                    if (@hasDecl(K, "nativeMatmulF16") and norm_f16_ptr != 0) {
                        try pass.k.nativeMatmulF16(pass.stream, norm, norm_f16_ptr, wide, 1, p.weight, s.hc_part + col_off * 4, s.native_part, .f32);
                    } else {
                        try pass.k.nativeMatmul(pass.stream, norm, wide, 1, p.weight, s.hc_part + col_off * 4, s.native_part, .f32);
                    }
                } else {
                    // s.hc_up (cap * wide * 2 bytes) is idle until hc_w.up; copyCols copies 16-bit units.
                    if (p.weight.n * 4 > wide * 2) return error.UnexpectedTensor;
                    if (@hasDecl(K, "nativeMatmulF16") and norm_f16_ptr != 0) {
                        try pass.k.nativeMatmulF16(pass.stream, norm, norm_f16_ptr, wide, n, p.weight, s.hc_up, s.native_part, .f32);
                    } else {
                        try pass.k.nativeMatmul(pass.stream, norm, wide, n, p.weight, s.hc_up, s.native_part, .f32);
                    }
                    try pass.copyCols(s.hc_up, p.weight.n * 2, s.hc_part + col_off * 4, hc_w.n_down * 2, p.weight.n * 2, n);
                }
                col_off += p.weight.n;
            }
        }

        test "fused read-out: on takes the tiles from 768 rows and 0 keeps the five launches" {
            const cuda = @import("cuda");
            const zero: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 };
            const hc_w: wt.HcW = .{
                .scale = zero,
                .down = .{ .w = zero, .s = zero, .b = zero, .n = low, .k = wide, .native = cuda.modelopt.bf16Weight(0, low, wide) },
                .up = .{ .w = zero, .s = zero, .b = zero, .n = wide, .k = low, .native = cuda.modelopt.bf16Weight(0, wide, low) },
                .n_down = low,
                .has_inj = 0,
            };
            const Pass = struct {
                k: struct { forms: struct { readout_fused: bool } },
                hooks: struct { prompt: bool },
            };
            const enabled = Pass{ .k = .{ .forms = .{ .readout_fused = true } }, .hooks = .{ .prompt = true } };
            const disabled = Pass{ .k = .{ .forms = .{ .readout_fused = false } }, .hooks = .{ .prompt = true } };
            const decode = Pass{ .k = .{ .forms = .{ .readout_fused = true } }, .hooks = .{ .prompt = false } };
            try std.testing.expect(promptFused(enabled, hc_w, tiles.fused_rows));
            try std.testing.expect(promptFused(enabled, hc_w, 3072));
            try std.testing.expect(!promptFused(disabled, hc_w, 3072));
            try std.testing.expect(!promptFused(enabled, hc_w, tiles.fused_rows - 1));
            try std.testing.expect(!promptFused(decode, hc_w, 3072));
        }

        test "multi-part NVFP4 projections execute each part with its own global scale on decode and batched passes" {
            const cuda = @import("cuda");
            const Call = struct { kind: enum { mm, copy }, scale: f32 = 0, out: u64 = 0, dst: u64 = 0, sp: usize = 0, dp: usize = 0, w: usize = 0, rows: usize = 0 };
            const FakeK = struct {
                log: *[16]Call,
                n: *usize,
                pub fn nativeMatmul(self: @This(), _: u8, _: u64, _: usize, rows: usize, wt_: cuda.qmmf.Weight, dst: u64, _: u64, _: cuda.qmmf.Out) !void {
                    self.log[self.n.*] = .{ .kind = .mm, .scale = wt_.scale, .out = dst, .w = wt_.n, .rows = rows };
                    self.n.* += 1;
                }
                pub fn projectionMatmul(self: @This(), stream: u8, x: u64, k: usize, rows: usize, proj: wt.Q4, dst: u64, part: u64, out_kind: cuda.qmmf.Out) !void {
                    const native = proj.native orelse return error.UnexpectedTensor;
                    try self.nativeMatmul(stream, x, k, rows, native, dst, part, out_kind);
                }
            };
            const FakeTri = struct {
                pub fn hcReduceAct(_: @This(), _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize, _: usize) !void {}
                pub fn hcDenseMix(_: @This(), _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize) !void {}
            };
            const FakePass = struct {
                k: FakeK,
                tri: FakeTri = .{},
                stream: u8 = 0,
                s: parts.Scratch,
                log: *[16]Call,
                n: *usize,
                pub fn copyCols(self: *@This(), _: u64, sp: usize, dst: u64, dp: usize, w: usize, rows: usize) !void {
                    self.log[self.n.*] = .{ .kind = .copy, .dst = dst, .sp = sp, .dp = dp, .w = w, .rows = rows };
                    self.n.* += 1;
                }
            };
            var log: [16]Call = undefined;
            var count: usize = 0;
            var s: parts.Scratch = .{ .cap = 8, .slots = wt.slots, .hc_part_bytes = 64 * 1024 };
            s.y = 0x5000;
            s.hc_part = 0x6000;
            s.hc_up = 0x7000;
            var pass: FakePass = .{ .k = .{ .log = &log, .n = &count }, .s = s, .log = &log, .n = &count };
            const zero: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 };
            var proj: wt.Q4 = .{ .w = zero, .s = zero, .b = zero, .n = 324, .k = wide, .native = .{ .mode = .fp4, .codes = 0, .scales = 0, .n = 0, .k = wide, .npad = 0 }, .parts_len = 2 };
            proj.parts[0] = .{ .w = zero, .s = zero, .weight = cuda.nvfp4.weight(1, 2, 0.25, 320, wide) };
            proj.parts[1] = .{ .w = zero, .s = zero, .weight = cuda.nvfp4.weight(3, 4, 0.5, 4, wide) };
            // laneParts m=1 writes directly at BF16 column offsets; m=4 stages through s.y + copyCols.
            try std.testing.expectEqual(@as(usize, 1), try laneParts(&pass, 0x100, proj, 0x2000, 1, 1));
            try std.testing.expectEqual(@as(usize, 2), count);
            try std.testing.expectEqual(@as(f32, 0.25), log[0].scale);
            try std.testing.expectEqual(@as(u64, 0x2000), log[0].out);
            try std.testing.expectEqual(@as(f32, 0.5), log[1].scale);
            try std.testing.expectEqual(@as(u64, 0x2000 + 320 * 2), log[1].out);
            count = 0;
            try std.testing.expectEqual(@as(usize, 1), try laneParts(&pass, 0x100, proj, 0x2000, 4, 1));
            try std.testing.expectEqual(@as(usize, 4), count);
            try std.testing.expectEqual(@as(u64, 0x5000), log[0].out);
            try std.testing.expectEqual(@as(u64, 0x2000), log[1].dst);
            try std.testing.expectEqual(@as(usize, 320), log[1].w);
            try std.testing.expectEqual(@as(usize, 324), log[1].dp);
            try std.testing.expectEqual(@as(u64, 0x2000 + 320 * 2), log[3].dst);
            try std.testing.expectEqual(@as(usize, 4), log[3].w);
            // readoutNative n=1 writes FP32 to hc_part; n=4 stages via hc_up + 16-bit copyCols (2x width).
            const hc_w: wt.HcW = .{ .scale = zero, .down = proj, .up = .{ .w = zero, .s = zero, .b = zero, .n = wide, .k = low, .native = cuda.nvfp4.weight(5, 6, 0.75, wide, low) }, .n_down = 324, .has_inj = 1 };
            count = 0;
            try readoutNative(&pass, hc_w, 0, 1);
            try std.testing.expectEqual(@as(usize, 3), count);
            try std.testing.expectEqual(@as(f32, 0.25), log[0].scale);
            try std.testing.expectEqual(@as(u64, 0x6000), log[0].out);
            try std.testing.expectEqual(@as(f32, 0.5), log[1].scale);
            try std.testing.expectEqual(@as(u64, 0x6000 + 320 * 4), log[1].out);
            try std.testing.expectEqual(@as(f32, 0.75), log[2].scale);
            count = 0;
            try readoutNative(&pass, hc_w, 0, 4);
            try std.testing.expectEqual(@as(usize, 5), count);
            try std.testing.expectEqual(@as(u64, 0x7000), log[0].out);
            try std.testing.expectEqual(@as(u64, 0x6000), log[1].dst);
            try std.testing.expectEqual(@as(usize, 640), log[1].w);
            try std.testing.expectEqual(@as(usize, 648), log[1].dp);
            try std.testing.expectEqual(@as(u64, 0x6000 + 320 * 4), log[3].dst);
            try std.testing.expectEqual(@as(usize, 8), log[3].w);
        }

        test "fused read-out: small-M MXFP8 up+mix elides XSM only when every layer projection is native, EXL3 kit or not" {
            const cuda = @import("cuda");
            const zero: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 };
            const nat_q4: wt.Q4 = .{ .w = zero, .s = zero, .b = zero, .n = dims, .k = dims, .native = cuda.mxfp8.weight(0, 0, dims, dims) };
            const q4_only: wt.Q4 = .{ .w = zero, .s = zero, .b = zero, .n = dims, .k = dims };
            const layer_hc: wt.HcW = .{ .scale = zero, .down = nat_q4, .up = nat_q4, .n_down = low + streams, .has_inj = 1 };
            const mixer_hc: wt.HcW = .{ .scale = zero, .down = nat_q4, .up = nat_q4, .n_down = low, .has_inj = 0 };
            const Layer = struct { proj: wt.Q4 };
            const Model = struct { layers: []const Layer, loop: ?u8 = null };
            const K = struct { exl3: ?u8 = null };
            const Pass = struct { k: K, m: Model };
            const nat_layers = [_]Layer{.{ .proj = nat_q4 }};
            const mix_layers = [_]Layer{ .{ .proj = nat_q4 }, .{ .proj = q4_only } };
            var p_exl3: Pass = .{ .k = .{ .exl3 = 1 }, .m = .{ .layers = &mix_layers } };
            var p_exl3_nat: Pass = .{ .k = .{ .exl3 = 1 }, .m = .{ .layers = &nat_layers } };
            var p_exl3_loop: Pass = .{ .k = .{ .exl3 = 1 }, .m = .{ .layers = &nat_layers, .loop = 1 } };
            var p_nat: Pass = .{ .k = .{}, .m = .{ .layers = &nat_layers } };
            var p_q4: Pass = .{ .k = .{}, .m = .{ .layers = &mix_layers } };
            var p_loop: Pass = .{ .k = .{}, .m = .{ .layers = &nat_layers, .loop = 1 } };
            try std.testing.expect(!elideXsm(&p_exl3, layer_hc)); // a non-native projection still reads xsm
            try std.testing.expect(!elideXsm(&p_exl3, mixer_hc));
            try std.testing.expect(elideXsm(&p_exl3_nat, layer_hc));
            try std.testing.expect(!elideXsm(&p_exl3_loop, layer_hc));
            try std.testing.expect(elideXsm(&p_nat, layer_hc));
            try std.testing.expect(!elideXsm(&p_nat, mixer_hc));
            try std.testing.expect(!elideXsm(&p_q4, layer_hc));
            try std.testing.expect(!elideXsm(&p_loop, layer_hc));
        }
    };
}
