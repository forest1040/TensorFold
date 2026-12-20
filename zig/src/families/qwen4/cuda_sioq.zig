//! Unified pure-`.sioq` (`SIOQ0001 v0.9.8`) CUDA loader and dispatcher for Qwen4-35B-A3B:
//!   - `sm_121a` (`layout_abi = 3`, `4 KiB` align): `Qwen4-35B-A3B-SiOQ-4.9bpw-sm12x`
//!     (`NVFP4` per-expert `ws2` + optional `ReSET nvfp4r` + `HI6_LUT64` + uniform `HI6` + `BF16`).
//!   - `sm_70` V100 (`layout_abi = 6`, `4 KiB` align, `HMMA.884`): `Qwen4-35B-A3B-SiOQ-4.6bpw-sm70`
//!     (`HSQ4_GAUSS_G16` + `HI6_LUT64` + uniform `HI6` + `BF16`; `19.05 GiB` fits 1x 32 GiB V100).
//!
//! Reuses `sioq_reader.Store`'s existing read-only shard mmaps (zero duplicate mmap).
//! Stages weights into device VRAM in <= 64 MiB chunks for discrete GPUs (e.g. V100 PCIe).

const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const routing = @import("cuda_experts.zig");
const sf_moe = @import("cuda_safetensors_experts.zig");
const sioq_reader = @import("sioq_reader.zig");
const sioq_gpu = @import("sioq_gpu.zig");

pub const chunk_bytes: usize = 64 * 1024 * 1024;
pub const moe_tile: usize = sf_moe.tile;

pub fn targetForCapability(sm: u32) !sioq_gpu.Target {
    if (sm == 70) return .sm70;
    if (sm >= 80) return .sm12x;
    return error.UnsupportedCudaArch;
}

/// Exact match to `sioq_gen_signs` (`metal_sioq_hi.zig:fillSplitMixSignsF32`):
/// 1 SplitMix64 word per 64 signs, bit 1 -> +1.0f, bit 0 -> -1.0f.
fn fillSplitMixSignsF32(seed: u64, out: []f32) void {
    var st: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) {
            st +%= 0x9E3779B97F4A7C15;
            var x: u64 = st;
            x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
            x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
            bits = x ^ (x >> 31);
        }
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1.0 else -1.0;
    }
}

fn readScalarF32Le(bytes: []const u8, off: usize, name: []const u8, p: *cfg.Problem) !f32 {
    if (off + 4 > bytes.len) return p.reject(name);
    const v: f32 = @bitCast(std.mem.readInt(u32, bytes[off..][0..4], .little));
    if (!std.math.isFinite(v) or v <= 0) return p.reject(name);
    return v;
}

pub fn Runtime(comptime C: type) type {
    return struct {
        const Self = @This();

        const TensorBuf = struct {
            desc: sioq_gpu.Desc,
            data: C.DeviceBuffer,
            scales: C.DeviceBuffer,
            aux: ?C.DeviceBuffer = null,
            sign_ptr: u64 = 0,

            fn deinit(self: *TensorBuf) void {
                if (self.aux) |*b| b.free();
                self.scales.free();
                self.data.free();
                self.* = undefined;
            }
        };

        const DenseKernels = union(enum) {
            sm12x: C.sioq_hi6_lut64.Kernels,
            sm70: C.sioq_hi6_lut64.Sm70Kernels,

            fn unload(self: *DenseKernels) void {
                switch (self.*) {
                    .sm12x => |*k| k.unload(),
                    .sm70 => |*k| k.unload(),
                }
            }
        };

        const Nvfp4Layer = struct {
            up: C.DeviceBuffer,
            down: C.DeviceBuffer,
            up_scale: C.DeviceBuffer,
            down_scale: C.DeviceBuffer,
            view: C.experts.Layer,

            fn deinit(self: *Nvfp4Layer) void {
                self.down_scale.free();
                self.up_scale.free();
                self.down.free();
                self.up.free();
                self.* = undefined;
            }
        };

        const Nvfp4Moe = struct {
            a: std.mem.Allocator,
            router_mod: C.Module,
            router: C.grouped.Router,
            kernels: C.experts.Nvfp4Experts,
            plan_buf: C.DeviceBuffer,
            plan: C.grouped.Plan,
            route_fn: C.Function,
            mix_fn: C.Function,
            layers: []Nvfp4Layer,
            max_rows: usize,
            experts: usize,
            hidden: usize,
            intermediate: usize,

            fn deinit(self: *Nvfp4Moe) void {
                for (self.layers) |*l| l.deinit();
                self.a.free(self.layers);
                self.plan_buf.free();
                self.kernels.unload();
                self.router_mod.unload();
                self.* = undefined;
            }
        };

        const SignKey = struct { seed: u64, cols: u32 };

        const Hsq4Layer = struct {
            gu_desc: sioq_gpu.Desc,
            gu_codes: u64,
            gu_super: u64,
            gu_sub: u64,
            gu_sign_ptr: u64,
            dn_desc: sioq_gpu.Desc,
            dn_codes: u64,
            dn_super: u64,
            dn_sub: u64,
            dn_sign_ptr: u64,
        };

        const Hsq4Moe = struct {
            route_fn: C.Function,
            mix_fn: C.Function,
            layers: []Hsq4Layer,
            signs_buf: ?C.DeviceBuffer = null,
            experts: usize,
            hidden: usize,
            intermediate: usize,
        };

        a: std.mem.Allocator,
        driver: *const C.Driver,
        target: sioq_gpu.Target,
        stats: sioq_gpu.ManifestStats,
        dense_kernels: DenseKernels,
        hsq4_kernels: ?C.sioq_hi6_lut64.Hsq4Kernels = null,
        dense_list: std.ArrayList(*TensorBuf) = .empty,
        dense_by_id: []?*TensorBuf = &.{},
        dense: std.StringHashMapUnmanaged(*TensorBuf) = .empty,
        moe: std.StringHashMapUnmanaged(TensorBuf) = .empty,
        owned_keys: std.ArrayList([]u8) = .empty,
        signs_buf: ?C.DeviceBuffer = null,
        act_i8: ?C.DeviceBuffer = null,
        act_scales: ?C.DeviceBuffer = null,
        act_scales_row: ?C.DeviceBuffer = null,
        out_f32: ?C.DeviceBuffer = null,
        act_i8_cap: usize = 0,
        act_scales_cap: usize = 0,
        act_scales_row_cap: usize = 0,
        out_f32_cap: usize = 0,
        nvfp4_moe: ?Nvfp4Moe = null,
        hsq4_moe: ?Hsq4Moe = null,
        reset_nvfp4: bool = false,

        pub fn matches(io: std.Io, dir: []const u8) bool {
            return sioq_reader.hasPureSioq(io, dir);
        }

        pub fn planBytes(store: *const sioq_reader.Store, sm: u32, p: *cfg.Problem) !usize {
            const target = targetForCapability(sm) catch return p.reject("CUDA SM unsupported for Qwen4 SiOQ");
            const stats = try sioq_gpu.admitStore(store, target, p);
            if (target == .sm70 and !stats.single_v100_fits) {
                return p.reject("Qwen4 SiOQ exceeds single 32 GiB V100 headroom");
            }
            const overhead: u64 = 64 * 1024 * 1024;
            const total = std.math.add(u64, stats.total_bytes, overhead) catch return error.Qwen4WeightsDoNotFit;
            return std.math.cast(usize, total) orelse error.Qwen4WeightsDoNotFit;
        }

        fn uploadChunked(driver: *const C.Driver, src: []const u8) !C.DeviceBuffer {
            var buf = try C.DeviceBuffer.alloc(driver, src.len);
            errdefer buf.free();
            var off: usize = 0;
            while (off < src.len) {
                const n = @min(chunk_bytes, src.len - off);
                try buf.upload(off, src[off..][0..n]);
                off += n;
            }
            return buf;
        }

        fn uploadDesc(driver: *const C.Driver, store: *const sioq_reader.Store, d: sioq_gpu.Desc) !TensorBuf {
            const slices = try sioq_gpu.resolveSlices(store, d);
            var data = try uploadChunked(driver, slices.data);
            errdefer data.free();
            var scales = try uploadChunked(driver, slices.scales);
            errdefer scales.free();
            const aux: ?C.DeviceBuffer = if (slices.aux.len > 0) try uploadChunked(driver, slices.aux) else null;
            return .{ .desc = d, .data = data, .scales = scales, .aux = aux };
        }

        fn ensureScratch(self: *Self, stream: C.Stream, m: usize, k: usize) !void {
            const nb = k / 128;
            const need_i8 = try std.math.mul(usize, m, k);
            const need_sc = try std.math.mul(usize, m, nb);
            if (need_i8 > self.act_i8_cap) {
                try stream.synchronize();
                var nb_buf = try C.DeviceBuffer.alloc(self.driver, need_i8);
                errdefer nb_buf.free();
                if (self.act_i8) |*old| old.free();
                self.act_i8 = nb_buf;
                self.act_i8_cap = need_i8;
            }
            if (need_sc > self.act_scales_cap) {
                try stream.synchronize();
                var ns_buf = try C.DeviceBuffer.alloc(self.driver, need_sc * @sizeOf(f32));
                errdefer ns_buf.free();
                if (self.act_scales) |*old| old.free();
                self.act_scales = ns_buf;
                self.act_scales_cap = need_sc;
            }
            if (m > self.act_scales_row_cap) {
                try stream.synchronize();
                var nr_buf = try C.DeviceBuffer.alloc(self.driver, m * @sizeOf(f32));
                errdefer nr_buf.free();
                if (self.act_scales_row) |*old| old.free();
                self.act_scales_row = nr_buf;
                self.act_scales_row_cap = m;
            }
        }

        fn ensureOutF32(self: *Self, stream: C.Stream, elems: usize) !void {
            if (elems > self.out_f32_cap) {
                try stream.synchronize();
                var ob = try C.DeviceBuffer.alloc(self.driver, elems * @sizeOf(f32));
                errdefer ob.free();
                if (self.out_f32) |*old| old.free();
                self.out_f32 = ob;
                self.out_f32_cap = elems;
            }
        }

        fn loadNvfp4Moe(
            a: std.mem.Allocator,
            g: anytype,
            sms: usize,
            store: *const sioq_reader.Store,
            idx: *const sioq_gpu.Index,
            rows: usize,
            p: *cfg.Problem,
        ) !Nvfp4Moe {
            const c = g.c;
            try moe.geometry(c);
            const driver = g.backend.driver;
            const stream = g.backend.stream;

            var router_mod = try C.Module.load(driver, C.kernels.experts);
            errdefer router_mod.unload();
            const router = try C.grouped.Router.resolve(router_mod);

            var kernels = try C.experts.Nvfp4Experts.load(driver, sms);
            errdefer kernels.unload();

            const pl = try sf_moe.planLayout(rows, c.experts, C.grouped.small);
            var plan_buf = try C.DeviceBuffer.alloc(driver, pl.total);
            errdefer plan_buf.free();
            const plan: C.grouped.Plan = .{
                .members = try plan_buf.at(pl.members),
                .items = try plan_buf.at(pl.items),
                .counts = try plan_buf.at(pl.counts),
                .rank = if (pl.wide) try plan_buf.at(pl.rank) else 0,
                .hist = if (pl.wide) try plan_buf.at(pl.hist) else 0,
            };

            const E = c.experts;
            const H = c.hidden;
            const I = c.intermediate;
            const up_layer_bytes = try std.math.mul(usize, try std.math.mul(usize, E, (I / 32) * (H / 32)), 2 * 144 * 4);
            const dn_layer_bytes = try std.math.mul(usize, try std.math.mul(usize, E, (H / 32) * (I / 32)), 144 * 4);
            const up_one = up_layer_bytes / E;
            const dn_one = dn_layer_bytes / E;

            const batch = @min(@as(usize, 32), E);
            const codes_one = I * (H / 2);
            const scales_one = I * (H / 16);

            var packer = try C.modelopt.Packer.load(driver);
            defer packer.unload();
            var dev_codes = try C.DeviceBuffer.alloc(driver, batch * codes_one);
            defer dev_codes.free();
            var dev_scales = try C.DeviceBuffer.alloc(driver, batch * scales_one);
            defer dev_scales.free();
            errdefer stream.synchronize() catch {};
            const host_codes = try a.alloc(u8, batch * codes_one);
            defer a.free(host_codes);
            const host_scales = try a.alloc(u8, batch * scales_one);
            defer a.free(host_scales);
            const up_scales = try a.alloc(f32, E * 2);
            defer a.free(up_scales);
            const dn_scales = try a.alloc(f32, E);
            defer a.free(dn_scales);

            const layers = try a.alloc(Nvfp4Layer, c.layers);
            errdefer a.free(layers);
            var loaded: usize = 0;
            errdefer {
                stream.synchronize() catch {};
                for (layers[0..loaded]) |*l| l.deinit();
            }

            const gu_rpe = 2 * I;
            const gu_code_exp = gu_rpe * (H / 2);
            const gu_scale_exp = gu_rpe * (H / 16);
            const gu_code_half = I * (H / 2);
            const gu_scale_half = I * (H / 16);
            const dn_code_exp = H * (I / 2);
            const dn_scale_exp = H * (I / 16);

            var name_buf: [256]u8 = undefined;
            for (layers, 0..) |*slot, layer| {
                const gu_key = try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.gate_up_proj", .{layer});
                const gu_d = idx.moe_by_stem.get(gu_key) orelse return p.reject(gu_key);
                if (!gu_d.isNvfp4() or gu_d.num_experts != E or gu_d.cols != H or gu_d.rows != E * gu_rpe) return p.reject(gu_key);
                const gu_s = try sioq_gpu.resolveSlices(store, gu_d);

                const dn_key = try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.down_proj", .{layer});
                const dn_d = idx.moe_by_stem.get(dn_key) orelse return p.reject(dn_key);
                if (!dn_d.isNvfp4() or dn_d.num_experts != E or dn_d.cols != I or dn_d.rows != E * H) return p.reject(dn_key);
                const dn_s = try sioq_gpu.resolveSlices(store, dn_d);

                const gu_has_aux = gu_s.aux.len >= E * 4;
                const gu_ws2 = if (gu_has_aux) gu_s.aux else gu_s.scales;
                const gu_e4m3 = if (gu_has_aux) gu_s.scales else gu_s.scales[E * 4 ..];
                if (gu_e4m3.len < E * gu_scale_exp or gu_s.data.len < E * gu_code_exp) return p.reject(gu_key);

                const dn_has_aux = dn_s.aux.len >= E * 4;
                const dn_ws2 = if (dn_has_aux) dn_s.aux else dn_s.scales;
                const dn_e4m3 = if (dn_has_aux) dn_s.scales else dn_s.scales[E * 4 ..];
                if (dn_e4m3.len < E * dn_scale_exp or dn_s.data.len < E * dn_code_exp) return p.reject(dn_key);

                for (0..E) |ei| {
                    const gws = try readScalarF32Le(gu_ws2, ei * 4, gu_key, p);
                    up_scales[ei * 2 + 0] = gws;
                    up_scales[ei * 2 + 1] = gws;
                    dn_scales[ei] = try readScalarF32Le(dn_ws2, ei * 4, dn_key, p);
                }

                var up = try C.DeviceBuffer.alloc(driver, up_layer_bytes);
                errdefer {
                    stream.synchronize() catch {};
                    up.free();
                }
                var down = try C.DeviceBuffer.alloc(driver, dn_layer_bytes);
                errdefer {
                    stream.synchronize() catch {};
                    down.free();
                }

                var from: usize = 0;
                while (from < E) {
                    const count = @min(batch, E - from);
                    inline for (0..2) |m| {
                        for (0..count) |i| {
                            const ei = from + i;
                            const c_src = ei * gu_code_exp + m * gu_code_half;
                            const s_src = ei * gu_scale_exp + m * gu_scale_half;
                            @memcpy(host_codes[i * codes_one ..][0..codes_one], gu_s.data[c_src..][0..codes_one]);
                            @memcpy(host_scales[i * scales_one ..][0..scales_one], gu_e4m3[s_src..][0..scales_one]);
                        }
                        try dev_codes.upload(0, host_codes[0 .. count * codes_one]);
                        try dev_scales.upload(0, host_scales[0 .. count * scales_one]);
                        try packer.fp4Experts(stream, dev_codes.ptr, dev_scales.ptr, try up.at(from * up_one), count, I, H, 0, H, 2, m);
                        try stream.synchronize();
                    }
                    for (0..count) |i| {
                        const ei = from + i;
                        const c_src = ei * dn_code_exp;
                        const s_src = ei * dn_scale_exp;
                        @memcpy(host_codes[i * codes_one ..][0..codes_one], dn_s.data[c_src..][0..codes_one]);
                        @memcpy(host_scales[i * scales_one ..][0..scales_one], dn_e4m3[s_src..][0..scales_one]);
                    }
                    try dev_codes.upload(0, host_codes[0 .. count * codes_one]);
                    try dev_scales.upload(0, host_scales[0 .. count * scales_one]);
                    try packer.fp4Experts(stream, dev_codes.ptr, dev_scales.ptr, try down.at(from * dn_one), count, H, I, 0, I, 1, 0);
                    try stream.synchronize();
                    from += count;
                }

                var us = try C.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(up_scales));
                errdefer us.free();
                const ds = try C.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(dn_scales));
                slot.* = .{
                    .up = up,
                    .down = down,
                    .up_scale = us,
                    .down_scale = ds,
                    .view = .{
                        .format = .nvfp4,
                        .up = up.ptr,
                        .down = down.ptr,
                        .up_scale = us.ptr,
                        .down_scale = ds.ptr,
                        .width = I,
                        .dims = H,
                        .experts = E,
                    },
                };
                loaded += 1;
            }
            try stream.synchronize();

            return .{
                .a = a,
                .router_mod = router_mod,
                .router = router,
                .kernels = kernels,
                .plan_buf = plan_buf,
                .plan = plan,
                .route_fn = try g.activation.?.module.function("q4_route_ranked"),
                .mix_fn = try g.activation.?.module.function("q4_mix"),
                .layers = layers,
                .max_rows = rows,
                .experts = E,
                .hidden = H,
                .intermediate = I,
            };
        }

        pub fn load(
            a: std.mem.Allocator,
            g: anytype,
            sm: u32,
            sms: usize,
            store: *const sioq_reader.Store,
            rows: usize,
            p: *cfg.Problem,
        ) !Self {
            if (!C.kernels.available) return error.BuiltWithoutKernels;
            const driver = g.backend.driver;
            const target = targetForCapability(sm) catch return p.reject("CUDA SM unsupported for Qwen4 SiOQ");
            const stats = try sioq_gpu.admitStore(store, target, p);
            if (target == .sm70 and !stats.single_v100_fits) {
                return p.reject("Qwen4 SiOQ exceeds single 32 GiB V100 headroom");
            }

            var dense_kernels: DenseKernels = switch (target) {
                .sm12x => .{ .sm12x = try C.sioq_hi6_lut64.Kernels.load(driver) },
                .sm70 => .{ .sm70 = try C.sioq_hi6_lut64.Sm70Kernels.load(driver) },
                .gfx115x => unreachable,
            };
            errdefer dense_kernels.unload();

            var hsq4_kernels: ?C.sioq_hi6_lut64.Hsq4Kernels = null;
            if (target == .sm70 or stats.hsq4_g16_moe > 0) {
                hsq4_kernels = try C.sioq_hi6_lut64.Hsq4Kernels.load(driver);
            }
            errdefer if (hsq4_kernels) |*hk| hk.unload();

            const dense_by_id = try a.alloc(?*TensorBuf, store.header_info.tensor_count);
            @memset(dense_by_id, null);

            var self: Self = .{
                .a = a,
                .driver = driver,
                .target = target,
                .stats = stats,
                .dense_kernels = dense_kernels,
                .hsq4_kernels = hsq4_kernels,
                .dense_by_id = dense_by_id,
                .reset_nvfp4 = target == .sm12x and (@import("sys").environment.read(bool, "TF_SIOQ_RESET_NVFP4", false) catch false),
            };
            errdefer self.deinit();

            var idx = try sioq_gpu.Index.build(a, store, target, p);
            defer idx.deinit();

            // Deduplicate SplitMix64 rotation sign vectors across dense tensors.
            var sign_offsets: std.AutoHashMapUnmanaged(SignKey, usize) = .empty;
            defer sign_offsets.deinit(a);
            var total_sign_floats: usize = 0;
            var max_k: usize = 128;

            for (0..store.header_info.tensor_count) |i| {
                const d = try sioq_gpu.parseDesc(store.descAt(i));
                if (std.mem.startsWith(u8, d.name, "model.visual.") or std.mem.startsWith(u8, d.name, "mtp.")) continue;
                if (d.tier == 25 or d.isNative() or d.isMoeBank() or d.isPleTable()) continue;

                const key = try a.dupe(u8, sioq_gpu.canonStem(d.name));
                var key_owned = false;
                errdefer if (!key_owned) a.free(key);

                var tb_val = try uploadDesc(driver, store, d);
                var tb_owned = false;
                errdefer if (!tb_owned) tb_val.deinit();

                const tb_ptr = try a.create(TensorBuf);
                errdefer if (!tb_owned) a.destroy(tb_ptr);
                tb_ptr.* = tb_val;

                try self.dense_list.append(a, tb_ptr);
                tb_owned = true;
                self.dense_by_id[i] = tb_ptr;

                try self.dense.put(a, key, tb_ptr);
                try self.owned_keys.append(a, key);
                key_owned = true;

                if (d.cols > max_k) max_k = d.cols;
                if (d.usesRotation() and d.rot_seed_right != 0) {
                    const sk: SignKey = .{ .seed = d.rot_seed_right, .cols = d.cols };
                    const gop = try sign_offsets.getOrPut(a, sk);
                    if (!gop.found_existing) {
                        gop.value_ptr.* = total_sign_floats;
                        total_sign_floats += d.cols;
                    }
                }
            }

            if (total_sign_floats > 0) {
                const host_signs = try a.alloc(f32, total_sign_floats);
                defer a.free(host_signs);
                var sit = sign_offsets.iterator();
                while (sit.next()) |kv| {
                    fillSplitMixSignsF32(kv.key_ptr.seed, host_signs[kv.value_ptr.*..][0..kv.key_ptr.cols]);
                }
                const sbuf = try uploadChunked(driver, std.mem.sliceAsBytes(host_signs));
                self.signs_buf = sbuf;
                for (self.dense_list.items) |tb| {
                    const d = tb.desc;
                    if (d.usesRotation() and d.rot_seed_right != 0) {
                        const off = sign_offsets.get(.{ .seed = d.rot_seed_right, .cols = d.cols }).?;
                        tb.sign_ptr = sbuf.ptr + @as(u64, off) * @sizeOf(f32);
                    }
                }
            }

            // Preallocate activation quantization scratch for up to min(rows, 2048) rows.
            const init_m: usize = @max(@as(usize, 1), @min(rows, 2048));
            try self.ensureScratch(g.backend.stream, init_m, max_k);

            if (target == .sm12x and stats.nvfp4_moe > 0) {
                self.nvfp4_moe = try loadNvfp4Moe(a, g, sms, store, &idx, rows, p);
            } else if (stats.hsq4_g16_moe > 0) {
                var mit = idx.moe_by_stem.iterator();
                while (mit.next()) |kv| {
                    const key = try a.dupe(u8, kv.key_ptr.*);
                    errdefer a.free(key);
                    var tb = try uploadDesc(driver, store, kv.value_ptr.*);
                    errdefer tb.deinit();
                    try self.moe.put(a, key, tb);
                    try self.owned_keys.append(a, key);
                }
                const c = g.c;
                try moe.geometry(c);
                var moe_sign_offs: std.AutoHashMapUnmanaged(SignKey, usize) = .empty;
                defer moe_sign_offs.deinit(a);
                var moe_sign_floats: usize = 0;
                const layers = try a.alloc(Hsq4Layer, c.layers);
                errdefer a.free(layers);
                var nbuf: [256]u8 = undefined;
                for (layers, 0..) |*slot, li| {
                    const gu_k = try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.gate_up_proj", .{li});
                    const gu_tb = self.moe.get(gu_k) orelse return p.reject(gu_k);
                    const dn_k = try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.down_proj", .{li});
                    const dn_tb = self.moe.get(dn_k) orelse return p.reject(dn_k);
                    if (!gu_tb.desc.isHsq4G16() or !dn_tb.desc.isHsq4G16()) return p.reject(gu_k);
                    if (gu_tb.desc.usesRotation() and gu_tb.desc.rot_seed_right != 0) {
                        const sk: SignKey = .{ .seed = gu_tb.desc.rot_seed_right, .cols = gu_tb.desc.cols };
                        const gop = try moe_sign_offs.getOrPut(a, sk);
                        if (!gop.found_existing) {
                            gop.value_ptr.* = moe_sign_floats;
                            moe_sign_floats += gu_tb.desc.cols;
                        }
                    }
                    if (dn_tb.desc.usesRotation() and dn_tb.desc.rot_seed_right != 0) {
                        const sk: SignKey = .{ .seed = dn_tb.desc.rot_seed_right, .cols = dn_tb.desc.cols };
                        const gop = try moe_sign_offs.getOrPut(a, sk);
                        if (!gop.found_existing) {
                            gop.value_ptr.* = moe_sign_floats;
                            moe_sign_floats += dn_tb.desc.cols;
                        }
                    }
                    const gu_sub_off: u64 = @as(u64, gu_tb.desc.rows) * 2;
                    const dn_sub_off: u64 = @as(u64, dn_tb.desc.rows) * 2;
                    slot.* = .{
                        .gu_desc = gu_tb.desc,
                        .gu_codes = gu_tb.data.ptr,
                        .gu_super = gu_tb.scales.ptr,
                        .gu_sub = gu_tb.scales.ptr + gu_sub_off,
                        .gu_sign_ptr = 0,
                        .dn_desc = dn_tb.desc,
                        .dn_codes = dn_tb.data.ptr,
                        .dn_super = dn_tb.scales.ptr,
                        .dn_sub = dn_tb.scales.ptr + dn_sub_off,
                        .dn_sign_ptr = 0,
                    };
                }
                var msbuf: ?C.DeviceBuffer = null;
                errdefer if (msbuf) |*b| b.free();
                if (moe_sign_floats > 0) {
                    const hs = try a.alloc(f32, moe_sign_floats);
                    defer a.free(hs);
                    var sit = moe_sign_offs.iterator();
                    while (sit.next()) |kv| {
                        fillSplitMixSignsF32(kv.key_ptr.seed, hs[kv.value_ptr.*..][0..kv.key_ptr.cols]);
                    }
                    msbuf = try uploadChunked(driver, std.mem.sliceAsBytes(hs));
                    for (layers) |*slot| {
                        if (slot.gu_desc.usesRotation() and slot.gu_desc.rot_seed_right != 0) {
                            const off = moe_sign_offs.get(.{ .seed = slot.gu_desc.rot_seed_right, .cols = slot.gu_desc.cols }).?;
                            slot.gu_sign_ptr = msbuf.?.ptr + @as(u64, off) * @sizeOf(f32);
                        }
                        if (slot.dn_desc.usesRotation() and slot.dn_desc.rot_seed_right != 0) {
                            const off = moe_sign_offs.get(.{ .seed = slot.dn_desc.rot_seed_right, .cols = slot.dn_desc.cols }).?;
                            slot.dn_sign_ptr = msbuf.?.ptr + @as(u64, off) * @sizeOf(f32);
                        }
                    }
                }
                self.hsq4_moe = .{
                    .route_fn = try g.activation.?.module.function("q4_route_ranked"),
                    .mix_fn = try g.activation.?.module.function("q4_mix"),
                    .layers = layers,
                    .signs_buf = msbuf,
                    .experts = c.experts,
                    .hidden = c.hidden,
                    .intermediate = c.intermediate,
                };
            }

            std.log.info(
                "qwen4 cuda sioq: target={s} abi={d} shards={d} hi6_lut64={d} hi6_unif={d} nvfp4_moe={d} hsq4_moe={d} sign_floats={d} reset_nvfp4={any}",
                .{
                    @tagName(target),
                    stats.layout_abi,
                    stats.shard_count,
                    stats.hi6_lut64,
                    stats.hi6_unif,
                    stats.nvfp4_moe,
                    stats.hsq4_g16_moe,
                    total_sign_floats,
                    self.reset_nvfp4,
                },
            );
            return self;
        }

        pub fn deinit(self: *Self) void {
            if (self.hsq4_moe) |*hm| {
                if (hm.signs_buf) |*b| b.free();
                self.a.free(hm.layers);
            }
            if (self.nvfp4_moe) |*m| m.deinit();
            if (self.out_f32) |*b| b.free();
            if (self.act_scales_row) |*b| b.free();
            if (self.act_scales) |*b| b.free();
            if (self.act_i8) |*b| b.free();
            if (self.signs_buf) |*b| b.free();
            self.dense.deinit(self.a);
            for (self.dense_list.items) |tb| {
                tb.deinit();
                self.a.destroy(tb);
            }
            self.dense_list.deinit(self.a);
            if (self.dense_by_id.len > 0) self.a.free(self.dense_by_id);
            var mit = self.moe.iterator();
            while (mit.next()) |kv| kv.value_ptr.deinit();
            self.moe.deinit(self.a);
            for (self.owned_keys.items) |k| self.a.free(k);
            self.owned_keys.deinit(self.a);
            if (self.hsq4_kernels) |*hk| hk.unload();
            self.dense_kernels.unload();
            self.* = undefined;
        }

        /// Dispatch native BF16 Tensor Core prefill (`M >= 16, K % 32 == 0`, 16B aligned).
        pub fn projectBf16Tc(self: *const Self, stream: C.Stream, x_ptr: u64, w_ptr: u64, y_ptr: u64, m: u32, n: u32, k: u32) !bool {
            switch (self.dense_kernels) {
                .sm12x => |kern| {
                    if (m < 16 or (k & 31) != 0 or ((x_ptr | w_ptr) & 15) != 0) return false;
                    try kern.bf16TcPrefill(stream, x_ptr, w_ptr, y_ptr, m, n, k);
                    return true;
                },
                .sm70 => return false,
            }
        }

        /// Dispatch a quantized dense/head matrix by 1-based descriptor id (`Model.Matrix.sioq_hi_id`).
        pub fn projectDenseById(self: *Self, stream: C.Stream, id: u32, x: anytype, y: anytype) !void {
            if (id == 0 or id - 1 >= self.dense_by_id.len) return error.MissingSioqTensor;
            const tb = self.dense_by_id[id - 1] orelse return error.MissingSioqTensor;
            const d = tb.desc;
            if (x.rows == 0 or x.rows != y.rows or x.width != d.cols or y.width != d.rows) return error.Qwen4ProjectionShape;
            if (x.kind != .bf16 and x.kind != .f32) return error.Qwen4ProjectionShape;
            if (y.kind != .bf16 and y.kind != .f32) return error.Qwen4ProjectionShape;
            const m: u32 = @intCast(x.rows);
            const x_ptr = x.buffer.ptr + x.offset;
            const y_ptr = y.buffer.ptr + y.offset;
            try self.ensureScratch(stream, x.rows, d.cols);
            switch (self.dense_kernels) {
                .sm12x => |k| {
                    if (!d.isHi6Lut64() and !d.isHi6Unif()) return error.UnsupportedSioqTier;
                    const per_row = (d.act_mode == 2); // SIOQ_ACT_I8_ROT=2, SIOQ_ACT_I8_BLK128=3
                    const use_fwht = d.usesRotation();
                    try k.quantFwht128I8(
                        stream,
                        per_row,
                        x.kind == .f32,
                        use_fwht,
                        x_ptr,
                        tb.sign_ptr,
                        self.act_i8.?.ptr,
                        self.act_scales.?.ptr,
                        m,
                        d.cols,
                    );
                    return k.hi6GemmQ4(
                        stream,
                        d.isHi6Lut64(),
                        per_row,
                        y.kind == .bf16,
                        self.act_i8.?.ptr,
                        self.act_scales.?.ptr,
                        tb.data.ptr,
                        tb.scales.ptr,
                        y_ptr,
                        m,
                        d.rows,
                        d.cols,
                    );
                },
                .sm70 => |k| {
                    if (!d.isHi6Lut64() and !d.isHi6Unif()) return error.UnsupportedSioqTier;
                    const hk = self.hsq4_kernels orelse return error.UnsupportedSioqTier;
                    const per_row = (d.act_mode == 2); // SIOQ_ACT_I8_ROT=2, SIOQ_ACT_I8_BLK128=3
                    const use_fwht = d.usesRotation();
                    const x_elem: u64 = if (x.kind == .f32) 4 else 2;
                    const y_elem: u64 = if (y.kind == .f32) 4 else 2;
                    const max_f32_elems: usize = (64 * 1024 * 1024) / @sizeOf(f32);
                    const chunk_m: u32 = @intCast(@max(@as(usize, 1), @min(x.rows, max_f32_elems / @as(usize, d.rows))));
                    try self.ensureOutF32(stream, @as(usize, chunk_m) * @as(usize, d.rows));
                    try self.ensureScratch(stream, chunk_m, d.cols);
                    const nb: u32 = d.cols / 128;
                    var row0: u32 = 0;
                    while (row0 < m) {
                        const cm: u32 = @min(chunk_m, m - row0);
                        const xr = x_ptr + @as(u64, row0) * @as(u64, d.cols) * x_elem;
                        const yr = y_ptr + @as(u64, row0) * @as(u64, d.rows) * y_elem;
                        const sc_dst: u64 = if (per_row) self.act_scales_row.?.ptr else self.act_scales.?.ptr;
                        try hk.quantize(stream, xr, tb.sign_ptr, self.act_i8.?.ptr, sc_dst, cm, d.cols, d.cols, use_fwht, !per_row, x.kind == .f32, false);
                        if (per_row) {
                            try hk.bcastRowScales(stream, self.act_scales_row.?.ptr, self.act_scales.?.ptr, cm, nb);
                        }
                        try k.hi6Gemm(stream, d.isHi6Lut64(), self.act_i8.?.ptr, self.act_scales.?.ptr, tb.data.ptr, tb.scales.ptr, self.out_f32.?.ptr, cm, d.rows, d.cols);
                        try hk.castOut(stream, self.out_f32.?.ptr, yr, cm, d.rows, d.rows, if (y.kind == .f32) .f32 else .bf16);
                        row0 += cm;
                    }
                    return;
                },
            }
        }

        /// Dispatch a quantized dense/head matrix (`HI6_LUT64` or uniform `HI6`) with pre-quantized INT8 activations.
        pub fn projectDense(
            self: *const Self,
            stream: C.Stream,
            name: []const u8,
            act_i8: u64,
            act_scales_blk128: u64,
            out_c: u64,
            m: u32,
        ) !void {
            const tb = self.dense.get(sioq_gpu.canonStem(name)) orelse return error.MissingSioqTensor;
            const d = tb.desc;
            switch (self.dense_kernels) {
                .sm12x => |k| {
                    if (d.isHi6Lut64()) {
                        return k.hi6Lut64Gemm(stream, act_i8, act_scales_blk128, tb.data.ptr, tb.scales.ptr, out_c, m, d.rows, d.cols);
                    }
                    if (d.isHi6Unif()) {
                        return k.hi6UnifGemm(stream, act_i8, act_scales_blk128, tb.data.ptr, tb.scales.ptr, out_c, m, d.rows, d.cols);
                    }
                    return error.UnsupportedSioqTier;
                },
                .sm70 => |k| {
                    if (!d.isHi6Lut64() and !d.isHi6Unif()) return error.UnsupportedSioqTier;
                    return k.hi6Gemm(stream, d.isHi6Lut64(), act_i8, act_scales_blk128, tb.data.ptr, tb.scales.ptr, out_c, m, d.rows, d.cols);
                },
            }
        }

        /// Dispatch grouped `NVFP4` MoE routed experts (`tier=5, scale_mode=9, nexp=256`).
        pub fn expertsForward(
            self: *Self,
            g: anytype,
            layer: usize,
            x: anytype,
            logits: anytype,
            shared_gate: anytype,
            shared: anytype,
            picks: anytype,
            weights: anytype,
            acts: anytype,
            expert_out: anytype,
            y: anytype,
        ) !void {
            if (self.hsq4_moe) |*hm| {
                const hk = self.hsq4_kernels orelse return error.UnsupportedSioqTier;
                const rows = x.rows;
                if (rows == 0 or layer >= hm.layers.len) return error.Qwen4RouterShape;
                const width = hm.hidden;
                const top = moe.top;
                const pairs = try std.math.mul(usize, rows, top);
                const in = try routing.bind(x, rows, width, .bf16);
                const scores = try routing.bind(logits, rows, hm.experts, .bf16);
                const ids = try routing.bind(picks, rows, top, .i32);
                const w = try routing.bind(weights, rows, top, .bf16);
                const gate = try routing.bind(shared_gate, rows, 1, .bf16);
                const residual = try routing.bind(shared, rows, width, .bf16);
                const scratch = try routing.bind(acts, rows, try std.math.mul(usize, top, hm.intermediate), .bf16);
                const out_experts = try routing.bind(expert_out, rows, try std.math.mul(usize, top, width), .bf16);
                const out = try routing.bind(y, rows, width, .bf16);
                const stream = g.backend.stream;
                const lv = &hm.layers[layer];
                try routing.dispatchRoute(C, hm.route_fn, stream, scores, ids, w, rows);
                try self.ensureScratch(stream, rows, width);
                try hk.quantize(stream, in.addr, lv.gu_sign_ptr, self.act_i8.?.ptr, self.act_scales.?.ptr, @intCast(rows), @intCast(width), @intCast(width), lv.gu_desc.usesRotation(), true, false, false);
                try hk.moeGateUpSwiglu(stream, self.act_i8.?.ptr, self.act_scales.?.ptr, lv.gu_codes, lv.gu_super, lv.gu_sub, ids.addr, scratch.addr, @intCast(rows), @intCast(top), @intCast(hm.intermediate), @intCast(width));
                try self.ensureScratch(stream, pairs, hm.intermediate);
                try hk.quantize(stream, scratch.addr, lv.dn_sign_ptr, self.act_i8.?.ptr, self.act_scales.?.ptr, @intCast(pairs), @intCast(hm.intermediate), @intCast(hm.intermediate), lv.dn_desc.usesRotation(), true, false, false);
                try hk.moeDown(stream, self.act_i8.?.ptr, self.act_scales.?.ptr, lv.dn_codes, lv.dn_super, lv.dn_sub, ids.addr, out_experts.addr, @intCast(pairs), @intCast(width), @intCast(hm.intermediate));
                try routing.dispatchMix(C, hm.mix_fn, stream, out_experts, w, residual, gate, out, rows, width);
                return;
            }
            const m = if (self.nvfp4_moe) |*v| v else return error.Qwen4RoutedLayer;
            const rows = x.rows;
            if (rows == 0 or rows > m.max_rows or layer >= m.layers.len) return error.Qwen4RouterShape;
            const width = m.hidden;
            const top = moe.top;
            const pairs = try std.math.mul(usize, rows, top);
            const in = try routing.bind(x, rows, width, .bf16);
            const scores = try routing.bind(logits, rows, m.experts, .bf16);
            const ids = try routing.bind(picks, rows, top, .i32);
            const w = try routing.bind(weights, rows, top, .bf16);
            const gate = try routing.bind(shared_gate, rows, 1, .bf16);
            const residual = try routing.bind(shared, rows, width, .bf16);
            const scratch = try routing.bind(acts, rows, try std.math.mul(usize, top, m.intermediate), .bf16);
            const out_experts = try routing.bind(expert_out, rows, try std.math.mul(usize, top, width), .bf16);
            const out = try routing.bind(y, rows, width, .bf16);
            const stream = g.backend.stream;
            const view = m.layers[layer].view;
            const moe_prompt_env = if (std.c.getenv("TF_QWEN4_CUDA_MOE_PROMPT")) |raw|
                !std.mem.eql(u8, std.mem.trim(u8, std.mem.span(raw), " \t\r\n"), "0")
            else
                true;
            const use_prompt = moe_prompt_env and rows > 16;
            const tile: usize = if (use_prompt) 64 else moe_tile;
            const items = C.grouped.maxItems(pairs, m.experts, tile);
            const up_in: C.experts.Rows = .{ .x = in.addr, .stride = width, .slots = top };
            const dn_in: C.experts.Rows = .{ .x = scratch.addr, .stride = m.intermediate, .slots = 0 };
            const grouped: C.experts.Grouped = .{ .nvfp4 = &m.kernels };
            try routing.dispatchRoute(C, m.route_fn, stream, scores, ids, w, rows);
            try m.router.route(stream, ids.addr, pairs, m.experts, tile, m.plan);
            if (use_prompt) {
                try grouped.prompt(stream, .up, up_in, view, m.plan, scratch.addr, items, pairs, tile, -1);
                try grouped.prompt(stream, .down_bf16, dn_in, view, m.plan, out_experts.addr, items, pairs, tile, -1);
            } else {
                try grouped.decode(stream, .up, up_in, view, m.plan, scratch.addr, items, pairs, tile, -1);
                try grouped.decode(stream, .down_bf16, dn_in, view, m.plan, out_experts.addr, items, pairs, tile, -1);
            }
            try routing.dispatchMix(C, m.mix_fn, stream, out_experts, w, residual, gate, out, rows, width);
        }

        /// Dispatch a single routed-expert slice from a stacked `HSQ4_GAUSS_G16` bank (`sm_70` / `sm_121a`).
        pub fn projectHsq4Expert(
            self: *const Self,
            stream: C.Stream,
            bank_name: []const u8,
            expert_idx: u32,
            act_i8: u64,
            act_scale: u64,
            out_c: u64,
            m: u32,
        ) !void {
            const hk = self.hsq4_kernels orelse return error.UnsupportedSioqTier;
            const tb = self.moe.get(sioq_gpu.canonStem(bank_name)) orelse return error.MissingSioqTensor;
            const d = tb.desc;
            if (!d.isHsq4G16() or expert_idx >= d.num_experts) return error.InvalidSioqExpert;
            const rows_per_exp: u32 = d.rows / d.num_experts;
            const code_per_exp: u64 = @as(u64, rows_per_exp) * @as(u64, d.cols / 2);
            _ = hk;
            _ = stream;
            _ = act_i8;
            _ = act_scale;
            _ = out_c;
            _ = m;
            _ = code_per_exp;
            // Stacked 3D HSQ4 banks store super_f16[E, N] followed by sub_u4[E, N, K/32],
            // not interleaved per-expert scales; use moeGateUpSwiglu / moeDown instead.
            return error.UnsupportedSioqTier;
        }
    };
}
