//! Async Apple Neural Engine (ANE) Shared-Expert Prefill Overlap for Ergo.
//!
//! Offloads Ergo's data-independent ReLU^2 shared_expert (`W_dn @ relu(W_up @ x)^2`)
//! on prefill batches (`rows >= 32`) to the Apple Neural Engine over zero-copy
//! IOSurface <-> Metal 4 buffers while the GPU concurrently runs the Routed MoE
//! (`router -> bucket -> TFP6 up -> SiOQ7 down -> combine`).
//!
//! Uses `slice_s = 128` (measured M5 Ultra ANE SRAM sweet spot: 3.62 ms/layer vs
//! 15.1 ms/layer at s=256 where SRAM spills) and up to 4 slices (512 rows).
const std = @import("std");
const ane = @import("ane.zig");
const mtl = @import("metal4.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn clock_gettime_nsec_np(clock: c_int) u64;
extern "c" fn usleep(usec: u32) c_int;

fn nowMs() f64 {
    return @as(f64, @floatFromInt(clock_gettime_nsec_np(8))) / 1e6;
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn linearDims(lw: w_mod.LinearWeight) ?struct { n: usize, k: usize } {
    return switch (lw) {
        .q6 => |qm| .{ .n = qm.n, .k = qm.k },
        .q8 => |qm| .{ .n = qm.n, .k = qm.k },
        .sparse_q8_nm => |sm| .{ .n = sm.n, .k = sm.k },
        .bf16 => |bm| .{ .n = bm.n, .k = bm.k },
        else => null,
    };
}

fn dequantLinearToFp16(lw: w_mod.LinearWeight, dst: []f16, n_rows: usize, k_cols: usize, scale_mult: f32) bool {
    switch (lw) {
        .q6 => |qm| {
            if (qm.n != n_rows or qm.k != k_cols) return false;
            const tiles = n_rows / w_mod.q6_nt;
            const groups = k_cols / w_mod.q6_gs;
            const base: [*]const u8 = qm.ref.ptr;
            for (0..tiles) |t| {
                const row_base = t * w_mod.q6_nt;
                for (0..groups) |g| {
                    const col_base = g * w_mod.q6_gs;
                    const blk = base + (t * groups + g) * w_mod.q6_block_bytes;
                    const lo_ptr: [*]const u8 = blk;
                    const hi_ptr: [*]const u8 = blk + w_mod.q6_lo_bytes;
                    const sc_ptr: [*]align(1) const u16 = @ptrCast(blk + w_mod.q6_codes_per_block);
                    for (0..w_mod.q6_nt) |r| {
                        const sc = bf16ToF32(sc_ptr[r]) * scale_mult;
                        const dst_row = dst[(row_base + r) * k_cols + col_base ..][0..w_mod.q6_gs];
                        const r_lo = lo_ptr + r * 32;
                        const r_hi = hi_ptr + r * 16;
                        for (0..4) |pc| {
                            const b = pc * 16;
                            for (0..4) |kk| {
                                const b_l0 = r_lo[pc * 8 + kk];
                                const b_l1 = r_lo[pc * 8 + 4 + kk];
                                const b_h = r_hi[pc * 4 + kk];
                                const q0: i32 = @as(i32, (b_l0 & 0x0F) | ((b_h & 0x03) << 4)) - 32;
                                const q1: i32 = @as(i32, ((b_l0 >> 4) & 0x0F) | (((b_h >> 2) & 0x03) << 4)) - 32;
                                const q2: i32 = @as(i32, (b_l1 & 0x0F) | (((b_h >> 4) & 0x03) << 4)) - 32;
                                const q3: i32 = @as(i32, ((b_l1 >> 4) & 0x0F) | (((b_h >> 6) & 0x03) << 4)) - 32;
                                dst_row[b + kk] = @floatCast(@as(f32, @floatFromInt(q0)) * sc);
                                dst_row[b + kk + 4] = @floatCast(@as(f32, @floatFromInt(q1)) * sc);
                                dst_row[b + kk + 8] = @floatCast(@as(f32, @floatFromInt(q2)) * sc);
                                dst_row[b + kk + 12] = @floatCast(@as(f32, @floatFromInt(q3)) * sc);
                            }
                        }
                    }
                }
            }
            return true;
        },
        .q8 => |qm| {
            if (qm.n != n_rows or qm.k != k_cols) return false;
            const tiles = n_rows / w_mod.q8_nt;
            const groups = k_cols / w_mod.q8_gs;
            const base: [*]const u8 = qm.ref.ptr;
            for (0..tiles) |t| {
                const row_base = t * w_mod.q8_nt;
                for (0..groups) |g| {
                    const col_base = g * w_mod.q8_gs;
                    const blk = base + (t * groups + g) * w_mod.q8_block_bytes;
                    const codes: [*]const i8 = @ptrCast(blk);
                    const sc_ptr: [*]align(1) const u16 = @ptrCast(blk + w_mod.q8_codes_per_block);
                    for (0..w_mod.q8_nt) |r| {
                        const sc = bf16ToF32(sc_ptr[r]) * scale_mult;
                        const dst_row = dst[(row_base + r) * k_cols + col_base ..][0..w_mod.q8_gs];
                        const src_row = codes[r * w_mod.q8_gs ..][0..w_mod.q8_gs];
                        for (0..w_mod.q8_gs) |j| {
                            dst_row[j] = @floatCast(@as(f32, @floatFromInt(src_row[j])) * sc);
                        }
                    }
                }
            }
            return true;
        },
        .sparse_q8_nm => |sm| {
            // Neuron-major [K, N] -> transpose to row-major [N, K] for ANE 1x1 conv
            if (sm.n != n_rows or sm.k != k_cols) return false;
            const weights: [*]const i8 = @ptrCast(sm.weights.ptr);
            const scales: [*]align(1) const u16 = @ptrCast(sm.scales.ptr);
            const n_groups = n_rows / 64;
            // Cache-friendly 64x64 tiled transpose
            var ci0: usize = 0;
            while (ci0 < k_cols) : (ci0 += 64) {
                const ci_end = @min(ci0 + 64, k_cols);
                var g: usize = 0;
                while (g < n_groups) : (g += 1) {
                    const hi0 = g * 64;
                    for (ci0..ci_end) |ci| {
                        const sc = bf16ToF32(scales[ci * n_groups + g]) * scale_mult;
                        const w_row = weights + ci * n_rows + hi0;
                        for (0..64) |dh| {
                            dst[(hi0 + dh) * k_cols + ci] = @floatCast(@as(f32, @floatFromInt(w_row[dh])) * sc);
                        }
                    }
                }
            }
            return true;
        },
        .bf16 => |bm| {
            if (bm.n != n_rows or bm.k != k_cols) return false;
            const src: [*]align(1) const u16 = @ptrCast(bm.ref.ptr);
            for (0..n_rows * k_cols) |i| {
                dst[i] = @floatCast(bf16ToF32(src[i]) * scale_mult);
            }
            return true;
        },
        else => return false,
    }
}

pub const Job = struct {
    layer: u16 = 0,
    slices: u16 = 0,
    sig_in: u64 = 0,
    sig_out: u64 = 0,
};

pub const ErgoAneShare = struct {
    pub const slice_s: usize = 128;
    pub const max_slices: usize = 32; // covers up to 4096 rows per prefill chunk

    a: std.mem.Allocator,
    h: usize,
    c: usize,
    in_scale: f32 = 1.0,
    out_scale: f32 = 1.0,
    num_layers: usize,
    layer_to_slot: []i16, // model layer index -> slot in [0..num_layers) or -1
    programs: []ane.Program,
    reqs: [][max_slices]ane.Request,
    in_surfs: [max_slices]ane.Surface,
    out_surfs: [max_slices]ane.Surface,
    event: mtl.SharedEvent,
    next_val: u64 = 0,

    // Lock-free SPSC ring buffer for worker thread
    jobs: [256]Job = @splat(.{}),
    head: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    tail: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    worker: std.Thread = undefined,

    pub fn envEnabled() bool {
        const raw = getenv("MLX_TF_ERGO_ANE") orelse return false;
        const s = std.mem.span(raw);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }

    fn envScale() f32 {
        const raw = getenv("MLX_TF_ERGO_ANE_SCALE") orelse return 2.0;
        const s = std.mem.span(raw);
        return std.fmt.parseFloat(f32, s) catch 2.0;
    }

    fn envBuildThreads() usize {
        if (getenv("MLX_TF_ERGO_ANE_THREADS")) |raw| {
            const s = std.mem.span(raw);
            if (std.fmt.parseInt(usize, s, 10)) |v| {
                if (v >= 1 and v <= 16) return v;
            } else |_| {}
        }
        return 6;
    }

    pub fn tryInit(a: std.mem.Allocator, ctx: *mtl.Context, c: cfg_mod.ModelConfig, w: *const w_mod.ModelWeights) !?*ErgoAneShare {
        if (c.arch != .ergo or !c.has_shared_expert) return null;
        if (!envEnabled()) return null;
        if (!ane.available()) {
            std.debug.print("Ergo ANE: Apple Neural Engine unavailable, staying on GPU\n", .{});
            return null;
        }
        if (c.hidden_size < 1024 or c.moe_shared_intermediate_size < 1024) return null;
        if (c.hidden_size % 64 != 0 or c.moe_shared_intermediate_size % 64 != 0) return null;

        const t0 = nowMs();
        const h = c.hidden_size;
        const inter = c.moe_shared_intermediate_size;

        const layer_to_slot = try a.alloc(i16, c.num_layers);
        errdefer a.free(layer_to_slot);
        var slot_layers = try a.alloc(usize, c.num_layers);
        defer a.free(slot_layers);
        var num_moe: usize = 0;
        for (0..c.num_layers) |li| {
            const el = w.layers[li].ergo;
            if (el.is_moe) {
                layer_to_slot[li] = @intCast(num_moe);
                slot_layers[num_moe] = li;
                num_moe += 1;
            } else {
                layer_to_slot[li] = -1;
            }
        }
        if (num_moe == 0) {
            a.free(layer_to_slot);
            return null;
        }

        // Allocate zero-copy IOSurfaces shared with Metal 4
        var in_surfs: [max_slices]ane.Surface = undefined;
        var out_surfs: [max_slices]ane.Surface = undefined;
        var in_ok: usize = 0;
        var out_ok: usize = 0;
        errdefer {
            for (0..in_ok) |i| in_surfs[i].deinit();
            for (0..out_ok) |i| out_surfs[i].deinit();
        }
        const surf_bytes = h * slice_s * 2;
        for (0..max_slices) |i| {
            in_surfs[i] = try ane.Surface.init(ctx, surf_bytes);
            in_ok += 1;
            out_surfs[i] = try ane.Surface.init(ctx, surf_bytes);
            out_ok += 1;
        }

        const event = try ctx.createSharedEvent();
        errdefer event.deinit();

        const programs = try a.alloc(ane.Program, num_moe);
        errdefer a.free(programs);
        const compiled = try a.alloc(bool, num_moe);
        defer a.free(compiled);
        @memset(compiled, false);
        errdefer {
            for (0..num_moe) |i| {
                if (compiled[i]) programs[i].deinit();
            }
        }

        // Precompute MIL text once (offsets identical across all layers since shapes match)
        const dummy_blob = try ane.Blob.init(a, &.{ inter * h, h * inter });
        const off0 = dummy_blob.offsets[0];
        const off1 = dummy_blob.offsets[1];
        dummy_blob.deinit(a);
        const mil = try ane.ergoSharedExpertMil(a, h, inter, slice_s, off0, off1);
        defer a.free(mil);

        const target_rms = envScale();
        // Keep W_up and W_dn unscaled in ANE BLOBFILE (100% cache-reusable, zero weight overflow),
        // and apply per-row dynamic RMS normalization in GPU layout kernels (target_rms / rms[r]).
        const scale_up: f32 = 1.0;
        const scale_dn: f32 = 1.0;
        const in_scale: f32 = target_rms;
        const out_scale: f32 = 1.0;

        const BuildCtx = struct {
            a: std.mem.Allocator,
            w: *const w_mod.ModelWeights,
            slot_layers: []const usize,
            mil: []const u8,
            h: usize,
            inter: usize,
            scale_up: f32,
            scale_dn: f32,
            programs: []ane.Program,
            compiled: []bool,
            next_slot: std.atomic.Value(usize),
            had_err: std.atomic.Value(bool),

            fn run(bc: *@This()) void {
                while (!bc.had_err.load(.acquire)) {
                    const slot = bc.next_slot.fetchAdd(1, .monotonic);
                    if (slot >= bc.programs.len) break;
                    const li = bc.slot_layers[slot];
                    const el = bc.w.layers[li].ergo;
                    // mlx-serve #1646: read per-layer MLP intermediate width from actual weights
                    const up_dims = linearDims(el.shared_up) orelse {
                        bc.had_err.store(true, .release);
                        return;
                    };
                    const dn_dims = linearDims(el.shared_down) orelse {
                        bc.had_err.store(true, .release);
                        return;
                    };
                    const layer_inter = up_dims.n;
                    if (up_dims.k != bc.h or dn_dims.n != bc.h or dn_dims.k != layer_inter or layer_inter < 64 or layer_inter % 64 != 0) {
                        bc.had_err.store(true, .release);
                        return;
                    }
                    const blob = ane.Blob.init(bc.a, &.{ layer_inter * bc.h, bc.h * layer_inter }) catch {
                        bc.had_err.store(true, .release);
                        return;
                    };
                    defer blob.deinit(bc.a);
                    const ok1 = dequantLinearToFp16(el.shared_up, blob.values(0, layer_inter * bc.h), layer_inter, bc.h, bc.scale_up);
                    const ok2 = ok1 and dequantLinearToFp16(el.shared_down, blob.values(1, bc.h * layer_inter), bc.h, layer_inter, bc.scale_dn);
                    if (!ok2) {
                        bc.had_err.store(true, .release);
                        return;
                    }
                    var layer_mil_owned: ?[]u8 = null;
                    defer if (layer_mil_owned) |lm| bc.a.free(lm);
                    const use_mil: []const u8 = if (layer_inter == bc.inter)
                        bc.mil
                    else blk: {
                        const lm = ane.ergoSharedExpertMil(bc.a, bc.h, layer_inter, slice_s, blob.offsets[0], blob.offsets[1]) catch {
                            bc.had_err.store(true, .release);
                            return;
                        };
                        layer_mil_owned = lm;
                        break :blk lm;
                    };
                    const prog = ane.Program.init(use_mil, blob.bytes) catch {
                        bc.had_err.store(true, .release);
                        return;
                    };
                    bc.programs[slot] = prog;
                    bc.compiled[slot] = true;
                }
            }
        };

        var bctx = BuildCtx{
            .a = a,
            .w = w,
            .slot_layers = slot_layers[0..num_moe],
            .mil = mil,
            .h = h,
            .inter = inter,
            .scale_up = scale_up,
            .scale_dn = scale_dn,
            .programs = programs,
            .compiled = compiled,
            .next_slot = std.atomic.Value(usize).init(0),
            .had_err = std.atomic.Value(bool).init(false),
        };

        const n_threads = @min(envBuildThreads(), num_moe);
        var threads: [16]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_threads) |ti| {
            threads[ti] = try std.Thread.spawn(.{}, BuildCtx.run, .{&bctx});
            spawned += 1;
        }
        for (0..spawned) |ti| threads[ti].join();

        if (bctx.had_err.load(.acquire)) {
            std.debug.print("Ergo ANE: compile/load failed, falling back to GPU shared_expert\n", .{});
            for (0..num_moe) |i| {
                if (compiled[i]) programs[i].deinit();
            }
            a.free(programs);
            event.deinit();
            for (0..max_slices) |i| {
                in_surfs[i].deinit();
                out_surfs[i].deinit();
            }
            a.free(layer_to_slot);
            return null;
        }

        const reqs = try a.alloc([max_slices]ane.Request, num_moe);
        errdefer a.free(reqs);
        var req_layers_ok: usize = 0;
        errdefer {
            for (0..req_layers_ok) |i| {
                for (0..max_slices) |si| reqs[i][si].deinit();
            }
        }
        for (0..num_moe) |i| {
            for (0..max_slices) |si| {
                reqs[i][si] = try programs[i].request(in_surfs[si], out_surfs[si]);
            }
            req_layers_ok += 1;
        }

        const self = try a.create(ErgoAneShare);
        self.* = .{
            .a = a,
            .h = h,
            .c = inter,
            .in_scale = in_scale,
            .out_scale = out_scale,
            .num_layers = num_moe,
            .layer_to_slot = layer_to_slot,
            .programs = programs,
            .reqs = reqs,
            .in_surfs = in_surfs,
            .out_surfs = out_surfs,
            .event = event,
        };
        self.worker = try std.Thread.spawn(.{}, workerMain, .{self});

        std.debug.print("Ergo ANE ready: {d} shared_expert layers ({d}->{d}->{d}, S={d}x{d}, target_rms={d:.2}) in {d:.0} ms ({d} threads)\n", .{
            num_moe, h, inter, h, slice_s, max_slices, target_rms, nowMs() - t0, n_threads,
        });
        return self;
    }

    pub fn slotForLayer(self: *const ErgoAneShare, li: usize) ?u16 {
        if (li >= self.layer_to_slot.len) return null;
        const s = self.layer_to_slot[li];
        return if (s >= 0) @intCast(s) else null;
    }

    pub fn submit(self: *ErgoAneShare, slot: u16, num_slices: u16) struct { sig_in: u64, sig_out: u64 } {
        const sig_in = self.next_val + 1;
        const sig_out = self.next_val + 2;
        self.next_val += 2;
        const h = self.head.load(.monotonic);
        self.jobs[h & 255] = .{
            .layer = slot,
            .slices = num_slices,
            .sig_in = sig_in,
            .sig_out = sig_out,
        };
        self.head.store(h +% 1, .release);
        return .{ .sig_in = sig_in, .sig_out = sig_out };
    }

    fn workerMain(self: *ErgoAneShare) void {
        var idle_spins: u32 = 0;
        while (true) {
            const t = self.tail.load(.monotonic);
            const h = self.head.load(.acquire);
            if (t == h) {
                if (self.stop.load(.acquire)) break;
                idle_spins += 1;
                if (idle_spins < 4000) {
                    std.atomic.spinLoopHint();
                } else {
                    _ = usleep(200); // 0.2 ms when idle (0% CPU during decode!)
                }
                continue;
            }
            idle_spins = 0;
            const job = self.jobs[t & 255];
            self.tail.store(t +% 1, .release);

            // Wait until GPU finishes writing planar FP16 input slices into IOSurfaces
            _ = self.event.wait(job.sig_in, 60_000);
            if (self.stop.load(.acquire)) {
                self.event.set(job.sig_out);
                break;
            }
            for (0..job.slices) |si| {
                self.reqs[job.layer][si].run() catch {
                    self.failed.store(true, .release);
                };
            }
            self.event.set(job.sig_out);
        }
    }

    pub fn deinit(self: *ErgoAneShare) void {
        self.stop.store(true, .release);
        self.worker.join();
        for (0..self.num_layers) |i| {
            for (0..max_slices) |si| self.reqs[i][si].deinit();
            self.programs[i].deinit();
        }
        self.a.free(self.reqs);
        self.a.free(self.programs);
        self.event.deinit();
        for (0..max_slices) |i| {
            self.in_surfs[i].deinit();
            self.out_surfs[i].deinit();
        }
        self.a.free(self.layer_to_slot);
        self.a.destroy(self);
    }
};
