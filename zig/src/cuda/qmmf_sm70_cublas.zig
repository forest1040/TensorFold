//! Volta sm_70 zero-shuffle HMMA.884 acceleration engine (Wave 3):
//!   - QPN6 v3 (OCP FP6 E2M3): high-occupancy WPT_K=8/16 + Grid Split-K + pre-cast FP16 X + coalesced 730 GB/s dequant
//!   - QPN2 v3 (NVFP4 dense): high-occupancy WPT_K=8/16 + Grid Split-K (accelerates DFlash2 & Track B1+!)
//!   - cuBLASLt FP16-staged prefill (M >= 256, N >= 256, align-8 padded) for E2M3, NVFP4, BF16, and Router GEMM
//!   - QPN2-MoE v2 (NVFP4 routed experts): 4-warp 4-N-tile/CTA FP16-X decode (pt=8) + Prefill (RGRP=4, pt=64)
//!   - Chunkwise WY C=32 HMMA.884 GDN Prefill (n >= 128)
//!   - HMMA.884 FlashAttn-2 QSA Prefill (Dense Br=32 + General Sparse 1-row x G=8)
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const memory = @import("memory.zig");
const kernels = @import("kernels.zig");
const cublaslt = @import("cublaslt.zig");
const grouped = @import("grouped.zig");
const experts = @import("experts.zig");
const q = @import("qmmf.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

const max_plans = 128;
const max_w_bytes: usize = 64 << 20; // 64 MiB (covers [12352, 2048] FP16 = 48.25 MiB)
const max_x_bytes: usize = 32 << 20; // 32 MiB (covers [8192, 2048] or [2048, 6144] FP16)
const max_moe_x_bytes: usize = 16 << 20; // 16 MiB dedicated to runQpn2Moe (disjoint from shared.fork side stream!)
const max_y_bytes: usize = 112 << 20; // 112 MiB (covers [4096, 13952] FP16 in 1 cuBLASLt call!)
const ws_bytes: usize = 32 << 20;
const gdn_chunk_rows: usize = 2048;
// Packed 1.5 MiB FP16 activation fast-lane arena (zero BF16->FP16 cast launches on M <= 32, incl. c=4!)
const f16_off_norm: usize = 0; // 32 * 8192 * 2 = 512 KiB
const f16_off_act: usize = 512 << 10; // 32 * 320 * 2  <= 32 KiB
const f16_off_mixed: usize = 544 << 10; // 32 * 2048 * 2 = 128 KiB
const f16_off_gout: usize = 672 << 10; // 32 * 4096 * 2 = 256 KiB
const f16_off_ao: usize = 928 << 10; // 32 * 4096 * 2 = 256 KiB
const f16_off_sh_act: usize = 1184 << 10; // 32 * 1024 * 2 =  64 KiB
const f16_off_many: usize = 1280 << 10; // 32 * 4096 * 2 = 256 KiB (shared-cast / DFlash2 reuse)
const f16_arena_bytes: usize = 1536 << 10; // 1536 KiB total
const sk_bar_bytes: usize = 4096 * 4; // 16 KiB zero-init Split-K barrier counters
const max_w_cache: usize = 64;
const max_w_cache_bytes: usize = 64 << 20; // 64 MiB cap for static BF16->FP16 weight cache

const WeightCacheEntry = struct {
    src: u64,
    rows: u32,
    pad_rows: u32,
    k: u32,
    buf: memory.DeviceBuffer,
    ev: stream_.Event,
};

const PlanKey = struct {
    m: u32,
    n: u32,
    k: u32,
    dt: cublaslt.DataType,
};

const Entry = struct {
    key: PlanKey,
    plan: cublaslt.Linear,
};

pub const Sm70Cublas = struct {
    pub const f16_max_rows: usize = 32;
    pub const f16_many_bytes: usize = 256 << 10;
    pub const GdnCut = struct {
        row: u32 = 0,
        state: u64 = 0,
    };
    d: *const Driver,
    lt: cublaslt.Library,
    // Staging casts, dequants, reductions, crop
    cast_x: Function,
    cast_f32_bf16: Function,
    cast_f16_bf16: Function,
    deq_qpn6: Function,
    deq_qpn2: Function,
    deq_bf16: Function,
    reduce_sk: [2]Function, // 0=bf16, 1=f32
    crop_f32: Function,
    crop_f32_bf16: ?Function = null,
    // QPN6 v3 E2M3 decode/verify kernels: [out: 0=bf16, 1=f32]
    qpn6_w4_m8: [2]Function,
    qpn6_w4_m8_sk: Function,
    qpn6_w4_m8_sk_fused: [2]Function,
    qpn6_w8_m8: [2]Function,
    qpn6_w16_m8: [2]Function,
    qpn6_w8_m8_sk: Function,
    qpn6_w8_m8_sk_fused: [2]Function,
    qpn6_w8_m16: [2]Function,
    qpn6_w8_m16_sk: Function,
    qpn6_w8_m16_sk_fused: [2]Function,
    // QPN2 v3 NVFP4 dense decode/verify kernels: [out: 0=bf16, 1=f32]
    qpn2_w8_m8: [2]Function,
    qpn2_w16_m8: [2]Function,
    qpn2_w8_m8_sk: Function,
    qpn2_w8_m8_sk_fused: [2]Function,
    qpn2_w8_m16: [2]Function,
    qpn2_w8_m16_sk: Function,
    qpn2_w8_m16_sk_fused: [2]Function,
    // QPN2-MoE v2 kernels
    moe_w13_4w: Function,
    moe_w13_sk2: Function,
    moe_w13_sk4: Function,
    moe_w2_4w: Function,
    moe_w2_sk1: Function,
    moe_w2_sk2: Function,
    moe_w13_pf: Function,
    moe_w2_pf: Function,
    // SiOQ v0.9.2 DynaMoE QPN2 +2b HMMA.884 Tensor Core kernels (optional)
    moe_w13_4w_p2b: ?Function = null,
    moe_w2_4w_p2b: ?Function = null,
    moe_w13_pf_p2b: ?Function = null,
    moe_w2_pf_p2b: ?Function = null,
    // Chunkwise WY C=32 GDN prefill kernels
    gdn_wy_prep: Function,
    gdn_wy_recur: Function,
    // HMMA.884 FlashAttn-2 QSA prefill kernels
    qsa_dense_hmma: Function,
    qsa_sparse_hmma: Function,
    // Vectorized HC writeback+norm (decode 4-CTA/row, prefill 1-CTA/row) + vectorized HC dense mix
    hc_wb_norm: [3]Function,
    hc_wb_norm_pf: [2]Function,
    hc_dense_mix8: Function,
    // Wave 6 fused decode/verify kernels
    hc_reduce_act_f16: Function,
    shared_swiglu_f16: Function,
    qpn6_shared_gu_swiglu_m8: Function,
    qsa_decode_splitkv_hmma: Function,
    qsa_merge_gate_f16: Function,
    gdn_rows_late_v4: Function,
    gdn_rows_v4: Function,
    gdn_norm_f16: Function,
    align_small: Function,
    router_f16: Function,
    // Volta V4 Round-1 optional kernel (loaded via `catch null` for cubin backwards compatibility)
    gdn_front_shift: ?Function = null,
    // Pre-allocated staging buffers (ready before CUDA Graph capture!)
    w_buf: memory.DeviceBuffer = undefined,
    x_buf: memory.DeviceBuffer = undefined,
    moe_x_buf: memory.DeviceBuffer = undefined,
    y_buf: memory.DeviceBuffer = undefined,
    ws_buf: memory.DeviceBuffer = undefined,
    f16_arena: memory.DeviceBuffer = undefined,
    sk_bar: memory.DeviceBuffer = undefined,
    bufs_ready: bool = false,
    // Lazy GDN WY scratch (dynamically sized for nv)
    gdn_buf: memory.DeviceBuffer = undefined,
    gdn_ready: bool = false,
    plans: [max_plans]Entry = undefined,
    n_plans: usize = 0,
    w_cache: [max_w_cache]WeightCacheEntry = undefined,
    n_w_cache: usize = 0,
    w_cache_bytes: usize = 0,
    min_rows: usize = 256,
    w6_f16: bool = true,
    w6_sk: bool = true,
    w6_qsa: bool = true,
    w6_gdn: bool = true,
    w6_moe: bool = true,
    w6_fused_conv: bool = true,
    wy_cuts: bool = true,
    hoist_cast: bool = true,
    fuse_bf16_cast: bool = true,
    lt_autotune: bool = true,

    fn envBool(name: [*:0]const u8, default_val: bool) bool {
        if (std.c.getenv(name)) |raw| {
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        }
        return default_val;
    }

    fn enabled() bool {
        if (std.c.getenv("TF_QMMF_SM70_CUBLAS")) |raw| {
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        }
        return true;
    }

    pub fn tryInit(d: *const Driver, mod: Module) ?*Sm70Cublas {
        if (!enabled()) return null;
        if (kernels.built_sm != 70) {
            std.log.warn("sm70_cublas: disabled because binary was not built with -Dgpu=sm_70 (built_sm={any}); weight loaders pack standard qmmf/nvfp4 layout", .{kernels.built_sm});
            return null;
        }
        const cast_x = mod.function("tf_qmmf_cast_bf16_f16") catch return null;
        const cast_f32_bf16 = mod.function("tf_qmmf_cast_f32_bf16") catch return null;
        const cast_f16_bf16 = mod.function("tf_qmmf_cast_f16_bf16") catch return null;
        const deq_qpn6 = mod.function("tf_sm70_dequant_qpn6_f16") catch return null;
        const deq_qpn2 = mod.function("tf_sm70_dequant_qpn2_f16") catch return null;
        const deq_bf16 = mod.function("tf_qmmf_dequant_bf16_f16") catch return null;
        const reduce_sk = .{ mod.function("tf_sm70_reduce_sk_bf16") catch return null, mod.function("tf_sm70_reduce_sk_f32") catch return null };
        const crop_f32 = mod.function("tf_sm70_crop_f32") catch return null;
        const crop_f32_bf16 = mod.function("tf_sm70_crop_f32_bf16") catch null;

        const qpn6_w4_m8 = .{ mod.function("tf_sm70_qpn6_w4_m8_bf16") catch return null, mod.function("tf_sm70_qpn6_w4_m8_f32") catch return null };
        const qpn6_w4_m8_sk = mod.function("tf_sm70_qpn6_w4_m8_sk") catch return null;
        const qpn6_w4_m8_sk_fused = .{ mod.function("tf_sm70_qpn6_w4_m8_sk_bf16") catch return null, mod.function("tf_sm70_qpn6_w4_m8_sk_f32") catch return null };
        const qpn6_w8_m8 = .{ mod.function("tf_sm70_qpn6_w8_m8_bf16") catch return null, mod.function("tf_sm70_qpn6_w8_m8_f32") catch return null };
        const qpn6_w16_m8 = .{ mod.function("tf_sm70_qpn6_w16_m8_bf16") catch return null, mod.function("tf_sm70_qpn6_w16_m8_f32") catch return null };
        const qpn6_w8_m8_sk = mod.function("tf_sm70_qpn6_w8_m8_sk") catch return null;
        const qpn6_w8_m8_sk_fused = .{ mod.function("tf_sm70_qpn6_w8_m8_sk_bf16") catch return null, mod.function("tf_sm70_qpn6_w8_m8_sk_f32") catch return null };
        const qpn6_w8_m16 = .{ mod.function("tf_sm70_qpn6_w8_m16_bf16") catch return null, mod.function("tf_sm70_qpn6_w8_m16_f32") catch return null };
        const qpn6_w8_m16_sk = mod.function("tf_sm70_qpn6_w8_m16_sk") catch return null;
        const qpn6_w8_m16_sk_fused = .{ mod.function("tf_sm70_qpn6_w8_m16_sk_bf16") catch return null, mod.function("tf_sm70_qpn6_w8_m16_sk_f32") catch return null };

        const qpn2_w8_m8 = .{ mod.function("tf_sm70_qpn2_w8_m8_bf16") catch return null, mod.function("tf_sm70_qpn2_w8_m8_f32") catch return null };
        const qpn2_w16_m8 = .{ mod.function("tf_sm70_qpn2_w16_m8_bf16") catch return null, mod.function("tf_sm70_qpn2_w16_m8_f32") catch return null };
        const qpn2_w8_m8_sk = mod.function("tf_sm70_qpn2_w8_m8_sk") catch return null;
        const qpn2_w8_m8_sk_fused = .{ mod.function("tf_sm70_qpn2_w8_m8_sk_bf16") catch return null, mod.function("tf_sm70_qpn2_w8_m8_sk_f32") catch return null };
        const qpn2_w8_m16 = .{ mod.function("tf_sm70_qpn2_w8_m16_bf16") catch return null, mod.function("tf_sm70_qpn2_w8_m16_f32") catch return null };
        const qpn2_w8_m16_sk = mod.function("tf_sm70_qpn2_w8_m16_sk") catch return null;
        const qpn2_w8_m16_sk_fused = .{ mod.function("tf_sm70_qpn2_w8_m16_sk_bf16") catch return null, mod.function("tf_sm70_qpn2_w8_m16_sk_f32") catch return null };

        const moe_w13_4w = mod.function("tf_sm70_qpn2_moe_w13_4w") catch return null;
        const moe_w13_sk2 = mod.function("tf_sm70_qpn2_moe_w13_sk2") catch return null;
        const moe_w13_sk4 = mod.function("tf_sm70_qpn2_moe_w13_sk4") catch return null;
        const moe_w2_4w = mod.function("tf_sm70_qpn2_moe_w2_4w") catch return null;
        const moe_w2_sk1 = mod.function("tf_sm70_qpn2_moe_w2_sk1") catch return null;
        const moe_w2_sk2 = mod.function("tf_sm70_qpn2_moe_w2_sk2") catch return null;
        const moe_w13_pf = mod.function("tf_sm70_qpn2_moe_w13_pf") catch return null;
        const moe_w2_pf = mod.function("tf_sm70_qpn2_moe_w2_pf") catch return null;
        const moe_w13_4w_p2b = mod.function("tf_sm70_qpn2_p2b_moe_w13_4w") catch null;
        const moe_w2_4w_p2b = mod.function("tf_sm70_qpn2_p2b_moe_w2_4w") catch null;
        const moe_w13_pf_p2b = mod.function("tf_sm70_qpn2_p2b_moe_w13_pf") catch null;
        const moe_w2_pf_p2b = mod.function("tf_sm70_qpn2_p2b_moe_w2_pf") catch null;

        const gdn_wy_prep = mod.function("tf_sm70_gdn_wy_front_prep") catch return null;
        const gdn_wy_recur = mod.function("tf_sm70_gdn_wy_recur") catch return null;

        const qsa_dense_hmma = mod.function("tf_sm70_qsa_prefill_dense_hmma") catch return null;
        const qsa_sparse_hmma = mod.function("tf_sm70_qsa_prefill_sparse_hmma") catch return null;
        const hc_wb_norm = .{
            mod.function("tf_sm70_hc_wb_norm_0") catch return null,
            mod.function("tf_sm70_hc_wb_norm_moe") catch return null,
            mod.function("tf_sm70_hc_wb_norm_slices") catch return null,
        };
        const hc_wb_norm_pf = .{
            mod.function("tf_sm70_hc_wb_norm_moe_pf") catch return null,
            mod.function("tf_sm70_hc_wb_norm_slices_pf") catch return null,
        };
        const hc_dense_mix8 = mod.function("tf_sm70_hc_dense_mix8") catch return null;
        const hc_reduce_act_f16 = mod.function("tf_sm70_hc_reduce_act_f16") catch return null;
        const shared_swiglu_f16 = mod.function("tf_sm70_shared_swiglu_f16") catch return null;
        const qpn6_shared_gu_swiglu_m8 = mod.function("tf_sm70_qpn6_shared_gu_swiglu_m8") catch return null;
        const qsa_decode_splitkv_hmma = mod.function("tf_sm70_qsa_decode_splitkv_hmma") catch return null;
        const qsa_merge_gate_f16 = mod.function("tf_sm70_qsa_merge_gate_f16") catch return null;
        const gdn_rows_late_v4 = mod.function("tf_sm70_gdn_rows_late_v4") catch return null;
        const gdn_rows_v4 = mod.function("tf_sm70_gdn_rows_v4") catch return null;
        const gdn_norm_f16 = mod.function("tf_sm70_gdn_norm_f16") catch return null;
        const align_small = mod.function("tf_sm70_align_small") catch return null;
        const router_f16 = mod.function("tf_sm70_router_f16") catch return null;
        const gdn_front_shift = mod.function("tf_sm70_gdn_front_shift") catch null;

        var lt = cublaslt.Library.open() catch return null;
        const self = std.heap.page_allocator.create(Sm70Cublas) catch {
            lt.close();
            return null;
        };
        self.* = .{
            .d = d,
            .lt = lt,
            .cast_x = cast_x,
            .cast_f32_bf16 = cast_f32_bf16,
            .cast_f16_bf16 = cast_f16_bf16,
            .deq_qpn6 = deq_qpn6,
            .deq_qpn2 = deq_qpn2,
            .deq_bf16 = deq_bf16,
            .reduce_sk = reduce_sk,
            .crop_f32 = crop_f32,
            .crop_f32_bf16 = crop_f32_bf16,
            .qpn6_w4_m8 = qpn6_w4_m8,
            .qpn6_w4_m8_sk = qpn6_w4_m8_sk,
            .qpn6_w4_m8_sk_fused = qpn6_w4_m8_sk_fused,
            .qpn6_w8_m8 = qpn6_w8_m8,
            .qpn6_w16_m8 = qpn6_w16_m8,
            .qpn6_w8_m8_sk = qpn6_w8_m8_sk,
            .qpn6_w8_m8_sk_fused = qpn6_w8_m8_sk_fused,
            .qpn6_w8_m16 = qpn6_w8_m16,
            .qpn6_w8_m16_sk = qpn6_w8_m16_sk,
            .qpn6_w8_m16_sk_fused = qpn6_w8_m16_sk_fused,
            .qpn2_w8_m8 = qpn2_w8_m8,
            .qpn2_w16_m8 = qpn2_w16_m8,
            .qpn2_w8_m8_sk = qpn2_w8_m8_sk,
            .qpn2_w8_m8_sk_fused = qpn2_w8_m8_sk_fused,
            .qpn2_w8_m16 = qpn2_w8_m16,
            .qpn2_w8_m16_sk = qpn2_w8_m16_sk,
            .qpn2_w8_m16_sk_fused = qpn2_w8_m16_sk_fused,
            .moe_w13_4w = moe_w13_4w,
            .moe_w13_sk2 = moe_w13_sk2,
            .moe_w13_sk4 = moe_w13_sk4,
            .moe_w2_4w = moe_w2_4w,
            .moe_w2_sk1 = moe_w2_sk1,
            .moe_w2_sk2 = moe_w2_sk2,
            .moe_w13_pf = moe_w13_pf,
            .moe_w2_pf = moe_w2_pf,
            .moe_w13_4w_p2b = moe_w13_4w_p2b,
            .moe_w2_4w_p2b = moe_w2_4w_p2b,
            .moe_w13_pf_p2b = moe_w13_pf_p2b,
            .moe_w2_pf_p2b = moe_w2_pf_p2b,
            .gdn_wy_prep = gdn_wy_prep,
            .gdn_wy_recur = gdn_wy_recur,
            .qsa_dense_hmma = qsa_dense_hmma,
            .qsa_sparse_hmma = qsa_sparse_hmma,
            .hc_wb_norm = hc_wb_norm,
            .hc_wb_norm_pf = hc_wb_norm_pf,
            .hc_dense_mix8 = hc_dense_mix8,
            .hc_reduce_act_f16 = hc_reduce_act_f16,
            .shared_swiglu_f16 = shared_swiglu_f16,
            .qpn6_shared_gu_swiglu_m8 = qpn6_shared_gu_swiglu_m8,
            .qsa_decode_splitkv_hmma = qsa_decode_splitkv_hmma,
            .qsa_merge_gate_f16 = qsa_merge_gate_f16,
            .gdn_rows_late_v4 = gdn_rows_late_v4,
            .gdn_rows_v4 = gdn_rows_v4,
            .gdn_norm_f16 = gdn_norm_f16,
            .align_small = align_small,
            .router_f16 = router_f16,
            .gdn_front_shift = gdn_front_shift,
            .w6_f16 = envBool("TF_W6_F16", true),
            .w6_sk = envBool("TF_W6_SK", true),
            .w6_qsa = envBool("TF_W6_QSA", true),
            .w6_gdn = envBool("TF_W6_GDN", true),
            .w6_moe = envBool("TF_W6_MOE", true),
            .w6_fused_conv = envBool("TF_SM70_GDN_FUSED_CONV", true),
            .wy_cuts = envBool("TF_SM70_GDN_WY_CUTS", true),
            .hoist_cast = envBool("TF_SM70_HOIST_CAST", true),
            .fuse_bf16_cast = envBool("TF_SM70_FUSE_BF16_CAST", true),
            .lt_autotune = envBool("TF_SM70_LT_AUTOTUNE", false),
        };
        self.ensureBufs() catch {};
        return self;
    }

    pub fn clearWeightCache(self: *Sm70Cublas) void {
        for (self.w_cache[0..self.n_w_cache]) |*e| {
            e.ev.deinit();
            e.buf.free();
        }
        self.n_w_cache = 0;
        self.w_cache_bytes = 0;
    }

    pub fn deinit(self: *Sm70Cublas) void {
        self.clearWeightCache();
        for (self.plans[0..self.n_plans]) |*e| e.plan.deinit();
        if (self.gdn_ready) self.gdn_buf.free();
        if (self.bufs_ready) {
            self.sk_bar.free();
            self.f16_arena.free();
            self.ws_buf.free();
            self.y_buf.free();
            self.moe_x_buf.free();
            self.x_buf.free();
            self.w_buf.free();
        }
        self.lt.close();
        std.heap.page_allocator.destroy(self);
    }

    pub fn ensureBufs(self: *Sm70Cublas) !void {
        if (self.bufs_ready) return;
        var w_buf = try memory.DeviceBuffer.alloc(self.d, max_w_bytes);
        errdefer w_buf.free();
        var x_buf = try memory.DeviceBuffer.alloc(self.d, max_x_bytes);
        errdefer x_buf.free();
        var moe_x_buf = try memory.DeviceBuffer.alloc(self.d, max_moe_x_bytes);
        errdefer moe_x_buf.free();
        var y_buf = try memory.DeviceBuffer.alloc(self.d, max_y_bytes);
        errdefer y_buf.free();
        var ws_buf = try memory.DeviceBuffer.alloc(self.d, ws_bytes);
        errdefer ws_buf.free();
        var f16_arena = try memory.DeviceBuffer.alloc(self.d, f16_arena_bytes);
        errdefer f16_arena.free();
        var sk_bar = try memory.DeviceBuffer.alloc(self.d, sk_bar_bytes);
        errdefer sk_bar.free();
        try self.d.check(self.d.api.cuMemsetD8_v2(sk_bar.ptr, 0, sk_bar_bytes), "cuMemsetD8");
        self.w_buf = w_buf;
        self.x_buf = x_buf;
        self.moe_x_buf = moe_x_buf;
        self.y_buf = y_buf;
        self.ws_buf = ws_buf;
        self.f16_arena = f16_arena;
        self.sk_bar = sk_bar;
        self.bufs_ready = true;
    }

    pub fn f16Norm(self: *const Sm70Cublas) u64 {
        return self.f16_arena.ptr + f16_off_norm;
    }
    pub fn f16Act(self: *const Sm70Cublas) u64 {
        return self.f16_arena.ptr + f16_off_act;
    }
    pub fn f16Mixed(self: *const Sm70Cublas) u64 {
        return self.f16_arena.ptr + f16_off_mixed;
    }
    pub fn f16Gout(self: *const Sm70Cublas) u64 {
        return self.f16_arena.ptr + f16_off_gout;
    }
    pub fn f16Ao(self: *const Sm70Cublas) u64 {
        return self.f16_arena.ptr + f16_off_ao;
    }
    pub fn f16ShAct(self: *const Sm70Cublas) u64 {
        return self.f16_arena.ptr + f16_off_sh_act;
    }
    pub fn f16Many(self: *const Sm70Cublas) u64 {
        return self.f16_arena.ptr + f16_off_many;
    }

    pub fn castXToF16(self: *Sm70Cublas, s: Stream, src: u64, dst: u64, rows: usize, k: usize, ldx: usize) !void {
        try self.ensureBufs();
        try self.castBf16ToF16(s, src, dst, rows, k, ldx);
    }

    fn ensureGdnBuf(self: *Sm70Cublas, nv: usize) !void {
        const nc_max = gdn_chunk_rows / 32;
        const tensor_bytes = nv * nc_max * 32 * 128 * 2;
        const g_bytes = nv * nc_max * 32 * 4;
        const need = 4 * tensor_bytes + g_bytes;
        if (self.gdn_ready and self.gdn_buf.len >= need) return;
        if (self.gdn_ready) {
            self.gdn_buf.free();
            self.gdn_ready = false;
        }
        self.gdn_buf = try memory.DeviceBuffer.alloc(self.d, need);
        self.gdn_ready = true;
    }

    fn getCachedBf16WeightF16(self: *Sm70Cublas, s: Stream, w_bf16: u64, rows: usize, pad_rows: usize, k: usize) !?u64 {
        if (!self.hoist_cast or w_bf16 == 0) return null;
        var cap_status: @import("abi.zig").CaptureStatus = .none;
        if (s.d.api.cuStreamIsCapturing(s.handle, &cap_status) != 0 or cap_status != .none) return null;
        const r32: u32 = @intCast(rows);
        const p32: u32 = @intCast(pad_rows);
        const k32: u32 = @intCast(k);
        for (self.w_cache[0..self.n_w_cache]) |e| {
            if (e.src == w_bf16 and e.rows == r32 and e.pad_rows == p32 and e.k == k32) {
                try s.wait(e.ev);
                return e.buf.ptr;
            }
        }
        const need = pad_rows * k * 2;
        if (self.n_w_cache >= max_w_cache or self.w_cache_bytes + need > max_w_cache_bytes) return null;
        var buf = memory.DeviceBuffer.alloc(self.d, need) catch return null;
        errdefer buf.free();
        var ev = stream_.Event.init(self.d, false) catch return null;
        errdefer ev.deinit();
        try self.castBf16ToF16(s, w_bf16, buf.ptr, rows, k, k);
        if (pad_rows > rows) {
            try s.d.check(s.d.api.cuMemsetD8Async(buf.ptr + rows * k * 2, 0, (pad_rows - rows) * k * 2, s.handle), "cuMemsetD8Async");
        }
        try ev.record(s);
        self.w_cache[self.n_w_cache] = .{ .src = w_bf16, .rows = r32, .pad_rows = p32, .k = k32, .buf = buf, .ev = ev };
        self.n_w_cache += 1;
        self.w_cache_bytes += need;
        return buf.ptr;
    }

    fn getPlan(self: *Sm70Cublas, s: Stream, key: PlanKey) !*const cublaslt.Linear {
        for (self.plans[0..self.n_plans]) |*e| {
            if (e.key.m == key.m and e.key.n == key.n and e.key.k == key.k and e.key.dt == key.dt) {
                return &e.plan;
            }
        }
        const y_elem: usize = if (key.dt == .f32) 4 else 2;
        const can_tune = self.lt_autotune and self.bufs_ready and
            (@as(usize, key.m) * @as(usize, key.n) * y_elem <= max_y_bytes) and
            (@as(usize, key.m) * @as(usize, key.k) * 2 <= max_x_bytes) and
            (@as(usize, key.n) * @as(usize, key.k) * 2 <= max_w_bytes);
        const plan = if (can_tune)
            try cublaslt.Linear.initTypedTuned(&self.lt, key.m, key.n, key.k, .f16, key.dt, ws_bytes, .none, &self.d.api, self.x_buf.ptr, self.w_buf.ptr, self.y_buf.ptr, self.ws_buf.ptr, s.handle)
        else
            try cublaslt.Linear.initTyped(&self.lt, key.m, key.n, key.k, .f16, key.dt, ws_bytes, .none);
        if (self.n_plans < max_plans) {
            self.plans[self.n_plans] = .{ .key = key, .plan = plan };
            self.n_plans += 1;
            return &self.plans[self.n_plans - 1].plan;
        }
        self.plans[0].plan.deinit();
        self.plans[0] = .{ .key = key, .plan = plan };
        return &self.plans[0].plan;
    }

    fn castBf16ToF16(self: *Sm70Cublas, s: Stream, src: u64, dst: u64, rows: usize, k: usize, ldx: usize) !void {
        const units = if (ldx == k and (k & 7) == 0) rows * (k / 8) else rows * (k / 2);
        const grid_x: u32 = @intCast(@max(@as(usize, 1), @min((units + 255) / 256, 65535)));
        var ax: launch_.Args = .{};
        ax.add(src);
        ax.add(dst);
        ax.add(@as(i32, @intCast(rows)));
        ax.add(@as(i32, @intCast(k)));
        ax.add(@as(i32, @intCast(ldx)));
        try launch_.launch(self.cast_x, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 256 } }, s, &ax);
    }

    /// Run high-occupancy QPN6 v3 (E2M3) or QPN2 v3 (NVFP4) decode/verify GEMM with pre-cast or native FP16 X + single-kernel barrier Split-K!
    fn runQpnDenseImpl(self: *Sm70Cublas, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out, x_is_f16: bool) !void {
        try self.ensureBufs();
        const is_fp4 = (w.mode == .fp4);
        const oi: usize = if (out == .f32) 1 else 0;
        const elem_bytes: usize = if (out == .f32) 4 else 2;
        const tiles: u32 = @intCast((@as(usize, w.n) + 31) / 32);
        const kg: usize = @as(usize, w.k) / (if (is_fp4) @as(usize, 16) else @as(usize, 32));
        const ldx_eff: usize = if (m == 1) w.k else ldx;

        const hoist_x_slab = self.hoist_cast and !x_is_f16 and m > 16;
        const hoist_max_rows: usize = @max(@as(usize, 16), max_x_bytes / (@as(usize, w.k) * 2));
        var cast_r0: usize = 0;
        var cast_r1: usize = 0;

        var r0: usize = 0;
        while (r0 < m) {
            const rem = m - r0;
            const cm: usize = if (rem <= 8) rem else @min(rem, 16);
            const x_ptr = x + r0 * ldx_eff * 2;
            const y_ptr = y + r0 * @as(usize, w.n) * elem_bytes;

            // Round 5 80-SM 1-wave Split-K + M>=2 tiles=64 sk=2 + M=1 sk=1 dispatch on V100:
            const use_w4_qpn6 = (!is_fp4 and cm <= 8);
            const sk_grid: u32 = if (cm <= 8) blk_sk: {
                if (tiles <= 12 and kg >= 128) break :blk_sk @min(@as(u32, 8), 80 / tiles); // tiles=9 -> sk=8 (72 CTAs, 1 wave!)
                if (tiles <= 24 and kg >= 64) break :blk_sk 4; // tiles=16 -> sk=4 (64 CTAs, 1 wave, 4 g/warp!)
                if (!is_fp4 and cm >= 2 and tiles == 64 and kg >= 64) break :blk_sk 2; // M=2..8 out_proj/o_proj -> 128 CTAs (M=1 stays sk=1!)
                break :blk_sk 1;
            } else blk_sk16: {
                if (tiles <= 24 and kg >= 64) break :blk_sk16 4;
                break :blk_sk16 1;
            };
            const use_sk = (sk_grid > 1 and tiles <= 4096 and (@as(usize, sk_grid) * cm * @as(usize, w.n) * 4 <= max_y_bytes));

            // Fast lane: when X is already contiguous FP16 (emitted by producer), ZERO cast launch!
            // When TF_SM70_HOIST_CAST=1 and m > 16, cast a full slab once above the 16-row strip loop!
            const x_f16_ptr: u64 = if (x_is_f16 and ldx_eff == w.k) x_ptr else if (hoist_x_slab) blk_hoist: {
                if (r0 >= cast_r1) {
                    const slab = @min(m - r0, hoist_max_rows);
                    try self.castBf16ToF16(s, x + r0 * ldx_eff * 2, self.x_buf.ptr, slab, w.k, ldx_eff);
                    cast_r0 = r0;
                    cast_r1 = r0 + slab;
                }
                break :blk_hoist self.x_buf.ptr + (r0 - cast_r0) * @as(usize, w.k) * 2;
            } else blk_cast: {
                try self.castBf16ToF16(s, x_ptr, self.x_buf.ptr, cm, w.k, ldx_eff);
                break :blk_cast self.x_buf.ptr;
            };

            if (use_sk) {
                const sk_threads: u32 = if (use_w4_qpn6) 128 else 256;
                if (self.w6_sk and tiles <= 24 and (tiles * sk_grid) <= 80) {
                    // Single-Kernel Barrier Split-K (strictly 1-wave <= 80 CTAs on V100 -> deadlock-free, 0 reduce_sk launches!)
                    const f = if (is_fp4)
                        (if (cm <= 8) self.qpn2_w8_m8_sk_fused[oi] else self.qpn2_w8_m16_sk_fused[oi])
                    else if (use_w4_qpn6)
                        self.qpn6_w4_m8_sk_fused[oi]
                    else
                        (if (cm <= 8) self.qpn6_w8_m8_sk_fused[oi] else self.qpn6_w8_m16_sk_fused[oi]);
                    var a: launch_.Args = .{};
                    a.add(w.codes);
                    a.add(w.scales);
                    if (is_fp4) a.add(w.scale);
                    a.add(x_f16_ptr);
                    a.add(self.y_buf.ptr);
                    a.add(y_ptr);
                    a.add(self.sk_bar.ptr);
                    a.add(@as(i32, @intCast(cm)));
                    a.add(@as(i32, @intCast(w.n)));
                    a.add(@as(i32, @intCast(w.k)));
                    if (!is_fp4) a.add(@as(i32, @intCast(w.npad)));
                    try launch_.launch(f, .{ .grid = .{ .x = tiles, .y = sk_grid }, .block = .{ .x = sk_threads } }, s, &a);
                } else {
                    const f = if (is_fp4)
                        (if (cm <= 8) self.qpn2_w8_m8_sk else self.qpn2_w8_m16_sk)
                    else if (use_w4_qpn6)
                        self.qpn6_w4_m8_sk
                    else
                        (if (cm <= 8) self.qpn6_w8_m8_sk else self.qpn6_w8_m16_sk);
                    var a: launch_.Args = .{};
                    a.add(w.codes);
                    a.add(w.scales);
                    if (is_fp4) a.add(w.scale);
                    a.add(x_f16_ptr);
                    a.add(self.y_buf.ptr);
                    a.add(@as(i32, @intCast(cm)));
                    a.add(@as(i32, @intCast(w.n)));
                    a.add(@as(i32, @intCast(w.k)));
                    if (!is_fp4) a.add(@as(i32, @intCast(w.npad)));
                    try launch_.launch(f, .{ .grid = .{ .x = tiles, .y = sk_grid }, .block = .{ .x = sk_threads } }, s, &a);
                    const total = cm * @as(usize, w.n);
                    var ar: launch_.Args = .{};
                    ar.add(self.y_buf.ptr);
                    ar.add(y_ptr);
                    ar.add(@as(i32, @intCast(total)));
                    ar.add(@as(i32, @intCast(sk_grid)));
                    ar.add(@as(f32, 1.0));
                    try launch_.launch(self.reduce_sk[oi], .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, s, &ar);
                }
            } else {
                const use_w16 = (is_fp4 and cm <= 8 and tiles <= 64 and kg >= 16);
                const f = if (is_fp4)
                    (if (use_w16) self.qpn2_w16_m8[oi] else if (cm <= 8) self.qpn2_w8_m8[oi] else self.qpn2_w8_m16[oi])
                else if (use_w4_qpn6)
                    self.qpn6_w4_m8[oi]
                else
                    (if (cm <= 8) self.qpn6_w8_m8[oi] else self.qpn6_w8_m16[oi]);
                const threads: u32 = if (use_w16) 512 else if (use_w4_qpn6) 128 else 256;
                var a: launch_.Args = .{};
                a.add(w.codes);
                a.add(w.scales);
                if (is_fp4) a.add(w.scale);
                a.add(x_f16_ptr);
                a.add(y_ptr);
                a.add(@as(i32, @intCast(cm)));
                a.add(@as(i32, @intCast(w.n)));
                a.add(@as(i32, @intCast(w.k)));
                if (!is_fp4) a.add(@as(i32, @intCast(w.npad)));
                try launch_.launch(f, .{ .grid = .{ .x = tiles }, .block = .{ .x = threads } }, s, &a);
            }
            r0 += cm;
        }
    }

    /// Volta sm_70 dense dispatch (BF16 X input).
    pub fn tryMatmul(self: *Sm70Cublas, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out) !bool {
        if (kernels.built_sm != 70) return false;
        if (w.k == 0 or (w.k % 32) != 0) return false;
        const n_pad16: usize = (@as(usize, w.n) + 15) & ~@as(usize, 15);
        const min_cublas_n: usize = if (self.hoist_cast) 32 else 256;
        const can_cublas = m >= self.min_rows and w.n >= min_cublas_n and (w.k % 64) == 0 and
            (w.mode == .e2m3 or w.mode == .fp4 or (w.mode == .bf16 and (w.n & 15) == 0)) and
            (n_pad16 * @as(usize, w.k) * 2 <= max_w_bytes);

        if (can_cublas) {
            if (try self.tryCublasPrefill(s, x, ldx, m, w, y, out)) return true;
        }
        if (w.mode == .e2m3 or w.mode == .fp4) {
            try self.runQpnDenseImpl(s, x, ldx, m, w, y, out, false);
            return true;
        }
        return false;
    }

    /// Volta sm_70 native FP16-input dense dispatch (M <= 16 fast lane, zero BF16->FP16 cast!).
    pub fn tryMatmulF16(self: *Sm70Cublas, s: Stream, x_f16: u64, m: usize, w: q.Weight, y: u64, out: q.Out) !bool {
        if (kernels.built_sm != 70) return false;
        if (!self.w6_f16 or w.k == 0 or (w.k % 32) != 0 or m == 0 or m > f16_max_rows) return false;
        if (w.mode == .e2m3 or w.mode == .fp4) {
            try self.runQpnDenseImpl(s, x_f16, w.k, m, w, y, out, true);
            return true;
        }
        return false;
    }

    /// Volta sm_70 contiguous row-major BF16 [N, K] prefill via cuBLASLt FP16 HMMA.884 (used by Inkling-2-Mini!).
    pub fn tryMatmulRowMajorBf16(self: *Sm70Cublas, s: Stream, x: u64, m: usize, w_bf16: u64, n: usize, k: usize, y: u64, out_bf16: bool) !bool {
        if (kernels.built_sm != 70) return false;
        if (m < 17 or n < 256 or (n & 15) != 0 or (k % 64) != 0) return false;
        if (n * k * 2 > max_w_bytes) return false;
        // Always accumulate and output FP32 from cuBLASLt before casting to BF16:
        // FP16 output saturates/overflows at +-65504 on Qwen4/Inkling prefill activations.
        const dt: cublaslt.DataType = .f32;
        const y_elem_bytes: usize = 4;
        const m_pad_need: usize = (m + 15) & ~@as(usize, 15);
        const max_chunk_m_x = max_x_bytes / (k * 2);
        const max_chunk_m_y = if (out_bf16) (max_y_bytes / (n * y_elem_bytes)) else m_pad_need;
        const max_chunk_m_raw = @min(m_pad_need, @min(max_chunk_m_x, max_chunk_m_y));
        if (max_chunk_m_raw < 32) return false;
        const max_chunk_m = if (max_chunk_m_raw < m) ((max_chunk_m_raw / 64) * 64) else max_chunk_m_raw;
        if (max_chunk_m < 32) return false;
        self.ensureBufs() catch return false;

        const w_f16_ptr: u64 = (try self.getCachedBf16WeightF16(s, w_bf16, n, n, k)) orelse blk_wc: {
            try self.castBf16ToF16(s, w_bf16, self.w_buf.ptr, n, k, k);
            break :blk_wc self.w_buf.ptr;
        };
        const out_elem_bytes: usize = if (out_bf16) 2 else 4;
        var r0: usize = 0;
        while (r0 < m) {
            const cm = @min(max_chunk_m, m - r0);
            const cm_gemm: usize = (cm + 15) & ~@as(usize, 15);
            const need_y_scratch = out_bf16 or (cm_gemm > cm);
            if (cm_gemm * k * 2 > max_x_bytes) return false;
            if (need_y_scratch and cm_gemm * n * y_elem_bytes > max_y_bytes) return false;
            const x_ptr = x + r0 * k * 2;
            const y_ptr = y + r0 * n * out_elem_bytes;
            try self.castBf16ToF16(s, x_ptr, self.x_buf.ptr, cm, k, k);
            if (cm_gemm > cm) {
                try s.d.check(s.d.api.cuMemsetD8Async(self.x_buf.ptr + cm * k * 2, 0, (cm_gemm - cm) * k * 2, s.handle), "cuMemsetD8Async");
            }
            const plan = self.getPlan(s, .{ .m = @intCast(cm_gemm), .n = @intCast(n), .k = @intCast(k), .dt = dt }) catch return false;
            const gemm_dst = if (need_y_scratch) self.y_buf.ptr else y_ptr;
            try plan.runScaled(1.0, self.x_buf.ptr, w_f16_ptr, gemm_dst, self.ws_buf.ptr, ws_bytes, s.handle);
            if (out_bf16) {
                const total = cm * n;
                const pairs = total / 2;
                const grid_x: u32 = @intCast(@min((pairs + 255) / 256, 65535));
                var ac: launch_.Args = .{};
                ac.add(self.y_buf.ptr);
                ac.add(y_ptr);
                ac.add(@as(i64, @intCast(total)));
                const fn_cast = if (dt == .f32) self.cast_f32_bf16 else self.cast_f16_bf16;
                try launch_.launch(fn_cast, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 256 } }, s, &ac);
            } else if (cm_gemm > cm) {
                try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(y_ptr, self.y_buf.ptr, cm * n * 4, s.handle), "cuMemcpyDtoDAsync");
            }
            r0 += cm;
        }
        return true;
    }

    fn tryCublasPrefill(self: *Sm70Cublas, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out) !bool {
        const need_cast = (out == .bf16);
        const pad_n = (w.mode == .e2m3 or w.mode == .fp4) and ((w.n & 15) != 0);
        if (need_cast and pad_n and self.crop_f32_bf16 == null) return false;
        const n_gemm: u32 = if (pad_n) ((w.n + 15) & ~@as(u32, 15)) else w.n;
        // Always accumulate and output FP32 from cuBLASLt before casting to BF16:
        // FP16 output saturates/overflows at +-65504 on Qwen4/Inkling prefill activations.
        const dt: cublaslt.DataType = .f32;
        const y_elem_bytes: usize = 4;
        const need_y_buf = need_cast or pad_n;
        const max_chunk_m_x = max_x_bytes / (@as(usize, w.k) * 2);
        const max_chunk_m_y = if (need_y_buf) (max_y_bytes / (@as(usize, n_gemm) * y_elem_bytes)) else m;
        const max_chunk_m_raw = @min(m, @min(max_chunk_m_x, max_chunk_m_y));
        if (max_chunk_m_raw < 64) return false;
        const max_chunk_m = if (max_chunk_m_raw < m) ((max_chunk_m_raw / 64) * 64) else max_chunk_m_raw;

        self.ensureBufs() catch return false;

        // 1. Dequant W -> contiguous row-major [n_gemm, K] FP16 ONCE for all M strips.
        if (w.mode == .e2m3) {
            const total_blks = ((@as(usize, n_gemm) + 31) / 32) * (@as(usize, w.k) / 32);
            var aw: launch_.Args = .{};
            aw.add(w.codes);
            aw.add(w.scales);
            aw.add(self.w_buf.ptr);
            aw.add(@as(i32, @intCast(w.n)));
            aw.add(@as(i32, @intCast(n_gemm)));
            aw.add(@as(i32, @intCast(w.k)));
            aw.add(@as(i32, @intCast(w.npad)));
            try launch_.launch(self.deq_qpn6, .{ .grid = .{ .x = @intCast((total_blks + 3) / 4) }, .block = .{ .x = 128 } }, s, &aw);
        } else if (w.mode == .fp4) {
            const total_blks = ((@as(usize, n_gemm) + 31) / 32) * (@as(usize, w.k) / 16);
            var aw: launch_.Args = .{};
            aw.add(w.codes);
            aw.add(w.scales);
            aw.add(self.w_buf.ptr);
            aw.add(@as(i32, @intCast(w.n)));
            aw.add(@as(i32, @intCast(n_gemm)));
            aw.add(@as(i32, @intCast(w.k)));
            try launch_.launch(self.deq_qpn2, .{ .grid = .{ .x = @intCast((total_blks + 3) / 4) }, .block = .{ .x = 128 } }, s, &aw);
        } else {
            const tiles = ((@as(usize, w.n) + 63) / 64) * (@as(usize, w.k) / 64);
            var aw: launch_.Args = .{};
            aw.add(w.codes);
            aw.add(self.w_buf.ptr);
            aw.add(@as(i32, @intCast(w.n)));
            aw.add(@as(i32, @intCast(w.k)));
            try launch_.launch(self.deq_bf16, .{ .grid = .{ .x = @intCast(tiles) }, .block = .{ .x = 256 } }, s, &aw);
        }

        const alpha: f32 = if (w.mode == .fp4) w.scale * 128.0 else w.scale;
        const out_elem_bytes: usize = if (need_cast) 2 else 4;
        var r0: usize = 0;
        while (r0 < m) {
            const cm = @min(max_chunk_m, m - r0);
            const x_ptr = x + r0 * ldx * 2;
            const y_ptr = y + r0 * @as(usize, w.n) * out_elem_bytes;

            try self.castBf16ToF16(s, x_ptr, self.x_buf.ptr, cm, w.k, ldx);
            const plan = self.getPlan(s, .{ .m = @intCast(cm), .n = n_gemm, .k = w.k, .dt = dt }) catch return false;

            const gemm_dst = if (need_y_buf) self.y_buf.ptr else y_ptr;
            try plan.runScaled(alpha, self.x_buf.ptr, self.w_buf.ptr, gemm_dst, self.ws_buf.ptr, ws_bytes, s.handle);

            if (need_cast and pad_n) {
                const total = cm * @as(usize, w.n);
                var ac: launch_.Args = .{};
                ac.add(self.y_buf.ptr);
                ac.add(y_ptr);
                ac.add(@as(i32, @intCast(cm)));
                ac.add(@as(i32, @intCast(w.n)));
                ac.add(@as(i32, @intCast(n_gemm)));
                try launch_.launch(self.crop_f32_bf16.?, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, s, &ac);
            } else if (need_cast) {
                const total = cm * @as(usize, w.n);
                const pairs = total / 2;
                const grid_x: u32 = @intCast(@max(@as(usize, 1), @min((pairs + 255) / 256, 65535)));
                var ac: launch_.Args = .{};
                ac.add(self.y_buf.ptr);
                ac.add(y_ptr);
                ac.add(@as(i64, @intCast(total)));
                const fn_cast = if (dt == .f32) self.cast_f32_bf16 else self.cast_f16_bf16;
                try launch_.launch(fn_cast, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 256 } }, s, &ac);
            } else if (pad_n) {
                const total = cm * @as(usize, w.n);
                var ac: launch_.Args = .{};
                ac.add(self.y_buf.ptr);
                ac.add(y_ptr);
                ac.add(@as(i32, @intCast(cm)));
                ac.add(@as(i32, @intCast(w.n)));
                ac.add(@as(i32, @intCast(n_gemm)));
                try launch_.launch(self.crop_f32, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, s, &ac);
            }
            r0 += cm;
        }
        return true;
    }

    /// Volta sm_70 cuBLASLt Router GEMM (n >= 64): replaces 35.8 ms scalar tf_route_logits_wide with ~1.5 ms HMMA!
    pub fn runRouterGemm(self: *Sm70Cublas, s: Stream, x_bf16: u64, w_bf16: u64, out_f32: u64, n: usize, e_rows: usize, dims: usize) !bool {
        const n_pad8: usize = (e_rows + 7) & ~@as(usize, 7);
        if (n_pad8 * dims * 2 > max_w_bytes or n * dims * 2 > max_x_bytes or n * n_pad8 * 4 > max_y_bytes) return false;
        self.ensureBufs() catch return false;
        // Cast W [e_rows, dims] BF16 -> FP16 (cached across chunks when TF_SM70_HOIST_CAST=1), zero-pad rows e_rows..n_pad8-1
        const w_f16_ptr: u64 = (try self.getCachedBf16WeightF16(s, w_bf16, e_rows, n_pad8, dims)) orelse blk_rw: {
            try self.castBf16ToF16(s, w_bf16, self.w_buf.ptr, e_rows, dims, dims);
            if (n_pad8 > e_rows) {
                try s.d.check(s.d.api.cuMemsetD8Async(self.w_buf.ptr + e_rows * dims * 2, 0, (n_pad8 - e_rows) * dims * 2, s.handle), "cuMemsetD8Async");
            }
            break :blk_rw self.w_buf.ptr;
        };
        try self.castBf16ToF16(s, x_bf16, self.x_buf.ptr, n, dims, dims);
        const plan = self.getPlan(s, .{ .m = @intCast(n), .n = @intCast(n_pad8), .k = @intCast(dims), .dt = .f32 }) catch return false;
        try plan.runScaled(1.0, self.x_buf.ptr, w_f16_ptr, self.y_buf.ptr, self.ws_buf.ptr, ws_bytes, s.handle);
        const total = n * e_rows;
        var ac: launch_.Args = .{};
        ac.add(self.y_buf.ptr);
        ac.add(out_f32);
        ac.add(@as(i32, @intCast(n)));
        ac.add(@as(i32, @intCast(e_rows)));
        ac.add(@as(i32, @intCast(n_pad8)));
        try launch_.launch(self.crop_f32, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, s, &ac);
        return true;
    }

    /// Volta sm_70 zero-shuffle QPN2-MoE v2 (Decode pt=8 FP16-X 4-warp + Prefill pt=64 RGRP=4).
    /// When x_f16 != 0 and n <= 16, reads pre-emitted FP16 X directly (zero castBf16ToF16 launch!).
    pub fn runQpn2Moe(
        self: *Sm70Cublas,
        s: Stream,
        x_bf16: u64,
        x_f16: u64,
        l: experts.Layer,
        plan: grouped.Plan,
        moe_act: u64,
        y_f32: u64,
        n: usize,
        items: usize,
        slots: usize,
        skip: i32,
    ) !void {
        if (items == 0) return;
        try self.ensureBufs();
        const ni = l.width;
        const dims = l.dims;
        const x_ptr: u64 = if (self.w6_f16 and x_f16 != 0 and n <= f16_max_rows) x_f16 else blk_c: {
            if (n * dims * 2 > max_moe_x_bytes) return error.OutOfMemory;
            try self.castBf16ToF16(s, x_bf16, self.moe_x_buf.ptr, n, dims, dims);
            break :blk_c self.moe_x_buf.ptr;
        };

        if (n <= 32) {
            const nt_up: u32 = @intCast(ni / 32);
            const nt_dn: u32 = @intCast(dims / 32);
            var a1: launch_.Args = .{};
            a1.add(l.up);
            a1.add(l.up_scale);
            a1.add(x_ptr);
            a1.add(plan.items);
            a1.add(plan.counts);
            a1.add(plan.members);
            a1.add(moe_act);
            a1.add(@as(i32, @intCast(ni)));
            a1.add(@as(i32, @intCast(dims)));
            a1.add(@as(i32, @intCast(slots)));
            a1.add(skip);

            if (n == 1 or n <= 16) {
                try launch_.launch(self.moe_w13_sk4, .{ .grid = .{ .x = nt_up, .y = @intCast(items) }, .block = .{ .x = 128 } }, s, &a1);
            } else {
                try launch_.launch(self.moe_w13_sk2, .{ .grid = .{ .x = nt_up, .y = @intCast(items) }, .block = .{ .x = 64 } }, s, &a1);
            }

            var a2: launch_.Args = .{};
            a2.add(l.down);
            a2.add(l.down_scale);
            a2.add(moe_act);
            a2.add(plan.items);
            a2.add(plan.counts);
            a2.add(plan.members);
            a2.add(y_f32);
            a2.add(@as(i32, @intCast(dims)));
            a2.add(@as(i32, @intCast(ni)));
            a2.add(skip);
            if (n <= 16) {
                // Zero-SMEM, zero-__syncthreads() 1-warp/tile SPLITK=1: 64*items CTAs saturate all 80 SMs!
                try launch_.launch(self.moe_w2_sk1, .{ .grid = .{ .x = nt_dn, .y = @intCast(items) }, .block = .{ .x = 32 } }, s, &a2);
            } else {
                try launch_.launch(self.moe_w2_4w, .{ .grid = .{ .x = (nt_dn + 3) / 4, .y = @intCast(items) }, .block = .{ .x = 128 } }, s, &a2);
            }
            return;
        }

        // Prefill path (pt = 64 -> RGRP = 4 = 32 rows/CTA -> rblks = 2)
        const n_ctas_up: u32 = @intCast(((ni / 32) + 3) / 4);
        const n_ctas_dn: u32 = @intCast(((dims / 32) + 3) / 4);
        var a1: launch_.Args = .{};
        a1.add(l.up);
        a1.add(l.up_scale);
        a1.add(x_ptr);
        a1.add(plan.items);
        a1.add(plan.counts);
        a1.add(plan.members);
        a1.add(moe_act);
        a1.add(@as(i32, @intCast(ni)));
        a1.add(@as(i32, @intCast(dims)));
        a1.add(@as(i32, @intCast(slots)));
        a1.add(skip);
        try launch_.launch(self.moe_w13_pf, .{ .grid = .{ .x = n_ctas_up * 2, .y = @intCast(items) }, .block = .{ .x = 128 } }, s, &a1);

        var a2: launch_.Args = .{};
        a2.add(l.down);
        a2.add(l.down_scale);
        a2.add(moe_act);
        a2.add(plan.items);
        a2.add(plan.counts);
        a2.add(plan.members);
        a2.add(y_f32);
        a2.add(@as(i32, @intCast(dims)));
        a2.add(@as(i32, @intCast(ni)));
        a2.add(skip);
        try launch_.launch(self.moe_w2_pf, .{ .grid = .{ .x = n_ctas_dn * 2, .y = @intCast(items) }, .block = .{ .x = 128 } }, s, &a2);
    }

    pub fn hasPlus2b(self: *const Sm70Cublas) bool {
        return self.moe_w13_4w_p2b != null and self.moe_w2_4w_p2b != null and
            self.moe_w13_pf_p2b != null and self.moe_w2_pf_p2b != null;
    }

    /// SiOQ v0.9.2 DynaMoE Volta sm_70 native QPN2 +2b HMMA.884 Tensor Core MoE (Decode pt=8 + Prefill pt=64).
    /// Guaranteed 0-B parity between plain decode (n=1) and MTP/DFlash verify (n=2..32) with zero Split-K drift!
    pub fn runQpn2MoePlus2b(
        self: *Sm70Cublas,
        s: Stream,
        x_bf16: u64,
        x_f16: u64,
        l: experts.Layer,
        plan: grouped.Plan,
        moe_act: u64,
        y_f32: u64,
        n: usize,
        items: usize,
        slots: usize,
        skip: i32,
        ref_up: u64,
        ref_dn: u64,
        slot_map: u64,
    ) !void {
        if (items == 0) return;
        try self.ensureBufs();
        const ni = l.width;
        const dims = l.dims;
        const x_ptr: u64 = if (self.w6_f16 and x_f16 != 0 and n <= f16_max_rows) x_f16 else blk_c: {
            if (n * dims * 2 > max_moe_x_bytes) return error.OutOfMemory;
            try self.castBf16ToF16(s, x_bf16, self.moe_x_buf.ptr, n, dims, dims);
            break :blk_c self.moe_x_buf.ptr;
        };

        const n_ctas_up: u32 = @intCast(((ni / 32) + 3) / 4);
        const n_ctas_dn: u32 = @intCast(((dims / 32) + 3) / 4);

        var a1: launch_.Args = .{};
        a1.add(l.up);
        a1.add(l.up_scale);
        a1.add(x_ptr);
        a1.add(plan.items);
        a1.add(plan.counts);
        a1.add(plan.members);
        a1.add(moe_act);
        a1.add(@as(i32, @intCast(ni)));
        a1.add(@as(i32, @intCast(dims)));
        a1.add(@as(i32, @intCast(slots)));
        a1.add(skip);
        a1.add(ref_up);
        a1.add(slot_map);

        var a2: launch_.Args = .{};
        a2.add(l.down);
        a2.add(l.down_scale);
        a2.add(moe_act);
        a2.add(plan.items);
        a2.add(plan.counts);
        a2.add(plan.members);
        a2.add(y_f32);
        a2.add(@as(i32, @intCast(dims)));
        a2.add(@as(i32, @intCast(ni)));
        a2.add(skip);
        a2.add(ref_dn);
        a2.add(slot_map);

        if (n <= 32) {
            try launch_.launch(self.moe_w13_4w_p2b.?, .{ .grid = .{ .x = n_ctas_up, .y = @intCast(items) }, .block = .{ .x = 128 } }, s, &a1);
            try launch_.launch(self.moe_w2_4w_p2b.?, .{ .grid = .{ .x = n_ctas_dn, .y = @intCast(items) }, .block = .{ .x = 128 } }, s, &a2);
        } else {
            try launch_.launch(self.moe_w13_pf_p2b.?, .{ .grid = .{ .x = n_ctas_up * 2, .y = @intCast(items) }, .block = .{ .x = 128 } }, s, &a1);
            try launch_.launch(self.moe_w2_pf_p2b.?, .{ .grid = .{ .x = n_ctas_dn * 2, .y = @intCast(items) }, .block = .{ .x = 128 } }, s, &a2);
        }
    }

    /// Volta sm_70 vectorized 4-CTA-per-row HC writeback+norm (D=2048, S=4) with dual FP16 emission when norm_f16 != 0.
    pub fn runHcWbNorm(
        self: *Sm70Cublas,
        s: Stream,
        mode: u32,
        h_in: u64,
        h_out: u64,
        pss: u64,
        br: u64,
        inj: u64,
        y: u64,
        wts: u64,
        scale: u64,
        norm: u64,
        norm_f16: u64,
        rs: usize,
        eps: f32,
        topk: usize,
        slots: usize,
        world: usize,
        rows: usize,
    ) !void {
        const fi: usize = if (mode == 0) 0 else if (mode == 2) 1 else 2;
        var a: launch_.Args = .{};
        a.add(h_in);
        a.add(h_out);
        a.add(pss);
        a.add(br);
        a.add(inj);
        a.add(y);
        a.add(wts);
        a.add(scale);
        a.add(norm);
        a.add(norm_f16);
        a.add(@as(i64, @intCast(rs)));
        a.add(eps);
        a.add(@as(i32, @intCast(topk)));
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intCast(world)));
        if (rows >= 64 and mode != 0) {
            const pfi: usize = if (mode == 2) 0 else 1;
            try launch_.launch(self.hc_wb_norm_pf[pfi], .{ .grid = .{ .x = @intCast(rows), .y = 1 }, .block = .{ .x = 256 } }, s, &a);
            return;
        }
        try launch_.launch(self.hc_wb_norm[fi], .{ .grid = .{ .x = @intCast(rows), .y = 4 }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Volta sm_70 vectorized 16-CTA/row HC dense mix (D=2048, S=4) with optional dual FP16 emission.
    pub fn runHcDenseMix8(self: *Sm70Cublas, s: Stream, up: u64, norm: u64, mixed: u64, mixed_f16: u64, xsm: u64, rows: usize) !void {
        var a: launch_.Args = .{};
        a.add(up);
        a.add(norm);
        a.add(mixed);
        a.add(mixed_f16);
        a.add(xsm);
        try launch_.launch(self.hc_dense_mix8, .{ .grid = .{ .x = @intCast(rows), .y = 16 }, .block = .{ .x = 32 } }, s, &a);
    }

    /// Wave 6 SK=1 HC reduce+act with dual BF16+FP16 ACT emission (LOW <= 384).
    pub fn runHcReduceActF16(self: *Sm70Cublas, s: Stream, part: u64, act: u64, act_f16: u64, xs: u64, inj: u64, rows: usize, streams_n: usize, low: usize, has_inj: usize, ndn: usize) !void {
        var a: launch_.Args = .{};
        a.add(part);
        a.add(act);
        a.add(act_f16);
        a.add(xs);
        a.add(inj);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(streams_n)));
        a.add(@as(i32, @intCast(low)));
        a.add(@as(i32, @intCast(has_inj)));
        a.add(@as(i32, @intCast(ndn)));
        try launch_.launch(self.hc_reduce_act_f16, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 384 } }, s, &a);
    }

    /// Wave 6 shared-expert SwiGLU with dual BF16+FP16 ACT emission.
    pub fn runSharedSwiGluF16(self: *Sm70Cublas, s: Stream, gate: u64, up: u64, act: u64, act_f16: u64, rows: usize, width: usize) !void {
        const total = rows * width;
        var a: launch_.Args = .{};
        a.add(gate);
        a.add(up);
        a.add(act);
        a.add(act_f16);
        a.add(@as(i32, @intCast(total)));
        try launch_.launch(self.shared_swiglu_f16, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Round 6 fused shared-expert gate + up + SwiGLU (QPN6 E2M3, WPT_K=8, sk=1, 100% side-stream-safe).
    pub fn runQpn6SharedGuSwiGlu(self: *Sm70Cublas, s: Stream, wg: q.Weight, wu: q.Weight, x_f16: u64, act_bf16: u64, act_f16: u64, m: usize) !void {
        const tiles: u32 = @intCast((@as(usize, wg.n) + 31) / 32);
        var r0: usize = 0;
        while (r0 < m) {
            const cm = @min(@as(usize, 8), m - r0);
            var a: launch_.Args = .{};
            a.add(wg.codes);
            a.add(wg.scales);
            a.add(wu.codes);
            a.add(wu.scales);
            a.add(x_f16 + r0 * @as(usize, wg.k) * 2);
            a.add(act_bf16 + r0 * @as(usize, wg.n) * 2);
            a.add(act_f16 + r0 * @as(usize, wg.n) * 2);
            a.add(@as(i32, @intCast(cm)));
            a.add(@as(i32, @intCast(wg.n)));
            a.add(@as(i32, @intCast(wg.k)));
            a.add(@as(i32, @intCast(wg.npad)));
            try launch_.launch(self.qpn6_shared_gu_swiglu_m8, .{ .grid = .{ .x = tiles }, .block = .{ .x = 256 } }, s, &a);
            r0 += cm;
        }
    }

    /// Wave 6 Split-KV HMMA.884 QSA decode + fused gate + dual BF16/FP16 output.
    pub fn runQsaDecodeGateF16(
        self: *Sm70Cublas,
        s: Stream,
        q_ptr: u64,
        kc: u64,
        vc: u64,
        pos_ptr: u64,
        ids: u64,
        nkr: u64,
        spr: u64,
        po: u64,
        pm: u64,
        pl: u64,
        pa: u64,
        gated: u64,
        gated_f16: u64,
        xs: u64,
        rows: usize,
        hq: usize,
        hkv: usize,
        idw: usize,
        pw: usize,
        sk_kv: usize,
    ) !void {
        const scale: f32 = 0.0625;
        var a1: launch_.Args = .{};
        a1.add(q_ptr);
        a1.add(kc);
        a1.add(vc);
        a1.add(pos_ptr);
        a1.add(ids);
        a1.add(nkr);
        a1.add(spr);
        a1.add(po);
        a1.add(pm);
        a1.add(pl);
        a1.add(@as(i32, @intCast(rows)));
        a1.add(@as(i32, @intCast(hq)));
        a1.add(@as(i32, @intCast(hkv)));
        a1.add(@as(i32, @intCast(idw)));
        a1.add(@as(i32, @intCast(sk_kv)));
        a1.add(scale);
        try launch_.launch(self.qsa_decode_splitkv_hmma, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(hkv), .z = @intCast(sk_kv) }, .block = .{ .x = 128 } }, s, &a1);

        var a2: launch_.Args = .{};
        a2.add(po);
        a2.add(pm);
        a2.add(pl);
        a2.add(pa);
        a2.add(gated);
        a2.add(gated_f16);
        a2.add(xs);
        a2.add(@as(i32, @intCast(hq)));
        a2.add(@as(i32, @intCast(pw)));
        a2.add(@as(i32, @intCast(sk_kv)));
        try launch_.launch(self.qsa_merge_gate_f16, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(hq) }, .block = .{ .x = 256 } }, s, &a2);
    }

    /// Wave 6 vectorized float4 __ldg/__stcs GDN late-log recurrence.
    pub fn runGdnRowsLateV4(
        self: *Sm70Cublas,
        s: Stream,
        qn: u64,
        log: u64,
        ctl: u64,
        log_rows: usize,
        store_above: usize,
        state_in: u64,
        state_out: u64,
        rows: usize,
        hnk: usize,
        hnv: usize,
        ys_out: u64,
    ) !void {
        var a: launch_.Args = .{};
        a.add(qn);
        a.add(log);
        a.add(ctl);
        a.add(@as(i32, @intCast(log_rows)));
        a.add(@as(i32, @intCast(store_above)));
        a.add(state_in);
        a.add(state_out);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(hnk)));
        a.add(@as(i32, @intCast(hnv)));
        a.add(ys_out);
        try launch_.launch(self.gdn_rows_late_v4, .{ .grid = .{ .x = @intCast(hnv), .y = 8 }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Wave 6 vectorized float4 __ldg/__stcs GDN direct recurrence.
    pub fn runGdnRowsV4(
        self: *Sm70Cublas,
        s: Stream,
        qn: u64,
        kn: u64,
        v: u64,
        gb: u64,
        state_in: u64,
        state_out: u64,
        rows: usize,
        hnk: usize,
        hnv: usize,
        ys_out: u64,
    ) !void {
        var a: launch_.Args = .{};
        a.add(qn);
        a.add(kn);
        a.add(v);
        a.add(gb);
        a.add(state_in);
        a.add(state_out);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(hnk)));
        a.add(@as(i32, @intCast(hnv)));
        a.add(ys_out);
        try launch_.launch(self.gdn_rows_v4, .{ .grid = .{ .x = @intCast(hnv), .y = 8 }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Wave 6 dual-output BF16+FP16 GDN gated RMSNorm.
    pub fn runGdnNormF16(
        self: *Sm70Cublas,
        s: Stream,
        ys_in: u64,
        proj: u64,
        norm_w: u64,
        eps: f32,
        conv_dim: usize,
        pw: usize,
        hnv: usize,
        out: u64,
        out_f16: u64,
        xs: u64,
        rows: usize,
    ) !void {
        var a: launch_.Args = .{};
        a.add(ys_in);
        a.add(proj);
        a.add(norm_w);
        a.add(eps);
        a.add(@as(i32, @intCast(conv_dim)));
        a.add(@as(i32, @intCast(pw)));
        a.add(@as(i32, @intCast(hnv)));
        a.add(out);
        a.add(out_f16);
        a.add(xs);
        try launch_.launch(self.gdn_norm_f16, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(hnv) }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Wave 6 1-CTA shared-memory small-M MoE align (pairs <= 256, E <= 257).
    pub fn runAlignSmall(self: *Sm70Cublas, s: Stream, picks: u64, pairs: usize, e: usize, tile: usize, plan: grouped.Plan) !void {
        var a: launch_.Args = .{};
        a.add(picks);
        a.add(@as(i32, @intCast(pairs)));
        a.add(@as(i32, @intCast(e)));
        a.add(@as(i32, @intCast(tile)));
        a.add(plan.members);
        a.add(plan.items);
        a.add(plan.counts);
        try launch_.launch(self.align_small, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Wave 6/R1 HMMA.884 FP16-input router logits for M <= 16 (32 K-slices/CTA, 8 experts/CTA).
    pub fn runRouterF16(self: *Sm70Cublas, s: Stream, x_f16: u64, w_bf16: u64, out_f32: u64, rows: usize, dims: usize, e: usize) !void {
        var a: launch_.Args = .{};
        a.add(x_f16);
        a.add(w_bf16);
        a.add(out_f32);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(dims)));
        a.add(@as(i32, @intCast(e)));
        try launch_.launch(self.router_f16, .{ .grid = .{ .x = @intCast((rows + 7) / 8), .y = @intCast((e + 7) / 8) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Volta sm_70 HMMA.884 FlashAttn-2 QSA prefill (Dense Br=32 when dense_only, General Sparse 1-row x G=8 otherwise).
    pub fn runQsaPrefill(
        self: *Sm70Cublas,
        s: Stream,
        q_ptr: u64,
        kc: u64,
        vc: u64,
        pos_ptr: u64,
        ids: u64,
        nkr: u64,
        spr: u64,
        ao: u64,
        rows: usize,
        hq: usize,
        hkv: usize,
        idw: usize,
        dense_only: bool,
    ) !void {
        const scale: f32 = 0.0625; // 1.0 / sqrt(256.0)
        if (dense_only) {
            var a: launch_.Args = .{};
            a.add(q_ptr);
            a.add(kc);
            a.add(vc);
            a.add(pos_ptr);
            a.add(ao);
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, @intCast(hq)));
            a.add(@as(i32, @intCast(hkv)));
            a.add(scale);
            try launch_.launch(self.qsa_dense_hmma, .{ .grid = .{ .x = @intCast((rows + 31) / 32), .y = @intCast(hq) }, .block = .{ .x = 128 } }, s, &a);
        } else {
            var a: launch_.Args = .{};
            a.add(q_ptr);
            a.add(kc);
            a.add(vc);
            a.add(pos_ptr);
            a.add(ids);
            a.add(nkr);
            a.add(spr);
            a.add(ao);
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, @intCast(hq)));
            a.add(@as(i32, @intCast(hkv)));
            a.add(@as(i32, @intCast(idw)));
            a.add(scale);
            try launch_.launch(self.qsa_sparse_hmma, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(hkv) }, .block = .{ .x = 256 } }, s, &a);
        }
    }

    /// True when Volta V4 QKV-fused Conv1d+SiLU+RMSNorm+in-place shift is enabled and present in the cubin.
    pub fn hasFusedConv(self: *const Sm70Cublas) bool {
        return self.w6_fused_conv and self.gdn_front_shift != null;
    }

    /// Volta V4 QKV-fused Conv1d + SiLU + Q/K RMSNorm + V + g/beta + in-place conv history shift (1 CTA/head).
    pub fn runGdnFrontShift(
        self: *Sm70Cublas,
        s: Stream,
        proj: u64,
        conv: u64,
        cw: u64,
        a_log: u64,
        dt: u64,
        qn: u64,
        kn: u64,
        v: u64,
        gb: u64,
        rows: usize,
        nk: usize,
        nv: usize,
    ) !void {
        const f = self.gdn_front_shift orelse return error.MissingSymbol;
        var a: launch_.Args = .{};
        a.add(proj);
        a.add(conv);
        a.add(cw);
        a.add(a_log);
        a.add(dt);
        a.add(qn);
        a.add(kn);
        a.add(v);
        a.add(gb);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(nk)));
        a.add(@as(i32, @intCast(nv)));
        try launch_.launch(f, .{ .grid = .{ .x = @intCast(nk + nv) }, .block = .{ .x = 256 } }, s, &a);
    }

    fn runGdnWySpan(
        self: *Sm70Cublas,
        s: Stream,
        proj: u64,
        conv: u64,
        cw: u64,
        a_log: u64,
        dt: u64,
        state_in: u64,
        state_out: u64,
        ys_out: u64,
        r0_start: usize,
        span_len: usize,
        nk: usize,
        nv: usize,
    ) !void {
        if (span_len == 0) return;
        try self.ensureGdnBuf(nv);
        const nc_max = gdn_chunk_rows / 32;
        const tensor_bytes = nv * nc_max * 32 * 128 * 2;
        const q_ptr = self.gdn_buf.ptr;
        const k_ptr = q_ptr + tensor_bytes;
        const w_ptr = k_ptr + tensor_bytes;
        const u_ptr = w_ptr + tensor_bytes;
        const g_ptr = u_ptr + tensor_bytes;

        var local_r: usize = 0;
        while (local_r < span_len) {
            const cm = @min(gdn_chunk_rows, span_len - local_r);
            const nc = (cm + 31) / 32;
            const global_r = r0_start + local_r;
            const cur_s_in = if (local_r == 0) state_in else state_out;

            var ap: launch_.Args = .{};
            ap.add(proj);
            ap.add(conv);
            ap.add(cw);
            ap.add(a_log);
            ap.add(dt);
            ap.add(q_ptr);
            ap.add(k_ptr);
            ap.add(w_ptr);
            ap.add(u_ptr);
            ap.add(g_ptr);
            ap.add(@as(i32, @intCast(cm)));
            ap.add(@as(i32, @intCast(global_r)));
            ap.add(@as(i32, @intCast(nk)));
            ap.add(@as(i32, @intCast(nv)));
            try launch_.launch(self.gdn_wy_prep, .{ .grid = .{ .x = @intCast(nv), .y = @intCast(nc) }, .block = .{ .x = 128 } }, s, &ap);

            var ar: launch_.Args = .{};
            ar.add(q_ptr);
            ar.add(k_ptr);
            ar.add(w_ptr);
            ar.add(u_ptr);
            ar.add(g_ptr);
            ar.add(cur_s_in);
            ar.add(state_out);
            ar.add(ys_out + global_r * nv * 128 * 4);
            ar.add(@as(i32, @intCast(cm)));
            ar.add(@as(i32, @intCast(nv)));
            ar.add(@as(i32, @intCast(nc)));
            try launch_.launch(self.gdn_wy_recur, .{ .grid = .{ .x = @intCast(nv), .y = 4 }, .block = .{ .x = 128 } }, s, &ar);

            local_r += cm;
        }
    }

    /// Volta sm_70 Chunkwise WY C=32 HMMA.884 GDN prefill.
    pub fn runGdnWy(
        self: *Sm70Cublas,
        s: Stream,
        proj: u64,
        conv: u64,
        cw: u64,
        a_log: u64,
        dt: u64,
        state_in: u64,
        state_out: u64,
        ys_out: u64,
        n: usize,
        nk: usize,
        nv: usize,
    ) !void {
        return self.runGdnWySpan(s, proj, conv, cw, a_log, dt, state_in, state_out, ys_out, 0, n, nk, nv);
    }

    /// Mark-aware Volta sm_70 Chunkwise WY GDN prefill (TF_SM70_GDN_WY_CUTS=1):
    /// Splits `[0..n)` at sorted active cuts (`0 < cut.row <= n`) and saves the exact recurrent state snapshot at each cut.
    pub fn runGdnWyWithCuts(
        self: *Sm70Cublas,
        s: Stream,
        proj: u64,
        conv: u64,
        cw: u64,
        a_log: u64,
        dt: u64,
        state_in: u64,
        state_out: u64,
        ys_out: u64,
        n: usize,
        nk: usize,
        nv: usize,
        cuts: []const GdnCut,
    ) !void {
        var active: [4]GdnCut = undefined;
        var active_n: usize = 0;
        for (cuts) |c| {
            if (c.row > 0 and c.row <= n and c.state != 0 and active_n < active.len) {
                active[active_n] = c;
                active_n += 1;
            }
        }
        if (active_n == 0) {
            return self.runGdnWySpan(s, proj, conv, cw, a_log, dt, state_in, state_out, ys_out, 0, n, nk, nv);
        }
        // Insertion sort by row ascending (at most 2-4 cuts).
        var i: usize = 1;
        while (i < active_n) : (i += 1) {
            const key = active[i];
            var j = i;
            while (j > 0 and active[j - 1].row > key.row) : (j -= 1) {
                active[j] = active[j - 1];
            }
            active[j] = key;
        }

        const state_bytes = nv * 128 * 128 * 4;
        var cur_row: usize = 0;
        var cur_s_in: u64 = state_in;
        var idx: usize = 0;
        while (idx < active_n) {
            const cut_row: usize = active[idx].row;
            const span_len = cut_row - cur_row;
            const is_final = (cut_row == n);
            const span_s_out: u64 = if (is_final) state_out else active[idx].state;
            if (span_len > 0) {
                try self.runGdnWySpan(s, proj, conv, cw, a_log, dt, cur_s_in, span_s_out, ys_out, cur_row, span_len, nk, nv);
                cur_row = cut_row;
                cur_s_in = span_s_out;
            }
            // Write snapshot to every cut sharing this exact row (if not already written directly).
            while (idx < active_n and active[idx].row == cut_row) : (idx += 1) {
                if (active[idx].state != cur_s_in) {
                    try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(active[idx].state, cur_s_in, state_bytes, s.handle), "cuMemcpyDtoDAsync");
                }
            }
        }
        if (cur_row < n) {
            try self.runGdnWySpan(s, proj, conv, cw, a_log, dt, cur_s_in, state_out, ys_out, cur_row, n - cur_row, nk, nv);
        } else if (cur_s_in != state_out) {
            try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(state_out, cur_s_in, state_bytes, s.handle), "cuMemcpyDtoDAsync");
        }
    }
};
