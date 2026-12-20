//! SiOQ v0.9.2 Round 2 Adaptive Runtime MoE Quantization (`SiOQ-DynaMoE`) for FlashNext CUDA.
//!
//! Architecture (Round 2):
//!  - Unified Global Cross-Layer Pool (`active_budget` + `48` shared staging slots, saving ~638 MiB VRAM)
//!  - `SIOQHI01` v1.0 (64 KiB aligned, CRC32C, SHA-256) + backward-compat legacy v0 (4 KiB) companion via `pread`
//!  - Persistent background DMA worker thread (zero per-wave `Thread.spawn`) + 64 MiB `WRITECOMBINED` pinned bounce ring
//!  - Sync-free async telemetry readback (pinned `h_hist_pin`/`h_hit_pin` + `hist_ready_ev`, zero `stream.synchronize()`)
//!  - 3-state Event-Gated RCU Slot Lifecycle (`FREE -> STAGING -> ACTIVE -> RETIRING -> FREE`) with `retire_ev`
//!  - Controller v2: token-clocked two-timescale EWMA (`tau_fast=2048`, `tau_slow=32768`) fed by GPU `w^2` mass,
//!    global cross-layer knapsack (`k_min=8`, `k_max=96`, `Δk_l<=6`, `25%` slow-EWMA pinned backbone),
//!    entropy-gated hysteresis boost, Pre-L0 Token-ID CountSketch warm-start, & commit policies
//!  - `(T_P, H_P)` touched-expert prompt-cache coherence gating (prevents cross-epoch KV drift while preserving hits)
const flashnext_geom = @import("cuda_shape.zig");

extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const posix = std.posix;
        const core = @import("core");
        const sioq = core.sioq_loader;
        const proto = core.sioq_dynamoe_proto;
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const E2 = cuda.experts.E2M3Experts;

        pub const HI_MAGIC: u64 = 0x31304948514F4953; // "SIOQHI01" LE
        pub const LEGACY_HEADER_BYTES: usize = 4096;
        pub const V10_HEADER_BYTES: usize = 65536;
        pub const HOST_ALLOC_WC_PORTABLE: c_uint = 1 | 4; // CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_WRITECOMBINED
        pub const HOST_ALLOC_PORTABLE: c_uint = 1;
        pub const RETIRE_RING: usize = 8;
        pub const MAX_BOUNCE_SLOTS: usize = 24;
        pub const SKETCH_BUCKETS: usize = 512;

        pub const LegacyCompanionHeader = extern struct {
            magic: u64 = HI_MAGIC,
            version: u32 = 1,
            layers: u32,
            experts: u32,
            dims: u32,
            width: u32,
            _pad0: u32 = 0,
            up_bytes: u64,
            dn_bytes: u64,
            expert_stride: u64,
            header_crc32: u32 = 0,
            _pad1: u32 = 0,
        };

        pub const Mode = enum { adaptive, static, all_hot, observe_only };
        pub const CommitPolicy = enum { frozen_static, request_and_post_prefill, streaming_step };
        pub const SlotState = enum(u8) { free, staging, active, retiring };

        pub const WindowSample = struct {
            boundary: u64,
            routed: u64,
            hot_hits: u64,
            promotions: u64,
            demotions: u64,
        };

        pub const PendingSwap = struct {
            dst_layer: u16,
            new_expert: u16,
            new_gslot: u16,
            dst_loc: u16,
            src_layer: i16, // -1 if filling empty budget without eviction
            old_gslot: i16, // -1 if no eviction
            old_expert: i16, // -1 if no eviction
            old_loc: i16, // -1 if no eviction
        };

        pub const DynaMoe = struct {
            gpa: std.mem.Allocator,
            io: std.Io,
            d: *const cuda.Driver,
            n_layers: usize,
            n_experts: usize,
            dims: usize,
            width: usize,

            // Global pool geometry
            slots_per_layer: usize, // Nominal average hot slots per layer (budget = n_layers * slots_per_layer)
            active_budget: usize, // Total active hot experts across all layers
            staging_global: usize, // Shared staging slots across all layers (default 48 -> saves ~638 MiB!)
            total_phys: usize, // active_budget + staging_global (<= 65535)
            max_layer_slots: usize, // Per-layer ceiling k_max (<= n_experts, <= 256)
            k_min: usize, // Per-layer floor k_min
            max_dk_per_wave: usize, // Max |Δk_l| per layer per wave
            pinned_frac: f32, // Slow-EWMA shared backbone fraction protected from cross-layer theft

            // Companion file geometry
            comp_fd: posix.fd_t = -1,
            data_offset: usize = LEGACY_HEADER_BYTES,
            up_bytes: usize,
            dn_bytes: usize,
            expert_stride: usize,
            companion_kind: u8 = 0,

            // Policy & controller knobs
            mode: Mode,
            commit_policy: CommitPolicy = .request_and_post_prefill,
            sync_mode: bool = false,
            tau_fast: f32 = 2048.0,
            tau_slow: f32 = 32768.0,
            hysteresis_intra: f32 = 1.15,
            hysteresis_cross: f32 = 1.25,
            cooldown_updates: u32 = 1,
            max_wave_swaps: usize = 48,
            verify_token_stride: u64 = 128,
            freeze_at: u64 = 0,
            skip_warmup: bool = false,
            warmup_skipped: bool = false,
            cache_overlap_min: f32 = 0.90,

            // Dedicated CUDA context, non-blocking copy stream, events, and persistent DMA worker thread
            cuda_ctx: cuda.abi.Context = null,
            copy_stream: ?cuda.Stream = null,
            copy_done: ?cuda.Event = null,
            hist_ready_ev: ?cuda.Event = null,
            hist_inflight: bool = false,
            retire_evs: [RETIRE_RING]?cuda.Event = @splat(null),
            retire_gen: u64 = 0,

            // Pinned WRITECOMBINED bounce ring (<= 64 MiB) + pinned host staging buffers
            bounce_raw: ?*anyopaque = null,
            bounce_bytes: usize = 0,
            bounce_slot_bytes: usize = 0,
            bounce_slots: usize = 0,
            bounce_evs: [MAX_BOUNCE_SLOTS]?cuda.Event = @splat(null),

            h_slot_map_raw: ?*anyopaque = null,
            h_slot_map: []i32 = &.{}, // [L][E]: -1 or ((local_ord << 16) | global_phys_slot)
            h_l2g_raw: ?*anyopaque = null,
            h_local_to_gslot: []i32 = &.{}, // [L][max_layer_slots]: global_phys_slot or total_phys
            h_hist_raw: ?*anyopaque = null,
            h_hist_pin: []u32 = &.{}, // [L][E] pinned async D2H buffer
            h_hit_raw: ?*anyopaque = null,
            h_hit_pin: []u32 = &.{}, // [2] pinned async D2H buffer

            // Persistent worker thread synchronization
            dma_thread: ?std.Thread = null,
            dma_mu: std.Io.Mutex = .init,
            dma_cv: std.Io.Condition = .init,
            dma_stop: bool = false,
            dma_has_work: bool = false,
            dma_busy: std.atomic.Value(bool) = .init(false),
            dma_done: std.atomic.Value(bool) = .init(false),
            dma_err: std.atomic.Value(u32) = .init(0),
            dma_last_ns: std.atomic.Value(u64) = .init(0),
            pending_copy: bool = false,
            pending_swaps: std.ArrayListUnmanaged(PendingSwap) = .empty,

            // GPU Fixed-Budget Global Hot Pool + maps + telemetry + fused decode plan
            pool_up: cuda.DeviceBuffer,
            pool_dn: cuda.DeviceBuffer,
            d_slot_map: cuda.DeviceBuffer, // [L][E] i32
            d_local_to_gslot: cuda.DeviceBuffer, // [L][max_layer_slots] i32
            d_hist: cuda.DeviceBuffer, // [L][E] u32 live w^2 mass histogram
            d_hit_tot: cuda.DeviceBuffer, // [2] u32: [0]=hot_hits, [1]=total_routed
            d_hot_plan: cuda.DeviceBuffer, // members[2048] + items[3*2304] + counts[4] = 35,856 B

            // Global slot RCU tables (length = total_phys)
            slot_state: []SlotState,
            slot_layer: []i16,
            slot_owner: []i32,
            slot_loc: []i16,
            slot_born: []u32,
            slot_retire_gen: []u64,
            layer_active_cnt: []usize, // [L]

            // Controller v2 host state
            ewma_fast: []f32, // [L][E]
            ewma_slow: []f32, // [L][E]
            sens: []f32, // [L][E]
            cum_hist: []u64, // [L][E]
            last_window_touched: []u8, // [L * E / 8] bitset of experts touched in latest window (for T_P)
            sketch_counts: []u16, // [SKETCH_BUCKETS * 8] lightweight Pre-L0 token-ID -> expert hint sketch
            lease_until: []u64, // [L][E] per-lane RCU soft-lease expiry update counter (protects active multi-turn KV!)
            lane_lease_enabled: bool = true,
            lease_horizon: u64 = 64,
            verify_steps_accum: u64 = 0,

            // Pillar 1: Soft-LRU dual-clock staleness tracking
            last_touch_step: []u64, // [L][E]
            last_touch_ns: []u64, // [L][E]
            lru_cfg: proto.SoftLruConfig = .{},

            // Pillar 2: SIQPROF2 domain prototype bank, bounded Pre-L0 burst & Shift-Boost
            proto_bank: proto.ProtoBank,
            last_prompt_sketch: [proto.SKETCH_DIM]f32 = @splat(0.0),
            has_last_prompt_sketch: bool = false,
            prefill_budget_ms: u64 = 0,
            recent_hit_rates: [8]f32 = @splat(0.0),
            recent_hit_count: usize = 0,
            recent_hit_pos: usize = 0,
            shift_boost_waves: u32 = 0,

            // Pillar 3: Prefix-cache warm-suffix pre-load & coherent KV rescue
            prefix_preload_enabled: bool = true,
            prefix_rescue_max_ms: u64 = 25,
            asym_overlap_enabled: bool = false,
            avg_ms_per_expert: f64 = 0.14,

            // Elastic CUDA VMM backing (optional TF_SIOQ_DYNAMOE_VMM=1, constant VA_pool = 0 graph recapture!)
            vmm_up: ?cuda.arena.Vmm = null,
            vmm_dn: ?cuda.arena.Vmm = null,
            vmm_up_mapped: usize = 0,
            vmm_dn_mapped: usize = 0,
            vmm_shrinks: u64 = 0,
            vmm_grows: u64 = 0,
            vmm_last_shrink_us: f64 = 0.0,
            vmm_last_grow_us: f64 = 0.0,
            pre_prefill_waves: u64 = 0,

            // Optional ConnectX-7 RoCEv2 disaggregated companion client (TF_SIOQ_DYNAMOE_RDMA_PEER)
            rdma_lib: ?std.DynLib = null,
            rdma_handle: ?*anyopaque = null,
            rdma_read_fn: ?*const fn (*anyopaque, u64, [*]u8, usize) callconv(.c) c_int = null,
            rdma_close_fn: ?*const fn (*anyopaque) callconv(.c) void = null,
            rdma_reads: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

            // Prompt-cache epoch & active bitset
            epoch: u64 = 1,
            words_per_layer: usize = 4,
            active_bits: []u64,

            // Telemetry
            updates: u64 = 0,
            total_routed: u64 = 0,
            total_hot_hits: u64 = 0,
            promotions: u64 = 0,
            demotions: u64 = 0,
            cross_layer_transfers: u64 = 0,
            async_waves_launched: u64 = 0,
            async_waves_committed: u64 = 0,
            dma_errors: u64 = 0,
            rcu_retire_waits: u64 = 0,
            cache_hits_accepted: u64 = 0,
            cache_hits_rejected_drift: u64 = 0,
            boundary_stall_ns: u64 = 0,
            wave_dma_ns_total: u64 = 0,
            wave_dma_ns_max: u64 = 0,
            soft_lru_evictions: u64 = 0,
            proto_switch_hits: u64 = 0,
            shift_boosts: u64 = 0,
            pre_prefill_burst_commits: u64 = 0,
            prefix_preloads: u64 = 0,
            prefix_rescues: u64 = 0,
            prefix_rescue_ns_total: u64 = 0,
            history: std.ArrayListUnmanaged(WindowSample) = .empty,
            stats_path: ?[]u8 = null,
            hist_path: ?[]u8 = null,
            profile_path: ?[]u8 = null,
            sketch_path: ?[]u8 = null,

            pub fn initFromEnv(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, n_layers: usize, n_experts: usize, dims: usize, width: usize) !?*DynaMoe {
                const mode_raw = std.c.getenv("TF_SIOQ_DYNAMOE_MODE") orelse return null;
                const mode_str = std.mem.span(mode_raw);
                const mode: Mode = if (std.mem.eql(u8, mode_str, "adaptive"))
                    .adaptive
                else if (std.mem.eql(u8, mode_str, "static"))
                    .static
                else if (std.mem.eql(u8, mode_str, "all_hot"))
                    .all_hot
                else if (std.mem.eql(u8, mode_str, "observe_only"))
                    .observe_only
                else if (std.mem.eql(u8, mode_str, "off") or std.mem.eql(u8, mode_str, "0"))
                    return null
                else
                    return error.UnsupportedOption;

                var commit_policy: CommitPolicy = .request_and_post_prefill;
                if (std.c.getenv("TF_SIOQ_DYNAMOE_COMMIT")) |cr| {
                    const cs = std.mem.span(cr);
                    if (std.mem.eql(u8, cs, "frozen_static")) {
                        commit_policy = .frozen_static;
                    } else if (std.mem.eql(u8, cs, "request_and_post_prefill")) {
                        commit_policy = .request_and_post_prefill;
                    } else if (std.mem.eql(u8, cs, "streaming_step")) {
                        commit_policy = .streaming_step;
                    } else {
                        return error.UnsupportedOption;
                    }
                }

                var up_bytes = E2.bytes(1, width, dims, 2);
                var dn_bytes = E2.bytes(1, dims, width, 1);
                var expert_stride = std.mem.alignForward(usize, up_bytes + dn_bytes, LEGACY_HEADER_BYTES);
                var data_offset: usize = LEGACY_HEADER_BYTES;
                var companion_kind: u8 = 0;
                var comp_fd: posix.fd_t = -1;
                var rdma_lib: ?std.DynLib = null;
                var rdma_handle: ?*anyopaque = null;
                var rdma_read_fn: ?*const fn (*anyopaque, u64, [*]u8, usize) callconv(.c) c_int = null;
                var rdma_close_fn: ?*const fn (*anyopaque) callconv(.c) void = null;

                const explicit_slots = std.c.getenv("TF_SIOQ_DYNAMOE_SLOTS");
                var slots: usize = if (mode == .observe_only) 0 else if (mode == .all_hot) n_experts else 38;
                if (explicit_slots) |sr| {
                    slots = std.fmt.parseInt(usize, std.mem.span(sr), 10) catch return error.UnsupportedOption;
                }
                if (slots > n_experts) slots = n_experts;
                if (mode == .observe_only) slots = 0;

                if (slots > 0) {
                    if (std.c.getenv("TF_SIOQ_DYNAMOE_RDMA_PEER")) |peer_raw| {
                        const lib_path = if (std.c.getenv("TF_SIOQ_DYNAMOE_RDMA_LIB")) |lr| std.mem.span(lr) else "/tmp/libsioq_rdma.so";
                        var lib = std.DynLib.open(lib_path) catch return error.UnsupportedOption;
                        errdefer lib.close();
                        const OpenFn = *const fn ([*:0]const u8, ?*anyopaque, usize, *u64) callconv(.c) ?*anyopaque;
                        const ReadFn = *const fn (*anyopaque, u64, [*]u8, usize) callconv(.c) c_int;
                        const CloseFn = *const fn (*anyopaque) callconv(.c) void;
                        const open_fn = lib.lookup(OpenFn, "sioq_rdma_open") orelse return error.UnsupportedOption;
                        const read_fn = lib.lookup(ReadFn, "sioq_rdma_read") orelse return error.UnsupportedOption;
                        const close_fn = lib.lookup(CloseFn, "sioq_rdma_close") orelse return error.UnsupportedOption;
                        var rem_bytes: u64 = 0;
                        const h = open_fn(peer_raw, null, 0, &rem_bytes) orelse return error.OpenFailed;
                        errdefer close_fn(h);
                        var hdr_buf: [256]u8 = undefined;
                        if (read_fn(h, 0, &hdr_buf, 256) != 0) return error.BadSioqCompanion;
                        var vh = std.mem.bytesAsValue(sioq.HiCompanionHeader, &hdr_buf).*;
                        if (vh.magic != HI_MAGIC or vh.version_major != sioq.HI_HEADER_VERSION or vh.header_bytes != 256 or (vh.flags & sioq.HI_FLAG_SEALED) == 0)
                            return error.BadSioqCompanion;
                        const stored_crc = vh.header_crc32;
                        vh.header_crc32 = 0;
                        if (sioq.crc32c(std.mem.asBytes(&vh), 0) != stored_crc) return error.BadSioqCompanion;
                        if (vh.num_moe_layers != n_layers or vh.num_experts != n_experts or vh.hidden_dim != dims or vh.moe_inter_dim != width)
                            return error.BadSioqCompanion;
                        rdma_lib = lib;
                        rdma_handle = h;
                        rdma_read_fn = read_fn;
                        rdma_close_fn = close_fn;
                        data_offset = @intCast(vh.payload_offset);
                        up_bytes = @intCast(vh.up_bytes);
                        dn_bytes = @intCast(vh.dn_bytes);
                        expert_stride = @intCast(vh.expert_stride);
                        companion_kind = @intCast(vh.companion_kind);
                        std.log.info("sioq-dynamoe: connected ConnectX-7 RoCEv2 disaggregated companion {s} ({d:.2} GiB, kind={d}, stride={d})", .{
                            std.mem.span(peer_raw), @as(f64, @floatFromInt(rem_bytes)) / (1024.0 * 1024.0 * 1024.0), companion_kind, expert_stride,
                        });
                    } else {
                        const comp_raw = std.c.getenv("TF_SIOQ_DYNAMOE_COMPANION") orelse return error.UnsupportedOption;
                        const comp_path = std.mem.span(comp_raw);
                        if (std.c.getenv("TF_SIOQ_DYNAMOE_PACK_FROM")) |src_raw| {
                            if (!fileExists(comp_path)) {
                                try packCompanion(gpa, io, std.mem.span(src_raw), comp_path, n_layers, n_experts, dims, width, up_bytes, dn_bytes, std.mem.alignForward(usize, up_bytes + dn_bytes, V10_HEADER_BYTES));
                            }
                        }
                        const opened = try openCompanion(comp_path, n_layers, n_experts, dims, width, up_bytes, dn_bytes);
                        comp_fd = opened.fd;
                        data_offset = opened.data_offset;
                        up_bytes = opened.up_bytes;
                        dn_bytes = opened.dn_bytes;
                        expert_stride = opened.expert_stride;
                        companion_kind = opened.companion_kind;
                    }
                    // For Option B (+2b refinement plane: 0.75 MiB/e), default to 119 slots/L in the same +3.48 GiB budget!
                    if (companion_kind == 1 and explicit_slots == null and mode != .all_hot) {
                        slots = @min(n_experts, 119);
                    }
                }
                errdefer {
                    if (rdma_handle) |h| {
                        if (rdma_close_fn) |cf| cf(h);
                    }
                    if (rdma_lib) |*l| l.close();
                    if (comp_fd >= 0) _ = std.c.close(comp_fd);
                }

                const sync_mode = parseEnvUsize("TF_SIOQ_DYNAMOE_SYNC", 0) != 0;
                const active_budget = n_layers * slots;
                const default_staging: usize = if (mode == .adaptive and !sync_mode and slots > 0) (if (companion_kind == 1) @as(usize, 64) else 48) else 0;
                const staging_global: usize = if (mode == .adaptive and !sync_mode and slots > 0)
                    @min(parseEnvUsize("TF_SIOQ_DYNAMOE_STAGING", default_staging), 65535 -| active_budget)
                else
                    0;
                const total_phys = active_budget + staging_global;
                if (total_phys > 65535) return error.UnsupportedOption;

                const default_kmax: usize = if (mode == .adaptive and slots > 0)
                    @min(n_experts, @max(slots, if (companion_kind == 1) @as(usize, 192) else 96))
                else
                    @max(1, slots);
                const max_layer_slots: usize = @min(@min(n_experts, 256), @max(@max(1, slots), parseEnvUsize("TF_SIOQ_DYNAMOE_KMAX", default_kmax)));
                const k_min: usize = @min(slots, parseEnvUsize("TF_SIOQ_DYNAMOE_KMIN", @min(slots, if (companion_kind == 1) @as(usize, 24) else 8)));
                const max_dk_per_wave: usize = @max(1, parseEnvUsize("TF_SIOQ_DYNAMOE_MAX_DK", 6));
                const pinned_frac: f32 = std.math.clamp(parseEnvF32("TF_SIOQ_DYNAMOE_PIN_FRAC", 0.25), 0.0, 0.80);

                const total_e = n_layers * n_experts;
                const l2g_len = n_layers * max_layer_slots;

                const use_vmm = parseEnvBool("TF_SIOQ_DYNAMOE_VMM", false);
                var vmm_up: ?cuda.arena.Vmm = null;
                var vmm_dn: ?cuda.arena.Vmm = null;
                var vmm_up_mapped: usize = 0;
                var vmm_dn_mapped: usize = 0;
                var pool_up: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
                var pool_dn: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
                if (total_phys > 0) {
                    if (use_vmm) blk_vmm: {
                        var dev: cuda.abi.Device = 0;
                        if (d.api.cuCtxGetDevice(&dev) != cuda.abi.success) break :blk_vmm;
                        const up_len = total_phys * up_bytes;
                        const dn_len = total_phys * dn_bytes;
                        var vu = cuda.arena.Vmm.open(d, dev, up_len) catch break :blk_vmm;
                        const up_aligned = std.mem.alignForward(usize, up_len, vu.granularity);
                        const up_tail = (@min(up_aligned / 4, 64 * 1024 * 1024) / vu.granularity) * vu.granularity;
                        const up_core = up_aligned - up_tail;
                        if (up_core > 0) {
                            vu.mapAt(0, up_core) catch {
                                vu.close();
                                break :blk_vmm;
                            };
                        }
                        if (up_tail > 0) {
                            vu.mapAt(up_core, up_tail) catch {
                                if (up_core > 0) vu.unmapAt(0, up_core);
                                vu.close();
                                break :blk_vmm;
                            };
                        }
                        var vd = cuda.arena.Vmm.open(d, dev, dn_len) catch {
                            if (up_tail > 0) vu.unmapAt(up_core, up_tail);
                            if (up_core > 0) vu.unmapAt(0, up_core);
                            vu.close();
                            break :blk_vmm;
                        };
                        const dn_aligned = std.mem.alignForward(usize, dn_len, vd.granularity);
                        const dn_tail = (@min(dn_aligned / 4, 32 * 1024 * 1024) / vd.granularity) * vd.granularity;
                        const dn_core = dn_aligned - dn_tail;
                        if (dn_core > 0) {
                            vd.mapAt(0, dn_core) catch {
                                vd.close();
                                if (up_tail > 0) vu.unmapAt(up_core, up_tail);
                                if (up_core > 0) vu.unmapAt(0, up_core);
                                vu.close();
                                break :blk_vmm;
                            };
                        }
                        if (dn_tail > 0) {
                            vd.mapAt(dn_core, dn_tail) catch {
                                if (dn_core > 0) vd.unmapAt(0, dn_core);
                                vd.close();
                                if (up_tail > 0) vu.unmapAt(up_core, up_tail);
                                if (up_core > 0) vu.unmapAt(0, up_core);
                                vu.close();
                                break :blk_vmm;
                            };
                        }
                        vmm_up = vu;
                        vmm_dn = vd;
                        vmm_up_mapped = up_aligned;
                        vmm_dn_mapped = dn_aligned;
                        pool_up = .{ .d = d, .ptr = vu.va, .len = up_aligned };
                        pool_dn = .{ .d = d, .ptr = vd.va, .len = dn_aligned };
                    }
                    if (vmm_up == null) {
                        pool_up = try cuda.DeviceBuffer.alloc(d, total_phys * up_bytes);
                        errdefer pool_up.free();
                        pool_dn = try cuda.DeviceBuffer.alloc(d, total_phys * dn_bytes);
                    }
                }
                errdefer if (vmm_up == null) {
                    pool_dn.free();
                    pool_up.free();
                } else {
                    if (vmm_dn) |*vd| {
                        vd.unmapAt(0, vmm_dn_mapped);
                        vd.close();
                    }
                    if (vmm_up) |*vu| {
                        vu.unmapAt(0, vmm_up_mapped);
                        vu.close();
                    }
                };
                var d_slot_map = try cuda.DeviceBuffer.alloc(d, total_e * 4);
                errdefer d_slot_map.free();
                var d_local_to_gslot = try cuda.DeviceBuffer.alloc(d, @max(1, l2g_len) * 4);
                errdefer d_local_to_gslot.free();
                var d_hist = try cuda.DeviceBuffer.alloc(d, total_e * 4);
                errdefer d_hist.free();
                var d_hit_tot = try cuda.DeviceBuffer.alloc(d, 8);
                errdefer d_hit_tot.free();
                // Fused hot plan sized for pairs <= 2048, slots <= 256: members[2048] + items[3 * 2304] + counts[4]
                var d_hot_plan = try cuda.DeviceBuffer.alloc(d, (2048 + 3 * 2304 + 4) * 4);
                errdefer d_hot_plan.free();

                var cuda_ctx: cuda.abi.Context = null;
                try d.check(d.api.cuCtxGetCurrent(&cuda_ctx), "dynamoe get ctx");

                // Allocate pinned host buffers (slot_map, local_to_gslot, hist, hit_tot)
                var h_slot_map_raw: ?*anyopaque = null;
                try d.check(d.api.cuMemHostAlloc(&h_slot_map_raw, total_e * 4, HOST_ALLOC_PORTABLE), "dynamoe pin slot_map");
                errdefer _ = d.api.cuMemFreeHost(h_slot_map_raw);
                const h_slot_map: []i32 = @as([*]i32, @ptrCast(@alignCast(h_slot_map_raw.?)))[0..total_e];
                @memset(h_slot_map, -1);

                var h_l2g_raw: ?*anyopaque = null;
                try d.check(d.api.cuMemHostAlloc(&h_l2g_raw, @max(1, l2g_len) * 4, HOST_ALLOC_PORTABLE), "dynamoe pin l2g");
                errdefer _ = d.api.cuMemFreeHost(h_l2g_raw);
                const h_local_to_gslot: []i32 = @as([*]i32, @ptrCast(@alignCast(h_l2g_raw.?)))[0..@max(1, l2g_len)];
                @memset(h_local_to_gslot, @intCast(total_phys));

                var h_hist_raw: ?*anyopaque = null;
                try d.check(d.api.cuMemHostAlloc(&h_hist_raw, total_e * 4, HOST_ALLOC_PORTABLE), "dynamoe pin hist");
                errdefer _ = d.api.cuMemFreeHost(h_hist_raw);
                const h_hist_pin: []u32 = @as([*]u32, @ptrCast(@alignCast(h_hist_raw.?)))[0..total_e];
                @memset(h_hist_pin, 0);

                var h_hit_raw: ?*anyopaque = null;
                try d.check(d.api.cuMemHostAlloc(&h_hit_raw, 8, HOST_ALLOC_PORTABLE), "dynamoe pin hit");
                errdefer _ = d.api.cuMemFreeHost(h_hit_raw);
                const h_hit_pin: []u32 = @as([*]u32, @ptrCast(@alignCast(h_hit_raw.?)))[0..2];
                @memset(h_hit_pin, 0);

                // Pinned WRITECOMBINED bounce ring (<= 64 MiB) for zero-fault DMA
                const expert_payload = up_bytes + dn_bytes;
                const bounce_slot_bytes = std.mem.alignForward(usize, expert_payload, 4096);
                const max_slots_in_64m = @max(1, (64 * 1024 * 1024) / @max(1, bounce_slot_bytes));
                const bounce_slots: usize = if (staging_global > 0) @min(MAX_BOUNCE_SLOTS, @min(staging_global, max_slots_in_64m)) else if (slots > 0) 1 else 0;
                const bounce_bytes = bounce_slots * bounce_slot_bytes;
                var bounce_raw: ?*anyopaque = null;
                if (bounce_bytes > 0) {
                    try d.check(d.api.cuMemHostAlloc(&bounce_raw, bounce_bytes, HOST_ALLOC_WC_PORTABLE), "dynamoe pin wc bounce");
                }
                errdefer if (bounce_raw != null) {
                    _ = d.api.cuMemFreeHost(bounce_raw);
                };

                var copy_stream: ?cuda.Stream = null;
                var copy_done: ?cuda.Event = null;
                var bounce_evs: [MAX_BOUNCE_SLOTS]?cuda.Event = @splat(null);
                var retire_evs: [RETIRE_RING]?cuda.Event = @splat(null);
                const hist_ready_ev: ?cuda.Event = try cuda.Event.init(d, false);
                errdefer if (hist_ready_ev) |ev| {
                    var e = ev;
                    e.deinit();
                };
                if (staging_global > 0) {
                    copy_stream = try cuda.Stream.init(d, true);
                    copy_done = try cuda.Event.init(d, false);
                    for (0..bounce_slots) |b| bounce_evs[b] = try cuda.Event.init(d, false);
                    for (0..RETIRE_RING) |r| retire_evs[r] = try cuda.Event.init(d, false);
                }

                const dm = try gpa.create(DynaMoe);
                errdefer gpa.destroy(dm);

                const p_alloc = @max(1, total_phys);
                const slot_state = try gpa.alloc(SlotState, p_alloc);
                @memset(slot_state, .free);
                const slot_layer = try gpa.alloc(i16, p_alloc);
                @memset(slot_layer, -1);
                const slot_owner = try gpa.alloc(i32, p_alloc);
                @memset(slot_owner, -1);
                const slot_loc = try gpa.alloc(i16, p_alloc);
                @memset(slot_loc, -1);
                const slot_born = try gpa.alloc(u32, p_alloc);
                @memset(slot_born, 0);
                const slot_retire_gen = try gpa.alloc(u64, p_alloc);
                @memset(slot_retire_gen, 0);
                const layer_active_cnt = try gpa.alloc(usize, n_layers);
                @memset(layer_active_cnt, 0);

                const ewma_fast = try gpa.alloc(f32, total_e);
                @memset(ewma_fast, 0.0);
                const ewma_slow = try gpa.alloc(f32, total_e);
                @memset(ewma_slow, 0.0);
                const sens = try gpa.alloc(f32, total_e);
                @memset(sens, 1.0);
                const cum_hist = try gpa.alloc(u64, total_e);
                @memset(cum_hist, 0);
                const touched_bytes = (total_e + 7) / 8;
                const last_window_touched = try gpa.alloc(u8, touched_bytes);
                @memset(last_window_touched, 0);
                const sketch_counts = try gpa.alloc(u16, SKETCH_BUCKETS * 8);
                @memset(sketch_counts, 0);
                const lease_until = try gpa.alloc(u64, total_e);
                @memset(lease_until, 0);
                const lane_lease_enabled = parseEnvBool("TF_SIOQ_DYNAMOE_LANE_LEASE", true);
                const lease_horizon = parseEnvUsize("TF_SIOQ_DYNAMOE_LEASE_HORIZON", 64);

                const init_ns = proto.monotonicNs();
                const last_touch_step = try gpa.alloc(u64, total_e);
                @memset(last_touch_step, 0);
                const last_touch_ns = try gpa.alloc(u64, total_e);
                @memset(last_touch_ns, init_ns);
                const lru_cfg: proto.SoftLruConfig = .{
                    .tau_steps = parseEnvF32("TF_SIOQ_DYNAMOE_LRU_STEPS", 256.0),
                    .tau_sec = parseEnvF32("TF_SIOQ_DYNAMOE_LRU_SEC", 180.0),
                    .stale_steps = @intCast(parseEnvUsize("TF_SIOQ_DYNAMOE_STALE_STEPS", 512)),
                    .stale_sec = @floatCast(parseEnvF32("TF_SIOQ_DYNAMOE_STALE_SEC", 300.0)),
                };
                const proto_k = parseEnvUsize("TF_SIOQ_DYNAMOE_PROTO_K", proto.DEFAULT_PROTO_K);
                const proto_bank = try proto.ProtoBank.init(gpa, n_layers, n_experts, proto_k);
                const default_budget_ms: usize = if (companion_kind == 1) 12 else 0;
                const prefill_budget_ms: u64 = @intCast(parseEnvUsize("TF_SIOQ_DYNAMOE_PREFILL_BUDGET_MS", default_budget_ms));
                const prefix_preload_enabled = parseEnvBool("TF_SIOQ_DYNAMOE_PREFIX_PRELOAD", true);
                const prefix_rescue_max_ms: u64 = @intCast(parseEnvUsize("TF_SIOQ_DYNAMOE_PREFIX_RESCUE_MS", 25));
                const asym_overlap_enabled = parseEnvBool("TF_SIOQ_DYNAMOE_ASYM_OVERLAP", false);

                const wpl = (n_experts + 63) / 64;
                const active_bits = try gpa.alloc(u64, n_layers * wpl);
                @memset(active_bits, 0);

                const tau_fast = parseEnvF32("TF_SIOQ_DYNAMOE_TAU_FAST", 512.0);
                const tau_slow = parseEnvF32("TF_SIOQ_DYNAMOE_TAU_SLOW", 8192.0);
                const hyst_intra = parseEnvF32("TF_SIOQ_DYNAMOE_HYST", 1.15);
                const hyst_cross = parseEnvF32("TF_SIOQ_DYNAMOE_HYST_CROSS", 1.25);
                const cooldown: u32 = @intCast(parseEnvUsize("TF_SIOQ_DYNAMOE_COOLDOWN", 1));
                const max_wave = parseEnvUsize("TF_SIOQ_DYNAMOE_MAX_SWAPS", @max(1, if (staging_global > 0) staging_global else 48));
                const verify_stride: u64 = @intCast(parseEnvUsize("TF_SIOQ_DYNAMOE_VERIFY_STRIDE", 128));
                const freeze_at: u64 = @intCast(parseEnvUsize("TF_SIOQ_DYNAMOE_FREEZE_AT", 0));
                const skip_warmup = parseEnvUsize("TF_SIOQ_DYNAMOE_SKIP_WARMUP", 0) != 0;
                const overlap_min = parseEnvF32("TF_SIOQ_DYNAMOE_CACHE_OVERLAP", 0.90);

                dm.* = .{
                    .gpa = gpa,
                    .io = io,
                    .d = d,
                    .n_layers = n_layers,
                    .n_experts = n_experts,
                    .dims = dims,
                    .width = width,
                    .slots_per_layer = slots,
                    .active_budget = active_budget,
                    .staging_global = staging_global,
                    .total_phys = total_phys,
                    .max_layer_slots = max_layer_slots,
                    .k_min = k_min,
                    .max_dk_per_wave = max_dk_per_wave,
                    .pinned_frac = pinned_frac,
                    .comp_fd = comp_fd,
                    .data_offset = data_offset,
                    .up_bytes = up_bytes,
                    .dn_bytes = dn_bytes,
                    .expert_stride = expert_stride,
                    .companion_kind = companion_kind,
                    .mode = mode,
                    .commit_policy = commit_policy,
                    .sync_mode = sync_mode,
                    .tau_fast = tau_fast,
                    .tau_slow = tau_slow,
                    .hysteresis_intra = hyst_intra,
                    .hysteresis_cross = hyst_cross,
                    .cooldown_updates = cooldown,
                    .max_wave_swaps = max_wave,
                    .verify_token_stride = verify_stride,
                    .freeze_at = freeze_at,
                    .skip_warmup = skip_warmup,
                    .cache_overlap_min = overlap_min,
                    .cuda_ctx = cuda_ctx,
                    .copy_stream = copy_stream,
                    .copy_done = copy_done,
                    .hist_ready_ev = hist_ready_ev,
                    .retire_evs = retire_evs,
                    .bounce_raw = bounce_raw,
                    .bounce_bytes = bounce_bytes,
                    .bounce_slot_bytes = bounce_slot_bytes,
                    .bounce_slots = bounce_slots,
                    .bounce_evs = bounce_evs,
                    .h_slot_map_raw = h_slot_map_raw,
                    .h_slot_map = h_slot_map,
                    .h_l2g_raw = h_l2g_raw,
                    .h_local_to_gslot = h_local_to_gslot,
                    .h_hist_raw = h_hist_raw,
                    .h_hist_pin = h_hist_pin,
                    .h_hit_raw = h_hit_raw,
                    .h_hit_pin = h_hit_pin,
                    .pool_up = pool_up,
                    .pool_dn = pool_dn,
                    .d_slot_map = d_slot_map,
                    .d_local_to_gslot = d_local_to_gslot,
                    .d_hist = d_hist,
                    .d_hit_tot = d_hit_tot,
                    .d_hot_plan = d_hot_plan,
                    .slot_state = slot_state,
                    .slot_layer = slot_layer,
                    .slot_owner = slot_owner,
                    .slot_loc = slot_loc,
                    .slot_born = slot_born,
                    .slot_retire_gen = slot_retire_gen,
                    .layer_active_cnt = layer_active_cnt,
                    .ewma_fast = ewma_fast,
                    .ewma_slow = ewma_slow,
                    .sens = sens,
                    .cum_hist = cum_hist,
                    .last_window_touched = last_window_touched,
                    .sketch_counts = sketch_counts,
                    .lease_until = lease_until,
                    .lane_lease_enabled = lane_lease_enabled,
                    .lease_horizon = @intCast(lease_horizon),
                    .last_touch_step = last_touch_step,
                    .last_touch_ns = last_touch_ns,
                    .lru_cfg = lru_cfg,
                    .proto_bank = proto_bank,
                    .prefill_budget_ms = prefill_budget_ms,
                    .prefix_preload_enabled = prefix_preload_enabled,
                    .prefix_rescue_max_ms = prefix_rescue_max_ms,
                    .asym_overlap_enabled = asym_overlap_enabled,
                    .vmm_up = vmm_up,
                    .vmm_dn = vmm_dn,
                    .vmm_up_mapped = vmm_up_mapped,
                    .vmm_dn_mapped = vmm_dn_mapped,
                    .rdma_lib = rdma_lib,
                    .rdma_handle = rdma_handle,
                    .rdma_read_fn = rdma_read_fn,
                    .rdma_close_fn = rdma_close_fn,
                    .words_per_layer = wpl,
                    .active_bits = active_bits,
                    .stats_path = dupeEnv(gpa, "TF_SIOQ_DYNAMOE_STATS_OUT"),
                    .hist_path = dupeEnv(gpa, "TF_SIOQ_DYNAMOE_HIST_OUT"),
                    .profile_path = dupeEnv(gpa, "TF_SIOQ_DYNAMOE_PROFILE"),
                    .sketch_path = dupeEnv(gpa, "TF_SIOQ_DYNAMOE_SKETCH_FILE"),
                };

                if (std.c.getenv("TF_SIOQ_DYNAMOE_SENS_FILE")) |sp| {
                    dm.loadSensFile(std.mem.span(sp));
                }
                if (dm.sketch_path) |skp| {
                    if (fileExists(skp)) dm.loadSketchBank(skp);
                }
                if (parseEnvBool("TF_SIOQ_DYNAMOE_VMM_ELASTIC_TEST", false)) {
                    dm.runElasticVmmSelfTest();
                }

                if (mode == .all_hot and slots > 0) {
                    var g: usize = 0;
                    for (0..n_layers) |l| {
                        for (0..slots) |e| {
                            try dm.loadIntoGlobalSlotSync(l, e, g, e);
                            g += 1;
                        }
                    }
                } else if (slots > 0) {
                    if (std.c.getenv("TF_SIOQ_DYNAMOE_INIT_LIST")) |lp| {
                        try dm.loadStaticList(std.mem.span(lp));
                    } else if (dm.profile_path) |pp| {
                        if (fileExists(pp)) dm.loadStaticList(pp) catch {};
                    }
                }

                try dm.d_slot_map.upload(0, std.mem.sliceAsBytes(dm.h_slot_map));
                try dm.d_local_to_gslot.upload(0, std.mem.sliceAsBytes(dm.h_local_to_gslot));
                try d.check(d.api.cuMemsetD8_v2(dm.d_hist.ptr, 0, total_e * 4), "dynamoe zero hist");
                try d.check(d.api.cuMemsetD8_v2(dm.d_hit_tot.ptr, 0, 8), "dynamoe zero hit_tot");

                // Start persistent background DMA thread ONCE (zero per-wave Thread.spawn!)
                if (staging_global > 0) {
                    dm.dma_thread = try std.Thread.spawn(.{}, dmaWorkerLoop, .{dm});
                }

                const pool_mib = @as(f64, @floatFromInt(total_phys * expert_payload)) / (1024.0 * 1024.0);
                const bounce_mib = @as(f64, @floatFromInt(bounce_bytes)) / (1024.0 * 1024.0);
                std.log.info(
                    "sioq-dynamoe v2: mode={s} commit={s} budget={d}+{d}staging={d} ({d:.1} MiB) k=[{d}..{d}] bounce={d:.1}MiB({d}x) overlap>={d:.2}",
                    .{ @tagName(mode), @tagName(commit_policy), active_budget, staging_global, total_phys, pool_mib, k_min, max_layer_slots, bounce_mib, bounce_slots, overlap_min },
                );
                return dm;
            }

            pub fn deinit(self: *DynaMoe) void {
                if (self.dma_thread) |th| {
                    self.dma_mu.lockUncancelable(self.io);
                    self.dma_stop = true;
                    self.dma_mu.unlock(self.io);
                    self.dma_cv.signal(self.io);
                    th.join();
                    self.dma_thread = null;
                }
                if (self.hist_ready_ev) |*ev| ev.deinit();
                for (&self.retire_evs) |*ev| if (ev.*) |*e| e.deinit();
                for (&self.bounce_evs) |*ev| if (ev.*) |*e| e.deinit();
                if (self.copy_done) |*ce| ce.deinit();
                if (self.copy_stream) |*cs| cs.deinit();
                self.flushFiles();
                self.pending_swaps.deinit(self.gpa);
                self.history.deinit(self.gpa);
                if (self.stats_path) |p| self.gpa.free(p);
                if (self.hist_path) |p| self.gpa.free(p);
                if (self.profile_path) |p| self.gpa.free(p);
                if (self.sketch_path) |p| self.gpa.free(p);
                self.gpa.free(self.active_bits);
                self.proto_bank.deinit();
                self.gpa.free(self.last_touch_ns);
                self.gpa.free(self.last_touch_step);
                self.gpa.free(self.lease_until);
                self.gpa.free(self.sketch_counts);
                self.gpa.free(self.last_window_touched);
                self.gpa.free(self.cum_hist);
                self.gpa.free(self.sens);
                self.gpa.free(self.ewma_slow);
                self.gpa.free(self.ewma_fast);
                self.gpa.free(self.layer_active_cnt);
                self.gpa.free(self.slot_retire_gen);
                self.gpa.free(self.slot_born);
                self.gpa.free(self.slot_loc);
                self.gpa.free(self.slot_owner);
                self.gpa.free(self.slot_layer);
                self.gpa.free(self.slot_state);
                if (self.bounce_raw != null) _ = self.d.api.cuMemFreeHost(self.bounce_raw);
                if (self.h_hit_raw != null) _ = self.d.api.cuMemFreeHost(self.h_hit_raw);
                if (self.h_hist_raw != null) _ = self.d.api.cuMemFreeHost(self.h_hist_raw);
                if (self.h_l2g_raw != null) _ = self.d.api.cuMemFreeHost(self.h_l2g_raw);
                if (self.h_slot_map_raw != null) _ = self.d.api.cuMemFreeHost(self.h_slot_map_raw);
                self.d_hot_plan.free();
                self.d_hit_tot.free();
                self.d_hist.free();
                self.d_local_to_gslot.free();
                self.d_slot_map.free();
                if (self.vmm_dn) |*vd| {
                    vd.unmapAt(0, self.vmm_dn_mapped);
                    vd.close();
                } else self.pool_dn.free();
                if (self.vmm_up) |*vu| {
                    vu.unmapAt(0, self.vmm_up_mapped);
                    vu.close();
                } else self.pool_up.free();
                if (self.rdma_handle) |h| {
                    if (self.rdma_close_fn) |cf| cf(h);
                    self.rdma_handle = null;
                }
                if (self.rdma_lib) |*l| {
                    l.close();
                    self.rdma_lib = null;
                }
                if (self.comp_fd >= 0) _ = std.c.close(self.comp_fd);
                self.gpa.destroy(self);
            }

            pub fn activeBudget(self: *const DynaMoe) usize {
                return self.active_budget;
            }

            pub fn physSlots(self: *const DynaMoe) usize {
                return self.total_phys;
            }

            pub fn maxLayerSlots(self: *const DynaMoe) usize {
                return self.max_layer_slots;
            }

            pub fn isRefinementPlane(self: *const DynaMoe) bool {
                return self.companion_kind == 1;
            }

            pub fn layerSlotMapPtr(self: *const DynaMoe, layer: usize) u64 {
                return self.d_slot_map.ptr + layer * self.n_experts * 4;
            }

            pub fn refPoolUpPtr(self: *const DynaMoe) u64 {
                return self.pool_up.ptr;
            }

            pub fn refPoolDnPtr(self: *const DynaMoe) u64 {
                return self.pool_dn.ptr;
            }

            /// Single-pass Option B telemetry counter (<1 us): updates w^2 histogram & hot hit count without splitting!
            pub fn countOnly(self: *const DynaMoe, stream: cuda.Stream, count_fn: cuda.Function, layer: usize, picks: u64, wts: u64, pairs: usize) !void {
                var a: cuda.Args = .{};
                a.add(picks);
                a.add(wts);
                a.add(self.d_slot_map.ptr + layer * self.n_experts * 4);
                a.add(self.d_hist.ptr + layer * self.n_experts * 4);
                a.add(self.d_hit_tot.ptr);
                a.add(@as(i32, @intCast(pairs)));
                a.add(@as(i32, @intCast(self.n_experts)));
                try cuda.launch.launch(count_fn, .{
                    .grid = .{ .x = @intCast((pairs + 255) / 256), .y = 1, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                }, stream, &a);
            }

            pub fn hotPlan(self: *const DynaMoe) cuda.grouped.Plan {
                const base = self.d_hot_plan.ptr;
                return .{
                    .members = base,
                    .items = base + 2048 * 4,
                    .counts = base + (2048 + 3 * 2304) * 4,
                    .rank = 0,
                    .hist = 0,
                };
            }

            pub fn splitAndCount(self: *const DynaMoe, stream: cuda.Stream, split_fn: cuda.Function, layer: usize, picks: u64, wts: u64, picks_cold: u64, picks_hot: u64, pairs: usize, skip_cold: i32) !void {
                var a: cuda.Args = .{};
                a.add(picks);
                a.add(wts);
                a.add(picks_cold);
                a.add(picks_hot);
                a.add(self.d_slot_map.ptr + layer * self.n_experts * 4);
                a.add(self.d_hist.ptr + layer * self.n_experts * 4);
                a.add(self.d_hit_tot.ptr);
                a.add(@as(i32, @intCast(pairs)));
                a.add(@as(i32, @intCast(self.n_experts)));
                a.add(skip_cold);
                a.add(@as(i32, @intCast(self.max_layer_slots)));
                try cuda.launch.launch(split_fn, .{
                    .grid = .{ .x = @intCast((pairs + 255) / 256), .y = 1, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                }, stream, &a);
            }

            /// Remaps `plan.items[3*k]` from layer-local ordinal `0..max_layer_slots-1` to global pool slot `0..total_phys-1`.
            pub fn remapHotItems(self: *const DynaMoe, stream: cuda.Stream, remap_fn: cuda.Function, layer: usize, plan: cuda.grouped.Plan, max_items: usize, skip_local: i32, skip_gslot: i32) !void {
                if (max_items == 0) return;
                var a: cuda.Args = .{};
                a.add(plan.items);
                a.add(plan.counts);
                a.add(self.d_local_to_gslot.ptr + layer * self.max_layer_slots * 4);
                a.add(skip_local);
                a.add(skip_gslot);
                try cuda.launch.launch(remap_fn, .{
                    .grid = .{ .x = @intCast(@max(1, (max_items + 255) / 256)), .y = 1, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                }, stream, &a);
            }

            /// Fused 1-block decode split + w^2 mass histogram + direct global-pool hot grouped-GEMM plan (<3 us!).
            pub fn splitAndPlanHot(self: *const DynaMoe, stream: cuda.Stream, fn_fused: cuda.Function, layer: usize, picks: u64, wts: u64, picks_cold: u64, pairs: usize, skip_cold: i32, tile: usize) !void {
                const hp = self.hotPlan();
                var a: cuda.Args = .{};
                a.add(picks);
                a.add(wts);
                a.add(picks_cold);
                a.add(self.d_slot_map.ptr + layer * self.n_experts * 4);
                a.add(self.d_hist.ptr + layer * self.n_experts * 4);
                a.add(self.d_hit_tot.ptr);
                a.add(hp.members);
                a.add(hp.items);
                a.add(hp.counts);
                a.add(@as(i32, @intCast(pairs)));
                a.add(@as(i32, @intCast(self.n_experts)));
                a.add(skip_cold);
                a.add(@as(i32, @intCast(self.max_layer_slots)));
                a.add(@as(i32, @intCast(tile)));
                try cuda.launch.launch(fn_fused, .{
                    .grid = .{ .x = 1, .y = 1, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                }, stream, &a);
            }

            /// Global pool view (indexes `gslot` 0..total_phys-1 directly) with inherited SwiGLU `.limit` (D8 fix!).
            pub fn hotLayerView(self: *const DynaMoe, _: usize, limit: f32) cuda.experts.Layer {
                return .{
                    .format = .e2m3,
                    .up = self.pool_up.ptr,
                    .down = self.pool_dn.ptr,
                    .width = self.width,
                    .dims = self.dims,
                    .experts = self.total_phys,
                    .limit = limit,
                };
            }

            /// Stamps a prompt-cache snapshot (or Held share state) with current epoch, `H_P`, `T_P`, & `<=1 KiB` prefix manifest.
            pub fn stampSnap(self: *const DynaMoe, gpa: std.mem.Allocator, snap: anytype) void {
                snap.dynamoe_epoch = self.epoch;
                if (self.active_budget == 0) {
                    snap.dynamoe_bits = null;
                    snap.dynamoe_touched = null;
                    if (@hasField(@TypeOf(snap.*), "dynamoe_prefix_manifest")) {
                        snap.dynamoe_prefix_manifest = null;
                    }
                    return;
                }
                if (snap.dynamoe_bits) |old| gpa.free(old);
                snap.dynamoe_bits = gpa.dupe(u64, self.active_bits) catch null;

                // Read live GPU d_hist (e.g. 40 KiB) after synchronized forward so P_A gets its exact touched set & manifest!
                const total_e = self.n_layers * self.n_experts;
                var live_hist: ?[]u32 = null;
                defer if (live_hist) |lh| gpa.free(lh);
                var has_live_hist = false;
                if (gpa.alloc(u32, total_e)) |lh| {
                    if (self.d.api.cuMemcpyDtoH_v2(lh.ptr, self.d_hist.ptr, total_e * 4) == 0) {
                        for (lh) |v| {
                            if (v != 0) {
                                has_live_hist = true;
                                break;
                            }
                        }
                        if (has_live_hist) live_hist = lh else gpa.free(lh);
                    } else {
                        gpa.free(lh);
                    }
                } else |_| {}

                if (snap.dynamoe_touched) |old| gpa.free(old);
                if (live_hist) |lh| {
                    if (gpa.alloc(u8, self.last_window_touched.len)) |tbuf| {
                        @memset(tbuf, 0);
                        for (0..total_e) |idx| {
                            if (lh[idx] != 0) tbuf[idx >> 3] |= @as(u8, 1) << @intCast(idx & 7);
                        }
                        snap.dynamoe_touched = tbuf;
                    } else |_| {
                        snap.dynamoe_touched = gpa.dupe(u8, self.last_window_touched) catch null;
                    }
                } else {
                    snap.dynamoe_touched = gpa.dupe(u8, self.last_window_touched) catch null;
                }
                const hist_src: []const u32 = if (live_hist) |lh| lh else self.h_hist_pin;
                if (@hasField(@TypeOf(snap.*), "dynamoe_prefix_manifest")) {
                    if (snap.dynamoe_prefix_manifest) |old| gpa.free(old);
                    snap.dynamoe_prefix_manifest = proto.buildPrefixManifestFromHist(
                        gpa,
                        self.n_layers,
                        self.n_experts,
                        hist_src,
                        self.h_slot_map,
                        proto.PREFIX_MANIFEST_MAX,
                    ) catch null;
                }
                // Per-lane soft-lease RCU protection: protect touched hot experts so multi-turn KV survives co-tenant shifts!
                if (self.lane_lease_enabled) {
                    const until = self.updates + self.lease_horizon;
                    const t_src: []const u8 = snap.dynamoe_touched orelse self.last_window_touched;
                    for (0..total_e) |idx| {
                        if (((t_src[idx >> 3] >> @intCast(idx & 7)) & 1) == 0) continue;
                        if (self.h_slot_map[idx] >= 0 and until > self.lease_until[idx]) {
                            self.lease_until[idx] = until;
                        }
                    }
                }
            }

            const OverlapReport = struct {
                ok: bool,
                touched_tot: u64 = 0,
                touched_same: u64 = 0,
                hot_to_cold: u64 = 0,
                cold_to_hot: u64 = 0,
            };

            fn evalSnapOverlap(self: *const DynaMoe, snap_epoch: u64, snap_bits: ?[]const u64, snap_touched: ?[]const u8) OverlapReport {
                if (self.active_budget == 0 or snap_epoch == 0 or snap_epoch == self.epoch) {
                    return .{ .ok = true };
                }
                const bits = snap_bits orelse return .{ .ok = false };
                if (bits.len != self.active_bits.len) return .{ .ok = false };
                if (snap_touched) |t_bytes| {
                    if (t_bytes.len == self.last_window_touched.len) {
                        var touched_tot: u64 = 0;
                        var touched_same: u64 = 0;
                        var h2c: u64 = 0;
                        var c2h: u64 = 0;
                        const total_e = self.n_layers * self.n_experts;
                        for (0..total_e) |idx| {
                            if (((t_bytes[idx >> 3] >> @intCast(idx & 7)) & 1) == 0) continue;
                            touched_tot += 1;
                            const l = idx / self.n_experts;
                            const e = idx % self.n_experts;
                            const wi = l * self.words_per_layer + (e >> 6);
                            const sh: u6 = @intCast(e & 63);
                            const was_hot = (bits[wi] >> sh) & 1;
                            const now_hot = (self.active_bits[wi] >> sh) & 1;
                            if (was_hot == now_hot) {
                                touched_same += 1;
                            } else if (was_hot == 1 and now_hot == 0) {
                                h2c += 1;
                            } else {
                                c2h += 1;
                                if (self.asym_overlap_enabled) touched_same += 1;
                            }
                        }
                        if (touched_tot > 0) {
                            const ratio = @as(f32, @floatFromInt(touched_same)) / @as(f32, @floatFromInt(touched_tot));
                            return .{
                                .ok = ratio >= self.cache_overlap_min,
                                .touched_tot = touched_tot,
                                .touched_same = touched_same,
                                .hot_to_cold = h2c,
                                .cold_to_hot = c2h,
                            };
                        }
                    }
                }
                var inter: u64 = 0;
                var total: u64 = 0;
                for (bits, self.active_bits) |a, b| {
                    inter += @popCount(a & b);
                    total += @popCount(a);
                }
                if (total == 0) return .{ .ok = false };
                const ratio = @as(f32, @floatFromInt(inter)) / @as(f32, @floatFromInt(total));
                return .{ .ok = ratio >= self.cache_overlap_min };
            }

            /// `(T_P, H_P)` touched-expert prompt-cache coherence check (D7 fix: no `total == 0` false-accept!).
            pub fn checkSnap(self: *DynaMoe, snap_epoch: u64, snap_bits: ?[]const u64, snap_touched: ?[]const u8) bool {
                const rep = self.evalSnapOverlap(snap_epoch, snap_bits, snap_touched);
                if (rep.ok) {
                    self.cache_hits_accepted += 1;
                    return true;
                }
                self.cache_hits_rejected_drift += 1;
                return false;
            }

            fn waitPendingDmaMs(self: *DynaMoe, budget_ms: u64) bool {
                if (!self.pending_copy) return true;
                if (self.dma_done.load(.acquire)) return true;
                if (budget_ms == 0) return false;
                const deadline = proto.monotonicNs() + budget_ms * 1_000_000;
                while (!self.dma_done.load(.acquire)) {
                    if (proto.monotonicNs() >= deadline) return false;
                    var req: std.c.timespec = .{ .sec = 0, .nsec = 250_000 };
                    _ = std.c.nanosleep(&req, null);
                }
                return true;
            }

            fn renewPrefixLeases(self: *DynaMoe, manifest: ?[]const proto.PrefixExpertEntry, snap_touched: ?[]const u8) void {
                const now_ns = proto.monotonicNs();
                const until = self.updates + self.lease_horizon;
                if (manifest) |m| {
                    for (m) |ent| {
                        const l: usize = ent.layer;
                        const e: usize = ent.expert;
                        if (l >= self.n_layers or e >= self.n_experts) continue;
                        const idx = l * self.n_experts + e;
                        self.last_touch_step[idx] = self.updates;
                        self.last_touch_ns[idx] = now_ns;
                        if (self.lane_lease_enabled and self.h_slot_map[idx] >= 0 and until > self.lease_until[idx]) {
                            self.lease_until[idx] = until;
                        }
                    }
                    return;
                }
                if (snap_touched) |t_bytes| {
                    if (t_bytes.len == self.last_window_touched.len) {
                        const total_e = self.n_layers * self.n_experts;
                        for (0..total_e) |idx| {
                            if (((t_bytes[idx >> 3] >> @intCast(idx & 7)) & 1) == 0) continue;
                            self.last_touch_step[idx] = self.updates;
                            self.last_touch_ns[idx] = now_ns;
                            if (self.lane_lease_enabled and self.h_slot_map[idx] >= 0 and until > self.lease_until[idx]) {
                                self.lease_until[idx] = until;
                            }
                        }
                    }
                }
            }

            /// Pillar 3: Path 1 (accepted prefix warm-suffix pre-load & lease renewal) +
            /// Path 2 (coherent KV rescue of drifted prefix snapshots via bounded NVMe pre-load before KV restore).
            pub fn checkOrRescueSnap(
                self: *DynaMoe,
                stream: cuda.Stream,
                snap_epoch: u64,
                snap_bits: ?[]const u64,
                snap_touched: ?[]const u8,
                manifest: ?[]const proto.PrefixExpertEntry,
                prefix_len: usize,
                active_lanes: usize,
            ) bool {
                const rep = self.evalSnapOverlap(snap_epoch, snap_bits, snap_touched);
                if (rep.ok) {
                    self.cache_hits_accepted += 1;
                    if (self.prefix_preload_enabled and self.active_budget > 0) {
                        self.renewPrefixLeases(manifest, snap_touched);
                        // Path 1: Queue async warm-suffix pre-load for high-mass cold experts in manifest
                        if (manifest) |m| {
                            if (self.pending_copy and self.dma_done.load(.acquire)) {
                                _ = self.commitPendingAsync(stream) catch false;
                            }
                            if (self.mode == .adaptive and self.commit_policy != .frozen_static and self.staging_global > 0 and !self.sync_mode and !self.pending_copy) {
                                var targets: [96]usize = undefined;
                                var nt: usize = 0;
                                for (m) |ent| {
                                    if (nt >= targets.len) break;
                                    const l: usize = ent.layer;
                                    const e: usize = ent.expert;
                                    if (l >= self.n_layers or e >= self.n_experts) continue;
                                    const idx = l * self.n_experts + e;
                                    if (self.h_slot_map[idx] < 0) {
                                        targets[nt] = idx;
                                        nt += 1;
                                    }
                                }
                                if (nt > 0) {
                                    const launched = self.launchTargetedWave(targets[0..nt], active_lanes, false) catch 0;
                                    if (launched > 0) self.prefix_preloads += 1;
                                }
                            }
                        }
                    }
                    return true;
                }

                // Path 2: Coherent KV Rescue — only when adaptive, allowed, and hot->cold restores can reach overlap_min!
                if (self.prefix_rescue_max_ms > 0 and self.mode == .adaptive and self.commit_policy != .frozen_static and
                    self.staging_global > 0 and !self.sync_mode and rep.touched_tot > 0 and rep.hot_to_cold > 0)
                blk_rescue: {
                    const need_same: u64 = @intFromFloat(@ceil(@as(f64, @floatFromInt(rep.touched_tot)) * @as(f64, self.cache_overlap_min)));
                    if (rep.touched_same >= need_same) break :blk_rescue;
                    const need_k: usize = @intCast(need_same - rep.touched_same);
                    // Gate 1: Restoring hot->cold experts alone must be able to reach overlap_min
                    if (need_k > rep.hot_to_cold) break :blk_rescue;
                    const max_rescue = @min(self.staging_global * 4, 512);
                    if (need_k > max_rescue) break :blk_rescue;

                    // Gate 2: Cost-Benefit Gate (t_rescue <= RESCUE_MAX_MS and < 0.25 * t_reprefill)
                    const est_rescue_ms: f64 = @as(f64, @floatFromInt(need_k)) * @max(0.05, self.avg_ms_per_expert);
                    // Conservative prefill speed estimate (~4-12 tok/ms on 20-35B MoE -> 0.08 ms/tok)
                    const est_reprefill_ms: f64 = @max(10.0, @as(f64, @floatFromInt(prefix_len)) * 0.08);
                    if (est_rescue_ms > @as(f64, @floatFromInt(self.prefix_rescue_max_ms)) or est_rescue_ms >= 0.25 * est_reprefill_ms) {
                        break :blk_rescue;
                    }

                    // Drain any in-flight wave briefly before launching rescue
                    if (self.pending_copy) {
                        if (!self.waitPendingDmaMs(5)) break :blk_rescue;
                        _ = self.commitPendingAsync(stream) catch break :blk_rescue;
                        // Re-check in case the committed wave already satisfied overlap!
                        if (self.evalSnapOverlap(snap_epoch, snap_bits, snap_touched).ok) {
                            self.cache_hits_accepted += 1;
                            self.renewPrefixLeases(manifest, snap_touched);
                            return true;
                        }
                    }

                    // Build ranked missing hot set M_miss = { (l,e) in T_P : H_P=1 and H_now=0 }
                    const bits = snap_bits orelse break :blk_rescue;
                    const t_bytes = snap_touched orelse break :blk_rescue;
                    var miss_targets: [512]usize = undefined;
                    var nm: usize = 0;

                    // First add missing hot experts from mass-ranked manifest (highest mass_q9 first!)
                    if (manifest) |m| {
                        for (m) |ent| {
                            if (nm >= need_k or nm >= miss_targets.len) break;
                            if (ent.was_hot == 0) continue;
                            const l: usize = ent.layer;
                            const e: usize = ent.expert;
                            if (l >= self.n_layers or e >= self.n_experts) continue;
                            const idx = l * self.n_experts + e;
                            if (((t_bytes[idx >> 3] >> @intCast(idx & 7)) & 1) == 0) continue;
                            if (self.h_slot_map[idx] >= 0) continue;
                            const wi = l * self.words_per_layer + (e >> 6);
                            const sh: u6 = @intCast(e & 63);
                            if (((bits[wi] >> sh) & 1) == 0) continue;
                            miss_targets[nm] = idx;
                            nm += 1;
                        }
                    }
                    // Fill remainder from T_P & H_P & ~H_now if manifest had fewer than need_k
                    if (nm < need_k) {
                        const total_e = self.n_layers * self.n_experts;
                        for (0..total_e) |idx| {
                            if (nm >= need_k or nm >= miss_targets.len) break;
                            if (((t_bytes[idx >> 3] >> @intCast(idx & 7)) & 1) == 0) continue;
                            if (self.h_slot_map[idx] >= 0) continue;
                            const l = idx / self.n_experts;
                            const e = idx % self.n_experts;
                            const wi = l * self.words_per_layer + (e >> 6);
                            const sh: u6 = @intCast(e & 63);
                            if (((bits[wi] >> sh) & 1) == 0) continue;
                            var dup = false;
                            for (miss_targets[0..nm]) |prev| if (prev == idx) {
                                dup = true;
                                break;
                            };
                            if (dup) continue;
                            miss_targets[nm] = idx;
                            nm += 1;
                        }
                    }
                    if (nm < need_k) break :blk_rescue;

                    const t0 = proto.monotonicNs();
                    const deadline_ns = t0 + self.prefix_rescue_max_ms * 1_000_000;
                    var offset: usize = 0;
                    var waves_run: usize = 0;
                    while (offset < need_k and waves_run < 4) : (waves_run += 1) {
                        const now_ns = proto.monotonicNs();
                        if (now_ns >= deadline_ns) break :blk_rescue;
                        const rem_ms = @max(@as(u64, 1), (deadline_ns - now_ns + 999_999) / 1_000_000);
                        const batch = @min(need_k - offset, self.staging_global);
                        // Gate 3: Strictly require unleased victims (never steal leased slots at c >= 2!)
                        const launched = self.launchTargetedWave(miss_targets[offset .. offset + batch], active_lanes, true) catch break :blk_rescue;
                        if (launched < batch) break :blk_rescue;
                        if (!self.waitPendingDmaMs(rem_ms)) break :blk_rescue;
                        const committed = self.commitPendingAsync(stream) catch break :blk_rescue;
                        if (!committed) break :blk_rescue;
                        offset += launched;
                        if (self.evalSnapOverlap(snap_epoch, snap_bits, snap_touched).ok) {
                            const dt = proto.monotonicNs() -| t0;
                            self.prefix_rescues += 1;
                            self.prefix_rescue_ns_total += dt;
                            self.cache_hits_accepted += 1;
                            self.renewPrefixLeases(manifest, snap_touched);
                            return true;
                        }
                    }
                }

                self.cache_hits_rejected_drift += 1;
                return false;
            }

            inline fn setActiveBit(self: *DynaMoe, layer: usize, expert: usize, on: bool) void {
                const idx = layer * self.words_per_layer + (expert >> 6);
                const mask: u64 = @as(u64, 1) << @intCast(expert & 63);
                if (on) self.active_bits[idx] |= mask else self.active_bits[idx] &= ~mask;
            }

            fn preadExpertInto(self: *DynaMoe, layer: usize, expert: usize, dst: [*]u8) !void {
                const off_u64: u64 = @intCast(self.data_offset + (layer * self.n_experts + expert) * self.expert_stride);
                const need = self.up_bytes + self.dn_bytes;
                if (self.rdma_handle) |h| {
                    const rf = self.rdma_read_fn orelse return error.ReadFailed;
                    if (rf(h, off_u64, dst, need) != 0) return error.ReadFailed;
                    _ = self.rdma_reads.fetchAdd(1, .monotonic);
                    return;
                }
                const off: i64 = @intCast(off_u64);
                var got: usize = 0;
                while (got < need) {
                    const n = pread(self.comp_fd, dst + got, need - got, off + @as(i64, @intCast(got)));
                    if (n <= 0) return error.ReadFailed;
                    got += @intCast(n);
                }
            }

            fn findFreeLocalOrd(self: *const DynaMoe, layer: usize) ?usize {
                const base_l2g = layer * self.max_layer_slots;
                const sentinel: i32 = @intCast(self.total_phys);
                for (0..self.max_layer_slots) |loc| {
                    if (self.h_local_to_gslot[base_l2g + loc] == sentinel) return loc;
                }
                return null;
            }

            fn loadIntoGlobalSlotSync(self: *DynaMoe, layer: usize, expert: usize, gslot: usize, loc: usize) !void {
                const base_e = layer * self.n_experts;
                const base_l2g = layer * self.max_layer_slots;
                const sentinel: i32 = @intCast(self.total_phys);
                if (self.slot_state[gslot] == .active and self.slot_owner[gslot] >= 0 and self.slot_layer[gslot] >= 0) {
                    const ol: usize = @intCast(self.slot_layer[gslot]);
                    const oe: usize = @intCast(self.slot_owner[gslot]);
                    const oloc: usize = @intCast(self.slot_loc[gslot]);
                    self.h_slot_map[ol * self.n_experts + oe] = -1;
                    self.h_local_to_gslot[ol * self.max_layer_slots + oloc] = sentinel;
                    self.setActiveBit(ol, oe, false);
                    self.layer_active_cnt[ol] -|= 1;
                    self.demotions += 1;
                }
                const bounce_ptr: [*]u8 = @ptrCast(@alignCast(self.bounce_raw.?));
                try self.preadExpertInto(layer, expert, bounce_ptr);
                const dst_up = self.pool_up.ptr + gslot * self.up_bytes;
                const dst_dn = self.pool_dn.ptr + gslot * self.dn_bytes;
                try self.d.check(self.d.api.cuMemcpyHtoD_v2(dst_up, bounce_ptr, self.up_bytes), "dynamoe sync h2d up");
                try self.d.check(self.d.api.cuMemcpyHtoD_v2(dst_dn, bounce_ptr + self.up_bytes, self.dn_bytes), "dynamoe sync h2d dn");

                self.slot_state[gslot] = .active;
                self.slot_layer[gslot] = @intCast(layer);
                self.slot_owner[gslot] = @intCast(expert);
                self.slot_loc[gslot] = @intCast(loc);
                self.slot_born[gslot] = @truncate(self.updates);
                self.h_slot_map[base_e + expert] = @as(i32, @intCast((loc << 16) | gslot));
                self.h_local_to_gslot[base_l2g + loc] = @intCast(gslot);
                self.setActiveBit(layer, expert, true);
                self.layer_active_cnt[layer] += 1;
                self.promotions += 1;
            }

            /// Persistent DMA worker thread: reads companion via `pread` into `WRITECOMBINED` pinned bounce ring,
            /// queues async H2D copies on `copy_stream`, checks EVERY CUDA return code (`D2`), and records `copy_done`.
            fn dmaWorkerLoop(self: *DynaMoe) void {
                const ctx_rc = self.d.api.cuCtxSetCurrent(self.cuda_ctx);
                if (ctx_rc != cuda.abi.success) {
                    self.dma_err.store(@intCast(@as(u32, @bitCast(ctx_rc))), .release);
                    return;
                }
                const cs = self.copy_stream orelse return;
                const cdone = self.copy_done orelse return;
                const bounce_base: [*]u8 = @ptrCast(@alignCast(self.bounce_raw orelse return));

                while (true) {
                    self.dma_mu.lockUncancelable(self.io);
                    while (!self.dma_stop and !self.dma_has_work) {
                        self.dma_cv.waitUncancelable(self.io, &self.dma_mu);
                    }
                    const stop = self.dma_stop;
                    if (!stop) self.dma_has_work = false;
                    self.dma_mu.unlock(self.io);
                    if (stop) break;

                    var t0: std.c.timespec = undefined;
                    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t0);

                    var err_code: u32 = 0;
                    // Hardware-order copy_stream after the most recent RCU retire event if any was recorded!
                    if (self.retire_gen > 0) {
                        const rslot = (self.retire_gen - 1) & (RETIRE_RING - 1);
                        if (self.retire_evs[rslot]) |rev| {
                            cs.wait(rev) catch {
                                err_code = 101;
                            };
                        }
                    }

                    if (err_code == 0) {
                        for (self.pending_swaps.items, 0..) |ps, idx| {
                            const b = idx % self.bounce_slots;
                            if (idx >= self.bounce_slots) {
                                if (self.bounce_evs[b]) |bev| {
                                    bev.synchronize() catch {
                                        err_code = 102;
                                        break;
                                    };
                                }
                            }
                            const bptr = bounce_base + b * self.bounce_slot_bytes;
                            self.preadExpertInto(ps.dst_layer, ps.new_expert, bptr) catch {
                                err_code = 103;
                                break;
                            };
                            const gslot: usize = ps.new_gslot;
                            const dst_up = self.pool_up.ptr + gslot * self.up_bytes;
                            const dst_dn = self.pool_dn.ptr + gslot * self.dn_bytes;
                            const rc1 = self.d.api.cuMemcpyHtoDAsync_v2(dst_up, bptr, self.up_bytes, cs.handle);
                            if (rc1 != cuda.abi.success) {
                                err_code = @bitCast(rc1);
                                break;
                            }
                            const rc2 = self.d.api.cuMemcpyHtoDAsync_v2(dst_dn, bptr + self.up_bytes, self.dn_bytes, cs.handle);
                            if (rc2 != cuda.abi.success) {
                                err_code = @bitCast(rc2);
                                break;
                            }
                            if (self.bounce_evs[b]) |bev| {
                                bev.record(cs) catch {
                                    err_code = 104;
                                    break;
                                };
                            }
                        }
                    }

                    if (err_code == 0) {
                        cdone.record(cs) catch {
                            err_code = 105;
                        };
                        if (err_code == 0) {
                            cs.synchronize() catch {
                                err_code = 106;
                            };
                        }
                    }

                    var t1: std.c.timespec = undefined;
                    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t1);
                    const dt_ns: i64 = (@as(i64, @intCast(t1.sec)) - @as(i64, @intCast(t0.sec))) * 1_000_000_000 + (@as(i64, @intCast(t1.nsec)) - @as(i64, @intCast(t0.nsec)));
                    self.dma_last_ns.store(if (dt_ns > 0) @intCast(dt_ns) else 0, .release);
                    self.dma_err.store(err_code, .release);
                    self.dma_done.store(true, .release);
                    self.dma_busy.store(false, .release);
                }
            }

            /// Reclaims any `RETIRING` global slots whose `retire_ev` on `compute_stream` has completed!
            fn reclaimRetiredSlots(self: *DynaMoe) void {
                if (self.retire_gen == 0) return;
                for (0..self.total_phys) |g| {
                    if (self.slot_state[g] != .retiring) continue;
                    const rg = self.slot_retire_gen[g];
                    // Generations older than RETIRE_RING have already been retired & waited on.
                    if (self.retire_gen >= rg + RETIRE_RING) {
                        self.slot_state[g] = .free;
                        self.slot_layer[g] = -1;
                        self.slot_owner[g] = -1;
                        self.slot_loc[g] = -1;
                        continue;
                    }
                    const ev = self.retire_evs[rg & (RETIRE_RING - 1)] orelse {
                        self.slot_state[g] = .free;
                        continue;
                    };
                    if (ev.done() catch false) {
                        self.slot_state[g] = .free;
                        self.slot_layer[g] = -1;
                        self.slot_owner[g] = -1;
                        self.slot_loc[g] = -1;
                    }
                }
            }

            /// Atomically commits a completed background DMA wave into `d_slot_map` & `d_local_to_gslot` (<5 us async upload!).
            /// Records an RCU `retire_ev` on `stream` so evicted slots cannot be overwritten while in-flight kernels read them (`D3`).
            fn commitPendingAsync(self: *DynaMoe, stream: cuda.Stream) !bool {
                if (!self.pending_copy) return false;
                if (!self.dma_done.load(.acquire)) return false;

                const err_code = self.dma_err.load(.acquire);
                const wave_ns = self.dma_last_ns.load(.acquire);
                self.wave_dma_ns_total += wave_ns;
                if (wave_ns > self.wave_dma_ns_max) self.wave_dma_ns_max = wave_ns;

                if (err_code != 0) {
                    // Fail closed on DMA error (D2): free staged slots, do NOT flip map!
                    for (self.pending_swaps.items) |ps| {
                        self.slot_state[ps.new_gslot] = .free;
                    }
                    self.dma_errors += 1;
                    self.pending_swaps.clearRetainingCapacity();
                    self.pending_copy = false;
                    std.log.warn("sioq-dynamoe: aborted DMA wave due to error code {d}", .{err_code});
                    return false;
                }

                if (self.copy_done) |cdone| {
                    try stream.wait(cdone);
                }

                const now_u: u32 = @truncate(self.updates);
                const cur_gen = self.retire_gen;
                const sentinel: i32 = @intCast(self.total_phys);

                for (self.pending_swaps.items) |ps| {
                    const dl: usize = ps.dst_layer;
                    const ne: usize = ps.new_expert;
                    const ng: usize = ps.new_gslot;
                    var dloc: usize = ps.dst_loc;

                    if (ps.old_gslot >= 0 and ps.old_expert >= 0 and ps.src_layer >= 0 and ps.old_loc >= 0) {
                        const sl: usize = @intCast(ps.src_layer);
                        const og: usize = @intCast(ps.old_gslot);
                        const oe: usize = @intCast(ps.old_expert);
                        const oloc: usize = @intCast(ps.old_loc);

                        self.h_slot_map[sl * self.n_experts + oe] = -1;
                        self.h_local_to_gslot[sl * self.max_layer_slots + oloc] = sentinel;
                        self.setActiveBit(sl, oe, false);
                        self.layer_active_cnt[sl] -|= 1;

                        // Transition evicted slot to RETIRING until compute_stream passes retire_ev (D3!)
                        self.slot_state[og] = .retiring;
                        self.slot_retire_gen[og] = cur_gen;
                        self.slot_layer[og] = -1;
                        self.slot_owner[og] = -1;
                        self.slot_loc[og] = -1;
                        self.demotions += 1;

                        if (sl == dl) {
                            dloc = oloc; // reuse exact local ordinal in intra-layer swap
                        } else {
                            self.cross_layer_transfers += 1;
                        }
                    }

                    // Ensure destination local ordinal is valid & free
                    if (self.h_local_to_gslot[dl * self.max_layer_slots + dloc] != sentinel) {
                        dloc = self.findFreeLocalOrd(dl) orelse {
                            self.slot_state[ng] = .free;
                            continue;
                        };
                    }

                    self.slot_state[ng] = .active;
                    self.slot_layer[ng] = @intCast(dl);
                    self.slot_owner[ng] = @intCast(ne);
                    self.slot_loc[ng] = @intCast(dloc);
                    self.slot_born[ng] = now_u;
                    self.last_touch_step[dl * self.n_experts + ne] = self.updates;
                    self.last_touch_ns[dl * self.n_experts + ne] = proto.monotonicNs();
                    self.h_slot_map[dl * self.n_experts + ne] = @as(i32, @intCast((dloc << 16) | ng));
                    self.h_local_to_gslot[dl * self.max_layer_slots + dloc] = @intCast(ng);
                    self.setActiveBit(dl, ne, true);
                    self.layer_active_cnt[dl] += 1;
                    self.promotions += 1;
                }

                if (self.pending_swaps.items.len > 0) {
                    if (wave_ns > 0) {
                        const per_e_ms = (@as(f64, @floatFromInt(wave_ns)) / 1e6) / @as(f64, @floatFromInt(self.pending_swaps.items.len));
                        self.avg_ms_per_expert = 0.75 * self.avg_ms_per_expert + 0.25 * std.math.clamp(per_e_ms, 0.02, 10.0);
                    }
                    const map_bytes = std.mem.sliceAsBytes(self.h_slot_map);
                    const l2g_bytes = std.mem.sliceAsBytes(self.h_local_to_gslot);
                    try self.d.check(self.d.api.cuMemcpyHtoDAsync_v2(self.d_slot_map.ptr, map_bytes.ptr, map_bytes.len, stream.handle), "dynamoe flip map");
                    try self.d.check(self.d.api.cuMemcpyHtoDAsync_v2(self.d_local_to_gslot.ptr, l2g_bytes.ptr, l2g_bytes.len, stream.handle), "dynamoe flip l2g");
                    if (self.retire_evs[cur_gen & (RETIRE_RING - 1)]) |rev| {
                        try rev.record(stream);
                    }
                    self.retire_gen += 1;
                    self.epoch += 1;
                    self.async_waves_committed += 1;
                }

                self.pending_swaps.clearRetainingCapacity();
                self.pending_copy = false;
                return true;
            }

            inline fn expertScore(self: *const DynaMoe, idx: usize) f32 {
                return (0.75 * self.ewma_fast[idx] + 0.25 * self.ewma_slow[idx]) * self.sens[idx];
            }

            /// Computes normalized routing entropy `H / log(E)` over current EWMA to gate hysteresis during diffuse mixes.
            fn computeNormalizedEntropy(self: *const DynaMoe) f32 {
                var sum: f64 = 0.0;
                for (self.ewma_fast) |v| sum += @as(f64, @max(0.0, v));
                if (sum <= 1e-6) return 0.0;
                var h: f64 = 0.0;
                for (self.ewma_fast) |v| {
                    if (v <= 1e-6) continue;
                    const p = @as(f64, v) / sum;
                    h -= p * @log(p);
                }
                const max_h = @log(@as(f64, @floatFromInt(self.n_layers * self.n_experts)));
                if (max_h <= 0.0) return 0.0;
                return @floatCast(std.math.clamp(h / max_h, 0.0, 1.0));
            }

            /// Targeted asynchronous DMA wave for `SIQPROF2` Pre-L0 bursts, Path 1 prefix pre-loads, and Path 2 KV rescues.
            /// Prioritizes `.free` budget slots and unleased Soft-LRU victims (never steals actively leased slots at `c >= 2`).
            fn launchTargetedWave(self: *DynaMoe, targets: []const usize, active_lanes: usize, require_all: bool) !usize {
                if (targets.len == 0 or self.pending_copy or self.staging_global == 0 or self.dma_thread == null) return 0;
                if (self.dma_busy.load(.acquire)) return 0;

                self.reclaimRetiredSlots();
                self.pending_swaps.clearRetainingCapacity();

                var free_gslots: [256]usize = undefined;
                var n_free: usize = 0;
                for (0..self.total_phys) |g| {
                    if (self.slot_state[g] == .free) {
                        if (n_free < free_gslots.len) {
                            free_gslots[n_free] = g;
                            n_free += 1;
                        }
                    }
                }
                if (n_free == 0) {
                    self.rcu_retire_waits += 1;
                    return 0;
                }
                if (require_all and n_free < targets.len) return 0;

                const wave_cap = @min(n_free, targets.len);
                const now_ns = proto.monotonicNs();
                const protect_leases = self.lane_lease_enabled and (active_lanes >= 2 or require_all);

                var claimed_cand = try self.gpa.alloc(bool, self.n_layers * self.n_experts);
                defer self.gpa.free(claimed_cand);
                @memset(claimed_cand, false);

                var claimed_victim = try self.gpa.alloc(bool, self.total_phys);
                defer self.gpa.free(claimed_victim);
                @memset(claimed_victim, false);

                var sim_k = try self.gpa.alloc(usize, self.n_layers);
                defer self.gpa.free(sim_k);
                @memcpy(sim_k, self.layer_active_cnt);

                var claimed_loc = try self.gpa.alloc(bool, self.n_layers * self.max_layer_slots);
                defer self.gpa.free(claimed_loc);
                const sentinel: i32 = @intCast(self.total_phys);
                for (0..self.n_layers * self.max_layer_slots) |i| {
                    claimed_loc[i] = (self.h_local_to_gslot[i] != sentinel);
                }

                var total_active: usize = 0;
                for (sim_k) |k| total_active += k;

                var free_used: usize = 0;
                for (targets) |idx| {
                    if (free_used >= wave_cap) break;
                    if (idx >= self.h_slot_map.len or self.h_slot_map[idx] >= 0 or claimed_cand[idx]) continue;
                    const dl = idx / self.n_experts;
                    const ne = idx % self.n_experts;

                    // 1) Fill empty active budget without eviction if room exists
                    if (total_active < self.active_budget and sim_k[dl] < self.max_layer_slots) {
                        var free_loc: ?usize = null;
                        for (0..self.max_layer_slots) |loc| {
                            if (!claimed_loc[dl * self.max_layer_slots + loc]) {
                                free_loc = loc;
                                break;
                            }
                        }
                        if (free_loc) |dloc| {
                            const ng = free_gslots[free_used];
                            free_used += 1;
                            self.slot_state[ng] = .staging;
                            claimed_cand[idx] = true;
                            claimed_loc[dl * self.max_layer_slots + dloc] = true;
                            sim_k[dl] += 1;
                            total_active += 1;
                            try self.pending_swaps.append(self.gpa, .{
                                .dst_layer = @intCast(dl),
                                .new_expert = @intCast(ne),
                                .new_gslot = @intCast(ng),
                                .dst_loc = @intCast(dloc),
                                .src_layer = -1,
                                .old_gslot = -1,
                                .old_expert = -1,
                                .old_loc = -1,
                            });
                            continue;
                        }
                    }

                    // 2) Pick coldest unleased soft-LRU victim (intra-layer first, else cross-layer donor)
                    var best_vg: ?usize = null;
                    var best_sc: f32 = std.math.inf(f32);
                    var best_is_cross = false;
                    var best_stale = false;
                    var dl_free_loc: ?usize = null;
                    if (sim_k[dl] < self.max_layer_slots) {
                        for (0..self.max_layer_slots) |loc| {
                            if (!claimed_loc[dl * self.max_layer_slots + loc]) {
                                dl_free_loc = loc;
                                break;
                            }
                        }
                    }

                    for (0..self.total_phys) |g| {
                        if (self.slot_state[g] != .active or claimed_victim[g]) continue;
                        const sl: usize = @intCast(self.slot_layer[g]);
                        const oe: usize = @intCast(self.slot_owner[g]);
                        const v_idx = sl * self.n_experts + oe;
                        const is_leased = self.lane_lease_enabled and self.updates < self.lease_until[v_idx];
                        if (protect_leases and is_leased) continue;
                        if (sl != dl and (dl_free_loc == null or sim_k[sl] <= self.k_min)) continue;

                        const idle_steps = self.updates -| self.last_touch_step[v_idx];
                        const idle_ns = now_ns -| self.last_touch_ns[v_idx];
                        const stale = !is_leased and proto.isStale(idle_steps, idle_ns, self.lru_cfg);
                        var sc = self.expertScore(v_idx) * proto.staleMult(idle_steps, idle_ns, self.lru_cfg);
                        if (is_leased) sc *= 2.5;
                        if (stale) sc *= 0.25; // strongly prefer soft-LRU stale victims
                        if (sl != dl) sc *= 1.15;
                        if (sc < best_sc) {
                            best_sc = sc;
                            best_vg = g;
                            best_is_cross = (sl != dl);
                            best_stale = stale;
                        }
                    }

                    const vg = best_vg orelse {
                        if (require_all) {
                            for (self.pending_swaps.items) |ps| self.slot_state[ps.new_gslot] = .free;
                            self.pending_swaps.clearRetainingCapacity();
                            return 0;
                        }
                        continue;
                    };
                    const sl: usize = @intCast(self.slot_layer[vg]);
                    const oe: usize = @intCast(self.slot_owner[vg]);
                    const oloc: usize = @intCast(self.slot_loc[vg]);
                    const dloc: usize = if (best_is_cross) dl_free_loc.? else oloc;
                    const ng = free_gslots[free_used];
                    free_used += 1;
                    self.slot_state[ng] = .staging;
                    claimed_cand[idx] = true;
                    claimed_victim[vg] = true;
                    if (best_stale) self.soft_lru_evictions += 1;
                    if (best_is_cross) {
                        claimed_loc[dl * self.max_layer_slots + dloc] = true;
                        sim_k[dl] += 1;
                        sim_k[sl] -= 1;
                    }
                    try self.pending_swaps.append(self.gpa, .{
                        .dst_layer = @intCast(dl),
                        .new_expert = @intCast(ne),
                        .new_gslot = @intCast(ng),
                        .dst_loc = @intCast(dloc),
                        .src_layer = @intCast(sl),
                        .old_gslot = @intCast(vg),
                        .old_expert = @intCast(oe),
                        .old_loc = @intCast(oloc),
                    });
                }

                if (require_all and self.pending_swaps.items.len < targets.len) {
                    for (self.pending_swaps.items) |ps| self.slot_state[ps.new_gslot] = .free;
                    self.pending_swaps.clearRetainingCapacity();
                    return 0;
                }

                const launched = self.pending_swaps.items.len;
                if (launched > 0) {
                    self.dma_err.store(0, .release);
                    self.dma_done.store(false, .release);
                    self.dma_busy.store(true, .release);
                    self.pending_copy = true;
                    self.dma_mu.lockUncancelable(self.io);
                    self.dma_has_work = true;
                    self.dma_mu.unlock(self.io);
                    self.dma_cv.signal(self.io);
                    self.async_waves_launched += 1;
                }
                return launched;
            }

            /// Launches an asynchronous background DMA wave using Controller v2 Global Cross-Layer Knapsack
            /// + Soft-LRU Dual-Clock Staleness & Shift-Boost relaxation!
            fn launchAsyncWave(self: *DynaMoe) !void {
                if (self.pending_copy or self.staging_global == 0 or self.dma_thread == null) return;
                if (self.dma_busy.load(.acquire)) return;

                self.reclaimRetiredSlots();
                self.pending_swaps.clearRetainingCapacity();

                // Gather FREE global staging slots
                var free_gslots: [256]usize = undefined;
                var n_free: usize = 0;
                for (0..self.total_phys) |g| {
                    if (self.slot_state[g] == .free) {
                        if (n_free < free_gslots.len) {
                            free_gslots[n_free] = g;
                            n_free += 1;
                        }
                    }
                }
                if (n_free == 0) {
                    self.rcu_retire_waits += 1;
                    return;
                }

                const shift_active = self.shift_boost_waves > 0;
                const effective_max_swaps = if (shift_active) @max(self.max_wave_swaps, 96) else self.max_wave_swaps;
                const wave_cap = @min(n_free, effective_max_swaps);
                const now_u: u32 = @truncate(self.updates);
                const now_ns = proto.monotonicNs();
                const h_norm = self.computeNormalizedEntropy();
                const ent_mult: f32 = if (shift_active) 1.0 else if (h_norm > 0.85) 1.39 else 1.0;
                const hyst_intra: f32 = if (shift_active) 1.05 else self.hysteresis_intra * ent_mult;
                const hyst_cross: f32 = if (shift_active) 1.12 else self.hysteresis_cross * ent_mult;
                if (shift_active) self.shift_boost_waves -= 1;

                // Track per-wave mutations cleanly without touching live tables until commit
                var claimed_cand = try self.gpa.alloc(bool, self.n_layers * self.n_experts);
                defer self.gpa.free(claimed_cand);
                @memset(claimed_cand, false);

                var claimed_victim = try self.gpa.alloc(bool, self.total_phys);
                defer self.gpa.free(claimed_victim);
                @memset(claimed_victim, false);

                var sim_k = try self.gpa.alloc(usize, self.n_layers);
                defer self.gpa.free(sim_k);
                @memcpy(sim_k, self.layer_active_cnt);

                var dk_pos = try self.gpa.alloc(usize, self.n_layers);
                defer self.gpa.free(dk_pos);
                @memset(dk_pos, 0);

                var dk_neg = try self.gpa.alloc(usize, self.n_layers);
                defer self.gpa.free(dk_neg);
                @memset(dk_neg, 0);

                // Track free local ordinals per layer so we never double-assign a local ordinal in cross-layer adds
                var claimed_loc = try self.gpa.alloc(bool, self.n_layers * self.max_layer_slots);
                defer self.gpa.free(claimed_loc);
                const sentinel: i32 = @intCast(self.total_phys);
                for (0..self.n_layers * self.max_layer_slots) |i| {
                    claimed_loc[i] = (self.h_local_to_gslot[i] != sentinel);
                }

                // Compute total active count across all layers
                var total_active: usize = 0;
                for (sim_k) |k| total_active += k;

                // Precompute per-layer slow-EWMA threshold for the 25% pinned shared backbone
                var pin_thresh = try self.gpa.alloc(f32, self.n_layers);
                defer self.gpa.free(pin_thresh);
                @memset(pin_thresh, std.math.inf(f32));
                const pin_k: usize = @intFromFloat(@as(f32, @floatFromInt(self.slots_per_layer)) * self.pinned_frac);
                if (pin_k > 0) {
                    var top_buf: [64]f32 = undefined;
                    const pk = @min(pin_k, top_buf.len);
                    for (0..self.n_layers) |l| {
                        @memset(top_buf[0..pk], -1.0);
                        const base_e = l * self.n_experts;
                        for (0..self.n_experts) |e| {
                            const sv = self.ewma_slow[base_e + e];
                            if (sv <= top_buf[pk - 1]) continue;
                            var pos = pk - 1;
                            while (pos > 0 and sv > top_buf[pos - 1]) : (pos -= 1) {
                                top_buf[pos] = top_buf[pos - 1];
                            }
                            top_buf[pos] = sv;
                        }
                        if (top_buf[pk - 1] > 0.0) pin_thresh[l] = top_buf[pk - 1];
                    }
                }

                var free_used: usize = 0;
                var misses: usize = 0;
                while (free_used < wave_cap and misses < 16) {
                    // 1) Find best unclaimed cold candidate across ALL layers
                    var best_dl: ?usize = null;
                    var best_cand: usize = 0;
                    var best_c_score: f32 = 0.0;
                    for (0..self.n_layers) |l| {
                        const base_e = l * self.n_experts;
                        for (0..self.n_experts) |e| {
                            const idx = base_e + e;
                            if (self.h_slot_map[idx] >= 0 or claimed_cand[idx]) continue;
                            const sc = self.expertScore(idx);
                            if (sc > best_c_score) {
                                best_c_score = sc;
                                best_dl = l;
                                best_cand = e;
                            }
                        }
                    }
                    const dl = best_dl orelse break;
                    if (best_c_score <= 1e-7) break;

                    // 2) If total_active < active_budget AND layer dl has room, fill without eviction!
                    if (total_active < self.active_budget and sim_k[dl] < self.max_layer_slots and dk_pos[dl] < self.max_dk_per_wave) {
                        var free_loc: ?usize = null;
                        for (0..self.max_layer_slots) |loc| {
                            if (!claimed_loc[dl * self.max_layer_slots + loc]) {
                                free_loc = loc;
                                break;
                            }
                        }
                        if (free_loc) |dloc| {
                            const ng = free_gslots[free_used];
                            free_used += 1;
                            self.slot_state[ng] = .staging;
                            claimed_cand[dl * self.n_experts + best_cand] = true;
                            claimed_loc[dl * self.max_layer_slots + dloc] = true;
                            sim_k[dl] += 1;
                            dk_pos[dl] += 1;
                            total_active += 1;
                            try self.pending_swaps.append(self.gpa, .{
                                .dst_layer = @intCast(dl),
                                .new_expert = @intCast(best_cand),
                                .new_gslot = @intCast(ng),
                                .dst_loc = @intCast(dloc),
                                .src_layer = -1,
                                .old_gslot = -1,
                                .old_expert = -1,
                                .old_loc = -1,
                            });
                            continue;
                        }
                    }

                    // 3) Compare best intra-layer victim vs best cross-layer donor victim (with Soft-LRU staleness + zero-hysteresis stale tier)!
                    var best_intra_g: ?usize = null;
                    var best_intra_sc: f32 = std.math.inf(f32);
                    var best_intra_stale = false;
                    var best_cross_g: ?usize = null;
                    var best_cross_sc: f32 = std.math.inf(f32);
                    var best_cross_stale = false;

                    const can_grow_dl = (sim_k[dl] < self.max_layer_slots and dk_pos[dl] < self.max_dk_per_wave);
                    var dl_free_loc: ?usize = null;
                    if (can_grow_dl) {
                        for (0..self.max_layer_slots) |loc| {
                            if (!claimed_loc[dl * self.max_layer_slots + loc]) {
                                dl_free_loc = loc;
                                break;
                            }
                        }
                    }

                    for (0..self.total_phys) |g| {
                        if (self.slot_state[g] != .active or claimed_victim[g]) continue;
                        if (now_u -| self.slot_born[g] < self.cooldown_updates) continue;
                        const sl: usize = @intCast(self.slot_layer[g]);
                        const oe: usize = @intCast(self.slot_owner[g]);
                        const v_idx = sl * self.n_experts + oe;
                        const is_leased = self.lane_lease_enabled and self.updates < self.lease_until[v_idx];
                        const is_pinned = self.ewma_slow[v_idx] >= pin_thresh[sl];
                        const idle_steps = self.updates -| self.last_touch_step[v_idx];
                        const idle_ns = now_ns -| self.last_touch_ns[v_idx];
                        const stale = !is_leased and !is_pinned and proto.isStale(idle_steps, idle_ns, self.lru_cfg);
                        var sc = self.expertScore(v_idx) * proto.staleMult(idle_steps, idle_ns, self.lru_cfg);
                        if (is_leased) {
                            sc *= 2.5;
                        }
                        if (sl == dl) {
                            if (sc < best_intra_sc) {
                                best_intra_sc = sc;
                                best_intra_g = g;
                                best_intra_stale = stale;
                            }
                        } else if (dl_free_loc != null and sim_k[sl] > self.k_min and dk_neg[sl] < self.max_dk_per_wave) {
                            // Protect 25% slow-EWMA shared backbone from cross-layer theft!
                            if (is_pinned) continue;
                            if (sc < best_cross_sc) {
                                best_cross_sc = sc;
                                best_cross_g = g;
                                best_cross_stale = stale;
                            }
                        }
                    }

                    // Zero-hysteresis stale tier (1.0x) vs normal hysteresis (1.15x intra / 1.25x cross)
                    const eff_hyst_intra: f32 = if (best_intra_stale) 1.0 else hyst_intra;
                    const eff_hyst_cross: f32 = if (best_cross_stale) 1.0 else hyst_cross;
                    const intra_ok = best_intra_g != null and best_c_score > best_intra_sc * eff_hyst_intra;
                    const cross_ok = best_cross_g != null and best_c_score > best_cross_sc * eff_hyst_cross;

                    var chosen_vg: ?usize = null;
                    var is_cross = false;
                    var chosen_stale = false;
                    if (intra_ok and cross_ok) {
                        if (best_cross_sc * (eff_hyst_cross / eff_hyst_intra) < best_intra_sc) {
                            chosen_vg = best_cross_g;
                            is_cross = true;
                            chosen_stale = best_cross_stale;
                        } else {
                            chosen_vg = best_intra_g;
                            chosen_stale = best_intra_stale;
                        }
                    } else if (intra_ok) {
                        chosen_vg = best_intra_g;
                        chosen_stale = best_intra_stale;
                    } else if (cross_ok) {
                        chosen_vg = best_cross_g;
                        is_cross = true;
                        chosen_stale = best_cross_stale;
                    }

                    const vg = chosen_vg orelse {
                        // If even the global-best cold candidate cannot beat ANY victim, bail out fast (<0.2 ms!)
                        claimed_cand[dl * self.n_experts + best_cand] = true;
                        misses += 1;
                        continue;
                    };
                    if (chosen_stale) self.soft_lru_evictions += 1;

                    const sl: usize = @intCast(self.slot_layer[vg]);
                    const oe: usize = @intCast(self.slot_owner[vg]);
                    const oloc: usize = @intCast(self.slot_loc[vg]);
                    const dloc: usize = if (is_cross) dl_free_loc.? else oloc;

                    const ng = free_gslots[free_used];
                    free_used += 1;
                    self.slot_state[ng] = .staging;
                    claimed_cand[dl * self.n_experts + best_cand] = true;
                    claimed_victim[vg] = true;
                    if (is_cross) {
                        claimed_loc[dl * self.max_layer_slots + dloc] = true;
                        sim_k[dl] += 1;
                        sim_k[sl] -= 1;
                        dk_pos[dl] += 1;
                        dk_neg[sl] += 1;
                    }

                    try self.pending_swaps.append(self.gpa, .{
                        .dst_layer = @intCast(dl),
                        .new_expert = @intCast(best_cand),
                        .new_gslot = @intCast(ng),
                        .dst_loc = @intCast(dloc),
                        .src_layer = @intCast(sl),
                        .old_gslot = @intCast(vg),
                        .old_expert = @intCast(oe),
                        .old_loc = @intCast(oloc),
                    });
                }

                if (self.pending_swaps.items.len > 0) {
                    self.dma_err.store(0, .release);
                    self.dma_done.store(false, .release);
                    self.dma_busy.store(true, .release);
                    self.pending_copy = true;
                    self.dma_mu.lockUncancelable(self.io);
                    self.dma_has_work = true;
                    self.dma_mu.unlock(self.io);
                    self.dma_cv.signal(self.io);
                    self.async_waves_launched += 1;
                }
            }

            /// Queues a zero-stall async telemetry D2H readback into pinned host buffers.
            fn enqueueTelemetryReadback(self: *DynaMoe, stream: cuda.Stream) !void {
                if (self.hist_inflight) return;
                const total_e = self.n_layers * self.n_experts;
                try self.d.check(self.d.api.cuMemcpyDtoHAsync_v2(self.h_hit_raw.?, self.d_hit_tot.ptr, 8, stream.handle), "dynamoe async hit d2h");
                try self.d.check(self.d.api.cuMemcpyDtoHAsync_v2(self.h_hist_raw.?, self.d_hist.ptr, total_e * 4, stream.handle), "dynamoe async hist d2h");
                try self.d.check(self.d.api.cuMemsetD8Async(self.d_hist.ptr, 0, total_e * 4, stream.handle), "dynamoe async zero hist");
                try self.d.check(self.d.api.cuMemsetD8Async(self.d_hit_tot.ptr, 0, 8, stream.handle), "dynamoe async zero hit");
                if (self.hist_ready_ev) |ev| {
                    try ev.record(stream);
                }
                self.hist_inflight = true;
            }

            /// Ingests completed telemetry into two-timescale EWMA & touched-expert bitset `T_P`. Returns true if ingested.
            fn ingestTelemetryIfReady(self: *DynaMoe, force_sync: bool) !bool {
                if (!self.hist_inflight) return false;
                if (self.hist_ready_ev) |ev| {
                    if (force_sync) {
                        try ev.synchronize();
                    } else if (!(try ev.done())) {
                        return false;
                    }
                }
                self.hist_inflight = false;

                const hot_hits = self.h_hit_pin[0];
                const routed = self.h_hit_pin[1];
                if (routed == 0) return false;

                // Skip startup dummy warmup pass (>500K routed pairs before first real HTTP request)
                if (self.skip_warmup and !self.warmup_skipped and self.updates == 0 and routed > 500_000) {
                    self.warmup_skipped = true;
                    return false;
                }

                self.updates += 1;
                self.total_hot_hits += hot_hits;
                self.total_routed += routed;

                // Token-clocked two-timescale EWMA (dt in tokens = routed / (n_layers * 8))
                const denom_tok = @max(1.0, @as(f32, @floatFromInt(self.n_layers * 8)));
                const dt_tokens = @max(1.0, @as(f32, @floatFromInt(routed)) / denom_tok);
                const alpha_fast = 1.0 - @exp(-dt_tokens / @max(1.0, self.tau_fast));
                const alpha_slow = 1.0 - @exp(-dt_tokens / @max(1.0, self.tau_slow));
                const inv_dt = 1.0 / (dt_tokens * 4096.0);

                const now_ns = proto.monotonicNs();
                @memset(self.last_window_touched, 0);
                const total_e = self.n_layers * self.n_experts;
                for (0..total_e) |idx| {
                    const qmass = self.h_hist_pin[idx];
                    self.cum_hist[idx] += qmass;
                    const rate = @as(f32, @floatFromInt(qmass)) * inv_dt;
                    self.ewma_fast[idx] = (1.0 - alpha_fast) * self.ewma_fast[idx] + alpha_fast * rate;
                    self.ewma_slow[idx] = (1.0 - alpha_slow) * self.ewma_slow[idx] + alpha_slow * rate;
                    if (qmass > 0) {
                        self.last_window_touched[idx >> 3] |= @as(u8, 1) << @intCast(idx & 7);
                        self.last_touch_step[idx] = self.updates;
                        self.last_touch_ns[idx] = now_ns;
                    }
                }

                // Unseen-category Shift Detector: if window hit rate drops < 0.50x rolling 8-window mean, trigger Shift-Boost!
                const cur_hr: f32 = @as(f32, @floatFromInt(hot_hits)) / @as(f32, @floatFromInt(routed));
                if (self.recent_hit_count >= 3) {
                    var sum_hr: f32 = 0.0;
                    for (0..self.recent_hit_count) |i| sum_hr += self.recent_hit_rates[i];
                    const mean_hr = sum_hr / @as(f32, @floatFromInt(self.recent_hit_count));
                    if (mean_hr > 0.20 and cur_hr < 0.50 * mean_hr) {
                        self.shift_boost_waves = 2;
                        self.shift_boosts += 1;
                    }
                }
                self.recent_hit_rates[self.recent_hit_pos] = cur_hr;
                self.recent_hit_pos = (self.recent_hit_pos + 1) % self.recent_hit_rates.len;
                if (self.recent_hit_count < self.recent_hit_rates.len) self.recent_hit_count += 1;
                return true;
            }

            /// Pre-L0 Token-ID CountSketch warm-start: hashes prompt token bigrams to blend known domain experts into `ewma_fast`.
            fn applyTokenSketchHint(self: *DynaMoe, prompt_tokens: []const u32) void {
                if (prompt_tokens.len < 4) return;
                // Sample up to 64 evenly-spaced bigrams from the prompt (<10 us on CPU!)
                const step = @max(1, prompt_tokens.len / 64);
                var i: usize = 0;
                while (i + 1 < prompt_tokens.len) : (i += step) {
                    const h = (@as(u64, prompt_tokens[i]) *% 0x9E3779B97F4A7C15) ^ (@as(u64, prompt_tokens[i + 1]) *% 0xBF58476D1CE4E5B9);
                    const b = @as(usize, @intCast(h % SKETCH_BUCKETS));
                    const row = self.sketch_counts[b * 8 ..][0..8];
                    for (row) |encoded| {
                        if (encoded == 0) continue;
                        const idx: usize = encoded - 1;
                        if (idx < self.ewma_fast.len) {
                            self.ewma_fast[idx] += 0.001;
                        }
                    }
                }
            }

            fn updateTokenSketch(self: *DynaMoe, prompt_tokens: []const u32) void {
                if (prompt_tokens.len < 4) return;
                // Record top-8 highest-mass experts from this prefill into the prompt's bigram buckets
                var top_idx: [8]u16 = @splat(0);
                var top_val: [8]u32 = @splat(0);
                for (self.h_hist_pin, 0..) |v, idx| {
                    if (v <= top_val[7] or idx >= 65535) continue;
                    var pos: usize = 7;
                    while (pos > 0 and v > top_val[pos - 1]) : (pos -= 1) {
                        top_val[pos] = top_val[pos - 1];
                        top_idx[pos] = top_idx[pos - 1];
                    }
                    top_val[pos] = v;
                    top_idx[pos] = @intCast(idx + 1);
                }
                const step = @max(1, prompt_tokens.len / 32);
                var i: usize = 0;
                while (i + 1 < prompt_tokens.len) : (i += step) {
                    const h = (@as(u64, prompt_tokens[i]) *% 0x9E3779B97F4A7C15) ^ (@as(u64, prompt_tokens[i + 1]) *% 0xBF58476D1CE4E5B9);
                    const b = @as(usize, @intCast(h % SKETCH_BUCKETS));
                    @memcpy(self.sketch_counts[b * 8 ..][0..8], &top_idx);
                }
            }

            /// Core non-blocking update tick. `allow_commit` enforces the configured `CommitPolicy` (0-B draft==plain parity!).
            fn stepTick(self: *DynaMoe, stream: cuda.Stream, allow_commit: bool, prompt_tokens: ?[]const u32) !void {
                var t0: std.c.timespec = undefined;
                _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t0);

                // In sync_mode (only for deterministic sync ablations), enqueue+wait immediately
                if (self.sync_mode) {
                    try self.enqueueTelemetryReadback(stream);
                }

                const ingested = try self.ingestTelemetryIfReady(self.sync_mode);
                if (!self.sync_mode) {
                    try self.enqueueTelemetryReadback(stream);
                }

                if (prompt_tokens) |pt| {
                    if (ingested) {
                        self.updateTokenSketch(pt);
                        const sk = if (self.has_last_prompt_sketch) self.last_prompt_sketch else proto.computeTokenSketch(pt);
                        _ = self.proto_bank.updateFromScores(&sk, self.ewma_fast, self.ewma_slow, self.sens, proto.monotonicNs());
                    }
                    self.applyTokenSketchHint(pt);
                }

                const prev_prom = self.promotions;
                const prev_dem = self.demotions;
                const frozen = self.commit_policy == .frozen_static or (self.freeze_at > 0 and self.updates >= self.freeze_at);

                if (self.mode == .adaptive and self.active_budget > 0 and !frozen) {
                    if (self.staging_global > 0 and !self.sync_mode) {
                        if (allow_commit) {
                            _ = try self.commitPendingAsync(stream);
                        }
                        if (!self.pending_copy and (ingested or prompt_tokens != null)) {
                            try self.launchAsyncWave();
                            if (allow_commit) {
                                _ = try self.commitPendingAsync(stream);
                            }
                        }
                    } else if (self.sync_mode and ingested and allow_commit) {
                        try self.runSyncSwaps();
                    }
                }

                var t1: std.c.timespec = undefined;
                _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t1);
                const dt_ns: i64 = (@as(i64, @intCast(t1.sec)) - @as(i64, @intCast(t0.sec))) * 1_000_000_000 + (@as(i64, @intCast(t1.nsec)) - @as(i64, @intCast(t0.nsec)));
                if (dt_ns > 0) self.boundary_stall_ns += @intCast(dt_ns);

                if (ingested) {
                    try self.history.append(self.gpa, .{
                        .boundary = self.updates,
                        .routed = self.h_hit_pin[1],
                        .hot_hits = self.h_hit_pin[0],
                        .promotions = self.promotions - prev_prom,
                        .demotions = self.demotions - prev_dem,
                    });
                    if (allow_commit) self.flushFiles();
                }
            }

            fn runSyncSwaps(self: *DynaMoe) !void {
                var changed = false;
                const now_u: u32 = @truncate(self.updates);
                for (0..self.n_layers) |l| {
                    const base_e = l * self.n_experts;
                    var swaps_done: usize = 0;
                    const cap = @max(1, self.max_wave_swaps / @max(1, self.n_layers));
                    while (swaps_done < cap) : (swaps_done += 1) {
                        var best_c: ?usize = null;
                        var best_c_score: f32 = 0.0;
                        for (0..self.n_experts) |e| {
                            if (self.h_slot_map[base_e + e] >= 0) continue;
                            const sc = self.expertScore(base_e + e);
                            if (sc > best_c_score) {
                                best_c_score = sc;
                                best_c = e;
                            }
                        }
                        const cand = best_c orelse break;

                        var victim_g: ?usize = null;
                        var victim_loc: usize = 0;
                        var victim_sc: f32 = std.math.inf(f32);
                        if (self.layer_active_cnt[l] < self.slots_per_layer) {
                            // Find a free global slot
                            for (0..self.total_phys) |g| {
                                if (self.slot_state[g] == .free) {
                                    victim_g = g;
                                    victim_loc = self.findFreeLocalOrd(l) orelse break;
                                    victim_sc = -1.0;
                                    break;
                                }
                            }
                        } else {
                            for (0..self.total_phys) |g| {
                                if (self.slot_state[g] != .active or self.slot_layer[g] != @as(i16, @intCast(l))) continue;
                                if (now_u -| self.slot_born[g] < self.cooldown_updates) continue;
                                const oe: usize = @intCast(self.slot_owner[g]);
                                const sc = self.expertScore(base_e + oe);
                                if (sc < victim_sc) {
                                    victim_sc = sc;
                                    victim_g = g;
                                    victim_loc = @intCast(self.slot_loc[g]);
                                }
                            }
                        }
                        const tg = victim_g orelse break;
                        if (victim_sc >= 0.0 and best_c_score <= victim_sc * self.hysteresis_intra) break;
                        try self.loadIntoGlobalSlotSync(l, cand, tg, victim_loc);
                        changed = true;
                    }
                }
                if (changed) {
                    try self.d_slot_map.upload(0, std.mem.sliceAsBytes(self.h_slot_map));
                    try self.d_local_to_gslot.upload(0, std.mem.sliceAsBytes(self.h_local_to_gslot));
                    self.epoch += 1;
                }
            }

            /// Seam 0 (Pre-L0): `<10 us` 64-dim `SIQPROF2` domain prototype matching + bounded Pre-L0 burst commit (`c == 1`)!
            /// When `has_prefix_hit` is true, prefers the exact prefix manifest (Pillar 3) over heuristic sketching.
            pub fn onPrePrefill(self: *DynaMoe, stream: cuda.Stream, prompt_tokens: []const u32, active_lanes: usize, has_prefix_hit: bool) void {
                if (prompt_tokens.len < 4) return;
                self.last_prompt_sketch = proto.computeTokenSketch(prompt_tokens);
                self.has_last_prompt_sketch = true;
                if (has_prefix_hit) return;
                if (self.mode != .adaptive or self.active_budget == 0 or self.commit_policy == .frozen_static or (self.freeze_at > 0 and self.updates >= self.freeze_at)) return;

                // Drain any completed prior boundary wave (or wait briefly within budget) so Pre-L0 burst can fire!
                if (self.pending_copy) {
                    if (self.dma_done.load(.acquire) or (self.prefill_budget_ms > 0 and active_lanes <= 1 and self.waitPendingDmaMs(@min(self.prefill_budget_ms, 4)))) {
                        _ = self.commitPendingAsync(stream) catch false;
                    }
                }
                const before_waves = self.async_waves_launched;
                if (self.proto_bank.match(&self.last_prompt_sketch)) |m| {
                    if (m.switched) {
                        self.proto_switch_hits += 1;
                        self.proto_bank.active_proto = @intCast(m.idx);
                    }
                    const slot = &self.proto_bank.slots[m.idx];
                    if (self.staging_global > 0 and !self.sync_mode and !self.pending_copy) {
                        var targets: [96]usize = undefined;
                        var nt: usize = 0;
                        const max_burst = @min(targets.len, @min(self.staging_global, 96));
                        for (slot.top_experts[0..@min(slot.top_len, proto.PROTO_TOP_M)]) |ent| {
                            if (nt >= max_burst) break;
                            const l: usize = ent.layer;
                            const e: usize = ent.expert;
                            if (l >= self.n_layers or e >= self.n_experts) continue;
                            const idx = l * self.n_experts + e;
                            if (self.h_slot_map[idx] < 0) {
                                targets[nt] = idx;
                                nt += 1;
                            }
                        }
                        if (nt > 0) {
                            const launched = self.launchTargetedWave(targets[0..nt], active_lanes, false) catch 0;
                            if (launched > 0) {
                                self.pre_prefill_waves += 1;
                                // Phase A: Bounded Pre-L0 Burst Commit at c == 1 (zero mid-prefill epoch mixing!)
                                if (self.prefill_budget_ms > 0 and active_lanes <= 1 and self.pending_copy) {
                                    if (self.waitPendingDmaMs(self.prefill_budget_ms)) {
                                        if (self.commitPendingAsync(stream) catch false) {
                                            self.pre_prefill_burst_commits += 1;
                                        }
                                    }
                                }
                                return;
                            }
                        }
                    }
                }

                // Fallback to legacy bigram sketch if no SIQPROF2 prototype matched yet
                self.applyTokenSketchHint(prompt_tokens);
                if (self.staging_global > 0 and !self.sync_mode and !self.pending_copy) {
                    self.launchAsyncWave() catch {};
                    if (self.async_waves_launched > before_waves) {
                        self.pre_prefill_waves += 1;
                    }
                }
            }

            /// Elastic CUDA VMM tail-slab shrink/grow verification at constant VA_pool (zero CUDA Graph recapture!).
            pub fn runElasticVmmSelfTest(self: *DynaMoe) void {
                if (self.vmm_up == null or self.vmm_dn == null) return;
                var vu = &self.vmm_up.?;
                var vd = &self.vmm_dn.?;
                const g = vu.granularity;
                const shrink_up = @min(self.vmm_up_mapped / 4, 64 * 1024 * 1024);
                const shrink_dn = @min(self.vmm_dn_mapped / 4, 32 * 1024 * 1024);
                const su = (shrink_up / g) * g;
                const sd = (shrink_dn / g) * g;
                if (su == 0 or sd == 0) return;

                var t0: std.c.timespec = undefined;
                var t1: std.c.timespec = undefined;
                var t2: std.c.timespec = undefined;
                _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t0);
                vu.unmapAt(self.vmm_up_mapped - su, su);
                vd.unmapAt(self.vmm_dn_mapped - sd, sd);
                _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t1);
                vu.mapAt(self.vmm_up_mapped - su, su) catch return;
                vd.mapAt(self.vmm_dn_mapped - sd, sd) catch return;
                _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t2);

                const ns_shrink = (@as(i64, @intCast(t1.sec)) - @as(i64, @intCast(t0.sec))) * 1_000_000_000 + (@as(i64, @intCast(t1.nsec)) - @as(i64, @intCast(t0.nsec)));
                const ns_grow = (@as(i64, @intCast(t2.sec)) - @as(i64, @intCast(t1.sec))) * 1_000_000_000 + (@as(i64, @intCast(t2.nsec)) - @as(i64, @intCast(t1.nsec)));
                self.vmm_shrinks += 1;
                self.vmm_grows += 1;
                self.vmm_last_shrink_us = @as(f64, @floatFromInt(@max(0, ns_shrink))) / 1e3;
                self.vmm_last_grow_us = @as(f64, @floatFromInt(@max(0, ns_grow))) / 1e3;
                std.log.info("sioq-dynamoe: Elastic VMM verified (VA constant=0x{x}, freed {d:.1} MiB in {d:.1} us, re-mapped in {d:.1} us)", .{
                    self.pool_up.ptr,
                    @as(f64, @floatFromInt(su + sd)) / (1024.0 * 1024.0),
                    self.vmm_last_shrink_us,
                    self.vmm_last_grow_us,
                });
            }

            fn loadSketchBank(self: *DynaMoe, path: []const u8) void {
                const fd = openPath(path, false) catch return;
                defer _ = std.c.close(fd);
                var hdr: [16]u8 = undefined;
                if (std.c.read(fd, &hdr, hdr.len) != hdr.len) return;
                if (std.mem.eql(u8, hdr[0..8], "SIQPROF2")) {
                    // Read entire SIQPROF2 file and CRC32C-verify via ProtoBank
                    const max_sz = @sizeOf(proto.ProtoFileHeader) + proto.MAX_PROTO_K * @sizeOf(proto.ProtoSlot);
                    var raw = self.gpa.alloc(u8, max_sz) catch return;
                    defer self.gpa.free(raw);
                    @memcpy(raw[0..16], &hdr);
                    var total: usize = 16;
                    while (total < raw.len) {
                        const n = std.c.read(fd, raw[total..].ptr, raw.len - total);
                        if (n <= 0) break;
                        total += @intCast(n);
                    }
                    if (self.proto_bank.deserialize(raw[0..total])) {
                        std.log.info("sioq-dynamoe: loaded verified SIQPROF2 domain bank {s} (protos={d}/{d})", .{ path, self.proto_bank.used_k, self.proto_bank.max_k });
                    } else {
                        std.log.warn("sioq-dynamoe: SIQPROF2 CRC/dim mismatch in {s}", .{path});
                    }
                    return;
                }
                if (!std.mem.eql(u8, hdr[0..8], "SIQPROF1")) return;
                const sk_bytes = std.mem.sliceAsBytes(self.sketch_counts);
                const ew_bytes = std.mem.sliceAsBytes(self.ewma_slow);
                var got: usize = 0;
                while (got < sk_bytes.len) {
                    const n = std.c.read(fd, sk_bytes[got..].ptr, sk_bytes.len - got);
                    if (n <= 0) return;
                    got += @intCast(n);
                }
                got = 0;
                while (got < ew_bytes.len) {
                    const n = std.c.read(fd, ew_bytes[got..].ptr, ew_bytes.len - got);
                    if (n <= 0) return;
                    got += @intCast(n);
                }
                const stored_crc = std.mem.readInt(u32, hdr[8..12], .little);
                var crc = sioq.crc32c(sk_bytes, 0);
                crc = sioq.crc32c(ew_bytes, crc);
                if (crc != stored_crc) {
                    @memset(self.sketch_counts, 0);
                    @memset(self.ewma_slow, 0.0);
                    std.log.warn("sioq-dynamoe: sketch bank CRC mismatch in {s}", .{path});
                    return;
                }
                std.log.info("sioq-dynamoe: loaded verified SIQPROF1 persistent sketch bank {s}", .{path});
            }

            fn writeSketchBank(self: *const DynaMoe, path: []const u8) !void {
                if (self.proto_bank.used_k > 0) {
                    const blob = try self.proto_bank.serialize(self.gpa);
                    defer self.gpa.free(blob);
                    try writeAllFile(path, blob);
                    return;
                }
                const sk_bytes = std.mem.sliceAsBytes(self.sketch_counts);
                const ew_bytes = std.mem.sliceAsBytes(self.ewma_slow);
                var crc = sioq.crc32c(sk_bytes, 0);
                crc = sioq.crc32c(ew_bytes, crc);
                var buf = try self.gpa.alloc(u8, 16 + sk_bytes.len + ew_bytes.len);
                defer self.gpa.free(buf);
                @memcpy(buf[0..8], "SIQPROF1");
                std.mem.writeInt(u32, buf[8..12], crc, .little);
                std.mem.writeInt(u32, buf[12..16], @intCast(self.n_layers * self.n_experts), .little);
                @memcpy(buf[16 .. 16 + sk_bytes.len], sk_bytes);
                @memcpy(buf[16 + sk_bytes.len ..], ew_bytes);
                try writeAllFile(path, buf);
            }

            /// Seam 1: Post-prefill / pre-decode-step-1 (identical token index for draft=true & draft=false!).
            pub fn onPrefillDone(self: *DynaMoe, stream: cuda.Stream, prompt_tokens: []const u32) void {
                const allow_commit = self.commit_policy != .frozen_static;
                self.stepTick(stream, allow_commit, prompt_tokens) catch |err| {
                    std.log.warn("sioq-dynamoe: onPrefillDone failed: {}", .{err});
                };
            }

            /// Seam 2: Post-verify decode step — drives continuous adaptation under c >= 2 load!
            /// Under `request_and_post_prefill` (default), drains telemetry & prefetches background DMA without mid-decode commit;
            /// under `streaming_step`, also commits waves every `verify_token_stride` tokens.
            pub fn onVerifyStep(self: *DynaMoe, stream: cuda.Stream, n_windows: usize) void {
                // Under `request_and_post_prefill` (default), only tick mid-decode at concurrency c >= 2
                // so single-request draft=true vs draft=false maintain exact post-prefill parity!
                if (self.commit_policy != .streaming_step and n_windows < 2) return;
                self.verify_steps_accum += @max(1, n_windows);
                if (self.verify_steps_accum < self.verify_token_stride) return;
                self.verify_steps_accum = 0;
                const allow_commit = (self.commit_policy == .streaming_step);
                self.stepTick(stream, allow_commit, null) catch |err| {
                    std.log.warn("sioq-dynamoe: onVerifyStep failed: {}", .{err});
                };
            }

            /// Seam 3: Request completion boundary (fires unconditionally at all concurrency c >= 1, zero stream.synchronize!).
            pub fn onBoundary(self: *DynaMoe, stream: cuda.Stream) void {
                const allow_commit = self.commit_policy != .frozen_static;
                self.stepTick(stream, allow_commit, null) catch |err| {
                    std.log.warn("sioq-dynamoe: onBoundary failed: {}", .{err});
                };
            }

            fn loadSensFile(self: *DynaMoe, path: []const u8) void {
                const fd = openPath(path, false) catch return;
                defer _ = std.c.close(fd);
                var hdr_buf: [64]u8 = undefined;
                const n0 = std.c.read(fd, &hdr_buf, hdr_buf.len);
                if (n0 == 64 and std.mem.eql(u8, hdr_buf[0..8], "SIQSENS1")) {
                    var hdr = std.mem.bytesAsValue(sioq.ExpertSensHeader, &hdr_buf).*;
                    const stored_crc = hdr.header_crc32;
                    hdr.header_crc32 = 0;
                    const crc_ok = sioq.crc32c(std.mem.asBytes(&hdr), 0) == stored_crc;
                    const expected = @as(usize, hdr.num_model_layers) * @as(usize, hdr.num_experts) * 4;
                    const bytes = std.mem.sliceAsBytes(self.sens);
                    if (crc_ok and expected == bytes.len) {
                        var got: usize = 0;
                        const off: i64 = @intCast(hdr.data_offset);
                        while (got < bytes.len) {
                            const n = pread(fd, bytes[got..].ptr, bytes.len - got, off + @as(i64, @intCast(got)));
                            if (n <= 0) break;
                            got += @intCast(n);
                        }
                        if (got == bytes.len) {
                            std.log.info("sioq-dynamoe: loaded verified SIQSENS1 sensitivity table {s} ({d} B)", .{ path, got });
                            return;
                        }
                    }
                    std.log.warn("sioq-dynamoe: SIQSENS1 header/CRC mismatch in {s}, falling back to uniform 1.0", .{path});
                    @memset(self.sens, 1.0);
                    return;
                }
                // Raw [L][E] f32 fallback
                const bytes = std.mem.sliceAsBytes(self.sens);
                var got: usize = 0;
                if (n0 > 0) {
                    const copy_n = @min(@as(usize, @intCast(n0)), bytes.len);
                    @memcpy(bytes[0..copy_n], hdr_buf[0..copy_n]);
                    got = copy_n;
                }
                while (got < bytes.len) {
                    const n = std.c.read(fd, bytes[got..].ptr, bytes.len - got);
                    if (n <= 0) break;
                    got += @intCast(n);
                }
                std.log.info("sioq-dynamoe: loaded raw sensitivity table {s} ({d} bytes)", .{ path, got });
            }

            fn loadStaticList(self: *DynaMoe, path: []const u8) !void {
                if (self.slots_per_layer == 0 or self.comp_fd < 0) return;
                const fd = try openPath(path, false);
                defer _ = std.c.close(fd);
                var buf: [256 * 1024]u8 = undefined;
                var total: usize = 0;
                while (total < buf.len) {
                    const n = std.c.read(fd, (&buf)[total..].ptr, buf.len - total);
                    if (n <= 0) break;
                    total += @intCast(n);
                }
                var lines = std.mem.splitScalar(u8, buf[0..total], '\n');
                var l: usize = 0;
                var next_g: usize = 0;
                while (lines.next()) |line| {
                    const trimmed = std.mem.trim(u8, line, " \r\t");
                    if (trimmed.len == 0 or trimmed[0] == '#') continue;
                    if (l >= self.n_layers) break;
                    var toks = std.mem.splitScalar(u8, trimmed, ',');
                    var loc: usize = 0;
                    while (toks.next()) |tok| {
                        if (loc >= self.slots_per_layer or next_g >= self.active_budget) break;
                        const ts = std.mem.trim(u8, tok, " \t");
                        if (ts.len == 0) continue;
                        const e = std.fmt.parseInt(usize, ts, 10) catch continue;
                        if (e < self.n_experts and self.h_slot_map[l * self.n_experts + e] < 0) {
                            try self.loadIntoGlobalSlotSync(l, e, next_g, loc);
                            self.ewma_fast[l * self.n_experts + e] = 0.002;
                            self.ewma_slow[l * self.n_experts + e] = 0.002;
                            loc += 1;
                            next_g += 1;
                        }
                    }
                    l += 1;
                }
            }

            fn flushFiles(self: *const DynaMoe) void {
                if (self.stats_path) |p| self.writeStatsJson(p) catch {};
                if (self.hist_path) |p| self.writeHistBin(p) catch {};
                if (self.profile_path) |p| self.writeProfile(p) catch {};
                if (self.sketch_path) |p| self.writeSketchBank(p) catch {};
            }

            fn writeStatsJson(self: *const DynaMoe, path: []const u8) !void {
                var out: std.ArrayListUnmanaged(u8) = .empty;
                defer out.deinit(self.gpa);
                const overall = if (self.total_routed > 0) @as(f64, @floatFromInt(self.total_hot_hits)) / @as(f64, @floatFromInt(self.total_routed)) else 0.0;
                const pool_mib = @as(f64, @floatFromInt(self.total_phys * (self.up_bytes + self.dn_bytes))) / (1024.0 * 1024.0);
                var k_min_obs: usize = self.n_experts;
                var k_max_obs: usize = 0;
                for (self.layer_active_cnt) |k| {
                    if (k < k_min_obs) k_min_obs = k;
                    if (k > k_max_obs) k_max_obs = k;
                }
                if (self.n_layers == 0) k_min_obs = 0;
                const avg_wave_ms = if (self.async_waves_committed > 0)
                    (@as(f64, @floatFromInt(self.wave_dma_ns_total)) / 1e6) / @as(f64, @floatFromInt(self.async_waves_committed))
                else
                    0.0;

                try out.print(
                    self.gpa,
                    "{{\"mode\":\"{s}\",\"commit_policy\":\"{s}\",\"layers\":{d},\"experts\":{d},\"slots_per_layer\":{d},\"active_budget\":{d},\"staging_global\":{d},\"total_phys\":{d},\"k_min_obs\":{d},\"k_max_obs\":{d},\"pool_mib\":{d:.2},\"epoch\":{d},\"updates\":{d},\"total_routed\":{d},\"total_hot_hits\":{d},\"overall_hit_rate\":{d:.4},\"promotions\":{d},\"demotions\":{d},\"cross_layer_transfers\":{d},\"async_waves_launched\":{d},\"async_waves_committed\":{d},",
                    .{
                        @tagName(self.mode),
                        @tagName(self.commit_policy),
                        self.n_layers,
                        self.n_experts,
                        self.slots_per_layer,
                        self.active_budget,
                        self.staging_global,
                        self.total_phys,
                        k_min_obs,
                        k_max_obs,
                        pool_mib,
                        self.epoch,
                        self.updates,
                        self.total_routed,
                        self.total_hot_hits,
                        overall,
                        self.promotions,
                        self.demotions,
                        self.cross_layer_transfers,
                        self.async_waves_launched,
                        self.async_waves_committed,
                    },
                );
                const avg_rescue_ms = if (self.prefix_rescues > 0)
                    (@as(f64, @floatFromInt(self.prefix_rescue_ns_total)) / 1e6) / @as(f64, @floatFromInt(self.prefix_rescues))
                else
                    0.0;
                try out.print(
                    self.gpa,
                    "\"pre_prefill_waves\":{d},\"pre_prefill_burst_commits\":{d},\"soft_lru_evictions\":{d},\"proto_switch_hits\":{d},\"proto_used_k\":{d},\"shift_boosts\":{d},\"prefix_preloads\":{d},\"prefix_rescues\":{d},\"prefix_rescue_ms_avg\":{d:.2},\"dma_errors\":{d},\"rcu_retire_waits\":{d},\"wave_dma_ms_avg\":{d:.2},\"wave_dma_ms_max\":{d:.2},\"cache_hits_accepted\":{d},\"cache_hits_rejected_drift\":{d},\"boundary_stall_ms\":{d:.2},\"vmm_enabled\":{},\"vmm_mapped_mib\":{d:.2},\"vmm_shrinks\":{d},\"vmm_grows\":{d},\"vmm_shrink_us\":{d:.1},\"vmm_grow_us\":{d:.1},\"rdma_enabled\":{},\"rdma_reads\":{d},\"windows\":[",
                    .{
                        self.pre_prefill_waves,
                        self.pre_prefill_burst_commits,
                        self.soft_lru_evictions,
                        self.proto_switch_hits,
                        self.proto_bank.used_k,
                        self.shift_boosts,
                        self.prefix_preloads,
                        self.prefix_rescues,
                        avg_rescue_ms,
                        self.dma_errors,
                        self.rcu_retire_waits,
                        avg_wave_ms,
                        @as(f64, @floatFromInt(self.wave_dma_ns_max)) / 1e6,
                        self.cache_hits_accepted,
                        self.cache_hits_rejected_drift,
                        @as(f64, @floatFromInt(self.boundary_stall_ns)) / 1e6,
                        self.vmm_up != null,
                        @as(f64, @floatFromInt(self.vmm_up_mapped + self.vmm_dn_mapped)) / (1024.0 * 1024.0),
                        self.vmm_shrinks,
                        self.vmm_grows,
                        self.vmm_last_shrink_us,
                        self.vmm_last_grow_us,
                        self.rdma_handle != null,
                        self.rdma_reads.load(.monotonic),
                    },
                );
                for (self.history.items, 0..) |h, i| {
                    const wr = if (h.routed > 0) @as(f64, @floatFromInt(h.hot_hits)) / @as(f64, @floatFromInt(h.routed)) else 0.0;
                    if (i > 0) try out.append(self.gpa, ',');
                    try out.print(self.gpa, "{{\"b\":{d},\"routed\":{d},\"hot\":{d},\"rate\":{d:.4},\"prom\":{d},\"dem\":{d}}}", .{ h.boundary, h.routed, h.hot_hits, wr, h.promotions, h.demotions });
                }
                try out.appendSlice(self.gpa, "]}\n");
                try writeAllFile(path, out.items);
            }

            fn writeHistBin(self: *const DynaMoe, path: []const u8) !void {
                try writeAllFile(path, std.mem.sliceAsBytes(self.cum_hist));
            }

            fn writeProfile(self: *const DynaMoe, path: []const u8) !void {
                if (self.active_budget == 0) return;
                var out: std.ArrayListUnmanaged(u8) = .empty;
                defer out.deinit(self.gpa);
                for (0..self.n_layers) |l| {
                    var first = true;
                    for (0..self.n_experts) |e| {
                        if (self.h_slot_map[l * self.n_experts + e] < 0) continue;
                        if (!first) try out.append(self.gpa, ',');
                        try out.print(self.gpa, "{d}", .{e});
                        first = false;
                    }
                    try out.append(self.gpa, '\n');
                }
                try writeAllFile(path, out.items);
            }
        };

        const OpenedCompanion = struct {
            fd: posix.fd_t,
            data_offset: usize,
            up_bytes: usize,
            dn_bytes: usize,
            expert_stride: usize,
            companion_kind: u8,
        };

        fn openCompanion(path: []const u8, n_layers: usize, n_experts: usize, dims: usize, width: usize, expected_up: usize, expected_dn: usize) !OpenedCompanion {
            const fd = try openPath(path, false);
            errdefer _ = std.c.close(fd);
            var buf: [256]u8 = undefined;
            const n = pread(fd, &buf, buf.len, 0);
            if (n < @sizeOf(LegacyCompanionHeader)) return error.BadSioqCompanion;

            // Check v1.0 256-byte header first (header_bytes == 256 && version_major == 1 && payload_align_bytes >= 65536)
            if (n == 256) {
                var v10 = std.mem.bytesAsValue(sioq.HiCompanionHeader, &buf).*;
                if (v10.magic == HI_MAGIC and v10.version_major == sioq.HI_HEADER_VERSION and v10.header_bytes == 256 and v10.payload_align_bytes >= V10_HEADER_BYTES and (v10.flags & sioq.HI_FLAG_SEALED) != 0) {
                    const stored_crc = v10.header_crc32;
                    v10.header_crc32 = 0;
                    if (sioq.crc32c(std.mem.asBytes(&v10), 0) == stored_crc) {
                        if (v10.num_moe_layers != n_layers or v10.num_experts != n_experts or v10.hidden_dim != dims or v10.moe_inter_dim != width)
                            return error.BadSioqCompanion;
                        std.log.info("sioq-dynamoe: opened verified SIOQHI01 v0.9.2 companion (kind={d}, stride={d})", .{ v10.companion_kind, v10.expert_stride });
                        return .{
                            .fd = fd,
                            .data_offset = @intCast(v10.payload_offset),
                            .up_bytes = @intCast(v10.up_bytes),
                            .dn_bytes = @intCast(v10.dn_bytes),
                            .expert_stride = @intCast(v10.expert_stride),
                            .companion_kind = @intCast(v10.companion_kind),
                        };
                    }
                }
            }

            // Backward-compatible Round 1 legacy 4 KiB SIOQHI01 header
            const leg = std.mem.bytesAsValue(LegacyCompanionHeader, buf[0..@sizeOf(LegacyCompanionHeader)]).*;
            if (leg.magic != HI_MAGIC or leg.version != 1) return error.BadSioqCompanion;
            if (leg.layers != n_layers or leg.experts != n_experts or leg.dims != dims or leg.width != width) return error.BadSioqCompanion;
            if (leg.up_bytes != expected_up or leg.dn_bytes != expected_dn) return error.BadSioqCompanion;
            std.log.info("sioq-dynamoe: opened legacy 4KiB SIOQHI01 companion (stride={d})", .{leg.expert_stride});
            return .{
                .fd = fd,
                .data_offset = LEGACY_HEADER_BYTES,
                .up_bytes = @intCast(leg.up_bytes),
                .dn_bytes = @intCast(leg.dn_bytes),
                .expert_stride = @intCast(leg.expert_stride),
                .companion_kind = 0,
            };
        }

        fn openPath(path: []const u8, create_write: bool) !posix.fd_t {
            var zbuf: [1024]u8 = undefined;
            if (path.len >= zbuf.len) return error.NameTooLong;
            @memcpy(zbuf[0..path.len], path);
            zbuf[path.len] = 0;
            const flags: std.c.O = if (create_write) .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true } else .{ .ACCMODE = .RDONLY };
            const fd = std.c.open(zbuf[0..path.len :0].ptr, flags, @as(std.c.mode_t, 0o644));
            if (fd < 0) return error.OpenFailed;
            return fd;
        }

        fn fileExists(path: []const u8) bool {
            const fd = openPath(path, false) catch return false;
            _ = std.c.close(fd);
            return true;
        }

        fn writeAllFile(path: []const u8, bytes: []const u8) !void {
            const fd = try openPath(path, true);
            defer _ = std.c.close(fd);
            try writeFdAll(fd, bytes);
        }

        fn dupeEnv(gpa: std.mem.Allocator, name: [*:0]const u8) ?[]u8 {
            const raw = std.c.getenv(name) orelse return null;
            const s = std.mem.span(raw);
            if (s.len == 0) return null;
            return gpa.dupe(u8, s) catch null;
        }

        fn parseEnvF32(name: [*:0]const u8, def: f32) f32 {
            const raw = std.c.getenv(name) orelse return def;
            return std.fmt.parseFloat(f32, std.mem.span(raw)) catch def;
        }

        fn parseEnvUsize(name: [*:0]const u8, def: usize) usize {
            const raw = std.c.getenv(name) orelse return def;
            return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch def;
        }

        fn parseEnvBool(name: [*:0]const u8, def: bool) bool {
            const raw = std.c.getenv(name) orelse return def;
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "yes")) return true;
            if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "no")) return false;
            return def;
        }

        pub fn packCompanion(gpa: std.mem.Allocator, io: std.Io, src_dir: []const u8, out_path: []const u8, n_layers: usize, n_experts: usize, dims: usize, width: usize, up_bytes: usize, dn_bytes: usize, expert_stride: usize) !void {
            std.log.info("sioq-dynamoe: packing 64KiB-aligned SIOQHI01 v0.9.2 companion {s} from {s} ...", .{ out_path, src_dir });
            var store = try wt.Store.open(gpa, io, src_dir);
            defer store.deinit();

            const fd = try openPath(out_path, true);
            defer _ = std.c.close(fd);

            const hdr_page = try gpa.alloc(u8, V10_HEADER_BYTES);
            defer gpa.free(hdr_page);
            @memset(hdr_page, 0);

            const total_bytes = V10_HEADER_BYTES + n_layers * n_experts * expert_stride;
            var hdr: sioq.HiCompanionHeader = std.mem.zeroes(sioq.HiCompanionHeader);
            hdr.magic = HI_MAGIC;
            hdr.version_major = sioq.HI_HEADER_VERSION;
            hdr.version_minor = 0;
            hdr.header_bytes = 256;
            hdr.payload_align_bytes = V10_HEADER_BYTES;
            hdr.flags = sioq.HI_FLAG_SEALED;
            hdr.file_bytes = total_bytes;
            hdr.payload_offset = V10_HEADER_BYTES;
            hdr.num_model_layers = @intCast(n_layers);
            hdr.num_moe_layers = @intCast(n_layers);
            hdr.num_experts = @intCast(n_experts);
            hdr.hidden_dim = @intCast(dims);
            hdr.moe_inter_dim = @intCast(width);
            hdr.up_bytes = up_bytes;
            hdr.dn_bytes = dn_bytes;
            hdr.expert_stride = expert_stride;
            hdr.companion_kind = 0; // FULL_REPLACE
            hdr.hot_tier = 1; // FP6_E2M3
            hdr.header_crc32 = 0;
            hdr.header_crc32 = sioq.crc32c(std.mem.asBytes(&hdr), 0);
            @memcpy(hdr_page[0..256], std.mem.asBytes(&hdr));
            try writeFdAll(fd, hdr_page);

            const layer_buf = try gpa.alloc(u8, n_experts * expert_stride);
            defer gpa.free(layer_buf);
            @memset(layer_buf, 0);

            const View = struct { gc: []const u8, gs: []const u8, uc: []const u8, us: []const u8, dc: []const u8, ds: []const u8 };
            const views = try gpa.alloc(View, n_experts);
            defer gpa.free(views);

            const Work = struct {
                views: []const View,
                out: []u8,
                up_bytes: usize,
                dn_bytes: usize,
                stride: usize,
                width: usize,
                dims: usize,
                lo: usize,
                hi: usize,
                fn run(w: *@This()) void {
                    for (w.lo..w.hi) |i| {
                        const v = w.views[i];
                        const dst = w.out[i * w.stride ..];
                        const up_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, dst[0..w.up_bytes]));
                        const dn_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, dst[w.up_bytes..][0..w.dn_bytes]));
                        E2.packGateUp(up_u32, .{ v.gc, v.gs }, .{ v.uc, v.us }, w.width, w.dims);
                        E2.packOne(dn_u32, v.dc, v.ds, w.dims, w.width);
                    }
                }
            };

            var name_buf: [256]u8 = undefined;
            for (0..n_layers) |l| {
                defer store.release();
                for (0..n_experts) |e| {
                    const pfx = try std.fmt.bufPrint(&name_buf, "language_model.model.layers.{d}.mlp.experts.{d}", .{ l, e });
                    var kbuf: [320]u8 = undefined;
                    const gw = try store.holdAhead(try std.fmt.bufPrint(&kbuf, "{s}.gate_proj.weight", .{pfx}));
                    const gs = try store.holdAhead(try std.fmt.bufPrint(&kbuf, "{s}.gate_proj.weight_scale", .{pfx}));
                    const uw = try store.holdAhead(try std.fmt.bufPrint(&kbuf, "{s}.up_proj.weight", .{pfx}));
                    const us = try store.holdAhead(try std.fmt.bufPrint(&kbuf, "{s}.up_proj.weight_scale", .{pfx}));
                    const dw = try store.holdAhead(try std.fmt.bufPrint(&kbuf, "{s}.down_proj.weight", .{pfx}));
                    const ds = try store.holdAhead(try std.fmt.bufPrint(&kbuf, "{s}.down_proj.weight_scale", .{pfx}));
                    views[e] = .{ .gc = gw.bytes, .gs = gs.bytes, .uc = uw.bytes, .us = us.bytes, .dc = dw.bytes, .ds = ds.bytes };
                }
                const nt: usize = 16;
                var works: [16]Work = undefined;
                var handles: [16]?std.Thread = @splat(null);
                const per = (n_experts + nt - 1) / nt;
                for (0..nt) |t| {
                    works[t] = .{ .views = views, .out = layer_buf, .up_bytes = up_bytes, .dn_bytes = dn_bytes, .stride = expert_stride, .width = width, .dims = dims, .lo = @min(n_experts, t * per), .hi = @min(n_experts, (t + 1) * per) };
                    handles[t] = std.Thread.spawn(.{}, Work.run, .{&works[t]}) catch blk: {
                        works[t].run();
                        break :blk null;
                    };
                }
                for (handles[0..nt]) |h| if (h) |th| th.join();
                try writeFdAll(fd, layer_buf);
            }
            std.log.info("sioq-dynamoe: packed {d} layers x {d} experts -> {s} OK", .{ n_layers, n_experts, out_path });
        }

        fn writeFdAll(fd: posix.fd_t, bytes: []const u8) !void {
            var off: usize = 0;
            while (off < bytes.len) {
                const n = std.c.write(fd, bytes[off..].ptr, bytes.len - off);
                if (n <= 0) return error.WriteFailed;
                off += @intCast(n);
            }
        }
    };
}
