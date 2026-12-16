//! SiOQ v0.9.2 Adaptive Runtime MoE (`SiOQ-DynaMoE`) for AMD Strix Halo ROCm/HIP (`gfx1151`).
//!
//! Strictly obeys Gate 0 A5-HIP empirical findings:
//!  - ZERO `hipHostRegisterMapped` on file-backed `mmap` (avoids KFD GTT pinning & MMU-notifier queue freezes!)
//!  - Fixed `hipHostMalloc(..., hipHostMallocMapped)` GTT Hot Pool allocated ONCE (`+0 B` GTT creep!)
//!  - Unregistered 64 KiB-aligned `SIOQHI01` v1.0 companion read via `O_DIRECT` `pread` directly into pool slots
//!  - Disjoint item-split routing (`tf_hip_dynamoe_split_items`) reusing 100% of RDNA 3.5 WMMA Q4/Q6/Q8 affine kernels
const std = @import("std");
const posix = std.posix;
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const types = @import("ops/types.zig");
const sioq = @import("core").sioq_loader;
const proto = @import("core").sioq_dynamoe_proto;

extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
extern "c" fn usleep(usec: u32) c_int;

const HIP_HOST_MALLOC_MAPPED: c_uint = 0x02;
const HI_MAGIC: u64 = 0x31304948514F4953; // "SIOQHI01" LE
const O_DIRECT_LINUX: u32 = 0o40000;
const MAX_ASYNC_WAVE: usize = 16;

const PendingSwap = struct {
    dl: u16 = 0,
    de: u16 = 0,
    free_g: u32 = 0,
    vic_g: i32 = -1,
    ok: bool = false,
};

pub const HipDynaMoe = struct {
    gpa: std.mem.Allocator,
    r: *const runtime.Runtime,
    n_layers: usize,
    n_experts: usize,
    dims: usize,
    width: usize,
    hot_bits: u8,
    hot_group: u16,
    companion_kind: u16 = @intFromEnum(sioq.HiCompanionKind.full_replace),
    hot_tier: u32 = @intFromEnum(sioq.Tier.affine_q6_g64),
    hot_rm13: bool = false,
    hot_hsq4: bool = false,
    slots_per_layer: usize,
    staging_global: usize,
    total_phys: usize,

    // Per-expert MLX affine layout in companion: [fused_w, fused_s, fused_b, down_w, down_s, down_b]
    fw_bytes: usize,
    fs_bytes: usize,
    fb_bytes: usize,
    dw_bytes: usize,
    ds_bytes: usize,
    db_bytes: usize,
    expert_payload: usize,
    expert_stride: usize,
    data_offset: usize,
    comp_fd: posix.fd_t,
    odirect_active: bool,

    // Fixed hipHostMallocMapped GTT Hot Pool (dev ptrs == coherent host ptrs on Strix Halo, +0 B GTT creep!)
    h_fw: abi.DevicePtr,
    d_fw: u64,
    h_fs: abi.DevicePtr,
    d_fs: u64,
    h_fb: abi.DevicePtr,
    d_fb: u64,
    h_dw: abi.DevicePtr,
    d_dw: u64,
    h_ds: abi.DevicePtr,
    d_ds: u64,
    h_db: abi.DevicePtr,
    d_db: u64,

    // Mapped coherent telemetry & routing tables
    h_slot_map: abi.DevicePtr,
    d_slot_map: u64,
    h_hist: abi.DevicePtr,
    d_hist: u64,
    h_hit_tot: abi.DevicePtr,
    d_hit_tot: u64,

    // Layer key map (fused.words ptr -> layer index 0..n_layers-1)
    layer_keys: [64]u64 = @splat(0),
    layer_count_seen: usize = 0,

    // Host slot state, two-timescale EWMA & Soft-LRU / SIQPROF2 controller
    slot_owner: []i32,
    slot_layer: []i16,
    slot_busy: []u8,
    slot_last_step: []u64,
    slot_last_ns: []u64,
    ewma: []f32,
    stage_buf: []align(65536) u8,
    lru_cfg: proto.SoftLruConfig = .{},
    proto_bank: ?proto.ProtoBank = null,
    last_prompt_sketch: [proto.SKETCH_DIM]f32 = @splat(0.0),
    has_prompt_sketch: bool = false,

    // Async off-thread O_DIRECT RCU swap worker (0=idle, 1=loading, 2=ready, 3=stop)
    async_state: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    pending_ops: [MAX_ASYNC_WAVE]PendingSwap = @splat(.{}),
    pending_n: usize = 0,
    worker_thread: ?std.Thread = null,
    async_waves_launched: u64 = 0,
    async_waves_committed: u64 = 0,

    // Telemetry
    step_counter: u64 = 0,
    updates: u64 = 0,
    promotions: u64 = 0,
    demotions: u64 = 0,
    soft_lru_evictions: u64 = 0,
    proto_switch_hits: u64 = 0,
    total_hot_hits: u64 = 0,
    total_routed: u64 = 0,
    pread_ns_total: u64 = 0,
    stats_path: ?[]u8 = null,

    var global_init_done: bool = false;
    var global_inst: ?*HipDynaMoe = null;

    pub fn getOrInit(r: *const runtime.Runtime) ?*HipDynaMoe {
        if (global_init_done) return global_inst;
        global_init_done = true;
        global_inst = initFromEnv(std.heap.c_allocator, r) catch |err| blk: {
            std.log.warn("sioq-dynamoe hip: init skipped/failed: {}", .{err});
            break :blk null;
        };
        return global_inst;
    }

    fn allocMapped(r: *const runtime.Runtime, bytes: usize) !struct { h: abi.DevicePtr, d: u64 } {
        const len = @max(4096, bytes);
        var h: abi.DevicePtr = null;
        if (r.api.hipHostMalloc(&h, len, HIP_HOST_MALLOC_MAPPED) != 0 or h == null) return error.OutOfMemory;
        var dp: abi.DevicePtr = null;
        if (r.api.hipHostGetDevicePointer(&dp, h, 0) != 0 or dp == null) {
            _ = r.api.hipHostFree(h);
            return error.HipFailed;
        }
        @memset(@as([*]u8, @ptrCast(h.?))[0..len], 0);
        return .{ .h = h, .d = @intFromPtr(dp.?) };
    }

    pub fn initFromEnv(gpa: std.mem.Allocator, r: *const runtime.Runtime) !?*HipDynaMoe {
        const mode_raw = std.c.getenv("TF_SIOQ_DYNAMOE_MODE") orelse return null;
        const mode_str = std.mem.span(mode_raw);
        if (std.mem.eql(u8, mode_str, "off") or std.mem.eql(u8, mode_str, "0")) return null;

        const comp_raw = std.c.getenv("TF_SIOQ_DYNAMOE_COMPANION") orelse return null;
        const comp_path = std.mem.span(comp_raw);
        const opened = try openRoDirect(comp_path);
        const fd = opened.fd;
        errdefer _ = std.c.close(fd);

        var hdr_page: [65536]u8 align(65536) = undefined;
        const nread = pread(fd, &hdr_page, 65536, 0);
        if (nread < 256) {
            std.log.warn("sioq-dynamoe hip: pread failed nread={d} odirect={}", .{ nread, opened.odirect });
            return error.BadSioqCompanion;
        }
        var hdr = std.mem.bytesAsValue(sioq.HiCompanionHeader, hdr_page[0..256]).*;
        if (hdr.magic != sioq.HI_COMPANION_MAGIC or hdr.header_bytes != @sizeOf(sioq.HiCompanionHeader) or (hdr.flags & sioq.HI_FLAG_SEALED) == 0) {
            std.log.warn("sioq-dynamoe hip: bad magic/hdr magic=0x{x} hdr_b={d} flags={d}", .{ hdr.magic, hdr.header_bytes, hdr.flags });
            return error.BadSioqCompanion;
        }
        const stored_crc = hdr.header_crc32;
        hdr.header_crc32 = 0;
        const calc_crc = sioq.crc32c(std.mem.asBytes(&hdr), 0);
        if (calc_crc != stored_crc) {
            std.log.warn("sioq-dynamoe hip: crc mismatch stored=0x{x} calc=0x{x}", .{ stored_crc, calc_crc });
            return error.BadSioqCompanion;
        }
        if (hdr.companion_kind > @intFromEnum(sioq.HiCompanionKind.rm13_halfbit)) {
            std.log.warn("sioq-dynamoe hip: unsupported companion_kind={d}", .{hdr.companion_kind});
            return error.BadSioqCompanion;
        }
        if (std.enums.fromInt(sioq.Tier, hdr.hot_tier) == null) {
            std.log.warn("sioq-dynamoe hip: unsupported hot_tier={d}", .{hdr.hot_tier});
            return error.BadSioqCompanion;
        }

        const n_layers: usize = hdr.num_moe_layers;
        const n_experts: usize = hdr.num_experts;
        const dims: usize = hdr.hidden_dim;
        const width: usize = hdr.moe_inter_dim;
        const hot_group: u16 = @intCast(hdr.group_size);
        const is_rm13 = (hdr.companion_kind == @intFromEnum(sioq.HiCompanionKind.rm13_halfbit));
        const is_hsq4 = (hdr.hot_tier == @intFromEnum(sioq.Tier.hsq4));
        // hot_tier: legacy 4/6 or affine_q6_g64/hi6 -> 6-bit, legacy 7/8 or hi8 -> 8-bit, hsq4/affine_q4_g64/hi4 -> 4-bit
        const hot_bits: u8 = if (is_hsq4 or hdr.hot_tier == @intFromEnum(sioq.Tier.affine_q4_g64) or hdr.hot_tier == @intFromEnum(sioq.Tier.hi4))
            4
        else if (hdr.hot_tier == 8 or hdr.hot_tier == 7 or hdr.hot_tier == @intFromEnum(sioq.Tier.hi8))
            8
        else
            6;

        var slots: usize = if (std.mem.eql(u8, mode_str, "all_hot"))
            n_experts
        else if (is_rm13)
            @min(n_experts, 96)
        else
            38;
        if (std.c.getenv("TF_SIOQ_DYNAMOE_SLOTS")) |sr| {
            slots = std.fmt.parseInt(usize, std.mem.span(sr), 10) catch slots;
        }
        if (slots > n_experts) slots = n_experts;
        const staging: usize = if (std.mem.eql(u8, mode_str, "adaptive")) 32 else 0;
        const total_phys = n_layers * slots + staging;

        // Per-expert payload layout: v0.9.3 RM(1,3) half-bit plane, v0.9.3 HSQ4, or MLX affine packed word & bf16 scale/bias
        if (!is_rm13 and !is_hsq4 and hot_group == 0) return error.BadSioqCompanion;
        const fw_bytes: usize = if (is_rm13)
            (2 * width) * (dims / 16)
        else if (is_hsq4)
            (2 * width) * (dims / 2)
        else
            (2 * width) * (dims * hot_bits / 8);
        const fs_bytes: usize = if (is_rm13)
            (2 * width) * 2
        else if (is_hsq4)
            (2 * width) * 2 + (2 * width) * (dims / 32)
        else
            (2 * width) * (dims / hot_group) * 2;
        const fb_bytes: usize = if (is_rm13 or is_hsq4) 0 else fs_bytes;
        const dw_bytes: usize = if (is_rm13)
            dims * (width / 16)
        else if (is_hsq4)
            dims * (width / 2)
        else
            dims * (width * hot_bits / 8);
        const ds_bytes: usize = if (is_rm13)
            dims * 2
        else if (is_hsq4)
            dims * 2 + dims * (width / 32)
        else
            dims * (width / hot_group) * 2;
        const db_bytes: usize = if (is_rm13 or is_hsq4) 0 else ds_bytes;
        const expert_payload = fw_bytes + fs_bytes + fb_bytes + dw_bytes + ds_bytes + db_bytes;
        const expert_stride: usize = @intCast(hdr.expert_stride);
        const data_offset: usize = @intCast(hdr.payload_offset);
        if (expert_stride < expert_payload) {
            std.log.warn("sioq-dynamoe hip: stride {d} < payload {d} (D={d} W={d} b={d} g={d})", .{ expert_stride, expert_payload, dims, width, hot_bits, hot_group });
            return error.BadSioqCompanion;
        }

        const m_fw = try allocMapped(r, total_phys * fw_bytes);
        const m_fs = try allocMapped(r, total_phys * fs_bytes);
        const m_fb = try allocMapped(r, total_phys * fb_bytes);
        const m_dw = try allocMapped(r, total_phys * dw_bytes);
        const m_ds = try allocMapped(r, total_phys * ds_bytes);
        const m_db = try allocMapped(r, total_phys * db_bytes);

        const total_e = n_layers * n_experts;
        const m_map = try allocMapped(r, total_e * 4);
        const hmap: []i32 = @as([*]i32, @ptrCast(@alignCast(m_map.h.?)))[0..total_e];
        @memset(hmap, -1);
        const m_hist = try allocMapped(r, total_e * 4);
        const m_ht = try allocMapped(r, 8);

        const dm = try gpa.create(HipDynaMoe);
        const slot_owner = try gpa.alloc(i32, @max(1, total_phys));
        @memset(slot_owner, -1);
        const slot_layer = try gpa.alloc(i16, @max(1, total_phys));
        @memset(slot_layer, -1);
        const slot_busy = try gpa.alloc(u8, @max(1, total_phys));
        @memset(slot_busy, 0);
        const slot_last_step = try gpa.alloc(u64, @max(1, total_phys));
        @memset(slot_last_step, 0);
        const slot_last_ns = try gpa.alloc(u64, @max(1, total_phys));
        @memset(slot_last_ns, proto.monotonicNs());
        const ewma = try gpa.alloc(f32, total_e);
        @memset(ewma, 0.0);
        const proto_bank = proto.ProtoBank.init(gpa, n_layers, n_experts, proto.DEFAULT_PROTO_K) catch null;
        const stage_len = std.mem.alignForward(usize, expert_stride, 65536);
        const stage_buf = try gpa.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(65536), stage_len);

        var stats_path: ?[]u8 = null;
        if (std.c.getenv("TF_SIOQ_DYNAMOE_STATS_OUT")) |sp| {
            stats_path = gpa.dupe(u8, std.mem.span(sp)) catch null;
        }

        dm.* = .{
            .gpa = gpa,
            .r = r,
            .n_layers = n_layers,
            .n_experts = n_experts,
            .dims = dims,
            .width = width,
            .hot_bits = hot_bits,
            .hot_group = hot_group,
            .companion_kind = hdr.companion_kind,
            .hot_tier = hdr.hot_tier,
            .hot_rm13 = is_rm13,
            .hot_hsq4 = is_hsq4,
            .slots_per_layer = slots,
            .staging_global = staging,
            .total_phys = total_phys,
            .fw_bytes = fw_bytes,
            .fs_bytes = fs_bytes,
            .fb_bytes = fb_bytes,
            .dw_bytes = dw_bytes,
            .ds_bytes = ds_bytes,
            .db_bytes = db_bytes,
            .expert_payload = expert_payload,
            .expert_stride = expert_stride,
            .data_offset = data_offset,
            .comp_fd = fd,
            .odirect_active = opened.odirect,
            .h_fw = m_fw.h,
            .d_fw = m_fw.d,
            .h_fs = m_fs.h,
            .d_fs = m_fs.d,
            .h_fb = m_fb.h,
            .d_fb = m_fb.d,
            .h_dw = m_dw.h,
            .d_dw = m_dw.d,
            .h_ds = m_ds.h,
            .d_ds = m_ds.d,
            .h_db = m_db.h,
            .d_db = m_db.d,
            .h_slot_map = m_map.h,
            .d_slot_map = m_map.d,
            .h_hist = m_hist.h,
            .d_hist = m_hist.d,
            .h_hit_tot = m_ht.h,
            .d_hit_tot = m_ht.d,
            .slot_owner = slot_owner,
            .slot_layer = slot_layer,
            .slot_busy = slot_busy,
            .slot_last_step = slot_last_step,
            .slot_last_ns = slot_last_ns,
            .ewma = ewma,
            .stage_buf = stage_buf,
            .proto_bank = proto_bank,
            .stats_path = stats_path,
        };

        if (slots > 0) {
            var g: usize = 0;
            for (0..n_layers) |l| {
                for (0..slots) |e| {
                    try dm.loadSlotDirect(l, e, g);
                    g += 1;
                }
            }
        }
        if (staging > 0) {
            dm.worker_thread = std.Thread.spawn(.{}, workerMain, .{dm}) catch null;
        }
        dm.writeStats() catch {};
        const pool_mib = @as(f64, @floatFromInt(total_phys * expert_payload)) / (1024.0 * 1024.0);
        std.log.info(
            "sioq-dynamoe hip: active mode={s} Q{d}_g{d} kind={d} tier={d} layers={d} experts={d} slots={d}+{d} ({d:.1} MiB hipHostMallocMapped GTT, O_DIRECT={}, async={})",
            .{ mode_str, hot_bits, hot_group, hdr.companion_kind, hdr.hot_tier, n_layers, n_experts, slots, staging, pool_mib, opened.odirect, dm.worker_thread != null },
        );
        return dm;
    }

    pub fn resolveLayer(self: *HipDynaMoe, fused_words_ptr: u64) ?usize {
        for (0..self.layer_count_seen) |i| {
            if (self.layer_keys[i] == fused_words_ptr) return i;
        }
        if (self.layer_count_seen < self.n_layers and self.layer_count_seen < self.layer_keys.len) {
            const idx = self.layer_count_seen;
            self.layer_keys[idx] = fused_words_ptr;
            self.layer_count_seen += 1;
            return idx;
        }
        return null;
    }

    pub fn isRm13Halfbit(self: *const HipDynaMoe) bool {
        return self.hot_rm13;
    }

    pub fn isHsq4Hot(self: *const HipDynaMoe) bool {
        return self.hot_hsq4;
    }

    pub fn hotFusedAffine(self: *const HipDynaMoe) types.Affine {
        return .{
            .words = self.d_fw,
            .scale = self.d_fs,
            .bias = self.d_fb,
            .tables = .bf16,
            .n = @intCast(2 * self.width),
            .k = @intCast(self.dims),
            .bits = self.hot_bits,
            .group = self.hot_group,
        };
    }

    pub fn hotDownAffine(self: *const HipDynaMoe) types.Affine {
        return .{
            .words = self.d_dw,
            .scale = self.d_ds,
            .bias = self.d_db,
            .tables = .bf16,
            .n = @intCast(self.dims),
            .k = @intCast(self.width),
            .bits = self.hot_bits,
            .group = self.hot_group,
        };
    }

    fn loadSlotDataOnly(self: *HipDynaMoe, layer: usize, expert: usize, gslot: usize) !void {
        var t0: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t0);

        const off: i64 = @intCast(self.data_offset + (layer * self.n_experts + expert) * self.expert_stride);
        const read_len = std.mem.alignForward(usize, self.expert_payload, 65536);
        var got: usize = 0;
        while (got < read_len) {
            const n = pread(self.comp_fd, self.stage_buf[got..].ptr, read_len - got, off + @as(i64, @intCast(got)));
            if (n <= 0) break;
            got += @intCast(n);
        }
        if (got < self.expert_payload) return error.ReadFailed;

        var p: usize = 0;
        @memcpy(@as([*]u8, @ptrCast(self.h_fw.?))[gslot * self.fw_bytes ..][0..self.fw_bytes], self.stage_buf[p..][0..self.fw_bytes]);
        p += self.fw_bytes;
        if (self.fs_bytes > 0) {
            @memcpy(@as([*]u8, @ptrCast(self.h_fs.?))[gslot * self.fs_bytes ..][0..self.fs_bytes], self.stage_buf[p..][0..self.fs_bytes]);
            p += self.fs_bytes;
        }
        if (self.fb_bytes > 0) {
            @memcpy(@as([*]u8, @ptrCast(self.h_fb.?))[gslot * self.fb_bytes ..][0..self.fb_bytes], self.stage_buf[p..][0..self.fb_bytes]);
            p += self.fb_bytes;
        }
        @memcpy(@as([*]u8, @ptrCast(self.h_dw.?))[gslot * self.dw_bytes ..][0..self.dw_bytes], self.stage_buf[p..][0..self.dw_bytes]);
        p += self.dw_bytes;
        if (self.ds_bytes > 0) {
            @memcpy(@as([*]u8, @ptrCast(self.h_ds.?))[gslot * self.ds_bytes ..][0..self.ds_bytes], self.stage_buf[p..][0..self.ds_bytes]);
            p += self.ds_bytes;
        }
        if (self.db_bytes > 0) {
            @memcpy(@as([*]u8, @ptrCast(self.h_db.?))[gslot * self.db_bytes ..][0..self.db_bytes], self.stage_buf[p..][0..self.db_bytes]);
        }

        var t1: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t1);
        const dt_ns: i64 = (@as(i64, @intCast(t1.sec)) - @as(i64, @intCast(t0.sec))) * 1_000_000_000 + (@as(i64, @intCast(t1.nsec)) - @as(i64, @intCast(t0.nsec)));
        if (dt_ns > 0) self.pread_ns_total += @intCast(dt_ns);
    }

    pub fn loadSlotDirect(self: *HipDynaMoe, layer: usize, expert: usize, gslot: usize) !void {
        try self.loadSlotDataOnly(layer, expert, gslot);
        const hmap: []i32 = @as([*]i32, @ptrCast(@alignCast(self.h_slot_map.?)))[0 .. self.n_layers * self.n_experts];
        if (self.slot_owner[gslot] >= 0 and self.slot_layer[gslot] >= 0) {
            const ol: usize = @intCast(self.slot_layer[gslot]);
            const oe: usize = @intCast(self.slot_owner[gslot]);
            hmap[ol * self.n_experts + oe] = -1;
            self.demotions += 1;
        }
        self.slot_layer[gslot] = @intCast(layer);
        self.slot_owner[gslot] = @intCast(expert);
        self.slot_last_step[gslot] = self.step_counter;
        self.slot_last_ns[gslot] = proto.monotonicNs();
        hmap[layer * self.n_experts + expert] = @intCast(gslot);
        self.promotions += 1;
    }

    fn workerMain(self: *HipDynaMoe) void {
        while (true) {
            const st = self.async_state.load(.acquire);
            if (st == 3) break;
            if (st != 1) {
                _ = usleep(200);
                continue;
            }
            const n = self.pending_n;
            for (0..n) |i| {
                const op = &self.pending_ops[i];
                self.loadSlotDataOnly(op.dl, op.de, op.free_g) catch {
                    op.ok = false;
                    continue;
                };
                op.ok = true;
            }
            self.async_state.store(2, .release);
        }
    }

    pub fn maybeAdaptOnLayer0(self: *HipDynaMoe) void {
        self.step_counter += 1;
        const total_e = self.n_layers * self.n_experts;
        const hmap: []i32 = @as([*]i32, @ptrCast(@alignCast(self.h_slot_map.?)))[0 .. total_e];

        // 1) Non-blocking RCU commit of any completed async O_DIRECT wave (< 2 us!)
        if (self.async_state.load(.acquire) == 2) {
            for (0..self.pending_n) |i| {
                const op = self.pending_ops[i];
                self.slot_busy[op.free_g] = 0;
                if (!op.ok) continue;
                if (op.vic_g >= 0) {
                    const vg: usize = @intCast(op.vic_g);
                    if (self.slot_owner[vg] >= 0 and self.slot_layer[vg] >= 0) {
                        const ol: usize = @intCast(self.slot_layer[vg]);
                        const oe: usize = @intCast(self.slot_owner[vg]);
                        hmap[ol * self.n_experts + oe] = -1;
                        self.slot_owner[vg] = -1;
                        self.slot_layer[vg] = -1;
                        self.demotions += 1;
                    }
                }
                self.slot_layer[op.free_g] = @intCast(op.dl);
                self.slot_owner[op.free_g] = @intCast(op.de);
                self.slot_last_step[op.free_g] = self.step_counter;
                self.slot_last_ns[op.free_g] = proto.monotonicNs();
                hmap[@as(usize, op.dl) * self.n_experts + @as(usize, op.de)] = @intCast(op.free_g);
                self.promotions += 1;
            }
            self.pending_n = 0;
            self.async_waves_committed += 1;
            self.async_state.store(0, .release);
            self.writeStats() catch {};
        }

        const ht: [*]u32 = @ptrCast(@alignCast(self.h_hit_tot.?));
        const routed = ht[1];
        if (routed == 0) return;
        if (routed < 1024 and (self.step_counter & 15) != 0) return;
        self.total_hot_hits += ht[0];
        self.total_routed += routed;
        ht[0] = 0;
        ht[1] = 0;
        if (self.staging_global == 0) {
            self.writeStats() catch {};
            return;
        }
        const now_ns = proto.monotonicNs();
        const hist: []u32 = @as([*]u32, @ptrCast(@alignCast(self.h_hist.?)))[0..total_e];
        for (0..total_e) |i| {
            const c = hist[i];
            hist[i] = 0;
            self.ewma[i] = 0.65 * self.ewma[i] + @as(f32, @floatFromInt(c));
            if (c > 0 and hmap[i] >= 0) {
                const gs: usize = @intCast(hmap[i]);
                if (gs < self.total_phys) {
                    self.slot_last_step[gs] = self.step_counter;
                    self.slot_last_ns[gs] = now_ns;
                }
            }
        }
        if (self.proto_bank) |*pb| {
            if (self.has_prompt_sketch) {
                _ = pb.updateFromScores(&self.last_prompt_sketch, self.ewma, self.ewma, null, now_ns);
            }
        }
        self.updates += 1;

        // 2) Dispatch non-blocking async wave into unreferenced free/staging slots
        if (self.worker_thread != null and self.async_state.load(.acquire) == 0) {
            var n_ops: usize = 0;
            var picked_e: [MAX_ASYNC_WAVE]usize = undefined;
            var picked_v: [MAX_ASYNC_WAVE]usize = undefined;
            var n_v: usize = 0;
            while (n_ops < MAX_ASYNC_WAVE) {
                // Find a free slot not currently referenced by GPU or pending wave
                var free_g: ?usize = null;
                for (0..self.total_phys) |g| {
                    if (self.slot_owner[g] < 0 and self.slot_busy[g] == 0) {
                        free_g = g;
                        break;
                    }
                }
                const fg = free_g orelse break;

                // Pick hottest cold candidate not already in this wave
                var best_i: ?usize = null;
                var best_sc: f32 = 0.0;
                for (0..total_e) |i| {
                    if (hmap[i] >= 0) continue;
                    var dup = false;
                    for (0..n_ops) |k| {
                        if (picked_e[k] == i) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    if (self.ewma[i] > best_sc) {
                        best_sc = self.ewma[i];
                        best_i = i;
                    }
                }
                const cand_idx = best_i orelse break;
                if (best_sc <= 0.5) break;
                const dl = cand_idx / self.n_experts;
                const de = cand_idx % self.n_experts;

                // Find coldest resident victim in layer dl using dual-clock Soft-LRU staleness decay
                var vic_g: i32 = -1;
                var vic_sc: f32 = std.math.inf(f32);
                var vic_stale: bool = false;
                var layer_cnt: usize = 0;
                for (0..self.total_phys) |g| {
                    if (self.slot_owner[g] >= 0 and self.slot_layer[g] == @as(i16, @intCast(dl))) {
                        layer_cnt += 1;
                        var vdup = false;
                        for (0..n_v) |k| {
                            if (picked_v[k] == g) {
                                vdup = true;
                                break;
                            }
                        }
                        if (vdup) continue;
                        const idle_steps = self.step_counter -| self.slot_last_step[g];
                        const idle_ns = now_ns -| self.slot_last_ns[g];
                        const stale = proto.isStale(idle_steps, idle_ns, self.lru_cfg);
                        const mult = proto.staleMult(idle_steps, idle_ns, self.lru_cfg);
                        const sc = self.ewma[dl * self.n_experts + @as(usize, @intCast(self.slot_owner[g]))] * mult;
                        if (sc < vic_sc) {
                            vic_sc = sc;
                            vic_g = @intCast(g);
                            vic_stale = stale;
                        }
                    }
                }
                if (layer_cnt >= self.slots_per_layer) {
                    if (vic_g < 0 or (!vic_stale and best_sc <= vic_sc * 1.15)) break;
                    if (vic_stale) self.soft_lru_evictions += 1;
                    picked_v[n_v] = @intCast(vic_g);
                    n_v += 1;
                } else {
                    vic_g = -1;
                }

                self.slot_busy[fg] = 1;
                picked_e[n_ops] = cand_idx;
                self.pending_ops[n_ops] = .{
                    .dl = @intCast(dl),
                    .de = @intCast(de),
                    .free_g = @intCast(fg),
                    .vic_g = vic_g,
                    .ok = false,
                };
                n_ops += 1;
            }
            if (n_ops > 0) {
                self.pending_n = n_ops;
                self.async_waves_launched += 1;
                self.async_state.store(1, .release);
            }
        }
        self.writeStats() catch {};
    }

    fn writeStats(self: *const HipDynaMoe) !void {
        const path = self.stats_path orelse return;
        const overall = if (self.total_routed > 0) @as(f64, @floatFromInt(self.total_hot_hits)) / @as(f64, @floatFromInt(self.total_routed)) else 0.0;
        const pool_mib = @as(f64, @floatFromInt(self.total_phys * self.expert_payload)) / (1024.0 * 1024.0);
        const avg_ms = if (self.promotions > 0) (@as(f64, @floatFromInt(self.pread_ns_total)) / 1e6) / @as(f64, @floatFromInt(self.promotions)) else 0.0;
        var buf: [1024]u8 = undefined;
        const s = try std.fmt.bufPrint(
            &buf,
            "{{\"backend\":\"hip_gfx1151\",\"hot_bits\":{d},\"hot_group\":{d},\"companion_kind\":{d},\"hot_tier\":{d},\"odirect\":{},\"async_worker\":{},\"layers\":{d},\"experts\":{d},\"slots_per_layer\":{d},\"pool_mib\":{d:.2},\"updates\":{d},\"async_waves_launched\":{d},\"async_waves_committed\":{d},\"total_routed\":{d},\"total_hot_hits\":{d},\"overall_hit_rate\":{d:.4},\"promotions\":{d},\"demotions\":{d},\"soft_lru_evictions\":{d},\"proto_switch_hits\":{d},\"pread_ms_per_expert\":{d:.3}}}\n",
            .{ self.hot_bits, self.hot_group, self.companion_kind, self.hot_tier, self.odirect_active, self.worker_thread != null, self.n_layers, self.n_experts, self.slots_per_layer, pool_mib, self.updates, self.async_waves_launched, self.async_waves_committed, self.total_routed, self.total_hot_hits, overall, self.promotions, self.demotions, self.soft_lru_evictions, self.proto_switch_hits, avg_ms },
        );
        var zbuf: [1024]u8 = undefined;
        if (path.len >= zbuf.len) return;
        @memcpy(zbuf[0..path.len], path);
        zbuf[path.len] = 0;
        const fd = std.c.open(zbuf[0..path.len :0].ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return;
        defer _ = std.c.close(fd);
        _ = std.c.write(fd, s.ptr, s.len);
    }
};

fn openRoDirect(path: []const u8) !struct { fd: posix.fd_t, odirect: bool } {
    var zbuf: [1024]u8 = undefined;
    if (path.len >= zbuf.len) return error.NameTooLong;
    @memcpy(zbuf[0..path.len], path);
    zbuf[path.len] = 0;
    // Try O_DIRECT first on Linux (zero page-cache pollution); fallback cleanly to O_RDONLY if tmpfs/unaligned
    var flags: std.c.O = .{ .ACCMODE = .RDONLY };
    if (@hasField(std.c.O, "DIRECT")) {
        flags.DIRECT = true;
        const fd_dir = std.c.open(zbuf[0..path.len :0].ptr, flags, @as(std.c.mode_t, 0));
        if (fd_dir >= 0) {
            var probe: [4096]u8 align(4096) = undefined;
            if (pread(fd_dir, &probe, 4096, 0) >= 256) return .{ .fd = fd_dir, .odirect = true };
            _ = std.c.close(fd_dir);
        }
    }
    const fd = std.c.open(zbuf[0..path.len :0].ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    return .{ .fd = fd, .odirect = false };
}
