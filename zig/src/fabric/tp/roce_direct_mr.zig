//! Zero-SM dual-rail CX-7 Direct-MR RoCEv2 ring transport (P3 Step 3).
//!
//! Targets the prefill `ncclDevKernel_AllGather_RING` bottleneck on TP=2 DGX Spark GB10 without
//! using GPU SMs for payload movement and without un-striped 1 MiB stop-and-wait host chunks
//! (REJECTED_IDEAS #17):
//! - Allocates a quad-buffered direct-MR ring via `cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)`
//!   with automatic pinned coherent host fallback (`mmap` + `cuMemHostRegister`).
//! - Queries negotiated `active_mtu` via `ibv_query_port` (`spark-engine #3`) and stripes each
//!   ring slot across both CX-7 rails at `max(128B, negotiated_mtu)` boundaries with per-WR
//!   segments bounded by `roce_guard.max_write` (1 MiB) and automatic 2->1 rail failover.
//! - Uses CUDA Copy Engine (`cuMemcpyDtoDAsync_v2`) in a 4-deep sliding window paired with
//!   1-thread doorbell/wait/release kernels guarded by a `30s %globaltimer` spin watchdog
//!   (`warpgrid #146`).
const std = @import("std");
const builtin = @import("builtin");
const log = @import("log.zig");
const cuda = @import("cuda");
const verbs = @import("verbs");
const abi = verbs.abi;
const Verbs = verbs.Verbs;
const collective = @import("collective.zig");
const Bootstrap = @import("bootstrap.zig").Bootstrap;
const sock = @import("sock.zig");
const rv = @import("roce_verbs.zig");
const shm = @import("roce_shm.zig");
const guard = @import("roce_guard.zig");
const HostRegister = @import("mailbox.zig").HostRegister;
const posix = std.posix;
const DevicePtr = collective.DevicePtr;
const Error = collective.Error;

pub const max_rails: usize = 2;
pub const ring_slots: usize = 4;
pub const cache_line_bytes: u32 = 128;
pub const flag_stride: usize = 128;
pub const page: usize = std.heap.page_size_min;
pub const default_slot_bytes: usize = 2 * 1024 * 1024; // 2 MiB slot -> 1 MiB/rail on dual CX-7
pub const min_slot_bytes: usize = 64 * 1024;
pub const max_slot_bytes: usize = 4 * 1024 * 1024;
pub const max_wrs_per_rail: usize = 4; // up to 4 x 1 MiB WRs per rail on single-rail failover
pub const default_watchdog_ns: u64 = 30 * std.time.ns_per_s; // 30s %globaltimer watchdog (warpgrid #146)
const idle_spins: u64 = 20_000_000;
const send_depth: u32 = 256;
const record_magic: u32 = 0x5446_444D + 1; // "TFDM" v1
const link_ethernet: u8 = 2;

// Region offsets (matching roce_direct_mr.cuh):
// [0..4096) ctrl, [4096..8192) flags [4 slots][2 rails] at 128B, [8192..) send [4][slot], recv [4][slot]
pub const ctrl_off: usize = 0;
pub const flag_off: usize = 4096;
pub const send_off: usize = 8192;

// Control word indices in ctrl page (matching roce_direct_mr.cuh).
pub const w_doorbell: usize = 0;
pub const w_tx_done: usize = 1;
pub const w_consumed: usize = 2;
pub const w_peer_ack: usize = 3;
pub const w_abort: usize = 4;
pub const w_proxy_failed: usize = 5;
pub const w_active_mask: usize = 6;
pub const w_slot_bytes: usize = 8; // [8..11]
pub const w_failed: usize = 16; // [16..22]
// Zero-copy arena handshake words in ctrl page (written via inline RDMA from peer proxy).
pub const w_arena_va_lo: usize = 32;
pub const w_arena_va_hi: usize = 33;
pub const w_arena_len_lo: usize = 34;
pub const w_arena_len_hi: usize = 35;
pub const w_arena_rkey0: usize = 36;
pub const w_arena_rkey1: usize = 37;
pub const w_arena_ready: usize = 38;
// Zero-copy per-slot GPU request words (words 64..127, 16 words/slot; matches roce_direct_mr.cuh).
pub const w_zc_req_base: usize = 64;
pub const w_zc_req_stride: usize = 16;
// Zero-copy per-slot peer RTR words (words 128..191, 16 words/slot: [0..1] recv_off, [2] bytes, [3] seq).
pub const w_zc_rtr_base: usize = 128;
pub const w_zc_rtr_stride: usize = 16;
pub const max_zc_wrs_per_rail: usize = 64; // up to 64 x 1 MiB WRs/rail -> 128 MiB dual-rail AllGather

/// Failure reason codes matching `roce_direct_mr.cuh`.
pub const WatchdogReason = enum(u32) {
    none = 0,
    aborted = 1,
    timeout = 2,
    bad_args = 3,
    proxy_failed = 4,
    no_rail = 5,
    _,
};

/// ABI struct matching `tftp_dmr::DirectMrArgs` in `roce_direct_mr.cuh`.
pub const DirectMrArgs = extern struct {
    flags: DevicePtr,
    ctrl: DevicePtr,
    state: DevicePtr,
    timeout_ns: u64,
    seq: u32,
    padded_bytes: u32,
    slot: u32,
    rail_mask: u32,
    ring_slots: u32 = ring_slots,
    pad_: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(DirectMrArgs) == 56);
    std.debug.assert(@offsetOf(DirectMrArgs, "timeout_ns") == 24);
    std.debug.assert(@offsetOf(DirectMrArgs, "seq") == 32);
    std.debug.assert(@offsetOf(DirectMrArgs, "rail_mask") == 44);
}

/// ABI struct matching `tftp_dmr::DirectMrZcArgs` in `roce_direct_mr.cuh`.
pub const DirectMrZcArgs = extern struct {
    ctrl: DevicePtr,
    state: DevicePtr,
    src_off: u64,
    recv_off: u64,
    seq: u32,
    bytes: u32,
    slot: u32,
    rail_mask: u32,
};

comptime {
    std.debug.assert(@sizeOf(DirectMrZcArgs) == 48);
    std.debug.assert(@offsetOf(DirectMrZcArgs, "src_off") == 16);
    std.debug.assert(@offsetOf(DirectMrZcArgs, "seq") == 32);
}

// ---- 1. Negotiated Path MTU (ibv_query_port active_mtu, spark-engine #3) ----

/// InfiniBand / RoCEv2 `enum ibv_mtu` values (verbs.h).
pub const PathMtu = enum(u32) {
    mtu_256 = 1,
    mtu_512 = 2,
    mtu_1024 = 3,
    mtu_2048 = 4,
    mtu_4096 = 5,

    pub fn fromEnum(raw: c_int) error{InvalidMtu}!PathMtu {
        return switch (raw) {
            1 => .mtu_256,
            2 => .mtu_512,
            3 => .mtu_1024,
            4 => .mtu_2048,
            5 => .mtu_4096,
            else => error.InvalidMtu,
        };
    }

    pub fn toBytes(m: PathMtu) u32 {
        return @as(u32, 256) << @intCast(@backingInt(m) - 1);
    }

    /// Negotiated Path MTU between local and remote ports is strictly min(local, remote).
    pub fn negotiate(local: PathMtu, remote: PathMtu) PathMtu {
        return if (@backingInt(local) <= @backingInt(remote)) local else remote;
    }

    /// Queries port `port_num` via `ibv_query_port` and returns its validated `active_mtu`.
    pub fn queryPort(v: *const Verbs, ctx: *abi.Context, port_num: u8) !PathMtu {
        const attr = try v.port(ctx, port_num);
        if (attr.state != abi.port_active) return error.PortNotActive;
        return fromEnum(attr.active_mtu);
    }
};

// ---- 2. cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA) Direct-MR Allocator + Pinned Fallback ----

pub const cu_mem_allocation_type_pinned: c_int = 1;
pub const cu_mem_location_type_device: c_int = 1;
pub const cu_mem_location_type_host_numa: c_int = 3;
pub const cu_mem_access_prot_readwrite: c_int = 3;
pub const cu_mem_alloc_granularity_minimum: c_int = 0;
pub const cu_mem_alloc_granularity_recommended: c_int = 1;
pub const cu_device_attribute_host_numa_id: c_int = 134;

pub const MemAllocProp = extern struct {
    type: c_int = cu_mem_allocation_type_pinned,
    handle_types: c_int = 0,
    loc_type: c_int = cu_mem_location_type_host_numa,
    loc_id: c_int = 0,
    win32: ?*anyopaque = null,
    compression: u8 = 0,
    rdma: u8 = 0,
    usage: u16 = 0,
    reserved: [4]u8 = .{ 0, 0, 0, 0 },
};

pub const MemAccessDesc = extern struct {
    loc_type: c_int,
    loc_id: c_int,
    flags: c_int = cu_mem_access_prot_readwrite,
};

comptime {
    std.debug.assert(@sizeOf(MemAllocProp) == 32 and @offsetOf(MemAllocProp, "rdma") == 25);
    std.debug.assert(@sizeOf(MemAccessDesc) == 12);
}

/// Dynamic CUDA VMM function table (injectable for deterministic host tests).
pub const VmmApi = struct {
    reserve: *const fn (*u64, usize, usize, u64, c_ulonglong) callconv(.c) cuda.abi.Result,
    address_free: *const fn (u64, usize) callconv(.c) cuda.abi.Result,
    create: *const fn (*u64, usize, *const MemAllocProp, c_ulonglong) callconv(.c) cuda.abi.Result,
    release: *const fn (u64) callconv(.c) cuda.abi.Result,
    map: *const fn (u64, usize, usize, u64, c_ulonglong) callconv(.c) cuda.abi.Result,
    unmap: *const fn (u64, usize) callconv(.c) cuda.abi.Result,
    set_access: *const fn (u64, usize, [*]const MemAccessDesc, usize) callconv(.c) cuda.abi.Result,
    granularity: *const fn (*usize, *const MemAllocProp, c_int) callconv(.c) cuda.abi.Result,

    pub fn load(lib: *std.DynLib) ?VmmApi {
        return .{
            .reserve = lib.lookup(@FieldType(VmmApi, "reserve"), "cuMemAddressReserve") orelse return null,
            .address_free = lib.lookup(@FieldType(VmmApi, "address_free"), "cuMemAddressFree") orelse return null,
            .create = lib.lookup(@FieldType(VmmApi, "create"), "cuMemCreate") orelse return null,
            .release = lib.lookup(@FieldType(VmmApi, "release"), "cuMemRelease") orelse return null,
            .map = lib.lookup(@FieldType(VmmApi, "map"), "cuMemMap") orelse return null,
            .unmap = lib.lookup(@FieldType(VmmApi, "unmap"), "cuMemUnmap") orelse return null,
            .set_access = lib.lookup(@FieldType(VmmApi, "set_access"), "cuMemSetAccess") orelse return null,
            .granularity = lib.lookup(@FieldType(VmmApi, "granularity"), "cuMemGetAllocationGranularity") orelse return null,
        };
    }
};

pub const AllocKind = enum {
    /// `cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)` unified coherent VMM backing (primary on GB10).
    host_numa_vmm,
    /// `mmap` + `MADV_DONTFORK/NOHUGEPAGE` + `cuMemHostRegister(PORTABLE | DEVICEMAP)` coherent fallback.
    pinned_fallback,
    /// Shared-memory pair mapping for host-only 2-rank unit tests.
    shm_test,
};

pub const DirectMrRegion = struct {
    kind: AllocKind,
    bytes: []align(page) u8,
    mapping: []align(page) u8,
    dev_ptr: DevicePtr = 0,
    numa_id: c_int = 0,
    rdma_vmm: bool = false,
    // VMM cleanup state (used when kind == .host_numa_vmm)
    vmm_lib: ?std.DynLib = null,
    vmm_api: ?VmmApi = null,
    vmm_va: u64 = 0,
    vmm_len: usize = 0,
    vmm_handle: u64 = 0,
    // Pinned fallback cleanup state (used when kind == .pinned_fallback)
    hr: ?HostRegister = null,

    /// Attempts `cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)` first; if VMM or HOST_NUMA is
    /// unavailable (or fails), cleans up all partial VMM state and falls back to pinned coherent RAM.
    pub fn allocHostNumaOrFallback(
        d: ?*const cuda.Driver,
        device: cuda.abi.Device,
        min_bytes: usize,
        vmm_override: ?VmmApi,
    ) !DirectMrRegion {
        const req_len = std.mem.alignForward(usize, @max(min_bytes, page), page);
        if (vmm_override) |api| {
            if (tryAllocVmm(d, device, req_len, api, null)) |reg| return reg;
        } else if (d != null and builtin.os.tag == .linux) {
            if (std.DynLib.open("libcuda.so.1")) |lib_val| {
                var lib = lib_val;
                if (VmmApi.load(&lib)) |api| {
                    if (tryAllocVmm(d, device, req_len, api, lib)) |reg| return reg;
                }
                lib.close();
            } else |_| {}
        }
        return allocPinnedFallback(d, req_len);
    }

    fn tryAllocVmm(
        d: ?*const cuda.Driver,
        device: cuda.abi.Device,
        req_len: usize,
        api: VmmApi,
        lib: ?std.DynLib,
    ) ?DirectMrRegion {
        var numa_id: c_int = 0;
        var rdma_ok: bool = false;
        if (d) |drv| {
            var vmm_ok: c_int = 0;
            if (drv.api.cuDeviceGetAttribute(&vmm_ok, .virtual_memory_management_supported, device) != cuda.abi.success or vmm_ok == 0) {
                return null;
            }
            var raw_numa: c_int = -1;
            if (drv.api.cuDeviceGetAttribute(&raw_numa, .host_numa_id, device) == cuda.abi.success and raw_numa >= 0) {
                numa_id = raw_numa;
            }
            var rdma: c_int = 0;
            if (drv.api.cuDeviceGetAttribute(&rdma, .gpu_direct_rdma_with_cuda_vmm_supported, device) == cuda.abi.success and rdma != 0) {
                rdma_ok = true;
            }
        }
        var prop: MemAllocProp = .{
            .type = cu_mem_allocation_type_pinned,
            .loc_type = cu_mem_location_type_host_numa,
            .loc_id = numa_id,
            .rdma = if (rdma_ok) 1 else 0,
        };
        var gran: usize = 0;
        if (api.granularity(&gran, &prop, cu_mem_alloc_granularity_recommended) != cuda.abi.success or gran == 0) {
            if (api.granularity(&gran, &prop, cu_mem_alloc_granularity_minimum) != cuda.abi.success or gran == 0) {
                return null;
            }
        }
        gran = @max(gran, page);
        const aligned_len = std.mem.alignForward(usize, req_len, gran);
        var va: u64 = 0;
        if (api.reserve(&va, aligned_len, gran, 0, 0) != cuda.abi.success or va == 0) return null;
        var handle: u64 = 0;
        if (api.create(&handle, aligned_len, &prop, 0) != cuda.abi.success) {
            _ = api.address_free(va, aligned_len);
            return null;
        }
        if (api.map(va, aligned_len, 0, handle, 0) != cuda.abi.success) {
            _ = api.release(handle);
            _ = api.address_free(va, aligned_len);
            return null;
        }
        const descs = [2]MemAccessDesc{
            .{ .loc_type = cu_mem_location_type_device, .loc_id = device, .flags = cu_mem_access_prot_readwrite },
            .{ .loc_type = cu_mem_location_type_host_numa, .loc_id = numa_id, .flags = cu_mem_access_prot_readwrite },
        };
        if (api.set_access(va, aligned_len, &descs, descs.len) != cuda.abi.success) {
            _ = api.unmap(va, aligned_len);
            _ = api.release(handle);
            _ = api.address_free(va, aligned_len);
            return null;
        }
        const host_ptr: [*]align(page) u8 = @ptrFromInt(@as(usize, @intCast(va)));
        const slice = host_ptr[0..aligned_len];
        @memset(slice[0..@min(req_len, aligned_len)], 0);
        return .{
            .kind = .host_numa_vmm,
            .bytes = slice,
            .mapping = slice,
            .dev_ptr = va,
            .numa_id = numa_id,
            .rdma_vmm = rdma_ok,
            .vmm_lib = lib,
            .vmm_api = api,
            .vmm_va = va,
            .vmm_len = aligned_len,
            .vmm_handle = handle,
        };
    }

    fn allocPinnedFallback(d: ?*const cuda.Driver, req_len: usize) !DirectMrRegion {
        const mapping = try posix.mmap(null, req_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        errdefer posix.munmap(mapping);
        try rv.prepareRegion(mapping);
        @memset(mapping, 0);
        var hr: ?HostRegister = null;
        var dev_ptr: DevicePtr = 0;
        if (d) |drv| {
            hr = try HostRegister.open();
            errdefer {
                if (hr) |*h| h.lib.close();
            }
            try drv.check(hr.?.register(mapping.ptr, mapping.len, cuda.abi.host_register_portable | cuda.abi.host_register_devicemap), "cuMemHostRegister (direct-mr fallback)");
            errdefer _ = hr.?.unregister(mapping.ptr);
            try drv.check(drv.api.cuMemHostGetDevicePointer_v2(&dev_ptr, mapping.ptr, 0), "cuMemHostGetDevicePointer (direct-mr fallback)");
        }
        return .{
            .kind = .pinned_fallback,
            .bytes = mapping,
            .mapping = mapping,
            .dev_ptr = dev_ptr,
            .hr = hr,
        };
    }

    pub fn deinit(r: *DirectMrRegion) void {
        switch (r.kind) {
            .host_numa_vmm => {
                if (r.vmm_api) |api| {
                    _ = api.unmap(r.vmm_va, r.vmm_len);
                    _ = api.release(r.vmm_handle);
                    _ = api.address_free(r.vmm_va, r.vmm_len);
                }
                if (r.vmm_lib) |*l| l.close();
                r.vmm_api = null;
                r.vmm_lib = null;
            },
            .pinned_fallback => {
                if (r.hr) |*h| {
                    _ = h.unregister(r.bytes.ptr);
                    h.lib.close();
                    r.hr = null;
                }
                posix.munmap(r.mapping);
            },
            .shm_test => posix.munmap(r.mapping),
        }
    }
};

// ---- 3. Dual-Rail MTU/Cache-Line Aligned Stripe Planner & Rail Failover ----

pub const RailWr = struct {
    local_off: u64 = 0,
    remote_off: u64 = 0,
    len: u32 = 0,
};

pub const RailPlan = struct {
    active: bool = false,
    rail: u32 = 0,
    total_len: u32 = 0,
    wr_count: u32 = 0,
    wrs: [max_wrs_per_rail]RailWr = @splat(.{}),
    flag_off: u64 = 0,
    /// When failover collapses 2->1 rail, the surviving rail also posts the failed rail's flag
    /// after all data WRs complete (RC ordering guarantees data visibility before both flags).
    shadow_flag_off: ?u64 = null,
};

pub const StripePlan = struct {
    rail_mask: u32 = 0,
    align_bytes: u32 = cache_line_bytes,
    mtu_bytes: u32 = 1024,
    rails: [max_rails]RailPlan = @splat(.{}),

    pub fn totalBytes(p: *const StripePlan) u64 {
        var sum: u64 = 0;
        for (p.rails) |rp| if (rp.active) {
            sum += rp.total_len;
        };
        return sum;
    }
};

pub const RingLayout = struct {
    slot_bytes: usize,
    send: usize = send_off,
    recv: usize,
    flags: usize = flag_off,
    len: usize,

    pub fn of(slot_bytes: usize) RingLayout {
        const s = std.mem.alignForward(usize, @max(slot_bytes, 4096), 4096);
        const recv = send_off + ring_slots * s;
        return .{ .slot_bytes = s, .recv = recv, .len = std.mem.alignForward(usize, recv + ring_slots * s, page) };
    }

    pub fn flagAt(l: RingLayout, slot: u32, rail: u32) u64 {
        return @intCast(l.flags + (@as(usize, slot) * max_rails + rail) * flag_stride);
    }

    pub fn sendAt(l: RingLayout, slot: u32) u64 {
        return @intCast(l.send + @as(usize, slot) * l.slot_bytes);
    }

    pub fn recvAt(l: RingLayout, slot: u32) u64 {
        return @intCast(l.recv + @as(usize, slot) * l.slot_bytes);
    }
};

/// Tracks per-rail liveness and performs deterministic 2->1 failover.
pub const RailHealth = struct {
    mask: std.atomic.Value(u32),
    initial_mask: u32,

    pub fn init(n_rails: u32) RailHealth {
        const m: u32 = switch (n_rails) {
            0 => 0,
            1 => 0b01,
            else => 0b11,
        };
        return .{ .mask = .init(m), .initial_mask = m };
    }

    pub fn activeMask(h: *const RailHealth) u32 {
        return h.mask.load(.acquire);
    }

    /// Marks `rail` failed; returns the surviving mask (0b01 / 0b10), or `error.NoHealthyRail` when none left.
    pub fn markFailed(h: *RailHealth, rail: u32) error{NoHealthyRail}!u32 {
        if (rail >= max_rails) return error.NoHealthyRail;
        const bit: u32 = @as(u32, 1) << @intCast(rail);
        const prev = h.mask.fetchAnd(~bit, .acq_rel);
        const next = prev & ~bit;
        if (next == 0) return error.NoHealthyRail;
        return next;
    }

    pub fn isDegraded(h: *const RailHealth) bool {
        return h.activeMask() != h.initial_mask;
    }
};

/// Computes cache-line / negotiated-MTU aligned dual-rail stripes for `padded` bytes in `slot`.
/// Every per-WR transfer is strictly `<= max_wr_bytes` (default `roce_guard.max_write = 1 MiB`).
/// Handles both healthy dual-rail (`rail_mask = 0b11`) and 2->1 failover (`0b01` or `0b10`).
pub fn planDualRailStripes(
    l: RingLayout,
    rail_mask: u32,
    initial_mask: u32,
    mtu: PathMtu,
    slot: u32,
    seq: u32,
    padded: u32,
    max_wr_bytes: u32,
) error{ OutOfRegion, NoHealthyRail, WriteTooLarge }!StripePlan {
    const clean_mask = rail_mask & 0b11;
    if (clean_mask == 0) return error.NoHealthyRail;
    if (slot >= ring_slots or padded == 0 or padded % 16 != 0 or padded > l.slot_bytes) return error.OutOfRegion;
    if (max_wr_bytes == 0 or max_wr_bytes > guard.max_write) return error.WriteTooLarge;

    const mtu_bytes = mtu.toBytes();
    const align_bytes = @max(cache_line_bytes, mtu_bytes);
    const wr_cap_aligned = if (max_wr_bytes >= align_bytes) (max_wr_bytes / align_bytes) * align_bytes else max_wr_bytes;
    if (wr_cap_aligned == 0) return error.WriteTooLarge;

    var plan: StripePlan = .{
        .rail_mask = clean_mask,
        .align_bytes = align_bytes,
        .mtu_bytes = mtu_bytes,
    };

    const dual = clean_mask == 0b11;
    var lengths: [max_rails]u32 = .{ 0, 0 };
    var offsets: [max_rails]u32 = .{ 0, 0 };

    if (dual) {
        // Split at MTU/cache-line granularity so no MTU packet or cache line straddles rails,
        // alternating the odd quantum by (seq & 1) for exact 50/50 dual-rail CX-7 balance.
        if (padded >= 2 * align_bytes) {
            const units = padded / align_bytes;
            const rem = padded % align_bytes;
            const heavy_zero = (seq & 1) == 0;
            const units0 = if (heavy_zero) (units + 1) / 2 else units / 2;
            // Keep rail 0 strictly MTU-aligned so rail 1 always starts on an exact MTU boundary,
            // and place any sub-MTU tail `rem` on rail 1 (so max imbalance is strictly <= align_bytes).
            const len0 = units0 * align_bytes;
            lengths[0] = len0;
            offsets[0] = 0;
            lengths[1] = padded - len0;
            offsets[1] = len0;
            _ = rem;
        } else if (padded >= 2 * cache_line_bytes) {
            const cl = padded / cache_line_bytes;
            const heavy_zero = (seq & 1) == 0;
            const c0 = if (heavy_zero) (cl + 1) / 2 else cl / 2;
            const len0 = c0 * cache_line_bytes;
            lengths[0] = len0;
            offsets[0] = 0;
            lengths[1] = padded - len0;
            offsets[1] = len0;
        } else {
            // Small tail (< 256 B): carry all data on one alternating rail; the peer rail posts an inline flag.
            const r_active: usize = seq & 1;
            lengths[r_active] = padded;
            offsets[r_active] = 0;
            lengths[1 - r_active] = 0;
            offsets[1 - r_active] = padded;
        }
    } else {
        // Single healthy rail (native 1-rail or 2->1 failover): 100% of bytes on surviving rail.
        const r_only: usize = if ((clean_mask & 0b01) != 0) 0 else 1;
        lengths[r_only] = padded;
        offsets[r_only] = 0;
    }

    const base_local = l.sendAt(slot);
    const base_remote = l.recvAt(slot);
    for (0..max_rails) |r| {
        if ((clean_mask & (@as(u32, 1) << @intCast(r))) == 0) continue;
        var rp: RailPlan = .{
            .active = true,
            .rail = @intCast(r),
            .total_len = lengths[r],
            .flag_off = l.flagAt(slot, @intCast(r)),
        };
        // If we started dual-rail and failed over to a single surviving rail, post the failed
        // rail's flag as a shadow inline write on the surviving rail so an already-waiting GPU exits.
        if (!dual and (initial_mask & 0b11) == 0b11) {
            rp.shadow_flag_off = l.flagAt(slot, @intCast(1 - r));
        }
        var rem = lengths[r];
        var cur_off: u64 = offsets[r];
        var wi: u32 = 0;
        while (rem > 0) {
            if (wi >= max_wrs_per_rail) return error.WriteTooLarge;
            const seg: u32 = @min(rem, wr_cap_aligned);
            const lo = base_local + cur_off;
            const ro = base_remote + cur_off;
            if (lo + seg > l.send + ring_slots * l.slot_bytes or ro + seg > l.len) return error.OutOfRegion;
            rp.wrs[wi] = .{ .local_off = lo, .remote_off = ro, .len = seg };
            wi += 1;
            cur_off += seg;
            rem -= seg;
        }
        rp.wr_count = wi;
        plan.rails[r] = rp;
    }
    return plan;
}

// ---- 4. 30s %globaltimer Watchdog Logic & Failure Record Decoder ----

pub const WatchdogRecord = struct {
    valid: bool = false,
    seq: u32 = 0,
    seen: u32 = 0,
    rail: u32 = 0,
    why: WatchdogReason = .none,
    waited_us: u32 = 0,
    rail_mask: u32 = 0,
};

pub const WatchdogVerdict = enum { ok, keep_waiting, aborted, proxy_failed, timed_out };

/// Host-side model of `dmr_spin_until`'s `%globaltimer` watchdog decision (exact parity with `roce_direct_mr.cuh`).
pub fn evaluateWatchdog(
    t0_ns: u64,
    now_ns: u64,
    timeout_ns: u64,
    polls: u32,
    aborted: bool,
    proxy_failed: bool,
    satisfied: bool,
) WatchdogVerdict {
    if (satisfied) return .ok;
    if (aborted) return .aborted;
    if (proxy_failed) return .proxy_failed;
    const limit_ns = if (timeout_ns != 0) timeout_ns else default_watchdog_ns;
    const timed_out = (t0_ns != 0 and now_ns > t0_ns and (now_ns - t0_ns) >= limit_ns) or
        (t0_ns == 0 and polls >= (@as(u32, 1) << 28));
    return if (timed_out) .timed_out else .keep_waiting;
}

// ---- 5. Eligibility & Sliding-Window Schedule ----

fn rangesOverlap(a: u64, a_len: usize, b: u64, b_len: usize) bool {
    const a_end = std.math.add(u64, a, @as(u64, a_len)) catch return true;
    const b_end = std.math.add(u64, b, @as(u64, b_len)) catch return true;
    return a < b_end and b < a_end;
}

/// Eligibility check for Zero-SM Direct-MR RoCEv2 prefill AllGather:
/// - strictly `world == 2` (`world == 1` is always a no-op / ineligible)
/// - `bytes > small_max_bytes` (small decode stays on 1-shot `tp_roce`)
/// - no overlap between `s` and `peer_dst`, and no partial overlap with `self_dst` (exact in-place ok)
pub fn directMrEligible(
    world: u32,
    me: u32,
    small_max_bytes: usize,
    bytes: usize,
    s: DevicePtr,
    r: DevicePtr,
) bool {
    if (world != 2 or me >= 2) return false;
    if (bytes == 0 or bytes <= small_max_bytes) return false;
    const self_dst = std.math.add(u64, r, @as(u64, me) * @as(u64, bytes)) catch return false;
    const peer_dst = std.math.add(u64, r, @as(u64, 1 - me) * @as(u64, bytes)) catch return false;
    if (rangesOverlap(s, bytes, peer_dst, bytes)) return false;
    if (s != self_dst and rangesOverlap(s, bytes, self_dst, bytes)) return false;
    return true;
}

// ---- 6. Verbs & SHM Wires for DirectMrRing ----

pub const ConnectRecord = extern struct {
    magic: u32 = record_magic,
    n_rails: u32 = 0,
    region: u64 = 0,
    slot_bytes: u64 = 0,
    region_len: u64 = 0,
    rkey: [max_rails]u32 = @splat(0),
    lid: [max_rails]u32 = @splat(0),
    active_mtu: [max_rails]u32 = @splat(0),
    qpn: [max_rails]u32 = @splat(0),
    gid: [max_rails][16]u8 = @splat(@splat(0)),
};

const VerbsRail = struct {
    ctx: *abi.Context,
    pd: *abi.Pd,
    mr: *abi.Mr,
    arena_mr: ?*abi.Mr = null,
    cq: *abi.Cq,
    qp: *abi.Qp,
    gid_index: u8,
    gid: [16]u8,
    local_mtu: PathMtu,
    path_mtu: PathMtu,
    lid: u16,
    outstanding: u32 = 0,
    last_completed_seq: u32 = 0,
};

pub const DirectMrVerbsWire = struct {
    v: Verbs,
    rails: [max_rails]VerbsRail = undefined,
    n_rails: u32 = 0,
    traffic_class: u8,
    peer_region: u64 = 0,
    peer_rkey: [max_rails]u32 = @splat(0),
    local_arena_va: u64 = 0,
    local_arena_len: u64 = 0,
    peer_arena_va: u64 = 0,
    peer_arena_len: u64 = 0,
    peer_arena_rkey: [max_rails]u32 = @splat(0),
    peer_rail_map: [max_rails]u32 = .{ 0, 1 },
    layout: RingLayout,
    region: []u8,
    negotiated_mtu: PathMtu = .mtu_1024,
    health: RailHealth = RailHealth.init(0),

    pub fn open(specs: []const rv.HcaSpec, region: []u8, layout: RingLayout, traffic_class: u8) !DirectMrVerbsWire {
        if (specs.len == 0 or specs.len > max_rails) return error.NoHca;
        var w: DirectMrVerbsWire = .{
            .v = try Verbs.open(null),
            .traffic_class = traffic_class,
            .layout = layout,
            .region = region,
        };
        errdefer w.close();
        for (specs) |s| try w.openRail(s);
        w.health = RailHealth.init(w.n_rails);
        return w;
    }

    fn openRail(w: *DirectMrVerbsWire, s: rv.HcaSpec) !void {
        const api = w.v.api;
        const name = s.name[0..s.name_len];
        const ctx = try w.v.openDevice(name);
        errdefer _ = api.ibv_close_device(ctx);
        const port = try w.v.port(ctx, 1);
        if (port.state != abi.port_active) return error.NoHca;
        const local_mtu = PathMtu.fromEnum(port.active_mtu) catch return error.VerbsFailed;
        const gi = s.gid orelse detectIpv4RoceV2Gid(&w.v, ctx, name, port.gid_tbl_len) orelse return error.NoHca;
        const gid = try w.v.gid(ctx, 1, gi);
        const pd = api.ibv_alloc_pd(ctx) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_dealloc_pd(pd);
        const mr = api.ibv_reg_mr(pd, w.region.ptr, w.region.len, abi.access_local_write | abi.access_remote_write) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_dereg_mr(mr);
        const cq = api.ibv_create_cq(ctx, send_depth, null, null, 0) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_destroy_cq(cq);
        var init_attr: abi.QpInitAttr = .{
            .send_cq = cq,
            .recv_cq = cq,
            .cap = .{ .max_send_wr = send_depth, .max_recv_wr = 1, .max_send_sge = 1, .max_recv_sge = 1, .max_inline_data = 16 },
            .qp_type = abi.qpt_rc,
        };
        const qp = api.ibv_create_qp(pd, &init_attr) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_destroy_qp(qp);
        if (!rv.inlineFits(init_attr.cap)) return error.VerbsFailed;
        var a: abi.QpAttr = .{ .qp_state = abi.qps_init, .port_num = 1, .qp_access_flags = abi.access_remote_write };
        if (api.ibv_modify_qp(qp, &a, abi.mask.state | abi.mask.pkey_index | abi.mask.port | abi.mask.access_flags) != 0) return error.VerbsFailed;
        w.rails[w.n_rails] = .{
            .ctx = ctx,
            .pd = pd,
            .mr = mr,
            .cq = cq,
            .qp = qp,
            .gid_index = gi,
            .gid = gid.raw,
            .local_mtu = local_mtu,
            .path_mtu = local_mtu,
            .lid = port.lid,
        };
        w.n_rails += 1;
        log.info("[tensorfold] tp roce direct-mr: rail {s} GID {d} active_mtu={d}B", .{ name, gi, local_mtu.toBytes() });
    }

    pub fn close(w: *DirectMrVerbsWire) void {
        const api = w.v.api;
        for (w.rails[0..w.n_rails]) |*h| {
            if (h.arena_mr) |amr| {
                _ = api.ibv_dereg_mr(amr);
                h.arena_mr = null;
            }
            _ = api.ibv_destroy_qp(h.qp);
            _ = api.ibv_destroy_cq(h.cq);
            _ = api.ibv_dereg_mr(h.mr);
            _ = api.ibv_dealloc_pd(h.pd);
            _ = api.ibv_close_device(h.ctx);
        }
        w.n_rails = 0;
        w.v.close();
    }

    pub fn registerLocalArena(w: *DirectMrVerbsWire, bytes: []u8) ![max_rails]u32 {
        const api = w.v.api;
        var rkeys: [max_rails]u32 = @splat(0);
        var registered: usize = 0;
        errdefer {
            for (0..registered) |i| {
                if (w.rails[i].arena_mr) |amr| {
                    _ = api.ibv_dereg_mr(amr);
                    w.rails[i].arena_mr = null;
                }
            }
        }
        for (w.rails[0..w.n_rails], 0..) |*h, i| {
            const amr = api.ibv_reg_mr(h.pd, bytes.ptr, bytes.len, abi.access_local_write | abi.access_remote_write) orelse return error.VerbsFailed;
            h.arena_mr = amr;
            rkeys[i] = amr.rkey;
            registered += 1;
        }
        w.local_arena_va = @intFromPtr(bytes.ptr);
        w.local_arena_len = bytes.len;
        return rkeys;
    }

    pub fn unregisterLocalArena(w: *DirectMrVerbsWire) void {
        const api = w.v.api;
        for (w.rails[0..w.n_rails]) |*h| {
            if (h.arena_mr) |amr| {
                _ = api.ibv_dereg_mr(amr);
                h.arena_mr = null;
            }
        }
        w.local_arena_va = 0;
        w.local_arena_len = 0;
        w.peer_arena_va = 0;
        w.peer_arena_len = 0;
    }

    pub fn postArenaInfo(w: *DirectMrVerbsWire, va: u64, len: u64, rkeys: [max_rails]u32) !void {
        const mask = w.health.activeMask();
        if (mask == 0) return error.NoHealthyRail;
        const r: usize = if ((mask & 0b01) != 0) 0 else 1;
        const h = &w.rails[r];
        var hdr = [4]u32{
            @truncate(va),
            @truncate(va >> 32),
            @truncate(len),
            @truncate(len >> 32),
        };
        var keys = [2]u32{ rkeys[0], rkeys[1] };
        var ready: u32 = 1;
        var sge0: abi.Sge = .{ .addr = @intFromPtr(&hdr), .length = 16, .lkey = 0 };
        var sge1: abi.Sge = .{ .addr = @intFromPtr(&keys), .length = 8, .lkey = 0 };
        var sge2: abi.Sge = .{ .addr = @intFromPtr(&ready), .length = 4, .lkey = 0 };
        var wr2: abi.SendWr = .{
            .wr_id = (@as(u64, 1) << 63),
            .sg_list = @ptrCast(&sge2),
            .num_sge = 1,
            .opcode = abi.wr_rdma_write,
            .send_flags = abi.send_signaled | abi.send_inline,
            .remote_addr = w.peer_region + ctrl_off + 4 * w_arena_ready,
            .rkey = w.peer_rkey[r],
        };
        var wr1: abi.SendWr = .{
            .wr_id = (@as(u64, 1) << 63),
            .next = &wr2,
            .sg_list = @ptrCast(&sge1),
            .num_sge = 1,
            .opcode = abi.wr_rdma_write,
            .send_flags = abi.send_inline,
            .remote_addr = w.peer_region + ctrl_off + 4 * w_arena_rkey0,
            .rkey = w.peer_rkey[r],
        };
        var wr0: abi.SendWr = .{
            .wr_id = (@as(u64, 1) << 63),
            .next = &wr1,
            .sg_list = @ptrCast(&sge0),
            .num_sge = 1,
            .opcode = abi.wr_rdma_write,
            .send_flags = abi.send_inline,
            .remote_addr = w.peer_region + ctrl_off + 4 * w_arena_va_lo,
            .rkey = w.peer_rkey[r],
        };
        var bad: ?*abi.SendWr = null;
        if (h.ctx.ops.post_send(h.qp, &wr0, &bad) != 0) return error.PostFailed;
        h.outstanding += 1;
    }

    pub fn postRtr(w: *DirectMrVerbsWire, slot: u32, seq: u32, recv_off: u64, bytes: u32) !void {
        const mask = w.health.activeMask();
        if (mask == 0) return error.NoHealthyRail;
        const r: usize = if ((mask & 0b01) != 0) 0 else 1;
        const h = &w.rails[r];
        const base = w.peer_region + ctrl_off + 4 * (w_zc_rtr_base + @as(u64, slot) * w_zc_rtr_stride);
        var meta = [3]u32{ @truncate(recv_off), @truncate(recv_off >> 32), bytes };
        var seq_val = seq;
        var sge0: abi.Sge = .{ .addr = @intFromPtr(&meta), .length = 12, .lkey = 0 };
        var sge1: abi.Sge = .{ .addr = @intFromPtr(&seq_val), .length = 4, .lkey = 0 };
        var wr1: abi.SendWr = .{
            .wr_id = (@as(u64, 1) << 63) | seq,
            .sg_list = @ptrCast(&sge1),
            .num_sge = 1,
            .opcode = abi.wr_rdma_write,
            .send_flags = abi.send_signaled | abi.send_inline,
            .remote_addr = base + 12,
            .rkey = w.peer_rkey[r],
        };
        var wr0: abi.SendWr = .{
            .wr_id = (@as(u64, 1) << 63) | seq,
            .next = &wr1,
            .sg_list = @ptrCast(&sge0),
            .num_sge = 1,
            .opcode = abi.wr_rdma_write,
            .send_flags = abi.send_inline,
            .remote_addr = base,
            .rkey = w.peer_rkey[r],
        };
        var bad: ?*abi.SendWr = null;
        if (h.ctx.ops.post_send(h.qp, &wr0, &bad) != 0) return error.PostFailed;
        h.outstanding += 1;
    }

    /// Posts zero-copy dual-rail MTU-aligned RDMA WRITEs directly from local exchange arena to peer's exchange arena.
    pub fn postZeroCopy(w: *DirectMrVerbsWire, slot: u32, seq: u32, src_off: u64, peer_recv_off: u64, bytes: u32) !void {
        if (bytes == 0 or src_off + bytes > w.local_arena_len or peer_recv_off + bytes > w.peer_arena_len) {
            return error.Invalid;
        }
        const active_mask = w.health.activeMask();
        const initial_mask = w.health.initial_mask;
        if ((active_mask & 0b11) == 0) return error.NoHealthyRail;
        const align_b: u32 = @max(cache_line_bytes, w.negotiated_mtu.toBytes());
        const both = (active_mask & 0b11) == 0b11;
        var rail_off: [max_rails]u32 = .{ 0, 0 };
        var rail_len: [max_rails]u32 = .{ 0, 0 };
        var rail_shadow: [max_rails]?u64 = .{ null, null };
        if (both) {
            const half_raw = (bytes + 1) / 2;
            const half_down = (half_raw / align_b) * align_b;
            const half_up = std.mem.alignForward(u32, half_raw, align_b);
            const first = if ((seq & 1) == 0) @min(bytes, if (half_up > 0) half_up else bytes) else @min(bytes, half_down);
            rail_off[0] = 0;
            rail_len[0] = first;
            rail_off[1] = first;
            rail_len[1] = bytes - first;
        } else {
            const surv: usize = if ((active_mask & 0b01) != 0) 0 else 1;
            const failed: u32 = 1 - @as(u32, @intCast(surv));
            rail_off[surv] = 0;
            rail_len[surv] = bytes;
            if ((initial_mask & (@as(u32, 1) << @intCast(failed))) != 0) {
                rail_shadow[surv] = w.layout.flagAt(slot, failed);
            }
        }
        var seq_val = seq;
        for (0..w.n_rails) |r| {
            if ((active_mask & (@as(u32, 1) << @intCast(r))) == 0) continue;
            const h = &w.rails[r];
            const amr = h.arena_mr orelse return error.VerbsFailed;
            const peer_rk = w.peer_arena_rkey[w.peer_rail_map[r]];
            var data_sges: [max_zc_wrs_per_rail]abi.Sge = undefined;
            var data_wrs: [max_zc_wrs_per_rail]abi.SendWr = undefined;
            var wr_count: usize = 0;
            var rem: u32 = rail_len[r];
            var cur: u64 = rail_off[r];
            while (rem > 0) {
                if (wr_count >= max_zc_wrs_per_rail) return error.Invalid;
                const seg_len = @min(rem, guard.max_write);
                data_sges[wr_count] = .{
                    .addr = w.local_arena_va + src_off + cur,
                    .length = seg_len,
                    .lkey = amr.lkey,
                };
                data_wrs[wr_count] = .{
                    .wr_id = seq,
                    .sg_list = @ptrCast(&data_sges[wr_count]),
                    .num_sge = 1,
                    .opcode = abi.wr_rdma_write,
                    .send_flags = 0,
                    .remote_addr = w.peer_arena_va + peer_recv_off + cur,
                    .rkey = peer_rk,
                };
                wr_count += 1;
                cur += seg_len;
                rem -= seg_len;
            }
            var shadow_sge: abi.Sge = .{ .addr = @intFromPtr(&seq_val), .length = 4, .lkey = 0 };
            var shadow_wr: abi.SendWr = .{
                .wr_id = seq,
                .sg_list = @ptrCast(&shadow_sge),
                .num_sge = 1,
                .opcode = abi.wr_rdma_write,
                .send_flags = abi.send_signaled | abi.send_inline,
                .remote_addr = w.peer_region + (rail_shadow[r] orelse 0),
                .rkey = w.peer_rkey[r],
            };
            var flag_sge: abi.Sge = .{ .addr = @intFromPtr(&seq_val), .length = 4, .lkey = 0 };
            var flag_wr: abi.SendWr = .{
                .wr_id = seq,
                .next = if (rail_shadow[r] != null) &shadow_wr else null,
                .sg_list = @ptrCast(&flag_sge),
                .num_sge = 1,
                .opcode = abi.wr_rdma_write,
                .send_flags = (if (rail_shadow[r] == null) @as(c_uint, abi.send_signaled) else @as(c_uint, 0)) | abi.send_inline,
                .remote_addr = w.peer_region + w.layout.flagAt(slot, @intCast(r)),
                .rkey = w.peer_rkey[r],
            };
            for (0..wr_count) |wi| {
                data_wrs[wi].next = if (wi + 1 < wr_count) &data_wrs[wi + 1] else &flag_wr;
            }
            const head: *abi.SendWr = if (wr_count > 0) &data_wrs[0] else &flag_wr;
            var bad: ?*abi.SendWr = null;
            if (h.ctx.ops.post_send(h.qp, head, &bad) != 0) return error.PostFailed;
            h.outstanding += 1;
        }
    }

    pub fn record(w: *const DirectMrVerbsWire) ConnectRecord {
        var r: ConnectRecord = .{
            .n_rails = w.n_rails,
            .region = @intFromPtr(w.region.ptr),
            .slot_bytes = w.layout.slot_bytes,
            .region_len = w.layout.len,
        };
        for (w.rails[0..w.n_rails], 0..) |h, i| {
            r.rkey[i] = h.mr.rkey;
            r.lid[i] = h.lid;
            r.active_mtu[i] = @backingInt(h.local_mtu);
            r.qpn[i] = h.qp.qp_num;
            r.gid[i] = h.gid;
        }
        return r;
    }

    pub fn connect(w: *DirectMrVerbsWire, peer: ConnectRecord) !void {
        if (peer.magic != record_magic or peer.n_rails != w.n_rails or peer.slot_bytes != w.layout.slot_bytes or peer.region_len != w.layout.len) {
            return error.BadRecord;
        }
        const api = w.v.api;
        const m = abi.mask;
        w.peer_region = peer.region;
        var min_mtu: PathMtu = .mtu_4096;
        for (w.rails[0..w.n_rails], 0..) |*h, i| {
            var j: usize = i;
            var hits: u32 = 0;
            for (0..peer.n_rails) |cand| if (std.mem.eql(u8, h.gid[12..15], peer.gid[cand][12..15])) {
                j = cand;
                hits += 1;
            };
            if (hits > 1) j = i;
            const peer_mtu = PathMtu.fromEnum(@intCast(peer.active_mtu[j])) catch return error.BadRecord;
            const negotiated = PathMtu.negotiate(h.local_mtu, peer_mtu);
            h.path_mtu = negotiated;
            min_mtu = PathMtu.negotiate(min_mtu, negotiated);
            w.peer_rkey[i] = peer.rkey[j];
            w.peer_rail_map[i] = @intCast(j);
            var rtr: abi.QpAttr = .{
                .qp_state = abi.qps_rtr,
                .path_mtu = @intCast(@backingInt(negotiated)),
                .dest_qp_num = peer.qpn[j],
                .rq_psn = 0,
                .max_dest_rd_atomic = 1,
                .min_rnr_timer = 12,
            };
            rtr.ah_attr = .{
                .grh = .{ .dgid = .{ .raw = peer.gid[j] }, .sgid_index = h.gid_index, .hop_limit = 64, .traffic_class = w.traffic_class },
                .dlid = @intCast(peer.lid[j]),
                .is_global = 1,
                .port_num = 1,
            };
            if (api.ibv_modify_qp(h.qp, &rtr, m.state | m.av | m.path_mtu | m.dest_qpn | m.rq_psn | m.max_dest_rd_atomic | m.min_rnr_timer) != 0) return error.VerbsFailed;
            var rts: abi.QpAttr = .{
                .qp_state = abi.qps_rts,
                .timeout = 14,
                .retry_cnt = 7,
                .rnr_retry = 7,
                .sq_psn = 0,
                .max_rd_atomic = 1,
            };
            if (api.ibv_modify_qp(h.qp, &rts, m.state | m.timeout | m.retry_cnt | m.rnr_retry | m.sq_psn | m.max_qp_rd_atomic) != 0) return error.VerbsFailed;
        }
        w.negotiated_mtu = min_mtu;
    }

    pub fn halt(w: *DirectMrVerbsWire) void {
        for (w.rails[0..w.n_rails]) |h| {
            var a: abi.QpAttr = .{ .qp_state = abi.qps_err };
            _ = w.v.api.ibv_modify_qp(h.qp, &a, abi.mask.state);
        }
    }

    /// Posts one dual-rail MTU-aligned slot write (chained WRs <= 1 MiB + inline seq flag per rail).
    pub fn postSlot(w: *DirectMrVerbsWire, slot: u32, seq: u32, padded: u32) !void {
        const plan = try planDualRailStripes(w.layout, w.health.activeMask(), w.health.initial_mask, w.negotiated_mtu, slot, seq, padded, guard.max_write);
        var seq_val = seq;
        for (plan.rails) |rp| {
            if (!rp.active) continue;
            const h = &w.rails[rp.rail];
            var data_sges: [max_wrs_per_rail]abi.Sge = undefined;
            var data_wrs: [max_wrs_per_rail]abi.SendWr = undefined;
            var shadow_sge: abi.Sge = .{ .addr = @intFromPtr(&seq_val), .length = 4, .lkey = 0 };
            var shadow_wr: abi.SendWr = .{
                .wr_id = seq,
                .sg_list = @ptrCast(&shadow_sge),
                .num_sge = 1,
                .opcode = abi.wr_rdma_write,
                .send_flags = abi.send_signaled | abi.send_inline,
                .remote_addr = w.peer_region + (rp.shadow_flag_off orelse 0),
                .rkey = w.peer_rkey[rp.rail],
            };
            var flag_sge: abi.Sge = .{ .addr = @intFromPtr(&seq_val), .length = 4, .lkey = 0 };
            var flag_wr: abi.SendWr = .{
                .wr_id = seq,
                .next = if (rp.shadow_flag_off != null) &shadow_wr else null,
                .sg_list = @ptrCast(&flag_sge),
                .num_sge = 1,
                .opcode = abi.wr_rdma_write,
                .send_flags = (if (rp.shadow_flag_off == null) @as(c_uint, abi.send_signaled) else @as(c_uint, 0)) | abi.send_inline,
                .remote_addr = w.peer_region + rp.flag_off,
                .rkey = w.peer_rkey[rp.rail],
            };
            for (0..rp.wr_count) |wi| {
                const wr_info = rp.wrs[wi];
                data_sges[wi] = .{
                    .addr = @intFromPtr(w.region.ptr) + wr_info.local_off,
                    .length = wr_info.len,
                    .lkey = h.mr.lkey,
                };
                data_wrs[wi] = .{
                    .wr_id = seq,
                    .next = if (wi + 1 < rp.wr_count) &data_wrs[wi + 1] else &flag_wr,
                    .sg_list = @ptrCast(&data_sges[wi]),
                    .num_sge = 1,
                    .opcode = abi.wr_rdma_write,
                    .send_flags = 0,
                    .remote_addr = w.peer_region + wr_info.remote_off,
                    .rkey = w.peer_rkey[rp.rail],
                };
            }
            const head: *abi.SendWr = if (rp.wr_count > 0) &data_wrs[0] else &flag_wr;
            var bad: ?*abi.SendWr = null;
            if (h.ctx.ops.post_send(h.qp, head, &bad) != 0) return error.PostFailed;
            h.outstanding += 1;
        }
    }

    /// Posts a 4-byte inline credit ACK to the peer's `ctrl[w_peer_ack]` on the first healthy rail.
    pub fn postAck(w: *DirectMrVerbsWire, consumed_seq: u32) !void {
        const mask = w.health.activeMask();
        if (mask == 0) return error.NoHealthyRail;
        const r: usize = if ((mask & 0b01) != 0) 0 else 1;
        const h = &w.rails[r];
        var val = consumed_seq;
        var sge: abi.Sge = .{ .addr = @intFromPtr(&val), .length = 4, .lkey = 0 };
        var wr: abi.SendWr = .{
            .wr_id = (@as(u64, 1) << 63) | consumed_seq,
            .sg_list = @ptrCast(&sge),
            .num_sge = 1,
            .opcode = abi.wr_rdma_write,
            .send_flags = abi.send_signaled | abi.send_inline,
            .remote_addr = w.peer_region + ctrl_off + 4 * w_peer_ack,
            .rkey = w.peer_rkey[r],
        };
        var bad: ?*abi.SendWr = null;
        if (h.ctx.ops.post_send(h.qp, &wr, &bad) != 0) return error.PostFailed;
        h.outstanding += 1;
    }

    /// Reaps completions across active rails; returns minimum completed data seq across healthy rails.
    pub fn reap(w: *DirectMrVerbsWire) !u32 {
        const mask = w.health.activeMask();
        if (mask == 0) return error.NoHealthyRail;
        var min_done: u32 = std.math.maxInt(u32);
        var any = false;
        for (0..w.n_rails) |r| {
            if ((mask & (@as(u32, 1) << @intCast(r))) == 0) continue;
            any = true;
            const h = &w.rails[r];
            var wc: [32]abi.Wc = undefined;
            const n = h.ctx.ops.poll_cq(h.cq, 32, &wc);
            if (n < 0) return error.Completion;
            for (wc[0..@intCast(n)]) |c| {
                if (c.status != abi.wc_success) return error.Completion;
                h.outstanding -|= 1;
                if ((c.wr_id & (@as(u64, 1) << 63)) == 0) {
                    const s: u32 = @truncate(c.wr_id);
                    if (@as(i32, @bitCast(s -% h.last_completed_seq)) > 0) h.last_completed_seq = s;
                }
            }
            if (@as(i32, @bitCast(h.last_completed_seq -% min_done)) < 0 or min_done == std.math.maxInt(u32)) {
                min_done = h.last_completed_seq;
            }
        }
        return if (any and min_done != std.math.maxInt(u32)) min_done else 0;
    }
};

fn sharedPairPortable(b: *Bootstrap, len: usize) ![]align(page) u8 {
    if (builtin.os.tag == .linux) return shm.sharedPair(b, len);
    var name: [96]u8 = undefined;
    var name_len: u8 = 0;
    var fd: std.c.fd_t = -1;
    defer if (fd >= 0) {
        _ = std.c.close(fd);
    };
    if (b.rank == 0) blk: {
        const s = std.fmt.bufPrint(&name, "/tmp/tf-tp-dmr-{d}-{x}", .{ std.c.getpid(), sock.nowNs() }) catch break :blk;
        name[s.len] = 0;
        fd = std.c.open(name[0..s.len :0], .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true }, @as(std.c.mode_t, 0o600));
        if (fd >= 0 and std.c.ftruncate(fd, @intCast(2 * len)) == 0) name_len = @intCast(s.len);
    }
    try b.broadcast(std.mem.asBytes(&name_len), std.mem.asBytes(&name_len));
    if (name_len == 0) return error.SharedMemoryUnavailable;
    try b.broadcast(name[0..name_len], name[0..name_len]);
    name[name_len] = 0;
    if (b.rank != 0) {
        fd = std.c.open(name[0..name_len :0], .{ .ACCMODE = .RDWR, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.SharedMemoryUnavailable;
    }
    const m = try posix.mmap(null, 2 * len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0);
    try b.agree("mapped", "Direct-MR shm wire");
    if (b.rank == 0) _ = std.c.unlink(name[0..name_len :0]);
    return m;
}

fn detectIpv4RoceV2Gid(v: *const Verbs, ctx: *abi.Context, name: []const u8, table: c_int) ?u8 {
    var i: u32 = 0;
    while (i < @min(@as(u32, @intCast(@max(table, 0))), 255)) : (i += 1) {
        const g = v.gid(ctx, 1, i) catch continue;
        if (!rv.ipv4Mapped(g.raw)) continue;
        var path: [256]u8 = undefined;
        const p = std.fmt.bufPrintSentinel(&path, "/sys/class/infiniband/{s}/ports/1/gid_attrs/types/{d}", .{ name, i }, 0) catch continue;
        const fd = std.c.open(p, .{ .ACCMODE = .RDONLY });
        if (fd >= 0) {
            defer _ = std.c.close(fd);
            var buf: [32]u8 = undefined;
            const n = std.c.read(fd, &buf, buf.len);
            if (n > 0 and std.mem.startsWith(u8, buf[0..@intCast(n)], "RoCE v2")) return @intCast(i);
        } else if (v.gidType(ctx, 1, i)) |t| {
            if (t == 2) return @intCast(i);
        }
    }
    return null;
}

/// Optional observer for SHM unit tests to verify every posted dual-rail stripe plan.
pub const DirectMrTap = struct {
    ctx: *anyopaque,
    on_post: *const fn (ctx: *anyopaque, slot: u32, seq: u32, plan: *const StripePlan) void,
};

pub const DirectMrShmWire = struct {
    local: []u8,
    peer: []u8,
    layout: RingLayout,
    mtu: PathMtu = .mtu_4096,
    health: RailHealth,
    last_tx_seq: u32 = 0,
    tap: ?*DirectMrTap = null,

    pub fn postSlot(w: *DirectMrShmWire, slot: u32, seq: u32, padded: u32) !void {
        const plan = try planDualRailStripes(w.layout, w.health.activeMask(), w.health.initial_mask, w.mtu, slot, seq, padded, guard.max_write);
        if (w.tap) |t| t.on_post(t.ctx, slot, seq, &plan);
        for (plan.rails) |rp| {
            if (!rp.active) continue;
            for (rp.wrs[0..rp.wr_count]) |seg| {
                @memcpy(w.peer[@intCast(seg.remote_off)..][0..seg.len], w.local[@intCast(seg.local_off)..][0..seg.len]);
            }
            const flag: *std.atomic.Value(u32) = @ptrCast(@alignCast(w.peer[@intCast(rp.flag_off)..].ptr));
            flag.store(seq, .release);
            if (rp.shadow_flag_off) |sf| {
                const sflag: *std.atomic.Value(u32) = @ptrCast(@alignCast(w.peer[@intCast(sf)..].ptr));
                sflag.store(seq, .release);
            }
        }
        w.last_tx_seq = seq;
    }

    pub fn postAck(w: *DirectMrShmWire, consumed_seq: u32) !void {
        if (w.health.activeMask() == 0) return error.NoHealthyRail;
        const ack_word: *std.atomic.Value(u32) = @ptrCast(@alignCast(w.peer[ctrl_off + 4 * w_peer_ack ..].ptr));
        ack_word.store(consumed_seq, .release);
    }

    pub fn reap(w: *DirectMrShmWire) !u32 {
        if (w.health.activeMask() == 0) return error.NoHealthyRail;
        return w.last_tx_seq;
    }
};

const Wire = union(enum) {
    verbs: DirectMrVerbsWire,
    shm: DirectMrShmWire,

    fn postSlot(w: *Wire, slot: u32, seq: u32, padded: u32) !void {
        switch (w.*) {
            .verbs => |*v| try v.postSlot(slot, seq, padded),
            .shm => |*s| try s.postSlot(slot, seq, padded),
        }
    }

    fn postAck(w: *Wire, consumed_seq: u32) !void {
        switch (w.*) {
            .verbs => |*v| try v.postAck(consumed_seq),
            .shm => |*s| try s.postAck(consumed_seq),
        }
    }

    fn postArenaInfo(w: *Wire, va: u64, len: u64, rkeys: [max_rails]u32) !void {
        switch (w.*) {
            .verbs => |*v| try v.postArenaInfo(va, len, rkeys),
            .shm => {},
        }
    }

    fn postRtr(w: *Wire, slot: u32, seq: u32, recv_off: u64, bytes: u32) !void {
        switch (w.*) {
            .verbs => |*v| try v.postRtr(slot, seq, recv_off, bytes),
            .shm => {},
        }
    }

    fn postZeroCopy(w: *Wire, slot: u32, seq: u32, src_off: u64, peer_recv_off: u64, bytes: u32) !void {
        switch (w.*) {
            .verbs => |*v| try v.postZeroCopy(slot, seq, src_off, peer_recv_off, bytes),
            .shm => {},
        }
    }

    fn reap(w: *Wire) !u32 {
        return switch (w.*) {
            .verbs => |*v| v.reap(),
            .shm => |*s| s.reap(),
        };
    }

    fn activeMask(w: *const Wire) u32 {
        return switch (w.*) {
            .verbs => |*v| v.health.activeMask(),
            .shm => |*s| s.health.activeMask(),
        };
    }

    fn negotiatedMtu(w: *const Wire) PathMtu {
        return switch (w.*) {
            .verbs => |v| v.negotiated_mtu,
            .shm => |s| s.mtu,
        };
    }

    fn halt(w: *Wire) void {
        switch (w.*) {
            .verbs => |*v| v.halt(),
            .shm => {},
        }
    }

    fn close(w: *Wire) void {
        switch (w.*) {
            .verbs => |*v| v.close(),
            .shm => {},
        }
    }
};

// ---- 7. DirectMrRing Transport (Zero-SM Sliding-Window Copy Engine + Non-Blocking Proxy) ----

pub const Options = struct {
    wire: enum { verbs, shm } = .verbs,
    hcas: []const rv.HcaSpec = &.{},
    traffic_class: u8 = 0,
    device: cuda.abi.Device = 0,
    slot_bytes: usize = default_slot_bytes,
    watchdog_ns: u64 = default_watchdog_ns,
    shm_rails: u32 = 2,
    shm_mtu: PathMtu = .mtu_4096,
    tap: ?*DirectMrTap = null,
};

pub const DirectMrRing = struct {
    me: u32,
    layout: RingLayout,
    watchdog_ns: u64,
    region: DirectMrRegion,
    wire: Wire,
    // Device state (null in host-only tests)
    d: ?*const cuda.Driver = null,
    state: ?cuda.DeviceBuffer = null,
    module: ?cuda.Module = null,
    f_doorbell: ?cuda.Function = null,
    f_zc_doorbell: ?cuda.Function = null,
    f_wait: ?cuda.Function = null,
    f_zc_wait: ?cuda.Function = null,
    f_release: ?cuda.Function = null,
    // Concurrent CE self-shard copy stream (overlaps local self_dst copy with dual-rail CX-7 RDMA flight)
    self_stream: ?cuda.Stream = null,
    ev_start: ?cuda.Event = null,
    ev_done: ?cuda.Event = null,
    // Zero-copy Direct-MR exchange arena state (registered once in Runner.bind, 0 staging copies!)
    arena_ready: std.atomic.Value(bool) = .init(false),
    arena_tx_req: std.atomic.Value(u32) = .init(0),
    arena_tx_done: std.atomic.Value(u32) = .init(0),
    local_arena_dev_ptr: u64 = 0,
    local_arena_va: u64 = 0,
    local_arena_len: u64 = 0,
    local_arena_rkeys: [max_rails]u32 = @splat(0),
    // Non-blocking proxy thread state
    thread: ?std.Thread = null,
    running: std.atomic.Value(bool) = .init(false),
    aborted: std.atomic.Value(bool) = .init(false),
    next_seq: u32 = 0,
    last_rtr_sent: u32 = 0,
    last_posted: u32 = 0,
    last_acked: u32 = 0,
    peer_zc_seq: u32 = 0,
    err_buf: [160]u8 = undefined,
    err_len: usize = 0,

    pub fn init(d: ?*const cuda.Driver, b: *Bootstrap, image: []const u8, o: Options) !*DirectMrRing {
        if (b.world != 2) return error.Unsupported;
        const clamped_slot = std.mem.alignForward(usize, @min(@max(o.slot_bytes, min_slot_bytes), max_slot_bytes), 4096);
        const layout = RingLayout.of(clamped_slot);
        const r = try std.heap.page_allocator.create(DirectMrRing);
        errdefer std.heap.page_allocator.destroy(r);
        r.* = .{
            .me = b.rank,
            .layout = layout,
            .watchdog_ns = if (o.watchdog_ns != 0) o.watchdog_ns else default_watchdog_ns,
            .region = undefined,
            .wire = undefined,
        };
        const ok = r.openWire(d, b, o, layout) catch |e| blk: {
            log.warn("[tensorfold] tp roce direct-mr: rank {d} setup failed: {t}", .{ b.rank, e });
            break :blk false;
        };
        if (!try agreeBoth(b, ok)) {
            if (ok) r.closeWire();
            return error.RoceUnavailable;
        }
        errdefer r.closeWire();

        const connected = r.connectWire(b) catch |e| blk: {
            log.warn("[tensorfold] tp roce direct-mr: rank {d} connect failed: {t}", .{ b.rank, e });
            break :blk false;
        };
        if (!try agreeBoth(b, connected)) return error.RoceUnavailable;

        if (d) |drv| {
            const dev_ok = r.openDevice(drv, image) catch |e| blk: {
                log.warn("[tensorfold] tp roce direct-mr: rank {d} device setup failed: {t}", .{ b.rank, e });
                break :blk false;
            };
            if (!try agreeBoth(b, dev_ok)) {
                if (dev_ok) r.closeDevice();
                return error.RoceUnavailable;
            }
        }
        r.word(w_active_mask).store(r.wire.activeMask(), .release);
        r.running.store(true, .release);
        r.thread = try std.Thread.spawn(.{}, proxyLoop, .{r});
        try b.agree("dmr-proxy", "Direct-MR RoCE proxy start");
        if (b.rank == 0) {
            log.info("[tensorfold] tp roce direct-mr: active (alloc={t}, slot={d} KiB x {d}, rails_mask=0x{x}, path_mtu={d} B, watchdog={d} ms)", .{
                r.region.kind,
                r.layout.slot_bytes / 1024,
                ring_slots,
                r.wire.activeMask(),
                r.wire.negotiatedMtu().toBytes(),
                r.watchdog_ns / std.time.ns_per_ms,
            });
        }
        return r;
    }

    fn agreeBoth(b: *Bootstrap, ok: bool) !bool {
        var blobs: [2][]const u8 = undefined;
        var buf: [2]u8 = undefined;
        const all = try b.allGather(&.{@intFromBool(ok)}, &buf, &blobs);
        return all[0][0] == 1 and all[1][0] == 1;
    }

    fn openWire(r: *DirectMrRing, d: ?*const cuda.Driver, b: *Bootstrap, o: Options, layout: RingLayout) !bool {
        switch (o.wire) {
            .verbs => {
                r.region = try DirectMrRegion.allocHostNumaOrFallback(d, o.device, layout.len, null);
                errdefer r.region.deinit();
                r.wire = .{ .verbs = try DirectMrVerbsWire.open(o.hcas, r.region.bytes[0..layout.len], layout, o.traffic_class) };
            },
            .shm => {
                const mapping = try sharedPairPortable(b, layout.len);
                const local: []align(page) u8 = @alignCast(mapping[r.me * layout.len ..][0..layout.len]);
                const peer = mapping[(1 - r.me) * layout.len ..][0..layout.len];
                r.region = .{ .kind = .shm_test, .bytes = local, .mapping = mapping };
                r.wire = .{ .shm = .{ .local = local, .peer = peer, .layout = layout, .mtu = o.shm_mtu, .health = RailHealth.init(o.shm_rails), .tap = o.tap } };
            },
        }
        return true;
    }

    fn connectWire(r: *DirectMrRing, b: *Bootstrap) !bool {
        switch (r.wire) {
            .shm => return true,
            .verbs => |*v| {
                const mine = v.record();
                var blobs: [2][]const u8 = undefined;
                var buf: [2 * @sizeOf(ConnectRecord)]u8 = undefined;
                const all = try b.allGather(std.mem.asBytes(&mine), &buf, &blobs);
                var peer: ConnectRecord = undefined;
                if (all[1 - r.me].len != @sizeOf(ConnectRecord)) return error.BadRecord;
                @memcpy(std.mem.asBytes(&peer), all[1 - r.me]);
                try v.connect(peer);
                return true;
            },
        }
    }

    fn openDevice(r: *DirectMrRing, d: *const cuda.Driver, image: []const u8) !bool {
        if (image.len == 0) return error.NoKernel;
        r.d = d;
        r.state = try cuda.DeviceBuffer.alloc(d, 16);
        errdefer {
            if (r.state) |*s| s.free();
            r.state = null;
        }
        try r.state.?.fill8(0, null);
        r.module = try cuda.Module.load(d, image);
        errdefer {
            if (r.module) |*m| m.unload();
            r.module = null;
        }
        _ = try r.module.?.function("tp_roce_direct_mr_abi");
        r.f_doorbell = try r.module.?.function("tp_roce_dmr_doorbell");
        r.f_zc_doorbell = r.module.?.function("tp_roce_dmr_zc_doorbell") catch null;
        r.f_wait = try r.module.?.function("tp_roce_dmr_wait");
        r.f_zc_wait = r.module.?.function("tp_roce_dmr_wait_zc") catch null;
        r.f_release = try r.module.?.function("tp_roce_dmr_release");
        r.self_stream = cuda.Stream.init(d, true) catch null;
        if (r.self_stream != null) {
            r.ev_start = cuda.Event.init(d, false) catch null;
            r.ev_done = cuda.Event.init(d, false) catch null;
            if (r.ev_start == null or r.ev_done == null) {
                if (r.ev_done) |*e| e.deinit();
                if (r.ev_start) |*e| e.deinit();
                r.self_stream.?.deinit();
                r.ev_done = null;
                r.ev_start = null;
                r.self_stream = null;
            }
        }
        return true;
    }

    fn closeDevice(r: *DirectMrRing) void {
        if (r.ev_done) |*e| e.deinit();
        if (r.ev_start) |*e| e.deinit();
        if (r.self_stream) |*s| s.deinit();
        r.ev_done = null;
        r.ev_start = null;
        r.self_stream = null;
        if (r.module) |*m| m.unload();
        if (r.state) |*s| s.free();
        r.module = null;
        r.state = null;
        r.f_doorbell = null;
        r.f_zc_doorbell = null;
        r.f_wait = null;
        r.f_zc_wait = null;
        r.f_release = null;
    }

    /// Registers a coherent HOST_NUMA exchange arena for zero-copy dual-rail CX-7 RDMA AllGather.
    /// Exchanges (va, len, rkey[0..1]) with peer over the existing connected RoCEv2 control page.
    pub fn registerArena(r: *DirectMrRing, bytes: []u8, dev_ptr: DevicePtr) !void {
        if (r.wire != .verbs or bytes.len == 0 or dev_ptr == 0) return error.Unsupported;
        if (r.f_zc_doorbell == null or r.f_zc_wait == null) return error.Unsupported;
        const rkeys = try r.wire.verbs.registerLocalArena(bytes);
        errdefer r.wire.verbs.unregisterLocalArena();
        r.local_arena_dev_ptr = dev_ptr;
        r.local_arena_va = @intFromPtr(bytes.ptr);
        r.local_arena_len = bytes.len;
        r.local_arena_rkeys = rkeys;
        r.arena_tx_done.store(0, .release);
        r.arena_tx_req.store(1, .release);
        const deadline = sock.nowNs() + 5 * std.time.ns_per_s;
        while (true) {
            if (r.failed()) return error.BackendFailed;
            if (r.arena_tx_done.load(.acquire) != 0 and r.word(w_arena_ready).load(.acquire) == 1) break;
            if (sock.nowNs() >= deadline) return error.Timeout;
            sock.sleepNs(100 * std.time.ns_per_us);
        }
        const pva_lo: u64 = r.word(w_arena_va_lo).load(.acquire);
        const pva_hi: u64 = r.word(w_arena_va_hi).load(.acquire);
        const plen_lo: u64 = r.word(w_arena_len_lo).load(.acquire);
        const plen_hi: u64 = r.word(w_arena_len_hi).load(.acquire);
        r.wire.verbs.peer_arena_va = pva_lo | (pva_hi << 32);
        r.wire.verbs.peer_arena_len = plen_lo | (plen_hi << 32);
        r.wire.verbs.peer_arena_rkey[0] = r.word(w_arena_rkey0).load(.acquire);
        r.wire.verbs.peer_arena_rkey[1] = r.word(w_arena_rkey1).load(.acquire);
        if (r.wire.verbs.peer_arena_va == 0 or r.wire.verbs.peer_arena_len == 0) return error.BadRecord;
        r.arena_ready.store(true, .release);
        if (r.me == 0) {
            log.info("[tensorfold] tp roce direct-mr: zero-copy exchange arena active ({d:.1} MiB registered on {d} rails, 0 staging copies)", .{
                @as(f64, @floatFromInt(bytes.len)) / (1024.0 * 1024.0),
                r.wire.verbs.n_rails,
            });
        }
    }

    pub fn unregisterArena(r: *DirectMrRing) void {
        r.arena_ready.store(false, .release);
        if (r.wire == .verbs) r.wire.verbs.unregisterLocalArena();
        r.local_arena_dev_ptr = 0;
        r.local_arena_va = 0;
        r.local_arena_len = 0;
    }

    pub fn arenaCovers(r: *const DirectMrRing, src: DevicePtr, peer_dst: DevicePtr, bytes: usize) bool {
        if (!r.arena_ready.load(.acquire) or bytes == 0 or bytes > max_zc_wrs_per_rail * guard.max_write) return false;
        const base = r.local_arena_dev_ptr;
        const len = r.local_arena_len;
        if (base == 0 or len == 0) return false;
        if (src < base or peer_dst < base) return false;
        const src_off = src - base;
        const dst_off = peer_dst - base;
        return src_off + bytes <= len and dst_off + bytes <= len;
    }

    fn closeWire(r: *DirectMrRing) void {
        r.wire.close();
        r.region.deinit();
    }

    pub fn deinit(r: *DirectMrRing) void {
        r.word(w_abort).store(1, .release);
        r.running.store(false, .release);
        if (r.thread) |t| t.join();
        if (r.d) |d| _ = d.api.cuCtxSynchronize();
        r.wire.halt();
        r.closeDevice();
        r.closeWire();
        std.heap.page_allocator.destroy(r);
    }

    pub fn word(r: *const DirectMrRing, idx: usize) *std.atomic.Value(u32) {
        return @ptrCast(@alignCast(r.region.bytes[ctrl_off + 4 * idx ..].ptr));
    }

    pub fn flagWord(r: *const DirectMrRing, slot: u32, rail: u32) *std.atomic.Value(u32) {
        return @ptrCast(@alignCast(r.region.bytes[@intCast(r.layout.flagAt(slot, rail))..].ptr));
    }

    pub fn failed(r: *const DirectMrRing) bool {
        if (r.aborted.load(.acquire) or r.word(w_abort).load(.acquire) != 0) return true;
        return r.word(w_proxy_failed).load(.acquire) != 0 or r.word(w_failed).load(.acquire) != 0;
    }

    pub fn failRecord(r: *const DirectMrRing) WatchdogRecord {
        return .{
            .valid = r.word(w_failed).load(.acquire) != 0,
            .seq = r.word(w_failed + 1).load(.acquire),
            .seen = r.word(w_failed + 2).load(.acquire),
            .rail = r.word(w_failed + 3).load(.acquire),
            .why = @fromBackingInt(@intCast(r.word(w_failed + 4).load(.acquire))),
            .waited_us = r.word(w_failed + 5).load(.acquire),
            .rail_mask = r.word(w_failed + 6).load(.acquire),
        };
    }

    pub fn abort(r: *DirectMrRing) void {
        r.aborted.store(true, .release);
        r.word(w_abort).store(1, .release);
        r.wire.halt();
    }

    pub fn check(r: *const DirectMrRing) Error!void {
        const rec = r.failRecord();
        if (rec.valid) {
            const sl: u32 = rec.seq & @as(u32, ring_slots - 1);
            const rtr_seq = r.word(w_zc_rtr_base + @as(usize, sl) * w_zc_rtr_stride + 3).load(.acquire);
            const req_mode = r.word(w_zc_req_base + @as(usize, sl) * w_zc_req_stride + 5).load(.acquire);
            log.warn("tp roce direct-mr: rank {d} wait failed seq={d} seen={d} rail={d} why={t} waited={d}us mask=0x{x} door={d} rtr_sent={d} posted={d} tx_done={d} mode={d} rtr_seq={d} f0={d} f1={d}", .{
                r.me,
                rec.seq,
                rec.seen,
                rec.rail,
                rec.why,
                rec.waited_us,
                rec.rail_mask,
                r.word(w_doorbell).load(.acquire),
                r.last_rtr_sent,
                r.last_posted,
                r.word(w_tx_done).load(.acquire),
                req_mode,
                rtr_seq,
                r.flagWord(sl, 0).load(.acquire),
                r.flagWord(sl, 1).load(.acquire),
            });
            return switch (rec.why) {
                .aborted => error.Aborted,
                .timeout => error.Timeout,
                .proxy_failed, .no_rail => error.BackendFailed,
                else => error.PeerFailed,
            };
        }
        if (r.word(w_proxy_failed).load(.acquire) != 0) return error.BackendFailed;
        if (r.aborted.load(.acquire) or r.word(w_abort).load(.acquire) != 0) return error.Aborted;
    }

    fn failProxy(r: *DirectMrRing, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&r.err_buf, fmt, args) catch "direct-mr proxy failure";
        r.err_len = s.len;
        log.err("[tensorfold] tp roce direct-mr proxy: {s}", .{s});
        r.word(w_proxy_failed).store(1, .release);
        r.word(w_abort).store(1, .release);
        r.wire.halt();
    }

    /// Non-blocking state machine:
    /// 1. Reap TX completions -> publish `w_tx_done` (unlocks local send ring slot reuse).
    /// 2. Check `w_consumed` -> send 4B inline credit ACK to peer's `w_peer_ack` (never blocked by TX credits!).
    /// 3. Check `w_doorbell` + `w_peer_ack` -> post dual-rail MTU-aligned RDMA writes when credit permits.
    fn proxyLoop(r: *DirectMrRing) void {
        var idle: u64 = 0;
        while (r.running.load(.monotonic)) {
            if (r.word(w_abort).load(.monotonic) != 0) return;
            var progressed = false;

            // 0. One-time zero-copy exchange arena MR handshake (owned strictly by proxy thread).
            if (r.arena_tx_req.load(.acquire) == 1) {
                r.wire.postArenaInfo(r.local_arena_va, r.local_arena_len, r.local_arena_rkeys) catch |e| return r.failProxy("arena info: {t}", .{e});
                r.arena_tx_req.store(0, .release);
                r.arena_tx_done.store(1, .release);
                progressed = true;
            }

            // 1. Reap TX completions on active rails and publish w_tx_done.
            const tx_done = r.wire.reap() catch |e| return r.failProxy("reap: {t}", .{e});
            const prev_tx = r.word(w_tx_done).load(.monotonic);
            if (@as(i32, @bitCast(tx_done -% prev_tx)) > 0) {
                r.word(w_tx_done).store(tx_done, .release);
                progressed = true;
            }

            // 2. Always forward local slot consumption credits to peer so neither side can deadlock.
            const consumed = r.word(w_consumed).load(.acquire);
            if (consumed != r.last_acked) {
                r.wire.postAck(consumed) catch |e| return r.failProxy("ack {d}: {t}", .{ consumed, e });
                r.last_acked = consumed;
                progressed = true;
            }

            // 3a. Forward inline RTR credits immediately for any newly doorbelled zero-copy seq (never blocks!).
            const door = r.word(w_doorbell).load(.acquire);
            while (r.last_rtr_sent != door) {
                const s_seq = r.last_rtr_sent +% 1;
                const s_slot: u32 = s_seq & @as(u32, ring_slots - 1);
                const req_base = w_zc_req_base + @as(usize, s_slot) * w_zc_req_stride;
                const mode = r.word(req_base + 5).load(.acquire);
                if (mode == 1) {
                    const r_lo: u64 = r.word(req_base + 2).load(.acquire);
                    const r_hi: u64 = r.word(req_base + 3).load(.acquire);
                    const r_bytes = r.word(req_base + 4).load(.acquire);
                    r.wire.postRtr(s_slot, s_seq, r_lo | (r_hi << 32), r_bytes) catch |e| return r.failProxy("rtr seq {d}: {t}", .{ s_seq, e });
                }
                r.last_rtr_sent = s_seq;
                progressed = true;
            }

            // 3b. Post next doorbell seq (zero-copy once peer RTR arrived, or staging ring once peer credit permits).
            if (door != r.last_posted) {
                const next = r.last_posted +% 1;
                const slot: u32 = next & @as(u32, ring_slots - 1);
                const req_base = w_zc_req_base + @as(usize, slot) * w_zc_req_stride;
                const mode = r.word(req_base + 5).load(.acquire);
                if (mode == 1) {
                    const rtr_base = w_zc_rtr_base + @as(usize, slot) * w_zc_rtr_stride;
                    if (r.word(rtr_base + 3).load(.acquire) == next) {
                        const s_lo: u64 = r.word(req_base + 0).load(.acquire);
                        const s_hi: u64 = r.word(req_base + 1).load(.acquire);
                        const zc_bytes = r.word(req_base + 4).load(.acquire);
                        const p_lo: u64 = r.word(rtr_base + 0).load(.acquire);
                        const p_hi: u64 = r.word(rtr_base + 1).load(.acquire);
                        r.wire.postZeroCopy(slot, next, s_lo | (s_hi << 32), p_lo | (p_hi << 32), zc_bytes) catch |e| return r.failProxy("zc post seq {d}: {t}", .{ next, e });
                        if (@as(i32, @bitCast(next -% r.peer_zc_seq)) > 0) r.peer_zc_seq = next;
                        r.last_posted = next;
                        progressed = true;
                    }
                } else {
                    // Receiving peer's RTR(s) proves peer's stream has already retired every earlier
                    // staging-ring slot (< s), so zero-copy sequences never starve subsequent staging ops.
                    const peer_ack = r.word(w_peer_ack).load(.acquire);
                    const eff_ack = if (@as(i32, @bitCast(r.peer_zc_seq -% peer_ack)) > 0) r.peer_zc_seq else peer_ack;
                    const has_credit = next <= ring_slots or @as(i32, @bitCast(eff_ack -% (next -% @as(u32, ring_slots)))) >= 0;
                    if (has_credit) {
                        const padded = r.word(w_slot_bytes + slot).load(.acquire);
                        if (padded == 0 or padded % 16 != 0 or padded > r.layout.slot_bytes) {
                            return r.failProxy("bad slot bytes {d} for seq {d}", .{ padded, next });
                        }
                        r.wire.postSlot(slot, next, padded) catch |e| return r.failProxy("post seq {d}: {t}", .{ next, e });
                        r.last_posted = next;
                        progressed = true;
                    }
                }
            }

            if (progressed) {
                idle = 0;
            } else {
                idle += 1;
                if (idle >= idle_spins) sock.sleepNs(20 * std.time.ns_per_us) else std.atomic.spinLoopHint();
            }
        }
    }

    fn launchSync(r: *DirectMrRing, func: cuda.Function, a: DirectMrArgs, stream: collective.Stream) Error!void {
        const d = r.d orelse return error.Unsupported;
        var args = a;
        var params = [1]?*anyopaque{@ptrCast(&args)};
        d.check(d.api.cuLaunchKernel(func.handle, 1, 1, 1, 1, 1, 1, 0, stream, &params, null), "cuLaunchKernel tp_roce_dmr") catch return error.BackendFailed;
    }

    fn launchZcDoorbell(r: *DirectMrRing, func: cuda.Function, a: DirectMrZcArgs, stream: collective.Stream) Error!void {
        const d = r.d orelse return error.Unsupported;
        var args = a;
        var params = [1]?*anyopaque{@ptrCast(&args)};
        d.check(d.api.cuLaunchKernel(func.handle, 1, 1, 1, 1, 1, 1, 0, stream, &params, null), "cuLaunchKernel tp_roce_dmr_zc") catch return error.BackendFailed;
    }

    fn makeArgs(r: *const DirectMrRing, seq: u32, padded: u32) DirectMrArgs {
        return .{
            .flags = r.region.dev_ptr + flag_off,
            .ctrl = r.region.dev_ptr + ctrl_off,
            .state = r.state.?.ptr,
            .timeout_ns = r.watchdog_ns,
            .seq = seq,
            .padded_bytes = padded,
            .slot = seq & @as(u32, ring_slots - 1),
            .rail_mask = r.wire.activeMask(),
            .ring_slots = ring_slots,
        };
    }

    /// Zero-SM 2-rank prefill AllGather via 4-deep sliding-window Copy Engine + 1-thread sync kernels.
    pub fn allGatherDevice(r: *DirectMrRing, src: DevicePtr, dst: DevicePtr, bytes: usize, stream: collective.Stream) Error!void {
        if (r.failed()) {
            _ = r.check() catch {};
            return error.Aborted;
        }
        if (bytes == 0) return;
        const d = r.d orelse return error.Unsupported;
        const f_door = r.f_doorbell orelse return error.Unsupported;
        const f_wait = r.f_wait orelse return error.Unsupported;
        const f_rel = r.f_release orelse return error.Unsupported;
        // Refuse CUDA graph capture: literal seq numbers must not be replayed.
        if (stream != null) {
            var cap: cuda.abi.CaptureStatus = .none;
            if (d.api.cuStreamIsCapturing(stream, &cap) == cuda.abi.success and cap != .none) {
                return error.Unsupported;
            }
        }
        const self_dst = dst + @as(u64, r.me) * bytes;
        const peer_dst = dst + @as(u64, 1 - r.me) * bytes;

        // Overlap local self-shard copy on a dedicated CE stream whenever available so it NEVER stalls RDMA.
        const overlap_self = (src != self_dst and r.self_stream != null and r.ev_start != null and r.ev_done != null);
        if (overlap_self) {
            d.check(d.api.cuEventRecord(r.ev_start.?.handle, stream), "cuEventRecord dmr start") catch return error.BackendFailed;
            d.check(d.api.cuStreamWaitEvent(r.self_stream.?.handle, r.ev_start.?.handle, 0), "cuStreamWaitEvent dmr start") catch return error.BackendFailed;
            d.check(d.api.cuMemcpyDtoDAsync_v2(self_dst, src, bytes, r.self_stream.?.handle), "CE self shard async direct-mr") catch return error.BackendFailed;
            d.check(d.api.cuEventRecord(r.ev_done.?.handle, r.self_stream.?.handle), "cuEventRecord dmr done") catch return error.BackendFailed;
        }

        // Fast path: TRUE ZERO-COPY Direct-MR exchange arena (0 staging copies, 2 one-thread kernels total!).
        if (r.arenaCovers(src, peer_dst, bytes)) {
            if (r.f_zc_doorbell) |f_zc_door| if (r.f_zc_wait) |f_zc_wait| {
                const seq = r.next_seq +% 1;
                r.next_seq = seq;
                const slot: u32 = seq & @as(u32, ring_slots - 1);
                const zc_args: DirectMrZcArgs = .{
                    .ctrl = r.region.dev_ptr + ctrl_off,
                    .state = r.state.?.ptr,
                    .src_off = src - r.local_arena_dev_ptr,
                    .recv_off = peer_dst - r.local_arena_dev_ptr,
                    .seq = seq,
                    .bytes = @intCast(bytes),
                    .slot = slot,
                    .rail_mask = r.wire.activeMask(),
                };
                try r.launchZcDoorbell(f_zc_door, zc_args, stream);
                if (src != self_dst and !overlap_self) {
                    d.check(d.api.cuMemcpyDtoDAsync_v2(self_dst, src, bytes, stream), "CE self shard zc direct-mr") catch return error.BackendFailed;
                }
                const w_pad: u32 = @intCast(@max(16, std.mem.alignForward(usize, bytes, 16)));
                try r.launchSync(f_zc_wait, r.makeArgs(seq, w_pad), stream);
                if (overlap_self) {
                    d.check(d.api.cuStreamWaitEvent(stream, r.ev_done.?.handle, 0), "cuStreamWaitEvent dmr done") catch return error.BackendFailed;
                }
                return;
            };
        }

        const chunk_cap = r.layout.slot_bytes;
        const n_chunks = (bytes + chunk_cap - 1) / chunk_cap;
        const window = @min(ring_slots, n_chunks);
        const base_seq = r.next_seq;
        r.next_seq +%= @intCast(n_chunks);

        // 1. Prime `window` (up to 4) ring slots with 0-SM async Copy Engine + 1-thread doorbells.
        for (0..window) |ci| {
            const off = ci * chunk_cap;
            const len = @min(bytes - off, chunk_cap);
            const padded: u32 = @intCast(@max(16, std.mem.alignForward(usize, len, 16)));
            const seq = base_seq +% @as(u32, @intCast(ci + 1));
            const slot: u32 = seq & @as(u32, ring_slots - 1);
            d.check(d.api.cuMemcpyDtoDAsync_v2(r.region.dev_ptr + r.layout.sendAt(slot), src + off, len, stream), "CE stage direct-mr") catch return error.BackendFailed;
            try r.launchSync(f_door, r.makeArgs(seq, padded), stream);
        }

        // 2. Slide the 4-slot window: wait(i) -> CE unstage(i) -> release(i) -> stage(i + window).
        for (0..n_chunks) |ci| {
            const off = ci * chunk_cap;
            const len = @min(bytes - off, chunk_cap);
            const padded: u32 = @intCast(@max(16, std.mem.alignForward(usize, len, 16)));
            const seq = base_seq +% @as(u32, @intCast(ci + 1));
            const slot: u32 = seq & @as(u32, ring_slots - 1);
            const args = r.makeArgs(seq, padded);
            try r.launchSync(f_wait, args, stream);
            d.check(d.api.cuMemcpyDtoDAsync_v2(peer_dst + off, r.region.dev_ptr + r.layout.recvAt(slot), len, stream), "CE unstage direct-mr") catch return error.BackendFailed;
            try r.launchSync(f_rel, args, stream);

            const nxt = ci + window;
            if (nxt < n_chunks) {
                const n_off = nxt * chunk_cap;
                const n_len = @min(bytes - n_off, chunk_cap);
                const n_pad: u32 = @intCast(@max(16, std.mem.alignForward(usize, n_len, 16)));
                const n_seq = base_seq +% @as(u32, @intCast(nxt + 1));
                const n_slot: u32 = n_seq & @as(u32, ring_slots - 1);
                d.check(d.api.cuMemcpyDtoDAsync_v2(r.region.dev_ptr + r.layout.sendAt(n_slot), src + n_off, n_len, stream), "CE stage direct-mr") catch return error.BackendFailed;
                try r.launchSync(f_door, r.makeArgs(n_seq, n_pad), stream);
            }
        }

        // If self_stream was unavailable, copy local shard after RDMA sliding window completes; else join self_stream.
        if (overlap_self) {
            d.check(d.api.cuStreamWaitEvent(stream, r.ev_done.?.handle, 0), "cuStreamWaitEvent dmr done") catch return error.BackendFailed;
        } else if (src != self_dst) {
            d.check(d.api.cuMemcpyDtoDAsync_v2(self_dst, src, bytes, stream), "CE self shard direct-mr") catch return error.BackendFailed;
        }
    }

    /// Host emulation of `allGatherDevice`'s exact 4-deep sliding-window + watchdog protocol (host tests).
    pub fn hostAllGather(r: *DirectMrRing, in: []const u8, out: []u8) Error!void {
        const bytes = in.len;
        if (bytes == 0 or out.len < 2 * bytes) return error.Invalid;
        if (r.failed()) return error.Aborted;
        const chunk_cap = r.layout.slot_bytes;
        const n_chunks = (bytes + chunk_cap - 1) / chunk_cap;
        const window = @min(ring_slots, n_chunks);
        const base_seq = r.next_seq;
        r.next_seq +%= @intCast(n_chunks);

        // Prime window.
        for (0..window) |ci| {
            const off = ci * chunk_cap;
            const len = @min(bytes - off, chunk_cap);
            const padded: u32 = @intCast(@max(16, std.mem.alignForward(usize, len, 16)));
            const seq = base_seq +% @as(u32, @intCast(ci + 1));
            const slot: u32 = seq & @as(u32, ring_slots - 1);
            @memcpy(r.region.bytes[@intCast(r.layout.sendAt(slot))..][0..len], in[off..][0..len]);
            r.word(w_slot_bytes + slot).store(padded, .release);
            r.word(w_doorbell).store(seq, .release);
        }

        // Local shard copy.
        @memcpy(out[r.me * bytes ..][0..bytes], in);

        // Slide window.
        for (0..n_chunks) |ci| {
            const off = ci * chunk_cap;
            const len = @min(bytes - off, chunk_cap);
            const seq = base_seq +% @as(u32, @intCast(ci + 1));
            const slot: u32 = seq & @as(u32, ring_slots - 1);
            const mask = r.word(w_active_mask).load(.acquire);
            try r.hostWaitFlags(slot, seq, mask);
            @memcpy(out[(1 - r.me) * bytes + off ..][0..len], r.region.bytes[@intCast(r.layout.recvAt(slot))..][0..len]);
            r.word(w_consumed).store(seq, .release);
            try r.hostWaitTxDone(seq);

            const nxt = ci + window;
            if (nxt < n_chunks) {
                const n_off = nxt * chunk_cap;
                const n_len = @min(bytes - n_off, chunk_cap);
                const n_pad: u32 = @intCast(@max(16, std.mem.alignForward(usize, n_len, 16)));
                const n_seq = base_seq +% @as(u32, @intCast(nxt + 1));
                const n_slot: u32 = n_seq & @as(u32, ring_slots - 1);
                @memcpy(r.region.bytes[@intCast(r.layout.sendAt(n_slot))..][0..n_len], in[n_off..][0..n_len]);
                r.word(w_slot_bytes + n_slot).store(n_pad, .release);
                r.word(w_doorbell).store(n_seq, .release);
            }
        }
    }

    fn hostWaitFlags(r: *DirectMrRing, slot: u32, seq: u32, mask: u32) Error!void {
        if ((mask & 0b11) == 0) return error.BackendFailed;
        for (0..max_rails) |rail| {
            if ((mask & (@as(u32, 1) << @intCast(rail))) == 0) continue;
            const fw = r.flagWord(slot, @intCast(rail));
            const t0 = sock.nowNs();
            var polls: u32 = 0;
            while (true) {
                const seen = fw.load(.acquire);
                const v = evaluateWatchdog(
                    t0,
                    sock.nowNs(),
                    r.watchdog_ns,
                    polls,
                    r.word(w_abort).load(.acquire) != 0,
                    r.word(w_proxy_failed).load(.acquire) != 0,
                    seen == seq,
                );
                switch (v) {
                    .ok => break,
                    .keep_waiting => {
                        polls +%= 1;
                        std.atomic.spinLoopHint();
                    },
                    .aborted => return error.Aborted,
                    .proxy_failed => return error.BackendFailed,
                    .timed_out => {
                        r.word(w_failed + 1).store(seq, .release);
                        r.word(w_failed + 2).store(seen, .release);
                        r.word(w_failed + 3).store(@intCast(rail), .release);
                        r.word(w_failed + 4).store(@backingInt(WatchdogReason.timeout), .release);
                        r.word(w_failed + 6).store(mask, .release);
                        r.word(w_failed).store(1, .release);
                        r.word(w_abort).store(1, .release);
                        return error.Timeout;
                    },
                }
            }
        }
    }

    fn hostWaitTxDone(r: *DirectMrRing, seq: u32) Error!void {
        const t0 = sock.nowNs();
        var polls: u32 = 0;
        while (true) {
            const seen = r.word(w_tx_done).load(.acquire);
            const ok = @as(i32, @bitCast(seen -% seq)) >= 0;
            const v = evaluateWatchdog(
                t0,
                sock.nowNs(),
                r.watchdog_ns,
                polls,
                r.word(w_abort).load(.acquire) != 0,
                r.word(w_proxy_failed).load(.acquire) != 0,
                ok,
            );
            switch (v) {
                .ok => return,
                .keep_waiting => {
                    polls +%= 1;
                    std.atomic.spinLoopHint();
                },
                .aborted => return error.Aborted,
                .proxy_failed => return error.BackendFailed,
                .timed_out => return error.Timeout,
            }
        }
    }
};

// ---- Comprehensive Host Unit Tests ----

const testing = std.testing;

test "PathMtu: ibv_query_port active_mtu validation, byte conversion, and min negotiation" {
    try testing.expectEqual(PathMtu.mtu_256, try PathMtu.fromEnum(1));
    try testing.expectEqual(PathMtu.mtu_512, try PathMtu.fromEnum(2));
    try testing.expectEqual(PathMtu.mtu_1024, try PathMtu.fromEnum(3));
    try testing.expectEqual(PathMtu.mtu_2048, try PathMtu.fromEnum(4));
    try testing.expectEqual(PathMtu.mtu_4096, try PathMtu.fromEnum(5));
    try testing.expectError(error.InvalidMtu, PathMtu.fromEnum(0));
    try testing.expectError(error.InvalidMtu, PathMtu.fromEnum(6));
    try testing.expectError(error.InvalidMtu, PathMtu.fromEnum(-1));

    try testing.expectEqual(@as(u32, 256), PathMtu.mtu_256.toBytes());
    try testing.expectEqual(@as(u32, 1024), PathMtu.mtu_1024.toBytes());
    try testing.expectEqual(@as(u32, 2048), PathMtu.mtu_2048.toBytes());
    try testing.expectEqual(@as(u32, 4096), PathMtu.mtu_4096.toBytes());

    try testing.expectEqual(PathMtu.mtu_1024, PathMtu.negotiate(.mtu_4096, .mtu_1024));
    try testing.expectEqual(PathMtu.mtu_2048, PathMtu.negotiate(.mtu_2048, .mtu_4096));
    try testing.expectEqual(PathMtu.mtu_4096, PathMtu.negotiate(.mtu_4096, .mtu_4096));

    // Mock ibv_query_port probe (spark-engine #3: never hardcode MTU).
    const Mock = struct {
        var state: c_int = abi.port_active;
        var active_mtu: c_int = 5;
        fn queryPort(_: *abi.Context, _: u8, attr: *abi.PortAttr) callconv(.c) c_int {
            attr.* = std.mem.zeroes(abi.PortAttr);
            attr.state = state;
            attr.active_mtu = active_mtu;
            return 0;
        }
    };
    var v: Verbs = undefined;
    v.api.ibv_query_port = Mock.queryPort;
    Mock.state = abi.port_active;
    Mock.active_mtu = 5;
    try testing.expectEqual(PathMtu.mtu_4096, try PathMtu.queryPort(&v, @ptrFromInt(4096), 1));
    Mock.active_mtu = 3;
    try testing.expectEqual(PathMtu.mtu_1024, try PathMtu.queryPort(&v, @ptrFromInt(4096), 1));
    Mock.state = 1; // down
    try testing.expectError(error.PortNotActive, PathMtu.queryPort(&v, @ptrFromInt(4096), 1));
}

test "Direct-MR dual-rail striping: MTU-aligned 50/50 split, WR <= 1 MiB cap, and 2->1 rail failover" {
    const layout = RingLayout.of(2 * 1024 * 1024); // 2 MiB slot
    // 2 MiB payload over 2 healthy rails at 4096B MTU -> exact 1 MiB + 1 MiB, 1 WR per rail.
    const p2m = try planDualRailStripes(layout, 0b11, 0b11, .mtu_4096, 1, 1, 2 * 1024 * 1024, guard.max_write);
    try testing.expectEqual(@as(u32, 4096), p2m.align_bytes);
    try testing.expectEqual(@as(u64, 2 * 1024 * 1024), p2m.totalBytes());
    try testing.expectEqual(@as(u32, 1024 * 1024), p2m.rails[0].total_len);
    try testing.expectEqual(@as(u32, 1024 * 1024), p2m.rails[1].total_len);
    try testing.expectEqual(@as(u32, 1), p2m.rails[0].wr_count);
    try testing.expectEqual(@as(u32, 1), p2m.rails[1].wr_count);
    try testing.expect(p2m.rails[0].shadow_flag_off == null);
    try testing.expect(p2m.rails[1].shadow_flag_off == null);

    // Odd MTU count (3 x 4096 = 12288 B): alternates heavy rail across even/odd seq for 50/50 balance.
    const peven = try planDualRailStripes(layout, 0b11, 0b11, .mtu_4096, 0, 2, 3 * 4096, guard.max_write);
    const podd = try planDualRailStripes(layout, 0b11, 0b11, .mtu_4096, 1, 3, 3 * 4096, guard.max_write);
    try testing.expectEqual(@as(u32, 2 * 4096), peven.rails[0].total_len);
    try testing.expectEqual(@as(u32, 1 * 4096), peven.rails[1].total_len);
    try testing.expectEqual(@as(u32, 1 * 4096), podd.rails[0].total_len);
    try testing.expectEqual(@as(u32, 2 * 4096), podd.rails[1].total_len);
    try testing.expectEqual(peven.rails[0].total_len + podd.rails[0].total_len, peven.rails[1].total_len + podd.rails[1].total_len);

    // 2->1 rail failover on 2 MiB slot: surviving rail splits into 2 x 1 MiB WRs (<= max_write) and posts shadow flag!
    var health = RailHealth.init(2);
    const mask_after = try health.markFailed(1);
    try testing.expectEqual(@as(u32, 0b01), mask_after);
    try testing.expect(health.isDegraded());
    const pfail = try planDualRailStripes(layout, mask_after, health.initial_mask, .mtu_4096, 2, 5, 2 * 1024 * 1024, guard.max_write);
    try testing.expect(pfail.rails[0].active and !pfail.rails[1].active);
    try testing.expectEqual(@as(u32, 2 * 1024 * 1024), pfail.rails[0].total_len);
    try testing.expectEqual(@as(u32, 2), pfail.rails[0].wr_count);
    try testing.expectEqual(@as(u32, guard.max_write), pfail.rails[0].wrs[0].len);
    try testing.expectEqual(@as(u32, guard.max_write), pfail.rails[0].wrs[1].len);
    try testing.expectEqual(layout.flagAt(2, 1), pfail.rails[0].shadow_flag_off.?);

    // Losing the second rail fails closed with NoHealthyRail.
    try testing.expectError(error.NoHealthyRail, health.markFailed(0));
    try testing.expectError(error.NoHealthyRail, planDualRailStripes(layout, 0, 0b11, .mtu_4096, 0, 1, 4096, guard.max_write));
}

test "Direct-MR 30s %globaltimer watchdog logic: default 30s deadline, abort, proxy fault, and t0=0 guard" {
    // Under 30s -> keep waiting; at/past 30s -> timed_out.
    const t0: u64 = 1_000_000_000;
    try testing.expectEqual(WatchdogVerdict.keep_waiting, evaluateWatchdog(t0, t0 + 29 * std.time.ns_per_s, 0, 64, false, false, false));
    try testing.expectEqual(WatchdogVerdict.timed_out, evaluateWatchdog(t0, t0 + 30 * std.time.ns_per_s, 0, 64, false, false, false));
    // Satisfied beats everything (even if deadline elapsed simultaneously).
    try testing.expectEqual(WatchdogVerdict.ok, evaluateWatchdog(t0, t0 + 60 * std.time.ns_per_s, 0, 64, true, true, true));
    // Abort & proxy fault fire immediately without waiting 30s.
    try testing.expectEqual(WatchdogVerdict.aborted, evaluateWatchdog(t0, t0 + 1000, 0, 64, true, false, false));
    try testing.expectEqual(WatchdogVerdict.proxy_failed, evaluateWatchdog(t0, t0 + 1000, 0, 64, false, true, false));
    // Custom shorter timeout honored.
    try testing.expectEqual(WatchdogVerdict.timed_out, evaluateWatchdog(t0, t0 + 50_000_000, 50_000_000, 64, false, false, false));
    // t0 == 0 fallback trips at 2^28 polls.
    try testing.expectEqual(WatchdogVerdict.keep_waiting, evaluateWatchdog(0, 0, 0, (1 << 28) - 1, false, false, false));
    try testing.expectEqual(WatchdogVerdict.timed_out, evaluateWatchdog(0, 0, 0, 1 << 28, false, false, false));
}

test "Direct-MR allocator: cuMemCreate(HOST_NUMA) success path and clean rollback to pinned fallback on VMM failure" {
    const MockVmm = struct {
        var backing: [2 * 64 * 1024]u8 align(page) = @splat(0);
        var fail_at: enum { none, create, set_access } = .none;
        var reserved: u32 = 0;
        var freed: u32 = 0;
        var created: u32 = 0;
        var released: u32 = 0;
        var mapped: u32 = 0;
        var unmapped: u32 = 0;
        var saw_host_numa_prop: bool = false;
        var saw_host_numa_access: bool = false;

        fn reset() void {
            fail_at = .none;
            reserved = 0;
            freed = 0;
            created = 0;
            released = 0;
            mapped = 0;
            unmapped = 0;
            saw_host_numa_prop = false;
            saw_host_numa_access = false;
        }
        fn gran(out: *usize, prop: *const MemAllocProp, _: c_int) callconv(.c) cuda.abi.Result {
            if (prop.loc_type == cu_mem_location_type_host_numa) saw_host_numa_prop = true;
            out.* = page;
            return cuda.abi.success;
        }
        fn reserve(va: *u64, _: usize, _: usize, _: u64, _: c_ulonglong) callconv(.c) cuda.abi.Result {
            reserved += 1;
            va.* = @intFromPtr(&backing);
            return cuda.abi.success;
        }
        fn addrFree(_: u64, _: usize) callconv(.c) cuda.abi.Result {
            freed += 1;
            return cuda.abi.success;
        }
        fn create(h: *u64, _: usize, prop: *const MemAllocProp, _: c_ulonglong) callconv(.c) cuda.abi.Result {
            if (prop.loc_type == cu_mem_location_type_host_numa) saw_host_numa_prop = true;
            if (fail_at == .create) return 2;
            created += 1;
            h.* = 0x1234;
            return cuda.abi.success;
        }
        fn release(_: u64) callconv(.c) cuda.abi.Result {
            released += 1;
            return cuda.abi.success;
        }
        fn map(_: u64, _: usize, _: usize, _: u64, _: c_ulonglong) callconv(.c) cuda.abi.Result {
            mapped += 1;
            return cuda.abi.success;
        }
        fn unmap(_: u64, _: usize) callconv(.c) cuda.abi.Result {
            unmapped += 1;
            return cuda.abi.success;
        }
        fn setAccess(_: u64, _: usize, descs: [*]const MemAccessDesc, count: usize) callconv(.c) cuda.abi.Result {
            for (descs[0..count]) |d| if (d.loc_type == cu_mem_location_type_host_numa) {
                saw_host_numa_access = true;
            };
            if (fail_at == .set_access) return 1;
            return cuda.abi.success;
        }
        fn api() VmmApi {
            return .{
                .reserve = reserve,
                .address_free = addrFree,
                .create = create,
                .release = release,
                .map = map,
                .unmap = unmap,
                .set_access = setAccess,
                .granularity = gran,
            };
        }
    };

    // 1. VMM HOST_NUMA succeeds -> uses host_numa_vmm and cleans up cleanly on deinit.
    MockVmm.reset();
    var reg = try DirectMrRegion.allocHostNumaOrFallback(null, 0, 32 * 1024, MockVmm.api());
    try testing.expectEqual(AllocKind.host_numa_vmm, reg.kind);
    try testing.expect(MockVmm.saw_host_numa_prop and MockVmm.saw_host_numa_access);
    reg.deinit();
    try testing.expectEqual(@as(u32, 1), MockVmm.reserved);
    try testing.expectEqual(@as(u32, 1), MockVmm.freed);
    try testing.expectEqual(@as(u32, 1), MockVmm.created);
    try testing.expectEqual(@as(u32, 1), MockVmm.released);
    try testing.expectEqual(@as(u32, 1), MockVmm.mapped);
    try testing.expectEqual(@as(u32, 1), MockVmm.unmapped);

    // 2. cuMemSetAccess fails -> unmaps, releases handle, frees VA, and falls back to pinned_fallback.
    MockVmm.reset();
    MockVmm.fail_at = .set_access;
    var fb = try DirectMrRegion.allocHostNumaOrFallback(null, 0, 32 * 1024, MockVmm.api());
    defer fb.deinit();
    try testing.expectEqual(AllocKind.pinned_fallback, fb.kind);
    try testing.expectEqual(@as(u32, 1), MockVmm.unmapped);
    try testing.expectEqual(@as(u32, 1), MockVmm.released);
    try testing.expectEqual(@as(u32, 1), MockVmm.freed);
}

test "Direct-MR eligibility: world=1 no-op guard, >small_max gate, in-place ok, peer overlap rejected" {
    const s: DevicePtr = 0x1000_0000;
    const r: DevicePtr = 0x2000_0000;
    const big: usize = 16 * 1024 * 1024;
    // world=1 (and world=4) always rejected.
    try testing.expect(!directMrEligible(1, 0, 1 << 20, big, s, r));
    try testing.expect(!directMrEligible(4, 0, 1 << 20, big, s, r));
    // <= small_max_bytes stays on 1-shot tp_roce.
    try testing.expect(!directMrEligible(2, 0, 1 << 20, 1 << 20, s, r));
    // Large prefill tensor (16 MiB) on world=2 -> eligible (disjoint or exact in-place).
    try testing.expect(directMrEligible(2, 0, 1 << 20, big, s, r));
    try testing.expect(directMrEligible(2, 0, 1 << 20, big, r, r));
    try testing.expect(directMrEligible(2, 1, 1 << 20, big, r + big, r));
    // Overlapping peer destination or partial self overlap -> rejected.
    try testing.expect(!directMrEligible(2, 0, 1 << 20, big, r + big, r));
    try testing.expect(!directMrEligible(2, 0, 1 << 20, big, r + 4096, r));
}

test "DirectMrRing 2-rank sliding-window shm end-to-end: multi-slot pipelined AllGather & watchdog timeout" {
    const bootstrap = @import("bootstrap.zig");
    const reference = @import("reference.zig");

    const Run = struct {
        port: u16 = 0,
        stop_after: ?usize = null,
        watchdog_ns: u64 = 5 * std.time.ns_per_s,
        errs: [2]?anyerror = .{ null, null },
        posts: [2]u32 = .{ 0, 0 },
        rail_bytes: [2][2]u64 = .{ .{ 0, 0 }, .{ 0, 0 } },

        fn worker(self: *@This(), me: u32, lfd: sock.Fd) void {
            self.errs[me] = self.body(me, lfd);
        }

        fn onPost(ctx: *anyopaque, _: u32, _: u32, plan: *const StripePlan) void {
            const st: *struct { posts: *u32, bytes: *[2]u64 } = @ptrCast(@alignCast(ctx));
            st.posts.* += 1;
            for (0..max_rails) |i| if (plan.rails[i].active) {
                st.bytes[i] += plan.rails[i].total_len;
            };
        }

        fn body(self: *@This(), me: u32, lfd: sock.Fd) ?anyerror {
            var b = (if (me == 0)
                Bootstrap.acceptOn(lfd, 2, 5 * std.time.ns_per_s)
            else
                Bootstrap.open(.{ .world = 2, .rank = 1, .link_port = self.port, .connect_timeout_ns = 5 * std.time.ns_per_s })) catch |e| return e;
            defer b.close();

            var tap_state: struct { posts: *u32, bytes: *[2]u64 } = .{ .posts = &self.posts[me], .bytes = &self.rail_bytes[me] };
            var tap: DirectMrTap = .{ .ctx = &tap_state, .on_post = onPost };
            const ring = DirectMrRing.init(null, &b, "", .{
                .wire = .shm,
                .slot_bytes = 64 * 1024, // 64 KiB slots -> 1 MiB payload exercises 16 chunks = 4x full ring wrap!
                .watchdog_ns = self.watchdog_ns,
                .shm_rails = 2,
                .shm_mtu = .mtu_4096,
                .tap = &tap,
            }) catch |e| return e;
            defer ring.deinit();

            const gpa = testing.allocator;
            // Sizes spanning 1 slot, partial tail, and 16 slots (4 full ring wraps with credit flow control).
            const sizes = [_]usize{ 4096, 65536 + 128, 300_000, 1024 * 1024 };
            for (sizes, 0..) |sz, idx| {
                if (self.stop_after) |stop| if (idx == stop) {
                    if (me == 1) {
                        sock.sleepNs(200 * std.time.ns_per_ms);
                        return null;
                    }
                };
                const in_buf = gpa.alloc(u8, sz) catch |e| return e;
                defer gpa.free(in_buf);
                const peer_buf = gpa.alloc(u8, sz) catch |e| return e;
                defer gpa.free(peer_buf);
                const out_buf = gpa.alloc(u8, 2 * sz) catch |e| return e;
                defer gpa.free(out_buf);
                reference.fill(in_buf, .u8, me, idx);
                reference.fill(peer_buf, .u8, 1 - me, idx);
                ring.hostAllGather(in_buf, out_buf) catch |e| return e;
                const r0 = if (me == 0) in_buf else peer_buf;
                const r1 = if (me == 1) in_buf else peer_buf;
                if (!std.mem.eql(u8, out_buf[0..sz], r0) or !std.mem.eql(u8, out_buf[sz .. 2 * sz], r1)) {
                    return error.WrongBytes;
                }
            }
            ring.check() catch |e| return e;
            b.agree("dmr-done", "direct-mr test end") catch |e| return e;
            return null;
        }
    };

    // 1. Full 2-rank multi-wrap AllGather: exact bytes + dual-rail balanced traffic.
    const l1 = try bootstrap.testListener();
    defer sock.close(l1.fd);
    var run1: Run = .{ .port = l1.port };
    const t1 = try std.Thread.spawn(.{}, Run.worker, .{ &run1, 1, l1.fd });
    run1.worker(0, l1.fd);
    t1.join();
    for (run1.errs) |e| if (e) |err| return err;
    for (0..2) |rank_i| {
        try testing.expect(run1.posts[rank_i] >= 24);
        // Dual rails stay closely balanced across odd/even slots.
        try testing.expect(run1.rail_bytes[rank_i][0] > 0 and run1.rail_bytes[rank_i][1] > 0);
        const diff = if (run1.rail_bytes[rank_i][0] > run1.rail_bytes[rank_i][1])
            run1.rail_bytes[rank_i][0] - run1.rail_bytes[rank_i][1]
        else
            run1.rail_bytes[rank_i][1] - run1.rail_bytes[rank_i][0];
        try testing.expect(diff <= 4096);
    }

    // 2. Dropped peer triggers clean watchdog timeout instead of hanging.
    const l2 = try bootstrap.testListener();
    defer sock.close(l2.fd);
    var run2: Run = .{ .port = l2.port, .stop_after = 1, .watchdog_ns = 80 * std.time.ns_per_ms };
    const t2 = try std.Thread.spawn(.{}, Run.worker, .{ &run2, 1, l2.fd });
    run2.worker(0, l2.fd);
    t2.join();
    try testing.expectEqual(@as(?anyerror, error.Timeout), run2.errs[0]);

    // 3. Runtime 2->1 rail failover: failing Rail 1 shifts 100% traffic to Rail 0 + shadow flag with exact bytes.
    const FailoverRun = struct {
        port: u16 = 0,
        errs: [2]?anyerror = .{ null, null },
        rail0_bytes: [2]u64 = .{ 0, 0 },
        rail1_bytes: [2]u64 = .{ 0, 0 },
        shadow_posts: [2]u32 = .{ 0, 0 },

        fn onPost(ctx: *anyopaque, _: u32, _: u32, plan: *const StripePlan) void {
            const st: *struct { r0: *u64, r1: *u64, sh: *u32 } = @ptrCast(@alignCast(ctx));
            if (plan.rails[0].active) {
                st.r0.* += plan.rails[0].total_len;
                if (plan.rails[0].shadow_flag_off != null) st.sh.* += 1;
            }
            if (plan.rails[1].active) st.r1.* += plan.rails[1].total_len;
        }

        fn worker(self: *@This(), me: u32, lfd: sock.Fd) void {
            self.errs[me] = self.body(me, lfd);
        }

        fn body(self: *@This(), me: u32, lfd: sock.Fd) ?anyerror {
            var b = (if (me == 0)
                Bootstrap.acceptOn(lfd, 2, 5 * std.time.ns_per_s)
            else
                Bootstrap.open(.{ .world = 2, .rank = 1, .link_port = self.port, .connect_timeout_ns = 5 * std.time.ns_per_s })) catch |e| return e;
            defer b.close();

            var tap_st: struct { r0: *u64, r1: *u64, sh: *u32 } = .{ .r0 = &self.rail0_bytes[me], .r1 = &self.rail1_bytes[me], .sh = &self.shadow_posts[me] };
            var tap: DirectMrTap = .{ .ctx = &tap_st, .on_post = onPost };
            const ring = DirectMrRing.init(null, &b, "", .{
                .wire = .shm,
                .slot_bytes = 64 * 1024,
                .watchdog_ns = 5 * std.time.ns_per_s,
                .shm_rails = 2,
                .shm_mtu = .mtu_4096,
                .tap = &tap,
            }) catch |e| return e;
            defer ring.deinit();

            // Simulate Rail 1 link drop before the transfer: both ranks fail over to Rail 0.
            _ = ring.wire.shm.health.markFailed(1) catch |e| return e;
            const sz: usize = 256 * 1024;
            const gpa = testing.allocator;
            const in_buf = gpa.alloc(u8, sz) catch |e| return e;
            defer gpa.free(in_buf);
            const peer_buf = gpa.alloc(u8, sz) catch |e| return e;
            defer gpa.free(peer_buf);
            const out_buf = gpa.alloc(u8, 2 * sz) catch |e| return e;
            defer gpa.free(out_buf);
            reference.fill(in_buf, .u8, me, 99);
            reference.fill(peer_buf, .u8, 1 - me, 99);
            ring.hostAllGather(in_buf, out_buf) catch |e| return e;
            const r0 = if (me == 0) in_buf else peer_buf;
            const r1 = if (me == 1) in_buf else peer_buf;
            if (!std.mem.eql(u8, out_buf[0..sz], r0) or !std.mem.eql(u8, out_buf[sz .. 2 * sz], r1)) {
                return error.WrongBytes;
            }
            b.agree("dmr-fo", "failover end") catch |e| return e;
            return null;
        }
    };

    const l3 = try bootstrap.testListener();
    defer sock.close(l3.fd);
    var run3: FailoverRun = .{ .port = l3.port };
    const t3 = try std.Thread.spawn(.{}, FailoverRun.worker, .{ &run3, 1, l3.fd });
    run3.worker(0, l3.fd);
    t3.join();
    for (run3.errs) |e| if (e) |err| return err;
    for (0..2) |rank_i| {
        try testing.expectEqual(@as(u64, 256 * 1024), run3.rail0_bytes[rank_i]);
        try testing.expectEqual(@as(u64, 0), run3.rail1_bytes[rank_i]);
        try testing.expectEqual(@as(u32, 4), run3.shadow_posts[rank_i]);
    }
}

test "Direct-MR zero-copy exchange arena coverage bounds" {
    var ring: DirectMrRing = .{
        .me = 0,
        .layout = RingLayout.of(default_slot_bytes),
        .watchdog_ns = default_watchdog_ns,
        .region = undefined,
        .wire = undefined,
        .local_arena_dev_ptr = 0x1000_0000,
        .local_arena_len = 128 << 20,
    };
    try testing.expect(!ring.arenaCovers(0x1000_0000, 0x1200_0000, 20 << 20));
    ring.arena_ready.store(true, .release);
    try testing.expect(ring.arenaCovers(0x1000_0000, 0x1200_0000, 20 << 20));
    try testing.expect(!ring.arenaCovers(0x0F00_0000, 0x1200_0000, 20 << 20));
    try testing.expect(!ring.arenaCovers(0x1000_0000, 0x1700_0000, 20 << 20));
    try testing.expect(!ring.arenaCovers(0x1000_0000, 0x1200_0000, 0));
}
