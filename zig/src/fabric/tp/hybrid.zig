//! Small exchanges through the mailbox (one host) or RoCE (two hosts), the rest through NCCL; ranks always agree.
const std = @import("std");
const collective = @import("collective.zig");
const Mailbox = @import("mailbox.zig").Mailbox;
const Roce = @import("roce.zig").Roce;
const DirectMrRing = @import("roce_direct_mr.zig").DirectMrRing;
const directMrEligible = @import("roce_direct_mr.zig").directMrEligible;
const roce_guard = @import("roce_guard.zig");
const Nccl = @import("nccl.zig").Nccl;
const DevicePtr = collective.DevicePtr;
const DType = collective.DType;
const Op = collective.Op;
const Error = collective.Error;

/// The one-kernel path for small shards: both expose the same calls.
pub const Small = union(enum) {
    mailbox: *Mailbox,
    roce: *Roce,
    roce_multi: *@import("roce_multi.zig").Roce,

    fn fits(s: Small, n: usize) bool {
        return switch (s) {
            inline else => |p| p.fits(n),
        };
    }

    fn sum(s: Small, src: DevicePtr, dst: DevicePtr, count: usize, t: DType, stream: collective.Stream) Error!void {
        return switch (s) {
            inline else => |p| p.sum(src, dst, count, t, stream),
        };
    }

    fn gather(s: Small, src: DevicePtr, dst: DevicePtr, n: usize, stream: collective.Stream) Error!void {
        return switch (s) {
            inline else => |p| p.allGatherBytes(src, dst, n, stream),
        };
    }

    fn exchange(s: Small, src: DevicePtr, dst: DevicePtr, n: usize, stream: collective.Stream) Error!void {
        return switch (s) {
            inline else => |p| p.exchangeBytes(src, dst, n, stream),
        };
    }

    /// Whether a pair exchange takes the small path: RoCE's two ranks, the mailbox at two ranks; NCCL otherwise.
    fn pairs(s: Small) bool {
        return switch (s) {
            .mailbox => |m| m.exchanges(),
            .roce => true,
            .roce_multi => false,
        };
    }

    fn check(s: Small) Error!void {
        return switch (s) {
            inline else => |p| p.check(),
        };
    }

    fn abort(s: Small) void {
        switch (s) {
            inline else => |p| p.abort(),
        }
    }
};

/// Whether a variable-length gather of `n`-byte strides one op cannot take goes RoCE in slot-sized ops (needs the ABI).
pub fn chunkRoute(chunked_bytes: usize, n: usize, single: bool, abi: bool) bool {
    return abi and !single and n > 0 and n <= chunked_bytes;
}

var cached_roce_bulk_ag: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);

pub fn parseRoceBulkAg(raw: ?[]const u8) bool {
    const text = raw orelse return false;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    return std.mem.eql(u8, trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "true") or
        std.ascii.eqlIgnoreCase(trimmed, "yes") or
        std.ascii.eqlIgnoreCase(trimmed, "on");
}

/// Maximum per-rank payload for chunked 2-rank RoCE bulk `allGather` (`TF_TP_ROCE_BULK_AG=1`); larger calls use NCCL ring.
pub const roce_bulk_ag_max_bytes: usize = 4 * 1024 * 1024;

/// `TF_TP_ROCE_BULK_AG=1`: chunk 2-rank `allGather` calls (<= 4 MiB/rank) over RoCE in <= 1 MiB steps (default 0 for A-B-B-A).
pub fn roceBulkAgEnabled() bool {
    const cur = cached_roce_bulk_ag.load(.acquire);
    if (cur != 0) return cur == 2;
    const raw: ?[]const u8 = if (std.c.getenv("TF_TP_ROCE_BULK_AG")) |s| std.mem.span(s) else null;
    const on = parseRoceBulkAg(raw);
    cached_roce_bulk_ag.store(if (on) 2 else 1, .release);
    return on;
}

/// Chunk step for fixed-length RoCE bulk `allGather`: respects `roce_guard.max_write` (1 MiB) and 16-byte alignment.
pub fn bulkChunkStep(max_bytes: usize, slot_bytes: usize) usize {
    const raw = @min(@min(max_bytes, slot_bytes), @as(usize, roce_guard.max_write));
    return if (raw >= 16) raw & ~@as(usize, 15) else raw;
}

fn rangesOverlap(a: u64, a_len: usize, b: u64, b_len: usize) bool {
    const a_end = std.math.add(u64, a, @as(u64, a_len)) catch return true;
    const b_end = std.math.add(u64, b, @as(u64, b_len)) catch return true;
    return a < b_end and b < a_end;
}

/// Whether a fixed-length `allGather` may use chunked 2-rank RoCE instead of NCCL ring:
/// requires `world == 2`, `me < 2`, `max_bytes < bytes <= 4 MiB`, non-zero chunk step,
/// no overlap between `s` and `peer_dst`, and no partial overlap between `s` and `self_dst`
/// (exact in-place `s == self_dst` is allowed).
pub fn roceBulkAgEligible(
    world: u32,
    me: u32,
    max_bytes: usize,
    slot_bytes: usize,
    bytes: usize,
    s: DevicePtr,
    r: DevicePtr,
) bool {
    if (world != 2 or me >= 2) return false;
    if (bytes <= max_bytes or bytes > roce_bulk_ag_max_bytes) return false;
    if (bulkChunkStep(max_bytes, slot_bytes) == 0) return false;
    const self_dst = std.math.add(u64, r, @as(u64, me) * @as(u64, bytes)) catch return false;
    const peer_dst = std.math.add(u64, r, @as(u64, 1 - me) * @as(u64, bytes)) catch return false;
    if (rangesOverlap(s, bytes, peer_dst, bytes)) return false;
    if (s != self_dst and rangesOverlap(s, bytes, self_dst, bytes)) return false;
    return true;
}

pub const Hybrid = struct {
    small: Small,
    nccl: *Nccl,
    /// Largest shard a rank sends through the small path.
    max_bytes: usize,
    /// Largest stride a variable-length gather takes on RoCE in slot-sized ops (TF_TP_ROCE_CHUNKED_KB; 0: none).
    chunked_bytes: usize = 0,
    /// Every rank's `varFits(16)`, agreed at `Session.open` (the bootstrap's all-gather): `varAgreed`'s answer.
    var_agreed: bool = false,
    /// Opt-in zero-SM dual-rail CX-7 Direct-MR RoCEv2 ring for large 2-rank prefill AllGather (TF_TP_ROCE_DIRECT_MR / TF_DSV41_ROCE_DIRECT_AG).
    direct_mr: ?*DirectMrRing = null,

    pub fn iface(h: *Hybrid) collective.Collective {
        return .{ .ptr = h, .vtable = if (h.small == .mailbox) &mailbox_vtable else &roce_vtable };
    }

    fn vtable(comptime kind: collective.Kind) collective.Collective.VTable {
        return .{
            .kind = kind,
            .rank = rankOf,
            .world = worldOf,
            .all_reduce = allReduce,
            .all_gather = allGather,
            .exchange = exchange,
            .send = send,
            .recv = recv,
            .barrier = barrier,
            .check = check,
            .abort = abort,
            .all_gather_v = allGatherV,
            .var_fits = varFits,
            .var_agreed = varAgreed,
        };
    }

    const mailbox_vtable = vtable(.hybrid);
    const roce_vtable = vtable(.roce);

    fn self_(ptr: *anyopaque) *Hybrid {
        return @ptrCast(@alignCast(ptr));
    }

    fn routed(h: *const Hybrid, n: usize) bool {
        return n <= h.max_bytes and h.small.fits(n);
    }

    fn rankOf(ptr: *anyopaque) u32 {
        return self_(ptr).nccl.me;
    }

    fn worldOf(ptr: *anyopaque) u32 {
        return self_(ptr).nccl.size;
    }

    fn allReduce(ptr: *anyopaque, s: DevicePtr, r: DevicePtr, count: usize, t: DType, op: Op, stream: collective.Stream) Error!void {
        const h = self_(ptr);
        if (h.small != .roce_multi and op == .sum and (t == .f32 or t == .bf16) and h.routed(count * t.size())) return h.small.sum(s, r, count, t, stream);
        return Nccl.allReduce(h.nccl, s, r, count, t, op, stream);
    }

    fn allGather(ptr: *anyopaque, s: DevicePtr, r: DevicePtr, count: usize, t: DType, stream: collective.Stream) Error!void {
        const h = self_(ptr);
        const bytes = count * t.size();
        if (h.routed(bytes)) return h.small.gather(s, r, bytes, stream);
        if (h.direct_mr) |dm| {
            if (directMrEligible(h.nccl.size, dm.me, h.max_bytes, bytes, s, r)) {
                if (dm.allGatherDevice(s, r, bytes, stream)) |_| {
                    return;
                } else |e| switch (e) {
                    // Capturing stream or missing device image: fall back cleanly to NCCL.
                    error.Unsupported => {},
                    else => return e,
                }
            }
        }
        if (roceBulkAgEnabled() and h.small == .roce) {
            const p = h.small.roce;
            if (p.d) |d| {
                if (roceBulkAgEligible(h.nccl.size, p.me, h.max_bytes, p.slot_bytes, bytes, s, r)) {
                    const step = bulkChunkStep(h.max_bytes, p.slot_bytes);
                    const self_dst = r + @as(u64, p.me) * bytes;
                    const peer_dst = r + @as(u64, 1 - p.me) * bytes;
                    if (s != self_dst) {
                        d.check(d.api.cuMemcpyDtoDAsync_v2(self_dst, s, bytes, stream), "cuMemcpyDtoDAsync (roce bulk allGather)") catch return error.BackendFailed;
                    }
                    var off: usize = 0;
                    while (off < bytes) : (off += step) {
                        const chunk = @min(bytes - off, step);
                        try p.exchangeBytes(s + off, peer_dst + off, chunk, stream);
                    }
                    return;
                }
            }
        }
        return Nccl.allGather(h.nccl, s, r, count, t, stream);
    }

    /// RoCE moves each rank's device length; the mailbox and NCCL move whole strides (the same bytes where lens says).
    fn allGatherV(ptr: *anyopaque, s: DevicePtr, r: DevicePtr, stride: usize, lens: DevicePtr, t: DType, stream: collective.Stream) Error!void {
        const h = self_(ptr);
        const n = stride * t.size();
        if (singleFits(h, n)) return switch (h.small) {
            .roce => |p| p.allGatherV(s, r, n, lens, stream),
            .roce_multi => |p| p.allGatherV(s, r, n, lens, stream),
            .mailbox => unreachable,
        };
        if (varFits(ptr, n)) return switch (h.small) {
            .roce => |p| p.allGatherVChunked(s, r, n, lens, stream),
            .roce_multi => |p| p.allGatherVChunked(s, r, n, lens, stream),
            .mailbox => unreachable,
        };
        return allGather(ptr, s, r, stride, t, stream);
    }

    fn singleFits(h: *const Hybrid, n: usize) bool {
        return switch (h.small) {
            inline .roce, .roce_multi => |p| n > 0 and h.routed(n) and p.d != null,
            .mailbox => false,
        };
    }

    /// RoCE with its device side, in one op or in slot-sized ops (the route is the size's alone: every rank alike).
    pub fn varFits(ptr: *anyopaque, n: usize) bool {
        const h = self_(ptr);
        if (h.small == .roce_multi and h.small.roce_multi.relay and n > h.small.roce_multi.relay_max_bytes) return false;
        const single = singleFits(h, n);
        return single or switch (h.small) {
            inline .roce, .roce_multi => |p| chunkRoute(h.chunked_bytes, n, single, p.d != null and p.chunk_abi),
            .mailbox => false,
        };
    }

    fn varAgreed(ptr: *anyopaque) Error!bool {
        return self_(ptr).var_agreed;
    }

    fn exchange(ptr: *anyopaque, s: DevicePtr, r: DevicePtr, count: usize, t: DType, peer: u32, stream: collective.Stream) Error!void {
        const h = self_(ptr);
        try collective.checkPeer(h.nccl.me, h.nccl.size, peer);
        if (h.small.pairs() and h.routed(count * t.size())) return h.small.exchange(s, r, count * t.size(), stream);
        return Nccl.exchange(h.nccl, s, r, count, t, peer, stream);
    }

    fn send(ptr: *anyopaque, buf: DevicePtr, count: usize, t: DType, peer: u32, stream: collective.Stream) Error!void {
        return Nccl.iface(self_(ptr).nccl).send(buf, count, t, peer, stream);
    }

    fn recv(ptr: *anyopaque, buf: DevicePtr, count: usize, t: DType, peer: u32, stream: collective.Stream) Error!void {
        return Nccl.iface(self_(ptr).nccl).recv(buf, count, t, peer, stream);
    }

    fn barrier(ptr: *anyopaque) Error!void {
        return Nccl.iface(self_(ptr).nccl).barrier();
    }

    fn check(ptr: *anyopaque) Error!void {
        const h = self_(ptr);
        try h.small.check();
        if (h.direct_mr) |dm| try dm.check();
        try Nccl.iface(h.nccl).check();
    }

    fn abort(ptr: *anyopaque) void {
        const h = self_(ptr);
        h.small.abort();
        if (h.direct_mr) |dm| dm.abort();
        Nccl.iface(h.nccl).abort();
    }
};

test "hybrid roce bulk allGather flag defaults off and clamps chunks to 1 MiB" {
    const t = std.testing;
    try t.expect(!parseRoceBulkAg(null));
    try t.expect(!parseRoceBulkAg("0"));
    try t.expect(parseRoceBulkAg("1"));
    try t.expect(parseRoceBulkAg(" true "));
    try t.expectEqual(@as(usize, 256 * 1024), bulkChunkStep(256 * 1024, 1024 * 1024));
    try t.expectEqual(@as(usize, 1024 * 1024), bulkChunkStep(2 * 1024 * 1024, 2 * 1024 * 1024));
    try t.expectEqual(@as(usize, 64), bulkChunkStep(79, 1024));
    try t.expectEqual(@as(usize, 0), bulkChunkStep(0, 1024));
}

test "hybrid roce bulk allGather enforces world==2, <=4 MiB cap, and non-overlapping dst" {
    const t = std.testing;
    const max_b: usize = 1024 * 1024;
    const slot_b: usize = 1024 * 1024;
    const s_disjoint: DevicePtr = 0x1000_0000;
    const r_base: DevicePtr = 0x2000_0000;

    // 4 MiB inclusive at world=2 with disjoint buffers -> eligible.
    try t.expect(roceBulkAgEligible(2, 0, max_b, slot_b, 4 * 1024 * 1024, s_disjoint, r_base));
    try t.expect(roceBulkAgEligible(2, 1, max_b, slot_b, 2 * 1024 * 1024, s_disjoint, r_base));
    // Exact in-place (s == self_dst) -> eligible.
    try t.expect(roceBulkAgEligible(2, 0, max_b, slot_b, 2 * 1024 * 1024, r_base, r_base));
    try t.expect(roceBulkAgEligible(2, 1, max_b, slot_b, 2 * 1024 * 1024, r_base + 2 * 1024 * 1024, r_base));
    // > 4 MiB -> falls through to NCCL ring.
    try t.expect(!roceBulkAgEligible(2, 0, max_b, slot_b, 4 * 1024 * 1024 + 16, s_disjoint, r_base));
    // world != 2 -> falls through to NCCL ring.
    try t.expect(!roceBulkAgEligible(4, 0, max_b, slot_b, 2 * 1024 * 1024, s_disjoint, r_base));
    try t.expect(!roceBulkAgEligible(1, 0, max_b, slot_b, 2 * 1024 * 1024, s_disjoint, r_base));
    // s == peer_dst or overlapping peer_dst -> rejected.
    try t.expect(!roceBulkAgEligible(2, 0, max_b, slot_b, 2 * 1024 * 1024, r_base + 2 * 1024 * 1024, r_base));
    try t.expect(!roceBulkAgEligible(2, 0, max_b, slot_b, 2 * 1024 * 1024, r_base + 3 * 1024 * 1024, r_base));
    // Partial overlap with self_dst (s != self_dst) -> rejected.
    try t.expect(!roceBulkAgEligible(2, 0, max_b, slot_b, 2 * 1024 * 1024, r_base + 4096, r_base));
}

test "hybrid allGather > 4 MiB falls through to NCCL ring even when TF_TP_ROCE_BULK_AG is enabled" {
    const t = std.testing;
    const cuda = @import("cuda");
    const Hooks = struct {
        var nccl_ag_calls: u32 = 0;
        var last_count: usize = 0;
        var dtod_calls: u32 = 0;

        fn ncclAg(_: DevicePtr, _: DevicePtr, count: usize, _: cuda.nccl.DataType, _: cuda.nccl.Comm, _: collective.Stream) callconv(.c) cuda.nccl.Result {
            nccl_ag_calls += 1;
            last_count = count;
            return 0;
        }
        fn dtod(_: DevicePtr, _: DevicePtr, _: usize, _: collective.Stream) callconv(.c) cuda.abi.Result {
            dtod_calls += 1;
            return cuda.abi.success;
        }
    };

    const prev_flag = cached_roce_bulk_ag.swap(2, .acq_rel);
    defer cached_roce_bulk_ag.store(prev_flag, .release);

    var fake_drv: cuda.Driver = undefined;
    fake_drv.api.cuMemcpyDtoDAsync_v2 = Hooks.dtod;

    var fake_nccl_lib: cuda.nccl.Library = undefined;
    fake_nccl_lib.api.ncclAllGather = Hooks.ncclAg;

    var fake_nccl: Nccl = .{
        .lib = &fake_nccl_lib,
        .d = &fake_drv,
        .comm = null,
        .me = 0,
        .size = 2,
        .scratch = undefined,
        .stream = undefined,
    };

    var fake_roce: Roce = undefined;
    fake_roce.me = 0;
    fake_roce.slot_bytes = 1024 * 1024;
    fake_roce.d = &fake_drv;

    var h: Hybrid = .{
        .small = .{ .roce = &fake_roce },
        .nccl = &fake_nccl,
        .max_bytes = 1024 * 1024,
    };

    Hooks.nccl_ag_calls = 0;
    Hooks.last_count = 0;
    Hooks.dtod_calls = 0;

    // 4 MiB + 16 B (> 4 MiB cap): must bypass chunked RoCE and invoke NCCL ring.
    const over_4mib: usize = 4 * 1024 * 1024 + 16;
    try h.iface().allGather(0x1000_0000, 0x2000_0000, over_4mib, .u8, null);
    try t.expectEqual(@as(u32, 1), Hooks.nccl_ag_calls);
    try t.expectEqual(over_4mib, Hooks.last_count);
    try t.expectEqual(@as(u32, 0), Hooks.dtod_calls);

    // world == 4 at 2 MiB: must also bypass chunked RoCE and invoke NCCL ring.
    fake_nccl.size = 4;
    const mid_2mib: usize = 2 * 1024 * 1024;
    try h.iface().allGather(0x1000_0000, 0x2000_0000, mid_2mib, .u8, null);
    try t.expectEqual(@as(u32, 2), Hooks.nccl_ag_calls);
    try t.expectEqual(mid_2mib, Hooks.last_count);
    try t.expectEqual(@as(u32, 0), Hooks.dtod_calls);

    // world == 2 at 2 MiB with s == peer_dst: must bypass chunked RoCE and invoke NCCL ring.
    fake_nccl.size = 2;
    try h.iface().allGather(0x2000_0000 + mid_2mib, 0x2000_0000, mid_2mib, .u8, null);
    try t.expectEqual(@as(u32, 3), Hooks.nccl_ag_calls);
    try t.expectEqual(mid_2mib, Hooks.last_count);
    try t.expectEqual(@as(u32, 0), Hooks.dtod_calls);
}

test "hybrid allGather routes 16 MiB prefill tensor through Direct-MR ring (zero SM) and falls back to NCCL under graph capture" {
    const t = std.testing;
    const cuda = @import("cuda");
    const dmr = @import("roce_direct_mr.zig");
    const Hooks = struct {
        var nccl_ag_calls: u32 = 0;
        var dtod_calls: u32 = 0;
        var launch_calls: u32 = 0;
        var capturing: cuda.abi.CaptureStatus = .none;

        fn ncclAg(_: DevicePtr, _: DevicePtr, _: usize, _: cuda.nccl.DataType, _: cuda.nccl.Comm, _: collective.Stream) callconv(.c) cuda.nccl.Result {
            nccl_ag_calls += 1;
            return 0;
        }
        fn dtod(_: DevicePtr, _: DevicePtr, _: usize, _: collective.Stream) callconv(.c) cuda.abi.Result {
            dtod_calls += 1;
            return cuda.abi.success;
        }
        fn launch(_: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, _: c_uint, _: collective.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            // Every Direct-MR sync launch must be strictly 1x1x1 grid x 1x1x1 block (zero SM payload work).
            if (gx != 1 or gy != 1 or gz != 1 or bx != 1 or by != 1 or bz != 1) return 1;
            launch_calls += 1;
            return cuda.abi.success;
        }
        fn isCapturing(_: collective.Stream, out: *cuda.abi.CaptureStatus) callconv(.c) cuda.abi.Result {
            out.* = capturing;
            return cuda.abi.success;
        }
    };

    var fake_drv: cuda.Driver = undefined;
    fake_drv.api.cuMemcpyDtoDAsync_v2 = Hooks.dtod;
    fake_drv.api.cuLaunchKernel = Hooks.launch;
    fake_drv.api.cuStreamIsCapturing = Hooks.isCapturing;

    var fake_nccl_lib: cuda.nccl.Library = undefined;
    fake_nccl_lib.api.ncclAllGather = Hooks.ncclAg;

    var fake_nccl: Nccl = .{
        .lib = &fake_nccl_lib,
        .d = &fake_drv,
        .comm = null,
        .me = 0,
        .size = 2,
        .scratch = undefined,
        .stream = undefined,
    };

    var fake_roce: Roce = undefined;
    fake_roce.me = 0;
    fake_roce.slot_bytes = 1024 * 1024;
    fake_roce.d = &fake_drv;

    var ctrl_mem: [4096]u8 align(dmr.page) = @splat(0);
    var dm: DirectMrRing = .{
        .me = 0,
        .layout = dmr.RingLayout.of(2 * 1024 * 1024),
        .watchdog_ns = dmr.default_watchdog_ns,
        .region = .{ .kind = .shm_test, .bytes = &ctrl_mem, .mapping = &ctrl_mem, .dev_ptr = 0x5000_0000 },
        .wire = .{ .shm = .{ .local = &ctrl_mem, .peer = &ctrl_mem, .layout = dmr.RingLayout.of(2 * 1024 * 1024), .health = dmr.RailHealth.init(2) } },
        .d = &fake_drv,
        .state = .{ .d = &fake_drv, .ptr = 0x6000_0000, .len = 16 },
        .f_doorbell = .{ .d = &fake_drv, .handle = @ptrFromInt(1) },
        .f_wait = .{ .d = &fake_drv, .handle = @ptrFromInt(2) },
        .f_release = .{ .d = &fake_drv, .handle = @ptrFromInt(3) },
    };

    var h: Hybrid = .{
        .small = .{ .roce = &fake_roce },
        .nccl = &fake_nccl,
        .max_bytes = 1024 * 1024,
        .direct_mr = &dm,
    };

    Hooks.nccl_ag_calls = 0;
    Hooks.dtod_calls = 0;
    Hooks.launch_calls = 0;
    Hooks.capturing = .none;

    // 16 MiB (8 chunks of 2 MiB): routed through Direct-MR CE + 1-thread sync kernels, 0 NCCL calls!
    const bytes_16m: usize = 16 * 1024 * 1024;
    try h.iface().allGather(0x1000_0000, 0x2000_0000, bytes_16m, .u8, @ptrFromInt(0x7));
    try t.expectEqual(@as(u32, 0), Hooks.nccl_ag_calls);
    // 8 stage + 1 self copy + 8 unstage = 17 CE copies; 8 x (doorbell + wait + release) = 24 1-thread launches.
    try t.expectEqual(@as(u32, 17), Hooks.dtod_calls);
    try t.expectEqual(@as(u32, 24), Hooks.launch_calls);

    // During CUDA graph capture: Direct-MR refuses cleanly with Unsupported -> Hybrid falls back to NCCL!
    Hooks.capturing = .active;
    try h.iface().allGather(0x1000_0000, 0x2000_0000, bytes_16m, .u8, @ptrFromInt(0x7));
    try t.expectEqual(@as(u32, 1), Hooks.nccl_ag_calls);
}
