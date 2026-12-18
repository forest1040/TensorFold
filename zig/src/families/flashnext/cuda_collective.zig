const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Multi-rank (TP=2 or TP=4) NCCL owner; nonblocking init and collectives observe peers and deadlines.
        const std = @import("std");
        const builtin = @import("builtin");
        const cuda = @import("cuda");
        const wire = @import("cuda_rank_wire.zig");
        const nccl = cuda.nccl;

        /// Mapped-host zero-copy /dev/shm Pow2-FP16 all-reduce for single-host non-P2P TP=2 (Volta PCIe).
        /// CUDA-Graph safe via GPU-resident d_epoch (zero host-baked epoch constants).
        pub const ShmTp = struct {
            pub const header_bytes: usize = 20480; // 16384B cache-line padded flags + 4096B abort/pad
            pub const slot_bytes: usize = 16 * 1024 * 1024; // 16 MiB per rank per slot (4 slots x 2 ranks = 128 MiB)
            pub const total_bytes: usize = header_bytes + 4 * 2 * slot_bytes;
            pub const default_max_bytes: usize = 64 * 1024 * 1024; // covers up to 8192-row prefill chunks

            d: *const cuda.Driver,
            host: []align(std.heap.page_size_min) u8,
            dev: u64,
            func: cuda.Function,
            bump_fn: cuda.Function,
            d_epoch: cuda.DeviceBuffer,
            rank: usize,
            max_bytes: usize = default_max_bytes,
            pdl: bool = false,

            const InitMsg = extern struct {
                ok: u32 = 0,
                pad: u32 = 0,
                path: [64]u8 = @splat(0),
            };

            const ReadyMsg = extern struct {
                ok: u32 = 0,
            };

            fn enabled() bool {
                if (comptime builtin.os.tag != .linux) return false;
                if (std.c.getenv("TF_FLASHNEXT_SHM_TP")) |raw| {
                    const s = std.mem.span(raw);
                    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
                    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
                }
                return cuda.kernels.built_sm != null and cuda.kernels.built_sm.? == 70;
            }

            fn maxBytes() usize {
                if (std.c.getenv("TF_FLASHNEXT_SHM_MAX_KB")) |raw| {
                    const s = std.mem.span(raw);
                    if (std.fmt.parseInt(usize, s, 10)) |kb| {
                        if (kb > 0 and kb <= 1024 * 1024) return kb * 1024;
                    } else |_| {}
                }
                return default_max_bytes;
            }

            pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, c: *Collective, stream: cuda.Stream, batch_mod: cuda.Module, pdl: bool) !?*ShmTp {
                if (comptime builtin.os.tag != .linux) return null;
                if (!enabled()) return null;
                const func = batch_mod.function("fn_shm_sum_f32_pow2") catch return null;
                const bump_fn = batch_mod.function("fn_shm_bump_epoch") catch return null;
                var mine: InitMsg = .{};
                var fd: std.posix.fd_t = -1;
                var mapped: ?[]align(std.heap.page_size_min) u8 = null;
                var registered = false;
                var dev_ptr: u64 = 0;
                var created_path: ?[:0]const u8 = null;
                var path_buf: [64]u8 = @splat(0);

                errdefer {
                    if (registered and mapped != null) _ = d.api.cuMemHostUnregister(mapped.?.ptr);
                    if (mapped) |m| std.posix.munmap(m);
                    if (fd >= 0) _ = std.c.close(fd);
                    if (created_path) |p| _ = std.c.unlink(p.ptr);
                }

                if (c.rank == 0) {
                    const pid = std.c.getpid();
                    const ts: u64 = @intCast(wire.now());
                    const raw = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "/dev/shm/tf_shm_tp_{d}_{x}", .{ pid, ts }) catch "";
                    if (raw.len > 0) {
                        path_buf[raw.len] = 0;
                        const slice: [:0]const u8 = path_buf[0..raw.len :0];
                        const ofd = std.c.open(slice.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
                        if (ofd >= 0) {
                            fd = ofd;
                            created_path = slice;
                            if (std.c.ftruncate(fd, @intCast(total_bytes)) == 0) {
                                if (std.posix.mmap(null, total_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0)) |m| {
                                    mapped = m;
                                    @memset(m[0..header_bytes], 0);
                                    const reg_flags: c_uint = cuda.abi.host_register_devicemap | 1;
                                    if (d.api.cuMemHostRegister_v2(m.ptr, total_bytes, reg_flags) == cuda.abi.success) {
                                        registered = true;
                                        if (d.api.cuMemHostGetDevicePointer_v2(&dev_ptr, m.ptr, 0) == cuda.abi.success) {
                                            mine.ok = 1;
                                            @memcpy(mine.path[0..slice.len], slice);
                                        }
                                    }
                                } else |_| {}
                            }
                        }
                    }
                }

                var msgs: [2]InitMsg = undefined;
                try c.gatherHost(InitMsg, d, stream, mine, &msgs);

                var r1_ok: ReadyMsg = .{ .ok = if (c.rank == 0) mine.ok else 0 };
                if (c.rank == 1 and msgs[0].ok == 1) {
                    const p: [*:0]const u8 = @ptrCast(&msgs[0].path);
                    const ofd = std.c.open(p, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
                    if (ofd >= 0) {
                        fd = ofd;
                        if (std.posix.mmap(null, total_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0)) |m| {
                            mapped = m;
                            const reg_flags: c_uint = cuda.abi.host_register_devicemap | 1;
                            if (d.api.cuMemHostRegister_v2(m.ptr, total_bytes, reg_flags) == cuda.abi.success) {
                                registered = true;
                                if (d.api.cuMemHostGetDevicePointer_v2(&dev_ptr, m.ptr, 0) == cuda.abi.success) {
                                    r1_ok.ok = 1;
                                }
                            }
                        } else |_| {}
                    }
                }

                var ready: [2]ReadyMsg = undefined;
                try c.gatherHost(ReadyMsg, d, stream, r1_ok, &ready);

                if (created_path) |p| {
                    _ = std.c.unlink(p.ptr);
                    created_path = null;
                }
                if (fd >= 0) {
                    _ = std.c.close(fd);
                    fd = -1;
                }

                if (ready[0].ok != 1 or ready[1].ok != 1 or mapped == null or !registered) {
                    if (registered and mapped != null) _ = d.api.cuMemHostUnregister(mapped.?.ptr);
                    if (mapped) |m| std.posix.munmap(m);
                    return null;
                }

                const init_ep: u64 = 1;
                var d_epoch = cuda.DeviceBuffer.fromHost(d, std.mem.asBytes(&init_ep)) catch {
                    if (registered and mapped != null) _ = d.api.cuMemHostUnregister(mapped.?.ptr);
                    if (mapped) |m| std.posix.munmap(m);
                    return null;
                };
                errdefer d_epoch.free();
                const s = try gpa.create(ShmTp);
                s.* = .{
                    .d = d,
                    .host = mapped.?,
                    .dev = dev_ptr,
                    .func = func,
                    .bump_fn = bump_fn,
                    .d_epoch = d_epoch,
                    .rank = c.rank,
                    .max_bytes = maxBytes(),
                    .pdl = pdl,
                };
                if (c.rank == 0) {
                    std.log.info("flashnext: TP=2 mapped-host /dev/shm Pow2-FP16 all-reduce active (slot={d} KiB, cap={d} KiB, device-epoch Graph-safe)", .{ slot_bytes / 1024, s.max_bytes / 1024 });
                }
                return s;
            }

            pub fn signalAbort(s: *ShmTp) void {
                const hdr: [*]volatile u64 = @ptrCast(@alignCast(s.host.ptr));
                hdr[2048] = 1;
            }

            pub fn deinit(s: *ShmTp, gpa: std.mem.Allocator) void {
                s.signalAbort();
                s.d_epoch.free();
                _ = s.d.api.cuMemHostUnregister(s.host.ptr);
                std.posix.munmap(s.host);
                gpa.destroy(s);
            }

            pub fn sumF32(s: *ShmTp, stream: cuda.Stream, values: u64, count: usize) !bool {
                const bytes = count * 4;
                if (bytes > s.max_bytes or values % 16 != 0) return false;
                // Pow2-FP16 packs 256 floats -> 528 bytes (~2.0625 B/elem); fallback FP32 uses 4 B/elem.
                const max_grps = slot_bytes / 528;
                const chunk_elems: usize = if (count >= 256 and (count % 256) == 0) max_grps * 256 else slot_bytes / 4;
                var off: usize = 0;
                while (off < count) {
                    const n = @min(count - off, chunk_elems);
                    var a: cuda.Args = .{};
                    a.add(values + off * 4);
                    a.add(s.dev);
                    a.add(@as(c_int, @intCast(n)));
                    a.add(@as(c_int, @intCast(s.rank)));
                    a.add(s.d_epoch.ptr);
                    a.add(@as(c_int, @intCast(slot_bytes)));
                    const threads: u32 = if (n <= 1024) 256 else 512;
                    const blocks: u32 = if (n <= 4096) 1 else if (n <= 32768) 4 else 16;
                    try cuda.launch.launch(s.func, .{ .pdl = s.pdl, .grid = .{ .x = blocks }, .block = .{ .x = threads } }, stream, &a);
                    if (blocks > 1) {
                        var b: cuda.Args = .{};
                        b.add(s.d_epoch.ptr);
                        try cuda.launch.launch(s.bump_fn, .{ .pdl = s.pdl, .grid = .{ .x = 1 }, .block = .{ .x = 1 } }, stream, &b);
                    }
                    off += n;
                }
                return true;
            }
        };

        const Advanced = struct {
            ncclCommInitRankConfig: *const fn (*nccl.Comm, c_int, nccl.UniqueId, c_int, *const anyopaque) callconv(.c) nccl.Result,
            ncclCommAbort: *const fn (nccl.Comm) callconv(.c) nccl.Result,
            ncclCommGetAsyncError: *const fn (nccl.Comm, *nccl.Result) callconv(.c) nccl.Result,
            ncclReduceScatter: @FieldType(nccl.Api, "ncclAllReduce"),
        };

        pub const Collective = struct {
            lib: nccl.Library,
            api: Advanced,
            comm: nccl.Comm = null,
            link: wire.Link,
            extra_links: [wire.max_peers - 1]wire.Link = @splat(wire.Link.invalid),
            extra_count: usize = 0,
            timeout_ms: u64,
            rank: usize = 0,
            world: usize = 2,
            failed: bool = false,
            round_graph: ?*@import("cuda_round_graph.zig").NS(S).Cache = null,
            roce: ?*cuda.roce.Gather = null,
            shm: ?*ShmTp = null,
            shm_gpa: ?std.mem.Allocator = null,

            /// `link` has completed the two-rank handshake; it stays owned by the caller.
            pub fn init(link: wire.Link, rank: usize, timeout_ms: u64) !Collective {
                return initWorld(wire.Peers.single(link), 2, rank, timeout_ms);
            }

            /// Multi-rank (TP=2 or TP=4) NCCL initialization over authenticated peer links owned by the caller.
            pub fn initWorld(peers: wire.Peers, world: usize, rank: usize, timeout_ms: u64) !Collective {
                if ((world != 2 and world != 4) or rank >= world or timeout_ms == 0) return error.BadRank;
                const want_links: usize = if (rank == 0) world - 1 else 1;
                if (peers.len != want_links) return error.BadRank;
                var c: Collective = .{
                    .lib = try nccl.Library.open(),
                    .api = undefined,
                    .link = peers.fds[0],
                    .extra_count = want_links - 1,
                    .timeout_ms = timeout_ms,
                    .rank = rank,
                    .world = world,
                };
                for (0..c.extra_count) |i| c.extra_links[i] = peers.fds[i + 1];
                errdefer c.lib.close();
                try c.lib.requireSupportedVersion();
                const info = @typeInfo(Advanced).@"struct";
                inline for (info.field_names, info.field_types) |name, T| @field(c.api, name) = c.lib.lib.lookup(T, name) orelse return error.MissingSymbol;
                var diag = cuda.p2p_report.begin(rank, world);
                defer diag.end();
                var id: nccl.UniqueId = undefined;
                const until = wire.deadline(timeout_ms);
                if (rank == 0) {
                    try c.lib.check(c.lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
                    for (peers.slice()) |l| try l.send(std.mem.asBytes(&id), until);
                } else try peers.leader().receive(std.mem.asBytes(&id), until);
                const loaded_ver = try c.lib.version();
                var config: nccl.Config = .{};
                var config227: nccl.ConfigV227 = .{ .version = @intCast(loaded_ver) };
                const cfg_ptr: *const anyopaque = if (loaded_ver >= 23000) @ptrCast(&config) else @ptrCast(&config227);
                errdefer c.abort();
                try c.submitted(c.api.ncclCommInitRankConfig(&c.comm, @intCast(world), id, @intCast(rank), cfg_ptr));
                try c.wait(null, until);
                cuda.p2p_report.afterInit(&diag, .{ .lib = &c.lib, .comm = c.comm }); // no driver here: no probe
                return c;
            }

            fn checkPeers(c: *const Collective) !void {
                try c.link.checkPeer();
                for (c.extra_links[0..c.extra_count]) |l| try l.checkPeer();
            }

            pub fn abort(c: *Collective) void {
                c.failed = true;
                if (c.shm) |s| s.signalAbort();
                if (c.round_graph) |graph| {
                    c.round_graph = null;
                    graph.clear();
                }
                if (c.comm) |comm| {
                    _ = c.api.ncclCommAbort(comm);
                    c.comm = null;
                }
            }

            pub fn deinit(c: *Collective) void {
                // Abort is local and also releases an idle communicator if its peer exited first.
                c.abort();
                if (c.roce) |g| {
                    c.roce = null;
                    g.deinit();
                }
                if (c.shm) |s| {
                    c.shm = null;
                    s.deinit(c.shm_gpa.?);
                }
                c.lib.close();
            }

            fn submitted(c: *Collective, result: nccl.Result) !void {
                if (result == 0 or result == 7) return;
                return c.lib.check(result, "NCCL nonblocking operation");
            }

            fn wait(c: *Collective, stream: ?cuda.Stream, until: u64) !void {
                errdefer c.abort();
                while (true) {
                    try c.checkPeers();
                    if (wire.now() >= until) return error.RankTimeout;
                    var state: nccl.Result = 0;
                    try c.lib.check(c.api.ncclCommGetAsyncError(c.comm, &state), "ncclCommGetAsyncError");
                    if (state != 0 and state != 7) return c.lib.check(state, "NCCL asynchronous operation");
                    if (state == 0) {
                        if (stream) |s| {
                            if (try s.done()) return;
                        } else return;
                    }
                    wire.pause();
                }
            }

            /// Wait at a host-visible boundary while retaining peer, asynchronous-error and timeout checks.
            pub fn finish(c: *Collective, stream: cuda.Stream) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                try c.wait(stream, wire.deadline(c.timeout_ms));
                if (c.roce) |g| g.check() catch |e| {
                    c.abort();
                    return e;
                };
            }

            /// Small gathers and FP32 sums up to `max_bytes` use direct RoCE writes when every rank reaches its peer.
            pub fn openRoce(c: *Collective, gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, max_bytes: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (c.roce != null or try cuda.peer_fabric_policy.forceHost()) return;
                c.roce = try cuda.roce.Gather.initOver(gpa, io, d, c, stream, cuda.roce.wanted(c.world), max_bytes);
                if (c.roce) |r| try cuda.peer_fabric_roce.verify(d, &c.lib, c.comm, c.rank, c.world, r);
            }

            /// Single-host mapped-host /dev/shm FP32 all-reduce fallback when RoCE is not present (e.g. Volta PCIe).
            pub fn openShm(c: *Collective, gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, batch_mod: cuda.Module, pdl: bool) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (c.roce != null or c.shm != null) return;
                c.shm = try ShmTp.init(gpa, d, c, stream, batch_mod, pdl);
                if (c.shm != null) c.shm_gpa = gpa;
            }

            /// Host-value all-gather over the nonblocking NCCL communicator (used by RoCE QP metadata exchange).
            pub fn gatherHost(c: *Collective, comptime T: type, d: *const cuda.Driver, stream: cuda.Stream, mine: T, out: []T) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (out.len != c.world) return error.BadRank;
                const size = @sizeOf(T);
                var dev = try cuda.DeviceBuffer.alloc(d, size * out.len);
                defer dev.free();
                errdefer c.abort();
                try dev.uploadAsync(c.rank * size, std.mem.asBytes(&mine), stream.handle);
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllGather(dev.ptr + c.rank * size, dev.ptr, size, .u8, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
                try c.finish(stream);
                try dev.download(0, std.mem.sliceAsBytes(out));
            }

            pub fn benchmarkShape(c: *Collective) !nccl.Shape {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                const actual = try c.lib.shape(c.comm);
                if (actual.world != c.world) return error.BadRank;
                return actual;
            }

            pub fn benchmarkGather(c: *Collective, comptime T: type, d: *const cuda.Driver, stream: cuda.Stream, mine: T, out: []T) !void {
                const shape = try c.benchmarkShape();
                if (out.len != shape.world or mine.rank != shape.rank) return error.BadRank;
                const size = @sizeOf(T);
                var dev = try cuda.DeviceBuffer.alloc(d, size * out.len);
                defer dev.free();
                errdefer c.abort();
                try dev.uploadAsync(shape.rank * size, std.mem.asBytes(&mine), stream.handle);
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllGather(dev.ptr + shape.rank * size, dev.ptr, size, .u8, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
                try c.finish(stream);
                try dev.download(0, std.mem.sliceAsBytes(out));
            }

            /// BF16 rank blocks are concatenated without an arithmetic reduction.
            pub fn gather(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize) !void {
                return c.gatherType(stream, local, out, count, .bf16);
            }

            /// FP32 rank blocks are concatenated without rounding or reduction.
            pub fn gatherF32(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize) !void {
                return c.gatherType(stream, local, out, count, .f32);
            }

            fn gatherType(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize, dtype: nccl.DataType) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (count == 0) return;
                if (c.roce) |g| {
                    const elem: usize = if (dtype == .bf16) 2 else 4;
                    const bytes = count * elem;
                    if (g.fits(bytes) and local % 16 == 0 and out % 16 == 0) {
                        errdefer c.abort();
                        try g.gather(stream.handle, local, out, bytes);
                        return;
                    }
                }
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllGather(local, out, count, dtype, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
            }

            pub fn broadcast(c: *Collective, stream: cuda.Stream, values: u64, bytes: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclBroadcast(values, values, bytes, .u8, 0, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
            }

            /// FP32 sum is enqueued on the compute stream; later kernels on that stream observe its result.
            pub fn sum(c: *Collective, stream: cuda.Stream, values: u64, count: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (count == 0) return;
                if (c.roce) |g| {
                    errdefer c.abort();
                    if (try g.sumF32(stream.handle, values, count * 4)) return;
                }
                if (c.shm) |s| {
                    errdefer c.abort();
                    if (try s.sumF32(stream, values, count)) return;
                }
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllReduce(values, values, count, .f32, .sum, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
            }

            /// sum's FP32 sum of block `rank` of `values`, left in place: a reduce-scatter.
            pub fn sumBlock(c: *Collective, stream: cuda.Stream, values: u64, count: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (count == 0) return;
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.api.ncclReduceScatter(values, values + c.rank * count * 4, count, .f32, .sum, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
            }
        };

        /// TF_ROCE_MAX_KB in KiB (default 4096): largest per-rank gather or FP32 sum carried by RoCE.
        pub fn roceBytes(text: ?[]const u8) !usize {
            const v = text orelse return 4096 << 10;
            const n = std.fmt.parseInt(usize, v, 10) catch return error.BadRoceCap;
            if (n == 0 or n > std.math.maxInt(u32) / 1024) return error.BadRoceCap;
            return std.math.mul(usize, n, 1024) catch return error.BadRoceCap;
        }

        test "flashnext TF_ROCE_MAX_KB parses default and valid KiB caps" {
            try std.testing.expectEqual(@as(usize, 4096 << 10), try roceBytes(null));
            try std.testing.expectEqual(@as(usize, 8192 << 10), try roceBytes("8192"));
            try std.testing.expectError(error.BadRoceCap, roceBytes("0"));
            try std.testing.expectError(error.BadRoceCap, roceBytes("bad"));
        }
    };
}
