//! SiOQ v0.9.2 Kimi K3.1 Pro Zero-Copy Loader + SiOQ-DynaMoE Adaptive Metal Residency Controller.
//!
//! Architecture:
//!   - Cold pack (`head.sioq`, `layer_000.sioq` .. `layer_092.sioq`): 16 KiB-aligned safetensors
//!     mapped zero-copy via `mtl.MappedFile` + `device.bufferNoCopy` (ZERO prepare.zig copies!).
//!     Large 2D projections are pre-interleaved Q8_0 (G64); routed experts are stacked 10-bit
//!     closed ring128 POP25 @ 1.005 bpw (~373.5 GiB total cold footprint).
//!   - Hot companion (`hot_mxfp4/layer_001.sioqhi` .. `layer_092.sioqhi`, SIOQHI01): opened with
//!     `O_RDONLY | F_NOCACHE` (NEVER mmap'd -> 0 B macOS UBC creep!). Each native lossless MXFP4
//!     expert is exactly 17,547,264 B (1,071 x 16 KiB Apple VM pages).
//!   - Wired Hot Pool: ONE fixed `MTLBuffer` pinned in `ResidencySet` (`TF_SIOQ_DYNAMOE_HOT_GIB`,
//!     default 64 GiB = 3,916 slots, 0 allocations after startup). Last `STAGING_SLOTS` (16) slots
//!     serve as zero-copy in-flight `pread` targets; ownership swaps atomically between GPU CBs!
const std = @import("std");
const mtl = @import("metal");
const st = @import("safetensors");
const config = @import("config.zig");
const store = @import("store.zig");
const kernels = @import("kernels.zig");
const header = @import("shard_header.zig");
const weights = @import("weights.zig");

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn usleep(usec: u32) c_int;

const O_RDONLY: c_int = 0x0000;
const O_WRONLY: c_int = 0x0001;
const O_CREAT: c_int = 0x0200;
const O_TRUNC: c_int = 0x0400;
const F_NOCACHE: c_int = 48;

fn monoNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const SpinLock = struct {
    state: std.atomic.Value(u32) = .init(0),
    pub fn lock(s: *SpinLock) void {
        while (s.state.swap(1, .acquire) != 0) std.atomic.spinLoopHint();
    }
    pub fn unlock(s: *SpinLock) void {
        s.state.store(0, .release);
    }
};

pub const MAX_LAYERS: usize = 93;
pub const MAX_EXPERTS: usize = 896;
pub const SLOT_BYTES: usize = 17_547_264; // 1,071 * 16 KiB exact!
pub const HALF_SLOT_BYTES: usize = SLOT_BYTES / 2; // 8,773,632 B (2x middle-layer v0.9.3 experts per MXFP4 slot!)
pub const HI_HDR_BYTES: usize = 16_384;
pub const STAGING_SLOTS: u32 = 32;
const Q_CAP: usize = 256;
const Q_MASK: usize = Q_CAP - 1;
const MIN_LAYER_FLOOR: u32 = 8;
const GRACE_STEPS: u64 = 48;

// SiOQ v0.9.3 canonical wire IDs (bit-exact with zig/src/core/sioq_loader.zig)
pub const TIER_MXFP4: u32 = 4;
pub const TIER_TRELLIS_I8: u32 = 6;
pub const TIER_PRQ_I8: u32 = 7;
pub const TIER_HSQ4: u32 = 18;
pub const CB_CPT_I8: u32 = 1;
pub const HI_KIND_FULL_REPLACE: u16 = 0;
pub const HI_KIND_REFINEMENT_PLANE: u16 = 1;
pub const HI_KIND_NEURON_SUBSLAB: u16 = 2;
pub const HI_KIND_RM13_HALFBIT: u16 = 3;
pub const SCALE_MODE_HI_ROW_F16: u16 = 11;
pub const SCALE_MODE_HI_G128_F16: u16 = 12;

// Exact byte offsets inside one 17,547,264-byte native MXFP4 expert record:
const OFF_W1P: usize = 0;
const OFF_W1S: usize = 5_505_024;
const OFF_W3P: usize = 5_849_088;
const OFF_W3S: usize = 11_354_112;
const OFF_W2P: usize = 11_698_176;
const OFF_W2S: usize = 17_203_200;

// Exact byte offsets inside one 8,773,632-byte v0.9.3 dual-slot (2.125 bpw CPT-I8 / PRQ-I8) record:
pub const HALF_OFF_W1P: usize = 0;
pub const HALF_OFF_W1S: usize = 2_752_512;
pub const HALF_OFF_W3P: usize = 2_924_544;
pub const HALF_OFF_W3S: usize = 5_677_056;
pub const HALF_OFF_W2P: usize = 5_849_088;
pub const HALF_OFF_W2S: usize = 8_601_600;

pub const HotFormat = enum(u8) {
    mxfp4 = 0, // Lossless native MXFP4 (4.25 bpw, SLOT_BYTES = 17_547_264)
    cpt_i8_2p25b = 1, // SiOQ v0.9.3 CPT-I8 + CurveTQ ROT_NONE (2.00/2.125/2.25 bpw)
    prq_i8_2b = 2, // SiOQ v0.9.3 PRQ-I8 stateless 16-bit seed (2.00 bpw)
    rm13_halfbit = 3, // SiOQ v0.9.3 RM(1,3) [8,4] +0.50 bpw companion plane
};

pub fn detectHotFormat(hot_tier: u32, companion_kind: u16, codebook: u32, slot_bytes: u32) HotFormat {
    if (companion_kind == HI_KIND_RM13_HALFBIT) return .rm13_halfbit;
    if (hot_tier == TIER_PRQ_I8) return .prq_i8_2b;
    if (hot_tier == TIER_TRELLIS_I8 or codebook == CB_CPT_I8) return .cpt_i8_2p25b;
    if (hot_tier == TIER_MXFP4 or slot_bytes == SLOT_BYTES) return .mxfp4;
    if (slot_bytes == HALF_SLOT_BYTES) return .cpt_i8_2p25b;
    return .mxfp4;
}

pub fn hotFormatTierCode(fmt: HotFormat) u32 {
    return switch (fmt) {
        .mxfp4 => 1,
        .cpt_i8_2p25b => 2,
        .prq_i8_2b => 3,
        .rm13_halfbit => 4,
    };
}

/// Optional 64-byte SiOQ v0.9.3 trailer immediately following `SioqHi01Header` in the 16 KiB header page.
pub const SioqHi01V093Ext = extern struct {
    magic: [8]u8, // "SIQ093\x00\x00"
    hot_tier: u32,
    companion_kind: u16,
    scale_mode: u16,
    codebook: u32,
    slot_pad_flags: u32, // SioqExpertSlot.pad bits[1:0]: 0=row f16, 1=g128 f16, 2=g64 f16
    off_w1p: u32,
    off_w1s: u32,
    off_w3p: u32,
    off_w3s: u32,
    off_w2p: u32,
    off_w2s: u32,
    reserved: [16]u8,
};

comptime {
    if (@sizeOf(SioqHi01V093Ext) != 64) @compileError("SioqHi01V093Ext must be 64 bytes");
    if (@sizeOf(SioqHi01Header) + @sizeOf(SioqHi01V093Ext) > HI_HDR_BYTES) @compileError("SioqHi01V093Ext exceeds 16 KiB header page");
}

/// Optional Metal pipeline handles for SiOQ v0.9.3 CPT-I8 and PRQ-I8 Hot-Hybrid-2.25b routed MoE kernels.
pub const V093Kernels = struct {
    xp_up_cpt_i8: [2]mtl.Pipeline,
    xp_down_cpt_i8: [2]mtl.Pipeline,
    xp_up_prq_i8: [2]mtl.Pipeline,
    xp_down_prq_i8: [2]mtl.Pipeline,

    pub fn init(device: mtl.Device, lib: mtl.Library) !V093Kernels {
        var k: V093Kernels = undefined;
        k.xp_up_cpt_i8[0] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_up_cpt_i8_r1", false);
        errdefer k.xp_up_cpt_i8[0].deinit();
        k.xp_up_cpt_i8[1] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_up_cpt_i8_r4", false);
        errdefer k.xp_up_cpt_i8[1].deinit();
        k.xp_down_cpt_i8[0] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_down_cpt_i8_r1", false);
        errdefer k.xp_down_cpt_i8[0].deinit();
        k.xp_down_cpt_i8[1] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_down_cpt_i8_r4", false);
        errdefer k.xp_down_cpt_i8[1].deinit();
        k.xp_up_prq_i8[0] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_up_prq_i8_r1", false);
        errdefer k.xp_up_prq_i8[0].deinit();
        k.xp_up_prq_i8[1] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_up_prq_i8_r4", false);
        errdefer k.xp_up_prq_i8[1].deinit();
        k.xp_down_prq_i8[0] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_down_prq_i8_r1", false);
        errdefer k.xp_down_prq_i8[0].deinit();
        k.xp_down_prq_i8[1] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_down_prq_i8_r4", false);
        return k;
    }

    pub fn initOptional(device: mtl.Device, lib: mtl.Library) ?V093Kernels {
        return init(device, lib) catch null;
    }

    pub fn deinit(self: *V093Kernels) void {
        for (&self.xp_up_cpt_i8) |*p| p.deinit();
        for (&self.xp_down_cpt_i8) |*p| p.deinit();
        for (&self.xp_up_prq_i8) |*p| p.deinit();
        for (&self.xp_down_prq_i8) |*p| p.deinit();
    }

    fn bindXp(e: mtl.ComputeEncoder, x: kernels.Ref, table: kernels.Ref, slots: kernels.Ref, nslots: kernels.Ref, pairs: kernels.Ref, out: kernels.Ref, a: kernels.SioqXpArgs) void {
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(table.buf, table.off, 1);
        e.setBuffer(slots.buf, slots.off, 2);
        e.setBuffer(nslots.buf, nslots.off, 3);
        e.setBuffer(pairs.buf, pairs.off, 4);
        e.setBuffer(out.buf, out.off, 5);
        e.setValue(a, 6);
    }

    pub fn dispatchUpCptI8(self: *const V093Kernels, e: mtl.ComputeEncoder, x: kernels.Ref, table: kernels.Ref, slots: kernels.Ref, nslots: kernels.Ref, pairs: kernels.Ref, out: kernels.Ref, ind: kernels.Ref, many: bool, a: kernels.SioqXpArgs) void {
        e.setPipeline(self.xp_up_cpt_i8[@intFromBool(many)]);
        bindXp(e, x, table, slots, nslots, pairs, out, a);
        e.dispatchIndirect(ind.buf, ind.off + 32, mtl.Size.of(256, 1, 1));
    }

    pub fn dispatchDownCptI8(self: *const V093Kernels, e: mtl.ComputeEncoder, x: kernels.Ref, table: kernels.Ref, slots: kernels.Ref, nslots: kernels.Ref, pairs: kernels.Ref, out: kernels.Ref, ind: kernels.Ref, many: bool, a: kernels.SioqXpArgs) void {
        e.setPipeline(self.xp_down_cpt_i8[@intFromBool(many)]);
        bindXp(e, x, table, slots, nslots, pairs, out, a);
        e.dispatchIndirect(ind.buf, ind.off + 48, mtl.Size.of(256, 1, 1));
    }

    pub fn dispatchUpPrqI8(self: *const V093Kernels, e: mtl.ComputeEncoder, x: kernels.Ref, table: kernels.Ref, slots: kernels.Ref, nslots: kernels.Ref, pairs: kernels.Ref, out: kernels.Ref, ind: kernels.Ref, many: bool, a: kernels.SioqXpArgs) void {
        e.setPipeline(self.xp_up_prq_i8[@intFromBool(many)]);
        bindXp(e, x, table, slots, nslots, pairs, out, a);
        e.dispatchIndirect(ind.buf, ind.off + 32, mtl.Size.of(256, 1, 1));
    }

    pub fn dispatchDownPrqI8(self: *const V093Kernels, e: mtl.ComputeEncoder, x: kernels.Ref, table: kernels.Ref, slots: kernels.Ref, nslots: kernels.Ref, pairs: kernels.Ref, out: kernels.Ref, ind: kernels.Ref, many: bool, a: kernels.SioqXpArgs) void {
        e.setPipeline(self.xp_down_prq_i8[@intFromBool(many)]);
        bindXp(e, x, table, slots, nslots, pairs, out, a);
        e.dispatchIndirect(ind.buf, ind.off + 48, mtl.Size.of(256, 1, 1));
    }

    pub fn dispatchUpForFormat(self: *const V093Kernels, fmt: HotFormat, e: mtl.ComputeEncoder, x: kernels.Ref, table: kernels.Ref, slots: kernels.Ref, nslots: kernels.Ref, pairs: kernels.Ref, out: kernels.Ref, ind: kernels.Ref, many: bool, a: kernels.SioqXpArgs) bool {
        switch (fmt) {
            .cpt_i8_2p25b => {
                self.dispatchUpCptI8(e, x, table, slots, nslots, pairs, out, ind, many, a);
                return true;
            },
            .prq_i8_2b => {
                self.dispatchUpPrqI8(e, x, table, slots, nslots, pairs, out, ind, many, a);
                return true;
            },
            else => return false,
        }
    }

    pub fn dispatchDownForFormat(self: *const V093Kernels, fmt: HotFormat, e: mtl.ComputeEncoder, x: kernels.Ref, table: kernels.Ref, slots: kernels.Ref, nslots: kernels.Ref, pairs: kernels.Ref, out: kernels.Ref, ind: kernels.Ref, many: bool, a: kernels.SioqXpArgs) bool {
        switch (fmt) {
            .cpt_i8_2p25b => {
                self.dispatchDownCptI8(e, x, table, slots, nslots, pairs, out, ind, many, a);
                return true;
            },
            .prq_i8_2b => {
                self.dispatchDownPrqI8(e, x, table, slots, nslots, pairs, out, ind, many, a);
                return true;
            },
            else => return false,
        }
    }
};

pub const Mode = enum {
    off, // Pure cold POP25 baseline (0 hot slots)
    static, // Pre-warmed static SIQSENS1 hot pool (no live swaps)
    adaptive, // Full live SiOQ-DynaMoE async F_NOCACHE pread promotion/eviction
};

pub const SioqHi01Header = extern struct {
    magic: [8]u8,
    version_major: u32,
    version_minor: u32,
    layer_id: u32,
    num_experts: u32,
    num_stored: u32,
    slot_bytes: u32,
    pop25_snr_db: f32,
    q8_snr_db: f32,
    expert_to_slot: [MAX_EXPERTS]u32,
    expert_score: [MAX_EXPERTS]f32,
    expert_err: [MAX_EXPERTS]f32,
    expert_sig: [MAX_EXPERTS]f32,
};

const Entry = struct {
    offset: usize,
    bytes: usize,
    dtype: store.DType,
    shape: [3]u32,
    rank: u8,
};

const ColdFile = struct {
    path: [:0]const u8,
    map: mtl.MappedFile,
    buffer: mtl.Buffer,
    entries: std.StringHashMapUnmanaged(Entry) = .empty,
};

pub const sioq_v098 = @import("sioq_v098.zig");

pub fn isSioqDir(io: std.Io, dir: []const u8, a: std.mem.Allocator) bool {
    if (sioq_v098.isCanonicalSioqDir(io, dir, a)) return true;
    const p = std.fs.path.join(a, &.{ dir, "head.sioq" }) catch return false;
    defer a.free(p);
    _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch return false;
    return true;
}

pub fn isCanonicalSioqDir(io: std.Io, dir: []const u8, a: std.mem.Allocator) bool {
    return sioq_v098.isCanonicalSioqDir(io, dir, a);
}

fn parseSioqHeader(a: std.mem.Allocator, bytes: []const u8) !std.StringHashMapUnmanaged(Entry) {
    if (bytes.len < 8) return error.BadSafetensors;
    const hlen = try st.headerSize(std.mem.readInt(u64, bytes[0..8], .little), bytes.len);
    const data = 8 + hlen;
    if (data % 8 != 0) return error.MisalignedShard;
    const parsed = try st.parseHeaderPrefix(a, bytes[8..data], bytes.len - data, "");
    var out: std.StringHashMapUnmanaged(Entry) = .empty;
    for (parsed.keys(), parsed.values()) |key, value| {
        if (value.rank > 3) continue;
        const dt: store.DType = switch (value.dtype) {
            .bf16 => .bf16,
            .f32 => .f32,
            .u8 => .u8,
            .i8 => .i8,
            .f16 => .f16,
            else => continue,
        };
        var e: Entry = .{
            .offset = data + value.begin,
            .bytes = value.end - value.begin,
            .dtype = dt,
            .shape = .{ 1, 1, 1 },
            .rank = value.rank,
        };
        for (value.shape[0..value.rank], 0..) |dim, i| {
            e.shape[i] = std.math.cast(u32, dim) orelse return error.BadSafetensors;
        }
        try out.put(a, key, e);
    }
    return out;
}

pub const SioqShards = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    device: mtl.Device,
    cfg: config.Config,
    files: std.ArrayList(ColdFile) = .empty,
    where: std.StringHashMapUnmanaged(u32) = .empty,
    total_cold_bytes: u64 = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, c: config.Config) !SioqShards {
        _ = io;
        var s = SioqShards{
            .gpa = gpa,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .device = device,
            .cfg = c,
        };
        errdefer s.deinit();
        const a = s.arena.allocator();

        // Load head.sioq + layer_000.sioq .. layer_{L-1}.sioq
        try s.addFile(a, try std.fs.path.joinZ(a, &.{ dir, "head.sioq" }));
        for (0..c.layers) |li| {
            const fname = try std.fmt.allocPrint(a, "layer_{d:0>3}.sioq", .{li});
            try s.addFile(a, try std.fs.path.joinZ(a, &.{ dir, fname }));
        }
        // Optional A/B overlay directory (e.g. TF_SIOQ_DENSE_Q4_DIR) for zero-risk Q4 dense testing!
        if (std.c.getenv("TF_SIOQ_DENSE_Q4_DIR")) |ov| {
            const ov_dir = std.mem.span(ov);
            if (ov_dir.len > 0) {
                const hp = try std.fs.path.joinZ(a, &.{ ov_dir, "head.sioq" });
                s.addFile(a, hp) catch {};
                for (0..c.layers) |li| {
                    const fname = try std.fmt.allocPrint(a, "layer_{d:0>3}.sioq", .{li});
                    const lp = try std.fs.path.joinZ(a, &.{ ov_dir, fname });
                    s.addFile(a, lp) catch {};
                }
            }
        }
        return s;
    }

    pub fn openOne(gpa: std.mem.Allocator, device: mtl.Device, path: []const u8, c: config.Config) !SioqShards {
        var s = SioqShards{
            .gpa = gpa,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .device = device,
            .cfg = c,
        };
        errdefer s.deinit();
        const a = s.arena.allocator();
        try s.addFile(a, try a.dupeSentinel(u8, path, 0));
        return s;
    }

    fn addFile(s: *SioqShards, a: std.mem.Allocator, path: [:0]const u8) !void {
        const map = try mtl.MappedFile.open(path);
        errdefer map.deinit();
        const entries = try parseSioqHeader(a, map.bytes[0..map.size]);
        const buffer = try s.device.bufferNoCopy(
            map.bytes.ptr,
            map.bytes.len,
            mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked,
        );
        const fidx: u32 = @intCast(s.files.items.len);
        try s.files.append(a, .{ .path = path, .map = map, .buffer = buffer, .entries = entries });
        s.total_cold_bytes += map.size;
        var it = entries.keyIterator();
        while (it.next()) |k| {
            try s.where.put(a, k.*, fidx);
        }
    }

    pub fn source(s: *SioqShards) store.Source {
        return .{ .ptr = s, .getFn = getFn };
    }

    fn lookup(s: *SioqShards, name: []const u8) ?struct { buf: mtl.Buffer, e: Entry } {
        const idx = s.where.get(name) orelse return null;
        const f = &s.files.items[idx];
        const e = f.entries.get(name) orelse return null;
        return .{ .buf = f.buffer, .e = e };
    }

    fn getFn(ptr: *anyopaque, name: []const u8, dtype: store.DType, shape: []const u32) anyerror!store.Tensor {
        const s: *SioqShards = @ptrCast(@alignCast(ptr));
        var name_buf: [256]u8 = undefined;

        // 0. Check for pre-interleaved Q4_0 (G32) pair: <name>.q4_w + <name>.q4_s
        if (dtype == .bf16 and shape.len == 2) {
            const q4w_name = std.fmt.bufPrint(&name_buf, "{s}.q4_w", .{name}) catch null;
            if (q4w_name) |q4wn| {
                if (s.lookup(q4wn)) |w_hit| {
                    var sc_buf: [256]u8 = undefined;
                    const q4s_name = try std.fmt.bufPrint(&sc_buf, "{s}.q4_s", .{name});
                    const s_hit = s.lookup(q4s_name) orelse return error.MissingTensor;
                    return .{
                        .ref = .{ .buf = w_hit.buf, .off = w_hit.e.offset },
                        .dtype = .u8,
                        .shape = .{ shape[0], shape[1], 1 },
                        .rank = 2,
                        .scale_ref = .{ .buf = s_hit.buf, .off = s_hit.e.offset },
                        .pre_interleaved = true,
                    };
                }
            }
            // 1. Check for pre-interleaved Q8_0 (G64) pair: <name>.q8_w + <name>.q8_s
            const qw_name = std.fmt.bufPrint(&name_buf, "{s}.q8_w", .{name}) catch null;
            if (qw_name) |qwn| {
                if (s.lookup(qwn)) |w_hit| {
                    var sc_buf: [256]u8 = undefined;
                    const qs_name = try std.fmt.bufPrint(&sc_buf, "{s}.q8_s", .{name});
                    const s_hit = s.lookup(qs_name) orelse return error.MissingTensor;
                    return .{
                        .ref = .{ .buf = w_hit.buf, .off = w_hit.e.offset },
                        .dtype = .i8,
                        .shape = w_hit.e.shape,
                        .rank = w_hit.e.rank,
                        .scale_ref = .{ .buf = s_hit.buf, .off = s_hit.e.offset },
                        .pre_interleaved = true,
                    };
                }
            }
            // 2. Check for pre-interleaved BF16: <name>.interleaved
            const il_name = std.fmt.bufPrint(&name_buf, "{s}.interleaved", .{name}) catch null;
            if (il_name) |iln| {
                if (s.lookup(iln)) |hit| {
                    return .{
                        .ref = .{ .buf = hit.buf, .off = hit.e.offset },
                        .dtype = hit.e.dtype,
                        .shape = hit.e.shape,
                        .rank = hit.e.rank,
                        .pre_interleaved = true,
                    };
                }
            }
        }

        // 3. Direct raw tensor lookup (norms, router bias, embed, kv_b, POP25 stacked experts, etc.)
        const hit = s.lookup(name) orelse {
            std.log.err("sioq pack missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        const t = store.Tensor{
            .ref = .{ .buf = hit.buf, .off = hit.e.offset },
            .dtype = hit.e.dtype,
            .shape = hit.e.shape,
            .rank = hit.e.rank,
        };
        if (shape.len == 0) {
            if (t.dtype != dtype) return error.TensorShape;
        } else try t.expect(dtype, shape);
        return t;
    }

    pub fn buffers(s: *const SioqShards, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        for (s.files.items) |f| try out.append(gpa, f.buffer);
    }

    pub fn deinit(s: *SioqShards) void {
        for (s.files.items) |f| {
            f.buffer.deinit();
            f.map.deinit();
        }
        s.arena.deinit();
    }
};

// ============================================================================
// SiOQ-DynaMoE Controller: Fixed Wired Hot Pool + Async F_NOCACHE pread Worker
// ============================================================================
const PromoReq = struct {
    layer: u16,
    expert: u16,
    file_slot: u32,
    pool_slot: u32,
};

const PromoDone = struct {
    layer: u16,
    expert: u16,
    pool_slot: u32,
    ok: bool,
    ns: u64,
};

const LayerHi = struct {
    fd: c_int = -1,
    num_stored: u32 = 0,
    pop25_snr_db: f32 = 0,
    hot_format: HotFormat = .mxfp4,
    hot_tier: u32 = TIER_MXFP4,
    companion_kind: u16 = HI_KIND_FULL_REPLACE,
    slot_pad_flags: u32 = 0,
    record_bytes: usize = SLOT_BYTES,
    off_w1p: usize = OFF_W1P,
    off_w1s: usize = OFF_W1S,
    off_w3p: usize = OFF_W3P,
    off_w3s: usize = OFF_W3S,
    off_w2p: usize = OFF_W2P,
    off_w2s: usize = OFF_W2S,
    expert_to_slot: [MAX_EXPERTS]u32 = @splat(0xFFFFFFFF),
    expert_score: [MAX_EXPERTS]f32 = @splat(0),
    cold_slots: [MAX_EXPERTS]kernels.SioqExpertSlot = undefined,
    hot_pool_idx: [MAX_EXPERTS]i32 = @splat(-1), // -1 if cold, >=0 pool slot index if hot
    inflight: [MAX_EXPERTS]bool = @splat(false),
    ewma: [MAX_EXPERTS]f32 = @splat(0),
    last_touch: [MAX_EXPERTS]u64 = @splat(0),
    promoted_at: [MAX_EXPERTS]u64 = @splat(0),
    hot_count: u32 = 0,
    budget: u32 = 0,
    layer_weight: f32 = 1.0,
    table_ptr: ?[*]kernels.SioqExpertSlot = null,
};

fn envFloat(name: [*:0]const u8, default_v: f32) f32 {
    const v = std.c.getenv(name) orelse return default_v;
    return std.fmt.parseFloat(f32, std.mem.span(v)) catch default_v;
}

fn envMode() Mode {
    const v = std.c.getenv("TF_SIOQ_DYNAMOE_MODE") orelse return .adaptive;
    const s = std.mem.span(v);
    if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "cold") or std.mem.eql(u8, s, "0")) return .off;
    if (std.mem.eql(u8, s, "static")) return .static;
    return .adaptive;
}

fn envHotGib() f64 {
    const v = std.c.getenv("TF_SIOQ_DYNAMOE_HOT_GIB") orelse return 72.0;
    const s = std.mem.span(v);
    return std.fmt.parseFloat(f64, s) catch 64.0;
}

fn envStatsPath() ?[]const u8 {
    const v = std.c.getenv("TF_SIOQ_DYNAMOE_STATS_PATH") orelse return null;
    const s = std.mem.span(v);
    return if (s.len > 0) s else null;
}

fn envHotDir() ?[]const u8 {
    const v = std.c.getenv("TF_SIOQ_DYNAMOE_HOT_DIR") orelse return null;
    const s = std.mem.span(v);
    return if (s.len > 0) s else null;
}

fn envProfilePath() ?[]const u8 {
    if (std.c.getenv("TF_SIOQ_DYNAMOE_PROFILE_PATH")) |v| {
        const s = std.mem.span(v);
        if (s.len > 0) return s;
    }
    if (std.c.getenv("TF_SIOQ_DYNAMOE_PROFILE")) |v| {
        const s = std.mem.span(v);
        if (s.len > 0) return s;
    }
    return null;
}

fn openHotLayer(hot_dir: ?[]const u8, model_dir: []const u8, li: usize) c_int {
    var path_buf: [512]u8 = undefined;
    if (hot_dir) |hd| {
        const candidates = .{
            "{s}/layer_{d:0>3}.sioqhi\x00",
            "{s}/layer_{d:0>3}.sioq-hi\x00",
            "{s}/hot_mxfp4/layer_{d:0>3}.sioqhi\x00",
        };
        inline for (candidates) |fmt| {
            if (std.fmt.bufPrint(&path_buf, fmt, .{ hd, li })) |p| {
                const fd = open(@ptrCast(p.ptr), O_RDONLY);
                if (fd >= 0) return fd;
            } else |_| {}
        }
    }
    const fallbacks = .{
        "{s}/hot_mxfp4/layer_{d:0>3}.sioqhi\x00",
        "{s}/layer_{d:0>3}.sioq-hi\x00",
    };
    inline for (fallbacks) |fmt| {
        if (std.fmt.bufPrint(&path_buf, fmt, .{ model_dir, li })) |p| {
            const fd = open(@ptrCast(p.ptr), O_RDONLY);
            if (fd >= 0) return fd;
        } else |_| {}
    }
    return -1;
}

fn preadAll(fd: c_int, dst: [*]u8, len: usize, off: u64) bool {
    var done: usize = 0;
    while (done < len) {
        const n = pread(fd, dst + done, len - done, @intCast(off + done));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

pub const Controller = struct {
    gpa: std.mem.Allocator,
    mode: Mode,
    num_layers: u32,
    num_experts: u32,
    hot_pool: ?mtl.Buffer = null,
    pool_gpu_base: u64 = 0,
    pool_cpu_base: ?[*]u8 = null,
    total_slots: u32 = 0,
    active_budget: u32 = 0,
    dyn_counts: mtl.Buffer, // [MAX_LAYERS * MAX_EXPERTS] u32 GPU telemetry
    layers: []LayerHi,
    v093_kernels: ?V093Kernels = null,

    // Free slot stack (protected by main thread only; worker only writes to assigned pool_slot!)
    free_slots: std.ArrayList(u32) = .empty,

    // Telemetry & Round 3 anti-thrashing parameters
    pop25_gain_up: f32 = 1.0,
    pop25_gain_dn: f32 = 1.0,
    min_hits: f32 = 4.0,
    hysteresis: f32 = 2.0,
    profile_loaded: bool = false,
    active_hot_total: u32 = 0,
    step_num: u64 = 0,
    total_routed: u64 = 0,
    total_hot_hits: u64 = 0,
    edge_routed: u64 = 0,
    edge_hot_hits: u64 = 0,
    mid_routed: u64 = 0,
    mid_hot_hits: u64 = 0,
    decode_routed: u64 = 0,
    decode_hot_hits: u64 = 0,
    promotions_submitted: u64 = 0,
    promotions_committed: u64 = 0,
    evictions: u64 = 0,
    gated_rejects: u64 = 0,
    pread_errors: u64 = 0,
    pread_total_ns: u64 = 0,
    pread_count: u64 = 0,

    // Async 2-thread pread worker queues (low NVMe QD contention -> ~2.6 ms pread!)
    lock: SpinLock = .{},
    req_q: [Q_CAP]PromoReq = undefined,
    req_head: usize = 0,
    req_tail: usize = 0,
    done_q: [Q_CAP]PromoDone = undefined,
    done_head: usize = 0,
    done_tail: usize = 0,
    stop_flag: std.atomic.Value(bool) = .init(false),
    workers: [2]?std.Thread = .{ null, null },

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, dir: []const u8, c: *const config.Config, graph_layers: []const weights.Layer) !*Controller {
        const self = try gpa.create(Controller);
        errdefer gpa.destroy(self);

        const mode = envMode();
        const hot_gib = if (mode == .off) 0.0 else @max(0.0, envHotGib());
        const want_bytes: u64 = @intFromFloat(hot_gib * @as(f64, 1 << 30));
        const total_slots: u32 = @intCast(want_bytes / SLOT_BYTES);
        const active_budget: u32 = if (total_slots > STAGING_SLOTS) total_slots - STAGING_SLOTS else total_slots;

        const dyn_counts = try device.buffer(MAX_LAYERS * MAX_EXPERTS * @sizeOf(u32), mtl.ResourceOptions.shared);
        errdefer dyn_counts.deinit();
        @memset(dyn_counts.slice(u32, MAX_LAYERS * MAX_EXPERTS), 0);

        const layers = try gpa.alloc(LayerHi, c.layers);
        errdefer gpa.free(layers);
        for (layers) |*l| l.* = .{};

        self.* = .{
            .gpa = gpa,
            .mode = mode,
            .num_layers = c.layers,
            .num_experts = c.experts,
            .dyn_counts = dyn_counts,
            .layers = layers,
            .total_slots = total_slots,
            .active_budget = active_budget,
            .pop25_gain_up = envFloat("TF_SIOQ_POP25_GAIN_UP", 1.0),
            .pop25_gain_dn = envFloat("TF_SIOQ_POP25_GAIN_DN", 1.0),
            .min_hits = envFloat("TF_SIOQ_DYNAMOE_MIN_HITS", 4.0),
            .hysteresis = envFloat("TF_SIOQ_DYNAMOE_HYST", 2.0),
        };

        // Snapshot cold POP25 tables & open per-layer SIOQHI01 companions with O_RDONLY | F_NOCACHE
        // Search order: TF_SIOQ_DYNAMOE_HOT_DIR (split shared hot repo) -> {model_dir}/hot_mxfp4/ -> {model_dir}/*.sioq-hi
        const hot_dir = envHotDir();
        var avail_hi_layers: u32 = 0;
        for (0..c.layers) |li| {
            if (!c.isMoe(@intCast(li))) continue;
            const moe = &graph_layers[li].mlp.moe;
            const tbl = moe.table.slice(kernels.SioqExpertSlot, c.experts);
            self.layers[li].table_ptr = tbl.ptr;
            @memcpy(self.layers[li].cold_slots[0..c.experts], tbl);

            if (mode == .off or total_slots == 0) continue;
            const fd = openHotLayer(hot_dir, dir, li);
            if (fd < 0) continue;
            _ = fcntl(fd, F_NOCACHE, @as(c_int, 1));
            var hdr: SioqHi01Header = undefined;
            if (!preadAll(fd, @ptrCast(&hdr), @sizeOf(SioqHi01Header), 0) or
                !std.mem.eql(u8, &hdr.magic, "SIOQHI01"))
            {
                _ = close(fd);
                continue;
            }
            var hot_fmt: HotFormat = .mxfp4;
            var hot_tier: u32 = TIER_MXFP4;
            var comp_kind: u16 = HI_KIND_FULL_REPLACE;
            var pad_flags: u32 = 0;
            var rec_bytes: usize = SLOT_BYTES;
            var ow1p: usize = OFF_W1P;
            var ow1s: usize = OFF_W1S;
            var ow3p: usize = OFF_W3P;
            var ow3s: usize = OFF_W3S;
            var ow2p: usize = OFF_W2P;
            var ow2s: usize = OFF_W2S;

            var ext: SioqHi01V093Ext = undefined;
            const has_v093_ext = preadAll(fd, @ptrCast(&ext), @sizeOf(SioqHi01V093Ext), @sizeOf(SioqHi01Header)) and
                std.mem.eql(u8, &ext.magic, "SIQ093\x00\x00");
            if (has_v093_ext) {
                if (hdr.slot_bytes == 0 or hdr.slot_bytes > SLOT_BYTES or ext.companion_kind > HI_KIND_RM13_HALFBIT) {
                    _ = close(fd);
                    continue;
                }
                hot_tier = ext.hot_tier;
                comp_kind = ext.companion_kind;
                hot_fmt = detectHotFormat(ext.hot_tier, ext.companion_kind, ext.codebook, hdr.slot_bytes);
                pad_flags = ext.slot_pad_flags;
                rec_bytes = hdr.slot_bytes;
                if (hot_fmt != .mxfp4) {
                    if (ext.off_w1s != 0 or ext.off_w3p != 0 or ext.off_w2p != 0) {
                        ow1p = ext.off_w1p;
                        ow1s = ext.off_w1s;
                        ow3p = ext.off_w3p;
                        ow3s = ext.off_w3s;
                        ow2p = ext.off_w2p;
                        ow2s = ext.off_w2s;
                    } else {
                        ow1p = HALF_OFF_W1P;
                        ow1s = HALF_OFF_W1S;
                        ow3p = HALF_OFF_W3P;
                        ow3s = HALF_OFF_W3S;
                        ow2p = HALF_OFF_W2P;
                        ow2s = HALF_OFF_W2S;
                    }
                }
            } else if (hdr.slot_bytes != SLOT_BYTES) {
                _ = close(fd);
                continue;
            }
            self.layers[li].fd = fd;
            self.layers[li].num_stored = hdr.num_stored;
            self.layers[li].pop25_snr_db = hdr.pop25_snr_db;
            self.layers[li].hot_format = hot_fmt;
            self.layers[li].hot_tier = hot_tier;
            self.layers[li].companion_kind = comp_kind;
            self.layers[li].slot_pad_flags = pad_flags;
            self.layers[li].record_bytes = rec_bytes;
            self.layers[li].off_w1p = ow1p;
            self.layers[li].off_w1s = ow1s;
            self.layers[li].off_w3p = ow3p;
            self.layers[li].off_w3s = ow3s;
            self.layers[li].off_w2p = ow2p;
            self.layers[li].off_w2s = ow2s;
            self.layers[li].expert_to_slot = hdr.expert_to_slot;
            self.layers[li].expert_score = hdr.expert_score;
            avail_hi_layers += 1;
        }

        // Allocate ONE fixed wired MTLBuffer hot pool (0 allocations after init!)
        if (mode != .off and total_slots > 0 and avail_hi_layers > 0) {
            const pool_bytes: usize = @as(usize, total_slots) * SLOT_BYTES;
            const buf = try device.buffer(pool_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            self.hot_pool = buf;
            self.pool_gpu_base = buf.gpuAddress();
            self.pool_cpu_base = buf.slice(u8, pool_bytes).ptr;

            try self.free_slots.ensureTotalCapacity(gpa, total_slots);
            var s_i: u32 = total_slots;
            while (s_i > 0) {
                s_i -= 1;
                self.free_slots.appendAssumeCapacity(s_i);
            }

            // SIQSENS1 cross-layer budget allocation: edge layers L1..8 & L85..92 get 2.0x weight!
            var total_w: f64 = 0.0;
            for (0..c.layers) |li| {
                if (self.layers[li].fd < 0) continue;
                const edge = (li <= 8 or li >= c.layers - 8);
                const w: f32 = if (edge) 2.0 else 1.0;
                self.layers[li].layer_weight = w;
                total_w += w;
            }
            var assigned: u32 = 0;
            for (0..c.layers) |li| {
                if (self.layers[li].fd < 0) continue;
                const w: f64 = self.layers[li].layer_weight;
                const b: u32 = @min(self.layers[li].num_stored, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(active_budget)) * w / total_w))));
                self.layers[li].budget = b;
                assigned += b;
            }
            // Distribute any rounding remainder to early layers
            for (0..c.layers) |li| {
                if (assigned >= active_budget) break;
                if (self.layers[li].fd >= 0 and self.layers[li].budget < self.layers[li].num_stored) {
                    self.layers[li].budget += 1;
                    assigned += 1;
                }
            }

            // Optional SIQPROF1 persistent warm-bank (333 KiB observed EWMA profile):
            // explicit TF_SIOQ_DYNAMOE_PROFILE[_PATH] takes precedence; otherwise auto-load read-only {model_dir}/warm.siqprof
            var prof_buf: ?[]f32 = null;
            defer if (prof_buf) |pb| gpa.free(pb);
            var pzb: [512]u8 = undefined;
            const prof_z: ?[]u8 = if (envProfilePath()) |ppath|
                (std.fmt.bufPrint(&pzb, "{s}\x00", .{ppath}) catch null)
            else
                (std.fmt.bufPrint(&pzb, "{s}/warm.siqprof\x00", .{dir}) catch null);
            if (prof_z) |pz| {
                const pfd = open(@ptrCast(pz.ptr), O_RDONLY);
                if (pfd >= 0) {
                    defer _ = close(pfd);
                    var magic: [8]u8 = undefined;
                    if (preadAll(pfd, &magic, 8, 0) and std.mem.eql(u8, &magic, "SIQPROF1")) {
                        const pb = try gpa.alloc(f32, MAX_LAYERS * MAX_EXPERTS);
                        if (preadAll(pfd, @ptrCast(pb.ptr), pb.len * @sizeOf(f32), 8)) {
                            prof_buf = pb;
                            self.profile_loaded = true;
                        } else {
                            gpa.free(pb);
                        }
                    }
                }
            }

            // Pre-warm all budgeted slots: ranked by SIQPROF1 observed EWMA if present, else SIOQHI01 static order!
            var prewarmed: u32 = 0;
            const t0 = monoNs();
            const Pick = struct { e: u16, fs: u32, sc: f32 };
            var picks: [MAX_EXPERTS]Pick = undefined;
            for (0..c.layers) |li| {
                const l = &self.layers[li];
                if (l.fd < 0 or l.budget == 0) continue;
                var np: usize = 0;
                for (0..c.experts) |e| {
                    const fs = l.expert_to_slot[e];
                    if (fs == 0xFFFFFFFF) continue;
                    const psc: f32 = if (prof_buf) |pb| pb[li * MAX_EXPERTS + e] else 0.0;
                    picks[np] = .{ .e = @intCast(e), .fs = fs, .sc = psc };
                    np += 1;
                }
                const slice = picks[0..np];
                if (prof_buf != null) {
                    std.mem.sort(Pick, slice, {}, struct {
                        fn gt(_: void, a: Pick, b: Pick) bool {
                            return if (a.sc != b.sc) a.sc > b.sc else a.fs < b.fs;
                        }
                    }.gt);
                } else {
                    std.mem.sort(Pick, slice, {}, struct {
                        fn lt(_: void, a: Pick, b: Pick) bool {
                            return a.fs < b.fs;
                        }
                    }.lt);
                }
                const want = @min(@as(usize, l.budget), np);
                // Sort the selected `want` items by ascending file_slot for fast sequential NVMe prewarm!
                const sel = slice[0..want];
                std.mem.sort(Pick, sel, {}, struct {
                    fn lt(_: void, a: Pick, b: Pick) bool {
                        return a.fs < b.fs;
                    }
                }.lt);
                for (sel) |pk| {
                    const pslot = self.free_slots.pop() orelse break;
                    const dst = self.pool_cpu_base.? + @as(usize, pslot) * SLOT_BYTES;
                    const file_off: u64 = HI_HDR_BYTES + @as(u64, pk.fs) * @as(u64, l.record_bytes);
                    if (preadAll(l.fd, dst, l.record_bytes, file_off)) {
                        self.installHot(@intCast(li), pk.e, pslot);
                        l.ewma[pk.e] = @min(40.0, @max(8.0, pk.sc * 0.15));
                        l.promoted_at[pk.e] = 0;
                        prewarmed += 1;
                    } else {
                        self.free_slots.appendAssumeCapacity(pslot);
                        self.pread_errors += 1;
                    }
                }
            }
            const dt_ms = @as(f64, @floatFromInt(monoNs() - t0)) / 1e6;
            std.log.info("SiOQ-DynaMoE v0.9.2 R3: mode={s} pool={d:.2} GiB ({d} slots, {d} prewarmed across {d} layers in {d:.0} ms, 2w F_NOCACHE=1, prof={} min_hits={d:.1} hyst={d:.2} gain={d:.2}/{d:.2})", .{
                @tagName(mode),
                @as(f64, @floatFromInt(pool_bytes)) / @as(f64, 1 << 30),
                total_slots,
                prewarmed,
                avail_hi_layers,
                dt_ms,
                self.profile_loaded,
                self.min_hits,
                self.hysteresis,
                self.pop25_gain_up,
                self.pop25_gain_dn,
            });

            // Start 4 async F_NOCACHE pread worker threads if adaptive mode
            if (mode == .adaptive) {
                for (0..self.workers.len) |wi| {
                    self.workers[wi] = try std.Thread.spawn(.{}, workerMain, .{self});
                }
            }
        } else {
            std.log.info("SiOQ-DynaMoE v0.9.2: mode={s} (pure cold POP25 baseline, 0 hot slots)", .{@tagName(mode)});
        }

        return self;
    }

    pub fn attachV093Kernels(self: *Controller, device: mtl.Device, lib: mtl.Library) bool {
        if (self.v093_kernels != null) return true;
        self.v093_kernels = V093Kernels.initOptional(device, lib);
        return self.v093_kernels != null;
    }

    pub fn layerHotFormat(self: *const Controller, li: usize) HotFormat {
        if (li >= self.layers.len) return .mxfp4;
        return self.layers[li].hot_format;
    }

    fn hotSlotEntry(self: *const Controller, pslot: u32) kernels.SioqExpertSlot {
        const base = self.pool_gpu_base + @as(u64, pslot) * SLOT_BYTES;
        return .{
            .w1p = base + OFF_W1P,
            .w1s = base + OFF_W1S,
            .w3p = base + OFF_W3P,
            .w3s = base + OFF_W3S,
            .w2p = base + OFF_W2P,
            .w2s = base + OFF_W2S,
            .tier = 1,
            .pad = 0,
        };
    }

    fn hotSlotEntryForLayer(self: *const Controller, li: u32, pslot: u32) kernels.SioqExpertSlot {
        const l = &self.layers[li];
        if (l.hot_format == .mxfp4) return self.hotSlotEntry(pslot);
        const base = self.pool_gpu_base + @as(u64, pslot) * SLOT_BYTES;
        return .{
            .w1p = base + l.off_w1p,
            .w1s = base + l.off_w1s,
            .w3p = base + l.off_w3p,
            .w3s = base + l.off_w3s,
            .w2p = base + l.off_w2p,
            .w2s = base + l.off_w2s,
            .tier = hotFormatTierCode(l.hot_format),
            .pad = l.slot_pad_flags,
        };
    }

    fn installHot(self: *Controller, li: u32, e: u32, pslot: u32) void {
        const l = &self.layers[li];
        l.hot_pool_idx[e] = @intCast(pslot);
        l.hot_count += 1;
        self.active_hot_total += 1;
        l.last_touch[e] = self.step_num;
        l.promoted_at[e] = self.step_num;
        if (l.table_ptr) |tbl| tbl[e] = self.hotSlotEntryForLayer(li, pslot);
    }

    const Victim = struct { layer: u32, expert: u32, score: f32 };

    // Global Dynamic Pool victim selector: protects MIN_LAYER_FLOOR per layer and GRACE_STEPS after promotion!
    fn findGlobalVictim(self: *const Controller) ?Victim {
        var best: ?Victim = null;
        var best_touch: u64 = std.math.maxInt(u64);
        for (0..self.num_layers) |li| {
            const l = &self.layers[li];
            if (l.table_ptr == null or l.hot_count <= MIN_LAYER_FLOOR) continue;
            const lw = l.layer_weight;
            for (0..self.num_experts) |e| {
                if (l.hot_pool_idx[e] < 0) continue;
                if (self.step_num < l.promoted_at[e] + GRACE_STEPS) continue;
                const sc = l.ewma[e] * lw;
                const better = if (best) |b|
                    (sc < b.score or (sc == b.score and l.last_touch[e] < best_touch))
                else
                    true;
                if (better) {
                    best = .{ .layer = @intCast(li), .expert = @intCast(e), .score = sc };
                    best_touch = l.last_touch[e];
                }
            }
        }
        return best;
    }

    fn evictSpecific(self: *Controller, li: u32, ve: u32) u32 {
        const l = &self.layers[li];
        const pslot: u32 = @intCast(l.hot_pool_idx[ve]);
        l.hot_pool_idx[ve] = -1;
        l.hot_count -= 1;
        self.active_hot_total -= 1;
        if (l.table_ptr) |tbl| tbl[ve] = l.cold_slots[ve];
        self.evictions += 1;
        return pslot;
    }

    fn workerMain(self: *Controller) void {
        while (!self.stop_flag.load(.acquire)) {
            var got = false;
            var req: PromoReq = undefined;
            self.lock.lock();
            if (self.req_head != self.req_tail) {
                req = self.req_q[self.req_head & Q_MASK];
                self.req_head += 1;
                got = true;
            }
            self.lock.unlock();
            if (!got) {
                _ = usleep(250);
                continue;
            }
            const l = &self.layers[req.layer];
            const dst = self.pool_cpu_base.? + @as(usize, req.pool_slot) * SLOT_BYTES;
            const file_off: u64 = HI_HDR_BYTES + @as(u64, req.file_slot) * @as(u64, l.record_bytes);
            const t0 = monoNs();
            const ok = preadAll(l.fd, dst, l.record_bytes, file_off);
            const ns: u64 = monoNs() - t0;

            self.lock.lock();
            const idx = self.done_tail & Q_MASK;
            self.done_q[idx] = .{ .layer = req.layer, .expert = req.expert, .pool_slot = req.pool_slot, .ok = ok, .ns = ns };
            self.done_tail += 1;
            self.lock.unlock();
        }
    }

    /// Called right after GPU `cb.wait()` (between command buffers -> 100% race-free!).
    pub fn onRoundComplete(self: *Controller) void {
        self.step_num += 1;
        const counts = self.dyn_counts.slice(u32, MAX_LAYERS * MAX_EXPERTS);

        // 1. Commit any completed async promotions cleanly between CBs (with global victim re-check!)
        if (self.mode == .adaptive and self.hot_pool != null) {
            while (true) {
                var has_done = false;
                var done: PromoDone = undefined;
                self.lock.lock();
                if (self.done_head != self.done_tail) {
                    done = self.done_q[self.done_head & Q_MASK];
                    self.done_head += 1;
                    has_done = true;
                }
                self.lock.unlock();
                if (!has_done) break;
                const l = &self.layers[done.layer];
                l.inflight[done.expert] = false;
                self.pread_total_ns += done.ns;
                self.pread_count += 1;
                if (!done.ok or l.hot_pool_idx[done.expert] >= 0) {
                    if (!done.ok) self.pread_errors += 1;
                    self.free_slots.appendAssumeCapacity(done.pool_slot);
                    continue;
                }
                if (self.active_hot_total >= self.active_budget) {
                    const cand_sc = l.ewma[done.expert] * l.layer_weight;
                    if (self.findGlobalVictim()) |vic| {
                        if (cand_sc < vic.score * self.hysteresis) {
                            // Fails hysteresis bar against current global victim -> abort without thrashing!
                            self.gated_rejects += 1;
                            self.free_slots.appendAssumeCapacity(done.pool_slot);
                            continue;
                        }
                        const vslot = self.evictSpecific(vic.layer, vic.expert);
                        self.free_slots.appendAssumeCapacity(vslot);
                    } else {
                        self.gated_rejects += 1;
                        self.free_slots.appendAssumeCapacity(done.pool_slot);
                        continue;
                    }
                }
                self.installHot(done.layer, done.expert, done.pool_slot);
                self.promotions_committed += 1;
            }
        }

        // 2. Harvest GPU routing telemetry from dyn_counts & pick top GATED cold misses!
        const Cand = struct { layer: u16, expert: u16, score: f32, fslot: u32 };
        var cands: [STAGING_SLOTS]Cand = undefined;
        var n_cands: usize = 0;
        var step_routed: u64 = 0;
        var step_hot_hits: u64 = 0;

        // Compute current global victim threshold ONCE per step for fast O(1) admission gating!
        const vic_thresh: f32 = if (self.mode == .adaptive and self.active_hot_total >= self.active_budget) blk: {
            if (self.findGlobalVictim()) |v| break :blk v.score * self.hysteresis else break :blk std.math.inf(f32);
        } else 0.0;

        for (0..self.num_layers) |li| {
            const l = &self.layers[li];
            if (l.table_ptr == null) continue;
            const base = li * self.num_experts;
            const is_edge = (li <= 8 or li >= self.num_layers - 8);
            // Slow EWMA decay every 64 steps (*= 0.96 -> ~1,080-step half-life keeps global hubs pinned!)
            if ((self.step_num & 63) == 0) {
                for (0..self.num_experts) |e| l.ewma[e] *= 0.96;
            }
            for (0..self.num_experts) |e| {
                const cnt = counts[base + e];
                if (cnt == 0) continue;
                counts[base + e] = 0;
                step_routed += cnt;
                self.total_routed += cnt;
                if (is_edge) self.edge_routed += cnt else self.mid_routed += cnt;
                // Sublinear prefill EWMA cap: 1:1 during c=1..4 decode, sqrt-damped on 256-row prefill chunks!
                const inc: f32 = if (cnt <= 4) @floatFromInt(cnt) else 2.0 + @sqrt(@as(f32, @floatFromInt(cnt)));
                l.ewma[e] += inc;
                l.last_touch[e] = self.step_num;
                if (l.hot_pool_idx[e] >= 0) {
                    step_hot_hits += cnt;
                    self.total_hot_hits += cnt;
                    if (is_edge) self.edge_hot_hits += cnt else self.mid_hot_hits += cnt;
                } else if (self.mode == .adaptive and l.fd >= 0 and !l.inflight[e]) {
                    const fs = l.expert_to_slot[e];
                    if (fs != 0xFFFFFFFF and l.ewma[e] >= self.min_hits) {
                        const pr = l.ewma[e] * l.layer_weight;
                        if (pr >= vic_thresh) {
                            if (n_cands < cands.len) {
                                cands[n_cands] = .{ .layer = @intCast(li), .expert = @intCast(e), .score = pr, .fslot = fs };
                                n_cands += 1;
                            } else {
                                var min_i: usize = 0;
                                for (1..cands.len) |ci| if (cands[ci].score < cands[min_i].score) {
                                    min_i = ci;
                                };
                                if (pr > cands[min_i].score) {
                                    cands[min_i] = .{ .layer = @intCast(li), .expert = @intCast(e), .score = pr, .fslot = fs };
                                }
                            }
                        }
                    }
                }
            }
        }
        if (step_routed <= 8192) {
            self.decode_routed += step_routed;
            self.decode_hot_hits += step_hot_hits;
        }

        // 3. Prefill-burst (up to 12) vs Decode (up to 4) gated async pread dispatch with monotonic threshold!
        const max_wave: usize = if (step_routed > 8192) 12 else 4;
        if (self.mode == .adaptive and n_cands > 0 and self.free_slots.items.len > 0) {
            // Sort candidates descending by priority so strongest misses get dispatched first
            const slice = cands[0..n_cands];
            std.mem.sort(Cand, slice, {}, struct {
                fn gt(_: void, a: Cand, b: Cand) bool {
                    return a.score > b.score;
                }
            }.gt);
            self.lock.lock();
            var dispatched: usize = 0;
            var eff_thresh = vic_thresh;
            for (slice) |cd| {
                if (dispatched >= max_wave) break;
                if (cd.score < eff_thresh) break;
                if (self.free_slots.items.len == 0) break;
                if ((self.req_tail - self.req_head) >= Q_CAP - 4) break;
                const pslot = self.free_slots.pop().?;
                self.layers[cd.layer].inflight[cd.expert] = true;
                self.req_q[self.req_tail & Q_MASK] = .{
                    .layer = cd.layer,
                    .expert = cd.expert,
                    .file_slot = cd.fslot,
                    .pool_slot = pslot,
                };
                self.req_tail += 1;
                self.promotions_submitted += 1;
                dispatched += 1;
                if (eff_thresh > 0.0) eff_thresh *= 1.05;
            }
            self.lock.unlock();
        }

        // Periodically flush stats JSON & SIQPROF1 warm-bank profile
        if ((self.step_num & 31) == 0) self.dumpStats();
        if (self.mode == .adaptive and (self.step_num & 63) == 0) self.saveProfile();
    }

    pub fn saveProfile(self: *const Controller) void {
        const path = envProfilePath() orelse return;
        var pbuf: [512]u8 = undefined;
        const pz = std.fmt.bufPrint(&pbuf, "{s}\x00", .{path}) catch return;
        const fd = open(@ptrCast(pz.ptr), O_WRONLY | O_CREAT | O_TRUNC, @as(c_int, 0o644));
        if (fd < 0) return;
        defer _ = close(fd);
        const magic = "SIQPROF1";
        _ = write(fd, magic.ptr, 8);
        const zeros: [MAX_EXPERTS]f32 = @splat(0.0);
        for (0..MAX_LAYERS) |li| {
            const ptr: [*]const u8 = if (li < self.layers.len) @ptrCast(&self.layers[li].ewma[0]) else @ptrCast(&zeros[0]);
            _ = write(fd, ptr, MAX_EXPERTS * @sizeOf(f32));
        }
    }

    pub fn dumpStats(self: *const Controller) void {
        const path = envStatsPath() orelse return;
        const hit_rate: f64 = if (self.total_routed > 0)
            @as(f64, @floatFromInt(self.total_hot_hits)) / @as(f64, @floatFromInt(self.total_routed))
        else
            0.0;
        const edge_hr: f64 = if (self.edge_routed > 0)
            @as(f64, @floatFromInt(self.edge_hot_hits)) / @as(f64, @floatFromInt(self.edge_routed))
        else
            0.0;
        const mid_hr: f64 = if (self.mid_routed > 0)
            @as(f64, @floatFromInt(self.mid_hot_hits)) / @as(f64, @floatFromInt(self.mid_routed))
        else
            0.0;
        const dec_hr: f64 = if (self.decode_routed > 0)
            @as(f64, @floatFromInt(self.decode_hot_hits)) / @as(f64, @floatFromInt(self.decode_routed))
        else
            0.0;
        const avg_ms: f64 = if (self.pread_count > 0)
            (@as(f64, @floatFromInt(self.pread_total_ns)) / @as(f64, @floatFromInt(self.pread_count))) / 1e6
        else
            0.0;
        var buf: [1536]u8 = undefined;
        const json = std.fmt.bufPrint(&buf,
            \\{{"mode":"{s}","total_slots":{d},"active_budget":{d},"active_hot":{d},"pool_gib":{d:.2},"profile_loaded":{},"pop25_gain_up":{d:.2},"pop25_gain_dn":{d:.2},"steps":{d},"total_routed":{d},"total_hot_hits":{d},"hit_rate":{d:.4},"decode_hit_rate":{d:.4},"edge_hit_rate":{d:.4},"mid_hit_rate":{d:.4},"promotions_submitted":{d},"promotions_committed":{d},"evictions":{d},"gated_rejects":{d},"avg_pread_ms":{d:.3},"pread_errors":{d}}}
            \\
        , .{
            @tagName(self.mode),
            self.total_slots,
            self.active_budget,
            self.active_hot_total,
            @as(f64, @floatFromInt(@as(u64, self.total_slots) * SLOT_BYTES)) / @as(f64, 1 << 30),
            self.profile_loaded,
            self.pop25_gain_up,
            self.pop25_gain_dn,
            self.step_num,
            self.total_routed,
            self.total_hot_hits,
            hit_rate,
            dec_hr,
            edge_hr,
            mid_hr,
            self.promotions_submitted,
            self.promotions_committed,
            self.evictions,
            self.gated_rejects,
            avg_ms,
            self.pread_errors,
        }) catch return;
        var pbuf: [512]u8 = undefined;
        const pz = std.fmt.bufPrint(&pbuf, "{s}\x00", .{path}) catch return;
        const fd = open(@ptrCast(pz.ptr), O_WRONLY | O_CREAT | O_TRUNC, @as(c_int, 0o644));
        if (fd >= 0) {
            _ = write(fd, json.ptr, json.len);
            _ = close(fd);
        }
    }

    pub fn buffers(self: *const Controller, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try out.append(gpa, self.dyn_counts);
        if (self.hot_pool) |b| try out.append(gpa, b);
    }

    pub fn deinit(self: *Controller) void {
        self.dumpStats();
        if (self.mode == .adaptive) self.saveProfile();
        self.stop_flag.store(true, .release);
        for (&self.workers) |*w| if (w.*) |th| {
            th.join();
            w.* = null;
        };
        for (self.layers) |l| if (l.fd >= 0) {
            _ = close(l.fd);
        };
        if (self.v093_kernels) |*vk| vk.deinit();
        if (self.hot_pool) |b| b.deinit();
        self.dyn_counts.deinit();
        self.free_slots.deinit(self.gpa);
        self.gpa.free(self.layers);
        self.gpa.destroy(self);
    }
};

test "kimi_k3 sioq_dynamoe v0.9.3 HotFormat detection and dual-slot layout" {
    try std.testing.expectEqual(@as(usize, SLOT_BYTES), HALF_SLOT_BYTES * 2);
    try std.testing.expectEqual(HotFormat.mxfp4, detectHotFormat(TIER_MXFP4, HI_KIND_FULL_REPLACE, 0, SLOT_BYTES));
    try std.testing.expectEqual(HotFormat.cpt_i8_2p25b, detectHotFormat(TIER_TRELLIS_I8, HI_KIND_FULL_REPLACE, CB_CPT_I8, HALF_SLOT_BYTES));
    try std.testing.expectEqual(HotFormat.prq_i8_2b, detectHotFormat(TIER_PRQ_I8, HI_KIND_FULL_REPLACE, 0, HALF_SLOT_BYTES));
    try std.testing.expectEqual(HotFormat.rm13_halfbit, detectHotFormat(TIER_TRELLIS_I8, HI_KIND_RM13_HALFBIT, CB_CPT_I8, HALF_SLOT_BYTES));
    try std.testing.expectEqual(@as(u32, 1), hotFormatTierCode(.mxfp4));
    try std.testing.expectEqual(@as(u32, 2), hotFormatTierCode(.cpt_i8_2p25b));
    try std.testing.expectEqual(@as(u32, 3), hotFormatTierCode(.prq_i8_2b));
    try std.testing.expectEqual(@as(u32, 4), hotFormatTierCode(.rm13_halfbit));
}
