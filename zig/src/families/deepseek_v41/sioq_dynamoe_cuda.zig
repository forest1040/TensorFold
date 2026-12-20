//! SiOQ v0.9.3 DeepSeek-V4.1-Flash Expert-Parallel Cold CPT-I8 CurveTQ + Optional DynaMoE Hot MXFP4 CUDA Runtime.
//!
//! Designed for 2x NVIDIA DGX Spark GB10 (sm_121a, 128 GB unified each, world=2) and also works at world=1 or 4:
//!   - Cold Tier (`moe_pop25-00000..NN.sioq`, SIOQ0001 v0.9.3):
//!       Rank `r` loads ONLY its Expert-Parallel slice `[r * E/world, (r+1) * E/world)` (192 experts/layer at TP2),
//!       streamed in 64 MiB chunks with `POSIX_FADV_DONTNEED` so OS page cache stays near 0 B on unified memory.
//!   - Optional Hot Lossless Companion (`hot_mxfp4/layer_00..39.sioqhi`, SIOQHI01):
//!       Validated against cold `weights_sha256` (CRC32C, 64 KiB aligned). Single fixed GPU `hot_pool` budgeted by
//!       `TF_DSV41_DYNAMOE_HOT_GIB` (default 20 GiB/rank on GB10) with `TF_DSV41_DYNAMOE_MODE=adaptive|hot|static|cold|off`.
//!       Hot experts run through sm_121a hardware block-scaled MXFP4 Tensor Core MMA; cold experts run through
//!       shared-memory `CPT_LUT12` CurveTQ kernels; both write BF16 partials to the same `L.rel.ypart` buffer.
const std = @import("std");
const builtin = @import("builtin");
const quiet = builtin.is_test;
const cuda = @import("cuda");
const core = @import("core");
const tp = @import("tp");
const sioq = core.sioq_loader;
const proto = core.sioq_dynamoe_proto;
const dk = @import("dsv41_kernels");
const Config = @import("config.zig").Config;
const engram_rows = @import("engram_rows_linux.zig");

const HotExpertPtrs = dk.release.sioq.HotExpertPtrs;
pub const CptExpertMeta = dk.release.sioq.CptExpertMeta;
pub const CPT_EXPERT_ELIDED_OFF: u64 = dk.release.sioq.CPT_EXPERT_ELIDED_OFF;

const c_io = struct {
    extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn usleep(usec: u32) c_int;
};

const linux_fadv = if (builtin.os.tag == .linux) struct {
    extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
    pub const DONTNEED: c_int = 4;
    pub fn drop(fd: c_int, off: u64, len: u64) void {
        if (fd < 0 or len == 0) return;
        _ = posix_fadvise(fd, @intCast(off), @intCast(len), DONTNEED);
    }
} else struct {
    pub fn drop(_: c_int, _: u64, _: u64) void {}
};

const O_RDONLY: c_int = 0;
const SEEK_END: c_int = 2;
const SIOQ_ROT_NONE: u32 = 0;
const STREAM_CHUNK: usize = 64 * 1024 * 1024;
const HOST_ALLOC_PORTABLE: c_uint = 1;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;

pub const MAX_LAYERS: usize = 64;
pub const STAGING_SLOTS: u32 = 64;
pub const MAX_WORKERS: usize = 2;
pub const MIN_LAYER_FLOOR: u32 = 4;
pub const GRACE_STEPS: u64 = 48;
const Q_CAP: usize = 256;
const Q_MASK: usize = Q_CAP - 1;
const INVALID_SLOT: u32 = 0xFFFFFFFF;

// Exact lossless DeepSeek-V4.1-Flash MXFP4 expert record layout (H=5120, I=2304):
pub const OFF_W1P: usize = 0;
pub const OFF_W1S: usize = 5_898_240;
pub const OFF_W3P: usize = 6_266_880;
pub const OFF_W3S: usize = 12_165_120;
pub const OFF_W2P: usize = 12_533_760;
pub const OFF_W2S: usize = 18_432_000;
pub const OFF_W2S_REL: usize = OFF_W2S - OFF_W2P; // 5,898,240 B
pub const SLOT_BYTES: usize = 18_808_832;

pub const Mode = enum {
    off, // Pure cold CPT-I8 (0 hot slots)
    static, // Pre-warmed fixed MXFP4 hot pool (no live swaps)
    pinned, // 100% global top-K pinned at boot (Class A T=0 deterministic, 0 runtime swaps)
    adaptive, // Partitioned 70/30 pinned core + live async pread/H2D adaptive ring
};

pub const CommitMode = enum {
    async,
    prefill_sync,
};

pub const LayerCold = struct {
    buf: cuda.DeviceBuffer,
    w1_data: u64,
    w1_scale: u64,
    w3_data: u64,
    w3_scale: u64,
    w2_data: u64,
    w2_scale: u64,
    meta_w1: u64 = 0,
    meta_w3: u64 = 0,
    meta_w2: u64 = 0,
    per_expert_data_w1: u64,
    per_expert_data_w3: u64,
    per_expert_data_w2: u64,
    per_expert_scale_w1: u32,
    per_expert_scale_w3: u32,
    per_expert_scale_w2: u32,
    rate_q4_w1: u32,
    rate_q4_w3: u32,
    rate_q4_w2: u32,
    min_rate_q4_w1: u32 = 0,
    min_rate_q4_w3: u32 = 0,
    min_rate_q4_w2: u32 = 0,
    sum_rate_q4_w1: u64 = 0,
    sum_rate_q4_w3: u64 = 0,
    sum_rate_q4_w2: u64 = 0,
    state_bits_w1: u32,
    state_bits_w3: u32,
    state_bits_w2: u32,
    cb_w1: u32,
    cb_w3: u32,
    cb_w2: u32,
    scale_mode_w1: u32,
    scale_mode_w3: u32,
    scale_mode_w2: u32,
};

const DescEntry = struct {
    shard_idx: u32,
    is_mixed: bool = false,
    data_off: u64,
    data_bytes: u64 = 0,
    scale_off: u64,
    scale_bytes: u64 = 0,
    per_expert_data: u64,
    per_expert_scale: u64,
    rate_q4: u16,
    state_bits: u16,
    codebook: u32,
    scale_mode: u32,
    rows: u32 = 0,
    cols: u32 = 0,
    mixed_entries: ?[]sioq.ExpertTierEntry = null,
};

const HiLayerFile = struct {
    fd: c_int = -1,
    payload_offset: u64 = 0,
    expert_stride: u64 = SLOT_BYTES,
    num_experts: u32 = 0,
};

const PoolSlot = struct {
    in_use: bool = false,
    pinned: bool = false,
    kind: proto.SlotKind = .triple,
    layer: u16 = 0,
    local_slot: u16 = 0,
    last_touch_step: u64 = 0,
    last_touch_ns: u64 = 0,
    pin_until_step: u64 = 0,
};

const StagingEntry = struct {
    slot: u32,
    wait_ev: ?cuda.abi.Event = null,
};

const SwapJob = struct {
    layer: u16,
    local_slot: u16,
    staging_slot: u32,
    victim_slot: u32,
    kind: proto.SlotKind = .triple,
    wait_ev: ?cuda.abi.Event = null,
    ok: bool = false,
};

const SpinLock = struct {
    state: std.atomic.Value(u32) = .init(0),
    pub fn lock(s: *SpinLock) void {
        while (s.state.swap(1, .acquire) != 0) std.atomic.spinLoopHint();
    }
    pub fn unlock(s: *SpinLock) void {
        s.state.store(0, .release);
    }
};

fn computeHeaderCrc(h: *const sioq.FileHeader) u32 {
    var copy = h.*;
    copy.header_crc32 = 0;
    return sioq.crc32c(std.mem.asBytes(&copy), 0);
}

fn preadExact(fd: c_int, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = c_io.pread(fd, dst.ptr + done, dst.len - done, @intCast(offset + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

fn validateHiHeaderFd(fd: c_int, expected_weights_sha: [32]u8, expected_source_sha: [32]u8) !sioq.HiCompanionHeader {
    var hdr_buf: [256]u8 = undefined;
    try preadExact(fd, &hdr_buf, 0);
    const fsize_raw = c_io.lseek(fd, 0, SEEK_END);
    if (fsize_raw < 256) return error.BadHotCompanion;
    const fsize: u64 = @intCast(fsize_raw);

    var hdr: sioq.HiCompanionHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_buf);
    if (hdr.magic != sioq.HI_COMPANION_MAGIC) return error.BadMagic;
    if (hdr.version_major != sioq.HI_HEADER_VERSION or hdr.header_bytes != @sizeOf(sioq.HiCompanionHeader)) return error.Unsupported;
    if ((hdr.flags & sioq.HI_FLAG_SEALED) == 0) return error.BadHotCompanion;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    if (hdr.file_bytes != fsize) return error.BadHotCompanion;
    if (hdr.payload_align_bytes < sioq.HI_ALIGN_UNIVERSAL or (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0) return error.BadHotCompanion;
    if (hdr.companion_kind > @backingInt(sioq.HiCompanionKind.rm13_halfbit)) return error.Unsupported;
    if ((hdr.flags & sioq.HI_FLAG_SHARED_SOURCE) != 0) {
        if (hdr.companion_kind != @backingInt(sioq.HiCompanionKind.full_replace)) return error.Unsupported;
        var sacc: u8 = 0;
        for (expected_source_sha) |b| sacc |= b;
        if (sacc == 0 or !std.mem.eql(u8, &hdr.target_weights_sha256, &expected_source_sha)) return error.KeyMismatch;
    } else {
        if (!std.mem.eql(u8, &hdr.target_weights_sha256, &expected_weights_sha)) return error.KeyMismatch;
    }
    if (hdr.expert_stride == 0 or (hdr.expert_stride & (@as(u64, hdr.payload_align_bytes) - 1)) != 0) return error.BadHotCompanion;
    if (hdr.payload_offset < @sizeOf(sioq.HiCompanionHeader) or (hdr.payload_offset & (@as(u64, hdr.payload_align_bytes) - 1)) != 0 or hdr.payload_offset > hdr.file_bytes) return error.BadHotCompanion;
    const total_records: u64 = @as(u64, hdr.num_moe_layers) * @as(u64, hdr.num_experts);
    if (total_records == 0 or total_records > (hdr.file_bytes - hdr.payload_offset) / hdr.expert_stride) return error.BadHotCompanion;
    return hdr;
}

fn validateSensHeader(buf: *const [64]u8) !sioq.ExpertSensHeader {
    var hdr: sioq.ExpertSensHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), buf);
    if (hdr.magic != sioq.SENS_MAGIC or hdr.version != sioq.SENS_HEADER_VERSION) return error.BadMagic;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    return hdr;
}

/// True when `dir` holds a SiOQ v0.9.3 `moe_pop25-*.sioq` cold routed-expert pack.
pub fn hasPop25Pack(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    for ([_][]const u8{ "moe_pop25-00000.sioq", "moe_pop25.sioq" }) |name| {
        const p = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(p);
        _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch continue;
        return true;
    }
    return false;
}

/// True when `dir` holds a SiOQ v0.9.3 `moe_mtp*.sioq` compressed DSpark MTP routed-expert pack (`mtp.0..2`).
pub fn hasMtpPack(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    for ([_][]const u8{ "moe_mtp-00000.sioq", "moe_mtp.sioq" }) |name| {
        const p = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(p);
        _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch continue;
        return true;
    }
    return false;
}

fn parseMtpLayerAndProj(name: []const u8) ?struct { layer: u32, proj: u8 } {
    const needle = "mtp.";
    const pos = std.mem.indexOf(u8, name, needle) orelse return null;
    const rest = name[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];
    if (std.mem.eql(u8, tail, "ffn.experts.w1")) return .{ .layer = layer, .proj = 0 };
    if (std.mem.eql(u8, tail, "ffn.experts.w3")) return .{ .layer = layer, .proj = 1 };
    if (std.mem.eql(u8, tail, "ffn.experts.w2")) return .{ .layer = layer, .proj = 2 };
    return null;
}

fn parseLayerAndProj(name: []const u8) ?struct { layer: u32, proj: u8 } {
    const needle = "layers.";
    const pos = std.mem.indexOf(u8, name, needle) orelse return null;
    const rest = name[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];
    if (std.mem.eql(u8, tail, "ffn.experts.w1")) return .{ .layer = layer, .proj = 0 };
    if (std.mem.eql(u8, tail, "ffn.experts.w3")) return .{ .layer = layer, .proj = 1 };
    if (std.mem.eql(u8, tail, "ffn.experts.w2")) return .{ .layer = layer, .proj = 2 };
    return null;
}

fn slotPtrsFor(pool_gpu_addr: u64, layout: proto.SlabLayout, slot: u32, kind: proto.SlotKind) HotExpertPtrs {
    const base = pool_gpu_addr + @as(u64, layout.slotByteOffset(slot));
    if (kind == .down) {
        return .{
            .w1p = 0,
            .w1s = 0,
            .w3p = 0,
            .w3s = 0,
            .w2p = base,
            .w2s = base + OFF_W2S_REL,
        };
    }
    return .{
        .w1p = base + OFF_W1P,
        .w1s = base + OFF_W1S,
        .w3p = base + OFF_W3P,
        .w3s = base + OFF_W3S,
        .w2p = base + OFF_W2P,
        .w2s = base + OFF_W2S,
    };
}

pub fn parseHotSplitEnv() proto.HotSplit {
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_HOT_SPLIT") orelse return .hybrid21;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "triple") or std.ascii.eqlIgnoreCase(s, "full")) return .triple;
    if (std.ascii.eqlIgnoreCase(s, "down") or std.ascii.eqlIgnoreCase(s, "w2")) return .down;
    return .hybrid21;
}

pub fn parseModeEnv() Mode {
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_MODE") orelse return .adaptive;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "cold") or std.mem.eql(u8, s, "0")) return .off;
    if (std.ascii.eqlIgnoreCase(s, "pinned")) return .pinned;
    if (std.ascii.eqlIgnoreCase(s, "static") or std.ascii.eqlIgnoreCase(s, "hot")) return .static;
    return .adaptive;
}

fn parseCommitModeEnv() CommitMode {
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_COMMIT") orelse return .async;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "prefill_sync")) return .prefill_sync;
    return .async;
}

fn parseBoolEnv(name: [*:0]const u8, default_val: bool) bool {
    const raw = std.c.getenv(name) orelse return default_val;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "yes") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "no") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    return default_val;
}

fn parsePinPctEnv(mode: Mode) u32 {
    if (mode == .pinned or mode == .static) return 100;
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_PIN_PCT") orelse return 70;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const v = std.fmt.parseInt(u32, s, 10) catch return 70;
    return @min(v, 100);
}

fn readMemAvailableGibForCtx(ctx: ?*const cuda.Context) ?u64 {
    const budget = @import("kv").budget;
    if (budget.meminfoCounting()) |mi| {
        const avail_bytes = if (ctx) |c| blk: {
            const integrated = (c.attribute(.integrated) catch 0) != 0;
            const dev_free: u64 = if (c.memInfo()) |dev| dev.free else |_| 0;
            break :blk budget.integratedAvailable(mi, dev_free, integrated);
        } else mi.available;
        return avail_bytes >> 30;
    } else |_| {}
    const fd = c_io.open("/proc/meminfo", O_RDONLY);
    if (fd < 0) return null;
    defer _ = c_io.close(fd);
    var buf: [4096]u8 = undefined;
    const n = c_io.pread(fd, &buf, buf.len, 0);
    if (n <= 0) return null;
    const text = buf[0..@intCast(n)];
    const key = "MemAvailable:";
    const pos = std.mem.indexOf(u8, text, key) orelse return null;
    var rest: []const u8 = text[pos + key.len ..];
    const nl = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
    rest = std.mem.trim(u8, rest[0..nl], " \t\r");
    const sp = std.mem.indexOfAny(u8, rest, " \t") orelse rest.len;
    const kib = std.fmt.parseInt(u64, rest[0..sp], 10) catch return null;
    return kib / (1024 * 1024);
}

pub fn parseCarveoutGibEnv() u64 {
    const raw = std.c.getenv("TF_CUDA_CARVEOUT") orelse return 0;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const enabled = std.mem.eql(u8, s, "1") or
        std.ascii.eqlIgnoreCase(s, "true") or
        std.ascii.eqlIgnoreCase(s, "yes") or
        std.ascii.eqlIgnoreCase(s, "on");
    if (!enabled) return 0;
    if (std.c.getenv("TF_CUDA_CARVEOUT_MIB")) |mib_raw| {
        const ms = std.mem.trim(u8, std.mem.span(mib_raw), " \t\r\n");
        if (std.fmt.parseInt(u64, ms, 10)) |mib| {
            return (mib + 1023) / 1024;
        } else |_| {}
    }
    return 2;
}

/// Auto-size hot MXFP4 pool from post-cold MemAvailable (after trunk + cold CPT upload, before KV + graphs).
/// When `spark-attic` (`carve_gib > 0`) is active, KV pool lives outside MemAvailable (~1.8 GiB saved).
/// Reserve: kv_reserve_gib (1 GiB w/ spark-attic, 3 GiB w/o) + runtime_floor_gib (14 GiB: ~2.2G boot growth +
/// ~3.0G transient dip + >=8.8G headroom >7G budget.zig, >6G memguard.sh).
/// Monotonic: never drops below 8 GiB, caps at 20 GiB/rank.
pub fn computeAutoHotGib(avail_gib: u64, carve_gib: u64) u64 {
    const kv_reserve_gib: u64 = 3 -| @min(carve_gib, @as(u64, 2));
    const runtime_floor_gib: u64 = 14;
    const post_cold_reserve: u64 = kv_reserve_gib + runtime_floor_gib;
    if (avail_gib > post_cold_reserve + 8) {
        return @min(avail_gib - post_cold_reserve, @as(u64, 20));
    }
    return 8;
}

pub fn parseHotGibStr(raw_opt: ?[]const u8, avail_gib: ?u64, carve_gib: u64) !u64 {
    if (raw_opt) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0 and !std.ascii.eqlIgnoreCase(s, "auto")) {
            return std.fmt.parseInt(u64, s, 10) catch {
                if (!quiet) std.log.err("dsv41 cuda sioq-dynamoe: invalid TF_DSV41_DYNAMOE_HOT_GIB='{s}' (expected whole integer GiB or 'auto')", .{s});
                return error.InvalidHotGib;
            };
        }
    }
    if (avail_gib) |ag| {
        return computeAutoHotGib(ag, carve_gib);
    }
    // Safe fallback when /proc/meminfo is unavailable.
    return 10;
}

pub fn parseHotGibEnv(ctx: ?*const cuda.Context, avail_gib_out: ?*?u64) !u64 {
    const avail = readMemAvailableGibForCtx(ctx);
    if (avail_gib_out) |p| p.* = avail;
    const raw_opt: ?[]const u8 = if (std.c.getenv("TF_DSV41_DYNAMOE_HOT_GIB")) |raw| std.mem.span(raw) else null;
    return parseHotGibStr(raw_opt, avail, parseCarveoutGibEnv());
}

/// Synchronize chosen hot pool GiB across TP ranks via global minimum over PlanLink (mirrors session_budget.agree).
pub fn agreeMinHotGib(plan_link: ?*tp.planlink.PlanLink, local_gib: u64) !u64 {
    const pl = plan_link orelse return local_gib;
    if (pl.world <= 1) return local_gib;
    const timeout_ns: u64 = 180 * std.time.ns_per_s;
    const deadline = tp.sock.nowNs() + timeout_ns;
    if (pl.rank == 0) {
        var agreed = local_gib;
        for (1..pl.world) |r| {
            var peer: [1]i64 = undefined;
            try tp.sock.recvExact(pl.fds[r], std.mem.sliceAsBytes(&peer), deadline);
            const pg: u64 = @bitCast(peer[0]);
            agreed = @min(agreed, pg);
        }
        const out = [_]i64{@bitCast(agreed)};
        for (1..pl.world) |r| {
            try tp.sock.sendBefore(pl.fds[r], std.mem.sliceAsBytes(&out), deadline);
        }
        return agreed;
    } else {
        const mine = [_]i64{@bitCast(local_gib)};
        try tp.sock.sendBefore(pl.fds[0], std.mem.sliceAsBytes(&mine), deadline);
        var res: [1]i64 = undefined;
        try tp.sock.recvExact(pl.fds[0], std.mem.sliceAsBytes(&res), deadline);
        return @bitCast(res[0]);
    }
}

pub fn isSupportedRateQ4(rate_q4: u32) bool {
    return rate_q4 >= 4 and rate_q4 <= 16 and rate_q4 != 15;
}

/// Even-only rate_q4 set accepted in `SIOQ_TIER_MIXED_EXPERT_BANK (14)` banks: `{4, 6, 8, 10, 12}`.
pub fn isSupportedMixedRateQ4(rate_q4: u32) bool {
    return switch (rate_q4) {
        4, 6, 8, 10, 12 => true,
        else => false,
    };
}

/// Exact packed trellis data bytes for one expert of shape `(rows, cols)` at quarter-step `rate_q4`.
pub fn expectedExpertDataBytes(rows: u32, cols: u32, rate_q4: u32) u64 {
    return (@as(u64, rows) / 32) * @as(u64, cols) * @as(u64, rate_q4);
}

/// Minimum exact trellis scale bytes for one expert of shape `(rows, cols)` under `scale_mode`.
pub fn expectedExpertScaleBytes(rows: u32, cols: u32, scale_mode: u32) !u64 {
    if ((rows & 127) != 0 or (cols & 127) != 0) return error.BadExpertShape;
    const tr_cnt: u64 = rows / 128;
    const tc_cnt: u64 = cols / 128;
    return switch (scale_mode) {
        @backingInt(sioq.ScaleMode.tile128_fp16) => tr_cnt * tc_cnt * 2,
        @backingInt(sioq.ScaleMode.trellis_g128_f16) => @as(u64, rows) * tc_cnt * 2,
        @backingInt(sioq.ScaleMode.trellis_row_u4_g128) => @as(u64, rows) * (2 + ((tc_cnt + 1) >> 1)),
        else => error.Unsupported,
    };
}

/// Fail-closed gate for `TF_DSV41_DYNAMOE_ELIDE_PINNED_W2=1`: elision is strictly permitted ONLY in `MODE=pinned`.
pub fn validateElidePinnedW2(elide_requested: bool, mode: Mode) !bool {
    if (!elide_requested) return false;
    if (mode != .pinned) {
        if (!quiet) std.log.err(
            "dsv41 cuda sioq-dynamoe: TF_DSV41_DYNAMOE_ELIDE_PINNED_W2=1 requires TF_DSV41_DYNAMOE_MODE=pinned (got mode={s})",
            .{@tagName(mode)},
        );
        return error.ElideRequiresPinnedMode;
    }
    return true;
}

/// Fail-closed parser & validator for `SIOQ_TIER_MIXED_EXPERT_BANK (14)` per-expert aux table
/// (`sioq_expert_tier_entry_t[num_experts]`, 32 B/entry), returning this rank's EP slice `[ep_lo..ep_lo+ep_len)`.
pub fn parseMixedExpertAux(
    gpa: std.mem.Allocator,
    aux_raw: []const u8,
    num_experts: u32,
    ep_lo: u32,
    ep_len: u32,
    rows: u32,
    cols: u32,
    layer_cb: u32,
    scale_mode: u32,
    td_data_bytes: u64,
    td_scale_bytes: u64,
) ![]sioq.ExpertTierEntry {
    const entry_sz = @sizeOf(sioq.ExpertTierEntry);
    const want_aux_bytes = std.math.mul(usize, num_experts, entry_sz) catch return error.BadSioqHeader;
    if (num_experts == 0 or ep_len == 0 or aux_raw.len != want_aux_bytes) return error.BadSioqHeader;
    if (@as(u64, ep_lo) + @as(u64, ep_len) > num_experts) return error.BadExpertShape;

    const min_scale = try expectedExpertScaleBytes(rows, cols, scale_mode);
    const out = try gpa.alloc(sioq.ExpertTierEntry, ep_len);
    errdefer gpa.free(out);

    for (0..ep_len) |loc| {
        const global_e: u32 = ep_lo + @as(u32, @intCast(loc));
        var ent: sioq.ExpertTierEntry = undefined;
        @memcpy(std.mem.asBytes(&ent), aux_raw[@as(usize, global_e) * entry_sz ..][0..entry_sz]);
        if (ent.expert_id != global_e) return error.BadSioqHeader;
        if (ent.sub_tier != @backingInt(sioq.Tier.trellis_i8)) return error.Unsupported;
        if (!isSupportedMixedRateQ4(ent.rate_q4)) return error.Unsupported;
        if (ent.codebook != layer_cb) return error.Unsupported;
        if ((ent.data_rel_off & 127) != 0) return error.BadSioqHeader;
        const want_data = expectedExpertDataBytes(rows, cols, ent.rate_q4);
        if (@as(u64, ent.data_bytes) != want_data) return error.BadSioqHeader;
        const data_end = std.math.add(u64, ent.data_rel_off, ent.data_bytes) catch return error.BadSioqHeader;
        if (data_end > td_data_bytes) return error.BadSioqHeader;
        if ((ent.scale_rel_off & 1) != 0 or @as(u64, ent.scale_bytes) < min_scale) return error.BadSioqHeader;
        const scale_end = std.math.add(u64, ent.scale_rel_off, ent.scale_bytes) catch return error.BadSioqHeader;
        if (scale_end > td_scale_bytes) return error.BadSioqHeader;
        out[loc] = ent;
    }
    return out;
}

pub const CompactedProjPlan = struct {
    meta: []CptExpertMeta,
    data_bytes: u64,
    scale_bytes: u64,
    min_rate_q4: u32,
    max_rate_q4: u32,
    sum_rate_q4: u64,
    elided_count: u32,
    elided_bytes: u64,
    contiguous_data: bool,
    contiguous_scale: bool,
};

/// Build compacted per-local-slot `CptExpertMeta[ep_len]` (offsets relative to rank's slice start)
/// for either a `MixedK` bank or an elided uniform tier-6 projection.
pub fn buildCompactedProjPlan(
    gpa: std.mem.Allocator,
    ep_len: u32,
    mixed_entries: ?[]const sioq.ExpertTierEntry,
    uniform_data_bytes: u64,
    uniform_scale_bytes: u64,
    uniform_rate_q4: u16,
    elided_mask: ?[]const bool,
) !CompactedProjPlan {
    if (ep_len == 0) return error.BadExpertShape;
    if (mixed_entries) |me| {
        if (me.len != ep_len) return error.BadExpertShape;
    }
    if (elided_mask) |em| {
        if (em.len != ep_len) return error.BadExpertShape;
    }

    const meta = try gpa.alloc(CptExpertMeta, ep_len);
    errdefer gpa.free(meta);

    var cur_data: u64 = 0;
    var cur_scale: u64 = 0;
    var min_r: u32 = std.math.maxInt(u32);
    var max_r: u32 = 0;
    var sum_r: u64 = 0;
    var elided_count: u32 = 0;
    var elided_bytes: u64 = 0;
    var contig_data = true;
    var contig_scale = true;
    const base_disk_data: u64 = if (mixed_entries) |me| me[0].data_rel_off else 0;
    const base_disk_scale: u64 = if (mixed_entries) |me| me[0].scale_rel_off else 0;

    for (0..ep_len) |loc| {
        const d_len: u64 = if (mixed_entries) |me| me[loc].data_bytes else uniform_data_bytes;
        const s_len: u64 = if (mixed_entries) |me| me[loc].scale_bytes else uniform_scale_bytes;
        const r_q4: u16 = if (mixed_entries) |me| me[loc].rate_q4 else uniform_rate_q4;
        const flags: u16 = if (mixed_entries) |me| me[loc].flags else 0;

        min_r = @min(min_r, r_q4);
        max_r = @max(max_r, r_q4);
        sum_r += r_q4;

        const is_elided = if (elided_mask) |em| em[loc] else false;
        if (is_elided) {
            meta[loc] = .{
                .data_off = CPT_EXPERT_ELIDED_OFF,
                .scale_off = 0,
                .rate_q4 = r_q4,
                .flags = flags,
            };
            elided_count += 1;
            elided_bytes += d_len + s_len;
            contig_data = false;
            contig_scale = false;
        } else {
            const d_off = std.mem.alignForward(u64, cur_data, 128);
            const s_off = std.mem.alignForward(u64, cur_scale, 16);
            if (s_off > std.math.maxInt(u32)) return error.Overflow;
            meta[loc] = .{
                .data_off = d_off,
                .scale_off = @intCast(s_off),
                .rate_q4 = r_q4,
                .flags = flags,
            };
            if (mixed_entries) |me| {
                if (me[loc].data_rel_off != base_disk_data + d_off) contig_data = false;
                if (me[loc].scale_rel_off != base_disk_scale + s_off) contig_scale = false;
            } else {
                if (@as(u64, loc) * uniform_data_bytes != d_off) contig_data = false;
                if (@as(u64, loc) * uniform_scale_bytes != s_off) contig_scale = false;
            }
            cur_data = d_off + d_len;
            cur_scale = s_off + s_len;
        }
    }

    return .{
        .meta = meta,
        .data_bytes = cur_data,
        .scale_bytes = cur_scale,
        .min_rate_q4 = min_r,
        .max_rate_q4 = max_r,
        .sum_rate_q4 = sum_r,
        .elided_count = elided_count,
        .elided_bytes = elided_bytes,
        .contiguous_data = contig_data,
        .contiguous_scale = contig_scale,
    };
}

fn uploadCompactedProj(
    drv: *const cuda.Driver,
    fd: c_int,
    desc: *const DescEntry,
    ep_lo: u32,
    plan: *const CompactedProjPlan,
    dst_data: u64,
    dst_scale: u64,
    dst_meta: u64,
    stage: []u8,
) !void {
    const ep_len = plan.meta.len;
    if (plan.data_bytes > 0) {
        if (plan.contiguous_data) {
            const disk_base: u64 = if (desc.mixed_entries) |me|
                desc.data_off + me[0].data_rel_off
            else
                desc.data_off + @as(u64, ep_lo) * desc.per_expert_data;
            try uploadSliceFromFd(drv, fd, disk_base, dst_data, plan.data_bytes, stage);
        } else {
            var i: usize = 0;
            while (i < ep_len) {
                if (plan.meta[i].data_off == CPT_EXPERT_ELIDED_OFF) {
                    i += 1;
                    continue;
                }
                const run_disk_start: u64 = if (desc.mixed_entries) |me|
                    desc.data_off + me[i].data_rel_off
                else
                    desc.data_off + @as(u64, ep_lo + @as(u32, @intCast(i))) * desc.per_expert_data;
                const run_gpu_start: u64 = plan.meta[i].data_off;
                var run_len: u64 = if (desc.mixed_entries) |me| me[i].data_bytes else desc.per_expert_data;
                i += 1;
                while (i < ep_len and plan.meta[i].data_off != CPT_EXPERT_ELIDED_OFF) {
                    const next_disk: u64 = if (desc.mixed_entries) |me|
                        desc.data_off + me[i].data_rel_off
                    else
                        desc.data_off + @as(u64, ep_lo + @as(u32, @intCast(i))) * desc.per_expert_data;
                    const next_gpu: u64 = plan.meta[i].data_off;
                    if (next_disk != run_disk_start + run_len or next_gpu != run_gpu_start + run_len) break;
                    run_len += if (desc.mixed_entries) |me| me[i].data_bytes else desc.per_expert_data;
                    i += 1;
                }
                try uploadSliceFromFd(drv, fd, run_disk_start, dst_data + run_gpu_start, run_len, stage);
            }
        }
    }
    if (plan.scale_bytes > 0) {
        if (plan.contiguous_scale) {
            const disk_base: u64 = if (desc.mixed_entries) |me|
                desc.scale_off + me[0].scale_rel_off
            else
                desc.scale_off + @as(u64, ep_lo) * desc.per_expert_scale;
            try uploadSliceFromFd(drv, fd, disk_base, dst_scale, plan.scale_bytes, stage);
        } else {
            var i: usize = 0;
            while (i < ep_len) {
                if (plan.meta[i].data_off == CPT_EXPERT_ELIDED_OFF) {
                    i += 1;
                    continue;
                }
                const run_disk_start: u64 = if (desc.mixed_entries) |me|
                    desc.scale_off + me[i].scale_rel_off
                else
                    desc.scale_off + @as(u64, ep_lo + @as(u32, @intCast(i))) * desc.per_expert_scale;
                const run_gpu_start: u64 = plan.meta[i].scale_off;
                var run_len: u64 = if (desc.mixed_entries) |me| me[i].scale_bytes else desc.per_expert_scale;
                i += 1;
                while (i < ep_len and plan.meta[i].data_off != CPT_EXPERT_ELIDED_OFF) {
                    const next_disk: u64 = if (desc.mixed_entries) |me|
                        desc.scale_off + me[i].scale_rel_off
                    else
                        desc.scale_off + @as(u64, ep_lo + @as(u32, @intCast(i))) * desc.per_expert_scale;
                    const next_gpu: u64 = plan.meta[i].scale_off;
                    if (next_disk != run_disk_start + run_len or next_gpu != run_gpu_start + run_len) break;
                    run_len += if (desc.mixed_entries) |me| me[i].scale_bytes else desc.per_expert_scale;
                    i += 1;
                }
                try uploadSliceFromFd(drv, fd, run_disk_start, dst_scale + run_gpu_start, run_len, stage);
            }
        }
    }
    const meta_bytes = std.mem.sliceAsBytes(plan.meta);
    try drv.check(drv.api.cuMemcpyHtoD_v2(dst_meta, meta_bytes.ptr, meta_bytes.len), "sioq cold meta cuMemcpyHtoD");
}

fn loadSensitivityArrays(
    gpa: std.mem.Allocator,
    dir: []const u8,
    num_layers: u32,
    num_experts: u32,
    ep_lo: u32,
    ep_len: u32,
    layer_psi: *[MAX_LAYERS]f32,
    sens_score: []f32,
) bool {
    const sp = std.fmt.allocPrintSentinel(gpa, "{s}/sensitivity.siqsens", .{dir}, 0) catch return false;
    defer gpa.free(sp);
    const fd = c_io.open(sp, O_RDONLY);
    if (fd < 0) {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: sensitivity.siqsens missing in {s}; falling back to uniform 1.0 sensitivity (Turn-1 hot-hit share will be suboptimal)", .{dir});
        return false;
    }
    defer _ = c_io.close(fd);
    var hdr_buf: [64]u8 = undefined;
    preadExact(fd, &hdr_buf, 0) catch {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: failed reading sensitivity.siqsens header in {s}; falling back to uniform 1.0", .{dir});
        return false;
    };
    const hdr = validateSensHeader(&hdr_buf) catch |e| {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: invalid sensitivity.siqsens ({t}) in {s}; falling back to uniform 1.0", .{ e, dir });
        return false;
    };
    if (hdr.num_model_layers != num_layers or hdr.num_experts != num_experts) {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: sensitivity.siqsens shape mismatch ({d}x{d} vs {d}x{d}); falling back to uniform 1.0", .{ hdr.num_model_layers, hdr.num_experts, num_layers, num_experts });
        return false;
    }
    var psi_tmp: [MAX_LAYERS]f32 = @splat(1.0);
    preadExact(fd, std.mem.sliceAsBytes(psi_tmp[0..num_layers]), hdr.data_offset) catch {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: failed reading layer_psi from sensitivity.siqsens; falling back to uniform 1.0", .{});
        return false;
    };
    const full_n = @as(usize, num_layers) * num_experts;
    const tmp = gpa.alloc(f32, full_n) catch return false;
    defer gpa.free(tmp);
    const exp_off: u64 = hdr.data_offset + @as(u64, num_layers) * @sizeOf(f32);
    preadExact(fd, std.mem.sliceAsBytes(tmp), exp_off) catch {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: failed reading expert_sens from sensitivity.siqsens; falling back to uniform 1.0", .{});
        return false;
    };
    for (0..num_layers) |li| {
        layer_psi[li] = if (std.math.isFinite(psi_tmp[li]) and psi_tmp[li] > 0.0) psi_tmp[li] else 1.0;
        const src_row = tmp[li * num_experts + ep_lo ..][0..ep_len];
        const dst_row = sens_score[li * ep_len ..][0..ep_len];
        @memcpy(dst_row, src_row);
    }
    linux_fadv.drop(fd, 0, 0);
    return true;
}

const PreElidePlan = struct {
    hot_gib_decided: bool = false,
    active: bool = false,
    avail_gib_at_boot: ?u64 = null,
    chosen_hot_gib: u64 = 0,
    layout: proto.SlabLayout = .{},
    has_sensitivity: bool = false,
    layer_psi: [MAX_LAYERS]f32 = @splat(1.0),
    sens_score: []f32 = &.{},
    picks: []proto.PrewarmPick = &.{},
    elided_w2_mask: []bool = &.{},

    fn deinit(p: *PreElidePlan, gpa: std.mem.Allocator) void {
        if (p.sens_score.len > 0) gpa.free(p.sens_score);
        if (p.picks.len > 0) gpa.free(p.picks);
        if (p.elided_w2_mask.len > 0) gpa.free(p.elided_w2_mask);
        p.* = .{};
    }
};

fn uploadSliceFromFd(d: *const cuda.Driver, fd: c_int, file_off: u64, dst_ptr: u64, total_bytes: u64, stage: []u8) !void {
    var done: u64 = 0;
    while (done < total_bytes) {
        const chunk: usize = @intCast(@min(total_bytes - done, stage.len));
        try preadExact(fd, stage[0..chunk], file_off + done);
        try d.check(d.api.cuMemcpyHtoD_v2(dst_ptr + done, stage.ptr, chunk), "sioq cold cuMemcpyHtoD");
        linux_fadv.drop(fd, file_off + done, chunk);
        done += chunk;
    }
}

pub const DispatchArgs = struct {
    layer: u32,
    n_rows: u32,
    x_bf16: u64,
    xq_codes: u64,
    xq_scales: u64,
    wts: u64,
    pair_tok: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    hq_codes: u64,
    hq_scales: u64,
    act_cold: u64,
    part_bf16: u64,
};

pub const DynaMoE = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    cuda_ctx: cuda.abi.Context,
    num_layers: u32,
    num_experts: u32,
    world: u32,
    ep_lo: u32,
    ep_len: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
    swiglu_limit: f32,
    mode: Mode,
    hot_split: proto.HotSplit = .hybrid21,
    slab_layout: proto.SlabLayout = .{},
    commit_mode: CommitMode = .async,
    freeze: bool = false,
    elide_pinned_w2: bool = false,
    elided_w2_count: u32 = 0,
    elided_w2_bytes: u64 = 0,
    pin_pct: u32 = 70,
    pinned_slots: u32 = 0,
    has_sensitivity: bool = false,
    layer_psi: [MAX_LAYERS]f32 = @splat(1.0),

    cold_weights_sha256: [32]u8,
    cold_source_sha256: [32]u8 = @splat(0),
    cold_total_bytes: u64,
    layers: []LayerCold,
    // Optional compressed DSpark MTP routed experts (`moe_mtp*.sioq`, cold-only CPT-FP8 + ROW_U4_G128)
    mtp_layers: []LayerCold = &.{},
    mtp_ep_len: u32 = 0,
    mtp_topk: u32 = 0,
    mtp_cold_bytes: u64 = 0,

    // Optional SIOQHI01 hot lossless MXFP4 companion + fixed GPU pool
    hi_files: [MAX_LAYERS]HiLayerFile = @splat(.{}),
    has_hi: bool = false,
    hot_pool: ?cuda.DeviceBuffer = null,
    d_hot_tables: [MAX_LAYERS]?cuda.DeviceBuffer = @splat(null),
    h_hot_tables_raw: ?*anyopaque = null, // pinned host memory for async HtoD
    h_hot_tables: []HotExpertPtrs = &.{}, // [num_layers * ep_len]
    d_tally: ?cuda.DeviceBuffer = null,
    async_tally: bool = false,
    prefill_tally: bool = false,
    h_tally_raw: [2]?*anyopaque = .{ null, null },
    h_tally: [2][]u32 = .{ &.{}, &.{} },
    tally_ev: [2]?cuda.abi.Event = .{ null, null },
    tally_pending: [2]bool = .{ false, false },
    tally_is_prefill: [2]bool = .{ false, false },
    tally_steps: [2]u32 = .{ 0, 0 },
    tally_cur: u1 = 0,
    steps_accum: u32 = 0,
    accum_any_prefill: bool = false,
    chosen_hot_gib: u64 = 0,
    avail_gib_at_boot: ?u64 = null,

    total_slots: u32 = 0,
    active_slots: u32 = 0,
    slots: []PoolSlot = &.{},
    expert_to_slot: []u32 = &.{}, // [num_layers * ep_len] -> pool slot or INVALID_SLOT
    layer_hot_count: [MAX_LAYERS]u32 = @splat(0),
    sens_score: []f32 = &.{}, // [num_layers * ep_len]
    ewma: []f32 = &.{},
    hit_streak: []u16 = &.{},
    inflight: []bool = &.{},

    // Persistent background DMA worker state (adaptive mode)
    copy_streams: [MAX_WORKERS]?cuda.Stream = @splat(null),
    bounce_raws: [MAX_WORKERS]?*anyopaque = @splat(null),
    workers: [MAX_WORKERS]?std.Thread = @splat(null),
    ev_pool: [Q_CAP]?cuda.abi.Event = @splat(null),
    ev_cursor: usize = 0,
    max_prom_per_step: usize = 8,
    stop_flag: std.atomic.Value(bool) = .init(false),
    q_lock: SpinLock = .{},
    req_q: [Q_CAP]SwapJob = undefined,
    req_head: usize = 0,
    req_tail: usize = 0,
    done_q: [Q_CAP]SwapJob = undefined,
    done_head: usize = 0,
    done_tail: usize = 0,
    free_staging: [STAGING_SLOTS]StagingEntry = undefined,
    free_staging_head: u32 = 0,
    free_staging_tail: u32 = 0,

    // Stats & Soft-LRU / SIQPROF2 state
    lru_cfg: proto.SoftLruConfig = proto.SoftLruConfig.stepOnly(),
    proto_bank: ?proto.ProtoBank = null,
    last_prompt_sketch: [proto.SKETCH_DIM]f32 = @splat(0.0),
    has_prompt_sketch: bool = false,
    stats_verbose: bool = false,
    logged_step64: bool = false,
    step: u64 = 0,
    total_routed: u64 = 0,
    total_hits: u64 = 0,
    first64_routed: u64 = 0,
    first64_hits: u64 = 0,
    layer_routed: [MAX_LAYERS]u64 = @splat(0),
    layer_hits: [MAX_LAYERS]u64 = @splat(0),
    first64_layer_routed: [MAX_LAYERS]u64 = @splat(0),
    first64_layer_hits: [MAX_LAYERS]u64 = @splat(0),
    promotions: u64 = 0,
    evictions: u64 = 0,
    soft_lru_evictions: u64 = 0,
    proto_switch_hits: u64 = 0,
    proto_preloads: u64 = 0,
    pread_errors: u64 = 0,

    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        ctx: *const cuda.Context,
        dir: []const u8,
        c: *const Config,
        rank: u32,
        world: u32,
        plan_link: ?*tp.planlink.PlanLink,
    ) !*DynaMoE {
        if ((c.hidden & 127) != 0 or (c.expert_width & 127) != 0) return error.BadExpertShape;
        if (c.layers > MAX_LAYERS or world == 0 or rank >= world or c.experts % world != 0) return error.BadExpertShape;
        const ep_len: u32 = c.experts / world;
        const ep_lo: u32 = rank * ep_len;

        const parsed_mode = parseModeEnv();
        const parsed_hot_split = parseHotSplitEnv();
        const parsed_pin_pct = parsePinPctEnv(parsed_mode);
        const elide_pinned_w2 = try validateElidePinnedW2(
            parseBoolEnv("TF_DSV41_DYNAMOE_ELIDE_PINNED_W2", false),
            parsed_mode,
        );

        const dm = try gpa.create(DynaMoE);
        errdefer gpa.destroy(dm);

        // 1. Open and validate shard 0 of moe_pop25-*.sioq (or moe_pop25.sioq)
        const multi_p0 = try std.fs.path.joinZ(gpa, &.{ dir, "moe_pop25-00000.sioq" });
        defer gpa.free(multi_p0);
        const single_p0 = try std.fs.path.joinZ(gpa, &.{ dir, "moe_pop25.sioq" });
        defer gpa.free(single_p0);
        const is_multi = blk: {
            _ = std.Io.Dir.cwd().statFile(io, multi_p0, .{}) catch break :blk false;
            break :blk true;
        };
        const p0_z = if (is_multi) multi_p0 else single_p0;
        const fd0 = c_io.open(p0_z, O_RDONLY);
        if (fd0 < 0) return error.FileNotFound;

        var hdr0_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
        preadExact(fd0, &hdr0_buf, 0) catch |e| {
            _ = c_io.close(fd0);
            return e;
        };
        var hdr0: sioq.FileHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr0), &hdr0_buf);
        if (hdr0.magic != sioq.MAGIC_V9 or hdr0.header_bytes != @sizeOf(sioq.FileHeader) or
            hdr0.version_major < sioq.VERSION_MAJOR_V8 or hdr0.version_major > sioq.VERSION_MAJOR_V9 or
            computeHeaderCrc(&hdr0) != hdr0.header_crc32 or
            hdr0.shard_count == 0 or hdr0.shard_count > sioq.MAX_SHARDS)
        {
            _ = c_io.close(fd0);
            return error.BadSioqHeader;
        }

        const n_shards: usize = hdr0.shard_count;
        const fds = try gpa.alloc(c_int, n_shards);
        defer {
            for (fds) |fd| if (fd >= 0) {
                _ = c_io.close(fd);
            };
            gpa.free(fds);
        }
        @memset(fds, -1);
        fds[0] = fd0;

        for (1..n_shards) |si| {
            const name = try std.fmt.allocPrintSentinel(gpa, "{s}/moe_pop25-{d:0>5}.sioq", .{ dir, si }, 0);
            defer gpa.free(name);
            const fd = c_io.open(name, O_RDONLY);
            if (fd < 0) return error.FileNotFound;
            fds[si] = fd;
            var sh_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
            try preadExact(fd, &sh_buf, 0);
            var sh: sioq.FileHeader = undefined;
            @memcpy(std.mem.asBytes(&sh), &sh_buf);
            if (sh.magic != sioq.MAGIC_V9 or sh.shard_index != si or computeHeaderCrc(&sh) != sh.header_crc32)
                return error.BadSioqHeader;
        }

        // 2. Parse shard-0 TensorDesc table
        const desc_sz = @sizeOf(sioq.TensorDesc);
        const table_bytes: usize = @intCast(@as(u64, hdr0.tensor_count) * desc_sz);
        const table_raw = try gpa.alloc(u8, table_bytes);
        defer gpa.free(table_raw);
        try preadExact(fd0, table_raw, hdr0.tensor_table_offset);

        const descs = try gpa.alloc([3]DescEntry, c.layers);
        defer {
            for (descs) |*row| {
                for (row) |*de| {
                    if (de.mixed_entries) |me| gpa.free(me);
                }
            }
            gpa.free(descs);
        }
        @memset(descs, .{
            .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
            .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
            .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
        });
        const seen = try gpa.alloc([3]bool, c.layers);
        defer gpa.free(seen);
        @memset(seen, .{ false, false, false });

        var any_mixed = false;
        for (0..hdr0.tensor_count) |ti| {
            var td: sioq.TensorDesc = undefined;
            @memcpy(std.mem.asBytes(&td), table_raw[ti * desc_sz ..][0..desc_sz]);
            const lp = parseLayerAndProj(td.nameSlice()) orelse continue;
            if (lp.layer >= c.layers) continue;
            const is_mixed = (td.tier == @backingInt(sioq.Tier.mixed_expert_bank));
            if (td.tier != @backingInt(sioq.Tier.trellis_i8) and !is_mixed) return error.Unsupported;
            if (td.codebook != @backingInt(sioq.Codebook.cpt_i8) and
                td.codebook != @backingInt(sioq.Codebook.cpt_fp8) and
                td.codebook != @backingInt(sioq.Codebook.pop25))
                return error.Unsupported;
            if (td.scale_mode != @backingInt(sioq.ScaleMode.tile128_fp16) and
                td.scale_mode != @backingInt(sioq.ScaleMode.trellis_g128_f16) and
                td.scale_mode != @backingInt(sioq.ScaleMode.trellis_row_u4_g128))
                return error.Unsupported;
            if (td.state_bits != 12 and td.state_bits != 16) return error.Unsupported;
            const no_rot = (td.rotation == SIOQ_ROT_NONE) or ((td.reserved[0] & sioq.TensorFlags.CURVETQ_NOROT) != 0);
            if (!no_rot) return error.Unsupported;
            if (td.shard_index >= n_shards or td.num_experts != c.experts) return error.BadSioqHeader;
            const want_rows: u32 = if (lp.proj == 2) c.hidden else c.expert_width;
            const want_cols: u32 = if (lp.proj == 2) c.expert_width else c.hidden;
            if (td.rows != want_rows or td.cols != want_cols) return error.BadExpertShape;

            if (descs[lp.layer][lp.proj].mixed_entries) |old_me| {
                gpa.free(old_me);
                descs[lp.layer][lp.proj].mixed_entries = null;
            }

            if (is_mixed) {
                if ((hdr0.flags & sioq.HdrFlags.PER_EXPERT_TIER) == 0) return error.BadSioqHeader;
                const want_aux: u64 = @as(u64, td.num_experts) * @sizeOf(sioq.ExpertTierEntry);
                if (td.aux_bytes != want_aux) return error.BadSioqHeader;
                const aux_raw = try gpa.alloc(u8, @intCast(want_aux));
                defer gpa.free(aux_raw);
                try preadExact(fds[td.shard_index], aux_raw, td.aux_offset);
                const slice_entries = try parseMixedExpertAux(
                    gpa,
                    aux_raw,
                    td.num_experts,
                    ep_lo,
                    ep_len,
                    td.rows,
                    td.cols,
                    td.codebook,
                    td.scale_mode,
                    td.data_bytes,
                    td.scale_bytes,
                );
                any_mixed = true;
                descs[lp.layer][lp.proj] = .{
                    .shard_idx = td.shard_index,
                    .is_mixed = true,
                    .data_off = td.data_offset,
                    .data_bytes = td.data_bytes,
                    .scale_off = td.scale_offset,
                    .scale_bytes = td.scale_bytes,
                    .per_expert_data = 0,
                    .per_expert_scale = 0,
                    .rate_q4 = td.rate_q4,
                    .state_bits = td.state_bits,
                    .codebook = td.codebook,
                    .scale_mode = td.scale_mode,
                    .rows = td.rows,
                    .cols = td.cols,
                    .mixed_entries = slice_entries,
                };
            } else {
                if (!isSupportedRateQ4(td.rate_q4)) {
                    std.log.err("dsv41 cuda sioq-dynamoe: unsupported cold rate_q4={d} on layer {d} proj {d} (supported: 4..14, 16)", .{ td.rate_q4, lp.layer, lp.proj });
                    return error.Unsupported;
                }
                descs[lp.layer][lp.proj] = .{
                    .shard_idx = td.shard_index,
                    .is_mixed = false,
                    .data_off = td.data_offset,
                    .data_bytes = td.data_bytes,
                    .scale_off = td.scale_offset,
                    .scale_bytes = td.scale_bytes,
                    .per_expert_data = td.data_bytes / td.num_experts,
                    .per_expert_scale = td.scale_bytes / td.num_experts,
                    .rate_q4 = td.rate_q4,
                    .state_bits = td.state_bits,
                    .codebook = td.codebook,
                    .scale_mode = td.scale_mode,
                    .rows = td.rows,
                    .cols = td.cols,
                    .mixed_entries = null,
                };
            }
            seen[lp.layer][lp.proj] = true;
        }
        for (0..c.layers) |li| {
            if (!seen[li][0] or !seen[li][1] or !seen[li][2]) return error.MissingTensor;
        }

        // 2b. Phase 4 Option P (TF_DSV41_DYNAMOE_ELIDE_PINNED_W2=1 in MODE=pinned):
        //     Select globally pinned hot slots BEFORE uploading cold w2 so dead cold w2 data+scales are never allocated.
        var pre_elide: PreElidePlan = .{};
        defer pre_elide.deinit(gpa);
        if (elide_pinned_w2) {
            var est_cold_bytes: u64 = 0;
            for (0..c.layers) |li| {
                for (0..3) |pi| {
                    const de = descs[li][pi];
                    if (de.mixed_entries) |me| {
                        for (me) |ent| est_cold_bytes += @as(u64, ent.data_bytes) + @as(u64, ent.scale_bytes);
                    } else {
                        est_cold_bytes += @as(u64, ep_len) * (de.per_expert_data + de.per_expert_scale);
                    }
                }
            }
            const avail_pre = readMemAvailableGibForCtx(ctx);
            const est_cold_gib: u64 = (est_cold_bytes + (1 << 30) - 1) >> 30;
            const avail_est: ?u64 = if (avail_pre) |ag| ag -| est_cold_gib else null;
            const raw_opt: ?[]const u8 = if (std.c.getenv("TF_DSV41_DYNAMOE_HOT_GIB")) |raw| std.mem.span(raw) else null;
            const local_gib = try parseHotGibStr(raw_opt, avail_est, parseCarveoutGibEnv());
            const hot_gib = try agreeMinHotGib(plan_link, local_gib);
            pre_elide.hot_gib_decided = true;
            pre_elide.avail_gib_at_boot = avail_est;
            pre_elide.chosen_hot_gib = hot_gib;

            if (hot_gib > 0) {
                const hi0_p = try std.fmt.allocPrintSentinel(gpa, "{s}/hot_mxfp4/layer_00.sioqhi", .{dir}, 0);
                defer gpa.free(hi0_p);
                const hi0_fd = c_io.open(hi0_p, O_RDONLY);
                if (hi0_fd >= 0) {
                    _ = c_io.close(hi0_fd);
                    const n_local_total: usize = @as(usize, c.layers) * ep_len;
                    const layout = proto.computeSlabLayout(
                        hot_gib,
                        n_local_total,
                        c.layers,
                        MIN_LAYER_FLOOR,
                        parsed_hot_split,
                        false,
                        STAGING_SLOTS,
                    );
                    if (layout.active_slots >= c.layers) {
                        pre_elide.layout = layout;
                        pre_elide.sens_score = try gpa.alloc(f32, n_local_total);
                        @memset(pre_elide.sens_score, 1.0);
                        pre_elide.has_sensitivity = loadSensitivityArrays(
                            gpa,
                            dir,
                            c.layers,
                            c.experts,
                            ep_lo,
                            ep_len,
                            &pre_elide.layer_psi,
                            pre_elide.sens_score,
                        );
                        pre_elide.picks = try proto.selectGlobalPrewarm(
                            gpa,
                            c.layers,
                            ep_len,
                            layout.active_slots,
                            MIN_LAYER_FLOOR,
                            pre_elide.layer_psi[0..c.layers],
                            pre_elide.sens_score,
                            parsed_pin_pct,
                        );
                        pre_elide.elided_w2_mask = try gpa.alloc(bool, n_local_total);
                        @memset(pre_elide.elided_w2_mask, false);
                        const n_use = @min(pre_elide.picks.len, layout.active_slots);
                        for (pre_elide.picks[0..n_use]) |pk| {
                            std.debug.assert(pk.pinned);
                            pre_elide.elided_w2_mask[@as(usize, pk.layer) * ep_len + pk.local_slot] = true;
                        }
                        pre_elide.active = true;
                    }
                }
            }
        }

        // 3. Stream ONLY rank r's EP slice [ep_lo, ep_lo + ep_len) into one DeviceBuffer per layer
        const layers = try gpa.alloc(LayerCold, c.layers);
        errdefer gpa.free(layers);
        var built_layers: usize = 0;
        errdefer for (layers[0..built_layers]) |*l| l.buf.free();

        const stage = try gpa.alignedAlloc(u8, .@"16", STREAM_CHUNK);
        defer gpa.free(stage);

        var total_cold: u64 = 0;
        var total_elided_w2_count: u32 = 0;
        var total_elided_w2_bytes: u64 = 0;
        const meta_table_bytes: u64 = @as(u64, ep_len) * @sizeOf(CptExpertMeta);
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        for (0..c.layers) |li| {
            const d1 = descs[li][0];
            const d3 = descs[li][1];
            const d2 = descs[li][2];

            const w2_elide_layer: ?[]const bool = if (pre_elide.active) blk: {
                const sl = pre_elide.elided_w2_mask[li * ep_len ..][0..ep_len];
                var any_e = false;
                for (sl) |b| if (b) {
                    any_e = true;
                    break;
                };
                break :blk if (any_e) sl else null;
            } else null;

            const need_meta_w1 = d1.is_mixed;
            const need_meta_w3 = d3.is_mixed;
            const need_meta_w2 = d2.is_mixed or (w2_elide_layer != null);

            var plan_w1: ?CompactedProjPlan = if (need_meta_w1)
                try buildCompactedProjPlan(gpa, ep_len, d1.mixed_entries, d1.per_expert_data, d1.per_expert_scale, d1.rate_q4, null)
            else
                null;
            defer if (plan_w1) |*p| gpa.free(p.meta);

            var plan_w3: ?CompactedProjPlan = if (need_meta_w3)
                try buildCompactedProjPlan(gpa, ep_len, d3.mixed_entries, d3.per_expert_data, d3.per_expert_scale, d3.rate_q4, null)
            else
                null;
            defer if (plan_w3) |*p| gpa.free(p.meta);

            var plan_w2: ?CompactedProjPlan = if (need_meta_w2)
                try buildCompactedProjPlan(gpa, ep_len, d2.mixed_entries, d2.per_expert_data, d2.per_expert_scale, d2.rate_q4, w2_elide_layer)
            else
                null;
            defer if (plan_w2) |*p| gpa.free(p.meta);

            const b_w1d: u64 = if (plan_w1) |p| p.data_bytes else @as(u64, ep_len) * d1.per_expert_data;
            const b_w1s: u64 = if (plan_w1) |p| p.scale_bytes else @as(u64, ep_len) * d1.per_expert_scale;
            const b_w3d: u64 = if (plan_w3) |p| p.data_bytes else @as(u64, ep_len) * d3.per_expert_data;
            const b_w3s: u64 = if (plan_w3) |p| p.scale_bytes else @as(u64, ep_len) * d3.per_expert_scale;
            const b_w2d: u64 = if (plan_w2) |p| p.data_bytes else @as(u64, ep_len) * d2.per_expert_data;
            const b_w2s: u64 = if (plan_w2) |p| p.scale_bytes else @as(u64, ep_len) * d2.per_expert_scale;

            const off_w1d: u64 = 0;
            const off_w1s: u64 = std.mem.alignForward(u64, off_w1d + b_w1d, 256);
            const off_w3d: u64 = std.mem.alignForward(u64, off_w1s + b_w1s, 256);
            const off_w3s: u64 = std.mem.alignForward(u64, off_w3d + b_w3d, 256);
            const off_w2d: u64 = std.mem.alignForward(u64, off_w3s + b_w3s, 256);
            const off_w2s: u64 = std.mem.alignForward(u64, off_w2d + b_w2d, 256);
            var cursor: u64 = std.mem.alignForward(u64, off_w2s + b_w2s, 256);
            const off_meta_w1: u64 = if (need_meta_w1) blk: {
                const o = cursor;
                cursor = std.mem.alignForward(u64, cursor + meta_table_bytes, 256);
                break :blk o;
            } else 0;
            const off_meta_w3: u64 = if (need_meta_w3) blk: {
                const o = cursor;
                cursor = std.mem.alignForward(u64, cursor + meta_table_bytes, 256);
                break :blk o;
            } else 0;
            const off_meta_w2: u64 = if (need_meta_w2) blk: {
                const o = cursor;
                cursor = std.mem.alignForward(u64, cursor + meta_table_bytes, 256);
                break :blk o;
            } else 0;
            const layer_bytes: usize = @intCast(@max(cursor, 256));

            const buf = try cuda.DeviceBuffer.alloc(d, layer_bytes);
            errdefer {
                var bb = buf;
                bb.free();
            }

            if (plan_w1) |*p| {
                try uploadCompactedProj(d, fds[d1.shard_idx], &d1, ep_lo, p, buf.ptr + off_w1d, buf.ptr + off_w1s, buf.ptr + off_meta_w1, stage);
            } else {
                try uploadSliceFromFd(d, fds[d1.shard_idx], d1.data_off + @as(u64, ep_lo) * d1.per_expert_data, buf.ptr + off_w1d, b_w1d, stage);
                try uploadSliceFromFd(d, fds[d1.shard_idx], d1.scale_off + @as(u64, ep_lo) * d1.per_expert_scale, buf.ptr + off_w1s, b_w1s, stage);
            }
            if (plan_w3) |*p| {
                try uploadCompactedProj(d, fds[d3.shard_idx], &d3, ep_lo, p, buf.ptr + off_w3d, buf.ptr + off_w3s, buf.ptr + off_meta_w3, stage);
            } else {
                try uploadSliceFromFd(d, fds[d3.shard_idx], d3.data_off + @as(u64, ep_lo) * d3.per_expert_data, buf.ptr + off_w3d, b_w3d, stage);
                try uploadSliceFromFd(d, fds[d3.shard_idx], d3.scale_off + @as(u64, ep_lo) * d3.per_expert_scale, buf.ptr + off_w3s, b_w3s, stage);
            }
            if (plan_w2) |*p| {
                try uploadCompactedProj(d, fds[d2.shard_idx], &d2, ep_lo, p, buf.ptr + off_w2d, buf.ptr + off_w2s, buf.ptr + off_meta_w2, stage);
                total_elided_w2_count += p.elided_count;
                total_elided_w2_bytes += p.elided_bytes;
            } else {
                try uploadSliceFromFd(d, fds[d2.shard_idx], d2.data_off + @as(u64, ep_lo) * d2.per_expert_data, buf.ptr + off_w2d, b_w2d, stage);
                try uploadSliceFromFd(d, fds[d2.shard_idx], d2.scale_off + @as(u64, ep_lo) * d2.per_expert_scale, buf.ptr + off_w2s, b_w2s, stage);
            }

            layers[li] = .{
                .buf = buf,
                .w1_data = buf.ptr + off_w1d,
                .w1_scale = buf.ptr + off_w1s,
                .w3_data = buf.ptr + off_w3d,
                .w3_scale = buf.ptr + off_w3s,
                .w2_data = buf.ptr + off_w2d,
                .w2_scale = buf.ptr + off_w2s,
                .meta_w1 = if (need_meta_w1) buf.ptr + off_meta_w1 else 0,
                .meta_w3 = if (need_meta_w3) buf.ptr + off_meta_w3 else 0,
                .meta_w2 = if (need_meta_w2) buf.ptr + off_meta_w2 else 0,
                .per_expert_data_w1 = d1.per_expert_data,
                .per_expert_data_w3 = d3.per_expert_data,
                .per_expert_data_w2 = d2.per_expert_data,
                .per_expert_scale_w1 = @intCast(d1.per_expert_scale),
                .per_expert_scale_w3 = @intCast(d3.per_expert_scale),
                .per_expert_scale_w2 = @intCast(d2.per_expert_scale),
                .rate_q4_w1 = if (plan_w1) |p| p.max_rate_q4 else d1.rate_q4,
                .rate_q4_w3 = if (plan_w3) |p| p.max_rate_q4 else d3.rate_q4,
                .rate_q4_w2 = if (plan_w2) |p| p.max_rate_q4 else d2.rate_q4,
                .min_rate_q4_w1 = if (plan_w1) |p| p.min_rate_q4 else d1.rate_q4,
                .min_rate_q4_w3 = if (plan_w3) |p| p.min_rate_q4 else d3.rate_q4,
                .min_rate_q4_w2 = if (plan_w2) |p| p.min_rate_q4 else d2.rate_q4,
                .sum_rate_q4_w1 = if (plan_w1) |p| p.sum_rate_q4 else @as(u64, ep_len) * d1.rate_q4,
                .sum_rate_q4_w3 = if (plan_w3) |p| p.sum_rate_q4 else @as(u64, ep_len) * d3.rate_q4,
                .sum_rate_q4_w2 = if (plan_w2) |p| p.sum_rate_q4 else @as(u64, ep_len) * d2.rate_q4,
                .state_bits_w1 = d1.state_bits,
                .state_bits_w3 = d3.state_bits,
                .state_bits_w2 = d2.state_bits,
                .cb_w1 = d1.codebook,
                .cb_w3 = d3.codebook,
                .cb_w2 = d2.codebook,
                .scale_mode_w1 = d1.scale_mode,
                .scale_mode_w3 = d3.scale_mode,
                .scale_mode_w2 = d2.scale_mode,
            };
            built_layers += 1;
            total_cold += layer_bytes;
        }
        // P11 (voltasm #42): evict full cold shard files (headers/metadata/readahead) from Linux VFS page cache after GPU upload.
        for (fds[0..n_shards]) |fd| linux_fadv.drop(fd, 0, 0);
        const cold_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;

        dm.* = .{
            .gpa = gpa,
            .d = d,
            .cuda_ctx = ctx.handle,
            .num_layers = c.layers,
            .num_experts = c.experts,
            .world = world,
            .ep_lo = ep_lo,
            .ep_len = ep_len,
            .hidden = c.hidden,
            .inter = c.expert_width,
            .topk = c.topk,
            .swiglu_limit = c.swiglu_limit,
            .mode = parsed_mode,
            .hot_split = parsed_hot_split,
            .commit_mode = parseCommitModeEnv(),
            .freeze = parseBoolEnv("TF_DSV41_DYNAMOE_FREEZE", false),
            .elide_pinned_w2 = pre_elide.active,
            .elided_w2_count = total_elided_w2_count,
            .elided_w2_bytes = total_elided_w2_bytes,
            .pin_pct = parsed_pin_pct,
            .stats_verbose = parseBoolEnv("TF_DSV41_DYNAMOE_STATS", false),
            .async_tally = parseBoolEnv("TF_DSV41_DYNAMOE_ASYNC_TALLY", false),
            .prefill_tally = parseBoolEnv("TF_DSV41_DYNAMOE_PREFILL_TALLY", parseCommitModeEnv() == .prefill_sync),
            .cold_weights_sha256 = hdr0.weights_sha256,
            .cold_source_sha256 = hdr0.source_sha256,
            .cold_total_bytes = total_cold,
            .layers = layers,
        };
        errdefer dm.deinit();

        // 3b. Optional compressed DSpark MTP routed experts (`moe_mtp*.sioq`, cold-only)
        if (c.mtp_layers > 0 and hasMtpPack(gpa, io, dir)) {
            try dm.loadMtpPack(io, dir, c, rank, world, stage);
        }

        // 4. Optional SIOQHI01 hot lossless MXFP4 companion for rank r's owned experts
        if (dm.mode != .off) {
            try dm.initHotCompanion(ctx, dir, stage, plan_link, &pre_elide);
        }

        // Compute true mean bpw & per-projection rate_q4 ranges across all layers & experts
        var sum_rq4: u64 = 0;
        var min_w1: u32 = std.math.maxInt(u32);
        var max_w1: u32 = 0;
        var min_w3: u32 = std.math.maxInt(u32);
        var max_w3: u32 = 0;
        var min_w2: u32 = std.math.maxInt(u32);
        var max_w2: u32 = 0;
        for (layers) |lv| {
            sum_rq4 += lv.sum_rate_q4_w1 + lv.sum_rate_q4_w3 + lv.sum_rate_q4_w2;
            min_w1 = @min(min_w1, lv.min_rate_q4_w1);
            max_w1 = @max(max_w1, lv.rate_q4_w1);
            min_w3 = @min(min_w3, lv.min_rate_q4_w3);
            max_w3 = @max(max_w3, lv.rate_q4_w3);
            min_w2 = @min(min_w2, lv.min_rate_q4_w2);
            max_w2 = @max(max_w2, lv.rate_q4_w2);
        }
        const mean_bpw: f64 = @as(f64, @floatFromInt(sum_rq4)) / (12.0 * @as(f64, @floatFromInt(layers.len)) * @as(f64, @floatFromInt(ep_len)));
        const avail_log: u64 = dm.avail_gib_at_boot orelse 0;

        std.log.info(
            "dsv41 cuda sioq-dynamoe: rank {d}/{d} EP=[{d}..{d}) | cold {s} {d:.2} GiB ({d:.0} ms, mean_bpw={d:.2}, rate_q4 w1={d}..{d} w3={d}..{d} w2={d}..{d}, state={d}b, elided_w2={d}/{d:.2} GiB) | avail={d} GiB -> hot_gib={d} GiB mode={s} split={s} ({d} triple + {d} down + {d} staging, {d:.2} GiB)",
            .{
                rank,
                world,
                ep_lo,
                ep_lo + ep_len,
                if (any_mixed) "MixedK-CPT" else "CPT-I8/CurveTQ",
                @as(f64, @floatFromInt(total_cold)) / (1024.0 * 1024.0 * 1024.0),
                cold_ms,
                mean_bpw,
                min_w1,
                max_w1,
                min_w3,
                max_w3,
                min_w2,
                max_w2,
                layers[0].state_bits_w1,
                dm.elided_w2_count,
                @as(f64, @floatFromInt(dm.elided_w2_bytes)) / (1024.0 * 1024.0 * 1024.0),
                avail_log,
                dm.chosen_hot_gib,
                @tagName(dm.mode),
                @tagName(dm.hot_split),
                dm.slab_layout.triple_active,
                dm.slab_layout.down_active,
                dm.slab_layout.staging,
                @as(f64, @floatFromInt(dm.slab_layout.pool_bytes)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
        return dm;
    }

    /// Load optional `moe_mtp*.sioq` compressed DSpark MTP routed experts (`mtp.0..mtp_layers-1`, cold-only).
    fn loadMtpPack(dm: *DynaMoE, io: std.Io, dir: []const u8, c: *const Config, rank: u32, world: u32, stage: []u8) !void {
        if (c.dspark_experts % world != 0) return error.BadExpertShape;
        const gpa = dm.gpa;
        const mtp_ep_len: u32 = c.dspark_experts / world;
        const mtp_ep_lo: u32 = rank * mtp_ep_len;
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();

        const multi_p0 = try std.fs.path.joinZ(gpa, &.{ dir, "moe_mtp-00000.sioq" });
        defer gpa.free(multi_p0);
        const single_p0 = try std.fs.path.joinZ(gpa, &.{ dir, "moe_mtp.sioq" });
        defer gpa.free(single_p0);
        const is_multi = blk: {
            _ = std.Io.Dir.cwd().statFile(io, multi_p0, .{}) catch break :blk false;
            break :blk true;
        };
        const fd0 = c_io.open(if (is_multi) multi_p0 else single_p0, O_RDONLY);
        if (fd0 < 0) return error.FileNotFound;

        var hdr0_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
        preadExact(fd0, &hdr0_buf, 0) catch |e| {
            _ = c_io.close(fd0);
            return e;
        };
        var hdr0: sioq.FileHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr0), &hdr0_buf);
        if (hdr0.magic != sioq.MAGIC_V9 or hdr0.header_bytes != @sizeOf(sioq.FileHeader) or
            hdr0.version_major < sioq.VERSION_MAJOR_V8 or hdr0.version_major > sioq.VERSION_MAJOR_V9 or
            computeHeaderCrc(&hdr0) != hdr0.header_crc32 or
            hdr0.shard_count == 0 or hdr0.shard_count > sioq.MAX_SHARDS)
        {
            _ = c_io.close(fd0);
            return error.BadSioqHeader;
        }
        const n_shards: usize = hdr0.shard_count;
        const fds = try gpa.alloc(c_int, n_shards);
        defer {
            for (fds) |fd| if (fd >= 0) {
                _ = c_io.close(fd);
            };
            gpa.free(fds);
        }
        @memset(fds, -1);
        fds[0] = fd0;
        for (1..n_shards) |si| {
            const name = try std.fmt.allocPrintSentinel(gpa, "{s}/moe_mtp-{d:0>5}.sioq", .{ dir, si }, 0);
            defer gpa.free(name);
            const fd = c_io.open(name, O_RDONLY);
            if (fd < 0) return error.FileNotFound;
            fds[si] = fd;
            var sh_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
            try preadExact(fd, &sh_buf, 0);
            var sh: sioq.FileHeader = undefined;
            @memcpy(std.mem.asBytes(&sh), &sh_buf);
            if (sh.magic != sioq.MAGIC_V9 or sh.shard_index != si or computeHeaderCrc(&sh) != sh.header_crc32)
                return error.BadSioqHeader;
        }

        const desc_sz = @sizeOf(sioq.TensorDesc);
        const table_raw = try gpa.alloc(u8, @intCast(@as(u64, hdr0.tensor_count) * desc_sz));
        defer gpa.free(table_raw);
        try preadExact(fd0, table_raw, hdr0.tensor_table_offset);

        const descs = try gpa.alloc([3]DescEntry, c.mtp_layers);
        defer {
            for (descs) |*row| for (row) |*de| if (de.mixed_entries) |me| gpa.free(me);
            gpa.free(descs);
        }
        @memset(descs, .{
            .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
            .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
            .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
        });
        const seen = try gpa.alloc([3]bool, c.mtp_layers);
        defer gpa.free(seen);
        @memset(seen, .{ false, false, false });

        for (0..hdr0.tensor_count) |ti| {
            var td: sioq.TensorDesc = undefined;
            @memcpy(std.mem.asBytes(&td), table_raw[ti * desc_sz ..][0..desc_sz]);
            const lp = parseMtpLayerAndProj(td.nameSlice()) orelse continue;
            if (lp.layer >= c.mtp_layers) continue;
            const is_mixed = (td.tier == @backingInt(sioq.Tier.mixed_expert_bank));
            if (td.tier != @backingInt(sioq.Tier.trellis_i8) and !is_mixed) return error.Unsupported;
            if (td.codebook != @backingInt(sioq.Codebook.cpt_i8) and td.codebook != @backingInt(sioq.Codebook.cpt_fp8)) return error.Unsupported;
            if (td.scale_mode != @backingInt(sioq.ScaleMode.tile128_fp16) and
                td.scale_mode != @backingInt(sioq.ScaleMode.trellis_g128_f16) and
                td.scale_mode != @backingInt(sioq.ScaleMode.trellis_row_u4_g128))
                return error.Unsupported;
            if (td.state_bits != 12 and td.state_bits != 16) return error.Unsupported;
            if (td.shard_index >= n_shards or td.num_experts != c.dspark_experts) return error.BadSioqHeader;
            const want_rows: u32 = if (lp.proj == 2) c.hidden else c.expert_width;
            const want_cols: u32 = if (lp.proj == 2) c.expert_width else c.hidden;
            if (td.rows != want_rows or td.cols != want_cols) return error.BadExpertShape;

            if (descs[lp.layer][lp.proj].mixed_entries) |old_me| {
                gpa.free(old_me);
                descs[lp.layer][lp.proj].mixed_entries = null;
            }
            if (is_mixed) {
                if ((hdr0.flags & sioq.HdrFlags.PER_EXPERT_TIER) == 0) return error.BadSioqHeader;
                const want_aux: u64 = @as(u64, td.num_experts) * @sizeOf(sioq.ExpertTierEntry);
                if (td.aux_bytes != want_aux) return error.BadSioqHeader;
                const aux_raw = try gpa.alloc(u8, @intCast(want_aux));
                defer gpa.free(aux_raw);
                try preadExact(fds[td.shard_index], aux_raw, td.aux_offset);
                const slice_entries = try parseMixedExpertAux(gpa, aux_raw, td.num_experts, mtp_ep_lo, mtp_ep_len, td.rows, td.cols, td.codebook, td.scale_mode, td.data_bytes, td.scale_bytes);
                descs[lp.layer][lp.proj] = .{
                    .shard_idx = td.shard_index,
                    .is_mixed = true,
                    .data_off = td.data_offset,
                    .data_bytes = td.data_bytes,
                    .scale_off = td.scale_offset,
                    .scale_bytes = td.scale_bytes,
                    .per_expert_data = 0,
                    .per_expert_scale = 0,
                    .rate_q4 = td.rate_q4,
                    .state_bits = td.state_bits,
                    .codebook = td.codebook,
                    .scale_mode = td.scale_mode,
                    .rows = td.rows,
                    .cols = td.cols,
                    .mixed_entries = slice_entries,
                };
            } else {
                const per_d = td.data_bytes / td.num_experts;
                const per_s = td.scale_bytes / td.num_experts;
                if (per_d * td.num_experts != td.data_bytes or per_s * td.num_experts != td.scale_bytes) return error.BadSioqHeader;
                descs[lp.layer][lp.proj] = .{
                    .shard_idx = td.shard_index,
                    .is_mixed = false,
                    .data_off = td.data_offset,
                    .data_bytes = td.data_bytes,
                    .scale_off = td.scale_offset,
                    .scale_bytes = td.scale_bytes,
                    .per_expert_data = per_d,
                    .per_expert_scale = per_s,
                    .rate_q4 = td.rate_q4,
                    .state_bits = td.state_bits,
                    .codebook = td.codebook,
                    .scale_mode = td.scale_mode,
                    .rows = td.rows,
                    .cols = td.cols,
                };
            }
            seen[lp.layer][lp.proj] = true;
        }
        for (0..c.mtp_layers) |mi| for (0..3) |pi| if (!seen[mi][pi]) return error.MissingTensor;

        const mtp_layers = try gpa.alloc(LayerCold, c.mtp_layers);
        var built: usize = 0;
        errdefer {
            for (mtp_layers[0..built]) |*lv| lv.buf.free();
            gpa.free(mtp_layers);
        }
        var total_bytes: u64 = 0;
        var min_r: u32 = std.math.maxInt(u32);
        var max_r: u32 = 0;
        for (0..c.mtp_layers) |mi| {
            const d1 = descs[mi][0];
            const d3 = descs[mi][1];
            const d2 = descs[mi][2];
            var plan_w1: ?CompactedProjPlan = if (d1.is_mixed) try buildCompactedProjPlan(gpa, mtp_ep_len, d1.mixed_entries.?, d1.per_expert_data, d1.per_expert_scale, d1.rate_q4, null) else null;
            defer if (plan_w1) |*p| gpa.free(p.meta);
            var plan_w3: ?CompactedProjPlan = if (d3.is_mixed) try buildCompactedProjPlan(gpa, mtp_ep_len, d3.mixed_entries.?, d3.per_expert_data, d3.per_expert_scale, d3.rate_q4, null) else null;
            defer if (plan_w3) |*p| gpa.free(p.meta);
            var plan_w2: ?CompactedProjPlan = if (d2.is_mixed) try buildCompactedProjPlan(gpa, mtp_ep_len, d2.mixed_entries.?, d2.per_expert_data, d2.per_expert_scale, d2.rate_q4, null) else null;
            defer if (plan_w2) |*p| gpa.free(p.meta);

            const b_w1d: u64 = if (plan_w1) |p| p.data_bytes else @as(u64, mtp_ep_len) * d1.per_expert_data;
            const b_w1s: u64 = if (plan_w1) |p| p.scale_bytes else @as(u64, mtp_ep_len) * d1.per_expert_scale;
            const b_w3d: u64 = if (plan_w3) |p| p.data_bytes else @as(u64, mtp_ep_len) * d3.per_expert_data;
            const b_w3s: u64 = if (plan_w3) |p| p.scale_bytes else @as(u64, mtp_ep_len) * d3.per_expert_scale;
            const b_w2d: u64 = if (plan_w2) |p| p.data_bytes else @as(u64, mtp_ep_len) * d2.per_expert_data;
            const b_w2s: u64 = if (plan_w2) |p| p.scale_bytes else @as(u64, mtp_ep_len) * d2.per_expert_scale;
            const meta_bytes: u64 = @as(u64, mtp_ep_len) * @sizeOf(CptExpertMeta);

            const off_w1d: u64 = 0;
            const off_w1s: u64 = std.mem.alignForward(u64, off_w1d + b_w1d, 256);
            const off_w3d: u64 = std.mem.alignForward(u64, off_w1s + b_w1s, 256);
            const off_w3s: u64 = std.mem.alignForward(u64, off_w3d + b_w3d, 256);
            const off_w2d: u64 = std.mem.alignForward(u64, off_w3s + b_w3s, 256);
            const off_w2s: u64 = std.mem.alignForward(u64, off_w2d + b_w2d, 256);
            var cursor: u64 = std.mem.alignForward(u64, off_w2s + b_w2s, 256);
            const off_m1: u64 = if (plan_w1 != null) blk: {
                const o = cursor;
                cursor = std.mem.alignForward(u64, cursor + meta_bytes, 256);
                break :blk o;
            } else 0;
            const off_m3: u64 = if (plan_w3 != null) blk: {
                const o = cursor;
                cursor = std.mem.alignForward(u64, cursor + meta_bytes, 256);
                break :blk o;
            } else 0;
            const off_m2: u64 = if (plan_w2 != null) blk: {
                const o = cursor;
                cursor = std.mem.alignForward(u64, cursor + meta_bytes, 256);
                break :blk o;
            } else 0;
            const layer_bytes: usize = @intCast(@max(cursor, 256));
            const buf = try cuda.DeviceBuffer.alloc(dm.d, layer_bytes);
            errdefer {
                var bb = buf;
                bb.free();
            }
            if (plan_w1) |*p| try uploadCompactedProj(dm.d, fds[d1.shard_idx], &d1, mtp_ep_lo, p, buf.ptr + off_w1d, buf.ptr + off_w1s, buf.ptr + off_m1, stage) else {
                try uploadSliceFromFd(dm.d, fds[d1.shard_idx], d1.data_off + @as(u64, mtp_ep_lo) * d1.per_expert_data, buf.ptr + off_w1d, b_w1d, stage);
                try uploadSliceFromFd(dm.d, fds[d1.shard_idx], d1.scale_off + @as(u64, mtp_ep_lo) * d1.per_expert_scale, buf.ptr + off_w1s, b_w1s, stage);
            }
            if (plan_w3) |*p| try uploadCompactedProj(dm.d, fds[d3.shard_idx], &d3, mtp_ep_lo, p, buf.ptr + off_w3d, buf.ptr + off_w3s, buf.ptr + off_m3, stage) else {
                try uploadSliceFromFd(dm.d, fds[d3.shard_idx], d3.data_off + @as(u64, mtp_ep_lo) * d3.per_expert_data, buf.ptr + off_w3d, b_w3d, stage);
                try uploadSliceFromFd(dm.d, fds[d3.shard_idx], d3.scale_off + @as(u64, mtp_ep_lo) * d3.per_expert_scale, buf.ptr + off_w3s, b_w3s, stage);
            }
            if (plan_w2) |*p| try uploadCompactedProj(dm.d, fds[d2.shard_idx], &d2, mtp_ep_lo, p, buf.ptr + off_w2d, buf.ptr + off_w2s, buf.ptr + off_m2, stage) else {
                try uploadSliceFromFd(dm.d, fds[d2.shard_idx], d2.data_off + @as(u64, mtp_ep_lo) * d2.per_expert_data, buf.ptr + off_w2d, b_w2d, stage);
                try uploadSliceFromFd(dm.d, fds[d2.shard_idx], d2.scale_off + @as(u64, mtp_ep_lo) * d2.per_expert_scale, buf.ptr + off_w2s, b_w2s, stage);
            }
            const r1: u32 = if (plan_w1) |p| p.max_rate_q4 else d1.rate_q4;
            const r3: u32 = if (plan_w3) |p| p.max_rate_q4 else d3.rate_q4;
            const r2: u32 = if (plan_w2) |p| p.max_rate_q4 else d2.rate_q4;
            min_r = @min(min_r, @min(if (plan_w1) |p| p.min_rate_q4 else d1.rate_q4, @min(if (plan_w3) |p| p.min_rate_q4 else d3.rate_q4, if (plan_w2) |p| p.min_rate_q4 else d2.rate_q4)));
            max_r = @max(max_r, @max(r1, @max(r3, r2)));
            mtp_layers[mi] = .{
                .buf = buf,
                .w1_data = buf.ptr + off_w1d,
                .w1_scale = buf.ptr + off_w1s,
                .w3_data = buf.ptr + off_w3d,
                .w3_scale = buf.ptr + off_w3s,
                .w2_data = buf.ptr + off_w2d,
                .w2_scale = buf.ptr + off_w2s,
                .meta_w1 = if (plan_w1 != null) buf.ptr + off_m1 else 0,
                .meta_w3 = if (plan_w3 != null) buf.ptr + off_m3 else 0,
                .meta_w2 = if (plan_w2 != null) buf.ptr + off_m2 else 0,
                .per_expert_data_w1 = d1.per_expert_data,
                .per_expert_data_w3 = d3.per_expert_data,
                .per_expert_data_w2 = d2.per_expert_data,
                .per_expert_scale_w1 = @intCast(d1.per_expert_scale),
                .per_expert_scale_w3 = @intCast(d3.per_expert_scale),
                .per_expert_scale_w2 = @intCast(d2.per_expert_scale),
                .rate_q4_w1 = r1,
                .rate_q4_w3 = r3,
                .rate_q4_w2 = r2,
                .min_rate_q4_w1 = if (plan_w1) |p| p.min_rate_q4 else d1.rate_q4,
                .min_rate_q4_w3 = if (plan_w3) |p| p.min_rate_q4 else d3.rate_q4,
                .min_rate_q4_w2 = if (plan_w2) |p| p.min_rate_q4 else d2.rate_q4,
                .sum_rate_q4_w1 = if (plan_w1) |p| p.sum_rate_q4 else @as(u64, mtp_ep_len) * d1.rate_q4,
                .sum_rate_q4_w3 = if (plan_w3) |p| p.sum_rate_q4 else @as(u64, mtp_ep_len) * d3.rate_q4,
                .sum_rate_q4_w2 = if (plan_w2) |p| p.sum_rate_q4 else @as(u64, mtp_ep_len) * d2.rate_q4,
                .state_bits_w1 = d1.state_bits,
                .state_bits_w3 = d3.state_bits,
                .state_bits_w2 = d2.state_bits,
                .cb_w1 = d1.codebook,
                .cb_w3 = d3.codebook,
                .cb_w2 = d2.codebook,
                .scale_mode_w1 = d1.scale_mode,
                .scale_mode_w3 = d3.scale_mode,
                .scale_mode_w2 = d2.scale_mode,
            };
            built += 1;
            total_bytes += layer_bytes;
        }
        for (fds[0..n_shards]) |fd| linux_fadv.drop(fd, 0, 0);
        dm.mtp_layers = mtp_layers;
        dm.mtp_ep_len = mtp_ep_len;
        dm.mtp_topk = c.dspark_topk;
        dm.mtp_cold_bytes = total_bytes;
        const ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;
        if (!quiet) {
            std.log.info("dsv41 cuda sioq-dynamoe: mtp.0..{d} cold CPT-FP8 {d:.2} GiB ({d:.0} ms, E={d}/rank, topk={d}, rate_q4={d}..{d})", .{
                c.mtp_layers - 1,
                @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                ms,
                mtp_ep_len,
                c.dspark_topk,
                min_r,
                max_r,
            });
        }
    }

    fn initHotCompanion(dm: *DynaMoE, ctx: *const cuda.Context, dir: []const u8, stage: []u8, plan_link: ?*tp.planlink.PlanLink, pre_elide: *const PreElidePlan) !void {
        const hot_gib: u64 = if (pre_elide.hot_gib_decided) blk: {
            dm.avail_gib_at_boot = pre_elide.avail_gib_at_boot;
            break :blk pre_elide.chosen_hot_gib;
        } else blk: {
            const local_gib = try parseHotGibEnv(ctx, &dm.avail_gib_at_boot);
            break :blk try agreeMinHotGib(plan_link, local_gib);
        };
        dm.chosen_hot_gib = hot_gib;
        if (hot_gib == 0) {
            if (pre_elide.active) return error.ElidedSlotNotPinned;
            dm.mode = .off;
            return;
        }
        const p0 = try std.fmt.allocPrintSentinel(dm.gpa, "{s}/hot_mxfp4/layer_00.sioqhi", .{dir}, 0);
        defer dm.gpa.free(p0);
        const fd0 = c_io.open(p0, O_RDONLY);
        if (fd0 < 0) {
            if (pre_elide.active) return error.MissingHotCompanion;
            dm.mode = .off;
            return;
        }
        _ = c_io.close(fd0);

        for (0..dm.num_layers) |li| {
            const lp = try std.fmt.allocPrintSentinel(dm.gpa, "{s}/hot_mxfp4/layer_{d:0>2}.sioqhi", .{ dir, li }, 0);
            defer dm.gpa.free(lp);
            const fd = c_io.open(lp, O_RDONLY);
            if (fd < 0) return error.MissingHotCompanion;
            const hdr = validateHiHeaderFd(fd, dm.cold_weights_sha256, dm.cold_source_sha256) catch |err| {
                _ = c_io.close(fd);
                return err;
            };
            if (hdr.hot_tier != @backingInt(sioq.Tier.mxfp4) or
                hdr.companion_kind != @backingInt(sioq.HiCompanionKind.full_replace) or
                hdr.expert_stride != SLOT_BYTES or
                hdr.num_experts != dm.num_experts)
            {
                _ = c_io.close(fd);
                return error.BadHotCompanion;
            }
            dm.hi_files[li] = .{
                .fd = fd,
                .payload_offset = hdr.payload_offset,
                .expert_stride = hdr.expert_stride,
                .num_experts = hdr.num_experts,
            };
        }
        dm.has_hi = true;

        const n_local_total: usize = @as(usize, dm.num_layers) * dm.ep_len;
        const h_tbl_bytes = @max(n_local_total * @sizeOf(HotExpertPtrs), 256);
        try dm.d.check(dm.d.api.cuMemHostAlloc(&dm.h_hot_tables_raw, h_tbl_bytes, HOST_ALLOC_PORTABLE), "sioq pin hot_tables");
        dm.h_hot_tables = @as([*]HotExpertPtrs, @ptrCast(@alignCast(dm.h_hot_tables_raw.?)))[0..n_local_total];
        @memset(dm.h_hot_tables, .{});
        dm.expert_to_slot = try dm.gpa.alloc(u32, n_local_total);
        @memset(dm.expert_to_slot, INVALID_SLOT);
        dm.sens_score = try dm.gpa.alloc(f32, n_local_total);
        @memset(dm.sens_score, 1.0);
        dm.ewma = try dm.gpa.alloc(f32, n_local_total);
        @memset(dm.ewma, 0.0);
        dm.hit_streak = try dm.gpa.alloc(u16, n_local_total);
        @memset(dm.hit_streak, 0);
        dm.inflight = try dm.gpa.alloc(bool, n_local_total);
        @memset(dm.inflight, false);

        if (pre_elide.active) {
            dm.layer_psi = pre_elide.layer_psi;
            @memcpy(dm.sens_score, pre_elide.sens_score);
            dm.has_sensitivity = pre_elide.has_sensitivity;
        } else {
            dm.loadSensitivity(dir);
        }

        const layout = if (pre_elide.active) pre_elide.layout else proto.computeSlabLayout(
            hot_gib,
            n_local_total,
            dm.num_layers,
            MIN_LAYER_FLOOR,
            dm.hot_split,
            dm.mode == .adaptive,
            STAGING_SLOTS,
        );
        if (layout.active_slots < dm.num_layers) {
            if (pre_elide.active) return error.ElidedSlotNotPinned;
            dm.mode = .off;
            dm.has_hi = false;
            return;
        }
        dm.slab_layout = layout;
        const staging: u32 = layout.staging;
        dm.total_slots = layout.total_slots;
        dm.active_slots = layout.active_slots;
        dm.slots = try dm.gpa.alloc(PoolSlot, dm.total_slots);
        @memset(dm.slots, .{});

        dm.hot_pool = try cuda.DeviceBuffer.alloc(dm.d, layout.pool_bytes);

        const tbl_bytes = @as(usize, dm.ep_len) * @sizeOf(HotExpertPtrs);
        for (0..dm.num_layers) |li| {
            var tb = try cuda.DeviceBuffer.alloc(dm.d, tbl_bytes);
            try tb.fill8(0, null);
            dm.d_hot_tables[li] = tb;
        }

        dm.free_staging_head = 0;
        dm.free_staging_tail = 0;
        for (0..staging) |i| {
            dm.pushFreeStaging(.{ .slot = dm.active_slots + @as(u32, @intCast(i)), .wait_ev = null });
        }

        // Pre-warm top-sensitivity owned experts per layer
        try dm.prewarmPool(
            stage,
            if (pre_elide.active) pre_elide.picks else null,
            if (pre_elide.active) pre_elide.elided_w2_mask else null,
        );

        dm.max_prom_per_step = blk: {
            const raw = std.c.getenv("TF_DSV41_DYNAMOE_MAX_PROM") orelse break :blk 8;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const v = std.fmt.parseInt(usize, s, 10) catch 8;
            break :blk @max(@as(usize, 1), @min(@as(usize, 64), v));
        };

        const want_tally = (dm.mode == .adaptive and staging > 0) or dm.stats_verbose;
        if (want_tally) {
            const tally_bytes = n_local_total * @sizeOf(u32);
            var dt = try cuda.DeviceBuffer.alloc(dm.d, @max(tally_bytes, 256));
            try dt.fill8(0, null);
            dm.d_tally = dt;
            const n_bufs: usize = if (dm.async_tally) 2 else 1;
            for (0..n_bufs) |bi| {
                try dm.d.check(dm.d.api.cuMemHostAlloc(&dm.h_tally_raw[bi], @max(tally_bytes, 256), HOST_ALLOC_PORTABLE), "sioq pin tally");
                dm.h_tally[bi] = @as([*]u32, @ptrCast(@alignCast(dm.h_tally_raw[bi].?)))[0..n_local_total];
                @memset(dm.h_tally[bi], 0);
                if (dm.async_tally) {
                    var ev: cuda.abi.Event = null;
                    try dm.d.check(dm.d.api.cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING), "sioq tally_ev create");
                    dm.tally_ev[bi] = ev;
                }
            }
        }

        if (dm.mode == .adaptive and staging > 0) {
            for (0..Q_CAP) |ei| {
                var ev: cuda.abi.Event = null;
                try dm.d.check(dm.d.api.cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING), "sioq ev_evict create");
                dm.ev_pool[ei] = ev;
            }

            const n_workers: usize = blk: {
                const raw = std.c.getenv("TF_DSV41_DYNAMOE_WORKERS") orelse break :blk MAX_WORKERS;
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                const v = std.fmt.parseInt(usize, s, 10) catch MAX_WORKERS;
                break :blk @max(@as(usize, 1), @min(@as(usize, MAX_WORKERS), v));
            };
            for (0..n_workers) |wi| {
                try dm.d.check(dm.d.api.cuMemHostAlloc(&dm.bounce_raws[wi], SLOT_BYTES, HOST_ALLOC_PORTABLE), "sioq pin bounce");
                dm.copy_streams[wi] = try cuda.Stream.init(dm.d, true);
                dm.workers[wi] = try std.Thread.spawn(.{}, workerMain, .{ dm, wi });
            }
        }
    }

    fn loadSensitivity(dm: *DynaMoE, dir: []const u8) void {
        dm.has_sensitivity = loadSensitivityArrays(
            dm.gpa,
            dir,
            dm.num_layers,
            dm.num_experts,
            dm.ep_lo,
            dm.ep_len,
            &dm.layer_psi,
            dm.sens_score,
        );
    }

    fn prewarmPool(
        dm: *DynaMoE,
        stage: []u8,
        pre_picks_opt: ?[]const proto.PrewarmPick,
        elided_w2_mask_opt: ?[]const bool,
    ) !void {
        const pool_ptr = dm.hot_pool.?.ptr;
        var owned_picks: ?[]proto.PrewarmPick = null;
        defer if (owned_picks) |op| dm.gpa.free(op);
        const picks: []const proto.PrewarmPick = if (pre_picks_opt) |pp| pp else blk: {
            const p = try proto.selectGlobalPrewarm(
                dm.gpa,
                dm.num_layers,
                dm.ep_len,
                dm.active_slots,
                MIN_LAYER_FLOOR,
                dm.layer_psi[0..dm.num_layers],
                dm.sens_score,
                dm.pin_pct,
            );
            owned_picks = p;
            break :blk p;
        };

        var next_slot: u32 = 0;
        var n_pinned: u32 = 0;
        for (picks) |pk| {
            if (next_slot >= dm.active_slots) break;
            const kind = dm.slab_layout.slotKind(next_slot);
            const li: usize = pk.layer;
            const loc: usize = pk.local_slot;
            const hf = dm.hi_files[li];
            const global_e = dm.ep_lo + pk.local_slot;
            const foff = hf.payload_offset + @as(u64, global_e) * hf.expert_stride +
                (if (kind == .down) @as(u64, OFF_W2P) else 0);
            const copy_bytes: u64 = if (kind == .down) proto.SLAB_BYTES else SLOT_BYTES;
            const dst_gpu = pool_ptr + @as(u64, dm.slab_layout.slotByteOffset(next_slot));
            uploadSliceFromFd(dm.d, hf.fd, foff, dst_gpu, copy_bytes, stage) catch |err| {
                dm.pread_errors += 1;
                if (elided_w2_mask_opt) |em| {
                    if (em[li * dm.ep_len + loc]) return err; // fail-closed: cannot skip an elided slot!
                }
                continue;
            };
            const is_pinned = pk.pinned or (kind != dm.slab_layout.staging_kind);
            dm.slots[next_slot] = .{
                .in_use = true,
                .pinned = is_pinned,
                .kind = kind,
                .layer = pk.layer,
                .local_slot = pk.local_slot,
                .last_touch_step = 0,
                .pin_until_step = GRACE_STEPS,
            };
            dm.expert_to_slot[li * dm.ep_len + loc] = next_slot;
            dm.layer_hot_count[li] += 1;
            if (is_pinned) n_pinned += 1;
            const tbl = dm.h_hot_tables[li * dm.ep_len ..][0..dm.ep_len];
            tbl[loc] = slotPtrsFor(pool_ptr, dm.slab_layout, next_slot, kind);
            next_slot += 1;
        }
        if (elided_w2_mask_opt) |em| {
            if (dm.mode != .pinned) return error.ElideRequiresPinnedMode;
            for (em, 0..) |is_elided, idx| {
                if (is_elided and dm.h_hot_tables[idx].w2p == 0) return error.ElidedSlotNotPinned;
            }
        }
        dm.pinned_slots = n_pinned;
        for (0..dm.num_layers) |li| {
            const tbl = dm.h_hot_tables[li * dm.ep_len ..][0..dm.ep_len];
            try dm.d_hot_tables[li].?.upload(0, std.mem.sliceAsBytes(tbl));
            // P11 (voltasm #42): evict SIOQHI01 hot companion header/prewarm pages from Linux VFS page cache.
            if (dm.hi_files[li].fd >= 0) linux_fadv.drop(dm.hi_files[li].fd, 0, 0);
        }
        if (!quiet) {
            var min_c: u32 = std.math.maxInt(u32);
            var max_c: u32 = 0;
            var sum_c: u32 = 0;
            for (0..dm.num_layers) |li| {
                const c = dm.layer_hot_count[li];
                min_c = @min(min_c, c);
                max_c = @max(max_c, c);
                sum_c += c;
            }
            std.log.info(
                "dsv41 cuda sioq-dynamoe prewarm: {d}/{d} active slots filled ({d} pinned {d}%, {d} adaptive, per_layer={d}..{d}, siqsens={s})",
                .{ sum_c, dm.active_slots, n_pinned, dm.pin_pct, sum_c -| n_pinned, min_c, max_c, if (dm.has_sensitivity) "loaded" else "uniform" },
            );
        }
    }

    fn workerMain(dm: *DynaMoE, worker_idx: usize) void {
        _ = dm.d.api.cuCtxSetCurrent(dm.cuda_ctx);
        const bounce: [*]u8 = @ptrCast(dm.bounce_raws[worker_idx].?);
        const pool_ptr = dm.hot_pool.?.ptr;
        const cs = dm.copy_streams[worker_idx].?;

        while (!dm.stop_flag.load(.acquire)) {
            var job: SwapJob = undefined;
            var got = false;
            dm.q_lock.lock();
            if (dm.req_head != dm.req_tail) {
                job = dm.req_q[dm.req_head & Q_MASK];
                dm.req_head += 1;
                got = true;
            }
            dm.q_lock.unlock();

            if (!got) {
                _ = c_io.usleep(250);
                continue;
            }

            const hf = dm.hi_files[job.layer];
            const global_e: u64 = dm.ep_lo + job.local_slot;
            const is_down = (job.kind == .down);
            const copy_bytes: usize = if (is_down) proto.SLAB_BYTES else SLOT_BYTES;
            const foff = hf.payload_offset + global_e * hf.expert_stride + (if (is_down) @as(u64, OFF_W2P) else 0);
            const ok_read = blk: {
                // 256 KiB chunked pread yielding to active Engram NVMe reads (prevents NVMe queue head-of-line stalls)
                const CHUNK_BYTES: usize = 256 * 1024;
                var off_c: usize = 0;
                while (off_c < copy_bytes) {
                    var spins: u32 = 0;
                    while (engram_rows.engram_io_busy.load(.acquire) > 0 and spins < 50) : (spins += 1) {
                        _ = c_io.usleep(100);
                    }
                    const n_c = @min(CHUNK_BYTES, copy_bytes - off_c);
                    preadExact(hf.fd, bounce[off_c .. off_c + n_c], foff + off_c) catch break :blk false;
                    linux_fadv.drop(hf.fd, foff + off_c, n_c);
                    off_c += n_c;
                }
                // Wait for compute stream to finish zeroing evicted hot_table entry before overwriting recycled slot
                if (job.wait_ev) |ev| {
                    if (dm.d.api.cuStreamWaitEvent(cs.handle, ev, 0) != cuda.abi.success)
                        break :blk false;
                }
                const dst_gpu = pool_ptr + @as(u64, dm.slab_layout.slotByteOffset(job.staging_slot));
                if (dm.d.api.cuMemcpyHtoDAsync_v2(dst_gpu, bounce, copy_bytes, cs.handle) != cuda.abi.success)
                    break :blk false;
                if (dm.d.api.cuStreamSynchronize(cs.handle) != cuda.abi.success)
                    break :blk false;
                break :blk true;
            };
            job.ok = ok_read;

            dm.q_lock.lock();
            dm.done_q[dm.done_tail & Q_MASK] = job;
            dm.done_tail += 1;
            dm.q_lock.unlock();
        }
    }

    /// Issue cold CPT-I8 + optional hot MXFP4 routed expert kernels for layer `a.layer` (CUDA-graph safe!).
    pub fn dispatch(dm: *const DynaMoE, ops: dk.release.sioq.Ops, a: DispatchArgs) !void {
        const is_mtp = a.layer >= dm.num_layers;
        const lv: *const LayerCold = if (is_mtp) blk: {
            const mi = a.layer - dm.num_layers;
            if (mi >= dm.mtp_layers.len) return error.LayerOutOfBounds;
            break :blk &dm.mtp_layers[mi];
        } else &dm.layers[a.layer];
        const eff_ep_len: u32 = if (is_mtp) dm.mtp_ep_len else dm.ep_len;
        const eff_topk: u32 = if (is_mtp) dm.mtp_topk else dm.topk;
        const max_active: u32 = @min(eff_ep_len, a.n_rows * eff_topk);
        const hot_ptr: u64 = if (!is_mtp and dm.has_hi and dm.mode != .off) dm.d_hot_tables[a.layer].?.ptr else 0;

        // P14 (exllamav3 #764): gate bulk prefill chunks (n_rows > 32) out of decode promotion tallies by default.
        if (!is_mtp and dm.has_hi and (dm.mode == .adaptive or dm.stats_verbose) and (a.n_rows <= 32 or dm.prefill_tally)) {
            if (dm.d_tally) |dt| {
                try ops.tally(.{
                    .offs = a.offs,
                    .active = a.active,
                    .nactive = a.nactive,
                    .tally = dt.ptr,
                    .layer = a.layer,
                    .nslots = dm.ep_len,
                });
            }
        }

        const all_cpt_fp8_12 = (lv.cb_w1 == 2 and lv.cb_w3 == 2 and lv.cb_w2 == 2 and
            lv.state_bits_w1 == 12 and lv.state_bits_w3 == 12 and lv.state_bits_w2 == 12);

        // Cold CPT-I8 / CPT-FP8 CurveTQ (skips slots with hot_table[slot].w1p != nullptr)
        try ops.cptGateUp(.{
            .w1 = lv.w1_data,
            .s1 = lv.w1_scale,
            .w3 = lv.w3_data,
            .s3 = lv.w3_scale,
            .x = a.x_bf16,
            .wts = a.wts,
            .pair_tok = a.pair_tok,
            .offs = a.offs,
            .active = a.active,
            .nactive = a.nactive,
            .hot_table = hot_ptr,
            .act_out = a.act_cold,
            .per_expert_data_w1 = lv.per_expert_data_w1,
            .per_expert_data_w3 = lv.per_expert_data_w3,
            .per_expert_scale_w1 = lv.per_expert_scale_w1,
            .per_expert_scale_w3 = lv.per_expert_scale_w3,
            .hidden = dm.hidden,
            .inter = dm.inter,
            .nslots = eff_ep_len,
            .topk = eff_topk,
            .rate_q4_w1 = lv.rate_q4_w1,
            .rate_q4_w3 = lv.rate_q4_w3,
            .state_bits_w1 = lv.state_bits_w1,
            .state_bits_w3 = lv.state_bits_w3,
            .cb_w1 = lv.cb_w1,
            .cb_w3 = lv.cb_w3,
            .limit = dm.swiglu_limit,
            .scale_modes_packed = (lv.scale_mode_w1 & 0xFFFF) | ((lv.scale_mode_w3 & 0xFFFF) << 16),
            .hq_codes = if (hot_ptr != 0 or all_cpt_fp8_12) a.hq_codes else 0,
            .hq_scales = if (hot_ptr != 0 or all_cpt_fp8_12) a.hq_scales else 0,
            .meta_w1 = lv.meta_w1,
            .meta_w3 = lv.meta_w3,
            .xq_codes = if (all_cpt_fp8_12) a.xq_codes else 0,
            .xq_scales = if (all_cpt_fp8_12) a.xq_scales else 0,
        }, max_active, a.n_rows);

        try ops.cptDown(.{
            .w2 = lv.w2_data,
            .s2 = lv.w2_scale,
            .act = a.act_cold,
            .offs = a.offs,
            .active = a.active,
            .nactive = a.nactive,
            .hot_table = hot_ptr,
            .part = a.part_bf16,
            .per_expert_data = lv.per_expert_data_w2,
            .per_expert_scale = lv.per_expert_scale_w2,
            .hidden = dm.hidden,
            .inter = dm.inter,
            .nslots = eff_ep_len,
            .rate_q4 = lv.rate_q4_w2,
            .state_bits = lv.state_bits_w2,
            .cb = lv.cb_w2,
            .scale_mode = lv.scale_mode_w2,
            .meta_w2 = lv.meta_w2,
            .act_q_codes = if (all_cpt_fp8_12) a.hq_codes else 0,
            .act_q_scales = if (all_cpt_fp8_12) a.hq_scales else 0,
        }, max_active, a.n_rows, eff_topk);

        // Hot lossless MXFP4 via sm_121a hardware MMA (only when companion is resident)
        if (hot_ptr != 0) {
            try ops.hotGateUp(.{
                .x = a.xq_codes,
                .x_ld = @intCast(dm.hidden),
                .xs = a.xq_scales,
                .xs_ld = @intCast(dm.hidden / 32),
                .hot_table = hot_ptr,
                .wts = a.wts,
                .pair_tok = a.pair_tok,
                .offs = a.offs,
                .active = a.active,
                .nactive = a.nactive,
                .codes = a.hq_codes,
                .scales = a.hq_scales,
                .n = @intCast(dm.inter),
                .k = @intCast(dm.hidden),
                .topk = @intCast(dm.topk),
                .nslots = @intCast(dm.ep_len),
            }, max_active, a.n_rows);

            try ops.hotDown(.{
                .x = a.hq_codes,
                .xs = a.hq_scales,
                .hot_table = hot_ptr,
                .offs = a.offs,
                .active = a.active,
                .nactive = a.nactive,
                .part = a.part_bf16,
                .n = @intCast(dm.hidden),
                .k = @intCast(dm.inter),
                .nslots = @intCast(dm.ep_len),
            }, max_active, a.n_rows, dm.topk);
        }
    }

    fn freeStagingCount(dm: *const DynaMoE) u32 {
        return dm.free_staging_tail -% dm.free_staging_head;
    }

    fn pushFreeStaging(dm: *DynaMoE, ent: StagingEntry) void {
        if (dm.freeStagingCount() < STAGING_SLOTS) {
            dm.free_staging[dm.free_staging_tail & (STAGING_SLOTS - 1)] = ent;
            dm.free_staging_tail +%= 1;
        }
    }

    fn popFreeStaging(dm: *DynaMoE) StagingEntry {
        const ent = dm.free_staging[dm.free_staging_head & (STAGING_SLOTS - 1)];
        dm.free_staging_head +%= 1;
        return ent;
    }

    fn pushFrontFreeStaging(dm: *DynaMoE, ent: StagingEntry) void {
        if (dm.freeStagingCount() < STAGING_SLOTS) {
            dm.free_staging_head -%= 1;
            dm.free_staging[dm.free_staging_head & (STAGING_SLOTS - 1)] = ent;
        }
    }

    fn commitDoneJobs(dm: *DynaMoE, stream: cuda.Stream) void {
        const pool_ptr = dm.hot_pool.?.ptr;
        while (true) {
            var job: SwapJob = undefined;
            var has = false;
            dm.q_lock.lock();
            if (dm.done_head != dm.done_tail) {
                job = dm.done_q[dm.done_head & Q_MASK];
                dm.done_head += 1;
                has = true;
            }
            dm.q_lock.unlock();
            if (!has) break;

            const idx = @as(usize, job.layer) * dm.ep_len + job.local_slot;
            dm.inflight[idx] = false;

            if (!job.ok) {
                dm.pread_errors += 1;
                dm.pushFreeStaging(.{ .slot = job.staging_slot, .wait_ev = null });
                continue;
            }

            // Check INVALID_SLOT BEFORE evicting victim_slot so duplicate completions never leak a slot.
            if (dm.expert_to_slot[idx] != INVALID_SLOT) {
                if (job.victim_slot != INVALID_SLOT and dm.slots[job.victim_slot].in_use) {
                    dm.slots[job.victim_slot].pin_until_step = dm.step;
                }
                dm.pushFreeStaging(.{ .slot = job.staging_slot, .wait_ev = null });
                continue;
            }

            if (job.victim_slot != INVALID_SLOT and dm.slots[job.victim_slot].in_use) {
                const vs = dm.slots[job.victim_slot];
                const vidx = @as(usize, vs.layer) * dm.ep_len + vs.local_slot;
                var ev_rec: ?cuda.abi.Event = null;
                if (dm.expert_to_slot[vidx] == job.victim_slot) {
                    dm.expert_to_slot[vidx] = INVALID_SLOT;
                    if (dm.layer_hot_count[vs.layer] > 0) dm.layer_hot_count[vs.layer] -= 1;
                    const vtbl = dm.h_hot_tables[@as(usize, vs.layer) * dm.ep_len ..][0..dm.ep_len];
                    vtbl[vs.local_slot] = .{};
                    const off_b = @as(u64, vs.local_slot) * @sizeOf(HotExpertPtrs);
                    _ = dm.d.api.cuMemcpyHtoDAsync_v2(dm.d_hot_tables[vs.layer].?.ptr + off_b, &vtbl[vs.local_slot], @sizeOf(HotExpertPtrs), stream.handle);
                    if (dm.ev_pool[dm.ev_cursor & Q_MASK]) |ev| {
                        dm.ev_cursor +%= 1;
                        if (dm.d.api.cuEventRecord(ev, stream.handle) == cuda.abi.success) {
                            ev_rec = ev;
                        }
                    }
                    dm.evictions += 1;
                }
                dm.slots[job.victim_slot].in_use = false;
                dm.pushFreeStaging(.{ .slot = job.victim_slot, .wait_ev = ev_rec });
            }

            dm.slots[job.staging_slot] = .{
                .in_use = true,
                .pinned = false,
                .kind = job.kind,
                .layer = job.layer,
                .local_slot = job.local_slot,
                .last_touch_step = dm.step,
                .last_touch_ns = if (dm.lru_cfg.step_clock_only) 0 else proto.monotonicNs(),
                .pin_until_step = dm.step + GRACE_STEPS,
            };
            dm.expert_to_slot[idx] = job.staging_slot;
            dm.layer_hot_count[job.layer] += 1;
            const ntbl = dm.h_hot_tables[@as(usize, job.layer) * dm.ep_len ..][0..dm.ep_len];
            ntbl[job.local_slot] = slotPtrsFor(pool_ptr, dm.slab_layout, job.staging_slot, job.kind);
            const off_b = @as(u64, job.local_slot) * @sizeOf(HotExpertPtrs);
            _ = dm.d.api.cuMemcpyHtoDAsync_v2(dm.d_hot_tables[job.layer].?.ptr + off_b, &ntbl[job.local_slot], @sizeOf(HotExpertPtrs), stream.handle);
            dm.promotions += 1;
        }
    }

    /// Discard accumulated routing tally (e.g. after a rolled-back speculative/draft window) without mutating EWMA.
    pub fn discardTally(dm: *DynaMoE, stream: cuda.Stream) void {
        if (!dm.has_hi or dm.hot_pool == null or dm.d_tally == null) return;
        const tally_bytes = @as(usize, dm.num_layers) * dm.ep_len * @sizeOf(u32);
        _ = dm.d.api.cuMemsetD8Async(dm.d_tally.?.ptr, 0, tally_bytes, stream.handle);
    }

    /// Called between forward steps (outside CUDA graph capture): commits completed swaps and schedules promotions.
    pub fn stepAndCommit(dm: *DynaMoE, stream: cuda.Stream, is_prefill: bool) void {
        if (!dm.has_hi or dm.hot_pool == null or dm.d_tally == null) return;
        const can_adapt = (dm.mode == .adaptive and !dm.freeze);
        if (!can_adapt and !dm.stats_verbose) return;

        // 1. Commit completed background DMA staging jobs
        if (dm.mode == .adaptive) dm.commitDoneJobs(stream);

        // P14 (exllamav3 #764): gate prefill bursts out of decode promotion tallies unless opt-in prefill_tally is enabled.
        // Zero d_tally asynchronously so any short tail prefill (<= 32 rows) never contaminates the next decode tally.
        const n_total = @as(usize, dm.num_layers) * dm.ep_len;
        const tally_bytes = n_total * @sizeOf(u32);
        if (is_prefill and !dm.prefill_tally) {
            _ = dm.d.api.cuMemsetD8Async(dm.d_tally.?.ptr, 0, tally_bytes, stream.handle);
            return;
        }

        dm.steps_accum +|= 1;
        if (is_prefill) dm.accum_any_prefill = true;

        // 2. Sample GPU routing tally (~60 KiB async D2H)
        if (!dm.async_tally) {
            if (dm.d.api.cuMemcpyDtoHAsync_v2(dm.h_tally[0].ptr, dm.d_tally.?.ptr, tally_bytes, stream.handle) != cuda.abi.success) return;
            if (dm.d.api.cuMemsetD8Async(dm.d_tally.?.ptr, 0, tally_bytes, stream.handle) != cuda.abi.success) {
                _ = dm.d.api.cuStreamSynchronize(stream.handle);
                return;
            }
            if (dm.d.api.cuStreamSynchronize(stream.handle) != cuda.abi.success) return;
            const steps = dm.steps_accum;
            const sample_prefill = dm.accum_any_prefill;
            dm.steps_accum = 0;
            dm.accum_any_prefill = false;
            dm.processTallySample(stream, dm.h_tally[0], sample_prefill, steps, can_adapt);
            return;
        }

        // TF_DSV41_DYNAMOE_ASYNC_TALLY=1: 1-step-lagged double-buffered async tally with non-blocking cuEventQuery.
        const cur: usize = dm.tally_cur;
        const prev: usize = dm.tally_cur ^ 1;
        const need_prefill_sync = is_prefill and dm.commit_mode == .prefill_sync;
        const ev_cur = dm.tally_ev[cur] orelse return;

        if (dm.tally_pending[cur]) {
            const ready = if (need_prefill_sync)
                dm.d.api.cuEventSynchronize(ev_cur) == cuda.abi.success
            else
                dm.d.api.cuEventQuery(ev_cur) == cuda.abi.success;
            if (!ready) return; // Both host buffers still in flight; leave d_tally & steps_accum accumulating cleanly.
            dm.tally_pending[cur] = false;
            dm.processTallySample(stream, dm.h_tally[cur], dm.tally_is_prefill[cur], dm.tally_steps[cur], can_adapt);
        }

        if (dm.d.api.cuMemcpyDtoHAsync_v2(dm.h_tally[cur].ptr, dm.d_tally.?.ptr, tally_bytes, stream.handle) != cuda.abi.success) return;
        // Mark cur in-flight immediately after cuMemcpyDtoHAsync_v2 succeeds so no untracked DMA can remain.
        dm.tally_pending[cur] = true;
        dm.tally_is_prefill[cur] = dm.accum_any_prefill;
        dm.tally_steps[cur] = dm.steps_accum;
        dm.steps_accum = 0;
        dm.accum_any_prefill = false;

        if (dm.d.api.cuMemsetD8Async(dm.d_tally.?.ptr, 0, tally_bytes, stream.handle) != cuda.abi.success) {
            // D2H into h_tally[cur] is already queued; drain synchronously so no untracked DMA remains in flight.
            _ = dm.d.api.cuStreamSynchronize(stream.handle);
            dm.tally_pending[cur] = false;
            return;
        }
        if (dm.d.api.cuEventRecord(ev_cur, stream.handle) != cuda.abi.success) {
            // D2H + memset are already queued; drain synchronously before returning so h_tally[cur] is not left untracked.
            _ = dm.d.api.cuStreamSynchronize(stream.handle);
            dm.tally_pending[cur] = false;
            return;
        }
        dm.tally_cur ^= 1;

        if (need_prefill_sync) {
            // Sync ev_cur FIRST, then drain prev BEFORE cur so chronological EWMA / hit_streak order is never inverted.
            if (dm.d.api.cuEventSynchronize(ev_cur) == cuda.abi.success) {
                if (dm.tally_pending[prev]) {
                    if (dm.tally_ev[prev]) |ev_prev| {
                        _ = dm.d.api.cuEventSynchronize(ev_prev);
                    }
                    dm.tally_pending[prev] = false;
                    dm.processTallySample(stream, dm.h_tally[prev], dm.tally_is_prefill[prev], dm.tally_steps[prev], can_adapt);
                }
                if (dm.tally_pending[cur]) {
                    dm.tally_pending[cur] = false;
                    dm.processTallySample(stream, dm.h_tally[cur], dm.tally_is_prefill[cur], dm.tally_steps[cur], can_adapt);
                }
            }
            return;
        }

        if (dm.tally_pending[prev]) {
            if (dm.tally_ev[prev]) |ev_prev| {
                if (dm.d.api.cuEventQuery(ev_prev) == cuda.abi.success) {
                    dm.tally_pending[prev] = false;
                    dm.processTallySample(stream, dm.h_tally[prev], dm.tally_is_prefill[prev], dm.tally_steps[prev], can_adapt);
                }
            }
        }
    }

    fn processTallySample(dm: *DynaMoE, stream: cuda.Stream, sample: []const u32, is_prefill: bool, steps_in_sample: u32, can_adapt: bool) void {
        const span: u32 = @max(steps_in_sample, 1);
        dm.step += span;

        var step_routed: u64 = 0;
        for (sample) |cnt| step_routed += cnt;
        const denom_tok: u64 = @max(@as(u64, 1), @as(u64, dm.num_layers) * dm.topk * span);
        const est_chunk_tokens: u64 = (step_routed * dm.world) / denom_tok;
        const burst_thresh: u32 = @intCast(@max(@as(u64, 8), est_chunk_tokens / 64));

        const now_ns: u64 = if (dm.lru_cfg.step_clock_only) 0 else proto.monotonicNs();
        const decay: f32 = if (span == 1) 0.96 else std.math.pow(f32, 0.96, @floatFromInt(span));
        const inv_span: f32 = 1.0 / @as(f32, @floatFromInt(span));
        const Cand = struct { layer: u16, local_slot: u16, score: f32 };
        var top_cands: [64]Cand = undefined;
        const step_prom_cap: usize = if (is_prefill) @min(dm.max_prom_per_step, 8) else dm.max_prom_per_step;
        const max_cands = @min(top_cands.len, step_prom_cap);
        var n_cands: usize = 0;

        for (0..dm.num_layers) |li| {
            const base = li * dm.ep_len;
            const psi = dm.layer_psi[li];
            for (0..dm.ep_len) |loc| {
                const idx = base + loc;
                const cnt = sample[idx];
                const cnt_per_step: f32 = @as(f32, @floatFromInt(cnt)) * inv_span;
                const damped: f32 = if (cnt == 0)
                    0.0
                else if (is_prefill and cnt_per_step > 4.0)
                    2.0 + @sqrt(cnt_per_step)
                else
                    cnt_per_step;
                dm.ewma[idx] = dm.ewma[idx] * decay + damped;

                if (cnt > 0) {
                    dm.total_routed += cnt;
                    dm.layer_routed[li] += cnt;
                    if (dm.step <= 64) {
                        dm.first64_routed += cnt;
                        dm.first64_layer_routed[li] += cnt;
                    }
                    const slot = dm.expert_to_slot[idx];
                    if (slot != INVALID_SLOT) {
                        dm.total_hits += cnt;
                        dm.layer_hits[li] += cnt;
                        if (dm.step <= 64) {
                            dm.first64_hits += cnt;
                            dm.first64_layer_hits[li] += cnt;
                        }
                        dm.slots[slot].last_touch_step = dm.step;
                        dm.slots[slot].last_touch_ns = now_ns;
                        dm.hit_streak[idx] = 0;
                    } else if (can_adapt and !dm.inflight[idx]) {
                        dm.hit_streak[idx] +|= 1;
                        const prefill_burst = is_prefill and dm.prefill_tally and (cnt / span) >= burst_thresh;
                        if (dm.hit_streak[idx] >= 2 or prefill_burst) {
                            const sc = dm.ewma[idx] * psi * dm.sens_score[idx];
                            if (n_cands < max_cands) {
                                top_cands[n_cands] = .{ .layer = @intCast(li), .local_slot = @intCast(loc), .score = sc };
                                n_cands += 1;
                            } else {
                                var min_i: usize = 0;
                                for (1..max_cands) |ci| if (top_cands[ci].score < top_cands[min_i].score) {
                                    min_i = ci;
                                };
                                if (sc > top_cands[min_i].score) {
                                    top_cands[min_i] = .{ .layer = @intCast(li), .local_slot = @intCast(loc), .score = sc };
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!dm.logged_step64 and dm.step >= 64 and dm.first64_routed > 0) {
            dm.logged_step64 = true;
            dm.logHitStats("first64", dm.first64_hits, dm.first64_routed, &dm.first64_layer_hits, &dm.first64_layer_routed);
        } else if (dm.stats_verbose and (dm.step & 255) == 0 and dm.total_routed > 0) {
            dm.logHitStats("steady", dm.total_hits, dm.total_routed, &dm.layer_hits, &dm.layer_routed);
        }

        if (!can_adapt) return;

        if (dm.proto_bank) |*pb| {
            if (dm.has_prompt_sketch and (is_prefill or (dm.step & 31) == 0)) {
                _ = pb.updateFromScores(&dm.last_prompt_sketch, dm.ewma, dm.ewma, null, now_ns);
            }
        }

        // 3. Schedule cold->hot promotions strictly inside the non-pinned adaptive ring (30% by default)
        var scheduled: usize = 0;
        for (top_cands[0..n_cands]) |cand| {
            if (scheduled >= step_prom_cap or dm.freeStagingCount() == 0) break;
            var victim: u32 = INVALID_SLOT;
            var victim_score: f32 = std.math.inf(f32);
            var victim_stale: bool = false;
            for (0..dm.total_slots) |si| {
                const s = dm.slots[si];
                if (!s.in_use or s.pinned or s.kind != dm.slab_layout.staging_kind or s.pin_until_step > dm.step or s.last_touch_step == dm.step) continue;
                if (dm.layer_hot_count[s.layer] <= MIN_LAYER_FLOOR) continue;
                const vidx = @as(usize, s.layer) * dm.ep_len + s.local_slot;
                const idle_steps = dm.step -| s.last_touch_step;
                const idle_ns = now_ns -| s.last_touch_ns;
                const stale = proto.isStale(idle_steps, idle_ns, dm.lru_cfg);
                const mult = proto.staleMult(idle_steps, idle_ns, dm.lru_cfg);
                const sc = dm.ewma[vidx] * dm.layer_psi[s.layer] * dm.sens_score[vidx] * mult;
                if (sc < victim_score) {
                    victim_score = sc;
                    victim = @intCast(si);
                    victim_stale = stale;
                }
            }
            if (victim == INVALID_SLOT) break;
            if (!victim_stale and cand.score <= victim_score * 1.50) continue;
            if (victim_stale) dm.soft_lru_evictions += 1;

            const st_ent = dm.popFreeStaging();
            dm.slots[victim].pin_until_step = dm.step + GRACE_STEPS;
            dm.inflight[@as(usize, cand.layer) * dm.ep_len + cand.local_slot] = true;

            dm.q_lock.lock();
            if (((dm.req_tail -% dm.req_head) < Q_CAP)) {
                dm.req_q[dm.req_tail & Q_MASK] = .{
                    .layer = cand.layer,
                    .local_slot = cand.local_slot,
                    .staging_slot = st_ent.slot,
                    .victim_slot = victim,
                    .kind = dm.slab_layout.staging_kind,
                    .wait_ev = st_ent.wait_ev,
                };
                dm.req_tail += 1;
                scheduled += 1;
            } else {
                dm.inflight[@as(usize, cand.layer) * dm.ep_len + cand.local_slot] = false;
                dm.pushFrontFreeStaging(st_ent);
            }
            dm.q_lock.unlock();
        }

        // COMMIT=prefill_sync: drain prefill burst synchronously before decode token 0
        if (is_prefill and dm.commit_mode == .prefill_sync and scheduled > 0) {
            var waited: usize = 0;
            while (waited < 4000) : (waited += 1) {
                dm.commitDoneJobs(stream);
                dm.q_lock.lock();
                const empty = (dm.req_head == dm.req_tail) and (dm.done_head == dm.done_tail);
                dm.q_lock.unlock();
                if (empty) {
                    var any_inflight = false;
                    for (dm.inflight) |inf| if (inf) {
                        any_inflight = true;
                        break;
                    };
                    if (!any_inflight) break;
                }
                _ = c_io.usleep(250);
            }
            dm.commitDoneJobs(stream);
            _ = dm.d.api.cuStreamSynchronize(stream.handle);
        }
    }

    fn logHitStats(
        dm: *const DynaMoE,
        tag: []const u8,
        hits: u64,
        routed: u64,
        l_hits: *const [MAX_LAYERS]u64,
        l_routed: *const [MAX_LAYERS]u64,
    ) void {
        if (routed == 0) return;
        const pct = 100.0 * @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(routed));
        var min_p: f64 = 100.0;
        var max_p: f64 = 0.0;
        var min_l: u32 = 0;
        var max_l: u32 = 0;
        for (0..dm.num_layers) |li| {
            if (l_routed[li] == 0) continue;
            const lp = 100.0 * @as(f64, @floatFromInt(l_hits[li])) / @as(f64, @floatFromInt(l_routed[li]));
            if (lp < min_p) {
                min_p = lp;
                min_l = @intCast(li);
            }
            if (lp > max_p) {
                max_p = lp;
                max_l = @intCast(li);
            }
        }
        std.log.info(
            "dsv41 cuda sioq-dynamoe [{s}] step={d} hot_hit={d:.1}% ({d}/{d}) per_layer=[L{d}:{d:.1}%..L{d}:{d:.1}%] prom={d} evict={d} soft_lru={d} err={d}",
            .{ tag, dm.step, pct, hits, routed, min_l, min_p, max_l, max_p, dm.promotions, dm.evictions, dm.soft_lru_evictions, dm.pread_errors },
        );
    }

    pub fn deinit(dm: *DynaMoE) void {
        dm.stop_flag.store(true, .release);
        for (&dm.workers) |*w| {
            if (w.*) |t| {
                t.join();
                w.* = null;
            }
        }
        if (dm.first64_routed > 0 and !dm.logged_step64) {
            dm.logHitStats("first64", dm.first64_hits, dm.first64_routed, &dm.first64_layer_hits, &dm.first64_layer_routed);
        }
        if (dm.total_routed > 0) {
            dm.logHitStats("summary", dm.total_hits, dm.total_routed, &dm.layer_hits, &dm.layer_routed);
        }
        for (&dm.ev_pool) |*ev| {
            if (ev.*) |e| {
                _ = dm.d.api.cuEventDestroy_v2(e);
                ev.* = null;
            }
        }
        for (&dm.copy_streams) |*cs| {
            if (cs.*) |*s| {
                s.deinit();
                cs.* = null;
            }
        }
        for (&dm.bounce_raws) |*br| {
            if (br.*) |p| {
                _ = dm.d.api.cuMemFreeHost(p);
                br.* = null;
            }
        }
        for (0..2) |bi| {
            if (dm.tally_pending[bi]) {
                if (dm.tally_ev[bi]) |ev| _ = dm.d.api.cuEventSynchronize(ev);
                dm.tally_pending[bi] = false;
            }
            if (dm.tally_ev[bi]) |ev| {
                _ = dm.d.api.cuEventDestroy_v2(ev);
                dm.tally_ev[bi] = null;
            }
            if (dm.h_tally_raw[bi]) |p| {
                _ = dm.d.api.cuMemFreeHost(p);
                dm.h_tally_raw[bi] = null;
            }
        }
        if (dm.h_hot_tables_raw != null) _ = dm.d.api.cuMemFreeHost(dm.h_hot_tables_raw);
        if (dm.d_tally) |*dt| dt.free();
        for (&dm.d_hot_tables) |*t| if (t.*) |*b| b.free();
        if (dm.hot_pool) |*hp| hp.free();
        for (&dm.hi_files) |*hf| if (hf.fd >= 0) {
            _ = c_io.close(hf.fd);
            hf.fd = -1;
        };
        if (dm.proto_bank) |*pb| pb.deinit();
        if (dm.slots.len > 0) dm.gpa.free(dm.slots);
        if (dm.expert_to_slot.len > 0) dm.gpa.free(dm.expert_to_slot);
        if (dm.sens_score.len > 0) dm.gpa.free(dm.sens_score);
        if (dm.ewma.len > 0) dm.gpa.free(dm.ewma);
        if (dm.hit_streak.len > 0) dm.gpa.free(dm.hit_streak);
        if (dm.inflight.len > 0) dm.gpa.free(dm.inflight);
        for (dm.mtp_layers) |*l| l.buf.free();
        if (dm.mtp_layers.len > 0) dm.gpa.free(dm.mtp_layers);
        for (dm.layers) |*l| l.buf.free();
        dm.gpa.free(dm.layers);
        dm.gpa.destroy(dm);
    }
};

test "dsv41 cuda sioq_dynamoe: post-cold auto hot GiB reserve is monotonic and reaches 16-18 GiB on GB10" {
    const t = std.testing;
    // Post-cold MemAvailable on GB10 (~31-33 GiB w/ spark-attic carve=2 -> reserve=15 GiB -> 16-18 GiB)
    try t.expectEqual(@as(u64, 16), computeAutoHotGib(31, 2));
    try t.expectEqual(@as(u64, 18), computeAutoHotGib(33, 2));
    try t.expectEqual(@as(u64, 20), computeAutoHotGib(35, 2));
    try t.expectEqual(@as(u64, 20), computeAutoHotGib(64, 2));
    // Without spark-attic (carve=0 -> reserve=17 GiB -> 16-18 GiB at 33-35 GiB avail)
    try t.expectEqual(@as(u64, 16), computeAutoHotGib(33, 0));
    try t.expectEqual(@as(u64, 18), computeAutoHotGib(35, 0));
    // Strictly monotonic across the knee (no avail=reserve+5 -> 5 drop!)
    var prev: u64 = 0;
    for (0..80) |avail| {
        const cur = computeAutoHotGib(avail, 0);
        try t.expect(cur >= prev);
        try t.expect(cur >= 8 and cur <= 20);
        prev = cur;
    }
}

test "dsv41 cuda sioq_dynamoe: parseHotGibStr fails closed on unparseable values and accepts auto/integers" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 18), try parseHotGibStr(null, 35, 0));
    try t.expectEqual(@as(u64, 18), try parseHotGibStr("auto", 35, 0));
    try t.expectEqual(@as(u64, 18), try parseHotGibStr(" AUTO \n", 35, 0));
    try t.expectEqual(@as(u64, 16), try parseHotGibStr("16", 35, 0));
    try t.expectEqual(@as(u64, 0), try parseHotGibStr("0", 35, 0));
    try t.expectError(error.InvalidHotGib, parseHotGibStr("16G", 35, 0));
    try t.expectError(error.InvalidHotGib, parseHotGibStr("16GiB", 35, 0));
    try t.expectError(error.InvalidHotGib, parseHotGibStr("-4", 35, 0));
}

test "dsv41 cuda sioq_dynamoe: rate_q4 validation rejects <4, 15, and >16 and accepts 4..14, 16" {
    const t = std.testing;
    try t.expect(!isSupportedRateQ4(0));
    try t.expect(!isSupportedRateQ4(3));
    for ([_]u32{ 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16 }) |r| try t.expect(isSupportedRateQ4(r));
    try t.expect(!isSupportedRateQ4(15));
    try t.expect(!isSupportedRateQ4(17));
}

test "dsv41 cuda sioq_dynamoe: free_staging ring preserves FIFO order and front-push rollback" {
    const t = std.testing;
    var dm: DynaMoE = undefined;
    dm.free_staging_head = 0;
    dm.free_staging_tail = 0;
    dm.pushFreeStaging(.{ .slot = 10, .wait_ev = null });
    dm.pushFreeStaging(.{ .slot = 20, .wait_ev = null });
    dm.pushFreeStaging(.{ .slot = 30, .wait_ev = null });
    try t.expectEqual(@as(u32, 3), dm.freeStagingCount());
    const first = dm.popFreeStaging();
    try t.expectEqual(@as(u32, 10), first.slot);
    dm.pushFrontFreeStaging(first);
    try t.expectEqual(@as(u32, 3), dm.freeStagingCount());
    try t.expectEqual(@as(u32, 10), dm.popFreeStaging().slot);
    try t.expectEqual(@as(u32, 20), dm.popFreeStaging().slot);
    try t.expectEqual(@as(u32, 30), dm.popFreeStaging().slot);
    try t.expectEqual(@as(u32, 0), dm.freeStagingCount());
}

test "dsv41 cuda sioq_dynamoe: stepAndCommit async tally drains stream on cuEventRecord failure" {
    const t = std.testing;
    const State = struct {
        var d2h_calls: u32 = 0;
        var memset_calls: u32 = 0;
        var ev_record_calls: u32 = 0;
        var sync_calls: u32 = 0;
        var fail_memset: bool = false;
        var fail_ev_record: bool = false;

        fn d2h(_: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            d2h_calls += 1;
            return cuda.abi.success;
        }
        fn memset(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            memset_calls += 1;
            return if (fail_memset) 1 else cuda.abi.success;
        }
        fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            ev_record_calls += 1;
            return if (fail_ev_record) 1 else cuda.abi.success;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            sync_calls += 1;
            return cuda.abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    d.api.cuMemcpyDtoHAsync_v2 = State.d2h;
    d.api.cuMemsetD8Async = State.memset;
    d.api.cuEventRecord = State.evRecord;
    d.api.cuStreamSynchronize = State.sync;

    var buf0 = [_]u32{ 0, 0 };
    var buf1 = [_]u32{ 0, 0 };
    var ev0_dummy: u8 = 0;
    var ev1_dummy: u8 = 0;
    var dm: DynaMoE = .{
        .gpa = t.allocator,
        .d = &d,
        .cuda_ctx = null,
        .num_layers = 1,
        .num_experts = 2,
        .world = 1,
        .ep_lo = 0,
        .ep_len = 2,
        .hidden = 128,
        .inter = 128,
        .topk = 1,
        .swiglu_limit = 10.0,
        .mode = .adaptive,
        .cold_weights_sha256 = @splat(0),
        .cold_total_bytes = 0,
        .layers = &.{},
        .has_hi = true,
        .hot_pool = .{ .d = &d, .ptr = 0x1000, .len = 4096 },
        .d_tally = .{ .d = &d, .ptr = 0x2000, .len = 256 },
        .async_tally = true,
        .prefill_tally = true,
        .h_tally = .{ &buf0, &buf1 },
        .tally_ev = .{ @as(cuda.abi.Event, @ptrCast(&ev0_dummy)), @as(cuda.abi.Event, @ptrCast(&ev1_dummy)) },
    };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    // Case 1: cuEventRecord fails after D2H + memset -> must synchronously drain stream and keep pending=false.
    State.d2h_calls = 0;
    State.memset_calls = 0;
    State.ev_record_calls = 0;
    State.sync_calls = 0;
    State.fail_memset = false;
    State.fail_ev_record = true;
    dm.stepAndCommit(stream, false);
    try t.expectEqual(@as(u32, 1), State.d2h_calls);
    try t.expectEqual(@as(u32, 1), State.memset_calls);
    try t.expectEqual(@as(u32, 1), State.ev_record_calls);
    try t.expectEqual(@as(u32, 1), State.sync_calls);
    try t.expect(!dm.tally_pending[0]);
    try t.expectEqual(@as(u1, 0), dm.tally_cur);

    // Case 2: cuMemsetD8Async fails after D2H -> must also synchronously drain stream and keep pending=false.
    State.d2h_calls = 0;
    State.memset_calls = 0;
    State.ev_record_calls = 0;
    State.sync_calls = 0;
    State.fail_memset = true;
    State.fail_ev_record = false;
    dm.stepAndCommit(stream, false);
    try t.expectEqual(@as(u32, 1), State.d2h_calls);
    try t.expectEqual(@as(u32, 1), State.memset_calls);
    try t.expectEqual(@as(u32, 0), State.ev_record_calls);
    try t.expectEqual(@as(u32, 1), State.sync_calls);
    try t.expect(!dm.tally_pending[0]);
}

test "dsv41 cuda sioq_dynamoe: prefill_sync drains prev before cur and normalizes steps_accum" {
    const t = std.testing;
    const State = struct {
        var ev_sync_order: [4]usize = .{ 0, 0, 0, 0 };
        var ev_sync_n: usize = 0;
        var ev_query_ready: bool = false;
        var next_d2h_vals: [2]u32 = .{ 0, 0 };

        fn d2h(dst: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            const p: [*]u32 = @ptrCast(@alignCast(dst.?));
            p[0] = next_d2h_vals[0];
            p[1] = next_d2h_vals[1];
            return cuda.abi.success;
        }
        fn memset(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
        fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
        fn evQuery(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
            return if (ev_query_ready) cuda.abi.success else cuda.abi.error_not_ready;
        }
        fn evSync(ev: cuda.abi.Event) callconv(.c) cuda.abi.Result {
            if (ev_sync_n < ev_sync_order.len) {
                ev_sync_order[ev_sync_n] = @intFromPtr(ev);
                ev_sync_n += 1;
            }
            return cuda.abi.success;
        }
        fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    d.api.cuMemcpyDtoHAsync_v2 = State.d2h;
    d.api.cuMemsetD8Async = State.memset;
    d.api.cuEventRecord = State.evRecord;
    d.api.cuEventQuery = State.evQuery;
    d.api.cuEventSynchronize = State.evSync;
    d.api.cuStreamSynchronize = State.streamSync;

    var buf0 = [_]u32{ 0, 0 };
    var buf1 = [_]u32{ 0, 0 };
    var ev0_dummy: u8 = 0;
    var ev1_dummy: u8 = 0;
    var expert_to_slot = [_]u32{ INVALID_SLOT, INVALID_SLOT };
    var sens = [_]f32{ 1.0, 1.0 };
    var ewma = [_]f32{ 0.0, 0.0 };
    var streak = [_]u16{ 0, 0 };
    var inflight = [_]bool{ false, false };

    var dm: DynaMoE = .{
        .gpa = t.allocator,
        .d = &d,
        .cuda_ctx = null,
        .num_layers = 1,
        .num_experts = 2,
        .world = 1,
        .ep_lo = 0,
        .ep_len = 2,
        .hidden = 128,
        .inter = 128,
        .topk = 1,
        .swiglu_limit = 10.0,
        .mode = .adaptive,
        .commit_mode = .prefill_sync,
        .cold_weights_sha256 = @splat(0),
        .cold_total_bytes = 0,
        .layers = &.{},
        .has_hi = true,
        .hot_pool = .{ .d = &d, .ptr = 0x1000, .len = 4096 },
        .d_tally = .{ .d = &d, .ptr = 0x2000, .len = 256 },
        .async_tally = true,
        .prefill_tally = true,
        .h_tally = .{ &buf0, &buf1 },
        .tally_ev = .{ @as(cuda.abi.Event, @ptrCast(&ev0_dummy)), @as(cuda.abi.Event, @ptrCast(&ev1_dummy)) },
        .expert_to_slot = &expert_to_slot,
        .sens_score = &sens,
        .ewma = &ewma,
        .hit_streak = &streak,
        .inflight = &inflight,
    };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    // Step 1 (decode, non-blocking): queues buf0 with cnt={10, 0}; ev_query not ready so nothing processed yet.
    State.ev_sync_n = 0;
    State.ev_query_ready = false;
    State.next_d2h_vals = .{ 10, 0 };
    dm.stepAndCommit(stream, false);
    try t.expectEqual(@as(u64, 0), dm.step);
    try t.expect(dm.tally_pending[0]);
    try t.expect(!dm.tally_pending[1]);

    // Step 2 (prefill with prefill_sync): queues buf1 with cnt={0, 4}.
    // Must sync ev_cur (ev1) FIRST, then process prev (buf0: cnt=10) BEFORE cur (buf1: cnt=0)!
    // Chronological EWMA for expert 0: step 1 -> 10.0, step 2 -> 10.0 * 0.96 + 0 = 9.6 (inverted would be 10.0!).
    State.next_d2h_vals = .{ 0, 4 };
    dm.stepAndCommit(stream, true);
    try t.expect(State.ev_sync_n >= 1);
    try t.expectEqual(@intFromPtr(&ev1_dummy), State.ev_sync_order[0]);
    try t.expectEqual(@as(u64, 2), dm.step);
    try t.expect(!dm.tally_pending[0]);
    try t.expect(!dm.tally_pending[1]);
    try t.expectApproxEqAbs(@as(f32, 9.6), dm.ewma[0], 1e-5);
    try t.expectApproxEqAbs(@as(f32, 4.0), dm.ewma[1], 1e-5);
}

test "dsv41 cuda sioq_dynamoe: P14 gates prefill bursts and rejected draft steps out of decode promotion tallies" {
    const t = std.testing;
    const State = struct {
        var d2h_calls: u32 = 0;
        var memset_calls: u32 = 0;

        fn d2h(dst: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            d2h_calls += 1;
            const p: [*]u32 = @ptrCast(@alignCast(dst.?));
            p[0] = 512;
            p[1] = 256;
            return cuda.abi.success;
        }
        fn memset(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            memset_calls += 1;
            return cuda.abi.success;
        }
        fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    d.api.cuMemcpyDtoHAsync_v2 = State.d2h;
    d.api.cuMemsetD8Async = State.memset;
    d.api.cuStreamSynchronize = State.streamSync;

    var buf0 = [_]u32{ 0, 0 };
    var expert_to_slot = [_]u32{ INVALID_SLOT, INVALID_SLOT };
    var sens = [_]f32{ 1.0, 1.0 };
    var ewma = [_]f32{ 5.0, 1.0 };
    var streak = [_]u16{ 1, 0 };
    var inflight = [_]bool{ false, false };

    var dm: DynaMoE = .{
        .gpa = t.allocator,
        .d = &d,
        .cuda_ctx = null,
        .num_layers = 1,
        .num_experts = 2,
        .world = 1,
        .ep_lo = 0,
        .ep_len = 2,
        .hidden = 128,
        .inter = 128,
        .topk = 1,
        .swiglu_limit = 10.0,
        .mode = .adaptive,
        .commit_mode = .async,
        .cold_weights_sha256 = @splat(0),
        .cold_total_bytes = 0,
        .layers = &.{},
        .has_hi = true,
        .hot_pool = .{ .d = &d, .ptr = 0x1000, .len = 4096 },
        .d_tally = .{ .d = &d, .ptr = 0x2000, .len = 256 },
        .h_tally = .{ &buf0, &.{} },
        .expert_to_slot = &expert_to_slot,
        .sens_score = &sens,
        .ewma = &ewma,
        .hit_streak = &streak,
        .inflight = &inflight,
    };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    // Prefill step under default prefill_tally=false: must clear d_tally without D2H, EWMA drift, or streak bump.
    State.d2h_calls = 0;
    State.memset_calls = 0;
    dm.stepAndCommit(stream, true);
    try t.expectEqual(@as(u32, 0), State.d2h_calls);
    try t.expectEqual(@as(u32, 1), State.memset_calls);
    try t.expectEqual(@as(u64, 0), dm.step);
    try t.expectEqual(@as(u32, 0), dm.steps_accum);
    try t.expectApproxEqAbs(@as(f32, 5.0), dm.ewma[0], 1e-6);
    try t.expectEqual(@as(u16, 1), dm.hit_streak[0]);

    // Rejected draft / rolled-back window: discardTally clears d_tally without mutating decode state.
    dm.discardTally(stream);
    try t.expectEqual(@as(u32, 0), State.d2h_calls);
    try t.expectEqual(@as(u32, 2), State.memset_calls);
    try t.expectApproxEqAbs(@as(f32, 5.0), dm.ewma[0], 1e-6);
}

test "dsv41 cuda sioq_dynamoe: MixedK aux parser validates even rates and rejects invalid entries fail-closed" {
    const t = std.testing;
    const rows: u32 = 256;
    const cols: u32 = 256;
    const num_experts: u32 = 6;
    const cb: u32 = @backingInt(sioq.Codebook.cpt_fp8);
    const sm: u32 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128);
    const scale_len: u32 = @intCast(try expectedExpertScaleBytes(rows, cols, sm));
    const rates = [_]u16{ 4, 6, 8, 10, 12, 6 };

    var entries: [num_experts]sioq.ExpertTierEntry = undefined;
    var cur_d: u64 = 0;
    var cur_s: u32 = 0;
    for (0..num_experts) |i| {
        const d_len: u32 = @intCast(expectedExpertDataBytes(rows, cols, rates[i]));
        entries[i] = .{
            .expert_id = @intCast(i),
            .sub_tier = @backingInt(sioq.Tier.trellis_i8),
            .rate_q4 = rates[i],
            .codebook = @intCast(cb),
            .flags = @intCast(i & 3),
            .data_bytes = d_len,
            .data_rel_off = cur_d,
            .scale_rel_off = cur_s,
            .scale_bytes = scale_len,
        };
        cur_d += d_len;
        cur_s += scale_len;
    }

    // Valid world=1 full slice
    const parsed_all = try parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s);
    defer t.allocator.free(parsed_all);
    try t.expectEqual(@as(usize, num_experts), parsed_all.len);
    for (rates, 0..) |r, i| try t.expectEqual(r, parsed_all[i].rate_q4);

    // Valid world=2 rank 1 EP slice [3..6)
    const parsed_r1 = try parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), num_experts, 3, 3, rows, cols, cb, sm, cur_d, cur_s);
    defer t.allocator.free(parsed_r1);
    try t.expectEqual(@as(u16, 10), parsed_r1[0].rate_q4);
    try t.expectEqual(@as(u16, 12), parsed_r1[1].rate_q4);
    try t.expectEqual(@as(u16, 6), parsed_r1[2].rate_q4);

    // Reject odd / unsupported MixedK rates fail-closed
    for ([_]u16{ 0, 2, 3, 5, 7, 9, 11, 13, 14, 15, 16 }) |bad_r| {
        try t.expect(!isSupportedMixedRateQ4(bad_r));
        var bad = entries;
        bad[1].rate_q4 = bad_r;
        bad[1].data_bytes = @intCast(expectedExpertDataBytes(rows, cols, bad_r));
        try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d + 1_000_000, cur_s));
    }

    // Reject wrong sub_tier
    {
        var bad = entries;
        bad[2].sub_tier = @backingInt(sioq.Tier.mxfp4);
        try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s));
    }
    // Reject mixed codebook inside one bank
    {
        var bad = entries;
        bad[2].codebook = @backingInt(sioq.Codebook.cpt_i8);
        try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s));
    }
    // Reject unaligned data_rel_off (not 128B aligned)
    {
        var bad = entries;
        bad[0].data_rel_off = 64;
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d + 128, cur_s));
    }
    // Reject data_rel_off + data_bytes overflow / out-of-bounds
    {
        var bad = entries;
        bad[0].data_rel_off = std.math.maxInt(u64) - 127; // 128B-aligned near u64 max -> add overflows!
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s));
    }
    {
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d - 128, cur_s));
    }
    // Reject out-of-bounds scale slice and wrong expert_id
    {
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s - 2));
    }
    {
        var bad = entries;
        bad[3].expert_id = 99;
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 3, 3, rows, cols, cb, sm, cur_d, cur_s));
    }
}

test "dsv41 cuda sioq_dynamoe: CptExpertMeta layout and TP2 EP-slice compaction start at offset 0" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(CptExpertMeta));
    try t.expectEqual(@as(usize, 0), @offsetOf(CptExpertMeta, "data_off"));
    try t.expectEqual(@as(usize, 8), @offsetOf(CptExpertMeta, "scale_off"));
    try t.expectEqual(@as(usize, 12), @offsetOf(CptExpertMeta, "rate_q4"));
    try t.expectEqual(@as(usize, 14), @offsetOf(CptExpertMeta, "flags"));
    try t.expectEqual(~@as(u64, 0), CPT_EXPERT_ELIDED_OFF);

    // Rank 1 of TP=2 holds experts [3..6) whose disk data_rel_off starts at 10 MiB
    const rows: u32 = 256;
    const cols: u32 = 256;
    const s_len: u32 = @intCast(try expectedExpertScaleBytes(rows, cols, @backingInt(sioq.ScaleMode.trellis_row_u4_g128)));
    const d0: u32 = @intCast(expectedExpertDataBytes(rows, cols, 12));
    const d1: u32 = @intCast(expectedExpertDataBytes(rows, cols, 4));
    const d2: u32 = @intCast(expectedExpertDataBytes(rows, cols, 8));
    const disk_base: u64 = 10 * 1024 * 1024;
    const scale_base: u32 = 4096;
    const slice = [_]sioq.ExpertTierEntry{
        .{ .expert_id = 3, .sub_tier = 6, .rate_q4 = 12, .codebook = 2, .flags = 1, .data_bytes = d0, .data_rel_off = disk_base, .scale_rel_off = scale_base, .scale_bytes = s_len },
        .{ .expert_id = 4, .sub_tier = 6, .rate_q4 = 4, .codebook = 2, .flags = 2, .data_bytes = d1, .data_rel_off = disk_base + d0, .scale_rel_off = scale_base + s_len, .scale_bytes = s_len },
        .{ .expert_id = 5, .sub_tier = 6, .rate_q4 = 8, .codebook = 2, .flags = 4, .data_bytes = d2, .data_rel_off = disk_base + d0 + d1, .scale_rel_off = scale_base + 2 * s_len, .scale_bytes = s_len },
    };

    const plan = try buildCompactedProjPlan(t.allocator, 3, &slice, 0, 0, 0, null);
    defer t.allocator.free(plan.meta);

    try t.expectEqual(@as(u64, 0), plan.meta[0].data_off);
    try t.expectEqual(@as(u64, d0), plan.meta[1].data_off);
    try t.expectEqual(@as(u64, d0 + d1), plan.meta[2].data_off);
    try t.expectEqual(@as(u32, 0), plan.meta[0].scale_off);
    try t.expectEqual(s_len, plan.meta[1].scale_off);
    try t.expectEqual(2 * s_len, plan.meta[2].scale_off);
    try t.expectEqual(@as(u16, 12), plan.meta[0].rate_q4);
    try t.expectEqual(@as(u16, 4), plan.meta[1].rate_q4);
    try t.expectEqual(@as(u16, 8), plan.meta[2].rate_q4);
    try t.expectEqual(@as(u32, 4), plan.min_rate_q4);
    try t.expectEqual(@as(u32, 12), plan.max_rate_q4);
    try t.expectEqual(@as(u64, 24), plan.sum_rate_q4);
    try t.expectEqual(@as(u64, d0 + d1 + d2), plan.data_bytes);
    try t.expect(plan.contiguous_data);
    try t.expect(plan.contiguous_scale);
}

test "dsv41 cuda sioq_dynamoe: ELIDE_PINNED_W2 saves ~2.2 GiB for 800 pinned experts and refuses non-pinned modes" {
    const t = std.testing;

    // 1. Fail-closed mode gate
    try t.expect(!(try validateElidePinnedW2(false, .adaptive)));
    try t.expect(!(try validateElidePinnedW2(false, .static)));
    try t.expect(!(try validateElidePinnedW2(false, .off)));
    try t.expect(!(try validateElidePinnedW2(false, .pinned)));
    try t.expect(try validateElidePinnedW2(true, .pinned));
    try t.expectError(error.ElideRequiresPinnedMode, validateElidePinnedW2(true, .adaptive));
    try t.expectError(error.ElideRequiresPinnedMode, validateElidePinnedW2(true, .static));
    try t.expectError(error.ElideRequiresPinnedMode, validateElidePinnedW2(true, .off));

    // 2. Real DeepSeek-V4.1 w2 geometry (40 layers x 384 experts, 5120 x 2304, rate_q4=8 + ROW_U4_G128) with 800 pinned slots
    const num_layers: u32 = 40;
    const ep_len: u32 = 384;
    const pinned_slots: u32 = 800;
    const w2_data_per_e = expectedExpertDataBytes(5120, 2304, 8); // 2,949,120 B
    const w2_scale_per_e = try expectedExpertScaleBytes(5120, 2304, @backingInt(sioq.ScaleMode.trellis_row_u4_g128)); // 56,320 B

    var layer_psi: [num_layers]f32 = @splat(1.0);
    const sens = try t.allocator.alloc(f32, num_layers * ep_len);
    defer t.allocator.free(sens);
    for (0..num_layers) |li| {
        for (0..ep_len) |e| {
            sens[li * ep_len + e] = @as(f32, @floatFromInt(ep_len - e)) + @as(f32, @floatFromInt(li)) * 0.01;
        }
    }
    const picks = try proto.selectGlobalPrewarm(t.allocator, num_layers, ep_len, pinned_slots, MIN_LAYER_FLOOR, &layer_psi, sens, 100);
    defer t.allocator.free(picks);
    try t.expectEqual(@as(usize, pinned_slots), picks.len);

    const elide_mask = try t.allocator.alloc(bool, num_layers * ep_len);
    defer t.allocator.free(elide_mask);
    @memset(elide_mask, false);
    for (picks) |pk| {
        try t.expect(pk.pinned);
        elide_mask[@as(usize, pk.layer) * ep_len + pk.local_slot] = true;
    }

    var total_saved_bytes: u64 = 0;
    var total_elided: u32 = 0;
    var total_kept_data: u64 = 0;
    var total_kept_scale: u64 = 0;
    for (0..num_layers) |li| {
        const layer_mask = elide_mask[li * ep_len ..][0..ep_len];
        const plan = try buildCompactedProjPlan(t.allocator, ep_len, null, w2_data_per_e, w2_scale_per_e, 8, layer_mask);
        defer t.allocator.free(plan.meta);
        total_saved_bytes += plan.elided_bytes;
        total_elided += plan.elided_count;
        total_kept_data += plan.data_bytes;
        total_kept_scale += plan.scale_bytes;

        // Every elided slot carries the ~0 sentinel; every non-elided slot has aligned compacted offsets
        for (0..ep_len) |loc| {
            if (layer_mask[loc]) {
                try t.expectEqual(CPT_EXPERT_ELIDED_OFF, plan.meta[loc].data_off);
                try t.expectEqual(@as(u32, 0), plan.meta[loc].scale_off);
            } else {
                try t.expect(plan.meta[loc].data_off != CPT_EXPERT_ELIDED_OFF);
                try t.expectEqual(@as(u64, 0), plan.meta[loc].data_off & 127);
                try t.expectEqual(@as(u32, 0), plan.meta[loc].scale_off & 15);
            }
        }
    }
    try t.expectEqual(pinned_slots, total_elided);
    const full_bytes: u64 = @as(u64, num_layers) * ep_len * (w2_data_per_e + w2_scale_per_e);
    try t.expectEqual(full_bytes, total_kept_data + total_kept_scale + total_saved_bytes);
    const saved_gib: f64 = @as(f64, @floatFromInt(total_saved_bytes)) / (1024.0 * 1024.0 * 1024.0);
    try t.expect(saved_gib > 2.20 and saved_gib < 2.28); // exact 2.239 GiB for 800 pinned w2 experts @ 2.0 bpw
}
