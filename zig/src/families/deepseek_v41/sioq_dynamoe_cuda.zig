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
const cuda = @import("cuda");
const core = @import("core");
const sioq = core.sioq_loader;
const proto = core.sioq_dynamoe_proto;
const dk = @import("dsv41_kernels");
const Config = @import("config.zig").Config;
const engram_rows = @import("engram_rows_linux.zig");

const HotExpertPtrs = dk.release.sioq.HotExpertPtrs;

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

pub const MAX_LAYERS: usize = 64;
pub const STAGING_SLOTS: u32 = 16;
pub const MIN_LAYER_FLOOR: u32 = 4;
pub const GRACE_STEPS: u64 = 48;
const Q_CAP: usize = 128;
const Q_MASK: usize = Q_CAP - 1;
const INVALID_SLOT: u32 = 0xFFFFFFFF;

// Exact lossless DeepSeek-V4.1-Flash MXFP4 expert record layout (H=5120, I=2304):
pub const OFF_W1P: usize = 0;
pub const OFF_W1S: usize = 5_898_240;
pub const OFF_W3P: usize = 6_266_880;
pub const OFF_W3S: usize = 12_165_120;
pub const OFF_W2P: usize = 12_533_760;
pub const OFF_W2S: usize = 18_432_000;
pub const SLOT_BYTES: usize = 18_808_832;

pub const Mode = enum {
    off, // Pure cold CPT-I8 (0 hot slots)
    static, // Pre-warmed fixed MXFP4 hot pool (no live swaps)
    adaptive, // Live async pread + H2D promotion/eviction
};

pub const LayerCold = struct {
    buf: cuda.DeviceBuffer,
    w1_data: u64,
    w1_scale: u64,
    w3_data: u64,
    w3_scale: u64,
    w2_data: u64,
    w2_scale: u64,
    per_expert_data_w1: u64,
    per_expert_data_w3: u64,
    per_expert_data_w2: u64,
    per_expert_scale_w1: u32,
    per_expert_scale_w3: u32,
    per_expert_scale_w2: u32,
    rate_q4_w1: u32,
    rate_q4_w3: u32,
    rate_q4_w2: u32,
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
    data_off: u64,
    scale_off: u64,
    per_expert_data: u64,
    per_expert_scale: u64,
    rate_q4: u16,
    state_bits: u16,
    codebook: u32,
    scale_mode: u32,
};

const HiLayerFile = struct {
    fd: c_int = -1,
    payload_offset: u64 = 0,
    expert_stride: u64 = SLOT_BYTES,
    num_experts: u32 = 0,
};

const PoolSlot = struct {
    in_use: bool = false,
    layer: u16 = 0,
    local_slot: u16 = 0,
    last_touch_step: u64 = 0,
    last_touch_ns: u64 = 0,
    pin_until_step: u64 = 0,
};

const SwapJob = struct {
    layer: u16,
    local_slot: u16,
    staging_slot: u32,
    victim_slot: u32,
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

fn validateHiHeaderFd(fd: c_int, expected_sha: [32]u8) !sioq.HiCompanionHeader {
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
    if (hdr.companion_kind > @intFromEnum(sioq.HiCompanionKind.rm13_halfbit)) return error.Unsupported;
    if (!std.mem.eql(u8, &hdr.target_weights_sha256, &expected_sha)) return error.KeyMismatch;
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

fn slotPtrs(pool_gpu_addr: u64, slot: u32) HotExpertPtrs {
    const base = pool_gpu_addr + @as(u64, slot) * @as(u64, SLOT_BYTES);
    return .{
        .w1p = base + OFF_W1P,
        .w1s = base + OFF_W1S,
        .w3p = base + OFF_W3P,
        .w3s = base + OFF_W3S,
        .w2p = base + OFF_W2P,
        .w2s = base + OFF_W2S,
    };
}

pub fn parseModeEnv() Mode {
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_MODE") orelse return .adaptive;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "cold") or std.mem.eql(u8, s, "0")) return .off;
    if (std.ascii.eqlIgnoreCase(s, "static") or std.ascii.eqlIgnoreCase(s, "hot")) return .static;
    return .adaptive;
}

fn readMemAvailableGib() ?u64 {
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

pub fn parseHotGibEnv() u64 {
    var auto_mode = true;
    if (std.c.getenv("TF_DSV41_DYNAMOE_HOT_GIB")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (!std.ascii.eqlIgnoreCase(s, "auto")) {
            auto_mode = false;
            if (std.fmt.parseInt(u64, s, 10)) |v| return v else |_| {}
        }
    }
    if (auto_mode) {
        // Auto-size hot MXFP4 pool from current MemAvailable (after trunk upload, before cold CPT + KV + scratch).
        // Reserve: cold CPT (~67 GiB) + KV pool (~4 GiB) + scratch/graphs/vision (~14 GiB) + 12 GiB headroom = 97 GiB.
        if (readMemAvailableGib()) |avail_gib| {
            const reserve: u64 = 97;
            if (avail_gib > reserve + 4) {
                return @min(@as(u64, 20), avail_gib - reserve);
            }
            return 8;
        }
    }
    // Safe fallback on 2x128 GB DGX Spark GB10 TP2 (leaves ~12-16 GiB/rank free with 2M KV pool + vision).
    return 10;
}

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
    ep_lo: u32,
    ep_len: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
    swiglu_limit: f32,
    mode: Mode,

    cold_weights_sha256: [32]u8,
    cold_total_bytes: u64,
    layers: []LayerCold,

    // Optional SIOQHI01 hot lossless MXFP4 companion + fixed GPU pool
    hi_files: [MAX_LAYERS]HiLayerFile = @splat(.{}),
    has_hi: bool = false,
    hot_pool: ?cuda.DeviceBuffer = null,
    d_hot_tables: [MAX_LAYERS]?cuda.DeviceBuffer = @splat(null),
    h_hot_tables: []HotExpertPtrs = &.{}, // [num_layers * ep_len]
    d_tally: ?cuda.DeviceBuffer = null,
    h_tally_raw: ?*anyopaque = null,
    h_tally: []u32 = &.{},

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
    copy_stream: ?cuda.Stream = null,
    bounce_raw: ?*anyopaque = null,
    stop_flag: std.atomic.Value(bool) = .init(false),
    worker: ?std.Thread = null,
    q_lock: SpinLock = .{},
    req_q: [Q_CAP]SwapJob = undefined,
    req_head: usize = 0,
    req_tail: usize = 0,
    done_q: [Q_CAP]SwapJob = undefined,
    done_head: usize = 0,
    done_tail: usize = 0,
    free_staging: [STAGING_SLOTS]u32 = undefined,
    free_staging_len: u32 = 0,

    // Stats & Soft-LRU / SIQPROF2 state
    lru_cfg: proto.SoftLruConfig = .{},
    proto_bank: ?proto.ProtoBank = null,
    last_prompt_sketch: [proto.SKETCH_DIM]f32 = @splat(0.0),
    has_prompt_sketch: bool = false,
    step: u64 = 0,
    total_routed: u64 = 0,
    total_hits: u64 = 0,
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
    ) !*DynaMoE {
        if ((c.hidden & 127) != 0 or (c.expert_width & 127) != 0) return error.BadExpertShape;
        if (c.layers > MAX_LAYERS or world == 0 or rank >= world or c.experts % world != 0) return error.BadExpertShape;
        const ep_len: u32 = c.experts / world;
        const ep_lo: u32 = rank * ep_len;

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
        defer gpa.free(descs);
        const seen = try gpa.alloc([3]bool, c.layers);
        defer gpa.free(seen);
        @memset(seen, .{ false, false, false });

        for (0..hdr0.tensor_count) |ti| {
            var td: sioq.TensorDesc = undefined;
            @memcpy(std.mem.asBytes(&td), table_raw[ti * desc_sz ..][0..desc_sz]);
            const lp = parseLayerAndProj(td.nameSlice()) orelse continue;
            if (lp.layer >= c.layers) continue;
            if (td.tier != @intFromEnum(sioq.Tier.trellis_i8)) return error.Unsupported;
            if (td.codebook != @intFromEnum(sioq.Codebook.cpt_i8) and
                td.codebook != @intFromEnum(sioq.Codebook.cpt_fp8) and
                td.codebook != @intFromEnum(sioq.Codebook.pop25))
                return error.Unsupported;
            if (td.scale_mode != @intFromEnum(sioq.ScaleMode.tile128_fp16) and
                td.scale_mode != @intFromEnum(sioq.ScaleMode.trellis_g128_f16) and
                td.scale_mode != @intFromEnum(sioq.ScaleMode.trellis_row_u4_g128))
                return error.Unsupported;
            if (td.state_bits != 12 and td.state_bits != 16) return error.Unsupported;
            const no_rot = (td.rotation == SIOQ_ROT_NONE) or ((td.reserved[0] & sioq.TensorFlags.CURVETQ_NOROT) != 0);
            if (!no_rot) return error.Unsupported;
            if (td.shard_index >= n_shards or td.num_experts != c.experts) return error.BadSioqHeader;
            const want_rows: u32 = if (lp.proj == 2) c.hidden else c.expert_width;
            const want_cols: u32 = if (lp.proj == 2) c.expert_width else c.hidden;
            if (td.rows != want_rows or td.cols != want_cols) return error.BadExpertShape;

            descs[lp.layer][lp.proj] = .{
                .shard_idx = td.shard_index,
                .data_off = td.data_offset,
                .scale_off = td.scale_offset,
                .per_expert_data = td.data_bytes / td.num_experts,
                .per_expert_scale = td.scale_bytes / td.num_experts,
                .rate_q4 = td.rate_q4,
                .state_bits = td.state_bits,
                .codebook = td.codebook,
                .scale_mode = td.scale_mode,
            };
            seen[lp.layer][lp.proj] = true;
        }
        for (0..c.layers) |li| {
            if (!seen[li][0] or !seen[li][1] or !seen[li][2]) return error.MissingTensor;
        }

        // 3. Stream ONLY rank r's EP slice [ep_lo, ep_lo + ep_len) into one DeviceBuffer per layer
        const layers = try gpa.alloc(LayerCold, c.layers);
        errdefer gpa.free(layers);
        var built_layers: usize = 0;
        errdefer for (layers[0..built_layers]) |*l| l.buf.free();

        const stage = try gpa.alignedAlloc(u8, .@"16", STREAM_CHUNK);
        defer gpa.free(stage);

        var total_cold: u64 = 0;
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        for (0..c.layers) |li| {
            const d1 = descs[li][0];
            const d3 = descs[li][1];
            const d2 = descs[li][2];
            const b_w1d = @as(u64, ep_len) * d1.per_expert_data;
            const b_w1s = @as(u64, ep_len) * d1.per_expert_scale;
            const b_w3d = @as(u64, ep_len) * d3.per_expert_data;
            const b_w3s = @as(u64, ep_len) * d3.per_expert_scale;
            const b_w2d = @as(u64, ep_len) * d2.per_expert_data;
            const b_w2s = @as(u64, ep_len) * d2.per_expert_scale;

            const off_w1d: u64 = 0;
            const off_w1s: u64 = std.mem.alignForward(u64, off_w1d + b_w1d, 256);
            const off_w3d: u64 = std.mem.alignForward(u64, off_w1s + b_w1s, 256);
            const off_w3s: u64 = std.mem.alignForward(u64, off_w3d + b_w3d, 256);
            const off_w2d: u64 = std.mem.alignForward(u64, off_w3s + b_w3s, 256);
            const off_w2s: u64 = std.mem.alignForward(u64, off_w2d + b_w2d, 256);
            const layer_bytes: usize = @intCast(std.mem.alignForward(u64, off_w2s + b_w2s, 256));

            const buf = try cuda.DeviceBuffer.alloc(d, layer_bytes);
            errdefer {
                var bb = buf;
                bb.free();
            }

            try uploadSliceFromFd(d, fds[d1.shard_idx], d1.data_off + @as(u64, ep_lo) * d1.per_expert_data, buf.ptr + off_w1d, b_w1d, stage);
            try uploadSliceFromFd(d, fds[d1.shard_idx], d1.scale_off + @as(u64, ep_lo) * d1.per_expert_scale, buf.ptr + off_w1s, b_w1s, stage);
            try uploadSliceFromFd(d, fds[d3.shard_idx], d3.data_off + @as(u64, ep_lo) * d3.per_expert_data, buf.ptr + off_w3d, b_w3d, stage);
            try uploadSliceFromFd(d, fds[d3.shard_idx], d3.scale_off + @as(u64, ep_lo) * d3.per_expert_scale, buf.ptr + off_w3s, b_w3s, stage);
            try uploadSliceFromFd(d, fds[d2.shard_idx], d2.data_off + @as(u64, ep_lo) * d2.per_expert_data, buf.ptr + off_w2d, b_w2d, stage);
            try uploadSliceFromFd(d, fds[d2.shard_idx], d2.scale_off + @as(u64, ep_lo) * d2.per_expert_scale, buf.ptr + off_w2s, b_w2s, stage);

            layers[li] = .{
                .buf = buf,
                .w1_data = buf.ptr + off_w1d,
                .w1_scale = buf.ptr + off_w1s,
                .w3_data = buf.ptr + off_w3d,
                .w3_scale = buf.ptr + off_w3s,
                .w2_data = buf.ptr + off_w2d,
                .w2_scale = buf.ptr + off_w2s,
                .per_expert_data_w1 = d1.per_expert_data,
                .per_expert_data_w3 = d3.per_expert_data,
                .per_expert_data_w2 = d2.per_expert_data,
                .per_expert_scale_w1 = @intCast(d1.per_expert_scale),
                .per_expert_scale_w3 = @intCast(d3.per_expert_scale),
                .per_expert_scale_w2 = @intCast(d2.per_expert_scale),
                .rate_q4_w1 = d1.rate_q4,
                .rate_q4_w3 = d3.rate_q4,
                .rate_q4_w2 = d2.rate_q4,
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
        const cold_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;

        dm.* = .{
            .gpa = gpa,
            .d = d,
            .cuda_ctx = ctx.handle,
            .num_layers = c.layers,
            .num_experts = c.experts,
            .ep_lo = ep_lo,
            .ep_len = ep_len,
            .hidden = c.hidden,
            .inter = c.expert_width,
            .topk = c.topk,
            .swiglu_limit = c.swiglu_limit,
            .mode = parseModeEnv(),
            .cold_weights_sha256 = hdr0.weights_sha256,
            .cold_total_bytes = total_cold,
            .layers = layers,
        };
        errdefer dm.deinit();

        // 4. Optional SIOQHI01 hot lossless MXFP4 companion for rank r's owned experts
        if (dm.mode != .off) {
            try dm.initHotCompanion(dir, stage);
        }

        std.log.info(
            "dsv41 cuda sioq-dynamoe: rank {d}/{d} EP=[{d}..{d}) | cold CPT-I8/CurveTQ {d:.2} GiB ({d:.0} ms, rate_q4={d}, state={d}b) | hot MXFP4 mode={s} ({d} active + {d} staging slots, {d:.2} GiB)",
            .{
                rank,
                world,
                ep_lo,
                ep_lo + ep_len,
                @as(f64, @floatFromInt(total_cold)) / (1024.0 * 1024.0 * 1024.0),
                cold_ms,
                layers[0].rate_q4_w1,
                layers[0].state_bits_w1,
                @tagName(dm.mode),
                dm.active_slots,
                if (dm.total_slots > dm.active_slots) dm.total_slots - dm.active_slots else 0,
                @as(f64, @floatFromInt(@as(u64, dm.total_slots) * SLOT_BYTES)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
        return dm;
    }

    fn initHotCompanion(dm: *DynaMoE, dir: []const u8, stage: []u8) !void {
        const hot_gib = parseHotGibEnv();
        if (hot_gib == 0) {
            dm.mode = .off;
            return;
        }
        const p0 = try std.fmt.allocPrintSentinel(dm.gpa, "{s}/hot_mxfp4/layer_00.sioqhi", .{dir}, 0);
        defer dm.gpa.free(p0);
        const fd0 = c_io.open(p0, O_RDONLY);
        if (fd0 < 0) {
            dm.mode = .off;
            return;
        }
        _ = c_io.close(fd0);

        for (0..dm.num_layers) |li| {
            const lp = try std.fmt.allocPrintSentinel(dm.gpa, "{s}/hot_mxfp4/layer_{d:0>2}.sioqhi", .{ dir, li }, 0);
            defer dm.gpa.free(lp);
            const fd = c_io.open(lp, O_RDONLY);
            if (fd < 0) return error.MissingHotCompanion;
            const hdr = validateHiHeaderFd(fd, dm.cold_weights_sha256) catch |err| {
                _ = c_io.close(fd);
                return err;
            };
            if (hdr.hot_tier != @intFromEnum(sioq.Tier.mxfp4) or
                hdr.companion_kind != @intFromEnum(sioq.HiCompanionKind.full_replace) or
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
        dm.h_hot_tables = try dm.gpa.alloc(HotExpertPtrs, n_local_total);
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

        dm.loadSensitivity(dir);

        const max_possible: u32 = @intCast(@min((hot_gib * (1024 * 1024 * 1024)) / SLOT_BYTES, n_local_total));
        if (max_possible < dm.num_layers) {
            dm.mode = .off;
            dm.has_hi = false;
            return;
        }
        const staging: u32 = if (dm.mode == .adaptive and max_possible > STAGING_SLOTS + dm.num_layers * MIN_LAYER_FLOOR)
            STAGING_SLOTS
        else
            0;
        dm.total_slots = max_possible;
        dm.active_slots = max_possible - staging;
        dm.slots = try dm.gpa.alloc(PoolSlot, dm.total_slots);
        @memset(dm.slots, .{});

        const pool_bytes: usize = @as(usize, dm.total_slots) * SLOT_BYTES;
        dm.hot_pool = try cuda.DeviceBuffer.alloc(dm.d, pool_bytes);

        const tbl_bytes = @as(usize, dm.ep_len) * @sizeOf(HotExpertPtrs);
        for (0..dm.num_layers) |li| {
            var tb = try cuda.DeviceBuffer.alloc(dm.d, tbl_bytes);
            try tb.fill8(0, null);
            dm.d_hot_tables[li] = tb;
        }

        for (0..staging) |i| {
            dm.free_staging[i] = dm.active_slots + @as(u32, @intCast(i));
        }
        dm.free_staging_len = staging;

        // Pre-warm top-sensitivity owned experts per layer
        try dm.prewarmPool(stage);

        if (dm.mode == .adaptive and staging > 0) {
            const tally_bytes = n_local_total * @sizeOf(u32);
            var dt = try cuda.DeviceBuffer.alloc(dm.d, @max(tally_bytes, 256));
            try dt.fill8(0, null);
            dm.d_tally = dt;
            try dm.d.check(dm.d.api.cuMemHostAlloc(&dm.h_tally_raw, @max(tally_bytes, 256), HOST_ALLOC_PORTABLE), "sioq pin tally");
            dm.h_tally = @as([*]u32, @ptrCast(@alignCast(dm.h_tally_raw.?)))[0..n_local_total];
            @memset(dm.h_tally, 0);

            try dm.d.check(dm.d.api.cuMemHostAlloc(&dm.bounce_raw, SLOT_BYTES, HOST_ALLOC_PORTABLE), "sioq pin bounce");
            dm.copy_stream = try cuda.Stream.init(dm.d, true);
            dm.worker = try std.Thread.spawn(.{}, workerMain, .{dm});
        }
    }

    fn loadSensitivity(dm: *DynaMoE, dir: []const u8) void {
        const sp = std.fmt.allocPrintSentinel(dm.gpa, "{s}/sensitivity.siqsens", .{dir}, 0) catch return;
        defer dm.gpa.free(sp);
        const fd = c_io.open(sp, O_RDONLY);
        if (fd < 0) return;
        defer _ = c_io.close(fd);
        var hdr_buf: [64]u8 = undefined;
        preadExact(fd, &hdr_buf, 0) catch return;
        const hdr = validateSensHeader(&hdr_buf) catch return;
        if (hdr.num_model_layers != dm.num_layers or hdr.num_experts != dm.num_experts) return;
        const full_n = @as(usize, dm.num_layers) * dm.num_experts;
        const tmp = dm.gpa.alloc(f32, full_n) catch return;
        defer dm.gpa.free(tmp);
        const exp_off: u64 = hdr.data_offset + @as(u64, dm.num_layers) * @sizeOf(f32);
        preadExact(fd, std.mem.sliceAsBytes(tmp), exp_off) catch return;
        for (0..dm.num_layers) |li| {
            const src_row = tmp[li * dm.num_experts + dm.ep_lo ..][0..dm.ep_len];
            const dst_row = dm.sens_score[li * dm.ep_len ..][0..dm.ep_len];
            @memcpy(dst_row, src_row);
        }
    }

    fn prewarmPool(dm: *DynaMoE, stage: []u8) !void {
        const pool_ptr = dm.hot_pool.?.ptr;
        const per_layer: u32 = dm.active_slots / dm.num_layers;
        var next_slot: u32 = 0;

        const Pair = struct { loc: u32, s: f32 };
        const order = try dm.gpa.alloc(Pair, dm.ep_len);
        defer dm.gpa.free(order);

        for (0..dm.num_layers) |li| {
            for (0..dm.ep_len) |loc| {
                order[loc] = .{ .loc = @intCast(loc), .s = dm.sens_score[li * dm.ep_len + loc] };
            }
            std.mem.sort(Pair, order, {}, struct {
                fn gt(_: void, a: Pair, b: Pair) bool {
                    return a.s > b.s;
                }
            }.gt);

            const want = @min(per_layer, dm.ep_len);
            const hf = dm.hi_files[li];
            const tbl = dm.h_hot_tables[li * dm.ep_len ..][0..dm.ep_len];
            for (0..want) |k| {
                if (next_slot >= dm.active_slots) break;
                const loc = order[k].loc;
                const global_e = dm.ep_lo + loc;
                const foff = hf.payload_offset + @as(u64, global_e) * hf.expert_stride;
                const dst_gpu = pool_ptr + @as(u64, next_slot) * SLOT_BYTES;
                uploadSliceFromFd(dm.d, hf.fd, foff, dst_gpu, SLOT_BYTES, stage) catch {
                    dm.pread_errors += 1;
                    continue;
                };
                dm.slots[next_slot] = .{
                    .in_use = true,
                    .layer = @intCast(li),
                    .local_slot = @intCast(loc),
                    .last_touch_step = 0,
                    .pin_until_step = GRACE_STEPS,
                };
                dm.expert_to_slot[li * dm.ep_len + loc] = next_slot;
                dm.layer_hot_count[li] += 1;
                tbl[loc] = slotPtrs(pool_ptr, next_slot);
                next_slot += 1;
            }
            try dm.d_hot_tables[li].?.upload(0, std.mem.sliceAsBytes(tbl));
        }
    }

    fn workerMain(dm: *DynaMoE) void {
        _ = dm.d.api.cuCtxSetCurrent(dm.cuda_ctx);
        const bounce: [*]u8 = @ptrCast(dm.bounce_raw.?);
        const pool_ptr = dm.hot_pool.?.ptr;
        const cs = dm.copy_stream.?;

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
            const foff = hf.payload_offset + global_e * hf.expert_stride;
            const ok_read = blk: {
                // 256 KiB chunked pread yielding to active Engram NVMe reads (prevents NVMe queue head-of-line stalls)
                const CHUNK_BYTES: usize = 256 * 1024;
                var off_c: usize = 0;
                while (off_c < SLOT_BYTES) {
                    var spins: u32 = 0;
                    while (engram_rows.engram_io_busy.load(.acquire) > 0 and spins < 50) : (spins += 1) {
                        _ = c_io.usleep(100);
                    }
                    const n_c = @min(CHUNK_BYTES, SLOT_BYTES - off_c);
                    preadExact(hf.fd, bounce[off_c .. off_c + n_c], foff + off_c) catch break :blk false;
                    linux_fadv.drop(hf.fd, foff + off_c, n_c);
                    off_c += n_c;
                }
                const dst_gpu = pool_ptr + @as(u64, job.staging_slot) * SLOT_BYTES;
                if (dm.d.api.cuMemcpyHtoDAsync_v2(dst_gpu, bounce, SLOT_BYTES, cs.handle) != cuda.abi.success)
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
        if (a.layer >= dm.num_layers) return error.LayerOutOfBounds;
        const lv = &dm.layers[a.layer];
        const max_active: u32 = @min(dm.ep_len, a.n_rows * dm.topk);
        const hot_ptr: u64 = if (dm.has_hi and dm.mode != .off) dm.d_hot_tables[a.layer].?.ptr else 0;

        if (dm.has_hi and dm.mode == .adaptive) {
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

        // Cold CPT-I8 CurveTQ (skips slots with hot_table[slot].w1p != nullptr)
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
            .nslots = dm.ep_len,
            .topk = dm.topk,
            .rate_q4_w1 = lv.rate_q4_w1,
            .rate_q4_w3 = lv.rate_q4_w3,
            .state_bits_w1 = lv.state_bits_w1,
            .state_bits_w3 = lv.state_bits_w3,
            .cb_w1 = lv.cb_w1,
            .cb_w3 = lv.cb_w3,
            .limit = dm.swiglu_limit,
            .scale_modes_packed = (lv.scale_mode_w1 & 0xFFFF) | ((lv.scale_mode_w3 & 0xFFFF) << 16),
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
            .nslots = dm.ep_len,
            .rate_q4 = lv.rate_q4_w2,
            .state_bits = lv.state_bits_w2,
            .cb = lv.cb_w2,
            .scale_mode = lv.scale_mode_w2,
        }, max_active, a.n_rows);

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
            }, max_active);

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
            }, max_active);
        }
    }

    /// Called between forward steps (outside CUDA graph capture): commits completed swaps and schedules promotions.
    pub fn stepAndCommit(dm: *DynaMoE, stream: cuda.Stream, is_prefill: bool) void {
        if (!dm.has_hi or dm.mode != .adaptive or dm.hot_pool == null or dm.d_tally == null) return;
        dm.step += 1;

        const pool_ptr = dm.hot_pool.?.ptr;
        // 1. Commit completed background DMA staging jobs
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
                if (dm.free_staging_len < STAGING_SLOTS) {
                    dm.free_staging[dm.free_staging_len] = job.staging_slot;
                    dm.free_staging_len += 1;
                }
                continue;
            }

            if (job.victim_slot != INVALID_SLOT and dm.slots[job.victim_slot].in_use) {
                const vs = dm.slots[job.victim_slot];
                const vidx = @as(usize, vs.layer) * dm.ep_len + vs.local_slot;
                if (dm.expert_to_slot[vidx] == job.victim_slot) {
                    dm.expert_to_slot[vidx] = INVALID_SLOT;
                    if (dm.layer_hot_count[vs.layer] > 0) dm.layer_hot_count[vs.layer] -= 1;
                    const vtbl = dm.h_hot_tables[@as(usize, vs.layer) * dm.ep_len ..][0..dm.ep_len];
                    vtbl[vs.local_slot] = .{};
                    const off_b = @as(u64, vs.local_slot) * @sizeOf(HotExpertPtrs);
                    _ = dm.d.api.cuMemcpyHtoDAsync_v2(dm.d_hot_tables[vs.layer].?.ptr + off_b, &vtbl[vs.local_slot], @sizeOf(HotExpertPtrs), stream.handle);
                    dm.evictions += 1;
                }
                dm.slots[job.victim_slot].in_use = false;
                if (dm.free_staging_len < STAGING_SLOTS) {
                    dm.free_staging[dm.free_staging_len] = job.victim_slot;
                    dm.free_staging_len += 1;
                }
            }

            if (dm.expert_to_slot[idx] == INVALID_SLOT) {
                dm.slots[job.staging_slot] = .{
                    .in_use = true,
                    .layer = job.layer,
                    .local_slot = job.local_slot,
                    .last_touch_step = dm.step,
                    .last_touch_ns = proto.monotonicNs(),
                    .pin_until_step = dm.step + GRACE_STEPS,
                };
                dm.expert_to_slot[idx] = job.staging_slot;
                dm.layer_hot_count[job.layer] += 1;
                const ntbl = dm.h_hot_tables[@as(usize, job.layer) * dm.ep_len ..][0..dm.ep_len];
                ntbl[job.local_slot] = slotPtrs(pool_ptr, job.staging_slot);
                const off_b = @as(u64, job.local_slot) * @sizeOf(HotExpertPtrs);
                _ = dm.d.api.cuMemcpyHtoDAsync_v2(dm.d_hot_tables[job.layer].?.ptr + off_b, &ntbl[job.local_slot], @sizeOf(HotExpertPtrs), stream.handle);
                dm.promotions += 1;
            } else if (dm.free_staging_len < STAGING_SLOTS) {
                dm.free_staging[dm.free_staging_len] = job.staging_slot;
                dm.free_staging_len += 1;
            }
        }

        // 2. Periodically sample GPU routing tally (every 8 decode steps or after prefill)
        if (!is_prefill and (dm.step & 7) != 0) return;
        const n_total = @as(usize, dm.num_layers) * dm.ep_len;
        const tally_bytes = n_total * @sizeOf(u32);
        if (dm.d.api.cuMemcpyDtoHAsync_v2(dm.h_tally.ptr, dm.d_tally.?.ptr, tally_bytes, stream.handle) != cuda.abi.success) return;
        if (dm.d.api.cuMemsetD8Async(dm.d_tally.?.ptr, 0, tally_bytes, stream.handle) != cuda.abi.success) return;
        if (dm.d.api.cuStreamSynchronize(stream.handle) != cuda.abi.success) return;

        const now_ns = proto.monotonicNs();
        const decay: f32 = 0.96;
        const Cand = struct { layer: u16, local_slot: u16, score: f32 };
        var top_cands: [4]Cand = undefined;
        var n_cands: usize = 0;

        for (0..dm.num_layers) |li| {
            const base = li * dm.ep_len;
            for (0..dm.ep_len) |loc| {
                const idx = base + loc;
                const cnt = dm.h_tally[idx];
                const damped: f32 = if (cnt == 0)
                    0.0
                else if (is_prefill and cnt > 4)
                    2.0 + @sqrt(@as(f32, @floatFromInt(cnt)))
                else
                    @as(f32, @floatFromInt(cnt));
                dm.ewma[idx] = dm.ewma[idx] * decay + damped;

                if (cnt > 0) {
                    dm.total_routed += cnt;
                    const slot = dm.expert_to_slot[idx];
                    if (slot != INVALID_SLOT) {
                        dm.total_hits += cnt;
                        dm.slots[slot].last_touch_step = dm.step;
                        dm.slots[slot].last_touch_ns = now_ns;
                        dm.hit_streak[idx] = 0;
                    } else if (!dm.inflight[idx]) {
                        dm.hit_streak[idx] +|= 1;
                        if (dm.hit_streak[idx] >= 2) {
                            const sc = dm.ewma[idx] * dm.sens_score[idx];
                            if (n_cands < top_cands.len) {
                                top_cands[n_cands] = .{ .layer = @intCast(li), .local_slot = @intCast(loc), .score = sc };
                                n_cands += 1;
                            } else {
                                var min_i: usize = 0;
                                for (1..top_cands.len) |ci| if (top_cands[ci].score < top_cands[min_i].score) {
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

        if (dm.proto_bank) |*pb| {
            if (dm.has_prompt_sketch and (is_prefill or (dm.step & 31) == 0)) {
                _ = pb.updateFromScores(&dm.last_prompt_sketch, dm.ewma, dm.ewma, null, now_ns);
            }
        }

        // 3. Schedule up to 2 cold->hot promotions using free staging slots + Soft-LRU staleness eviction
        var scheduled: usize = 0;
        for (top_cands[0..n_cands]) |cand| {
            if (scheduled >= 2 or dm.free_staging_len == 0) break;
            // Find lowest-value evictable active slot (attenuated by dual-clock Soft-LRU staleness)
            var victim: u32 = INVALID_SLOT;
            var victim_score: f32 = std.math.inf(f32);
            var victim_stale: bool = false;
            for (0..dm.total_slots) |si| {
                const s = dm.slots[si];
                if (!s.in_use or s.pin_until_step > dm.step) continue;
                if (dm.layer_hot_count[s.layer] <= MIN_LAYER_FLOOR) continue;
                const vidx = @as(usize, s.layer) * dm.ep_len + s.local_slot;
                const idle_steps = dm.step -| s.last_touch_step;
                const idle_ns = now_ns -| s.last_touch_ns;
                const stale = proto.isStale(idle_steps, idle_ns, dm.lru_cfg);
                const mult = proto.staleMult(idle_steps, idle_ns, dm.lru_cfg);
                const sc = dm.ewma[vidx] * dm.sens_score[vidx] * mult;
                if (sc < victim_score) {
                    victim_score = sc;
                    victim = @intCast(si);
                    victim_stale = stale;
                }
            }
            if (victim == INVALID_SLOT) break;
            if (!victim_stale and cand.score <= victim_score * 1.15) continue;
            if (victim_stale) dm.soft_lru_evictions += 1;

            dm.free_staging_len -= 1;
            const st_slot = dm.free_staging[dm.free_staging_len];
            dm.slots[victim].pin_until_step = dm.step + GRACE_STEPS;
            dm.inflight[@as(usize, cand.layer) * dm.ep_len + cand.local_slot] = true;

            dm.q_lock.lock();
            if (((dm.req_tail -% dm.req_head) < Q_CAP)) {
                dm.req_q[dm.req_tail & Q_MASK] = .{
                    .layer = cand.layer,
                    .local_slot = cand.local_slot,
                    .staging_slot = st_slot,
                    .victim_slot = victim,
                };
                dm.req_tail += 1;
                scheduled += 1;
            } else {
                dm.inflight[@as(usize, cand.layer) * dm.ep_len + cand.local_slot] = false;
                dm.free_staging[dm.free_staging_len] = st_slot;
                dm.free_staging_len += 1;
            }
            dm.q_lock.unlock();
        }
    }

    pub fn deinit(dm: *DynaMoE) void {
        dm.stop_flag.store(true, .release);
        if (dm.worker) |w| {
            w.join();
            dm.worker = null;
        }
        if (dm.copy_stream) |*cs| cs.deinit();
        if (dm.bounce_raw != null) _ = dm.d.api.cuMemFreeHost(dm.bounce_raw);
        if (dm.h_tally_raw != null) _ = dm.d.api.cuMemFreeHost(dm.h_tally_raw);
        if (dm.d_tally) |*dt| dt.free();
        for (&dm.d_hot_tables) |*t| if (t.*) |*b| b.free();
        if (dm.hot_pool) |*hp| hp.free();
        for (&dm.hi_files) |*hf| if (hf.fd >= 0) {
            _ = c_io.close(hf.fd);
            hf.fd = -1;
        };
        if (dm.proto_bank) |*pb| pb.deinit();
        if (dm.h_hot_tables.len > 0) dm.gpa.free(dm.h_hot_tables);
        if (dm.slots.len > 0) dm.gpa.free(dm.slots);
        if (dm.expert_to_slot.len > 0) dm.gpa.free(dm.expert_to_slot);
        if (dm.sens_score.len > 0) dm.gpa.free(dm.sens_score);
        if (dm.ewma.len > 0) dm.gpa.free(dm.ewma);
        if (dm.hit_streak.len > 0) dm.gpa.free(dm.hit_streak);
        if (dm.inflight.len > 0) dm.gpa.free(dm.inflight);
        for (dm.layers) |*l| l.buf.free();
        dm.gpa.free(dm.layers);
        dm.gpa.destroy(dm);
    }
};
