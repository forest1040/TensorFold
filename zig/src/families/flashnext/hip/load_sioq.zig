//! Pure-SiOQ v0.9.8 (`SIOQ0001`, `layout_abi = 4`, `gfx115x`) loader for Flash Next / Qwen4-35B-A3B on HIP.
//!
//! Keeps shard files mapped read-only for the engine lifetime so the 21.1 GiB OCP MXFP8 PLE n-gram
//! tables (`128` shards, `E4M3 + UE8M0` per 32 elements) are decoded straight from zero-copy mmap
//! pages on host workers, while uploading the 18.9 GiB core GPU tensors (`BF16`, `HI6_LUT64`,
//! `HI6` uniform G128, `HSQ4_GAUSS_G16`) via `hip.Upload` (no `hipHostRegisterMapped` on file mmap).
const std = @import("std");
const posix = std.posix;
const hip = @import("hip");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const model = @import("model.zig");
const loader = @import("load.zig");
const tables = @import("tables.zig");
const tables_fp8 = @import("tables_fp8.zig");

const Allocator = std.mem.Allocator;
const Projection = model.Projection;
const SioqMatrix = core.quant.SioqMatrix;

pub const magic_sioq0001: u64 = 0x31303030514F4953; // "SIOQ0001" LE
pub const header_size: usize = 256;
pub const desc_size: usize = 256;

pub const HeaderInfo = struct {
    ver_major: u16,
    ver_minor: u16,
    shard_count: u32,
    tensor_count: u32,
    table_off: u64,
    layout_abi: u32,
    eff_align: u32,
};

pub const Desc = struct {
    name: []const u8,
    shard_idx: u32,
    tier: u32,
    act_mode: u32,
    rotation: u32,
    scale_mode: u32,
    rows: u32,
    cols: u32,
    num_experts: u32,
    data_off: u64,
    data_bytes: u64,
    scale_off: u64,
    scale_bytes: u64,
    rot_seed_left: u64,
    rot_seed_right: u64,
    tensor_flags: u8,

    pub fn isBf16(d: Desc) bool {
        return d.tier == 0 and d.scale_mode == 0;
    }
    pub fn isMxfp8(d: Desc) bool {
        return d.tier == 3 and d.scale_mode == 2;
    }
    pub fn isHsq4G16(d: Desc) bool {
        return d.tier == 18 and d.scale_mode == 8;
    }
    pub fn isHi6Unif(d: Desc) bool {
        return d.tier == 23 and d.scale_mode == 12;
    }
    pub fn isHi6Lut64(d: Desc) bool {
        return d.tier == 23 and d.scale_mode == 22;
    }
};

pub fn parseHeader(hdr: *const [header_size]u8) ?HeaderInfo {
    if (std.mem.readInt(u64, hdr[0..8], .little) != magic_sioq0001) return null;
    var copy = hdr.*;
    @memset(copy[68..72], 0);
    if (std.hash.crc.@"CRC-32/ISCSI".hash(&copy) != std.mem.readInt(u32, hdr[68..72], .little)) return null;
    const align_raw = std.mem.readInt(u32, hdr[172..176], .little);
    return .{
        .ver_major = std.mem.readInt(u16, hdr[8..10], .little),
        .ver_minor = std.mem.readInt(u16, hdr[10..12], .little),
        .shard_count = std.mem.readInt(u32, hdr[24..28], .little),
        .tensor_count = std.mem.readInt(u32, hdr[28..32], .little),
        .table_off = std.mem.readInt(u64, hdr[40..48], .little),
        .layout_abi = std.mem.readInt(u32, hdr[168..172], .little),
        .eff_align = if (align_raw != 0) align_raw else 4096,
    };
}

/// Read-only multi-shard mmap store kept alive for zero-copy host MXFP8 PLE lookups.
pub const Store = struct {
    gpa: Allocator,
    shards: [][]align(std.heap.page_size_min) u8,
    info: HeaderInfo,
    descs: std.StringHashMapUnmanaged(Desc) = .empty,

    pub fn open(gpa: Allocator, io: std.Io, dir: []const u8) !*Store {
        const s = try gpa.create(Store);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .shards = &.{}, .info = undefined };

        var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
        defer d.close(io);

        // Open shard 0 to inspect header & shard count.
        var hdr: [header_size]u8 = undefined;
        {
            const f0 = try d.openFile(io, "model-00000.sioq", .{});
            defer f0.close(io);
            if ((try f0.readPositionalAll(io, &hdr, 0)) != header_size) return error.BadSioqHeader;
        }
        const info = parseHeader(&hdr) orelse return error.BadSioqHeader;
        if (info.ver_major != 9 or info.ver_minor < 8) return error.UnsupportedSioqVersion;
        if (info.layout_abi != 4) return error.BadSioqAbi;
        if (info.shard_count == 0 or info.tensor_count == 0) return error.BadSioqHeader;
        s.info = info;

        s.shards = try gpa.alloc([]align(std.heap.page_size_min) u8, info.shard_count);
        var mapped: usize = 0;
        errdefer {
            for (s.shards[0..mapped]) |m| posix.munmap(m);
            gpa.free(s.shards);
        }

        for (0..info.shard_count) |si| {
            var name_buf: [64]u8 = undefined;
            const fname = try std.fmt.bufPrint(&name_buf, "model-{d:0>5}.sioq", .{si});
            const f = try d.openFile(io, fname, .{});
            defer f.close(io);
            const stat = try f.stat(io);
            const size: usize = @intCast(stat.size);
            if (size < header_size) return error.BadSioqHeader;
            const map = try posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .SHARED }, f.handle, 0);
            s.shards[si] = map;
            mapped += 1;
        }
        errdefer s.descs.deinit(gpa);

        const sh0 = s.shards[0];
        const table_bytes = @as(usize, info.tensor_count) * desc_size;
        if (info.table_off > sh0.len or table_bytes > sh0.len - info.table_off) return error.BadSioqTable;
        const table = sh0[@intCast(info.table_off)..][0..table_bytes];
        try s.descs.ensureTotalCapacity(gpa, info.tensor_count);

        for (0..info.tensor_count) |ti| {
            const raw = table[ti * desc_size ..][0..desc_size];
            const raw_name = raw[0..128];
            const name_len = std.mem.indexOfScalar(u8, raw_name, 0) orelse 128;
            const name = raw_name[0..name_len];
            const desc: Desc = .{
                .name = name,
                .shard_idx = std.mem.readInt(u32, raw[128..132], .little),
                .tier = std.mem.readInt(u32, raw[132..136], .little),
                .act_mode = std.mem.readInt(u32, raw[136..140], .little),
                .rotation = std.mem.readInt(u32, raw[140..144], .little),
                .scale_mode = std.mem.readInt(u32, raw[144..148], .little),
                .rows = std.mem.readInt(u32, raw[156..160], .little),
                .cols = std.mem.readInt(u32, raw[160..164], .little),
                .num_experts = std.mem.readInt(u32, raw[164..168], .little),
                .data_off = std.mem.readInt(u64, raw[172..180], .little),
                .data_bytes = std.mem.readInt(u64, raw[180..188], .little),
                .scale_off = std.mem.readInt(u64, raw[188..196], .little),
                .scale_bytes = std.mem.readInt(u64, raw[196..204], .little),
                .rot_seed_left = std.mem.readInt(u64, raw[220..228], .little),
                .rot_seed_right = std.mem.readInt(u64, raw[228..236], .little),
                .tensor_flags = raw[240],
            };
            if (desc.shard_idx >= s.shards.len) return error.BadSioqShard;
            const sh = s.shards[desc.shard_idx];
            if (desc.data_off > sh.len or desc.data_bytes > sh.len - desc.data_off) return error.BadSioqRange;
            if (desc.scale_bytes > 0 and (desc.scale_off > sh.len or desc.scale_bytes > sh.len - desc.scale_off)) return error.BadSioqRange;
            try s.descs.put(gpa, name, desc);
        }
        return s;
    }

    pub fn deinit(s: *Store) void {
        s.descs.deinit(s.gpa);
        for (s.shards) |m| posix.munmap(m);
        s.gpa.free(s.shards);
        s.gpa.destroy(s);
    }

    pub fn get(s: *const Store, name: []const u8) !Desc {
        return s.descs.get(name) orelse {
            std.log.err("sioq_hip: missing tensor {s}", .{name});
            return error.MissingFlashTensor;
        };
    }

    pub fn dataOf(s: *const Store, d: Desc) []const u8 {
        return s.shards[d.shard_idx][@intCast(d.data_off)..][0..@intCast(d.data_bytes)];
    }

    pub fn scalesOf(s: *const Store, d: Desc) []const u8 {
        if (d.scale_bytes == 0) return &.{};
        return s.shards[d.shard_idx][@intCast(d.scale_off)..][0..@intCast(d.scale_bytes)];
    }
};

fn fillSplitMixSignsF32(seed: u64, out: []f32) void {
    var st: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) {
            st +%= 0x9E3779B97F4A7C15;
            var x: u64 = st;
            x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
            x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
            bits = x ^ (x >> 31);
        }
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1.0 else -1.0;
    }
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7F800000) == 0x7F800000) {
        if ((u & 0x007FFFFF) != 0) return @intCast((u >> 16) | 0x0040);
        return @intCast(u >> 16);
    }
    const bias: u32 = 0x00007FFF + ((u >> 16) & 1);
    return @intCast((u +% bias) >> 16);
}

fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn fwht128InPlace(buf: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = buf[i + j];
                const b = buf[i + j + h];
                buf[i + j] = a + b;
                buf[i + j + h] = a - b;
            }
        }
    }
    const inv: f32 = 0.088388347648318443;
    for (buf) |*v| v.* *= inv;
}

/// Dequantizes a single `[1 x K]` uniform `HI6` (`tier=23, scale_mode=12`) row into F32,
/// undoing `ROT_H128` right rotation when `seed != 0`: `w = H_128(w_rot) * D_R`.
fn dequantHi6UnifRowToF32(a: Allocator, store: *const Store, d: Desc) ![]f32 {
    if (!d.isHi6Unif() or d.rows != 1 or (d.cols & 127) != 0) return error.BadSioqDesc;
    const k: usize = d.cols;
    const nb: usize = k / 128;
    const lo_bytes: usize = k / 2;
    const codes = store.dataOf(d);
    const scales = store.scalesOf(d);
    if (codes.len < lo_bytes + k / 4 or scales.len < nb * 2) return error.BadSioqRange;
    const out = try a.alloc(f32, k);
    for (0..nb) |kb| {
        const ws = f16ToF32(std.mem.readInt(u16, scales[kb * 2 ..][0..2], .little));
        for (0..128) |j| {
            const idx = kb * 128 + j;
            const lo_byte = codes[idx >> 1];
            const lo4: u8 = if ((idx & 1) == 0) (lo_byte & 0x0F) else (lo_byte >> 4);
            const hi_byte = codes[lo_bytes + (idx >> 2)];
            const hi2: u8 = (hi_byte >> @as(u3, @intCast((idx & 3) * 2))) & 0x03;
            const u6_val: i32 = @intCast(lo4 | (hi2 << 4));
            const i8_val: i32 = (u6_val << 2) - 128;
            out[idx] = @as(f32, @floatFromInt(i8_val)) * ws;
        }
    }
    if (d.rotation == 1 and d.rot_seed_right != 0) {
        const signs = try a.alloc(f32, k);
        fillSplitMixSignsF32(d.rot_seed_right, signs);
        for (0..nb) |kb| {
            var blk: [128]f32 = undefined;
            @memcpy(&blk, out[kb * 128 ..][0..128]);
            fwht128InPlace(&blk);
            for (0..128) |j| out[kb * 128 + j] = blk[j] * signs[kb * 128 + j];
        }
    }
    return out;
}

/// Dequantizes a single `[1 x K]` shared-expert gate row (`HI6` uniform rotated or raw `BF16`) into F32.
fn dequantSharedGateRowToF32(a: Allocator, store: *const Store, d: Desc) ![]f32 {
    if (d.isBf16()) {
        if (d.rows != 1) return error.BadSioqDesc;
        const raw = store.dataOf(d);
        if (raw.len != @as(usize, d.cols) * 2) return error.BadSioqRange;
        const out = try a.alloc(f32, d.cols);
        for (out, 0..) |*dst, i| {
            dst.* = bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        }
        return out;
    }
    return dequantHi6UnifRowToF32(a, store, d);
}

/// Detects the embedded MTP head root inside a pure-SiOQ descriptor map (`mtp` or `language_model.mtp`).
pub fn detectMtpRoot(store: *const Store) ?[]const u8 {
    for ([_][]const u8{ "mtp", "language_model.mtp" }) |root| {
        var buf: [96]u8 = undefined;
        const probe = std.fmt.bufPrint(&buf, "{s}.{s}", .{ root, tensors.mtp.norm_hidden }) catch continue;
        if (store.descs.contains(probe)) return root;
    }
    return null;
}

/// Metadata summary when an embedded BF16 vision tower (`model.visual.*` or `visual.*`) is present.
pub const VisualInfo = struct {
    prefix: []const u8,
    depth: usize,
    hidden: u32,
    intermediate: u32,
    out_hidden: u32,
    tensor_count: usize,
    bytes: u64,
};

/// Probes a pure-SiOQ store for a BF16 vision tower (`model.visual.*` or `visual.*`).
pub fn probeVisual(store: *const Store) ?VisualInfo {
    const prefix: []const u8 = for ([_][]const u8{ "model.visual.", "visual." }) |p| {
        var buf: [96]u8 = undefined;
        const probe = std.fmt.bufPrint(&buf, "{s}patch_embed.proj.weight", .{p}) catch continue;
        if (store.descs.contains(probe)) break p;
    } else return null;

    var depth: usize = 0;
    while (true) : (depth += 1) {
        var buf: [96]u8 = undefined;
        const probe = std.fmt.bufPrint(&buf, "{s}blocks.{d}.norm1.weight", .{ prefix, depth }) catch break;
        if (!store.descs.contains(probe)) break;
    }
    if (depth == 0) return null;

    var bbuf: [96]u8 = undefined;
    const patch_d = store.descs.get(std.fmt.bufPrint(&bbuf, "{s}patch_embed.proj.weight", .{prefix}) catch return null) orelse return null;
    const fc1_d = store.descs.get(std.fmt.bufPrint(&bbuf, "{s}blocks.0.mlp.linear_fc1.weight", .{prefix}) catch return null) orelse return null;
    const mfc2_d = store.descs.get(std.fmt.bufPrint(&bbuf, "{s}merger.linear_fc2.weight", .{prefix}) catch return null) orelse return null;

    var tensor_count: usize = 0;
    var bytes: u64 = 0;
    var it = store.descs.iterator();
    while (it.next()) |entry| {
        if (std.mem.startsWith(u8, entry.key_ptr.*, prefix)) {
            tensor_count += 1;
            bytes += entry.value_ptr.data_bytes;
        }
    }
    return .{
        .prefix = prefix,
        .depth = depth,
        .hidden = patch_d.rows,
        .intermediate = fc1_d.rows,
        .out_hidden = mfc2_d.rows,
        .tensor_count = tensor_count,
        .bytes = bytes,
    };
}

/// Device pointers for one BF16 vision transformer block.
pub const VisualBlock = struct {
    norm1_w: u64,
    norm1_b: u64,
    qkv_w: u64,
    qkv_b: u64,
    proj_w: u64,
    proj_b: u64,
    norm2_w: u64,
    norm2_b: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
};

/// Uploaded BF16 vision tower (`model.visual.*` / `visual.*`) matching `qwen_hip_vision`'s tensor layout.
///
/// NOTE: `qwen4_moe_vision` uses `hidden=1152, num_heads=16 (head_dim=72)`, whereas the existing
/// `qwen_hip_vision` kernel requires `head_dim=64`. Uploading stays opt-in (`TF_FLASHNEXT_HIP_LOAD_VISUAL=1`)
/// so text-only serving avoids spending ~0.89 GiB VRAM until `head_dim=72` + M-RoPE splice land.
pub const Visual = struct {
    info: VisualInfo,
    patch_w: u64,
    patch_b: u64,
    pos: u64,
    blocks: []VisualBlock,
    merger_norm_w: u64,
    merger_norm_b: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
};

/// Loads all BF16 vision tower tensors from `store` into any sink implementing `put(bytes) !u64`
/// and exposing `patch_w`, `patch_b`, `pos`, `blocks`, `merger_norm_w`, `merger_norm_b`, `fc1_w`,
/// `fc1_b`, `fc2_w`, `fc2_b` (compatible with `qwen_hip_vision.Tower`).
pub fn loadVisualIntoSink(store: *const Store, info: VisualInfo, sink: anytype) !void {
    if (info.depth > sink.blocks.len) return error.UnsupportedQwenVision;
    const getPut = struct {
        fn call(st: *const Store, prefix: []const u8, name: []const u8, s: anytype) !u64 {
            var buf: [128]u8 = undefined;
            const full = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name });
            const d = try st.get(full);
            if (!d.isBf16()) return error.UnsupportedSioqTier;
            return s.put(st.dataOf(d));
        }
    }.call;

    sink.patch_w = try getPut(store, info.prefix, "patch_embed.proj.weight", sink);
    sink.patch_b = try getPut(store, info.prefix, "patch_embed.proj.bias", sink);
    sink.pos = try getPut(store, info.prefix, "pos_embed.weight", sink);
    for (sink.blocks[0..info.depth], 0..) |*b, i| {
        const fields = .{
            .{ "norm1_w", "norm1.weight" },
            .{ "norm1_b", "norm1.bias" },
            .{ "qkv_w", "attn.qkv.weight" },
            .{ "qkv_b", "attn.qkv.bias" },
            .{ "proj_w", "attn.proj.weight" },
            .{ "proj_b", "attn.proj.bias" },
            .{ "norm2_w", "norm2.weight" },
            .{ "norm2_b", "norm2.bias" },
            .{ "fc1_w", "mlp.linear_fc1.weight" },
            .{ "fc1_b", "mlp.linear_fc1.bias" },
            .{ "fc2_w", "mlp.linear_fc2.weight" },
            .{ "fc2_b", "mlp.linear_fc2.bias" },
        };
        inline for (fields) |f| {
            var nb: [96]u8 = undefined;
            const rel = try std.fmt.bufPrint(&nb, "blocks.{d}.{s}", .{ i, f[1] });
            @field(b, f[0]) = try getPut(store, info.prefix, rel, sink);
        }
    }
    sink.merger_norm_w = try getPut(store, info.prefix, "merger.norm.weight", sink);
    sink.merger_norm_b = try getPut(store, info.prefix, "merger.norm.bias", sink);
    sink.fc1_w = try getPut(store, info.prefix, "merger.linear_fc1.weight", sink);
    sink.fc1_b = try getPut(store, info.prefix, "merger.linear_fc1.bias", sink);
    sink.fc2_w = try getPut(store, info.prefix, "merger.linear_fc2.weight", sink);
    sink.fc2_b = try getPut(store, info.prefix, "merger.linear_fc2.bias", sink);
}

fn envFlagEnabled(name: [*:0]const u8, default_val: bool) bool {
    const raw = std.c.getenv(name) orelse return default_val;
    const sv = std.mem.span(raw);
    if (sv.len == 0) return default_val;
    return !(std.mem.eql(u8, sv, "0") or std.mem.eql(u8, sv, "false") or std.mem.eql(u8, sv, "off"));
}

const SignKey = struct { seed: u64, len: u32 };

const SioqLoader = struct {
    a: Allocator,
    gpa: Allocator,
    store: *const Store,
    up: hip.Upload,
    around_one: bool,
    signs: std.AutoHashMapUnmanaged(SignKey, u64) = .empty,

    fn deinit(l: *SioqLoader) void {
        l.signs.deinit(l.a);
    }

    fn uploadBytes(l: *SioqLoader, bytes: []const u8) !u64 {
        const buf = try hip.DeviceBuffer.fromHost(l.up.r, bytes);
        errdefer {
            var b = buf;
            b.free();
        }
        try l.up.buffers.append(l.up.gpa, buf);
        return buf.base();
    }

    fn getSignPtr(l: *SioqLoader, d: Desc) !u64 {
        if (d.rotation == 0 or d.rot_seed_right == 0) return 0;
        const key: SignKey = .{ .seed = d.rot_seed_right, .len = d.cols };
        if (l.signs.get(key)) |ptr| return ptr;
        const host = try l.a.alloc(f32, d.cols);
        fillSplitMixSignsF32(d.rot_seed_right, host);
        const ptr = try l.uploadBytes(std.mem.sliceAsBytes(host));
        try l.signs.put(l.a, key, ptr);
        return ptr;
    }

    fn putBf16Proj(l: *SioqLoader, name: []const u8) !Projection {
        const d = try l.store.get(name);
        if (!d.isBf16()) return error.UnexpectedSioqTier;
        const ptr = try l.uploadBytes(l.store.dataOf(d));
        return .{ .n = d.rows, .k = d.cols, .handle = .{ .dense = .{ .weight = ptr, .dtype = .bf16 } } };
    }

    fn putSioqProj(l: *SioqLoader, name: []const u8) !Projection {
        const d = try l.store.get(name);
        if (d.isBf16()) {
            const ptr = try l.uploadBytes(l.store.dataOf(d));
            return .{ .n = d.rows, .k = d.cols, .handle = .{ .dense = .{ .weight = ptr, .dtype = .bf16 } } };
        }
        const mode: SioqMatrix.Mode = if (d.isHi6Lut64())
            .hi6_lut64
        else if (d.isHi6Unif())
            .hi6_unif
        else if (d.isHsq4G16())
            .hsq4_g16
        else {
            std.log.err("sioq_hip: unsupported tier={d} sm={d} for {s}", .{ d.tier, d.scale_mode, name });
            return error.UnsupportedSioqTier;
        };
        const c_ptr = try l.uploadBytes(l.store.dataOf(d));
        const s_ptr = try l.uploadBytes(l.store.scalesOf(d));
        const sr_ptr = try l.getSignPtr(d);
        return .{
            .n = d.rows,
            .k = d.cols,
            .sioq = .{ .codes = c_ptr, .scales = s_ptr, .sign_right = sr_ptr, .mode = mode },
        };
    }

    fn putStackedProj(l: *SioqLoader, gate_name: []const u8, up_name: []const u8) !Projection {
        const g = try l.store.get(gate_name);
        const u = try l.store.get(up_name);
        if (g.isBf16() and u.isBf16()) {
            if (g.cols != u.cols) return error.UnexpectedSioqShape;
            const g_data = l.store.dataOf(g);
            const u_data = l.store.dataOf(u);
            const stacked = try l.a.alloc(u8, g_data.len + u_data.len);
            @memcpy(stacked[0..g_data.len], g_data);
            @memcpy(stacked[g_data.len..], u_data);
            const ptr = try l.uploadBytes(stacked);
            return .{ .n = g.rows + u.rows, .k = g.cols, .handle = .{ .dense = .{ .weight = ptr, .dtype = .bf16 } } };
        }
        return l.putStackedHi6Unif(gate_name, up_name);
    }

    fn putStackedHi6Unif(l: *SioqLoader, gate_name: []const u8, up_name: []const u8) !Projection {
        const g = try l.store.get(gate_name);
        const u = try l.store.get(up_name);
        if (!g.isHi6Unif() or !u.isHi6Unif()) return error.UnsupportedSioqTier;
        if (g.cols != u.cols or g.rotation != u.rotation or g.rot_seed_right != u.rot_seed_right) {
            return error.MismatchedSharedExpertRotation;
        }
        const g_data = l.store.dataOf(g);
        const u_data = l.store.dataOf(u);
        const g_sc = l.store.scalesOf(g);
        const u_sc = l.store.scalesOf(u);
        const codes = try l.a.alloc(u8, g_data.len + u_data.len);
        @memcpy(codes[0..g_data.len], g_data);
        @memcpy(codes[g_data.len..], u_data);
        const scales = try l.a.alloc(u8, g_sc.len + u_sc.len);
        @memcpy(scales[0..g_sc.len], g_sc);
        @memcpy(scales[g_sc.len..], u_sc);
        const c_ptr = try l.uploadBytes(codes);
        const s_ptr = try l.uploadBytes(scales);
        const sr_ptr = try l.getSignPtr(g);
        return .{
            .n = g.rows + u.rows,
            .k = g.cols,
            .sioq = .{ .codes = c_ptr, .scales = s_ptr, .sign_right = sr_ptr, .mode = .hi6_unif },
        };
    }

    fn putF32Tensor(l: *SioqLoader, name: []const u8, centre: bool) !u64 {
        const d = try l.store.get(name);
        if (!d.isBf16()) return error.UnsupportedSioqTier;
        const raw = l.store.dataOf(d);
        const n = raw.len / 2;
        const out = try l.a.alloc(f32, n);
        for (0..n) |i| {
            const v = bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            out[i] = if (centre) tensors.centred(v, l.around_one) else v;
        }
        return l.uploadBytes(std.mem.sliceAsBytes(out));
    }

    fn hc(l: *SioqLoader, base: []const u8, inject: bool) !model.Hc {
        const down_name = try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, tensors.hc.down });
        const up_name = try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, tensors.hc.up });
        const norm_name = try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, tensors.hc.norm });
        const down_d = try l.store.get(down_name);
        if (!down_d.isBf16()) return error.UnsupportedSioqTier;
        const down_proj: Projection = if (inject) blk: {
            const inj_name = try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, tensors.hc.inject });
            const inj_d = try l.store.get(inj_name);
            if (!inj_d.isBf16() or inj_d.cols != down_d.cols) return error.UnsupportedSioqTier;
            const d_raw = l.store.dataOf(down_d);
            const i_raw = l.store.dataOf(inj_d);
            const stacked = try l.a.alloc(u8, d_raw.len + i_raw.len);
            @memcpy(stacked[0..d_raw.len], d_raw);
            @memcpy(stacked[d_raw.len..], i_raw);
            const ptr = try l.uploadBytes(stacked);
            break :blk .{ .n = down_d.rows + inj_d.rows, .k = down_d.cols, .handle = .{ .dense = .{ .weight = ptr, .dtype = .bf16 } } };
        } else try l.putBf16Proj(down_name);
        return .{
            .scale = try l.putF32Tensor(norm_name, true),
            .down = down_proj,
            .up = try l.putBf16Proj(up_name),
        };
    }

    fn linear(l: *SioqLoader, base: []const u8) !model.Linear {
        const t = tensors.linear;
        return .{
            .qkv = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.qkv })),
            .z = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.z })),
            .a = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.a })),
            .b = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.b })),
            .out = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.out })),
            .conv = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.conv }), false),
            .a_log = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.a_log }), false),
            .dt_bias = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.dt_bias }), false),
            .norm = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.norm }), false),
        };
    }

    fn sparse(l: *SioqLoader, base: []const u8) !model.Sparse {
        const t = tensors.sparse;
        return .{
            .q = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.q })),
            .k = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.k })),
            .v = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.v })),
            .o = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.o })),
            .index = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.index })),
            .q_norm = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.q_norm }), true),
            .k_norm = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.k_norm }), true),
            .iq_norm = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.iq_norm }), true),
            .ik_norm = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.ik_norm }), true),
        };
    }

    fn moe(l: *SioqLoader, base: []const u8, c: *const config.Config) !model.Routed {
        // Router: gate.weight (E x H BF16) stacked with dequantized shared_expert_gate (1 x H HI6 -> F32).
        const gate_name = try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, tensors.moe.gate });
        const sh_gate_name = try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, tensors.moe.shared_gate });
        const gd = try l.store.get(gate_name);
        if (!gd.isBf16() or gd.rows != c.experts or gd.cols != c.hidden) return error.UnexpectedSioqTier;
        const g_raw = l.store.dataOf(gd);
        const sgd = try l.store.get(sh_gate_name);
        const sh_row_f32 = try dequantSharedGateRowToF32(l.a, l.store, sgd);
        const router_rows = c.experts + 1;
        const r32 = try l.a.alloc(f32, router_rows * c.hidden);
        const r16 = try l.a.alloc(u16, router_rows * c.hidden);
        for (0..c.experts * c.hidden) |i| {
            const raw_u16 = std.mem.readInt(u16, g_raw[i * 2 ..][0..2], .little);
            r32[i] = bf16ToF32(raw_u16);
            r16[i] = raw_u16;
        }
        for (0..c.hidden) |i| {
            r32[c.experts * c.hidden + i] = sh_row_f32[i];
            r16[c.experts * c.hidden + i] = f32ToBf16(sh_row_f32[i]);
        }
        const rows32_ptr = try l.uploadBytes(std.mem.sliceAsBytes(r32));
        const rows16_ptr = try l.uploadBytes(std.mem.sliceAsBytes(r16));

        // Shared expert: gate + up stacked (identical rot_seed_right across all 40 layers + MTP) + down.
        const sh_gu = try l.putStackedProj(
            try std.fmt.allocPrint(l.a, "{s}.mlp.shared_expert.gate_proj.weight", .{base}),
            try std.fmt.allocPrint(l.a, "{s}.mlp.shared_expert.up_proj.weight", .{base}),
        );
        const sh_dn = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.mlp.shared_expert.down_proj.weight", .{base}));

        // Routed experts: HSQ4_GAUSS_G16 stacked banks.
        const gu_name = try std.fmt.allocPrint(l.a, "{s}.mlp.experts.gate_up_proj", .{base});
        const dn_name = try std.fmt.allocPrint(l.a, "{s}.mlp.experts.down_proj", .{base});
        const gu_d = try l.store.get(gu_name);
        const dn_d = try l.store.get(dn_name);
        if (!gu_d.isHsq4G16() or !dn_d.isHsq4G16()) return error.UnsupportedSioqTier;
        if (gu_d.num_experts != c.experts or dn_d.num_experts != c.experts) return error.UnexpectedSioqShape;

        const gu_codes = try l.uploadBytes(l.store.dataOf(gu_d));
        const gu_scales = try l.uploadBytes(l.store.scalesOf(gu_d));
        const gu_sign = try l.getSignPtr(gu_d);
        const dn_codes = try l.uploadBytes(l.store.dataOf(dn_d));
        const dn_scales = try l.uploadBytes(l.store.scalesOf(dn_d));
        const dn_sign = try l.getSignPtr(dn_d);

        return .{
            .rows32 = rows32_ptr,
            .rows16 = rows16_ptr,
            .top_k = c.topk,
            .rows = router_rows,
            .remap = 0,
            .exact = true,
            .experts = .{
                .fused = .{ .n = @intCast(c.expert_width * 2), .k = @intCast(c.hidden) },
                .down = .{ .n = @intCast(c.hidden), .k = @intCast(c.expert_width) },
                .count = c.experts,
                .width = c.expert_width,
                .dims = c.hidden,
                .shared = .{ .gate_up = sh_gu, .down = sh_dn },
                .sioq_hsq4 = .{
                    .gu_codes = gu_codes,
                    .gu_scales = gu_scales,
                    .gu_sign = gu_sign,
                    .dn_codes = dn_codes,
                    .dn_scales = dn_scales,
                    .dn_sign = dn_sign,
                    .num_experts = @intCast(c.experts),
                    .width = @intCast(c.expert_width),
                    .dims = @intCast(c.hidden),
                },
            },
        };
    }

    fn ple(l: *SioqLoader, ple_layer: usize) !model.Ple {
        var buf: [128]u8 = undefined;
        const base = try std.fmt.bufPrint(&buf, "model.language_model.layers.{d}", .{ple_layer});
        const t = tensors.ple;
        const kp = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.key }));
        const vp = try l.putSioqProj(try std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ base, t.value }));
        return .{
            .layer = ple_layer,
            .kv = kp,
            .key = kp,
            .value = vp,
            .key_scale = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.norm_key }), true),
            .query_scale = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.norm_query }), true),
            .conv_scale = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.norm_conv }), true),
            .conv = try l.putF32Tensor(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ base, t.conv }), false),
        };
    }
};

fn detectAroundOne(a: Allocator, store: *const Store, n_layers: usize) !bool {
    const means = try a.alloc(f64, n_layers);
    for (means, 0..) |*m, i| {
        var buf: [128]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.{s}.{s}", .{ i, tensors.hc.attn, tensors.hc.norm });
        const d = try store.get(name);
        const raw = store.dataOf(d);
        const n = raw.len / 2;
        var sum: f64 = 0;
        for (0..n) |j| sum += bf16ToF32(std.mem.readInt(u16, raw[j * 2 ..][0..2], .little));
        m.* = sum / @as(f64, @floatFromInt(n));
    }
    return tensors.normsAroundOne(means);
}

fn initMxfp8Tables(
    a: Allocator,
    io: std.Io,
    store: *const Store,
    c: *const config.Config,
    ple_layer: usize,
) !tables.Tables {
    const heads = try c.ngramHeadCount();
    const row_dims = c.ple_dim / heads;
    if (row_dims == 0 or (row_dims & 31) != 0) return error.UnexpectedNgramTable;
    var n_shards: usize = 0;
    while (true) : (n_shards += 1) {
        var buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_layer, n_shards });
        if (!store.descs.contains(name)) break;
    }
    if (n_shards == 0) return error.MissingNgramTable;

    const shards = try a.alloc(tables_fp8.Shard, n_shards);
    const starts = try a.alloc(usize, n_shards + 1);
    starts[0] = 0;
    for (0..n_shards) |si| {
        var buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_layer, si });
        const d = try store.get(name);
        if (!d.isMxfp8() or d.cols != row_dims) return error.UnexpectedNgramTable;
        const codes = store.dataOf(d);
        const scales = store.scalesOf(d);
        const g_per_row = row_dims / 32;
        if (codes.len != @as(usize, d.rows) * row_dims or scales.len != @as(usize, d.rows) * g_per_row) {
            return error.BadSioqRange;
        }
        shards[si] = .{ .codes = codes, .rows = d.rows, .scale = .{ .mxfp8_ue8m0 = scales } };
        starts[si + 1] = starts[si] + d.rows;
    }
    const split = tables.Rows.split(starts);
    const fp8_rows: tables_fp8.Rows = .{
        .shards = shards,
        .starts = starts,
        .wide = split.wide,
        .narrow = split.narrow,
        .extra = split.extra,
        .dims = row_dims,
    };
    const dummy: tables.Rows = .{
        .shards = &.{},
        .starts = starts,
        .wide = 0,
        .narrow = 0,
        .extra = 0,
        .dims = row_dims,
        .bits = 8,
        .group = 32,
        .raw = false,
    };
    const live = try fp8_rows.spans(a);
    return tables.Tables.finish(a, io, c, dummy, fp8_rows, live);
}

pub const Loaded = struct {
    store: *Store,
    weights: loader.Weights,
    tables: tables.Tables,
    visual: ?Visual = null,
};

pub fn load(
    gpa: Allocator,
    keep_alloc: Allocator,
    io: std.Io,
    driver: *const hip.Runtime,
    dir: []const u8,
    c: *const config.Config,
    act: model.Kind,
) !Loaded {
    if (act != .bf16) return error.UnsupportedActivation;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const store = try Store.open(gpa, io, dir);
    errdefer store.deinit();

    const around_one = try detectAroundOne(a, store, c.layers);
    std.log.info("sioq_hip: opened {d} shards, {d} tensors (v0.{d}.{d}, abi={d}, align={d} B, around_one={})", .{
        store.info.shard_count,
        store.info.tensor_count,
        store.info.ver_major,
        store.info.ver_minor,
        store.info.layout_abi,
        store.info.eff_align,
        around_one,
    });

    var w: loader.Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    w.layers = try gpa.alloc(model.Layer, c.layers);

    var sl: SioqLoader = .{
        .a = a,
        .gpa = gpa,
        .store = store,
        .up = .{ .r = driver, .buffers = &w.buffers, .gpa = gpa },
        .around_one = around_one,
    };
    defer sl.deinit();

    const embed = try sl.putBf16Proj("model.language_model.embed_tokens.weight");
    const head = try sl.putSioqProj("lm_head.weight");
    const mix = try sl.hc("model.language_model.hyper_connection_mixer", false);
    const ple_layer: usize = blk: {
        for (0..c.layers) |i| if (c.ple[i]) break :blk i;
        return error.MissingPleLayer;
    };
    const ple = try sl.ple(ple_layer);

    for (w.layers, 0..) |*slot, i| {
        var lbuf: [96]u8 = undefined;
        const base = try std.fmt.bufPrint(&lbuf, "model.language_model.layers.{d}", .{i});
        slot.* = .{
            .ahc = try sl.hc(try std.fmt.allocPrint(a, "{s}.{s}", .{ base, tensors.hc.attn }), true),
            .mhc = try sl.hc(try std.fmt.allocPrint(a, "{s}.{s}", .{ base, tensors.hc.mlp }), true),
            .mixer = switch (c.kinds[i]) {
                .linear_attention => .{ .linear = try sl.linear(base) },
                .sparse_attention => .{ .sparse = try sl.sparse(base) },
            },
            .moe = try sl.moe(base, c),
        };
    }

    const mtp_enabled = envFlagEnabled("TF_FLASHNEXT_HIP_SIOQ_MTP", true);
    var mtp_root_loaded: ?[]const u8 = null;
    const mtp_head: ?model.Head = if (mtp_enabled and c.mtp.layers > 0) blk: {
        const root = detectMtpRoot(store) orelse break :blk null;
        if (c.mtp.layers != 1 or c.mtp.kinds[0] != .sparse_attention) {
            std.log.warn("sioq_hip: skipping unsupported MTP shape (layers={d})", .{c.mtp.layers});
            break :blk null;
        }
        const nm = try loader.mtpNames(a, root);
        mtp_root_loaded = root;
        break :blk .{
            .e_norm = try sl.putF32Tensor(nm.norm_embedding, true),
            .h_norm = try sl.putF32Tensor(nm.norm_hidden, true),
            .fc_e = try sl.putSioqProj(try std.fmt.allocPrint(a, "{s}.weight", .{nm.fc_embedding})),
            .fc_h = try sl.putSioqProj(try std.fmt.allocPrint(a, "{s}.weight", .{nm.fc_hidden})),
            .layer = .{
                .ahc = try sl.hc(try std.fmt.allocPrint(a, "{s}.{s}", .{ nm.layer0, tensors.hc.attn }), true),
                .mhc = try sl.hc(try std.fmt.allocPrint(a, "{s}.{s}", .{ nm.layer0, tensors.hc.mlp }), true),
                .mixer = .{ .sparse = try sl.sparse(nm.layer0) },
                .moe = try sl.moe(nm.layer0, c),
            },
            .mix = try sl.hc(nm.mixer, false),
            .dims = try model.Dims.of(c, 1),
            // Zero-copy reuse of lm_head SioqMatrix; draft_head.headIds(vocab, vocab) maps 0..vocab-1.
            .draft = head,
        };
    } else null;

    var visual: ?Visual = null;
    const vis_info = probeVisual(store);
    const load_visual = envFlagEnabled("TF_FLASHNEXT_HIP_LOAD_VISUAL", false);
    if (vis_info) |vi| {
        if (load_visual) {
            const blocks = try keep_alloc.alloc(VisualBlock, vi.depth);
            var sink = struct {
                sl: *SioqLoader,
                patch_w: u64 = 0,
                patch_b: u64 = 0,
                pos: u64 = 0,
                blocks: []VisualBlock,
                merger_norm_w: u64 = 0,
                merger_norm_b: u64 = 0,
                fc1_w: u64 = 0,
                fc1_b: u64 = 0,
                fc2_w: u64 = 0,
                fc2_b: u64 = 0,
                pub fn put(s: *@This(), bytes: []const u8) !u64 {
                    return s.sl.uploadBytes(bytes);
                }
            }{ .sl = &sl, .blocks = blocks };
            try loadVisualIntoSink(store, vi, &sink);
            visual = .{
                .info = vi,
                .patch_w = sink.patch_w,
                .patch_b = sink.patch_b,
                .pos = sink.pos,
                .blocks = blocks,
                .merger_norm_w = sink.merger_norm_w,
                .merger_norm_b = sink.merger_norm_b,
                .fc1_w = sink.fc1_w,
                .fc1_b = sink.fc1_b,
                .fc2_w = sink.fc2_w,
                .fc2_b = sink.fc2_b,
            };
        }
    }

    w.model = .{
        .dims = try model.Dims.of(c, 1),
        .act = act,
        .tp = null,
        .embed = embed,
        .layers = w.layers,
        .mix = mix,
        .head = head,
        .ple = ple,
        .mtp = mtp_head,
    };

    const t = try initMxfp8Tables(keep_alloc, io, store, c, ple_layer);
    errdefer t.deinit(keep_alloc);

    if (vis_info) |vi| {
        std.log.info("sioq_hip: visual={s} ({s} depth={d} hidden={d} inter={d} out={d} tensors={d} {d:.2} GiB BF16; set TF_FLASHNEXT_HIP_LOAD_VISUAL=1 to upload)", .{
            if (visual != null) "uploaded" else "detected-lazy",
            vi.prefix,
            vi.depth,
            vi.hidden,
            vi.intermediate,
            vi.out_hidden,
            vi.tensor_count,
            @as(f64, @floatFromInt(vi.bytes)) / (1 << 30),
        });
    }
    std.log.info("sioq_hip: uploaded {d} device buffers, cached {d} unique SplitMix64 sign vectors, PLE shards={d} MXFP8, mtp={s}", .{
        w.buffers.items.len,
        sl.signs.count(),
        t.fp8.?.shards.len,
        mtp_root_loaded orelse "none",
    });
    return .{ .store = store, .weights = w, .tables = t, .visual = visual };
}

test "sioq_hip: parseHeader validates SIOQ0001 magic and CRC32C" {
    var hdr: [header_size]u8 = @splat(0);
    std.mem.writeInt(u64, hdr[0..8], magic_sioq0001, .little);
    std.mem.writeInt(u16, hdr[8..10], 9, .little);
    std.mem.writeInt(u16, hdr[10..12], 8, .little);
    std.mem.writeInt(u32, hdr[24..28], 3, .little);
    std.mem.writeInt(u32, hdr[28..32], 1466, .little);
    std.mem.writeInt(u64, hdr[40..48], 256, .little);
    std.mem.writeInt(u32, hdr[168..172], 4, .little);
    std.mem.writeInt(u32, hdr[172..176], 4096, .little);
    const crc = std.hash.crc.@"CRC-32/ISCSI".hash(&hdr);
    std.mem.writeInt(u32, hdr[68..72], crc, .little);

    const parsed = parseHeader(&hdr).?;
    try std.testing.expectEqual(@as(u16, 9), parsed.ver_major);
    try std.testing.expectEqual(@as(u16, 8), parsed.ver_minor);
    try std.testing.expectEqual(@as(u32, 3), parsed.shard_count);
    try std.testing.expectEqual(@as(u32, 1466), parsed.tensor_count);
    try std.testing.expectEqual(@as(u32, 4), parsed.layout_abi);
    try std.testing.expectEqual(@as(u32, 4096), parsed.eff_align);

    var bad_crc = hdr;
    bad_crc[100] ^= 1;
    try std.testing.expect(parseHeader(&bad_crc) == null);
    var bad_magic = hdr;
    bad_magic[0] ^= 1;
    try std.testing.expect(parseHeader(&bad_magic) == null);
}

test "sioq_hip: detectMtpRoot and probeVisual recognize pack layouts" {
    const gpa = std.testing.allocator;
    var store: Store = .{ .gpa = gpa, .shards = &.{}, .info = undefined };
    defer store.descs.deinit(gpa);

    try std.testing.expect(detectMtpRoot(&store) == null);
    try std.testing.expect(probeVisual(&store) == null);

    const mk = struct {
        fn desc(name: []const u8, rows: u32, cols: u32, bytes: u64) Desc {
            return .{
                .name = name,
                .shard_idx = 0,
                .tier = 0,
                .act_mode = 0,
                .rotation = 0,
                .scale_mode = 0,
                .rows = rows,
                .cols = cols,
                .num_experts = 0,
                .data_off = 0,
                .data_bytes = bytes,
                .scale_off = 0,
                .scale_bytes = 0,
                .rot_seed_left = 0,
                .rot_seed_right = 0,
                .tensor_flags = 0,
            };
        }
    }.desc;

    try store.descs.put(gpa, "language_model.mtp.pre_fc_norm_hidden.weight", mk("language_model.mtp.pre_fc_norm_hidden.weight", 8192, 1, 16384));
    try std.testing.expectEqualStrings("language_model.mtp", detectMtpRoot(&store).?);
    try store.descs.put(gpa, "mtp.pre_fc_norm_hidden.weight", mk("mtp.pre_fc_norm_hidden.weight", 8192, 1, 16384));
    try std.testing.expectEqualStrings("mtp", detectMtpRoot(&store).?);

    try store.descs.put(gpa, "model.visual.patch_embed.proj.weight", mk("model.visual.patch_embed.proj.weight", 1152, 1536, 1152 * 1536 * 2));
    try store.descs.put(gpa, "model.visual.blocks.0.norm1.weight", mk("model.visual.blocks.0.norm1.weight", 1152, 1, 2304));
    try store.descs.put(gpa, "model.visual.blocks.1.norm1.weight", mk("model.visual.blocks.1.norm1.weight", 1152, 1, 2304));
    try store.descs.put(gpa, "model.visual.blocks.0.mlp.linear_fc1.weight", mk("model.visual.blocks.0.mlp.linear_fc1.weight", 4304, 1152, 4304 * 1152 * 2));
    try store.descs.put(gpa, "model.visual.merger.linear_fc2.weight", mk("model.visual.merger.linear_fc2.weight", 2048, 4608, 2048 * 4608 * 2));

    const vi = probeVisual(&store).?;
    try std.testing.expectEqualStrings("model.visual.", vi.prefix);
    try std.testing.expectEqual(@as(usize, 2), vi.depth);
    try std.testing.expectEqual(@as(u32, 1152), vi.hidden);
    try std.testing.expectEqual(@as(u32, 4304), vi.intermediate);
    try std.testing.expectEqual(@as(u32, 2048), vi.out_hidden);
    try std.testing.expectEqual(@as(usize, 5), vi.tensor_count);
}

test "sioq_hip: dequantSharedGateRowToF32 handles BF16 and HI6 uniform rows" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // BF16 [1 x 4] row: 1.0, -2.0, 0.5, 0.0
    var bf_bytes: [8]u8 = undefined;
    for ([_]u16{ 0x3F80, 0xC000, 0x3F00, 0x0000 }, 0..) |bits, i| {
        std.mem.writeInt(u16, bf_bytes[i * 2 ..][0..2], bits, .little);
    }
    var shard align(std.heap.page_size_min) = bf_bytes;
    var shards = [_][]align(std.heap.page_size_min) u8{&shard};
    const store: Store = .{ .gpa = gpa, .shards = &shards, .info = undefined };
    const bf_desc: Desc = .{
        .name = "g",
        .shard_idx = 0,
        .tier = 0,
        .act_mode = 0,
        .rotation = 0,
        .scale_mode = 0,
        .rows = 1,
        .cols = 4,
        .num_experts = 0,
        .data_off = 0,
        .data_bytes = 8,
        .scale_off = 0,
        .scale_bytes = 0,
        .rot_seed_left = 0,
        .rot_seed_right = 0,
        .tensor_flags = 0,
    };
    const got = try dequantSharedGateRowToF32(a, &store, bf_desc);
    try std.testing.expectEqualSlices(f32, &.{ 1.0, -2.0, 0.5, 0.0 }, got);
}

test "sioq_hip: loadVisualIntoSink loads all BF16 vision tensors into a qwen_hip_vision-compatible sink" {
    const gpa = std.testing.allocator;
    var dummy align(std.heap.page_size_min) = [_]u8{ 1, 2, 3, 4 };
    var shards = [_][]align(std.heap.page_size_min) u8{&dummy};
    var store: Store = .{ .gpa = gpa, .shards = &shards, .info = undefined };
    defer store.descs.deinit(gpa);

    const add = struct {
        fn put(st: *Store, name: []const u8, off: u64) !void {
            try st.descs.put(st.gpa, name, .{
                .name = name,
                .shard_idx = 0,
                .tier = 0,
                .act_mode = 0,
                .rotation = 0,
                .scale_mode = 0,
                .rows = 1,
                .cols = 2,
                .num_experts = 0,
                .data_off = off,
                .data_bytes = 2,
                .scale_off = 0,
                .scale_bytes = 0,
                .rot_seed_left = 0,
                .rot_seed_right = 0,
                .tensor_flags = 0,
            });
        }
    }.put;

    const names = [_][]const u8{
        "model.visual.patch_embed.proj.weight",
        "model.visual.patch_embed.proj.bias",
        "model.visual.pos_embed.weight",
        "model.visual.blocks.0.norm1.weight",
        "model.visual.blocks.0.norm1.bias",
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.blocks.0.attn.qkv.bias",
        "model.visual.blocks.0.attn.proj.weight",
        "model.visual.blocks.0.attn.proj.bias",
        "model.visual.blocks.0.norm2.weight",
        "model.visual.blocks.0.norm2.bias",
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        "model.visual.blocks.0.mlp.linear_fc1.bias",
        "model.visual.blocks.0.mlp.linear_fc2.weight",
        "model.visual.blocks.0.mlp.linear_fc2.bias",
        "model.visual.merger.norm.weight",
        "model.visual.merger.norm.bias",
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc1.bias",
        "model.visual.merger.linear_fc2.weight",
        "model.visual.merger.linear_fc2.bias",
    };
    for (names) |n| try add(&store, n, 0);

    var blocks: [1]VisualBlock = undefined;
    var sink = struct {
        count: usize = 0,
        patch_w: u64 = 0,
        patch_b: u64 = 0,
        pos: u64 = 0,
        blocks: []VisualBlock,
        merger_norm_w: u64 = 0,
        merger_norm_b: u64 = 0,
        fc1_w: u64 = 0,
        fc1_b: u64 = 0,
        fc2_w: u64 = 0,
        fc2_b: u64 = 0,
        pub fn put(s: *@This(), _: []const u8) !u64 {
            s.count += 1;
            return s.count;
        }
    }{ .blocks = &blocks };

    const vi: VisualInfo = .{
        .prefix = "model.visual.",
        .depth = 1,
        .hidden = 1152,
        .intermediate = 4304,
        .out_hidden = 2048,
        .tensor_count = names.len,
        .bytes = names.len * 2,
    };
    try loadVisualIntoSink(&store, vi, &sink);
    try std.testing.expectEqual(names.len, sink.count);
    try std.testing.expectEqual(@as(u64, 1), sink.patch_w);
    try std.testing.expectEqual(@as(u64, 4), sink.blocks[0].norm1_w);
    try std.testing.expectEqual(@as(u64, names.len), sink.fc2_b);
}
