//! Pure-`SIOQ0001 v0.9.x` multi-shard zero-copy reader for Qwen4 (`model-*.sioq`, no `*.safetensors`).
//!
//! Serves unprotected `native_bf16`/`native_fp16`/`native_fp32` (plus raw `i64` PLE metadata) directly
//! from read-only shard `mmap`s with zero copies. Quantized SiOQ dense/head tensors are indexed as
//! shape-checked virtual header entries so `weights.admitLayoutK` admits the full model manifest while
//! `get()` fails closed with `error.SioqQuantizedTensor` if called directly (Metal replaces them via
//! `metal_sioq_hi.Index`). Optional `model.visual.*`, `mtp.*`, `.mlp.experts.*`, and `aux_blob`
//! descriptors are cleanly skipped for text-only / non-MTP decoding.
//!
//! When `c.ple_count > 0` and the `.sioq` container omits `*.ple_embedding.ngram_embedding.shard_*`
//! tables, an external PLE source may be supplied via `--ple-dir <dir>` or `TF_QWEN4_PLE_DIR`.

const std = @import("std");
const builtin = @import("builtin");
const st = @import("core").safetensors;
const checkpoint = @import("core").checkpoint;
const sioq_fmt = @import("core").sioq_loader;
const cfg = @import("config.zig");

const Crc32c = std.hash.crc.@"CRC-32/ISCSI";

pub const shard0_filename = "model-00000.sioq";
pub const index_filename = "model.sioq.index.json";
pub const sioq_magic: u64 = sioq_fmt.MAGIC_V9; // "SIOQ0001" LE
pub const max_shards: u32 = @intCast(sioq_fmt.MAX_SHARDS);
pub const header_size: usize = 256;
pub const desc_size: usize = 256;

comptime {
    if (@sizeOf(sioq_fmt.FileHeader) != header_size) @compileError("sioq FileHeader size mismatch");
    if (@sizeOf(sioq_fmt.TensorDesc) != desc_size) @compileError("sioq TensorDesc size mismatch");
    if (@offsetOf(sioq_fmt.FileHeader, "profile") != 16) @compileError("profile offset");
    if (@offsetOf(sioq_fmt.FileHeader, "shard_index") != 20) @compileError("shard_index offset");
    if (@offsetOf(sioq_fmt.FileHeader, "shard_count") != 24) @compileError("shard_count offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tensor_count") != 28) @compileError("tensor_count offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tensor_table_offset") != 40) @compileError("tensor_table_offset offset");
    if (@offsetOf(sioq_fmt.FileHeader, "payload_offset") != 48) @compileError("payload_offset offset");
    if (@offsetOf(sioq_fmt.FileHeader, "payload_bytes") != 56) @compileError("payload_bytes offset");
    if (@offsetOf(sioq_fmt.FileHeader, "flags") != 64) @compileError("flags offset");
    if (@offsetOf(sioq_fmt.FileHeader, "header_crc32") != 68) @compileError("header_crc32 offset");
    if (@offsetOf(sioq_fmt.FileHeader, "weights_sha256") != 104) @compileError("weights_sha256 offset");
    if (@offsetOf(sioq_fmt.FileHeader, "drafter_target_sha256") != 136) @compileError("drafter_target_sha256 offset");
    if (@offsetOf(sioq_fmt.FileHeader, "layout_abi") != 168) @compileError("layout_abi offset");
    if (@offsetOf(sioq_fmt.FileHeader, "payload_align_bytes") != 172) @compileError("payload_align_bytes offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tile_m") != 176) @compileError("tile_m offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tile_n") != 178) @compileError("tile_n offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tile_k") != 180) @compileError("tile_k offset");
    if (@offsetOf(sioq_fmt.FileHeader, "abi_flags") != 182) @compileError("abi_flags offset");
}

const tier_native_bf16: u32 = 0;
const tier_native_fp16: u32 = 1;
const tier_native_fp32: u32 = 2;
const tier_aux_blob: u32 = 25;
const aux_ple_subtype: u8 = 2; // SIOQ_AUX_SUBTYPE_PLE_TABLE
const ple_enc_nf4_row: u8 = 2; // SIOQ_PLE_ENC_NF4_ROW
const aux_meta_subtype: u8 = 0x10;
const sioq_meta_name = "__sioq_tensor_meta__";

pub const ple_table_marker = ".ple.ple_embedding.ngram_embedding.";
pub const missing_ple_msg =
    "pure-SiOQ pack excludes PLE ngram_embedding shards; pass --ple-dir <dir> (or set TF_QWEN4_PLE_DIR) pointing to a checkpoint or SIOQPLE1 directory";

pub const ShardMap = struct {
    bytes: [*]align(std.heap.page_size_min) const u8,
    size: usize,

    pub fn slice(self: ShardMap) []const u8 {
        return self.bytes[0..self.size];
    }

    pub fn deinit(self: *ShardMap) void {
        if (self.size > 0) std.posix.munmap(self.bytes[0..self.size]);
        self.* = .{ .bytes = undefined, .size = 0 };
    }
};

pub const Entry = struct {
    shard_idx: u32,
    tier: u32,
    dtype: st.DType,
    rank: u8,
    shape: [st.max_rank]usize,
    data_off: usize,
    data_bytes: usize,
    scale_off: usize = 0,
    scale_bytes: usize = 0,
    scale_mode: u32 = 0,
    desc_idx: u32 = 0,
    quantized: bool,
    external_ple: bool,
};

pub const HeaderInfo = struct {
    ver_major: u16,
    ver_minor: u16,
    profile: u32 = 0,
    shard_index: u32,
    shard_count: u32,
    tensor_count: u32,
    table_off: u64,
    payload_off: u64,
    payload_bytes: u64,
    flags: u32 = 0,
    weights_sha256: [32]u8 = @splat(0),
    drafter_target_sha256: [32]u8 = @splat(0),
    layout_abi: u32,
    eff_align: u32,
    tile_m: u16 = 0,
    tile_n: u16 = 0,
    tile_k: u16 = 0,
    abi_flags: u16 = 0,
    file_size: u64,
};

pub fn shardPath(buf: []u8, dir: []const u8, idx: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/model-{d:0>5}.sioq", .{ dir, idx });
}

fn readU16(buf: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, buf[off..][0..2], .little);
}

fn readU32(buf: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, buf[off..][0..4], .little);
}

fn readU64(buf: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, buf[off..][0..8], .little);
}

fn descName(desc: []const u8) []const u8 {
    const raw = desc[0..128];
    const end = std.mem.indexOfScalar(u8, raw, 0) orelse raw.len;
    return raw[0..end];
}

pub fn readAndValidateHeader(io: std.Io, path: []const u8, expect_idx: u32) !HeaderInfo {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const fsize = try f.length(io);
    if (fsize < header_size) return error.BadSioqHeader;
    var hdr: [header_size]u8 = undefined;
    if ((try f.readPositionalAll(io, &hdr, 0)) != header_size) return error.BadSioqHeader;

    if (readU64(&hdr, 0) != sioq_magic) return error.BadSioqHeader;
    const ver_major = readU16(&hdr, 8);
    const ver_minor = readU16(&hdr, 10);
    if (ver_major < 6 or ver_major > 9) return error.UnsupportedSioqVersion;
    if (readU32(&hdr, 12) != header_size) return error.BadSioqHeader;

    var copy = hdr;
    @memset(copy[68..72], 0);
    if (Crc32c.hash(&copy) != readU32(&hdr, 68)) return error.BadSioqHeader;

    const profile = readU32(&hdr, 16);
    const shard_index = readU32(&hdr, 20);
    const shard_count = readU32(&hdr, 24);
    const tensor_count = readU32(&hdr, 28);
    const table_off = readU64(&hdr, 40);
    const payload_off = readU64(&hdr, 48);
    const payload_bytes = readU64(&hdr, 56);
    const flags = readU32(&hdr, 64);
    var weights_sha256: [32]u8 = undefined;
    @memcpy(&weights_sha256, hdr[104..136]);
    var drafter_target_sha256: [32]u8 = undefined;
    @memcpy(&drafter_target_sha256, hdr[136..168]);
    const layout_abi = readU32(&hdr, 168);
    const align_raw = readU32(&hdr, 172);
    const tile_m = readU16(&hdr, 176);
    const tile_n = readU16(&hdr, 178);
    const tile_k = readU16(&hdr, 180);
    const abi_flags = readU16(&hdr, 182);
    const eff_align: u32 = if (align_raw != 0) align_raw else if (layout_abi <= 2) 16384 else 4096;

    if (shard_count == 0 or shard_count > max_shards or shard_index != expect_idx) return error.BadSioqHeader;
    if (eff_align != 64 and eff_align != 4096 and eff_align != 16384) return error.BadSioqHeader;
    const table_bytes = std.math.mul(u64, tensor_count, desc_size) catch return error.BadSioqHeader;
    if (tensor_count > 0 and (table_off < header_size or table_off > fsize or table_bytes > fsize - table_off)) return error.BadSioqHeader;
    if (payload_off < header_size or payload_off > fsize or payload_bytes > fsize - payload_off) return error.BadSioqHeader;

    return .{
        .ver_major = ver_major,
        .ver_minor = ver_minor,
        .profile = profile,
        .shard_index = shard_index,
        .shard_count = shard_count,
        .tensor_count = tensor_count,
        .table_off = table_off,
        .payload_off = payload_off,
        .payload_bytes = payload_bytes,
        .flags = flags,
        .weights_sha256 = weights_sha256,
        .drafter_target_sha256 = drafter_target_sha256,
        .layout_abi = layout_abi,
        .eff_align = eff_align,
        .tile_m = tile_m,
        .tile_n = tile_n,
        .tile_k = tile_k,
        .abi_flags = abi_flags,
        .file_size = fsize,
    };
}

fn dirHasSafetensors(io: std.Io, dir: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch return false) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (std.mem.endsWith(u8, e.name, ".safetensors") or
            std.mem.eql(u8, e.name, "model.safetensors.index.json"))
        {
            return true;
        }
    }
    return false;
}

fn hasMetaAuxBlob(io: std.Io, path0: []const u8, h0: HeaderInfo) bool {
    const f = std.Io.Dir.cwd().openFile(io, path0, .{}) catch return false;
    defer f.close(io);
    var desc: [desc_size]u8 = undefined;
    for (0..h0.tensor_count) |i| {
        const off = h0.table_off + i * desc_size;
        if ((f.readPositionalAll(io, &desc, off) catch return false) != desc_size) return false;
        const tier = readU32(&desc, 132);
        const aux_subtype = desc[248];
        if (tier == tier_aux_blob and aux_subtype == aux_meta_subtype and
            std.mem.eql(u8, descName(&desc), sioq_meta_name))
        {
            return true;
        }
    }
    return false;
}

/// Returns true iff `dir` is a pure raw `SIOQ0001` pack (`model-00000.sioq` present, valid header,
/// no `__sioq_tensor_meta__` AUX_BLOB, and no `*.safetensors` / `model.safetensors.index.json`).
pub fn hasPureSioq(io: std.Io, dir: []const u8) bool {
    if (dirHasSafetensors(io, dir)) return false;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const p0 = shardPath(&path_buf, dir, 0) catch return false;
    const h0 = readAndValidateHeader(io, p0, 0) catch return false;
    if (hasMetaAuxBlob(io, p0, h0)) return false;
    return true;
}

fn mmapReadOnly(io: std.Io, path: []const u8, size: usize) !ShardMap {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const ptr = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
    return .{ .bytes = ptr.ptr, .size = size };
}

fn isInt64MetaName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".layer_multipliers") or
        std.mem.endsWith(u8, name, ".ngram_heads_vocab_sizes") or
        std.mem.endsWith(u8, name, ".ngram_heads_offsets") or
        std.mem.endsWith(u8, name, ".head_vocab_sizes") or
        std.mem.endsWith(u8, name, ".head_offsets");
}

fn shouldSkipName(name: []const u8) bool {
    if (std.mem.eql(u8, name, sioq_meta_name)) return true;
    if (std.mem.startsWith(u8, name, "model.visual.")) return true;
    if (std.mem.startsWith(u8, name, "mtp.")) return true;
    if (std.mem.indexOf(u8, name, ".mlp.experts.") != null) return true;
    return false;
}

const ShapeInfo = struct { rank: u8, shape: [st.max_rank]usize };
fn inferShape(name: []const u8, rows: usize, cols: usize) ShapeInfo {
    if (std.mem.endsWith(u8, name, ".shared_expert_gate.weight")) return .{ .rank = 2, .shape = .{ rows, cols, 1, 1, 1 } };
    if (rows == 1) return .{ .rank = 1, .shape = .{ cols, 1, 1, 1, 1 } };
    if (std.mem.endsWith(u8, name, ".conv1d.weight")) return .{ .rank = 3, .shape = .{ rows, 1, cols, 1, 1 } };
    return .{ .rank = 2, .shape = .{ rows, cols, 1, 1, 1 } };
}

fn validateIndexJsonIfPresent(a: std.mem.Allocator, io: std.Io, dir: []const u8, shard_count: u32, p: *cfg.Problem) !void {
    const idx_path = try std.fs.path.join(a, &.{ dir, index_filename });
    defer a.free(idx_path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(1 << 26)) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer a.free(text);
    const parsed = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch return p.reject(index_filename);
    defer parsed.deinit();
    if (parsed.value != .object) return p.reject(index_filename);
    const wm = parsed.value.object.get("weight_map") orelse return p.reject(index_filename);
    if (wm != .object) return p.reject(index_filename);
    var it = wm.object.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .string) return p.reject(index_filename);
        const file = kv.value_ptr.string;
        if (!std.mem.startsWith(u8, file, "model-") or !std.mem.endsWith(u8, file, ".sioq")) {
            return p.reject(file);
        }
        const num_s = file["model-".len .. file.len - ".sioq".len];
        const idx = std.fmt.parseInt(u32, num_s, 10) catch return p.reject(file);
        if (idx >= shard_count) return p.reject(file);
    }
}

pub fn resolvePleDir(explicit: ?[]const u8) ?[]const u8 {
    if (explicit) |d| {
        if (d.len > 0) return d;
    }
    const env = (@import("sys").environment.Process{}).get("TF_QWEN4_PLE_DIR") orelse return null;
    return if (env.len > 0) env else null;
}

pub const Store = struct {
    a: std.mem.Allocator,
    shards: []ShardMap,
    entries: std.StringHashMapUnmanaged(Entry) = .empty,
    owned_keys: std.ArrayList([]u8) = .empty,
    ple_checkpoint: ?checkpoint.Checkpoint = null,
    header_info: HeaderInfo,
    shard_count: u32,
    total_bytes: u64,

    pub fn tableSlice(self: *const Store) []const u8 {
        const raw0 = self.shards[0].slice();
        const off: usize = @intCast(self.header_info.table_off);
        const len: usize = @as(usize, self.header_info.tensor_count) * desc_size;
        return raw0[off..][0..len];
    }

    pub fn descAt(self: *const Store, idx: usize) []const u8 {
        return self.tableSlice()[idx * desc_size ..][0..desc_size];
    }

    pub fn shardSlice(self: *const Store, idx: u32) ![]const u8 {
        if (idx >= self.shard_count) return error.BadSioqShardIndex;
        return self.shards[idx].slice();
    }

    /// 1-based descriptor-table index (`desc_idx + 1`) for a quantized tensor, or null if missing/native.
    pub fn quantDescId(self: *const Store, name: []const u8) ?u32 {
        const e = self.entries.get(name) orelse return null;
        if (!e.quantized) return null;
        return e.desc_idx + 1;
    }

    pub fn open(
        a: std.mem.Allocator,
        io: std.Io,
        dir: []const u8,
        c: *const cfg.Config,
        ple_dir_opt: ?[]const u8,
        header: *st.Header,
        p: *cfg.Problem,
    ) !Store {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const p0 = shardPath(&path_buf, dir, 0) catch return p.reject(shard0_filename);
        const h0 = readAndValidateHeader(io, p0, 0) catch return p.reject(shard0_filename);
        if (hasMetaAuxBlob(io, p0, h0)) return p.reject(shard0_filename);
        try validateIndexJsonIfPresent(a, io, dir, h0.shard_count, p);

        const shards = try a.alloc(ShardMap, h0.shard_count);
        var mapped_count: usize = 0;
        errdefer {
            for (shards[0..mapped_count]) |*s| s.deinit();
            a.free(shards);
        }

        var total_bytes: u64 = 0;
        for (0..h0.shard_count) |si| {
            const sp = shardPath(&path_buf, dir, @intCast(si)) catch return p.reject(shard0_filename);
            const hi = if (si == 0) h0 else readAndValidateHeader(io, sp, @intCast(si)) catch return p.reject(shard0_filename);
            if (hi.shard_count != h0.shard_count) return p.reject(shard0_filename);
            const fsize_usize = std.math.cast(usize, hi.file_size) orelse return p.reject(shard0_filename);
            shards[si] = try mmapReadOnly(io, sp, fsize_usize);
            mapped_count += 1;
            total_bytes = try std.math.add(u64, total_bytes, hi.file_size);
        }

        var store: Store = .{
            .a = a,
            .shards = shards,
            .header_info = h0,
            .shard_count = h0.shard_count,
            .total_bytes = total_bytes,
        };
        errdefer {
            store.entries.deinit(a);
            for (store.owned_keys.items) |k| a.free(k);
            store.owned_keys.deinit(a);
            if (store.ple_checkpoint) |*ck| ck.close();
        }

        const raw0 = shards[0].slice();
        const table_off: usize = @intCast(h0.table_off);
        var has_ple_tables = false;

        for (0..h0.tensor_count) |i| {
            const d_off = table_off + i * desc_size;
            const desc = raw0[d_off..][0..desc_size];
            const tier = readU32(desc, 132);
            const is_ple_nf4_aux = (tier == tier_aux_blob and
                desc[248] == aux_ple_subtype and
                desc[251] == ple_enc_nf4_row);
            if (tier == tier_aux_blob and !is_ple_nf4_aux) continue;

            const raw_name = descName(desc);
            if (raw_name.len == 0 or shouldSkipName(raw_name)) continue;

            const shard_idx = readU32(desc, 128);
            if (shard_idx >= h0.shard_count) return p.reject(raw_name);
            const sraw = shards[shard_idx].slice();

            const rows: usize = readU32(desc, 156);
            const cols: usize = readU32(desc, 160);
            const scale_mode = readU32(desc, 144);
            const data_off_u64 = readU64(desc, 172);
            const data_bytes_u64 = readU64(desc, 180);
            const scale_off_u64 = readU64(desc, 188);
            const scale_bytes_u64 = readU64(desc, 196);
            if (scale_bytes_u64 > 0 and (scale_off_u64 > sraw.len or scale_bytes_u64 > sraw.len - scale_off_u64)) return p.reject(raw_name);
            if (data_off_u64 > sraw.len or data_bytes_u64 > sraw.len - data_off_u64) return p.reject(raw_name);
            if (data_bytes_u64 > 0 and (data_off_u64 & 15) != 0) return p.reject(raw_name);
            const data_off: usize = @intCast(data_off_u64);
            const data_bytes: usize = @intCast(data_bytes_u64);

            if (rows == 0 or cols == 0) return p.reject(raw_name);
            const elems = std.math.mul(usize, rows, cols) catch return p.reject(raw_name);

            const is_native = (tier == tier_native_bf16 or tier == tier_native_fp16 or tier == tier_native_fp32 or is_ple_nf4_aux);
            const canonical_name = if (std.mem.eql(u8, raw_name, "lm_head")) "lm_head.weight" else raw_name;
            if (std.mem.indexOf(u8, canonical_name, ple_table_marker) != null and
                std.mem.endsWith(u8, canonical_name, ".shard_0.weight"))
            {
                has_ple_tables = true;
            }

            const dtype: st.DType = if (is_ple_nf4_aux)
                .u8
            else if (!is_native)
                .bf16
            else if (isInt64MetaName(canonical_name) and data_bytes == elems * 8)
                .i64
            else if (tier == tier_native_fp32 or (tier == tier_native_bf16 and data_bytes == elems * 4))
                .f32
            else if (tier == tier_native_fp16)
                .f16
            else if (data_bytes == elems * 2)
                .bf16
            else
                return p.reject(canonical_name);

            if (is_native and !is_ple_nf4_aux) {
                const want_bytes = std.math.mul(usize, elems, dtype.size()) catch return p.reject(canonical_name);
                if (data_bytes != want_bytes) return p.reject(canonical_name);
            }

            const shp: ShapeInfo = if (is_ple_nf4_aux)
                .{ .rank = 1, .shape = .{ data_bytes, 1, 1, 1, 1 } }
            else
                inferShape(canonical_name, rows, cols);
            const logical_bytes: usize = if (is_native) data_bytes else std.math.mul(usize, elems, 2) catch return p.reject(canonical_name);
            const key = try a.dupe(u8, canonical_name);
            try store.owned_keys.append(a, key);

            if ((try store.entries.getOrPut(a, key)).found_existing) return p.reject(canonical_name);
            store.entries.getPtr(key).?.* = .{
                .shard_idx = shard_idx,
                .tier = tier,
                .dtype = dtype,
                .rank = shp.rank,
                .shape = shp.shape,
                .data_off = data_off,
                .data_bytes = data_bytes,
                .scale_off = @intCast(scale_off_u64),
                .scale_bytes = @intCast(scale_bytes_u64),
                .scale_mode = scale_mode,
                .desc_idx = @intCast(i),
                .quantized = !is_native,
                .external_ple = false,
            };
            if ((try header.getOrPut(a, key)).found_existing) return p.reject(canonical_name);
            header.getPtr(key).?.* = .{
                .dtype = dtype,
                .rank = shp.rank,
                .shape = shp.shape,
                .begin = if (is_native) data_off else 0,
                .end = if (is_native) data_off + data_bytes else logical_bytes,
            };
        }

        if (c.ple_count > 0 and !has_ple_tables) {
            const ple_dir = resolvePleDir(ple_dir_opt) orelse return p.reject(missing_ple_msg);
            var ple_ck = try checkpoint.Checkpoint.openModel(a, io, ple_dir);
            errdefer ple_ck.close();

            var found_ple: usize = 0;
            for (ple_ck.files.items) |file| {
                var it = file.names.iterator();
                while (it.next()) |kv| {
                    const name = kv.key_ptr.*;
                    if (std.mem.indexOf(u8, name, ple_table_marker) == null) continue;
                    // Skip metadata vectors already present in the core .sioq shards.
                    if (store.entries.contains(name)) continue;
                    const key = try a.dupe(u8, name);
                    try store.owned_keys.append(a, key);
                    const ev = kv.value_ptr.*;
                    try store.entries.put(a, key, .{
                        .shard_idx = 0,
                        .tier = 0,
                        .dtype = ev.dtype,
                        .rank = ev.rank,
                        .shape = ev.shape,
                        .data_off = ev.begin,
                        .data_bytes = ev.end - ev.begin,
                        .quantized = false,
                        .external_ple = true,
                    });
                    if ((try header.getOrPut(a, key)).found_existing) return p.reject(name);
                    header.getPtr(key).?.* = ev;
                    found_ple += 1;
                }
            }
            if (found_ple == 0) return p.reject(missing_ple_msg);
            store.ple_checkpoint = ple_ck;
        }

        return store;
    }

    pub fn close(self: *Store) void {
        if (self.ple_checkpoint) |*ck| ck.close();
        self.entries.deinit(self.a);
        for (self.owned_keys.items) |k| self.a.free(k);
        self.owned_keys.deinit(self.a);
        for (self.shards) |*s| s.deinit();
        self.a.free(self.shards);
        self.* = undefined;
    }

    pub fn get(self: *Store, name: []const u8) !st.Tensor {
        const e = self.entries.get(name) orelse {
            std.log.err("pure-SiOQ checkpoint has no tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (e.quantized) return error.SioqQuantizedTensor;
        if (e.external_ple) return self.ple_checkpoint.?.get(name);
        const bytes = self.shards[e.shard_idx].slice()[e.data_off..][0..e.data_bytes];
        return .{
            .dtype = e.dtype,
            .rank = e.rank,
            .shape = e.shape,
            .bytes = bytes,
        };
    }

    pub fn isQuantized(self: *const Store, name: []const u8) bool {
        const e = self.entries.get(name) orelse return false;
        return e.quantized;
    }

    pub fn isMxfp8Ple(self: *const Store, name: []const u8) bool {
        if (!std.mem.endsWith(u8, name, ".ngram_embedding")) return false;
        var buf: [256]u8 = undefined;
        const s0 = std.fmt.bufPrint(&buf, "{s}.shard_0.weight", .{name}) catch return false;
        const e = self.entries.get(s0) orelse return false;
        return e.tier == 3 and e.scale_mode == 2 and e.scale_bytes > 0;
    }

    pub fn mxfp8PleRowBytes(self: *const Store, name: []const u8, id: usize, len: usize, n_parts: usize) !?[]const u8 {
        var buf: [256]u8 = undefined;
        const s0_name = try std.fmt.bufPrint(&buf, "{s}.shard_0.weight", .{name});
        const e0 = self.entries.get(s0_name) orelse return null;
        if (e0.tier != 3 or e0.scale_mode != 2 or e0.rank != 2 or e0.shape[1] != len) return null;
        const rows_per_shard = e0.shape[0];
        if (rows_per_shard == 0) return null;
        const shard_id = id / rows_per_shard;
        if (shard_id >= n_parts) return error.Qwen4LookupShape;
        const sn = try std.fmt.bufPrint(&buf, "{s}.shard_{d}.weight", .{ name, shard_id });
        const e = self.entries.get(sn) orelse return error.Qwen4MoeTableShardShape;
        const start = (id % rows_per_shard) * len;
        if (start + len > e.data_bytes) return error.Qwen4LookupShape;
        return self.shards[e.shard_idx].slice()[e.data_off + start ..][0..len];
    }

    pub fn lookupMxfp8Ple(self: *const Store, name: []const u8, id: usize, out: []u16, n_parts: usize) !bool {
        if (!std.mem.endsWith(u8, name, ".ngram_embedding")) return false;
        var buf: [256]u8 = undefined;
        const s0_name = try std.fmt.bufPrint(&buf, "{s}.shard_0.weight", .{name});
        const e0 = self.entries.get(s0_name) orelse return false;
        if (e0.tier != 3 or e0.scale_mode != 2) return false;
        if (e0.rank != 2 or e0.shape[0] == 0 or e0.shape[1] != out.len or (out.len & 31) != 0)
            return error.Qwen4MoeTableShardShape;
        const rows_per_shard = e0.shape[0];
        const shard_id = id / rows_per_shard;
        if (shard_id >= n_parts) return error.Qwen4LookupShape;
        const local_row = id % rows_per_shard;
        const sn = try std.fmt.bufPrint(&buf, "{s}.shard_{d}.weight", .{ name, shard_id });
        const e = self.entries.get(sn) orelse return error.Qwen4MoeTableShardShape;
        const g_per_row = out.len / 32;
        const d_start = local_row * out.len;
        const s_start = local_row * g_per_row;
        if (d_start + out.len > e.data_bytes or s_start + g_per_row > e.scale_bytes)
            return error.Qwen4LookupShape;
        const raw = self.shards[e.shard_idx].slice();
        const row_d = raw[e.data_off + d_start ..][0..out.len];
        const row_s = raw[e.scale_off + s_start ..][0..g_per_row];
        const quant_mod = @import("core").quant;
        const fp8_mod = quant_mod.fp8;
        const conv_mod = quant_mod.convert;
        for (0..g_per_row) |g| {
            const ue = row_s[g];
            const sb: u32 = if (ue == 0xFF) 0x7FC00000 else if (ue == 0x00) 0x00400000 else (@as(u32, ue) << 23);
            const sc: f32 = @bitCast(sb);
            for (0..32) |j| {
                const idx = g * 32 + j;
                out[idx] = conv_mod.bf16(@as(f32, @floatCast(fp8_mod.e4m3(row_d[idx]))) * sc);
            }
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Unit tests: pure-`.sioq` multi-shard loading with zero `*.safetensors` files
// ---------------------------------------------------------------------------

fn alignUp(v: u64, al: u64) u64 {
    return (v + al - 1) & ~(al - 1);
}

const TestDesc = struct {
    name: []const u8,
    shard_idx: u32,
    tier: u32,
    rows: u32,
    cols: u32,
    bytes: []const u8,
};

fn writeSyntheticShard(
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    shard_idx: u32,
    shard_count: u32,
    descs: []const TestDesc,
    all_descs: []const TestDesc,
) !void {
    const al: u64 = 16384;
    const table_off: u64 = header_size;
    const table_bytes: u64 = if (shard_idx == 0) @as(u64, all_descs.len) * desc_size else 0;
    const payload_off: u64 = alignUp(table_off + table_bytes, al);

    // Assign offsets per shard.
    var cursor: u64 = payload_off;
    const offs = try a.alloc(u64, descs.len);
    defer a.free(offs);
    for (descs, 0..) |d, i| {
        offs[i] = cursor;
        cursor = alignUp(cursor + d.bytes.len, al);
    }
    const total_size: usize = @intCast(cursor);
    const img = try a.alloc(u8, total_size);
    defer a.free(img);
    @memset(img, 0);

    for (descs, 0..) |d, i| {
        @memcpy(img[@intCast(offs[i])..][0..d.bytes.len], d.bytes);
    }

    if (shard_idx == 0) {
        // Compute shard-local offset for each descriptor in all_descs.
        var cursors = try a.alloc(u64, shard_count);
        defer a.free(cursors);
        cursors[0] = payload_off;
        for (1..shard_count) |si| cursors[si] = alignUp(header_size, al);

        for (all_descs, 0..) |d, i| {
            var raw: [desc_size]u8 = @splat(0);
            @memcpy(raw[0..d.name.len], d.name);
            const off = cursors[d.shard_idx];
            cursors[d.shard_idx] = alignUp(off + d.bytes.len, al);
            std.mem.writeInt(u32, raw[128..132], d.shard_idx, .little);
            std.mem.writeInt(u32, raw[132..136], d.tier, .little);
            std.mem.writeInt(u32, raw[156..160], d.rows, .little);
            std.mem.writeInt(u32, raw[160..164], d.cols, .little);
            std.mem.writeInt(u32, raw[164..168], 1, .little);
            std.mem.writeInt(u64, raw[172..180], off, .little);
            std.mem.writeInt(u64, raw[180..188], d.bytes.len, .little);
            @memcpy(img[@intCast(table_off + i * desc_size)..][0..desc_size], &raw);
        }
    }

    var hdr: [header_size]u8 = @splat(0);
    std.mem.writeInt(u64, hdr[0..8], sioq_magic, .little);
    std.mem.writeInt(u16, hdr[8..10], 9, .little);
    std.mem.writeInt(u16, hdr[10..12], 8, .little);
    std.mem.writeInt(u32, hdr[12..16], header_size, .little);
    std.mem.writeInt(u32, hdr[16..20], 0, .little); // profile
    std.mem.writeInt(u32, hdr[20..24], shard_idx, .little);
    std.mem.writeInt(u32, hdr[24..28], shard_count, .little);
    std.mem.writeInt(u32, hdr[28..32], if (shard_idx == 0) @intCast(all_descs.len) else 0, .little);
    std.mem.writeInt(u64, hdr[32..40], cursor, .little); // max_shard_bytes
    std.mem.writeInt(u64, hdr[40..48], table_off, .little); // tensor_table_offset
    std.mem.writeInt(u64, hdr[48..56], payload_off, .little); // payload_offset
    std.mem.writeInt(u64, hdr[56..64], cursor - payload_off, .little); // payload_bytes
    std.mem.writeInt(u32, hdr[64..68], 0, .little); // flags
    std.mem.writeInt(u32, hdr[168..172], 1, .little); // layout_abi = apple_nax
    std.mem.writeInt(u32, hdr[172..176], @intCast(al), .little); // payload_align_bytes
    const crc = Crc32c.hash(&hdr);
    std.mem.writeInt(u32, hdr[68..72], crc, .little);
    @memcpy(img[0..header_size], &hdr);

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const sp = try shardPath(&pbuf, dir, shard_idx);
    const f = try std.Io.Dir.cwd().createFile(io, sp, .{});
    defer f.close(io);
    try f.writePositionalAll(io, img, 0);
}

fn writeMinimalSafetensors(a: std.mem.Allocator, io: std.Io, path: []const u8, name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8) !void {
    var jbuf: std.ArrayList(u8) = .empty;
    defer jbuf.deinit(a);
    try jbuf.appendSlice(a, "{\"");
    try jbuf.appendSlice(a, name);
    try jbuf.appendSlice(a, "\":{\"dtype\":\"");
    try jbuf.appendSlice(a, dtype);
    try jbuf.appendSlice(a, "\",\"shape\":[");
    for (shape, 0..) |d, i| {
        if (i > 0) try jbuf.append(a, ',');
        var nb: [32]u8 = undefined;
        try jbuf.appendSlice(a, try std.fmt.bufPrint(&nb, "{d}", .{d}));
    }
    var ob: [64]u8 = undefined;
    try jbuf.appendSlice(a, try std.fmt.bufPrint(&ob, "],\"data_offsets\":[0,{d}]}}}}", .{data.len}));

    const out = try a.alloc(u8, 8 + jbuf.items.len + data.len);
    defer a.free(out);
    std.mem.writeInt(u64, out[0..8], jbuf.items.len, .little);
    @memcpy(out[8..][0..jbuf.items.len], jbuf.items);
    @memcpy(out[8 + jbuf.items.len ..][0..data.len], data);

    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writePositionalAll(io, out, 0);
}

test "pure-sioq multi-shard reader loads BF16/I64/conv1d zero-copy, skips visual/mtp, enforces quantized refusal and external PLE" {
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var dbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dbuf[0..try tmp.dir.realPath(io, &dbuf)];

    var embed_bytes: [8 * 4 * 2]u8 = undefined;
    for (&embed_bytes, 0..) |*b, i| b.* = @truncate(i * 3 + 1);
    var norm_bytes: [4 * 2]u8 = .{ 0x00, 0x3F, 0x80, 0x3F, 0x00, 0x40, 0x40, 0x40 };
    var conv_bytes: [2 * 4 * 2]u8 = undefined;
    for (&conv_bytes, 0..) |*b, i| b.* = @truncate(i + 7);
    var mult_bytes: [3 * 8]u8 = undefined;
    std.mem.writeInt(i64, mult_bytes[0..8], 11, .little);
    std.mem.writeInt(i64, mult_bytes[8..16], 23, .little);
    std.mem.writeInt(i64, mult_bytes[16..24], 37, .little);
    const quant_dummy: [64]u8 = @splat(0xAA);
    const skip_dummy: [16]u8 = @splat(0x55);

    const shard0_descs = [_]TestDesc{
        .{ .name = "model.embed_tokens.weight", .shard_idx = 0, .tier = 0, .rows = 8, .cols = 4, .bytes = &embed_bytes },
        .{ .name = "model.layers.0.linear_attn.conv1d.weight", .shard_idx = 0, .tier = 0, .rows = 2, .cols = 4, .bytes = &conv_bytes },
        .{ .name = "model.layers.0.self_attn.q_proj.weight", .shard_idx = 0, .tier = 23, .rows = 4, .cols = 4, .bytes = &quant_dummy },
        .{ .name = "model.visual.patch_embed.weight", .shard_idx = 0, .tier = 0, .rows = 2, .cols = 4, .bytes = &skip_dummy },
        .{ .name = "mtp.fc_embedding.weight", .shard_idx = 0, .tier = 0, .rows = 2, .cols = 4, .bytes = &skip_dummy },
        .{ .name = "model.layers.0.mlp.experts.gate_up_proj", .shard_idx = 0, .tier = 18, .rows = 4, .cols = 4, .bytes = &quant_dummy },
    };
    const shard1_descs = [_]TestDesc{
        .{ .name = "model.hyper_connection_mixer.hc_norm.weight", .shard_idx = 1, .tier = 0, .rows = 1, .cols = 4, .bytes = &norm_bytes },
        .{ .name = "model.layers.1.ple.ple_embedding.layer_multipliers", .shard_idx = 1, .tier = 0, .rows = 1, .cols = 3, .bytes = &mult_bytes },
        .{ .name = "lm_head", .shard_idx = 1, .tier = 19, .rows = 8, .cols = 4, .bytes = &quant_dummy },
    };
    const all_descs = shard0_descs ++ shard1_descs;

    try writeSyntheticShard(a, io, dir, 0, 2, &shard0_descs, &all_descs);
    try writeSyntheticShard(a, io, dir, 1, 2, &shard1_descs, &all_descs);

    // Optional model.sioq.index.json pointing at both shards (zero *.safetensors files).
    const idx_json =
        \\{"weight_map":{"model.embed_tokens.weight":"model-00000.sioq","model.hyper_connection_mixer.hc_norm.weight":"model-00001.sioq"}}
    ;
    const idxf = try tmp.dir.createFile(io, index_filename, .{});
    defer idxf.close(io);
    try idxf.writePositionalAll(io, idx_json, 0);

    try std.testing.expect(hasPureSioq(io, dir));

    var c: cfg.Config = undefined;
    c.ple_count = 1;
    var p: cfg.Problem = .{};

    // Without external PLE dir, opening a PLE-enabled pure-SiOQ pack must fail closed with clear message.
    var hdr_miss: st.Header = .empty;
    defer hdr_miss.deinit(a);
    try std.testing.expectError(error.UnsupportedQwen4, Store.open(a, io, dir, &c, null, &hdr_miss, &p));
    try std.testing.expect(std.mem.indexOf(u8, p.name(), "--ple-dir") != null);

    // Create external PLE dir with one BF16 ngram_embedding shard.
    var ple_tmp = std.testing.tmpDir(.{});
    defer ple_tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const ple_dir = pbuf[0..try ple_tmp.dir.realPath(io, &pbuf)];
    const ple_path = try std.fs.path.join(a, &.{ ple_dir, "model-00001-of-00001.safetensors" });
    defer a.free(ple_path);
    const ple_data = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    try writeMinimalSafetensors(
        a,
        io,
        ple_path,
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "BF16",
        &.{ 2, 2 },
        &ple_data,
    );

    // Re-open with external PLE dir -> succeeds cleanly.
    var hdr: st.Header = .empty;
    defer hdr.deinit(a);
    p = .{};
    var store = try Store.open(a, io, dir, &c, ple_dir, &hdr, &p);
    defer store.close();

    // Verify real FileHeader fields parsed from wire offsets.
    try std.testing.expectEqual(@as(u32, 1), store.header_info.layout_abi);
    try std.testing.expectEqual(@as(u32, 16384), store.header_info.eff_align);
    try std.testing.expectEqual(@as(u32, all_descs.len), store.header_info.tensor_count);
    try std.testing.expectEqual(all_descs.len * desc_size, store.tableSlice().len);

    // Unprotected BF16/I64/conv1d zero-copy reads match byte-for-byte with reconstructed shapes.
    const emb = try store.get("model.embed_tokens.weight");
    try std.testing.expect(emb.is(.bf16, &.{ 8, 4 }));
    try std.testing.expectEqualSlices(u8, &embed_bytes, emb.bytes);

    const nrm = try store.get("model.hyper_connection_mixer.hc_norm.weight");
    try std.testing.expect(nrm.is(.bf16, &.{4}));
    try std.testing.expectEqualSlices(u8, &norm_bytes, nrm.bytes);

    const cnv = try store.get("model.layers.0.linear_attn.conv1d.weight");
    try std.testing.expect(cnv.is(.bf16, &.{ 2, 1, 4 }));
    try std.testing.expectEqualSlices(u8, &conv_bytes, cnv.bytes);

    const mult = try store.get("model.layers.1.ple.ple_embedding.layer_multipliers");
    try std.testing.expect(mult.is(.i64, &.{3}));
    try std.testing.expectEqualSlices(u8, &mult_bytes, mult.bytes);

    // External PLE shard loaded zero-copy.
    const ple_t = try store.get("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
    try std.testing.expect(ple_t.is(.bf16, &.{ 2, 2 }));
    try std.testing.expectEqualSlices(u8, &ple_data, ple_t.bytes);

    // Optional visual.*, mtp.*, and .mlp.experts.* skipped cleanly.
    try std.testing.expect(!hdr.contains("model.visual.patch_embed.weight"));
    try std.testing.expect(!hdr.contains("mtp.fc_embedding.weight"));
    try std.testing.expect(!hdr.contains("model.layers.0.mlp.experts.gate_up_proj"));

    // Quantized matrices are admitted in header (lm_head aliased to lm_head.weight) but refuse raw get().
    try std.testing.expect(hdr.contains("lm_head.weight"));
    try std.testing.expect(store.isQuantized("lm_head.weight"));
    try std.testing.expectError(error.SioqQuantizedTensor, store.get("lm_head.weight"));
    try std.testing.expectError(error.SioqQuantizedTensor, store.get("model.layers.0.self_attn.q_proj.weight"));

    // Adding a *.safetensors file switches hasPureSioq() to false.
    const stf = try tmp.dir.createFile(io, "extra.safetensors", .{});
    stf.close(io);
    try std.testing.expect(!hasPureSioq(io, dir));
}
