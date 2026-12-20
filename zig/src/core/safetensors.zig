//! safetensors: the JSON header's names, dtypes, shapes and byte ranges (every backend's index), and read-only maps.

const std = @import("std");
pub const mapped_tables = @import("mapped_tables.zig");
const Io = std.Io;
pub const index = @import("checkpoint_index.zig");
const sioq = @import("sioq_loader.zig");
/// Rows a lookup reads from a mapped tensor, advised to the OS ahead of the reads (see mapped_rows.zig).
pub const mapped_rows = @import("mapped_rows.zig");
pub const max_header_bytes = 100_000_000;
pub const sioq_magic: u64 = sioq.MAGIC_V8;
pub const sioq_meta_name = "__sioq_tensor_meta__";
pub const sioq_meta_aux_kind: u8 = 0x10;
const Crc32c = std.hash.crc.@"CRC-32/ISCSI";

pub const HeaderSpan = struct {
    /// JSON header bytes (owned by caller's mapping or arena).
    json: []const u8,
    /// Base byte offset added to every Entry.begin / Entry.end (`8 + header_len` for safetensors, `0` for SIOQ0001).
    data_offset: usize,
    /// Upper bound passed to `parseHeader*` (`file_size - data_offset`).
    data_len: usize,
    /// Lowest permitted file offset for non-empty tensors (0 for safetensors, `payload_offset` for SIOQ0001).
    min_tensor_offset: usize = 0,
    /// Byte range of `__sioq_tensor_meta__` AUX_BLOB in a SIOQ0001 shard (0..0 for safetensors).
    meta_begin: usize = 0,
    meta_end: usize = 0,
    /// `FileHeader.abi_flags` for SIOQ0001 shards (0 for safetensors).
    abi_flags: u16 = 0,
};

pub fn isSioqMagic(prefix: *const [8]u8) bool {
    return std.mem.readInt(u64, prefix, .little) == sioq_magic;
}

const SioqHeaderInfo = struct {
    hdr: sioq.FileHeader,
    eff_align: u32,
    table_offset: usize,
    table_bytes: usize,
    payload_offset: usize,
};

fn validateSioqRange(offset: u64, bytes: u64, file_size: u64, eff_align: u32) error{BadSafetensors}!void {
    if (bytes == 0) return;
    if ((offset & (@as(u64, eff_align) - 1)) != 0 or offset > file_size or bytes > file_size - offset)
        return error.BadSafetensors;
}

fn validateSioqHeaderBytes(raw: *const [256]u8, file_size: usize) error{BadSafetensors}!SioqHeaderInfo {
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), raw);
    if (hdr.magic != sioq_magic) return error.BadSafetensors;
    if (hdr.version_major < sioq.VERSION_MAJOR_V6 or hdr.version_major > sioq.VERSION_MAJOR_V9) return error.BadSafetensors;
    if (hdr.header_bytes != @sizeOf(sioq.FileHeader)) return error.BadSafetensors;

    var copy = hdr;
    copy.header_crc32 = 0;
    if (Crc32c.hash(std.mem.asBytes(&copy)) != hdr.header_crc32) return error.BadSafetensors;

    if ((hdr.flags & sioq.HdrFlags.HAS_KV_PROFILE) != 0) {
        var kvp: sioq.KvProfile = undefined;
        @memcpy(std.mem.asBytes(&kvp), hdr.reserved[0..16]);
        if (!kvp.isValid()) return error.BadSafetensors;
    }
    if (hdr.shard_count == 0 or hdr.shard_count > sioq.MAX_SHARDS or hdr.shard_index >= hdr.shard_count or !sioq.isValidLayoutAbi(hdr.layout_abi))
        return error.BadSafetensors;
    if ((hdr.abi_flags & ~sioq.AbiFlags.KNOWN_MASK) != 0)
        return error.BadSafetensors;

    const eff_align = if (hdr.payload_align_bytes != 0) hdr.payload_align_bytes else sioq.abiDefaultAlign(hdr.layout_abi);
    if (eff_align != 64 and eff_align != 4096 and eff_align != 16384) return error.BadSafetensors;

    const fsize: u64 = file_size;
    const table_bytes_u64 = std.math.mul(u64, hdr.tensor_count, @sizeOf(sioq.TensorDesc)) catch return error.BadSafetensors;
    if (hdr.tensor_table_offset < @sizeOf(sioq.FileHeader) or hdr.tensor_table_offset > fsize or table_bytes_u64 > fsize - hdr.tensor_table_offset)
        return error.BadSafetensors;
    if (hdr.payload_offset < @sizeOf(sioq.FileHeader) or hdr.payload_offset > fsize or hdr.payload_bytes > fsize - hdr.payload_offset)
        return error.BadSafetensors;

    return .{
        .hdr = hdr,
        .eff_align = eff_align,
        .table_offset = std.math.cast(usize, hdr.tensor_table_offset) orelse return error.BadSafetensors,
        .table_bytes = std.math.cast(usize, table_bytes_u64) orelse return error.BadSafetensors,
        .payload_offset = std.math.cast(usize, hdr.payload_offset) orelse return error.BadSafetensors,
    };
}

fn findSioqMetaDesc(table: []const u8, file_size: usize, eff_align: u32) error{BadSafetensors}!sioq.TensorDesc {
    if (table.len % @sizeOf(sioq.TensorDesc) != 0) return error.BadSafetensors;
    const count = table.len / @sizeOf(sioq.TensorDesc);
    const fsize: u64 = file_size;
    var found: ?sioq.TensorDesc = null;
    for (0..count) |i| {
        var d: sioq.TensorDesc = undefined;
        @memcpy(std.mem.asBytes(&d), table[i * @sizeOf(sioq.TensorDesc) ..][0..@sizeOf(sioq.TensorDesc)]);
        if (d.tier > sioq.TIER_MAX) return error.BadSafetensors;
        try validateSioqRange(d.data_offset, d.data_bytes, fsize, eff_align);
        try validateSioqRange(d.scale_offset, d.scale_bytes, fsize, eff_align);
        try validateSioqRange(d.aux_offset, d.aux_bytes, fsize, eff_align);
        if (d.tier == @backingInt(sioq.Tier.aux_blob) and
            d.auxSubtype() == sioq_meta_aux_kind and
            std.mem.eql(u8, d.nameSlice(), sioq_meta_name))
        {
            if (d.data_bytes == 0 or d.data_bytes > max_header_bytes or found != null) return error.BadSafetensors;
            found = d;
        }
    }
    return found orelse error.BadSafetensors;
}

/// Validates that parsed tensor entries stay inside the SIOQ0001 payload region and do not overlap metadata.
pub fn validateSpanEntries(span: HeaderSpan, entries: Header) error{BadSafetensors}!void {
    if (span.min_tensor_offset == 0 and span.meta_end == 0) return;
    for (entries.values()) |e| {
        if (e.begin == e.end) continue;
        if (e.begin < span.min_tensor_offset) return error.BadSafetensors;
        if (e.begin < span.meta_end and span.meta_begin < e.end) return error.BadSafetensors;
    }
}

/// Locates the JSON header inside a mapped `.safetensors` or `SIOQ0001` `.sioq` buffer.
pub fn locateHeaderInMemory(mem: []const u8) error{BadSafetensors}!HeaderSpan {
    if (mem.len < 8) return error.BadSafetensors;
    if (!isSioqMagic(mem[0..8])) {
        const header_len = try headerSize(std.mem.readInt(u64, mem[0..8], .little), mem.len);
        return .{
            .json = mem[8..][0..header_len],
            .data_offset = 8 + header_len,
            .data_len = mem.len - 8 - header_len,
        };
    }
    if (mem.len < @sizeOf(sioq.FileHeader)) return error.BadSafetensors;
    const info = try validateSioqHeaderBytes(mem[0..@sizeOf(sioq.FileHeader)], mem.len);
    const meta = try findSioqMetaDesc(mem[info.table_offset..][0..info.table_bytes], mem.len, info.eff_align);
    const meta_off = std.math.cast(usize, meta.data_offset) orelse return error.BadSafetensors;
    const meta_len = std.math.cast(usize, meta.data_bytes) orelse return error.BadSafetensors;
    const meta_slice = mem[meta_off..][0..meta_len];
    if (Crc32c.hash(meta_slice) != meta.payload_crc32) return error.BadSafetensors;
    return .{
        .json = meta_slice,
        .data_offset = 0,
        .data_len = mem.len,
        .min_tensor_offset = info.payload_offset,
        .meta_begin = meta_off,
        .meta_end = meta_off + meta_len,
        .abi_flags = info.hdr.abi_flags,
    };
}

/// Reads the JSON header from any positional source (`readExact(ctx, dest, offset) !void`) for `.safetensors` or `SIOQ0001`.
pub fn readHeaderWith(
    out_alloc: std.mem.Allocator,
    tmp_alloc: std.mem.Allocator,
    file_size: usize,
    ctx: anytype,
    comptime readExact: anytype,
) !HeaderSpan {
    if (file_size < 8) return error.BadSafetensors;
    var prefix: [8]u8 = undefined;
    try readExact(ctx, &prefix, 0);
    if (!isSioqMagic(&prefix)) {
        const header_len = try headerSize(std.mem.readInt(u64, &prefix, .little), file_size);
        const text = try out_alloc.alloc(u8, header_len);
        errdefer out_alloc.free(text);
        try readExact(ctx, text, 8);
        return .{
            .json = text,
            .data_offset = 8 + header_len,
            .data_len = file_size - 8 - header_len,
        };
    }
    if (file_size < @sizeOf(sioq.FileHeader)) return error.BadSafetensors;
    var raw_hdr: [@sizeOf(sioq.FileHeader)]u8 = undefined;
    try readExact(ctx, &raw_hdr, 0);
    const info = try validateSioqHeaderBytes(&raw_hdr, file_size);
    const table_buf = try tmp_alloc.alloc(u8, info.table_bytes);
    defer tmp_alloc.free(table_buf);
    if (info.table_bytes > 0) try readExact(ctx, table_buf, info.table_offset);
    const meta = try findSioqMetaDesc(table_buf, file_size, info.eff_align);
    const meta_off = std.math.cast(usize, meta.data_offset) orelse return error.BadSafetensors;
    const meta_len = std.math.cast(usize, meta.data_bytes) orelse return error.BadSafetensors;
    const meta_buf = try out_alloc.alloc(u8, meta_len);
    errdefer out_alloc.free(meta_buf);
    try readExact(ctx, meta_buf, meta_off);
    if (Crc32c.hash(meta_buf) != meta.payload_crc32) return error.BadSafetensors;
    return .{
        .json = meta_buf,
        .data_offset = 0,
        .data_len = file_size,
        .min_tensor_offset = info.payload_offset,
        .meta_begin = meta_off,
        .meta_end = meta_off + meta_len,
        .abi_flags = info.hdr.abi_flags,
    };
}

const IoFileCtx = struct { io: Io, file: Io.File };

fn readExactIoFile(ctx: IoFileCtx, dest: []u8, offset: usize) !void {
    if (try ctx.file.readPositionalAll(ctx.io, dest, offset) != dest.len) return error.BadSafetensors;
}

/// Reads the JSON header from an `Io.File` for either `.safetensors` or `SIOQ0001`.
pub fn readHeaderFromFile(out_alloc: std.mem.Allocator, tmp_alloc: std.mem.Allocator, io: Io, file: Io.File, file_size: usize) !HeaderSpan {
    return readHeaderWith(out_alloc, tmp_alloc, file_size, IoFileCtx{ .io = io, .file = file }, readExactIoFile);
}

pub fn headerSize(header_len: u64, file_size: u64) error{BadSafetensors}!usize {
    if (file_size < 8 or header_len > max_header_bytes or header_len > file_size - 8) return error.BadSafetensors;
    return std.math.cast(usize, header_len) orelse error.BadSafetensors;
}

pub const DType = enum {
    bool,
    u8,
    i8,
    u16,
    i16,
    f16,
    bf16,
    u32,
    i32,
    f32,
    u64,
    i64,
    f64,
    f8_e4m3, // FP8 checkpoints: codes as stored, the scales come as their own tensors
    f8_e5m2,
    f8_e8m0,

    pub fn size(self: DType) usize {
        return switch (self) {
            .bool, .u8, .i8, .f8_e4m3, .f8_e5m2, .f8_e8m0 => 1,
            .u16, .i16, .f16, .bf16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
        };
    }

    pub fn parse(text: []const u8) ?DType {
        const names = .{ .{ "BOOL", .bool }, .{ "U8", .u8 }, .{ "I8", .i8 }, .{ "U16", .u16 }, .{ "I16", .i16 }, .{ "F16", .f16 }, .{ "BF16", .bf16 }, .{ "U32", .u32 }, .{ "I32", .i32 }, .{ "F32", .f32 }, .{ "U64", .u64 }, .{ "I64", .i64 }, .{ "F64", .f64 }, .{ "F8_E4M3", .f8_e4m3 }, .{ "F8_E5M2", .f8_e5m2 }, .{ "F8_E8M0", .f8_e8m0 } };
        inline for (names) |n| if (std.mem.eql(u8, text, n[0])) return n[1];
        return null;
    }
};

pub const max_rank = 5;

/// A tensor's header entry: `begin` and `end` count from the data region's start (8 + the header's length).
pub const Entry = struct {
    dtype: DType,
    rank: u8,
    shape: [max_rank]usize,
    begin: usize,
    end: usize,

    pub fn dim(self: Entry, i: usize) usize {
        return if (i < self.rank) self.shape[i] else 1;
    }
};

pub const Header = std.StringArrayHashMapUnmanaged(Entry);

/// Header entries (names live in `arena`); an entry breaking the format, past `data_len` bytes or mis-sized is refused.
pub fn parseHeader(arena: std.mem.Allocator, json: []const u8, data_len: usize) !Header {
    return parseHeaderPrefix(arena, json, data_len, null);
}

/// Select one tensor namespace before interpreting shapes, so a text engine need not admit a vision tower's layouts.
pub fn parseHeaderPrefix(arena: std.mem.Allocator, json: []const u8, data_len: usize, prefix: ?[]const u8) !Header {
    return parseHeaderPrefixes(arena, json, data_len, if (prefix) |p| &.{p} else &.{});
}

/// Select multiple namespaces in one header parse; an empty list admits every name.
pub fn parseHeaderPrefixes(arena: std.mem.Allocator, json: []const u8, data_len: usize, prefixes: []const []const u8) !Header {
    return parseHeaderOptions(arena, json, data_len, .{ .prefixes = prefixes });
}

pub const ParseOptions = struct {
    prefixes: []const []const u8 = &.{},
    /// `omit` leaves an unnamed dtype or a rank past `max_rank` out of the index (Qwen's GPU loader), not refused.
    unsupported: enum { refuse, omit } = .refuse,
};

/// `parseHeaderPrefixes` with the unsupported layouts' refusal a choice; every entry kept is checked the same way.
pub fn parseHeaderOptions(arena: std.mem.Allocator, json: []const u8, data_len: usize, options: ParseOptions) !Header {
    const object = try parseHeaderObject(arena, json);
    return parseEntries(arena, object, data_len, options);
}

fn parseHeaderObject(arena: std.mem.Allocator, json: []const u8) !std.json.ObjectMap {
    if (json.len > max_header_bytes) return error.BadSafetensors;
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena, json, .{});
    if (parsed != .object) return error.BadSafetensors;
    return parsed.object;
}

fn parseEntries(arena: std.mem.Allocator, object: std.json.ObjectMap, data_len: usize, options: ParseOptions) !Header {
    var out: Header = .empty;
    var it = object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
        if (options.prefixes.len > 0) {
            for (options.prefixes) |p| {
                if (std.mem.startsWith(u8, kv.key_ptr.*, p)) break;
            } else continue;
        }
        if (kv.value_ptr.* != .object) return error.BadSafetensors;
        const o = kv.value_ptr.object;
        const dtype = DType.parse(str(o.get("dtype")) orelse return error.BadSafetensors) orelse {
            if (options.unsupported == .omit) continue;
            return error.UnsupportedDType;
        };
        const shape = list(o.get("shape")) orelse return error.BadSafetensors;
        if (shape.len > max_rank) {
            if (options.unsupported == .omit) continue;
            return error.RankTooHigh;
        }
        var e: Entry = .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = @splat(1), .begin = 0, .end = 0 };
        var n: usize = dtype.size();
        for (shape, 0..) |d, i| {
            e.shape[i] = uint(d) orelse return error.BadSafetensors;
            n = std.math.mul(usize, n, e.shape[i]) catch return error.BadSafetensors;
        }
        const offs = list(o.get("data_offsets")) orelse return error.BadSafetensors;
        if (offs.len != 2) return error.BadSafetensors;
        e.begin = uint(offs[0]) orelse return error.BadSafetensors;
        e.end = uint(offs[1]) orelse return error.BadSafetensors;
        if (e.end < e.begin or e.end - e.begin != n or e.end > data_len) return error.BadSafetensors;
        try out.put(arena, kv.key_ptr.*, e);
    }
    const ranges = try arena.dupe(Entry, out.values());
    defer arena.free(ranges);
    std.mem.sort(Entry, ranges, {}, struct {
        fn less(_: void, a: Entry, b: Entry) bool {
            return a.begin < b.begin;
        }
    }.less);
    var end: usize = 0;
    for (ranges) |e| {
        if (e.begin == e.end) continue;
        if (e.begin < end) return error.OverlappingTensors;
        end = e.end;
    }
    return out;
}

fn str(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn list(v: ?std.json.Value) ?[]const std.json.Value {
    const x = v orelse return null;
    return if (x == .array) x.array.items else null;
}

/// A non-negative JSON integer, as `zig/src/cluster/checkpoint.zig` reads one; one past i64 arrives as a number string.
fn uint(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |i| std.math.cast(usize, i),
        .number_string => |s| std.fmt.parseInt(usize, s, 10) catch null,
        else => null,
    };
}

/// One tensor's bytes in a mapped file (they live as long as the file).
pub const Tensor = struct {
    dtype: DType,
    rank: u8,
    shape: [max_rank]usize,
    bytes: []const u8,
    /// True when this tensor comes from a SIOQ0001 v0.9.6 shard with `SIOQ_ABI_FLAG_FP6_SPLIT_4_2` set.
    fp6_split_4_2: bool = false,

    pub fn dim(self: Tensor, i: usize) usize {
        return if (i < self.rank) self.shape[i] else 1;
    }

    pub fn numel(self: Tensor) usize {
        var n: usize = 1;
        for (self.shape[0..self.rank]) |d| n *= d;
        return n;
    }

    pub fn is(self: Tensor, dtype: DType, shape: []const usize) bool {
        return self.dtype == dtype and self.rank == shape.len and std.mem.eql(usize, self.shape[0..self.rank], shape);
    }
};

/// One file's header read on its own: no mapping, and no tensor byte read or held.
pub const Metadata = struct {
    names: Header,
    user_metadata: ?std.json.Value,
    data: usize,
    file_size: usize,
    arena: std.heap.ArenaAllocator,

    pub fn read(gpa: std.mem.Allocator, io: Io, path: []const u8) !Metadata {
        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size = std.math.cast(usize, try file.length(io)) orelse return error.BadSafetensors;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const span = try readHeaderFromFile(arena.allocator(), gpa, io, file, size);
        const object = try parseHeaderObject(arena.allocator(), span.json);
        const names = try parseEntries(arena.allocator(), object, span.data_len, .{});
        try validateSpanEntries(span, names);
        // the length the ranges were checked against must still hold once the header is read
        if (try file.length(io) != size) return error.BadSafetensors;
        return .{
            .names = names,
            .user_metadata = object.get("__metadata__"),
            .data = span.data_offset,
            .file_size = size,
            .arena = arena,
        };
    }

    pub fn deinit(self: *Metadata) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// A file mapped read-only with its header indexed.
pub const File = struct {
    path: [:0]const u8,
    file: Io.File,
    map: Io.File.MemoryMap,
    data: usize,
    names: Header,
    arena: std.heap.ArenaAllocator,
    snapshot: ?[]align(std.heap.page_size_min) u8 = null,
    snapshot_gpa: ?std.mem.Allocator = null,
    /// Set by `openLazy`: `map.memory` is empty, and `get` maps one tensor's pages at a time (safetensors_lazy.zig).
    lazy: ?*Lazy = null,
    /// `FileHeader.abi_flags` for SIOQ0001 shards (0 for safetensors).
    abi_flags: u16 = 0,

    pub const Lazy = @import("safetensors_lazy.zig").Views;

    pub fn open(gpa: std.mem.Allocator, io: Io, path: []const u8) !File {
        return openPrefix(gpa, io, path, null);
    }
    pub fn openPrefix(gpa: std.mem.Allocator, io: Io, path: []const u8, prefix: ?[]const u8) !File {
        return openPrefixes(gpa, io, path, if (prefix) |p| &.{p} else &.{});
    }
    /// The file with only names under `prefixes` indexed (an empty list: every name).
    pub fn openPrefixes(gpa: std.mem.Allocator, io: Io, path: []const u8, prefixes: []const []const u8) !File {
        return openHandlePrefixes(gpa, io, try Io.Dir.cwd().openFile(io, path, .{}), path, prefixes);
    }

    /// As `openPrefixes`, taking ownership of an already-opened descriptor (`label` recorded in `.path`).
    pub fn openHandlePrefixes(gpa: std.mem.Allocator, io: Io, file: Io.File, label: []const u8, prefixes: []const []const u8) !File {
        var owned = file;
        errdefer owned.close(io);
        const len = std.math.cast(usize, try owned.length(io)) orelse return error.BadSafetensors;
        if (len < 8) return error.BadSafetensors;
        var map = try Io.File.MemoryMap.create(io, owned, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        const span = try locateHeaderInMemory(map.memory);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const names = try parseHeaderPrefixes(arena.allocator(), span.json, span.data_len, prefixes);
        try validateSpanEntries(span, names);
        const own = try arena.allocator().dupeSentinel(u8, label, 0);
        return .{ .path = own, .file = owned, .map = map, .data = span.data_offset, .names = names, .arena = arena, .abi_flags = span.abi_flags };
    }

    /// As `openHandlePrefixes`, reading into an immutable private buffer and closing the descriptor immediately.
    pub fn openHandleSnapshot(gpa: std.mem.Allocator, io: Io, file: Io.File, label: []const u8, prefixes: []const []const u8) !File {
        var owned = file;
        defer owned.close(io);
        const len = std.math.cast(usize, try owned.length(io)) orelse return error.BadSafetensors;
        if (len < 8) return error.BadSafetensors;
        const snap = try gpa.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), len);
        errdefer gpa.free(snap);
        if (try owned.readPositionalAll(io, snap, 0) != len) return error.BadSafetensors;
        const span = try locateHeaderInMemory(snap);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const names = try parseHeaderPrefixes(arena.allocator(), span.json, span.data_len, prefixes);
        try validateSpanEntries(span, names);
        const own = try arena.allocator().dupeSentinel(u8, label, 0);
        return .{
            .path = own,
            .file = undefined,
            .map = .{ .file = undefined, .offset = 0, .memory = snap, .section = null },
            .data = span.data_offset,
            .names = names,
            .arena = arena,
            .snapshot = snap,
            .snapshot_gpa = gpa,
            .abi_flags = span.abi_flags,
        };
    }

    /// The file with every name indexed and nothing mapped, for an address space smaller than the file.
    pub fn openLazy(gpa: std.mem.Allocator, io: Io, path: []const u8) !File {
        if (comptime !Lazy.supported) return error.LazyMapsUnsupported;
        var file = try Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);
        const len = std.math.cast(usize, try file.length(io)) orelse return error.BadSafetensors;
        if (len < 8) return error.BadSafetensors;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const span = try readHeaderFromFile(arena.allocator(), gpa, io, file, len);
        const names = try parseHeader(arena.allocator(), span.json, span.data_len);
        try validateSpanEntries(span, names);
        const own = try arena.allocator().dupeSentinel(u8, path, 0);
        const lazy = try arena.allocator().create(Lazy);
        lazy.* = .{};
        lazy.clock = &lazy.ticks;
        const map: Io.File.MemoryMap = .{ .file = file, .offset = 0, .memory = Lazy.none, .section = null };
        return .{ .path = own, .file = file, .map = map, .data = span.data_offset, .names = names, .arena = arena, .lazy = lazy, .abi_flags = span.abi_flags };
    }

    /// Bytes [from, from + dest.len) of tensor `name`, read and not mapped; false when this file does not hold it.
    pub fn readAt(self: *const File, io: Io, name: []const u8, from: usize, dest: []u8) !bool {
        const e = self.names.get(name) orelse return false;
        if (from > e.end - e.begin or dest.len > e.end - e.begin - from) return error.ShortRead;
        if (self.snapshot) |snap| {
            // a snapshot holds the file's bytes and no open descriptor
            @memcpy(dest, snap[self.data + e.begin + from ..][0..dest.len]);
            return true;
        }
        if (try self.file.readPositionalAll(io, dest, self.data + e.begin + from) != dest.len) return error.ShortRead;
        return true;
    }

    /// Unmaps the tensors a lazy file mapped at tick `since` or later; only once none of their slices is in use.
    pub fn unmapViews(self: *const File, since: u64) void {
        if (self.lazy) |l| l.unmap(since);
    }

    pub fn close(self: *File, io: Io) void {
        self.finish(io, false);
    }

    /// Only after the last borrowed tensor was copied; unmap first, then best-effort copied-file cache release.
    pub fn closeCopied(self: *File, io: Io) void {
        self.finish(io, true);
    }

    fn finish(self: *File, io: Io, copied: bool) void {
        if (self.snapshot) |snap| {
            self.snapshot_gpa.?.free(snap);
            self.arena.deinit();
            self.* = undefined;
            return;
        }
        if (self.lazy) |l| l.deinit(self.arena.child_allocator) else self.map.destroy(io);
        if (copied) @import("checkpoint_file_cache.zig").release(self.file.handle);
        self.file.close(io);
        self.arena.deinit();
        self.* = undefined;
    }

    /// The file's pages out of the mapping and the page cache (unified memory needs the room); Linux only, refaults.
    pub fn release(self: *const File, scratch: std.mem.Allocator) void {
        self.releaseExcept(&.{}, scratch);
    }

    /// `release`, with `keep`'s bytes (parts of this mapping read later) left in the pages they live in.
    pub fn releaseExcept(self: *const File, keep: []const []const u8, scratch: std.mem.Allocator) void {
        if (self.snapshot != null or @import("builtin").os.tag != .linux) return;
        // Preserve Linux VFS page cache for warm .sioq switches when TF_SIOQ_KEEP_PAGE_CACHE=1 (fixes B11)
        if (std.c.getenv("TF_SIOQ_KEEP_PAGE_CACHE")) |raw| {
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return;
        }
        // a map that fell back to a heap copy (no mmap) holds the only bytes: DONTNEED would zero them
        const mem = self.map.memory;
        // page-cache advice goes through checkpoint_drop, which holds it until every TP rank has loaded
        if (self.map.section == null or keep.len == 0) {
            if (self.map.section != null) _ = std.os.linux.madvise(mem.ptr, mem.len, std.os.linux.MADV.DONTNEED);
            @import("checkpoint_drop.zig").drop(self.file);
            return;
        }
        dropExcept(mem.ptr, mem.len, self.file, keep, scratch);
    }

    /// `bytes` (part of this file's mapping) marked read in no order, e.g. a table's rows; Linux only.
    pub fn adviseRandom(self: *const File, bytes: []const u8) void {
        if (self.snapshot != null or @import("builtin").os.tag != .linux or bytes.len == 0) return;
        // a map that fell back to a heap copy has no file pages to advise
        if (self.map.section == null) return;
        const page = std.heap.pageSize();
        const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
        const hi = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
        _ = std.os.linux.madvise(@ptrFromInt(lo), hi - lo, std.os.linux.MADV.RANDOM);
    }

    pub fn get(self: *const File, name: []const u8) ?Tensor {
        return self.tensor(name) catch |err| {
            std.log.err("{s}: mapping {s} failed: {t}", .{ self.path, name, err });
            return null;
        };
    }

    /// `get`, with a lazy file's failed mapping an error of its own instead of a missing name.
    pub fn tensor(self: *const File, name: []const u8) !?Tensor {
        const at = self.names.getIndex(name) orelse return null;
        const e = self.names.values()[at];
        const bytes = if (self.lazy) |l|
            try l.view(self.arena.child_allocator, self.file.handle, self.names.keys()[at], self.data + e.begin, e.end - e.begin)
        else
            self.map.memory[self.data + e.begin .. self.data + e.end];
        return .{
            .dtype = e.dtype,
            .rank = e.rank,
            .shape = e.shape,
            .bytes = bytes,
            .fp6_split_4_2 = (self.abi_flags & sioq.AbiFlags.FP6_SPLIT_4_2) != 0,
        };
    }
};

/// A mapped file's pages out of memory and its page cache, except the pages holding `keep`'s bytes.
fn dropExcept(
    map: [*]u8,
    map_len: usize,
    file: std.Io.File,
    keep: []const []const u8,
    scratch: std.mem.Allocator,
) void {
    const linux = std.os.linux;
    const base = @intFromPtr(map);
    const page = std.heap.pageSize();
    var spans: [8][2]usize = undefined;
    const kept = if (keep.len <= spans.len) spans[0..keep.len] else scratch.alloc([2]usize, keep.len) catch {
        _ = linux.madvise(map, map_len, linux.MADV.DONTNEED);
        @import("checkpoint_drop.zig").drop(file);
        return;
    };
    defer if (kept.len > spans.len) scratch.free(kept);
    var n: usize = 0;
    for (keep) |k| {
        if (k.len == 0) continue;
        const lo = @intFromPtr(k.ptr);
        if (lo < base or lo + k.len > base + map_len) continue;
        kept[n] = .{
            std.mem.alignBackward(usize, lo - base, page),
            @min(map_len, std.mem.alignForward(usize, lo - base + k.len, page)),
        };
        n += 1;
    }
    std.mem.sort([2]usize, kept[0..n], {}, struct {
        fn less(_: void, x: [2]usize, y: [2]usize) bool {
            return x[0] < y[0];
        }
    }.less);
    var at: usize = 0;
    for (kept[0..n]) |sp| {
        if (sp[0] > at) gap(map, file, at, sp[0] - at);
        at = @max(at, sp[1]);
    }
    if (at < map_len) gap(map, file, at, map_len - at);
}

/// One run of a mapped shard's bytes out of memory and the page cache: a later read faults them back in.
fn gap(map: [*]u8, file: std.Io.File, at: usize, len: usize) void {
    _ = std.os.linux.madvise(map + at, len, std.os.linux.MADV.DONTNEED);
    @import("checkpoint_drop.zig").range(file, at, len);
}

test "header entries" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"__metadata__": {"format": "mlx"}, "a.weight": {"dtype": "U32", "shape": [2, 3], "data_offsets": [0, 24]},
        \\ "a.scales": {"dtype": "BF16", "shape": [2], "data_offsets": [24, 28]}}
    ;
    const h = try parseHeader(arena.allocator(), json, 28);
    try std.testing.expectEqual(@as(usize, 2), h.count());
    try std.testing.expectEqual(DType.bf16, h.get("a.scales").?.dtype);
    try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 20));
}

test "FP8 entries parse with one byte an element, as cluster/checkpoint.zig sizes them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"w": {"dtype": "F8_E4M3", "shape": [2, 128], "data_offsets": [0, 256]},
        \\ "s": {"dtype": "F8_E8M0", "shape": [2, 4], "data_offsets": [256, 264]},
        \\ "g": {"dtype": "F8_E5M2", "shape": [8], "data_offsets": [264, 272]}}
    ;
    const h = try parseHeader(arena.allocator(), json, 272);
    try std.testing.expectEqual(DType.f8_e4m3, h.get("w").?.dtype);
    try std.testing.expectEqual(DType.f8_e8m0, h.get("s").?.dtype);
    try std.testing.expectEqual(DType.f8_e5m2, h.get("g").?.dtype);
    try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 271));
}

test "vision patch tensors preserve temporal convolution geometry" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"vision.patch":{"dtype":"BF16","shape":[1024,3,2,14,14],
        \\ "data_offsets":[0,2408448]}}
    ;
    const h = try parseHeader(arena.allocator(), json, 2408448);
    const patch = h.get("vision.patch").?;
    try std.testing.expectEqualSlices(usize, &.{ 1024, 3, 2, 14, 14 }, patch.shape[0..patch.rank]);
    try std.testing.expectEqual(@as(usize, 2408448), patch.end - patch.begin);
    const tensor = Tensor{ .dtype = patch.dtype, .rank = patch.rank, .shape = patch.shape, .bytes = &.{} };
    try std.testing.expectEqual(@as(usize, 1204224), tensor.numel());
    try std.testing.expect(tensor.is(.bf16, &.{ 1024, 3, 2, 14, 14 }));
    try std.testing.expectEqual(@as(usize, 14), tensor.dim(4));
    try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 2408447));
}

test "rank-five entries retain shape and byte-count validation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const rank_six = "{\"t\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,1,1],\"data_offsets\":[0,1]}}";
    try std.testing.expectError(error.RankTooHigh, parseHeader(arena.allocator(), rank_six, 1));
    const bad = [_][]const u8{
        "{\"t\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,-1],\"data_offsets\":[0,1]}}",
        "{\"t\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,2],\"data_offsets\":[0,1]}}",
        "{\"t\":{\"dtype\":\"U8\",\"shape\":[1,1,1,4611686018427387904,4],\"data_offsets\":[0,0]}}",
    };
    for (bad) |json| try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 2));
}

test "namespace selection admits text without interpreting vision layouts" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"vision.weight":{"dtype":"BF16","shape":[1,1,1,1,1],"data_offsets":[0,2]},
        \\ "text.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[2,26]}}
    ;
    const all = try parseHeader(arena.allocator(), json, 26);
    try std.testing.expectEqual(@as(usize, 2), all.count());
    const h = try parseHeaderPrefix(arena.allocator(), json, 26, "text.");
    try std.testing.expectEqual(@as(usize, 1), h.count());
    try std.testing.expectEqual(@as(usize, 2), h.get("text.weight").?.begin);
    try std.testing.expectError(error.BadSafetensors, parseHeaderPrefix(arena.allocator(), json, 25, "text."));
    const empty = try parseHeaderPrefix(arena.allocator(), json, 26, "missing.");
    try std.testing.expectEqual(@as(usize, 0), empty.count());
}

test "a header that breaks the format, or whose byte count overflows, is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const bad = [_][]const u8{
        // 2^62 rows of 4 bytes is 2^64 bytes, which wraps to 0 in a usize: the size of the empty range [0, 0]
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [4611686018427387904, 4], \"data_offsets\": [0, 0]}}",
        "[1]",
        "{\"t\": 5}",
        "{\"t\": {\"shape\": [1], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": 5, \"shape\": [1], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [-1], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1.0], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [\"1\"], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1], \"data_offsets\": [0]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1], \"data_offsets\": [0, 1, 2]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1], \"data_offsets\": [\"0\", \"1\"]}}",
    };
    for (bad) |json| try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 16));
}

test "text namespace filtering skips rank-six vision metadata without hiding invalid text" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"vision.patch.weight":{"dtype":"BF16","shape":[1,1,1,1,1,1],"data_offsets":[0,2]},
        \\ "language_model.lm_head.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[2,26]}}
    ;
    try std.testing.expectError(error.RankTooHigh, parseHeader(arena.allocator(), json, 26));
    const h = try parseHeaderPrefix(arena.allocator(), json, 26, "language_model.");
    try std.testing.expectEqual(@as(usize, 1), h.count());
    try std.testing.expect(h.contains("language_model.lm_head.weight"));
    try std.testing.expectError(error.BadSafetensors, parseHeaderPrefix(arena.allocator(), json, 25, "language_model."));
}

test {
    _ = @import("safetensors_security_test.zig");
    _ = @import("safetensors_copied_test.zig");
    _ = @import("safetensors_lazy_test.zig");
    _ = @import("safetensors_sioq_test.zig");
}
