//! SiOQ v0.8 Decoupled Ephemeral `.sioq-kv` ("SIOQKV01") Prefix Cache (Reference Zig Module)
//!
//! Wire-compatible with `include/sioq_kv_cache.h`:
//! - Exact 4 KiB-aligned header (`4096 B`) with `"SIOQKV01"` magic and header CRC32C.
//! - 5-part key binding `(target_weights_sha256, kv_profile_crc32c, engine_kv_abi_hash,
//!   tokenizer_template_hash, prefix_xxh3_128)` — refuses stale files across engine rebuilds.
//! - Per-256 KiB stripe CRC32C integrity verification.
//! - Side-contiguous per-token FP4 scale layout support (`sglang #55481` / `vLLM #72772`).
//! - Owner-only `0600` file permissions + scan-resistant ARC (`T1`/`T2` + `B1`/`B2`) quota tracker.

const std = @import("std");
const builtin = @import("builtin");
const posix = std.posix;
const loader = @import("sioq_loader.zig");

const FdStat = struct { size: u64, mode: u32 };

fn fdStat(fd: std.c.fd_t) ?FdStat {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        if (std.c.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .SIZE = true, .MODE = true }, &stx) != 0) return null;
        return .{ .size = stx.size, .mode = @as(u32, stx.mode) };
    } else {
        var sb: std.c.Stat = undefined;
        if (std.c.fstat(fd, &sb) != 0 or sb.size < 0) return null;
        return .{ .size = @intCast(sb.size), .mode = @intCast(sb.mode) };
    }
}

pub const KV_MAGIC: u64 = 0x3130564B514F4953; // "SIOQKV01" LE
pub const KV_VERSION: u32 = 1;
pub const KV_HEADER_BYTES: usize = 4096;
pub const KV_STRIPE_BYTES: u32 = 256 * 1024;
pub const KV_FILE_MODE: std.c.mode_t = 0o600;

pub const KvLayout = enum(u32) {
    standard = 0,
    side_contig_fp4 = 1,
};

pub const KvKey = struct {
    target_weights_sha256: [32]u8,
    kv_profile_crc32c: u32,
    engine_kv_abi_hash: [32]u8,
    tokenizer_template_hash: [32]u8,
    prefix_xxh3_128: [16]u8,
};

pub const KvMeta = struct {
    key: KvKey,
    kv_profile: loader.KvProfile,
    layout_kind: KvLayout = .standard,
    act_mode: u32 = 1,
    parity_class: u32 = 0,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    stripe_bytes: u32 = KV_STRIPE_BYTES,
    flags: u32 = 0,
};

pub const KvFileHeader = extern struct {
    magic: u64,
    version: u32,
    header_bytes: u32,
    flags: u32,
    header_crc32c: u32,
    target_weights_sha256: [32]u8,
    kv_profile_crc32c: u32,
    layout_kind: u32,
    engine_kv_abi_hash: [32]u8,
    tokenizer_template_hash: [32]u8,
    prefix_xxh3_128: [16]u8,
    kv_profile: loader.KvProfile,
    act_mode: u32,
    parity_class: u32,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    stripe_bytes: u32,
    stripe_count: u32,
    payload_offset: u64,
    payload_bytes: u64,
    stripe_crc_offset: u64,
    token_ids_offset: u64,
    token_ids_count: u32,
    token_ids_crc32c: u32,
    swa_window: u32,
    reserved: [3860]u8,
};

comptime {
    if (@sizeOf(KvFileHeader) != KV_HEADER_BYTES) {
        @compileError("KvFileHeader must be exact 4096 bytes");
    }
}

pub const Fp4SideContigLayout = struct {
    codes_offset: u64,
    codes_bytes: u64,
    scales_offset: u64,
    scales_bytes: u64,
    total_bytes: u64,
    token_codes_stride: u64,
    token_scale_stride: u64,
};

pub fn computeFp4SideContigLayout(
    seq_len: u32,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
) !Fp4SideContigLayout {
    if (seq_len == 0 or num_layers == 0 or num_kv_heads == 0 or head_dim == 0 or (head_dim & 15) != 0) {
        return error.InvalidArg;
    }
    const tok_codes: u64 = @as(u64, num_layers) * 2 * @as(u64, num_kv_heads) * @as(u64, head_dim >> 1);
    const tok_scales: u64 = @as(u64, num_layers) * 2 * @as(u64, num_kv_heads) * @as(u64, head_dim >> 4);
    const codes_bytes = @as(u64, seq_len) * tok_codes;
    const scales_offset = (codes_bytes + 63) & ~@as(u64, 63);
    const scales_bytes = @as(u64, seq_len) * tok_scales;
    return .{
        .codes_offset = 0,
        .codes_bytes = codes_bytes,
        .scales_offset = scales_offset,
        .scales_bytes = scales_bytes,
        .total_bytes = scales_offset + scales_bytes,
        .token_codes_stride = tok_codes,
        .token_scale_stride = tok_scales,
    };
}

pub const KvError = error{
    InvalidArg,
    IoError,
    BadMagic,
    BadCrc,
    Unsupported,
    KeyMismatch,
    OutOfMemory,
};

pub fn writeFile(alloc: std.mem.Allocator, file_path: [:0]const u8, meta: KvMeta, payload: []const u8) KvError!void {
    const stripe_b = if (meta.stripe_bytes == 0) KV_STRIPE_BYTES else meta.stripe_bytes;
    if (stripe_b < 4096 or (stripe_b & 4095) != 0) return error.InvalidArg;

    const stripe_count: u32 = if (payload.len == 0)
        0
    else
        @intCast((@as(u64, payload.len) + @as(u64, stripe_b) - 1) / @as(u64, stripe_b));

    const stripe_crcs = alloc.alloc(u32, stripe_count) catch return error.OutOfMemory;
    defer alloc.free(stripe_crcs);
    for (stripe_crcs, 0..) |*slot, i| {
        const off = i * @as(usize, stripe_b);
        const end = @min(payload.len, off + @as(usize, stripe_b));
        slot.* = loader.crc32c(payload[off..end], 0);
    }

    var kvp = meta.kv_profile;
    kvp.profile_crc32c = kvp.computeCrc();
    if (!kvp.isValid()) return error.InvalidArg;

    const payload_off: u64 = KV_HEADER_BYTES;
    const crc_off: u64 = (payload_off + @as(u64, payload.len) + 3) & ~@as(u64, 3);

    var hdr: KvFileHeader = std.mem.zeroes(KvFileHeader);
    hdr.magic = KV_MAGIC;
    hdr.version = KV_VERSION;
    hdr.header_bytes = KV_HEADER_BYTES;
    hdr.flags = meta.flags;
    hdr.target_weights_sha256 = meta.key.target_weights_sha256;
    hdr.kv_profile_crc32c = if (meta.key.kv_profile_crc32c != 0) meta.key.kv_profile_crc32c else kvp.profile_crc32c;
    hdr.layout_kind = @backingInt(meta.layout_kind);
    hdr.engine_kv_abi_hash = meta.key.engine_kv_abi_hash;
    hdr.tokenizer_template_hash = meta.key.tokenizer_template_hash;
    hdr.prefix_xxh3_128 = meta.key.prefix_xxh3_128;
    hdr.kv_profile = kvp;
    hdr.act_mode = meta.act_mode;
    hdr.parity_class = meta.parity_class;
    hdr.num_layers = meta.num_layers;
    hdr.num_kv_heads = meta.num_kv_heads;
    hdr.head_dim = meta.head_dim;
    hdr.seq_len = meta.seq_len;
    hdr.stripe_bytes = stripe_b;
    hdr.stripe_count = stripe_count;
    hdr.payload_offset = payload_off;
    hdr.payload_bytes = payload.len;
    hdr.stripe_crc_offset = crc_off;
    hdr.header_crc32c = loader.crc32c(std.mem.asBytes(&hdr), 0);

    var tmp_buf: [1024]u8 = undefined;
    const tmp_s = std.fmt.bufPrint(tmp_buf[0 .. tmp_buf.len - 1], "{s}.tmp", .{file_path}) catch return error.InvalidArg;
    tmp_buf[tmp_s.len] = 0;
    const tmp_path: [:0]const u8 = tmp_buf[0..tmp_s.len :0];

    const fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, KV_FILE_MODE);
    if (fd < 0) return error.IoError;
    if (std.c.fchmod(fd, KV_FILE_MODE) != 0) {
        _ = std.c.close(fd);
        _ = std.c.unlink(tmp_path.ptr);
        return error.IoError;
    }

    const hdr_bytes = std.mem.asBytes(&hdr);
    if (std.c.pwrite(fd, hdr_bytes.ptr, hdr_bytes.len, 0) != @as(isize, @intCast(hdr_bytes.len))) {
        _ = std.c.close(fd);
        _ = std.c.unlink(tmp_path.ptr);
        return error.IoError;
    }
    if (payload.len > 0) {
        if (std.c.pwrite(fd, payload.ptr, payload.len, @intCast(payload_off)) != @as(isize, @intCast(payload.len))) {
            _ = std.c.close(fd);
            _ = std.c.unlink(tmp_path.ptr);
            return error.IoError;
        }
    }
    if (stripe_count > 0) {
        const crc_bytes = std.mem.sliceAsBytes(stripe_crcs);
        if (std.c.pwrite(fd, crc_bytes.ptr, crc_bytes.len, @intCast(crc_off)) != @as(isize, @intCast(crc_bytes.len))) {
            _ = std.c.close(fd);
            _ = std.c.unlink(tmp_path.ptr);
            return error.IoError;
        }
    }
    _ = std.c.close(fd);
    if (std.c.rename(tmp_path.ptr, file_path.ptr) != 0) {
        _ = std.c.unlink(tmp_path.ptr);
        return error.IoError;
    }
}

pub const KvCacheReader = struct {
    mem: []align(std.heap.page_size_min) const u8,
    hdr: KvFileHeader,

    pub fn openChecked(file_path: [:0]const u8, expected_key: ?KvKey) KvError!KvCacheReader {
        const fd = std.c.open(file_path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.IoError;
        defer _ = std.c.close(fd);

        const st = fdStat(fd) orelse return error.BadMagic;
        if (st.size < KV_HEADER_BYTES) return error.BadMagic;
        const fsize: usize = @intCast(st.size);

        const mapped = posix.mmap(null, fsize, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0) catch
            return error.IoError;
        errdefer posix.munmap(mapped);

        var hdr: KvFileHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), mapped[0..KV_HEADER_BYTES]);
        if (hdr.magic != KV_MAGIC or hdr.version != KV_VERSION or hdr.header_bytes != KV_HEADER_BYTES) {
            return error.BadMagic;
        }
        const stored = hdr.header_crc32c;
        hdr.header_crc32c = 0;
        if (loader.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
        hdr.header_crc32c = stored;

        if (!hdr.kv_profile.isValid()) return error.BadCrc;
        _ = std.enums.fromInt(KvLayout, hdr.layout_kind) orelse return error.Unsupported;

        if (expected_key) |ek| {
            const matched =
                std.mem.eql(u8, &hdr.target_weights_sha256, &ek.target_weights_sha256) and
                hdr.kv_profile_crc32c == ek.kv_profile_crc32c and
                std.mem.eql(u8, &hdr.engine_kv_abi_hash, &ek.engine_kv_abi_hash) and
                std.mem.eql(u8, &hdr.tokenizer_template_hash, &ek.tokenizer_template_hash) and
                std.mem.eql(u8, &hdr.prefix_xxh3_128, &ek.prefix_xxh3_128);
            if (!matched) return error.KeyMismatch;
        }

        if (hdr.payload_offset < KV_HEADER_BYTES or
            (hdr.payload_offset & 4095) != 0 or
            hdr.payload_offset > fsize or
            hdr.payload_bytes > fsize - hdr.payload_offset or
            hdr.stripe_bytes < 4096 or
            (hdr.stripe_bytes & 4095) != 0)
        {
            return error.InvalidArg;
        }
        const exp_stripes: u64 = if (hdr.payload_bytes == 0) 0 else (hdr.payload_bytes + hdr.stripe_bytes - 1) / hdr.stripe_bytes;
        if (exp_stripes != hdr.stripe_count) return error.InvalidArg;
        const crc_bytes = @as(u64, hdr.stripe_count) * 4;
        if (hdr.stripe_crc_offset < hdr.payload_offset + hdr.payload_bytes or
            hdr.stripe_crc_offset > fsize or
            crc_bytes > fsize - hdr.stripe_crc_offset)
        {
            return error.InvalidArg;
        }
        if (hdr.token_ids_count > 0) {
            const tid_bytes: u64 = @as(u64, hdr.token_ids_count) * 4;
            if (hdr.token_ids_offset < hdr.stripe_crc_offset + crc_bytes or
                hdr.token_ids_offset > fsize or
                tid_bytes > fsize - hdr.token_ids_offset)
            {
                return error.InvalidArg;
            }
            const tid_slice = mapped[@intCast(hdr.token_ids_offset)..@intCast(hdr.token_ids_offset + tid_bytes)];
            if (loader.crc32c(tid_slice, 0) != hdr.token_ids_crc32c) return error.BadCrc;
        }

        return .{ .mem = mapped, .hdr = hdr };
    }

    pub fn close(self: *KvCacheReader) void {
        posix.munmap(self.mem);
    }

    pub fn payload(self: *const KvCacheReader) []const u8 {
        const start: usize = @intCast(self.hdr.payload_offset);
        const len: usize = @intCast(self.hdr.payload_bytes);
        return self.mem[start .. start + len];
    }

    pub fn verifyStripe(self: *const KvCacheReader, stripe_idx: u32) KvError!void {
        if (stripe_idx >= self.hdr.stripe_count) return error.InvalidArg;
        const p = self.payload();
        const off = @as(usize, stripe_idx) * @as(usize, self.hdr.stripe_bytes);
        const end = @min(p.len, off + @as(usize, self.hdr.stripe_bytes));
        const crc_pos: usize = @intCast(self.hdr.stripe_crc_offset + @as(u64, stripe_idx) * 4);
        const stored = std.mem.readInt(u32, self.mem[crc_pos..][0..4], .little);
        if (loader.crc32c(p[off..end], 0) != stored) return error.BadCrc;
    }

    pub fn verifyAllStripes(self: *const KvCacheReader) KvError!void {
        var i: u32 = 0;
        while (i < self.hdr.stripe_count) : (i += 1) {
            try self.verifyStripe(i);
        }
    }
};

/// Scan-resistant ARC (T1/T2 + B1/B2) quota tracker for `.sioq-kv` prefix cache eviction.
pub const ArcQuota = struct {
    const Entry = struct {
        key_id: u64,
        bytes: u64,
    };

    alloc: std.mem.Allocator,
    max_bytes: u64,
    p_target: u64,
    t1: std.ArrayList(Entry) = .empty, // recency resident (tail = MRU, idx 0 = LRU)
    t2: std.ArrayList(Entry) = .empty, // frequency resident
    b1: std.ArrayList(Entry) = .empty, // recency ghost
    b2: std.ArrayList(Entry) = .empty, // frequency ghost
    t1_bytes: u64 = 0,
    t2_bytes: u64 = 0,
    b1_bytes: u64 = 0,
    b2_bytes: u64 = 0,

    pub fn init(alloc: std.mem.Allocator, max_bytes: u64) ArcQuota {
        return .{
            .alloc = alloc,
            .max_bytes = max_bytes,
            .p_target = 0, // Canonical ARC starts at p=0 so one-time scans never evict T2
        };
    }

    pub fn deinit(self: *ArcQuota) void {
        self.t1.deinit(self.alloc);
        self.t2.deinit(self.alloc);
        self.b1.deinit(self.alloc);
        self.b2.deinit(self.alloc);
    }

    pub fn residentBytes(self: *const ArcQuota) u64 {
        return self.t1_bytes + self.t2_bytes;
    }

    pub fn contains(self: *const ArcQuota, key_id: u64) bool {
        return findIdx(self.t1.items, key_id) != null or findIdx(self.t2.items, key_id) != null;
    }

    /// Touch or insert key_id. Returns true on resident hit, false on miss.
    pub fn touch(self: *ArcQuota, key_id: u64, entry_bytes: u64, evicted: *std.ArrayList(u64)) !bool {
        if (entry_bytes == 0 or entry_bytes > self.max_bytes) return false;

        if (findIdx(self.t1.items, key_id)) |idx| {
            const e = self.t1.orderedRemove(idx);
            self.t1_bytes -= e.bytes;
            try self.t2.append(self.alloc, .{ .key_id = key_id, .bytes = entry_bytes });
            self.t2_bytes += entry_bytes;
            return true;
        }
        if (findIdx(self.t2.items, key_id)) |idx| {
            const e = self.t2.orderedRemove(idx);
            self.t2_bytes -= e.bytes;
            try self.t2.append(self.alloc, .{ .key_id = key_id, .bytes = entry_bytes });
            self.t2_bytes += entry_bytes;
            return true;
        }
        if (findIdx(self.b1.items, key_id)) |idx| {
            const e = self.b1.orderedRemove(idx);
            self.b1_bytes -= e.bytes;
            const delta = if (self.b1_bytes >= self.b2_bytes or self.b1_bytes == 0)
                entry_bytes
            else
                (self.b2_bytes / self.b1_bytes) * entry_bytes;
            self.p_target = @min(self.max_bytes, self.p_target + delta);
            while (self.residentBytes() + entry_bytes > self.max_bytes and (self.t1.items.len + self.t2.items.len) > 0) {
                try self.replaceOne(false, evicted);
            }
            try self.t2.append(self.alloc, .{ .key_id = key_id, .bytes = entry_bytes });
            self.t2_bytes += entry_bytes;
            self.trimGhosts();
            return false;
        }
        if (findIdx(self.b2.items, key_id)) |idx| {
            const e = self.b2.orderedRemove(idx);
            self.b2_bytes -= e.bytes;
            const delta = if (self.b2_bytes >= self.b1_bytes or self.b2_bytes == 0)
                entry_bytes
            else
                (self.b1_bytes / self.b2_bytes) * entry_bytes;
            self.p_target = if (delta >= self.p_target) 0 else self.p_target - delta;
            while (self.residentBytes() + entry_bytes > self.max_bytes and (self.t1.items.len + self.t2.items.len) > 0) {
                try self.replaceOne(true, evicted);
            }
            try self.t2.append(self.alloc, .{ .key_id = key_id, .bytes = entry_bytes });
            self.t2_bytes += entry_bytes;
            self.trimGhosts();
            return false;
        }

        while (self.residentBytes() + entry_bytes > self.max_bytes and (self.t1.items.len + self.t2.items.len) > 0) {
            try self.replaceOne(false, evicted);
        }
        try self.t1.append(self.alloc, .{ .key_id = key_id, .bytes = entry_bytes });
        self.t1_bytes += entry_bytes;
        self.trimGhosts();
        return false;
    }

    fn replaceOne(self: *ArcQuota, in_b2: bool, evicted: *std.ArrayList(u64)) !void {
        const evict_t1 = self.t1.items.len > 0 and
            (self.t1_bytes > self.p_target or (in_b2 and self.t1_bytes == self.p_target) or self.t2.items.len == 0);
        if (evict_t1) {
            const victim = self.t1.orderedRemove(0);
            self.t1_bytes -= victim.bytes;
            try evicted.append(self.alloc, victim.key_id);
            try self.b1.append(self.alloc, victim);
            self.b1_bytes += victim.bytes;
        } else {
            const victim = self.t2.orderedRemove(0);
            self.t2_bytes -= victim.bytes;
            try evicted.append(self.alloc, victim.key_id);
            try self.b2.append(self.alloc, victim);
            self.b2_bytes += victim.bytes;
        }
    }

    fn trimGhosts(self: *ArcQuota) void {
        while (self.t1_bytes + self.b1_bytes > self.max_bytes and self.b1.items.len > 0) {
            const e = self.b1.orderedRemove(0);
            self.b1_bytes -= e.bytes;
        }
        while (self.t1_bytes + self.t2_bytes + self.b1_bytes + self.b2_bytes > 2 * self.max_bytes and self.b2.items.len > 0) {
            const e = self.b2.orderedRemove(0);
            self.b2_bytes -= e.bytes;
        }
    }

    fn findIdx(items: []const Entry, key_id: u64) ?usize {
        for (items, 0..) |e, i| {
            if (e.key_id == key_id) return i;
        }
        return null;
    }
};

test "siokv_cache roundtrip, 0600 mode, mismatch refusal, stripe crc, and ARC scan resistance" {
    const alloc = std.testing.allocator;
    const path = "/tmp/sioq_zig_kv_test.sioq-kv";
    defer _ = std.c.unlink(path);

    const lay = try computeFp4SideContigLayout(64, 4, 8, 128);
    try std.testing.expectEqual(@as(u64, 64 * 4 * 2 * 8 * 64), lay.codes_bytes);
    try std.testing.expectEqual(@as(u64, 64 * 4 * 2 * 8 * 8), lay.scales_bytes);

    var kvp = loader.KvProfile{
        .global_k_fmt = 4,
        .global_v_fmt = 5,
        .swa_kv_fmt = 1,
        .flags = 0x06,
        .auto_q8_ctx_thr = 32768,
        .swa_window = 4096,
        .profile_crc32c = 0,
    };
    kvp.profile_crc32c = kvp.computeCrc();

    const key = KvKey{
        .target_weights_sha256 = @splat(0x11),
        .kv_profile_crc32c = kvp.profile_crc32c,
        .engine_kv_abi_hash = @splat(0x22),
        .tokenizer_template_hash = @splat(0x33),
        .prefix_xxh3_128 = @splat(0x44),
    };

    const payload_buf = try alloc.alloc(u8, @intCast(lay.total_bytes));
    defer alloc.free(payload_buf);
    for (payload_buf, 0..) |*b, i| b.* = @intCast((i * 31 + 7) & 0xFF);

    try writeFile(alloc, path, .{
        .key = key,
        .kv_profile = kvp,
        .layout_kind = .side_contig_fp4,
        .num_layers = 4,
        .num_kv_heads = 8,
        .head_dim = 128,
        .seq_len = 64,
    }, payload_buf);

    // Verify 0600 permissions
    {
        const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        defer _ = std.c.close(fd);
        const mode: std.c.mode_t = blk: {
            if (@import("builtin").os.tag == .linux) {
                var sx: std.os.linux.Statx = undefined;
                try std.testing.expectEqual(@as(c_int, 0), std.c.statx(fd, "", 0x1000, .{ .MODE = true }, &sx));
                break :blk @intCast(sx.mode);
            } else {
                var sb: std.c.Stat = undefined;
                try std.testing.expectEqual(@as(c_int, 0), std.c.fstat(fd, &sb));
                break :blk sb.mode;
            }
        };
        try std.testing.expectEqual(@as(std.c.mode_t, 0o600), mode & 0o777);
    }

    // Matching key opens & verifies all stripes
    var reader = try KvCacheReader.openChecked(path, key);
    defer reader.close();
    try reader.verifyAllStripes();
    try std.testing.expectEqualSlices(u8, payload_buf, reader.payload());

    // Different engine_kv_abi_hash MUST be refused with error.KeyMismatch!
    var bad_key = key;
    bad_key.engine_kv_abi_hash[0] ^= 0xFF;
    try std.testing.expectError(error.KeyMismatch, KvCacheReader.openChecked(path, bad_key));

    // ARC scan-resistance test: frequent system prompts in T2 survive a one-time scan
    var arc = ArcQuota.init(alloc, 400);
    defer arc.deinit();
    var evicted: std.ArrayList(u64) = .empty;
    defer evicted.deinit(alloc);

    _ = try arc.touch(1, 100, &evicted);
    _ = try arc.touch(2, 100, &evicted);
    try std.testing.expect(try arc.touch(1, 100, &evicted)); // promote 1 -> T2
    try std.testing.expect(try arc.touch(2, 100, &evicted)); // promote 2 -> T2
    // Stream 6 one-time scan entries (100 B each) -> should evict each other in T1, preserving T2!
    var scan_k: u64 = 100;
    while (scan_k < 106) : (scan_k += 1) {
        _ = try arc.touch(scan_k, 100, &evicted);
    }
    try std.testing.expect(arc.contains(1));
    try std.testing.expect(arc.contains(2));
    try std.testing.expect(arc.residentBytes() <= 400);
}
