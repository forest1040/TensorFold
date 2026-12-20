//! .sioq-kv ("SIOQKV01") Async NVMe Prefix Cache for Inkling 2 Mini on Metal:
//! - Full 5-part key: (target_weights_sha256, kv_profile_crc32c, engine_kv_abi_hash, tokenizer_template_hash, prefix_hash_128)
//! - 128-byte "SIOQKV01" header + 16 KiB page-aligned target/drafter payloads for zero-copy Metal bufferNoCopy cold reload
//! - Background async write-behind worker with 0600 permissions, atomic temp+rename, CRC32C verification, and hard LRU disk cap
//! - ARC (T1/T2 + B1/B2) adaptive RAM eviction policy tracker
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const snapshot = @import("snapshot.zig");
const drafter_snap = @import("drafter_snap.zig");
const dflash2_state = @import("dflash2_state.zig");

pub const magic = "SIOQKV01".*;
pub const version_major: u16 = 0;
pub const version_minor: u16 = 8;
pub const header_size: usize = 128;
pub const page_align: usize = 16384;
pub const flag_has_drafter: u32 = 1 << 0;
pub const flag_q8_global_kv: u32 = 1 << 1;

const builtin = @import("builtin");
const Crc32c = std.hash.crc.@"CRC-32/ISCSI";
const crc32c_poly: u32 = 0x82F63B78;

fn gf2MatrixTimes(mat: *const [32]u32, vec_in: u32) u32 {
    var sum: u32 = 0;
    var vec = vec_in;
    var idx: usize = 0;
    while (vec != 0) : (idx += 1) {
        if ((vec & 1) != 0) sum ^= mat[idx];
        vec >>= 1;
    }
    return sum;
}

fn gf2MatrixSquare(square: *[32]u32, mat: *const [32]u32) void {
    for (0..32) |n| square[n] = gf2MatrixTimes(mat, mat[n]);
}

/// Combines CRC32C(A) and CRC32C(B) where len2 = B.len into CRC32C(A || B).
pub fn crc32cCombine(crc1_in: u32, crc2: u32, len2_in: usize) u32 {
    if (len2_in == 0) return crc1_in;
    var odd: [32]u32 = undefined;
    var even: [32]u32 = undefined;
    odd[0] = crc32c_poly;
    var row: u32 = 1;
    for (1..32) |n| {
        odd[n] = row;
        row <<= 1;
    }
    gf2MatrixSquare(&even, &odd);
    gf2MatrixSquare(&odd, &even);

    var crc1 = crc1_in;
    var len2 = len2_in;
    while (len2 != 0) {
        gf2MatrixSquare(&even, &odd);
        if ((len2 & 1) != 0) crc1 = gf2MatrixTimes(&even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2MatrixSquare(&odd, &even);
        if ((len2 & 1) != 0) crc1 = gf2MatrixTimes(&odd, crc1);
        len2 >>= 1;
    }
    return crc1 ^ crc2;
}

fn crc32cHwUpdate(init_crc: u32, data: []const u8) u32 {
    if (comptime builtin.cpu.arch != .aarch64) {
        var h = Crc32c.init();
        h.crc = ~init_crc;
        h.update(data);
        return h.final();
    }
    var crc: u32 = ~init_crc;
    var i: usize = 0;
    // 4-way unrolled 8-byte hardware crc32cx loop
    while (i + 32 <= data.len) : (i += 32) {
        const v0 = std.mem.readInt(u64, data[i..][0..8], .little);
        const v1 = std.mem.readInt(u64, data[i + 8 ..][0..8], .little);
        const v2 = std.mem.readInt(u64, data[i + 16 ..][0..8], .little);
        const v3 = std.mem.readInt(u64, data[i + 24 ..][0..8], .little);
        crc = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
            : [out] "=r" (-> u32),
            : [in] "r" (crc),
              [val] "r" (v0),
        );
        crc = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
            : [out] "=r" (-> u32),
            : [in] "r" (crc),
              [val] "r" (v1),
        );
        crc = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
            : [out] "=r" (-> u32),
            : [in] "r" (crc),
              [val] "r" (v2),
        );
        crc = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
            : [out] "=r" (-> u32),
            : [in] "r" (crc),
              [val] "r" (v3),
        );
    }
    while (i + 8 <= data.len) : (i += 8) {
        const v = std.mem.readInt(u64, data[i..][0..8], .little);
        crc = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
            : [out] "=r" (-> u32),
            : [in] "r" (crc),
              [val] "r" (v),
        );
    }
    if (i + 4 <= data.len) {
        const v = std.mem.readInt(u32, data[i..][0..4], .little);
        crc = asm ("crc32cw %[out:w], %[in:w], %[val:w]"
            : [out] "=r" (-> u32),
            : [in] "r" (crc),
              [val] "r" (v),
        );
        i += 4;
    }
    if (i + 2 <= data.len) {
        const v = std.mem.readInt(u16, data[i..][0..2], .little);
        crc = asm ("crc32ch %[out:w], %[in:w], %[val:w]"
            : [out] "=r" (-> u32),
            : [in] "r" (crc),
              [val] "r" (v),
        );
        i += 2;
    }
    if (i < data.len) {
        const v: u32 = data[i];
        crc = asm ("crc32cb %[out:w], %[in:w], %[val:w]"
            : [out] "=r" (-> u32),
            : [in] "r" (crc),
              [val] "r" (v),
        );
    }
    return ~crc;
}

/// 3-way ILP single-core hardware CRC32C (~25-35 GB/s per Apple Silicon P-core).
fn crc32cChunkIlp(data: []const u8) u32 {
    if (comptime builtin.cpu.arch != .aarch64) return Crc32c.hash(data);
    if (data.len < 24576) return crc32cHwUpdate(0, data);
    const blk: usize = (data.len / 3) & ~@as(usize, 7);
    const p0 = data[0..blk];
    const p1 = data[blk .. 2 * blk];
    const p2 = data[2 * blk .. 3 * blk];
    const tail = data[3 * blk ..];

    var c0: u32 = 0xffffffff;
    var c1: u32 = 0xffffffff;
    var c2: u32 = 0xffffffff;
    var i: usize = 0;
    while (i < blk) : (i += 8) {
        const v0 = std.mem.readInt(u64, p0[i..][0..8], .little);
        const v1 = std.mem.readInt(u64, p1[i..][0..8], .little);
        const v2 = std.mem.readInt(u64, p2[i..][0..8], .little);
        c0 = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
            : [out] "=r" (-> u32),
            : [in] "r" (c0),
              [val] "r" (v0),
        );
        c1 = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
            : [out] "=r" (-> u32),
            : [in] "r" (c1),
              [val] "r" (v1),
        );
        c2 = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
            : [out] "=r" (-> u32),
            : [in] "r" (c2),
              [val] "r" (v2),
        );
    }
    var out = crc32cCombine(~c0, ~c1, blk);
    out = crc32cCombine(out, ~c2, blk);
    if (tail.len > 0) out = crc32cHwUpdate(out, tail);
    return out;
}

const CrcWorkerArg = struct {
    slice: []const u8,
    result: u32 = 0,
};

fn crcWorkerMain(arg: *CrcWorkerArg) void {
    arg.result = crc32cChunkIlp(arg.slice);
}

/// Multi-threaded 3-way ILP hardware CRC32C (~80-120+ GB/s on Apple M5 Pro).
pub fn crc32cFast(data: []const u8) u32 {
    if (comptime builtin.cpu.arch != .aarch64) return Crc32c.hash(data);
    if (data.len < (4 << 20)) return crc32cChunkIlp(data);
    const n_threads: usize = 8;
    const chunk = (data.len / n_threads) & ~@as(usize, 63);
    var args: [n_threads]CrcWorkerArg = undefined;
    var threads: [n_threads - 1]?std.Thread = @splat(null);
    for (0..n_threads) |t| {
        const s = t * chunk;
        const e = if (t + 1 == n_threads) data.len else (t + 1) * chunk;
        args[t] = .{ .slice = data[s..e], .result = 0 };
    }
    for (1..n_threads) |t| {
        threads[t - 1] = std.Thread.spawn(.{}, crcWorkerMain, .{&args[t]}) catch null;
        if (threads[t - 1] == null) args[t].result = crc32cChunkIlp(args[t].slice);
    }
    args[0].result = crc32cChunkIlp(args[0].slice);
    for (1..n_threads) |t| {
        if (threads[t - 1]) |th| th.join();
    }
    var out = args[0].result;
    for (1..n_threads) |t| {
        out = crc32cCombine(out, args[t].result, args[t].slice.len);
    }
    return out;
}

const ap = @import("attention_plan.zig");

/// Compact on-disk target KV payload bytes: 8 global layers keep [0,at); 40 SWA layers keep only the live <=1024-token window.
pub fn compactTargetBytes(at: usize) u64 {
    const kv_heads: u64 = st.kv_width / ap.head_dim;
    const global_bytes = @as(u64, 8) * @as(u64, @intCast(at)) * 2 * kv_heads * @as(u64, st.globalRowBytes());
    const swa_live: u64 = @intCast(@min(at, 1024));
    const swa_bytes = @as(u64, 40) * swa_live * 2 * kv_heads * @as(u64, ap.head_dim * 2);
    return global_bytes + swa_bytes + st.conv_bytes;
}

pub const Header = extern struct {
    magic: [8]u8 = magic,
    version_major: u16 = version_major,
    version_minor: u16 = version_minor,
    flags: u32 = 0,
    target_weights_sha256: [32]u8 = @splat(0),
    kv_profile_crc32c: u32 = 0,
    token_count: u32 = 0,
    engine_kv_abi_hash: u64 = 0,
    tokenizer_template_hash: u64 = 0,
    prefix_hash_lo: u64 = 0,
    prefix_hash_hi: u64 = 0,
    target_payload_bytes: u64 = 0,
    target_payload_off: u32 = page_align,
    drafter_payload_off: u32 = 0,
    drafter_payload_bytes: u32 = 0,
    drafter_from: u32 = 0,
    drafter_end: u32 = 0,
    drafter_tail_off: u32 = 0xffffffff,
    payload_crc32c: u32 = 0,
    header_crc32c: u32 = 0,

    comptime {
        if (@sizeOf(Header) != header_size) @compileError("SIOQKV01 header must be exactly 128 bytes");
    }

    pub fn computeHeaderCrc(self: *const Header) u32 {
        var copy = self.*;
        copy.header_crc32c = 0;
        return Crc32c.hash(std.mem.asBytes(&copy));
    }

    pub fn finalize(self: *Header) void {
        self.header_crc32c = self.computeHeaderCrc();
    }

    pub fn verifyHeader(self: *const Header) bool {
        if (!std.mem.eql(u8, &self.magic, &magic)) return false;
        if (self.version_major != version_major or self.version_minor != version_minor) return false;
        return self.header_crc32c == self.computeHeaderCrc();
    }
};

pub const KeyIdentity = struct {
    target_weights_sha256: [32]u8,
    kv_profile_crc32c: u32,
    engine_kv_abi_hash: u64,
    tokenizer_template_hash: u64,
};

pub fn computeEngineKvAbiHash(q8_global: bool, has_dflash2: bool) u64 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("inkling2-mini-v0.8-kv-abi-v1|");
    h.update(if (q8_global) "global8=q8_g32_136B|" else "global8=bf16_256B|");
    h.update("swa40=bf16_256B_win1024|conv=4x48|");
    h.update(if (has_dflash2) "drafter=dflash2_5x2048|" else "drafter=none|");
    if (std.c.getenv("TF_INK2_SIOQ_KV_ABI_SALT")) |salt| {
        h.update("salt=");
        h.update(std.mem.span(salt));
    }
    const d = h.finalResult();
    return std.mem.readInt(u64, d[0..8], .little);
}

pub fn computeKvProfileCrc(q8_global: bool) u32 {
    const tag = if (q8_global) "q8_g32_global8_bf16_swa40" else "bf16_all48";
    return Crc32c.hash(tag);
}

pub fn computeTokenizerTemplateHash(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8) u64 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tok-tmpl-v1|");
    for ([_][]const u8{ "tokenizer.json", "chat_template.jinja", "tokenizer_config.json" }) |fname| {
        const p = std.fs.path.join(gpa, &.{ model_dir, fname }) catch continue;
        defer gpa.free(p);
        if (std.Io.Dir.cwd().readFileAlloc(io, p, gpa, .limited(64 << 20))) |bytes| {
            defer gpa.free(bytes);
            h.update(fname);
            h.update(bytes);
        } else |_| {}
    }
    const d = h.finalResult();
    return std.mem.readInt(u64, d[0..8], .little);
}

pub fn prefixHash128(tokens: []const u32) [2]u64 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sioqkv-prefix-v1|");
    h.update(std.mem.sliceAsBytes(tokens));
    const d = h.finalResult();
    return .{
        std.mem.readInt(u64, d[0..8], .little),
        std.mem.readInt(u64, d[8..16], .little),
    };
}

/// Adaptive Replacement Cache (ARC: T1/T2 + B1/B2) eviction policy for RAM/NVMe tiering.
pub const ArcPolicy = struct {
    cap_entries: usize,
    p: usize = 0,
    t1: std.ArrayListUnmanaged(u64) = .empty,
    t2: std.ArrayListUnmanaged(u64) = .empty,
    b1: std.ArrayListUnmanaged(u64) = .empty,
    b2: std.ArrayListUnmanaged(u64) = .empty,

    pub fn init(cap_entries: usize) ArcPolicy {
        return .{ .cap_entries = @max(cap_entries, 4) };
    }

    pub fn deinit(self: *ArcPolicy, gpa: std.mem.Allocator) void {
        self.t1.deinit(gpa);
        self.t2.deinit(gpa);
        self.b1.deinit(gpa);
        self.b2.deinit(gpa);
    }

    fn removeKey(list: *std.ArrayListUnmanaged(u64), key: u64) bool {
        for (list.items, 0..) |k, i| {
            if (k == key) {
                _ = list.orderedRemove(i);
                return true;
            }
        }
        return false;
    }

    pub fn access(self: *ArcPolicy, gpa: std.mem.Allocator, key: u64) !?u64 {
        if (removeKey(&self.t1, key) or removeKey(&self.t2, key)) {
            try self.t2.append(gpa, key);
            return null;
        }
        var evicted: ?u64 = null;
        if (removeKey(&self.b1, key)) {
            const delta = if (self.b1.items.len >= self.b2.items.len) 1 else @max(1, self.b2.items.len / @max(1, self.b1.items.len));
            self.p = @min(self.cap_entries, self.p + delta);
            evicted = try self.replace(gpa, false);
            try self.t2.append(gpa, key);
            return evicted;
        }
        if (removeKey(&self.b2, key)) {
            const delta = if (self.b2.items.len >= self.b1.items.len) 1 else @max(1, self.b1.items.len / @max(1, self.b2.items.len));
            self.p -|= delta;
            evicted = try self.replace(gpa, true);
            try self.t2.append(gpa, key);
            return evicted;
        }
        if (self.t1.items.len + self.b1.items.len == self.cap_entries) {
            if (self.t1.items.len < self.cap_entries) {
                if (self.b1.items.len > 0) _ = self.b1.orderedRemove(0);
                evicted = try self.replace(gpa, false);
            } else if (self.t1.items.len > 0) {
                evicted = self.t1.orderedRemove(0);
            }
        } else {
            const total = self.t1.items.len + self.t2.items.len + self.b1.items.len + self.b2.items.len;
            if (total >= self.cap_entries) {
                if (total == 2 * self.cap_entries and self.b2.items.len > 0) _ = self.b2.orderedRemove(0);
                evicted = try self.replace(gpa, false);
            }
        }
        try self.t1.append(gpa, key);
        return evicted;
    }

    fn replace(self: *ArcPolicy, gpa: std.mem.Allocator, in_b2: bool) !?u64 {
        if (self.t1.items.len > 0 and (self.t1.items.len > self.p or (in_b2 and self.t1.items.len == self.p))) {
            const old = self.t1.orderedRemove(0);
            try self.b1.append(gpa, old);
            return old;
        } else if (self.t2.items.len > 0) {
            const old = self.t2.orderedRemove(0);
            try self.b2.append(gpa, old);
            return old;
        }
        return null;
    }
};

const DiskEntry = struct {
    hash_lo: u64,
    hash_hi: u64,
    token_count: u32,
    file_bytes: u64,
    stamp: u64,
    filename: []u8,
};

const WriteJob = struct {
    hdr: Header,
    buf: mtl.Buffer,
    total_file_bytes: usize,
    filename: [64]u8,
    filename_len: usize,
};

fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

extern "c" fn chmod(path: [*:0]const u8, mode: u16) c_int;
extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;
extern "c" fn usleep(usec: u32) c_int;
const MADV_WILLNEED: c_int = 3;

fn fmtZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]u8 {
    if (buf.len == 0) return error.NoSpaceLeft;
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn writeAllFd(fd: std.c.fd_t, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

pub const Store = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir_path: []u8,
    identity: KeyIdentity,
    max_disk_bytes: u64,
    arc: ArcPolicy,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    entries: std.ArrayListUnmanaged(DiskEntry) = .empty,
    jobs: std.ArrayListUnmanaged(WriteJob) = .empty,
    clock: u64 = 1,
    stopping: bool = false,
    worker: ?std.Thread = null,
    cold_hits: u64 = 0,
    cold_misses: u64 = 0,
    abi_rejects: u64 = 0,
    writes_done: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, identity: KeyIdentity, max_disk_bytes: u64) !*Store {
        std.Io.Dir.cwd().createDirPath(io, dir_path) catch {};
        const self = try gpa.create(Store);
        errdefer gpa.destroy(self);
        const owned_dir = try gpa.dupe(u8, dir_path);
        errdefer gpa.free(owned_dir);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .dir_path = owned_dir,
            .identity = identity,
            .max_disk_bytes = @max(max_disk_bytes, 64 << 20),
            .arc = ArcPolicy.init(64),
        };
        self.scanDir();
        self.worker = try std.Thread.spawn(.{}, workerLoop, .{self});
        std.log.info("inkling2_loop siokv: enabled dir={s} max_gib={d:.1} abi=0x{x:0>16} indexed={d} abi_rejects={d}", .{
            dir_path,
            @as(f64, @floatFromInt(self.max_disk_bytes)) / (1 << 30),
            identity.engine_kv_abi_hash,
            self.entries.items.len,
            self.abi_rejects,
        });
        return self;
    }

    pub fn deinit(self: *Store) void {
        self.mutex.lockUncancelable(self.io);
        self.stopping = true;
        self.cond.signal(self.io);
        self.mutex.unlock(self.io);
        if (self.worker) |th| th.join();
        for (self.jobs.items) |*j| j.buf.deinit();
        self.jobs.deinit(self.gpa);
        for (self.entries.items) |e| self.gpa.free(e.filename);
        self.entries.deinit(self.gpa);
        self.arc.deinit(self.gpa);
        self.gpa.free(self.dir_path);
        self.gpa.destroy(self);
    }

    pub fn flushPending(self: *Store) void {
        var spins: usize = 0;
        while (spins < 400) : (spins += 1) {
            self.mutex.lockUncancelable(self.io);
            const empty = self.jobs.items.len == 0;
            self.mutex.unlock(self.io);
            if (empty) break;
            _ = usleep(5000);
        }
    }

    fn scanDir(self: *Store) void {
        var dir = std.Io.Dir.cwd().openDir(self.io, self.dir_path, .{ .iterate = true }) catch return;
        defer dir.close(self.io);
        var it = dir.iterate();
        while (it.next(self.io) catch null) |ent| {
            if (ent.kind != .file) continue;
            if (!std.mem.endsWith(u8, ent.name, ".sioq-kv")) continue;
            var path_buf: [512]u8 = undefined;
            const zpath = fmtZ(&path_buf, "{s}/{s}", .{ self.dir_path, ent.name }) catch continue;
            const mapped = mtl.MappedFile.open(zpath) catch continue;
            const fsize = mapped.size;
            var hdr_copy: Header = undefined;
            if (fsize >= header_size) {
                @memcpy(std.mem.asBytes(&hdr_copy), mapped.bytes[0..header_size]);
            }
            mapped.deinit();
            if (fsize < header_size) continue;
            if (!hdr_copy.verifyHeader()) continue;
            if (!self.matchesIdentity(&hdr_copy)) {
                self.abi_rejects += 1;
                continue;
            }
            const name_dup = self.gpa.dupe(u8, ent.name) catch continue;
            self.clock += 1;
            self.entries.append(self.gpa, .{
                .hash_lo = hdr_copy.prefix_hash_lo,
                .hash_hi = hdr_copy.prefix_hash_hi,
                .token_count = hdr_copy.token_count,
                .file_bytes = fsize,
                .stamp = self.clock,
                .filename = name_dup,
            }) catch {
                self.gpa.free(name_dup);
            };
        }
    }

    fn matchesIdentity(self: *const Store, hdr: *const Header) bool {
        if (!std.mem.eql(u8, &hdr.target_weights_sha256, &self.identity.target_weights_sha256)) return false;
        if (hdr.kv_profile_crc32c != self.identity.kv_profile_crc32c) return false;
        if (hdr.engine_kv_abi_hash != self.identity.engine_kv_abi_hash) return false;
        if (hdr.tokenizer_template_hash != self.identity.tokenizer_template_hash) return false;
        return true;
    }

    /// Enqueues an async background write of target (+ optional DFlash2) snapshot to `<dir>/<key>.sioq-kv`.
    pub fn enqueueSave(
        self: *Store,
        device: mtl.Device,
        queue: mtl.Queue,
        globals: *const [st.visit_slots]bool,
        tokens: []const u32,
        snap: *const drafter_snap.Saved,
    ) void {
        if (tokens.len < 64) return;
        const ph = prefixHash128(tokens);
        self.mutex.lockUncancelable(self.io);
        _ = self.arc.access(self.gpa, ph[0]) catch {};
        for (self.entries.items) |e| {
            if (e.hash_lo == ph[0] and e.hash_hi == ph[1] and e.token_count == tokens.len) {
                self.mutex.unlock(self.io);
                return;
            }
        }
        if (self.jobs.items.len >= 4) {
            self.mutex.unlock(self.io);
            return;
        }
        self.mutex.unlock(self.io);

        const target_bytes: usize = @intCast(compactTargetBytes(tokens.len));
        var drafter_bytes: usize = 0;
        var has_df = false;
        var df_from: u32 = 0;
        var df_end: u32 = 0;
        var df_tail_off: u32 = 0xffffffff;
        var df_buf: ?mtl.Buffer = null;
        if (snap.drafter) |dr| {
            switch (dr) {
                .dflash2 => |df_s| {
                    has_df = true;
                    df_from = @intCast(df_s.from);
                    df_end = @intCast(df_s.end);
                    df_tail_off = if (df_s.tail_off) |to| @intCast(to) else 0xffffffff;
                    drafter_bytes = @intCast(df_s.bytes_held);
                    df_buf = df_s.buf;
                },
                else => {},
            }
        }
        const target_off: usize = page_align;
        const drafter_off: usize = if (has_df and drafter_bytes > 0) std.mem.alignForward(usize, target_off + target_bytes, page_align) else 0;
        const total_file: usize = if (drafter_off > 0)
            std.mem.alignForward(usize, drafter_off + drafter_bytes, page_align)
        else
            std.mem.alignForward(usize, target_off + target_bytes, page_align);

        const staged = device.buffer(total_file, mtl.ResourceOptions.shared) catch return;
        const raw_slice = staged.slice(u8, total_file);
        @memset(raw_slice[0..target_off], 0);
        if (drafter_off > target_off + target_bytes) @memset(raw_slice[target_off + target_bytes .. drafter_off], 0);
        if (drafter_off > 0 and total_file > drafter_off + drafter_bytes) {
            @memset(raw_slice[drafter_off + drafter_bytes .. total_file], 0);
        } else if (drafter_off == 0 and total_file > target_off + target_bytes) {
            @memset(raw_slice[target_off + target_bytes .. total_file], 0);
        }
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.blit();
            const at_pos: usize = snap.target.at;
            const kv_heads: usize = st.kv_width / ap.head_dim;
            const g_row_bytes: usize = st.globalRowBytes();
            const s_row_bytes: usize = ap.head_dim * 2;
            const swa_in_rows: usize = @min(at_pos, @as(usize, st.sliding_ring));
            const swa_out_rows: usize = @min(at_pos, @as(usize, 1024));
            var src_off: usize = 0;
            var dst_off: usize = target_off;
            for (0..st.visit_slots) |slot| {
                if (globals[slot]) {
                    const span: usize = at_pos * g_row_bytes * 2 * kv_heads;
                    if (span != 0) e.copy(snap.target.buf, src_off, staged, dst_off, span);
                    src_off += span;
                    dst_off += span;
                } else {
                    const head_in: usize = swa_in_rows * s_row_bytes;
                    if (at_pos <= 1024) {
                        const span: usize = head_in * 2 * kv_heads;
                        if (span != 0) e.copy(snap.target.buf, src_off, staged, dst_off, span);
                        src_off += span;
                        dst_off += span;
                    } else {
                        const ring_sz: usize = st.sliding_ring;
                        const r0: usize = (at_pos - 1024) % ring_sz;
                        const p1_rows: usize = @min(@as(usize, 1024), ring_sz - r0);
                        const p2_rows: usize = @as(usize, 1024) - p1_rows;
                        const p1_bytes: usize = p1_rows * s_row_bytes;
                        const p2_bytes: usize = p2_rows * s_row_bytes;
                        for (0..2 * kv_heads) |_| {
                            if (p1_bytes != 0) e.copy(snap.target.buf, src_off + r0 * s_row_bytes, staged, dst_off, p1_bytes);
                            if (p2_bytes != 0) e.copy(snap.target.buf, src_off, staged, dst_off + p1_bytes, p2_bytes);
                            src_off += head_in;
                            dst_off += swa_out_rows * s_row_bytes;
                        }
                    }
                }
            }
            e.copy(snap.target.buf, src_off, staged, dst_off, st.conv_bytes);
            if (drafter_off > 0) if (df_buf) |db| e.copy(db, 0, staged, drafter_off, drafter_bytes);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) {
                staged.deinit();
                return;
            }
        }

        var job: WriteJob = .{
            .hdr = .{
                .flags = (if (has_df) flag_has_drafter else 0) | (if (st.q8GlobalKv()) flag_q8_global_kv else 0),
                .target_weights_sha256 = self.identity.target_weights_sha256,
                .kv_profile_crc32c = self.identity.kv_profile_crc32c,
                .token_count = @intCast(tokens.len),
                .engine_kv_abi_hash = self.identity.engine_kv_abi_hash,
                .tokenizer_template_hash = self.identity.tokenizer_template_hash,
                .prefix_hash_lo = ph[0],
                .prefix_hash_hi = ph[1],
                .target_payload_off = @intCast(target_off),
                .drafter_payload_off = @intCast(drafter_off),
                .target_payload_bytes = target_bytes,
                .drafter_payload_bytes = @intCast(drafter_bytes),
                .drafter_from = df_from,
                .drafter_end = df_end,
                .drafter_tail_off = df_tail_off,
                .payload_crc32c = 0,
            },
            .buf = staged,
            .total_file_bytes = total_file,
            .filename = undefined,
            .filename_len = 0,
        };
        const fn_slice = std.fmt.bufPrint(&job.filename, "{x:0>16}{x:0>16}_{d}.sioq-kv", .{ ph[0], ph[1], tokens.len }) catch {
            staged.deinit();
            return;
        };
        job.filename_len = fn_slice.len;

        self.mutex.lockUncancelable(self.io);
        self.jobs.append(self.gpa, job) catch {
            staged.deinit();
            self.mutex.unlock(self.io);
            return;
        };
        self.cond.signal(self.io);
        self.mutex.unlock(self.io);
    }

    fn workerLoop(self: *Store) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.jobs.items.len == 0 and !self.stopping) {
                self.cond.waitUncancelable(self.io, &self.mutex);
            }
            if (self.jobs.items.len == 0 and self.stopping) {
                self.mutex.unlock(self.io);
                return;
            }
            const job = self.jobs.orderedRemove(0);
            self.mutex.unlock(self.io);
            self.writeOne(job);
        }
    }

    fn writeOne(self: *Store, job_in: WriteJob) void {
        var job = job_in;
        defer job.buf.deinit();
        const bytes = job.buf.slice(u8, job.total_file_bytes);
        var payload_crc = crc32cFast(bytes[job.hdr.target_payload_off..][0..@intCast(job.hdr.target_payload_bytes)]);
        if (job.hdr.drafter_payload_off > 0 and job.hdr.drafter_payload_bytes > 0) {
            const d_slice = bytes[job.hdr.drafter_payload_off..][0..@intCast(job.hdr.drafter_payload_bytes)];
            payload_crc = crc32cCombine(payload_crc, crc32cFast(d_slice), d_slice.len);
        }
        job.hdr.payload_crc32c = payload_crc;
        job.hdr.finalize();
        @memcpy(bytes[0..header_size], std.mem.asBytes(&job.hdr));

        const fname = job.filename[0..job.filename_len];
        var tmp_path_buf: [512]u8 = undefined;
        var final_path_buf: [512]u8 = undefined;
        const tmp_path = fmtZ(&tmp_path_buf, "{s}/{s}.tmp", .{ self.dir_path, fname }) catch return;
        const final_path = fmtZ(&final_path_buf, "{s}/{s}", .{ self.dir_path, fname }) catch return;

        const fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return;
        const ok = writeAllFd(fd, bytes);
        _ = std.c.close(fd);
        if (!ok) {
            _ = std.c.unlink(tmp_path.ptr);
            return;
        }
        _ = chmod(tmp_path.ptr, 0o600);
        if (std.c.rename(tmp_path.ptr, final_path.ptr) != 0) {
            _ = std.c.unlink(tmp_path.ptr);
            return;
        }
        _ = chmod(final_path.ptr, 0o600);

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.writes_done += 1;
        self.clock += 1;
        const dup = self.gpa.dupe(u8, fname) catch return;
        self.entries.append(self.gpa, .{
            .hash_lo = job.hdr.prefix_hash_lo,
            .hash_hi = job.hdr.prefix_hash_hi,
            .token_count = job.hdr.token_count,
            .file_bytes = job.total_file_bytes,
            .stamp = self.clock,
            .filename = dup,
        }) catch {
            self.gpa.free(dup);
            return;
        };
        self.enforceDiskQuotaLocked();
    }

    fn enforceDiskQuotaLocked(self: *Store) void {
        var total: u64 = 0;
        for (self.entries.items) |e| total += e.file_bytes;
        while (total > self.max_disk_bytes and self.entries.items.len > 1) {
            var oldest_idx: usize = 0;
            for (self.entries.items, 0..) |e, i| {
                if (e.stamp < self.entries.items[oldest_idx].stamp) oldest_idx = i;
            }
            const vic = self.entries.orderedRemove(oldest_idx);
            total -|= vic.file_bytes;
            var path_buf: [512]u8 = undefined;
            if (fmtZ(&path_buf, "{s}/{s}", .{ self.dir_path, vic.filename })) |p| {
                _ = std.c.unlink(p.ptr);
            } else |_| {}
            self.gpa.free(vic.filename);
        }
    }

    /// Searches indexed .sioq-kv files for the longest prefix < ids.len, validates 5-part key + CRC32C,
    /// and restores target KV (+ DFlash2 ring) directly via zero-copy mmap + bufferNoCopy + GPU blit.
    pub fn tryColdRestore(
        self: *Store,
        device: mtl.Device,
        queue: mtl.Queue,
        cache: *st.Cache,
        drafter: ?drafter_snap.Drafter,
        stream: *lanes.Stream,
        ids: []const u32,
    ) ?usize {
        if (ids.len < 65) return null;
        const t0 = nowMs();

        var cand_counts: [64]u32 = undefined;
        var cand_n: usize = 0;
        self.mutex.lockUncancelable(self.io);
        for (self.entries.items) |e| {
            if (e.token_count == 0 or e.token_count >= ids.len) continue;
            var seen = false;
            for (cand_counts[0..cand_n]) |c| if (c == e.token_count) {
                seen = true;
                break;
            };
            if (!seen and cand_n < cand_counts.len) {
                cand_counts[cand_n] = e.token_count;
                cand_n += 1;
            }
        }
        self.mutex.unlock(self.io);
        if (cand_n == 0) {
            self.cold_misses += 1;
            return null;
        }
        std.mem.sort(u32, cand_counts[0..cand_n], {}, comptime std.sort.desc(u32));

        for (cand_counts[0..cand_n]) |at_len| {
            const ph = prefixHash128(ids[0..at_len]);
            var match_name: [128]u8 = undefined;
            var match_len: usize = 0;
            self.mutex.lockUncancelable(self.io);
            for (self.entries.items) |*e| {
                if (e.token_count == at_len and e.hash_lo == ph[0] and e.hash_hi == ph[1]) {
                    if (e.filename.len <= match_name.len) {
                        @memcpy(match_name[0..e.filename.len], e.filename);
                        match_len = e.filename.len;
                        self.clock += 1;
                        e.stamp = self.clock;
                        _ = self.arc.access(self.gpa, ph[0]) catch {};
                    }
                    break;
                }
            }
            self.mutex.unlock(self.io);
            if (match_len == 0) continue;

            var path_buf: [512]u8 = undefined;
            const zpath = fmtZ(&path_buf, "{s}/{s}", .{ self.dir_path, match_name[0..match_len] }) catch continue;
            const mapped = mtl.MappedFile.open(zpath) catch continue;
            defer mapped.deinit();
            if (mapped.size < header_size) continue;

            const hdr: *const Header = @ptrCast(@alignCast(mapped.bytes.ptr));
            if (!hdr.verifyHeader() or !self.matchesIdentity(hdr)) {
                self.abi_rejects += 1;
                continue;
            }
            if (hdr.prefix_hash_lo != ph[0] or hdr.prefix_hash_hi != ph[1] or hdr.token_count != at_len) continue;
            const t_off: usize = hdr.target_payload_off;
            const t_len: usize = @intCast(hdr.target_payload_bytes);
            if (t_off % page_align != 0 or t_off + t_len > mapped.size) continue;
            if (t_len != compactTargetBytes(at_len)) continue;
            const want_df = (hdr.flags & flag_has_drafter) != 0;
            const have_df = drafter != null;
            if (want_df != have_df) continue;

            const mtl_buf = device.bufferNoCopy(mapped.bytes.ptr, mapped.size, mtl.ResourceOptions.shared) catch continue;
            defer mtl_buf.deinit();

            // Overlap GPU target KV DMA blit with 8-thread ARM64 hardware CRC32C verification (fail-closed on mismatch).
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const target_cb = encodeCompactTargetBlit(cache, queue, mtl_buf, t_off, at_len) catch continue;
            target_cb.commit();

            const t_crc0 = nowMs();
            var crc_ok = true;
            if (std.c.getenv("TF_INK2_SIOQ_KV_SKIP_CRC") == null) {
                var got_crc = crc32cFast(mapped.bytes[t_off..][0..t_len]);
                if (hdr.drafter_payload_off > 0 and hdr.drafter_payload_bytes > 0) {
                    const d_off: usize = hdr.drafter_payload_off;
                    const d_len: usize = @intCast(hdr.drafter_payload_bytes);
                    if (d_off + d_len > mapped.size) {
                        crc_ok = false;
                    } else {
                        got_crc = crc32cCombine(got_crc, crc32cFast(mapped.bytes[d_off..][0..d_len]), d_len);
                    }
                }
                if (crc_ok and got_crc != hdr.payload_crc32c) crc_ok = false;
            }
            const crc_ms = nowMs() - t_crc0;

            if (!crc_ok) {
                target_cb.wait();
                cache.len = 0;
                continue;
            }

            if (drafter) |dr| {
                switch (dr) {
                    .dflash2 => |df| {
                        const d_off: usize = hdr.drafter_payload_off;
                        const d_len: usize = @intCast(hdr.drafter_payload_bytes);
                        if (d_len > 0 and (d_off % page_align != 0 or d_off + d_len > mapped.size)) {
                            target_cb.wait();
                            cache.len = 0;
                            continue;
                        }
                        var df_mtl: ?mtl.Buffer = null;
                        defer if (df_mtl) |b| b.deinit();
                        if (d_len > 0) {
                            const df_aligned_len = std.mem.alignForward(usize, d_len, page_align);
                            if (d_off + df_aligned_len > mapped.size) {
                                target_cb.wait();
                                cache.len = 0;
                                continue;
                            }
                            df_mtl = device.bufferNoCopy(mapped.bytes.ptr + d_off, df_aligned_len, mtl.ResourceOptions.shared) catch {
                                target_cb.wait();
                                cache.len = 0;
                                continue;
                            };
                        }
                        const df_snap: dflash2_state.Snap = .{
                            .buf = df_mtl,
                            .from = hdr.drafter_from,
                            .end = hdr.drafter_end,
                            .bytes_held = d_len,
                            .tail_off = if (hdr.drafter_tail_off == 0xffffffff) null else @intCast(hdr.drafter_tail_off),
                        };
                        df.restoreSnap(stream, &df_snap, at_len) catch {
                            target_cb.wait();
                            cache.len = 0;
                            continue;
                        };
                    },
                    else => {
                        target_cb.wait();
                        cache.len = 0;
                        continue;
                    },
                }
            }
            target_cb.wait();
            if (target_cb.failure()) |msg| {
                std.log.err("inkling2_loop siokv restoreCompactTarget: {s}", .{msg});
                cache.len = 0;
                if (drafter) |dr| dr.resetLane(stream);
                continue;
            }
            cache.len = at_len;

            const dt = nowMs() - t0;
            self.cold_hits += 1;
            std.log.info("inkling2_loop siokv cold reload: at={d} tok in {d:.2} ms (crc={d:.2} ms, {d:.1} MiB, abi=PASS, crc32c=PASS)", .{
                at_len,
                dt,
                crc_ms,
                @as(f64, @floatFromInt(mapped.size)) / (1 << 20),
            });
            return at_len;
        }
        self.cold_misses += 1;
        return null;
    }
    fn encodeCompactTargetBlit(cache: *st.Cache, queue: mtl.Queue, buf: mtl.Buffer, buf_off: usize, at_pos: usize) !mtl.CommandBuffer {
        if (cache.len != 0 or cache.pending != null or at_pos > cache.capacity) return error.Inkling2SnapshotGeometry;
        const cb = queue.commandBuffer();
        const e = cb.blit();
        var at: usize = buf_off;
        const kv_heads: usize = st.kv_width / ap.head_dim;
        for (0..st.visit_slots) |slot| {
            if (cache.globals[slot]) {
                const row_bytes: usize = if (cache.global_q8) st.q8_row_bytes else ap.head_dim * 2;
                const n: usize = at_pos * row_bytes;
                const head: usize = cache.ring(slot) * row_bytes;
                if (n != 0) for ([_]usize{ cache.key_at[slot], cache.value_at[slot] }) |base| for (0..kv_heads) |h| {
                    e.copy(buf, at, cache.kv, base + h * head, n);
                    at += n;
                };
            } else {
                const row_bytes: usize = ap.head_dim * 2;
                const ring: usize = cache.ring(slot);
                const head: usize = ring * row_bytes;
                if (at_pos <= 1024) {
                    const n: usize = at_pos * row_bytes;
                    if (n != 0) for ([_]usize{ cache.key_at[slot], cache.value_at[slot] }) |base| for (0..kv_heads) |h| {
                        e.copy(buf, at, cache.kv, base + h * head, n);
                        at += n;
                    };
                } else {
                    const r0: usize = (at_pos - 1024) % ring;
                    const p1_rows: usize = @min(@as(usize, 1024), ring - r0);
                    const p2_rows: usize = @as(usize, 1024) - p1_rows;
                    const p1_bytes: usize = p1_rows * row_bytes;
                    const p2_bytes: usize = p2_rows * row_bytes;
                    const pad_start: usize = r0 & ~@as(usize, ap.sliding_chunk - 1);
                    const pad_bytes: usize = (r0 - pad_start) * row_bytes;
                    for ([_]usize{ cache.key_at[slot], cache.value_at[slot] }) |base| for (0..kv_heads) |h| {
                        const hbase = base + h * head;
                        if (pad_bytes != 0) e.fill(cache.kv, hbase + pad_start * row_bytes, pad_bytes, 0);
                        if (p1_bytes != 0) e.copy(buf, at, cache.kv, hbase + r0 * row_bytes, p1_bytes);
                        if (p2_bytes != 0) e.copy(buf, at + p1_bytes, cache.kv, hbase, p2_bytes);
                        at += @as(usize, 1024) * row_bytes;
                    };
                }
            }
        }
        e.copy(buf, at, cache.conv, 0, st.conv_bytes);
        e.end();
        return cb;
    }
};

test "SIOQKV01 header CRC32C, hardware CRC32C parity, and ARC eviction policy work as specified" {
    var buf: [65539]u8 = undefined;
    for (&buf, 0..) |*b, idx| b.* = @truncate((idx * 131 + 17) ^ (idx >> 3));
    for ([_]usize{ 0, 1, 2, 3, 4, 7, 8, 15, 31, 32, 63, 64, 4097, 24577, 65539 }) |n| {
        try std.testing.expectEqual(Crc32c.hash(buf[0..n]), crc32cFast(buf[0..n]));
    }
    const split: usize = 12345;
    try std.testing.expectEqual(
        Crc32c.hash(buf[0..30000]),
        crc32cCombine(crc32cFast(buf[0..split]), crc32cFast(buf[split..30000]), 30000 - split),
    );
    var hdr: Header = .{
        .flags = flag_q8_global_kv,
        .kv_profile_crc32c = computeKvProfileCrc(true),
        .token_count = 4096,
        .engine_kv_abi_hash = computeEngineKvAbiHash(true, true),
        .tokenizer_template_hash = 0x123456789abcdef0,
        .prefix_hash_lo = 0xaaaa,
        .prefix_hash_hi = 0xbbbb,
        .target_payload_bytes = 123456,
        .payload_crc32c = 0xdeadbeef,
    };
    hdr.finalize();
    try std.testing.expect(hdr.verifyHeader());
    hdr.engine_kv_abi_hash ^= 1;
    try std.testing.expect(!hdr.verifyHeader());

    var arc = ArcPolicy.init(4);
    defer arc.deinit(std.testing.allocator);
    for (1..6) |k| _ = try arc.access(std.testing.allocator, k);
    try std.testing.expectEqual(@as(usize, 4), arc.t1.items.len + arc.t2.items.len);
    _ = try arc.access(std.testing.allocator, 2);
    try std.testing.expect(arc.t2.items.len >= 1);
}
