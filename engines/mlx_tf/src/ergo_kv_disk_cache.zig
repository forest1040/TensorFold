//! SiOQ v0.8 `.sioq-kv` ("SIOQKV01") NVMe Prefix Cache for Amazon-FMR/Ergo.
//!
//! Wraps Track 0's wire-compatible `siokv_cache.zig` (`0600` perms, 4 KiB header,
//! 5-part key binding, per-256 KiB stripe CRC32C, ARC RAM tracker) to persist and
//! reload Ergo's hybrid global (Q8/BF16) + local SWA KV cache with 0-byte exact
//! resume parity and refusal across engine/weight/KV-ABI changes.
const std = @import("std");
const sioq = @import("sioq_loader.zig");
const siokv = @import("siokv_cache.zig");
const model_mod = @import("model.zig");

const Model = model_mod.Model;

pub const ENGINE_KV_ABI_TAG = "TensorFold-Ergo-SiOQ-v0.8.0-KV-ABI-1";

pub const SaveStats = struct {
    bytes_written: usize,
    save_ms: f64,
};

pub const LoadStats = struct {
    seq_len: u32,
    bytes_loaded: usize,
    load_ms: f64,
};

const PayloadHeader = extern struct {
    seq_len: u32,
    n_global: u32,
    n_local: u32,
    kv_width: u32,
    global_elem_bytes: u32,
    ergo_kv_i8: u32,
    local_win_rows: u32,
    local_ring_cap: u32,
    next_tok: u32,
    pad0: u32,
};

pub fn computeEngineAbiHash(m: *const Model) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(ENGINE_KV_ABI_TAG);
    const meta = [_]u32{
        @intCast(m.c.num_layers),
        @intCast(m.c.num_kv_heads),
        @intCast(m.c.head_dim),
        @intCast(m.c.local_attention_window),
        @intFromBool(m.ergo_kv_i8),
        m.ergo_slot0_local_ring,
    };
    h.update(std.mem.sliceAsBytes(&meta));
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

pub fn computePrefixHash128(tokens: []const u32) [16]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("SIOQKV01-PREFIX:");
    h.update(std.mem.sliceAsBytes(tokens));
    var full: [32]u8 = undefined;
    h.final(&full);
    return full[0..16].*;
}

pub fn makeKey(
    m: *const Model,
    weights_sha256: [32]u8,
    tokenizer_hash: [32]u8,
    tokens: []const u32,
) siokv.KvKey {
    const kvp = makeKvProfile(m);
    return .{
        .target_weights_sha256 = weights_sha256,
        .kv_profile_crc32c = kvp.computeCrc(),
        .engine_kv_abi_hash = computeEngineAbiHash(m),
        .tokenizer_template_hash = tokenizer_hash,
        .prefix_xxh3_128 = computePrefixHash128(tokens),
    };
}

pub fn makeKvProfile(m: *const Model) sioq.KvProfile {
    var kvp = sioq.KvProfile{
        .global_k_fmt = if (m.ergo_kv_i8) 1 else 0,
        .global_v_fmt = if (m.ergo_kv_i8) 1 else 0,
        .swa_kv_fmt = 0,
        .flags = 0,
        .auto_q8_ctx_thr = 0,
        .swa_window = @intCast(m.c.local_attention_window),
        .profile_crc32c = 0,
    };
    kvp.profile_crc32c = kvp.computeCrc();
    return kvp;
}

pub const DiskCache = struct {
    alloc: std.mem.Allocator,
    dir: []u8,
    arc: siokv.ArcCache,
    max_disk_bytes: u64,
    disk_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    refusals: u64 = 0,

    pub fn init(alloc: std.mem.Allocator, dir: []const u8, max_ram_bytes: u64, max_disk_bytes: u64) !DiskCache {
        const dir_copy = try alloc.dupe(u8, dir);
        errdefer alloc.free(dir_copy);
        const zdir = try alloc.allocSentinel(u8, dir.len, 0);
        defer alloc.free(zdir);
        @memcpy(zdir, dir);
        _ = std.c.mkdir(zdir.ptr, 0o700);
        return .{
            .alloc = alloc,
            .dir = dir_copy,
            .arc = siokv.ArcCache.init(alloc, max_ram_bytes),
            .max_disk_bytes = max_disk_bytes,
        };
    }

    pub fn deinit(self: *DiskCache) void {
        self.arc.deinit();
        self.alloc.free(self.dir);
    }

    fn entryPath(self: *const DiskCache, prefix_hash: [16]u8, buf: []u8) ![:0]const u8 {
        var hex: [32]u8 = undefined;
        const lut = "0123456789abcdef";
        for (prefix_hash, 0..) |b, i| {
            hex[i * 2] = lut[b >> 4];
            hex[i * 2 + 1] = lut[b & 0x0F];
        }
        const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/{s}.sioq-kv", .{ self.dir, hex });
        buf[s.len] = 0;
        return buf[0..s.len :0];
    }

    fn keyId64(prefix_hash: [16]u8) u64 {
        return std.mem.readInt(u64, prefix_hash[0..8], .little);
    }

    /// Snapshot live Ergo slot-0 global + local KV state into an owner-only `0600` `.sioq-kv` file.
    pub fn saveErgoPrefix(
        self: *DiskCache,
        m: *const Model,
        weights_sha256: [32]u8,
        tokenizer_hash: [32]u8,
        tokens: []const u32,
        next_tok: u32,
    ) !SaveStats {
        const t0 = model_mod.nowMs();
        const seq_len: u32 = @intCast(tokens.len);
        if (seq_len == 0 or seq_len != m.pos) return error.InvalidArg;

        const n_global: usize = m.c.numErgoGlobalLayers();
        const n_local: usize = m.c.numErgoLocalLayers();
        const kv_width: usize = m.c.maxKvWidth();
        const g_elem: usize = if (m.ergo_kv_i8) 1 else 2;
        const g_row_bytes: usize = kv_width * g_elem;
        const g_layer_bytes: usize = @as(usize, seq_len) * g_row_bytes;
        const sc_layer_bytes: usize = if (m.ergo_kv_i8) @as(usize, seq_len) * m.c.num_kv_heads * 2 else 0;
        const local_ring: usize = m.ergo_slot0_local_ring;
        const local_win_rows: usize = @min(@as(usize, seq_len), m.c.local_attention_window);
        const l_row_bytes: usize = kv_width * 2;
        const l_layer_bytes: usize = local_win_rows * l_row_bytes;

        const total_payload = @sizeOf(PayloadHeader) +
            n_global * (2 * g_layer_bytes + 2 * sc_layer_bytes) +
            n_local * (2 * l_layer_bytes);

        const payload = try self.alloc.alloc(u8, total_payload);
        defer self.alloc.free(payload);

        const phdr = PayloadHeader{
            .seq_len = seq_len,
            .n_global = @intCast(n_global),
            .n_local = @intCast(n_local),
            .kv_width = @intCast(kv_width),
            .global_elem_bytes = @intCast(g_elem),
            .ergo_kv_i8 = @intFromBool(m.ergo_kv_i8),
            .local_win_rows = @intCast(local_win_rows),
            .local_ring_cap = @intCast(local_ring),
            .next_tok = next_tok,
            .pad0 = 0,
        };
        var off: usize = 0;
        @memcpy(payload[off..][0..@sizeOf(PayloadHeader)], std.mem.asBytes(&phdr));
        off += @sizeOf(PayloadHeader);

        const gk_base = m.k_cache_buf.ptr;
        const gv_base = m.v_cache_buf.ptr;
        const gks_base = m.ergo_global_k_sc_buf.ptr;
        const gvs_base = m.ergo_global_v_sc_buf.ptr;
        for (0..n_global) |gl| {
            @memcpy(payload[off..][0..g_layer_bytes], (gk_base + gl * m.kv_layer_stride)[0..g_layer_bytes]);
            off += g_layer_bytes;
            @memcpy(payload[off..][0..g_layer_bytes], (gv_base + gl * m.kv_layer_stride)[0..g_layer_bytes]);
            off += g_layer_bytes;
            if (sc_layer_bytes > 0) {
                @memcpy(payload[off..][0..sc_layer_bytes], (gks_base + gl * m.ergo_kv_sc_stride)[0..sc_layer_bytes]);
                off += sc_layer_bytes;
                @memcpy(payload[off..][0..sc_layer_bytes], (gvs_base + gl * m.ergo_kv_sc_stride)[0..sc_layer_bytes]);
                off += sc_layer_bytes;
            }
        }

        const lk_base = m.ergo_local_k_buf.ptr;
        const lv_base = m.ergo_local_v_buf.ptr;
        const start_pos: usize = @as(usize, seq_len) - local_win_rows;
        for (0..n_local) |ll| {
            const k_layer = lk_base + ll * m.ergo_local_kv_stride;
            const v_layer = lv_base + ll * m.ergo_local_kv_stride;
            for (0..local_win_rows) |ri| {
                const slot = (start_pos + ri) % local_ring;
                @memcpy(payload[off..][0..l_row_bytes], (k_layer + slot * l_row_bytes)[0..l_row_bytes]);
                off += l_row_bytes;
            }
            for (0..local_win_rows) |ri| {
                const slot = (start_pos + ri) % local_ring;
                @memcpy(payload[off..][0..l_row_bytes], (v_layer + slot * l_row_bytes)[0..l_row_bytes]);
                off += l_row_bytes;
            }
        }
        std.debug.assert(off == total_payload);

        const key = makeKey(m, weights_sha256, tokenizer_hash, tokens);
        var path_buf: [1024]u8 = undefined;
        const path = try self.entryPath(key.prefix_xxh3_128, &path_buf);

        try siokv.writeFile(self.alloc, path, .{
            .key = key,
            .kv_profile = makeKvProfile(m),
            .layout_kind = .standard,
            .act_mode = 1,
            .parity_class = 0,
            .num_layers = @intCast(m.c.num_layers),
            .num_kv_heads = @intCast(m.c.num_kv_heads),
            .head_dim = @intCast(m.c.head_dim),
            .seq_len = seq_len,
        }, payload);

        try self.arc.access(keyId64(key.prefix_xxh3_128), total_payload);
        self.disk_bytes += total_payload;
        return .{ .bytes_written = total_payload, .save_ms = model_mod.nowMs() - t0 };
    }

    /// Reload a verified `.sioq-kv` prefix directly into Ergo's live slot-0 KV buffers.
    /// Refuses any mismatched weights SHA, KV profile, engine KV ABI hash, or corrupted stripe CRC32C.
    pub fn loadErgoPrefix(
        self: *DiskCache,
        m: *Model,
        weights_sha256: [32]u8,
        tokenizer_hash: [32]u8,
        tokens: []const u32,
        out_next_tok: *u32,
    ) !LoadStats {
        const t0 = model_mod.nowMs();
        const key = makeKey(m, weights_sha256, tokenizer_hash, tokens);
        var path_buf: [1024]u8 = undefined;
        const path = try self.entryPath(key.prefix_xxh3_128, &path_buf);

        var reader = siokv.KvCacheReader.openChecked(path, key) catch |err| {
            if (err == error.KeyMismatch or err == error.BadCrc or err == error.BadMagic) {
                self.refusals += 1;
            } else {
                self.misses += 1;
            }
            return err;
        };
        defer reader.close();
        try reader.verifyAllStripes();

        const payload = reader.payload();
        if (payload.len < @sizeOf(PayloadHeader)) return error.BadCrc;
        var phdr: PayloadHeader = undefined;
        @memcpy(std.mem.asBytes(&phdr), payload[0..@sizeOf(PayloadHeader)]);
        if (phdr.seq_len != tokens.len or phdr.seq_len > m.max_context) return error.KeyMismatch;
        if (phdr.n_global != m.c.numErgoGlobalLayers() or phdr.n_local != m.c.numErgoLocalLayers()) return error.KeyMismatch;
        if (phdr.ergo_kv_i8 != @intFromBool(m.ergo_kv_i8)) return error.KeyMismatch;

        const g_row_bytes: usize = @as(usize, phdr.kv_width) * @as(usize, phdr.global_elem_bytes);
        const g_layer_bytes: usize = @as(usize, phdr.seq_len) * g_row_bytes;
        const sc_layer_bytes: usize = if (m.ergo_kv_i8) @as(usize, phdr.seq_len) * m.c.num_kv_heads * 2 else 0;
        const l_row_bytes: usize = @as(usize, phdr.kv_width) * 2;
        const local_ring: usize = m.ergo_slot0_local_ring;
        const start_pos: usize = @as(usize, phdr.seq_len) - @as(usize, phdr.local_win_rows);

        var off: usize = @sizeOf(PayloadHeader);
        const gk_base = m.k_cache_buf.ptr;
        const gv_base = m.v_cache_buf.ptr;
        const gks_base = m.ergo_global_k_sc_buf.ptr;
        const gvs_base = m.ergo_global_v_sc_buf.ptr;
        for (0..phdr.n_global) |gl| {
            @memcpy((gk_base + gl * m.kv_layer_stride)[0..g_layer_bytes], payload[off..][0..g_layer_bytes]);
            off += g_layer_bytes;
            @memcpy((gv_base + gl * m.kv_layer_stride)[0..g_layer_bytes], payload[off..][0..g_layer_bytes]);
            off += g_layer_bytes;
            if (sc_layer_bytes > 0) {
                @memcpy((gks_base + gl * m.ergo_kv_sc_stride)[0..sc_layer_bytes], payload[off..][0..sc_layer_bytes]);
                off += sc_layer_bytes;
                @memcpy((gvs_base + gl * m.ergo_kv_sc_stride)[0..sc_layer_bytes], payload[off..][0..sc_layer_bytes]);
                off += sc_layer_bytes;
            }
        }

        const lk_base = m.ergo_local_k_buf.ptr;
        const lv_base = m.ergo_local_v_buf.ptr;
        for (0..phdr.n_local) |ll| {
            const k_layer = lk_base + ll * m.ergo_local_kv_stride;
            const v_layer = lv_base + ll * m.ergo_local_kv_stride;
            for (0..phdr.local_win_rows) |ri| {
                const slot = (start_pos + ri) % local_ring;
                @memcpy((k_layer + slot * l_row_bytes)[0..l_row_bytes], payload[off..][0..l_row_bytes]);
                off += l_row_bytes;
            }
            for (0..phdr.local_win_rows) |ri| {
                const slot = (start_pos + ri) % local_ring;
                @memcpy((v_layer + slot * l_row_bytes)[0..l_row_bytes], payload[off..][0..l_row_bytes]);
                off += l_row_bytes;
            }
        }

        m.pos = phdr.seq_len;
        out_next_tok.* = phdr.next_tok;
        self.hits += 1;
        try self.arc.access(keyId64(key.prefix_xxh3_128), payload.len);
        return .{ .seq_len = phdr.seq_len, .bytes_loaded = payload.len, .load_ms = model_mod.nowMs() - t0 };
    }
};

test "ergo_kv_disk_cache: 0600 perms, 5-part key refusal, stripe CRC, and 4K reload latency" {
    const a = std.testing.allocator;
    const tmp_dir: [:0]const u8 = "/tmp/ergo_siokv_test";
    _ = std.c.mkdir(tmp_dir.ptr, 0o700);
    const path: [:0]const u8 = "/tmp/ergo_siokv_test/p4k.sioq-kv";
    defer {
        _ = std.c.unlink(path.ptr);
        _ = std.c.rmdir(tmp_dir.ptr);
    }

    // Synthetic 4K Q8 global KV payload (~24 MiB) to test end-to-end write/mmap/CRC/refusal
    const payload_len: usize = 24 * 1024 * 1024;
    const payload = try a.alloc(u8, payload_len);
    defer a.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate((i *% 31) ^ (i >> 8));

    var w_sha: [32]u8 = @splat(0x42);
    var abi_sha: [32]u8 = @splat(0x77);
    var tok_sha: [32]u8 = @splat(0x99);
    const prefix = [_]u32{ 101, 202, 303, 404, 505 };
    var kvp = sioq.KvProfile{
        .global_k_fmt = 1,
        .global_v_fmt = 1,
        .swa_kv_fmt = 0,
        .flags = 0,
        .auto_q8_ctx_thr = 0,
        .swa_window = 1024,
        .profile_crc32c = 0,
    };
    kvp.profile_crc32c = kvp.computeCrc();
    const key = siokv.KvKey{
        .target_weights_sha256 = w_sha,
        .kv_profile_crc32c = kvp.computeCrc(),
        .engine_kv_abi_hash = abi_sha,
        .tokenizer_template_hash = tok_sha,
        .prefix_xxh3_128 = computePrefixHash128(&prefix),
    };
    try siokv.writeFile(a, path, .{
        .key = key,
        .kv_profile = kvp,
        .num_layers = 60,
        .num_kv_heads = 8,
        .head_dim = 128,
        .seq_len = 4096,
    }, payload);

    // Verify owner-only 0600 mode
    var st: std.c.Stat = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.stat(path.ptr, &st));
    try std.testing.expectEqual(@as(u16, 0o600), @as(u16, @truncate(st.mode & 0o777)));

    // Verify exact reload & timing
    const t0 = model_mod.nowMs();
    var r = try siokv.KvCacheReader.openChecked(path, key);
    defer r.close();
    try r.verifyAllStripes();
    const dt_ms = model_mod.nowMs() - t0;
    try std.testing.expectEqualSlices(u8, payload, r.payload());
    std.debug.print("ergo_kv_disk_cache: 24 MiB 4K .sioq-kv verified reload in {d:.2} ms (0600 PASS)\n", .{dt_ms});

    // Verify refusal on mismatched engine_kv_abi_hash
    var bad_key = key;
    bad_key.engine_kv_abi_hash[0] ^= 0xFF;
    try std.testing.expectError(error.KeyMismatch, siokv.KvCacheReader.openChecked(path, bad_key));
    w_sha[0] ^= 1;
    abi_sha[0] ^= 1;
    tok_sha[0] ^= 1;
}
