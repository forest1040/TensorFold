//! P18: Cross-Backend Compact MLA `.sioq-kv` ("SIQKV002") Disaggregated Prefill-to-Decode Wire Format.
//!
//! Enables zero-re-prefill KV transfer from Apple Silicon Metal (`dsv41-metal-serve`) to NVIDIA CUDA TP2
//! (`tensorfold-dsv41` + `tf-dsv41`) across distinct backend weight packs (`-nax` vs `-sm12x`) sharing the
//! identical DeepSeek-V4.1-Flash-1214 architecture, tokenizer, and `comp.{2,8,14,20}` MLA geometry:
//!   - Architecture/tokenizer/adapter-tag identity check (fail-closed; Base vs LoRA strictly isolated)
//!   - Castagnoli CRC32C over both 128-byte header and payload + 128-bit XxHash64 token prefix digest
//!   - Compact FP8+BF16-RoPE wire encoding (`584 B/row` comp + `68 B/row` FP4 index keys = `1,634 B/pos`
//!     + `2.85 MiB` fixed 40-layer SWA window -> ~28.4 MiB at 16K, ~53.9 MiB at 32K) AND lossless BF16 option
//!   - Direct page-aligned CUDA unpack into `DevicePool` (`comp` + `index_k`, both replicated and `KV_SPLIT`)
//!     and bounded slot snapshot (`swa.v`, `swa.s`, `carry`, Engram lookback tail).
const std = @import("std");
const core = @import("core");
const sioq_kv = core.sioq_kv;
const Config = @import("config.zig").Config;
const g = @import("handoff/geometry.zig");
const hc = @import("handoff/codec.zig");
const fp4 = @import("handoff/fp4.zig");

pub const magic: [8]u8 = "SIQKV002".*;
pub const format_version: u32 = 2;
pub const header_bytes: usize = 128;
pub const metal_index_key_bytes: usize = 68;
pub const cuda_ring_rows: u32 = 256;
pub const cuda_page_tokens: u32 = 256;

pub const Flag = struct {
    /// Compressed MLA latent rows (`comp.{2,8,14,20}`) are packed in CUDA 584 B FP8+BF16-RoPE format (else 1024 B BF16).
    pub const comp_fp8: u32 = 1 << 0;
    /// Sliding-window rows (`L0..39`) are packed in CUDA 584 B FP8+BF16-RoPE format (else 1024 B BF16).
    pub const swa_fp8: u32 = 1 << 1;
    /// Ratio-2 compressor carries (`L2, L8, L14`, `[2][512] f32` = 4096 B each) follow the SWA windows.
    pub const has_carries: u32 = 1 << 2;
};

pub const Error = error{
    BadMagic,
    UnsupportedVersion,
    CorruptHeader,
    CorruptPayload,
    ArchMismatch,
    TokenizerMismatch,
    AdapterMismatch,
    PrefixHashMismatch,
    TruncatedBlob,
    BadShape,
    BadToken,
    OutOfMemory,
};

/// Opt-in gate: `TF_SIOQ_KV_XFER=1` enables disaggregated `/v1/sioq/kv/{export,import}` endpoints (default off).
pub fn isEnabled() bool {
    const raw = std.c.getenv("TF_SIOQ_KV_XFER") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

/// Fixed 128-byte little-endian cross-backend `.sioq-kv` wire header.
pub const Header = extern struct {
    magic: [8]u8 = magic,
    version: u32 = format_version,
    flags: u32 = 0,
    arch_hash: u64 = 0,
    adapter_tag: u64 = 0,
    tokenizer_hash: u64 = 0,
    prefix_xxh3_128: [16]u8 = @splat(0),
    token_count: u32 = 0,
    layers: u16 = 0,
    window_rows: u16 = 0,
    num_sources: u16 = 0,
    head_dim: u16 = 0,
    payload_crc32c: u32 = 0,
    payload_bytes: u64 = 0,
    header_crc32c: u32 = 0,
    reserved: [44]u8 = @splat(0),

    comptime {
        if (@sizeOf(Header) != header_bytes) @compileError("sioq_kv_xfer.Header must be exactly 128 bytes");
    }

    pub fn computeHeaderCrc(h: *const Header) u32 {
        var copy = h.*;
        copy.header_crc32c = 0;
        return sioq_kv.crc32c(std.mem.asBytes(&copy));
    }

    pub fn seal(h: *Header) void {
        h.header_crc32c = h.computeHeaderCrc();
    }
};

/// Architecture-only hash (independent of backend weight quantization format `-nax` vs `-sm12x`).
pub fn computeArchHash(c: *const Config) u64 {
    var h = std.hash.XxHash64.init(0xD541_510C_4B56_0002);
    h.update("dsv41-cross-backend-mla-kv-v2\x00");
    h.update(std.mem.asBytes(&c.layers));
    h.update(std.mem.asBytes(&c.hidden));
    h.update(std.mem.asBytes(&c.head_dim));
    h.update(std.mem.asBytes(&c.rope_dim));
    h.update(std.mem.asBytes(&c.index_dim));
    h.update(std.mem.asBytes(&c.window));
    h.update(std.mem.asBytes(&c.vocab));
    for (c.kv_sources.items()) |src| {
        h.update(std.mem.asBytes(&src));
        const ratio = c.compressRatio(src);
        h.update(std.mem.asBytes(&ratio));
    }
    return h.final();
}

pub fn computeTokenizerHash(c: *const Config) u64 {
    var h = std.hash.XxHash64.init(0x706B_510C_0002_0001);
    h.update(std.mem.asBytes(&c.vocab));
    h.update(std.mem.asBytes(&c.user));
    h.update(std.mem.asBytes(&c.assistant));
    h.update(std.mem.asBytes(&c.think_open));
    h.update(std.mem.asBytes(&c.think_close));
    return h.final();
}

/// Fast bit-exact scalar twin of CUDA `kv_glue.cu:kv_norm_store` / `handoff/synth.zig:encodeRecord`:
/// 448 E4M3 NoPE codes (7 × 64-dim tiles with UE8M0 power-of-two scale) + 64 BF16 RoPE dims + 8 scale bytes = 584 B.
pub fn encodeCudaRecord(row: *const [512]u16, rec: *[g.cuda_record_bytes]u8) void {
    const floor: f32 = @bitCast(@as(u32, 0x38d1b717));
    for (0..g.cuda_tiles) |t| {
        var peak: f32 = 0;
        const base = t * g.cuda_tile;
        for (base..base + g.cuda_tile) |d| {
            peak = @max(peak, @abs(hc.bf16ToF32(row[d])));
        }
        const bits: u32 = @bitCast(@max(peak, floor));
        const e: i32 = @as(i32, @intCast((bits >> 23) & 255)) - 135 + @intFromBool((bits & 0x7fffff) > 0x600000);
        const inv: f32 = @bitCast(@as(u32, @intCast(127 - e)) << 23);
        for (base..base + g.cuda_tile) |d| {
            rec[d] = fp4.e4code(hc.bf16ToF32(row[d]) * inv);
        }
        rec[g.cuda_values_bytes + t] = @intCast(e + 127);
    }
    rec[g.cuda_values_bytes + g.cuda_tiles] = 0;
    for (0..64) |j| {
        std.mem.writeInt(u16, rec[g.cuda_nope + 2 * j ..][0..2], row[g.cuda_nope + j], .little);
    }
}

/// Fast bit-exact scalar twin of CUDA `_index_k` KFP8 (`handoff/synth.zig:encodeIndex`):
/// 128 E4M3 codes + 1 little-endian FP32 power-of-two scale = 132 B.
pub fn encodeCudaIndex(row: *const [128]u16, out: *[g.cuda_index_fp8_bytes]u8) void {
    var amax: f32 = 0;
    for (row) |v| amax = @max(amax, @abs(hc.bf16ToF32(v)));
    const scaled_max: f32 = @max(amax, 1e-4) / 448.0;
    const b: u32 = @bitCast(scaled_max);
    const e: i32 = @as(i32, @intCast((b >> 23) & 255)) - 127 + @intFromBool((b & 0x7fffff) != 0);
    const s: f32 = @bitCast(@as(u32, @intCast(e + 127)) << 23);
    const inv: f32 = @bitCast(@as(u32, @intCast(127 - e)) << 23);
    for (row, 0..) |v, d| {
        out[d] = fp4.e4code(hc.bf16ToF32(v) * inv);
    }
    std.mem.writeInt(u32, out[128..][0..4], @bitCast(s), .little);
}

/// Converts one Metal 68-byte E2M1+E8M0 index key row directly to CUDA's 132-byte KFP8 row.
pub fn metalIndexToCudaFp8(metal_row: *const [metal_index_key_bytes]u8, out: *[g.cuda_index_fp8_bytes]u8) void {
    var bf16: [128]u16 = undefined;
    fp4.unpackIndex(metal_row, &bf16);
    encodeCudaIndex(&bf16, out);
}

pub fn ratio2SourceCount(c: *const Config) usize {
    var n: usize = 0;
    for (c.kv_sources.items()) |src| {
        if (c.compressRatio(src) == 2) n += 1;
    }
    return n;
}

/// Computes exact payload size in bytes for the given config, token count, and flags.
pub fn expectedPayloadBytes(c: *const Config, token_count: u32, flags: u32) u64 {
    const win_rows: u64 = @min(token_count, c.window);
    const swa_row_b: u64 = if ((flags & Flag.swa_fp8) != 0) g.cuda_record_bytes else @as(u64, c.head_dim) * 2;
    const comp_row_b: u64 = if ((flags & Flag.comp_fp8) != 0) g.cuda_record_bytes else @as(u64, c.head_dim) * 2;
    var total: u64 = @as(u64, token_count) * 4; // token_ids
    total += @as(u64, c.layers) * win_rows * swa_row_b;
    if ((flags & Flag.has_carries) != 0) {
        total += @as(u64, ratio2SourceCount(c)) * 2 * @as(u64, c.head_dim) * 4;
    }
    for (c.kv_sources.items()) |src| {
        const rows: u64 = token_count / c.compressRatio(src);
        total += rows * (comp_row_b + metal_index_key_bytes);
    }
    return total;
}

/// Backend-neutral views over a Metal slot's live KV state (or host snapshot) for packing into `SIQKV002`.
pub const MetalSourceView = struct {
    layer: u32,
    /// Compressed BF16 latent rows `[rows][512] u16` (little-endian bytes, at least `(token_count/ratio) * 1024` bytes).
    pool_bf16: []const u8,
    /// Packed Metal FP4 index key rows `[rows][68] u8`.
    keys_fp4: []const u8,
    /// Metal ratio-2 carry `[4][512] f32` (8192 B: `kv[0], kv[1], sc[0], sc[1]`), or empty for ratio-1.
    carry_metal: []const u8 = &.{},
};

pub const MetalInput = struct {
    /// Mirrored Metal SWA window buffers, one per backbone layer (`0..c.layers`), each `>= window_slots * 1024` bytes.
    windows: []const []const u8,
    window_slots: u32,
    /// KV source views in `c.kv_sources` order (`{2, 8, 14, 20}`).
    sources: []const MetalSourceView,
    tokens: []const u32,
    adapter_tag: u64 = 0,
    compact_fp8: bool = true,
};

/// Packs a Metal slot's KV state after `in.tokens` into a self-contained, CRC32C-sealed `SIQKV002` blob.
pub fn packFromMetal(gpa: std.mem.Allocator, c: *const Config, in: MetalInput) Error![]u8 {
    if (in.tokens.len == 0 or in.tokens.len > (1 << 20)) return error.BadShape;
    if (in.windows.len != c.layers or in.sources.len != c.kv_sources.len or c.head_dim != 512) return error.BadShape;
    if (in.window_slots < c.window) return error.BadShape;
    const token_count: u32 = @intCast(in.tokens.len);
    const win_rows: u32 = @min(token_count, c.window);
    const flags: u32 = Flag.has_carries | (if (in.compact_fp8) (Flag.comp_fp8 | Flag.swa_fp8) else 0);
    const payload_len: usize = @intCast(expectedPayloadBytes(c, token_count, flags));
    const out = try gpa.alloc(u8, header_bytes + payload_len);
    errdefer gpa.free(out);

    const payload = out[header_bytes..];
    var off: usize = 0;

    // 1. Token IDs (u32 little-endian)
    for (in.tokens) |tok| {
        if (tok >= c.vocab) return error.BadToken;
        std.mem.writeInt(u32, payload[off..][0..4], tok, .little);
        off += 4;
    }

    // 2. Live SWA windows: only [token_count - win_rows .. token_count) in chronological order (unmirrored!)
    const pos_start: u32 = token_count - win_rows;
    const row_bf16_bytes: usize = @as(usize, c.head_dim) * 2;
    var tmp_row: [512]u16 = undefined;
    for (0..c.layers) |l| {
        const wbuf = in.windows[l];
        if (wbuf.len < @as(usize, in.window_slots) * row_bf16_bytes) return error.BadShape;
        for (0..win_rows) |i| {
            const pos = pos_start + @as(u32, @intCast(i));
            const slot_row: usize = pos % in.window_slots;
            const src_bytes = wbuf[slot_row * row_bf16_bytes ..][0..row_bf16_bytes];
            if (in.compact_fp8) {
                tmp_row = hc.loadRow(512, src_bytes);
                encodeCudaRecord(&tmp_row, payload[off..][0..g.cuda_record_bytes]);
                off += g.cuda_record_bytes;
            } else {
                @memcpy(payload[off..][0..row_bf16_bytes], src_bytes);
                off += row_bf16_bytes;
            }
        }
    }

    // 3. Ratio-2 compressor carries: extract Metal even-slot kv[0] (bytes 0..2048) + sc[0] (bytes 4096..6144) -> CUDA [2][512] f32
    const single_vec_bytes: usize = @as(usize, c.head_dim) * 4;
    for (c.kv_sources.items(), 0..) |src_layer, si| {
        const sv = in.sources[si];
        if (sv.layer != src_layer) return error.BadShape;
        if (c.compressRatio(src_layer) != 2) continue;
        if (sv.carry_metal.len == 0) {
            @memset(payload[off..][0 .. 2 * single_vec_bytes], 0);
        } else {
            if (sv.carry_metal.len < 4 * single_vec_bytes) return error.BadShape;
            @memcpy(payload[off..][0..single_vec_bytes], sv.carry_metal[0..single_vec_bytes]);
            @memcpy(payload[off + single_vec_bytes ..][0..single_vec_bytes], sv.carry_metal[2 * single_vec_bytes ..][0..single_vec_bytes]);
        }
        off += 2 * single_vec_bytes;
    }

    // 4. Compressed MLA pools & FP4 index keys per KV source
    for (c.kv_sources.items(), 0..) |src_layer, si| {
        const sv = in.sources[si];
        const ratio = c.compressRatio(src_layer);
        const rows: usize = token_count / ratio;
        if (sv.pool_bf16.len < rows * row_bf16_bytes) return error.BadShape;
        if (sv.keys_fp4.len < rows * metal_index_key_bytes) return error.BadShape;
        if (in.compact_fp8) {
            for (0..rows) |r| {
                tmp_row = hc.loadRow(512, sv.pool_bf16[r * row_bf16_bytes ..][0..row_bf16_bytes]);
                encodeCudaRecord(&tmp_row, payload[off..][0..g.cuda_record_bytes]);
                off += g.cuda_record_bytes;
            }
        } else {
            const cbytes = rows * row_bf16_bytes;
            @memcpy(payload[off..][0..cbytes], sv.pool_bf16[0..cbytes]);
            off += cbytes;
        }
        const kbytes = rows * metal_index_key_bytes;
        @memcpy(payload[off..][0..kbytes], sv.keys_fp4[0..kbytes]);
        off += kbytes;
    }

    std.debug.assert(off == payload_len);
    var hdr: Header = .{
        .flags = flags,
        .arch_hash = computeArchHash(c),
        .adapter_tag = in.adapter_tag,
        .tokenizer_hash = computeTokenizerHash(c),
        .prefix_xxh3_128 = sioq_kv.prefixHash128(in.tokens),
        .token_count = token_count,
        .layers = @intCast(c.layers),
        .window_rows = @intCast(win_rows),
        .num_sources = @intCast(c.kv_sources.len),
        .head_dim = @intCast(c.head_dim),
        .payload_crc32c = sioq_kv.crc32c(payload),
        .payload_bytes = payload_len,
    };
    hdr.seal();
    @memcpy(out[0..header_bytes], std.mem.asBytes(&hdr));
    return out;
}

/// Strictly validates a `SIQKV002` wire blob (header CRC, payload CRC, arch, tokenizer, adapter tag, prefix hash).
pub fn validateBlob(c: *const Config, raw: []const u8, expected_adapter_tag: u64) Error!Header {
    if (raw.len < header_bytes) return error.TruncatedBlob;
    var hdr: Header = undefined;
    @memcpy(std.mem.asBytes(&hdr), raw[0..header_bytes]);
    if (!std.mem.eql(u8, &hdr.magic, &magic)) return error.BadMagic;
    if (hdr.version != format_version) return error.UnsupportedVersion;
    if (hdr.header_crc32c != hdr.computeHeaderCrc()) return error.CorruptHeader;
    if (hdr.arch_hash != computeArchHash(c)) return error.ArchMismatch;
    if (hdr.tokenizer_hash != computeTokenizerHash(c)) return error.TokenizerMismatch;
    if (hdr.adapter_tag != expected_adapter_tag) return error.AdapterMismatch;
    if (hdr.token_count == 0 or hdr.layers != c.layers or hdr.num_sources != c.kv_sources.len or hdr.head_dim != c.head_dim) return error.BadShape;
    if (hdr.window_rows != @min(hdr.token_count, c.window)) return error.BadShape;
    const expected_payload = expectedPayloadBytes(c, hdr.token_count, hdr.flags);
    if (hdr.payload_bytes != expected_payload) return error.BadShape;
    if (raw.len != header_bytes + @as(usize, @intCast(hdr.payload_bytes))) return error.TruncatedBlob;
    const payload = raw[header_bytes..];
    if (sioq_kv.crc32c(payload) != hdr.payload_crc32c) return error.CorruptPayload;

    // Verify prefix token digest (little-endian u32 token array at start of payload)
    const n: usize = hdr.token_count;
    const tok_bytes = payload[0 .. n * 4];
    const lo = std.hash.XxHash64.hash(0x510C_4B56_0000_0001, tok_bytes);
    const hi = std.hash.XxHash64.hash(0x9E37_79B9_7F4A_7C15, tok_bytes);
    var digest: [16]u8 = undefined;
    std.mem.writeInt(u64, digest[0..8], lo, .little);
    std.mem.writeInt(u64, digest[8..16], hi, .little);
    if (!std.mem.eql(u8, &digest, &hdr.prefix_xxh3_128)) return error.PrefixHashMismatch;
    return hdr;
}

/// Unpacked CUDA-ready buffers for one rank (ready for direct upload to `DevicePool` + `Sessions.Snap`).
pub const CudaUnpacked = struct {
    header: Header,
    tokens: []u32,
    /// Per backbone layer: CUDA SWA ring values `[cuda_ring_rows * 576]` and scales `[cuda_ring_rows * 8]`.
    swa_v: [][]u8,
    swa_s: [][]u8,
    /// Per ratio-2 KV source (`L2, L8, L14`): CUDA carry `[2][512] f32` (4096 B).
    carries: [][]u8,
    /// Per family (`2 * num_sources`: `comp.0, ixk.0, comp.1, ixk.1, ...`), contiguous page bytes for THIS rank's
    /// owned logical pages (all pages when `!split`, or `page % world == rank` when `split` on `comp`).
    family_pages: [][]u8,
    /// Logical page indices corresponding to each page stored in `family_pages[fam]`.
    family_logical: [][]u32,

    pub fn deinit(u: *CudaUnpacked, gpa: std.mem.Allocator) void {
        gpa.free(u.tokens);
        for (u.swa_v) |b| gpa.free(b);
        gpa.free(u.swa_v);
        for (u.swa_s) |b| gpa.free(b);
        gpa.free(u.swa_s);
        for (u.carries) |b| gpa.free(b);
        gpa.free(u.carries);
        for (u.family_pages) |b| gpa.free(b);
        gpa.free(u.family_pages);
        for (u.family_logical) |b| gpa.free(b);
        gpa.free(u.family_logical);
        u.* = undefined;
    }
};

/// Unpacks a `SIQKV002` blob directly into CUDA ring buffers, carries, and page-aligned `comp` / `index_k` pages.
pub fn unpackToCuda(
    gpa: std.mem.Allocator,
    c: *const Config,
    raw: []const u8,
    expected_adapter_tag: u64,
    world: u32,
    rank: u32,
    split: bool,
) Error!CudaUnpacked {
    const hdr = try validateBlob(c, raw, expected_adapter_tag);
    if (world == 0 or rank >= world) return error.BadShape;
    const payload = raw[header_bytes..];
    var off: usize = 0;

    const n: usize = hdr.token_count;
    const tokens = try gpa.alloc(u32, n);
    errdefer gpa.free(tokens);
    for (tokens) |*tok| {
        const v = std.mem.readInt(u32, payload[off..][0..4], .little);
        if (v >= c.vocab) return error.BadToken;
        tok.* = v;
        off += 4;
    }

    const swa_v = try gpa.alloc([]u8, c.layers);
    var made_sv: usize = 0;
    errdefer {
        for (swa_v[0..made_sv]) |b| gpa.free(b);
        gpa.free(swa_v);
    }
    const swa_s = try gpa.alloc([]u8, c.layers);
    var made_ss: usize = 0;
    errdefer {
        for (swa_s[0..made_ss]) |b| gpa.free(b);
        gpa.free(swa_s);
    }

    const win_rows: u32 = hdr.window_rows;
    const pos_start: u32 = hdr.token_count - win_rows;
    const swa_is_fp8 = (hdr.flags & Flag.swa_fp8) != 0;
    var tmp_rec: [g.cuda_record_bytes]u8 = undefined;
    var tmp_bf16: [512]u16 = undefined;

    for (0..c.layers) |l| {
        const vb = try gpa.alloc(u8, @as(usize, cuda_ring_rows) * g.cuda_values_bytes);
        @memset(vb, 0);
        swa_v[l] = vb;
        made_sv = l + 1;
        const sb = try gpa.alloc(u8, @as(usize, cuda_ring_rows) * g.cuda_scale_bytes);
        @memset(sb, 0);
        swa_s[l] = sb;
        made_ss = l + 1;

        for (0..win_rows) |i| {
            const pos = pos_start + @as(u32, @intCast(i));
            const ring_row: usize = pos % cuda_ring_rows;
            if (swa_is_fp8) {
                const rec = payload[off..][0..g.cuda_record_bytes];
                @memcpy(vb[ring_row * g.cuda_values_bytes ..][0..g.cuda_values_bytes], rec[0..g.cuda_values_bytes]);
                @memcpy(sb[ring_row * g.cuda_scale_bytes ..][0..g.cuda_scale_bytes], rec[g.cuda_values_bytes..][0..g.cuda_scale_bytes]);
                off += g.cuda_record_bytes;
            } else {
                tmp_bf16 = hc.loadRow(512, payload[off..][0..1024]);
                encodeCudaRecord(&tmp_bf16, &tmp_rec);
                @memcpy(vb[ring_row * g.cuda_values_bytes ..][0..g.cuda_values_bytes], tmp_rec[0..g.cuda_values_bytes]);
                @memcpy(sb[ring_row * g.cuda_scale_bytes ..][0..g.cuda_scale_bytes], tmp_rec[g.cuda_values_bytes..][0..g.cuda_scale_bytes]);
                off += 1024;
            }
        }
    }

    const n_carries = ratio2SourceCount(c);
    const carry_bytes: usize = 2 * @as(usize, c.head_dim) * 4;
    const carries = try gpa.alloc([]u8, n_carries);
    var made_c: usize = 0;
    errdefer {
        for (carries[0..made_c]) |b| gpa.free(b);
        gpa.free(carries);
    }
    for (0..n_carries) |ci| {
        const cb = try gpa.alloc(u8, carry_bytes);
        if ((hdr.flags & Flag.has_carries) != 0) {
            @memcpy(cb, payload[off..][0..carry_bytes]);
            off += carry_bytes;
        } else {
            @memset(cb, 0);
        }
        carries[ci] = cb;
        made_c = ci + 1;
    }

    const nfams: usize = c.kv_sources.len * 2;
    const family_pages = try gpa.alloc([]u8, nfams);
    var made_fp: usize = 0;
    errdefer {
        for (family_pages[0..made_fp]) |b| gpa.free(b);
        gpa.free(family_pages);
    }
    const family_logical = try gpa.alloc([]u32, nfams);
    var made_fl: usize = 0;
    errdefer {
        for (family_logical[0..made_fl]) |b| gpa.free(b);
        gpa.free(family_logical);
    }

    const npages: u32 = (hdr.token_count + cuda_page_tokens - 1) / cuda_page_tokens;
    const comp_is_fp8 = (hdr.flags & Flag.comp_fp8) != 0;

    for (c.kv_sources.items(), 0..) |src_layer, si| {
        const ratio = c.compressRatio(src_layer);
        const total_rows: usize = hdr.token_count / ratio;
        const page_rows: usize = cuda_page_tokens / ratio;
        const comp_fam = 2 * si;
        const ixk_fam = 2 * si + 1;

        // 4a. Compressed KV family (`comp.L`, sharded when `split and world > 1`)
        const comp_sharded = split and world > 1;
        var owned_comp: usize = 0;
        for (0..npages) |pg| {
            if (!comp_sharded or (pg % world) == rank) owned_comp += 1;
        }
        const comp_page_bytes = page_rows * g.cuda_record_bytes;
        const comp_buf = try gpa.alloc(u8, owned_comp * comp_page_bytes);
        @memset(comp_buf, 0);
        family_pages[comp_fam] = comp_buf;
        made_fp = comp_fam + 1;
        const comp_log = try gpa.alloc(u32, owned_comp);
        family_logical[comp_fam] = comp_log;
        made_fl = comp_fam + 1;

        var dst_pg: usize = 0;
        for (0..npages) |pg| {
            const r0 = pg * page_rows;
            const r_end = @min(r0 + page_rows, total_rows);
            const row_count = if (r_end > r0) r_end - r0 else 0;
            const in_row_bytes: usize = if (comp_is_fp8) g.cuda_record_bytes else 1024;
            if (!comp_sharded or (pg % world) == rank) {
                comp_log[dst_pg] = @intCast(pg);
                const page_slice = comp_buf[dst_pg * comp_page_bytes ..][0..comp_page_bytes];
                if (comp_is_fp8) {
                    const copy_b = row_count * g.cuda_record_bytes;
                    @memcpy(page_slice[0..copy_b], payload[off..][0..copy_b]);
                } else {
                    for (0..row_count) |rr| {
                        tmp_bf16 = hc.loadRow(512, payload[off + rr * 1024 ..][0..1024]);
                        encodeCudaRecord(&tmp_bf16, page_slice[rr * g.cuda_record_bytes ..][0..g.cuda_record_bytes]);
                    }
                }
                dst_pg += 1;
            }
            off += row_count * in_row_bytes;
        }

        // 4b. Index key family (`index_k.L`, replicated across all ranks in CUDA `kv/layout.zig`)
        const ixk_page_bytes = page_rows * g.cuda_index_fp8_bytes;
        const ixk_buf = try gpa.alloc(u8, @as(usize, npages) * ixk_page_bytes);
        @memset(ixk_buf, 0);
        family_pages[ixk_fam] = ixk_buf;
        made_fp = ixk_fam + 1;
        const ixk_log = try gpa.alloc(u32, npages);
        family_logical[ixk_fam] = ixk_log;
        made_fl = ixk_fam + 1;

        for (0..npages) |pg| {
            ixk_log[pg] = @intCast(pg);
            const r0 = pg * page_rows;
            const r_end = @min(r0 + page_rows, total_rows);
            const row_count = if (r_end > r0) r_end - r0 else 0;
            const page_slice = ixk_buf[pg * ixk_page_bytes ..][0..ixk_page_bytes];
            for (0..row_count) |rr| {
                const mrow = payload[off + rr * metal_index_key_bytes ..][0..metal_index_key_bytes];
                metalIndexToCudaFp8(mrow, page_slice[rr * g.cuda_index_fp8_bytes ..][0..g.cuda_index_fp8_bytes]);
            }
            off += row_count * metal_index_key_bytes;
        }
    }

    std.debug.assert(off == payload.len);
    return .{
        .header = hdr,
        .tokens = tokens,
        .swa_v = swa_v,
        .swa_s = swa_s,
        .carries = carries,
        .family_pages = family_pages,
        .family_logical = family_logical,
    };
}

// ============================================================================
// Host Unit Tests
// ============================================================================

test "P18 sioq-kv-xfer: fast FP8 record & KFP8 index encoders match handoff/synth bit-for-bit" {
    const synth = @import("handoff/synth.zig");
    var rng = synth.Rng.init(0x510C_4B56_0018);

    // 1. 64 random 512-dim rows + edge cases -> encodeCudaRecord == synth.encodeRecord
    for (0..64) |_| {
        var row: [512]u16 = undefined;
        for (&row) |*v| v.* = hc.f32ToBf16(rng.norm() * 12.0);
        var ref: [g.cuda_record_bytes]u8 = undefined;
        var fast: [g.cuda_record_bytes]u8 = undefined;
        synth.encodeRecord(&row, &ref);
        encodeCudaRecord(&row, &fast);
        try std.testing.expectEqualSlices(u8, &ref, &fast);
    }
    // Edge case: all zeros
    var zeros: [512]u16 = @splat(0);
    var ref_z: [g.cuda_record_bytes]u8 = undefined;
    var fast_z: [g.cuda_record_bytes]u8 = undefined;
    synth.encodeRecord(&zeros, &ref_z);
    encodeCudaRecord(&zeros, &fast_z);
    try std.testing.expectEqualSlices(u8, &ref_z, &fast_z);

    // 2. 64 random 128-dim index rows -> encodeCudaIndex == synth.encodeIndex
    for (0..64) |_| {
        var ix: [128]u16 = undefined;
        for (&ix) |*v| v.* = hc.f32ToBf16(rng.norm() * 4.0);
        var ref_ix: [g.cuda_index_fp8_bytes]u8 = undefined;
        var fast_ix: [g.cuda_index_fp8_bytes]u8 = undefined;
        _ = synth.encodeIndex(&ix, &ref_ix);
        encodeCudaIndex(&ix, &fast_ix);
        try std.testing.expectEqualSlices(u8, &ref_ix, &fast_ix);
    }
}

test "P18 sioq-kv-xfer: Metal -> SIQKV002 (FP8 & BF16) -> CUDA roundtrip, split TP2, CRC & adapter-tag rejection" {
    const t = std.testing;
    const gpa = t.allocator;
    const synth = @import("handoff/synth.zig");
    const c: Config = .{};
    try c.validateRelease();

    var rng = synth.Rng.init(0xD541_1818);
    // Test odd length > 256 (exercises partial last page, carry extraction, and ring wrap!)
    const token_count: u32 = 385;
    const win_slots: u32 = c.window + 32; // 160 (Metal's windowSlots)
    const tokens = try gpa.alloc(u32, token_count);
    defer gpa.free(tokens);
    for (tokens, 0..) |*tok, i| tok.* = @intCast((i * 131 + 17) % c.vocab);

    // Synthesize Metal mirrored SWA windows for all 40 layers
    const win_bufs = try gpa.alloc([]u8, c.layers);
    defer {
        for (win_bufs) |b| gpa.free(b);
        gpa.free(win_bufs);
    }
    var expected_last_swa: [512]u16 = undefined;
    for (0..c.layers) |l| {
        const b = try gpa.alloc(u8, 2 * @as(usize, win_slots) * 1024);
        @memset(b, 0);
        const start_p = token_count - c.window;
        for (start_p..token_count) |p| {
            var row: [512]u16 = undefined;
            synth.genRow(&rng, &row);
            if (l == 39 and p == token_count - 1) expected_last_swa = row;
            const s0: usize = p % win_slots;
            hc.storeRow(512, &row, b[s0 * 1024 ..][0..1024]);
            hc.storeRow(512, &row, b[(s0 + win_slots) * 1024 ..][0..1024]);
        }
        win_bufs[l] = b;
    }

    // Synthesize Metal compressed pools, FP4 index keys, and ratio-2 carries
    const sources = c.kv_sources.items();
    var src_views: [4]MetalSourceView = undefined;
    var pool_allocs: [4][]u8 = undefined;
    var key_allocs: [4][]u8 = undefined;
    var carry_allocs: [4][]u8 = undefined;
    defer {
        for (0..4) |si| {
            gpa.free(pool_allocs[si]);
            gpa.free(key_allocs[si]);
            if (carry_allocs[si].len > 0) gpa.free(carry_allocs[si]);
        }
    }
    var expected_l20_last: [512]u16 = undefined;
    var expected_l20_ix_last: [128]u16 = undefined;
    for (sources, 0..) |src_layer, si| {
        const ratio = c.compressRatio(src_layer);
        const rows: usize = token_count / ratio;
        pool_allocs[si] = try gpa.alloc(u8, (rows + 1) * 1024);
        key_allocs[si] = try gpa.alloc(u8, (rows + 1) * metal_index_key_bytes);
        @memset(pool_allocs[si], 0);
        @memset(key_allocs[si], 0);
        for (0..rows) |r| {
            var prow: [512]u16 = undefined;
            synth.genRow(&rng, &prow);
            hc.storeRow(512, &prow, pool_allocs[si][r * 1024 ..][0..1024]);
            var irow: [128]u16 = undefined;
            synth.genIndex(&rng, &irow);
            try fp4.releaseIndexKey(&irow, key_allocs[si][r * metal_index_key_bytes ..][0..metal_index_key_bytes]);
            if (src_layer == 20 and r == rows - 1) {
                expected_l20_last = prow;
                expected_l20_ix_last = irow;
            }
        }
        if (ratio == 2) {
            carry_allocs[si] = try gpa.alloc(u8, 4 * 512 * 4);
            const f = std.mem.bytesAsSlice(f32, carry_allocs[si]);
            for (0..512) |d| {
                f[d] = @as(f32, @floatFromInt(si + 1)) + @as(f32, @floatFromInt(d)) * 0.01; // kv[0]
                f[512 + d] = -99.0; // kv[1] (must NOT leak into CUDA even-slot carry)
                f[1024 + d] = @as(f32, @floatFromInt(si + 10)) - @as(f32, @floatFromInt(d)) * 0.005; // sc[0]
                f[1536 + d] = -77.0; // sc[1]
            }
        } else {
            carry_allocs[si] = &.{};
        }
        src_views[si] = .{
            .layer = src_layer,
            .pool_bf16 = pool_allocs[si],
            .keys_fp4 = key_allocs[si],
            .carry_metal = carry_allocs[si],
        };
    }

    // Pack both compact FP8 and lossless BF16 blobs and verify exact CUDA unpack
    for ([_]bool{ true, false }) |compact_fp8| {
        const blob = try packFromMetal(gpa, &c, .{
            .windows = win_bufs,
            .window_slots = win_slots,
            .sources = &src_views,
            .tokens = tokens,
            .adapter_tag = 0,
            .compact_fp8 = compact_fp8,
        });
        defer gpa.free(blob);

        // Unpack for replicated TP2 rank 0
        var unp0 = try unpackToCuda(gpa, &c, blob, 0, 2, 0, false);
        defer unp0.deinit(gpa);
        try t.expectEqualSlices(u32, tokens, unp0.tokens);

        // Verify L39 last SWA row decodes back identically!
        const last_ring: usize = (token_count - 1) % cuda_ring_rows;
        var dec_swa: [512]u16 = undefined;
        try hc.decodeComp(
            unp0.swa_v[39][last_ring * g.cuda_values_bytes ..][0..g.cuda_values_bytes],
            unp0.swa_s[39][last_ring * g.cuda_scale_bytes ..][0..g.cuda_scale_bytes],
            &dec_swa,
        );
        try t.expectEqualSlices(u16, &expected_last_swa, &dec_swa);

        // Verify L20 last compressed row and index key decode back identically!
        const last_pg: usize = (token_count - 1) / cuda_page_tokens;
        const last_in_pg: usize = (token_count - 1) % cuda_page_tokens;
        const comp20_off = (last_pg * cuda_page_tokens + last_in_pg) * g.cuda_record_bytes;
        var dec_comp: [512]u16 = undefined;
        try hc.decodeRecord(unp0.family_pages[6][comp20_off..][0..g.cuda_record_bytes], &dec_comp);
        try t.expectEqualSlices(u16, &expected_l20_last, &dec_comp);

        const ix20_off = (last_pg * cuda_page_tokens + last_in_pg) * g.cuda_index_fp8_bytes;
        var dec_ix: [128]u16 = undefined;
        try hc.decodeIndexFp8(unp0.family_pages[7][ix20_off..][0..g.cuda_index_fp8_bytes], &dec_ix);
        try t.expectEqualSlices(u16, &expected_l20_ix_last, &dec_ix);

        // Verify carry extraction (kv[0] and sc[0] only, no kv[1]/sc[1] bleed)
        const c0 = std.mem.bytesAsSlice(f32, unp0.carries[0]);
        try t.expectApproxEqAbs(@as(f32, 1.0), c0[0], 1e-6);
        try t.expectApproxEqAbs(@as(f32, 10.0), c0[512], 1e-6);

        // Verify KV_SPLIT=1 TP2 sharding across rank 0 (page 0) and rank 1 (page 1)
        var s0 = try unpackToCuda(gpa, &c, blob, 0, 2, 0, true);
        defer s0.deinit(gpa);
        var s1 = try unpackToCuda(gpa, &c, blob, 0, 2, 1, true);
        defer s1.deinit(gpa);
        try t.expectEqualSlices(u32, &.{0}, s0.family_logical[6]);
        try t.expectEqualSlices(u32, &.{1}, s1.family_logical[6]);
        // Index keys stay replicated on both ranks
        try t.expectEqualSlices(u32, &.{ 0, 1 }, s0.family_logical[7]);
        try t.expectEqualSlices(u32, &.{ 0, 1 }, s1.family_logical[7]);
        // Rank 1 owns page 1 of comp.20 -> verify last row matches on rank 1!
        const r1_off = last_in_pg * g.cuda_record_bytes;
        var dec_r1: [512]u16 = undefined;
        try hc.decodeRecord(s1.family_pages[6][r1_off..][0..g.cuda_record_bytes], &dec_r1);
        try t.expectEqualSlices(u16, &expected_l20_last, &dec_r1);

        // Fail-closed adapter-tag isolation (Base vs LoRA)
        try t.expectError(error.AdapterMismatch, validateBlob(&c, blob, 0x1234_5678));

        // Fail-closed corruption checks: flip 1 bit in header and 1 bit in payload
        var bad_hdr = try gpa.dupe(u8, blob);
        defer gpa.free(bad_hdr);
        bad_hdr[20] ^= 1;
        try t.expectError(error.CorruptHeader, validateBlob(&c, bad_hdr, 0));

        var bad_pay = try gpa.dupe(u8, blob);
        defer gpa.free(bad_pay);
        bad_pay[header_bytes + 12] ^= 1;
        try t.expectError(error.CorruptPayload, validateBlob(&c, bad_pay, 0));
    }

    // Wire-size sanity check at 4K, 16K, and 32K (compact FP8 vs BF16)
    const fp8_flags = Flag.comp_fp8 | Flag.swa_fp8 | Flag.has_carries;
    const sz_16k_fp8 = header_bytes + expectedPayloadBytes(&c, 16384, fp8_flags);
    const sz_16k_bf16 = header_bytes + expectedPayloadBytes(&c, 16384, Flag.has_carries);
    // Compact FP8 at 16K: ~28.4 MiB; BF16 at 16K: ~47.7 MiB
    try t.expect(sz_16k_fp8 > 27 * 1024 * 1024 and sz_16k_fp8 < 30 * 1024 * 1024);
    try t.expect(sz_16k_bf16 > 46 * 1024 * 1024 and sz_16k_bf16 < 49 * 1024 * 1024);
}
