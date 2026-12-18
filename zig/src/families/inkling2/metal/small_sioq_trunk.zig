//! Zero-copy mmap SiOQ (SIOQ0001 v0.7.0, layout_abi=1/nax) Q6_g64 / Q8_g64 trunk & unembed loader for Inkling 2 Small on Metal 4.1 NAX.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../../../core/lane_projection.zig");
const state = @import("small_state.zig");

pub const magic_bytes = "SIOQ0001";
pub const header_size: usize = 256;
pub const desc_size: usize = 256;
pub const abi_apple_nax: u32 = 1;
pub const tier_affine_q4_g64: u32 = 20;
pub const tier_affine_q5_g64: u32 = 21;
pub const tier_affine_q6_g64: u32 = 22;
pub const scale_g64_affine_sb16: u32 = 10;
pub const nax_align: u32 = 16384;
pub const unembed_pad_n: usize = 200064;
pub const unembed_valid_n: usize = state.vocabulary;
pub const unembed_max_rows: usize = 64;
pub const layer_count: usize = state.layer_slots;

pub const Ref = state.Ref;

pub const Matrix = struct {
    w_off: usize,
    sb_off: usize,
    n: usize,
    k: usize,
    bits: u8,
};

pub const LayerMatrices = struct {
    wq: Matrix,
    wk: Matrix,
    wv: Matrix,
    wr: Matrix,
    gate: Matrix,
    wo: Matrix,
};

/// Returns true for tensors replaced by the zero-copy SiOQ trunk shard so checkpoint_metal skips them.
pub fn isTrunkTensorName(name: []const u8, rank: usize) bool {
    _ = rank;
    if (std.mem.eql(u8, name, "model.llm.unembed.weight")) return true;
    const prefix = "model.llm.layers.";
    if (!std.mem.startsWith(u8, name, prefix)) return false;
    const rest = name[prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const suffix = rest[dot + 1 ..];
    return std.mem.eql(u8, suffix, "attn.wq_du.weight") or
        std.mem.eql(u8, suffix, "attn.wk_dv.weight") or
        std.mem.eql(u8, suffix, "attn.wv_dv.weight") or
        std.mem.eql(u8, suffix, "attn.wr_du.weight") or
        std.mem.eql(u8, suffix, "attn.gate_attn.weight") or
        std.mem.eql(u8, suffix, "attn.wo_ud.weight");
}

const softcap_metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct SoftcapArgs { uint rows, pad_vocab, valid_vocab; };
    \\kernel void tf_ink2_small_sioq_softcap30(
    \\    const device bfloat* src [[buffer(0)]],
    \\    device float* dst [[buffer(1)]],
    \\    constant SoftcapArgs& a [[buffer(2)]],
    \\    uint2 at [[thread_position_in_grid]]) {
    \\  const uint v = at.x, r = at.y;
    \\  if (v >= a.valid_vocab || r >= a.rows) return;
    \\  const float x = float(src[size_t(r) * a.pad_vocab + v]);
    \\  dst[size_t(r) * a.valid_vocab + v] = 30.0f * tanh(x / 30.0f);
    \\}
    \\kernel void tf_ink2_small_sioq_copy_vocab(
    \\    const device bfloat* src [[buffer(0)]],
    \\    device bfloat* dst [[buffer(1)]],
    \\    constant SoftcapArgs& a [[buffer(2)]],
    \\    uint2 at [[thread_position_in_grid]]) {
    \\  const uint v = at.x, r = at.y;
    \\  if (v >= a.valid_vocab || r >= a.rows) return;
    \\  dst[size_t(r) * a.valid_vocab + v] = src[size_t(r) * a.pad_vocab + v];
    \\}
;

const SoftcapArgs = extern struct {
    rows: u32,
    pad_vocab: u32,
    valid_vocab: u32,
};

fn readU16(buf: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, buf[off..][0..2], .little);
}

fn readU32(buf: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, buf[off..][0..4], .little);
}

fn readU64(buf: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, buf[off..][0..8], .little);
}

const Crc32c = std.hash.crc.@"CRC-32/ISCSI";

fn crc32c(data: []const u8) u32 {
    return Crc32c.hash(data);
}

fn headerCrc32c(hdr: *const [header_size]u8) u32 {
    var copy = hdr.*;
    @memset(copy[68..72], 0);
    return crc32c(&copy);
}

fn payloadCrc32c(a: []const u8, b: []const u8) u32 {
    var h = Crc32c.init();
    h.update(a);
    h.update(b);
    return h.final();
}

fn descName(desc: []const u8) []const u8 {
    const raw = desc[0..128];
    const nul = std.mem.indexOfScalar(u8, raw, 0) orelse raw.len;
    return raw[0..nul];
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn regCoordCol(lane_id: usize, w: usize) usize {
    return ((lane_id >> 1) & 3) + 4 * ((lane_id >> 4) & 1) + 8 * (w >> 1);
}

fn regCoordK(lane_id: usize, w: usize, j: usize) usize {
    const k0 = 4 * (lane_id & 1) + 8 * ((lane_id >> 3) & 1) + 32 * (w & 1);
    return k0 + (j & 1) * 2 + ((j >> 1) & 1) * 16 + (j >> 2);
}

fn dequantRowMajorBf16(words: []const u32, sb: []const u16, n: usize, valid_n: usize, k: usize, bits: u8, out: []u16) void {
    const ng = k / 64;
    const n_tiles = n / 32;
    const block_words: usize = if (bits == 6) 384 else 512;
    for (0..n_tiles) |tile| {
        for (0..ng) |g| {
            const blk = words[(tile * ng + g) * block_words ..][0..block_words];
            var codes: [32][64]u8 = @splat(@splat(0));
            if (bits == 6) {
                for (0..256) |t| {
                    const lane_id = (t >> 2) & 31;
                    const w = 4 * (t >> 7) + (t & 3);
                    const col = regCoordCol(lane_id, w);
                    const lo4 = blk[t];
                    for (0..8) |j| {
                        const kk = regCoordK(lane_id, w, j);
                        codes[col][kk] = @intCast((lo4 >> @intCast(4 * j)) & 0xf);
                    }
                }
                for (0..128) |t| {
                    const hl = t >> 2;
                    const p = t & 3;
                    const hcol = regCoordCol(hl, 2 * p);
                    const hi_w = blk[256 + t];
                    for (0..2) |s| {
                        const hw = 2 * p + s;
                        for (0..4) |j| {
                            const c0: u8 = @intCast((hi_w >> @intCast(8 * s + 2 * j)) & 3);
                            const c1: u8 = @intCast((hi_w >> @intCast(16 + 8 * s + 2 * j)) & 3);
                            codes[hcol][regCoordK(hl, hw, j)] |= c0 << 4;
                            codes[hcol][regCoordK(hl, hw, j + 4)] |= c1 << 4;
                        }
                    }
                }
            } else {
                for (0..32) |lane_id| {
                    for (0..8) |w| {
                        const col = regCoordCol(lane_id, w);
                        const first = 2 * (((lane_id >> 3) & 1) + 4 * (w & 1)) + (lane_id & 1);
                        const q = w >> 1;
                        const j = 2 * (w & 1);
                        const w0 = blk[(q * 32 + lane_id) * 4 + j];
                        const w1 = blk[(q * 32 + lane_id) * 4 + j + 1];
                        for (0..4) |bi| {
                            codes[col][4 * first + bi] = @intCast((w0 >> @intCast(8 * bi)) & 0xff);
                            codes[col][4 * (first + 4) + bi] = @intCast((w1 >> @intCast(8 * bi)) & 0xff);
                        }
                    }
                }
            }
            for (0..32) |col| {
                const row = tile * 32 + col;
                if (row >= valid_n) continue;
                const sb_idx = (g * n + row) * 2;
                const scale = bf16ToF32(sb[sb_idx]);
                const bias = bf16ToF32(sb[sb_idx + 1]);
                const dst = out[row * k + g * 64 ..][0..64];
                for (0..64) |kk| {
                    dst[kk] = f32ToBf16(scale * @as(f32, @floatFromInt(codes[col][kk])) + bias);
                }
            }
        }
    }
}

fn computeCanonicalWeightsSha256(gpa: std.mem.Allocator, bytes: []const u8, table_off: usize, tensor_count: u32) ![32]u8 {
    const Entry = struct { idx: usize, name: []const u8 };
    const entries = try gpa.alloc(Entry, tensor_count);
    defer gpa.free(entries);
    for (0..tensor_count) |i| {
        const desc = bytes[table_off + i * desc_size ..][0..desc_size];
        entries[i] = .{ .idx = i, .name = descName(desc) };
    }
    std.mem.sort(Entry, entries, {}, struct {
        fn lessThan(_: void, a: Entry, b: Entry) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    }.lessThan);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("SIOQ-WEIGHTS-V9\x00");
    var u32buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &u32buf, tensor_count, .little);
    h.update(&u32buf);
    std.mem.writeInt(u32, &u32buf, 0, .little);
    h.update(&u32buf);
    for (entries) |e| {
        const desc = bytes[table_off + e.idx * desc_size ..][0..desc_size];
        std.mem.writeInt(u32, &u32buf, @intCast(e.name.len), .little);
        h.update(&u32buf);
        h.update(e.name);
        h.update(desc[132..172]);
        h.update(desc[220..236]);
        h.update(desc[240..248]);
        const d_off: usize = @intCast(readU64(desc, 172));
        const d_len: usize = @intCast(readU64(desc, 180));
        const s_off: usize = @intCast(readU64(desc, 188));
        const s_len: usize = @intCast(readU64(desc, 196));
        const a_off: usize = @intCast(readU64(desc, 204));
        const a_len: usize = @intCast(readU64(desc, 212));
        h.update(desc[180..188]);
        if (d_len > 0) h.update(bytes[d_off..][0..d_len]);
        h.update(desc[196..204]);
        if (s_len > 0) h.update(bytes[s_off..][0..s_len]);
        h.update(desc[212..220]);
        if (a_len > 0) h.update(bytes[a_off..][0..a_len]);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

pub const Trunk = struct {
    mapped: mtl.MappedFile,
    buf: mtl.Buffer,
    layers: [layer_count]LayerMatrices,
    unembed: Matrix,
    proj_6144_4608: lane.Projection,
    proj_1024_4608: lane.Projection,
    proj_768_4608: lane.Projection,
    proj_4608_6144: lane.Projection,
    alt_proj_6144_4608: ?lane.Projection = null,
    alt_proj_1024_4608: ?lane.Projection = null,
    alt_proj_768_4608: ?lane.Projection = null,
    alt_proj_4608_6144: ?lane.Projection = null,
    proj_unembed: lane.Projection,
    softcap: mtl.Pipeline,
    copy_vocab: mtl.Pipeline,
    unembed_tmp: mtl.Buffer,
    trunk_bits: u8,
    alt_bits: ?u8 = null,
    unembed_bits: u8,
    weights_sha256: [32]u8,

    pub fn residentBytes(t: *const Trunk) usize {
        return t.mapped.bytes.len + t.unembed_tmp.length();
    }

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, path: []const u8) !Trunk {
        if (!device.tensorUnits()) return error.SioqNaxRequiresTensorUnits;
        const zpath = try gpa.allocSentinel(u8, path.len, 0);
        defer gpa.free(zpath);
        @memcpy(zpath, path);
        const mapped = try mtl.MappedFile.open(zpath);
        errdefer mapped.deinit();
        if (mapped.size < header_size) return error.BadSioqHeader;
        const bytes = mapped.bytes[0..mapped.size];
        if (!std.mem.eql(u8, bytes[0..8], magic_bytes)) return error.BadSioqMagic;
        const ver_major = readU16(bytes, 8);
        const ver_minor = readU16(bytes, 10);
        const hdr_bytes = readU32(bytes, 12);
        const tensor_count = readU32(bytes, 28);
        const table_off = readU64(bytes, 40);
        const payload_off = readU64(bytes, 48);
        const payload_bytes = readU64(bytes, 56);
        const hdr_crc = readU32(bytes, 68);
        const layout_abi = readU32(bytes, 168);
        const align_bytes = readU32(bytes, 172);
        if (ver_major < 7 or ver_major > 9 or hdr_bytes != header_size) return error.BadSioqVersion;
        const abi_ok = (layout_abi == 0 or layout_abi == 16 or layout_abi == abi_apple_nax);
        const align_ok = (align_bytes >= nax_align and (align_bytes % nax_align) == 0);
        if (!abi_ok or !align_ok) return error.UnsupportedSioqAbi;
        if (headerCrc32c(bytes[0..header_size]) != hdr_crc) return error.BadSioqHeaderCrc;
        const table_bytes = std.math.mul(u64, tensor_count, desc_size) catch return error.BadSioqTable;
        if (table_off + table_bytes > mapped.size or payload_off + payload_bytes > mapped.size) return error.BadSioqBounds;
        if (payload_off % nax_align != 0) return error.BadSioqAlign;

        var weights_sha: [32]u8 = undefined;
        @memcpy(&weights_sha, bytes[104..136]);

        _ = mapped.touchResident(.{});

        var layers: [layer_count]LayerMatrices = undefined;
        var seen_layers: [layer_count][6]bool = @splat(@splat(false));
        var unembed: Matrix = undefined;
        var seen_unembed = false;
        var payload_sha = std.crypto.hash.sha2.Sha256.init(.{});

        for (0..tensor_count) |i| {
            const d_off: usize = @intCast(table_off + i * desc_size);
            const desc = bytes[d_off..][0..desc_size];
            const name = descName(desc);
            const tier = readU32(desc, 132);
            const scale_mode = readU32(desc, 144);
            const rate_q4 = readU16(desc, 152);
            const rows: usize = readU32(desc, 156);
            const cols: usize = readU32(desc, 160);
            const data_off_u64 = readU64(desc, 172);
            const data_bytes_u64 = readU64(desc, 180);
            const scale_off_u64 = readU64(desc, 188);
            const scale_bytes_u64 = readU64(desc, 196);
            const want_crc = readU32(desc, 236);
            if ((tier != tier_affine_q4_g64 and tier != tier_affine_q5_g64 and tier != tier_affine_q6_g64) or scale_mode != scale_g64_affine_sb16) return error.UnsupportedSioqTier;
            const bits: u8 = if (rate_q4 == 16) 4 else if (rate_q4 == 20) 5 else if (rate_q4 == 24) 6 else if (rate_q4 == 32) 8 else return error.UnsupportedSioqRate;
            if (rows == 0 or rows % 32 != 0 or cols == 0 or cols % 64 != 0) return error.BadSioqShape;
            const expect_w = rows * cols * bits / 8;
            const expect_sb = (cols / 64) * rows * 4;
            if (data_bytes_u64 != expect_w or scale_bytes_u64 != expect_sb) return error.BadSioqTensorSize;
            if (data_off_u64 % nax_align != 0 or scale_off_u64 % nax_align != 0) return error.BadSioqAlign;
            if (data_off_u64 + data_bytes_u64 > mapped.size or scale_off_u64 + scale_bytes_u64 > mapped.size) return error.BadSioqBounds;
            const d_slice = bytes[@intCast(data_off_u64)..][0..expect_w];
            const s_slice = bytes[@intCast(scale_off_u64)..][0..expect_sb];
            if (payloadCrc32c(d_slice, s_slice) != want_crc) return error.BadSioqPayloadCrc;
            payload_sha.update(d_slice);
            payload_sha.update(s_slice);

            const mat: Matrix = .{
                .w_off = @intCast(data_off_u64),
                .sb_off = @intCast(scale_off_u64),
                .n = rows,
                .k = cols,
                .bits = bits,
            };
            if (std.mem.eql(u8, name, "model.llm.unembed.weight")) {
                if (rows != unembed_pad_n or cols != state.hidden) return error.BadSioqShape;
                unembed = mat;
                seen_unembed = true;
                continue;
            }
            const prefix = "model.llm.layers.";
            if (!std.mem.startsWith(u8, name, prefix)) return error.UnknownSioqTensor;
            const rest = name[prefix.len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.UnknownSioqTensor;
            const l_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return error.UnknownSioqTensor;
            if (l_idx >= layer_count) return error.UnknownSioqTensor;
            const suffix = rest[dot + 1 ..];
            if (std.mem.eql(u8, suffix, "attn.wq_du.weight")) {
                if (rows != state.query_width or cols != state.hidden) return error.BadSioqShape;
                layers[l_idx].wq = mat;
                seen_layers[l_idx][0] = true;
            } else if (std.mem.eql(u8, suffix, "attn.wk_dv.weight")) {
                if (rows != state.kv_width or cols != state.hidden) return error.BadSioqShape;
                layers[l_idx].wk = mat;
                seen_layers[l_idx][1] = true;
            } else if (std.mem.eql(u8, suffix, "attn.wv_dv.weight")) {
                if (rows != state.kv_width or cols != state.hidden) return error.BadSioqShape;
                layers[l_idx].wv = mat;
                seen_layers[l_idx][2] = true;
            } else if (std.mem.eql(u8, suffix, "attn.wr_du.weight")) {
                if (rows != state.rel_width or cols != state.hidden) return error.BadSioqShape;
                layers[l_idx].wr = mat;
                seen_layers[l_idx][3] = true;
            } else if (std.mem.eql(u8, suffix, "attn.gate_attn.weight")) {
                if (rows != state.query_width or cols != state.hidden) return error.BadSioqShape;
                layers[l_idx].gate = mat;
                seen_layers[l_idx][4] = true;
            } else if (std.mem.eql(u8, suffix, "attn.wo_ud.weight")) {
                if (rows != state.hidden or cols != state.query_width) return error.BadSioqShape;
                layers[l_idx].wo = mat;
                seen_layers[l_idx][5] = true;
            } else return error.UnknownSioqTensor;
        }
        var got_sha: [32]u8 = undefined;
        payload_sha.final(&got_sha);
        if (!std.mem.eql(u8, &got_sha, &weights_sha)) {
            const canon_sha = try computeCanonicalWeightsSha256(gpa, bytes, @intCast(table_off), tensor_count);
            if (!std.mem.eql(u8, &canon_sha, &weights_sha)) return error.BadSioqWeightsSha256;
        }
        if (!seen_unembed) return error.MissingSioqTensor;
        const trunk_bits = layers[0].wq.bits;
        var alt_bits: ?u8 = null;
        for (0..layer_count) |li| {
            for (0..6) |k| if (!seen_layers[li][k]) return error.MissingSioqTensor;
            for ([_]u8{ layers[li].wq.bits, layers[li].wk.bits, layers[li].wv.bits, layers[li].wr.bits, layers[li].gate.bits, layers[li].wo.bits }) |b| {
                if (b != trunk_bits) {
                    if (alt_bits) |ab| {
                        if (b != ab) return error.MismatchedSioqTrunkBits;
                    } else alt_bits = b;
                }
            }
        }

        const buf = try device.bufferNoCopy(mapped.bytes.ptr, mapped.bytes.len, mtl.ResourceOptions.shared);
        errdefer buf.deinit();

        const p_6144 = try lane.Projection.init(gpa, device, .{ .n = state.query_width, .k = state.hidden, .format = .{ .bits = trunk_bits, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        errdefer p_6144.deinit();
        const p_1024 = try lane.Projection.init(gpa, device, .{ .n = state.kv_width, .k = state.hidden, .format = .{ .bits = trunk_bits, .group = 64 }, .sk = 6, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        errdefer p_1024.deinit();
        const p_768 = try lane.Projection.init(gpa, device, .{ .n = state.rel_width, .k = state.hidden, .format = .{ .bits = trunk_bits, .group = 64 }, .sk = 6, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        errdefer p_768.deinit();
        const p_4608 = try lane.Projection.init(gpa, device, .{ .n = state.hidden, .k = state.query_width, .format = .{ .bits = trunk_bits, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        errdefer p_4608.deinit();
        var ap_6144: ?lane.Projection = null;
        var ap_1024: ?lane.Projection = null;
        var ap_768: ?lane.Projection = null;
        var ap_4608: ?lane.Projection = null;
        errdefer {
            if (ap_4608) |p| p.deinit();
            if (ap_768) |p| p.deinit();
            if (ap_1024) |p| p.deinit();
            if (ap_6144) |p| p.deinit();
        }
        if (alt_bits) |ab| {
            ap_6144 = try lane.Projection.init(gpa, device, .{ .n = state.query_width, .k = state.hidden, .format = .{ .bits = ab, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
            ap_1024 = try lane.Projection.init(gpa, device, .{ .n = state.kv_width, .k = state.hidden, .format = .{ .bits = ab, .group = 64 }, .sk = 6, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
            ap_768 = try lane.Projection.init(gpa, device, .{ .n = state.rel_width, .k = state.hidden, .format = .{ .bits = ab, .group = 64 }, .sk = 6, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
            ap_4608 = try lane.Projection.init(gpa, device, .{ .n = state.hidden, .k = state.query_width, .format = .{ .bits = ab, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        }
        const p_unembed = try lane.Projection.init(gpa, device, .{ .n = unembed_pad_n, .k = state.hidden, .format = .{ .bits = unembed.bits, .group = 64 }, .sk = 1, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = false, .rows = lane.reg_rows });
        errdefer p_unembed.deinit();

        const lib = try mtl.Library.fromSource(device, softcap_metal_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const softcap = try mtl.Pipeline.init(device, lib, "tf_ink2_small_sioq_softcap30", false);
        errdefer softcap.deinit();
        const copy_vocab = try mtl.Pipeline.init(device, lib, "tf_ink2_small_sioq_copy_vocab", false);
        errdefer copy_vocab.deinit();
        const unembed_tmp = try device.buffer(unembed_max_rows * unembed_pad_n * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer unembed_tmp.deinit();

        if (alt_bits) |ab| {
            std.log.info(
                "inkling2_small: SiOQ-nax trunk loaded (SIOQ0001 v0.{d}.{d}, abi=1/nax, trunk=Q{d}+Q{d}_g64, unembed=Q{d}_g64, {d} tensors, CRC32C=PASS, SHA256={x}, {d:.2} GiB zero-copy mmap)",
                .{ ver_major, ver_minor, trunk_bits, ab, unembed.bits, tensor_count, weights_sha[0..6], @as(f64, @floatFromInt(mapped.size)) / (1 << 30) },
            );
        } else {
            std.log.info(
                "inkling2_small: SiOQ-nax trunk loaded (SIOQ0001 v0.{d}.{d}, abi=1/nax, trunk=Q{d}_g64, unembed=Q{d}_g64, {d} tensors, CRC32C=PASS, SHA256={x}, {d:.2} GiB zero-copy mmap)",
                .{ ver_major, ver_minor, trunk_bits, unembed.bits, tensor_count, weights_sha[0..6], @as(f64, @floatFromInt(mapped.size)) / (1 << 30) },
            );
        }

        return .{
            .mapped = mapped,
            .buf = buf,
            .layers = layers,
            .unembed = unembed,
            .proj_6144_4608 = p_6144,
            .proj_1024_4608 = p_1024,
            .proj_768_4608 = p_768,
            .proj_4608_6144 = p_4608,
            .alt_proj_6144_4608 = ap_6144,
            .alt_proj_1024_4608 = ap_1024,
            .alt_proj_768_4608 = ap_768,
            .alt_proj_4608_6144 = ap_4608,
            .proj_unembed = p_unembed,
            .softcap = softcap,
            .copy_vocab = copy_vocab,
            .unembed_tmp = unembed_tmp,
            .trunk_bits = trunk_bits,
            .alt_bits = alt_bits,
            .unembed_bits = unembed.bits,
            .weights_sha256 = weights_sha,
        };
    }

    pub fn deinit(t: *Trunk) void {
        t.unembed_tmp.deinit();
        t.copy_vocab.deinit();
        t.softcap.deinit();
        t.proj_unembed.deinit();
        if (t.alt_proj_4608_6144) |p| p.deinit();
        if (t.alt_proj_768_4608) |p| p.deinit();
        if (t.alt_proj_1024_4608) |p| p.deinit();
        if (t.alt_proj_6144_4608) |p| p.deinit();
        t.proj_4608_6144.deinit();
        t.proj_768_4608.deinit();
        t.proj_1024_4608.deinit();
        t.proj_6144_4608.deinit();
        t.buf.deinit();
        t.mapped.deinit();
    }

    fn lr(x: Ref) lane.Ref {
        return .{ .buf = x.buf, .off = x.off };
    }

    fn runMat(t: *const Trunk, proj: lane.Projection, e: mtl.ComputeEncoder, m: Matrix, x: Ref, y: Ref, rows: u32) void {
        proj.encode(e, lr(x), .{ .buf = t.buf, .off = m.w_off }, .{ .buf = t.buf, .off = m.sb_off }, lr(y), rows) catch unreachable;
    }

    fn runTrunkMat(t: *const Trunk, main_proj: lane.Projection, alt_proj: ?lane.Projection, e: mtl.ComputeEncoder, m: Matrix, x: Ref, y: Ref, rows: u32) void {
        const proj = if (m.bits == t.trunk_bits) main_proj else alt_proj.?;
        t.runMat(proj, e, m, x, y, rows);
    }

    pub fn encodeAttn(t: *const Trunk, e: mtl.ComputeEncoder, layer: usize, q_in: Ref, k_in: Ref, v_in: Ref, q_out: Ref, k_out: Ref, v_out: Ref, r_out: Ref, g_out: Ref, rows: u32) void {
        const l = &t.layers[layer];
        t.runTrunkMat(t.proj_6144_4608, t.alt_proj_6144_4608, e, l.wq, q_in, q_out, rows);
        t.runTrunkMat(t.proj_1024_4608, t.alt_proj_1024_4608, e, l.wk, k_in, k_out, rows);
        t.runTrunkMat(t.proj_1024_4608, t.alt_proj_1024_4608, e, l.wv, v_in, v_out, rows);
        t.runTrunkMat(t.proj_768_4608, t.alt_proj_768_4608, e, l.wr, q_in, r_out, rows);
        t.runTrunkMat(t.proj_6144_4608, t.alt_proj_6144_4608, e, l.gate, q_in, g_out, rows);
    }

    pub fn encodeWo(t: *const Trunk, e: mtl.ComputeEncoder, layer: usize, x: Ref, out: Ref, rows: u32) void {
        t.runTrunkMat(t.proj_4608_6144, t.alt_proj_4608_6144, e, t.layers[layer].wo, x, out, rows);
    }

    pub fn encodeLogits(t: *const Trunk, e: mtl.ComputeEncoder, x: Ref, out: Ref, rows: u32, valid_vocab: u32) void {
        std.debug.assert(rows > 0 and rows <= unembed_max_rows and valid_vocab <= unembed_pad_n);
        var done: u32 = 0;
        while (done < rows) {
            const chunk: u32 = @min(rows - done, @as(u32, @intCast(lane.reg_rows)));
            t.runMat(
                t.proj_unembed,
                e,
                t.unembed,
                .{ .buf = x.buf, .off = x.off + @as(usize, done) * state.hidden * 2 },
                .{ .buf = t.unembed_tmp, .off = @as(usize, done) * unembed_pad_n * 2 },
                chunk,
            );
            done += chunk;
        }
        e.barrier();
        e.setPipeline(t.softcap);
        e.setBuffer(t.unembed_tmp, 0, 0);
        e.setBuffer(out.buf, out.off, 1);
        e.setValue(SoftcapArgs{ .rows = rows, .pad_vocab = unembed_pad_n, .valid_vocab = valid_vocab }, 2);
        e.dispatchThreads(mtl.Size.of(valid_vocab, rows, 1), mtl.Size.of(256, 1, 1));
    }

    /// Raw BF16 unembed logits [rows, valid_vocab] (no softcap), for Small DSpark base logits.
    pub fn encodeBaseLogits(t: *const Trunk, e: mtl.ComputeEncoder, x: Ref, out: Ref, rows: u32, valid_vocab: u32) void {
        std.debug.assert(rows > 0 and rows <= unembed_max_rows and valid_vocab <= unembed_pad_n);
        var done: u32 = 0;
        while (done < rows) {
            const chunk: u32 = @min(rows - done, @as(u32, @intCast(lane.reg_rows)));
            t.runMat(
                t.proj_unembed,
                e,
                t.unembed,
                .{ .buf = x.buf, .off = x.off + @as(usize, done) * state.hidden * 2 },
                .{ .buf = t.unembed_tmp, .off = @as(usize, done) * unembed_pad_n * 2 },
                chunk,
            );
            done += chunk;
        }
        e.barrier();
        e.setPipeline(t.copy_vocab);
        e.setBuffer(t.unembed_tmp, 0, 0);
        e.setBuffer(out.buf, out.off, 1);
        e.setValue(SoftcapArgs{ .rows = rows, .pad_vocab = unembed_pad_n, .valid_vocab = valid_vocab }, 2);
        e.dispatchThreads(mtl.Size.of(valid_vocab, rows, 1), mtl.Size.of(256, 1, 1));
    }

    /// Dequantizes the packed SiOQ unembed rows into row-major BF16 [vocab_n, hidden] (tail rows >= unembed_valid_n zeroed).
    pub fn dequantUnembedBf16(t: *const Trunk, out: []u16, vocab_n: usize) void {
        const k = t.unembed.k;
        std.debug.assert(out.len == vocab_n * k);
        @memset(out, 0);
        const w_bytes = t.unembed.n * k * t.unembed.bits / 8;
        const sb_bytes = (k / 64) * t.unembed.n * 4;
        const w_ptr: [*]const u32 = @ptrCast(@alignCast(t.mapped.bytes.ptr + t.unembed.w_off));
        const sb_ptr: [*]const u16 = @ptrCast(@alignCast(t.mapped.bytes.ptr + t.unembed.sb_off));
        dequantRowMajorBf16(w_ptr[0 .. w_bytes / 4], sb_ptr[0 .. sb_bytes / 2], t.unembed.n, @min(vocab_n, unembed_valid_n), k, t.unembed.bits, out);
    }
};
