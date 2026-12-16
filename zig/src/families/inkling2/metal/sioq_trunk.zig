//! Zero-copy mmap SiOQ (SIOQ0001 v0.7.0, layout_abi=1/nax) Q6_g64 / Q8_g64 trunk & unembed loader for Inkling 2 Mini on Metal 4.1 NAX.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../../../core/lane_projection.zig");
const q4 = @import("draft_head_q4.zig");
const state = @import("state.zig");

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
pub const unembed_valid_n: usize = 200058;
pub const unembed_max_rows: usize = state.batch_rows;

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

const softcap_metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct SoftcapArgs { uint rows, pad_vocab, valid_vocab; };
    \\kernel void tf_ink2_sioq_softcap30(
    \\    const device bfloat* src [[buffer(0)]],
    \\    device float* dst [[buffer(1)]],
    \\    constant SoftcapArgs& a [[buffer(2)]],
    \\    uint2 at [[thread_position_in_grid]]) {
    \\  const uint v = at.x, r = at.y;
    \\  if (v >= a.valid_vocab || r >= a.rows) return;
    \\  const float x = float(src[size_t(r) * a.pad_vocab + v]);
    \\  dst[size_t(r) * a.valid_vocab + v] = 30.0f * tanh(x / 30.0f);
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
    layers: [24]LayerMatrices,
    unembed: Matrix,
    proj_3072_2304: lane.Projection,
    proj_1024_2304: lane.Projection,
    proj_384_2304: lane.Projection,
    proj_2304_3072: lane.Projection,
    alt_proj_3072_2304: ?lane.Projection = null,
    alt_proj_1024_2304: ?lane.Projection = null,
    alt_proj_384_2304: ?lane.Projection = null,
    alt_proj_2304_3072: ?lane.Projection = null,
    proj_unembed: lane.Projection,
    softcap: mtl.Pipeline,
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

        // Pre-touch mapped pages cleanly before Metal GPU access (PR #6686).
        _ = mapped.touchResident(.{});

        var layers: [24]LayerMatrices = undefined;
        var seen_layers: [24][6]bool = @splat(@splat(false));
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
            if (l_idx >= 24) return error.UnknownSioqTensor;
            const suffix = rest[dot + 1 ..];
            if (std.mem.eql(u8, suffix, "attn.wq_du.weight")) {
                if (rows != 3072 or cols != 2304) return error.BadSioqShape;
                layers[l_idx].wq = mat;
                seen_layers[l_idx][0] = true;
            } else if (std.mem.eql(u8, suffix, "attn.wk_dv.weight")) {
                if (rows != 1024 or cols != 2304) return error.BadSioqShape;
                layers[l_idx].wk = mat;
                seen_layers[l_idx][1] = true;
            } else if (std.mem.eql(u8, suffix, "attn.wv_dv.weight")) {
                if (rows != 1024 or cols != 2304) return error.BadSioqShape;
                layers[l_idx].wv = mat;
                seen_layers[l_idx][2] = true;
            } else if (std.mem.eql(u8, suffix, "attn.wr_du.weight")) {
                if (rows != 384 or cols != 2304) return error.BadSioqShape;
                layers[l_idx].wr = mat;
                seen_layers[l_idx][3] = true;
            } else if (std.mem.eql(u8, suffix, "attn.gate_attn.weight")) {
                if (rows != 3072 or cols != 2304) return error.BadSioqShape;
                layers[l_idx].gate = mat;
                seen_layers[l_idx][4] = true;
            } else if (std.mem.eql(u8, suffix, "attn.wo_ud.weight")) {
                if (rows != 2304 or cols != 3072) return error.BadSioqShape;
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
        for (0..24) |li| {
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

        const p_3072 = try lane.Projection.init(gpa, device, .{ .n = 3072, .k = 2304, .format = .{ .bits = trunk_bits, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        errdefer p_3072.deinit();
        const p_1024 = try lane.Projection.init(gpa, device, .{ .n = 1024, .k = 2304, .format = .{ .bits = trunk_bits, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        errdefer p_1024.deinit();
        const p_384 = try lane.Projection.init(gpa, device, .{ .n = 384, .k = 2304, .format = .{ .bits = trunk_bits, .group = 64 }, .sk = 6, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        errdefer p_384.deinit();
        const p_2304 = try lane.Projection.init(gpa, device, .{ .n = 2304, .k = 3072, .format = .{ .bits = trunk_bits, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        errdefer p_2304.deinit();
        var ap_3072: ?lane.Projection = null;
        var ap_1024: ?lane.Projection = null;
        var ap_384: ?lane.Projection = null;
        var ap_2304: ?lane.Projection = null;
        errdefer {
            if (ap_2304) |p| p.deinit();
            if (ap_384) |p| p.deinit();
            if (ap_1024) |p| p.deinit();
            if (ap_3072) |p| p.deinit();
        }
        if (alt_bits) |ab| {
            ap_3072 = try lane.Projection.init(gpa, device, .{ .n = 3072, .k = 2304, .format = .{ .bits = ab, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
            ap_1024 = try lane.Projection.init(gpa, device, .{ .n = 1024, .k = 2304, .format = .{ .bits = ab, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
            ap_384 = try lane.Projection.init(gpa, device, .{ .n = 384, .k = 2304, .format = .{ .bits = ab, .group = 64 }, .sk = 6, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
            ap_2304 = try lane.Projection.init(gpa, device, .{ .n = 2304, .k = 3072, .format = .{ .bits = ab, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = state.prompt_rows });
        }
        const p_unembed = try lane.Projection.init(gpa, device, .{ .n = unembed_pad_n, .k = state.hidden, .format = .{ .bits = unembed.bits, .group = 64 }, .sk = 1, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = false, .rows = lane.reg_rows });
        errdefer p_unembed.deinit();

        const lib = try mtl.Library.fromSource(device, softcap_metal_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const softcap = try mtl.Pipeline.init(device, lib, "tf_ink2_sioq_softcap30", false);
        errdefer softcap.deinit();
        const unembed_tmp = try device.buffer(unembed_max_rows * unembed_pad_n * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer unembed_tmp.deinit();

        if (alt_bits) |ab| {
            std.log.info(
                "inkling2_loop: SiOQ-nax trunk loaded (SIOQ0001 v0.{d}.{d}, abi=1/nax, trunk=Q{d}+Q{d}_g64, unembed=Q{d}_g64, {d} tensors, CRC32C=PASS, SHA256={x}, {d:.2} GiB zero-copy mmap)",
                .{ ver_major, ver_minor, trunk_bits, ab, unembed.bits, tensor_count, weights_sha[0..6], @as(f64, @floatFromInt(mapped.size)) / (1 << 30) },
            );
        } else {
            std.log.info(
                "inkling2_loop: SiOQ-nax trunk loaded (SIOQ0001 v0.{d}.{d}, abi=1/nax, trunk=Q{d}_g64, unembed=Q{d}_g64, {d} tensors, CRC32C=PASS, SHA256={x}, {d:.2} GiB zero-copy mmap)",
                .{ ver_major, ver_minor, trunk_bits, unembed.bits, tensor_count, weights_sha[0..6], @as(f64, @floatFromInt(mapped.size)) / (1 << 30) },
            );
        }

        return .{
            .mapped = mapped,
            .buf = buf,
            .layers = layers,
            .unembed = unembed,
            .proj_3072_2304 = p_3072,
            .proj_1024_2304 = p_1024,
            .proj_384_2304 = p_384,
            .proj_2304_3072 = p_2304,
            .alt_proj_3072_2304 = ap_3072,
            .alt_proj_1024_2304 = ap_1024,
            .alt_proj_384_2304 = ap_384,
            .alt_proj_2304_3072 = ap_2304,
            .proj_unembed = p_unembed,
            .softcap = softcap,
            .unembed_tmp = unembed_tmp,
            .trunk_bits = trunk_bits,
            .alt_bits = alt_bits,
            .unembed_bits = unembed.bits,
            .weights_sha256 = weights_sha,
        };
    }

    pub fn deinit(t: *Trunk) void {
        t.unembed_tmp.deinit();
        t.softcap.deinit();
        t.proj_unembed.deinit();
        if (t.alt_proj_2304_3072) |p| p.deinit();
        if (t.alt_proj_384_2304) |p| p.deinit();
        if (t.alt_proj_1024_2304) |p| p.deinit();
        if (t.alt_proj_3072_2304) |p| p.deinit();
        t.proj_2304_3072.deinit();
        t.proj_384_2304.deinit();
        t.proj_1024_2304.deinit();
        t.proj_3072_2304.deinit();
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
        t.runTrunkMat(t.proj_3072_2304, t.alt_proj_3072_2304, e, l.wq, q_in, q_out, rows);
        t.runTrunkMat(t.proj_1024_2304, t.alt_proj_1024_2304, e, l.wk, k_in, k_out, rows);
        t.runTrunkMat(t.proj_1024_2304, t.alt_proj_1024_2304, e, l.wv, v_in, v_out, rows);
        t.runTrunkMat(t.proj_384_2304, t.alt_proj_384_2304, e, l.wr, q_in, r_out, rows);
        t.runTrunkMat(t.proj_3072_2304, t.alt_proj_3072_2304, e, l.gate, q_in, g_out, rows);
    }

    pub fn encodeWo(t: *const Trunk, e: mtl.ComputeEncoder, layer: usize, x: Ref, out: Ref, rows: u32) void {
        t.runTrunkMat(t.proj_2304_3072, t.alt_proj_2304_3072, e, t.layers[layer].wo, x, out, rows);
    }

    pub fn encodeLogits(t: *const Trunk, e: mtl.ComputeEncoder, x: Ref, out: Ref, rows: u32, valid_vocab: u32) void {
        std.debug.assert(rows > 0 and rows <= unembed_max_rows and valid_vocab <= unembed_pad_n);
        t.runMat(t.proj_unembed, e, t.unembed, x, .{ .buf = t.unembed_tmp, .off = 0 }, rows);
        e.barrier();
        e.setPipeline(t.softcap);
        e.setBuffer(t.unembed_tmp, 0, 0);
        e.setBuffer(out.buf, out.off, 1);
        e.setValue(SoftcapArgs{ .rows = rows, .pad_vocab = unembed_pad_n, .valid_vocab = valid_vocab }, 2);
        e.dispatchThreads(mtl.Size.of(valid_vocab, rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeUnembedBf16(t: *const Trunk, e: mtl.ComputeEncoder, x: Ref, out: Ref, rows: u32) void {
        var base: u32 = 0;
        while (base < rows) {
            const take: u32 = @min(rows - base, @as(u32, unembed_max_rows));
            t.runMat(
                t.proj_unembed,
                e,
                t.unembed,
                .{ .buf = x.buf, .off = x.off + @as(usize, base) * state.hidden * 2 },
                .{ .buf = out.buf, .off = out.off + @as(usize, base) * unembed_pad_n * 2 },
                take,
            );
            base += take;
        }
    }

    /// Reconstructs unembed rows as temporary BF16 to initialize DFlash2's Q4 draft head without keeping BF16 unembed in RAM.
    pub fn initDraftHeadQ4(t: *const Trunk, gpa: std.mem.Allocator, device: mtl.Device, valid_vocab: usize) !q4.DraftHeadQ4 {
        const tmp = try gpa.alloc(u16, valid_vocab * state.hidden);
        defer gpa.free(tmp);
        const w_bytes = t.unembed.n * t.unembed.k * t.unembed.bits / 8;
        const sb_bytes = (t.unembed.k / 64) * t.unembed.n * 4;
        const w_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, t.mapped.bytes[t.unembed.w_off..][0..w_bytes]));
        const sb_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, t.mapped.bytes[t.unembed.sb_off..][0..sb_bytes]));
        dequantRowMajorBf16(w_u32, sb_u16, t.unembed.n, valid_vocab, t.unembed.k, t.unembed.bits, tmp);
        return q4.init(device, tmp, @intCast(valid_vocab), @intCast(state.hidden));
    }

    pub fn maybeInitDraftHeadQ4(t: *const Trunk, gpa: std.mem.Allocator, device: mtl.Device, valid_vocab: u32, used_bytes: u64, limit_bytes: u64) !?q4.DraftHeadQ4 {
        if (!try q4.enabled()) return null;
        const need = try q4.bytesNeeded(valid_vocab, @intCast(state.hidden));
        if (used_bytes > limit_bytes or need > limit_bytes - used_bytes) return null;
        return try t.initDraftHeadQ4(gpa, device, @intCast(valid_vocab));
    }
};
