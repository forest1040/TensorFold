//! Zero-copy mmap SiOQ v0.8.0 companion Q6_g64 / Q4_g64 DSpark loader for Inkling 2 Small on Metal 4.1 NAX.
//! Pinned to the target pack via header `drafter_target_sha256` (bytes 136..167).
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../../../core/lane_projection.zig");

pub const magic_bytes = "SIOQ0001";
pub const header_size: usize = 256;
pub const desc_size: usize = 256;
pub const abi_apple_nax: u32 = 1;
pub const tier_affine_q4_g64: u32 = 20;
pub const tier_affine_q6_g64: u32 = 22;
pub const scale_g64_affine_sb16: u32 = 10;
pub const nax_align: u32 = 16384;
pub const layers_count: usize = 5;
pub const hidden: usize = 4608;
pub const query: usize = 6144;
pub const kv: usize = 1024;
pub const intermediate: usize = 18432;

pub const Ref = @import("small_dspark_kernels.zig").Ref;

pub const Matrix = struct {
    w_off: usize,
    sb_off: usize,
    n: usize,
    k: usize,
};

pub const LayerMatrices = struct {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    k_ctx: Matrix,
    v_ctx: Matrix,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
};

pub fn isDsparkLinearName(name: []const u8, rank: usize) bool {
    _ = rank;
    if (!std.mem.startsWith(u8, name, "layers.")) return false;
    const rest = name["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const suffix = rest[dot + 1 ..];
    return std.mem.eql(u8, suffix, "self_attn.q_proj.weight") or
        std.mem.eql(u8, suffix, "self_attn.k_proj.weight") or
        std.mem.eql(u8, suffix, "self_attn.v_proj.weight") or
        std.mem.eql(u8, suffix, "self_attn.k_proj_ctx.weight") or
        std.mem.eql(u8, suffix, "self_attn.v_proj_ctx.weight") or
        std.mem.eql(u8, suffix, "self_attn.o_proj.weight") or
        std.mem.eql(u8, suffix, "mlp.gate_proj.weight") or
        std.mem.eql(u8, suffix, "mlp.up_proj.weight") or
        std.mem.eql(u8, suffix, "mlp.down_proj.weight");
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
const Crc32c = std.hash.crc.@"CRC-32/ISCSI";
fn headerCrc32c(hdr: *const [header_size]u8) u32 {
    var copy = hdr.*;
    @memset(copy[68..72], 0);
    return Crc32c.hash(&copy);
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

pub const Pack = struct {
    mapped: mtl.MappedFile,
    buf: mtl.Buffer,
    bits: u8,
    layers: [layers_count]LayerMatrices,
    proj_6144_4608: lane.Projection,
    proj_1024_4608: lane.Projection,
    proj_4608_6144: lane.Projection,
    proj_18432_4608: lane.Projection,
    proj_4608_18432: lane.Projection,

    pub fn residentBytes(p: *const Pack) usize {
        return p.mapped.bytes.len;
    }

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, path: []const u8, expected_target_sha: ?[32]u8) !Pack {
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
        if (expected_target_sha) |want| {
            if (!std.mem.eql(u8, bytes[136..168], &want)) {
                std.log.err("Small DSpark companion pack drafter_target_sha256 mismatch!", .{});
                return error.DrafterTargetShaMismatch;
            }
        }
        const table_bytes = std.math.mul(u64, tensor_count, desc_size) catch return error.BadSioqTable;
        if (table_off + table_bytes > mapped.size or payload_off + payload_bytes > mapped.size) return error.BadSioqBounds;
        _ = mapped.touchResident(.{});

        var layers: [layers_count]LayerMatrices = undefined;
        var seen: [layers_count][9]bool = @splat(@splat(false));
        var payload_sha = std.crypto.hash.sha2.Sha256.init(.{});
        var pack_bits: u8 = 0;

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
            if (scale_mode != scale_g64_affine_sb16) return error.UnsupportedSioqTier;
            const t_bits: u8 = if (tier == tier_affine_q6_g64 and rate_q4 == 24)
                6
            else if (tier == tier_affine_q4_g64 and rate_q4 == 16)
                4
            else
                return error.UnsupportedSioqTier;
            if (pack_bits == 0) pack_bits = t_bits else if (pack_bits != t_bits) return error.UnsupportedSioqTier;
            const expect_w = rows * cols * @as(usize, t_bits) / 8;
            const expect_sb = (cols / 64) * rows * 4;
            if (data_bytes_u64 != expect_w or scale_bytes_u64 != expect_sb) return error.BadSioqTensorSize;
            if (data_off_u64 % nax_align != 0 or scale_off_u64 % nax_align != 0) return error.BadSioqAlign;
            const d_slice = bytes[@intCast(data_off_u64)..][0..expect_w];
            const s_slice = bytes[@intCast(scale_off_u64)..][0..expect_sb];
            if (payloadCrc32c(d_slice, s_slice) != want_crc) return error.BadSioqPayloadCrc;
            payload_sha.update(d_slice);
            payload_sha.update(s_slice);

            const mat: Matrix = .{ .w_off = @intCast(data_off_u64), .sb_off = @intCast(scale_off_u64), .n = rows, .k = cols };
            if (!std.mem.startsWith(u8, name, "layers.")) return error.UnknownSioqTensor;
            const rest = name["layers.".len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.UnknownSioqTensor;
            const li = std.fmt.parseInt(usize, rest[0..dot], 10) catch return error.UnknownSioqTensor;
            if (li >= layers_count) return error.UnknownSioqTensor;
            const suf = rest[dot + 1 ..];
            if (std.mem.eql(u8, suf, "self_attn.q_proj.weight")) {
                layers[li].q = mat;
                seen[li][0] = true;
            } else if (std.mem.eql(u8, suf, "self_attn.k_proj.weight")) {
                layers[li].k = mat;
                seen[li][1] = true;
            } else if (std.mem.eql(u8, suf, "self_attn.v_proj.weight")) {
                layers[li].v = mat;
                seen[li][2] = true;
            } else if (std.mem.eql(u8, suf, "self_attn.k_proj_ctx.weight")) {
                layers[li].k_ctx = mat;
                seen[li][3] = true;
            } else if (std.mem.eql(u8, suf, "self_attn.v_proj_ctx.weight")) {
                layers[li].v_ctx = mat;
                seen[li][4] = true;
            } else if (std.mem.eql(u8, suf, "self_attn.o_proj.weight")) {
                layers[li].o = mat;
                seen[li][5] = true;
            } else if (std.mem.eql(u8, suf, "mlp.gate_proj.weight")) {
                layers[li].gate = mat;
                seen[li][6] = true;
            } else if (std.mem.eql(u8, suf, "mlp.up_proj.weight")) {
                layers[li].up = mat;
                seen[li][7] = true;
            } else if (std.mem.eql(u8, suf, "mlp.down_proj.weight")) {
                layers[li].down = mat;
                seen[li][8] = true;
            } else return error.UnknownSioqTensor;
        }
        var got_sha: [32]u8 = undefined;
        payload_sha.final(&got_sha);
        if (!std.mem.eql(u8, &got_sha, bytes[104..136])) return error.BadSioqWeightsSha256;
        for (0..layers_count) |li| for (0..9) |j| if (!seen[li][j]) return error.MissingSioqTensor;

        const buf = try device.bufferNoCopy(mapped.bytes.ptr, mapped.bytes.len, mtl.ResourceOptions.shared);
        errdefer buf.deinit();

        const p_q = try lane.Projection.init(gpa, device, .{ .n = query, .k = hidden, .format = .{ .bits = pack_bits, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = lane.reg_rows });
        errdefer p_q.deinit();
        const p_kv = try lane.Projection.init(gpa, device, .{ .n = kv, .k = hidden, .format = .{ .bits = pack_bits, .group = 64 }, .sk = 6, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = lane.reg_rows });
        errdefer p_kv.deinit();
        const p_o = try lane.Projection.init(gpa, device, .{ .n = hidden, .k = query, .format = .{ .bits = pack_bits, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = lane.reg_rows });
        errdefer p_o.deinit();
        const p_gu = try lane.Projection.init(gpa, device, .{ .n = intermediate, .k = hidden, .format = .{ .bits = pack_bits, .group = 64 }, .sk = 4, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = lane.reg_rows });
        errdefer p_gu.deinit();
        const p_dn = try lane.Projection.init(gpa, device, .{ .n = hidden, .k = intermediate, .format = .{ .bits = pack_bits, .group = 64 }, .sk = 6, .output = .bf16, .precompute_sums = true, .reg = true, .inline_sums = true, .rows = lane.reg_rows });
        errdefer p_dn.deinit();

        std.log.info(
            "inkling2_small: companion Q{d}_g64 DSpark loaded (SIOQ0001 v0.{d}.{d}, abi=1/nax, {d} tensors, CRC32C=PASS, target_sha={x}, {d:.2} GiB zero-copy mmap)",
            .{ pack_bits, ver_major, ver_minor, tensor_count, bytes[136..142], @as(f64, @floatFromInt(mapped.size)) / (1 << 30) },
        );
        return .{
            .mapped = mapped,
            .buf = buf,
            .bits = pack_bits,
            .layers = layers,
            .proj_6144_4608 = p_q,
            .proj_1024_4608 = p_kv,
            .proj_4608_6144 = p_o,
            .proj_18432_4608 = p_gu,
            .proj_4608_18432 = p_dn,
        };
    }

    pub fn deinit(p: *Pack) void {
        p.proj_4608_18432.deinit();
        p.proj_18432_4608.deinit();
        p.proj_4608_6144.deinit();
        p.proj_1024_4608.deinit();
        p.proj_6144_4608.deinit();
        p.buf.deinit();
        p.mapped.deinit();
    }

    fn lr(x: Ref) lane.Ref {
        return .{ .buf = x.buf, .off = x.off };
    }

    pub fn run(p: *const Pack, proj: lane.Projection, e: mtl.ComputeEncoder, m: Matrix, x: Ref, y: Ref, rows: usize) void {
        var done: usize = 0;
        while (done < rows) {
            const chunk = @min(rows - done, lane.reg_rows);
            proj.encode(
                e,
                lr(.{ .buf = x.buf, .off = x.off + done * m.k * 2 }),
                .{ .buf = p.buf, .off = m.w_off },
                .{ .buf = p.buf, .off = m.sb_off },
                lr(.{ .buf = y.buf, .off = y.off + done * m.n * 2 }),
                @intCast(chunk),
            ) catch unreachable;
            done += chunk;
        }
    }
};
