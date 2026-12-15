//! Zero-copy SiOQ v0.9.3 Family H (`HI8`, `HI6`, `HI4_ROW_U4`, `HI4_G128_U4`, `HSQ4_ROW_U2_G8`, `HSQ4_ROW_U4_G16`)
//! + selective `ROT_HWIDE` Metal dense linear engine for Qwen4.
//!
//! Maps optional `dense_sioq_hi.sioq` (`SIOQ0001` 16 KiB-aligned shard) via `mmap` ->
//! `MTLDevice.newBufferWithBytesNoCopy` (zero host copy, zero VRAM duplication) and dispatches
//! tagged `Model.Matrix` projections with exact bit-parity to `sioq/src/core/sioq_math.c`.
const std = @import("std");
const cfg = @import("config.zig");

pub const filename = "dense_sioq_hi.sioq";

const header_size: usize = 256;
const desc_size: usize = 256;
const magic_bytes = "SIOQ0001";

const tier_hi8: u32 = 17;
const tier_hsq4: u32 = 18;
const tier_hi6: u32 = 23;
const tier_hi4: u32 = 24;

const rot_none: u32 = 0;
const rot_h128: u32 = 1;
const rot_hwide: u32 = 2;

const scale_hsq4_row_u4_g16: u32 = 8;
const scale_hi_row_f16: u32 = 11;
const scale_hi_g128_f16: u32 = 12;
const scale_hi4_g128_u4: u32 = 13;
const scale_hsq4_row_u2_g8: u32 = 14;
const scale_hi4_row_u4: u32 = 15;

pub const Entry = struct {
    data_off: usize,
    scale_off: usize,
    rows: u32,
    cols: u32,
    tier: u32,
    scale_mode: u32,
    rotation: u32,
    rot_seed_right: u64,
    sign_off: usize = 0,
};

const RotArgs = extern struct {
    rows: u32,
    cols: u32,
    rot_width: u32,
    has_signs: u32,
};

const LinearArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    tier: u32,
    scale_mode: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct HiRotArgs {
    \\  uint rows, cols, rot_width, has_signs;
    \\};
    \\
    \\struct HiLinearArgs {
    \\  uint rows, n, k, tier, scale_mode, pad0, pad1, pad2;
    \\};
    \\
    \\// Exact normalized Sylvester FWHT over `rot_width` in {128, 256, 512, 1024, 2048, 4096}.
    \\// 1 threadgroup (128 threads) per (row, rot_width-block). Matches sioq_rot_h128_1d / sioq_rot_hwide_1d!
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_rot_x(
    \\    const device bfloat* X     [[buffer(0)]],
    \\    const device float* signsR [[buffer(1)]],
    \\    device float* X_rot        [[buffer(2)]],
    \\    constant HiRotArgs& a      [[buffer(3)]],
    \\    uint2 tgid                 [[threadgroup_position_in_grid]],
    \\    uint tid                   [[thread_index_in_threadgroup]])
    \\{
    \\  const uint rw = a.rot_width;
    \\  const uint blk = tgid.x;
    \\  const uint row = tgid.y;
    \\  const uint c0 = blk * rw;
    \\  if (row >= a.rows || c0 >= a.cols) return;
    \\
    \\  const device bfloat* src = X + ulong(row) * ulong(a.cols) + c0;
    \\  device float* dst = X_rot + ulong(row) * ulong(a.cols) + c0;
    \\
    \\  if (rw <= 1u) {
    \\    for (uint i = tid; i < a.cols; i += 128u) {
    \\      dst[i] = float(src[i]);
    \\    }
    \\    return;
    \\  }
    \\
    \\  threadgroup float tg[4096];
    \\  const device float* sr = signsR + c0;
    \\  for (uint i = tid; i < rw; i += 128u) {
    \\    float v = float(src[i]);
    \\    tg[i] = (a.has_signs != 0u) ? (v * sr[i]) : v;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  const uint half_w = rw >> 1u;
    \\  for (uint len = 1u; len < rw; len <<= 1u) {
    \\    const uint mask = len - 1u;
    \\    for (uint p = tid; p < half_w; p += 128u) {
    \\      const uint g = p / len;
    \\      const uint o = p & mask;
    \\      const uint i0 = (g * (len << 1u)) + o;
    \\      const uint i1 = i0 + len;
    \\      const float x0 = tg[i0];
    \\      const float x1 = tg[i1];
    \\      tg[i0] = x0 + x1;
    \\      tg[i1] = x0 - x1;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  const float inv_sq = rsqrt(float(rw));
    \\  for (uint i = tid; i < rw; i += 128u) {
    \\    dst[i] = tg[i] * inv_sq;
    \\  }
    \\}
    \\
    \\constant char HSQ4_GAUSS_LUT[16] = {
    \\  -124, -100, -80, -63, -48, -34, -20, -7,
    \\     7,   20,  34,  48,  63,  80, 100, 124
    \\};
    \\
    \\// Zero-copy Family H linear projection: HI8 (17), HSQ4 (18), HI6 (23), HI4 (24) -> BF16 Y[rows, N].
    \\// 4 output rows per threadgroup (1 simdgroup = 32 lanes per output row).
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_linear_bf16(
    \\    const device float* X_rot  [[buffer(0)]],
    \\    const device uchar* W_data [[buffer(1)]],
    \\    const device uchar* W_sc   [[buffer(2)]],
    \\    device bfloat* Y           [[buffer(3)]],
    \\    constant HiLinearArgs& a   [[buffer(4)]],
    \\    uint2 tgid                 [[threadgroup_position_in_grid]],
    \\    uint sgi                   [[simdgroup_index_in_threadgroup]],
    \\    uint lane                  [[thread_index_in_simdgroup]])
    \\{
    \\  const uint out_r = tgid.x * 4u + sgi;
    \\  const uint tok_r = tgid.y;
    \\  if (out_r >= a.n || tok_r >= a.rows) return;
    \\
    \\  const uint K = a.k;
    \\  const uint k_blocks = K >> 7u;
    \\  const device float* x_row = X_rot + ulong(tok_r) * ulong(K);
    \\  const device half* super_f16 = (const device half*)W_sc;
    \\  float acc = 0.0f;
    \\
    \\  if (a.tier == 17u) {
    \\    // HI8: int8 [N, K], scales = HI_ROW_F16 (11) or HI_G128_F16 (12)
    \\    const device char* w_row = ((const device char*)W_data) + ulong(out_r) * ulong(K);
    \\    const bool is_row_sc = (a.scale_mode == 11u);
    \\    for (uint b = 0u; b < k_blocks; ++b) {
    \\      const uint k0 = b * 128u + lane * 4u;
    \\      const char4 w4 = *(const device char4*)(w_row + k0);
    \\      const float4 x4 = *(const device float4*)(x_row + k0);
    \\      const float d = dot(float4(w4), x4);
    \\      acc = is_row_sc ? (acc + d) : fma(d, float(super_f16[ulong(out_r) * ulong(k_blocks) + b]), acc);
    \\    }
    \\    float sum = simd_sum(acc);
    \\    if (is_row_sc) sum *= float(super_f16[out_r]);
    \\    if (lane == 0u) Y[ulong(tok_r) * ulong(a.n) + out_r] = bfloat(sum);
    \\  } else if (a.tier == 23u) {
    \\    // HI6: per-row [lo4 (K/2) | hi2 (K/4)], 1-op u6 -> int8: char(((u6 & 0x3F) << 2) ^ 0x80)
    \\    const ulong lo_bytes = ulong(K >> 1u);
    \\    const ulong row_stride = lo_bytes + ulong(K >> 2u);
    \\    const device uchar* lo4 = W_data + ulong(out_r) * row_stride;
    \\    const device uchar* hi2 = lo4 + lo_bytes;
    \\    const bool is_row_sc = (a.scale_mode == 11u);
    \\    for (uint b = 0u; b < k_blocks; ++b) {
    \\      const uint k0 = b * 128u + lane * 4u;
    \\      const uchar b0 = lo4[k0 >> 1u];
    \\      const uchar b1 = lo4[(k0 >> 1u) + 1u];
    \\      const uchar h  = hi2[k0 >> 2u];
    \\      const uint u0 = uint(b0 & 0x0Fu) | ((uint(h >> 0u) & 3u) << 4u);
    \\      const uint u1 = uint(b0 >> 4u)   | ((uint(h >> 2u) & 3u) << 4u);
    \\      const uint u2 = uint(b1 & 0x0Fu) | ((uint(h >> 4u) & 3u) << 4u);
    \\      const uint u3 = uint(b1 >> 4u)   | ((uint(h >> 6u) & 3u) << 4u);
    \\      const float4 w4 = float4(
    \\          float(char(((u0 & 0x3Fu) << 2u) ^ 0x80u)),
    \\          float(char(((u1 & 0x3Fu) << 2u) ^ 0x80u)),
    \\          float(char(((u2 & 0x3Fu) << 2u) ^ 0x80u)),
    \\          float(char(((u3 & 0x3Fu) << 2u) ^ 0x80u)));
    \\      const float4 x4 = *(const device float4*)(x_row + k0);
    \\      const float d = dot(w4, x4);
    \\      acc = is_row_sc ? (acc + d) : fma(d, float(super_f16[ulong(out_r) * ulong(k_blocks) + b]), acc);
    \\    }
    \\    float sum = simd_sum(acc);
    \\    if (is_row_sc) sum *= float(super_f16[out_r]);
    \\    if (lane == 0u) Y[ulong(tok_r) * ulong(a.n) + out_r] = bfloat(sum);
    \\  } else if (a.tier == 18u) {
    \\    // HSQ4 (18): [N, K/2] nibbles + W_sc = [super_f16 (N * 2B) | sub (N * K/32 B)]
    \\    const device uchar* sub_base = W_sc + ulong(a.n) * 2ul;
    \\    const device uchar* rcodes = W_data + ulong(out_r) * ulong(K >> 1u);
    \\    const device uchar* rsubs  = sub_base + ulong(out_r) * ulong(K >> 5u);
    \\    if (a.scale_mode == 14u) {
    \\      // HSQ4-Unif-G8: per-8 U2 sub-scale, zero-LUT exact INT8
    \\      for (uint b = 0u; b < k_blocks; ++b) {
    \\        const uint k0 = b * 128u + lane * 4u;
    \\        const uint g8 = k0 >> 3u;
    \\        const uchar sp = rsubs[g8 >> 2u];
    \\        const uint cg = (uint(sp) >> ((g8 & 3u) * 2u)) & 3u;
    \\        const int mult = 2 * (4 - int(cg));
    \\        const uchar b0 = rcodes[k0 >> 1u];
    \\        const uchar b1 = rcodes[(k0 >> 1u) + 1u];
    \\        const int q0 = int(b0 & 0x0Fu);
    \\        const int q1 = int(b0 >> 4u);
    \\        const int q2 = int(b1 & 0x0Fu);
    \\        const int q3 = int(b1 >> 4u);
    \\        const float4 w4 = float4(
    \\            float((2 * q0 - 15) * mult),
    \\            float((2 * q1 - 15) * mult),
    \\            float((2 * q2 - 15) * mult),
    \\            float((2 * q3 - 15) * mult));
    \\        const float4 x4 = *(const device float4*)(x_row + k0);
    \\        acc += dot(w4, x4);
    \\      }
    \\    } else {
    \\      // HSQ4-Gauss-G16-U4 (scale_mode == 8u): per-16 U4 sub-scale + 16B Gauss LUT
    \\      for (uint b = 0u; b < k_blocks; ++b) {
    \\        const uint k0 = b * 128u + lane * 4u;
    \\        const uint sg = k0 >> 4u;
    \\        const uchar sb = rsubs[sg >> 1u];
    \\        const int mg = int(((sg & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) + 1;
    \\        const uchar b0 = rcodes[k0 >> 1u];
    \\        const uchar b1 = rcodes[(k0 >> 1u) + 1u];
    \\        const int p0 = int(HSQ4_GAUSS_LUT[b0 & 0x0Fu]) * mg;
    \\        const int p1 = int(HSQ4_GAUSS_LUT[b0 >> 4u])   * mg;
    \\        const int p2 = int(HSQ4_GAUSS_LUT[b1 & 0x0Fu]) * mg;
    \\        const int p3 = int(HSQ4_GAUSS_LUT[b1 >> 4u])   * mg;
    \\        const int w0 = (p0 >= 0) ? ((p0 + 8) >> 4) : -((-p0 + 8) >> 4);
    \\        const int w1 = (p1 >= 0) ? ((p1 + 8) >> 4) : -((-p1 + 8) >> 4);
    \\        const int w2 = (p2 >= 0) ? ((p2 + 8) >> 4) : -((-p2 + 8) >> 4);
    \\        const int w3 = (p3 >= 0) ? ((p3 + 8) >> 4) : -((-p3 + 8) >> 4);
    \\        const float4 w4 = float4(float(w0), float(w1), float(w2), float(w3));
    \\        const float4 x4 = *(const device float4*)(x_row + k0);
    \\        acc += dot(w4, x4);
    \\      }
    \\    }
    \\    float sum = simd_sum(acc) * float(super_f16[out_r]);
    \\    if (lane == 0u) Y[ulong(tok_r) * ulong(a.n) + out_r] = bfloat(sum);
    \\  } else {
    \\    // HI4 (24): [N, K/2] offset-8 nibbles + contiguous scales = [super_f16 | sub_u4 (N, K/32)]
    \\    const bool is_row_sc = (a.scale_mode == 15u);
    \\    const ulong sup_count = is_row_sc ? ulong(a.n) : (ulong(a.n) * ulong(k_blocks));
    \\    const device uchar* sub_base = W_sc + sup_count * 2ul;
    \\    const device uchar* rcodes = W_data + ulong(out_r) * ulong(K >> 1u);
    \\    const device uchar* rsubs  = sub_base + ulong(out_r) * ulong(K >> 5u);
    \\    for (uint b = 0u; b < k_blocks; ++b) {
    \\      const uint k0 = b * 128u + lane * 4u;
    \\      const uint sg = k0 >> 4u;
    \\      const uchar sb = rsubs[sg >> 1u];
    \\      const int m = int(((sg & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) + 1;
    \\      const uchar b0 = rcodes[k0 >> 1u];
    \\      const uchar b1 = rcodes[(k0 >> 1u) + 1u];
    \\      const int q0 = clamp(int(b0 & 0x0Fu) - 8, -7, 7);
    \\      const int q1 = clamp(int(b0 >> 4u)   - 8, -7, 7);
    \\      const int q2 = clamp(int(b1 & 0x0Fu) - 8, -7, 7);
    \\      const int q3 = clamp(int(b1 >> 4u)   - 8, -7, 7);
    \\      const float4 w4 = float4(float(q0 * m), float(q1 * m), float(q2 * m), float(q3 * m));
    \\      const float4 x4 = *(const device float4*)(x_row + k0);
    \\      const float d = dot(w4, x4);
    \\      acc = is_row_sc ? (acc + d) : fma(d, float(super_f16[ulong(out_r) * ulong(k_blocks) + b]), acc);
    \\    }
    \\    float sum = simd_sum(acc);
    \\    if (is_row_sc) sum *= float(super_f16[out_r]);
    \\    if (lane == 0u) Y[ulong(tok_r) * ulong(a.n) + out_r] = bfloat(sum);
    \\  }
    \\}
;

fn readU16(b: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, b[off..][0..2], .little);
}
fn readU32(b: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, b[off..][0..4], .little);
}
fn readU64(b: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, b[off..][0..8], .little);
}

fn descName(desc: []const u8) []const u8 {
    const raw = desc[0..128];
    return raw[0 .. std.mem.indexOfScalar(u8, raw, 0) orelse 128];
}

fn stripWeightSuffix(name: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - 7] else name;
}

fn stripModelPrefix(name: []const u8) []const u8 {
    if (std.mem.startsWith(u8, name, "model.language_model.")) return name["model.language_model.".len..];
    if (std.mem.startsWith(u8, name, "model.")) return name["model.".len..];
    return name;
}

pub fn rotWideWidth(cols: u32) u32 {
    var w: u32 = 4096;
    while (w > 128 and (w > cols or (cols % w) != 0)) : (w >>= 1) {}
    return w;
}

pub fn fillSplitMixSignsF32(seed: u64, out: []f32) void {
    var z: u64 = seed;
    for (out) |*dst| {
        z = z +% 0x9E3779B97F4A7C15;
        var x: u64 = z;
        x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
        x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
        x = x ^ (x >> 31);
        dst.* = if ((x & 1) != 0) -1.0 else 1.0;
    }
}

fn headerCrc32c(hdr: []const u8) u32 {
    var copy: [header_size]u8 = undefined;
    @memcpy(&copy, hdr[0..header_size]);
    @memset(copy[68..72], 0);
    return std.hash.crc.@"CRC-32/ISCSI".hash(&copy);
}

fn isSupportedHiDesc(tier: u32, scale_mode: u32, rotation: u32, cols: u32) bool {
    if (cols == 0 or (cols & 127) != 0) return false;
    if (rotation != rot_none and rotation != rot_h128 and rotation != rot_hwide) return false;
    return switch (tier) {
        tier_hi8, tier_hi6 => scale_mode == scale_hi_row_f16 or scale_mode == scale_hi_g128_f16,
        tier_hi4 => scale_mode == scale_hi4_row_u4 or scale_mode == scale_hi4_g128_u4,
        tier_hsq4 => scale_mode == scale_hsq4_row_u2_g8 or scale_mode == scale_hsq4_row_u4_g16,
        else => false,
    };
}

pub fn hasContainer(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    _ = a;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, filename }) catch return false;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

/// Tag matching `Matrix` entries in `matrices` with 1-based `sioq_hi_id` by reading only the
/// 256-byte descriptor table of `dense_sioq_hi.sioq` (before `Model.init` copies descriptors).
pub fn tagMatrices(a: std.mem.Allocator, io: std.Io, dir: []const u8, matrices: anytype, p: *cfg.Problem) !usize {
    const path = try std.fs.path.join(a, &.{ dir, filename });
    defer a.free(path);
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return 0;
    defer f.close(io);

    var hdr: [header_size]u8 = undefined;
    if ((try f.readPositionalAll(io, &hdr, 0)) != header_size) return p.reject(filename);
    if (!std.mem.eql(u8, hdr[0..8], magic_bytes)) return p.reject(filename);
    const ver_major = readU16(&hdr, 8);
    const hdr_bytes = readU32(&hdr, 12);
    const tensor_count = readU32(&hdr, 28);
    const table_off = readU64(&hdr, 40);
    const hdr_crc = readU32(&hdr, 68);
    if (ver_major < 8 or ver_major > 9 or hdr_bytes != header_size) return p.reject(filename);
    if (headerCrc32c(&hdr) != hdr_crc) return p.reject(filename);

    const table_bytes = try std.math.mul(usize, tensor_count, desc_size);
    const table = try a.alloc(u8, table_bytes);
    defer a.free(table);
    if ((try f.readPositionalAll(io, table, table_off)) != table_bytes) return p.reject(filename);

    // Map canonicalized stem -> 1-based entry index in dense_sioq_hi.sioq order
    var by_stem: std.StringHashMapUnmanaged(struct { id: u32, rows: u32, cols: u32 }) = .empty;
    defer by_stem.deinit(a);

    var entry_idx: u32 = 0;
    for (0..tensor_count) |i| {
        const desc = table[i * desc_size ..][0..desc_size];
        const tier = readU32(desc, 132);
        const rotation = readU32(desc, 140);
        const scale_mode = readU32(desc, 144);
        const rows = readU32(desc, 156);
        const cols = readU32(desc, 160);
        if (!isSupportedHiDesc(tier, scale_mode, rotation, cols)) continue;
        entry_idx += 1;
        const stem = stripModelPrefix(stripWeightSuffix(descName(desc)));
        try by_stem.put(a, stem, .{ .id = entry_idx, .rows = rows, .cols = cols });
    }

    var matched: usize = 0;
    var it = matrices.iterator();
    while (it.next()) |kv| {
        const stem = stripModelPrefix(stripWeightSuffix(kv.key_ptr.*));
        if (by_stem.get(stem)) |info| {
            const m = kv.value_ptr;
            if (@as(u32, @intCast(m.params.n)) == info.rows and @as(u32, @intCast(m.params.k)) == info.cols) {
                m.sioq_hi_id = info.id;
                matched += 1;
            }
        }
    }
    return matched;
}

pub fn DenseHi(comptime M: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        mapped: M.MappedFile,
        shard_buf: M.Buffer,
        signs_buf: M.Buffer,
        x_rot_buf: M.Buffer,
        x_rot_cap_elems: usize,
        entries: []Entry,
        lib: M.Library,
        rot_pipe: M.Pipeline,
        lin_pipe: M.Pipeline,

        pub fn load(a: std.mem.Allocator, dir: []const u8, device: M.Device, max_rows: usize, max_k: usize, p: *cfg.Problem) !Self {
            const path = try std.fs.path.join(a, &.{ dir, filename });
            defer a.free(path);
            const zpath = try a.allocSentinel(u8, path.len, 0);
            defer a.free(zpath);
            @memcpy(zpath, path);

            const mapped = M.MappedFile.open(zpath) catch return p.reject(filename);
            errdefer mapped.deinit();
            if (mapped.size < header_size) return p.reject(filename);
            const raw = mapped.bytes[0..mapped.size];
            if (!std.mem.eql(u8, raw[0..8], magic_bytes)) return p.reject(filename);
            const ver_major = readU16(raw, 8);
            const hdr_bytes = readU32(raw, 12);
            const tensor_count = readU32(raw, 28);
            const table_off = readU64(raw, 40);
            const hdr_crc = readU32(raw, 68);
            if (ver_major < 8 or ver_major > 9 or hdr_bytes != header_size) return p.reject(filename);
            if (headerCrc32c(raw[0..header_size]) != hdr_crc) return p.reject(filename);
            const table_bytes = std.math.mul(u64, tensor_count, desc_size) catch return p.reject(filename);
            if (table_off + table_bytes > mapped.size) return p.reject(filename);

            _ = mapped.touchResident(.{});

            var list: std.ArrayList(Entry) = .empty;
            defer list.deinit(a);
            var sign_floats: usize = 128; // minimum 128 dummy floats
            var observed_max_k: usize = max_k;

            for (0..tensor_count) |i| {
                const d_off: usize = @intCast(table_off + i * desc_size);
                const desc = raw[d_off..][0..desc_size];
                const tier = readU32(desc, 132);
                const rotation = readU32(desc, 140);
                const scale_mode = readU32(desc, 144);
                const rows = readU32(desc, 156);
                const cols = readU32(desc, 160);
                const data_off = readU64(desc, 172);
                const data_bytes = readU64(desc, 180);
                const scale_off = readU64(desc, 188);
                const scale_bytes = readU64(desc, 196);
                const seed_r = readU64(desc, 228);

                if (!isSupportedHiDesc(tier, scale_mode, rotation, cols)) continue;
                if (data_off + data_bytes > mapped.size or scale_off + scale_bytes > mapped.size) return p.reject(descName(desc));
                if ((data_off & 15) != 0 or (scale_off & 15) != 0) return p.reject(descName(desc));
                if (tier == tier_hsq4) {
                    const need_data: u64 = @as(u64, rows) * @as(u64, cols >> 1);
                    const need_scale: u64 = @as(u64, rows) * 2 + @as(u64, rows) * @as(u64, cols >> 5);
                    if (data_bytes < need_data or scale_bytes < need_scale) return p.reject(descName(desc));
                }

                var ent: Entry = .{
                    .data_off = @intCast(data_off),
                    .scale_off = @intCast(scale_off),
                    .rows = rows,
                    .cols = cols,
                    .tier = tier,
                    .scale_mode = scale_mode,
                    .rotation = rotation,
                    .rot_seed_right = seed_r,
                    .sign_off = 0,
                };
                if (rotation != rot_none and seed_r != 0) {
                    ent.sign_off = sign_floats * @sizeOf(f32);
                    sign_floats += cols;
                }
                if (cols > observed_max_k) observed_max_k = cols;
                try list.append(a, ent);
            }

            const entries = try list.toOwnedSlice(a);
            errdefer a.free(entries);

            const shard_buf = try device.bufferNoCopy(mapped.bytes.ptr, mapped.bytes.len, M.ResourceOptions.shared);
            errdefer shard_buf.deinit();

            const signs_buf = try device.buffer(sign_floats * @sizeOf(f32), M.ResourceOptions.shared);
            errdefer signs_buf.deinit();
            const signs_slice = signs_buf.slice(f32, sign_floats);
            @memset(signs_slice[0..128], 1.0);
            for (entries) |ent| {
                if (ent.rotation != rot_none and ent.rot_seed_right != 0) {
                    const base = ent.sign_off / @sizeOf(f32);
                    fillSplitMixSignsF32(ent.rot_seed_right, signs_slice[base..][0..ent.cols]);
                }
            }

            const x_rot_elems = @max(@as(usize, 1), max_rows) * @max(@as(usize, 128), observed_max_k);
            const x_rot_buf = try device.buffer(x_rot_elems * @sizeOf(f32), M.ResourceOptions.private);
            errdefer x_rot_buf.deinit();

            const lib = try M.Library.fromSource(device, metal_source, .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise });
            errdefer lib.deinit();
            const rot_pipe = try M.Pipeline.init(device, lib, "q4_hi_rot_x", false);
            errdefer rot_pipe.deinit();
            const lin_pipe = try M.Pipeline.init(device, lib, "q4_hi_linear_bf16", false);
            errdefer lin_pipe.deinit();

            return .{
                .a = a,
                .mapped = mapped,
                .shard_buf = shard_buf,
                .signs_buf = signs_buf,
                .x_rot_buf = x_rot_buf,
                .x_rot_cap_elems = x_rot_elems,
                .entries = entries,
                .lib = lib,
                .rot_pipe = rot_pipe,
                .lin_pipe = lin_pipe,
            };
        }

        pub fn deinit(self: *Self) void {
            self.lin_pipe.deinit();
            self.rot_pipe.deinit();
            self.lib.deinit();
            self.x_rot_buf.deinit();
            self.signs_buf.deinit();
            self.shard_buf.deinit();
            self.mapped.deinit();
            self.a.free(self.entries);
            self.* = undefined;
        }

        pub fn project(self: *const Self, enc: M.ComputeEncoder, entry_index: usize, x: anytype, y: anytype) !void {
            if (entry_index >= self.entries.len) return error.Qwen4RoutedLayer;
            const ent = self.entries[entry_index];
            const rows: u32 = @intCast(x.rows);
            if (rows == 0 or @as(u32, @intCast(x.width)) != ent.cols or @as(u32, @intCast(y.width)) != ent.rows) {
                return error.Qwen4ProjectionShape;
            }
            if (@as(usize, rows) * @as(usize, ent.cols) > self.x_rot_cap_elems) {
                return error.Qwen4ProjectionShape;
            }

            const rw: u32 = switch (ent.rotation) {
                rot_none => 1,
                rot_h128 => 128,
                rot_hwide => rotWideWidth(ent.cols),
                else => return error.Qwen4RoutedLayer,
            };
            const blocks_x: usize = if (rw <= 1) 1 else @as(usize, ent.cols / rw);

            // Pass 1: Rotate BF16 X -> FP32 X_rot (NONE / H128 / HWIDE)
            const ra: RotArgs = .{
                .rows = rows,
                .cols = ent.cols,
                .rot_width = rw,
                .has_signs = if (ent.rotation != rot_none and ent.rot_seed_right != 0) 1 else 0,
            };
            enc.setPipeline(self.rot_pipe);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(self.signs_buf, ent.sign_off, 1);
            enc.setBuffer(self.x_rot_buf, 0, 2);
            enc.setBytes(std.mem.asBytes(&ra), 3);
            enc.dispatchGroups(.{ .width = blocks_x, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            // Pass 2: Zero-copy Family H linear (HI8 / HI6 / HI4_ROW_U4 / HI4_G128_U4) -> BF16 Y
            const la: LinearArgs = .{
                .rows = rows,
                .n = ent.rows,
                .k = ent.cols,
                .tier = ent.tier,
                .scale_mode = ent.scale_mode,
            };
            enc.setPipeline(self.lin_pipe);
            enc.setBuffer(self.x_rot_buf, 0, 0);
            enc.setBuffer(self.shard_buf, ent.data_off, 1);
            enc.setBuffer(self.shard_buf, ent.scale_off, 2);
            enc.setBuffer(y.buffer, y.offset, 3);
            enc.setBytes(std.mem.asBytes(&la), 4);
            enc.dispatchGroups(.{ .width = (ent.rows + 3) / 4, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        }
    };
}
