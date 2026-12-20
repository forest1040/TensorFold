//! Zero-copy mmap + `newBufferWithBytesNoCopy` loader for Ergo-SiOQ v0.7:
//!   - `moe_L{ll}_up.tffp6`: TFP6 v6 zero-LUT pure-ALU native-int8 trellis routed `up_proj`
//!   - `moe_L{ll}_dn.sioq7`: SIOQ7DN1 Output-FWHT-128 Neuron-Major Sparse Q4_aff_g128 / Q3_aff_g128 `down_proj`
//!
//! Also provides bit-exact CPU reference decoders for Metal 4 GPU unit tests.
const std = @import("std");
const mtl = @import("metal4.zig");
const tfq5 = @import("tfq5.zig");
const sioq = @import("sioq_store.zig");

pub const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;

pub const magic_tfp6: u32 = 0x36504654; // "TFP6"
pub const tfp6_version: u32 = 6;
pub const magic_sioq7_dn: u64 = 0x314E4437514F4953; // "SIOQ7DN1" LE
pub const sioq7_dn_version: u32 = 1;
pub const page_align: usize = 16384;
pub const no_vec: u32 = 0xFFFFFFFF;

pub const tfq6_flag_has_su: u32 = 1 << 0;
pub const tfq6_flag_has_sv: u32 = 1 << 1;
pub const tfq6_flag_per_rowblk_rate: u32 = 1 << 2;
pub const tfq6_flag_a8_hadamard: u32 = 1 << 3;

pub const tfq6_seed: u32 = 0x9E375A5A;
pub const tfq6_mask: u32 = 0x3FFFF;
pub const tfq6_m0 = [4]u32{ 0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B };
pub const tfq6_m1 = [4]u32{ 0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19 };

pub const RateSpec = struct {
    k_sc: u32,
    f_bits: u32,
    a_mul: u32,
    b_mul: u32,
    bias_byte: u32,
    w_c: u32,
    w_tot: u32,
    unit_u32: u32,

    pub fn unitF32(self: RateSpec) f32 {
        return @bitCast(self.unit_u32);
    }
};

pub const rate_specs = [13]RateSpec{
    .{ .k_sc = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0 },
    .{ .k_sc = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0 },
    .{ .k_sc = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0 },
    .{ .k_sc = 6, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 12, .w_tot = 12, .unit_u32 = 0x3DD1EB85 },
    .{ .k_sc = 8, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 16, .w_tot = 16, .unit_u32 = 0x3DE56042 },
    .{ .k_sc = 6, .f_bits = 1, .a_mul = 1, .b_mul = 6, .bias_byte = 92, .w_c = 12, .w_tot = 20, .unit_u32 = 0x3DC7AE14 },
    .{ .k_sc = 8, .f_bits = 1, .a_mul = 1, .b_mul = 5, .bias_byte = 93, .w_c = 16, .w_tot = 24, .unit_u32 = 0x3DD91687 },
    .{ .k_sc = 6, .f_bits = 2, .a_mul = 1, .b_mul = 3, .bias_byte = 89, .w_c = 12, .w_tot = 28, .unit_u32 = 0x3DCCCCCD },
    .{ .k_sc = 8, .f_bits = 2, .a_mul = 2, .b_mul = 5, .bias_byte = 53, .w_c = 16, .w_tot = 32, .unit_u32 = 0x3D54FDF4 },
    .{ .k_sc = 6, .f_bits = 3, .a_mul = 3, .b_mul = 5, .bias_byte = 3, .w_c = 12, .w_tot = 36, .unit_u32 = 0x3CFDF3B6 },
    .{ .k_sc = 8, .f_bits = 3, .a_mul = 3, .b_mul = 5, .bias_byte = 3, .w_c = 16, .w_tot = 40, .unit_u32 = 0x3CFDF3B6 },
    .{ .k_sc = 6, .f_bits = 4, .a_mul = 3, .b_mul = 2, .bias_byte = 8, .w_c = 12, .w_tot = 44, .unit_u32 = 0x3D1374BC },
    .{ .k_sc = 8, .f_bits = 4, .a_mul = 3, .b_mul = 2, .bias_byte = 8, .w_c = 16, .w_tot = 48, .unit_u32 = 0x3D16BB99 },
};

pub const Tfp6Header = extern struct {
    magic: u32 align(1),
    version: u32 align(1),
    num_tensors: u32 align(1),
    flags: u32 align(1),
    off_meta: u64 align(1),
    off_scales: u64 align(1),
    off_su_sv: u64 align(1),
    off_weights: u64 align(1),
    total_scale_halfs: u64 align(1),
    total_weight_words: u64 align(1),
};

pub const Tfp6TensorMeta = extern struct {
    name: [56]u8 align(1),
    r: u32 align(1),
    c: u32 align(1),
    orig_r: u32 align(1),
    orig_c: u32 align(1),
    rate_x2: u32 align(1),
    flags: u32 align(1),
    sc_off: u32 align(1),
    su_off: u32 align(1),
    sv_off: u32 align(1),
    snr_db: f32 align(1),
    word_off: u64 align(1),
    word_count: u64 align(1),
    weight_xxh64: u64 align(1),
    block_meta_off: u64 align(1),

    pub fn nameSlice(self: *const Tfp6TensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }
};

/// GPU descriptor for each routed expert's TFP6 `up_proj` (matches Metal `Sioq7UpDesc`).
pub const UpExpertDesc = extern struct {
    word_off: u64,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    rate_x2: u32,
    flags: u32,
    pad0: u32 = 0,
};

/// On-disk 256-byte header of `moe_L{ll}_dn.sioq7` ("SIOQ7DN1").
pub const DownHeader = extern struct {
    magic: u64 align(1),
    version: u32 align(1),
    layer_idx: u32 align(1),
    num_experts: u32 align(1),
    k: u32 align(1),
    h: u32 align(1),
    group_size: u32 align(1),
    desc_off: u64 align(1),
    payload_off: u64 align(1),
    payload_bytes: u64 align(1),
    header_crc32: u32 align(1),
    reserved: [196]u8 align(1),
};

/// On-disk & GPU descriptor for each routed expert's neuron-major sparse `down_proj` (matches Metal `Sioq7DownDesc`).
pub const DownExpertDesc = extern struct {
    bits: u32,
    flags: u32,
    codes_off: u64,
    sb_off: u64,
    codes_len: u64,
};

comptime {
    std.debug.assert(@sizeOf(Tfp6Header) == 64);
    std.debug.assert(@sizeOf(Tfp6TensorMeta) == 128);
    std.debug.assert(@sizeOf(UpExpertDesc) == 32);
    std.debug.assert(@sizeOf(DownHeader) == 256);
    std.debug.assert(@sizeOf(DownExpertDesc) == 32);
}

pub fn parseTfp6UpExpertId(name: []const u8) ?u32 {
    // Accepts "e000.up", "L01.e000.up", "e000.up_proj", etc.
    var s = name;
    if (std.mem.startsWith(u8, s, "L")) {
        const dot = std.mem.indexOfScalar(u8, s, '.') orelse return null;
        s = s[dot + 1 ..];
    }
    if (!std.mem.startsWith(u8, s, "e")) return null;
    const dot = std.mem.indexOfScalar(u8, s, '.') orelse return null;
    const tail = s[dot + 1 ..];
    if (!std.mem.eql(u8, tail, "up") and !std.mem.eql(u8, tail, "up_proj")) return null;
    return std.fmt.parseInt(u32, s[1..dot], 10) catch null;
}

pub fn validateDownHeader(bytes: []const u8, expected_layer: ?u32) !DownHeader {
    if (bytes.len < page_align) return error.Sioq7Truncated;
    const hdr = std.mem.bytesToValue(DownHeader, bytes[0..256]);
    if (hdr.magic != magic_sioq7_dn) return error.Sioq7BadMagic;
    if (hdr.version != sioq7_dn_version) return error.Sioq7BadVersion;
    if (expected_layer) |li| {
        if (hdr.layer_idx != li) return error.Sioq7BadLayer;
    }
    if (hdr.num_experts == 0 or hdr.num_experts > 1024) return error.Sioq7BadExperts;
    if (hdr.k == 0 or hdr.h == 0 or (hdr.h % 128) != 0 or hdr.group_size != 128) return error.Sioq7BadGeometry;
    if (hdr.desc_off != 256) return error.Sioq7BadDescOff;
    if (hdr.payload_off < page_align or (hdr.payload_off % page_align) != 0) return error.Sioq7UnalignedPayload;
    if (hdr.payload_bytes == 0 or (hdr.payload_bytes % page_align) != 0) return error.Sioq7UnalignedPayload;
    const desc_bytes = @as(usize, hdr.num_experts) * @sizeOf(DownExpertDesc);
    if (hdr.desc_off + desc_bytes > hdr.payload_off) return error.Sioq7BadDescOff;
    if (hdr.payload_off + hdr.payload_bytes > bytes.len) return error.Sioq7Truncated;

    // Verify Castagnoli CRC32C over (hdr_with_zero_crc[0..256] ++ desc_blob)
    var hdr_copy: [256]u8 = undefined;
    @memcpy(&hdr_copy, bytes[0..256]);
    @memset(hdr_copy[56..60], 0);
    var crc = sioq.crc32cUpdate(0, &hdr_copy);
    crc = sioq.crc32cUpdate(crc, bytes[@intCast(hdr.desc_off)..][0..desc_bytes]);
    if (crc != hdr.header_crc32) return error.Sioq7BadHeaderCrc;
    return hdr;
}

fn mapSliceNoCopyOrCopy(ctx: *mtl.Context, map_bytes: []u8, off: usize, raw_len: usize) !Buffer {
    if (raw_len == 0) {
        const b = try ctx.allocBuffer(64);
        @memset(b.ptr[0..64], 0);
        return b;
    }
    if (off % page_align == 0) {
        const aligned = tfq5.align16K(@max(raw_len, page_align));
        if (off + aligned <= map_bytes.len) {
            return try ctx.allocBufferNoCopy(map_bytes.ptr + off, aligned);
        }
    }
    const alloc_len = @max(raw_len, 64);
    const b = try ctx.allocBuffer(alloc_len);
    @memcpy(b.ptr[0..raw_len], map_bytes[off .. off + raw_len]);
    if (alloc_len > raw_len) @memset(b.ptr[raw_len..alloc_len], 0);
    return b;
}

pub const MoeLayer = struct {
    layer_idx: u32,
    num_experts: u32,
    hidden_size: u32,
    padded_hidden: u32,
    moe_inter: u32,
    padded_inter: u32,
    // Up projection (TFP6 v6)
    up_map: tfq5.MappedFile,
    up_weights_buf: Buffer,
    up_scales_buf: Buffer,
    up_su_sv_buf: Buffer,
    up_descs_buf: Buffer,
    // Down projection (SIOQ7DN1 Output-FWHT-128 Neuron-Major Sparse Q4/Q3)
    dn_map: tfq5.MappedFile,
    dn_payload_buf: Buffer,
    dn_descs_buf: Buffer,

    pub fn deinit(self: *MoeLayer) void {
        self.dn_descs_buf.deinit();
        self.dn_payload_buf.deinit();
        self.dn_map.deinit();
        self.up_descs_buf.deinit();
        self.up_su_sv_buf.deinit();
        self.up_scales_buf.deinit();
        self.up_weights_buf.deinit();
        self.up_map.deinit();
    }
};

pub const Store = struct {
    a: std.mem.Allocator,
    moe_layers: std.AutoHashMapUnmanaged(u32, MoeLayer) = .empty,
    total_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8) !?Store {
        // Probe for Layer 1 v0.7 pair (`moe_L01_up.tffp6` + `moe_L01_dn.sioq7`)
        const probe_up = try std.fs.path.join(a, &.{ dir, "moe_L01_up.tffp6" });
        defer a.free(probe_up);
        const probe_dn = try std.fs.path.join(a, &.{ dir, "moe_L01_dn.sioq7" });
        defer a.free(probe_dn);

        const has_up = if (try tfq5.MappedFile.map(a, probe_up)) |m| blk: {
            m.deinit();
            break :blk true;
        } else false;
        const has_dn = if (try tfq5.MappedFile.map(a, probe_dn)) |m| blk: {
            m.deinit();
            break :blk true;
        } else false;
        if (!has_up or !has_dn) return null;

        var store = Store{ .a = a };
        errdefer store.deinit();

        // Scan layers 1..127 for matching pairs
        var li: u32 = 1;
        while (li < 128) : (li += 1) {
            var up_fn_buf: [64]u8 = undefined;
            var dn_fn_buf: [64]u8 = undefined;
            const up_fn = std.fmt.bufPrint(&up_fn_buf, "moe_L{d:0>2}_up.tffp6", .{li}) catch return error.NameTooLong;
            const dn_fn = std.fmt.bufPrint(&dn_fn_buf, "moe_L{d:0>2}_dn.sioq7", .{li}) catch return error.NameTooLong;
            const up_path = try std.fs.path.join(a, &.{ dir, up_fn });
            defer a.free(up_path);
            const dn_path = try std.fs.path.join(a, &.{ dir, dn_fn });
            defer a.free(dn_path);

            const up_opt = try tfq5.MappedFile.map(a, up_path);
            if (up_opt == null) break;
            var up_map_opt: ?tfq5.MappedFile = up_opt;
            errdefer if (up_map_opt) |m| m.deinit();

            const dn_opt = try tfq5.MappedFile.map(a, dn_path);
            if (dn_opt == null) return error.Sioq7MissingDownShard;
            var dn_map_opt: ?tfq5.MappedFile = dn_opt;
            errdefer if (dn_map_opt) |m| m.deinit();

            const up_map = up_map_opt.?;
            const dn_map = dn_map_opt.?;

            // 1. Parse & validate TFP6 up_proj shard
            if (up_map.bytes.len < @sizeOf(Tfp6Header)) return error.Sioq7Truncated;
            const thdr = std.mem.bytesToValue(Tfp6Header, up_map.bytes[0..@sizeOf(Tfp6Header)]);
            if (thdr.magic != magic_tfp6 or thdr.version != tfp6_version) return error.Sioq7BadTfp6Header;
            if (thdr.num_tensors == 0) return error.Sioq7BadTfp6Header;

            const meta_off: usize = @intCast(thdr.off_meta);
            const meta_bytes = @as(usize, thdr.num_tensors) * @sizeOf(Tfp6TensorMeta);
            if (meta_off + meta_bytes > up_map.bytes.len) return error.Sioq7Truncated;

            // 2. Parse & validate SIOQ7DN1 down_proj shard
            const dhdr = try validateDownHeader(dn_map.bytes, li);
            const n_exp = dhdr.num_experts;

            const up_descs = try a.alloc(UpExpertDesc, n_exp);
            defer a.free(up_descs);
            @memset(up_descs, .{
                .word_off = 0,
                .sc_off = 0,
                .su_off = no_vec,
                .sv_off = no_vec,
                .rate_x2 = 0,
                .flags = 0,
            });

            var found_up: u32 = 0;
            var pad_r: u32 = 0;
            var pad_c: u32 = 0;
            var orig_r: u32 = 0;
            var orig_c: u32 = 0;

            for (0..thdr.num_tensors) |ti| {
                const m_ptr = up_map.bytes[meta_off + ti * @sizeOf(Tfp6TensorMeta) ..][0..@sizeOf(Tfp6TensorMeta)];
                const m = std.mem.bytesToValue(Tfp6TensorMeta, m_ptr);
                const eid = parseTfp6UpExpertId(m.nameSlice()) orelse continue;
                if (eid >= n_exp) return error.Sioq7BadExpertId;
                if ((m.flags & tfq6_flag_per_rowblk_rate) != 0) return error.Sioq7UnsupportedRowblkRate;
                if (m.rate_x2 < 3 or m.rate_x2 > 12) return error.Sioq7BadRate;
                if (m.word_off + m.word_count > thdr.total_weight_words) return error.Sioq7BadBounds;
                const nb_sc: u64 = @as(u64, m.r / 128) * @as(u64, m.c / 128);
                if (@as(u64, m.sc_off) + nb_sc > thdr.total_scale_halfs) return error.Sioq7BadBounds;

                if (found_up == 0) {
                    pad_r = m.r;
                    pad_c = m.c;
                    orig_r = if (m.orig_r != 0) m.orig_r else m.r;
                    orig_c = if (m.orig_c != 0) m.orig_c else m.c;
                } else if (m.r != pad_r or m.c != pad_c) {
                    return error.Sioq7BadGeometry;
                }

                up_descs[eid] = .{
                    .word_off = m.word_off,
                    .sc_off = m.sc_off,
                    .su_off = m.su_off,
                    .sv_off = m.sv_off,
                    .rate_x2 = m.rate_x2,
                    .flags = m.flags,
                };
                found_up += 1;
            }
            if (found_up != n_exp) return error.Sioq7MissingExperts;
            if (orig_r != dhdr.k or orig_c != dhdr.h) return error.Sioq7GeometryMismatch;

            // Validate DownExpertDescs bounds
            const dn_descs = try a.alloc(DownExpertDesc, n_exp);
            defer a.free(dn_descs);
            const desc_bytes = @as(usize, n_exp) * @sizeOf(DownExpertDesc);
            @memcpy(std.mem.sliceAsBytes(dn_descs), dn_map.bytes[@intCast(dhdr.desc_off)..][0..desc_bytes]);
            const sb_bytes: u64 = @as(u64, dhdr.k) * @as(u64, dhdr.h / 128) * 4;
            for (dn_descs) |d| {
                if (d.bits != 3 and d.bits != 4) return error.Sioq7BadDownBits;
                const exp_codes: u64 = @as(u64, dhdr.k) * @as(u64, dhdr.h / 128) * (if (d.bits == 4) @as(u64, 64) else @as(u64, 48));
                if (d.codes_len != exp_codes) return error.Sioq7BadBounds;
                if (d.codes_off + d.codes_len > dhdr.payload_bytes) return error.Sioq7BadBounds;
                if (d.sb_off + sb_bytes > dhdr.payload_bytes) return error.Sioq7BadBounds;
            }

            // Map TFP6 up buffers zero-copy
            const sc_off: usize = @intCast(thdr.off_scales);
            const sc_raw_len: usize = @intCast(thdr.total_scale_halfs * 2);
            const su_off: usize = @intCast(thdr.off_su_sv);
            const su_raw_len: usize = @intCast(thdr.off_weights - thdr.off_su_sv);
            const wt_off: usize = @intCast(thdr.off_weights);
            const wt_raw_len: usize = @intCast(thdr.total_weight_words * 4);
            if (sc_off + sc_raw_len > up_map.bytes.len or wt_off + wt_raw_len > up_map.bytes.len) {
                return error.Sioq7BadBounds;
            }

            const up_sc_buf = try mapSliceNoCopyOrCopy(ctx, up_map.bytes, sc_off, sc_raw_len);
            errdefer up_sc_buf.deinit();
            const up_su_buf = try mapSliceNoCopyOrCopy(ctx, up_map.bytes, su_off, su_raw_len);
            errdefer up_su_buf.deinit();
            const up_wt_buf = try mapSliceNoCopyOrCopy(ctx, up_map.bytes, wt_off, wt_raw_len);
            errdefer up_wt_buf.deinit();
            const up_d_buf = try tfq5.allocOrCopySlice(ctx, UpExpertDesc, up_descs);
            errdefer up_d_buf.deinit();

            // Map SIOQ7DN1 payload zero-copy
            const dn_p_off: usize = @intCast(dhdr.payload_off);
            const dn_p_len: usize = @intCast(dhdr.payload_bytes);
            const dn_p_buf = try ctx.allocBufferNoCopy(dn_map.bytes.ptr + dn_p_off, dn_p_len);
            errdefer dn_p_buf.deinit();
            const dn_d_buf = try tfq5.allocOrCopySlice(ctx, DownExpertDesc, dn_descs);
            errdefer dn_d_buf.deinit();

            try store.moe_layers.put(a, li, .{
                .layer_idx = li,
                .num_experts = n_exp,
                .hidden_size = orig_c,
                .padded_hidden = pad_c,
                .moe_inter = orig_r,
                .padded_inter = pad_r,
                .up_map = up_map,
                .up_weights_buf = up_wt_buf,
                .up_scales_buf = up_sc_buf,
                .up_su_sv_buf = up_su_buf,
                .up_descs_buf = up_d_buf,
                .dn_map = dn_map,
                .dn_payload_buf = dn_p_buf,
                .dn_descs_buf = dn_d_buf,
            });
            up_map_opt = null;
            dn_map_opt = null;
            store.total_bytes += up_map.bytes.len + dn_map.bytes.len;
        }

        if (store.moe_layers.count() == 0) {
            store.deinit();
            return null;
        }

        std.debug.print("Loaded Ergo-SiOQ v0.7 store: {d} MoE layers (TFP6 up + SIOQ7DN1 sparse down), {d:.2} GiB zero-copy mmap\n", .{
            store.moe_layers.count(),
            @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
        return store;
    }

    pub fn findMoeLayer(self: *const Store, layer_idx: usize) ?*const MoeLayer {
        return self.moe_layers.getPtr(@intCast(layer_idx));
    }

    pub fn deinit(self: *Store) void {
        var it = self.moe_layers.valueIterator();
        while (it.next()) |ml| ml.deinit();
        self.moe_layers.deinit(self.a);
    }
};

// ============================================================================
// Bit-Exact CPU Reference Decoders for Unit Tests
// ============================================================================
pub fn tfp6DecodeTileI8(words: []const u32, rate_x2: u32, out_i8: *[256]i8) void {
    const spec = rate_specs[rate_x2];
    const kS = spec.k_sc;
    const W_c = spec.w_c;
    const fb = spec.f_bits;
    const b0_base: u32 = 32 - 18 + kS;
    const win_sh: u6 = @intCast(64 - (18 + kS));
    const a_mul = spec.a_mul;
    const b2_mul = spec.b_mul * 2;
    const bias_swar: u32 = spec.bias_byte * 0x01010101;
    const m_nib: u32 = 0x0F0F0F0F;

    for (0..32) |lane_usize| {
        const lane: u32 = @intCast(lane_usize);
        const b0 = b0_base + (2 * kS) * lane;
        const widx = b0 >> 5;
        const off: u6 = @intCast(b0 & 31);
        const t0w: u32 = if (widx == 0) tfq6_seed else words[widx - 1];
        const t1w: u32 = words[@min(widx, W_c - 1)];
        const pair: u64 = (@as(u64, t0w) << 32) | @as(u64, t1w);
        const win: u32 = @truncate((pair << off) >> win_sh);
        const x0: u32 = (win >> @intCast(kS)) & tfq6_mask;
        const x1: u32 = win & tfq6_mask;

        const ph0: usize = @intCast((lane & 1) << 1);
        const r0 = ((x0 >> 7) | (x0 << 11)) & tfq6_mask;
        const r1 = ((x1 >> 7) | (x1 << 11)) & tfq6_mask;
        const A0 = x0 *% tfq6_m0[ph0];
        const B0 = r0 *% tfq6_m1[ph0];
        const s0 = (A0 & m_nib) +% ((A0 >> 4) & m_nib) +% (B0 & m_nib) +% ((B0 >> 4) & m_nib);
        const A1 = x1 *% tfq6_m0[ph0 + 1];
        const B1 = r1 *% tfq6_m1[ph0 + 1];
        const s1 = (A1 & m_nib) +% ((A1 >> 4) & m_nib) +% (B1 & m_nib) +% ((B1 >> 4) & m_nib);

        var v0 = s0 *% a_mul;
        var v1 = s1 *% a_mul;
        if (fb == 1) {
            const sh: u5 = @intCast((lane & 3) * 2);
            const fw = words[W_c + (lane >> 2)] >> sh;
            v0 +%= (fw & 0x01010101) *% b2_mul;
            v1 +%= ((fw >> 1) & 0x01010101) *% b2_mul;
        } else if (fb == 2) {
            const sh: u5 = @intCast((lane & 1) * 4);
            const fw = words[W_c + (lane >> 1)] >> sh;
            v0 +%= (fw & 0x03030303) *% b2_mul;
            v1 +%= ((fw >> 2) & 0x03030303) *% b2_mul;
        } else if (fb == 3) {
            const wi = lane >> 2;
            const sh: u5 = @intCast((lane & 3) * 2);
            const p0 = words[W_c + wi] >> sh;
            const p1 = words[W_c + wi + 8] >> sh;
            const p2 = words[W_c + wi + 16] >> sh;
            const f0 = (p0 & 0x01010101) | ((p1 & 0x01010101) << 1) | ((p2 & 0x01010101) << 2);
            const f1 = ((p0 >> 1) & 0x01010101) | (((p1 >> 1) & 0x01010101) << 1) | (((p2 >> 1) & 0x01010101) << 2);
            v0 +%= f0 *% b2_mul;
            v1 +%= f1 *% b2_mul;
        } else if (fb == 4) {
            const fw = words[W_c + lane];
            v0 +%= (fw & 0x0F0F0F0F) *% b2_mul;
            v1 +%= ((fw >> 4) & 0x0F0F0F0F) *% b2_mul;
        }

        const c0_u32 = (v0 +% bias_swar) ^ 0x80808080;
        const c1_u32 = (v1 +% bias_swar) ^ 0x80808080;
        const base_idx = lane_usize * 8;
        inline for (0..4) |bi| {
            out_i8[base_idx + bi] = @bitCast(@as(u8, @truncate(c0_u32 >> @intCast(bi * 8))));
            out_i8[base_idx + 4 + bi] = @bitCast(@as(u8, @truncate(c1_u32 >> @intCast(bi * 8))));
        }
    }
}

pub fn fwht128Inplace(v: *[128]f32) void {
    var len: usize = 1;
    while (len < 128) : (len <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += len * 2) {
            for (0..len) |j| {
                const a = v[i + j];
                const b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const sc: f32 = 0.08838834764831845;
    for (v) |*x| x.* *= sc;
}

test "sioq7_store: parse expert name & struct sizes" {
    try std.testing.expectEqual(@as(?u32, 0), parseTfp6UpExpertId("e000.up"));
    try std.testing.expectEqual(@as(?u32, 255), parseTfp6UpExpertId("L63.e255.up"));
    try std.testing.expectEqual(@as(?u32, null), parseTfp6UpExpertId("e000.down"));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(Tfp6Header));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(Tfp6TensorMeta));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(UpExpertDesc));
    try std.testing.expectEqual(@as(usize, 256), @sizeOf(DownHeader));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DownExpertDesc));
}
