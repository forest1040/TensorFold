//! Zero-copy mmap + `newBufferWithBytesNoCopy` loader for SiOQ v0.6 ("SIOQ0001")
//! multi-shard containers with `SIOQ_TIER_MIXED_EXPERT_BANK` per-expert heterogeneous
//! trellis banks (`SIOQ_TIER_TRELLIS_TFQ5_WEYL` / `SIOQ_CB_TFQ5_WEYL16`, `state_bits = 16`).
//!
//! Validates every shard's 256-byte `sioq_file_header_t` (magic `"SIOQ0001"`, `header_bytes == 256`,
//! Castagnoli CRC32C `header_crc32`, 16 KiB page alignment), parses the authoritative shard-0
//! `sioq_tensor_desc_t` descriptor table, verifies per-expert `sioq_expert_tier_entry_t` bounds,
//! and maps each shard's 16 KiB-aligned payload zero-copy into a single Metal buffer.
const std = @import("std");
const mtl = @import("metal4.zig");
const tfq5 = @import("tfq5.zig");
const tfq5_tables = @import("tfq5_tables.zig");
pub const sioq = @import("sioq_loader.zig");

pub const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;

pub const magic_sioq_v6: u64 = 0x31303030514F4953; // "SIOQ0001" LE
pub const header_bytes_expected: u32 = 256;
pub const page_align: usize = 16384;
pub const max_shards: usize = 64;

pub const tier_trellis_tfq5_weyl: u32 = 10;
pub const tier_l0_bf16_top3: u32 = @intFromEnum(sioq.Tier.l0_bf16_top3);
pub const scale_l0_top3_exp: u32 = @intFromEnum(sioq.ScaleMode.l0_top3_exp);
pub const tier_mixed_expert_bank: u32 = 14;
pub const cb_tfq5_weyl16: u32 = 2;

pub const expert_flag_has_su: u16 = 1 << 4;
pub const expert_flag_has_sv: u16 = 1 << 5;

pub const FileHeader = extern struct {
    magic: u64 align(1),
    version_major: u16 align(1),
    version_minor: u16 align(1),
    header_bytes: u32 align(1),
    profile: u32 align(1),
    shard_index: u32 align(1),
    shard_count: u32 align(1),
    tensor_count: u32 align(1),
    max_shard_bytes: u64 align(1),
    tensor_table_offset: u64 align(1),
    payload_offset: u64 align(1),
    payload_bytes: u64 align(1),
    flags: u32 align(1),
    header_crc32: u32 align(1),
    source_sha256: [32]u8 align(1),
    weights_sha256: [32]u8 align(1),
    drafter_target_sha256: [32]u8 align(1),
    layout_abi: u32 align(1),
    payload_align_bytes: u32 align(1),
    tile_m: u16 align(1),
    tile_n: u16 align(1),
    tile_k: u16 align(1),
    abi_flags: u16 align(1),
    reserved: [72]u8 align(1),
};

pub const TensorDesc = extern struct {
    name: [128]u8 align(1),
    shard_index: u32 align(1),
    tier: u32 align(1),
    act_mode: u32 align(1),
    rotation: u32 align(1),
    scale_mode: u32 align(1),
    codebook: u32 align(1),
    rate_q4: u16 align(1),
    state_bits: u16 align(1),
    rows: u32 align(1),
    cols: u32 align(1),
    num_experts: u32 align(1),
    split_k_groups: u32 align(1),
    data_offset: u64 align(1),
    data_bytes: u64 align(1),
    scale_offset: u64 align(1),
    scale_bytes: u64 align(1),
    aux_offset: u64 align(1),
    aux_bytes: u64 align(1),
    rot_seed_left: u64 align(1),
    rot_seed_right: u64 align(1),
    payload_crc32: u32 align(1),
    reserved: [16]u8 align(1),

    pub fn nameSlice(self: *const TensorDesc) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }
};

pub const ExpertTierEntry = extern struct {
    expert_id: u32 align(1),
    sub_tier: u16 align(1),
    rate_q4: u16 align(1),
    codebook: u16 align(1),
    flags: u16 align(1),
    data_bytes: u32 align(1),
    data_rel_off: u64 align(1),
    scale_rel_off: u32 align(1),
    scale_bytes: u32 align(1),
};

comptime {
    std.debug.assert(@sizeOf(FileHeader) == 256);
    std.debug.assert(@sizeOf(TensorDesc) == 256);
    std.debug.assert(@sizeOf(ExpertTierEntry) == 32);
}

/// Castagnoli CRC32C matching `sioq_format.c:sioq_crc32c` (poly 0x82F63B78).
pub fn crc32cUpdate(crc_in: u32, bytes: []const u8) u32 {
    const tbl = comptime blk: {
        @setEvalBranchQuota(10000);
        var t: [256]u32 = undefined;
        for (0..256) |i| {
            var c: u32 = @intCast(i);
            for (0..8) |_| {
                c = if ((c & 1) != 0) (c >> 1) ^ 0x82F63B78 else (c >> 1);
            }
            t[i] = c;
        }
        break :blk t;
    };
    var c: u32 = ~crc_in;
    for (bytes) |b| {
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8);
    }
    return ~c;
}

pub fn crc32c(bytes: []const u8) u32 {
    return crc32cUpdate(0, bytes);
}

pub fn computeHeaderCrc(hdr: *const FileHeader) u32 {
    var copy: [256]u8 = undefined;
    @memcpy(&copy, std.mem.asBytes(hdr));
    // header_crc32 lives at byte offset 68..72
    @memset(copy[68..72], 0);
    return crc32c(&copy);
}

pub fn validateHeader(bytes: []const u8, expected_shard: u32) !FileHeader {
    if (bytes.len < 256) return error.SioqTruncated;
    const hdr = std.mem.bytesToValue(FileHeader, bytes[0..256]);
    if (hdr.magic != magic_sioq_v6) return error.SioqBadMagic;
    if (hdr.header_bytes != header_bytes_expected) return error.SioqBadHeader;
    if (hdr.header_crc32 != computeHeaderCrc(&hdr)) return error.SioqBadHeaderCrc;
    if (hdr.shard_index != expected_shard) return error.SioqBadShardIndex;
    if (hdr.shard_count == 0 or hdr.shard_count > max_shards) return error.SioqBadShardCount;
    const align_b: usize = if (hdr.payload_align_bytes == 0) page_align else @intCast(hdr.payload_align_bytes);
    if (align_b == 0 or (align_b & (align_b - 1)) != 0) return error.SioqBadAlign;
    if (hdr.payload_offset % align_b != 0) return error.SioqUnalignedPayload;
    if (hdr.payload_offset + hdr.payload_bytes > bytes.len) return error.SioqTruncated;
    return hdr;
}

pub const ParsedBankName = struct {
    layer_idx: u32,
    is_down: bool,
};

/// Parse `layers.{l}.feed_forward.up_proj` or `layers.{l}.feed_forward.down_proj`.
pub fn parseErgoBankName(name: []const u8) ?ParsedBankName {
    const prefix = "layers.";
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const rest = name[prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer_idx = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];
    if (std.mem.eql(u8, tail, "feed_forward.up_proj")) {
        return .{ .layer_idx = layer_idx, .is_down = false };
    } else if (std.mem.eql(u8, tail, "feed_forward.down_proj")) {
        return .{ .layer_idx = layer_idx, .is_down = true };
    }
    return null;
}

const ShardBacking = struct {
    map: tfq5.MappedFile,
    payload_buf: Buffer,
    payload_offset: u64,
    payload_bytes: u64,
};

const LayerAcc = struct {
    up_desc: ?TensorDesc = null,
    down_desc: ?TensorDesc = null,
};

pub const DecodedBf16Tensor = struct {
    buf: Buffer,
    rows: u32,
    cols: u32,
    n_elems: usize,
};

pub const Store = struct {
    a: std.mem.Allocator,
    lut_buf: Buffer,
    dummy_buf: Buffer,
    shards: std.ArrayList(ShardBacking) = .empty,
    moe_layers: std.AutoHashMapUnmanaged(u32, tfq5.MoeLayer) = .empty,
    bf16_tensors: std.StringHashMapUnmanaged(DecodedBf16Tensor) = .empty,
    total_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8) !?Store {
        const s0_path = try std.fs.path.join(a, &.{ dir, "model-00000.sioq" });
        defer a.free(s0_path);
        const s0_opt = try tfq5.MappedFile.map(a, s0_path);
        if (s0_opt == null) return null;

        var s0_map_opt: ?tfq5.MappedFile = s0_opt;
        errdefer if (s0_map_opt) |m| m.deinit();
        const s0_map = s0_map_opt.?;
        const hdr0 = try validateHeader(s0_map.bytes, 0);
        const n_shards: usize = @intCast(hdr0.shard_count);
        const n_tensors: usize = @intCast(hdr0.tensor_count);
        const tbl_off: usize = @intCast(hdr0.tensor_table_offset);
        const tbl_bytes = n_tensors * @sizeOf(TensorDesc);
        if (tbl_off + tbl_bytes > s0_map.bytes.len) return error.SioqTruncated;

        // Upload canonical FP16 Weyl Gaussian LUT (4 KiB, embedded — no external table file needed)
        const lut_buf = try ctx.allocBuffer(4096);
        errdefer lut_buf.deinit();
        @memcpy(std.mem.sliceAsBytes(lut_buf.slice(u16, 2048)), std.mem.sliceAsBytes(&tfq5_tables.canonical_lut_fp16));

        const dummy_buf = try ctx.allocBuffer(64);
        errdefer dummy_buf.deinit();
        @memset(dummy_buf.ptr[0..64], 0);

        var store = Store{
            .a = a,
            .lut_buf = lut_buf,
            .dummy_buf = dummy_buf,
        };
        errdefer store.deinit();

        // Map shard 0 payload zero-copy
        {
            const p_off: usize = @intCast(hdr0.payload_offset);
            const p_len = tfq5.align16K(@max(@as(usize, @intCast(hdr0.payload_bytes)), page_align));
            if (p_off + p_len > s0_map.bytes.len) return error.SioqBadPayloadBounds;
            const p_buf = try ctx.allocBufferNoCopy(s0_map.bytes.ptr + p_off, p_len);
            errdefer p_buf.deinit();
            try store.shards.append(a, .{
                .map = s0_map,
                .payload_buf = p_buf,
                .payload_offset = hdr0.payload_offset,
                .payload_bytes = hdr0.payload_bytes,
            });
            s0_map_opt = null;
            store.total_bytes += s0_map.bytes.len;
        }

        // Map remaining shards 1 .. n_shards-1 zero-copy
        for (1..n_shards) |si| {
            var fname_buf: [64]u8 = undefined;
            const fname = std.fmt.bufPrint(&fname_buf, "model-{d:0>5}.sioq", .{si}) catch return error.NameTooLong;
            const spath = try std.fs.path.join(a, &.{ dir, fname });
            defer a.free(spath);
            var smap_opt: ?tfq5.MappedFile = (try tfq5.MappedFile.map(a, spath)) orelse return error.SioqMissingShard;
            errdefer if (smap_opt) |m| m.deinit();
            const smap = smap_opt.?;
            const shdr = try validateHeader(smap.bytes, @intCast(si));
            if (shdr.shard_count != hdr0.shard_count) return error.SioqBadShardCount;
            const p_off: usize = @intCast(shdr.payload_offset);
            const p_len = tfq5.align16K(@max(@as(usize, @intCast(shdr.payload_bytes)), page_align));
            if (p_off + p_len > smap.bytes.len) return error.SioqBadPayloadBounds;
            const p_buf = try ctx.allocBufferNoCopy(smap.bytes.ptr + p_off, p_len);
            errdefer p_buf.deinit();
            try store.shards.append(a, .{
                .map = smap,
                .payload_buf = p_buf,
                .payload_offset = shdr.payload_offset,
                .payload_bytes = shdr.payload_bytes,
            });
            smap_opt = null;
            store.total_bytes += smap.bytes.len;
        }

        // Parse descriptor table from shard 0
        var layer_accs: std.AutoHashMapUnmanaged(u32, LayerAcc) = .empty;
        defer layer_accs.deinit(a);

        const s0_bytes = store.shards.items[0].map.bytes;
        for (0..n_tensors) |ti| {
            const off = tbl_off + ti * @sizeOf(TensorDesc);
            const desc = std.mem.bytesToValue(TensorDesc, s0_bytes[off .. off + 256]);
            if (desc.tier == tier_l0_bf16_top3 and
                desc.codebook == @intFromEnum(sioq.Codebook.none) and
                (desc.scale_mode == 0 or desc.scale_mode == scale_l0_top3_exp))
            {
                if (desc.shard_index >= n_shards) return error.SioqBadShardIndex;
                const sh = &store.shards.items[desc.shard_index];
                const decoded = try decodeL0Bf16Top3ToBuffer(ctx, sh, &desc);
                errdefer decoded.buf.deinit();
                const name_copy = try a.dupe(u8, desc.nameSlice());
                errdefer a.free(name_copy);
                const gop = try store.bf16_tensors.getOrPut(a, name_copy);
                if (gop.found_existing) return error.SioqDuplicateTensor;
                gop.value_ptr.* = decoded;
                continue;
            }
            if (desc.tier != tier_mixed_expert_bank) continue;
            const parsed = parseErgoBankName(desc.nameSlice()) orelse continue;
            if (desc.shard_index >= n_shards) return error.SioqBadShardIndex;
            const gop = try layer_accs.getOrPut(a, parsed.layer_idx);
            if (!gop.found_existing) gop.value_ptr.* = .{};
            if (parsed.is_down) {
                gop.value_ptr.down_desc = desc;
            } else {
                gop.value_ptr.up_desc = desc;
            }
        }

        // Build zero-copy MoeLayer descriptors for every paired (up_proj, down_proj) layer
        const lut_ref = store.lut_buf.view(0);
        var it = layer_accs.iterator();
        while (it.next()) |kv| {
            const li = kv.key_ptr.*;
            const acc = kv.value_ptr.*;
            const up_d = acc.up_desc orelse return error.SioqIncompleteLayer;
            const dn_d = acc.down_desc orelse return error.SioqIncompleteLayer;
            if (up_d.shard_index != dn_d.shard_index) return error.SioqCrossShardLayer;
            if (up_d.num_experts == 0 or up_d.num_experts != dn_d.num_experts) return error.SioqBadExpertCount;

            const E: usize = @intCast(up_d.num_experts);
            const H: u32 = up_d.cols;
            const I: u32 = up_d.rows / up_d.num_experts;
            if (dn_d.cols != I or dn_d.rows != up_d.num_experts * H) return error.SioqBadBankShape;
            if (H % 128 != 0 or I % 128 != 0) return error.SioqBadBankShape;

            const sh = &store.shards.items[up_d.shard_index];
            const up_descs = try buildBankExpertDescs(a, sh, &up_d, E, I, H);
            defer a.free(up_descs);
            const dn_descs = try buildBankExpertDescs(a, sh, &dn_d, E, H, I);
            defer a.free(dn_descs);

            const up_d_buf = try tfq5.allocOrCopySlice(ctx, tfq5.ExpertDesc, up_descs);
            errdefer up_d_buf.deinit();
            const dn_d_buf = try tfq5.allocOrCopySlice(ctx, tfq5.ExpertDesc, dn_descs);
            errdefer dn_d_buf.deinit();
            const rb_r_buf = try ctx.allocBuffer(64);
            errdefer rb_r_buf.deinit();
            const rb_w_buf = try ctx.allocBuffer(64);
            errdefer rb_w_buf.deinit();

            const gop = try store.moe_layers.getOrPut(a, li);
            if (gop.found_existing) return error.SioqDuplicateLayer;
            gop.value_ptr.* = .{
                .layer_idx = li,
                .num_experts = @intCast(E),
                .has_gate = false,
                .hidden_size = H,
                .padded_hidden = H,
                .moe_inter = I,
                .padded_inter = I,
                // Zero-copy views onto shard's single payload MTLBuffer (owned by store.shards, NOT freed per MoeLayer!)
                .map = .{ .bytes = &.{} },
                .scales_buf = sh.payload_buf,
                .su_sv_buf = sh.payload_buf,
                .weights_buf = sh.payload_buf,
                .rb_rates_buf = rb_r_buf,
                .rb_woffs_buf = rb_w_buf,
                .gate_descs_buf = null,
                .up_descs_buf = up_d_buf,
                .down_descs_buf = dn_d_buf,
                .lut_fp16 = lut_ref,
            };
        }

        if (store.moe_layers.count() == 0 and store.bf16_tensors.count() == 0) {
            store.deinit();
            return null;
        }
        return store;
    }

    pub fn findMoeLayer(self: *const Store, layer_idx: usize) ?*const tfq5.MoeLayer {
        return self.moe_layers.getPtr(@intCast(layer_idx));
    }

    pub fn findBf16Tensor(self: *const Store, name: []const u8) ?*const DecodedBf16Tensor {
        return self.bf16_tensors.getPtr(name);
    }

    pub fn deinit(self: *Store) void {
        var bf_it = self.bf16_tensors.iterator();
        while (bf_it.next()) |kv| {
            kv.value_ptr.buf.deinit();
            self.a.free(kv.key_ptr.*);
        }
        self.bf16_tensors.deinit(self.a);
        var it = self.moe_layers.valueIterator();
        while (it.next()) |ml| {
            // Only free per-layer descriptor & dummy rb buffers; payload_buf and map are owned by self.shards!
            if (ml.gate_descs_buf) |b| b.deinit();
            ml.down_descs_buf.deinit();
            ml.up_descs_buf.deinit();
            ml.rb_woffs_buf.deinit();
            ml.rb_rates_buf.deinit();
        }
        self.moe_layers.deinit(self.a);
        for (self.shards.items) |*sh| {
            sh.payload_buf.deinit();
            sh.map.deinit();
        }
        self.shards.deinit(self.a);
        self.dummy_buf.deinit();
        self.lut_buf.deinit();
    }
};

fn buildBankExpertDescs(
    a: std.mem.Allocator,
    sh: *const ShardBacking,
    desc: *const TensorDesc,
    n_experts: usize,
    out_dim: u32,
    in_dim: u32,
) ![]tfq5.ExpertDesc {
    const entries_bytes = n_experts * @sizeOf(ExpertTierEntry);
    if (desc.aux_bytes < entries_bytes) return error.SioqBadAuxBounds;
    if (desc.aux_offset < sh.payload_offset or desc.data_offset < sh.payload_offset or desc.scale_offset < sh.payload_offset) {
        return error.SioqBadPayloadBounds;
    }
    if (desc.aux_offset + desc.aux_bytes > sh.map.bytes.len) return error.SioqBadAuxBounds;
    if (desc.data_offset + desc.data_bytes > sh.map.bytes.len) return error.SioqBadPayloadBounds;
    if (desc.scale_offset + desc.scale_bytes > sh.map.bytes.len) return error.SioqBadPayloadBounds;

    const aux_slice = sh.map.bytes[@intCast(desc.aux_offset)..][0..@intCast(desc.aux_bytes)];
    const data_base_rel = desc.data_offset - sh.payload_offset;
    const scale_base_rel = desc.scale_offset - sh.payload_offset;
    const aux_base_rel = desc.aux_offset - sh.payload_offset;

    // Optional per-expert su/sv FP16 vectors immediately follow ExpertTierEntry[E] at 64B-aligned offset
    const su_table_rel_in_aux: usize = (entries_bytes + 63) & ~@as(usize, 63);
    const su_stride_bytes: usize = @as(usize, in_dim) * 2;
    const sv_stride_bytes: usize = @as(usize, out_dim) * 2;
    const sv_table_rel_in_aux: usize = su_table_rel_in_aux + n_experts * su_stride_bytes;

    const out = try a.alloc(tfq5.ExpertDesc, n_experts);
    errdefer a.free(out);

    for (0..n_experts) |e| {
        const eo = e * @sizeOf(ExpertTierEntry);
        const ent = std.mem.bytesToValue(ExpertTierEntry, aux_slice[eo .. eo + 32]);
        if (ent.expert_id != e) return error.SioqBadExpertOrder;
        if (ent.sub_tier != tier_trellis_tfq5_weyl or ent.codebook != cb_tfq5_weyl16) return error.SioqUnsupportedSubTier;
        if (ent.rate_q4 % 2 != 0) return error.SioqUnsupportedRate;
        const rate_x2: u32 = ent.rate_q4 / 2;
        if (!tfq5.validRateX2(rate_x2)) return error.SioqUnsupportedRate;

        const w_byte_off = data_base_rel + ent.data_rel_off;
        const sc_byte_off = scale_base_rel + @as(u64, ent.scale_rel_off);
        if (w_byte_off % 4 != 0 or sc_byte_off % 2 != 0) return error.SioqUnalignedExpert;
        if (ent.data_rel_off + ent.data_bytes > desc.data_bytes) return error.SioqBadPayloadBounds;
        if (@as(u64, ent.scale_rel_off) + ent.scale_bytes > desc.scale_bytes) return error.SioqBadPayloadBounds;

        var flags: u32 = 0;
        var su_off: u32 = tfq5.no_vec;
        var sv_off: u32 = tfq5.no_vec;
        if ((ent.flags & expert_flag_has_su) != 0) {
            const su_end = su_table_rel_in_aux + (e + 1) * su_stride_bytes;
            if (su_end > desc.aux_bytes) return error.SioqBadAuxBounds;
            const su_byte = aux_base_rel + su_table_rel_in_aux + e * su_stride_bytes;
            if (su_byte / 2 > std.math.maxInt(u32)) return error.SioqOffsetOverflow;
            su_off = @intCast(su_byte / 2);
            flags |= tfq5.flag_has_su;
        }
        if ((ent.flags & expert_flag_has_sv) != 0) {
            const sv_end = sv_table_rel_in_aux + (e + 1) * sv_stride_bytes;
            if (sv_end > desc.aux_bytes) return error.SioqBadAuxBounds;
            const sv_byte = aux_base_rel + sv_table_rel_in_aux + e * sv_stride_bytes;
            if (sv_byte / 2 > std.math.maxInt(u32)) return error.SioqOffsetOverflow;
            sv_off = @intCast(sv_byte / 2);
            flags |= tfq5.flag_has_sv;
        }
        if (sc_byte_off / 2 > std.math.maxInt(u32)) return error.SioqOffsetOverflow;

        out[e] = .{
            .word_off = w_byte_off / 4,
            .sc_off = @intCast(sc_byte_off / 2),
            .su_off = su_off,
            .sv_off = sv_off,
            .rate_x2 = rate_x2,
            .flags = flags,
            .rb_rates_off = 0,
            .rb_woffs_off = 0,
        };
    }
    return out;
}

/// Losslessly decode a SiOQ v0.9.3 `Tier.l0_bf16_top3` tensor (tier=10, scale_mode=4)
/// directly into caller-provided `out_bf16` via `sioq.l0Bf16Top3Decode`.
pub fn decodeL0Bf16Top3Host(sh_bytes: []const u8, desc: *const TensorDesc, out_bf16: []u16) !void {
    if (desc.tier != tier_l0_bf16_top3) return error.SioqUnsupportedTier;
    if (desc.scale_mode != 0 and desc.scale_mode != scale_l0_top3_exp) return error.SioqUnsupportedScaleMode;
    if (desc.data_bytes == 0 or desc.scale_bytes < 8) return error.SioqBadPayloadBounds;
    if (desc.data_offset > sh_bytes.len or desc.data_bytes > sh_bytes.len - desc.data_offset) {
        return error.SioqBadPayloadBounds;
    }
    if (desc.scale_offset > sh_bytes.len or desc.scale_bytes > sh_bytes.len - desc.scale_offset) {
        return error.SioqBadPayloadBounds;
    }
    const n_elems: usize = @intCast(desc.data_bytes);
    if (out_bf16.len != n_elems) return error.SioqBadPayloadBounds;
    const raw_sm = sh_bytes[@intCast(desc.data_offset)..][0..n_elems];
    const exp_stream = sh_bytes[@intCast(desc.scale_offset)..][0..@intCast(desc.scale_bytes)];
    try sioq.l0Bf16Top3Decode(raw_sm, exp_stream, out_bf16);
}

fn decodeL0Bf16Top3ToBuffer(
    ctx: *mtl.Context,
    sh: *const ShardBacking,
    desc: *const TensorDesc,
) !DecodedBf16Tensor {
    if (desc.data_bytes == 0 or desc.scale_bytes < 8) return error.SioqBadPayloadBounds;
    const n_elems: usize = @intCast(desc.data_bytes);
    const out_bytes = std.math.mul(usize, n_elems, @sizeOf(u16)) catch return error.SioqOffsetOverflow;
    const buf = try ctx.allocBuffer(out_bytes);
    errdefer buf.deinit();
    try decodeL0Bf16Top3Host(sh.map.bytes, desc, buf.slice(u16, n_elems));
    return .{
        .buf = buf,
        .rows = desc.rows,
        .cols = desc.cols,
        .n_elems = n_elems,
    };
}

test "sioq_store header CRC32C and bank name parsing" {
    const p1 = parseErgoBankName("layers.1.feed_forward.up_proj").?;
    try std.testing.expectEqual(@as(u32, 1), p1.layer_idx);
    try std.testing.expect(!p1.is_down);
    const p2 = parseErgoBankName("layers.63.feed_forward.down_proj").?;
    try std.testing.expectEqual(@as(u32, 63), p2.layer_idx);
    try std.testing.expect(p2.is_down);
    try std.testing.expect(parseErgoBankName("layers.1.attention.wqkv") == null);

    // Known Castagnoli CRC32C vector: "123456789" -> 0xE3069283
    try std.testing.expectEqual(@as(u32, 0xE3069283), crc32c("123456789"));

    var hdr = std.mem.zeroes(FileHeader);
    hdr.magic = magic_sioq_v6;
    hdr.version_major = 6;
    hdr.version_minor = 3;
    hdr.header_bytes = 256;
    hdr.shard_index = 0;
    hdr.shard_count = 63;
    hdr.tensor_count = 126;
    hdr.payload_offset = 65536;
    hdr.payload_bytes = 0;
    hdr.payload_align_bytes = 16384;
    hdr.header_crc32 = computeHeaderCrc(&hdr);

    var buf: [65536]u8 = undefined;
    @memset(&buf, 0);
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    const ok = try validateHeader(&buf, 0);
    try std.testing.expectEqual(@as(u32, 63), ok.shard_count);

    // Flip one byte -> must fail CRC32C!
    buf[20] ^= 0x01;
    try std.testing.expectError(error.SioqBadHeaderCrc, validateHeader(&buf, 0));
}

extern "c" fn mkdir(path: [*:0]const u8, mode: c_uint) c_int;
extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn rmdir(path: [*:0]const u8) c_int;
extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;

test "sioq_store end-to-end mixed-tier bank open and ExpertDesc verification" {
    const a = std.testing.allocator;
    var ctx = mtl.Context.init(64) catch return; // skip if no Metal device
    defer ctx.deinit();

    // Build a valid 1-shard, 2-tensor (L01 up_proj & down_proj) SIOQ0001 directory in /tmp
    const tmp_dir = "/tmp/sioq_store_unit_test";
    const shard_path = "/tmp/sioq_store_unit_test/model-00000.sioq";
    _ = mkdir(tmp_dir, 0o755);
    defer {
        _ = unlink(shard_path);
        _ = rmdir(tmp_dir);
    }

    const E: u32 = 4;
    const H: u32 = 128;
    const I: u32 = 128;
    const rates_q4 = [4]u16{ 10, 12, 14, 16 }; // 2.5, 3.0, 3.5, 4.0 bpw mixed!
    const payload_off: u64 = page_align; // 16384 (256 hdr + 512 descs fits easily)

    // Layout: scales (up, dn), aux (up, dn), data (up, dn) — each 16 KiB aligned
    const sc_bytes: u64 = E * 2; // 1 tile per 128x128 expert * 2B
    const entries_bytes: u64 = E * 32;
    const su_off_in_aux: u64 = (entries_bytes + 63) & ~@as(u64, 63);
    const aux_bytes: u64 = su_off_in_aux + E * H * 2 + E * I * 2;

    var exp_rel: [4]u64 = undefined;
    var exp_len: [4]u32 = undefined;
    var d_cur: u64 = 0;
    for (0..4) |e| {
        d_cur = (d_cur + 127) & ~@as(u64, 127);
        exp_rel[e] = d_cur;
        const r2: u64 = rates_q4[e] / 2;
        const wb: u64 = 64 * 4 * r2 * 4; // 1 block = 64 tiles * (4*r2) u32 * 4B
        exp_len[e] = @intCast(wb);
        d_cur += wb;
    }
    const data_bytes = d_cur;

    var cur: u64 = payload_off;
    const up_sc_off = cur;
    cur = tfq5.align16K(@intCast(cur + sc_bytes));
    const up_aux_off = cur;
    cur = tfq5.align16K(@intCast(cur + aux_bytes));
    const dn_sc_off = cur;
    cur = tfq5.align16K(@intCast(cur + sc_bytes));
    const dn_aux_off = cur;
    cur = tfq5.align16K(@intCast(cur + aux_bytes));
    const up_data_off = cur;
    cur = tfq5.align16K(@intCast(cur + data_bytes));
    const dn_data_off = cur;
    cur = tfq5.align16K(@intCast(cur + data_bytes));

    const file_len: usize = @intCast(cur);
    const fbuf = try a.alloc(u8, file_len);
    defer a.free(fbuf);
    @memset(fbuf, 0);

    // Populate ExpertTierEntry[4] for up and down
    for ([_]u64{ up_aux_off, dn_aux_off }) |aoff| {
        for (0..4) |e| {
            var ent = std.mem.zeroes(ExpertTierEntry);
            ent.expert_id = @intCast(e);
            ent.sub_tier = tier_trellis_tfq5_weyl;
            ent.rate_q4 = rates_q4[e];
            ent.codebook = cb_tfq5_weyl16;
            ent.flags = expert_flag_has_su | expert_flag_has_sv;
            ent.data_bytes = exp_len[e];
            ent.data_rel_off = exp_rel[e];
            ent.scale_rel_off = @intCast(e * 2);
            ent.scale_bytes = 2;
            @memcpy(fbuf[@intCast(aoff + e * 32) ..][0..32], std.mem.asBytes(&ent));
        }
    }

    var descs: [2]TensorDesc = .{ std.mem.zeroes(TensorDesc), std.mem.zeroes(TensorDesc) };
    const names = [2][]const u8{ "layers.1.feed_forward.up_proj", "layers.1.feed_forward.down_proj" };
    const doffs = [2]u64{ up_data_off, dn_data_off };
    const soffs = [2]u64{ up_sc_off, dn_sc_off };
    const aoffs = [2]u64{ up_aux_off, dn_aux_off };
    for (0..2) |b| {
        @memcpy(descs[b].name[0..names[b].len], names[b]);
        descs[b].shard_index = 0;
        descs[b].tier = tier_mixed_expert_bank;
        descs[b].act_mode = 1;
        descs[b].rotation = 1;
        descs[b].scale_mode = 1;
        descs[b].codebook = cb_tfq5_weyl16;
        descs[b].rate_q4 = 13;
        descs[b].state_bits = 16;
        descs[b].rows = E * I;
        descs[b].cols = H;
        descs[b].num_experts = E;
        descs[b].split_k_groups = 4;
        descs[b].data_offset = doffs[b];
        descs[b].data_bytes = data_bytes;
        descs[b].scale_offset = soffs[b];
        descs[b].scale_bytes = sc_bytes;
        descs[b].aux_offset = aoffs[b];
        descs[b].aux_bytes = aux_bytes;
    }

    var hdr = std.mem.zeroes(FileHeader);
    hdr.magic = magic_sioq_v6;
    hdr.version_major = 6;
    hdr.version_minor = 3;
    hdr.header_bytes = 256;
    hdr.profile = 4;
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 2;
    hdr.tensor_table_offset = 256;
    hdr.payload_offset = payload_off;
    hdr.payload_bytes = cur - payload_off;
    hdr.payload_align_bytes = page_align;
    hdr.layout_abi = 1;
    hdr.header_crc32 = computeHeaderCrc(&hdr);

    @memcpy(fbuf[0..256], std.mem.asBytes(&hdr));
    @memcpy(fbuf[256..768], std.mem.sliceAsBytes(&descs));

    const fd = open(shard_path, 1 | 0x0200 | 0x0400, @as(c_int, 0o644));
    try std.testing.expect(fd >= 0);
    var off: usize = 0;
    while (off < fbuf.len) {
        const n = write(fd, fbuf.ptr + off, fbuf.len - off);
        try std.testing.expect(n > 0);
        off += @intCast(n);
    }
    _ = close(fd);

    var store = (try Store.open(a, &ctx, tmp_dir)).?;
    defer store.deinit();

    const ml = store.findMoeLayer(1).?;
    try std.testing.expectEqual(@as(u32, 4), ml.num_experts);
    try std.testing.expect(!ml.has_gate);
    const up_slice = ml.up_descs_buf.slice(tfq5.ExpertDesc, 4);
    try std.testing.expectEqual(@as(u32, 5), up_slice[0].rate_x2); // 2.5 bpw
    try std.testing.expectEqual(@as(u32, 6), up_slice[1].rate_x2); // 3.0 bpw
    try std.testing.expectEqual(@as(u32, 7), up_slice[2].rate_x2); // 3.5 bpw
    try std.testing.expectEqual(@as(u32, 8), up_slice[3].rate_x2); // 4.0 bpw
    try std.testing.expectEqual(tfq5.flag_has_su | tfq5.flag_has_sv, up_slice[0].flags);
}

test "sioq_store v0.9.3 L0_BF16_TOP3 transparent decode (host + Metal)" {
    const a = std.testing.allocator;
    const src_bf = [_]u16{ 0x3F80, 0xBF80, 0x3F00, 0x3E80, 0x4120 };
    const data_off: usize = page_align;
    const scale_off: usize = page_align * 2;
    const file_len: usize = page_align * 3;
    const fbuf = try a.alloc(u8, file_len);
    defer a.free(fbuf);
    @memset(fbuf, 0);

    for (src_bf, 0..) |w, i| fbuf[data_off + i] = @intCast(((w >> 8) & 0x80) | (w & 0x7F));
    fbuf[scale_off + 0] = 127;
    fbuf[scale_off + 1] = 126;
    fbuf[scale_off + 2] = 125;
    std.mem.writeInt(u32, fbuf[scale_off + 4 ..][0..4], 1, .little);
    std.mem.writeInt(u32, fbuf[scale_off + 8 ..][0..4], 0, .little);
    std.mem.writeInt(u32, fbuf[scale_off + 12 ..][0..4], 1, .little);
    fbuf[scale_off + 16] = 0x90;
    fbuf[scale_off + 17] = 0x03;
    fbuf[scale_off + 48] = 130;
    const scale_len: u64 = 8 + 8 + 32 + 1;

    var desc = std.mem.zeroes(TensorDesc);
    const tname = "model.norm.weight";
    @memcpy(desc.name[0..tname.len], tname);
    desc.shard_index = 0;
    desc.tier = tier_l0_bf16_top3;
    desc.scale_mode = scale_l0_top3_exp;
    desc.codebook = 0;
    desc.rows = src_bf.len;
    desc.cols = 1;
    desc.num_experts = 1;
    desc.data_offset = data_off;
    desc.data_bytes = src_bf.len;
    desc.scale_offset = scale_off;
    desc.scale_bytes = scale_len;

    // 1. Host decode check (always runs, no Metal required)
    var dec_host: [src_bf.len]u16 = undefined;
    try decodeL0Bf16Top3Host(fbuf, &desc, &dec_host);
    try std.testing.expectEqualSlices(u16, &src_bf, &dec_host);

    // 2. End-to-end Store.open -> findBf16Tensor check when Metal is available
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    var hdr = std.mem.zeroes(FileHeader);
    hdr.magic = magic_sioq_v6;
    hdr.version_major = 9;
    hdr.version_minor = 3;
    hdr.header_bytes = 256;
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 1;
    hdr.tensor_table_offset = 256;
    hdr.payload_offset = page_align;
    hdr.payload_bytes = file_len - page_align;
    hdr.payload_align_bytes = page_align;
    hdr.layout_abi = 1;
    hdr.header_crc32 = computeHeaderCrc(&hdr);
    @memcpy(fbuf[0..256], std.mem.asBytes(&hdr));
    @memcpy(fbuf[256..512], std.mem.asBytes(&desc));

    const tmp_dir = "/tmp/sioq_store_l0_bf16_test";
    const shard_path = "/tmp/sioq_store_l0_bf16_test/model-00000.sioq";
    _ = mkdir(tmp_dir, 0o755);
    defer {
        _ = unlink(shard_path);
        _ = rmdir(tmp_dir);
    }
    const fd = open(shard_path, 1 | 0x0200 | 0x0400, @as(c_int, 0o644));
    try std.testing.expect(fd >= 0);
    var off: usize = 0;
    while (off < fbuf.len) {
        const n = write(fd, fbuf.ptr + off, fbuf.len - off);
        try std.testing.expect(n > 0);
        off += @intCast(n);
    }
    _ = close(fd);

    var store = (try Store.open(a, &ctx, tmp_dir)).?;
    defer store.deinit();
    const got = store.findBf16Tensor(tname).?;
    try std.testing.expectEqual(@as(usize, src_bf.len), got.n_elems);
    try std.testing.expectEqualSlices(u16, &src_bf, got.buf.slice(u16, got.n_elems));
}
