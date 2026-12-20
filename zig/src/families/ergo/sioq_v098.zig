//! Native Amazon-FMR/Ergo `SIOQ0001 v0.9.8` multi-shard container manifest,
//! strict fail-closed validation, `Ergo-SiOQ-3.4bpw-nax` / `1M-nax` / `DynaMoE-nax`
//! tier layout support, and exact CPU reference math (`CPT-I8 r13` + `HI6_LUT64`).
const std = @import("std");
const sioq = @import("sioq_loader");
const scfg = @import("serving_config.zig");

pub const max_layers: usize = 128;
pub const nax_layout_abi: u32 = 1; // SIOQ_ABI_APPLE_NAX
pub const nax_align_bytes: u32 = 16384;
pub const hi6_lut_bytes: usize = 64;
pub const cpt_r13_rate_q4: u16 = 13;
pub const cpt_r13_words_per_row128: usize = 13;

/// Exact 64-entry symmetric INT8 codebook for SiOQ `CPT-I8` (`SIOQ_CB_CPT_I8 = 1`).
pub const cpt_lut_i8: [64]i8 = .{
    -120, -105, -95, -88, -82, -77, -72, -68,
    -64,  -60,  -57, -54, -51, -48, -45, -42,
    -39,  -36,  -34, -31, -29, -26, -24, -21,
    -19,  -16,  -13, -11, -8,  -6,  -3,  0,
    3,    6,    8,   11,  13,  16,  19,  21,
    24,   26,   29,  31,  34,  36,  39,  42,
    45,   48,   51,  54,  57,  60,  64,  68,
    72,   77,   82,  88,  95,  105, 120, 0,
};

pub const cpt_r13_p = [4]u32{ 3, 3, 3, 4 };

pub inline fn cptIdx(state16: u16) u6 {
    const s: u32 = @intCast(state16);
    const h1: u32 = (s *% 0x9E3779B1 +% 0x243F6A88) >> 27;
    const h2: u32 = (s *% 0x85EBCA77 +% 0xB7E15162) >> 27;
    return @intCast(h1 + h2);
}

pub inline fn cptEvalI8(state16: u16) i8 {
    return cpt_lut_i8[cptIdx(state16)];
}

pub inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub inline fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

/// Decodes a single `ROW_U4_G128` scale for output row `n_col`, K-block `kb`.
/// Flat packed layout (`sioq_format.c`): `[all_sup_f16 (rows * 2 B) | all_u4 (rows * ceil(nb/2) B)]`.
pub fn rowU4G128Scale(scales_raw: []const u8, total_rows: usize, n_col: usize, kb: usize, nb: usize) f32 {
    const sup_off = n_col * 2;
    const sup_bits: u16 = @as(u16, scales_raw[sup_off]) | (@as(u16, scales_raw[sup_off + 1]) << 8);
    const sup = f16ToF32(sup_bits);
    const sub_row_bytes = (nb + 1) >> 1;
    const sub_base = total_rows * 2 + n_col * sub_row_bytes;
    const by = scales_raw[sub_base + (kb >> 1)];
    const nib: u8 = if ((kb & 1) != 0) (by >> 4) else (by & 0x0F);
    return sup * (@as(f32, @floatFromInt(nib + 1)) * 0.0625);
}

/// Loads one lane's 13 stripe32 words for a `CPT-I8 r13` K=128 block.
pub fn loadStripe32R13Words(sg_ptr: []const u32, lane: usize, out_w: *[13]u32) void {
    inline for (0..3) |s| {
        const base = s * 128 + lane * 4;
        out_w[s * 4 + 0] = sg_ptr[base + 0];
        out_w[s * 4 + 1] = sg_ptr[base + 1];
        out_w[s * 4 + 2] = sg_ptr[base + 2];
        out_w[s * 4 + 3] = sg_ptr[base + 3];
    }
    out_w[12] = sg_ptr[384 + lane];
}

/// Exact CPU decode of one 128-element `CPT-I8 r13` block from 13 stripe32 words.
pub fn decodeCptR13Row128(words: *const [13]u32, out_i8: *[128]i8) void {
    const total_bits: u32 = 13 * 32;
    const step4: u32 = 13;
    for (0..32) |g| {
        var base_eb: u32 = @as(u32, @intCast(g)) * step4;
        inline for (0..4) |j| {
            base_eb += cpt_r13_p[j];
            const bp: u32 = total_bits - base_eb;
            const wi: usize = @intCast(bp >> 5);
            const bo: u5 = @intCast(bp & 31);
            var val: u32 = words[wi] >> bo;
            if (bo > 16) {
                const wi1: usize = if (wi + 1 < 13) wi + 1 else 0;
                const sh: u5 = @intCast(32 - @as(u32, bo));
                val |= words[wi1] << sh;
            }
            out_i8[g * 4 + j] = cptEvalI8(@truncate(val));
        }
    }
}

/// Exact CPU reference matvec for `CPT-I8 r13` (`stripe32`, `ROW_U4_G128`, `G128_F16`, or `TILE128_FP16`).
pub fn cptR13MatvecRow(
    act_i8: []const i8,
    act_scale_b: []const f32,
    w_striped: []const u32,
    w_scales_raw: []const u8,
    rows: usize,
    cols: usize,
    scale_mode: sioq.ScaleMode,
    out: []f32,
) !void {
    if (cols == 0 or (cols & 127) != 0) return error.BadSioqShape;
    const nb = cols >> 7;
    const sg_words = cpt_r13_words_per_row128 * 32;
    if (act_i8.len != cols or act_scale_b.len != nb or out.len != rows) return error.BadSioqShape;
    for (0..rows) |n| {
        const sg_row = n >> 5;
        const lane = n & 31;
        var acc: f32 = 0.0;
        for (0..nb) |kb| {
            const sg_off = (sg_row * nb + kb) * sg_words;
            var w: [13]u32 = undefined;
            loadStripe32R13Words(w_striped[sg_off..][0..sg_words], lane, &w);
            var dec: [128]i8 = undefined;
            decodeCptR13Row128(&w, &dec);
            var dot: i32 = 0;
            const ab = act_i8[kb * 128 ..][0..128];
            for (0..128) |i| dot += @as(i32, ab[i]) * @as(i32, dec[i]);
            const ws: f32 = switch (scale_mode) {
                .trellis_row_u4_g128 => rowU4G128Scale(w_scales_raw, rows, n, kb, nb),
                .trellis_g128_f16 => blk: {
                    const off = (n * nb + kb) * 2;
                    break :blk f16ToF32(@as(u16, w_scales_raw[off]) | (@as(u16, w_scales_raw[off + 1]) << 8));
                },
                .tile128_fp16 => blk: {
                    const off = ((n >> 7) * nb + kb) * 2;
                    break :blk f16ToF32(@as(u16, w_scales_raw[off]) | (@as(u16, w_scales_raw[off + 1]) << 8));
                },
                else => return error.UnsupportedScaleMode,
            };
            acc += (@as(f32, @floatFromInt(dot)) * act_scale_b[kb]) * ws;
        }
        out[n] = acc;
    }
}

/// Exact CPU reference matvec for `HI6 + 64B int8 LUT` (`scales_packed = [lut[64] | scales_f16[N*nb]]`).
pub fn hi6Lut64MatvecRow(
    act_i8: []const i8,
    act_scale_b: []const f32,
    codes: []const u8,
    scales_packed: []const u8,
    rows: usize,
    cols: usize,
    out: []f32,
) !void {
    if (cols == 0 or (cols & 127) != 0) return error.BadSioqShape;
    const nb = cols >> 7;
    const lo_bytes = cols >> 1;
    const row_bytes = lo_bytes + (cols >> 2);
    if (act_i8.len != cols or act_scale_b.len != nb or out.len != rows) return error.BadSioqShape;
    if (codes.len < rows * row_bytes) return error.BadSioqShape;
    if (scales_packed.len < hi6_lut_bytes + rows * nb * 2) return error.BadSioqShape;
    const lut: *const [64]i8 = @ptrCast(scales_packed[0..64].ptr);
    for (lut) |v| {
        if (v == -128) return error.InvalidHi6LutEntry;
    }
    const sc_base = scales_packed[hi6_lut_bytes..];
    for (0..rows) |n| {
        const lo_row = codes[n * row_bytes ..][0..lo_bytes];
        const hi_row = codes[n * row_bytes + lo_bytes ..][0 .. cols >> 2];
        var acc: f32 = 0.0;
        for (0..nb) |kb| {
            var dot: i32 = 0;
            for (0..128) |j| {
                const k = kb * 128 + j;
                const lo_b = lo_row[k >> 1];
                const lo4: u8 = if ((k & 1) == 0) (lo_b & 0x0F) else (lo_b >> 4);
                const hi_b = hi_row[k >> 2];
                const hi2: u8 = (hi_b >> @as(u3, @intCast((k & 3) * 2))) & 0x03;
                const w_i8 = lut[lo4 | (hi2 << 4)];
                dot += @as(i32, act_i8[k]) * @as(i32, w_i8);
            }
            const off = (n * nb + kb) * 2;
            const ws = f16ToF32(@as(u16, sc_base[off]) | (@as(u16, sc_base[off + 1]) << 8));
            acc += (@as(f32, @floatFromInt(dot)) * act_scale_b[kb]) * ws;
        }
        out[n] = acc;
    }
}

/// Exact match to `sioq_math.c:sioq_gen_signs` (and `glm_dsa/sioq_v098.zig`):
/// 1 SplitMix64 word per 64 elements, bit 1 -> +1, bit 0 -> -1.
pub fn fillSplitMixSignsI8(seed: u64, out: []i8) void {
    var st: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) {
            st +%= 0x9E3779B97F4A7C15;
            var x: u64 = st;
            x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
            x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
            bits = x ^ (x >> 31);
        }
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1 else -1;
    }
}

/// FP32 twin of `fillSplitMixSignsI8` for `k_ergo_act_rot_h128_i8_blk128`.
pub fn fillSplitMixSignsF32(seed: u64, out: []f32) void {
    var st: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) {
            st +%= 0x9E3779B97F4A7C15;
            var x: u64 = st;
            x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
            x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
            bits = x ^ (x >> 31);
        }
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1.0 else -1.0;
    }
}

/// Maps `sioq.ScaleMode` to the `scale_sel` field expected by `ergo_sioq_v098.metal`.
pub fn scaleModeToSel(tier: sioq.Tier, scale_mode: sioq.ScaleMode) !u32 {
    return switch (tier) {
        .trellis_i8 => switch (scale_mode) {
            .tile128_fp16 => 0,
            .trellis_row_u4_g128 => 1,
            .trellis_g128_f16 => 2,
            .hi_row_f16 => 3,
            else => error.UnsupportedScaleMode,
        },
        .hi6 => switch (scale_mode) {
            .hi_row_f16 => 0,
            .hi_g128_f16, .hi6_lut64_g128 => 1,
            else => error.UnsupportedScaleMode,
        },
        else => error.UnsupportedTier,
    };
}

/// Exact normalized Sylvester FWHT-128 matching `k_ergo_act_rot_h128_i8_blk128`.
pub fn fwht128InPlace(v: *[128]f32) void {
    var len: usize = 1;
    while (len < 128) : (len <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += len << 1) {
            for (0..len) |o| {
                const x0 = v[i + o];
                const x1 = v[i + o + len];
                v[i + o] = x0 + x1;
                v[i + o + len] = x0 - x1;
            }
        }
    }
    const inv_sqrt: f32 = 0.08838834764831845;
    for (v) |*x| x.* *= inv_sqrt;
}

pub const TensorRole = enum {
    tok_embeddings,
    final_norm,
    lm_head,
    attn_wqkv,
    attn_wo,
    attn_norm,
    post_attn_norm,
    post_attn_res_scale,
    ffn_norm,
    post_ffn_norm,
    post_ffn_res_scale,
    q_norm,
    k_norm,
    dense_up,
    dense_down,
    shared_up,
    shared_down,
    shared_out_norm,
    moe_up,
    moe_down,
    router_gate,
    router_bias,
    expert_out_norm,
    other_layer_meta,
};

pub const ParsedName = struct {
    role: TensorRole,
    layer: u32 = 0,
};

/// Parses all published `Ergo-bf16` / `Ergo-SiOQ-3.4bpw-nax` tensor names.
pub fn parseTensorName(name: []const u8) ?ParsedName {
    if (std.mem.eql(u8, name, "tok_embeddings.weight")) return .{ .role = .tok_embeddings };
    if (std.mem.eql(u8, name, "norm.weight")) return .{ .role = .final_norm };
    if (std.mem.eql(u8, name, "output.weight")) return .{ .role = .lm_head };

    const prefix = "layers.";
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const rest = name[prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];

    if (std.mem.eql(u8, tail, "attention.wqkv.weight")) return .{ .role = .attn_wqkv, .layer = layer };
    if (std.mem.eql(u8, tail, "attention.wo.weight")) return .{ .role = .attn_wo, .layer = layer };
    if (std.mem.eql(u8, tail, "attention.q_norm.weight") or std.mem.eql(u8, tail, "attention.q_norm.scale")) return .{ .role = .q_norm, .layer = layer };
    if (std.mem.eql(u8, tail, "attention.k_norm.weight") or std.mem.eql(u8, tail, "attention.k_norm.scale")) return .{ .role = .k_norm, .layer = layer };
    if (std.mem.eql(u8, tail, "attention_norm.weight") or std.mem.eql(u8, tail, "pre_attention_norm.weight")) return .{ .role = .attn_norm, .layer = layer };
    if (std.mem.eql(u8, tail, "post_attention_norm.weight")) return .{ .role = .post_attn_norm, .layer = layer };
    if (std.mem.eql(u8, tail, "post_attention_residual.scale")) return .{ .role = .post_attn_res_scale, .layer = layer };
    if (std.mem.eql(u8, tail, "ffn_norm.weight") or std.mem.eql(u8, tail, "pre_feed_forward_norm.weight")) return .{ .role = .ffn_norm, .layer = layer };
    if (std.mem.eql(u8, tail, "post_ffn_norm.weight") or std.mem.eql(u8, tail, "post_feed_forward_norm.weight")) return .{ .role = .post_ffn_norm, .layer = layer };
    if (std.mem.eql(u8, tail, "post_feed_forward_residual.scale") or std.mem.eql(u8, tail, "post_ffn_residual.scale")) return .{ .role = .post_ffn_res_scale, .layer = layer };

    if (std.mem.eql(u8, tail, "feed_forward.up.weight")) return .{ .role = .dense_up, .layer = layer };
    if (std.mem.eql(u8, tail, "feed_forward.down.weight")) return .{ .role = .dense_down, .layer = layer };
    if (std.mem.eql(u8, tail, "feed_forward.shared_up_proj") or std.mem.eql(u8, tail, "feed_forward.shared_up_proj.weight")) return .{ .role = .shared_up, .layer = layer };
    if (std.mem.eql(u8, tail, "feed_forward.shared_down_proj") or std.mem.eql(u8, tail, "feed_forward.shared_down_proj.weight")) return .{ .role = .shared_down, .layer = layer };
    if (std.mem.eql(u8, tail, "feed_forward.shared_expert_output_norm.scale")) return .{ .role = .shared_out_norm, .layer = layer };
    if (std.mem.eql(u8, tail, "feed_forward.up_proj") or std.mem.eql(u8, tail, "feed_forward.up_proj.weight")) return .{ .role = .moe_up, .layer = layer };
    if (std.mem.eql(u8, tail, "feed_forward.down_proj") or std.mem.eql(u8, tail, "feed_forward.down_proj.weight")) return .{ .role = .moe_down, .layer = layer };
    if (std.mem.eql(u8, tail, "feed_forward.gate_kernel") or std.mem.eql(u8, tail, "feed_forward.gate_kernel.weight")) return .{ .role = .router_gate, .layer = layer };
    if (std.mem.eql(u8, tail, "feed_forward.router_bias")) return .{ .role = .router_bias, .layer = layer };
    if (std.mem.eql(u8, tail, "feed_forward.expert_output_norm.scale")) return .{ .role = .expert_out_norm, .layer = layer };
    return .{ .role = .other_layer_meta, .layer = layer };
}

pub const TensorEntry = struct {
    shard_idx: u32,
    data_off: u64, // relative to shard payload_offset
    data_bytes: u64,
    scale_off: u64, // relative to shard payload_offset
    scale_bytes: u64,
    rows: u32,
    cols: u32,
    num_experts: u32,
    tier: sioq.Tier,
    codebook: u32,
    scale_mode: sioq.ScaleMode,
    rotation: u32,
    rate_q4: u16,
    state_bits: u16,
    tensor_flags: u8,
    rot_seed_left: u64,
    rot_seed_right: u64,

    pub fn expertRows(self: TensorEntry) u32 {
        if (self.num_experts <= 1) return self.rows;
        return self.rows / self.num_experts;
    }

    pub fn hasSharedMoeSeed(self: TensorEntry) bool {
        return (self.tensor_flags & sioq.TensorFlags.SHARED_MOE_SEED) != 0;
    }
};

pub const LayerEntry = struct {
    wqkv: ?TensorEntry = null,
    wo: ?TensorEntry = null,
    attn_norm: ?TensorEntry = null,
    post_attn_norm: ?TensorEntry = null,
    post_attn_res_scale: ?TensorEntry = null,
    ffn_norm: ?TensorEntry = null,
    post_ffn_norm: ?TensorEntry = null,
    post_ffn_res_scale: ?TensorEntry = null,
    q_norm: ?TensorEntry = null,
    k_norm: ?TensorEntry = null,
    dense_up: ?TensorEntry = null,
    dense_down: ?TensorEntry = null,
    shared_up: ?TensorEntry = null,
    shared_down: ?TensorEntry = null,
    moe_up: ?TensorEntry = null,
    moe_down: ?TensorEntry = null,
    router_gate: ?TensorEntry = null,
    router_bias: ?TensorEntry = null,
    expert_out_norm: ?TensorEntry = null,
    shared_out_norm: ?TensorEntry = null,
};

pub const ShardMeta = struct {
    payload_offset: u64,
    payload_bytes: u64,
    layout_abi: u32,
    payload_align_bytes: u32,
};

pub const Manifest = struct {
    version_major: u16,
    version_minor: u16,
    profile: u32,
    layout_abi: u32,
    payload_align_bytes: u32,
    flags: u32,
    weights_sha256: [32]u8,
    shard_count: u32,
    tensor_count: u32,
    total_payload_bytes: u64,
    shards: []ShardMeta,
    tok_embeddings: ?TensorEntry = null,
    final_norm: ?TensorEntry = null,
    lm_head: ?TensorEntry = null,
    layers: []LayerEntry,

    pub fn deinit(self: *Manifest, a: std.mem.Allocator) void {
        a.free(self.shards);
        a.free(self.layers);
    }

    pub fn isComplete(self: *const Manifest, cfg: scfg.Config) bool {
        if (self.tok_embeddings == null or self.final_norm == null or self.lm_head == null) return false;
        for (0..cfg.num_hidden_layers) |li| {
            const l = self.layers[li];
            if (l.wqkv == null or l.wo == null) return false;
            if (l.attn_norm == null or l.post_attn_norm == null or l.post_attn_res_scale == null) return false;
            if (l.ffn_norm == null or l.post_ffn_norm == null or l.post_ffn_res_scale == null) return false;
            if (l.q_norm == null or l.k_norm == null) return false;
            if (cfg.isMoeLayer(@intCast(li))) {
                if (l.moe_up == null or l.moe_down == null or l.router_gate == null) return false;
            } else {
                if (l.dense_up == null or l.dense_down == null) return false;
            }
        }
        return true;
    }

    pub fn parseFromShardBytes(
        a: std.mem.Allocator,
        shard_bytes: []const []const u8,
        cfg: scfg.Config,
    ) !Manifest {
        try cfg.validate();
        if (shard_bytes.len == 0 or shard_bytes.len > sioq.MAX_SHARDS) return error.BadShardCount;
        const hdr0 = try validateHeader(shard_bytes[0], 0, null);
        if (hdr0.shard_count != shard_bytes.len) return error.ShardCountMismatch;

        const shards = try a.alloc(ShardMeta, shard_bytes.len);
        errdefer a.free(shards);
        var total_payload: u64 = 0;
        for (shard_bytes, 0..) |sb, si| {
            const h = if (si == 0) hdr0 else try validateHeader(sb, @intCast(si), &hdr0);
            if (h.payload_offset + h.payload_bytes > sb.len) return error.ShardTruncated;
            shards[si] = .{
                .payload_offset = h.payload_offset,
                .payload_bytes = h.payload_bytes,
                .layout_abi = h.layout_abi,
                .payload_align_bytes = h.payload_align_bytes,
            };
            total_payload += h.payload_bytes;
        }

        const desc_sz = @sizeOf(sioq.TensorDesc);
        const tbl_off: usize = @intCast(hdr0.tensor_table_offset);
        const n_tensors: usize = @intCast(hdr0.tensor_count);
        if (tbl_off + n_tensors * desc_sz > shard_bytes[0].len) return error.TensorTableTruncated;

        const layers = try a.alloc(LayerEntry, cfg.num_hidden_layers);
        errdefer a.free(layers);
        @memset(layers, .{});

        var manifest: Manifest = .{
            .version_major = hdr0.version_major,
            .version_minor = hdr0.version_minor,
            .profile = hdr0.profile,
            .layout_abi = hdr0.layout_abi,
            .payload_align_bytes = hdr0.payload_align_bytes,
            .flags = hdr0.flags,
            .weights_sha256 = hdr0.weights_sha256,
            .shard_count = hdr0.shard_count,
            .tensor_count = hdr0.tensor_count,
            .total_payload_bytes = total_payload,
            .shards = shards,
            .layers = layers,
        };

        for (0..n_tensors) |ti| {
            var d: sioq.TensorDesc = undefined;
            @memcpy(std.mem.asBytes(&d), shard_bytes[0][tbl_off + ti * desc_sz ..][0..desc_sz]);
            if (d.shard_index >= shard_bytes.len) return error.BadTensorShard;
            if (!sioq.tierSupportedByVersionMinor(d.tier, hdr0.version_major, hdr0.version_minor)) return error.UnsupportedTier;
            if (!sioq.scaleModeSupportedByVersionMinor(d.scale_mode, hdr0.version_major, hdr0.version_minor)) return error.UnsupportedScaleMode;
            if (!sioq.rotationIsValid(d.rotation)) return error.UnsupportedRotation;
            const sh = shards[d.shard_index];
            const sh_raw = shard_bytes[d.shard_index];
            if (d.data_offset < sh.payload_offset or (d.data_offset - sh.payload_offset) + d.data_bytes > sh.payload_bytes) {
                return error.TensorOutOfBounds;
            }
            if (d.scale_bytes > 0) {
                if (d.scale_offset < sh.payload_offset or (d.scale_offset - sh.payload_offset) + d.scale_bytes > sh.payload_bytes) {
                    return error.ScaleOutOfBounds;
                }
            }
            if (hdr0.layout_abi == nax_layout_abi and hdr0.payload_align_bytes != nax_align_bytes) {
                return error.BadNaxAlignment;
            }
            if (hdr0.layout_abi == nax_layout_abi and (d.data_offset % nax_align_bytes) != 0) {
                return error.UnalignedNaxTensor;
            }

            const tier: sioq.Tier = @enumFromInt(d.tier);
            const scale_mode: sioq.ScaleMode = @enumFromInt(d.scale_mode);

            // Validate HI6_LUT64 invariant: LUT bytes must never contain 0x80 (-128).
            if (scale_mode == .hi6_lut64_g128) {
                const nb = @as(usize, d.cols) >> 7;
                if (d.scale_bytes < hi6_lut_bytes + @as(usize, d.rows) * nb * 2) return error.BadHi6LutScaleBytes;
                const lut_off: usize = @intCast(d.scale_offset);
                for (sh_raw[lut_off..][0..hi6_lut_bytes]) |b| {
                    if (b == 0x80) return error.InvalidHi6LutEntry;
                }
            }

            // Validate TRELLIS_I8 + ROW_U4_G128 flat scale layout invariant (sioq_format.c).
            if (tier == .trellis_i8 and scale_mode == .trellis_row_u4_g128) {
                if (d.num_experts == 0 or (d.rows % d.num_experts) != 0) return error.BadExpertBankRows;
                const nb = @as(usize, d.cols) >> 7;
                const min_scale_bytes = @as(usize, d.rows) * 2 + @as(usize, d.rows) * ((nb + 1) >> 1);
                if (d.scale_bytes < min_scale_bytes) return error.BadTrellisScaleBytes;
            }

            const entry: TensorEntry = .{
                .shard_idx = d.shard_index,
                .data_off = d.data_offset - sh.payload_offset,
                .data_bytes = d.data_bytes,
                .scale_off = if (d.scale_bytes > 0) (d.scale_offset - sh.payload_offset) else 0,
                .scale_bytes = d.scale_bytes,
                .rows = d.rows,
                .cols = d.cols,
                .num_experts = d.num_experts,
                .tier = tier,
                .codebook = d.codebook,
                .scale_mode = scale_mode,
                .rotation = d.rotation,
                .rate_q4 = d.rate_q4,
                .state_bits = d.state_bits,
                .tensor_flags = d.reserved[0],
                .rot_seed_left = d.rot_seed_left,
                .rot_seed_right = d.rot_seed_right,
            };

            const parsed = parseTensorName(d.nameSlice()) orelse continue;
            switch (parsed.role) {
                .tok_embeddings => manifest.tok_embeddings = entry,
                .final_norm => manifest.final_norm = entry,
                .lm_head => manifest.lm_head = entry,
                else => {
                    if (parsed.layer >= cfg.num_hidden_layers) continue;
                    const le = &manifest.layers[parsed.layer];
                    switch (parsed.role) {
                        .attn_wqkv => le.wqkv = entry,
                        .attn_wo => le.wo = entry,
                        .attn_norm => le.attn_norm = entry,
                        .post_attn_norm => le.post_attn_norm = entry,
                        .post_attn_res_scale => le.post_attn_res_scale = entry,
                        .ffn_norm => le.ffn_norm = entry,
                        .post_ffn_norm => le.post_ffn_norm = entry,
                        .post_ffn_res_scale => le.post_ffn_res_scale = entry,
                        .q_norm => le.q_norm = entry,
                        .k_norm => le.k_norm = entry,
                        .dense_up => le.dense_up = entry,
                        .dense_down => le.dense_down = entry,
                        .shared_up => le.shared_up = entry,
                        .shared_down => le.shared_down = entry,
                        .moe_up => {
                            if (d.num_experts != cfg.num_experts) return error.BadExpertCount;
                            if (entry.expertRows() != cfg.moe_intermediate_size or entry.cols != cfg.hidden_size) return error.BadExpertShape;
                            le.moe_up = entry;
                        },
                        .moe_down => {
                            if (d.num_experts != cfg.num_experts) return error.BadExpertCount;
                            if (entry.expertRows() != cfg.hidden_size or entry.cols != cfg.moe_intermediate_size) return error.BadExpertShape;
                            le.moe_down = entry;
                        },
                        .router_gate => le.router_gate = entry,
                        .router_bias => le.router_bias = entry,
                        .expert_out_norm => le.expert_out_norm = entry,
                        .shared_out_norm => le.shared_out_norm = entry,
                        else => {},
                    }
                },
            }
        }
        return manifest;
    }
};

fn computeHeaderCrc(h: *const sioq.FileHeader) u32 {
    var copy = h.*;
    copy.header_crc32 = 0;
    return sioq.crc32c(std.mem.asBytes(&copy), 0);
}

pub fn validateHeader(bytes: []const u8, expected_shard_index: u32, shard0: ?*const sioq.FileHeader) !sioq.FileHeader {
    if (bytes.len < @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(sioq.FileHeader)]);
    if (hdr.magic != sioq.MAGIC_V9 or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
    if (hdr.version_major != sioq.VERSION_MAJOR_V9 or hdr.version_minor < sioq.VERSION_MINOR) return error.UnsupportedVersion;
    if (computeHeaderCrc(&hdr) != hdr.header_crc32) return error.BadHeaderCrc;
    if (hdr.shard_count == 0 or hdr.shard_count > sioq.MAX_SHARDS) return error.BadShardCount;
    if (hdr.shard_index != expected_shard_index or hdr.shard_index >= hdr.shard_count) return error.BadShardIndex;
    if (!sioq.isValidLayoutAbi(hdr.layout_abi)) return error.BadLayoutAbi;
    if (hdr.payload_align_bytes == 0 or (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0) return error.BadAlignment;
    if (shard0) |s0| {
        if (hdr.shard_count != s0.shard_count or
            hdr.version_major != s0.version_major or
            hdr.version_minor != s0.version_minor or
            hdr.layout_abi != s0.layout_abi or
            hdr.payload_align_bytes != s0.payload_align_bytes or
            hdr.flags != s0.flags)
        {
            return error.ShardHeaderMismatch;
        }
    }
    return hdr;
}

/// Fast non-mapping probe: returns true when `dir/model-00000.sioq` has a valid `SIOQ0001 v0.9.8+` header.
pub fn hasV098Container(io: std.Io, dir: []const u8) bool {
    var path_buf: [1024]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}/model-00000.sioq", .{dir}) catch return false;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    defer f.close(io);
    var hdr_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
    const n = f.readPositionalAll(io, &hdr_buf, 0) catch return false;
    if (n != hdr_buf.len) return false;
    const hdr = validateHeader(&hdr_buf, 0, null) catch return false;
    return hdr.layout_abi == nax_layout_abi;
}

/// Lightweight manifest loader: validates every shard header and shard-0's descriptor table
/// plus `HI6_LUT64` non-`0x80` LUT bytes without mapping or copying multi-hundred-GiB payloads.
pub fn openManifest(a: std.mem.Allocator, io: std.Io, dir: []const u8, cfg: scfg.Config) !Manifest {
    try cfg.validate();
    var path_buf: [1024]u8 = undefined;
    const p0 = std.fmt.bufPrint(&path_buf, "{s}/model-00000.sioq", .{dir}) catch return error.NameTooLong;
    const f0 = try std.Io.Dir.cwd().openFile(io, p0, .{});
    defer f0.close(io);
    var h0_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
    if (try f0.readPositionalAll(io, &h0_buf, 0) != h0_buf.len) return error.BadSioqHeader;
    const hdr0 = try validateHeader(&h0_buf, 0, null);
    if (hdr0.layout_abi == nax_layout_abi and hdr0.payload_align_bytes != nax_align_bytes) return error.BadNaxAlignment;

    const shards = try a.alloc(ShardMeta, hdr0.shard_count);
    errdefer a.free(shards);
    var total_payload: u64 = hdr0.payload_bytes;
    var total_file_bytes: u64 = (try f0.stat(io)).size;
    if (hdr0.payload_offset + hdr0.payload_bytes > total_file_bytes) return error.ShardTruncated;
    shards[0] = .{
        .payload_offset = hdr0.payload_offset,
        .payload_bytes = hdr0.payload_bytes,
        .layout_abi = hdr0.layout_abi,
        .payload_align_bytes = hdr0.payload_align_bytes,
    };

    for (1..hdr0.shard_count) |si| {
        const ps = std.fmt.bufPrint(&path_buf, "{s}/model-{d:0>5}.sioq", .{ dir, si }) catch return error.NameTooLong;
        const fs = try std.Io.Dir.cwd().openFile(io, ps, .{});
        defer fs.close(io);
        var hs_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
        if (try fs.readPositionalAll(io, &hs_buf, 0) != hs_buf.len) return error.BadSioqHeader;
        const hs = try validateHeader(&hs_buf, @intCast(si), &hdr0);
        const s_size = (try fs.stat(io)).size;
        if (hs.payload_offset + hs.payload_bytes > s_size) return error.ShardTruncated;
        shards[si] = .{
            .payload_offset = hs.payload_offset,
            .payload_bytes = hs.payload_bytes,
            .layout_abi = hs.layout_abi,
            .payload_align_bytes = hs.payload_align_bytes,
        };
        total_payload += hs.payload_bytes;
        total_file_bytes += s_size;
    }

    const desc_sz = @sizeOf(sioq.TensorDesc);
    const n_tensors: usize = @intCast(hdr0.tensor_count);
    const tbl_bytes = try std.math.mul(usize, n_tensors, desc_sz);
    const tbl_raw = try a.alloc(u8, tbl_bytes);
    defer a.free(tbl_raw);
    if (try f0.readPositionalAll(io, tbl_raw, hdr0.tensor_table_offset) != tbl_bytes) return error.TensorTableTruncated;

    const layers = try a.alloc(LayerEntry, cfg.num_hidden_layers);
    errdefer a.free(layers);
    @memset(layers, .{});

    var manifest: Manifest = .{
        .version_major = hdr0.version_major,
        .version_minor = hdr0.version_minor,
        .profile = hdr0.profile,
        .layout_abi = hdr0.layout_abi,
        .payload_align_bytes = hdr0.payload_align_bytes,
        .flags = hdr0.flags,
        .weights_sha256 = hdr0.weights_sha256,
        .shard_count = hdr0.shard_count,
        .tensor_count = hdr0.tensor_count,
        .total_payload_bytes = total_payload,
        .shards = shards,
        .layers = layers,
    };

    for (0..n_tensors) |ti| {
        var d: sioq.TensorDesc = undefined;
        @memcpy(std.mem.asBytes(&d), tbl_raw[ti * desc_sz ..][0..desc_sz]);
        if (d.shard_index >= hdr0.shard_count) return error.BadTensorShard;
        if (!sioq.tierSupportedByVersionMinor(d.tier, hdr0.version_major, hdr0.version_minor)) return error.UnsupportedTier;
        if (!sioq.scaleModeSupportedByVersionMinor(d.scale_mode, hdr0.version_major, hdr0.version_minor)) return error.UnsupportedScaleMode;
        if (!sioq.rotationIsValid(d.rotation)) return error.UnsupportedRotation;
        const sh = shards[d.shard_index];
        if (d.data_offset < sh.payload_offset or (d.data_offset - sh.payload_offset) + d.data_bytes > sh.payload_bytes) return error.TensorOutOfBounds;
        if (d.scale_bytes > 0 and (d.scale_offset < sh.payload_offset or (d.scale_offset - sh.payload_offset) + d.scale_bytes > sh.payload_bytes)) return error.ScaleOutOfBounds;
        if (hdr0.layout_abi == nax_layout_abi and (d.data_offset % nax_align_bytes) != 0) return error.UnalignedNaxTensor;

        const tier: sioq.Tier = @enumFromInt(d.tier);
        const scale_mode: sioq.ScaleMode = @enumFromInt(d.scale_mode);
        if (scale_mode == .hi6_lut64_g128) {
            const nb = @as(usize, d.cols) >> 7;
            if (d.scale_bytes < hi6_lut_bytes + @as(usize, d.rows) * nb * 2) return error.BadHi6LutScaleBytes;
            const ps = std.fmt.bufPrint(&path_buf, "{s}/model-{d:0>5}.sioq", .{ dir, d.shard_index }) catch return error.NameTooLong;
            const fs = try std.Io.Dir.cwd().openFile(io, ps, .{});
            defer fs.close(io);
            var lut: [hi6_lut_bytes]u8 = undefined;
            if (try fs.readPositionalAll(io, &lut, d.scale_offset) != hi6_lut_bytes) return error.ScaleOutOfBounds;
            for (lut) |b| if (b == 0x80) return error.InvalidHi6LutEntry;
        }
        if (tier == .trellis_i8 and scale_mode == .trellis_row_u4_g128) {
            if (d.num_experts == 0 or (d.rows % d.num_experts) != 0) return error.BadExpertBankRows;
            const nb = @as(usize, d.cols) >> 7;
            if (d.scale_bytes < @as(usize, d.rows) * 2 + @as(usize, d.rows) * ((nb + 1) >> 1)) return error.BadTrellisScaleBytes;
        }

        const entry: TensorEntry = .{
            .shard_idx = d.shard_index,
            .data_off = d.data_offset - sh.payload_offset,
            .data_bytes = d.data_bytes,
            .scale_off = if (d.scale_bytes > 0) (d.scale_offset - sh.payload_offset) else 0,
            .scale_bytes = d.scale_bytes,
            .rows = d.rows,
            .cols = d.cols,
            .num_experts = d.num_experts,
            .tier = tier,
            .codebook = d.codebook,
            .scale_mode = scale_mode,
            .rotation = d.rotation,
            .rate_q4 = d.rate_q4,
            .state_bits = d.state_bits,
            .tensor_flags = d.reserved[0],
            .rot_seed_left = d.rot_seed_left,
            .rot_seed_right = d.rot_seed_right,
        };
        const parsed = parseTensorName(d.nameSlice()) orelse continue;
        switch (parsed.role) {
            .tok_embeddings => manifest.tok_embeddings = entry,
            .final_norm => manifest.final_norm = entry,
            .lm_head => manifest.lm_head = entry,
            else => {
                if (parsed.layer >= cfg.num_hidden_layers) continue;
                const le = &manifest.layers[parsed.layer];
                switch (parsed.role) {
                    .attn_wqkv => le.wqkv = entry,
                    .attn_wo => le.wo = entry,
                    .attn_norm => le.attn_norm = entry,
                    .post_attn_norm => le.post_attn_norm = entry,
                    .post_attn_res_scale => le.post_attn_res_scale = entry,
                    .ffn_norm => le.ffn_norm = entry,
                    .post_ffn_norm => le.post_ffn_norm = entry,
                    .post_ffn_res_scale => le.post_ffn_res_scale = entry,
                    .q_norm => le.q_norm = entry,
                    .k_norm => le.k_norm = entry,
                    .dense_up => le.dense_up = entry,
                    .dense_down => le.dense_down = entry,
                    .shared_up => le.shared_up = entry,
                    .shared_down => le.shared_down = entry,
                    .moe_up => {
                        if (d.num_experts != cfg.num_experts) return error.BadExpertCount;
                        if (entry.expertRows() != cfg.moe_intermediate_size or entry.cols != cfg.hidden_size) return error.BadExpertShape;
                        le.moe_up = entry;
                    },
                    .moe_down => {
                        if (d.num_experts != cfg.num_experts) return error.BadExpertCount;
                        if (entry.expertRows() != cfg.hidden_size or entry.cols != cfg.moe_intermediate_size) return error.BadExpertShape;
                        le.moe_down = entry;
                    },
                    .router_gate => le.router_gate = entry,
                    .router_bias => le.router_bias = entry,
                    .expert_out_norm => le.expert_out_norm = entry,
                    .shared_out_norm => le.shared_out_norm = entry,
                    else => {},
                }
            },
        }
    }
    return manifest;
}

fn writeDescName(d: *sioq.TensorDesc, name: []const u8) void {
    @memset(&d.name, 0);
    const n = @min(name.len, d.name.len - 1);
    @memcpy(d.name[0..n], name[0..n]);
}

test "ergo sioq v0.9.8: parses tensor names, validates synthetic 2-shard manifest, rejects corruption" {
    const a = std.testing.allocator;
    var cfg: scfg.Config = .{
        .num_hidden_layers = 2,
        .hidden_size = 256,
        .vocab_size = 512,
        .num_attention_heads = 8,
        .num_key_value_heads = 2,
        .head_dim = 32,
        .dense_intermediate_size = 256,
        .num_dense_blocks = 1,
        .num_experts = 4,
        .top_k = 2,
        .moe_intermediate_size = 128,
        .shared_intermediate_size = 128,
    };
    try cfg.validate();

    // Check tensor name parser across published Ergo names.
    try std.testing.expectEqual(TensorRole.tok_embeddings, parseTensorName("tok_embeddings.weight").?.role);
    try std.testing.expectEqual(TensorRole.lm_head, parseTensorName("output.weight").?.role);
    try std.testing.expectEqual(TensorRole.attn_wqkv, parseTensorName("layers.7.attention.wqkv.weight").?.role);
    try std.testing.expectEqual(@as(u32, 7), parseTensorName("layers.7.attention.wqkv.weight").?.layer);
    try std.testing.expectEqual(TensorRole.moe_up, parseTensorName("layers.1.feed_forward.up_proj").?.role);
    try std.testing.expectEqual(TensorRole.moe_down, parseTensorName("layers.63.feed_forward.down_proj").?.role);
    try std.testing.expectEqual(TensorRole.shared_up, parseTensorName("layers.1.feed_forward.shared_up_proj").?.role);
    try std.testing.expectEqual(TensorRole.router_gate, parseTensorName("layers.1.feed_forward.gate_kernel").?.role);

    // Build synthetic 2-shard 16 KiB-aligned SIOQ0001 v0.9.8 container.
    const align16: usize = 16384;
    const s0_bytes = try a.alloc(u8, align16 * 3);
    defer a.free(s0_bytes);
    @memset(s0_bytes, 0);
    const s1_bytes = try a.alloc(u8, align16 * 2);
    defer a.free(s1_bytes);
    @memset(s1_bytes, 0);

    var descs: [2]sioq.TensorDesc = .{ std.mem.zeroes(sioq.TensorDesc), std.mem.zeroes(sioq.TensorDesc) };
    // desc 0: HI6_LUT64 lm_head on shard 0
    writeDescName(&descs[0], "output.weight");
    descs[0].shard_index = 0;
    descs[0].tier = @backingInt(sioq.Tier.hi6);
    descs[0].act_mode = @backingInt(sioq.ActMode.i8_blk128);
    descs[0].rotation = 1;
    descs[0].scale_mode = @backingInt(sioq.ScaleMode.hi6_lut64_g128);
    descs[0].rows = 128;
    descs[0].cols = 256;
    descs[0].num_experts = 1;
    descs[0].data_offset = align16;
    descs[0].data_bytes = 128 * 192;
    descs[0].scale_offset = align16 * 2;
    descs[0].scale_bytes = 64 + 128 * 2 * 2;
    // Populate valid non-0x80 LUT bytes.
    for (0..64) |i| s0_bytes[align16 * 2 + i] = @intCast(i);

    // desc 1: TRELLIS_I8 CPT-I8 r13 ROW_U4_G128 MoE up_proj on shard 1 (desc.rows = num_experts * erows!)
    writeDescName(&descs[1], "layers.1.feed_forward.up_proj");
    descs[1].shard_index = 1;
    descs[1].tier = @backingInt(sioq.Tier.trellis_i8);
    descs[1].act_mode = @backingInt(sioq.ActMode.i8_blk128);
    descs[1].rotation = 1;
    descs[1].scale_mode = @backingInt(sioq.ScaleMode.trellis_row_u4_g128);
    descs[1].codebook = 1; // SIOQ_CB_CPT_I8
    descs[1].rate_q4 = cpt_r13_rate_q4;
    descs[1].state_bits = 16;
    descs[1].rows = cfg.num_experts * cfg.moe_intermediate_size; // flat 3D bank invariant!
    descs[1].cols = cfg.hidden_size;
    descs[1].num_experts = cfg.num_experts;
    descs[1].data_offset = align16;
    descs[1].data_bytes = 4096;
    descs[1].scale_offset = align16 + 4096;
    descs[1].scale_bytes = @as(u64, descs[1].rows) * 2 + @as(u64, descs[1].rows) * 1;
    descs[1].reserved[0] = sioq.TensorFlags.SHARED_MOE_SEED;

    var h0: sioq.FileHeader = std.mem.zeroes(sioq.FileHeader);
    h0.magic = sioq.MAGIC_V9;
    h0.version_major = sioq.VERSION_MAJOR_V9;
    h0.version_minor = sioq.VERSION_MINOR;
    h0.header_bytes = @sizeOf(sioq.FileHeader);
    h0.profile = 3;
    h0.shard_index = 0;
    h0.shard_count = 2;
    h0.tensor_count = descs.len;
    h0.tensor_table_offset = 256;
    h0.payload_offset = align16;
    h0.payload_bytes = align16 * 2;
    h0.layout_abi = nax_layout_abi;
    h0.payload_align_bytes = nax_align_bytes;
    h0.header_crc32 = computeHeaderCrc(&h0);
    @memcpy(s0_bytes[0..256], std.mem.asBytes(&h0));
    @memcpy(s0_bytes[256..][0 .. descs.len * @sizeOf(sioq.TensorDesc)], std.mem.sliceAsBytes(&descs));

    var h1 = h0;
    h1.shard_index = 1;
    h1.tensor_count = 0;
    h1.payload_bytes = align16;
    h1.header_crc32 = 0;
    h1.header_crc32 = computeHeaderCrc(&h1);
    @memcpy(s1_bytes[0..256], std.mem.asBytes(&h1));

    var mf = try Manifest.parseFromShardBytes(a, &.{ s0_bytes, s1_bytes }, cfg);
    defer mf.deinit(a);
    try std.testing.expectEqual(@as(u16, 9), mf.version_major);
    try std.testing.expectEqual(@as(u16, 8), mf.version_minor);
    try std.testing.expect(mf.lm_head != null);
    try std.testing.expect(mf.layers[1].moe_up != null);
    try std.testing.expectEqual(cfg.moe_intermediate_size, mf.layers[1].moe_up.?.expertRows());
    try std.testing.expect(mf.layers[1].moe_up.?.hasSharedMoeSeed());

    // Also exercise disk-backed lightweight header+table probe (hasV098Container + openManifest).
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model-00000.sioq", .data = s0_bytes });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model-00001.sioq", .data = s1_bytes });
    try std.testing.expect(hasV098Container(std.testing.io, dir));
    var disk_mf = try openManifest(a, std.testing.io, dir, cfg);
    defer disk_mf.deinit(a);
    try std.testing.expectEqual(@as(u32, 2), disk_mf.shard_count);
    try std.testing.expect(disk_mf.lm_head != null);
    try std.testing.expect(disk_mf.layers[1].moe_up != null);

    // Negative control 1: forbidden 0x80 entry in HI6_LUT64 fails closed.
    s0_bytes[align16 * 2 + 13] = 0x80;
    try std.testing.expectError(error.InvalidHi6LutEntry, Manifest.parseFromShardBytes(a, &.{ s0_bytes, s1_bytes }, cfg));
    s0_bytes[align16 * 2 + 13] = 13;

    // Negative control 2: corrupted CRC fails closed.
    s1_bytes[16] ^= 0xFF;
    try std.testing.expectError(error.BadHeaderCrc, Manifest.parseFromShardBytes(a, &.{ s0_bytes, s1_bytes }, cfg));
}

test "ergo sioq v0.9.8: CPT-I8 r13 ROW_U4_G128 and HI6_LUT64 CPU refs handle odd rows & exact scale math" {
    const a = std.testing.allocator;
    const rows: usize = 33; // crosses 32-row stripe boundary
    const cols: usize = 256; // 2 K=128 blocks
    const nb: usize = cols >> 7;
    const sg_words = cpt_r13_words_per_row128 * 32;
    const w_striped = try a.alloc(u32, 2 * nb * sg_words);
    defer a.free(w_striped);
    var prng = std.Random.DefaultPrng.init(0x51090098);
    for (w_striped) |*w| w.* = prng.random().int(u32);

    const sub_rb = (nb + 1) >> 1;
    const scales = try a.alloc(u8, rows * 2 + rows * sub_rb);
    defer a.free(scales);
    for (0..rows) |r| {
        const bits = f32ToF16Bits(0.01 * @as(f32, @floatFromInt(r + 1)));
        scales[r * 2] = @intCast(bits & 0xFF);
        scales[r * 2 + 1] = @intCast(bits >> 8);
        scales[rows * 2 + r] = @intCast((r * 7 + 3) & 0xFF);
    }

    var x: [cols]i8 = undefined;
    for (&x) |*v| v.* = @intCast(@as(i32, prng.random().uintLessThan(u8, 255)) - 127);
    const asc = [nb]f32{ 0.005, 0.0075 };
    var out: [rows]f32 = undefined;
    try cptR13MatvecRow(&x, &asc, w_striped, scales, rows, cols, .trellis_row_u4_g128, &out);
    for (out) |v| try std.testing.expect(std.math.isFinite(v));

    // HI6_LUT64 sanity + forbidden -128 rejection
    const codes = try a.alloc(u8, rows * (cols / 2 + cols / 4));
    defer a.free(codes);
    for (codes) |*b| b.* = prng.random().int(u8);
    const hi_sc = try a.alloc(u8, hi6_lut_bytes + rows * nb * 2);
    defer a.free(hi_sc);
    for (0..64) |i| hi_sc[i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i)) - 31)));
    for (0..rows * nb) |i| {
        const bits = f32ToF16Bits(0.02);
        hi_sc[64 + i * 2] = @intCast(bits & 0xFF);
        hi_sc[64 + i * 2 + 1] = @intCast(bits >> 8);
    }
    var hi_out: [rows]f32 = undefined;
    try hi6Lut64MatvecRow(&x, &asc, codes, hi_sc, rows, cols, &hi_out);
    for (hi_out) |v| try std.testing.expect(std.math.isFinite(v));
    hi_sc[0] = 0x80;
    try std.testing.expectError(error.InvalidHi6LutEntry, hi6Lut64MatvecRow(&x, &asc, codes, hi_sc, rows, cols, &hi_out));
}

test "ergo sioq v0.9.8: SplitMix64 sign parity, scaleModeToSel, and 0-ULP uniform HI6 / stacked MoE refs" {
    const a = std.testing.allocator;

    // 1. SplitMix64 sign generation parity (i8 vs f32).
    var s_i8: [256]i8 = undefined;
    var s_f32: [256]f32 = undefined;
    fillSplitMixSignsI8(0xDEADBEEF_CAFEBABE, &s_i8);
    fillSplitMixSignsF32(0xDEADBEEF_CAFEBABE, &s_f32);
    for (s_i8, s_f32) |bi, bf| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(bi)), bf);
    }

    // 2. scaleModeToSel contract matching ergo_sioq_v098.metal.
    try std.testing.expectEqual(@as(u32, 0), try scaleModeToSel(.trellis_i8, .tile128_fp16));
    try std.testing.expectEqual(@as(u32, 1), try scaleModeToSel(.trellis_i8, .trellis_row_u4_g128));
    try std.testing.expectEqual(@as(u32, 2), try scaleModeToSel(.trellis_i8, .trellis_g128_f16));
    try std.testing.expectEqual(@as(u32, 3), try scaleModeToSel(.trellis_i8, .hi_row_f16));
    try std.testing.expectEqual(@as(u32, 0), try scaleModeToSel(.hi6, .hi_row_f16));
    try std.testing.expectEqual(@as(u32, 1), try scaleModeToSel(.hi6, .hi_g128_f16));
    try std.testing.expectEqual(@as(u32, 1), try scaleModeToSel(.hi6, .hi6_lut64_g128));
    try std.testing.expectError(error.UnsupportedTier, scaleModeToSel(.native_bf16, .none));

    // 3. Uniform HI6 bit-unpack exact equivalence: ((p << 2) & 0xFC) ^ 0x80 == (i8)((code << 2) ^ 0x80).
    for (0..64) |c| {
        const code: u32 = @intCast(c);
        const packed_b: u8 = @intCast(((code << 2) & 0xFC) ^ 0x80);
        const w_i8: i8 = @bitCast(packed_b);
        const expected: i32 = @as(i32, @intCast(code)) * 4 - 128;
        try std.testing.expectEqual(expected, @as(i32, w_i8));
    }

    // 4. Stacked 3D MoE ROW_U4_G128 flat scale layout parity (odd expert rows = 33, E = 4, K = 256).
    const num_experts: usize = 4;
    const erows: usize = 33;
    const cols: usize = 256;
    const nb: usize = cols >> 7;
    const total_rows = num_experts * erows;
    const sub_rb = (nb + 1) >> 1;
    const flat_scales = try a.alloc(u8, total_rows * 2 + total_rows * sub_rb);
    defer a.free(flat_scales);
    var prng = std.Random.DefaultPrng.init(0xE1260098);
    for (0..total_rows) |r| {
        const h = f32ToF16Bits(0.005 * @as(f32, @floatFromInt((r % 17) + 1)));
        flat_scales[r * 2] = @intCast(h & 0xFF);
        flat_scales[r * 2 + 1] = @intCast(h >> 8);
        flat_scales[total_rows * 2 + r] = prng.random().int(u8);
    }
    for (0..num_experts) |eid| {
        for (0..erows) |n| {
            for (0..nb) |kb| {
                const n_global = eid * erows + n;
                const s_got = rowU4G128Scale(flat_scales, total_rows, n_global, kb, nb);
                const sup_off = n_global * 2;
                const sup = f16ToF32(@as(u16, flat_scales[sup_off]) | (@as(u16, flat_scales[sup_off + 1]) << 8));
                const by = flat_scales[total_rows * 2 + n_global * sub_rb + (kb >> 1)];
                const nib: u8 = if ((kb & 1) != 0) (by >> 4) else (by & 0x0F);
                const s_ref = sup * (@as(f32, @floatFromInt(nib + 1)) * 0.0625);
                try std.testing.expectEqual(@as(u32, @bitCast(s_ref)), @as(u32, @bitCast(s_got)));
            }
        }
    }

    // 5. BF16 router matrix layout equivalence: [K, N] (Ergo-bf16) vs [N, K] transposed.
    const K_dim: usize = 64;
    const N_dim: usize = 16;
    var w_kn: [K_dim * N_dim]u16 = undefined;
    var w_nk: [N_dim * K_dim]u16 = undefined;
    var x: [K_dim]f32 = undefined;
    for (&x) |*v| v.* = (@as(f32, @floatFromInt(prng.random().uintLessThan(u16, 1000))) - 500.0) * 0.002;
    for (0..K_dim) |k| {
        for (0..N_dim) |n| {
            const raw: f32 = (@as(f32, @floatFromInt(prng.random().uintLessThan(u16, 200))) - 100.0) * 0.01;
            const bits: u32 = @bitCast(raw);
            const b16: u16 = @intCast(bits >> 16);
            w_kn[k * N_dim + n] = b16;
            w_nk[n * K_dim + k] = b16;
        }
    }
    for (0..N_dim) |n| {
        var s_kn: f32 = 0.0;
        var s_nk: f32 = 0.0;
        for (0..K_dim) |k| {
            const wf_kn: f32 = @bitCast(@as(u32, w_kn[k * N_dim + n]) << 16);
            const wf_nk: f32 = @bitCast(@as(u32, w_nk[n * K_dim + k]) << 16);
            s_kn += x[k] * wf_kn;
            s_nk += x[k] * wf_nk;
        }
        try std.testing.expectEqual(@as(u32, @bitCast(s_kn)), @as(u32, @bitCast(s_nk)));
    }
}
