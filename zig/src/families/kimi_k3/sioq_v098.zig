//! Canonical multi-shard `SIOQ0001 v0.9.8` + `HI6_LUT64` + `POP25 k=1` zero-copy Metal 4.1 loader
//! for both `kimi_k3` (no DSA `indexer.*`) and `kimi_k31` (with DSA `indexer.*`).
//!
//! Matches `Kimi-K3-SiOQ-1.1bpw-nax` (`model-00000..00025.sioq`, `layout_abi=1/nax`, 16 KiB aligned):
//!   - `moe_pop25`: `SIOQ_TIER_TRELLIS_I8 (6)` + `SIOQ_CB_POP25 (8)`, `rate_q4=4` (`k=1`, 4 uint32/block),
//!     `state_bits=12`, `SIOQ_SCALE_TILE128_FP16 (1)` (also accepts `16`/`17`), `ROT_H128`, `I8_BLK128`.
//!   - `hi6_lut64`: `SIOQ_TIER_HI6 (23)` + `SIOQ_SCALE_HI6_LUT64_G128 (22)` (`lut64[64] != 0x80` + G128 fp16).
//!   - `hi6`:       `SIOQ_TIER_HI6 (23)` + `SIOQ_SCALE_HI_G128_F16 (12)` (G128 fp16).
//!   - `bf16`/`fp32`: lossless zero-copy `NATIVE_BF16 (0)` / `NATIVE_FP32 (2)`.
const std = @import("std");
const mtl = @import("metal");
const st = @import("safetensors");
const sioq = st.sioq_loader;
const config = @import("config.zig");
const store = @import("store.zig");

pub const TIER_NATIVE_BF16: u32 = @backingInt(sioq.Tier.native_bf16);
pub const TIER_NATIVE_FP16: u32 = @backingInt(sioq.Tier.native_fp16);
pub const TIER_NATIVE_FP32: u32 = @backingInt(sioq.Tier.native_fp32);
pub const TIER_TRELLIS_I8: u32 = @backingInt(sioq.Tier.trellis_i8);
pub const TIER_HI6: u32 = @backingInt(sioq.Tier.hi6);

pub const CB_POP25: u32 = @backingInt(sioq.Codebook.pop25);
pub const ACT_I8_BLK128: u32 = @backingInt(sioq.ActMode.i8_blk128);
pub const ROT_H128: u32 = 1;

pub const SCALE_TILE128_FP16: u32 = @backingInt(sioq.ScaleMode.tile128_fp16);
pub const SCALE_HI_G128_F16: u32 = @backingInt(sioq.ScaleMode.hi_g128_f16);
pub const SCALE_TRELLIS_G128_F16: u32 = @backingInt(sioq.ScaleMode.trellis_g128_f16);
pub const SCALE_TRELLIS_ROW_U4_G128: u32 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128);
pub const SCALE_HI6_LUT64_G128: u32 = @backingInt(sioq.ScaleMode.hi6_lut64_g128);

/// `SioqExpertSlot.tier` tag for canonical v0.9.8 `POP25 k=1` (`rate_q4=4`, `state_bits=12`, stripe32).
pub const SLOT_TIER_POP25_K1_V098: u32 = 6;

pub const POP25_K1_RATE_Q4: u16 = 4;
pub const POP25_K1_STATE_BITS: u16 = 12;

/// Canonical known optional AUX subtypes tolerated during container open.
const KNOWN_AUX_MASK: u32 =
    (@as(u32, 1) << @backingInt(sioq.AuxSubtype.draft_vocab_map)) |
    (@as(u32, 1) << @backingInt(sioq.AuxSubtype.ple_table)) |
    (@as(u32, 1) << @backingInt(sioq.AuxSubtype.expert_sensitivity)) |
    (@as(u32, 1) << @backingInt(sioq.AuxSubtype.kv_channel_mean));

pub const indexer_parts = [_][]const u8{
    "wq_b.weight",
    "wk.weight",
    "k_norm.weight",
    "k_norm.bias",
    "weights_proj.weight",
};

/// Map HF-prefixed or raw SiOQ tensor names onto Kimi's short internal names.
pub fn shortName(name: []const u8) []const u8 {
    for ([_][]const u8{ "language_model.model.", "language_model.", "model." }) |prefix| {
        if (std.mem.startsWith(u8, name, prefix)) return name[prefix.len..];
    }
    return name;
}

/// Fast check whether `dir/model-00000.sioq` exists and begins with `"SIOQ0001"`.
pub fn isCanonicalSioqDir(io: std.Io, dir: []const u8, a: std.mem.Allocator) bool {
    const p = std.fs.path.join(a, &.{ dir, "model-00000.sioq" }) catch return false;
    defer a.free(p);
    var file = std.Io.Dir.cwd().openFile(io, p, .{}) catch return false;
    defer file.close(io);
    var magic: [8]u8 = undefined;
    const n = file.readPositionalAll(io, &magic, 0) catch return false;
    if (n != 8) return false;
    return std.mem.eql(u8, &magic, "SIOQ0001");
}

/// Exact packed data byte count for one `[rows, cols]` `POP25 k=1` (`rate_q4=4`) matrix.
pub fn pop25K1DataBytes(rows: u32, cols: u32) !u64 {
    if (rows == 0 or cols == 0 or (rows & 127) != 0 or (cols & 127) != 0) return error.InvalidArg;
    const sg_rows: u64 = @as(u64, rows >> 5);
    const nb: u64 = @as(u64, cols >> 7);
    const grp_b: u64 = sioq.ring128GroupBytes(POP25_K1_RATE_Q4); // 512 B per 32x128 super-group
    return sg_rows * nb * grp_b;
}

/// Exact scale byte count for `[rows, cols]` trellis tensor under `scale_mode`.
pub fn trellisScaleBytes(rows: u32, cols: u32, scale_mode: u32) !u64 {
    if (rows == 0 or cols == 0 or (cols & 127) != 0) return error.InvalidArg;
    const nb: u64 = @as(u64, cols >> 7);
    return switch (scale_mode) {
        SCALE_TILE128_FP16 => blk: {
            if ((rows & 127) != 0) return error.InvalidArg;
            break :blk @as(u64, rows >> 7) * nb * 2;
        },
        SCALE_TRELLIS_G128_F16 => @as(u64, rows) * nb * 2,
        SCALE_TRELLIS_ROW_U4_G128 => @as(u64, rows) * 2 + @as(u64, rows) * ((nb + 1) >> 1),
        else => error.Unsupported,
    };
}

/// Per-expert byte strides inside a stacked `[E * N, K]` `POP25 k=1` tensor.
pub fn pop25K1ExpertStrides(N: u32, K: u32, scale_mode: u32) !struct { packed_bytes: u64, scale_bytes: u64 } {
    return .{
        .packed_bytes = try pop25K1DataBytes(N, K),
        .scale_bytes = try trellisScaleBytes(N, K, scale_mode),
    };
}

/// Extra fail-closed validation for `POP25 k=1` (`TILE128_FP16` / `G128_F16` / `ROW_U4_G128`)
/// and `HI6` / `HI6_LUT64` descriptors loaded from `SIOQ0001 v0.9.8`.
pub fn validateV098Desc(d: *const sioq.TensorDesc, scale_bytes_slice: []const u8) !void {
    if (d.tier == TIER_TRELLIS_I8 and d.codebook == CB_POP25) {
        if (d.rate_q4 != POP25_K1_RATE_Q4 or d.state_bits != POP25_K1_STATE_BITS) {
            return error.Unsupported;
        }
        const need_data = try pop25K1DataBytes(d.rows, d.cols);
        const need_sc = try trellisScaleBytes(d.rows, d.cols, d.scale_mode);
        if (d.data_bytes != need_data or d.scale_bytes != need_sc) return error.InvalidArg;
        if (d.scale_mode == SCALE_TILE128_FP16 or d.scale_mode == SCALE_TRELLIS_G128_F16) {
            if (!sioq.scaleBufferIsFinite(.fp16, scale_bytes_slice)) return error.InvalidArg;
        } else if (d.scale_mode == SCALE_TRELLIS_ROW_U4_G128) {
            const sup_len: usize = @intCast(@as(u64, d.rows) * 2);
            if (scale_bytes_slice.len < sup_len) return error.InvalidArg;
            if (!sioq.scaleBufferIsFinite(.fp16, scale_bytes_slice[0..sup_len])) return error.InvalidArg;
        }
    } else if (d.tier == TIER_HI6) {
        if (d.scale_mode == SCALE_HI6_LUT64_G128) {
            if (scale_bytes_slice.len < 64) return error.InvalidArg;
            for (scale_bytes_slice[0..64]) |b| if (b == 0x80) return error.InvalidArg;
            if (!sioq.scaleBufferIsFinite(.fp16, scale_bytes_slice[64..])) return error.InvalidArg;
        } else if (d.scale_mode == SCALE_HI_G128_F16) {
            if (!sioq.scaleBufferIsFinite(.fp16, scale_bytes_slice)) return error.InvalidArg;
        } else {
            return error.Unsupported;
        }
    }
}

/// Enforces `kimi_k3` vs `kimi_k31` DSA `indexer.*` presence contract identically to `shards.zig`.
pub fn checkIndexerCoverage(c: *const config.Config, where: *const std.StringHashMapUnmanaged(u32), a: std.mem.Allocator) !void {
    if (c.dsa == null) return; // kimi_k3: indexer.* is optional/unused
    for (0..c.layers) |li| {
        if (c.kind(@intCast(li)) != .mla) continue;
        for (indexer_parts) |part| {
            const name = try std.fmt.allocPrint(a, "layers.{d}.self_attn.indexer.{s}", .{ li, part });
            if (!where.contains(name)) return error.MissingK31Indexer;
        }
    }
}

pub const SioqV098Shards = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    device: mtl.Device,
    cfg: config.Config,
    loader: sioq.SioqLoader,
    mtl_bufs: []mtl.Buffer,
    where: std.StringHashMapUnmanaged(u32) = .empty,
    total_cold_bytes: u64 = 0,
    has_indexer: bool = false,

    pub fn open(gpa: std.mem.Allocator, _: std.Io, device: mtl.Device, dir: []const u8, c: config.Config) !SioqV098Shards {
        var loader = try sioq.SioqLoader.openWithCapsMinor(
            dir,
            sioq.VERSION_MAJOR_V9,
            sioq.VERSION_MINOR,
            KNOWN_AUX_MASK,
            false,
        );
        errdefer loader.close();

        if (loader.header.layout_abi != @backingInt(sioq.LayoutAbi.apple_nax) and
            loader.header.layout_abi != @backingInt(sioq.LayoutAbi.apple_msimd) and
            loader.header.layout_abi != @backingInt(sioq.LayoutAbi.canonical))
        {
            std.log.warn("kimi_k3 sioq_v098: unexpected layout_abi={d} (expected 1=nax)", .{loader.header.layout_abi});
        }

        // Validate every POP25 k=1 / HI6 / HI6_LUT64 descriptor fail-closed before creating Metal buffers.
        for (loader.descs) |*d| {
            if (d.tier == TIER_TRELLIS_I8 and d.codebook == CB_POP25) {
                const views = try loader.tensorViews(d);
                try validateV098Desc(d, views.scales orelse return error.InvalidArg);
            } else if (d.tier == TIER_HI6) {
                const views = try loader.tensorViews(d);
                try validateV098Desc(d, views.scales orelse return error.InvalidArg);
            }
        }

        const n_shards: usize = loader.shard_count;
        const mtl_bufs = try gpa.alloc(mtl.Buffer, n_shards);
        var made: usize = 0;
        errdefer {
            for (mtl_bufs[0..made]) |b| b.deinit();
            gpa.free(mtl_bufs);
        }
        var total_bytes: u64 = 0;
        for (0..n_shards) |si| {
            const mem = loader.shards[si].?.mem;
            mtl_bufs[si] = try device.bufferNoCopy(
                @constCast(mem.ptr),
                mem.len,
                mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked,
            );
            made += 1;
            total_bytes += mem.len;
        }

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var where: std.StringHashMapUnmanaged(u32) = .empty;
        var has_idx = false;
        for (loader.descs, 0..) |*d, di| {
            const raw = d.nameSlice();
            const sn = shortName(raw);
            if (std.mem.indexOf(u8, sn, ".indexer.") != null) has_idx = true;
            try where.put(a, sn, @intCast(di));
            if (!std.mem.eql(u8, sn, raw)) {
                try where.put(a, raw, @intCast(di));
            }
        }

        try checkIndexerCoverage(&c, &where, a);

        std.log.info(
            "kimi_k3: opened canonical SIOQ0001 v0.{d}.{d} (abi={d}, shards={d}, tensors={d}, {d:.2} GiB zero-copy, mode={s}, indexer={})",
            .{
                loader.header.version_major,
                loader.header.version_minor,
                loader.header.layout_abi,
                loader.shard_count,
                loader.descs.len,
                @as(f64, @floatFromInt(total_bytes)) / @as(f64, 1 << 30),
                if (c.dsa != null) "kimi_k31" else "kimi_k3",
                has_idx,
            },
        );

        return .{
            .gpa = gpa,
            .arena = arena,
            .device = device,
            .cfg = c,
            .loader = loader,
            .mtl_bufs = mtl_bufs,
            .where = where,
            .total_cold_bytes = total_bytes,
            .has_indexer = has_idx,
        };
    }

    pub fn source(s: *SioqV098Shards) store.Source {
        return .{ .ptr = s, .getFn = getFn };
    }

    fn metaFromDesc(d: *const sioq.TensorDesc) store.SioqMeta {
        return .{
            .tier = d.tier,
            .scale_mode = d.scale_mode,
            .act_mode = d.act_mode,
            .rotation = d.rotation,
            .codebook = d.codebook,
            .rate_q4 = d.rate_q4,
            .state_bits = d.state_bits,
            .rows = d.rows,
            .cols = d.cols,
            .num_experts = d.num_experts,
            .rot_seed_left = d.rot_seed_left,
            .rot_seed_right = d.rot_seed_right,
        };
    }

    fn findDesc(s: *SioqV098Shards, name: []const u8) ?*const sioq.TensorDesc {
        const sn = shortName(name);
        if (s.where.get(sn)) |di| return &s.loader.descs[di];
        if (s.where.get(name)) |di| return &s.loader.descs[di];
        return null;
    }

    fn getFn(ptr: *anyopaque, name: []const u8, dtype: store.DType, shape: []const u32) anyerror!store.Tensor {
        const s: *SioqV098Shards = @ptrCast(@alignCast(ptr));
        const d = s.findDesc(name) orelse {
            return error.MissingTensor;
        };
        const buf = s.mtl_bufs[d.shard_index];
        const data_off: usize = @intCast(d.data_offset);

        // Quantized SiOQ tiers: HI6 (12), HI6_LUT64 (22), and TRELLIS_I8 POP25 k=1 (6)
        if (d.tier == TIER_HI6 or d.tier == TIER_TRELLIS_I8) {
            if (shape.len == 2 and (d.rows != shape[0] or d.cols != shape[1])) {
                std.log.err("sioq_v098 tensor {s} is [{d}, {d}], expected {any}", .{ name, d.rows, d.cols, shape });
                return error.TensorShape;
            }
            const scale_off: usize = @intCast(d.scale_offset);
            return .{
                .ref = .{ .buf = buf, .off = data_off },
                .dtype = .u8,
                .shape = .{ d.rows, d.cols, 1 },
                .rank = 2,
                .scale_ref = .{ .buf = buf, .off = scale_off },
                .pre_interleaved = true,
                .sioq = metaFromDesc(d),
            };
        }

        // Lossless native tensors (BF16 / FP16 / FP32)
        const dt: store.DType = switch (d.tier) {
            TIER_NATIVE_BF16 => .bf16,
            TIER_NATIVE_FP16 => .f16,
            TIER_NATIVE_FP32 => .f32,
            else => return error.UnsupportedDType,
        };
        if (dt != dtype) {
            std.log.err("sioq_v098 tensor {s} dtype is {s}, expected {s}", .{ name, @tagName(dt), @tagName(dtype) });
            return error.TensorShape;
        }
        var t_shape: [3]u32 = .{ 1, 1, 1 };
        var t_rank: u8 = 1;
        if (shape.len == 1) {
            const want: u64 = shape[0];
            const got: u64 = @as(u64, d.rows) * @as(u64, if (d.cols == 0) 1 else d.cols);
            if (got != want) return error.TensorShape;
            t_shape[0] = shape[0];
            t_rank = 1;
        } else if (shape.len == 2) {
            if (d.rows != shape[0] or d.cols != shape[1]) return error.TensorShape;
            t_shape = .{ d.rows, d.cols, 1 };
            t_rank = 2;
        } else if (shape.len == 3) {
            const total: u64 = @as(u64, shape[0]) * @as(u64, shape[1]) * @as(u64, shape[2]);
            if (total * dt.size() != d.data_bytes) return error.TensorShape;
            t_shape = .{ shape[0], shape[1], shape[2] };
            t_rank = 3;
        } else if (shape.len == 0) {
            t_shape[0] = d.rows;
            t_shape[1] = if (d.cols == 0) 1 else d.cols;
            t_rank = 1;
        }
        return .{
            .ref = .{ .buf = buf, .off = data_off },
            .dtype = dt,
            .shape = t_shape,
            .rank = t_rank,
        };
    }

    pub fn buffers(s: *const SioqV098Shards, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try out.appendSlice(gpa, s.mtl_bufs);
    }

    pub fn deinit(s: *SioqV098Shards) void {
        for (s.mtl_bufs) |b| b.deinit();
        s.gpa.free(s.mtl_bufs);
        s.loader.close();
        s.arena.deinit();
    }
};

// ============================================================================
// Host unit tests (no GPU required)
// ============================================================================

test "sioq_v098 shortName strips HF prefixes cleanly" {
    try std.testing.expectEqualStrings("layers.0.self_attn.q_proj.weight", shortName("language_model.model.layers.0.self_attn.q_proj.weight"));
    try std.testing.expectEqualStrings("lm_head.weight", shortName("language_model.lm_head.weight"));
    try std.testing.expectEqualStrings("layers.3.block_sparse_moe.experts.w1", shortName("model.layers.3.block_sparse_moe.experts.w1"));
    try std.testing.expectEqualStrings("layers.3.block_sparse_moe.experts.w1", shortName("layers.3.block_sparse_moe.experts.w1"));
}

test "sioq_v098 POP25 k=1 exact byte math matches Kimi-K3-SiOQ-1.1bpw-nax" {
    const E: u32 = 896;
    const inter: u32 = 3072;
    const latent: u32 = 3584;
    const w1 = try pop25K1ExpertStrides(inter, latent, SCALE_TILE128_FP16);
    const w2 = try pop25K1ExpertStrides(latent, inter, SCALE_TILE128_FP16);
    try std.testing.expectEqual(@as(u64, inter * (latent / 8)), w1.packed_bytes);
    try std.testing.expectEqual(@as(u64, (inter / 128) * (latent / 128) * 2), w1.scale_bytes);
    try std.testing.expectEqual(@as(u64, latent * (inter / 8)), w2.packed_bytes);
    try std.testing.expectEqual(@as(u64, (latent / 128) * (inter / 128) * 2), w2.scale_bytes);
    const per_layer_data = @as(u64, E) * (w1.packed_bytes * 2 + w2.packed_bytes);
    const per_layer_sc = @as(u64, E) * (w1.scale_bytes * 2 + w2.scale_bytes);
    try std.testing.expectEqual(@as(u64, 3_699_376_128), per_layer_data);
    try std.testing.expectEqual(@as(u64, 3_612_672), per_layer_sc);
    // Exact match to KIMI_K31_V098_REPACK_REPORT.md: 92 * (data + scales) == 340,674,969,600 B!
    try std.testing.expectEqual(@as(u64, 340_674_969_600), @as(u64, 92) * (per_layer_data + per_layer_sc));
}

test "sioq_v098 validateV098Desc rejects bad rate_q4, NaN TILE128 scale, and 0x80 HI6_LUT64" {
    var d = std.mem.zeroes(sioq.TensorDesc);
    d.tier = TIER_TRELLIS_I8;
    d.codebook = CB_POP25;
    d.rate_q4 = POP25_K1_RATE_Q4;
    d.state_bits = POP25_K1_STATE_BITS;
    d.scale_mode = SCALE_TILE128_FP16;
    d.rows = 128;
    d.cols = 128;
    d.data_bytes = try pop25K1DataBytes(128, 128);
    d.scale_bytes = 2;
    const good_sc = [_]u8{ 0x00, 0x3C }; // 1.0 in f16
    try validateV098Desc(&d, &good_sc);
    const nan_sc = [_]u8{ 0x01, 0x7E }; // NaN in f16
    try std.testing.expectError(error.InvalidArg, validateV098Desc(&d, &nan_sc));
    d.rate_q4 = 8;
    try std.testing.expectError(error.Unsupported, validateV098Desc(&d, &good_sc));

    var h = std.mem.zeroes(sioq.TensorDesc);
    h.tier = TIER_HI6;
    h.scale_mode = SCALE_HI6_LUT64_G128;
    var lut_sc: [66]u8 = @splat(0x01);
    lut_sc[64] = 0x00;
    lut_sc[65] = 0x3C;
    try validateV098Desc(&h, &lut_sc);
    lut_sc[3] = 0x80; // forbidden -128 sentinel
    try std.testing.expectError(error.InvalidArg, validateV098Desc(&h, &lut_sc));
}

test "sioq_v098 checkIndexerCoverage distinguishes kimi_k3 vs kimi_k31" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var where: std.StringHashMapUnmanaged(u32) = .empty;

    const k3 = config.Config{}; // dsa == null
    try checkIndexerCoverage(&k3, &where, a);

    const k31 = try config.parse(a, @embedFile("fixtures/k31-config.json"));
    try std.testing.expectError(error.MissingK31Indexer, checkIndexerCoverage(&k31, &where, a));

    for (0..k31.layers) |li| {
        if (k31.kind(@intCast(li)) != .mla) continue;
        for (indexer_parts) |part| {
            const name = try std.fmt.allocPrint(a, "layers.{d}.self_attn.indexer.{s}", .{ li, part });
            try where.put(a, name, 0);
        }
    }
    try checkIndexerCoverage(&k31, &where, a);
}
