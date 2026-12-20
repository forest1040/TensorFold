//! Muse-Glimmer-1.5 50L Vision Tower, Projector, and Span Injection for HIP (gfx1151 / portable AMD HIP).
//! Reuses `vision_config.zig` and `media.zig` directly and executes BF16 GEMMs via `hip.blas.Blas` (rocBLAS).
const std = @import("std");
const core = @import("core");
const hip = @import("hip");
const kernels = @import("hip_kernels.zig");
const sioq_mod = @import("hip_sioq.zig");
pub const VisionConfig = @import("vision_config.zig").VisionConfig;
pub const media = @import("media.zig");

const DeviceBuffer = hip.DeviceBuffer;

/// Visual embedding span pointing into a contiguous BF16 encoded-rows device buffer.
pub const VisSpan = struct {
    pos: u32,
    count: u32,
    src_row: u32,
};

/// Intersection of one visual span with a text prefill chunk `[chunk_pos, chunk_pos + chunk_rows)`.
pub const Overlap = struct {
    count: u32,
    src_row: u32,
    dst_row: u32,
};

/// Returns the row copy parameters if `sp` overlaps `[chunk_pos, chunk_pos + chunk_rows)`.
pub fn spanOverlap(sp: VisSpan, chunk_pos: u32, chunk_rows: u32) ?Overlap {
    if (sp.count == 0 or chunk_rows == 0) return null;
    const sp_end = std.math.add(u32, sp.pos, sp.count) catch return null;
    const chunk_end = std.math.add(u32, chunk_pos, chunk_rows) catch return null;
    const ov_start = @max(chunk_pos, sp.pos);
    const ov_end = @min(chunk_end, sp_end);
    if (ov_start >= ov_end) return null;
    return .{
        .count = ov_end - ov_start,
        .src_row = sp.src_row + (ov_start - sp.pos),
        .dst_row = ov_start - chunk_pos,
    };
}

/// Exact number of vision tensors required: 6 stem/norm + 16*L + 2 adapter + 1 projection (809 for 50L).
pub fn expectedVisionTensorCount(cfg: *const VisionConfig) usize {
    return 6 + 16 * @as(usize, cfg.num_hidden_layers) + 2 + 1;
}

/// Exact NATIVE_BF16 byte size of all vision tower, adapter, and projection weights (3,843,691,520 B for 50L).
pub fn visionWeightBytes(cfg: *const VisionConfig) !u64 {
    const d: u64 = cfg.hidden_size;
    const f: u64 = cfg.intermediate_size;
    const k_p: u64 = cfg.patchInputDim();
    const n_pos: u64 = try std.math.mul(u64, cfg.pos_emb_height, cfg.pos_emb_width);
    const p: u64 = cfg.projector_hidden_size;
    const out_h: u64 = cfg.out_hidden_size;
    const h_txt: u64 = cfg.text_hidden_size;

    const stem = try std.math.add(
        u64,
        try std.math.add(u64, try std.math.mul(u64, d, k_p), try std.math.mul(u64, n_pos, d)),
        try std.math.mul(u64, 4, d),
    );
    const per_layer_w = try std.math.add(
        u64,
        try std.math.mul(u64, 4, try std.math.mul(u64, d, d)),
        try std.math.mul(u64, 2, try std.math.mul(u64, f, d)),
    );
    const per_layer_b = try std.math.add(u64, try std.math.mul(u64, 9, d), f);
    const per_layer = try std.math.add(u64, per_layer_w, per_layer_b);
    const layers_total = try std.math.mul(u64, per_layer, cfg.num_hidden_layers);
    const adapter = try std.math.add(
        u64,
        try std.math.mul(u64, p, out_h),
        try std.math.mul(u64, p, p),
    );
    const proj = try std.math.mul(u64, h_txt, p);
    const total_params = try std.math.add(
        u64,
        try std.math.add(u64, stem, layers_total),
        try std.math.add(u64, adapter, proj),
    );
    return std.math.mul(u64, total_params, 2);
}

/// Validate that `cfg` matches the Muse-Glimmer HIP vision kernel contracts.
pub fn validateConfig(cfg: *const VisionConfig) !void {
    if (cfg.num_hidden_layers == 0 or cfg.num_hidden_layers > @import("vision_config.zig").max_vision_layers) {
        return error.InvalidConfig;
    }
    if (cfg.num_attention_heads == 0 or cfg.hidden_size != cfg.num_attention_heads * 96) {
        return error.UnsupportedVisionHeadDim;
    }
    if (cfg.merge_size != 2 or cfg.out_hidden_size != cfg.hidden_size * 4) {
        return error.InvalidConfig;
    }
    if (cfg.patch_size == 0 or cfg.patch_temporal == 0 or cfg.pos_emb_height == 0 or cfg.pos_emb_width == 0) {
        return error.InvalidConfig;
    }
    if (cfg.intermediate_size == 0 or cfg.projector_hidden_size == 0 or cfg.text_hidden_size == 0) {
        return error.InvalidConfig;
    }
    if ((cfg.hidden_size & 3) != 0 or (cfg.text_hidden_size & 3) != 0) {
        return error.InvalidConfig;
    }
    const pf = cfg.videoPoolFactor();
    if (pf == 0 or pf * pf != cfg.video_compression_ratio) return error.InvalidConfig;
    if (!(cfg.layer_norm_eps > 0.0 and std.math.isFinite(cfg.layer_norm_eps))) return error.InvalidConfig;
    if (!(cfg.perception_norm_eps > 0.0 and std.math.isFinite(cfg.perception_norm_eps))) return error.InvalidConfig;
    if (!(cfg.rope_theta > 0.0 and std.math.isFinite(cfg.rope_theta))) return error.InvalidConfig;
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Build 32x32 sparse window permutation, inverse permutation, and per-row window bounds `[start, end)`.
pub fn buildWindowPermAndBounds(
    cfg: *const VisionConfig,
    gh: u32,
    gw: u32,
    perm: []u32,
    inv_perm: []u32,
    bounds: [][2]u32,
) void {
    const win_h = cfg.pos_emb_height;
    const win_w = cfg.pos_emb_width;
    var idx: u32 = 0;
    var wr: u32 = 0;
    while (wr < gh) : (wr += win_h) {
        const r_end = @min(wr + win_h, gh);
        var wc: u32 = 0;
        while (wc < gw) : (wc += win_w) {
            const c_end = @min(wc + win_w, gw);
            const seg_start = idx;
            for (wr..r_end) |r| {
                for (wc..c_end) |c| {
                    const orig: u32 = @intCast(r * gw + c);
                    perm[idx] = orig;
                    inv_perm[orig] = idx;
                    idx += 1;
                }
            }
            const seg_end = idx;
            for (seg_start..seg_end) |k| {
                bounds[k] = .{ seg_start, seg_end };
            }
        }
    }
}

/// Build 2D RoPE cos/sin tables in window-permuted order (1-indexed w, h -> 48 freqs for head_dim=96).
pub fn buildRope2dTables(
    cfg: *const VisionConfig,
    gw: u32,
    perm: []const u32,
    cos_dst: []f32,
    sin_dst: []f32,
) void {
    const half_d: usize = cfg.headDim() / 2; // 48
    const quarter_d: usize = half_d / 2; // 24
    var inv_freq: [24]f64 = undefined;
    const theta: f64 = @floatCast(cfg.rope_theta);
    for (0..quarter_d) |j| {
        const exp = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half_d));
        inv_freq[j] = 1.0 / std.math.pow(f64, theta, exp);
    }
    for (perm, 0..) |orig, p| {
        const h_id: f64 = @floatFromInt((orig / gw) + 1);
        const w_id: f64 = @floatFromInt((orig % gw) + 1);
        const base = p * half_d;
        for (0..quarter_d) |j| {
            const aw = w_id * inv_freq[j];
            cos_dst[base + j] = @floatCast(@cos(aw));
            sin_dst[base + j] = @floatCast(@sin(aw));
            const ah = h_id * inv_freq[j];
            cos_dst[base + quarter_d + j] = @floatCast(@cos(ah));
            sin_dst[base + quarter_d + j] = @floatCast(@sin(ah));
        }
    }
}

/// Loaded HIP function handles for `muse_glimmer_vision` (`zig/kernels/hip/muse_glimmer/vision.hip`).
pub const VisionOps = struct {
    mod: hip.Module,
    patch_embed: hip.Function,
    layer_norm: hip.Function,
    rms_norm_weightless: hip.Function,
    add_bias: hip.Function,
    bias_gelu: hip.Function,
    gelu: hip.Function,
    bias_res_add: hip.Function,
    permute: hip.Function,
    rope2d: hip.Function,
    attn: hip.Function,
    video_pool: hip.Function,
    pixel_shuffle: hip.Function,
    embed_override: hip.Function,

    pub fn load(r: *const hip.Runtime) !VisionOps {
        const img = hip.kernels.images[@intFromEnum(hip.kernels.Group.muse_glimmer_vision)];
        return loadImage(r, img);
    }

    pub fn loadImage(r: *const hip.Runtime, vision_image: []const u8) !VisionOps {
        var mod = try hip.Module.load(r, vision_image);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .patch_embed = try mod.function("tf_mg_vis_patch_embed"),
            .layer_norm = try mod.function("tf_mg_vis_layer_norm"),
            .rms_norm_weightless = try mod.function("tf_mg_vis_rms_norm_weightless"),
            .add_bias = try mod.function("tf_mg_vis_add_bias"),
            .bias_gelu = try mod.function("tf_mg_vis_bias_gelu"),
            .gelu = try mod.function("tf_mg_vis_gelu"),
            .bias_res_add = try mod.function("tf_mg_vis_bias_res_add"),
            .permute = try mod.function("tf_mg_vis_permute"),
            .rope2d = try mod.function("tf_mg_vis_rope2d"),
            .attn = try mod.function("tf_mg_vis_attn"),
            .video_pool = try mod.function("tf_mg_vis_video_pool"),
            .pixel_shuffle = try mod.function("tf_mg_vis_pixel_shuffle"),
            .embed_override = try mod.function("tf_mg_embed_override"),
        };
    }

    pub fn unload(o: *VisionOps) void {
        o.mod.unload();
        o.* = undefined;
    }

    fn launchElem2d(func: hip.Function, s: hip.Stream, x_elems: u32, rows: u32, a: *hip.launch.Args) !void {
        if (x_elems == 0 or rows == 0) return;
        const bx = kernels.vis_elem_bx;
        const by = kernels.vis_elem_by;
        try hip.launch.launch(
            func,
            .{ .grid = .{ .x = ceilDiv(x_elems, bx), .y = ceilDiv(rows, by) }, .block = .{ .x = bx, .y = by } },
            s,
            a,
        );
    }

    pub fn launchPatchEmbed(
        o: *const VisionOps,
        s: hip.Stream,
        pixels: u64,
        patch_w: u64,
        pos_emb: u64,
        out: u64,
        n_patches: u32,
        k_patch: u32,
        d_model: u32,
        gh: u32,
        gw: u32,
        pos_h: u32,
        pos_w: u32,
        use_ij: bool,
    ) !void {
        if (n_patches == 0 or d_model == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(pixels);
        try a.add(patch_w);
        try a.add(pos_emb);
        try a.add(out);
        try a.add(n_patches);
        try a.add(k_patch);
        try a.add(d_model);
        try a.add(gh);
        try a.add(gw);
        try a.add(pos_h);
        try a.add(pos_w);
        try a.add(@as(u32, if (use_ij) 1 else 0));
        try hip.launch.launch(
            o.patch_embed,
            .{ .grid = .{ .x = ceilDiv(d_model, 4), .y = n_patches }, .block = .{ .x = kernels.vis_patch_threads } },
            s,
            &a,
        );
    }

    pub fn launchLayerNorm(o: *const VisionOps, s: hip.Stream, x: u64, w: u64, b: u64, y: u64, rows: u32, d_model: u32, eps: f32) !void {
        if (rows == 0 or d_model == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(b);
        try a.add(y);
        try a.add(rows);
        try a.add(d_model);
        try a.add(eps);
        try hip.launch.launch(o.layer_norm, .{ .grid = .{ .x = rows }, .block = .{ .x = kernels.vis_norm_threads } }, s, &a);
    }

    pub fn launchRmsNormWeightless(o: *const VisionOps, s: hip.Stream, x: u64, y: u64, rows: u32, d_model: u32, eps: f32) !void {
        if (rows == 0 or d_model == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(x);
        try a.add(y);
        try a.add(rows);
        try a.add(d_model);
        try a.add(eps);
        try hip.launch.launch(o.rms_norm_weightless, .{ .grid = .{ .x = rows }, .block = .{ .x = kernels.vis_norm_threads } }, s, &a);
    }

    pub fn launchAddBias(o: *const VisionOps, s: hip.Stream, y: u64, b: u64, rows: u32, d_model: u32) !void {
        var a: hip.launch.Args = .{};
        try a.add(y);
        try a.add(b);
        try a.add(rows);
        try a.add(d_model);
        try launchElem2d(o.add_bias, s, d_model, rows, &a);
    }

    pub fn launchBiasGelu(o: *const VisionOps, s: hip.Stream, y: u64, b: u64, rows: u32, d_model: u32) !void {
        var a: hip.launch.Args = .{};
        try a.add(y);
        try a.add(b);
        try a.add(rows);
        try a.add(d_model);
        try launchElem2d(o.bias_gelu, s, d_model, rows, &a);
    }

    pub fn launchGelu(o: *const VisionOps, s: hip.Stream, y: u64, rows: u32, d_model: u32) !void {
        var a: hip.launch.Args = .{};
        try a.add(y);
        try a.add(rows);
        try a.add(d_model);
        try launchElem2d(o.gelu, s, d_model, rows, &a);
    }

    pub fn launchBiasResAdd(o: *const VisionOps, s: hip.Stream, res: u64, upd: u64, b: u64, rows: u32, d_model: u32) !void {
        var a: hip.launch.Args = .{};
        try a.add(res);
        try a.add(upd);
        try a.add(b);
        try a.add(rows);
        try a.add(d_model);
        try launchElem2d(o.bias_res_add, s, d_model, rows, &a);
    }

    pub fn launchPermute(o: *const VisionOps, s: hip.Stream, src: u64, dst: u64, perm: u64, rows: u32, d_model: u32) !void {
        var a: hip.launch.Args = .{};
        try a.add(src);
        try a.add(dst);
        try a.add(perm);
        try a.add(rows);
        try a.add(d_model);
        try launchElem2d(o.permute, s, d_model >> 2, rows, &a);
    }

    pub fn launchRope2d(
        o: *const VisionOps,
        s: hip.Stream,
        q: u64,
        k: u64,
        cos_tbl: u64,
        sin_tbl: u64,
        rows: u32,
        n_heads: u32,
        head_dim: u32,
        half_dim: u32,
    ) !void {
        var a: hip.launch.Args = .{};
        try a.add(q);
        try a.add(k);
        try a.add(cos_tbl);
        try a.add(sin_tbl);
        try a.add(rows);
        try a.add(n_heads);
        try a.add(head_dim);
        try a.add(half_dim);
        try launchElem2d(o.rope2d, s, n_heads * half_dim, rows, &a);
    }

    pub fn launchAttn(
        o: *const VisionOps,
        s: hip.Stream,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        seg_bounds: u64,
        rows: u32,
        n_heads: u32,
        head_dim: u32,
        full_attn: bool,
        sm_scale: f32,
    ) !void {
        if (rows == 0 or n_heads == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(q);
        try a.add(k);
        try a.add(v);
        try a.add(out);
        try a.add(seg_bounds);
        try a.add(rows);
        try a.add(n_heads);
        try a.add(head_dim);
        try a.add(@as(u32, if (full_attn) 1 else 0));
        try a.add(sm_scale);
        try hip.launch.launch(
            o.attn,
            .{ .grid = .{ .x = n_heads, .y = ceilDiv(rows, 4) }, .block = .{ .x = kernels.vis_attn_threads } },
            s,
            &a,
        );
    }

    pub fn launchVideoPool(o: *const VisionOps, s: hip.Stream, src: u64, dst: u64, gh: u32, gw: u32, d_model: u32) !void {
        const out_rows = (gh >> 1) * (gw >> 1);
        var a: hip.launch.Args = .{};
        try a.add(src);
        try a.add(dst);
        try a.add(gh);
        try a.add(gw);
        try a.add(d_model);
        try launchElem2d(o.video_pool, s, d_model, out_rows, &a);
    }

    pub fn launchPixelShuffle(o: *const VisionOps, s: hip.Stream, src: u64, dst: u64, gh: u32, gw: u32, d_model: u32) !void {
        const out_rows = (gh >> 1) * (gw >> 1);
        var a: hip.launch.Args = .{};
        try a.add(src);
        try a.add(dst);
        try a.add(gh);
        try a.add(gw);
        try a.add(d_model);
        try launchElem2d(o.pixel_shuffle, s, d_model, out_rows, &a);
    }

    pub fn launchEmbedOverride(
        o: *const VisionOps,
        s: hip.Stream,
        src_bf16: u64,
        dst_f32: u64,
        count: u32,
        d_model: u32,
        src_row: u32,
        dst_row: u32,
    ) !void {
        var a: hip.launch.Args = .{};
        try a.add(src_bf16);
        try a.add(dst_f32);
        try a.add(count);
        try a.add(d_model);
        try a.add(src_row);
        try a.add(dst_row);
        try launchElem2d(o.embed_override, s, d_model, count, &a);
    }
};

/// Inject all visual spans overlapping `[chunk_pos, chunk_pos + chunk_rows)` into FP32 `residual_f32`.
/// Returns the number of overlapping spans injected.
pub fn injectSpans(
    ops: *const VisionOps,
    s: hip.Stream,
    rows_bf16: u64,
    spans: []const VisSpan,
    chunk_pos: u32,
    chunk_rows: u32,
    hidden: u32,
    residual_f32: u64,
) !usize {
    var injected: usize = 0;
    for (spans) |sp| {
        if (spanOverlap(sp, chunk_pos, chunk_rows)) |ov| {
            try ops.launchEmbedOverride(s, rows_bf16, residual_f32, ov.count, hidden, ov.src_row, ov.dst_row);
            injected += 1;
        }
    }
    return injected;
}

pub const LayerWeights = struct {
    norm1_w: u64 = 0,
    norm1_b: u64 = 0,
    q_w: u64 = 0,
    q_b: u64 = 0,
    k_w: u64 = 0,
    k_b: u64 = 0,
    v_w: u64 = 0,
    v_b: u64 = 0,
    proj_w: u64 = 0,
    proj_b: u64 = 0,
    norm2_w: u64 = 0,
    norm2_b: u64 = 0,
    fc1_w: u64 = 0,
    fc1_b: u64 = 0,
    fc2_w: u64 = 0,
    fc2_b: u64 = 0,
};

pub const VisionWeights = struct {
    patch_w: u64 = 0,
    pos_emb: u64 = 0,
    ln_pre_w: u64 = 0,
    ln_pre_b: u64 = 0,
    ln_post_w: u64 = 0,
    ln_post_b: u64 = 0,
    layers: []LayerWeights = &.{},
    adapter_fc1_w: u64 = 0,
    adapter_fc2_w: u64 = 0,
    proj_w: u64 = 0,
    loaded_tensors: usize = 0,
    device_bytes: u64 = 0,
    owned: std.ArrayList(DeviceBuffer) = .empty,

    fn requireSioqBf16(sp: *const sioq_mod.StagedPack, name: []const u8, want_rows: u32, want_cols: u32) !u64 {
        const t = sp.lookup(name) orelse return error.MissingTensor;
        if (t.kind != .native_bf16) return error.UnsupportedSioqTier;
        if (t.rows != want_rows or (want_cols > 1 and t.cols != want_cols)) return error.InvalidShape;
        return t.data_ptr;
    }

    /// Resolve all 809 NATIVE_BF16 vision tensors from an already-staged `hip_sioq.StagedPack`.
    pub fn loadFromSioq(gpa: std.mem.Allocator, sp: *const sioq_mod.StagedPack, cfg: *const VisionConfig) !VisionWeights {
        try validateConfig(cfg);
        const d: u32 = cfg.hidden_size;
        const f: u32 = cfg.intermediate_size;
        const k_p: u32 = cfg.patchInputDim();
        const n_pos: u32 = cfg.pos_emb_height * cfg.pos_emb_width;
        const p: u32 = cfg.projector_hidden_size;
        const out_h: u32 = cfg.out_hidden_size;
        const h_txt: u32 = cfg.text_hidden_size;

        const layers = try gpa.alloc(LayerWeights, cfg.num_hidden_layers);
        errdefer gpa.free(layers);

        var count: usize = 0;
        var pbuf: [160]u8 = undefined;
        var nbuf: [192]u8 = undefined;
        for (layers, 0..) |*l, i| {
            const pfx = std.fmt.bufPrint(&pbuf, "model.vision_tower.layers.{d}", .{i}) catch unreachable;
            l.* = .{
                .norm1_w = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.norm1.weight", .{pfx}) catch unreachable, d, 1),
                .norm1_b = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.norm1.bias", .{pfx}) catch unreachable, d, 1),
                .q_w = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.attn.q_proj.weight", .{pfx}) catch unreachable, d, d),
                .q_b = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.attn.q_proj.bias", .{pfx}) catch unreachable, d, 1),
                .k_w = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.attn.k_proj.weight", .{pfx}) catch unreachable, d, d),
                .k_b = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.attn.k_proj.bias", .{pfx}) catch unreachable, d, 1),
                .v_w = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.attn.v_proj.weight", .{pfx}) catch unreachable, d, d),
                .v_b = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.attn.v_proj.bias", .{pfx}) catch unreachable, d, 1),
                .proj_w = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.attn.proj.weight", .{pfx}) catch unreachable, d, d),
                .proj_b = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.attn.proj.bias", .{pfx}) catch unreachable, d, 1),
                .norm2_w = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.norm2.weight", .{pfx}) catch unreachable, d, 1),
                .norm2_b = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.norm2.bias", .{pfx}) catch unreachable, d, 1),
                .fc1_w = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.mlp.fc1.weight", .{pfx}) catch unreachable, f, d),
                .fc1_b = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.mlp.fc1.bias", .{pfx}) catch unreachable, f, 1),
                .fc2_w = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.mlp.fc2.weight", .{pfx}) catch unreachable, d, f),
                .fc2_b = try requireSioqBf16(sp, std.fmt.bufPrint(&nbuf, "{s}.mlp.fc2.bias", .{pfx}) catch unreachable, d, 1),
            };
            count += 16;
        }

        const vw: VisionWeights = .{
            .patch_w = try requireSioqBf16(sp, "model.vision_tower.patch_embedder.patch_embedding.weight", d, k_p),
            .pos_emb = try requireSioqBf16(sp, "model.vision_tower.patch_embedder.position_embedding_table.weight", n_pos, d),
            .ln_pre_w = try requireSioqBf16(sp, "model.vision_tower.ln_pre.weight", d, 1),
            .ln_pre_b = try requireSioqBf16(sp, "model.vision_tower.ln_pre.bias", d, 1),
            .ln_post_w = try requireSioqBf16(sp, "model.vision_tower.ln_post.weight", d, 1),
            .ln_post_b = try requireSioqBf16(sp, "model.vision_tower.ln_post.bias", d, 1),
            .layers = layers,
            .adapter_fc1_w = try requireSioqBf16(sp, "model.vision_adapter.fc1.weight", p, out_h),
            .adapter_fc2_w = try requireSioqBf16(sp, "model.vision_adapter.fc2.weight", p, p),
            .proj_w = try requireSioqBf16(sp, "model.vision_projection.weight", h_txt, p),
            .loaded_tensors = count + 6 + 2 + 1,
            .device_bytes = try visionWeightBytes(cfg),
        };
        if (vw.loaded_tensors != expectedVisionTensorCount(cfg)) return error.MissingTensor;
        return vw;
    }

    fn uploadSfBf16(
        gpa: std.mem.Allocator,
        r: *const hip.Runtime,
        owned: *std.ArrayList(DeviceBuffer),
        total_bytes: *u64,
        ck: *core.Checkpoint,
        name: []const u8,
        shape: []const usize,
    ) !u64 {
        if (!ck.has(name)) return error.MissingTensor;
        const t = try ck.expect(name, .bf16, shape);
        var buf = try DeviceBuffer.fromHost(r, t.bytes);
        errdefer buf.free();
        try owned.append(gpa, buf);
        total_bytes.* += t.bytes.len;
        return buf.base();
    }

    /// Load and upload all 809 BF16 vision tensors from safetensors shards in `dir`.
    pub fn loadFromSafetensors(
        gpa: std.mem.Allocator,
        io: std.Io,
        r: *const hip.Runtime,
        dir: []const u8,
        cfg: *const VisionConfig,
    ) !VisionWeights {
        try validateConfig(cfg);
        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();

        const dm: usize = cfg.hidden_size;
        const fm: usize = cfg.intermediate_size;
        const k_p: usize = cfg.patchInputDim();
        const n_pos: usize = @as(usize, cfg.pos_emb_height) * cfg.pos_emb_width;
        const pm: usize = cfg.projector_hidden_size;
        const out_h: usize = cfg.out_hidden_size;
        const h_txt: usize = cfg.text_hidden_size;

        var owned: std.ArrayList(DeviceBuffer) = .empty;
        errdefer {
            for (owned.items) |*b| b.free();
            owned.deinit(gpa);
        }
        const layers = try gpa.alloc(LayerWeights, cfg.num_hidden_layers);
        errdefer gpa.free(layers);

        var bytes: u64 = 0;
        var count: usize = 0;
        var pbuf: [160]u8 = undefined;
        var nbuf: [192]u8 = undefined;
        for (layers, 0..) |*l, i| {
            const pfx = std.fmt.bufPrint(&pbuf, "model.vision_tower.layers.{d}", .{i}) catch unreachable;
            l.* = .{
                .norm1_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.norm1.weight", .{pfx}) catch unreachable, &.{dm}),
                .norm1_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.norm1.bias", .{pfx}) catch unreachable, &.{dm}),
                .q_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.attn.q_proj.weight", .{pfx}) catch unreachable, &.{ dm, dm }),
                .q_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.attn.q_proj.bias", .{pfx}) catch unreachable, &.{dm}),
                .k_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.attn.k_proj.weight", .{pfx}) catch unreachable, &.{ dm, dm }),
                .k_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.attn.k_proj.bias", .{pfx}) catch unreachable, &.{dm}),
                .v_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.attn.v_proj.weight", .{pfx}) catch unreachable, &.{ dm, dm }),
                .v_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.attn.v_proj.bias", .{pfx}) catch unreachable, &.{dm}),
                .proj_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.attn.proj.weight", .{pfx}) catch unreachable, &.{ dm, dm }),
                .proj_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.attn.proj.bias", .{pfx}) catch unreachable, &.{dm}),
                .norm2_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.norm2.weight", .{pfx}) catch unreachable, &.{dm}),
                .norm2_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.norm2.bias", .{pfx}) catch unreachable, &.{dm}),
                .fc1_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.mlp.fc1.weight", .{pfx}) catch unreachable, &.{ fm, dm }),
                .fc1_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.mlp.fc1.bias", .{pfx}) catch unreachable, &.{fm}),
                .fc2_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.mlp.fc2.weight", .{pfx}) catch unreachable, &.{ dm, fm }),
                .fc2_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, std.fmt.bufPrint(&nbuf, "{s}.mlp.fc2.bias", .{pfx}) catch unreachable, &.{dm}),
            };
            count += 16;
        }

        const vw: VisionWeights = .{
            .patch_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, "model.vision_tower.patch_embedder.patch_embedding.weight", &.{ dm, k_p }),
            .pos_emb = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, "model.vision_tower.patch_embedder.position_embedding_table.weight", &.{ n_pos, dm }),
            .ln_pre_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, "model.vision_tower.ln_pre.weight", &.{dm}),
            .ln_pre_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, "model.vision_tower.ln_pre.bias", &.{dm}),
            .ln_post_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, "model.vision_tower.ln_post.weight", &.{dm}),
            .ln_post_b = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, "model.vision_tower.ln_post.bias", &.{dm}),
            .layers = layers,
            .adapter_fc1_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, "model.vision_adapter.fc1.weight", &.{ pm, out_h }),
            .adapter_fc2_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, "model.vision_adapter.fc2.weight", &.{ pm, pm }),
            .proj_w = try uploadSfBf16(gpa, r, &owned, &bytes, &ck, "model.vision_projection.weight", &.{ h_txt, pm }),
            .loaded_tensors = count + 6 + 2 + 1,
            .device_bytes = bytes,
            .owned = owned,
        };
        if (vw.loaded_tensors != expectedVisionTensorCount(cfg)) return error.MissingTensor;
        if (bytes != try visionWeightBytes(cfg)) return error.InvalidShape;
        return vw;
    }

    pub fn deinit(self: *VisionWeights, gpa: std.mem.Allocator) void {
        for (self.owned.items) |*b| b.free();
        self.owned.deinit(gpa);
        if (self.layers.len > 0) gpa.free(self.layers);
        self.* = undefined;
    }
};

/// Live HIP 50L ViT encoder with reusable device scratch, rocBLAS BF16 GEMM reuse, and host perm/RoPE builders.
pub const VisionTower = struct {
    gpa: std.mem.Allocator,
    r: *const hip.Runtime,
    cfg: VisionConfig,
    weights: VisionWeights,
    ops: VisionOps,

    cap_patches: u32 = 0,
    pixels_buf: ?DeviceBuffer = null,
    x_a: ?DeviceBuffer = null,
    x_b: ?DeviceBuffer = null,
    q_buf: ?DeviceBuffer = null,
    k_buf: ?DeviceBuffer = null,
    v_buf: ?DeviceBuffer = null,
    mlp_buf: ?DeviceBuffer = null,
    ad1_buf: ?DeviceBuffer = null,
    ad2_buf: ?DeviceBuffer = null,
    perm_buf: ?DeviceBuffer = null,
    inv_perm_buf: ?DeviceBuffer = null,
    seg_bounds_buf: ?DeviceBuffer = null,
    cos_buf: ?DeviceBuffer = null,
    sin_buf: ?DeviceBuffer = null,

    /// Load from a directory (using `sioq_pack` when present, else safetensors).
    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        r: *const hip.Runtime,
        dir: []const u8,
        sioq_pack: ?*const sioq_mod.StagedPack,
    ) !VisionTower {
        const cfg = (try VisionConfig.loadFromDir(gpa, io, dir)) orelse return error.MissingVisionConfig;
        try validateConfig(&cfg);
        var vw = if (sioq_pack) |sp|
            try VisionWeights.loadFromSioq(gpa, sp, &cfg)
        else
            try VisionWeights.loadFromSafetensors(gpa, io, r, dir, &cfg);
        errdefer vw.deinit(gpa);
        var ops = try VisionOps.load(r);
        errdefer ops.unload();
        return .{
            .gpa = gpa,
            .r = r,
            .cfg = cfg,
            .weights = vw,
            .ops = ops,
        };
    }

    /// Test/custom-image initializer with validated config and loaded ops.
    pub fn initWithParts(
        gpa: std.mem.Allocator,
        r: *const hip.Runtime,
        cfg: VisionConfig,
        vw: VisionWeights,
        ops: VisionOps,
    ) !VisionTower {
        try validateConfig(&cfg);
        return .{
            .gpa = gpa,
            .r = r,
            .cfg = cfg,
            .weights = vw,
            .ops = ops,
        };
    }

    fn freeBuf(opt: *?DeviceBuffer) void {
        if (opt.*) |*b| {
            b.free();
            opt.* = null;
        }
    }

    fn freeScratch(self: *VisionTower) void {
        freeBuf(&self.pixels_buf);
        freeBuf(&self.x_a);
        freeBuf(&self.x_b);
        freeBuf(&self.q_buf);
        freeBuf(&self.k_buf);
        freeBuf(&self.v_buf);
        freeBuf(&self.mlp_buf);
        freeBuf(&self.ad1_buf);
        freeBuf(&self.ad2_buf);
        freeBuf(&self.perm_buf);
        freeBuf(&self.inv_perm_buf);
        freeBuf(&self.seg_bounds_buf);
        freeBuf(&self.cos_buf);
        freeBuf(&self.sin_buf);
        self.cap_patches = 0;
    }

    pub fn deinit(self: *VisionTower) void {
        self.freeScratch();
        self.ops.unload();
        self.weights.deinit(self.gpa);
        self.* = undefined;
    }

    fn ensureScratch(self: *VisionTower, n_patches: u32) !void {
        if (n_patches <= self.cap_patches) return;
        self.freeScratch();
        const cap: u32 = @max(n_patches, 1024);
        const cap_tok: usize = @max(@as(usize, 1), @as(usize, cap) / 4);
        const dm: usize = self.cfg.hidden_size;
        const fm: usize = self.cfg.intermediate_size;
        const out_h: usize = self.cfg.out_hidden_size;
        const h_txt: usize = self.cfg.text_hidden_size;
        const k_p: usize = self.cfg.patchInputDim();
        const half_d: usize = self.cfg.headDim() / 2;
        const mlp_elems = @max(@as(usize, cap) * fm, @max(cap_tok * out_h, cap_tok * h_txt));

        errdefer self.freeScratch();
        self.pixels_buf = try DeviceBuffer.alloc(self.r, @as(usize, cap) * k_p * @sizeOf(f32));
        self.x_a = try DeviceBuffer.alloc(self.r, @as(usize, cap) * dm * 2);
        self.x_b = try DeviceBuffer.alloc(self.r, @as(usize, cap) * dm * 2);
        self.q_buf = try DeviceBuffer.alloc(self.r, @as(usize, cap) * dm * 2);
        self.k_buf = try DeviceBuffer.alloc(self.r, @as(usize, cap) * dm * 2);
        self.v_buf = try DeviceBuffer.alloc(self.r, @as(usize, cap) * dm * 2);
        self.mlp_buf = try DeviceBuffer.alloc(self.r, mlp_elems * 2);
        self.ad1_buf = try DeviceBuffer.alloc(self.r, cap_tok * @as(usize, self.cfg.projector_hidden_size) * 2);
        self.ad2_buf = try DeviceBuffer.alloc(self.r, cap_tok * @as(usize, self.cfg.projector_hidden_size) * 2);
        self.perm_buf = try DeviceBuffer.alloc(self.r, @as(usize, cap) * @sizeOf(u32));
        self.inv_perm_buf = try DeviceBuffer.alloc(self.r, @as(usize, cap) * @sizeOf(u32));
        self.seg_bounds_buf = try DeviceBuffer.alloc(self.r, @as(usize, cap) * 2 * @sizeOf(u32));
        self.cos_buf = try DeviceBuffer.alloc(self.r, @as(usize, cap) * half_d * @sizeOf(f32));
        self.sin_buf = try DeviceBuffer.alloc(self.r, @as(usize, cap) * half_d * @sizeOf(f32));
        self.cap_patches = cap;
    }

    /// Encode one image (`pool_factor = 1`) or video group (`pool_factor = 2`) into BF16 `dst_ptr`.
    /// Uses `blas` (`hip.blas.Blas`, rocBLAS BF16 GEMM with FP32 accumulation) for all linear projections.
    /// Returns the number of output visual tokens written.
    pub fn encode(
        self: *VisionTower,
        s: hip.Stream,
        blas: *const hip.blas.Blas,
        pixels: []const f32,
        gh: u32,
        gw: u32,
        pool_factor: u32,
        dst_ptr: u64,
    ) !u32 {
        if (gh == 0 or gw == 0 or (pool_factor != 1 and pool_factor != 2)) return error.InvalidVisionGrid;
        const denom = self.cfg.merge_size * pool_factor;
        if (gh % denom != 0 or gw % denom != 0) return error.InvalidVisionGrid;

        const n_patches: u32 = gh * gw;
        const k_p = self.cfg.patchInputDim();
        if (pixels.len != @as(usize, n_patches) * @as(usize, k_p)) return error.InvalidVisionPixels;

        try self.ensureScratch(n_patches);

        const half_d: usize = self.cfg.headDim() / 2;
        const perm = try self.gpa.alloc(u32, n_patches);
        defer self.gpa.free(perm);
        const inv_perm = try self.gpa.alloc(u32, n_patches);
        defer self.gpa.free(inv_perm);
        const bounds = try self.gpa.alloc([2]u32, n_patches);
        defer self.gpa.free(bounds);
        const cos_h = try self.gpa.alloc(f32, @as(usize, n_patches) * half_d);
        defer self.gpa.free(cos_h);
        const sin_h = try self.gpa.alloc(f32, @as(usize, n_patches) * half_d);
        defer self.gpa.free(sin_h);

        buildWindowPermAndBounds(&self.cfg, gh, gw, perm, inv_perm, bounds);
        buildRope2dTables(&self.cfg, gw, perm, cos_h, sin_h);

        // Ensure prior stream work finished before overwriting reusable scratch via synchronous HtoD.
        try s.synchronize();
        try self.pixels_buf.?.upload(0, std.mem.sliceAsBytes(pixels));
        try self.perm_buf.?.upload(0, std.mem.sliceAsBytes(perm));
        try self.inv_perm_buf.?.upload(0, std.mem.sliceAsBytes(inv_perm));
        try self.seg_bounds_buf.?.upload(0, std.mem.sliceAsBytes(bounds));
        try self.cos_buf.?.upload(0, std.mem.sliceAsBytes(cos_h));
        try self.sin_buf.?.upload(0, std.mem.sliceAsBytes(sin_h));

        const dm = self.cfg.hidden_size;
        const fm = self.cfg.intermediate_size;
        const pm = self.cfg.projector_hidden_size;
        const out_h = self.cfg.out_hidden_size;
        const h_txt = self.cfg.text_hidden_size;
        const head_dim = self.cfg.headDim();
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        const xa = self.x_a.?.base();
        const xb = self.x_b.?.base();
        const q = self.q_buf.?.base();
        const k = self.k_buf.?.base();
        const v = self.v_buf.?.base();
        const mlp = self.mlp_buf.?.base();
        const ad1 = self.ad1_buf.?.base();
        const ad2 = self.ad2_buf.?.base();
        const perm_p = self.perm_buf.?.base();
        const inv_perm_p = self.inv_perm_buf.?.base();
        const seg_p = self.seg_bounds_buf.?.base();
        const cos_p = self.cos_buf.?.base();
        const sin_p = self.sin_buf.?.base();

        // 1. Patch embedding + bilinear interpolated 2D pos embedding -> x_a.
        try self.ops.launchPatchEmbed(
            s,
            self.pixels_buf.?.base(),
            self.weights.patch_w,
            self.weights.pos_emb,
            xa,
            n_patches,
            k_p,
            dm,
            gh,
            gw,
            self.cfg.pos_emb_height,
            self.cfg.pos_emb_width,
            self.cfg.use_ij_pos_encoding,
        );
        // 2. ln_pre: x_a -> x_b.
        try self.ops.launchLayerNorm(s, xa, self.weights.ln_pre_w, self.weights.ln_pre_b, xb, n_patches, dm, self.cfg.layer_norm_eps);
        // 3. Permute into window order: x_b -> x_a.
        try self.ops.launchPermute(s, xb, xa, perm_p, n_patches, dm);

        // 4. 50 ViT blocks (rocBLAS BF16 GEMMs with FP32 accumulation).
        for (self.weights.layers, 0..) |lw, li| {
            try self.ops.launchLayerNorm(s, xa, lw.norm1_w, lw.norm1_b, xb, n_patches, dm, self.cfg.layer_norm_eps);
            try blas.project(xb, lw.q_w, q, n_patches, dm, dm);
            try self.ops.launchAddBias(s, q, lw.q_b, n_patches, dm);
            try blas.project(xb, lw.k_w, k, n_patches, dm, dm);
            try self.ops.launchAddBias(s, k, lw.k_b, n_patches, dm);
            try blas.project(xb, lw.v_w, v, n_patches, dm, dm);
            try self.ops.launchAddBias(s, v, lw.v_b, n_patches, dm);
            try self.ops.launchRope2d(s, q, k, cos_p, sin_p, n_patches, self.cfg.num_attention_heads, head_dim, @intCast(half_d));
            try self.ops.launchAttn(s, q, k, v, xb, seg_p, n_patches, self.cfg.num_attention_heads, head_dim, self.cfg.is_full_layer[li], sm_scale);
            try blas.project(xb, lw.proj_w, q, n_patches, dm, dm);
            try self.ops.launchBiasResAdd(s, xa, q, lw.proj_b, n_patches, dm);

            try self.ops.launchLayerNorm(s, xa, lw.norm2_w, lw.norm2_b, xb, n_patches, dm, self.cfg.layer_norm_eps);
            try blas.project(xb, lw.fc1_w, mlp, n_patches, fm, dm);
            try self.ops.launchBiasGelu(s, mlp, lw.fc1_b, n_patches, fm);
            try blas.project(mlp, lw.fc2_w, q, n_patches, dm, fm);
            try self.ops.launchBiasResAdd(s, xa, q, lw.fc2_b, n_patches, dm);
        }

        // 5. Unpermute back to raster (gh, gw): x_a -> x_b.
        try self.ops.launchPermute(s, xa, xb, inv_perm_p, n_patches, dm);
        // 6. ln_post: x_b -> x_a.
        try self.ops.launchLayerNorm(s, xb, self.weights.ln_post_w, self.weights.ln_post_b, xa, n_patches, dm, self.cfg.layer_norm_eps);

        // 7. Optional video 2x2 spatial average pooling: x_a -> x_b.
        var cur = xa;
        var cur_gh = gh;
        var cur_gw = gw;
        if (pool_factor == 2) {
            try self.ops.launchVideoPool(s, xa, xb, gh, gw, dm);
            cur = xb;
            cur_gh = gh / 2;
            cur_gw = gw / 2;
        }

        // 8. 2x2 channel-major pixel shuffle -> mlp_buf [out_tokens, 6144].
        const out_tokens: u32 = (cur_gh / 2) * (cur_gw / 2);
        try self.ops.launchPixelShuffle(s, cur, mlp, cur_gh, cur_gw, dm);

        // 9. Adapter fc1 [6144 -> 4096] + GELU.
        try blas.project(mlp, self.weights.adapter_fc1_w, ad1, out_tokens, pm, out_h);
        try self.ops.launchGelu(s, ad1, out_tokens, pm);

        // 10. Adapter fc2 [4096 -> 4096] + GELU.
        try blas.project(ad1, self.weights.adapter_fc2_w, ad2, out_tokens, pm, pm);
        try self.ops.launchGelu(s, ad2, out_tokens, pm);

        // 11. Projection [4096 -> 6656] -> mlp_buf.
        try blas.project(ad2, self.weights.proj_w, mlp, out_tokens, h_txt, pm);

        // 12. perception_emb_norm (weightless RMSNorm eps=1e-5) -> dst_ptr [out_tokens, 6656].
        try self.ops.launchRmsNormWeightless(s, mlp, dst_ptr, out_tokens, h_txt, self.cfg.perception_norm_eps);

        try s.synchronize();
        return out_tokens;
    }
};
