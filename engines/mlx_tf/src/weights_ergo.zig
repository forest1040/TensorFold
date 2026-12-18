//! Ergo weights: its linear layers, transposed BF16 tensors, and the model with TFQ matrices.
const weights = @import("weights.zig");
const copyRawAsBf16 = weights.copyRawAsBf16;
const ergo_mod = @import("ergo.zig");
const mtl = @import("metal4.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const tfq5_mod = @import("tfq5.zig");
const sioq_mod = @import("sioq_store.zig");
const sioq7_mod = @import("sioq7_store.zig");
const Buffer = weights.Buffer;
const BufferRef = weights.BufferRef;
const ErgoDenseMode = weights.ErgoDenseMode;
const LinearWeight = weights.LinearWeight;
const ModelConfig = weights.ModelConfig;
const ModelWeights = weights.ModelWeights;
const Qk8Matrix = weights.Qk8Matrix;
const Qk6Matrix = weights.Qk6Matrix;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
const SbDType = weights.SbDType;
const align64 = weights.align64;
const allocTracked = weights.allocTracked;
const copyAsF32 = weights.copyAsF32;
const copyInto = weights.copyInto;
const copyTensorAsBf16Into = weights.copyTensorAsBf16Into;
const f32ToBf16 = weights.f32ToBf16;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const getPrefixed = weights.getPrefixed;
const getPrefixedOpt = weights.getPrefixedOpt;
const readScalarAsF32 = weights.readScalarAsF32;

inline fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const PackQ8Ctx = struct {
    t: st.Tensor,
    dst: [*]u8,
    n: usize,
    k: usize,
    transposed: bool,
};

fn packQ8TileWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const p: *const PackQ8Ctx = @ptrCast(@alignCast(raw_ctx.?));
    const n = p.n;
    const k = p.k;
    const g_cnt = k / weights.q8_gs;
    const row_base = tile_idx * weights.q8_nt;
    const tile_dst = p.dst + tile_idx * g_cnt * weights.q8_block_bytes;
    const is_bf16 = (p.t.dtype == .bf16);
    const bf16_src: [*]align(1) const u16 = if (is_bf16) @ptrCast(p.t.bytes.ptr) else undefined;

    for (0..g_cnt) |g| {
        const blk = tile_dst + g * weights.q8_block_bytes;
        const codes: [*]i8 = @ptrCast(blk);
        const scales: [*]align(1) u16 = @ptrCast(blk + weights.q8_codes_per_block);
        const col_base = g * weights.q8_gs;

        for (0..weights.q8_nt) |r| {
            const out_row = row_base + r;
            var vals: [weights.q8_gs]f32 = undefined;
            var max_abs: f32 = 0.0;
            if (is_bf16 and !p.transposed) {
                const row_ptr = bf16_src + out_row * k + col_base;
                for (0..weights.q8_gs) |c| {
                    const v = bf16BitsToF32(row_ptr[c]);
                    vals[c] = v;
                    const av = @abs(v);
                    if (av > max_abs) max_abs = av;
                }
            } else if (is_bf16) {
                for (0..weights.q8_gs) |c| {
                    const v = bf16BitsToF32(bf16_src[(col_base + c) * n + out_row]);
                    vals[c] = v;
                    const av = @abs(v);
                    if (av > max_abs) max_abs = av;
                }
            } else {
                for (0..weights.q8_gs) |c| {
                    const in_col = col_base + c;
                    const elem_idx = if (p.transposed) in_col * n + out_row else out_row * k + in_col;
                    const v = readScalarAsF32(p.t, elem_idx);
                    vals[c] = v;
                    const av = @abs(v);
                    if (av > max_abs) max_abs = av;
                }
            }
            const s_bf = f32ToBf16(if (max_abs > 1e-12) max_abs / 127.0 else 0.0);
            scales[r] = s_bf;
            const s_f = bf16BitsToF32(s_bf);
            const inv_s: f32 = if (s_f > 0.0) 1.0 / s_f else 0.0;
            const row_codes = codes + r * weights.q8_gs;
            for (0..weights.q8_gs) |c| {
                const q: i8 = @intFromFloat(@round(std.math.clamp(vals[c] * inv_s, -127.0, 127.0)));
                row_codes[c] = q;
            }
        }
    }
}

pub fn packTensorToQk8(
    w: *ModelWeights,
    ctx: *mtl.Context,
    t: st.Tensor,
    n: usize,
    k: usize,
    transposed: bool,
) !LinearWeight {
    const byte_len = align64(Qk8Matrix.byteSize(n, k));
    const buf = try allocTracked(w, ctx, byte_len);
    var pctx = PackQ8Ctx{
        .t = t,
        .dst = buf.ptr,
        .n = n,
        .k = k,
        .transposed = transposed,
    };
    const tiles_n = n / weights.q8_nt;
    weights.dispatch_apply_f(tiles_n, weights.dispatch_get_global_queue(0, 0), &pctx, packQ8TileWorker);
    return .{ .q8 = .{ .ref = buf.view(0), .n = @intCast(n), .k = @intCast(k) } };
}

fn packQ6TileWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const p: *const PackQ8Ctx = @ptrCast(@alignCast(raw_ctx.?));
    const n = p.n;
    const k = p.k;
    const g_cnt = k / weights.q6_gs;
    const row_base = tile_idx * weights.q6_nt;
    const tile_dst = p.dst + tile_idx * g_cnt * weights.q6_block_bytes;
    const is_bf16 = (p.t.dtype == .bf16);
    const bf16_src: [*]align(1) const u16 = if (is_bf16) @ptrCast(p.t.bytes.ptr) else undefined;

    for (0..g_cnt) |g| {
        const blk = tile_dst + g * weights.q6_block_bytes;
        const lo_dst: [*]u8 = blk;
        const hi_dst: [*]u8 = blk + weights.q6_lo_bytes;
        const scales: [*]align(1) u16 = @ptrCast(blk + weights.q6_codes_per_block);
        const col_base = g * weights.q6_gs;

        for (0..weights.q6_nt) |r| {
            const out_row = row_base + r;
            var vals: [weights.q6_gs]f32 = undefined;
            var max_abs: f32 = 0.0;
            if (is_bf16 and !p.transposed) {
                const row_ptr = bf16_src + out_row * k + col_base;
                for (0..weights.q6_gs) |c| {
                    const v = bf16BitsToF32(row_ptr[c]);
                    vals[c] = v;
                    const av = @abs(v);
                    if (av > max_abs) max_abs = av;
                }
            } else if (is_bf16) {
                for (0..weights.q6_gs) |c| {
                    const v = bf16BitsToF32(bf16_src[(col_base + c) * n + out_row]);
                    vals[c] = v;
                    const av = @abs(v);
                    if (av > max_abs) max_abs = av;
                }
            } else {
                for (0..weights.q6_gs) |c| {
                    const in_col = col_base + c;
                    const elem_idx = if (p.transposed) in_col * n + out_row else out_row * k + in_col;
                    const v = readScalarAsF32(p.t, elem_idx);
                    vals[c] = v;
                    const av = @abs(v);
                    if (av > max_abs) max_abs = av;
                }
            }
            const s_bf = f32ToBf16(if (max_abs > 1e-12) max_abs / 31.0 else 0.0);
            scales[r] = s_bf;
            const s_f = bf16BitsToF32(s_bf);
            const inv_s: f32 = if (s_f > 0.0) 1.0 / s_f else 0.0;

            var uq: [weights.q6_gs]u8 = undefined;
            for (0..weights.q6_gs) |c| {
                const q_i: i32 = @intFromFloat(@round(std.math.clamp(vals[c] * inv_s, -31.0, 31.0)));
                uq[c] = @intCast(q_i + 32); // in [1..63]
            }
            const row_lo = lo_dst + r * 32;
            const row_hi = hi_dst + r * 16;
            for (0..4) |pc| {
                const base = pc * 16;
                for (0..4) |kk| {
                    const v0 = uq[base + kk];
                    const v1 = uq[base + kk + 4];
                    const v2 = uq[base + kk + 8];
                    const v3 = uq[base + kk + 12];
                    row_lo[pc * 8 + kk] = (v0 & 0x0F) | ((v1 & 0x0F) << 4);
                    row_lo[pc * 8 + 4 + kk] = (v2 & 0x0F) | ((v3 & 0x0F) << 4);
                    row_hi[pc * 4 + kk] = ((v0 >> 4) & 0x03) | (((v1 >> 4) & 0x03) << 2) | (((v2 >> 4) & 0x03) << 4) | (((v3 >> 4) & 0x03) << 6);
                }
            }
        }
    }
}

pub fn packTensorToQk6(
    w: *ModelWeights,
    ctx: *mtl.Context,
    t: st.Tensor,
    n: usize,
    k: usize,
    transposed: bool,
) !LinearWeight {
    const byte_len = align64(Qk6Matrix.byteSize(n, k));
    const buf = try allocTracked(w, ctx, byte_len);
    var pctx = PackQ8Ctx{
        .t = t,
        .dst = buf.ptr,
        .n = n,
        .k = k,
        .transposed = transposed,
    };
    const tiles_n = n / weights.q6_nt;
    weights.dispatch_apply_f(tiles_n, weights.dispatch_get_global_queue(0, 0), &pctx, packQ6TileWorker);
    return .{ .q6 = .{ .ref = buf.view(0), .n = @intCast(n), .k = @intCast(k) } };
}

const PackSparseQ8NmCtx = struct {
    t: st.Tensor,
    w_dst: [*]i8,
    s_dst: [*]u16,
    n: usize,
    k: usize,
};

fn packSparseQ8NmRowWorker(raw_ctx: ?*anyopaque, k_idx: usize) callconv(.c) void {
    const p: *const PackSparseQ8NmCtx = @ptrCast(@alignCast(raw_ctx.?));
    const n = p.n;
    const n_groups = n / weights.q8_gs;
    const src_base = k_idx * n;
    const w_row = p.w_dst + k_idx * n;
    const s_row = p.s_dst + k_idx * n_groups;
    const is_bf16 = (p.t.dtype == .bf16);
    const bf16_row: [*]align(1) const u16 = if (is_bf16) @as([*]align(1) const u16, @ptrCast(p.t.bytes.ptr)) + src_base else undefined;

    for (0..n_groups) |g| {
        const col_base = g * weights.q8_gs;
        var vals: [weights.q8_gs]f32 = undefined;
        var max_abs: f32 = 0.0;
        if (is_bf16) {
            for (0..weights.q8_gs) |c| {
                const v = bf16BitsToF32(bf16_row[col_base + c]);
                vals[c] = v;
                const av = @abs(v);
                if (av > max_abs) max_abs = av;
            }
        } else {
            for (0..weights.q8_gs) |c| {
                const v = readScalarAsF32(p.t, src_base + col_base + c);
                vals[c] = v;
                const av = @abs(v);
                if (av > max_abs) max_abs = av;
            }
        }
        const s_bf = f32ToBf16(if (max_abs > 1e-12) max_abs / 127.0 else 0.0);
        s_row[g] = s_bf;
        const s_f = bf16BitsToF32(s_bf);
        const inv_s: f32 = if (s_f > 0.0) 1.0 / s_f else 0.0;
        for (0..weights.q8_gs) |c| {
            const q: i8 = @intFromFloat(@round(std.math.clamp(vals[c] * inv_s, -127.0, 127.0)));
            w_row[col_base + c] = q;
        }
    }
}

pub fn packTensorToSparseQ8Nm(
    w: *ModelWeights,
    ctx: *mtl.Context,
    t: st.Tensor,
    n: usize,
    k: usize,
) !LinearWeight {
    const w_bytes = align64(k * n);
    const s_bytes = align64(k * (n / weights.q8_gs) * 2);
    const buf = try allocTracked(w, ctx, w_bytes + s_bytes);
    var pctx = PackSparseQ8NmCtx{
        .t = t,
        .w_dst = @ptrCast(buf.ptr),
        .s_dst = @ptrCast(@alignCast(buf.ptr + w_bytes)),
        .n = n,
        .k = k,
    };
    weights.dispatch_apply_f(k, weights.dispatch_get_global_queue(0, 0), &pctx, packSparseQ8NmRowWorker);
    return .{ .sparse_q8_nm = .{
        .weights = buf.view(0),
        .scales = buf.view(w_bytes),
        .n = @intCast(n),
        .k = @intCast(k),
    } };
}

const PackQk4Ctx = struct {
    t: st.Tensor,
    dst: [*]u8,
    n: usize,
    k: usize,
    transposed: bool,
};

fn packQk4TileWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const p: *const PackQk4Ctx = @ptrCast(@alignCast(raw_ctx.?));
    const n = p.n;
    const k = p.k;
    const g_cnt = k / weights.qk_gs;
    const row_base = tile_idx * weights.qk_nt;
    const tile_dst = p.dst + tile_idx * g_cnt * weights.qk_block_bytes;
    const is_bf16 = (p.t.dtype == .bf16);
    const bf16_src: [*]align(1) const u16 = if (is_bf16) @ptrCast(p.t.bytes.ptr) else undefined;

    for (0..weights.qk_nt) |r| {
        const out_row = row_base + r;
        for (0..g_cnt) |g| {
            const blk = tile_dst + g * weights.qk_block_bytes;
            const col_base = g * weights.qk_gs;
            var bf_row: [weights.qk_gs]u16 = undefined;
            if (is_bf16 and !p.transposed) {
                const src_ptr = bf16_src + out_row * k + col_base;
                for (0..weights.qk_gs) |c| bf_row[c] = src_ptr[c];
            } else if (is_bf16) {
                for (0..weights.qk_gs) |c| bf_row[c] = bf16_src[(col_base + c) * n + out_row];
            } else {
                for (0..weights.qk_gs) |c| {
                    const in_col = col_base + c;
                    const elem_idx = if (p.transposed) in_col * n + out_row else out_row * k + in_col;
                    bf_row[c] = f32ToBf16(readScalarAsF32(p.t, elem_idx));
                }
            }
            const sb_pair = weights.quantGroup64Bf16(&bf_row, blk + r * 32);
            const sb: u32 = @as(u32, sb_pair.s) | (@as(u32, sb_pair.b) << 16);
            std.mem.writeInt(u32, blk[weights.qk_codes_per_block + r * 4 ..][0..4], sb, .little);
        }
    }
}

pub fn packTensorToQk4(
    w: *ModelWeights,
    ctx: *mtl.Context,
    t: st.Tensor,
    n: usize,
    k: usize,
    transposed: bool,
) !LinearWeight {
    const byte_len = align64(weights.QkMatrix.byteSize(n, k));
    const buf = try allocTracked(w, ctx, byte_len);
    var pctx = PackQk4Ctx{
        .t = t,
        .dst = buf.ptr,
        .n = n,
        .k = k,
        .transposed = transposed,
    };
    const tiles_n = n / weights.qk_nt;
    const g_cnt = k / weights.qk_gs;
    weights.dispatch_apply_f(tiles_n, weights.dispatch_get_global_queue(0, 0), &pctx, packQk4TileWorker);
    @memset(buf.ptr[tiles_n * g_cnt * weights.qk_block_bytes ..][0..weights.qk_block_bytes], 0);
    return .{ .qk4 = .{ .ref = buf.view(0), .n = @intCast(n), .k = @intCast(k) } };
}

pub const ErgoPackKind = enum { bf16, q8, q6, qk4, sparse_q8_nm };

fn envPackOverride(env_name: [*:0]const u8, fallback: ErgoPackKind) ErgoPackKind {
    const raw = getenv(env_name) orelse return fallback;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "q6")) return .q6;
    if (std.mem.eql(u8, s, "q8")) return .q8;
    if (std.mem.eql(u8, s, "q4") or std.mem.eql(u8, s, "qk4")) return .qk4;
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    return fallback;
}

pub fn loadErgoLinear(
    w: *ModelWeights,
    ctx: *mtl.Context,
    ckpt: *const st.Checkpoint,
    t5_ptr: ?*const tfq5_mod.Store,
    tfq5_mod_name: []const u8,
    ckpt_names: []const []const u8,
    expected_n: usize,
    expected_k: usize,
    pack_kind: ErgoPackKind,
) !LinearWeight {
    if (t5_ptr) |t5| {
        if (t5.find(tfq5_mod_name, expected_n, expected_k)) |m| {
            return .{ .tfq5 = m };
        }
    }
    var found_t: ?st.Tensor = null;
    for (ckpt_names) |name| {
        if (ckpt.getOptional(name)) |t| {
            found_t = t;
            break;
        }
    }
    const t = found_t orelse {
        std.debug.print("Missing Ergo linear tensor: {s}\n", .{ckpt_names[0]});
        return error.MissingTensor;
    };
    // The buffer holds [expected_n, expected_k] and copyRawAsBf16 copies the whole tensor: the shapes must match.
    if (t.rank != 2 or t.shape[0] != expected_n or t.shape[1] != expected_k) return error.InvalidShape;
    if (pack_kind == .qk4 and expected_n % weights.qk_nt == 0 and expected_k % weights.qk_gs == 0) {
        return packTensorToQk4(w, ctx, t, expected_n, expected_k, false);
    }
    if (pack_kind == .q8 and expected_n % weights.q8_nt == 0 and expected_k % weights.q8_gs == 0) {
        return packTensorToQk8(w, ctx, t, expected_n, expected_k, false);
    }
    if (pack_kind == .q6 and expected_n % weights.q6_nt == 0 and expected_k % weights.q6_gs == 0) {
        return packTensorToQk6(w, ctx, t, expected_n, expected_k, false);
    }
    const byte_len = align64(expected_n * expected_k * 2);
    const buf = try allocTracked(w, ctx, byte_len);
    try copyRawAsBf16(buf.ptr, t);
    return .{ .bf16 = .{ .ref = buf.view(0), .n = @intCast(expected_n), .k = @intCast(expected_k) } };
}

pub fn loadErgoTransposedBf16(
    buf: Buffer,
    off: *usize,
    t: st.Tensor,
    in_rows: usize,
    in_cols: usize,
) BufferRef {
    const start = off.*;
    const dst: [*]u16 = @ptrCast(@alignCast(buf.ptr + start));
    ergo_mod.transposeTensorToBf16(t, dst[0 .. in_rows * in_cols], in_rows, in_cols);
    off.* = start + align64(in_rows * in_cols * 2);
    return buf.view(start);
}

pub fn loadErgoTransposedLinear(
    w: *ModelWeights,
    ctx: *mtl.Context,
    ckpt: *const st.Checkpoint,
    t5_ptr: ?*const tfq5_mod.Store,
    tfq5_mod_name: []const u8,
    ckpt_names: []const []const u8,
    expected_n: usize,
    expected_k: usize,
    pack_kind: ErgoPackKind,
) !LinearWeight {
    if (t5_ptr) |t5| {
        if (t5.find(tfq5_mod_name, expected_n, expected_k)) |m| {
            return .{ .tfq5 = m };
        }
    }
    var found_t: ?st.Tensor = null;
    for (ckpt_names) |name| {
        if (ckpt.getOptional(name)) |t| {
            found_t = t;
            break;
        }
    }
    const t = found_t orelse {
        std.debug.print("Missing Ergo transposed linear tensor: {s}\n", .{ckpt_names[0]});
        return error.MissingTensor;
    };
    const elem_bytes: usize = switch (t.dtype) {
        .bf16, .f16 => 2,
        .f32 => 4,
        else => return error.UnsupportedDType,
    };
    if (t.rank != 2 or t.shape[0] != expected_k or t.shape[1] != expected_n or t.bytes.len < expected_k * expected_n * elem_bytes) {
        return error.InvalidShape;
    }
    if (pack_kind == .sparse_q8_nm and expected_n % weights.q8_gs == 0 and expected_k % weights.q8_gs == 0) {
        return packTensorToSparseQ8Nm(w, ctx, t, expected_n, expected_k);
    }
    if (pack_kind == .qk4 and expected_n % weights.qk_nt == 0 and expected_k % weights.qk_gs == 0) {
        return packTensorToQk4(w, ctx, t, expected_n, expected_k, true);
    }
    if (pack_kind == .q8 and expected_n % weights.q8_nt == 0 and expected_k % weights.q8_gs == 0) {
        return packTensorToQk8(w, ctx, t, expected_n, expected_k, true);
    }
    if (pack_kind == .q6 and expected_n % weights.q6_nt == 0 and expected_k % weights.q6_gs == 0) {
        return packTensorToQk6(w, ctx, t, expected_n, expected_k, true);
    }
    const buf = try allocTracked(w, ctx, align64(expected_n * expected_k * 2));
    var off: usize = 0;
    const ref = loadErgoTransposedBf16(buf, &off, t, expected_k, expected_n);
    return .{ .bf16 = .{ .ref = ref, .n = @intCast(expected_n), .k = @intCast(expected_k) } };
}

pub fn loadErgo(
    w: *ModelWeights,
    ctx: *mtl.Context,
    c: ModelConfig,
    ckpt: *const st.Checkpoint,
    t5_ptr: ?*const tfq5_mod.Store,
    sq_ptr: ?*const sioq_mod.Store,
    s7_ptr: ?*const sioq7_mod.Store,
) !void {
    const prefix: []const u8 = if (ckpt.getOptional("model.layers.0.attention_norm.weight") != null)
        "model."
    else
        "";
    try checkErgoSmallSources(c, ckpt, prefix);
    const req_dense_mode: ErgoDenseMode = weights.ergoDenseMode();
    const can_nax: bool = ctx.has_metal4 and !ctx.force_simd;
    const base_attn_pack: ErgoPackKind = if (!can_nax) .bf16 else switch (req_dense_mode) {
        .bf16 => .bf16,
        .q8, .q8all, .q8q4 => .q8,
        .q6, .q6q4 => .q6,
        .q4 => .qk4,
    };
    const base_ffn_pack: ErgoPackKind = if (!can_nax) .bf16 else switch (req_dense_mode) {
        .bf16 => .bf16,
        .q8, .q8all => .q8,
        .q6 => .q6,
        .q8q4, .q6q4, .q4 => .qk4,
    };
    const wqkv_pack: ErgoPackKind = if (!can_nax) .bf16 else envPackOverride("MLX_TF_ERGO_Q_WQKV", base_attn_pack);
    const wo_pack: ErgoPackKind = if (!can_nax) .bf16 else envPackOverride("MLX_TF_ERGO_Q_WO", base_attn_pack);
    const l00_pack: ErgoPackKind = if (!can_nax) .bf16 else envPackOverride("MLX_TF_ERGO_Q_L00", base_ffn_pack);
    const shared_pack: ErgoPackKind = if (!can_nax) .bf16 else envPackOverride("MLX_TF_ERGO_Q_SHARED", base_ffn_pack);
    const sdn_pack: ErgoPackKind = if (!can_nax or req_dense_mode == .bf16) .bf16 else .sparse_q8_nm;
    const base_head_pack: ErgoPackKind = if (!can_nax) .bf16 else switch (req_dense_mode) {
        .bf16, .q8 => .bf16,
        .q8all, .q8q4, .q4, .q6, .q6q4 => .q8,
    };
    const head_pack: ErgoPackKind = if (!can_nax) .bf16 else envPackOverride("MLX_TF_ERGO_Q_LMHEAD", base_head_pack);
    if (req_dense_mode != .bf16 and can_nax) {
        std.debug.print("Ergo dense mode: {s} (wqkv={s}, wo={s}, L00={s}, shared_up={s}, shared_down={s}, lm_head={s})\n", .{
            @tagName(req_dense_mode),
            @tagName(wqkv_pack),
            @tagName(wo_pack),
            @tagName(l00_pack),
            @tagName(shared_pack),
            @tagName(sdn_pack),
            @tagName(head_pack),
        });
    }

    // 1. Token embeddings (F32 -> kept F32 so residual stream stays FP32!)
    {
        const ew = getPrefixedOpt(ckpt, prefix, "tok_embeddings.weight") orelse
            try getPrefixed(ckpt, prefix, "embed_tokens.weight");
        const buf = try allocTracked(w, ctx, align64(ew.bytes.len));
        var off: usize = 0;
        const ref = copyInto(buf, &off, ew.bytes);
        w.embed = .{
            .codes = ref,
            .scales = ref,
            .biases = ref,
            .bits = 0,
            .gs = 64,
            .sb_dtype = SbDType.fromSt(ew.dtype),
        };
    }

    // 2. Final RMSNorm (F32) & LM Head (`output.weight` BF16, Q8_g64, or TFQ5)
    {
        const fn_t = getPrefixedOpt(ckpt, prefix, "norm.weight") orelse try ckpt.get("norm.weight");
        const fnbuf = try allocTracked(w, ctx, align64(c.hidden_size * 4));
        var off: usize = 0;
        w.final_norm = try copyAsF32(fnbuf, &off, fn_t);

        const head_names = [_][]const u8{ "output.weight", "lm_head.weight" };
        w.lm_head = try loadErgoLinear(w, ctx, ckpt, t5_ptr, "output", &head_names, c.vocab_size, c.hidden_size, head_pack);
    }

    // 3. Per-layer weights (`L00` dense ReLU^2, `L01..L63` MoE + shared expert)
    const H = c.hidden_size;
    const hd = c.head_dim;
    const qkv_out = c.num_heads * hd + 2 * c.num_kv_heads * hd;
    const attn_o_in = c.num_heads * hd;
    const E = c.n_routed_experts;
    const S = c.moe_shared_intermediate_size;
    const D0 = c.first_dense_intermediate_size;

    var kbuf0: [160]u8 = undefined;
    var kbuf1: [160]u8 = undefined;
    var kbuf2: [160]u8 = undefined;

    for (0..c.num_layers) |li| {
        const is_local = c.isErgoLocalLayer(li);
        const is_moe = c.isErgoMoeLayer(li);
        w.layers[li] = .{
            .kind = .full,
            .is_moe = is_moe,
            .input_norm = undefined,
            .post_attn_norm = undefined,
            .ergo = .{
                .is_local = is_local,
                .is_moe = is_moe,
            },
        };
        const el = &w.layers[li].ergo;

        // Layer norms & residual scales in F32 (exact rms_norm_eps = 1e-12)
        var small_bytes: usize = align64(H * 4) * 6 + align64(hd * 4) * 2;
        if (is_moe) {
            small_bytes += align64(E * 4); // router_bias F32
            small_bytes += align64(H * 4); // shared_expert_output_norm.scale F32
            small_bytes += align64(E * H * 2); // gate_kernel_t BF16 [E, H]
            small_bytes += align64(E * H * 2); // expert_output_norm.scale BF16 [E, H]
        }
        const sbuf = try allocTracked(w, ctx, small_bytes);
        var soff: usize = 0;

        el.attention_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "attention_norm.weight"));
        el.q_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "attention.q_norm.weight"));
        el.k_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "attention.k_norm.weight"));
        el.post_attention_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "post_attention_norm.weight"));
        el.post_attention_residual_scale = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "post_attention_residual.scale"));
        el.ffn_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "ffn_norm.weight"));
        el.post_ffn_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "post_ffn_norm.weight"));
        el.post_ffn_residual_scale = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "post_ffn_residual.scale"));

        // Attention projections (`wqkv`, `wo` — standard [out, in])
        const wqkv_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.attention.wqkv", .{li}) catch return error.NameTooLong;
        const wqkv_ck = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.attention.wqkv.weight", .{ prefix, li }) catch return error.NameTooLong;
        el.wqkv = try loadErgoLinear(w, ctx, ckpt, t5_ptr, wqkv_mod, &.{wqkv_ck}, qkv_out, H, wqkv_pack);

        const wo_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.attention.wo", .{li}) catch return error.NameTooLong;
        const wo_ck = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.attention.wo.weight", .{ prefix, li }) catch return error.NameTooLong;
        el.wo = try loadErgoLinear(w, ctx, ckpt, t5_ptr, wo_mod, &.{wo_ck}, H, attn_o_in, wo_pack);

        if (!is_moe) {
            // Layer 0 Dense non-gated ReLU^2 FFN (`up [32768, 8192]`, `down [8192, 32768]`)
            const up_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.feed_forward.up_proj", .{li}) catch return error.NameTooLong;
            var kbuf3: [160]u8 = undefined;
            const up_ck0 = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.feed_forward.up_proj.weight", .{ prefix, li }) catch return error.NameTooLong;
            const up_ck1 = std.fmt.bufPrint(&kbuf2, "{s}layers.{d}.feed_forward.up.weight", .{ prefix, li }) catch return error.NameTooLong;
            const up_ck2 = std.fmt.bufPrint(&kbuf3, "{s}layers.{d}.feed_forward.w_up.weight", .{ prefix, li }) catch return error.NameTooLong;
            el.dense_up = try loadErgoLinear(w, ctx, ckpt, t5_ptr, up_mod, &.{ up_ck0, up_ck1, up_ck2 }, D0, H, l00_pack);

            const dn_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.feed_forward.down_proj", .{li}) catch return error.NameTooLong;
            const dn_ck0 = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.feed_forward.down_proj.weight", .{ prefix, li }) catch return error.NameTooLong;
            const dn_ck1 = std.fmt.bufPrint(&kbuf2, "{s}layers.{d}.feed_forward.down.weight", .{ prefix, li }) catch return error.NameTooLong;
            const dn_ck2 = std.fmt.bufPrint(&kbuf3, "{s}layers.{d}.feed_forward.w_down.weight", .{ prefix, li }) catch return error.NameTooLong;
            el.dense_down = try loadErgoLinear(w, ctx, ckpt, t5_ptr, dn_mod, &.{ dn_ck0, dn_ck1, dn_ck2 }, H, D0, l00_pack);
        } else {
            // Router (`gate_kernel [H, E]` -> TRANSPOSE to `[E, H]` BF16, `router_bias` -> F32)
            const gk_t = getLayerOpt(ckpt, &kbuf0, prefix, li, "feed_forward.gate_kernel") orelse
                try getLayer(ckpt, &kbuf0, prefix, li, "feed_forward.gate_kernel.weight");
            if (gk_t.rank == 2 and gk_t.shape[0] == H and gk_t.shape[1] == E) {
                el.gate_kernel_t = loadErgoTransposedBf16(sbuf, &soff, gk_t, H, E);
            } else {
                el.gate_kernel_t = try copyTensorAsBf16Into(sbuf, &soff, gk_t);
            }
            el.router_bias = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "feed_forward.router_bias"));
            el.expert_output_norm = try copyTensorAsBf16Into(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "feed_forward.expert_output_norm.scale"));
            el.shared_output_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "feed_forward.shared_expert_output_norm.scale"));

            // Shared expert: TFQ5 [out, in] when present, else Q4/Q8_g64 / sparse neuron-major Q8 / BF16
            const sup_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.feed_forward.shared_up_proj", .{li}) catch return error.NameTooLong;
            const sup_ck0 = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.feed_forward.shared_up_proj", .{ prefix, li }) catch return error.NameTooLong;
            const sup_ck1 = std.fmt.bufPrint(&kbuf2, "{s}layers.{d}.feed_forward.shared_up_proj.weight", .{ prefix, li }) catch return error.NameTooLong;
            el.shared_up = try loadErgoTransposedLinear(w, ctx, ckpt, t5_ptr, sup_mod, &.{ sup_ck0, sup_ck1 }, S, H, shared_pack);

            const sdn_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.feed_forward.shared_down_proj", .{li}) catch return error.NameTooLong;
            const sdn_ck0 = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.feed_forward.shared_down_proj", .{ prefix, li }) catch return error.NameTooLong;
            const sdn_ck1 = std.fmt.bufPrint(&kbuf2, "{s}layers.{d}.feed_forward.shared_down_proj.weight", .{ prefix, li }) catch return error.NameTooLong;
            el.shared_down = try loadErgoTransposedLinear(w, ctx, ckpt, t5_ptr, sdn_mod, &.{ sdn_ck0, sdn_ck1 }, H, S, sdn_pack);

            // Zero-copy Ergo-SiOQ v0.7 (TFP6 up + SIOQ7DN1 sparse down), else SiOQ v0.6 or TFQ5
            if (s7_ptr) |s7| {
                if (s7.findMoeLayer(li)) |ml| {
                    if (ml.num_experts != E or ml.hidden_size != H or ml.moe_inter != c.moe_intermediate_size) {
                        return error.Sioq7BadMoeShard;
                    }
                    el.sioq7_moe = ml;
                }
            }
            if (el.sioq7_moe == null) {
                if (sq_ptr) |sq| {
                    if (sq.findMoeLayer(li)) |ml| {
                        if (ml.has_gate or ml.num_experts != E or ml.hidden_size != H or ml.moe_inter != c.moe_intermediate_size) {
                            return error.SioqBadMoeShard;
                        }
                        el.tfq5_moe = ml;
                    }
                }
            }
            if (el.sioq7_moe == null and el.tfq5_moe == null) {
                if (t5_ptr) |t5| {
                    if (t5.findMoeLayer(li)) |ml| {
                        if (ml.has_gate or ml.num_experts != E or ml.hidden_size != H or ml.moe_inter != c.moe_intermediate_size) {
                            return error.Tfq5BadMoeShard;
                        }
                        el.tfq5_moe = ml;
                    }
                }
            }
        }
    }
}

test "loadErgoLinear refuses a BF16 tensor whose shape is not [n, k] before it allocates" {
    const a = std.testing.allocator;
    var raw: [5 * 8 * 4]u8 = @splat(0);
    var ck: st.Checkpoint = .{ .a = a };
    defer ck.tensors.deinit(a);
    const names = [_][]const u8{ "output.weight", "lm_head.weight" };
    // n = 4, k = 8: extra rows, extra columns, transposed, flattened, and an F32 tensor with extra rows.
    const cases = [_]st.Tensor{
        .{ .bytes = raw[0 .. 5 * 8 * 2], .dtype = .bf16, .shape = .{ 5, 8, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0 .. 4 * 9 * 2], .dtype = .bf16, .shape = .{ 4, 9, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0 .. 8 * 4 * 2], .dtype = .bf16, .shape = .{ 8, 4, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0 .. 32 * 2], .dtype = .bf16, .shape = .{ 32, 0, 0, 0, 0, 0 }, .rank = 1 },
        .{ .bytes = raw[0 .. 5 * 8 * 4], .dtype = .f32, .shape = .{ 5, 8, 0, 0, 0, 0 }, .rank = 2 },
    };
    for (cases, 0..) |t, i| {
        try ck.tensors.put(a, names[i % 2], t);
        defer _ = ck.tensors.remove(names[i % 2]);
        try std.testing.expectError(error.InvalidShape, loadErgoLinear(undefined, undefined, &ck, null, "output", &names, 4, 8));
    }
}

fn requireErgoElems(t: st.Tensor, want: usize) !void {
    if (t.dtype != .bf16 and t.dtype != .f16 and t.dtype != .f32) return error.InvalidCheckpoint;
    if ((t.checkedElemCount() catch return error.InvalidCheckpoint) != want) return error.InvalidCheckpoint;
}

// The final norm and layer small buffers are sized from config.json, and their copies write every source element.
fn checkErgoSmallSources(c: ModelConfig, ckpt: *const st.Checkpoint, prefix: []const u8) !void {
    const h = c.hidden_size;
    const eh = std.math.mul(usize, c.n_routed_experts, h) catch return error.InvalidCheckpoint;
    try requireErgoElems(getPrefixedOpt(ckpt, prefix, "norm.weight") orelse try ckpt.get("norm.weight"), h);
    const per_h = [_][]const u8{ "attention_norm.weight", "post_attention_norm.weight", "post_attention_residual.scale", "ffn_norm.weight", "post_ffn_norm.weight", "post_ffn_residual.scale" };
    var nb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        for (per_h) |sfx| try requireErgoElems(try getLayer(ckpt, &nb, prefix, li, sfx), h);
        try requireErgoElems(try getLayer(ckpt, &nb, prefix, li, "attention.q_norm.weight"), c.head_dim);
        try requireErgoElems(try getLayer(ckpt, &nb, prefix, li, "attention.k_norm.weight"), c.head_dim);
        if (!c.isErgoMoeLayer(li)) continue;
        const gk = getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.gate_kernel") orelse
            try getLayer(ckpt, &nb, prefix, li, "feed_forward.gate_kernel.weight");
        try requireErgoElems(gk, eh);
        try requireErgoElems(try getLayer(ckpt, &nb, prefix, li, "feed_forward.router_bias"), c.n_routed_experts);
        try requireErgoElems(try getLayer(ckpt, &nb, prefix, li, "feed_forward.expert_output_norm.scale"), eh);
        try requireErgoElems(try getLayer(ckpt, &nb, prefix, li, "feed_forward.shared_expert_output_norm.scale"), h);
    }
}

const test_raw: [512]u8 = @splat(0);

fn putTest(ck: *st.Checkpoint, key: []const u8, dt: st.DType, shape: []const usize) !void {
    var t: st.Tensor = .{ .bytes = undefined, .dtype = dt, .rank = shape.len };
    var n: usize = dt.byteSize();
    for (shape, 0..) |d, i| {
        t.shape[i] = d;
        n *= d;
    }
    t.bytes = test_raw[0..n];
    try ck.tensors.put(ck.a, key, t);
}

// Hidden 8, head_dim 2, 2 experts, dense layer 0 and MoE layer 1; no embedding, so loadErgo never allocates.
fn putTestErgo(ck: *st.Checkpoint) !ModelConfig {
    ck.tensors.clearRetainingCapacity();
    try putTest(ck, "model.norm.weight", .f32, &.{8});
    inline for (.{ "model.layers.0.", "model.layers.1." }) |p| {
        inline for (.{ "attention_norm.weight", "post_attention_norm.weight", "post_attention_residual.scale", "ffn_norm.weight", "post_ffn_norm.weight", "post_ffn_residual.scale" }) |s| {
            try putTest(ck, p ++ s, .f32, &.{8});
        }
        try putTest(ck, p ++ "attention.q_norm.weight", .f32, &.{2});
        try putTest(ck, p ++ "attention.k_norm.weight", .f32, &.{2});
    }
    try putTest(ck, "model.layers.1.feed_forward.gate_kernel", .bf16, &.{ 8, 2 });
    try putTest(ck, "model.layers.1.feed_forward.router_bias", .f32, &.{2});
    try putTest(ck, "model.layers.1.feed_forward.expert_output_norm.scale", .bf16, &.{ 2, 8 });
    try putTest(ck, "model.layers.1.feed_forward.shared_expert_output_norm.scale", .f32, &.{8});
    return .{ .arch = .ergo, .hidden_size = 8, .intermediate_size = 8, .num_layers = 2, .vocab_size = 4, .num_heads = 1, .num_kv_heads = 1, .head_dim = 2, .rms_eps = 1e-12, .rope_dims = 2, .rope_theta = 1e4, .n_routed_experts = 2, .num_dense_blocks = 1 };
}

test "loadErgo refuses norm, scale and router tensors that overrun their small buffers before it allocates" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    const Bad = struct { key: []const u8, dt: st.DType = .f32, shape: []const usize };
    const bad = [_]Bad{
        .{ .key = "model.norm.weight", .shape = &.{64} },
        .{ .key = "model.layers.0.attention_norm.weight", .shape = &.{16} },
        .{ .key = "model.layers.1.post_ffn_residual.scale", .shape = &.{4} },
        .{ .key = "model.layers.0.attention.q_norm.weight", .shape = &.{32} },
        .{ .key = "model.layers.1.attention.k_norm.weight", .dt = .bf16, .shape = &.{3} },
        .{ .key = "model.layers.1.feed_forward.gate_kernel", .shape = &.{ 8, 3 } },
        .{ .key = "model.layers.1.feed_forward.gate_kernel", .dt = .u32, .shape = &.{ 8, 2 } },
        .{ .key = "model.layers.1.feed_forward.router_bias", .shape = &.{64} },
        .{ .key = "model.layers.1.feed_forward.expert_output_norm.scale", .dt = .bf16, .shape = &.{ 4, 8 } },
        .{ .key = "model.layers.1.feed_forward.shared_expert_output_norm.scale", .shape = &.{9} },
    };
    for (bad) |b| {
        const c = try putTestErgo(&ck);
        try putTest(&ck, b.key, b.dt, b.shape);
        try std.testing.expectError(error.InvalidCheckpoint, loadErgo(undefined, undefined, c, &ck, null));
    }
    // Matching sources pass every check and stop at the absent embedding.
    const c = try putTestErgo(&ck);
    try std.testing.expectError(error.MissingTensor, loadErgo(undefined, undefined, c, &ck, null));
}
