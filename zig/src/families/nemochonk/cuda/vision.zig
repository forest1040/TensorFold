//! Pixtral 30-layer ViT vision encoder weights, scratch, and CUDA forward pass for NemoChonk.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const config = @import("../config.zig");
const kt = @import("kernel_types.zig");
const sioq_mod = @import("cuda_sioq.zig");
const wt = @import("weight_types.zig");
const ops = @import("vision_ops.zig");

const Driver = cuda.Driver;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const HostBuffer = cuda.HostBuffer;
const Ref = kt.Ref;
const DenseWeight = kt.DenseWeight;
const DenseArgs = kt.DenseArgs;
const Args = cuda.Args;
const launch = cuda.launch.launch;

pub const vis_patch_pad: u32 = 640; // ceil_64(3 * 14 * 14 = 588) for cuBLAS/MMA BF16 GEMM
pub const max_vis_patches: u32 = 12100; // 110 x 110 (1540 / 14)

pub const VisionConfig = config.VisionConfig;
pub const ScatterVisArgs = ops.ScatterVisArgs;
pub const VisNormArgs = ops.VisNormArgs;
pub const VisAddArgs = ops.VisAddArgs;
pub const VisRopeArgs = ops.VisRopeArgs;
pub const VisAttnArgs = ops.VisAttnArgs;
pub const VisSwigluArgs = ops.VisSwigluArgs;
pub const VisMergeArgs = ops.VisMergeArgs;
pub const VisGeluArgs = ops.VisGeluArgs;
pub const Funcs = ops.Funcs;

pub const VisionLayerWeights = struct {
    attn_norm: Ref,
    wq: DenseWeight,
    wk: DenseWeight,
    wv: DenseWeight,
    wo: DenseWeight,
    ffn_norm: Ref,
    w1: DenseWeight,
    w3: DenseWeight,
    w2: DenseWeight,
};

pub const VisionWeights = struct {
    patch_conv: DenseWeight,
    ln_pre: Ref,
    layers: []VisionLayerWeights,
    pre_proj_norm: ?Ref = null,
    patch_merger: DenseWeight,
    adapter_in: DenseWeight,
    adapter_out: DenseWeight,
};

pub const VisSpan = struct {
    at: u32,
    tokens: u32,
    src_off: u32,
};

pub const ScatterOpts = struct {
    emb: ?DeviceBuffer = null,
    spans: []const VisSpan = &.{},
    chunk_start: u32 = 0,
};

pub const SlotState = struct {
    emb: ?DeviceBuffer = null,
    spans: std.ArrayList(VisSpan) = .empty,
    encoded: bool = false,

    pub fn reset(s: *SlotState) void {
        s.spans.clearRetainingCapacity();
        s.encoded = false;
    }

    pub fn deinit(s: *SlotState, a: std.mem.Allocator) void {
        s.spans.deinit(a);
        if (s.emb) |*b| b.free();
        s.emb = null;
    }

    pub fn scatterOpts(s: *const SlotState, chunk_start: u32) ScatterOpts {
        return .{ .emb = s.emb, .spans = s.spans.items, .chunk_start = chunk_start };
    }
};

/// Allocate shared ViT scratch and per-slot vision embedding buffers only when `--vision` is active.
pub fn initSlots(a: std.mem.Allocator, d: *const Driver, vc: *const VisionConfig, hidden: u32, slots: anytype, vis_image_tokens: u32) !?VisScratch {
    if (vis_image_tokens == 0) return null;
    var vs = try VisScratch.init(d, vc, hidden, max_vis_patches);
    errdefer vs.deinit();
    const emb_bytes = @as(usize, vis_image_tokens) * hidden * 2;
    var ready: usize = 0;
    errdefer for (slots[0..ready]) |*sl| sl.vis.deinit(a);
    for (slots) |*sl| {
        sl.vis.emb = try DeviceBuffer.alloc(d, @max(emb_bytes, 256));
        ready += 1;
    }
    return vs;
}

pub fn deinitSlots(a: std.mem.Allocator, slots: anytype, vs: *?VisScratch) void {
    for (slots) |*sl| sl.vis.deinit(a);
    if (vs.*) |*s| s.deinit();
    vs.* = null;
}

pub const VisScratch = struct {
    cap_patches: u32,
    pixels: DeviceBuffer,
    x: DeviceBuffer,
    norm: DeviceBuffer,
    qh: DeviceBuffer,
    kh: DeviceBuffer,
    vh: DeviceBuffer,
    ao: DeviceBuffer,
    work: DeviceBuffer,
    mid: DeviceBuffer,
    h_pixels: HostBuffer,
    bytes: u64 = 0,

    fn mk(d: *const Driver, tot: *u64, bytes: usize) !DeviceBuffer {
        const aligned = (bytes + 255) & ~@as(usize, 255);
        const b = try DeviceBuffer.alloc(d, @max(aligned, 256));
        tot.* += b.len;
        return b;
    }

    pub fn init(d: *const Driver, vc: *const VisionConfig, hidden: u32, cap_patches: u32) !VisScratch {
        const N: usize = @max(cap_patches, 4);
        const VD: usize = vc.hidden;
        const VI: usize = vc.intermediate;
        var tot: u64 = 0;

        var pixels = try mk(d, &tot, N * vis_patch_pad * 2);
        errdefer pixels.free();
        var x = try mk(d, &tot, N * VD * 2);
        errdefer x.free();
        var norm = try mk(d, &tot, N * VD * 2);
        errdefer norm.free();
        var qh = try mk(d, &tot, N * VD * 2);
        errdefer qh.free();
        var kh = try mk(d, &tot, N * VD * 2);
        errdefer kh.free();
        var vh = try mk(d, &tot, N * VD * 2);
        errdefer vh.free();
        var ao = try mk(d, &tot, N * VD * 2);
        errdefer ao.free();
        var work = try mk(d, &tot, N * @max(3 * VD, 2 * VI) * 2);
        errdefer work.free();
        var mid = try mk(d, &tot, N * @max(VI, @as(usize, hidden)) * 2);
        errdefer mid.free();
        var h_pixels = try HostBuffer.alloc(d, N * vis_patch_pad * 2);
        errdefer h_pixels.free();

        return .{
            .cap_patches = @intCast(N),
            .pixels = pixels,
            .x = x,
            .norm = norm,
            .qh = qh,
            .kh = kh,
            .vh = vh,
            .ao = ao,
            .work = work,
            .mid = mid,
            .h_pixels = h_pixels,
            .bytes = tot,
        };
    }

    pub fn deinit(s: *VisScratch) void {
        s.h_pixels.free();
        s.mid.free();
        s.work.free();
        s.ao.free();
        s.vh.free();
        s.kh.free();
        s.qh.free();
        s.norm.free();
        s.x.free();
        s.pixels.free();
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn reqSioqRef(sp: *const sioq_mod.StagedPack, name: []const u8, want_kind: sioq_mod.Kind, want_rows: u32, want_cols: u32) !Ref {
    const t = sp.lookup(name) orelse {
        std.log.err("nemochonk_cuda vision: missing tensor {s}", .{name});
        return error.MissingTensor;
    };
    if (t.kind != want_kind) return error.UnsupportedSioqTier;
    const shape_ok = if (want_cols == 1)
        ((t.rows == want_rows and t.cols == 1) or (t.rows == 1 and t.cols == want_rows))
    else
        (t.rows == want_rows and t.cols == want_cols);
    if (!shape_ok) {
        std.log.err("nemochonk_cuda vision: shape mismatch for {s}: got ({d},{d}), want ({d},{d})", .{ name, t.rows, t.cols, want_rows, want_cols });
        return error.InvalidShape;
    }
    return .{ .ptr = t.data_ptr };
}

fn reqSioqLinear(sp: *const sioq_mod.StagedPack, name: []const u8, want_n: u32, want_k: u32) !DenseWeight {
    const t = sp.lookup(name) orelse {
        std.log.err("nemochonk_cuda vision: missing linear {s}", .{name});
        return error.MissingTensor;
    };
    if (t.rows != want_n or t.cols != want_k) {
        std.log.err("nemochonk_cuda vision: linear shape mismatch for {s}: got ({d},{d}), want ({d},{d})", .{ name, t.rows, t.cols, want_n, want_k });
        return error.InvalidShape;
    }
    return switch (t.kind) {
        .native_bf16 => .{ .bf16 = .{ .w = .{ .ptr = t.data_ptr }, .N = want_n, .K = want_k } },
        .hi6_lut64 => .{ .sioq = .{ .kind = .hi6_lut64, .use_rot = t.use_rot, .rot_ptr = t.rot_ptr, .data_ptr = t.data_ptr, .scale_ptr = t.scale_ptr, .N = want_n, .K = want_k } },
        .hi6_g128 => .{ .sioq = .{ .kind = .hi6_g128, .use_rot = t.use_rot, .rot_ptr = t.rot_ptr, .data_ptr = t.data_ptr, .scale_ptr = t.scale_ptr, .N = want_n, .K = want_k } },
        else => error.UnsupportedSioqTier,
    };
}

/// Bind Pixtral 30-layer ViT vision weights directly from a staged SiOQ pack.
pub fn loadFromSioq(
    gpa: std.mem.Allocator,
    d: *const Driver,
    owned: *wt.Owned,
    sp: *const sioq_mod.StagedPack,
    loader: *const sioq_mod.fmt.SioqLoader,
    c: *const config.Config,
    vc: *const VisionConfig,
) !VisionWeights {
    const VD = vc.hidden;
    const VI = vc.intermediate;
    const H = c.hidden;
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;
    const raw_pc_bytes: usize = @as(usize, VD) * raw_pw * 2;
    const pc_bytes: usize = @as(usize, VD) * vis_patch_pad * 2;

    var pc_raw: ?[]const u8 = null;
    for (loader.descs) |*desc| {
        const dn = desc.nameSlice();
        if (std.mem.eql(u8, dn, "vision_encoder.patch_conv.weight") or
            std.mem.eql(u8, dn, "vision_encoder.patch_conv"))
        {
            if (desc.tier != @backingInt(sioq_mod.fmt.Tier.native_bf16)) return error.UnsupportedSioqTier;
            const views = try loader.tensorViews(desc);
            const raw = views.data orelse return error.MissingTensor;
            if (raw.len != raw_pc_bytes) {
                std.log.err("nemochonk_cuda vision: patch_conv byte size {d} != {d}", .{ raw.len, raw_pc_bytes });
                return error.InvalidShape;
            }
            pc_raw = raw;
            break;
        }
    }
    const src_bytes = pc_raw orelse {
        std.log.err("nemochonk_cuda vision: missing vision_encoder.patch_conv.weight", .{});
        return error.MissingTensor;
    };
    const pc_host = try gpa.alloc(u8, pc_bytes);
    defer gpa.free(pc_host);
    @memset(pc_host, 0);
    for (0..VD) |r| {
        @memcpy(
            pc_host[r * vis_patch_pad * 2 ..][0 .. raw_pw * 2],
            src_bytes[r * raw_pw * 2 ..][0 .. raw_pw * 2],
        );
    }
    const pc_sl = try owned.allocSlice(pc_bytes);
    var pc_buf = DeviceBuffer{ .d = d, .ptr = pc_sl.ptr, .len = pc_bytes, .borrowed = true };
    try pc_buf.upload(0, pc_host);

    const ln_pre = try reqSioqRef(sp, "vision_encoder.ln_pre.weight", .native_bf16, VD, 1);
    const vlayers = try gpa.alloc(VisionLayerWeights, vc.layers);
    errdefer gpa.free(vlayers);

    var b: [128]u8 = undefined;
    for (0..vc.layers) |li| {
        vlayers[li] = .{
            .attn_norm = try reqSioqRef(sp, try fmt(&b, "vision_encoder.transformer.layers.{d}.attention_norm.weight", .{li}), .native_bf16, VD, 1),
            .wq = try reqSioqLinear(sp, try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wq.weight", .{li}), VD, VD),
            .wk = try reqSioqLinear(sp, try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wk.weight", .{li}), VD, VD),
            .wv = try reqSioqLinear(sp, try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wv.weight", .{li}), VD, VD),
            .wo = try reqSioqLinear(sp, try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wo.weight", .{li}), VD, VD),
            .ffn_norm = try reqSioqRef(sp, try fmt(&b, "vision_encoder.transformer.layers.{d}.ffn_norm.weight", .{li}), .native_bf16, VD, 1),
            .w1 = try reqSioqLinear(sp, try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w1.weight", .{li}), VI, VD),
            .w3 = try reqSioqLinear(sp, try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w3.weight", .{li}), VI, VD),
            .w2 = try reqSioqLinear(sp, try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w2.weight", .{li}), VD, VI),
        };
    }

    const pre_proj: ?Ref = if (vc.pre_proj_norm)
        try reqSioqRef(sp, "pre_mm_projector_norm.weight", .native_bf16, VD, 1)
    else
        null;
    const merger = try reqSioqLinear(sp, "patch_merger.merging_layer.weight", VD, VD * 4);
    const a_in = try reqSioqLinear(sp, "vision_language_adapter.w_in.weight", H, VD);
    const a_out = try reqSioqLinear(sp, "vision_language_adapter.w_out.weight", H, H);

    return .{
        .patch_conv = .{ .bf16 = .{ .w = .{ .ptr = pc_sl.ptr }, .N = VD, .K = vis_patch_pad } },
        .ln_pre = ln_pre,
        .layers = vlayers,
        .pre_proj_norm = pre_proj,
        .patch_merger = merger,
        .adapter_in = a_in,
        .adapter_out = a_out,
    };
}

pub fn encodeSlotImages(
    a: std.mem.Allocator,
    d: *const Driver,
    s: Stream,
    k: anytype,
    c: *const config.Config,
    vw: *const VisionWeights,
    vs: *VisScratch,
    vemb: DeviceBuffer,
    vis_spans: *std.ArrayList(VisSpan),
    vis_image_tokens: u32,
    healthy: *std.atomic.Value(bool),
    imgs: []const lanes.stream.Image,
    prompt_len: usize,
    skip_before: u32,
) !void {
    const vc = &(c.vision orelse return error.NemochonkTextOnly);
    vis_spans.clearRetainingCapacity();
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;
    var emb_cursor: u32 = 0;
    var cur_base: u32 = 0;
    var cur_off: u32 = 0;
    var cur_total: u32 = 0;
    var skip_cur = false;
    var last_end: usize = 0;
    for (imgs, 0..) |im, idx| {
        if (im.at < last_end or im.at > prompt_len or im.tokens > prompt_len - im.at) return error.BadImageSpan;
        last_end = @as(usize, im.at) + im.tokens;
        if (im.pixels.len > 0) {
            if (cur_off != cur_total) return error.BadImageSpan;
            if (im.gh < 2 or im.gw < 2 or (im.gh & 1) != 0 or (im.gw & 1) != 0 or im.gh > 110 or im.gw > 110) return error.BadImagePatches;
            const n_patches: u32 = im.gh * im.gw;
            if (n_patches > vs.cap_patches or im.pixels.len != @as(usize, n_patches) * raw_pw) return error.BadImagePatches;
            const total_tok: u32 = (im.gh / 2) * (im.gw / 2);
            var img_end: usize = last_end;
            for (imgs[idx + 1 ..]) |nxt| {
                if (nxt.pixels.len > 0) break;
                img_end = @max(img_end, @as(usize, nxt.at) + nxt.tokens);
            }
            skip_cur = (img_end <= skip_before);
            if (!skip_cur) {
                if (emb_cursor + total_tok > vis_image_tokens) return error.ImageTokensExceeded;
                try encodeVisionImage(d, s, k, c, vc, vw, vs, vemb, emb_cursor, im.pixels, im.gh, im.gw, healthy);
                cur_base = emb_cursor;
                emb_cursor += total_tok;
            }
            cur_off = 0;
            cur_total = total_tok;
        }
        if (cur_off + im.tokens > cur_total) return error.BadImageSpan;
        if (!skip_cur) try vis_spans.append(a, .{ .at = im.at, .tokens = im.tokens, .src_off = cur_base + cur_off });
        cur_off += im.tokens;
    }
    if (cur_off != cur_total) return error.BadImageSpan;
}

pub fn encodeVisionImage(
    d: *const Driver,
    s: Stream,
    k: anytype,
    c: *const config.Config,
    vc: *const VisionConfig,
    vw: *const VisionWeights,
    vs: *VisScratch,
    dst: DeviceBuffer,
    dst_tok_off: u32,
    pixels: []const f32,
    gh: u32,
    gw: u32,
    healthy: *std.atomic.Value(bool),
) !void {
    const N: u32 = gh * gw;
    const tokens: u32 = (gh / 2) * (gw / 2);
    const VD: u32 = vc.hidden;
    const VI: u32 = vc.intermediate;
    const H: u32 = vc.heads;
    const D: u32 = c.hidden;
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;
    const pad_pw: usize = vis_patch_pad;
    const px_elems: usize = @as(usize, N) * pad_pw;
    const p_dst = vs.h_pixels.slice(u16)[0..px_elems];
    for (0..N) |r| {
        const srow = pixels[r * raw_pw .. (r + 1) * raw_pw];
        const drow = p_dst[r * pad_pw .. (r + 1) * pad_pw];
        for (0..raw_pw) |j| drow[j] = ops.f32ToBf16(srow[j]);
        @memset(drow[raw_pw..pad_pw], 0);
    }

    const inner = struct {
        fn run(
            drv: *const Driver,
            st: Stream,
            kk: anytype,
            cfg: *const config.Config,
            vcfg: *const VisionConfig,
            vwt: *const VisionWeights,
            vsc: *VisScratch,
            out_buf: DeviceBuffer,
            out_off: u32,
            n: u32,
            toks: u32,
            vd: u32,
            vi: u32,
            heads: u32,
            dm: u32,
            gw_: u32,
            gh_: u32,
            n_px_bytes: usize,
        ) !void {
            try drv.check(drv.api.cuMemcpyHtoDAsync_v2(vsc.pixels.ptr, vsc.h_pixels.bytes.ptr, n_px_bytes, st.handle), "cuMemcpyHtoDAsync(vision)");
            const r_pixels = Ref.fromBuf(vsc.pixels);
            const r_x = Ref.fromBuf(vsc.x);
            const r_norm = Ref.fromBuf(vsc.norm);
            const r_qh = Ref.fromBuf(vsc.qh);
            const r_kh = Ref.fromBuf(vsc.kh);
            const r_vh = Ref.fromBuf(vsc.vh);
            const r_ao = Ref.fromBuf(vsc.ao);
            const r_work = Ref.fromBuf(vsc.work);
            const r_mid = Ref.fromBuf(vsc.mid);

            try kk.dense(st, r_pixels, vwt.patch_conv, r_norm, false, DenseArgs{ .K = vis_patch_pad, .N = vd, .rows = n, .x_stride = vis_patch_pad, .y_stride = vd });
            try ops.rmsNorm(&kk.vis, st, r_norm, vwt.ln_pre, r_x, n, vd, cfg.norm_eps);

            const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(vcfg.head_dim)));
            for (vwt.layers) |*vl| {
                try ops.rmsNorm(&kk.vis, st, r_x, vl.attn_norm, r_norm, n, vd, cfg.norm_eps);
                try kk.dense(st, r_norm, vl.wq, r_work, false, DenseArgs{ .K = vd, .N = vd, .rows = n, .x_stride = vd, .y_stride = 3 * vd });
                try kk.dense(st, r_norm, vl.wk, r_work.at(@as(usize, vd) * 2), false, DenseArgs{ .K = vd, .N = vd, .rows = n, .x_stride = vd, .y_stride = 3 * vd });
                try kk.dense(st, r_norm, vl.wv, r_work.at(@as(usize, 2 * vd) * 2), false, DenseArgs{ .K = vd, .N = vd, .rows = n, .x_stride = vd, .y_stride = 3 * vd });
                try ops.rope2dPack(&kk.vis, st, r_work, r_qh, r_kh, r_vh, n, heads, gw_, vcfg.rope_theta);
                try ops.attn(&kk.vis, st, r_qh, r_kh, r_vh, r_ao, n, heads, attn_scale);
                try kk.dense(st, r_ao, vl.wo, r_work, false, DenseArgs{ .K = vd, .N = vd, .rows = n, .x_stride = vd, .y_stride = vd });
                try ops.addRmsNorm(&kk.vis, st, r_x, r_work, vl.ffn_norm, r_norm, n, vd, cfg.norm_eps);
                try kk.dense(st, r_norm, vl.w1, r_work, false, DenseArgs{ .K = vd, .N = vi, .rows = n, .x_stride = vd, .y_stride = 2 * vi });
                try kk.dense(st, r_norm, vl.w3, r_work.at(@as(usize, vi) * 2), false, DenseArgs{ .K = vd, .N = vi, .rows = n, .x_stride = vd, .y_stride = 2 * vi });
                try ops.swiglu(&kk.vis, st, r_work, r_mid, n, vi);
                try kk.dense(st, r_mid, vl.w2, r_ao, false, DenseArgs{ .K = vi, .N = vd, .rows = n, .x_stride = vi, .y_stride = vd });
                try ops.addInplace(&kk.vis, st, r_x, r_ao, n, vd);
            }

            const proj_in: Ref = if (vwt.pre_proj_norm) |pn| blk: {
                try ops.rmsNorm(&kk.vis, st, r_x, pn, r_norm, n, vd, cfg.norm_eps);
                break :blk r_norm;
            } else r_x;
            try ops.patchMerge(&kk.vis, st, proj_in, r_work, gh_, gw_, vd);
            try kk.dense(st, r_work, vwt.patch_merger, r_ao, false, DenseArgs{ .K = vd * 4, .N = vd, .rows = toks, .x_stride = vd * 4, .y_stride = vd });
            try kk.dense(st, r_ao, vwt.adapter_in, r_mid, false, DenseArgs{ .K = vd, .N = dm, .rows = toks, .x_stride = vd, .y_stride = dm });
            try ops.geluTanh(&kk.vis, st, r_mid, (toks * dm) / 4);
            try kk.dense(st, r_mid, vwt.adapter_out, Ref.fromBuf(out_buf).at(@as(usize, out_off) * dm * 2), false, DenseArgs{ .K = dm, .N = dm, .rows = toks, .x_stride = dm, .y_stride = dm });
            try st.synchronize();
        }
    }.run;

    inner(d, s, k, c, vc, vw, vs, dst, dst_tok_off, N, tokens, VD, VI, H, D, gw, gh, px_elems * 2) catch |err| {
        std.log.err("nemochonk_cuda: vision encoder failed ({s})", .{@errorName(err)});
        healthy.store(false, .release);
        return err;
    };
}

pub fn scatterSpans(
    vf: *const Funcs,
    s: Stream,
    streams: Ref,
    vis: ScatterOpts,
    rows: u32,
    D: u32,
) !bool {
    const vemb = vis.emb orelse return false;
    if (vis.spans.len == 0) return false;
    const chunk_end = vis.chunk_start + rows;
    var any = false;
    for (vis.spans) |sp| {
        const s_beg = @max(vis.chunk_start, sp.at);
        const s_end = @min(chunk_end, sp.at + sp.tokens);
        if (s_end <= s_beg) continue;
        const count = s_end - s_beg;
        var args = Args{};
        args.add(vemb.ptr);
        args.add(streams.ptr);
        args.add(ScatterVisArgs{ .count = count, .D = D, .dst_off = s_beg - vis.chunk_start, .src_off = sp.src_off + (s_beg - sp.at) });
        try launch(vf.scatter_vis_wide, .{ .grid = .{ .x = ((D >> 3) + 255) / 256, .y = count }, .block = .{ .x = 256 } }, s, &args);
        any = true;
    }
    return any;
}

test {
    _ = ops;
}
