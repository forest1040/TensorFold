//! Live Metal verification of !has_nax fallback, chunked fused EXL3 prefill, and DFlash-2 Q4/Q6_g64 NAX kernels.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

const proj = mg.exl3_weights.proj;
const f32ToBf16 = mg.exl3_weights.f32ToBf16;

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn fillBf16(rng: std.Random, buf: mtl.Buffer, count: usize, scale: f32) void {
    for (buf.slice(u16, count)) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn allocExl3(
    a: std.mem.Allocator,
    dev: mtl.Device,
    owned: *std.ArrayList(mtl.Buffer),
    rng: std.Random,
    k_dim: usize,
    n_dim: usize,
    halves: u16,
    book: mg.exl3_weights.format.Codebook,
    shared_suh: ?mtl.Buffer,
) !mg.exl3_weights.Exl3Mat {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const fmt = mg.exl3_weights.format;
    const w = fmt.Width{ .halves = halves };
    const t_words = (k_dim / 16) * (n_dim / 16) * w.tileWords();
    const t_buf = try dev.buffer(t_words * 2, opts);
    try owned.append(a, t_buf);
    for (t_buf.slice(i16, t_words)) |*x| x.* = rng.int(i16);

    const suh_buf = if (shared_suh) |s| s else blk: {
        const b = try dev.buffer(k_dim * 2, opts);
        try owned.append(a, b);
        for (b.slice(f16, k_dim)) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.2);
        break :blk b;
    };
    const svh_buf = try dev.buffer(n_dim * 2, opts);
    try owned.append(a, svh_buf);
    for (svh_buf.slice(f16, n_dim)) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.2);

    return .{
        .mat = .{
            .trellis = .{ .buffer = t_buf, .offset = 0 },
            .suh = .{ .buffer = suh_buf, .offset = 0 },
            .svh = .{ .buffer = svh_buf, .offset = 0 },
            .k = k_dim,
            .n = n_dim,
            .width = w,
            .codebook = book,
            .suh_format = .f16,
            .svh_format = .f16,
        },
    };
}

fn cloneModel(a: std.mem.Allocator, src: *const mg.weights.Model) !mg.weights.Model {
    const layers = try a.alloc(mg.weights.Layer, src.layers.len);
    @memcpy(layers, src.layers);
    var dst = src.*;
    dst.layers = layers;
    return dst;
}

fn makeSynthExl3Model(
    a: std.mem.Allocator,
    dev: mtl.Device,
    owned: *std.ArrayList(mtl.Buffer),
    seed: u64,
) !struct { model: mg.weights.Model, lm_bf16: mg.store.Ref } {
    const H: u32 = 256;
    const I: u32 = 512;
    const NH: u32 = 4;
    const NKV: u32 = 2;
    const HD: u32 = 128;
    const Q: u32 = NH * HD;
    const KV: u32 = NKV * HD;
    const V: u32 = 64;
    const V_PAD: u32 = 128;

    var cfg = mg.config.Config{
        .layers = 2,
        .hidden = H,
        .intermediate = I,
        .n_heads = NH,
        .n_kv = NKV,
        .head_dim = HD,
        .vocab = V,
        .max_pos = 32,
        .sliding_window = 8,
        .rms_norm_eps = 1e-6,
        .post_norm_eps = 1e-5,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.2,
        .final_logit_softcapping = 20.0,
        .full_count = 1,
        .sliding_count = 1,
    };
    cfg.is_full[1] = true;
    cfg.layer_kv_idx[0] = 0;
    cfg.layer_kv_idx[1] = 0;
    cfg.rope_theta[0] = 500000.0;
    cfg.rope_theta[1] = 0.0;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const makeBf = struct {
        fn go(alloc: std.mem.Allocator, d: mtl.Device, list: *std.ArrayList(mtl.Buffer), r: std.Random, count: usize, s: f32) !mg.store.Ref {
            const b = try d.buffer(count * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            try list.append(alloc, b);
            fillBf16(r, b, count, s);
            return .{ .buf = b, .off = 0 };
        }
    }.go;

    const layers = try a.alloc(mg.weights.Layer, 2);
    errdefer a.free(layers);
    for (layers, 0..) |*lay, li| {
        const sh_qkvg = (li == 0);
        const sh_gu = (li == 1);
        const q_em = try allocExl3(a, dev, owned, rng, H, Q, 6, .mcg, null);
        const q_suh: ?mtl.Buffer = if (sh_qkvg) q_em.mat.suh.buffer else null;
        const g_em = try allocExl3(a, dev, owned, rng, H, I, 7, .mul1, null);
        const g_suh: ?mtl.Buffer = if (sh_gu) g_em.mat.suh.buffer else null;
        lay.* = .{
            .input_norm = try makeBf(a, dev, owned, rng, H, 0.2),
            .q_proj = .{ .exl3 = q_em },
            .k_proj = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, KV, 8, .mcg, q_suh) },
            .v_proj = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, KV, 10, .mul1, q_suh) },
            .gate_proj = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, Q, 8, .mcg, q_suh) },
            .o_proj = .{ .exl3 = try allocExl3(a, dev, owned, rng, Q, H, 10, .mul1, null) },
            .post_attn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
            .pre_ffn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
            .mlp_gate = .{ .exl3 = g_em },
            .mlp_up = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, I, 8, .mul1, g_suh) },
            .mlp_down = .{ .exl3 = try allocExl3(a, dev, owned, rng, I, H, 12, .mcg, null) },
            .post_ffn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
            .shared_qkvg_suh = sh_qkvg,
            .shared_gu_suh = sh_gu,
        };
    }

    const model = mg.weights.Model{
        .a = a,
        .c = cfg,
        .embed = try makeBf(a, dev, owned, rng, V * H, 0.5),
        .final_norm = try makeBf(a, dev, owned, rng, H, 1.0),
        .lm_head = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, V_PAD, 12, .mul1, null) },
        .layers = layers,
        .has_exl3 = true,
    };
    const lm_bf16 = try makeBf(a, dev, owned, rng, V * H, 0.1);
    return .{ .model = model, .lm_bf16 = lm_bf16 };
}

test "Muse Glimmer !has_nax Metal 3.2 EXL3 fallback matches Metal 4 NAX forward path" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    const a = std.testing.allocator;
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }

    const built = try makeSynthExl3Model(a, dev, &owned, 0x32_FA11_BAC4);
    var m_fb = built.model;
    defer m_fb.deinit();
    var m_nax = try cloneModel(a, &m_fb);
    defer m_nax.deinit();

    // Metal 3.2 fallback dispatcher: explicitly disable NAX (ex_fb.nax == null) and leave trellis un-repacked.
    var ex_fb = try mg.exl3.Gpu.init(a, dev);
    defer ex_fb.deinit();
    if (ex_fb.nax) |*np| {
        np.deinit();
        ex_fb.nax = null;
    }
    try std.testing.expect(!mg.exl3_fuse.canUseFused(&m_fb, &ex_fb, 4));

    // Metal 4 NAX reference dispatcher on cloned model.
    const mats = try m_nax.collectExl3(a);
    defer a.free(mats);
    var ex_nax = try mg.exl3.Gpu.initForModel(a, dev, q, mats);
    defer ex_nax.deinit();

    const cfg = m_fb.c;
    const H = cfg.hidden;
    const V = cfg.vocab;
    const lm_fb_exl3 = m_fb.lm_head;
    const lm_nax_exl3 = m_nax.lm_head;

    for ([_]bool{ true, false }) |use_exl3_lmh| {
        m_fb.lm_head = if (use_exl3_lmh) lm_fb_exl3 else .{ .bf16 = built.lm_bf16 };
        m_nax.lm_head = if (use_exl3_lmh) lm_nax_exl3 else .{ .bf16 = built.lm_bf16 };
        const lstride = m_fb.lmHeadStride();

        for ([_][2]u32{ .{ 1, 1 }, .{ 4, 4 }, .{ 4, 2 } }) |rl| {
            const rows = rl[0];
            const lrows = rl[1];
            var st_fb = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 16, .ring_size = 16 });
            defer st_fb.deinit();
            var st_nax = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 16, .ring_size = 16 });
            defer st_nax.deinit();
            var sc_fb = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
            defer sc_fb.deinit();
            var sc_nax = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
            defer sc_nax.deinit();
            sc_fb.rows = rows;
            sc_nax.rows = rows;
            sc_fb.single_slot = true;
            sc_nax.single_slot = true;
            for (0..rows) |r| {
                const id: u32 = @intCast((r * 11 + 3) % V);
                sc_fb.ids.slice(u32, rows)[r] = id;
                sc_nax.ids.slice(u32, rows)[r] = id;
                sc_fb.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = @intCast(r) };
                sc_nax.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = @intCast(r) };
            }

            const c0 = q.commandBuffer();
            const e0 = c0.compute(.concurrent);
            mg.forward.encode(&m_fb, &k, &st_fb, &sc_fb, e0, .{ .logits_rows = lrows, .exl3_gpu = &ex_fb });
            e0.end();
            c0.commit();
            c0.wait();
            try std.testing.expect(c0.failure() == null);

            if (ex_nax.nax == null) continue;
            const c1 = q.commandBuffer();
            const e1 = c1.compute(.concurrent);
            mg.forward.encode(&m_nax, &k, &st_nax, &sc_nax, e1, .{ .logits_rows = lrows, .exl3_gpu = &ex_nax });
            e1.end();
            c1.commit();
            c1.wait();
            try std.testing.expect(c1.failure() == null);

            // Check hidden parity (f64 cosine & max abs diff) and logit / argmax parity.
            const h_fb = sc_fb.h.slice(u16, rows * H);
            const h_nx = sc_nax.h.slice(u16, rows * H);
            var h_max: f64 = 0.0;
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (h_fb, h_nx) |u, v| {
                const fu: f64 = bf16ToF32(u);
                const fv: f64 = bf16ToF32(v);
                h_max = @max(h_max, @abs(fu - fv));
                dot += fu * fv;
                na += fu * fu;
                nb += fv * fv;
            }
            const h_cos = dot / (@sqrt(na) * @sqrt(nb));
            try std.testing.expect(h_cos > 0.9999);
            try std.testing.expect(h_max < 0.08);

            var log_max: f64 = 0.0;
            for (0..lrows) |r| {
                const a_row = sc_fb.logits.slice(f32, lrows * lstride)[r * lstride ..][0..V];
                const b_row = sc_nax.logits.slice(f32, lrows * lstride)[r * lstride ..][0..V];
                for (a_row, b_row) |x, y| {
                    try std.testing.expect(std.math.isFinite(x));
                    log_max = @max(log_max, @abs(@as(f64, x) - @as(f64, y)));
                }
            }
            try std.testing.expect(log_max < 0.05);
            try std.testing.expectEqualSlices(u32, sc_nax.tokens.slice(u32, lrows), sc_fb.tokens.slice(u32, lrows));
        }
    }
    m_fb.lm_head = lm_fb_exl3;
    m_nax.lm_head = lm_nax_exl3;
}

test "Muse Glimmer chunked fused EXL3 prefill is 0-ULP bit-identical to unfused path" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    if (!dev.tensorUnits()) return error.SkipZigTest;
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();
    var k_unfused = k;
    k_unfused.exl3_fuse = null;

    const a = std.testing.allocator;
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }
    const built = try makeSynthExl3Model(a, dev, &owned, 0xC404_5EED);
    var model = built.model;
    defer model.deinit();

    const mats = try model.collectExl3(a);
    defer a.free(mats);
    var ex = try mg.exl3.Gpu.initForModel(a, dev, q, mats);
    defer ex.deinit();

    // Shrink ex.scratch to 24 KiB to force chunked fused prefill on rows=6 (peak_bytes > 24 KiB).
    const orig_scratch = ex.scratch;
    const tiny_scratch = try dev.buffer(24 * 1024, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    defer tiny_scratch.deinit();
    ex.scratch = tiny_scratch;
    defer ex.scratch = orig_scratch;

    const cfg = model.c;
    const rows: u32 = 6;
    const lrows: u32 = 2;
    const lstride = model.lmHeadStride();
    try std.testing.expect(mg.exl3_fuse.canUseFused(&model, &ex, rows));

    var st_u = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 16, .ring_size = 16 });
    defer st_u.deinit();
    var st_f = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 16, .ring_size = 16 });
    defer st_f.deinit();
    var sc_u = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
    defer sc_u.deinit();
    var sc_f = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
    defer sc_f.deinit();
    sc_u.rows = rows;
    sc_f.rows = rows;
    sc_u.single_slot = true;
    sc_f.single_slot = true;
    for (0..rows) |r| {
        const id: u32 = @intCast((r * 7 + 1) % cfg.vocab);
        sc_u.ids.slice(u32, rows)[r] = id;
        sc_f.ids.slice(u32, rows)[r] = id;
        sc_u.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = @intCast(r) };
        sc_f.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = @intCast(r) };
    }

    const c_u = q.commandBuffer();
    const e_u = c_u.compute(.concurrent);
    mg.forward.encode(&model, &k_unfused, &st_u, &sc_u, e_u, .{ .logits_rows = lrows, .exl3_gpu = &ex });
    e_u.end();
    c_u.commit();
    c_u.wait();
    try std.testing.expect(c_u.failure() == null);

    const c_f = q.commandBuffer();
    const e_f = c_f.compute(.concurrent);
    mg.forward.encode(&model, &k, &st_f, &sc_f, e_f, .{ .logits_rows = lrows, .exl3_gpu = &ex });
    e_f.end();
    c_f.commit();
    c_f.wait();
    try std.testing.expect(c_f.failure() == null);

    try std.testing.expectEqualSlices(u16, sc_u.h.slice(u16, rows * cfg.hidden), sc_f.h.slice(u16, rows * cfg.hidden));
    try std.testing.expectEqualSlices(u32, sc_u.tokens.slice(u32, lrows), sc_f.tokens.slice(u32, lrows));
    for (0..lrows) |r| {
        const u_row = sc_u.logits.slice(u32, lrows * lstride)[r * lstride ..][0..cfg.vocab];
        const f_row = sc_f.logits.slice(u32, lrows * lstride)[r * lstride ..][0..cfg.vocab];
        try std.testing.expectEqualSlices(u32, u_row, f_row);
    }
}

test "Muse Glimmer DFlash-2 Q4_g64 SWAR affine NAX ks4/ks8/gu_swiglu match FP64 reference" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    if (!dev.tensorUnits()) return error.SkipZigTest;
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var pipes = try mg.dflash2.DfPipelines.init(dev, lib);
    defer pipes.deinit();

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const M: u32 = 15;
    const K: u32 = 512;
    const N: u32 = 64;
    var prng = std.Random.DefaultPrng.init(0xD4F6_2026);
    const rng = prng.random();

    const x_buf = try dev.buffer(@as(usize, M) * K * 2, opts);
    defer x_buf.deinit();
    const wg_buf = try dev.buffer(@as(usize, N) * K * 2, opts);
    defer wg_buf.deinit();
    const wu_buf = try dev.buffer(@as(usize, N) * K * 2, opts);
    defer wu_buf.deinit();
    fillBf16(rng, x_buf, M * K, 1.0);
    fillBf16(rng, wg_buf, N * K, 0.5);
    fillBf16(rng, wu_buf, N * K, 0.5);

    const x_sl = x_buf.slice(u16, M * K);
    const wg_sl = wg_buf.slice(u16, N * K);
    const wu_sl = wu_buf.slice(u16, N * K);

    var ref_g: [M * N]f64 = undefined;
    var ref_act: [M * N]f64 = undefined;
    for (0..M) |r| {
        for (0..N) |c| {
            var sg: f64 = 0.0;
            var su: f64 = 0.0;
            for (0..K) |j| {
                const xv: f64 = bf16ToF32(x_sl[r * K + j]);
                sg += xv * bf16ToF32(wg_sl[c * K + j]);
                su += xv * bf16ToF32(wu_sl[c * K + j]);
            }
            ref_g[r * N + c] = sg;
            ref_act[r * N + c] = (sg / (1.0 + @exp(-sg))) * su;
        }
    }

    const bits = mg.dflash2.PackBits.q4;
    const elems: usize = @as(usize, N) * K;
    const wgp = try dev.buffer(bits.wpBytes(elems), opts);
    defer wgp.deinit();
    const sgp = try dev.buffer(bits.spBytes(elems), opts);
    defer sgp.deinit();
    const wup = try dev.buffer(bits.wpBytes(elems), opts);
    defer wup.deinit();
    const sup = try dev.buffer(bits.spBytes(elems), opts);
    defer sup.deinit();
    const y_f32 = try dev.buffer(@as(usize, M) * N * 4, opts);
    defer y_f32.deinit();
    const y_bf = try dev.buffer(@as(usize, M) * N * 2, opts);
    defer y_bf.deinit();
    const y_ks8 = try dev.buffer(@as(usize, M) * N * 2, opts);
    defer y_ks8.deinit();
    const act_bf = try dev.buffer(@as(usize, M) * N * 2, opts);
    defer act_bf.deinit();

    const cmd = q.commandBuffer();
    const enc = cmd.compute(.concurrent);
    const qp = pipes.quantPipe(bits).?;
    for ([_]struct { src: mtl.Buffer, wp: mtl.Buffer, sp: mtl.Buffer }{
        .{ .src = wg_buf, .wp = wgp, .sp = sgp },
        .{ .src = wu_buf, .wp = wup, .sp = sup },
    }) |it| {
        enc.setPipeline(qp);
        enc.setBuffer(it.src, 0, 0);
        enc.setBuffer(it.wp, 0, 1);
        enc.setBuffer(it.sp, 0, 2);
        enc.setValue(mg.dflash2.Q8SetupArgs{ .N = N, .K = K }, 3);
        enc.dispatchGroups(mtl.Size.of(K / 64, N / 16, 1), mtl.Size.of(128, 1, 1));
    }
    enc.barrier();
    const da = mg.kernels.DenseArgs{ .K = K, .N = N, .rows = M, .x_stride = K, .y_stride = N };
    enc.setPipeline(pipes.densePipe(bits, true).?);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(wgp, 0, 1);
    enc.setBuffer(sgp, 0, 2);
    enc.setBuffer(y_f32, 0, 3);
    enc.setValue(da, 4);
    enc.dispatchGroups(mtl.Size.of(N / bits.denseBn(), 1, 1), mtl.Size.of(128, 1, 1));

    enc.setPipeline(pipes.densePipe(bits, false).?);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(wgp, 0, 1);
    enc.setBuffer(sgp, 0, 2);
    enc.setBuffer(y_bf, 0, 3);
    enc.setValue(da, 4);
    enc.dispatchGroups(mtl.Size.of(N / bits.denseBn(), 1, 1), mtl.Size.of(128, 1, 1));

    enc.setPipeline(pipes.denseKs8Pipe(bits).?);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(wgp, 0, 1);
    enc.setBuffer(sgp, 0, 2);
    enc.setBuffer(y_ks8, 0, 3);
    enc.setValue(da, 4);
    enc.dispatchGroups(mtl.Size.of(N / bits.denseBn(), 1, 1), mtl.Size.of(256, 1, 1));

    enc.setPipeline(pipes.guSwigluPipe(bits).?);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(wgp, 0, 1);
    enc.setBuffer(sgp, 0, 2);
    enc.setBuffer(wup, 0, 3);
    enc.setBuffer(sup, 0, 4);
    enc.setBuffer(act_bf, 0, 5);
    enc.setValue(da, 6);
    enc.dispatchGroups(mtl.Size.of(N / 16, 1, 1), mtl.Size.of(128, 1, 1));

    enc.end();
    cmd.commit();
    cmd.wait();
    try std.testing.expect(cmd.failure() == null);

    const yf = y_f32.slice(f32, M * N);
    const yb = y_bf.slice(u16, M * N);
    const y8 = y_ks8.slice(u16, M * N);
    const ab = act_bf.slice(u16, M * N);
    var dot_g: f64 = 0.0;
    var ng_a: f64 = 0.0;
    var ng_b: f64 = 0.0;
    var dot_a: f64 = 0.0;
    var na_a: f64 = 0.0;
    var na_b: f64 = 0.0;
    for (0..M * N) |i| {
        try std.testing.expectApproxEqAbs(yf[i], bf16ToF32(yb[i]), @max(0.05, @abs(yf[i]) * 0.02));
        try std.testing.expectApproxEqAbs(yf[i], bf16ToF32(y8[i]), @max(0.05, @abs(yf[i]) * 0.02));
        dot_g += @as(f64, yf[i]) * ref_g[i];
        ng_a += @as(f64, yf[i]) * @as(f64, yf[i]);
        ng_b += ref_g[i] * ref_g[i];
        const av: f64 = bf16ToF32(ab[i]);
        dot_a += av * ref_act[i];
        na_a += av * av;
        na_b += ref_act[i] * ref_act[i];
    }
    try std.testing.expect(dot_g / (@sqrt(ng_a) * @sqrt(ng_b)) > 0.994);
    try std.testing.expect(dot_a / (@sqrt(na_a) * @sqrt(na_b)) > 0.990);
}

fn cpuFwht128(v: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = v[i + j];
                const b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const inv_sqrt128: f32 = 0.088388347648318443;
    for (v) |*x| x.* *= inv_sqrt128;
}

test "Muse Glimmer mg_sioq dequant_bf16 HI6_LUT64 and HSQ4_GAUSS_G16 0-ULP parity (rot off/on)" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var pipes = try mg.sioq.Pipelines.init(dev, lib);
    defer pipes.deinit();

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const N: u32 = 24;
    const K: u32 = 256;
    const nb: u32 = K >> 7;
    const row0: u32 = 5;
    const want_rows: u32 = 16;
    var prng = std.Random.DefaultPrng.init(0x5100_98DE_0001);
    const rng = prng.random();

    const rot_buf = try dev.buffer(K * 4, opts);
    defer rot_buf.deinit();
    mg.sioq_weights.genRotSigns(0xCAFEBABE_12345678, rot_buf.slice(f32, K));
    const dummy_rot = try dev.buffer(16, opts);
    defer dummy_rot.deinit();
    @memset(dummy_rot.contents()[0..16], 0);
    const dst_buf = try dev.buffer(@as(usize, want_rows) * K * 2, opts);
    defer dst_buf.deinit();

    // 1. HI6_LUT64 test (codes: [N, K*3/4], scales: [64] lut + [N*nb] f16)
    const hi_lo: usize = K >> 1;
    const hi_hi: usize = K >> 2;
    const hi_row_bytes: usize = hi_lo + hi_hi;
    const hi_codes = try dev.buffer(@as(usize, N) * hi_row_bytes, opts);
    defer hi_codes.deinit();
    const hi_scales = try dev.buffer(64 + @as(usize, N) * nb * 2, opts);
    defer hi_scales.deinit();
    rng.bytes(hi_codes.contents()[0 .. @as(usize, N) * hi_row_bytes]);
    for (hi_scales.contents()[0..64], 0..) |*b, idx| {
        const v: i8 = @intCast(@as(i32, @intCast(idx)) * 3 - 96);
        b.* = @bitCast(v);
    }
    const hi_f16 = @as([*]u16, @ptrCast(@alignCast(hi_scales.contents() + 64)));
    for (0..@as(usize, N) * nb) |i| {
        const sc: f16 = @floatCast((rng.float(f32) * 0.05) + 0.001);
        hi_f16[i] = @bitCast(sc);
    }
    var hi_unpacked: [N * K]i8 = undefined;
    try mg.sioq_weights.unpackHi6Lut64I8(
        hi_codes.contents()[0 .. @as(usize, N) * hi_row_bytes],
        hi_scales.contents()[0 .. 64 + @as(usize, N) * nb * 2],
        N,
        K,
        &hi_unpacked,
    );

    // 2. HSQ4_GAUSS_G16 test (codes: [N, K/2], scales: [N] f16 + [N, K/32] u8)
    const hsq_codes = try dev.buffer(@as(usize, N) * (K >> 1), opts);
    defer hsq_codes.deinit();
    const hsq_scales = try dev.buffer(@as(usize, N) * 2 + @as(usize, N) * (K >> 5), opts);
    defer hsq_scales.deinit();
    rng.bytes(hsq_codes.contents()[0 .. @as(usize, N) * (K >> 1)]);
    const hsq_super = hsq_scales.slice(u16, N);
    for (hsq_super) |*s| {
        const sc: f16 = @floatCast((rng.float(f32) * 0.04) + 0.001);
        s.* = @bitCast(sc);
    }
    rng.bytes(hsq_scales.contents()[@as(usize, N) * 2 .. @as(usize, N) * 2 + @as(usize, N) * (K >> 5)]);
    var hsq_unpacked: [N * K]i8 = undefined;
    try mg.sioq_weights.unpackHsq4G16I8(
        hsq_codes.contents()[0 .. @as(usize, N) * (K >> 1)],
        hsq_scales.contents()[0 .. @as(usize, N) * 2 + @as(usize, N) * (K >> 5)],
        N,
        K,
        &hsq_unpacked,
    );

    for ([_]mg.sioq_weights.Kind{ .hi6_lut64, .hsq4_gauss_g16 }) |kind| {
        for ([_]bool{ false, true }) |use_rot| {
            const mat = mg.sioq_weights.SioqMat{
                .kind = kind,
                .blk128 = (kind == .hi6_lut64),
                .use_rot = use_rot,
                .rot_seed_right = if (use_rot) 0xCAFEBABE_12345678 else 0,
                .n = N,
                .k = K,
                .codes = .{ .buf = if (kind == .hi6_lut64) hi_codes else hsq_codes, .off = 0 },
                .scales = .{ .buf = if (kind == .hi6_lut64) hi_scales else hsq_scales, .off = 0 },
                .rot_signs = if (use_rot) .{ .buf = rot_buf, .off = 0 } else null,
            };
            const cmd = q.commandBuffer();
            const enc = cmd.compute(.serial);
            pipes.encodeDequantRowsBf16(enc, mat, dummy_rot, dst_buf, row0, want_rows);
            enc.end();
            cmd.commit();
            cmd.wait();
            try std.testing.expect(cmd.failure() == null);

            const got = dst_buf.slice(u16, @as(usize, want_rows) * K);
            const signs = rot_buf.slice(f32, K);
            for (0..want_rows) |lr| {
                const r = row0 + lr;
                for (0..nb) |kb| {
                    const ws: f32 = if (kind == .hi6_lut64)
                        @floatCast(@as(f16, @bitCast(hi_f16[r * nb + kb])))
                    else
                        @floatCast(@as(f16, @bitCast(hsq_super[r])));
                    var blk: [128]f32 = undefined;
                    for (0..128) |j| {
                        const qi: i8 = if (kind == .hi6_lut64)
                            hi_unpacked[r * K + kb * 128 + j]
                        else
                            hsq_unpacked[r * K + kb * 128 + j];
                        blk[j] = @as(f32, @floatFromInt(qi)) * ws;
                    }
                    if (use_rot) {
                        cpuFwht128(&blk);
                        for (0..128) |j| blk[j] *= signs[kb * 128 + j];
                    }
                    for (0..128) |j| {
                        const want_bf = f32ToBf16(blk[j]);
                        const got_bf = got[lr * K + kb * 128 + j];
                        try std.testing.expectEqual(want_bf, got_bf);
                    }
                }
            }
        }
    }
}
