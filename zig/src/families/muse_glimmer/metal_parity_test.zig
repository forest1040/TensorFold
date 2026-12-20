//! Live Apple Silicon Metal 4 head_dim=128 GPU parity, 0-ULP decode==verify, and tanh clamp tests.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

const H: u32 = 256;
const I: u32 = 512;
const NH: u32 = 4;
const NKV: u32 = 2;
const HD: u32 = 128;
const QDIM: u32 = NH * HD;
const KVDIM: u32 = NKV * HD;
const V: u32 = 64;
const NL: u32 = 4;
const SWA: u32 = 3;

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn rbf(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

fn tinyConfig() mg.config.Config {
    var c = mg.config.Config{
        .layers = NL,
        .hidden = H,
        .intermediate = I,
        .n_heads = NH,
        .n_kv = NKV,
        .head_dim = HD,
        .vocab = V,
        .max_pos = 32,
        .sliding_window = SWA,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.19611613513818404,
        .final_logit_softcapping = 20.0,
        .full_count = 1,
        .sliding_count = 3,
    };
    c.is_full[3] = true;
    c.layer_kv_idx[0] = 0;
    c.layer_kv_idx[1] = 1;
    c.layer_kv_idx[2] = 2;
    c.layer_kv_idx[3] = 0;
    c.rope_theta[0] = 500000.0;
    c.rope_theta[1] = 500000.0;
    c.rope_theta[2] = 500000.0;
    c.rope_theta[3] = 0.0;
    return c;
}

const SynthWeights = struct {
    buf: mtl.Buffer,
    data: []u16,
    model: mg.weights.Model,
    embed_off: usize,
    final_off: usize,
    lm_off: usize,
    layer_offs: [NL][12]usize,

    fn init(a: std.mem.Allocator, dev: mtl.Device, c: mg.config.Config) !SynthWeights {
        var cur: usize = 0;
        const allocOff = struct {
            fn take(p: *usize, elems: usize) usize {
                const off = p.*;
                p.* = (off + elems + 15) & ~@as(usize, 15);
                return off;
            }
        }.take;

        const embed_off = allocOff(&cur, V * H);
        const final_off = allocOff(&cur, H);
        const lm_off = allocOff(&cur, V * H);
        var loffs: [NL][12]usize = undefined;
        for (0..NL) |li| {
            loffs[li] = .{
                allocOff(&cur, H),
                allocOff(&cur, QDIM * H),
                allocOff(&cur, KVDIM * H),
                allocOff(&cur, KVDIM * H),
                allocOff(&cur, QDIM * H),
                allocOff(&cur, H * QDIM),
                allocOff(&cur, H),
                allocOff(&cur, H),
                allocOff(&cur, I * H),
                allocOff(&cur, I * H),
                allocOff(&cur, H * I),
                allocOff(&cur, H),
            };
        }

        const buf = try dev.buffer(cur * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer buf.deinit();
        const data = buf.slice(u16, cur);
        var prng = std.Random.DefaultPrng.init(0x51a7_4210);
        const rng = prng.random();
        for (data) |*cell| {
            const v = (rng.float(f32) * 2.0 - 1.0) * 0.08;
            cell.* = f32ToBf16(v);
        }
        // Keep norm weights near small offsets / 1.0 for clean conditioning.
        for (0..H) |d| data[final_off + d] = f32ToBf16(0.9 + 0.2 * rng.float(f32));

        const layers = try a.alloc(mg.weights.Layer, NL);
        errdefer a.free(layers);
        const refAt = struct {
            fn f(b: mtl.Buffer, off: usize) mg.store.Ref {
                return .{ .buf = b, .off = off * 2 };
            }
        }.f;
        const linAt = struct {
            fn f(b: mtl.Buffer, off: usize) mg.weights.Linear {
                return .{ .bf16 = .{ .buf = b, .off = off * 2 } };
            }
        }.f;
        for (0..NL) |li| {
            layers[li] = .{
                .input_norm = refAt(buf, loffs[li][0]),
                .q_proj = linAt(buf, loffs[li][1]),
                .k_proj = linAt(buf, loffs[li][2]),
                .v_proj = linAt(buf, loffs[li][3]),
                .gate_proj = linAt(buf, loffs[li][4]),
                .o_proj = linAt(buf, loffs[li][5]),
                .post_attn_norm = refAt(buf, loffs[li][6]),
                .pre_ffn_norm = refAt(buf, loffs[li][7]),
                .mlp_gate = linAt(buf, loffs[li][8]),
                .mlp_up = linAt(buf, loffs[li][9]),
                .mlp_down = linAt(buf, loffs[li][10]),
                .post_ffn_norm = refAt(buf, loffs[li][11]),
            };
        }
        return .{
            .buf = buf,
            .data = data,
            .model = .{
                .a = a,
                .c = c,
                .embed = refAt(buf, embed_off),
                .final_norm = refAt(buf, final_off),
                .lm_head = linAt(buf, lm_off),
                .layers = layers,
            },
            .embed_off = embed_off,
            .final_off = final_off,
            .lm_off = lm_off,
            .layer_offs = loffs,
        };
    }

    fn deinit(self: *SynthWeights) void {
        self.model.deinit();
        self.buf.deinit();
    }
};

fn cpuMatvec(data: []const u16, w_off: usize, x: []const f32, out: []f32, k_dim: usize) void {
    for (out, 0..) |*dst, n| {
        var acc: f32 = 0.0;
        const row = data[w_off + n * k_dim ..][0..k_dim];
        for (0..k_dim) |j| acc += x[j] * bf16ToF32(row[j]);
        dst.* = acc;
    }
}

fn cpuRms(x: []const f32, w: ?[]const u16, add_one: bool, eps: f32, out: []f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const rstd = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, 0..) |v, i| {
        const mult: f32 = if (w) |wt| (if (add_one) 1.0 + bf16ToF32(wt[i]) else bf16ToF32(wt[i])) else 1.0;
        out[i] = rbf(v * rstd * mult);
    }
}

fn cpuForwardSeq(sw: *const SynthWeights, c: mg.config.Config, tokens: []const u32, out_logits: [][V]f32) void {
    var k_hist: [NL][8][KVDIM]f32 = undefined;
    var v_hist: [NL][8][KVDIM]f32 = undefined;
    const gqa = NH / NKV;
    const sm_scale = c.smScale();

    for (tokens, 0..) |tok, pos| {
        var h: [H]f32 = undefined;
        for (0..H) |d| h[d] = bf16ToF32(sw.data[sw.embed_off + tok * H + d]);
        cpuRms(&h, null, false, c.rms_norm_eps, &h);

        for (0..NL) |li| {
            var x: [H]f32 = undefined;
            cpuRms(&h, sw.data[sw.layer_offs[li][0]..][0..H], true, c.rms_norm_eps, &x);
            var q: [QDIM]f32 = undefined;
            var k: [KVDIM]f32 = undefined;
            var v: [KVDIM]f32 = undefined;
            var g: [QDIM]f32 = undefined;
            cpuMatvec(sw.data, sw.layer_offs[li][1], &x, &q, H);
            cpuMatvec(sw.data, sw.layer_offs[li][2], &x, &k, H);
            cpuMatvec(sw.data, sw.layer_offs[li][3], &x, &v, H);
            cpuMatvec(sw.data, sw.layer_offs[li][4], &x, &g, H);
            for (&q) |*e| e.* = rbf(e.*);
            for (&k) |*e| e.* = rbf(e.*);
            for (&v) |*e| e.* = rbf(e.*);
            for (&g) |*e| e.* = rbf(e.*);

            const theta = c.rope_theta[li];
            for (0..NH) |hd| {
                const qh = q[hd * HD ..][0..HD];
                var ss: f32 = 0.0;
                for (qh) |val| ss += val * val;
                const sc = (1.0 / @sqrt(ss / @as(f32, HD) + c.rms_norm_eps)) * c.qk_scale_factor;
                for (0..HD / 2) |j| {
                    var y0 = rbf(qh[j] * sc);
                    var y1 = rbf(qh[j + HD / 2] * sc);
                    if (theta > 0.0) {
                        const inv_f = std.math.pow(f32, theta, -@as(f32, @floatFromInt(2 * j)) / @as(f32, HD));
                        const ang = @as(f32, @floatFromInt(pos)) * inv_f;
                        const cs = @cos(ang);
                        const sn = @sin(ang);
                        const ry0 = y0 * cs - y1 * sn;
                        const ry1 = y1 * cs + y0 * sn;
                        y0 = ry0;
                        y1 = ry1;
                    }
                    qh[j] = rbf(y0);
                    qh[j + HD / 2] = rbf(y1);
                }
            }
            for (0..NKV) |kvh| {
                const kh = k[kvh * HD ..][0..HD];
                var ss: f32 = 0.0;
                for (kh) |val| ss += val * val;
                const sc = 1.0 / @sqrt(ss / @as(f32, HD) + c.rms_norm_eps);
                for (0..HD / 2) |j| {
                    var y0 = rbf(kh[j] * sc);
                    var y1 = rbf(kh[j + HD / 2] * sc);
                    if (theta > 0.0) {
                        const inv_f = std.math.pow(f32, theta, -@as(f32, @floatFromInt(2 * j)) / @as(f32, HD));
                        const ang = @as(f32, @floatFromInt(pos)) * inv_f;
                        const cs = @cos(ang);
                        const sn = @sin(ang);
                        const ry0 = y0 * cs - y1 * sn;
                        const ry1 = y1 * cs + y0 * sn;
                        y0 = ry0;
                        y1 = ry1;
                    }
                    kh[j] = rbf(y0);
                    kh[j + HD / 2] = rbf(y1);
                }
            }
            k_hist[li][pos] = k;
            v_hist[li][pos] = v;

            const k_min: usize = if (!c.is_full[li] and pos + 1 > SWA) pos + 1 - SWA else 0;
            var attn: [QDIM]f32 = undefined;
            for (0..NH) |hd| {
                const kvh = hd / gqa;
                const qh = q[hd * HD ..][0..HD];
                var scores: [8]f32 = undefined;
                var m_max: f32 = -std.math.inf(f32);
                for (k_min..pos + 1) |t| {
                    var dp: f32 = 0.0;
                    for (0..HD) |d| dp += qh[d] * k_hist[li][t][kvh * HD + d];
                    scores[t] = dp * sm_scale;
                    if (scores[t] > m_max) m_max = scores[t];
                }
                var denom: f32 = 0.0;
                var acc: [HD]f32 = @splat(0.0);
                for (k_min..pos + 1) |t| {
                    const w = @exp(scores[t] - m_max);
                    denom += w;
                    for (0..HD) |d| acc[d] += w * v_hist[li][t][kvh * HD + d];
                }
                for (0..HD) |d| {
                    const av = rbf(acc[d] / denom);
                    const gv = g[hd * HD + d];
                    const sig = 1.0 / (1.0 + @exp(-gv));
                    attn[hd * HD + d] = rbf(sig * av);
                }
            }

            var o: [H]f32 = undefined;
            cpuMatvec(sw.data, sw.layer_offs[li][5], &attn, &o, QDIM);
            for (&o) |*e| e.* = rbf(e.*);
            var o_norm: [H]f32 = undefined;
            cpuRms(&o, sw.data[sw.layer_offs[li][6]..][0..H], true, c.post_norm_eps, &o_norm);
            for (0..H) |d| h[d] = rbf(h[d] + o_norm[d]);

            cpuRms(&h, sw.data[sw.layer_offs[li][7]..][0..H], true, c.rms_norm_eps, &x);
            var mg_g: [I]f32 = undefined;
            var mg_u: [I]f32 = undefined;
            cpuMatvec(sw.data, sw.layer_offs[li][8], &x, &mg_g, H);
            cpuMatvec(sw.data, sw.layer_offs[li][9], &x, &mg_u, H);
            var act: [I]f32 = undefined;
            for (0..I) |d| {
                const gv = rbf(mg_g[d]);
                const uv = rbf(mg_u[d]);
                act[d] = rbf((gv / (1.0 + @exp(-gv))) * uv);
            }
            cpuMatvec(sw.data, sw.layer_offs[li][10], &act, &o, I);
            for (&o) |*e| e.* = rbf(e.*);
            cpuRms(&o, sw.data[sw.layer_offs[li][11]..][0..H], true, c.post_norm_eps, &o_norm);
            for (0..H) |d| h[d] = rbf(h[d] + o_norm[d]);
        }

        var x_fin: [H]f32 = undefined;
        cpuRms(&h, sw.data[sw.final_off..][0..H], false, c.rms_norm_eps, &x_fin);
        cpuMatvec(sw.data, sw.lm_off, &x_fin, &out_logits[pos], H);
        const cap = c.final_logit_softcapping;
        for (&out_logits[pos]) |*v| {
            const s = v.* * c.output_multiplier;
            v.* = cap * std.math.tanh(std.math.clamp(s / cap, -15.0, 15.0));
        }
    }
}

fn argmax(row: []const f32) usize {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return best;
}

test "Muse Glimmer Metal 4 head_dim=128 matches CPU ref and is 0-ULP decode==verify" {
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
    const c = tinyConfig();
    var sw = try SynthWeights.init(a, dev, c);
    defer sw.deinit();

    var st = try mg.state.State.init(a, dev, c, .{ .slots = 1, .max_ctx = 16, .ring_size = 8 });
    defer st.deinit();
    var sc = try mg.round.Scratch.init(dev, &c, 16);
    defer sc.deinit();

    const toks = [_]u32{ 3, 17, 42, 7, 55 };
    var cpu_logits: [toks.len][V]f32 = undefined;
    cpuForwardSeq(&sw, c, &toks, &cpu_logits);

    // 1. Run 1-row plain decode token-by-token on live Metal GPU.
    var single_logits: [toks.len][V]f32 = undefined;
    st.reset(0);
    for (toks, 0..) |tok, pos| {
        try sc.load(&st, &.{.{ .slot = 0, .rows = 1 }}, &.{tok});
        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);
        mg.forward.encode(&sw.model, &k, &st, &sc, enc, .{ .logits_rows = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
        @memcpy(&single_logits[pos], sc.logits.slice(f32, V));
        st.advance(0, 1);
    }

    // 2. Run 5-row multi-row verify pass and assert 0-ULP bit-exact equality with 1-row decode.
    st.reset(0);
    try sc.load(&st, &.{.{ .slot = 0, .rows = toks.len }}, &toks);
    const cb = q.commandBuffer();
    const enc = cb.compute(.serial);
    mg.forward.encode(&sw.model, &k, &st, &sc, enc, .{ .logits_rows = toks.len });
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);
    const batch_logits = sc.logits.slice(f32, toks.len * V);

    for (0..toks.len) |pos| {
        var max_cpu_diff: f32 = 0.0;
        for (0..V) |v| {
            const g1 = single_logits[pos][v];
            const g5 = batch_logits[pos * V + v];
            try std.testing.expect(std.math.isFinite(g1));
            try std.testing.expectEqual(@as(u32, @bitCast(g1)), @as(u32, @bitCast(g5)));
            max_cpu_diff = @max(max_cpu_diff, @abs(g1 - cpu_logits[pos][v]));
        }
        try std.testing.expect(max_cpu_diff < 0.05);
        try std.testing.expectEqual(argmax(&cpu_logits[pos]), argmax(&single_logits[pos]));
    }
}

test "mg_softcap_argmax clamps extreme tanh inputs without NaN" {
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

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const logits = try dev.buffer(8 * 4, opts);
    defer logits.deinit();
    const toks = try dev.buffer(4, opts);
    defer toks.deinit();
    const vals = logits.slice(f32, 8);
    @memcpy(vals, &[_]f32{ -1e10, -500.0, -1.0, 0.0, 1.0, 500.0, 1e10, -1e20 });

    const cb = q.commandBuffer();
    const enc = cb.compute(.serial);
    k.softcapArgmax(enc, .{ .buf = logits }, .{ .buf = toks }, .{
        .vocab = 8,
        .rows = 1,
        .out_mult = 1.0,
        .softcap = 20.0,
    });
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);
    for (vals) |v| try std.testing.expect(std.math.isFinite(v));
    try std.testing.expectApproxEqAbs(@as(f32, -20.0), vals[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), vals[6], 1e-4);
    try std.testing.expectEqual(@as(u32, 5), toks.slice(u32, 1)[0]);
}

fn fillRandomExl3Mat(dev: mtl.Device, rng: std.Random, k_dim: usize, n_dim: usize, halves: u16, codebook: mg.exl3_weights.format.Codebook) !struct { trellis: mtl.Buffer, suh: mtl.Buffer, svh: mtl.Buffer, em: mg.exl3_weights.Exl3Mat } {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const t_words = (k_dim / 16) * (n_dim / 16) * @as(usize, halves) * 8;
    const trellis = try dev.buffer(t_words * 2, opts);
    errdefer trellis.deinit();
    for (trellis.slice(u16, t_words)) |*w| w.* = rng.int(u16);
    const suh = try dev.buffer(k_dim * 2, opts);
    errdefer suh.deinit();
    for (suh.slice(f16, k_dim)) |*s| s.* = if (rng.boolean()) @as(f16, 0.25) else @as(f16, -0.25);
    const svh = try dev.buffer(n_dim * 2, opts);
    errdefer svh.deinit();
    for (svh.slice(f16, n_dim)) |*s| s.* = if (rng.boolean()) @as(f16, 0.5) else @as(f16, -0.5);
    const mat = mg.exl3_weights.proj.Matrix{
        .trellis = .{ .buffer = trellis },
        .suh = .{ .buffer = suh },
        .svh = .{ .buffer = svh },
        .k = k_dim,
        .n = n_dim,
        .width = .{ .halves = halves },
        .codebook = codebook,
    };
    try mat.validate();
    return .{ .trellis = trellis, .suh = suh, .svh = svh, .em = .{ .mat = mat, .suh_bytes = k_dim * 2 } };
}

test "Muse Glimmer Metal EXL3 matches exl3_format reference and 1-row == multi-row with padded lm_head" {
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
    const fmt = mg.exl3_weights.format;
    var ex = try mg.exl3.Gpu.init(a, dev);
    defer ex.deinit();

    var prng = std.Random.DefaultPrng.init(0x0E13_7711);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    // Verify both mul1 (half-bit 3.5 bpw = 7 halves) and mcg (4.0 bpw = 8 halves) vs exl3_format CPU reference.
    const cases = [_]struct { cb: fmt.Codebook, halves: u16 }{
        .{ .cb = .mul1, .halves = 7 },
        .{ .cb = .mcg, .halves = 8 },
    };
    const rows: u32 = 4;
    const x_buf = try dev.buffer(rows * H * 2, opts);
    defer x_buf.deinit();
    for (x_buf.slice(u16, rows * H)) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);

    for (cases) |tc| {
        const n_pad: usize = 128; // padded lm_head stride > vocab=64
        var m = try fillRandomExl3Mat(dev, rng, H, n_pad, tc.halves, tc.cb);
        defer {
            m.trellis.deinit();
            m.suh.deinit();
            m.svh.deinit();
        }
        var mats = [_]*mg.exl3_weights.Exl3Mat{&m.em};
        try ex.repackMatrices(dev, q, &mats);

        const y_multi = try dev.buffer(rows * n_pad * 4, opts);
        defer y_multi.deinit();
        const y_one = try dev.buffer(rows * n_pad * 4, opts);
        defer y_one.deinit();

        const cmd = q.commandBuffer();
        const enc = cmd.compute(.concurrent);
        ex.encodeExl3(enc, m.em, .{ .buf = x_buf }, .{ .buf = y_multi }, true, .{ .K = H, .N = n_pad, .rows = rows, .x_stride = H, .y_stride = n_pad });
        enc.end();
        cmd.commit();
        cmd.wait();
        try std.testing.expect(cmd.failure() == null);

        // Row-by-row 1-row dispatch.
        for (0..rows) |r| {
            const c1 = q.commandBuffer();
            const e1 = c1.compute(.concurrent);
            ex.encodeExl3(e1, m.em, .{ .buf = x_buf, .off = r * H * 2 }, .{ .buf = y_one, .off = r * n_pad * 4 }, true, .{ .K = H, .N = n_pad, .rows = 1, .x_stride = H, .y_stride = n_pad });
            e1.end();
            c1.commit();
            c1.wait();
            try std.testing.expect(c1.failure() == null);
        }

        // Concurrent encodeGroup (shared_suh=true & false) must match BF16 encodeExl3 bit-for-bit.
        const y_solo = try dev.buffer(rows * n_pad * 2, opts);
        defer y_solo.deinit();
        const y_grp_a = try dev.buffer(rows * n_pad * 2, opts);
        defer y_grp_a.deinit();
        const y_grp_b = try dev.buffer(rows * n_pad * 2, opts);
        defer y_grp_b.deinit();
        for ([_]bool{ true, false }) |shared| {
            const cg = q.commandBuffer();
            const eg = cg.compute(.concurrent);
            ex.encodeExl3(eg, m.em, .{ .buf = x_buf }, .{ .buf = y_solo }, false, .{ .K = H, .N = n_pad, .rows = rows, .x_stride = H, .y_stride = n_pad });
            eg.barrier();
            const grp = [_]mg.exl3.GroupItem{
                .{ .lin = .{ .exl3 = m.em }, .y = .{ .buf = y_grp_a }, .n = n_pad, .y_stride = n_pad },
                .{ .lin = .{ .exl3 = m.em }, .y = .{ .buf = y_grp_b }, .n = n_pad, .y_stride = n_pad },
            };
            ex.encodeGroup(&k, eg, .{ .buf = x_buf }, &grp, rows, H, H, shared);
            eg.end();
            cg.commit();
            cg.wait();
            try std.testing.expect(cg.failure() == null);
            try std.testing.expectEqualSlices(u16, y_solo.slice(u16, rows * n_pad), y_grp_a.slice(u16, rows * n_pad));
            try std.testing.expectEqualSlices(u16, y_solo.slice(u16, rows * n_pad), y_grp_b.slice(u16, rows * n_pad));
        }

        // Compare GPU vs FP64 exl3_format.dequantize reference and 1-row vs multi-row bit-identity.
        const w_f64 = try a.alloc(f64, H * n_pad);
        defer a.free(w_f64);
        const deq_sc = try a.alloc(f64, 2 * H * n_pad);
        defer a.free(deq_sc);
        const trellis_i16 = m.trellis.slice(i16, (H / 16) * (n_pad / 16) * @as(usize, tc.halves) * 8);
        const suh_f16 = m.suh.slice(f16, H);
        const svh_f16 = m.svh.slice(f16, n_pad);
        fmt.dequantize(.{ .halves = tc.halves }, tc.cb, trellis_i16, H / 16, n_pad / 16, suh_f16, svh_f16, w_f64, deq_sc);
        const x_u16 = x_buf.slice(u16, rows * H);
        const gm = y_multi.slice(f32, rows * n_pad);
        const g1 = y_one.slice(f32, rows * n_pad);
        for (0..rows) |r| {
            for (0..n_pad) |col| {
                var acc: f64 = 0.0;
                for (0..H) |j| acc += @as(f64, bf16ToF32(x_u16[r * H + j])) * w_f64[j * n_pad + col];
                const a_val = g1[r * n_pad + col];
                const b_val = gm[r * n_pad + col];
                try std.testing.expect(std.math.isFinite(a_val));
                try std.testing.expectEqual(@as(u32, @bitCast(a_val)), @as(u32, @bitCast(b_val)));
                try std.testing.expect(@abs(@as(f64, a_val) - acc) < 0.05);
            }
        }
    }
}

const TestSioqBufs = struct {
    codes: mtl.Buffer,
    scales: mtl.Buffer,
    rot: ?mtl.Buffer,
    mat: mg.sioq_weights.SioqMat,

    fn deinit(self: *TestSioqBufs) void {
        self.codes.deinit();
        self.scales.deinit();
        if (self.rot) |r| r.deinit();
    }
};

fn makeRandHi6(dev: mtl.Device, rng: std.Random, n: u32, k: u32, seed: u64) !TestSioqBufs {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const nb: usize = k >> 7;
    const row_bytes: usize = (k >> 1) + (k >> 2);
    const codes = try dev.buffer(@as(usize, n) * row_bytes, opts);
    errdefer codes.deinit();
    rng.bytes(codes.contents()[0 .. @as(usize, n) * row_bytes]);
    const scales = try dev.buffer(64 + @as(usize, n) * nb * 2, opts);
    errdefer scales.deinit();
    for (scales.contents()[0..64], 0..) |*b, idx| {
        const v: i8 = @intCast(@as(i32, @intCast(idx)) * 3 - 96); // in [-96, 93], never -128
        b.* = @bitCast(v);
    }
    const f16_p = @as([*]u16, @ptrCast(@alignCast(scales.contents() + 64)));
    for (0..@as(usize, n) * nb) |i| {
        f16_p[i] = @bitCast(@as(f16, @floatCast((rng.float(f32) * 0.04) + 0.002)));
    }
    var rot_buf: ?mtl.Buffer = null;
    var rot_ref: ?mg.store.Ref = null;
    if (seed != 0) {
        const rb = try dev.buffer(@as(usize, k) * 4, opts);
        errdefer rb.deinit();
        mg.sioq_weights.genRotSigns(seed, rb.slice(f32, k));
        rot_buf = rb;
        rot_ref = .{ .buf = rb, .off = 0 };
    }
    return .{
        .codes = codes,
        .scales = scales,
        .rot = rot_buf,
        .mat = .{
            .kind = .hi6_lut64,
            .blk128 = true,
            .use_rot = (seed != 0),
            .rot_seed_right = seed,
            .n = n,
            .k = k,
            .codes = .{ .buf = codes, .off = 0 },
            .scales = .{ .buf = scales, .off = 0 },
            .rot_signs = rot_ref,
        },
    };
}

fn makeRandHsq4(dev: mtl.Device, rng: std.Random, n: u32, k: u32, blk128: bool, seed: u64) !TestSioqBufs {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const codes_bytes: usize = @as(usize, n) * (k >> 1);
    const super_bytes: usize = @as(usize, n) * 2;
    const sub_bytes: usize = @as(usize, n) * (k >> 5);
    const codes = try dev.buffer(codes_bytes, opts);
    errdefer codes.deinit();
    rng.bytes(codes.contents()[0..codes_bytes]);
    const scales = try dev.buffer(super_bytes + sub_bytes, opts);
    errdefer scales.deinit();
    const f16_p = @as([*]u16, @ptrCast(@alignCast(scales.contents())));
    for (0..n) |i| {
        f16_p[i] = @bitCast(@as(f16, @floatCast((rng.float(f32) * 0.03) + 0.002)));
    }
    rng.bytes(scales.contents()[super_bytes .. super_bytes + sub_bytes]);
    var rot_buf: ?mtl.Buffer = null;
    var rot_ref: ?mg.store.Ref = null;
    if (seed != 0) {
        const rb = try dev.buffer(@as(usize, k) * 4, opts);
        errdefer rb.deinit();
        mg.sioq_weights.genRotSigns(seed, rb.slice(f32, k));
        rot_buf = rb;
        rot_ref = .{ .buf = rb, .off = 0 };
    }
    return .{
        .codes = codes,
        .scales = scales,
        .rot = rot_buf,
        .mat = .{
            .kind = .hsq4_gauss_g16,
            .blk128 = blk128,
            .use_rot = (seed != 0),
            .rot_seed_right = seed,
            .n = n,
            .k = k,
            .codes = .{ .buf = codes, .off = 0 },
            .scales = .{ .buf = scales, .off = 0 },
            .rot_signs = rot_ref,
        },
    };
}

test "Muse Glimmer Metal SiOQ fused QKVG + gate_up SwiGLU 0-ULP parity (NAX and SIMD)" {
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

    const K: u32 = 512;
    const QN: u32 = 136; // odd-tile non-multiple of 64
    const KVN: u32 = 72; // non-multiple of 64
    const IN: u32 = 200; // non-multiple of 64
    const max_r: u32 = 65;

    var sq = try mg.sioq.Gpu.init(dev, lib, max_r, K, IN, 1, 64);
    defer sq.deinit();

    var prng = std.Random.DefaultPrng.init(0x5100_F05E_2026);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    const x_buf = try dev.buffer(@as(usize, max_r) * K * 2, opts);
    defer x_buf.deinit();
    for (x_buf.slice(u16, @as(usize, max_r) * K)) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);

    var mq_norot = try makeRandHi6(dev, rng, QN, K, 0);
    defer mq_norot.deinit();
    var mq_rot = try makeRandHi6(dev, rng, QN, K, 0x1111_2222_3333_4444);
    defer mq_rot.deinit();
    var mk = try makeRandHsq4(dev, rng, KVN, K, false, 0xAAAA_BBBB_CCCC_0001);
    defer mk.deinit();
    var mv = try makeRandHsq4(dev, rng, KVN, K, false, 0xAAAA_BBBB_CCCC_0002);
    defer mv.deinit();
    var mg_a = try makeRandHsq4(dev, rng, QN, K, false, 0xAAAA_BBBB_CCCC_0003);
    defer mg_a.deinit();
    var mlp_g = try makeRandHsq4(dev, rng, IN, K, false, 0xDDDD_EEEE_0000_0001);
    defer mlp_g.deinit();
    var mlp_u = try makeRandHsq4(dev, rng, IN, K, false, 0xDDDD_EEEE_0000_0002);
    defer mlp_u.deinit();
    var mlp_g_b = try makeRandHsq4(dev, rng, IN, K, true, 0xDDDD_EEEE_0000_0011);
    defer mlp_g_b.deinit();
    var mlp_u_b = try makeRandHsq4(dev, rng, IN, K, true, 0xDDDD_EEEE_0000_0012);
    defer mlp_u_b.deinit();

    const q_ref = try dev.buffer(@as(usize, max_r) * QN * 2, opts);
    defer q_ref.deinit();
    const k_ref = try dev.buffer(@as(usize, max_r) * KVN * 2, opts);
    defer k_ref.deinit();
    const v_ref = try dev.buffer(@as(usize, max_r) * KVN * 2, opts);
    defer v_ref.deinit();
    const g_ref = try dev.buffer(@as(usize, max_r) * QN * 2, opts);
    defer g_ref.deinit();
    const q_got = try dev.buffer(@as(usize, max_r) * QN * 2, opts);
    defer q_got.deinit();
    const k_got = try dev.buffer(@as(usize, max_r) * KVN * 2, opts);
    defer k_got.deinit();
    const v_got = try dev.buffer(@as(usize, max_r) * KVN * 2, opts);
    defer v_got.deinit();
    const g_got = try dev.buffer(@as(usize, max_r) * QN * 2, opts);
    defer g_got.deinit();

    const mg_ref = try dev.buffer(@as(usize, max_r) * IN * 2, opts);
    defer mg_ref.deinit();
    const mu_ref = try dev.buffer(@as(usize, max_r) * IN * 2, opts);
    defer mu_ref.deinit();
    const act_ref = try dev.buffer(@as(usize, max_r) * IN * 2, opts);
    defer act_ref.deinit();
    const act_got = try dev.buffer(@as(usize, max_r) * IN * 2, opts);
    defer act_got.deinit();

    const test_rows = [_]u32{ 1, 4, 8, 9, 32, 65 };
    for (test_rows) |rows| {
        // Check QKVG with both ROT_NONE and ROT_H128 on Q
        for ([_]mg.sioq_weights.SioqMat{ mq_norot.mat, mq_rot.mat }) |qmat| {
            const cmd = q.commandBuffer();
            const enc = cmd.compute(.concurrent);
            sq.encodeSioq(enc, qmat, .{ .buf = x_buf }, .{ .buf = q_ref }, false, .{ .K = K, .N = QN, .rows = rows, .x_stride = K, .y_stride = QN });
            enc.barrier();
            sq.encodeSioq(enc, mk.mat, .{ .buf = x_buf }, .{ .buf = k_ref }, false, .{ .K = K, .N = KVN, .rows = rows, .x_stride = K, .y_stride = KVN });
            enc.barrier();
            sq.encodeSioq(enc, mv.mat, .{ .buf = x_buf }, .{ .buf = v_ref }, false, .{ .K = K, .N = KVN, .rows = rows, .x_stride = K, .y_stride = KVN });
            enc.barrier();
            sq.encodeSioq(enc, mg_a.mat, .{ .buf = x_buf }, .{ .buf = g_ref }, false, .{ .K = K, .N = QN, .rows = rows, .x_stride = K, .y_stride = QN });
            enc.barrier();
            sq.encodeQkvg(enc, qmat, mk.mat, mv.mat, mg_a.mat, .{ .buf = x_buf }, .{ .buf = q_got }, .{ .buf = k_got }, .{ .buf = v_got }, .{ .buf = g_got }, rows, K, K, QN, KVN, KVN, QN);
            enc.end();
            cmd.commit();
            cmd.wait();
            try std.testing.expect(cmd.failure() == null);

            try std.testing.expectEqualSlices(u16, q_ref.slice(u16, @as(usize, rows) * QN), q_got.slice(u16, @as(usize, rows) * QN));
            try std.testing.expectEqualSlices(u16, k_ref.slice(u16, @as(usize, rows) * KVN), k_got.slice(u16, @as(usize, rows) * KVN));
            try std.testing.expectEqualSlices(u16, v_ref.slice(u16, @as(usize, rows) * KVN), v_got.slice(u16, @as(usize, rows) * KVN));
            try std.testing.expectEqualSlices(u16, g_ref.slice(u16, @as(usize, rows) * QN), g_got.slice(u16, @as(usize, rows) * QN));
        }

        // Check gate_up_swiglu for I8_ROT (distinct & shared seed) and I8_BLK128
        const gu_cases = [_]struct { g: mg.sioq_weights.SioqMat, u: mg.sioq_weights.SioqMat }{
            .{ .g = mlp_g.mat, .u = mlp_u.mat },
            .{ .g = mlp_g.mat, .u = mlp_g.mat }, // shared seed skip path
            .{ .g = mlp_g_b.mat, .u = mlp_u_b.mat },
        };
        for (gu_cases) |tc| {
            const cmd = q.commandBuffer();
            const enc = cmd.compute(.concurrent);
            sq.encodeSioq(enc, tc.g, .{ .buf = x_buf }, .{ .buf = mg_ref }, false, .{ .K = K, .N = IN, .rows = rows, .x_stride = K, .y_stride = IN });
            enc.barrier();
            sq.encodeSioq(enc, tc.u, .{ .buf = x_buf }, .{ .buf = mu_ref }, false, .{ .K = K, .N = IN, .rows = rows, .x_stride = K, .y_stride = IN });
            enc.barrier();
            k.swiglu(enc, .{ .buf = mg_ref }, .{ .buf = mu_ref }, .{ .buf = act_ref }, rows * IN);
            enc.barrier();
            sq.encodeGateUpSwiglu(enc, tc.g, tc.u, .{ .buf = x_buf }, .{ .buf = act_got }, rows, K, IN, K, IN);
            enc.end();
            cmd.commit();
            cmd.wait();
            try std.testing.expect(cmd.failure() == null);

            try std.testing.expectEqualSlices(u16, act_ref.slice(u16, @as(usize, rows) * IN), act_got.slice(u16, @as(usize, rows) * IN));
        }
    }

    // Explicitly exercise Metal 3.2 SIMD prefill fused paths too (rows = 35) even on M5 NAX.
    {
        const rows: u32 = 35;
        var sq_simd = sq;
        sq_simd.pipes.hi6_prefill = null;
        sq_simd.pipes.hsq4_prefill_rot = null;
        sq_simd.pipes.hsq4_prefill_blk128 = null;
        sq_simd.pipes.hi6_prefill_bf16 = null;
        sq_simd.pipes.kvg_prefill_rot_nax = null;
        sq_simd.pipes.kvg_prefill_blk128_nax = null;
        sq_simd.pipes.gu_swiglu_prefill_rot_nax = null;
        sq_simd.pipes.gu_swiglu_prefill_blk128_nax = null;

        const cmd = q.commandBuffer();
        const enc = cmd.compute(.concurrent);
        sq_simd.encodeSioq(enc, mq_rot.mat, .{ .buf = x_buf }, .{ .buf = q_ref }, false, .{ .K = K, .N = QN, .rows = rows, .x_stride = K, .y_stride = QN });
        enc.barrier();
        sq_simd.encodeSioq(enc, mk.mat, .{ .buf = x_buf }, .{ .buf = k_ref }, false, .{ .K = K, .N = KVN, .rows = rows, .x_stride = K, .y_stride = KVN });
        enc.barrier();
        sq_simd.encodeSioq(enc, mv.mat, .{ .buf = x_buf }, .{ .buf = v_ref }, false, .{ .K = K, .N = KVN, .rows = rows, .x_stride = K, .y_stride = KVN });
        enc.barrier();
        sq_simd.encodeSioq(enc, mg_a.mat, .{ .buf = x_buf }, .{ .buf = g_ref }, false, .{ .K = K, .N = QN, .rows = rows, .x_stride = K, .y_stride = QN });
        enc.barrier();
        sq_simd.encodeQkvg(enc, mq_rot.mat, mk.mat, mv.mat, mg_a.mat, .{ .buf = x_buf }, .{ .buf = q_got }, .{ .buf = k_got }, .{ .buf = v_got }, .{ .buf = g_got }, rows, K, K, QN, KVN, KVN, QN);
        enc.barrier();
        sq_simd.encodeSioq(enc, mlp_g.mat, .{ .buf = x_buf }, .{ .buf = mg_ref }, false, .{ .K = K, .N = IN, .rows = rows, .x_stride = K, .y_stride = IN });
        enc.barrier();
        sq_simd.encodeSioq(enc, mlp_u.mat, .{ .buf = x_buf }, .{ .buf = mu_ref }, false, .{ .K = K, .N = IN, .rows = rows, .x_stride = K, .y_stride = IN });
        enc.barrier();
        k.swiglu(enc, .{ .buf = mg_ref }, .{ .buf = mu_ref }, .{ .buf = act_ref }, rows * IN);
        enc.barrier();
        sq_simd.encodeGateUpSwiglu(enc, mlp_g.mat, mlp_u.mat, .{ .buf = x_buf }, .{ .buf = act_got }, rows, K, IN, K, IN);
        enc.end();
        cmd.commit();
        cmd.wait();
        try std.testing.expect(cmd.failure() == null);

        try std.testing.expectEqualSlices(u16, q_ref.slice(u16, @as(usize, rows) * QN), q_got.slice(u16, @as(usize, rows) * QN));
        try std.testing.expectEqualSlices(u16, k_ref.slice(u16, @as(usize, rows) * KVN), k_got.slice(u16, @as(usize, rows) * KVN));
        try std.testing.expectEqualSlices(u16, v_ref.slice(u16, @as(usize, rows) * KVN), v_got.slice(u16, @as(usize, rows) * KVN));
        try std.testing.expectEqualSlices(u16, g_ref.slice(u16, @as(usize, rows) * QN), g_got.slice(u16, @as(usize, rows) * QN));
        try std.testing.expectEqualSlices(u16, act_ref.slice(u16, @as(usize, rows) * IN), act_got.slice(u16, @as(usize, rows) * IN));
    }
}
