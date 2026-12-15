//! Live Metal 4 GPU tests for qk8.metal:
//!   - qmv_q8_1, qmv_q8_1_sk4, q8_nax_16, q8_nax_32 (symmetric group-64 Q8 + 0-bit-diff M=1 vs M=9 parity)
//!   - ergo_relu2_sparse_index + sparse_q8_nm_gemv (sorted neuron-major ReLU^2 sparse GEMV + M=1 vs M=9 parity)
//!   - q8_nm_nax_32 (fused ReLU^2 + neuron-major Q8 NAX prefill)
//!   - bf16_nax_32 (Metal 4 NAX BF16 prefill)
const std = @import("std");
const mtl = @import("metal4.zig");
const shaders = @import("shaders");
const weights = @import("weights.zig");
const model_params = @import("model_params.zig");

const Q8Params = model_params.Q8Params;
const SparseIndexParams = model_params.SparseIndexParams;
const SparseNmParams = model_params.SparseNmParams;

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToBf16(x: f32) u16 {
    return weights.f32ToBf16(x);
}

fn fillRandomBf16(rng: *std.Random.DefaultPrng, out: []u16, scale: f32, bias: f32) void {
    const r = rng.random();
    for (out) |*dst| {
        const v = (r.float(f32) * 2.0 - 1.0) * scale + bias;
        dst.* = f32ToBf16(v);
    }
}

test "Metal 4 GPU live verification: q8_nax_16/32, qmv_q8_1, sparse_q8_nm_gemv, q8_nm_nax_32, bf16_nax_32" {
    const a = std.testing.allocator;
    var ctx = mtl.Context.init(128) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;

    const lib = ctx.compileSourceM4(shaders.qk8, .fast) catch return;
    defer lib.deinit();

    const p_nax16 = try ctx.makePipeline(lib, "q8_nax_16");
    defer p_nax16.deinit();
    const p_nax16a = try ctx.makePipeline(lib, "q8_nax_16_argmax");
    defer p_nax16a.deinit();
    const p_nax32 = try ctx.makePipeline(lib, "q8_nax_32");
    defer p_nax32.deinit();
    const p_qmv1 = try ctx.makePipeline(lib, "qmv_q8_1");
    defer p_qmv1.deinit();
    const p_qmv4 = try ctx.makePipeline(lib, "qmv_q8_1_sk4");
    defer p_qmv4.deinit();
    const p_sidx = try ctx.makePipeline(lib, "ergo_relu2_sparse_index");
    defer p_sidx.deinit();
    const p_sgemv = try ctx.makePipeline(lib, "sparse_q8_nm_gemv");
    defer p_sgemv.deinit();
    const p_snax = try ctx.makePipeline(lib, "q8_nm_nax_32");
    defer p_snax.deinit();
    const p_bfnax = try ctx.makePipeline(lib, "bf16_nax_32");
    defer p_bfnax.deinit();

    var prng = std.Random.DefaultPrng.init(0x5100_0008);

    // -------------------------------------------------------------------------
    // 1. Standard Q8_g64 (N=128, K=256, M=37) + BF16 NAX
    // -------------------------------------------------------------------------
    {
        const M: usize = 37;
        const N: usize = 128;
        const K: usize = 256;
        const G: usize = K / 64;
        const TILES: usize = N / 32;

        const x_buf = try ctx.allocBuffer(M * K * 2);
        defer x_buf.deinit();
        const w_bf16_buf = try ctx.allocBuffer(N * K * 2);
        defer w_bf16_buf.deinit();
        const w_q8_buf = try ctx.allocBuffer(weights.Qk8Matrix.byteSize(N, K));
        defer w_q8_buf.deinit();
        const y_qmv1_buf = try ctx.allocBuffer(N * 2);
        defer y_qmv1_buf.deinit();
        const y_qmv4_buf = try ctx.allocBuffer(N * 2);
        defer y_qmv4_buf.deinit();
        const y_nax16_m1 = try ctx.allocBuffer(N * 2);
        defer y_nax16_m1.deinit();
        const y_nax16_m9 = try ctx.allocBuffer(9 * N * 2);
        defer y_nax16_m9.deinit();
        const y_nax32 = try ctx.allocBuffer(M * N * 2);
        defer y_nax32.deinit();
        const y_bfnax = try ctx.allocBuffer(M * N * 2);
        defer y_bfnax.deinit();
        ctx.commitResidency();

        const x_host = x_buf.slice(u16, M * K);
        const w_host = w_bf16_buf.slice(u16, N * K);
        fillRandomBf16(&prng, x_host, 0.5, 0.0);
        fillRandomBf16(&prng, w_host, 0.25, 0.0);

        // Pack W[N, K] into Q8_g64 blocks (2112 B/block) and record exact dequantized weights
        const w_deq = try a.alloc(f32, N * K);
        defer a.free(w_deq);
        for (0..TILES) |ti| {
            for (0..G) |g| {
                const blk = w_q8_buf.ptr + (ti * G + g) * weights.q8_block_bytes;
                const codes: [*]i8 = @ptrCast(blk);
                const scales: [*]align(1) u16 = @ptrCast(blk + weights.q8_codes_per_block);
                for (0..32) |r| {
                    const row = ti * 32 + r;
                    var max_abs: f32 = 0.0;
                    for (0..64) |c| {
                        const av = @abs(bf16ToF32(w_host[row * K + g * 64 + c]));
                        if (av > max_abs) max_abs = av;
                    }
                    const s_bf = f32ToBf16(if (max_abs > 1e-12) max_abs / 127.0 else 0.0);
                    scales[r] = s_bf;
                    const s_f = bf16ToF32(s_bf);
                    const inv_s: f32 = if (s_f > 0.0) 1.0 / s_f else 0.0;
                    for (0..64) |c| {
                        const v = bf16ToF32(w_host[row * K + g * 64 + c]);
                        const q: i8 = @intFromFloat(@round(std.math.clamp(v * inv_s, -127.0, 127.0)));
                        codes[r * 64 + c] = q;
                        w_deq[row * K + g * 64 + c] = @as(f32, @floatFromInt(q)) * s_f;
                    }
                }
            }
        }

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        const p1 = Q8Params{ .M = 1, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 };
        const p9 = Q8Params{ .M = 9, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 };
        const pM = Q8Params{ .M = M, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 };

        enc.setPipeline(p_qmv1);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_q8_buf, 0, 1);
        enc.setBuffer(y_qmv1_buf, 0, 2);
        enc.setValue(p1, 3);
        enc.dispatchGroups(.{ .width = TILES, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        enc.setPipeline(p_qmv4);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_q8_buf, 0, 1);
        enc.setBuffer(y_qmv4_buf, 0, 2);
        enc.setValue(p1, 3);
        enc.dispatchGroups(.{ .width = TILES, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.setPipeline(p_nax16);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_q8_buf, 0, 1);
        enc.setBuffer(y_nax16_m1, 0, 2);
        enc.setValue(p1, 3);
        enc.dispatchGroups(.{ .width = 1, .height = TILES, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.setPipeline(p_nax16);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_q8_buf, 0, 1);
        enc.setBuffer(y_nax16_m9, 0, 2);
        enc.setValue(p9, 3);
        enc.dispatchGroups(.{ .width = 1, .height = TILES, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.setPipeline(p_nax32);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_q8_buf, 0, 1);
        enc.setBuffer(y_nax32, 0, 2);
        enc.setValue(pM, 3);
        enc.dispatchGroups(.{ .width = (M + 31) / 32, .height = TILES, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.setPipeline(p_bfnax);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_bf16_buf, 0, 1);
        enc.setBuffer(y_bfnax, 0, 2);
        enc.setValue(pM, 3);
        enc.dispatchGroups(.{ .width = (M + 31) / 32, .height = TILES, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.end();
        cb.commit();
        try ctx.waitIdle();

        // Check M=1 vs M=9 bit-exact parity on row 0 of q8_nax_16
        const out_m1 = y_nax16_m1.slice(u16, N);
        const out_m9 = y_nax16_m9.slice(u16, 9 * N);
        for (0..N) |n| {
            try std.testing.expectEqual(out_m1[n], out_m9[n]);
        }

        // Check q8_nax_16_argmax matches exact per-tile argmax of q8_nax_16 for all 9 rows!
        {
            const cv_buf = try ctx.allocBuffer(9 * TILES * 4);
            defer cv_buf.deinit();
            const ci_buf = try ctx.allocBuffer(9 * TILES * 4);
            defer ci_buf.deinit();
            ctx.commitResidency();
            var cb2 = ctx.beginCommandBuffer();
            var enc2 = cb2.beginCompute();
            enc2.setPipeline(p_nax16a);
            enc2.setBuffer(x_buf, 0, 0);
            enc2.setBuffer(w_q8_buf, 0, 1);
            enc2.setBuffer(cv_buf, 0, 2);
            enc2.setBuffer(ci_buf, 0, 3);
            enc2.setValue(p9, 4);
            enc2.dispatchGroups(.{ .width = 1, .height = TILES, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc2.end();
            cb2.commit();
            try ctx.waitIdle();

            const cv = cv_buf.slice(f32, 9 * TILES);
            const ci = ci_buf.slice(u32, 9 * TILES);
            for (0..9) |row| {
                for (0..TILES) |ti| {
                    var bv: f32 = -std.math.inf(f32);
                    var bi: u32 = 0xFFFFFFFF;
                    for (0..32) |j| {
                        const col = ti * 32 + j;
                        const v = bf16ToF32(out_m9[row * N + col]);
                        if (v > bv or (v == bv and @as(u32, @intCast(col)) < bi)) {
                            bv = v;
                            bi = @intCast(col);
                        }
                    }
                    try std.testing.expectEqual(bi, ci[row * TILES + ti]);
                    try std.testing.expectEqual(bv, cv[row * TILES + ti]);
                }
            }
        }

        // Check accuracy vs CPU reference
        const out_qmv1 = y_qmv1_buf.slice(u16, N);
        const out_qmv4 = y_qmv4_buf.slice(u16, N);
        const out_m37 = y_nax32.slice(u16, M * N);
        const out_bf = y_bfnax.slice(u16, M * N);
        for (0..M) |m| {
            for (0..N) |n| {
                var ref_q8: f32 = 0.0;
                var ref_bf: f32 = 0.0;
                for (0..K) |k| {
                    const xv = bf16ToF32(x_host[m * K + k]);
                    ref_q8 += xv * w_deq[n * K + k];
                    ref_bf += xv * bf16ToF32(w_host[n * K + k]);
                }
                try std.testing.expect(@abs(bf16ToF32(out_m37[m * N + n]) - ref_q8) < 0.025);
                try std.testing.expect(@abs(bf16ToF32(out_bf[m * N + n]) - ref_bf) < 0.025);
                if (m < 9) {
                    try std.testing.expect(@abs(bf16ToF32(out_m9[m * N + n]) - ref_q8) < 0.025);
                }
                if (m == 0) {
                    try std.testing.expect(@abs(bf16ToF32(out_qmv1[n]) - ref_q8) < 0.025);
                    try std.testing.expect(@abs(bf16ToF32(out_qmv4[n]) - ref_q8) < 0.025);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Neuron-Major Sparse Q8 ReLU^2 (K=8192, N=256, ~88% zeros! Full Ergo K depth!)
    //    Verify sorted compaction, M=1 vs M=9 0-bit parity, and q8_nm_nax_32 (M=41)
    // -------------------------------------------------------------------------
    {
        const M: usize = 41;
        const K: usize = 8192;
        const N: usize = 256;
        const NG: usize = N / 64;

        const x_buf = try ctx.allocBuffer(M * K * 2);
        defer x_buf.deinit();
        const w_buf = try ctx.allocBuffer(K * N);
        defer w_buf.deinit();
        const s_buf = try ctx.allocBuffer(K * NG * 2);
        defer s_buf.deinit();
        const idx_buf = try ctx.allocBuffer(M * K * 4);
        defer idx_buf.deinit();
        const val_buf = try ctx.allocBuffer(M * K * 2);
        defer val_buf.deinit();
        const cnt_buf = try ctx.allocBuffer(M * 4);
        defer cnt_buf.deinit();
        const y_m1 = try ctx.allocBuffer(N * 2);
        defer y_m1.deinit();
        const y_m9 = try ctx.allocBuffer(9 * N * 2);
        defer y_m9.deinit();
        const y_m35 = try ctx.allocBuffer(M * N * 2);
        defer y_m35.deinit();
        ctx.commitResidency();

        // Bias X negative so ~88% of entries are <= 0 (matching real Ergo ReLU^2 sparsity!)
        const x_host = x_buf.slice(u16, M * K);
        fillRandomBf16(&prng, x_host, 1.0, -0.75);

        const w_host = w_buf.slice(i8, K * N);
        const s_host = s_buf.slice(u16, K * NG);
        const r = prng.random();
        for (w_host) |*q| q.* = @as(i8, @intCast(r.intRangeAtMost(i16, -127, 127)));
        for (s_host) |*sc| sc.* = f32ToBf16(r.float(f32) * 0.005 + 0.0005);

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // M = 1 sparse
        enc.setPipeline(p_sidx);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(idx_buf, 0, 1);
        enc.setBuffer(val_buf, 0, 2);
        enc.setBuffer(cnt_buf, 0, 3);
        enc.setValue(SparseIndexParams{ .rows = 1, .width = K }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_sgemv);
        enc.setBuffer(idx_buf, 0, 0);
        enc.setBuffer(val_buf, 0, 1);
        enc.setBuffer(cnt_buf, 0, 2);
        enc.setBuffer(w_buf, 0, 3);
        enc.setBuffer(s_buf, 0, 4);
        enc.setBuffer(y_m1, 0, 5);
        enc.setValue(SparseNmParams{ .rows = 1, .K = K, .N = N, .add_res = 0 }, 6);
        enc.dispatchGroups(.{ .width = NG, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // M = 9 sparse
        enc.setPipeline(p_sidx);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(idx_buf, 0, 1);
        enc.setBuffer(val_buf, 0, 2);
        enc.setBuffer(cnt_buf, 0, 3);
        enc.setValue(SparseIndexParams{ .rows = 9, .width = K }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 9, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_sgemv);
        enc.setBuffer(idx_buf, 0, 0);
        enc.setBuffer(val_buf, 0, 1);
        enc.setBuffer(cnt_buf, 0, 2);
        enc.setBuffer(w_buf, 0, 3);
        enc.setBuffer(s_buf, 0, 4);
        enc.setBuffer(y_m9, 0, 5);
        enc.setValue(SparseNmParams{ .rows = 9, .K = K, .N = N, .add_res = 0 }, 6);
        enc.dispatchGroups(.{ .width = NG, .height = 9, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // M = 35 NAX prefill
        enc.setPipeline(p_snax);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(s_buf, 0, 2);
        enc.setBuffer(y_m35, 0, 3);
        enc.setValue(SparseNmParams{ .rows = M, .K = K, .N = N, .add_res = 0 }, 4);
        enc.dispatchGroups(.{ .width = (M + 31) / 32, .height = NG, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.end();
        cb.commit();
        try ctx.waitIdle();

        // Verify strictly sorted active indices & 0-bit parity between M=1 and M=9
        const cnts = cnt_buf.slice(u32, 9);
        const idxs = idx_buf.slice(u32, 9 * K);
        for (0..9) |row| {
            try std.testing.expect(cnts[row] > 0 and cnts[row] < K / 3);
            for (1..cnts[row]) |j| {
                try std.testing.expect(idxs[row * K + j] > idxs[row * K + j - 1]);
            }
        }
        const ym1_s = y_m1.slice(u16, N);
        const ym9_s = y_m9.slice(u16, 9 * N);
        const ym35_s = y_m35.slice(u16, M * N);
        for (0..N) |n| {
            try std.testing.expectEqual(ym1_s[n], ym9_s[n]);
        }

        // Verify numerical accuracy vs CPU reference
        for (0..M) |m| {
            for (0..N) |n| {
                const g = n / 64;
                var ref: f32 = 0.0;
                for (0..K) |k| {
                    const xv = bf16ToF32(x_host[m * K + k]);
                    if (xv > 0.0) {
                        const a_val = bf16ToF32(f32ToBf16(xv * xv));
                        const sc = bf16ToF32(s_host[k * NG + g]);
                        const wv: f32 = @floatFromInt(w_host[k * N + n]);
                        ref += a_val * sc * wv;
                    }
                }
                const v35 = bf16ToF32(ym35_s[m * N + n]);
                try std.testing.expect(!std.math.isNan(v35));
                if (m < 9) {
                    const v9 = bf16ToF32(ym9_s[m * N + n]);
                    try std.testing.expect(!std.math.isNan(v9));
                    try std.testing.expect(@abs(v9 - ref) < 0.15);
                }
                try std.testing.expect(@abs(v35 - ref) < 0.15);
            }
        }
    }
}

test "Metal GPU live verification: ergo_flash_attn_gqa8 (single & split-KV combine) matches ergo_flash_attn" {
    var ctx = mtl.Context.init(128) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();
    const p_ref = try ctx.makePipeline(lib, "ergo_flash_attn");
    defer p_ref.deinit();
    const p_gqa8 = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8");
    defer p_gqa8.deinit();
    const p_comb = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_combine");
    defer p_comb.deinit();

    const num_kv_heads: u32 = 2;
    const num_heads: u32 = 16; // 8:1 GQA
    const hd: u32 = 128;
    const seq_len: u32 = 263;
    const rows: u32 = 3;
    const splits: u32 = 4;

    const q_buf = try ctx.allocBuffer(rows * num_heads * hd * 2);
    defer q_buf.deinit();
    const k_buf = try ctx.allocBuffer(seq_len * num_kv_heads * hd * 2);
    defer k_buf.deinit();
    const v_buf = try ctx.allocBuffer(seq_len * num_kv_heads * hd * 2);
    defer v_buf.deinit();
    const sl_buf = try ctx.allocBuffer(rows * 4);
    defer sl_buf.deinit();
    const out_ref = try ctx.allocBuffer(rows * num_heads * hd * 2);
    defer out_ref.deinit();
    const out_gqa1 = try ctx.allocBuffer(rows * num_heads * hd * 2);
    defer out_gqa1.deinit();
    const out_gqa4 = try ctx.allocBuffer(rows * num_heads * hd * 2);
    defer out_gqa4.deinit();
    const p_acc = try ctx.allocBuffer(rows * splits * num_heads * hd * 4);
    defer p_acc.deinit();
    const p_ml = try ctx.allocBuffer(rows * splits * num_heads * 8);
    defer p_ml.deinit();
    ctx.commitResidency();

    var prng = std.Random.DefaultPrng.init(0xE060_4774);
    fillRandomBf16(&prng, q_buf.slice(u16, rows * num_heads * hd), 0.5, 0.0);
    fillRandomBf16(&prng, k_buf.slice(u16, seq_len * num_kv_heads * hd), 0.5, 0.0);
    fillRandomBf16(&prng, v_buf.slice(u16, seq_len * num_kv_heads * hd), 0.5, 0.0);
    const sls = sl_buf.slice(u32, rows);
    sls[0] = 65;
    sls[1] = 180;
    sls[2] = seq_len;

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    // Reference ergo_flash_attn
    enc.setPipeline(p_ref);
    enc.setBuffer(q_buf, 0, 0);
    enc.setBuffer(k_buf, 0, 1);
    enc.setBuffer(v_buf, 0, 2);
    enc.setBuffer(sl_buf, 0, 3);
    enc.setBuffer(out_ref, 0, 4);
    enc.setValue(model_params.ErgoAttnParams{
        .rows = rows,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads,
        .ring_size = 0,
        .sliding_window = 0,
        .scale = scale,
    }, 5);
    enc.dispatchGroups(.{ .width = num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    // GQA 8:1 num_splits = 1
    enc.setPipeline(p_gqa8);
    enc.setBuffer(q_buf, 0, 0);
    enc.setBuffer(k_buf, 0, 1);
    enc.setBuffer(v_buf, 0, 2);
    enc.setBuffer(sl_buf, 0, 3);
    enc.setBuffer(out_gqa1, 0, 4);
    enc.setBuffer(p_acc, 0, 5);
    enc.setBuffer(p_ml, 0, 6);
    enc.setValue(model_params.ErgoSplitAttnParams{
        .rows = rows,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads,
        .ring_size = 0,
        .sliding_window = 0,
        .num_splits = 1,
        .scale = scale,
    }, 7);
    enc.dispatchGroups(.{ .width = num_kv_heads, .height = 1, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });

    // GQA 8:1 num_splits = 4 + combine
    const sp4 = model_params.ErgoSplitAttnParams{
        .rows = rows,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads,
        .ring_size = 0,
        .sliding_window = 0,
        .num_splits = splits,
        .scale = scale,
    };
    enc.setPipeline(p_gqa8);
    enc.setBuffer(q_buf, 0, 0);
    enc.setBuffer(k_buf, 0, 1);
    enc.setBuffer(v_buf, 0, 2);
    enc.setBuffer(sl_buf, 0, 3);
    enc.setBuffer(out_gqa4, 0, 4);
    enc.setBuffer(p_acc, 0, 5);
    enc.setBuffer(p_ml, 0, 6);
    enc.setValue(sp4, 7);
    enc.dispatchGroups(.{ .width = num_kv_heads, .height = splits, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_comb);
    enc.setBuffer(p_acc, 0, 0);
    enc.setBuffer(p_ml, 0, 1);
    enc.setBuffer(out_gqa4, 0, 2);
    enc.setValue(sp4, 3);
    enc.dispatchGroups(.{ .width = num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const r_s = out_ref.slice(u16, rows * num_heads * hd);
    const g1_s = out_gqa1.slice(u16, rows * num_heads * hd);
    const g4_s = out_gqa4.slice(u16, rows * num_heads * hd);
    for (0..r_s.len) |i| {
        const vr = bf16ToF32(r_s[i]);
        const v1 = bf16ToF32(g1_s[i]);
        const v4 = bf16ToF32(g4_s[i]);
        try std.testing.expect(@abs(v1 - vr) < 0.015);
        try std.testing.expect(@abs(v4 - vr) < 0.015);
    }
}

test "Metal 4 GPU live verification: q6_nax_16/16_sk8/32/64 + M=1 vs M=9 0-bit parity" {
    var ctx = try mtl.Context.init(1024);
    defer ctx.deinit();
    if (!ctx.has_metal4) return error.SkipZigTest;

    const lib = ctx.compileSourceM4(shaders.qk8, .fast) catch return error.SkipZigTest;
    defer lib.deinit();

    const p16 = try ctx.makePipeline(lib, "q6_nax_16");
    defer p16.deinit();
    const p16s = try ctx.makePipeline(lib, "q6_nax_16_sk8");
    defer p16s.deinit();
    const p32 = try ctx.makePipeline(lib, "q6_nax_32");
    defer p32.deinit();
    const p64 = try ctx.makePipeline(lib, "q6_nax_64");
    defer p64.deinit();

    var prng = std.Random.DefaultPrng.init(0x5106_0606);
    const M: usize = 67;
    const N: usize = 128;
    const K: usize = 512;
    const G: usize = K / weights.q6_gs;
    const T: usize = N / weights.q6_nt;

    const x_buf = try ctx.allocBuffer(M * K * 2);
    defer x_buf.deinit();
    const w_q6_buf = try ctx.allocBuffer(weights.Qk6Matrix.byteSize(N, K));
    defer w_q6_buf.deinit();
    const y_m1 = try ctx.allocBuffer(N * 2);
    defer y_m1.deinit();
    const y_m9 = try ctx.allocBuffer(9 * N * 2);
    defer y_m9.deinit();
    const y_m1s = try ctx.allocBuffer(N * 2);
    defer y_m1s.deinit();
    const y_m9s = try ctx.allocBuffer(9 * N * 2);
    defer y_m9s.deinit();
    const y_m32 = try ctx.allocBuffer(M * N * 2);
    defer y_m32.deinit();
    const y_m64 = try ctx.allocBuffer(M * N * 2);
    defer y_m64.deinit();
    ctx.commitResidency();

    const x_host = x_buf.slice(u16, M * K);
    fillRandomBf16(&prng, x_host, 0.5, 0.0);

    const w_deq = try std.testing.allocator.alloc(f32, N * K);
    defer std.testing.allocator.free(w_deq);
    const r = prng.random();
    const dst = w_q6_buf.ptr;
    for (0..T) |ti| {
        for (0..G) |g| {
            const blk = dst + (ti * G + g) * weights.q6_block_bytes;
            const lo_dst: [*]u8 = blk;
            const hi_dst: [*]u8 = blk + weights.q6_lo_bytes;
            const sc_dst: [*]align(1) u16 = @ptrCast(blk + weights.q6_codes_per_block);
            for (0..weights.q6_nt) |rr| {
                const row = ti * weights.q6_nt + rr;
                const sc_bf = f32ToBf16(r.float(f32) * 0.02 + 0.002);
                sc_dst[rr] = sc_bf;
                const sc = bf16ToF32(sc_bf);
                var uq: [weights.q6_gs]u8 = undefined;
                for (0..weights.q6_gs) |cc| {
                    const q_i: i32 = r.intRangeAtMost(i32, -31, 31);
                    uq[cc] = @intCast(q_i + 32);
                    w_deq[row * K + g * weights.q6_gs + cc] = @as(f32, @floatFromInt(q_i)) * sc;
                }
                const r_lo = lo_dst + rr * 32;
                const r_hi = hi_dst + rr * 16;
                for (0..4) |pc| {
                    const base = pc * 16;
                    for (0..4) |kk| {
                        const v0 = uq[base + kk];
                        const v1 = uq[base + kk + 4];
                        const v2 = uq[base + kk + 8];
                        const v3 = uq[base + kk + 12];
                        r_lo[pc * 8 + kk] = (v0 & 0x0F) | ((v1 & 0x0F) << 4);
                        r_lo[pc * 8 + 4 + kk] = (v2 & 0x0F) | ((v3 & 0x0F) << 4);
                        r_hi[pc * 4 + kk] = ((v0 >> 4) & 0x03) | (((v1 >> 4) & 0x03) << 2) | (((v2 >> 4) & 0x03) << 4) | (((v3 >> 4) & 0x03) << 6);
                    }
                }
            }
        }
    }

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    // q6_nax_16: M=1 and M=9
    enc.setPipeline(p16);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(w_q6_buf, 0, 1);
    enc.setBuffer(y_m1, 0, 2);
    enc.setValue(Q8Params{ .M = 1, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 }, 3);
    enc.dispatchGroups(.{ .width = 1, .height = T, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setBuffer(y_m9, 0, 2);
    enc.setValue(Q8Params{ .M = 9, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 }, 3);
    enc.dispatchGroups(.{ .width = 1, .height = T, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    // q6_nax_16_sk8: M=1 and M=9
    enc.setPipeline(p16s);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(w_q6_buf, 0, 1);
    enc.setBuffer(y_m1s, 0, 2);
    enc.setValue(Q8Params{ .M = 1, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 }, 3);
    enc.dispatchGroups(.{ .width = 1, .height = T, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setBuffer(y_m9s, 0, 2);
    enc.setValue(Q8Params{ .M = 9, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 }, 3);
    enc.dispatchGroups(.{ .width = 1, .height = T, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    // q6_nax_32 & q6_nax_64: M=67
    enc.setPipeline(p32);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(w_q6_buf, 0, 1);
    enc.setBuffer(y_m32, 0, 2);
    enc.setValue(Q8Params{ .M = M, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 }, 3);
    enc.dispatchGroups(.{ .width = (M + 31) / 32, .height = T, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setPipeline(p64);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(w_q6_buf, 0, 1);
    enc.setBuffer(y_m64, 0, 2);
    enc.setValue(Q8Params{ .M = M, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 }, 3);
    enc.dispatchGroups(.{ .width = (M + 63) / 64, .height = T, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const o1 = y_m1.slice(u16, N);
    const o9 = y_m9.slice(u16, 9 * N);
    const o1s = y_m1s.slice(u16, N);
    const o9s = y_m9s.slice(u16, 9 * N);
    const o32 = y_m32.slice(u16, M * N);
    const o64 = y_m64.slice(u16, M * N);

    // 0-bit-diff M=1 vs M=9 parity on BOTH q6_nax_16 and q6_nax_16_sk8!
    for (0..N) |n| {
        try std.testing.expectEqual(o1[n], o9[n]);
        try std.testing.expectEqual(o1s[n], o9s[n]);
    }
    for (0..M) |m| {
        for (0..N) |n| {
            var ref: f32 = 0.0;
            for (0..K) |k| ref += bf16ToF32(x_host[m * K + k]) * w_deq[n * K + k];
            try std.testing.expect(@abs(bf16ToF32(o32[m * N + n]) - ref) < 0.025);
            try std.testing.expect(@abs(bf16ToF32(o64[m * N + n]) - ref) < 0.025);
            if (m < 9) {
                try std.testing.expect(@abs(bf16ToF32(o9[m * N + n]) - ref) < 0.025);
                try std.testing.expect(@abs(bf16ToF32(o9s[m * N + n]) - ref) < 0.025);
            }
        }
    }

    // Also verify SiOQ v0.8 A8 NAX kernels: q6_nax_a8_32 & q6_nax_a8_64 against exact ref!
    const pa8_32 = try ctx.makePipeline(lib, "q6_nax_a8_32");
    defer pa8_32.deinit();
    const pa8_64 = try ctx.makePipeline(lib, "q6_nax_a8_64");
    defer pa8_64.deinit();
    const y_a8_32 = try ctx.allocBuffer(M * N * 2);
    defer y_a8_32.deinit();
    const y_a8_64 = try ctx.allocBuffer(M * N * 2);
    defer y_a8_64.deinit();
    ctx.commitResidency();
    var cb_a8 = ctx.beginCommandBuffer();
    var enc_a8 = cb_a8.beginCompute();
    enc_a8.setPipeline(pa8_32);
    enc_a8.setBuffer(x_buf, 0, 0);
    enc_a8.setBuffer(w_q6_buf, 0, 1);
    enc_a8.setBuffer(y_a8_32, 0, 2);
    enc_a8.setValue(Q8Params{ .M = M, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 }, 3);
    enc_a8.dispatchGroups(.{ .width = (M + 31) / 32, .height = T, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc_a8.setPipeline(pa8_64);
    enc_a8.setBuffer(x_buf, 0, 0);
    enc_a8.setBuffer(w_q6_buf, 0, 1);
    enc_a8.setBuffer(y_a8_64, 0, 2);
    enc_a8.setValue(Q8Params{ .M = M, .K = K, .N = N, .G = G, .first_row = 0, .add_res = 0, .tile_first = 0 }, 3);
    enc_a8.dispatchGroups(.{ .width = (M + 63) / 64, .height = T, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc_a8.end();
    cb_a8.commit();
    try ctx.waitIdle();

    const oa8_32 = y_a8_32.slice(u16, M * N);
    const oa8_64 = y_a8_64.slice(u16, M * N);
    var sq_sig: f64 = 0.0;
    var sq_err: f64 = 0.0;
    for (0..M) |m| {
        for (0..N) |n| {
            var ref: f32 = 0.0;
            for (0..K) |k| ref += bf16ToF32(x_host[m * K + k]) * w_deq[n * K + k];
            const v32 = bf16ToF32(oa8_32[m * N + n]);
            const v64 = bf16ToF32(oa8_64[m * N + n]);
            try std.testing.expectEqual(oa8_32[m * N + n], oa8_64[m * N + n]);
            sq_sig += @as(f64, ref) * @as(f64, ref);
            const d = @as(f64, v32 - ref);
            sq_err += d * d;
            _ = v64;
        }
    }
    const snr_db = 10.0 * @log10(sq_sig / @max(sq_err, 1e-18));
    try std.testing.expect(snr_db > 38.0);
}

test "Metal 4 GPU live verification: q8_nm_nax_i8_32 zero-skip INT8 NAX" {
    var ctx = mtl.Context.init(128) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    const lib = ctx.compileSourceM4(shaders.qk8, .fast) catch return;
    defer lib.deinit();

    const p_ref = try ctx.makePipeline(lib, "q8_nm_nax_32");
    defer p_ref.deinit();
    const p_i8 = try ctx.makePipeline(lib, "q8_nm_nax_i8_32");
    defer p_i8.deinit();

    const M: usize = 37;
    const K: usize = 512;
    const N: usize = 128;
    const x_buf = try ctx.allocBuffer(M * K * 2);
    defer x_buf.deinit();
    const w_buf = try ctx.allocBuffer(K * N);
    defer w_buf.deinit();
    const sc_buf = try ctx.allocBuffer(K * (N / 64) * 2);
    defer sc_buf.deinit();
    const y_ref = try ctx.allocBuffer(M * N * 2);
    defer y_ref.deinit();
    const y_i8 = try ctx.allocBuffer(M * N * 2);
    defer y_i8.deinit();
    ctx.commitResidency();

    var prng = std.Random.DefaultPrng.init(0x5100_0088);
    const r = prng.random();
    const x_sl = x_buf.slice(u16, M * K);
    for (x_sl) |*v| {
        // ~85% negative/zero so ReLU^2 leaves ~15% active neurons!
        const f = if (r.float(f32) < 0.85) -r.float(f32) else r.float(f32) * 1.5;
        v.* = f32ToBf16(f);
    }
    const w_sl = w_buf.slice(i8, K * N);
    for (w_sl) |*v| v.* = @intCast(r.intRangeAtMost(i16, -120, 120));
    const sc_sl = sc_buf.slice(u16, K * (N / 64));
    for (sc_sl) |*v| v.* = f32ToBf16(0.01 + 0.04 * r.float(f32));

    const nm_p = SparseNmParams{ .rows = M, .K = K, .N = N, .add_res = 0 };
    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_ref);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(w_buf, 0, 1);
    enc.setBuffer(sc_buf, 0, 2);
    enc.setBuffer(y_ref, 0, 3);
    enc.setValue(nm_p, 4);
    enc.dispatchGroups(.{ .width = (M + 31) / 32, .height = N / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_i8);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(w_buf, 0, 1);
    enc.setBuffer(sc_buf, 0, 2);
    enc.setBuffer(y_i8, 0, 3);
    enc.setValue(nm_p, 4);
    enc.dispatchGroups(.{ .width = (M + 31) / 32, .height = N / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const or_sl = y_ref.slice(u16, M * N);
    const oi_sl = y_i8.slice(u16, M * N);
    var sq_sig: f64 = 0.0;
    var sq_err: f64 = 0.0;
    for (0..M * N) |i| {
        const vr = bf16ToF32(or_sl[i]);
        const vi = bf16ToF32(oi_sl[i]);
        sq_sig += @as(f64, vr) * @as(f64, vr);
        const d = @as(f64, vi - vr);
        sq_err += d * d;
    }
    const snr_db = 10.0 * @log10(sq_sig / @max(sq_err, 1e-18));
    try std.testing.expect(snr_db > 36.0);
}
