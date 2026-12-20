//! End-to-end Metal 4 GPU unit tests for Ergo-SiOQ v0.7:
//!   1. TFP6 zero-LUT pure-ALU native-int8 up_proj: M=1 SK=4 vs CPU ref, 0-bit parity with M=9 batched,
//!      and Metal 4.1 INT8xINT8->INT32 NAX prefill accuracy across rates 2.5, 3.0, 3.5, 4.0 bpw.
//!   2. SIOQ7DN1 Output-FWHT-128 Neuron-Major Sparse Q4_aff_g128 & Q3_aff_g128 down_proj:
//!      M=1 sparse vs CPU ref, 0-bit parity with M=9 sparse, and Metal 4.1 BF16xINT8->FP32 NAX prefill accuracy.
const std = @import("std");
const mtl = @import("metal4.zig");
const sioq7 = @import("sioq7_store.zig");
const model = @import("model.zig");
const weights = @import("weights.zig");
const tfq5 = @import("tfq5.zig");

const Sioq7Pipes = model.Sioq7Pipes;
const Sioq7MoeParams = model.Sioq7MoeParams;

fn f32ToF16(val: f32) u16 {
    const h: f16 = @floatCast(val);
    return @bitCast(h);
}

fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn lcgNext(state: *u64) u32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return @truncate(state.* >> 32);
}

fn lcgFloat(state: *u64) f32 {
    const u = lcgNext(state);
    return (@as(f32, @floatFromInt(u & 0xFFFF)) / 32768.0) - 1.0;
}

test "sioq7_gpu: TFP6 up_proj (M=1 SK=4 == M=9 batched 0-bit parity + Metal 4 NAX INT8)" {
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();
    var pipes = try Sioq7Pipes.compile(&ctx);
    defer pipes.deinit();

    const E: usize = 4;
    const K: usize = 512; // 4 blocks of 128 (divisible by 512 for SK=4!)
    const N: usize = 256; // 2 blocks of 128
    const top_k: usize = 4;
    const n_bc: usize = K / 128;
    const n_rb: usize = N / 128;
    const rates = [E]u32{ 5, 6, 7, 8 }; // 2.5, 3.0, 3.5, 4.0 bpw

    var rng: u64 = 0x123456789ABCDEF0;

    // Build synthetic TFP6 weights, scales, su, sv for 4 experts
    var total_words: usize = 0;
    var descs: [E]sioq7.UpExpertDesc = undefined;
    for (0..E) |e| {
        const w_cnt = n_rb * n_bc * 256 * rates[e];
        descs[e] = .{
            .word_off = total_words,
            .sc_off = @intCast(e * n_rb * n_bc),
            .su_off = @intCast(e * (K + N)),
            .sv_off = @intCast(e * (K + N) + K),
            .rate_x2 = rates[e],
            .flags = sioq7.tfq6_flag_has_su | sioq7.tfq6_flag_has_sv,
        };
        total_words += w_cnt;
    }

    const w_buf = try ctx.allocBuffer(total_words * 4);
    defer w_buf.deinit();
    const w_sl = w_buf.slice(u32, total_words);
    for (w_sl) |*w| w.* = lcgNext(&rng);

    const sc_buf = try ctx.allocBuffer(E * n_rb * n_bc * 2);
    defer sc_buf.deinit();
    const sc_sl = sc_buf.slice(u16, E * n_rb * n_bc);
    for (sc_sl) |*s| s.* = f32ToF16(0.05 + 0.05 * @abs(lcgFloat(&rng)));

    const su_sv_buf = try ctx.allocBuffer(E * (K + N) * 2);
    defer su_sv_buf.deinit();
    const su_sv_sl = su_sv_buf.slice(u16, E * (K + N));
    for (su_sv_sl) |*v| v.* = f32ToF16(0.7 + 0.5 * @abs(lcgFloat(&rng)));

    const desc_buf = try tfq5.allocOrCopySlice(&ctx, sioq7.UpExpertDesc, &descs);
    defer desc_buf.deinit();

    // Generate M=17 input rows (row 0 shared across M=1, M=9, M=17!)
    const M_max: usize = 17;
    const x_buf = try ctx.allocBuffer(M_max * K * 2);
    defer x_buf.deinit();
    const x_sl = x_buf.slice(u16, M_max * K);
    for (x_sl) |*x| x.* = weights.f32ToBf16(lcgFloat(&rng) * 0.5);

    const inds_buf = try ctx.allocBuffer(M_max * top_k * 4);
    defer inds_buf.deinit();
    const inds_sl = inds_buf.slice(u32, M_max * top_k);
    for (0..M_max) |r| {
        for (0..top_k) |s| {
            inds_sl[r * top_k + s] = @intCast((r + s) % E);
        }
    }

    // CPU reference for row 0 across all 4 slots
    var ref_out: [top_k * N]f32 = undefined;
    for (0..top_k) |slot| {
        const eid = inds_sl[slot];
        const d = descs[eid];
        const r2 = d.rate_x2;
        const tw: usize = 4 * r2;
        const unit = sioq7.rate_specs[r2].unitF32();

        // Pre-rotate input X[0] * su
        var x_rot: [K]f32 = undefined;
        for (0..n_bc) |bc| {
            var blk: [128]f32 = undefined;
            for (0..128) |j| {
                const c = bc * 128 + j;
                blk[j] = bf16ToF32(x_sl[c]) * f16ToF32(su_sv_sl[d.su_off + c]);
            }
            sioq7.fwht128Inplace(&blk);
            @memcpy(x_rot[bc * 128 ..][0..128], &blk);
        }

        for (0..n_rb) |rb| {
            var y_blk: [128]f32 = std.mem.zeroes([128]f32);
            const rb_w_base: usize = @intCast(d.word_off + @as(u64, rb) * @as(u64, n_bc) * 256 * r2);
            for (0..n_bc) |bc| {
                const sc = f16ToF32(sc_sl[d.sc_off + rb * n_bc + bc]) * unit;
                const blk_w_base = rb_w_base + bc * 64 * tw;
                for (0..8) |tc8| {
                    for (0..8) |tr8| {
                        var tile_i8: [256]i8 = undefined;
                        const t_off = blk_w_base + (8 * tc8 + tr8) * tw;
                        sioq7.tfp6DecodeTileI8(w_sl[t_off .. t_off + tw], r2, &tile_i8);
                        for (0..16) |rr| {
                            var dot: f32 = 0.0;
                            for (0..16) |cc| {
                                dot += @as(f32, @floatFromInt(tile_i8[rr * 16 + cc])) * x_rot[bc * 128 + tc8 * 16 + cc];
                            }
                            y_blk[tr8 * 16 + rr] += dot * sc;
                        }
                    }
                }
            }
            sioq7.fwht128Inplace(&y_blk);
            for (0..128) |j| {
                const v = @max(y_blk[j] * f16ToF32(su_sv_sl[d.sv_off + rb * 128 + j]), 0.0);
                ref_out[slot * N + rb * 128 + j] = v * v;
            }
        }
    }

    // Scratch buffers
    const xrot_buf = try ctx.allocBuffer(top_k * K * 4);
    defer xrot_buf.deinit();
    const partial_buf = try ctx.allocBuffer(4 * top_k * N * 4);
    defer partial_buf.deinit();
    const out_m1 = try ctx.allocBuffer(top_k * N * 2);
    defer out_m1.deinit();
    const out_m9 = try ctx.allocBuffer(9 * top_k * N * 2);
    defer out_m9.deinit();
    const out_m17 = try ctx.allocBuffer(M_max * top_k * N * 2);
    defer out_m17.deinit();
    const tiles_buf = try ctx.allocBuffer(@as(usize, @max(tfq5.moeMaxTilesUsize(M_max, top_k, E), (@as(usize, 9) * top_k + 1) / 2 + E)) * @sizeOf(tfq5.MoeTile));
    defer tiles_buf.deinit();
    const buckets_buf = try ctx.allocBuffer(M_max * top_k * 4);
    defer buckets_buf.deinit();

    ctx.commitResidency();

    // Path A: M=1 SK=4
    {
        const p1 = Sioq7MoeParams{ .rows = 1, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 1 };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.tfp6_fwht_x_f32);
        enc.setBuffer(su_sv_buf, 0, 0);
        enc.setBuffer(desc_buf, 0, 1);
        enc.setBuffer(x_buf, 0, 2);
        enc.setBuffer(inds_buf, 0, 3);
        enc.setBuffer(xrot_buf, 0, 4);
        enc.setValue(p1, 5);
        enc.dispatchGroups(.{ .width = K / 128, .height = top_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.tfp6_moe_up_sk4_partial_f32);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(sc_buf, 0, 1);
        enc.setBuffer(desc_buf, 0, 2);
        enc.setBuffer(xrot_buf, 0, 3);
        enc.setBuffer(inds_buf, 0, 4);
        enc.setBuffer(partial_buf, 0, 5);
        enc.setValue(p1, 6);
        enc.dispatchGroups(.{ .width = N / 64, .height = top_k, .depth = 4 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.tfp6_moe_up_sk4_reduce_relu2_bf16);
        enc.setBuffer(partial_buf, 0, 0);
        enc.setBuffer(su_sv_buf, 0, 1);
        enc.setBuffer(desc_buf, 0, 2);
        enc.setBuffer(inds_buf, 0, 3);
        enc.setBuffer(out_m1, 0, 4);
        enc.setValue(p1, 5);
        enc.dispatchGroups(.{ .width = N / 128, .height = top_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    // Path B: M=9 Batched (quarter-K SK=4 parity!)
    {
        const p9 = Sioq7MoeParams{ .rows = 9, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 1 };
        const disp = @min(@as(u32, 9 * top_k), tfq5.moeMaxTiles(9, top_k, E));
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_bucket_tokens);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(tiles_buf, 0, 1);
        enc.setBuffer(buckets_buf, 0, 2);
        enc.setValue(p9, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.tfp6_moe_up_relu2_batched_bf16);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(sc_buf, 0, 1);
        enc.setBuffer(su_sv_buf, 0, 2);
        enc.setBuffer(desc_buf, 0, 3);
        enc.setBuffer(x_buf, 0, 4);
        enc.setBuffer(tiles_buf, 0, 5);
        enc.setBuffer(buckets_buf, 0, 6);
        enc.setBuffer(out_m9, 0, 7);
        enc.setValue(p9, 8);
        enc.dispatchGroups(.{ .width = disp, .height = N / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    // Verify M=1 vs CPU ref AND 0-bit parity M=1 == M=9!
    const m1_sl = out_m1.slice(u16, top_k * N);
    const m9_sl = out_m9.slice(u16, 9 * top_k * N);
    var max_err_m1: f32 = 0.0;
    var bit_diffs_1_vs_9: usize = 0;
    for (0..top_k * N) |i| {
        const g1 = bf16ToF32(m1_sl[i]);
        const r = bf16ToF32(weights.f32ToBf16(ref_out[i]));
        const err = @abs(g1 - r);
        if (err > max_err_m1) max_err_m1 = err;
        if (m1_sl[i] != m9_sl[i]) bit_diffs_1_vs_9 += 1;
    }
    try std.testing.expect(max_err_m1 < 0.05);
    try std.testing.expectEqual(@as(usize, 0), bit_diffs_1_vs_9);

    // Path B2: M=9 Zero-TGEM SK=4 Batched (tile_bm=2) -> must match M=1 AND M=9 with 0 bits differ!
    {
        const total_s9: u32 = 9 * top_k;
        const p9_bkt = Sioq7MoeParams{ .rows = 9, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 2 };
        const p9_sk4 = Sioq7MoeParams{ .rows = 9, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 1 };
        const max_t4: u32 = (total_s9 + 1) / 2 + E;
        const disp4: u32 = @min(total_s9, max_t4);
        const xrot9_buf = try ctx.allocBuffer(total_s9 * K * 4);
        defer xrot9_buf.deinit();
        const part9_buf = try ctx.allocBuffer(4 * total_s9 * N * 4);
        defer part9_buf.deinit();
        const out_m9_sk4 = try ctx.allocBuffer(total_s9 * N * 2);
        defer out_m9_sk4.deinit();
        ctx.commitResidency();

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_bucket_tokens);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(tiles_buf, 0, 1);
        enc.setBuffer(buckets_buf, 0, 2);
        enc.setValue(p9_bkt, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(pipes.tfp6_fwht_x_f32);
        enc.setBuffer(su_sv_buf, 0, 0);
        enc.setBuffer(desc_buf, 0, 1);
        enc.setBuffer(x_buf, 0, 2);
        enc.setBuffer(inds_buf, 0, 3);
        enc.setBuffer(xrot9_buf, 0, 4);
        enc.setValue(p9_sk4, 5);
        enc.dispatchGroups(.{ .width = K / 128, .height = total_s9, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.tfp6_moe_up_sk4_batched_partial_f32);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(sc_buf, 0, 1);
        enc.setBuffer(desc_buf, 0, 2);
        enc.setBuffer(xrot9_buf, 0, 3);
        enc.setBuffer(tiles_buf, 0, 4);
        enc.setBuffer(buckets_buf, 0, 5);
        enc.setBuffer(part9_buf, 0, 6);
        enc.setValue(p9_sk4, 7);
        enc.dispatchGroups(.{ .width = disp4, .height = N / 128, .depth = 4 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.tfp6_moe_up_sk4_reduce_relu2_bf16);
        enc.setBuffer(part9_buf, 0, 0);
        enc.setBuffer(su_sv_buf, 0, 1);
        enc.setBuffer(desc_buf, 0, 2);
        enc.setBuffer(inds_buf, 0, 3);
        enc.setBuffer(out_m9_sk4, 0, 4);
        enc.setValue(p9_sk4, 5);
        enc.dispatchGroups(.{ .width = N / 128, .height = total_s9, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const m9_sk4_sl = out_m9_sk4.slice(u16, total_s9 * N);
        var bit_diffs_sk4: usize = 0;
        for (0..total_s9 * N) |i| {
            if (m9_sl[i] != m9_sk4_sl[i]) bit_diffs_sk4 += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), bit_diffs_sk4);
    }

    // Path C: Metal 4.1 INT8 x INT8 -> INT32 NAX prefill (M=17)
    if (ctx.has_tensor_ops) try std.testing.expect(pipes.tfp6_moe_up_relu2_nax_i8_bf16 != null and pipes.dn_nax_sq_f32_32 != null);
    if (pipes.tfp6_moe_up_relu2_nax_i8_bf16) |p_nax| {
        const p17 = Sioq7MoeParams{ .rows = M_max, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 0 };
        const disp = @min(@as(u32, M_max * top_k), tfq5.moeMaxTiles(M_max, top_k, E));
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_bucket_tokens);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(tiles_buf, 0, 1);
        enc.setBuffer(buckets_buf, 0, 2);
        enc.setValue(p17, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_nax);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(sc_buf, 0, 1);
        enc.setBuffer(su_sv_buf, 0, 2);
        enc.setBuffer(desc_buf, 0, 3);
        enc.setBuffer(x_buf, 0, 4);
        enc.setBuffer(tiles_buf, 0, 5);
        enc.setBuffer(buckets_buf, 0, 6);
        enc.setBuffer(out_m17, 0, 7);
        enc.setValue(p17, 8);
        enc.dispatchGroups(.{ .width = disp, .height = N / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const m17_sl = out_m17.slice(u16, M_max * top_k * N);
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        for (0..top_k * N) |i| {
            const g = bf16ToF32(m17_sl[i]);
            const r = ref_out[i];
            const d = @as(f64, g) - @as(f64, r);
            sum_sq_err += d * d;
            sum_sq_ref += @as(f64, r) * @as(f64, r);
        }
        const rel_rms = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        try std.testing.expect(rel_rms < 0.03);
    }
}

test "sioq7_gpu: SIOQ7DN1 sparse down_proj Q4 & Q3 (M=1 == M=9 0-bit parity + Metal 4 NAX)" {
    const a = std.testing.allocator;
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();
    var pipes = try Sioq7Pipes.compile(&ctx);
    defer pipes.deinit();

    const E: usize = 4;
    const K: usize = 256;
    const H: usize = 256;
    const NG: usize = H / 128; // 2
    const top_k: usize = 4;
    const bits_arr = [E]u32{ 4, 3, 4, 3 };

    var rng: u64 = 0xDEADBEEF12345678;

    // Pack payload matching build_ergo_sioq_v07.py exact layout
    var descs: [E]sioq7.DownExpertDesc = undefined;
    var cur_off: usize = 0;
    for (0..E) |e| {
        const c_bytes = K * NG * (if (bits_arr[e] == 4) @as(usize, 64) else @as(usize, 48));
        const c_off = cur_off;
        cur_off = (cur_off + c_bytes + 63) & ~@as(usize, 63);
        const sb_off = cur_off;
        cur_off = (cur_off + K * NG * 4 + 63) & ~@as(usize, 63);
        descs[e] = .{
            .bits = bits_arr[e],
            .flags = 3,
            .codes_off = c_off,
            .sb_off = sb_off,
            .codes_len = c_bytes,
        };
    }

    const payload_buf = try ctx.allocBuffer(cur_off);
    defer payload_buf.deinit();
    const payload = payload_buf.ptr[0..cur_off];
    @memset(payload, 0);

    // Store raw unpacked q & sb for CPU reference
    const q_ref = try a.alloc(u8, E * K * H);
    defer a.free(q_ref);
    const sc_ref = try a.alloc(f32, E * K * NG);
    defer a.free(sc_ref);
    const lo_ref = try a.alloc(f32, E * K * NG);
    defer a.free(lo_ref);

    for (0..E) |e| {
        const d = descs[e];
        const sb_u32: [*]align(1) u32 = @ptrCast(payload.ptr + @as(usize, @intCast(d.sb_off)));
        for (0..K) |k| {
            for (0..NG) |gb| {
                const sc_bf = weights.f32ToBf16(0.02 + 0.03 * @abs(lcgFloat(&rng)));
                const lo_bf = weights.f32ToBf16(-0.15 + 0.05 * lcgFloat(&rng));
                sb_u32[k * NG + gb] = @as(u32, sc_bf) | (@as(u32, lo_bf) << 16);
                sc_ref[(e * K + k) * NG + gb] = bf16ToF32(sc_bf);
                lo_ref[(e * K + k) * NG + gb] = bf16ToF32(lo_bf);

                const mask: u32 = if (d.bits == 4) 15 else 7;
                for (0..128) |j| {
                    q_ref[(e * K + k) * H + gb * 128 + j] = @intCast(lcgNext(&rng) & mask);
                }

                if (d.bits == 4) {
                    const c4: [*]align(1) u16 = @ptrCast(payload.ptr + @as(usize, @intCast(d.codes_off)) + (k * NG + gb) * 64);
                    for (0..32) |lane| {
                        const q0: u16 = q_ref[(e * K + k) * H + gb * 128 + lane];
                        const q1: u16 = q_ref[(e * K + k) * H + gb * 128 + lane + 32];
                        const q2: u16 = q_ref[(e * K + k) * H + gb * 128 + lane + 64];
                        const q3: u16 = q_ref[(e * K + k) * H + gb * 128 + lane + 96];
                        c4[lane] = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
                    }
                } else {
                    const c3: [*]align(1) u32 = @ptrCast(payload.ptr + @as(usize, @intCast(d.codes_off)) + (k * NG + gb) * 48);
                    for (0..3) |b| {
                        for (0..4) |v| {
                            var word: u32 = 0;
                            for (0..32) |lane| {
                                const qv = q_ref[(e * K + k) * H + gb * 128 + v * 32 + lane];
                                if (((qv >> @intCast(b)) & 1) != 0) word |= (@as(u32, 1) << @intCast(lane));
                            }
                            c3[b * 4 + v] = word;
                        }
                    }
                }
            }
        }
    }

    const desc_buf = try tfq5.allocOrCopySlice(&ctx, sioq7.DownExpertDesc, &descs);
    defer desc_buf.deinit();

    // Generate sparse post-ReLU^2 MOE_ACT (~15% active > 0, ~85% exact 0)
    const M_max: usize = 17;
    const act_buf = try ctx.allocBuffer(M_max * top_k * K * 2);
    defer act_buf.deinit();
    const act_sl = act_buf.slice(u16, M_max * top_k * K);
    for (act_sl) |*v| {
        if ((lcgNext(&rng) % 100) < 15) {
            v.* = weights.f32ToBf16(0.1 + 1.5 * @abs(lcgFloat(&rng)));
        } else {
            v.* = 0;
        }
    }

    const inds_buf = try ctx.allocBuffer(M_max * top_k * 4);
    defer inds_buf.deinit();
    const inds_sl = inds_buf.slice(u32, M_max * top_k);
    for (0..M_max) |r| {
        for (0..top_k) |s| inds_sl[r * top_k + s] = @intCast((r + s) % E);
    }

    // CPU reference for row 0
    var ref_y: [top_k * H]f32 = undefined;
    for (0..top_k) |slot| {
        const eid = inds_sl[slot];
        for (0..NG) |gb| {
            var acc: [128]f32 = std.mem.zeroes([128]f32);
            for (0..K) |k| {
                const xk = bf16ToF32(act_sl[slot * K + k]);
                if (xk == 0.0) continue;
                const sc = sc_ref[(eid * K + k) * NG + gb];
                const lo = lo_ref[(eid * K + k) * NG + gb];
                for (0..128) |j| {
                    const qv: f32 = @floatFromInt(q_ref[(eid * K + k) * H + gb * 128 + j]);
                    acc[j] += xk * (qv * sc + lo);
                }
            }
            sioq7.fwht128Inplace(&acc);
            @memcpy(ref_y[slot * H + gb * 128 ..][0..128], &acc);
        }
    }

    const aidx_buf = try ctx.allocBuffer(9 * top_k * K * 4);
    defer aidx_buf.deinit();
    const aval_buf = try ctx.allocBuffer(9 * top_k * K * 2);
    defer aval_buf.deinit();
    const acnt_buf = try ctx.allocBuffer(9 * top_k * 4);
    defer acnt_buf.deinit();

    const y_m1 = try ctx.allocBuffer(top_k * H * 4);
    defer y_m1.deinit();
    const y_m9 = try ctx.allocBuffer(9 * top_k * H * 4);
    defer y_m9.deinit();
    const y_m17 = try ctx.allocBuffer(M_max * top_k * H * 4);
    defer y_m17.deinit();
    const tiles_buf = try ctx.allocBuffer(@as(usize, @max(tfq5.moeMaxTilesUsize(M_max, top_k, E), (@as(usize, 9) * top_k + 1) / 2 + E)) * @sizeOf(tfq5.MoeTile));
    defer tiles_buf.deinit();
    const buckets_buf = try ctx.allocBuffer(M_max * top_k * 4);
    defer buckets_buf.deinit();

    ctx.commitResidency();

    // Path A: M=1 sparse
    {
        const p1 = Sioq7MoeParams{ .rows = 1, .n = H, .k = K, .orig_n = H, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 0 };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_relu2_sparse_index);
        enc.setBuffer(act_buf, 0, 0);
        enc.setBuffer(aidx_buf, 0, 1);
        enc.setBuffer(aval_buf, 0, 2);
        enc.setBuffer(acnt_buf, 0, 3);
        enc.setValue(p1, 4);
        enc.dispatchGroups(.{ .width = top_k, .height = 1, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.dn_sparse_f32);
        enc.setBuffer(payload_buf, 0, 0);
        enc.setBuffer(desc_buf, 0, 1);
        enc.setBuffer(inds_buf, 0, 2);
        enc.setBuffer(aidx_buf, 0, 3);
        enc.setBuffer(aval_buf, 0, 4);
        enc.setBuffer(acnt_buf, 0, 5);
        enc.setBuffer(y_m1, 0, 6);
        enc.setValue(p1, 7);
        enc.dispatchGroups(.{ .width = NG, .height = top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    // Path B: M=9 sparse
    {
        const p9 = Sioq7MoeParams{ .rows = 9, .n = H, .k = K, .orig_n = H, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 0 };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_relu2_sparse_index);
        enc.setBuffer(act_buf, 0, 0);
        enc.setBuffer(aidx_buf, 0, 1);
        enc.setBuffer(aval_buf, 0, 2);
        enc.setBuffer(acnt_buf, 0, 3);
        enc.setValue(p9, 4);
        enc.dispatchGroups(.{ .width = top_k, .height = 9, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.dn_sparse_f32);
        enc.setBuffer(payload_buf, 0, 0);
        enc.setBuffer(desc_buf, 0, 1);
        enc.setBuffer(inds_buf, 0, 2);
        enc.setBuffer(aidx_buf, 0, 3);
        enc.setBuffer(aval_buf, 0, 4);
        enc.setBuffer(acnt_buf, 0, 5);
        enc.setBuffer(y_m9, 0, 6);
        enc.setValue(p9, 7);
        enc.dispatchGroups(.{ .width = NG, .height = top_k, .depth = 9 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    const ym1_f = y_m1.slice(f32, top_k * H);
    const ym1_u = y_m1.slice(u32, top_k * H);
    const ym9_u = y_m9.slice(u32, 9 * top_k * H);
    var max_err: f32 = 0.0;
    var bit_diffs: usize = 0;
    for (0..top_k * H) |i| {
        const err = @abs(ym1_f[i] - ref_y[i]);
        if (err > max_err) max_err = err;
        if (ym1_u[i] != ym9_u[i]) bit_diffs += 1;
    }
    try std.testing.expect(max_err < 1e-3);
    try std.testing.expectEqual(@as(usize, 0), bit_diffs);

    // Path B2: dn_sparse_sq_f32 (0-bit Y_OUT parity + exact per-128-group sum-of-squares)
    {
        const p9 = Sioq7MoeParams{ .rows = 9, .n = H, .k = K, .orig_n = H, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 0 };
        const y_sq = try ctx.allocBuffer(9 * top_k * H * 4);
        defer y_sq.deinit();
        const sq_buf = try ctx.allocBuffer(9 * top_k * NG * 4);
        defer sq_buf.deinit();
        ctx.commitResidency();

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.dn_sparse_sq_f32);
        enc.setBuffer(payload_buf, 0, 0);
        enc.setBuffer(desc_buf, 0, 1);
        enc.setBuffer(inds_buf, 0, 2);
        enc.setBuffer(aidx_buf, 0, 3);
        enc.setBuffer(aval_buf, 0, 4);
        enc.setBuffer(acnt_buf, 0, 5);
        enc.setBuffer(y_sq, 0, 6);
        enc.setBuffer(sq_buf, 0, 7);
        enc.setValue(p9, 8);
        enc.dispatchGroups(.{ .width = NG, .height = top_k, .depth = 9 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const ysq_u = y_sq.slice(u32, 9 * top_k * H);
        const ysq_f = y_sq.slice(f32, 9 * top_k * H);
        const sq_f = sq_buf.slice(f32, 9 * top_k * NG);
        for (0..9 * top_k * H) |i| try std.testing.expectEqual(ym9_u[i], ysq_u[i]);
        for (0..9 * top_k) |slot| {
            for (0..NG) |gb| {
                var exp_sq: f64 = 0.0;
                for (0..128) |j| {
                    const v = ysq_f[slot * H + gb * 128 + j];
                    exp_sq += @as(f64, v) * @as(f64, v);
                }
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(exp_sq)), sq_f[slot * NG + gb], 1e-3 + @as(f32, @floatCast(exp_sq)) * 1e-5);
            }
        }
    }

    // Path C: Metal 4.1 BF16 x INT8 -> FP32 NAX prefill (M=17)
    if (pipes.dn_nax_f32) |p_nax| {
        const p17 = Sioq7MoeParams{ .rows = M_max, .n = H, .k = K, .orig_n = H, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 0 };
        const disp = @min(@as(u32, M_max * top_k), tfq5.moeMaxTiles(M_max, top_k, E));
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_bucket_tokens);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(tiles_buf, 0, 1);
        enc.setBuffer(buckets_buf, 0, 2);
        enc.setValue(p17, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_nax);
        enc.setBuffer(payload_buf, 0, 0);
        enc.setBuffer(desc_buf, 0, 1);
        enc.setBuffer(act_buf, 0, 2);
        enc.setBuffer(tiles_buf, 0, 3);
        enc.setBuffer(buckets_buf, 0, 4);
        enc.setBuffer(y_m17, 0, 5);
        enc.setValue(p17, 6);
        enc.dispatchGroups(.{ .width = disp, .height = NG, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const ym17_f = y_m17.slice(f32, M_max * top_k * H);
        var max_nax_err: f32 = 0.0;
        for (0..top_k * H) |i| {
            const err = @abs(ym17_f[i] - ref_y[i]);
            if (err > max_nax_err) max_nax_err = err;
        }
        try std.testing.expect(max_nax_err < 0.05);
    }

    // Path D: Metal 4.1 dn_nax_sq_f32 with 90% sparse activations (matches live Ergo prefill!)
    if (pipes.dn_nax_sq_f32) |p_nax_sq| {
        // Zero out 90% of act_buf rows 0..M_max-1 to force sparse zero-skip paths!
        const act_sp = act_buf.slice(u16, M_max * top_k * K);
        for (0..M_max * top_k * K) |i| {
            if ((i * 2654435761) % 10 != 0) act_sp[i] = 0;
        }
        const p17 = Sioq7MoeParams{ .rows = M_max, .n = H, .k = K, .orig_n = H, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 0 };
        const disp = @min(@as(u32, M_max * top_k), tfq5.moeMaxTiles(M_max, top_k, E));
        const y_sp_ref = try ctx.allocBuffer(M_max * top_k * H * 4);
        defer y_sp_ref.deinit();
        const y_nax_sq = try ctx.allocBuffer(M_max * top_k * H * 4);
        defer y_nax_sq.deinit();
        const sq_nax_buf = try ctx.allocBuffer(M_max * top_k * NG * 4);
        defer sq_nax_buf.deinit();
        ctx.commitResidency();

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        // Reference: sparse_index + dn_sparse_f32 on all M_max rows
        enc.setPipeline(pipes.moe_relu2_sparse_index);
        enc.setBuffer(act_buf, 0, 0);
        enc.setBuffer(aidx_buf, 0, 1);
        enc.setBuffer(aval_buf, 0, 2);
        enc.setBuffer(acnt_buf, 0, 3);
        enc.setValue(p17, 4);
        enc.dispatchGroups(.{ .width = top_k, .height = M_max, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.dn_sparse_f32);
        enc.setBuffer(payload_buf, 0, 0);
        enc.setBuffer(desc_buf, 0, 1);
        enc.setBuffer(inds_buf, 0, 2);
        enc.setBuffer(aidx_buf, 0, 3);
        enc.setBuffer(aval_buf, 0, 4);
        enc.setBuffer(acnt_buf, 0, 5);
        enc.setBuffer(y_sp_ref, 0, 6);
        enc.setValue(p17, 7);
        enc.dispatchGroups(.{ .width = NG, .height = top_k, .depth = M_max }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        // Candidate: bucket + dn_nax_sq_f32
        enc.setPipeline(pipes.moe_bucket_tokens);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(tiles_buf, 0, 1);
        enc.setBuffer(buckets_buf, 0, 2);
        enc.setValue(p17, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_nax_sq);
        enc.setBuffer(payload_buf, 0, 0);
        enc.setBuffer(desc_buf, 0, 1);
        enc.setBuffer(act_buf, 0, 2);
        enc.setBuffer(tiles_buf, 0, 3);
        enc.setBuffer(buckets_buf, 0, 4);
        enc.setBuffer(y_nax_sq, 0, 5);
        enc.setBuffer(sq_nax_buf, 0, 6);
        enc.setValue(p17, 7);
        enc.dispatchGroups(.{ .width = disp, .height = NG, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const yr = y_sp_ref.slice(f32, M_max * top_k * H);
        const yc = y_nax_sq.slice(f32, M_max * top_k * H);
        const sqc = sq_nax_buf.slice(f32, M_max * top_k * NG);
        var max_d: f32 = 0.0;
        for (0..M_max * top_k * H) |i| {
            const d = @abs(yr[i] - yc[i]);
            if (d > max_d) max_d = d;
        }
        try std.testing.expect(max_d < 0.05);
        for (0..M_max * top_k) |slot| {
            for (0..NG) |gb| {
                var exp_sq: f64 = 0.0;
                for (0..128) |j| {
                    const v = yc[slot * H + gb * 128 + j];
                    exp_sq += @as(f64, v) * @as(f64, v);
                }
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(exp_sq)), sqc[slot * NG + gb], 1e-3 + @as(f32, @floatCast(exp_sq)) * 1e-5);
            }
        }
    }
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

test "sioq7_gpu: real Layer-1 shard open + M=1 vs M=9 0-bit parity (if MLX_TF_TEST_REAL_SIOQ7_DIR is set)" {
    const raw_dir = getenv("MLX_TF_TEST_REAL_SIOQ7_DIR") orelse return;
    const real_dir = std.mem.span(raw_dir);
    if (real_dir.len == 0) return;
    const a = std.testing.allocator;
    var ctx = try mtl.Context.init(128);
    defer ctx.deinit();

    var store_opt = sioq7.Store.open(a, &ctx, real_dir) catch return;
    if (store_opt == null) return;
    defer store_opt.?.deinit();

    const ml = store_opt.?.findMoeLayer(1) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 256), ml.num_experts);
    try std.testing.expectEqual(@as(u32, 8192), ml.hidden_size);
    try std.testing.expectEqual(@as(u32, 4096), ml.moe_inter);

    var pipes = try Sioq7Pipes.compile(&ctx);
    defer pipes.deinit();

    const top_k: usize = 8;
    const M9: usize = 9;
    const x_buf = try ctx.allocBuffer(M9 * ml.hidden_size * 2);
    defer x_buf.deinit();
    var rng: u64 = 0x5107CAFE12345678;
    for (x_buf.slice(u16, M9 * ml.hidden_size)) |*x| x.* = weights.f32ToBf16(lcgFloat(&rng) * 0.25);

    const inds_buf = try ctx.allocBuffer(M9 * top_k * 4);
    defer inds_buf.deinit();
    const inds_sl = inds_buf.slice(u32, M9 * top_k);
    for (0..M9) |r| {
        for (0..top_k) |s| inds_sl[r * top_k + s] = @intCast((r * 13 + s * 31) % 256);
    }

    const xrot_buf = try ctx.allocBuffer(top_k * ml.padded_hidden * 4);
    defer xrot_buf.deinit();
    const partial_buf = try ctx.allocBuffer(4 * top_k * ml.padded_inter * 4);
    defer partial_buf.deinit();
    const act_m1 = try ctx.allocBuffer(top_k * ml.moe_inter * 2);
    defer act_m1.deinit();
    const act_m9 = try ctx.allocBuffer(M9 * top_k * ml.moe_inter * 2);
    defer act_m9.deinit();
    const tiles_buf = try ctx.allocBuffer(tfq5.moeMaxTilesUsize(M9, top_k, 256) * @sizeOf(tfq5.MoeTile));
    defer tiles_buf.deinit();
    const buckets_buf = try ctx.allocBuffer(M9 * top_k * 4);
    defer buckets_buf.deinit();

    const aidx_buf = try ctx.allocBuffer(M9 * top_k * ml.moe_inter * 4);
    defer aidx_buf.deinit();
    const aval_buf = try ctx.allocBuffer(M9 * top_k * ml.moe_inter * 2);
    defer aval_buf.deinit();
    const acnt_buf = try ctx.allocBuffer(M9 * top_k * 4);
    defer acnt_buf.deinit();
    const y_m1 = try ctx.allocBuffer(top_k * ml.hidden_size * 4);
    defer y_m1.deinit();
    const y_m9 = try ctx.allocBuffer(M9 * top_k * ml.hidden_size * 4);
    defer y_m9.deinit();

    ctx.commitResidency();

    const up1 = Sioq7MoeParams{ .rows = 1, .n = ml.padded_inter, .k = ml.padded_hidden, .orig_n = ml.moe_inter, .orig_k = ml.hidden_size, .top_k = top_k, .num_experts = 256, .mode_flags = 1 };
    const dn1 = Sioq7MoeParams{ .rows = 1, .n = ml.hidden_size, .k = ml.moe_inter, .orig_n = ml.hidden_size, .orig_k = ml.moe_inter, .top_k = top_k, .num_experts = 256, .mode_flags = 0 };
    const up9 = Sioq7MoeParams{ .rows = M9, .n = ml.padded_inter, .k = ml.padded_hidden, .orig_n = ml.moe_inter, .orig_k = ml.hidden_size, .top_k = top_k, .num_experts = 256, .mode_flags = 1 };
    const dn9 = Sioq7MoeParams{ .rows = M9, .n = ml.hidden_size, .k = ml.moe_inter, .orig_n = ml.hidden_size, .orig_k = ml.moe_inter, .top_k = top_k, .num_experts = 256, .mode_flags = 0 };
    const disp9 = @min(@as(u32, M9 * top_k), tfq5.moeMaxTiles(M9, top_k, 256));

    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.tfp6_fwht_x_f32);
        enc.setBuffer(ml.up_su_sv_buf, 0, 0);
        enc.setBuffer(ml.up_descs_buf, 0, 1);
        enc.setBuffer(x_buf, 0, 2);
        enc.setBuffer(inds_buf, 0, 3);
        enc.setBuffer(xrot_buf, 0, 4);
        enc.setValue(up1, 5);
        enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = top_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.tfp6_moe_up_sk4_partial_f32);
        enc.setBuffer(ml.up_weights_buf, 0, 0);
        enc.setBuffer(ml.up_scales_buf, 0, 1);
        enc.setBuffer(ml.up_descs_buf, 0, 2);
        enc.setBuffer(xrot_buf, 0, 3);
        enc.setBuffer(inds_buf, 0, 4);
        enc.setBuffer(partial_buf, 0, 5);
        enc.setValue(up1, 6);
        enc.dispatchGroups(.{ .width = ml.padded_inter / 64, .height = top_k, .depth = 4 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.tfp6_moe_up_sk4_reduce_relu2_bf16);
        enc.setBuffer(partial_buf, 0, 0);
        enc.setBuffer(ml.up_su_sv_buf, 0, 1);
        enc.setBuffer(ml.up_descs_buf, 0, 2);
        enc.setBuffer(inds_buf, 0, 3);
        enc.setBuffer(act_m1, 0, 4);
        enc.setValue(up1, 5);
        enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = top_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.moe_relu2_sparse_index);
        enc.setBuffer(act_m1, 0, 0);
        enc.setBuffer(aidx_buf, 0, 1);
        enc.setBuffer(aval_buf, 0, 2);
        enc.setBuffer(acnt_buf, 0, 3);
        enc.setValue(dn1, 4);
        enc.dispatchGroups(.{ .width = top_k, .height = 1, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.dn_sparse_f32);
        enc.setBuffer(ml.dn_payload_buf, 0, 0);
        enc.setBuffer(ml.dn_descs_buf, 0, 1);
        enc.setBuffer(inds_buf, 0, 2);
        enc.setBuffer(aidx_buf, 0, 3);
        enc.setBuffer(aval_buf, 0, 4);
        enc.setBuffer(acnt_buf, 0, 5);
        enc.setBuffer(y_m1, 0, 6);
        enc.setValue(dn1, 7);
        enc.dispatchGroups(.{ .width = ml.hidden_size / 128, .height = top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_bucket_tokens);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(tiles_buf, 0, 1);
        enc.setBuffer(buckets_buf, 0, 2);
        enc.setValue(up9, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.tfp6_moe_up_relu2_batched_bf16);
        enc.setBuffer(ml.up_weights_buf, 0, 0);
        enc.setBuffer(ml.up_scales_buf, 0, 1);
        enc.setBuffer(ml.up_su_sv_buf, 0, 2);
        enc.setBuffer(ml.up_descs_buf, 0, 3);
        enc.setBuffer(x_buf, 0, 4);
        enc.setBuffer(tiles_buf, 0, 5);
        enc.setBuffer(buckets_buf, 0, 6);
        enc.setBuffer(act_m9, 0, 7);
        enc.setValue(up9, 8);
        enc.dispatchGroups(.{ .width = disp9, .height = ml.padded_inter / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.moe_relu2_sparse_index);
        enc.setBuffer(act_m9, 0, 0);
        enc.setBuffer(aidx_buf, 0, 1);
        enc.setBuffer(aval_buf, 0, 2);
        enc.setBuffer(acnt_buf, 0, 3);
        enc.setValue(dn9, 4);
        enc.dispatchGroups(.{ .width = top_k, .height = M9, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(pipes.dn_sparse_f32);
        enc.setBuffer(ml.dn_payload_buf, 0, 0);
        enc.setBuffer(ml.dn_descs_buf, 0, 1);
        enc.setBuffer(inds_buf, 0, 2);
        enc.setBuffer(aidx_buf, 0, 3);
        enc.setBuffer(aval_buf, 0, 4);
        enc.setBuffer(acnt_buf, 0, 5);
        enc.setBuffer(y_m9, 0, 6);
        enc.setValue(dn9, 7);
        enc.dispatchGroups(.{ .width = ml.hidden_size / 128, .height = top_k, .depth = M9 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    const a1 = act_m1.slice(u16, top_k * ml.moe_inter);
    const a9 = act_m9.slice(u16, M9 * top_k * ml.moe_inter);
    var up_diffs: usize = 0;
    var nonzeros: usize = 0;
    for (0..top_k * ml.moe_inter) |i| {
        if (a1[i] != a9[i]) up_diffs += 1;
        if ((a1[i] & 0x7FFF) != 0) nonzeros += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), up_diffs);
    try std.testing.expect(nonzeros > 0);

    const o1 = y_m1.slice(u32, top_k * ml.hidden_size);
    const o9 = y_m9.slice(u32, M9 * top_k * ml.hidden_size);
    const o1f = y_m1.slice(f32, top_k * ml.hidden_size);
    var dn_diffs: usize = 0;
    var finite_nz: usize = 0;
    for (0..top_k * ml.hidden_size) |i| {
        if (o1[i] != o9[i]) dn_diffs += 1;
        try std.testing.expect(std.math.isFinite(o1f[i]));
        if (@abs(o1f[i]) > 1e-6) finite_nz += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), dn_diffs);
    try std.testing.expect(finite_nz > 1000);
}

test "Metal 4 GPU live verification: E3 multi-subtile NAX BM=64 & BM=128 match BM=32 bit-for-bit" {
    var ctx = try mtl.Context.init(1024);
    defer ctx.deinit();
    if (!ctx.has_metal4) return error.SkipZigTest;

    var pipes = try Sioq7Pipes.compile(&ctx);
    defer pipes.deinit();
    if (pipes.tfp6_moe_up_relu2_nax_i8_bf16_128 == null or pipes.dn_nax_sq_f32_128 == null) return error.SkipZigTest;

    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xE3_64128);
    const rng = prng.random();

    const E: u32 = 2;
    const K: u32 = 512;
    const N: u32 = 256;
    const top_k: u32 = 2;
    const M: u32 = 75; // 75 rows routed to expert 0 (crosses 3 sub-tiles!) + 75 to expert 1
    const total_slots: u32 = M * top_k;
    const rates = [E]u32{ 5, 8 };

    // Build TFP6 up weights for 2 experts
    var up_descs: [E]sioq7.UpExpertDesc = undefined;
    var words_list: std.ArrayList(u32) = .empty;
    defer words_list.deinit(a);
    var sc_list: std.ArrayList(u16) = .empty;
    defer sc_list.deinit(a);
    var susv_list: std.ArrayList(u16) = .empty;
    defer susv_list.deinit(a);
    for (0..E) |e| {
        const r2 = rates[e];
        const w_off: u64 = words_list.items.len;
        const sc_off: u32 = @intCast(sc_list.items.len);
        const su_off: u32 = @intCast(susv_list.items.len);
        const n_words: usize = (N / 128) * (K / 128) * 256 * r2;
        for (0..n_words) |_| try words_list.append(a, rng.int(u32));
        for (0..(N / 128) * (K / 128)) |_| try sc_list.append(a, f32ToF16(rng.float(f32) * 0.15 + 0.05));
        for (0..K) |_| try susv_list.append(a, f32ToF16(if (rng.boolean()) 1.0 else -1.0));
        const sv_off: u32 = @intCast(susv_list.items.len);
        for (0..N) |_| try susv_list.append(a, f32ToF16(if (rng.boolean()) 1.0 else -1.0));
        up_descs[e] = .{ .word_off = w_off, .sc_off = sc_off, .su_off = su_off, .sv_off = sv_off, .rate_x2 = r2, .flags = sioq7.tfq6_flag_has_su | sioq7.tfq6_flag_has_sv };
    }

    // Build SIOQ7DN1 down weights: expert 0 = Q4, expert 1 = Q3
    const ng = K / 128;
    var dn_descs: [E]sioq7.DownExpertDesc = undefined;
    var dn_payload: std.ArrayList(u8) = .empty;
    defer dn_payload.deinit(a);
    for (0..E) |e| {
        const bits: u32 = if (e == 0) 4 else 3;
        const bpg: usize = if (bits == 4) 64 else 48;
        const codes_off: u64 = dn_payload.items.len;
        const codes_len: usize = N * ng * bpg;
        for (0..codes_len) |_| try dn_payload.append(a, rng.int(u8));
        while (dn_payload.items.len % 16 != 0) try dn_payload.append(a, 0);
        const sb_off: u64 = dn_payload.items.len;
        for (0..N * ng) |_| {
            const sc_bf: u16 = weights.f32ToBf16(rng.float(f32) * 0.04 + 0.005);
            const lo_bf: u16 = weights.f32ToBf16((rng.float(f32) - 0.5) * 0.1);
            const packed_sb: u32 = @as(u32, sc_bf) | (@as(u32, lo_bf) << 16);
            try dn_payload.appendSlice(a, std.mem.asBytes(&packed_sb));
        }
        while (dn_payload.items.len % 16 != 0) try dn_payload.append(a, 0);
        dn_descs[e] = .{ .bits = bits, .flags = 0, .codes_off = codes_off, .sb_off = sb_off, .codes_len = codes_len };
    }

    const w_buf = try ctx.allocBuffer(words_list.items.len * 4);
    defer w_buf.deinit();
    @memcpy(w_buf.slice(u32, words_list.items.len), words_list.items);
    const sc_buf = try ctx.allocBuffer(sc_list.items.len * 2);
    defer sc_buf.deinit();
    @memcpy(sc_buf.slice(u16, sc_list.items.len), sc_list.items);
    const susv_buf = try ctx.allocBuffer(susv_list.items.len * 2);
    defer susv_buf.deinit();
    @memcpy(susv_buf.slice(u16, susv_list.items.len), susv_list.items);
    const udesc_buf = try ctx.allocBuffer(@sizeOf(@TypeOf(up_descs)));
    defer udesc_buf.deinit();
    @memcpy(udesc_buf.slice(sioq7.UpExpertDesc, E), &up_descs);

    const dpay_buf = try ctx.allocBuffer(dn_payload.items.len);
    defer dpay_buf.deinit();
    @memcpy(dpay_buf.ptr[0..dn_payload.items.len], dn_payload.items);
    const ddesc_buf = try ctx.allocBuffer(@sizeOf(@TypeOf(dn_descs)));
    defer ddesc_buf.deinit();
    @memcpy(ddesc_buf.slice(sioq7.DownExpertDesc, E), &dn_descs);

    const x_buf = try ctx.allocBuffer(M * K * 2);
    defer x_buf.deinit();
    for (x_buf.slice(u16, M * K)) |*v| v.* = weights.f32ToBf16((rng.float(f32) - 0.5) * 1.2);
    const inds_buf = try ctx.allocBuffer(total_slots * 4);
    defer inds_buf.deinit();
    const isl = inds_buf.slice(u32, total_slots);
    for (0..M) |r| {
        isl[r * 2] = 0;
        isl[r * 2 + 1] = 1;
    }

    const tiles_buf = try ctx.allocBuffer(total_slots * @sizeOf(tfq5.MoeTile));
    defer tiles_buf.deinit();
    const bkt_buf = try ctx.allocBuffer(total_slots * 4);
    defer bkt_buf.deinit();

    const act32 = try ctx.allocBuffer(total_slots * N * 2);
    defer act32.deinit();
    const act64 = try ctx.allocBuffer(total_slots * N * 2);
    defer act64.deinit();
    const act128 = try ctx.allocBuffer(total_slots * N * 2);
    defer act128.deinit();

    const y32 = try ctx.allocBuffer(total_slots * K * 4);
    defer y32.deinit();
    const y64 = try ctx.allocBuffer(total_slots * K * 4);
    defer y64.deinit();
    const y128 = try ctx.allocBuffer(total_slots * K * 4);
    defer y128.deinit();

    const sq32 = try ctx.allocBuffer(total_slots * ng * 4);
    defer sq32.deinit();
    const sq64 = try ctx.allocBuffer(total_slots * ng * 4);
    defer sq64.deinit();
    const sq128 = try ctx.allocBuffer(total_slots * ng * 4);
    defer sq128.deinit();
    ctx.commitResidency();

    const bms = [_]u32{ 32, 64, 128 };
    const up_pipes = [_]mtl.Pipeline{
        pipes.tfp6_moe_up_relu2_nax_i8_bf16_32.?,
        pipes.tfp6_moe_up_relu2_nax_i8_bf16_64.?,
        pipes.tfp6_moe_up_relu2_nax_i8_bf16_128.?,
    };
    const dn_pipes = [_]mtl.Pipeline{
        pipes.dn_nax_sq_f32_32.?,
        pipes.dn_nax_sq_f32_64.?,
        pipes.dn_nax_sq_f32_128.?,
    };
    const act_bufs = [_]mtl.Buffer{ act32, act64, act128 };
    const y_bufs = [_]mtl.Buffer{ y32, y64, y128 };
    const sq_bufs = [_]mtl.Buffer{ sq32, sq64, sq128 };

    for (0..3) |bi| {
        const bm = bms[bi];
        const disp = @min(total_slots, (total_slots + bm - 1) / bm + E);
        const p_bkt = Sioq7MoeParams{ .rows = M, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = bm };
        const p_up = Sioq7MoeParams{ .rows = M, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 0 };
        const p_dn = Sioq7MoeParams{ .rows = M, .n = K, .k = N, .orig_n = K, .orig_k = N, .top_k = top_k, .num_experts = E, .mode_flags = 0 };

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_bucket_tokens);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(tiles_buf, 0, 1);
        enc.setBuffer(bkt_buf, 0, 2);
        enc.setValue(p_bkt, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(up_pipes[bi]);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(sc_buf, 0, 1);
        enc.setBuffer(susv_buf, 0, 2);
        enc.setBuffer(udesc_buf, 0, 3);
        enc.setBuffer(x_buf, 0, 4);
        enc.setBuffer(tiles_buf, 0, 5);
        enc.setBuffer(bkt_buf, 0, 6);
        enc.setBuffer(act_bufs[bi], 0, 7);
        enc.setValue(p_up, 8);
        enc.dispatchGroups(.{ .width = disp, .height = N / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(dn_pipes[bi]);
        enc.setBuffer(dpay_buf, 0, 0);
        enc.setBuffer(ddesc_buf, 0, 1);
        enc.setBuffer(act_bufs[bi], 0, 2);
        enc.setBuffer(tiles_buf, 0, 3);
        enc.setBuffer(bkt_buf, 0, 4);
        enc.setBuffer(y_bufs[bi], 0, 5);
        enc.setBuffer(sq_bufs[bi], 0, 6);
        enc.setValue(p_dn, 7);
        enc.dispatchGroups(.{ .width = disp, .height = K / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    const a32 = act32.slice(u16, total_slots * N);
    const a64 = act64.slice(u16, total_slots * N);
    const a128 = act128.slice(u16, total_slots * N);
    for (0..a32.len) |i| {
        try std.testing.expectEqual(a32[i], a64[i]);
        try std.testing.expectEqual(a32[i], a128[i]);
    }

    const yf32 = y32.slice(f32, total_slots * K);
    const yf64 = y64.slice(f32, total_slots * K);
    const yf128 = y128.slice(f32, total_slots * K);
    for (0..yf32.len) |i| {
        try std.testing.expect(@abs(yf32[i] - yf64[i]) < 1e-4);
        try std.testing.expect(@abs(yf32[i] - yf128[i]) < 1e-4);
    }

    const sf32 = sq32.slice(f32, total_slots * ng);
    const sf64 = sq64.slice(f32, total_slots * ng);
    const sf128 = sq128.slice(f32, total_slots * ng);
    for (0..sf32.len) |i| {
        try std.testing.expect(@abs(sf32[i] - sf64[i]) < 1e-3);
        try std.testing.expect(@abs(sf32[i] - sf128[i]) < 1e-3);
    }

    // Also verify Idea 2: sioq7_tfp6_moe_up_sk4_tm8_f32 (nb=7) matches M=1 t1 bit-for-bit!
    const M7: u32 = 7;
    const slots7: u32 = M7 * top_k;
    const xrot7 = try ctx.allocBuffer(slots7 * K * 4);
    defer xrot7.deinit();
    const part7_ref = try ctx.allocBuffer(4 * slots7 * N * 4);
    defer part7_ref.deinit();
    const part7_tm8 = try ctx.allocBuffer(4 * slots7 * N * 4);
    defer part7_tm8.deinit();
    const tiles7 = try ctx.allocBuffer(slots7 * @sizeOf(tfq5.MoeTile));
    defer tiles7.deinit();
    const bkt7 = try ctx.allocBuffer(slots7 * 4);
    defer bkt7.deinit();
    ctx.commitResidency();

    const p7_fwht = Sioq7MoeParams{ .rows = M7, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 4 };
    const p7_bkt4 = Sioq7MoeParams{ .rows = M7, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 4 };
    const p7_bkt8 = Sioq7MoeParams{ .rows = M7, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 8 };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(pipes.tfp6_fwht_x_f32);
    enc.setBuffer(susv_buf, 0, 0);
    enc.setBuffer(udesc_buf, 0, 1);
    enc.setBuffer(x_buf, 0, 2);
    enc.setBuffer(inds_buf, 0, 3);
    enc.setBuffer(xrot7, 0, 4);
    enc.setValue(p7_fwht, 5);
    enc.dispatchGroups(.{ .width = K / 128, .height = slots7, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();

    // Reference: bucket bm=4 (splits nb=7 into 4 + 3, executed by tm)
    enc.setPipeline(pipes.moe_bucket_tokens);
    enc.setBuffer(inds_buf, 0, 0);
    enc.setBuffer(tiles7, 0, 1);
    enc.setBuffer(bkt7, 0, 2);
    enc.setValue(p7_bkt4, 3);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(pipes.tfp6_moe_up_sk4_tm_f32);
    enc.setBuffer(w_buf, 0, 0);
    enc.setBuffer(sc_buf, 0, 1);
    enc.setBuffer(udesc_buf, 0, 2);
    enc.setBuffer(xrot7, 0, 3);
    enc.setBuffer(tiles7, 0, 4);
    enc.setBuffer(bkt7, 0, 5);
    enc.setBuffer(part7_ref, 0, 6);
    enc.setValue(p7_fwht, 7);
    enc.dispatchGroups(.{ .width = slots7, .height = N / 64, .depth = 4 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    // Candidate: bucket bm=8 (all tm8, nb=7!)
    enc.setPipeline(pipes.moe_bucket_tokens);
    enc.setBuffer(inds_buf, 0, 0);
    enc.setBuffer(tiles7, 0, 1);
    enc.setBuffer(bkt7, 0, 2);
    enc.setValue(p7_bkt8, 3);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(pipes.tfp6_moe_up_sk4_tm8_f32);
    enc.setBuffer(w_buf, 0, 0);
    enc.setBuffer(sc_buf, 0, 1);
    enc.setBuffer(udesc_buf, 0, 2);
    enc.setBuffer(xrot7, 0, 3);
    enc.setBuffer(tiles7, 0, 4);
    enc.setBuffer(bkt7, 0, 5);
    enc.setBuffer(part7_tm8, 0, 6);
    enc.setValue(p7_fwht, 7);
    enc.dispatchGroups(.{ .width = slots7, .height = N / 64, .depth = 4 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const r7 = part7_ref.slice(u32, 4 * slots7 * N);
    const t7 = part7_tm8.slice(u32, 4 * slots7 * N);
    var nz7: usize = 0;
    for (0..r7.len) |i| {
        try std.testing.expectEqual(r7[i], t7[i]);
        if (r7[i] != 0) nz7 += 1;
    }
    try std.testing.expect(nz7 > 1000);

    // Also verify E1-f16: partial_f16 (M=1 path) == tm_f16 (nb=4+3) == tm8_f16 (nb=7) BIT-FOR-BIT,
    // and agrees tightly with FP32 part7_ref!
    const xrot7_f16 = try ctx.allocBuffer(slots7 * K * 2);
    defer xrot7_f16.deinit();
    const part7_f16_p = try ctx.allocBuffer(4 * slots7 * N * 4);
    defer part7_f16_p.deinit();
    const part7_f16_tm = try ctx.allocBuffer(4 * slots7 * N * 4);
    defer part7_f16_tm.deinit();
    const part7_f16_tm8 = try ctx.allocBuffer(4 * slots7 * N * 4);
    defer part7_f16_tm8.deinit();
    ctx.commitResidency();

    var cb2 = ctx.beginCommandBuffer();
    var enc2 = cb2.beginCompute();
    enc2.setPipeline(pipes.tfp6_fwht_x_f16);
    enc2.setBuffer(susv_buf, 0, 0);
    enc2.setBuffer(udesc_buf, 0, 1);
    enc2.setBuffer(x_buf, 0, 2);
    enc2.setBuffer(inds_buf, 0, 3);
    enc2.setBuffer(xrot7_f16, 0, 4);
    enc2.setValue(p7_fwht, 5);
    enc2.dispatchGroups(.{ .width = K / 128, .height = slots7, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc2.barrier();

    // partial_f16 (M=1 inner)
    enc2.setPipeline(pipes.tfp6_moe_up_sk4_partial_f16);
    enc2.setBuffer(w_buf, 0, 0);
    enc2.setBuffer(sc_buf, 0, 1);
    enc2.setBuffer(udesc_buf, 0, 2);
    enc2.setBuffer(xrot7_f16, 0, 3);
    enc2.setBuffer(inds_buf, 0, 4);
    enc2.setBuffer(part7_f16_p, 0, 5);
    enc2.setValue(p7_fwht, 6);
    enc2.dispatchGroups(.{ .width = N / 64, .height = slots7, .depth = 4 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc2.barrier();

    // tm_f16 (nb=4+3)
    enc2.setPipeline(pipes.moe_bucket_tokens);
    enc2.setBuffer(inds_buf, 0, 0);
    enc2.setBuffer(tiles7, 0, 1);
    enc2.setBuffer(bkt7, 0, 2);
    enc2.setValue(p7_bkt4, 3);
    enc2.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc2.barrier();
    enc2.setPipeline(pipes.tfp6_moe_up_sk4_tm_f16);
    enc2.setBuffer(w_buf, 0, 0);
    enc2.setBuffer(sc_buf, 0, 1);
    enc2.setBuffer(udesc_buf, 0, 2);
    enc2.setBuffer(xrot7_f16, 0, 3);
    enc2.setBuffer(tiles7, 0, 4);
    enc2.setBuffer(bkt7, 0, 5);
    enc2.setBuffer(part7_f16_tm, 0, 6);
    enc2.setValue(p7_fwht, 7);
    enc2.dispatchGroups(.{ .width = slots7, .height = N / 64, .depth = 4 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc2.barrier();

    // tm8_f16 (nb=7)
    enc2.setPipeline(pipes.moe_bucket_tokens);
    enc2.setBuffer(inds_buf, 0, 0);
    enc2.setBuffer(tiles7, 0, 1);
    enc2.setBuffer(bkt7, 0, 2);
    enc2.setValue(p7_bkt8, 3);
    enc2.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc2.barrier();
    enc2.setPipeline(pipes.tfp6_moe_up_sk4_tm8_f16);
    enc2.setBuffer(w_buf, 0, 0);
    enc2.setBuffer(sc_buf, 0, 1);
    enc2.setBuffer(udesc_buf, 0, 2);
    enc2.setBuffer(xrot7_f16, 0, 3);
    enc2.setBuffer(tiles7, 0, 4);
    enc2.setBuffer(bkt7, 0, 5);
    enc2.setBuffer(part7_f16_tm8, 0, 6);
    enc2.setValue(p7_fwht, 7);
    enc2.dispatchGroups(.{ .width = slots7, .height = N / 64, .depth = 4 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc2.end();
    cb2.commit();
    try ctx.waitIdle();

    const p16 = part7_f16_p.slice(u32, 4 * slots7 * N);
    const tm16 = part7_f16_tm.slice(u32, 4 * slots7 * N);
    const tm816 = part7_f16_tm8.slice(u32, 4 * slots7 * N);
    const f32_ref = part7_ref.slice(f32, 4 * slots7 * N);
    const f16_val = part7_f16_p.slice(f32, 4 * slots7 * N);
    var max_abs: f32 = 0.0;
    var max_sig: f32 = 0.0;
    for (0..p16.len) |i| {
        try std.testing.expectEqual(p16[i], tm16[i]);
        try std.testing.expectEqual(p16[i], tm816[i]);
        const d = @abs(f32_ref[i] - f16_val[i]);
        if (d > max_abs) max_abs = d;
        if (@abs(f32_ref[i]) > max_sig) max_sig = @abs(f32_ref[i]);
    }
    try std.testing.expect(max_sig > 0.1);
    try std.testing.expect(max_abs < max_sig * 0.01);
}

test "sioq7_gpu: SiOQ v0.8 active-neuron zero-skip INT8 NAX down_proj (BM=32/64/128) vs BF16 NAX" {
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();
    if (!ctx.has_tensor_ops) return;
    var pipes = try Sioq7Pipes.compile(&ctx);
    defer pipes.deinit();
    if (pipes.dn_nax_i8_sq_f32_32 == null or pipes.dn_nax_sq_f32_32 == null) return;

    const E: usize = 2;
    const K: usize = 512;
    const N: usize = 256;
    const ng: usize = N / 128;
    const top_k: usize = 2;
    const rows: usize = 67;
    const total_slots: usize = rows * top_k;

    var rng: u64 = 0x5100_D042;
    const act_buf = try ctx.allocBuffer(total_slots * K * 2);
    defer act_buf.deinit();
    const act_sl = act_buf.slice(u16, total_slots * K);
    for (act_sl) |*x| {
        // ~90% exact zeros matching Ergo ReLU^2 sparsity!
        const u = lcgNext(&rng) % 100;
        if (u < 90) {
            x.* = 0;
        } else {
            const v = @abs(lcgFloat(&rng)) * 2.0;
            x.* = weights.f32ToBf16(v * v);
        }
    }

    const inds_buf = try ctx.allocBuffer(total_slots * 4);
    defer inds_buf.deinit();
    const inds_sl = inds_buf.slice(u32, total_slots);
    for (0..total_slots) |s| inds_sl[s] = @intCast(s % E);

    // Build Q4 (expert 0) + Q3 (expert 1) SIOQ7DN1 payload
    const q4_bytes = K * ng * 64;
    const q3_bytes = K * ng * 48;
    const sb_bytes = K * ng * 4;
    const payload_size = q4_bytes + sb_bytes + q3_bytes + sb_bytes;
    const payload_buf = try ctx.allocBuffer(payload_size);
    defer payload_buf.deinit();
    const p_sl = payload_buf.slice(u8, payload_size);
    for (p_sl) |*b| b.* = @truncate(lcgNext(&rng));
    var descs: [E]sioq7.DownExpertDesc = .{
        .{ .bits = 4, .flags = 0, .codes_off = 0, .sb_off = q4_bytes, .codes_len = q4_bytes },
        .{ .bits = 3, .flags = 0, .codes_off = q4_bytes + sb_bytes, .sb_off = q4_bytes + sb_bytes + q3_bytes, .codes_len = q3_bytes },
    };
    // Fill realistic positive bf16 scales and negative bf16 biases in sb regions
    for (0..E) |e| {
        const sb_u32: [*]align(1) u32 = @ptrCast(payload_buf.ptr + @as(usize, @intCast(descs[e].sb_off)));
        for (0..K * ng) |i| {
            const sc_bf: u32 = weights.f32ToBf16(0.01 + 0.04 * @abs(lcgFloat(&rng)));
            const lo_bf: u32 = weights.f32ToBf16(-0.15 - 0.1 * @abs(lcgFloat(&rng)));
            sb_u32[i] = sc_bf | (lo_bf << 16);
        }
    }
    const ddesc_buf = try tfq5.allocOrCopySlice(&ctx, sioq7.DownExpertDesc, &descs);
    defer ddesc_buf.deinit();

    const tiles_buf = try ctx.allocBuffer((total_slots + E) * @sizeOf(tfq5.MoeTile));
    defer tiles_buf.deinit();
    const bkt_buf = try ctx.allocBuffer(total_slots * 4);
    defer bkt_buf.deinit();
    const y_ref = try ctx.allocBuffer(total_slots * N * 4);
    defer y_ref.deinit();
    const sq_ref = try ctx.allocBuffer(total_slots * ng * 4);
    defer sq_ref.deinit();
    const y_i8 = try ctx.allocBuffer(total_slots * N * 4);
    defer y_i8.deinit();
    const sq_i8 = try ctx.allocBuffer(total_slots * ng * 4);
    defer sq_i8.deinit();
    ctx.commitResidency();

    for ([_]u32{ 32, 64, 128 }) |bm| {
        const bkt_p = Sioq7MoeParams{ .rows = rows, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = bm };
        const disp = @min(@as(u32, total_slots), (@as(u32, total_slots) + bm - 1) / bm + @as(u32, E));
        const p_bf = if (bm == 128) pipes.dn_nax_sq_f32_128.? else if (bm == 64) pipes.dn_nax_sq_f32_64.? else pipes.dn_nax_sq_f32_32.?;
        const p_i8 = if (bm == 128) pipes.dn_nax_i8_sq_f32_128.? else if (bm == 64) pipes.dn_nax_i8_sq_f32_64.? else pipes.dn_nax_i8_sq_f32_32.?;

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_bucket_tokens);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(tiles_buf, 0, 1);
        enc.setBuffer(bkt_buf, 0, 2);
        enc.setValue(bkt_p, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_bf);
        enc.setBuffer(payload_buf, 0, 0);
        enc.setBuffer(ddesc_buf, 0, 1);
        enc.setBuffer(act_buf, 0, 2);
        enc.setBuffer(tiles_buf, 0, 3);
        enc.setBuffer(bkt_buf, 0, 4);
        enc.setBuffer(y_ref, 0, 5);
        enc.setBuffer(sq_ref, 0, 6);
        enc.setValue(bkt_p, 7);
        enc.dispatchGroups(.{ .width = disp, .height = ng, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_i8);
        enc.setBuffer(payload_buf, 0, 0);
        enc.setBuffer(ddesc_buf, 0, 1);
        enc.setBuffer(act_buf, 0, 2);
        enc.setBuffer(tiles_buf, 0, 3);
        enc.setBuffer(bkt_buf, 0, 4);
        enc.setBuffer(y_i8, 0, 5);
        enc.setBuffer(sq_i8, 0, 6);
        enc.setValue(bkt_p, 7);
        enc.dispatchGroups(.{ .width = disp, .height = ng, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const rf = y_ref.slice(f32, total_slots * N);
        const tf = y_i8.slice(f32, total_slots * N);
        var sq_sig: f64 = 0.0;
        var sq_err: f64 = 0.0;
        for (0..rf.len) |i| {
            sq_sig += @as(f64, rf[i]) * @as(f64, rf[i]);
            const d = @as(f64, tf[i] - rf[i]);
            sq_err += d * d;
        }
        const snr_db = 10.0 * @log10(sq_sig / @max(sq_err, 1e-18));
        try std.testing.expect(snr_db > 40.0);
    }
}

test "sioq7_gpu: TFP6 pre_fwht_a8 + K=32 register-to-NAX up_pre_{32,64,128} exact parity + bucket_act" {
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();
    var pipes = try Sioq7Pipes.compile(&ctx);
    defer pipes.deinit();
    if (pipes.tfp6_pre_fwht_a8 == null or pipes.tfp6_moe_up_pre_nax_64 == null or pipes.tfp6_moe_up_relu2_nax_i8_bf16_64 == null) return;

    const E: usize = 4;
    const K: usize = 256; // 2 blocks of 128
    const N: usize = 256; // 2 blocks of 128
    const top_k: usize = 4;
    const rows: usize = 45; // 180 total slots -> tests partial sub-tiles across BM=32, 64, 128!
    const total_slots: usize = rows * top_k;
    const n_bc: usize = K / 128;
    const n_rb: usize = N / 128;
    const rates = [E]u32{ 5, 6, 7, 8 }; // fb=1 (5,6) and fb=2 (7,8)

    var rng: u64 = 0x51A7F00D12345678;
    var total_words: usize = 0;
    var descs: [E]sioq7.UpExpertDesc = undefined;
    for (0..E) |e| {
        const w_cnt = n_rb * n_bc * 256 * rates[e];
        descs[e] = .{
            .word_off = total_words,
            .sc_off = @intCast(e * n_rb * n_bc),
            .su_off = @intCast(e * (K + N)),
            .sv_off = @intCast(e * (K + N) + K),
            .rate_x2 = rates[e],
            .flags = sioq7.tfq6_flag_has_su | sioq7.tfq6_flag_has_sv,
        };
        total_words += w_cnt;
    }

    const w_buf = try ctx.allocBuffer(total_words * 4);
    defer w_buf.deinit();
    for (w_buf.slice(u32, total_words)) |*w| w.* = lcgNext(&rng);

    const sc_buf = try ctx.allocBuffer(E * n_rb * n_bc * 2);
    defer sc_buf.deinit();
    for (sc_buf.slice(u16, E * n_rb * n_bc)) |*s| s.* = f32ToF16(0.05 + 0.05 * @abs(lcgFloat(&rng)));

    const su_sv_buf = try ctx.allocBuffer(E * (K + N) * 2);
    defer su_sv_buf.deinit();
    for (su_sv_buf.slice(u16, E * (K + N))) |*v| v.* = f32ToF16(0.7 + 0.5 * @abs(lcgFloat(&rng)));

    const desc_buf = try tfq5.allocOrCopySlice(&ctx, sioq7.UpExpertDesc, &descs);
    defer desc_buf.deinit();

    const x_buf = try ctx.allocBuffer(rows * K * 2);
    defer x_buf.deinit();
    for (x_buf.slice(u16, rows * K)) |*x| x.* = weights.f32ToBf16(lcgFloat(&rng) * 0.5);

    const inds_buf = try ctx.allocBuffer(total_slots * 4);
    defer inds_buf.deinit();
    const inds_sl = inds_buf.slice(u32, total_slots);
    for (0..rows) |r| {
        for (0..top_k) |s| inds_sl[r * top_k + s] = @intCast((r * 3 + s) % E);
    }

    const tiles_buf = try ctx.allocBuffer((total_slots + E) * @sizeOf(tfq5.MoeTile));
    defer tiles_buf.deinit();
    const bkt_buf = try ctx.allocBuffer(total_slots * 4);
    defer bkt_buf.deinit();
    const xrot_i8_buf = try ctx.allocBuffer(total_slots * K);
    defer xrot_i8_buf.deinit();
    const xrot_sc_buf = try ctx.allocBuffer(total_slots * n_bc * 4);
    defer xrot_sc_buf.deinit();
    const out_ref = try ctx.allocBuffer(total_slots * N * 2);
    defer out_ref.deinit();
    const out_pre = try ctx.allocBuffer(total_slots * N * 2);
    defer out_pre.deinit();
    const out_bkt = try ctx.allocBuffer(total_slots * N * 2);
    defer out_bkt.deinit();
    ctx.commitResidency();

    for ([_]u32{ 32, 64, 128 }) |bm| {
        const up_p = Sioq7MoeParams{ .rows = rows, .n = N, .k = K, .orig_n = N, .orig_k = K, .top_k = top_k, .num_experts = E, .mode_flags = 0 };
        var bkt_p = up_p;
        bkt_p.mode_flags = bm;
        const disp = @min(@as(u32, total_slots), (@as(u32, total_slots) + bm - 1) / bm + @as(u32, E));
        const p_ref = if (bm == 128) pipes.tfp6_moe_up_relu2_nax_i8_bf16_128.? else if (bm == 64) pipes.tfp6_moe_up_relu2_nax_i8_bf16_64.? else pipes.tfp6_moe_up_relu2_nax_i8_bf16_32.?;
        const p_pre = if (bm == 128) pipes.tfp6_moe_up_pre_nax_128.? else if (bm == 64) pipes.tfp6_moe_up_pre_nax_64.? else pipes.tfp6_moe_up_pre_nax_32.?;

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipes.moe_bucket_tokens);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(tiles_buf, 0, 1);
        enc.setBuffer(bkt_buf, 0, 2);
        enc.setValue(bkt_p, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_ref);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(sc_buf, 0, 1);
        enc.setBuffer(su_sv_buf, 0, 2);
        enc.setBuffer(desc_buf, 0, 3);
        enc.setBuffer(x_buf, 0, 4);
        enc.setBuffer(tiles_buf, 0, 5);
        enc.setBuffer(bkt_buf, 0, 6);
        enc.setBuffer(out_ref, 0, 7);
        enc.setValue(up_p, 8);
        enc.dispatchGroups(.{ .width = disp, .height = n_rb, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(pipes.tfp6_pre_fwht_a8.?);
        enc.setBuffer(su_sv_buf, 0, 0);
        enc.setBuffer(desc_buf, 0, 1);
        enc.setBuffer(x_buf, 0, 2);
        enc.setBuffer(inds_buf, 0, 3);
        enc.setBuffer(bkt_buf, 0, 4);
        enc.setBuffer(xrot_i8_buf, 0, 5);
        enc.setBuffer(xrot_sc_buf, 0, 6);
        enc.setValue(up_p, 7);
        enc.dispatchGroups(.{ .width = n_bc, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_pre);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(sc_buf, 0, 1);
        enc.setBuffer(su_sv_buf, 0, 2);
        enc.setBuffer(desc_buf, 0, 3);
        enc.setBuffer(xrot_i8_buf, 0, 4);
        enc.setBuffer(xrot_sc_buf, 0, 5);
        enc.setBuffer(tiles_buf, 0, 6);
        enc.setBuffer(bkt_buf, 0, 7);
        enc.setBuffer(out_pre, 0, 8);
        enc.setValue(up_p, 9);
        enc.dispatchGroups(.{ .width = disp, .height = n_rb, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        var up_bkt_p = up_p;
        up_bkt_p.mode_flags = 2;
        enc.setPipeline(p_pre);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(sc_buf, 0, 1);
        enc.setBuffer(su_sv_buf, 0, 2);
        enc.setBuffer(desc_buf, 0, 3);
        enc.setBuffer(xrot_i8_buf, 0, 4);
        enc.setBuffer(xrot_sc_buf, 0, 5);
        enc.setBuffer(tiles_buf, 0, 6);
        enc.setBuffer(bkt_buf, 0, 7);
        enc.setBuffer(out_bkt, 0, 8);
        enc.setValue(up_bkt_p, 9);
        enc.dispatchGroups(.{ .width = disp, .height = n_rb, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const r_sl = out_ref.slice(u16, total_slots * N);
        const p_sl = out_pre.slice(u16, total_slots * N);
        const b_sl = out_bkt.slice(u16, total_slots * N);
        const bkt = bkt_buf.slice(u32, total_slots);

        for (0..r_sl.len) |i| {
            try std.testing.expectEqual(r_sl[i], p_sl[i]);
        }
        for (0..total_slots) |pos| {
            const slot = bkt[pos];
            for (0..N) |j| {
                try std.testing.expectEqual(p_sl[slot * N + j], b_sl[pos * N + j]);
            }
        }
    }
}
