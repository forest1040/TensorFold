//! Chunked fused Metal 4 NAX prefill for Muse Glimmer 1.5 (0-ULP bit-exact with unfused Layer 2, 0 extra RAM).
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const proj = cb.exl3_projection;
const nax_mod = cb.exl3_nax;
const config = @import("config.zig");
const store = @import("store.zig");
const weights = @import("weights.zig");
const exl3_w = @import("exl3_weights.zig");
const exl3 = @import("exl3.zig");
const exl3_fuse = @import("exl3_fuse.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const forward = @import("forward.zig");

const Ref = store.Ref;
const Exl3Mat = exl3_w.Exl3Mat;

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

inline fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn chunkRows(avail: usize, per_row: usize) u32 {
    if (per_row == 0 or avail < per_row) return 0;
    const raw: u32 = @intCast(avail / per_row);
    return if (raw >= 128) (raw & ~@as(u32, 127)) else raw;
}

pub fn canChunk(c: config.Config, scratch_len: usize, rows: u32) bool {
    const rstd_bytes = align256(@as(usize, rows) * 4);
    if (rstd_bytes >= scratch_len) return false;
    const avail = scratch_len - rstd_bytes;
    const h: usize = c.hidden;
    const q: usize = c.qDim();
    const kv: usize = c.kvDim();
    const inter: usize = c.intermediate;
    const qkvg_row = 4 * h * 2 + (2 * q + 2 * kv) * 4 + 2048;
    const o_row = q * 2 + h * 4 + 512;
    const gu_row = 2 * h * 2 + 2 * inter * 4 + 1024;
    const down_row = h * 4 + 256;
    return chunkRows(avail, qkvg_row) > 0 and chunkRows(avail, o_row) > 0 and
        chunkRows(avail, gu_row) > 0 and chunkRows(avail, down_row) > 0;
}

/// Encodes large-row prefill (`Layout.peak_bytes > scratch.length()`) with fused seams and 128-row-aligned chunking.
pub fn encodeChunked(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    fp: *const exl3_fuse.Pipelines,
    ex: *const exl3.Gpu,
    st: *const State,
    sc: *const round.Scratch,
    e: mtl.ComputeEncoder,
    opt: forward.Options,
) void {
    const c = m.c;
    const rows = sc.rows;
    const H = c.hidden;
    const I = c.intermediate;
    const Q = c.qDim();
    const KV = c.kvDim();
    const sm_scale = c.smScale();
    const np = &ex.nax.?;
    const scratch = ex.scratch;
    const rstd_bytes = align256(@as(usize, rows) * 4);
    const avail = scratch.length() - rstd_bytes;
    const rstd_ref = Ref{ .buf = scratch, .off = scratch.length() - rstd_bytes };

    // Layer 0 entry rstd over all rows.
    fp.postNormRstd(e, sc.ref("h"), sc.ref("o"), m.layers[0].input_norm, rstd_ref, rows, H, false, true, c.post_norm_eps, c.rms_norm_eps);
    sync(e);

    for (m.layers, 0..) |*lay, li| {
        const is_full = c.is_full[li];
        const kv_idx = c.layer_kv_idx[li];
        const k_cache: kernels.Ref = .{ .buf = if (is_full) st.full_k[kv_idx] else st.slide_k[kv_idx] };
        const v_cache: kernels.Ref = .{ .buf = if (is_full) st.full_v[kv_idx] else st.slide_v[kv_idx] };
        const kv_stride: u32 = if (is_full) st.limits.max_ctx else st.limits.ring_size;
        const ring_mask: u32 = if (is_full) 0 else (st.limits.ring_size - 1);
        const window: u32 = if (is_full) 0 else c.sliding_window;

        // 1. Chunked fused norm+rotate_in -> concurrent Q/K/V/Gate NAX -> fused rotate_out+QK-RoPE+KV.
        {
            const qkvg_em = [4]Exl3Mat{ lay.q_proj.exl3, lay.k_proj.exl3, lay.v_proj.exl3, lay.gate_proj.exl3 };
            const qkvg_m = [4]proj.Matrix{ qkvg_em[0].mat, qkvg_em[1].mat, qkvg_em[2].mat, qkvg_em[3].mat };
            const n_rot: usize = if (lay.shared_qkvg_suh) 1 else 4;
            const per_row = n_rot * @as(usize, H) * 2 + (2 * @as(usize, Q) + 2 * @as(usize, KV)) * 4 + 2048;
            const max_r = chunkRows(avail, per_row);
            var done: u32 = 0;
            while (done < rows) {
                const take = @min(rows - done, max_r);
                const rot_h = align256(@as(usize, take) * H * 2);
                const sums_q = align256(@as(usize, take) * Q * 4);
                const sums_kv = align256(@as(usize, take) * KV * 4);
                var rot_v: [4]proj.View = undefined;
                for (0..n_rot) |ri| rot_v[ri] = .{ .buffer = scratch, .offset = ri * rot_h };
                const s_base = n_rot * rot_h;
                const sums_v = [4]proj.View{
                    .{ .buffer = scratch, .offset = s_base },
                    .{ .buffer = scratch, .offset = s_base + sums_q },
                    .{ .buffer = scratch, .offset = s_base + sums_q + sums_kv },
                    .{ .buffer = scratch, .offset = s_base + sums_q + 2 * sums_kv },
                };
                fp.normRotInBlk(e, sc.ref("h").at(@as(usize, done) * H * 2), lay.input_norm, rstd_ref.at(@as(usize, done) * 4), qkvg_m[0..n_rot], rot_v[0..n_rot], take, H, true);
                sync(e);
                for (0..4) |i| {
                    const nr = qkvg_em[i].nax.?;
                    const rv = rot_v[if (lay.shared_qkvg_suh) 0 else i];
                    np.encodeMatmulPrefill(e, qkvg_em[i].mat, nr.kind, nr.buf, nr.offset, rv, sums_v[i], take, exl3.prefillMode(qkvg_em[i].mat)) catch unreachable;
                }
                sync(e);
                fp.qkvgRotOutRopeKv(
                    e,
                    sums_v,
                    qkvg_m,
                    sc.ref("q").at(@as(usize, done) * Q * 2),
                    sc.ref("g").at(@as(usize, done) * Q * 2),
                    k_cache,
                    v_cache,
                    sc.ref("mrows").at(@as(usize, done) * @sizeOf(kernels.RowMeta)),
                    .{
                        .rows = take,
                        .n_heads = c.n_heads,
                        .n_kv = c.n_kv,
                        .kv_stride_slot = kv_stride,
                        .ring_mask = ring_mask,
                        .sv_signs_mask = 0,
                        .eps = c.rms_norm_eps,
                        .qk_scale = c.qk_scale_factor,
                        .theta = c.rope_theta[li],
                    },
                );
                sync(e);
                done += take;
            }
        }

        // 2. Full-sequence Attention + fused sigmoid gate.
        if (sc.single_slot and rows > 16) {
            k.attnPrefill(e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("g"), sc.ref("attn_out"), .{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .kv_stride_slot = kv_stride,
                .ring_mask = ring_mask,
                .window = window,
                .splits = 1,
                .sm_scale = sm_scale,
            });
        } else {
            const splits: u32 = if (is_full) round.max_splits else 4;
            k.attnDecode(e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("g"), sc.ref("attn_out"), sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), .{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .kv_stride_slot = kv_stride,
                .ring_mask = ring_mask,
                .window = window,
                .splits = splits,
                .sm_scale = sm_scale,
            });
        }
        sync(e);

        // 3. O projection (unchunked for <=2048 rows on 96 MiB scratch) -> post_attn_norm + pre_ffn rstd.
        {
            const o_em = lay.o_proj.exl3;
            const o_nr = o_em.nax.?;
            const max_r = chunkRows(avail, @as(usize, Q) * 2 + @as(usize, H) * 4 + 512);
            var done: u32 = 0;
            while (done < rows) {
                const take = @min(rows - done, max_r);
                const rot_q = align256(@as(usize, take) * Q * 2);
                const rot_o = proj.View{ .buffer = scratch, .offset = 0 };
                const sums_o = proj.View{ .buffer = scratch, .offset = rot_q };
                const attn_v = proj.View{ .buffer = sc.attn_out, .offset = @as(usize, done) * Q * 2 };
                const o_v = proj.View{ .buffer = sc.o, .offset = @as(usize, done) * H * 2 };
                nax_mod.encodeRotateIn(&ex.pipes, e, o_em.mat, attn_v, rot_o, .{ .count = take, .x_stride = Q, .y_stride = H, .output = .bf16 }) catch unreachable;
                sync(e);
                np.encodeMatmulPrefill(e, o_em.mat, o_nr.kind, o_nr.buf, o_nr.offset, rot_o, sums_o, take, exl3.prefillMode(o_em.mat)) catch unreachable;
                sync(e);
                nax_mod.encodeRotateOut(&ex.pipes, e, o_em.mat, sums_o, o_v, .{ .count = take, .x_stride = Q, .y_stride = H, .output = .bf16 }) catch unreachable;
                sync(e);
                done += take;
            }
            fp.postNormRstd(e, sc.ref("h"), sc.ref("o"), lay.post_attn_norm, rstd_ref, rows, H, true, true, c.post_norm_eps, c.rms_norm_eps);
            sync(e);
        }

        // 4. Chunked MLP Gate+Up -> fused rot_out_swiglu_rot_in directly into sc.mlp_act (reuses unused scratch).
        const d_em = lay.mlp_down.exl3;
        {
            const g_em = lay.mlp_gate.exl3;
            const u_em = lay.mlp_up.exl3;
            const gu_m = [2]proj.Matrix{ g_em.mat, u_em.mat };
            const n_gu: usize = if (lay.shared_gu_suh) 1 else 2;
            const per_row = n_gu * @as(usize, H) * 2 + 2 * @as(usize, I) * 4 + 1024;
            const max_r = chunkRows(avail, per_row);
            var done: u32 = 0;
            while (done < rows) {
                const take = @min(rows - done, max_r);
                const rot_h = align256(@as(usize, take) * H * 2);
                const sums_i = align256(@as(usize, take) * I * 4);
                const rot_gu = [2]proj.View{
                    .{ .buffer = scratch, .offset = 0 },
                    .{ .buffer = scratch, .offset = rot_h },
                };
                const sums_g = proj.View{ .buffer = scratch, .offset = n_gu * rot_h };
                const sums_u = proj.View{ .buffer = scratch, .offset = n_gu * rot_h + sums_i };
                fp.normRotInBlk(e, sc.ref("h").at(@as(usize, done) * H * 2), lay.pre_ffn_norm, rstd_ref.at(@as(usize, done) * 4), gu_m[0..n_gu], rot_gu[0..n_gu], take, H, true);
                sync(e);
                np.encodeMatmulPrefill(e, g_em.mat, g_em.nax.?.kind, g_em.nax.?.buf, g_em.nax.?.offset, rot_gu[0], sums_g, take, exl3.prefillMode(g_em.mat)) catch unreachable;
                np.encodeMatmulPrefill(e, u_em.mat, u_em.nax.?.kind, u_em.nax.?.buf, u_em.nax.?.offset, rot_gu[if (lay.shared_gu_suh) 0 else 1], sums_u, take, exl3.prefillMode(u_em.mat)) catch unreachable;
                sync(e);
                fp.rotOutSwigluRotIn(e, sums_g, sums_u, g_em.mat, u_em.mat, d_em.mat, .{ .buffer = sc.mlp_act, .offset = @as(usize, done) * I * 2 }, take, I);
                sync(e);
                done += take;
            }
        }

        // 5. MLP down (unchunked for <=2048 rows reading rotated sc.mlp_act directly into scratch sums_down).
        {
            const d_nr = d_em.nax.?;
            const max_r = chunkRows(avail, @as(usize, H) * 4 + 256);
            var done: u32 = 0;
            while (done < rows) {
                const take = @min(rows - done, max_r);
                const rot_d = proj.View{ .buffer = sc.mlp_act, .offset = @as(usize, done) * I * 2 };
                const sums_d = proj.View{ .buffer = scratch, .offset = 0 };
                const o_v = proj.View{ .buffer = sc.o, .offset = @as(usize, done) * H * 2 };
                np.encodeMatmulPrefill(e, d_em.mat, d_nr.kind, d_nr.buf, d_nr.offset, rot_d, sums_d, take, exl3.prefillMode(d_em.mat)) catch unreachable;
                sync(e);
                nax_mod.encodeRotateOut(&ex.pipes, e, d_em.mat, sums_d, o_v, .{ .count = take, .x_stride = I, .y_stride = H, .output = .bf16 }) catch unreachable;
                sync(e);
                done += take;
            }
        }

        // 6. Post-FFN norm + next-layer rstd + optional DFlash-2 tap.
        const has_next = (li + 1 < m.layers.len);
        fp.postNormRstd(e, sc.ref("h"), sc.ref("o"), lay.post_ffn_norm, rstd_ref, rows, H, true, has_next, c.post_norm_eps, c.rms_norm_eps);
        sync(e);
        if (opt.drafter) |dr| if (dr.c.tapIndexOf(li)) |tap_idx| {
            dr.encodeTap(e, sc.ref("h"), rows, tap_idx);
            sync(e);
        };
    }

    if (opt.drafter) |dr| {
        dr.encodeContextUpdate(k, e, sc.ref("mrows"), rows);
    }

    exl3_fuse.encodeTailLogits(m, k, fp, ex, sc, e, opt.logits_rows, false);
}
