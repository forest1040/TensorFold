//! A layer's CSA2 attention for one launch's rows, in model.py's order: q and window KV, compressor, indexer, output.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const scratch = @import("scratch.zig");
const pipelines = @import("pipelines.zig");
const indexer = @import("indexer.zig");
const segs_ = @import("segs.zig");
const each = @import("attn_segs.zig");
const kv = @import("kv.zig");

const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const Meta = scratch.Meta;
const g = pipelines.glue;
const cp = pipelines.compress;
const f = pipelines.fused;
const attn = pipelines.attn;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;

/// hn and hq [rows][hidden] to aout [rows][hidden]: q, window key, compressor and indexer in barrier-separated waves.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    return encodeWith(x, e, w, null);
}

/// Same as `encode`, optionally finishing an overlapping `hc_attn` mixSums after Wave 1's barrier.
pub fn encodeWith(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, fin: ?f.Mix) !void {
    _ = try encodeWithDeferLora(x, e, w, fin, false);
}

/// Same as `encodeWith`, optionally deferring `wo_b` LoRA Stage B into `layer.zig`'s fused `prenormPost*Lora`
/// (`ds41-gufo E106`), returning true iff `wo_b` Stage A ran into scratch slot 0 and requires fused Stage B.
pub fn encodeWithDeferLora(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, fin: ?f.Mix, defer_wo_b_lora: bool) !bool {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const R = x.rows;
    const l = w.layer;
    const D = c.head_dim;
    const pos = x.meta(Meta.pos);
    const table = x.table(l);
    const ratio = c.compressRatio(l);
    const kv_src = ratio > 0 and c.isKvSource(l);
    const ix_src = ratio > 0 and c.isIndexSource(l);
    var buf: [pipelines.max_rows]Ctx = undefined;
    const segs = x.parts(&buf);
    const q5_kv = kv.q5Enabled();
    // rows of several slots: each slot-bound stage is one dispatch over the layer's slot table
    // (when P16 opt-in Q5 Hadamard KV is active, use the per-segment path so Sink-4 & Q5 unpack run without changing segs ABI)
    const tab: ?Ref = if (!q5_kv and segs_.many(x)) try segs_.table(x, l) else null;
    // every reader of hq and hn: wq_a, wkv, the compressor's linears, the index weights (+ fused dual LoRA A!)
    var batched = false;
    if (x.lora == null and batchable(x)) {
        if (w.x3) |*xm| {
            if (!kv_src or (xm.m.comp_wkv != null and (ratio == 1 or xm.m.comp_wgate != null))) {
                var wave: [4]ctx_.Ctx.Wave = undefined;
                var wn: usize = 0;
                wave[wn] = .{ .m = xm.m.wq_a, .in = s.hq, .out = s.qa };
                wn += 1;
                wave[wn] = .{ .m = xm.m.wkv, .in = s.hq, .out = s.kv };
                wn += 1;
                if (kv_src) {
                    const cw = xm.m.comp_wkv.?;
                    if (ratio == 1) {
                        wave[wn] = .{ .m = cw, .in = s.hn, .out = s.lat };
                        wn += 1;
                    } else {
                        wave[wn] = .{ .m = cw, .in = s.hn, .out = s.cf, .f32_out = true };
                        wn += 1;
                        wave[wn] = .{ .m = xm.m.comp_wgate.?, .in = s.hn, .out = s.cg, .f32_out = true };
                        wn += 1;
                    }
                }
                try x.x3ProjWaveBatch(e, wave[0..wn], false);
                batched = true;
            }
        }
    }
    if (!batched) {
        try x.linBase(e, s.hq, w, .wq_a, s.qa);
        try x.linBase(e, s.hq, w, .wkv, s.kv);
        if (kv_src) try compressIn(x, e, w, ratio);
    }
    if (ix_src) try g.mv(gp, e, s.hn, w.ix_wp.?, s.ixw, R, c.hidden, c.index_heads, false);
    const la_qakv = if (x.lora) |la| la.applyAPair(&x.p.lora, e, l, .wq_a, .wkv, true, s.hq, R, x.lora_mask) else @import("lora.zig").PairActive{};
    e.barrier();
    if (la_qakv.any()) {
        const la = x.lora.?;
        if (la_qakv.first) la.applyB(&x.p.lora, e, l, .wq_a, s.qa, R, false, x.lora_mask, 0);
        if (la_qakv.second) la.applyB(&x.p.lora, e, l, .wkv, s.kv, R, false, x.lora_mask, 1);
        e.barrier();
    }
    // q_norm; the window key (kv_norm, RoPE, act_quant) into both mirror slots of the ring; the ratio-2 pool (+ overlapping hc_attn mixFinish!)
    if (fin) |m| f.mixFinish(&x.p.fused, e, m, R);
    try f.normq(&x.p.fused, e, cv(f.Ref, s.qa), cv(f.Ref, w.q_norm), cv(f.Ref, s.qr), cv(f.Ref, s.qrq), R, c.q_lora, c.eps);
    if (tab) |t| try each.kv(x, e, w, t) else for (segs) |*px| {
        const region = &px.slot.regions[l];
        const k: f.Kv = .{
            .kv = cv(f.Ref, px.row(s.kv, D * 2)),
            .w = cv(f.Ref, w.kv_norm),
            .kvn = cv(f.Ref, px.row(s.kvn, D * 2)),
            .kvr = cv(f.Ref, px.row(s.kvr, D * 2)),
            .kvq = cv(f.Ref, px.row(s.kvq, D * 2)),
            .ring = .{ .buf = region.window },
            .pos = cv(f.Ref, px.meta(Meta.pos)),
            .table = cv(f.Ref, table),
            .dest = cv(f.Ref, px.metaRow(Meta.wdest, 2)),
            .reps = 2,
        };
        try f.kv(&x.p.fused, e, k, px.rows, D, c.eps);
    }
    if (kv_src and ratio != 1) {
        if (tab) |t| each.pool(x, e, t) else pool(x, e, w, segs);
    }
    e.barrier();
    // wq_b and the index queries' wq_b on the q latent; the compressed latent's norm (+ fused dual LoRA A!)
    try x.linBase(e, s.qrq, w, .wq_b, s.q);
    if (ix_src) try x.linBase(e, s.qrq, w, .ix_wq_b, s.ixq);
    if (kv_src) g.rmsnorm(gp, e, s.lat, w.comp_norm.?, s.latn, R, D, c.eps);
    const la_qbix = if (x.lora) |la| la.applyAPair(&x.p.lora, e, l, .wq_b, .ix_wq_b, ix_src, s.qrq, R, x.lora_mask) else @import("lora.zig").PairActive{};
    e.barrier();
    if (la_qbix.any()) {
        const la = x.lora.?;
        if (la_qbix.first) la.applyB(&x.p.lora, e, l, .wq_b, s.q, R, false, x.lora_mask, 0);
        if (la_qbix.second) la.applyB(&x.p.lora, e, l, .ix_wq_b, s.ixq, R, false, x.lora_mask, 1);
        e.barrier();
    }
    // RoPE on each head's last 64 dims, the index queries' RoPE; the latent's index key and its RoPE
    try g.rope(gp, e, s.q, s.qrope, pos, table, R, c.heads, D, @intCast(x.tables.positions));
    if (ix_src) try g.rope(gp, e, s.ixq, s.ixqr, pos, table, R, c.index_heads, c.index_dim, @intCast(x.tables.positions));
    const cpos = x.byRatio(Meta.cpos, if (ratio > 0) ratio else 1);
    if (kv_src) {
        const wk: ?weights.X3Matrix = if (w.x3) |*m| m.m.ix_wk else null;
        if (wk) |v| try x.x3Proj(e, v, s.latn, s.ik, false) else try g.mv(gp, e, s.latn, w.ix_wk orelse return error.MissingProjection, s.ik, R, D, c.index_dim, false);
        try g.rope(gp, e, s.latn, s.latr, cpos, table, R, 1, D, @intCast(x.tables.positions));
    }
    e.barrier();
    if (ix_src) {
        const qdim = c.index_heads * c.index_dim;
        cp.fp4pack(&x.p.compress, e, s.ixqr, s.ixqc, s.ixqs, R, .{ .blocks = qdim / 32, .in_stride = qdim, .code_row = qdim / 2, .scale_row = qdim / 32 });
    }
    if (kv_src) {
        g.rmsnorm(gp, e, s.ik, w.ix_k_norm.?, s.ikn, R, c.index_dim, c.eps);
        if (tab) |t| each.roundTrip(x, e, ratio, t) else for (segs) |*px| {
            const reg = &px.slot.regions[l];
            if (q5_kv) {
                const mu: ?Ref = if (x.kv_mean) |km| .{ .buf = km, .off = @as(usize, l) * D * 4 } else null;
                cp.q5Pack(&x.p.compress, e, px.row(s.latr, D * 2), kv.poolRef(reg), whole(reg.sink.?), px.byRatio(Meta.dest, ratio), mu, px.rows, D, kv.q5_sink_rows);
            } else {
                cp.fp4rt(&x.p.compress, e, px.row(s.latr, D * 2), kv.poolRef(reg), px.byRatio(Meta.dest, ratio), px.rows, D);
            }
        }
        e.barrier();
        try g.rope(gp, e, s.ikn, s.ikr, cpos, table, R, 1, c.index_dim, @intCast(x.tables.positions));
        e.barrier();
        if (tab) |t| each.pack(x, e, ratio, t) else for (segs) |*px| {
            const keys = kv.keysRef(&px.slot.regions[l]);
            const p: cp.Pack = .{ .blocks = c.index_dim / 32, .in_stride = c.index_dim, .code_row = 68, .scale_row = 68, .scale_off = c.index_dim / 2, .dest = px.byRatio(Meta.dest, ratio) };
            cp.fp4pack(&x.p.compress, e, px.row(s.ikr, c.index_dim * 2), keys, keys, px.rows, p);
        }
    }
    if (ix_src or kv_src) e.barrier();
    if (ix_src) try indexer.select(x, e, w, ratio, tab);
    // sparse attention over the window and the selected compressed rows, each slot's rows over its own state
    if (tab) |t| try each.attend(x, e, w, ratio, t) else for (segs, 0..) |*px, si| {
        const region = &px.slot.regions[l];
        const src = px.slot.source(c, l);
        var comp_ref: Ref = if (src) |r| kv.poolRef(r) else whole(region.window);
        var sel_ref: Ref = px.row(s.sel, attn.max_selected * 4);
        if (q5_kv and ratio > 0 and src != null and px.keys(ratio) > 0) {
            const ix_id = c.indexSource(l).?;
            const kv_id = c.kvSource(l).?;
            const mu: ?Ref = if (x.kv_mean) |km| .{ .buf = km, .off = @as(usize, kv_id) * D * 4 } else null;
            var reused = false;
            if (segs.len == 1) {
                if (x.kv_gather) |kvg| if (kvg.enabled and kvg.matchesDecode(ix_id, kv_id, px.rows)) {
                    kvg.reuses += 1;
                    reused = true;
                };
            }
            if (!reused) {
                if (si > 0) e.barrier();
                g.gatherKvQ5(&x.p.glue, e, kv.poolRef(src.?), whole(src.?.sink.?), sel_ref, s.kv_gather, s.kv_gsel, mu, px.rows, attn.max_selected, D, kv.q5_sink_rows);
                e.barrier();
                if (segs.len == 1) {
                    if (x.kv_gather) |kvg| if (kvg.enabled) kvg.setDecode(ix_id, kv_id, px.rows);
                } else if (x.kv_gather) |kvg| {
                    kvg.reset();
                }
            }
            comp_ref = s.kv_gather;
            sel_ref = s.kv_gsel;
        } else if (segs.len == 1 and ratio > 0 and src != null and px.rows <= pipelines.max_rows and px.keys(ratio) > attn.max_selected) {
            if (x.kv_gather) |kvg| if (kvg.enabled) {
                const ix_id = c.indexSource(l).?;
                const kv_id = c.kvSource(l).?;
                if (kvg.matchesDecode(ix_id, kv_id, px.rows)) {
                    kvg.reuses += 1;
                } else {
                    g.gatherKv(&x.p.glue, e, kv.poolRef(src.?), sel_ref, s.kv_gather, s.kv_gsel, px.rows, attn.max_selected, D / 2);
                    e.barrier();
                    kvg.setDecode(ix_id, kv_id, px.rows);
                }
                comp_ref = s.kv_gather;
                sel_ref = s.kv_gsel;
            };
        }
        const b: attn.Bind = .{
            .q = cv(attn.Ref, px.row(s.qrope, c.heads * D * 2)),
            .w = .{ .buf = region.window },
            .c = cv(attn.Ref, comp_ref),
            .i = cv(attn.Ref, sel_ref),
            .m = cv(attn.Ref, px.metaRow(if (ratio > 0) Meta.attn_comp else Meta.attn_swa, 8)),
            .sk = cv(attn.Ref, w.sink),
            .cs = cv(attn.Ref, table),
            .o = cv(attn.Ref, px.row(s.o, c.heads * D * 2)),
        };
        const call: attn.Call = .{ .rows = px.rows, .heads = c.heads, .out = .bf16 };
        if (x.p.attn.sgmm_decode) {
            const sp = &x.p.attn.sgmm_pipes.?;
            const max_keys: u32 = if (ratio == 0) 0 else px.keys(ratio);
            if (si > 0 and attn.sgmm.splitsOf(px.rows, max_keys) > 1) e.barrier();
            try attn.sgmm.encodeDecode(sp, e, attn.sgmmBind(b), cv(attn.sgmm.Ref, s.sgmm_parts), attn.sgmmCall(call), max_keys);
        } else if (x.p.attn.mla4_decode and (ratio > 0 or px.rows >= 4)) {
            const sp = &x.p.attn.sgmm_pipes.?;
            const max_keys: u32 = if (ratio == 0) 0 else px.keys(ratio);
            if (si > 0 and attn.sgmm.mla4SplitsOf(px.rows, max_keys) > 1) e.barrier();
            try attn.sgmm.encodeMla4Decode(sp, e, attn.sgmmBind(b), cv(attn.sgmm.Ref, s.sgmm_parts), attn.sgmmCall(call), max_keys);
        } else if (ratio == 0) {
            try attn.encodeDecodeSwa(&x.p.attn, e, b, call);
        } else {
            try attn.encodeDecodeComp(&x.p.attn, e, b, call, px.keys(ratio));
        }
    }
    e.barrier();
    return outputDeferLora(x, e, w, defer_wo_b_lora);
}

/// Whether the opt-in fast decode is loaded: only then may a wave be batched, else every item keeps its barrier.
fn batchable(x: *const Ctx) bool {
    return if (x.p.x3) |*q| q.fast_decode != null else false;
}

/// One optional dense projection: its EXL3 group when present, else its dense bf16/f16 fallback.
fn halfProj(x: *const Ctx, e: mtl.ComputeEncoder, x3: ?weights.X3Matrix, w: ?Ref, in: Ref, out: Ref, k: u32, n: u32, f32_out: bool) !void {
    if (x3) |v| return x.x3ProjWave(e, v, in, out, f32_out);
    return g.mv(&x.p.glue, e, in, w orelse return error.MissingProjection, out, x.rows, k, n, f32_out);
}

/// The KV source's compressor linears on hn (bf16 in the release): a bf16 latent at ratio 1, fp32 kv and gate above.
fn compressIn(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32) !void {
    const c = x.c;
    const s = x.s;
    const x3kv: ?weights.X3Matrix = if (w.x3) |*m| m.m.comp_wkv else null;
    const x3gate: ?weights.X3Matrix = if (w.x3) |*m| m.m.comp_wgate else null;
    if (ratio == 1) return halfProj(x, e, x3kv, w.comp_wkv, s.hn, s.lat, c.hidden, c.head_dim, false);
    try halfProj(x, e, x3kv, w.comp_wkv, s.hn, s.cf, c.hidden, c.head_dim, true);
    return halfProj(x, e, x3gate, w.comp_wgate, s.hn, s.cg, c.hidden, c.head_dim, true);
}

/// The ratio-2 pool of each slot's rows over its carry into the latent, and the inputs kept to undo a draft row.
fn pool(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, segs: []const Ctx) void {
    const s = x.s;
    const gp = &x.p.glue;
    const D = x.c.head_dim;
    for (segs) |*px| {
        const region = &px.slot.regions[w.layer];
        const cf = px.row(s.cf, D * 4);
        const cg = px.row(s.cg, D * 4);
        cp.pool2(&x.p.compress, e, cf, cg, whole(region.carry.?), px.meta(Meta.pos), px.row(s.lat, D * 2), px.rows, D);
        // the inputs kept per row, so a rejected draft row's carry can be undone (kv.rewindCarry)
        if (region.inputs) |b| {
            g.scatter(gp, e, cf, whole(b), px.meta(Meta.iota), px.rows, D * 4, 1);
            g.scatter(gp, e, cg, plus(whole(b), pipelines.max_rows * D * 4), px.meta(Meta.iota), px.rows, D * 4, 1);
        }
    }
}

/// o [rows][heads][512]: act_quant per group, wo_a group by group (block-diagonal), act_quant, then wo_b.
pub fn output(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    _ = try outputDeferLora(x, e, w, false);
}

/// Same as `output`, optionally deferring `wo_b` LoRA Stage B into the following fused `mHC` post-residual launch.
pub fn outputDeferLora(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, defer_wo_b_lora: bool) !bool {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    const ol = c.o_lora;
    try f.actq(&x.p.fused, e, cv(f.Ref, s.o), cv(f.Ref, s.oq), g.Strides{ .k = kg, .nb = R, .na = G, .sa = kg, .sb = c.heads * c.head_dim, .ta = R * kg, .tb = kg });
    e.barrier();
    if (w.x3) |*m| {
        // an EXL3 pack holds each group of wo_a as its own matrix: one launch a group, its input and output R rows on
        if (batchable(x) and G <= 8) {
            var wave: [8]ctx_.Ctx.Wave = undefined;
            for (m.m.wo_a[0..G], 0..) |o, gi| wave[gi] = .{ .m = o orelse return error.MissingProjection, .in = plus(s.oq, gi * R * kg * 2), .out = plus(s.oa, gi * R * ol * 2) };
            try x.x3ProjWaveBatch(e, wave[0..G], false);
        } else for (m.m.wo_a[0..G], 0..) |o, gi| try x.x3ProjWave(e, o orelse return error.MissingProjection, plus(s.oq, gi * R * kg * 2), plus(s.oa, gi * R * ol * 2), false);
    } else {
        // wo_a's groups in one dispatch: group gi's input, weight rows, scales and output a fixed stride on
        const wg: weights.Fp8 = .{ .w = w.wo_a.w, .s = w.wo_a.s, .k = kg, .n = ol };
        try x.projBatch(e, s.oq, wg, s.oa, false, .{ .n = G, .xs = R * kg * 2, .ws = ol * kg, .ss = ol / 32 * (kg / 32), .ys = R * ol * 2 });
    }
    e.barrier();
    try f.actq(&x.p.fused, e, cv(f.Ref, s.oa), cv(f.Ref, s.ob), g.Strides{ .k = ol, .nb = R, .na = G, .sa = R * ol, .sb = ol, .ta = ol, .tb = G * ol });
    e.barrier();
    if (defer_wo_b_lora) {
        try x.linBase(e, s.ob, w, .wo_b, s.aout);
        if (x.lora) |la| {
            return la.applyA(&x.p.lora, e, w.layer, .wo_b, s.ob, R, x.lora_mask, 0);
        }
        return false;
    }
    try x.lin(e, s.ob, w, .wo_b, s.aout);
    return false;
}
