//! DeepSeek-V4.1-Flash-1214 End-to-End HIP Engine (AMD Strix Halo gfx1151, Wave32, 0 spills).
//!
//! Executes the complete 40-layer DSV4.1 forward pass:
//!   - Embed -> 4 streams + lagged one-hot `pre = [1, 0, 0, 0]`
//!   - Per layer: mHC mix (20-iter Sinkhorn + [-30,+30] clamp) + pre-collapse RMSNorm
//!     -> Absorbed MLA (`wq_a`, `q_norm`, `wq_b`, `wkv`, `kv_norm`, tail-64 RoPE, SWA ring,
//!        ratio-2/1 KV compressor, CSA2 32H x 128D indexer + `topk512`, P10 cross-layer KV gather
//!        `38 -> 8`, 64H x 512D sparse attention w/ `attn_sink` + inverse RoPE, 8-group `wo_a`, `wo_b`)
//!     -> mHC post -> mHC FFN mix + pre-collapse RMSNorm
//!     -> MoE (`gate` BF16 channel-safe + `route.hip` backbone 384/top-6 + `moe_plan`
//!        + `tfq6_moe.hip` A8 Hadamard routed experts + FP8 shared expert + `moe_combine`)
//!     -> mHC post
//!   - Final mHC pre-collapse RMSNorm + channel-safe `+64` BF16 `head.weight` (`lm_head`) + GPU argmax.

const std = @import("std");
const hip = @import("hip");
const dsv41_cfg = @import("../config.zig");
const kern = @import("kernels.zig");
const weights_mod = @import("weights.zig");

const Runtime = hip.Runtime;
const Stream = hip.Stream;
const Config = dsv41_cfg.Config;
const Kernels = kern.Kernels;
const MappedBuf = weights_mod.MappedBuf;
const ModelWeights = weights_mod.ModelWeights;

pub const RopeKind = enum { window, compressed };

/// Exact DSV4.1 RoPE frequencies (matching metal/rope.zig and precompute_freqs_cis).
pub fn ropeFreqs(c: *const Config, kind: RopeKind) [32]f32 {
    const dim: f64 = @floatFromInt(c.rope_dim);
    const base: f64 = if (kind == .window) c.rope.theta else c.rope.compress_theta;
    const yarn = kind == .compressed and c.rope.yarn and c.rope.original_max_positions > 0;
    var f: [32]f32 = undefined;
    for (&f, 0..) |*v, i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatCast(dim));
        v.* = 1.0 / std.math.pow(f32, @floatCast(base), e);
    }
    if (!yarn) return f;
    const orig: f64 = @floatFromInt(c.rope.original_max_positions);
    const corrected = struct {
        fn at(d: f64, o: f64, b: f64, rot: f64) f64 {
            return d * @log(o / (rot * 2.0 * std.math.pi)) / (2.0 * @log(b));
        }
    }.at;
    const low = @max(@floor(corrected(dim, orig, base, c.rope.beta_fast)), 0.0);
    const high = @min(@ceil(corrected(dim, orig, base, c.rope.beta_slow)), dim - 1.0);
    const factor: f32 = @floatCast(c.rope.factor);
    for (&f, 0..) |*v, i| {
        const ramp: f32 = std.math.clamp((@as(f32, @floatFromInt(i)) - @as(f32, @floatCast(low))) / @as(f32, @floatCast(@max(high - low, 1e-3))), 0.0, 1.0);
        const smooth = 1.0 - ramp;
        v.* = v.* / factor * (1.0 - smooth) + v.* * smooth;
    }
    return f;
}

/// Fills `[positions, 64]` FP32 table (`cos[0..31]`, `sin[32..63]`).
pub fn fillRopeTable(out: []f32, c: *const Config, kind: RopeKind, positions: usize) void {
    const f = ropeFreqs(c, kind);
    for (0..positions) |p| {
        const pf: f32 = @floatFromInt(p);
        for (0..32) |i| {
            const angle = pf * f[i];
            out[p * 64 + i] = @cos(angle);
            out[p * 64 + 32 + i] = @sin(angle);
        }
    }
}

pub fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

pub fn f32ToBf16Rn(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @intCast((u >> 16) | 0x0040);
    if ((u & 0x7FFFFFFF) == 0) return 0;
    const lsb: u32 = (u >> 16) & 1;
    return @intCast((u + 0x7FFF + lsb) >> 16);
}

pub const StageTimings = struct {
    mhc_ns: u64 = 0,
    attn_proj_ns: u64 = 0,
    csa2_ns: u64 = 0,
    shared_moe_ns: u64 = 0,
    routed_moe_ns: u64 = 0,
    lm_head_ns: u64 = 0,
    total_ns: u64 = 0,
    p10_gather_count: u64 = 0,
    p10_reuse_count: u64 = 0,
    q4_surv_total: u64 = 0,
    q4_steps: u64 = 0,
    q4_fallbacks: u64 = 0,
    dspark_rounds: u64 = 0,
    dspark_proposed: u64 = 0,
    dspark_accepted: u64 = 0,
    dspark_draft_ns: u64 = 0,
    dspark_ingest_ns: u64 = 0,
    dspark_verify_ns: u64 = 0,
    steps: u64 = 0,
};

pub const hc_mix_parts: u32 = 80;
pub const q4_max_surv: u32 = 16384;
pub const q4_max_m: u32 = 6;
pub const dspark_block_len: u32 = 5;
pub const dspark_ring_rows: u32 = 128 + dspark_block_len;
pub const dspark_candidates: u32 = 64;

pub const Engine = struct {
    r: *const Runtime,
    k: *const Kernels,
    w: *const ModelWeights,
    s: Stream,
    max_ctx: u32,
    max_batch: u32,
    swa_cap: u32,
    profile_stages: bool = false,
    use_q4_head: bool = true,
    use_tfq6_wmma: bool = true,
    use_nt_fp8: bool = false,
    dspark_block: u32 = dspark_block_len,
    timings: StageTimings = .{},

    // RoPE tables
    rope_win: MappedBuf,
    rope_comp: MappedBuf,

    // KV Cache (40 SWA rings + 4 KV sources {2,8,14,20})
    swa_rings: [40]MappedBuf,
    comp_pools: [4]MappedBuf,
    ik_pools: [4]MappedBuf,
    comp_carries: [4]MappedBuf,
    comp_carry_hist: [4]MappedBuf,
    num_swa_rings: usize,

    // Optional DSpark speculative drafter state (allocated when w.dspark != null)
    dspark_enabled: bool = false,
    dspark_rings: [3]MappedBuf = undefined,
    dspark_taps: MappedBuf = .{ .r = undefined },
    dspark_h: MappedBuf = .{ .r = undefined },
    dspark_hn: MappedBuf = .{ .r = undefined },
    dspark_dest_i32: MappedBuf = .{ .r = undefined },
    dspark_draft_logits: MappedBuf = .{ .r = undefined },
    dspark_p_val: MappedBuf = .{ .r = undefined },
    dspark_p_idx: MappedBuf = .{ .r = undefined },
    dspark_top_val: MappedBuf = .{ .r = undefined },
    dspark_top_idx: MappedBuf = .{ .r = undefined },
    dspark_run_first: u32 = 0,
    dspark_run_end: u32 = 0,

    // Scratch buffers (all GTT MappedBuf for zero-copy host/GPU access)
    token_ids: MappedBuf,
    pos_i32: MappedBuf,
    cpos_r1: MappedBuf,
    cpos_r2: MappedBuf,
    vis_r1: MappedBuf,
    vis_r2: MappedBuf,
    zero_image: MappedBuf,
    mall_sink: MappedBuf,

    streams: [2]MappedBuf,
    pres: [2]MappedBuf,
    x1: MappedBuf,
    hc_part: MappedBuf,
    mix_a_pre: MappedBuf,
    mix_a_post: MappedBuf,
    mix_a_comb: MappedBuf,
    mix_f_post: MappedBuf,
    mix_f_comb: MappedBuf,

    hn: MappedBuf,
    qa: MappedBuf,
    qr: MappedBuf,
    q: MappedBuf,
    kv: MappedBuf,
    kvn: MappedBuf,
    attn_out: MappedBuf,
    ob: MappedBuf,
    aout: MappedBuf,

    // Compressor & Indexer scratch
    comp_kv_f32: MappedBuf,
    comp_gate_f32: MappedBuf,
    comp_lat: MappedBuf,
    comp_latn: MappedBuf,
    ix_k: MappedBuf,
    ix_kn: MappedBuf,
    ix_q: MappedBuf,
    ix_w: MappedBuf,
    ix_scores: MappedBuf,
    ix_sel: MappedBuf,
    p10_gathered_kv: MappedBuf,
    p10_gathered_sel: MappedBuf,

    // MoE scratch
    gate_logits: MappedBuf,
    moe_pick: MappedBuf,
    moe_wts: MappedBuf,
    moe_items: MappedBuf,
    moe_members: MappedBuf,
    moe_act: MappedBuf,
    moe_g_a8: MappedBuf,
    moe_g_xsc: MappedBuf,
    moe_u_a8: MappedBuf,
    moe_u_xsc: MappedBuf,
    moe_dn_a8: MappedBuf,
    moe_dn_xsc: MappedBuf,
    moe_routed_y: MappedBuf,
    shared_g: MappedBuf,
    shared_u: MappedBuf,
    shared_act: MappedBuf,
    shared_y: MappedBuf,
    ffn_out: MappedBuf,

    // Head scratch + Certified 0.0000 KLD I8_HEAD shortlist shadow (native v_dot4_i32_i8)
    logits_f32: MappedBuf,
    argmax_id: MappedBuf,
    i8_codes: MappedBuf,
    i8_scales: MappedBuf,
    i8_bounds: MappedBuf,
    i8_h_codes: MappedBuf,
    q4_h_sc: MappedBuf,
    q4_h_norms: MappedBuf,
    q4_l_max: MappedBuf,
    q4_surv_cnt: MappedBuf,
    q4_s_hi: MappedBuf,
    q4_surv_idx: MappedBuf,
    q4_surv_val: MappedBuf,

    fn kvSourceSlot(layer_id: u32) ?usize {
        return switch (layer_id) {
            2 => 0,
            8 => 1,
            14 => 2,
            20 => 3,
            else => null,
        };
    }

    pub fn init(r: *const Runtime, k: *const Kernels, w: *const ModelWeights, max_ctx: u32, max_batch_in: u32) !Engine {
        const c = &w.cfg;
        var s = try Stream.init(r);
        errdefer s.deinit();

        const max_batch: u32 = @max(max_batch_in, q4_max_m);
        const H: usize = c.hidden;
        const B: usize = max_batch;
        const D: usize = c.head_dim;
        const n_layers = w.layers.len;

        var rope_win_host = try MappedBuf.alloc(r, @as(usize, max_ctx) * 64 * 4);
        defer rope_win_host.free();
        fillRopeTable(rope_win_host.slice(f32), c, .window, max_ctx);
        var rope_win = try MappedBuf.fromBytesDevice(r, rope_win_host.bytes());
        errdefer rope_win.free();

        var rope_comp_host = try MappedBuf.alloc(r, @as(usize, max_ctx) * 64 * 4);
        defer rope_comp_host.free();
        fillRopeTable(rope_comp_host.slice(f32), c, .compressed, max_ctx);
        var rope_comp = try MappedBuf.fromBytesDevice(r, rope_comp_host.bytes());
        errdefer rope_comp.free();

        const swa_cap: u32 = std.math.ceilPowerOfTwoAssert(u32, max_batch + c.window);
        var swa_rings: [40]MappedBuf = undefined;
        for (0..n_layers) |i| {
            swa_rings[i] = try MappedBuf.allocDevice(r, @as(usize, swa_cap) * D * 2);
            try swa_rings[i].zeroDevice();
        }
        var comp_pools: [4]MappedBuf = undefined;
        var ik_pools: [4]MappedBuf = undefined;
        var comp_carries: [4]MappedBuf = undefined;
        var comp_carry_hist: [4]MappedBuf = undefined;
        for (0..4) |i| {
            comp_pools[i] = try MappedBuf.allocDevice(r, @as(usize, max_ctx) * D * 2);
            ik_pools[i] = try MappedBuf.allocDevice(r, @as(usize, max_ctx) * c.index_dim * 2);
            comp_carries[i] = try MappedBuf.allocDevice(r, 4 * D * 4);
            try comp_carries[i].zeroDevice();
            comp_carry_hist[i] = try MappedBuf.allocDevice(r, q4_max_m * 4 * D * 4);
            try comp_carry_hist[i].zeroDevice();
        }

        const has_ds = w.dspark != null;
        var ds_rings: [3]MappedBuf = undefined;
        if (has_ds) {
            for (0..3) |si| {
                ds_rings[si] = try MappedBuf.allocDevice(r, @as(usize, dspark_ring_rows) * D * 2);
                try ds_rings[si].zeroDevice();
            }
        }

        const zero_image = try MappedBuf.allocDevice(r, B);
        try zero_image.zeroDevice();

        const max_items: usize = @min(B * c.topk, c.experts);
        const V: usize = c.vocab;
        const k_groups: usize = H / 32;

        // Build certified I8_HEAD shadow tables directly on GPU (~20 ms!) in GPU-native hipMalloc
        var i8_codes = try MappedBuf.allocDevice(r, V * H);
        errdefer i8_codes.free();
        var i8_scales = try MappedBuf.allocDevice(r, V * k_groups * 2);
        errdefer i8_scales.free();
        var i8_bounds = try MappedBuf.allocDevice(r, V * 8);
        errdefer i8_bounds.free();
        try k.i8HeadBuild(w.head.buf.dev, i8_codes.dev, i8_scales.dev, i8_bounds.dev, c.vocab, c.hidden, w.head.stride, s);
        try s.synchronize();

        return .{
            .r = r,
            .k = k,
            .w = w,
            .s = s,
            .max_ctx = max_ctx,
            .max_batch = max_batch,
            .swa_cap = swa_cap,
            .rope_win = rope_win,
            .rope_comp = rope_comp,
            .swa_rings = swa_rings,
            .comp_pools = comp_pools,
            .ik_pools = ik_pools,
            .comp_carries = comp_carries,
            .comp_carry_hist = comp_carry_hist,
            .num_swa_rings = n_layers,
            .dspark_enabled = has_ds,
            .dspark_rings = ds_rings,
            .dspark_taps = if (has_ds) try MappedBuf.allocDevice(r, B * 3 * H * 2) else .{ .r = r },
            .dspark_h = if (has_ds) try MappedBuf.allocDevice(r, @as(usize, c.window) * H * 2) else .{ .r = r },
            .dspark_hn = if (has_ds) try MappedBuf.allocDevice(r, @as(usize, c.window) * H * 2) else .{ .r = r },
            .dspark_dest_i32 = if (has_ds) try MappedBuf.alloc(r, @as(usize, c.window) * 4) else .{ .r = r },
            .dspark_draft_logits = if (has_ds) try MappedBuf.allocDevice(r, dspark_block_len * V * 4) else .{ .r = r },
            .dspark_p_val = if (has_ds) try MappedBuf.allocDevice(r, dspark_block_len * 1024 * 4) else .{ .r = r },
            .dspark_p_idx = if (has_ds) try MappedBuf.allocDevice(r, dspark_block_len * 1024 * 4) else .{ .r = r },
            .dspark_top_val = if (has_ds) try MappedBuf.alloc(r, dspark_block_len * dspark_candidates * 4) else .{ .r = r },
            .dspark_top_idx = if (has_ds) try MappedBuf.alloc(r, dspark_block_len * dspark_candidates * 4) else .{ .r = r },
            .token_ids = try MappedBuf.alloc(r, B * 4),
            .pos_i32 = try MappedBuf.alloc(r, B * 4),
            .cpos_r1 = try MappedBuf.alloc(r, B * 4),
            .cpos_r2 = try MappedBuf.alloc(r, B * 4),
            .vis_r1 = try MappedBuf.alloc(r, B * 4),
            .vis_r2 = try MappedBuf.alloc(r, B * 4),
            .zero_image = zero_image,
            .mall_sink = try MappedBuf.allocDevice(r, 16),
            .streams = .{
                try MappedBuf.allocDevice(r, B * 4 * H * 2),
                try MappedBuf.allocDevice(r, B * 4 * H * 2),
            },
            .pres = .{
                try MappedBuf.allocDevice(r, B * 4 * 4),
                try MappedBuf.allocDevice(r, B * 4 * 4),
            },
            .x1 = try MappedBuf.allocDevice(r, B * 4 * H * 2),
            .hc_part = try MappedBuf.allocDevice(r, B * hc_mix_parts * 25 * 4),
            .mix_a_pre = try MappedBuf.allocDevice(r, B * 4 * 4),
            .mix_a_post = try MappedBuf.allocDevice(r, B * 4 * 4),
            .mix_a_comb = try MappedBuf.allocDevice(r, B * 16 * 4),
            .mix_f_post = try MappedBuf.allocDevice(r, B * 4 * 4),
            .mix_f_comb = try MappedBuf.allocDevice(r, B * 16 * 4),
            .hn = try MappedBuf.allocDevice(r, B * H * 2),
            .qa = try MappedBuf.allocDevice(r, B * c.q_lora * 2),
            .qr = try MappedBuf.allocDevice(r, B * c.q_lora * 2),
            .q = try MappedBuf.allocDevice(r, B * c.heads * D * 2),
            .kv = try MappedBuf.allocDevice(r, B * D * 2),
            .kvn = try MappedBuf.allocDevice(r, B * D * 2),
            .attn_out = try MappedBuf.allocDevice(r, B * c.heads * D * 2),
            .ob = try MappedBuf.allocDevice(r, B * c.o_groups * c.o_lora * 2),
            .aout = try MappedBuf.allocDevice(r, B * H * 2),
            .comp_kv_f32 = try MappedBuf.allocDevice(r, B * D * 4),
            .comp_gate_f32 = try MappedBuf.allocDevice(r, B * D * 4),
            .comp_lat = try MappedBuf.allocDevice(r, B * D * 2),
            .comp_latn = try MappedBuf.allocDevice(r, B * D * 2),
            .ix_k = try MappedBuf.allocDevice(r, B * c.index_dim * 2),
            .ix_kn = try MappedBuf.allocDevice(r, B * c.index_dim * 2),
            .ix_q = try MappedBuf.allocDevice(r, B * c.index_heads * c.index_dim * 2),
            .ix_w = try MappedBuf.allocDevice(r, B * c.index_heads * 2),
            .ix_scores = try MappedBuf.allocDevice(r, B * @as(usize, max_ctx) * 4),
            .ix_sel = try MappedBuf.allocDevice(r, B * 512 * 4),
            .p10_gathered_kv = try MappedBuf.allocDevice(r, B * 512 * D * 2),
            .p10_gathered_sel = try MappedBuf.allocDevice(r, B * 512 * 4),
            .gate_logits = try MappedBuf.allocDevice(r, B * c.experts * 4),
            .moe_pick = try MappedBuf.allocDevice(r, B * c.topk * 4),
            .moe_wts = try MappedBuf.allocDevice(r, B * c.topk * 4),
            .moe_items = try MappedBuf.allocDevice(r, max_items * 3 * 4),
            .moe_members = try MappedBuf.allocDevice(r, B * c.topk * 4),
            .moe_act = try MappedBuf.allocDevice(r, B * c.topk * c.expert_width * 2),
            .moe_g_a8 = try MappedBuf.allocDevice(r, B * c.topk * (H / 4) * 4),
            .moe_g_xsc = try MappedBuf.allocDevice(r, B * c.topk * (H / 128) * 4),
            .moe_u_a8 = try MappedBuf.allocDevice(r, B * c.topk * (H / 4) * 4),
            .moe_u_xsc = try MappedBuf.allocDevice(r, B * c.topk * (H / 128) * 4),
            .moe_dn_a8 = try MappedBuf.allocDevice(r, B * c.topk * (c.expert_width / 4) * 4),
            .moe_dn_xsc = try MappedBuf.allocDevice(r, B * c.topk * (c.expert_width / 128) * 4),
            .moe_routed_y = try MappedBuf.allocDevice(r, B * c.topk * H * 2),
            .shared_g = try MappedBuf.allocDevice(r, B * c.expert_width * 2),
            .shared_u = try MappedBuf.allocDevice(r, B * c.expert_width * 2),
            .shared_act = try MappedBuf.allocDevice(r, B * c.expert_width * 2),
            .shared_y = try MappedBuf.allocDevice(r, B * H * 2),
            .ffn_out = try MappedBuf.allocDevice(r, B * H * 2),
            .logits_f32 = try MappedBuf.allocDevice(r, V * 4),
            .argmax_id = try MappedBuf.alloc(r, q4_max_m * 4),
            .i8_codes = i8_codes,
            .i8_scales = i8_scales,
            .i8_bounds = i8_bounds,
            .i8_h_codes = try MappedBuf.allocDevice(r, q4_max_m * H),
            .q4_h_sc = try MappedBuf.allocDevice(r, q4_max_m * k_groups * 4),
            .q4_h_norms = try MappedBuf.allocDevice(r, q4_max_m * 8),
            .q4_l_max = try MappedBuf.allocDevice(r, q4_max_m * 4),
            .q4_surv_cnt = try MappedBuf.alloc(r, q4_max_m * 4),
            .q4_s_hi = try MappedBuf.allocDevice(r, q4_max_m * V * 4),
            .q4_surv_idx = try MappedBuf.allocDevice(r, q4_max_m * q4_max_surv * 4),
            .q4_surv_val = try MappedBuf.allocDevice(r, q4_max_m * q4_max_surv * 4),
        };
    }

    pub fn deinit(self: *Engine) void {
        self.s.synchronize() catch {};
        self.q4_surv_val.free();
        self.q4_surv_idx.free();
        self.q4_s_hi.free();
        self.q4_surv_cnt.free();
        self.q4_l_max.free();
        self.q4_h_norms.free();
        self.q4_h_sc.free();
        self.i8_h_codes.free();
        self.i8_bounds.free();
        self.i8_scales.free();
        self.i8_codes.free();
        self.argmax_id.free();
        self.logits_f32.free();
        self.ffn_out.free();
        self.shared_y.free();
        self.shared_act.free();
        self.shared_u.free();
        self.shared_g.free();
        self.moe_routed_y.free();
        self.moe_dn_xsc.free();
        self.moe_dn_a8.free();
        self.moe_u_xsc.free();
        self.moe_u_a8.free();
        self.moe_g_xsc.free();
        self.moe_g_a8.free();
        self.moe_act.free();
        self.moe_members.free();
        self.moe_items.free();
        self.moe_wts.free();
        self.moe_pick.free();
        self.gate_logits.free();
        self.p10_gathered_sel.free();
        self.p10_gathered_kv.free();
        self.ix_sel.free();
        self.ix_scores.free();
        self.ix_w.free();
        self.ix_q.free();
        self.ix_kn.free();
        self.ix_k.free();
        self.comp_latn.free();
        self.comp_lat.free();
        self.comp_gate_f32.free();
        self.comp_kv_f32.free();
        self.aout.free();
        self.ob.free();
        self.attn_out.free();
        self.kvn.free();
        self.kv.free();
        self.q.free();
        self.qr.free();
        self.qa.free();
        self.hn.free();
        self.mix_f_comb.free();
        self.mix_f_post.free();
        self.mix_a_comb.free();
        self.mix_a_post.free();
        self.mix_a_pre.free();
        self.hc_part.free();
        self.x1.free();
        self.pres[1].free();
        self.pres[0].free();
        self.streams[1].free();
        self.streams[0].free();
        self.mall_sink.free();
        self.zero_image.free();
        self.vis_r2.free();
        self.vis_r1.free();
        self.cpos_r2.free();
        self.cpos_r1.free();
        self.pos_i32.free();
        self.token_ids.free();
        if (self.dspark_enabled) {
            self.dspark_top_idx.free();
            self.dspark_top_val.free();
            self.dspark_p_idx.free();
            self.dspark_p_val.free();
            self.dspark_draft_logits.free();
            self.dspark_dest_i32.free();
            self.dspark_hn.free();
            self.dspark_h.free();
            self.dspark_taps.free();
            for (0..3) |si| self.dspark_rings[si].free();
        }
        for (0..4) |i| {
            self.comp_carry_hist[i].free();
            self.comp_carries[i].free();
            self.ik_pools[i].free();
            self.comp_pools[i].free();
        }
        for (0..self.num_swa_rings) |i| {
            self.swa_rings[i].free();
        }
        self.rope_comp.free();
        self.rope_win.free();
        self.s.deinit();
    }

    pub fn resetKv(self: *Engine) void {
        for (0..4) |i| {
            self.comp_carries[i].zeroDevice() catch {};
            self.comp_carry_hist[i].zeroDevice() catch {};
        }
        for (0..self.num_swa_rings) |i| self.swa_rings[i].zeroDevice() catch {};
        if (self.dspark_enabled) {
            for (0..3) |si| self.dspark_rings[si].zeroDevice() catch {};
            self.dspark_run_first = 0;
            self.dspark_run_end = 0;
        }
    }

    fn syncTimer(self: *Engine, t0: *std.Io.Timestamp, acc: *u64) !void {
        if (!self.profile_stages) return;
        try self.s.synchronize();
        const now = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
        const dt: i96 = now.nanoseconds - t0.nanoseconds;
        if (dt > 0) acc.* += @intCast(dt);
        t0.* = now;
    }

    /// Runs one chunk of `tokens.len <= max_batch` tokens starting at `start_pos`.
    /// If `compute_logits` is true, computes final norm + `head.weight` on the last token of the chunk
    /// and returns its greedy argmax token ID.
    pub fn forwardChunk(self: *Engine, tokens: []const u32, start_pos: u32, compute_logits: bool) !u32 {
        var one: [1]u32 = .{0};
        try self.forwardChunkInternal(tokens, start_pos, if (compute_logits) &one else null, false, false, false);
        return one[0];
    }

    /// Runs one backbone chunk with optional DSpark tap capture (`capture_taps`), ratio-2 carry snapshot
    /// (`save_carry_hist`), and multi-row exact greedy verification (`all_rows_logits`: predicts for ALL R<=6 rows).
    pub fn forwardChunkInternal(
        self: *Engine,
        tokens: []const u32,
        start_pos: u32,
        out_preds: ?[]u32,
        all_rows_logits: bool,
        capture_taps: bool,
        save_carry_hist: bool,
    ) !void {
        const c = &self.w.cfg;
        const R: u32 = @intCast(tokens.len);
        if (R == 0 or R > self.max_batch) return error.InvalidBatch;
        if (start_pos + R > self.max_ctx) return error.ContextOverflow;

        const io = std.Io.Threaded.global_single_threaded.io();
        const t_start = std.Io.Clock.awake.now(io);
        var t_stage = t_start;

        // Stage token IDs & position metadata into coherent GTT MappedBufs (zero hipMemcpy!)
        const ids = self.token_ids.slice(u32);
        const pos = self.pos_i32.slice(i32);
        const cp1 = self.cpos_r1.slice(i32);
        const cp2 = self.cpos_r2.slice(i32);
        const v1 = self.vis_r1.slice(i32);
        const v2 = self.vis_r2.slice(i32);
        for (0..R) |r| {
            const p: u32 = start_pos + @as(u32, @intCast(r));
            ids[r] = tokens[r];
            pos[r] = @intCast(p);
            cp1[r] = @intCast(p);
            cp2[r] = if ((p + 1) % 2 == 0) @intCast(p - 1) else -1;
            v1[r] = @intCast(p + 1);
            v2[r] = @intCast((p + 1) / 2);
        }

        const end_pos: u32 = start_pos + R;
        const mall_policy = kern.MallPolicy.forContext(end_pos, 1);
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        const ix_w_scale: f32 = 1.0 / 64.0; // 2^-6 = softmax_scale * heads^-0.5 for D=128, H=32

        // 1. Embedding -> streams[0] [R, 4, H] + pres[0] [R, 4] = [1, 0, 0, 0]
        try self.k.embed(self.w.embed.dev, self.token_ids.dev, self.streams[0].dev, self.pres[0].dev, R, c.hidden, c.vocab, self.s);

        // P10 cross-layer gathered KV state for this chunk
        var p10_active: bool = false;
        var p10_ix_src: u32 = 0xFFFFFFFF;
        var p10_kv_src: u32 = 0xFFFFFFFF;
        var last_ncomp: u32 = 0;

        // 2. Transformer layers 0..num_layers-1
        for (self.w.layers, 0..) |*lw, li| {
            const l: u32 = lw.layer_id;
            const cur: usize = li & 1;
            const nxt: usize = 1 - cur;
            const ratio = lw.compress_ratio;
            const rope_dev = if (ratio > 0) self.rope_comp.dev else self.rope_win.dev;

            // Capture DSpark taps (4-stream hc_mean) BEFORE layers {37, 38, 39}
            if (capture_taps and self.dspark_enabled and l >= 37 and l <= 39) {
                try self.k.hcMean(self.streams[cur].dev, self.dspark_taps.dev, R, c.hidden, l - 37, 3 * c.hidden, self.s);
            }

            // --- mHC Attention Mix (Multi-WG 80-part across all 40 CUs!) + Pre-Collapse RMSNorm ---
            const nt_fp8 = self.use_nt_fp8 and mall_policy.use_nontemporal_cold and R <= 6;
            try self.k.hcMixFast(
                self.streams[cur].dev,
                lw.hc_attn_fn.dev,
                lw.hc_attn_scale.dev,
                lw.hc_attn_base.dev,
                self.hc_part.dev,
                self.mix_a_pre.dev,
                self.mix_a_post.dev,
                self.mix_a_comb.dev,
                R,
                4 * c.hidden,
                hc_mix_parts,
                c.hc_sinkhorn_iters,
                c.eps,
                c.hc_eps,
                c.hc_post_alpha,
                self.s,
            );
            try self.k.hcPreNorm(self.streams[cur].dev, self.pres[cur].dev, lw.attn_norm.dev, self.hn.dev, R, c.hidden, c.eps, self.s);
            try self.syncTimer(&t_stage, &self.timings.mhc_ns);

            // --- Attention Input Projections ---
            try self.k.fp8Linear(self.hn.dev, lw.wq_a.w.dev, lw.wq_a.s.dev, self.qa.dev, R, c.q_lora, c.hidden, lw.wq_a.stride, false, nt_fp8, self.s);
            try self.k.fp8Linear(self.hn.dev, lw.wkv.w.dev, lw.wkv.s.dev, self.kv.dev, R, c.head_dim, c.hidden, lw.wkv.stride, false, nt_fp8, self.s);
            try self.k.rmsnorm(self.qa.dev, lw.q_norm.dev, self.qr.dev, R, c.q_lora, c.eps, self.s);
            try self.k.rmsnorm(self.kv.dev, lw.kv_norm.dev, self.kvn.dev, R, c.head_dim, c.eps, self.s);
            try self.k.fp8Linear(self.qr.dev, lw.wq_b.w.dev, lw.wq_b.s.dev, self.q.dev, R, c.heads * c.head_dim, c.q_lora, lw.wq_b.stride, false, nt_fp8, self.s);
            try self.syncTimer(&t_stage, &self.timings.attn_proj_ns);

            // RoPE on q and kv + store into SWA ring (cap = swa_cap >= max(128, max_batch))
            try self.k.ropeInplace(self.q.dev, self.pos_i32.dev, rope_dev, R, c.heads, c.head_dim, self.max_ctx, self.s);
            try self.k.ropeInplace(self.kvn.dev, self.pos_i32.dev, rope_dev, R, 1, c.head_dim, self.max_ctx, self.s);
            try self.k.swaStore(self.kvn.dev, self.pos_i32.dev, self.swa_rings[li].dev, R, self.swa_cap, self.s);

            // --- KV Source Compressor & Index Key Store ---
            if (lw.is_kv_source) {
                const slot = kvSourceSlot(l).?;
                const cpos_dev = if (ratio == 2) self.cpos_r2.dev else self.cpos_r1.dev;
                if (ratio == 2) {
                    const cwkv = lw.comp_wkv.?;
                    const cwgate = lw.comp_wgate.?;
                    try self.k.bf16Linear(self.hn.dev, cwkv.buf.dev, self.comp_kv_f32.dev, R, c.head_dim, c.hidden, cwkv.stride, true, false, self.s);
                    try self.k.bf16Linear(self.hn.dev, cwgate.buf.dev, self.comp_gate_f32.dev, R, c.head_dim, c.hidden, cwgate.stride, true, false, self.s);
                    try self.k.compPool2(self.comp_kv_f32.dev, self.comp_gate_f32.dev, self.comp_carries[slot].dev, self.comp_carry_hist[slot].dev, self.pos_i32.dev, self.comp_lat.dev, R, c.head_dim, save_carry_hist and R <= q4_max_m, self.s);
                } else {
                    const cwkv = lw.comp_wkv.?;
                    try self.k.bf16Linear(self.hn.dev, cwkv.buf.dev, self.comp_lat.dev, R, c.head_dim, c.hidden, cwkv.stride, false, false, self.s);
                }
                try self.k.rmsnorm(self.comp_lat.dev, lw.comp_norm.?.dev, self.comp_latn.dev, R, c.head_dim, c.eps, self.s);
                const ix_wk = lw.ix_wk.?;
                try self.k.bf16Linear(self.comp_latn.dev, ix_wk.buf.dev, self.ix_k.dev, R, c.index_dim, c.head_dim, ix_wk.stride, false, false, self.s);
                try self.k.rmsnorm(self.ix_k.dev, lw.ix_k_norm.?.dev, self.ix_kn.dev, R, c.index_dim, c.eps, self.s);
                try self.k.ropeInplace(self.comp_latn.dev, cpos_dev, rope_dev, R, 1, c.head_dim, self.max_ctx, self.s);
                try self.k.ropeInplace(self.ix_kn.dev, cpos_dev, rope_dev, R, 1, c.index_dim, self.max_ctx, self.s);
                try self.k.compStore(self.comp_latn.dev, self.ix_kn.dev, self.pos_i32.dev, self.comp_pools[slot].dev, self.ik_pools[slot].dev, R, ratio, self.max_ctx, self.s);
            }

            // --- CSA2 Indexer Selection + P10 Cross-Layer Gathered KV Reuse ---
            var use_comp = false;
            var comp_ptr: u64 = self.swa_rings[li].dev;
            var sel_ptr: u64 = self.ix_sel.dev;
            var ncomp: u32 = 0;

            if (ratio > 0) {
                const kv_src_layer = c.kvSource(l).?;
                const ix_src_layer = c.indexSource(l).?;
                const kv_slot = kvSourceSlot(kv_src_layer).?;
                const num_keys: u32 = end_pos / ratio;
                const vis_dev = if (ratio == 2) self.vis_r2.dev else self.vis_r1.dev;

                if (lw.is_index_source) {
                    p10_active = false;
                    if (num_keys > 0) {
                        const ix_wqb = lw.ix_wq_b.?;
                        const ix_wp = lw.ix_weights_proj.?;
                        try self.k.fp8Linear(self.qr.dev, ix_wqb.w.dev, ix_wqb.s.dev, self.ix_q.dev, R, c.index_heads * c.index_dim, c.q_lora, ix_wqb.stride, false, false, self.s);
                        try self.k.bf16Linear(self.hn.dev, ix_wp.buf.dev, self.ix_w.dev, R, c.index_heads, c.hidden, ix_wp.stride, false, false, self.s);
                        try self.k.ropeInplace(self.ix_q.dev, self.pos_i32.dev, rope_dev, R, c.index_heads, c.index_dim, self.max_ctx, self.s);
                        try self.k.csa2IndexScore(self.ix_q.dev, self.ix_w.dev, self.ik_pools[kv_slot].dev, vis_dev, self.ix_scores.dev, R, num_keys, ix_w_scale, self.s);
                        try self.k.topk512(self.ix_scores.dev, vis_dev, self.ix_sel.dev, R, num_keys, self.s);
                        last_ncomp = @min(num_keys, 512);

                        // P10: gather sparse selected KV rows once per index group when num_keys > 512
                        if (num_keys > 512) {
                            try self.k.csa2GatherKv(self.comp_pools[kv_slot].dev, self.ix_sel.dev, self.p10_gathered_kv.dev, self.p10_gathered_sel.dev, R * 512, self.s);
                            p10_active = true;
                            p10_ix_src = ix_src_layer;
                            p10_kv_src = kv_src_layer;
                            self.timings.p10_gather_count += 1;
                        }
                    } else {
                        last_ncomp = 0;
                    }
                }

                if (last_ncomp > 0) {
                    use_comp = true;
                    ncomp = last_ncomp;
                    if (p10_active and p10_ix_src == ix_src_layer and p10_kv_src == kv_src_layer) {
                        comp_ptr = self.p10_gathered_kv.dev;
                        sel_ptr = self.p10_gathered_sel.dev;
                        if (!lw.is_index_source) self.timings.p10_reuse_count += 1;
                    } else {
                        comp_ptr = self.comp_pools[kv_slot].dev;
                        sel_ptr = self.ix_sel.dev;
                    }
                }
            }

            // --- Absorbed 64H x 512D MLA + CSA2 Sparse Attention (w/ Sink + Inverse RoPE) ---
            try self.k.csa2Attn(
                self.q.dev,
                self.swa_rings[li].dev,
                comp_ptr,
                sel_ptr,
                self.pos_i32.dev,
                lw.attn_sink.dev,
                rope_dev,
                self.attn_out.dev,
                R,
                c.heads,
                c.window,
                self.swa_cap - 1,
                use_comp,
                ncomp,
                attn_scale,
                self.s,
            );
            try self.syncTimer(&t_stage, &self.timings.csa2_ns);

            // --- Attention Output Projections (8-group block-diagonal wo_a -> wo_b) ---
            const k_g: u32 = (c.heads / c.o_groups) * c.head_dim; // 8 * 512 = 4096
            try self.k.fp8WoAGrp(self.attn_out.dev, lw.wo_a.w.dev, lw.wo_a.s.dev, self.ob.dev, R, c.o_groups, c.o_lora, k_g, lw.wo_a.stride, nt_fp8, self.s);
            try self.k.fp8Linear(self.ob.dev, lw.wo_b.w.dev, lw.wo_b.s.dev, self.aout.dev, R, c.hidden, c.o_groups * c.o_lora, lw.wo_b.stride, false, nt_fp8, self.s);
            try self.syncTimer(&t_stage, &self.timings.attn_proj_ns);

            // --- mHC Attention Post -> mHC FFN Mix (Multi-WG) + Pre-Collapse RMSNorm ---
            try self.k.hcPost(self.aout.dev, self.streams[cur].dev, self.mix_a_post.dev, self.mix_a_comb.dev, self.x1.dev, R, c.hidden, self.s);
            try self.k.hcMixFast(
                self.x1.dev,
                lw.hc_ffn_fn.dev,
                lw.hc_ffn_scale.dev,
                lw.hc_ffn_base.dev,
                self.hc_part.dev,
                self.pres[nxt].dev,
                self.mix_f_post.dev,
                self.mix_f_comb.dev,
                R,
                4 * c.hidden,
                hc_mix_parts,
                c.hc_sinkhorn_iters,
                c.eps,
                c.hc_eps,
                c.hc_post_alpha,
                self.s,
            );
            try self.k.hcPreNorm(self.x1.dev, self.mix_a_pre.dev, lw.ffn_norm.dev, self.hn.dev, R, c.hidden, c.eps, self.s);
            try self.syncTimer(&t_stage, &self.timings.mhc_ns);

            // --- MoE Shared Expert (FP8; fused w1+w3+SwiGLU for decode/verify M<=6!) ---
            if (R <= 6) {
                try self.k.fp8SharedSwiglu(
                    self.hn.dev,
                    lw.shared_w1.w.dev,
                    lw.shared_w1.s.dev,
                    lw.shared_w3.w.dev,
                    lw.shared_w3.s.dev,
                    self.shared_act.dev,
                    R,
                    c.expert_width,
                    c.hidden,
                    lw.shared_w1.stride,
                    c.swiglu_limit,
                    nt_fp8,
                    self.s,
                );
            } else {
                try self.k.fp8Linear(self.hn.dev, lw.shared_w1.w.dev, lw.shared_w1.s.dev, self.shared_g.dev, R, c.expert_width, c.hidden, lw.shared_w1.stride, false, false, self.s);
                try self.k.fp8Linear(self.hn.dev, lw.shared_w3.w.dev, lw.shared_w3.s.dev, self.shared_u.dev, R, c.expert_width, c.hidden, lw.shared_w3.stride, false, false, self.s);
                try self.k.swigluBf16(self.shared_g.dev, self.shared_u.dev, self.shared_act.dev, R * c.expert_width, c.swiglu_limit, self.s);
            }
            try self.k.fp8Linear(self.shared_act.dev, lw.shared_w2.w.dev, lw.shared_w2.s.dev, self.shared_y.dev, R, c.hidden, c.expert_width, lw.shared_w2.stride, false, nt_fp8, self.s);
            try self.syncTimer(&t_stage, &self.timings.shared_moe_ns);

            // --- MoE Router + TFQ6 A8 Routed Experts + Weighted Combine ---
            try self.k.bf16Linear(self.hn.dev, lw.gate_w.buf.dev, self.gate_logits.dev, R, c.experts, c.hidden, lw.gate_w.stride, true, false, self.s);
            try self.k.routeBackbone(self.gate_logits.dev, lw.gate_bias.dev, lw.gate_bias.dev, self.zero_image.dev, self.moe_pick.dev, self.moe_wts.dev, R, c.topk, c.routed_scale, c.eps, self.s);
            const max_items: u32 = @intCast(@min(@as(usize, R) * c.topk, c.experts));
            try self.k.moePlan(self.moe_pick.dev, self.moe_items.dev, self.moe_members.dev, R, c.topk, c.experts, max_items, self.s);
            if (R >= 32 and self.use_tfq6_wmma) {
                try self.k.tfq6FusedWmma(
                    lw.routed_tfq6.words.dev,
                    lw.routed_tfq6.scales.dev,
                    lw.routed_tfq6.su_sv.dev,
                    lw.routed_tfq6.metas.dev,
                    self.hn.dev,
                    self.moe_items.dev,
                    self.moe_members.dev,
                    self.moe_g_a8.dev,
                    self.moe_g_xsc.dev,
                    self.moe_u_a8.dev,
                    self.moe_u_xsc.dev,
                    self.moe_dn_a8.dev,
                    self.moe_dn_xsc.dev,
                    self.moe_routed_y.dev,
                    c.hidden,
                    c.expert_width,
                    c.experts,
                    max_items,
                    c.topk,
                    c.hidden,
                    c.swiglu_limit,
                    self.s,
                );
            } else {
                const tfq_mode: kern.Tfq6Mode = if (R <= 6) .a8 else if (R >= 16 and self.use_tfq6_wmma) .wmma else .bm8;
                try self.k.tfq6GuA8(
                    lw.routed_tfq6.words.dev,
                    lw.routed_tfq6.scales.dev,
                    lw.routed_tfq6.su_sv.dev,
                    lw.routed_tfq6.metas.dev,
                    self.hn.dev,
                    self.moe_items.dev,
                    self.moe_members.dev,
                    self.moe_act.dev,
                    c.hidden,
                    c.expert_width,
                    c.experts,
                    max_items,
                    c.topk,
                    c.hidden,
                    c.swiglu_limit,
                    tfq_mode,
                    self.s,
                );
                try self.k.tfq6DownA8(
                    lw.routed_tfq6.words.dev,
                    lw.routed_tfq6.scales.dev,
                    lw.routed_tfq6.su_sv.dev,
                    lw.routed_tfq6.metas.dev,
                    self.moe_act.dev,
                    self.moe_items.dev,
                    self.moe_members.dev,
                    self.moe_routed_y.dev,
                    c.hidden,
                    c.expert_width,
                    c.experts,
                    max_items,
                    tfq_mode,
                    self.s,
                );
            }
            try self.k.moeCombine(self.moe_routed_y.dev, self.moe_wts.dev, self.shared_y.dev, self.ffn_out.dev, R, c.hidden, c.topk, self.s);
            try self.syncTimer(&t_stage, &self.timings.routed_moe_ns);

            // --- mHC FFN Post ---
            try self.k.hcPost(self.ffn_out.dev, self.x1.dev, self.mix_f_post.dev, self.mix_f_comb.dev, self.streams[nxt].dev, R, c.hidden, self.s);
            try self.syncTimer(&t_stage, &self.timings.mhc_ns);
        }

        if (out_preds) |preds| {
            const final_idx: usize = self.w.layers.len & 1;
            if (all_rows_logits) {
                try self.k.hcPreNorm(self.streams[final_idx].dev, self.pres[final_idx].dev, self.w.final_norm.dev, self.hn.dev, R, c.hidden, c.eps, self.s);
                try self.greedyHeadBatch(R, preds, mall_policy.use_nontemporal_cold);
            } else {
                const last_row: usize = R - 1;
                const last_stream_dev = self.streams[final_idx].dev + last_row * 4 * c.hidden * 2;
                const last_pre_dev = self.pres[final_idx].dev + last_row * 4 * 4;
                try self.k.hcPreNorm(last_stream_dev, last_pre_dev, self.w.final_norm.dev, self.hn.dev, 1, c.hidden, c.eps, self.s);
                preds[0] = try self.greedyHeadSingle(mall_policy.use_nontemporal_cold);
            }
            try self.syncTimer(&t_stage, &self.timings.lm_head_ns);
        } else {
            try self.s.synchronize();
        }

        const t_end = std.Io.Clock.awake.now(io);
        const tot_dt: i96 = t_end.nanoseconds - t_start.nanoseconds;
        if (tot_dt > 0) self.timings.total_ns += @intCast(tot_dt);
        self.timings.steps += 1;
    }

    /// Restores exact ratio-2 KV compressor carry state after accepting `committed` rows (`1..5`) of an `M=6` verify.
    fn rollbackCarry(self: *Engine, committed: u32) !void {
        if (committed == 0 or committed > q4_max_m) return;
        const c = &self.w.cfg;
        const bytes: usize = 4 * @as(usize, c.head_dim) * 4;
        const src_off: usize = @as(usize, committed - 1) * bytes;
        for (0..4) |slot| {
            try hip.runtime.check(self.r.api.hipMemcpyDtoDAsync(
                @ptrFromInt(self.comp_carries[slot].dev),
                @ptrFromInt(self.comp_carry_hist[slot].dev + src_off),
                bytes,
                self.s.handle,
            ));
        }
    }

    /// Ingests `count` newly committed backbone rows from `self.dspark_taps[0..count]` at `start_pos`
    /// into DSpark's 3 MTP stage rings (keeps at most the last `c.window = 128` rows).
    pub fn dsparkIngest(self: *Engine, start_pos: u32, count: u32) !void {
        const ds = &(self.w.dspark orelse return error.NoDspark);
        if (count == 0) return;
        const c = &self.w.cfg;
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Clock.awake.now(io);

        const skip: u32 = if (count > c.window) (count - c.window) else 0;
        const n: u32 = count - skip;
        const p0: u32 = start_pos + skip;
        const taps_dev = self.dspark_taps.dev + @as(usize, skip) * 3 * c.hidden * 2;

        const pos_s = self.pos_i32.slice(i32);
        const dst_s = self.dspark_dest_i32.slice(i32);
        for (0..n) |i| {
            const p: u32 = p0 + @as(u32, @intCast(i));
            pos_s[i] = @intCast(p);
            dst_s[i] = @intCast(p & (c.window - 1));
        }

        try self.k.fp8Linear(taps_dev, ds.main_proj.w.dev, ds.main_proj.s.dev, self.dspark_h.dev, n, c.hidden, 3 * c.hidden, ds.main_proj.stride, false, false, self.s);
        try self.k.rmsnorm(self.dspark_h.dev, ds.main_norm.dev, self.dspark_hn.dev, n, c.hidden, c.eps, self.s);
        for (0..3) |si| {
            const sw = &ds.stages[si];
            try self.k.fp8Linear(self.dspark_hn.dev, sw.wkv.w.dev, sw.wkv.s.dev, self.kv.dev, n, c.head_dim, c.hidden, sw.wkv.stride, false, false, self.s);
            try self.k.rmsnorm(self.kv.dev, sw.kv_norm.dev, self.kvn.dev, n, c.head_dim, c.eps, self.s);
            try self.k.ropeInplace(self.kvn.dev, self.pos_i32.dev, self.rope_win.dev, n, 1, c.head_dim, self.max_ctx, self.s);
            try self.k.dsparkRingStore(self.kvn.dev, self.dspark_dest_i32.dev, self.dspark_rings[si].dev, n, self.s);
        }
        try self.s.synchronize();

        if (start_pos > self.dspark_run_end or start_pos < self.dspark_run_first) {
            self.dspark_run_first = start_pos;
        }
        self.dspark_run_end = start_pos + count;

        const dt = std.Io.Clock.awake.now(io).nanoseconds - t0.nanoseconds;
        if (dt > 0) self.timings.dspark_ingest_ns += @intCast(dt);
    }

    /// Runs the 3-stage DSpark drafter (`mtp.0..2` + I8_HEAD top-64 + Markov chain) to propose `B` tokens
    /// (`1 <= B <= 5`) starting at `start_pos + 1` given pending `anchor` at `start_pos`.
    pub fn dsparkDraft(self: *Engine, anchor: u32, start_pos: u32, out_drafts: []u32) !void {
        const ds = &(self.w.dspark orelse return error.NoDspark);
        const c = &self.w.cfg;
        const B: u32 = @intCast(@min(out_drafts.len, dspark_block_len));
        if (B == 0) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Clock.awake.now(io);

        // Context window [first .. start_pos) from ingested DSpark rings
        const hi: u32 = @min(start_pos, self.dspark_run_end);
        const lo_win: u32 = if (start_pos > c.window) (start_pos - c.window) else 0;
        const lo_end: u32 = if (self.dspark_run_end > c.window) (self.dspark_run_end - c.window) else 0;
        const first: u32 = @max(self.dspark_run_first, @max(lo_win, lo_end));
        const ctx_count: u32 = if (hi > first) (hi - first) else 0;
        const first_mod: u32 = first & (c.window - 1);

        // Stage block tokens [anchor, noise, noise, noise, noise] at start_pos .. start_pos + 4
        const ids = self.token_ids.slice(u32);
        const pos_s = self.pos_i32.slice(i32);
        const dst_s = self.dspark_dest_i32.slice(i32);
        for (0..B) |i| {
            ids[i] = if (i == 0) anchor else c.dspark_noise_token;
            pos_s[i] = @intCast(start_pos + @as(u32, @intCast(i)));
            dst_s[i] = @intCast(c.window + @as(u32, @intCast(i)));
        }

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        try self.k.embed(self.w.embed.dev, self.token_ids.dev, self.streams[0].dev, self.pres[0].dev, B, c.hidden, c.vocab, self.s);

        for (0..3) |si| {
            const sw = &ds.stages[si];
            const cur: usize = si & 1;
            const nxt: usize = 1 - cur;

            // mHC Attention Mix + PreNorm
            try self.k.hcMixFast(self.streams[cur].dev, sw.hc_attn_fn.dev, sw.hc_attn_scale.dev, sw.hc_attn_base.dev, self.hc_part.dev, self.mix_a_pre.dev, self.mix_a_post.dev, self.mix_a_comb.dev, B, 4 * c.hidden, hc_mix_parts, c.hc_sinkhorn_iters, c.eps, c.hc_eps, c.hc_post_alpha, self.s);
            try self.k.hcPreNorm(self.streams[cur].dev, self.pres[cur].dev, sw.attn_norm.dev, self.hn.dev, B, c.hidden, c.eps, self.s);

            // Attention Q + block K -> store block keys into dspark_rings[si][128..132]
            try self.k.fp8Linear(self.hn.dev, sw.wq_a.w.dev, sw.wq_a.s.dev, self.qa.dev, B, c.q_lora, c.hidden, sw.wq_a.stride, false, false, self.s);
            try self.k.fp8Linear(self.hn.dev, sw.wkv.w.dev, sw.wkv.s.dev, self.kv.dev, B, c.head_dim, c.hidden, sw.wkv.stride, false, false, self.s);
            try self.k.rmsnorm(self.qa.dev, sw.q_norm.dev, self.qr.dev, B, c.q_lora, c.eps, self.s);
            try self.k.rmsnorm(self.kv.dev, sw.kv_norm.dev, self.kvn.dev, B, c.head_dim, c.eps, self.s);
            try self.k.fp8Linear(self.qr.dev, sw.wq_b.w.dev, sw.wq_b.s.dev, self.q.dev, B, c.heads * c.head_dim, c.q_lora, sw.wq_b.stride, false, false, self.s);
            try self.k.ropeInplace(self.q.dev, self.pos_i32.dev, self.rope_win.dev, B, c.heads, c.head_dim, self.max_ctx, self.s);
            try self.k.ropeInplace(self.kvn.dev, self.pos_i32.dev, self.rope_win.dev, B, 1, c.head_dim, self.max_ctx, self.s);
            try self.k.dsparkRingStore(self.kvn.dev, self.dspark_dest_i32.dev, self.dspark_rings[si].dev, B, self.s);

            // Bidirectional DSpark block attention
            try self.k.dsparkAttn(self.q.dev, self.dspark_rings[si].dev, sw.attn_sink.dev, self.rope_win.dev, self.attn_out.dev, B, c.heads, c.window, first_mod, ctx_count, start_pos, attn_scale, self.s);

            // Attention Output projections + mHC Post
            const k_g: u32 = (c.heads / c.o_groups) * c.head_dim;
            try self.k.fp8WoAGrp(self.attn_out.dev, sw.wo_a.w.dev, sw.wo_a.s.dev, self.ob.dev, B, c.o_groups, c.o_lora, k_g, sw.wo_a.stride, false, self.s);
            try self.k.fp8Linear(self.ob.dev, sw.wo_b.w.dev, sw.wo_b.s.dev, self.aout.dev, B, c.hidden, c.o_groups * c.o_lora, sw.wo_b.stride, false, false, self.s);
            try self.k.hcPost(self.aout.dev, self.streams[cur].dev, self.mix_a_post.dev, self.mix_a_comb.dev, self.x1.dev, B, c.hidden, self.s);

            // mHC FFN Mix + PreNorm
            try self.k.hcMixFast(self.x1.dev, sw.hc_ffn_fn.dev, sw.hc_ffn_scale.dev, sw.hc_ffn_base.dev, self.hc_part.dev, self.pres[nxt].dev, self.mix_f_post.dev, self.mix_f_comb.dev, B, 4 * c.hidden, hc_mix_parts, c.hc_sinkhorn_iters, c.eps, c.hc_eps, c.hc_post_alpha, self.s);
            try self.k.hcPreNorm(self.x1.dev, self.mix_a_pre.dev, sw.ffn_norm.dev, self.hn.dev, B, c.hidden, c.eps, self.s);

            // Shared expert (FP8)
            try self.k.fp8SharedSwiglu(self.hn.dev, sw.shared_w1.w.dev, sw.shared_w1.s.dev, sw.shared_w3.w.dev, sw.shared_w3.s.dev, self.shared_act.dev, B, c.expert_width, c.hidden, sw.shared_w1.stride, c.swiglu_limit, false, self.s);
            try self.k.fp8Linear(self.shared_act.dev, sw.shared_w2.w.dev, sw.shared_w2.s.dev, self.shared_y.dev, B, c.hidden, c.expert_width, sw.shared_w2.stride, false, false, self.s);

            // Drafter MoE Router (128 experts, topk=3) + OCP MXFP4 routed experts + combine + mHC Post
            try self.k.bf16Linear(self.hn.dev, sw.gate_w.buf.dev, self.gate_logits.dev, B, c.dspark_experts, c.hidden, sw.gate_w.stride, true, false, self.s);
            try self.k.routeDrafter(self.gate_logits.dev, sw.gate_bias.dev, sw.gate_bias.dev, self.zero_image.dev, self.moe_pick.dev, self.moe_wts.dev, B, c.dspark_topk, c.routed_scale, c.eps, self.s);
            try self.k.mxfp4MoeGu(self.hn.dev, sw.experts.w1_codes.dev, sw.experts.w1_scales.dev, sw.experts.w3_codes.dev, sw.experts.w3_scales.dev, self.moe_pick.dev, self.moe_act.dev, B, c.dspark_topk, c.expert_width, c.hidden, c.dspark_experts, c.swiglu_limit, self.s);
            try self.k.mxfp4MoeDown(self.moe_act.dev, sw.experts.w2_codes.dev, sw.experts.w2_scales.dev, self.moe_pick.dev, self.moe_routed_y.dev, B, c.dspark_topk, c.hidden, c.expert_width, c.dspark_experts, self.s);
            try self.k.moeCombine(self.moe_routed_y.dev, self.moe_wts.dev, self.shared_y.dev, self.ffn_out.dev, B, c.hidden, c.dspark_topk, self.s);
            try self.k.hcPost(self.ffn_out.dev, self.x1.dev, self.mix_f_post.dev, self.mix_f_comb.dev, self.streams[nxt].dev, B, c.hidden, self.s);
        }

        // Final norm -> 1-pass I8_HEAD draft logits [B, V] -> GPU top-64 candidates!
        const last_idx: usize = 3 & 1;
        try self.k.hcPreNorm(self.streams[last_idx].dev, self.pres[last_idx].dev, ds.final_norm.dev, self.hn.dev, B, c.hidden, c.eps, self.s);
        try self.k.i8HeadPrep(self.hn.dev, self.i8_h_codes.dev, self.q4_h_sc.dev, self.q4_h_norms.dev, self.q4_l_max.dev, self.q4_surv_cnt.dev, B, c.hidden, self.s);
        try self.k.i8HeadLogitsM(self.i8_codes.dev, self.i8_scales.dev, self.i8_h_codes.dev, self.q4_h_sc.dev, self.dspark_draft_logits.dev, B, c.vocab, c.hidden, self.s);
        try self.k.topk64F32(self.dspark_draft_logits.dev, self.dspark_p_val.dev, self.dspark_p_idx.dev, self.dspark_top_val.dev, self.dspark_top_idx.dev, B, c.vocab, self.s);
        try self.s.synchronize();

        // Exact 5-step greedy Markov chain on top-64 candidates (host Zen 5: < 50 us!)
        const rank: usize = c.dspark_markov_rank;
        const top_v = self.dspark_top_val.slice(f32);
        const top_i = self.dspark_top_idx.slice(i32);
        var prev: u32 = anchor;
        for (0..B) |row| {
            const emb = ds.markov_embed[@as(usize, prev) * rank ..][0..rank];
            var best_z: f32 = -std.math.inf(f32);
            var best_id: u32 = prev;
            for (0..dspark_candidates) |ci| {
                const cid = top_i[row * dspark_candidates + ci];
                if (cid < 0) continue;
                const uid: u32 = @intCast(cid);
                const hw = ds.markov_head[@as(usize, uid) * rank ..][0..rank];
                var bias: f32 = 0.0;
                for (0..rank) |r_idx| {
                    bias += bf16ToF32(emb[r_idx]) * bf16ToF32(hw[r_idx]);
                }
                const z = top_v[row * dspark_candidates + ci] + bias;
                if (z > best_z or (z == best_z and uid < best_id)) {
                    best_z = z;
                    best_id = uid;
                }
            }
            out_drafts[row] = best_id;
            prev = best_id;
        }

        const dt = std.Io.Clock.awake.now(io).nanoseconds - t0.nanoseconds;
        if (dt > 0) self.timings.dspark_draft_ns += @intCast(dt);
    }

    /// Runs full lossless T=0 DSpark speculative generation (prefill + draft/verify loop).
    /// Returns exact greedy token sequence identical to raw single-token decode!
    pub fn generateDspark(self: *Engine, gpa: std.mem.Allocator, prompt_ids: []const u32, max_tokens: u32) !struct { tokens: []u32, pf_ms: f64, dec_ms: f64 } {
        const io = std.Io.Threaded.global_single_threaded.io();
        const c = &self.w.cfg;
        self.resetKv();
        self.timings = .{};

        // 1. Prefill prompt + ingest backbone taps into DSpark rings
        const t_pf0 = std.Io.Clock.awake.now(io);
        var pos: u32 = 0;
        var anchor: u32 = 0;
        while (pos < prompt_ids.len) {
            const chunk: u32 = @intCast(@min(@as(usize, self.max_batch), prompt_ids.len - pos));
            const is_last = (pos + chunk == prompt_ids.len);
            var one: [1]u32 = .{0};
            try self.forwardChunkInternal(prompt_ids[pos .. pos + chunk], pos, if (is_last) &one else null, false, true, false);
            try self.dsparkIngest(pos, chunk);
            if (is_last) anchor = one[0];
            pos += chunk;
        }
        const pf_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t_pf0.nanoseconds)) / 1e6;

        // 2. Speculative decode loop (draft 5 -> verify M=6 -> lossless T=0 accept + rollback!)
        var gen = try std.ArrayList(u32).initCapacity(gpa, max_tokens);
        errdefer gen.deinit(gpa);
        self.timings = .{};
        const t_dec0 = std.Io.Clock.awake.now(io);

        const blk: u32 = @max(1, @min(self.dspark_block, dspark_block_len));
        while (gen.items.len < max_tokens) {
            try gen.append(gpa, anchor);
            if (anchor == c.eos or gen.items.len >= max_tokens) break;
            if (pos + blk + 1 > self.max_ctx) {
                // Near context limit: fall back cleanly to 1-token step
                const one_in = [_]u32{anchor};
                anchor = try self.forwardChunk(&one_in, pos, true);
                pos += 1;
                continue;
            }

            var drafts_buf: [dspark_block_len]u32 = undefined;
            const drafts = drafts_buf[0..blk];
            try self.dsparkDraft(anchor, pos, drafts);

            var verify_buf: [dspark_block_len + 1]u32 = undefined;
            verify_buf[0] = anchor;
            @memcpy(verify_buf[1 .. 1 + blk], drafts);
            const verify_toks = verify_buf[0 .. 1 + blk];
            var preds_buf: [dspark_block_len + 1]u32 = undefined;
            const preds = preds_buf[0 .. 1 + blk];
            const t_v0 = std.Io.Clock.awake.now(io);
            try self.forwardChunkInternal(verify_toks, pos, preds, true, true, true);
            const v_dt = std.Io.Clock.awake.now(io).nanoseconds - t_v0.nanoseconds;
            if (v_dt > 0) self.timings.dspark_verify_ns += @intCast(v_dt);

            var acc_drafts: u32 = 0;
            while (acc_drafts < blk and preds[acc_drafts] == drafts[acc_drafts]) : (acc_drafts += 1) {}

            self.timings.dspark_rounds += 1;
            self.timings.dspark_proposed += blk;
            self.timings.dspark_accepted += acc_drafts;

            var hit_stop = false;
            var emitted_drafts: u32 = 0;
            while (emitted_drafts < acc_drafts and gen.items.len < max_tokens) : (emitted_drafts += 1) {
                const dt = drafts[emitted_drafts];
                try gen.append(gpa, dt);
                if (dt == c.eos) {
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop or gen.items.len >= max_tokens) break;

            const committed: u32 = 1 + acc_drafts;
            if (committed < blk + 1) {
                try self.rollbackCarry(committed);
            }
            try self.dsparkIngest(pos, committed);
            pos += committed;
            anchor = preds[acc_drafts];
        }

        const dec_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t_dec0.nanoseconds)) / 1e6;
        return .{ .tokens = try gen.toOwnedSlice(gpa), .pf_ms = pf_ms, .dec_ms = dec_ms };
    }

    /// Exact greedy argmax over `self.hn [0..M)` (`M <= 6`) using certified 0.0000 KLD Q4_HEAD shortlist
    /// with fail-closed exact BF16 fallback if any row overflows `q4_max_surv`.
    pub fn greedyHeadBatch(self: *Engine, m: u32, out_ids: []u32, nontemporal: bool) !void {
        const c = &self.w.cfg;
        if (m == 0 or m > q4_max_m or out_ids.len < m) return error.InvalidBatch;

        if (self.use_q4_head) {
            try self.k.i8HeadPrep(self.hn.dev, self.i8_h_codes.dev, self.q4_h_sc.dev, self.q4_h_norms.dev, self.q4_l_max.dev, self.q4_surv_cnt.dev, m, c.hidden, self.s);
            try self.k.i8HeadScreen(self.i8_codes.dev, self.i8_scales.dev, self.i8_bounds.dev, self.i8_h_codes.dev, self.q4_h_sc.dev, self.q4_h_norms.dev, self.q4_s_hi.dev, self.q4_l_max.dev, m, c.vocab, c.hidden, nontemporal, self.s);
            try self.k.q4HeadCollect(self.q4_s_hi.dev, self.q4_l_max.dev, self.q4_surv_idx.dev, self.q4_surv_cnt.dev, m, c.vocab, q4_max_surv, self.s);
            try self.k.q4HeadRescore(self.hn.dev, self.w.head.buf.dev, self.q4_surv_idx.dev, self.q4_surv_cnt.dev, self.q4_surv_val.dev, m, c.hidden, self.w.head.stride, q4_max_surv, self.s);
            try self.k.q4HeadPick(self.q4_surv_idx.dev, self.q4_surv_val.dev, self.q4_surv_cnt.dev, self.argmax_id.dev, m, q4_max_surv, self.s);
            try self.s.synchronize();

            const cnts = self.q4_surv_cnt.slice(u32);
            const ids = self.argmax_id.slice(u32);
            var q4_ids: [q4_max_m]u32 = undefined;
            @memcpy(q4_ids[0..m], ids[0..m]);
            for (0..m) |rm| {
                const cnt = cnts[rm];
                self.timings.q4_steps += 1;
                if (cnt > 0 and cnt <= q4_max_surv) {
                    self.timings.q4_surv_total += cnt;
                    out_ids[rm] = q4_ids[rm];
                } else {
                    // Fail-closed exact BF16 fallback -> 0.0000 KLD strictly preserved!
                    self.timings.q4_fallbacks += 1;
                    const x_dev = self.hn.dev + rm * c.hidden * 2;
                    try self.k.bf16Gemv(x_dev, self.w.head.buf.dev, self.logits_f32.dev, 1, c.vocab, c.hidden, self.w.head.stride, true, nontemporal, self.s);
                    try self.k.argmaxF32(self.logits_f32.dev, self.argmax_id.dev, 1, c.vocab, self.s);
                    try self.s.synchronize();
                    out_ids[rm] = ids[0];
                }
            }
            return;
        }

        for (0..m) |rm| {
            const x_dev = self.hn.dev + rm * c.hidden * 2;
            try self.k.bf16Gemv(x_dev, self.w.head.buf.dev, self.logits_f32.dev, 1, c.vocab, c.hidden, self.w.head.stride, true, nontemporal, self.s);
            try self.k.argmaxF32(self.logits_f32.dev, self.argmax_id.dev, 1, c.vocab, self.s);
            try self.s.synchronize();
            out_ids[rm] = self.argmax_id.slice(u32)[0];
        }
    }

    fn greedyHeadSingle(self: *Engine, nontemporal: bool) !u32 {
        var one: [1]u32 = .{0};
        try self.greedyHeadBatch(1, &one, nontemporal);
        return one[0];
    }
};

// =========================================================================
// Live GPU vs CPU FP32 Reference Parity Self-Test Suite (Runs on gfx1151)
// =========================================================================

fn e4m3Ref(b: u8) f32 {
    const mag: u32 = b & 0x7F;
    if (mag == 0x7F) return 0.0;
    const e: u32 = (mag >> 3) & 0xF;
    const m: u32 = mag & 0x7;
    const val: f32 = if (e == 0)
        @as(f32, @floatFromInt(m)) / 512.0
    else
        (1.0 + @as(f32, @floatFromInt(m)) / 8.0) * std.math.scalbn(@as(f32, 1.0), @as(i32, @intCast(e)) - 7);
    return if ((b & 0x80) != 0) -val else val;
}

fn ue8m0Ref(c: u8) f32 {
    if (c == 0) return @bitCast(@as(u32, 0x00400000));
    if (c == 255) return @bitCast(@as(u32, 0x7FC00000));
    return @bitCast(@as(u32, c) << 23);
}

fn e2m1Ref(q: u8) f32 {
    const lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    return lut[q & 0xF];
}

pub fn runParitySelfTest(r: *const Runtime, k: *const Kernels) !void {
    var s = try Stream.init(r);
    defer s.deinit();
    var prng = std.Random.DefaultPrng.init(0xD541_1214);
    const rng = prng.random();

    std.debug.print("\n=== DeepSeek-V4.1-Flash-1214 HIP E2E Kernel Parity Suite (vs CPU FP32 Ref) ===\n", .{});

    // 1. Blockwise FP8 (E4M3 + UE8M0 32x32) GEMV & WMMA Prefill GEMM
    {
        const M: u32 = 68;
        const N: u32 = 128;
        const K: u32 = 512;
        var x = try MappedBuf.alloc(r, M * K * 2);
        defer x.free();
        var w = try MappedBuf.alloc(r, N * K);
        defer w.free();
        var sc = try MappedBuf.alloc(r, (N / 32) * (K / 32));
        defer sc.free();
        var y_gemv = try MappedBuf.alloc(r, M * N * 4);
        defer y_gemv.free();
        var y_wmma = try MappedBuf.alloc(r, M * N * 4);
        defer y_wmma.free();

        for (x.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 1.5);
        for (w.bytes()) |*b| {
            var byte = rng.int(u8);
            if ((byte & 0x7F) == 0x7F) byte = 0x38;
            b.* = byte;
        }
        for (sc.bytes()) |*b| b.* = 124 + rng.uintLessThan(u8, 6); // 2^-3 .. 2^+2

        try k.fp8Gemv(x.dev, w.dev, sc.dev, y_gemv.dev, M, N, K, K, true, false, s);
        try k.fp8WmmaGemm(x.dev, w.dev, sc.dev, y_wmma.dev, M, N, K, K, true, s);
        try s.synchronize();

        var max_gemv_err: f64 = 0.0;
        var max_wmma_err: f64 = 0.0;
        const xs = x.slice(u16);
        const wb = w.bytes();
        const sb = sc.bytes();
        const yg = y_gemv.slice(f32);
        const yw = y_wmma.slice(f32);
        for (0..M) |m| {
            for (0..N) |n| {
                var ref: f64 = 0.0;
                for (0..K) |kk| {
                    const wf = @as(f64, e4m3Ref(wb[n * K + kk])) * @as(f64, ue8m0Ref(sb[(n / 32) * (K / 32) + (kk / 32)]));
                    ref += @as(f64, bf16ToF32(xs[m * K + kk])) * wf;
                }
                const eg = @abs(@as(f64, yg[m * N + n]) - ref);
                const ew = @abs(@as(f64, yw[m * N + n]) - ref);
                if (eg > max_gemv_err) max_gemv_err = eg;
                if (ew > max_wmma_err) max_wmma_err = ew;
            }
        }
        std.debug.print("  [1] FP8 32x32 GEMV (M=68,N=128,K=512): max_abs={e:.3} ({s})\n", .{ max_gemv_err, if (max_gemv_err < 1e-2) "PASS" else "FAIL" });
        std.debug.print("  [2] FP8 32x32 WMMA (M=68,N=128,K=512): max_abs={e:.3} ({s})\n", .{ max_wmma_err, if (max_wmma_err < 0.25) "PASS" else "FAIL" });
        if (max_gemv_err >= 1e-2 or max_wmma_err >= 0.25) return error.ParityFailed;
    }

    // 2. Block-Diagonal 8-Group FP8 wo_a
    {
        const M: u32 = 2;
        const G: u32 = 8;
        const Ng: u32 = 64;
        const Kg: u32 = 128;
        var x = try MappedBuf.alloc(r, M * G * Kg * 2);
        defer x.free();
        var w = try MappedBuf.alloc(r, G * Ng * Kg);
        defer w.free();
        var sc = try MappedBuf.alloc(r, (G * Ng / 32) * (Kg / 32));
        defer sc.free();
        var y = try MappedBuf.alloc(r, M * G * Ng * 2);
        defer y.free();
        for (x.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 1.0);
        for (w.bytes()) |*b| b.* = 0x30 + rng.uintLessThan(u8, 16);
        for (sc.bytes()) |*b| b.* = 126 + rng.uintLessThan(u8, 3);
        try k.fp8WoAGrp(x.dev, w.dev, sc.dev, y.dev, M, G, Ng, Kg, Kg, false, s);
        try s.synchronize();
        var max_err: f64 = 0.0;
        for (0..M) |m| for (0..G) |g| for (0..Ng) |n| {
            var ref: f64 = 0.0;
            const ng = g * Ng + n;
            for (0..Kg) |kk| {
                const xv = bf16ToF32(x.slice(u16)[m * G * Kg + g * Kg + kk]);
                const wv = e4m3Ref(w.bytes()[ng * Kg + kk]) * ue8m0Ref(sc.bytes()[(ng / 32) * (Kg / 32) + (kk / 32)]);
                ref += @as(f64, xv) * @as(f64, wv);
            }
            const got = bf16ToF32(y.slice(u16)[m * G * Ng + ng]);
            const err = @abs(@as(f64, got) - @as(f64, bf16ToF32(f32ToBf16Rn(@floatCast(ref)))));
            if (err > max_err) max_err = err;
        };
        std.debug.print("  [3] FP8 8-Group wo_a: max_abs={e:.3} ({s})\n", .{ max_err, if (max_err < 5e-2) "PASS" else "FAIL" });
        if (max_err >= 5e-2) return error.ParityFailed;
    }

    // 3. Channel-Safe BF16 GEMV (+64 pad vs unpadded 0-ULP bitwise exact!) & BF16 WMMA
    {
        const M: u32 = 68;
        const N: u32 = 64;
        const K: u32 = 5120;
        const stride = kern.channelSafeStrideBf16(K, 64);
        var x = try MappedBuf.alloc(r, M * K * 2);
        defer x.free();
        var w_unpad = try MappedBuf.alloc(r, N * K * 2);
        defer w_unpad.free();
        for (x.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 0.5);
        for (w_unpad.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 0.5);
        var w_pad = try MappedBuf.fromBf16Padded(r, w_unpad.bytes(), N, K, stride);
        defer w_pad.free();
        var y0 = try MappedBuf.alloc(r, M * N * 4);
        defer y0.free();
        var y1 = try MappedBuf.alloc(r, M * N * 4);
        defer y1.free();
        var yw = try MappedBuf.alloc(r, M * N * 4);
        defer yw.free();
        try k.bf16Gemv(x.dev, w_unpad.dev, y0.dev, M, N, K, K, true, false, s);
        try k.bf16Gemv(x.dev, w_pad.dev, y1.dev, M, N, K, stride, true, true, s);
        try k.bf16WmmaGemm(x.dev, w_pad.dev, yw.dev, M, N, K, stride, true, s);
        try s.synchronize();
        const bit_exact = std.mem.eql(u8, y0.bytes(), y1.bytes());
        var max_wmma: f64 = 0.0;
        for (0..M * N) |i| {
            const e = @abs(@as(f64, yw.slice(f32)[i]) - @as(f64, y0.slice(f32)[i]));
            if (e > max_wmma) max_wmma = e;
        }
        std.debug.print("  [4] BF16 Safe-Pad (+64) vs Unpadded (K=5120): 0-ULP={any}, WMMA max_abs={e:.3} ({s})\n", .{ bit_exact, max_wmma, if (bit_exact and max_wmma < 2e-2) "PASS" else "FAIL" });
        if (!bit_exact or max_wmma >= 2e-2) return error.ParityFailed;
    }

    // 4. OCP MXFP4 (E2M1 + UE8M0, G=32) GEMV (DSpark MTP experts)
    {
        const M: u32 = 4;
        const N: u32 = 64;
        const K: u32 = 512;
        var x = try MappedBuf.alloc(r, M * K * 2);
        defer x.free();
        var wc = try MappedBuf.alloc(r, N * (K / 2));
        defer wc.free();
        var ws = try MappedBuf.alloc(r, N * (K / 32));
        defer ws.free();
        var y = try MappedBuf.alloc(r, M * N * 4);
        defer y.free();
        for (x.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 1.0);
        for (wc.bytes()) |*b| b.* = rng.int(u8);
        for (ws.bytes()) |*b| b.* = 125 + rng.uintLessThan(u8, 4);
        try k.mxfp4Gemv(x.dev, wc.dev, ws.dev, y.dev, M, N, K, true, s);
        try s.synchronize();
        var max_err: f64 = 0.0;
        for (0..M) |m| for (0..N) |n| {
            var ref: f64 = 0.0;
            for (0..K) |kk| {
                const byte = wc.bytes()[n * (K / 2) + (kk / 2)];
                const nib: u8 = if ((kk & 1) == 0) (byte & 0xF) else (byte >> 4);
                const wv = e2m1Ref(nib) * ue8m0Ref(ws.bytes()[n * (K / 32) + (kk / 32)]);
                ref += @as(f64, bf16ToF32(x.slice(u16)[m * K + kk])) * @as(f64, wv);
            }
            const e = @abs(@as(f64, y.slice(f32)[m * N + n]) - ref);
            if (e > max_err) max_err = e;
        };
        std.debug.print("  [5] Hot OCP MXFP4 GEMV (DSpark MTP): max_abs={e:.3} ({s})\n", .{ max_err, if (max_err < 1e-3) "PASS" else "FAIL" });
        if (max_err >= 1e-3) return error.ParityFailed;
    }

    // 5. 4-Stream mHC Mix (20-iter Sinkhorn + [-30,+30] clamp) + PreNorm + Post
    {
        const R: u32 = 2;
        const H: u32 = 256;
        var streams = try MappedBuf.alloc(r, R * 4 * H * 2);
        defer streams.free();
        var fn_w = try MappedBuf.alloc(r, 24 * 4 * H * 4);
        defer fn_w.free();
        var scale3 = try MappedBuf.alloc(r, 3 * 4);
        defer scale3.free();
        var base24 = try MappedBuf.alloc(r, 24 * 4);
        defer base24.free();
        var out_pre = try MappedBuf.alloc(r, R * 4 * 4);
        defer out_pre.free();
        var out_post = try MappedBuf.alloc(r, R * 4 * 4);
        defer out_post.free();
        var out_comb = try MappedBuf.alloc(r, R * 16 * 4);
        defer out_comb.free();
        for (streams.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 2.0);
        for (fn_w.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
        scale3.slice(f32)[0] = 0.5;
        scale3.slice(f32)[1] = 0.5;
        scale3.slice(f32)[2] = 1.0;
        for (base24.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        base24.slice(f32)[0] = 1e6; // extreme P14 clamp test!
        base24.slice(f32)[4] = -1e6;
        try k.hcMix(streams.dev, fn_w.dev, scale3.dev, base24.dev, out_pre.dev, out_post.dev, out_comb.dev, R, 4 * H, 20, 1e-20, 1e-6, 2.0, s);
        try s.synchronize();
        var max_ref_err: f64 = 0.0;
        var has_nan = false;
        for (out_pre.slice(f32)) |v| if (!std.math.isFinite(v)) {
            has_nan = true;
        };
        for (out_post.slice(f32)) |v| if (!std.math.isFinite(v)) {
            has_nan = true;
        };
        // Exact CPU FP64 reference check for every row
        for (0..R) |row| {
            const x_row = streams.slice(u16)[row * 4 * H ..][0 .. 4 * H];
            var ss: f64 = 0.0;
            for (x_row) |xv| {
                const vf: f64 = bf16ToF32(xv);
                ss += vf * vf;
            }
            const inv: f64 = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(4 * H)) + 1e-20);
            var mix: [24]f64 = undefined;
            for (0..24) |m| {
                var dot: f64 = 0.0;
                const fn_row = fn_w.slice(f32)[m * 4 * H ..][0 .. 4 * H];
                for (0..4 * H) |idx| dot += @as(f64, fn_row[idx]) * @as(f64, bf16ToF32(x_row[idx]));
                mix[m] = dot * inv;
            }
            var cm: [4][4]f64 = undefined;
            for (0..4) |j| {
                const zp = std.math.clamp(mix[j] * scale3.slice(f32)[0] + base24.slice(f32)[j], -30.0, 30.0);
                const zo = std.math.clamp(mix[4 + j] * scale3.slice(f32)[1] + base24.slice(f32)[4 + j], -30.0, 30.0);
                const pre_r = 1.0 / (1.0 + @exp(-zp)) + 1e-6;
                const post_r = 2.0 / (1.0 + @exp(-zo));
                max_ref_err = @max(max_ref_err, @abs(@as(f64, out_pre.slice(f32)[row * 4 + j]) - pre_r));
                max_ref_err = @max(max_ref_err, @abs(@as(f64, out_post.slice(f32)[row * 4 + j]) - post_r));
                for (0..4) |kk| cm[j][kk] = mix[8 + 4 * j + kk] * scale3.slice(f32)[2] + base24.slice(f32)[8 + 4 * j + kk];
            }
            for (0..4) |j| {
                const mx = @max(@max(cm[j][0], cm[j][1]), @max(cm[j][2], cm[j][3]));
                var sum: f64 = 0.0;
                for (0..4) |kk| {
                    cm[j][kk] = @exp(std.math.clamp(cm[j][kk] - mx, -30.0, 30.0));
                    sum += cm[j][kk];
                }
                for (0..4) |kk| cm[j][kk] = cm[j][kk] / sum + 1e-6;
            }
            for (0..20) |it| {
                if (it > 0) {
                    for (0..4) |j| {
                        const sum = cm[j][0] + cm[j][1] + cm[j][2] + cm[j][3];
                        for (0..4) |kk| cm[j][kk] /= (sum + 1e-6);
                    }
                }
                for (0..4) |kk| {
                    const sum = cm[0][kk] + cm[1][kk] + cm[2][kk] + cm[3][kk];
                    for (0..4) |j| cm[j][kk] /= (sum + 1e-6);
                }
            }
            for (0..4) |j| for (0..4) |kk| {
                const got = out_comb.slice(f32)[row * 16 + 4 * j + kk];
                if (!std.math.isFinite(got)) has_nan = true;
                max_ref_err = @max(max_ref_err, @abs(@as(f64, got) - cm[j][kk]));
            };
        }
        std.debug.print("  [6] 4-Stream mHC 20-Iter Sinkhorn (+-1e6 clamp vs CPU FP64): nan={any}, max_abs={e:.3} ({s})\n", .{ has_nan, max_ref_err, if (!has_nan and max_ref_err < 1e-5) "PASS" else "FAIL" });
        if (has_nan or max_ref_err >= 1e-5) return error.ParityFailed;
    }

    // 6. Absorbed 64H x 512D MLA + CSA2 Sparse Attention (SWA + Compressed + Sink + Inverse RoPE)
    {
        const R: u32 = 2;
        const H: u32 = 64;
        const D: u32 = 512;
        const W: u32 = 128;
        const ncomp: u32 = 8;
        const cfg: Config = .{};
        var q = try MappedBuf.alloc(r, R * H * D * 2);
        defer q.free();
        var swa = try MappedBuf.alloc(r, W * D * 2);
        defer swa.free();
        var comp = try MappedBuf.alloc(r, ncomp * D * 2);
        defer comp.free();
        var sel = try MappedBuf.alloc(r, R * 512 * 4);
        defer sel.free();
        var pos = try MappedBuf.alloc(r, R * 4);
        defer pos.free();
        var sink = try MappedBuf.alloc(r, H * 4);
        defer sink.free();
        var cs = try MappedBuf.alloc(r, 16 * 64 * 4);
        defer cs.free();
        var out = try MappedBuf.alloc(r, R * H * D * 2);
        defer out.free();

        for (q.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 0.5);
        for (swa.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 0.5);
        for (comp.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 0.5);
        for (sink.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
        fillRopeTable(cs.slice(f32), &cfg, .compressed, 16);
        pos.slice(i32)[0] = 3;
        pos.slice(i32)[1] = 7;
        for (sel.slice(i32)) |*v| v.* = -1;
        for (0..R) |row| for (0..ncomp) |j| {
            sel.slice(i32)[row * 512 + j] = @intCast(j);
        };

        const scale: f32 = 1.0 / @sqrt(@as(f32, D));
        try k.csa2Attn(q.dev, swa.dev, comp.dev, sel.dev, pos.dev, sink.dev, cs.dev, out.dev, R, H, W, W - 1, true, ncomp, scale, s);
        try s.synchronize();

        // CPU FP64 reference check for row 1, head 0..3
        var max_err: f64 = 0.0;
        for (0..4) |h| {
            const p_val: usize = @intCast(pos.slice(i32)[1]);
            const qrow = q.slice(u16)[(1 * H + h) * D ..][0..D];
            var m_max: f64 = sink.slice(f32)[h];
            var scores: [64]f64 = undefined;
            var cnt: usize = 0;
            for (0..p_val + 1) |t| {
                var dot: f64 = 0.0;
                const krow = swa.slice(u16)[t * D ..][0..D];
                for (0..D) |d| dot += @as(f64, bf16ToF32(qrow[d])) * @as(f64, bf16ToF32(krow[d]));
                scores[cnt] = dot * scale;
                if (scores[cnt] > m_max) m_max = scores[cnt];
                cnt += 1;
            }
            for (0..ncomp) |j| {
                var dot: f64 = 0.0;
                const krow = comp.slice(u16)[j * D ..][0..D];
                for (0..D) |d| dot += @as(f64, bf16ToF32(qrow[d])) * @as(f64, bf16ToF32(krow[d]));
                scores[cnt] = dot * scale;
                if (scores[cnt] > m_max) m_max = scores[cnt];
                cnt += 1;
            }
            var acc: [D]f64 = @splat(0.0);
            var denom: f64 = @exp(@as(f64, sink.slice(f32)[h]) - m_max);
            var ci: usize = 0;
            for (0..p_val + 1) |t| {
                const wv = @exp(scores[ci] - m_max);
                denom += wv;
                const krow = swa.slice(u16)[t * D ..][0..D];
                for (0..D) |d| acc[d] += wv * @as(f64, bf16ToF32(krow[d]));
                ci += 1;
            }
            for (0..ncomp) |j| {
                const wv = @exp(scores[ci] - m_max);
                denom += wv;
                const krow = comp.slice(u16)[j * D ..][0..D];
                for (0..D) |d| acc[d] += wv * @as(f64, bf16ToF32(krow[d]));
                ci += 1;
            }
            for (0..D) |d| acc[d] /= denom;
            const cs_row = cs.slice(f32)[p_val * 64 ..][0..64];
            for (0..32) |pr| {
                const c0 = @as(f64, cs_row[pr]);
                const s0 = @as(f64, cs_row[32 + pr]);
                const a0 = acc[448 + 2 * pr];
                const a1 = acc[448 + 2 * pr + 1];
                acc[448 + 2 * pr] = a0 * c0 + a1 * s0;
                acc[448 + 2 * pr + 1] = a1 * c0 - a0 * s0;
            }
            const got = out.slice(u16)[(1 * H + h) * D ..][0..D];
            for (0..D) |d| {
                const e = @abs(@as(f64, bf16ToF32(got[d])) - acc[d]);
                if (e > max_err) max_err = e;
            }
        }
        std.debug.print("  [7] Absorbed 64H x 512D MLA+CSA2 Attn (sink + inv-RoPE): max_abs={e:.3} ({s})\n", .{ max_err, if (max_err < 5e-3) "PASS" else "FAIL" });
        if (max_err >= 5e-3) return error.ParityFailed;
    }

    // 7. CSA2 Indexer Scoring + topk512 + Argmax
    {
        const R: u32 = 2;
        const NK: u32 = 640;
        var ixq = try MappedBuf.alloc(r, R * 32 * 128 * 2);
        defer ixq.free();
        var ixw = try MappedBuf.alloc(r, R * 32 * 2);
        defer ixw.free();
        var ik = try MappedBuf.alloc(r, NK * 128 * 2);
        defer ik.free();
        var vis = try MappedBuf.alloc(r, R * 4);
        defer vis.free();
        var scores = try MappedBuf.alloc(r, R * NK * 4);
        defer scores.free();
        var sel = try MappedBuf.alloc(r, R * 512 * 4);
        defer sel.free();
        var argmax_out = try MappedBuf.alloc(r, R * 4);
        defer argmax_out.free();

        for (ixq.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 1.0);
        for (ixw.slice(u16)) |*v| v.* = f32ToBf16Rn(rng.float(f32));
        for (ik.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 1.0);
        vis.slice(i32)[0] = 600;
        vis.slice(i32)[1] = 640;

        try k.csa2IndexScore(ixq.dev, ixw.dev, ik.dev, vis.dev, scores.dev, R, NK, 1.0 / 64.0, s);
        try k.topk512(scores.dev, vis.dev, sel.dev, R, NK, s);
        try k.argmaxF32(scores.dev, argmax_out.dev, R, NK, s);
        try s.synchronize();

        // Check row 0 score[0] vs CPU ref and argmax matches max score
        var ref0: f64 = 0.0;
        for (0..32) |h| {
            var d: f64 = 0.0;
            for (0..128) |j| d += @as(f64, bf16ToF32(ixq.slice(u16)[h * 128 + j])) * @as(f64, bf16ToF32(ik.slice(u16)[j]));
            if (d > 0.0) ref0 += d * (@as(f64, bf16ToF32(ixw.slice(u16)[h])) / 64.0);
        }
        const err0 = @abs(@as(f64, scores.slice(f32)[0]) - ref0);
        var best_i: u32 = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (0..NK) |j| {
            const v = scores.slice(f32)[j];
            if (v > best_v) {
                best_v = v;
                best_i = @intCast(j);
            }
        }
        const argmax_ok = argmax_out.slice(u32)[0] == best_i;
        // Verify topk512 returned 512 strictly ascending valid indices < 600
        var topk_ok = true;
        var prev_idx: i32 = -1;
        for (0..512) |j| {
            const id = sel.slice(i32)[j];
            if (id <= prev_idx or id >= 600) topk_ok = false;
            prev_idx = id;
        }
        std.debug.print("  [8] CSA2 Indexer (32H x 128D) + topk512 + Argmax: score_err={e:.3}, topk={any}, argmax={any} ({s})\n", .{ err0, topk_ok, argmax_ok, if (err0 < 1e-4 and topk_ok and argmax_ok) "PASS" else "FAIL" });
        if (err0 >= 1e-4 or !topk_ok or !argmax_ok) return error.ParityFailed;
    }

    // 9. Multi-WG hc_mix_part + finish vs single-WG hc_mix (at real dim4=20480, parts=80!)
    {
        const R: u32 = 3;
        const dim4: u32 = 4 * 5120;
        var streams = try MappedBuf.alloc(r, R * dim4 * 2);
        defer streams.free();
        var fn_w = try MappedBuf.alloc(r, 24 * dim4 * 4);
        defer fn_w.free();
        var scale3 = try MappedBuf.alloc(r, 3 * 4);
        defer scale3.free();
        var base24 = try MappedBuf.alloc(r, 24 * 4);
        defer base24.free();
        var part = try MappedBuf.alloc(r, R * hc_mix_parts * 25 * 4);
        defer part.free();
        var pre0 = try MappedBuf.alloc(r, R * 4 * 4);
        defer pre0.free();
        var post0 = try MappedBuf.alloc(r, R * 4 * 4);
        defer post0.free();
        var comb0 = try MappedBuf.alloc(r, R * 16 * 4);
        defer comb0.free();
        var pre1 = try MappedBuf.alloc(r, R * 4 * 4);
        defer pre1.free();
        var post1 = try MappedBuf.alloc(r, R * 4 * 4);
        defer post1.free();
        var comb1 = try MappedBuf.alloc(r, R * 16 * 4);
        defer comb1.free();

        for (streams.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 2.0);
        for (fn_w.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.05;
        scale3.slice(f32)[0] = 0.5;
        scale3.slice(f32)[1] = 0.5;
        scale3.slice(f32)[2] = 1.0;
        for (base24.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;

        try k.hcMix(streams.dev, fn_w.dev, scale3.dev, base24.dev, pre0.dev, post0.dev, comb0.dev, R, dim4, 20, 1e-20, 1e-6, 2.0, s);
        try k.hcMixFast(streams.dev, fn_w.dev, scale3.dev, base24.dev, part.dev, pre1.dev, post1.dev, comb1.dev, R, dim4, hc_mix_parts, 20, 1e-20, 1e-6, 2.0, s);
        try s.synchronize();

        var max_diff: f64 = 0.0;
        for (0..R * 4) |i| {
            max_diff = @max(max_diff, @abs(@as(f64, pre0.slice(f32)[i]) - @as(f64, pre1.slice(f32)[i])));
            max_diff = @max(max_diff, @abs(@as(f64, post0.slice(f32)[i]) - @as(f64, post1.slice(f32)[i])));
        }
        for (0..R * 16) |i| {
            max_diff = @max(max_diff, @abs(@as(f64, comb0.slice(f32)[i]) - @as(f64, comb1.slice(f32)[i])));
        }
        std.debug.print("  [9] Multi-WG hc_mix (parts=80, dim4=20480) vs ref: max_abs={e:.3} ({s})\n", .{ max_diff, if (max_diff < 1e-5) "PASS" else "FAIL" });
        if (max_diff >= 1e-5) return error.ParityFailed;
    }

    // 10. Phase 2 FP8 Kernels: w64 + multi_m (M=6) + fused shared_swiglu + wo_a_wmma (M=64)
    {
        const M: u32 = 6;
        const N: u32 = 256;
        const K: u32 = 2048; // 2048 B multiple -> tests K-phase channel rotation!
        var x = try MappedBuf.alloc(r, M * K * 2);
        defer x.free();
        var w1 = try MappedBuf.alloc(r, N * K);
        defer w1.free();
        var s1 = try MappedBuf.alloc(r, (N / 32) * (K / 32));
        defer s1.free();
        var w3 = try MappedBuf.alloc(r, N * K);
        defer w3.free();
        var s3 = try MappedBuf.alloc(r, (N / 32) * (K / 32));
        defer s3.free();
        var y_w32 = try MappedBuf.alloc(r, M * N * 4);
        defer y_w32.free();
        var y_w64 = try MappedBuf.alloc(r, M * N * 4);
        defer y_w64.free();
        var y_mm = try MappedBuf.alloc(r, M * N * 4);
        defer y_mm.free();
        var y_g = try MappedBuf.alloc(r, M * N * 2);
        defer y_g.free();
        var y_u = try MappedBuf.alloc(r, M * N * 2);
        defer y_u.free();
        var y_sw_ref = try MappedBuf.alloc(r, M * N * 2);
        defer y_sw_ref.free();
        var y_sw_fused = try MappedBuf.alloc(r, M * N * 2);
        defer y_sw_fused.free();

        for (x.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 1.0);
        for (w1.bytes()) |*b| {
            var byte = rng.int(u8);
            if ((byte & 0x7F) == 0x7F) byte = 0x38;
            b.* = byte;
        }
        for (w3.bytes()) |*b| {
            var byte = rng.int(u8);
            if ((byte & 0x7F) == 0x7F) byte = 0x38;
            b.* = byte;
        }
        for (s1.bytes()) |*b| b.* = 123 + rng.uintLessThan(u8, 6);
        for (s3.bytes()) |*b| b.* = 123 + rng.uintLessThan(u8, 6);

        try k.fp8Gemv(x.dev, w1.dev, s1.dev, y_w32.dev, M, N, K, K, true, false, s);
        try k.fp8GemvW64(x.dev, w1.dev, s1.dev, y_w64.dev, M, N, K, K, true, false, s);
        try k.fp8GemvMultiM(x.dev, w1.dev, s1.dev, y_mm.dev, M, N, K, K, true, false, s);
        try k.fp8Gemv(x.dev, w1.dev, s1.dev, y_g.dev, M, N, K, K, false, false, s);
        try k.fp8Gemv(x.dev, w3.dev, s3.dev, y_u.dev, M, N, K, K, false, false, s);
        try k.swigluBf16(y_g.dev, y_u.dev, y_sw_ref.dev, M * N, 10.0, s);
        try k.fp8SharedSwiglu(x.dev, w1.dev, s1.dev, w3.dev, s3.dev, y_sw_fused.dev, M, N, K, K, 10.0, false, s);
        try s.synchronize();

        // Also test w16 (2 rows/wave) and m1 shared_swiglu on M=1!
        var y_w16 = try MappedBuf.alloc(r, N * 4);
        defer y_w16.free();
        var y_sw_m1 = try MappedBuf.alloc(r, N * 2);
        defer y_sw_m1.free();
        try k.fp8GemvW16(x.dev, w1.dev, s1.dev, y_w16.dev, 1, N, K, K, true, false, s);
        try k.fp8SharedSwiglu(x.dev, w1.dev, s1.dev, w3.dev, s3.dev, y_sw_m1.dev, 1, N, K, K, 10.0, false, s);
        try s.synchronize();

        var err_w64: f64 = 0.0;
        var err_mm: f64 = 0.0;
        var err_sw: f64 = 0.0;
        for (0..M * N) |i| {
            err_w64 = @max(err_w64, @abs(@as(f64, y_w64.slice(f32)[i]) - @as(f64, y_w32.slice(f32)[i])));
            err_mm = @max(err_mm, @abs(@as(f64, y_mm.slice(f32)[i]) - @as(f64, y_w32.slice(f32)[i])));
            err_sw = @max(err_sw, @abs(@as(f64, bf16ToF32(y_sw_fused.slice(u16)[i])) - @as(f64, bf16ToF32(y_sw_ref.slice(u16)[i]))));
        }
        for (0..N) |i| {
            err_w64 = @max(err_w64, @abs(@as(f64, y_w16.slice(f32)[i]) - @as(f64, y_w32.slice(f32)[i])));
            err_sw = @max(err_sw, @abs(@as(f64, bf16ToF32(y_sw_m1.slice(u16)[i])) - @as(f64, bf16ToF32(y_sw_ref.slice(u16)[i]))));
        }

        // Test wo_a WMMA (M=64, G=8, Ng=64, Kg=128) vs wo_a GEMV
        const WM: u32 = 64;
        const WG: u32 = 8;
        const WNg: u32 = 64;
        const WKg: u32 = 128;
        var wx = try MappedBuf.alloc(r, WM * WG * WKg * 2);
        defer wx.free();
        var ww = try MappedBuf.alloc(r, WG * WNg * WKg);
        defer ww.free();
        var ws = try MappedBuf.alloc(r, (WG * WNg / 32) * (WKg / 32));
        defer ws.free();
        var wy_ref = try MappedBuf.alloc(r, WM * WG * WNg * 2);
        defer wy_ref.free();
        var wy_wmma = try MappedBuf.alloc(r, WM * WG * WNg * 2);
        defer wy_wmma.free();
        for (wx.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 1.0);
        for (ww.bytes()) |*b| b.* = 0x30 + rng.uintLessThan(u8, 16);
        for (ws.bytes()) |*b| b.* = 125 + rng.uintLessThan(u8, 4);
        var a_grp: hip.launch.Args = .{};
        try a_grp.add(wx.dev);
        try a_grp.add(ww.dev);
        try a_grp.add(ws.dev);
        try a_grp.add(wy_ref.dev);
        try a_grp.add(WM);
        try a_grp.add(WG);
        try a_grp.add(WNg);
        try a_grp.add(WKg);
        try a_grp.add(WKg);
        try a_grp.add(@as(u32, 0));
        try hip.launch.launch(k.f_fp8_wo_a_grp, .{ .grid = .{ .x = WNg / 16, .y = WM, .z = WG }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a_grp);
        try k.fp8WoAWmma(wx.dev, ww.dev, ws.dev, wy_wmma.dev, WM, WG, WNg, WKg, WKg, s);
        try s.synchronize();
        var err_woa: f64 = 0.0;
        for (0..WM * WG * WNg) |i| {
            err_woa = @max(err_woa, @abs(@as(f64, bf16ToF32(wy_wmma.slice(u16)[i])) - @as(f64, bf16ToF32(wy_ref.slice(u16)[i]))));
        }
        const ok10 = err_w64 < 1e-3 and err_mm < 1e-4 and err_sw < 2e-2 and err_woa < 0.25;
        std.debug.print("  [10] FP8 Phase2 (w64={e:.2}, multi_m={e:.2}, swiglu={e:.2}, wo_a_wmma={e:.2}) ({s})\n", .{ err_w64, err_mm, err_sw, err_woa, if (ok10) "PASS" else "FAIL" });
        if (!ok10) return error.ParityFailed;
    }

    // 11. Certified 0.0000 KLD Q4_HEAD Shortlist vs Exact Full BF16 Head (M=6 queries, V=8192, K=5120)
    {
        const M: u32 = 6;
        const V: u32 = 8192;
        const K: u32 = 5120;
        const stride = kern.channelSafeStrideBf16(K, 64);
        const k_groups = K / 32;

        var x = try MappedBuf.alloc(r, M * K * 2);
        defer x.free();
        var w_raw = try MappedBuf.alloc(r, V * K * 2);
        defer w_raw.free();
        for (x.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 2.0);
        for (w_raw.slice(u16)) |*v| v.* = f32ToBf16Rn((rng.float(f32) - 0.5) * 0.2);
        // Inject a clear winner per query row (matching real lm_head distribution)
        for (0..M) |m| {
            const win_r: usize = 100 + m * 1234;
            for (0..K) |kk| {
                const xv = bf16ToF32(x.slice(u16)[m * K + kk]);
                w_raw.slice(u16)[win_r * K + kk] = f32ToBf16Rn(xv * 0.05);
            }
        }
        var w_pad = try MappedBuf.fromBf16Padded(r, w_raw.bytes(), V, K, stride);
        defer w_pad.free();

        var q4_codes = try MappedBuf.alloc(r, V * (K / 2));
        defer q4_codes.free();
        var q4_params = try MappedBuf.alloc(r, V * k_groups * 4);
        defer q4_params.free();
        var q4_bounds = try MappedBuf.alloc(r, V * 8);
        defer q4_bounds.free();
        var h_ev = try MappedBuf.alloc(r, M * k_groups * 4 * 4);
        defer h_ev.free();
        var h_od = try MappedBuf.alloc(r, M * k_groups * 4 * 4);
        defer h_od.free();
        var h_sc = try MappedBuf.alloc(r, M * k_groups * 4);
        defer h_sc.free();
        var h_sum = try MappedBuf.alloc(r, M * k_groups * 4);
        defer h_sum.free();
        var h_norms = try MappedBuf.alloc(r, M * 8);
        defer h_norms.free();
        var l_max = try MappedBuf.alloc(r, M * 4);
        defer l_max.free();
        var surv_cnt = try MappedBuf.alloc(r, M * 4);
        defer surv_cnt.free();
        var s_hi = try MappedBuf.alloc(r, M * V * 4);
        defer s_hi.free();
        var surv_idx = try MappedBuf.alloc(r, M * q4_max_surv * 4);
        defer surv_idx.free();
        var surv_val = try MappedBuf.alloc(r, M * q4_max_surv * 4);
        defer surv_val.free();
        var ids_q4 = try MappedBuf.alloc(r, M * 4);
        defer ids_q4.free();
        var logits_ref = try MappedBuf.alloc(r, M * V * 4);
        defer logits_ref.free();
        var ids_ref = try MappedBuf.alloc(r, M * 4);
        defer ids_ref.free();

        try k.q4HeadBuild(w_pad.dev, q4_codes.dev, q4_params.dev, q4_bounds.dev, V, K, stride, s);
        try k.q4HeadPrep(x.dev, h_ev.dev, h_od.dev, h_sc.dev, h_sum.dev, h_norms.dev, l_max.dev, surv_cnt.dev, M, K, s);
        try k.q4HeadScreen(q4_codes.dev, q4_params.dev, q4_bounds.dev, h_ev.dev, h_od.dev, h_sc.dev, h_sum.dev, h_norms.dev, s_hi.dev, l_max.dev, M, V, K, true, s);
        try k.q4HeadCollect(s_hi.dev, l_max.dev, surv_idx.dev, surv_cnt.dev, M, V, q4_max_surv, s);
        try k.q4HeadRescore(x.dev, w_pad.dev, surv_idx.dev, surv_cnt.dev, surv_val.dev, M, K, stride, q4_max_surv, s);
        try k.q4HeadPick(surv_idx.dev, surv_val.dev, surv_cnt.dev, ids_q4.dev, M, q4_max_surv, s);

        try k.bf16Gemv(x.dev, w_pad.dev, logits_ref.dev, M, V, K, stride, true, true, s);
        try k.argmaxF32(logits_ref.dev, ids_ref.dev, M, V, s);
        try s.synchronize();

        var matches: u32 = 0;
        var sum_surv: u64 = 0;
        for (0..M) |m| {
            sum_surv += surv_cnt.slice(u32)[m];
            if (ids_q4.slice(u32)[m] == ids_ref.slice(u32)[m]) matches += 1;
        }
        std.debug.print("  [11] Certified Q4_HEAD Shortlist (M=6, V=8192, K=5120): exact_match={d}/{d}, avg_surv={d:.1} ({s})\n", .{ matches, M, @as(f64, @floatFromInt(sum_surv)) / @as(f64, M), if (matches == M) "PASS" else "FAIL" });
        if (matches != M) return error.ParityFailed;

        // [12] Certified 0.0000 KLD I8_HEAD Shortlist (native v_dot4_i32_i8, 16x tighter bounds)
        var i8_codes = try MappedBuf.alloc(r, V * K);
        defer i8_codes.free();
        var i8_scales = try MappedBuf.alloc(r, V * k_groups * 2);
        defer i8_scales.free();
        var i8_bounds = try MappedBuf.alloc(r, V * 8);
        defer i8_bounds.free();
        var i8_h = try MappedBuf.alloc(r, M * K);
        defer i8_h.free();
        var ids_i8 = try MappedBuf.alloc(r, M * 4);
        defer ids_i8.free();

        try k.i8HeadBuild(w_pad.dev, i8_codes.dev, i8_scales.dev, i8_bounds.dev, V, K, stride, s);
        try k.i8HeadPrep(x.dev, i8_h.dev, h_sc.dev, h_norms.dev, l_max.dev, surv_cnt.dev, M, K, s);
        try k.i8HeadScreen(i8_codes.dev, i8_scales.dev, i8_bounds.dev, i8_h.dev, h_sc.dev, h_norms.dev, s_hi.dev, l_max.dev, M, V, K, false, s);
        try k.q4HeadCollect(s_hi.dev, l_max.dev, surv_idx.dev, surv_cnt.dev, M, V, q4_max_surv, s);
        try k.q4HeadRescore(x.dev, w_pad.dev, surv_idx.dev, surv_cnt.dev, surv_val.dev, M, K, stride, q4_max_surv, s);
        try k.q4HeadPick(surv_idx.dev, surv_val.dev, surv_cnt.dev, ids_i8.dev, M, q4_max_surv, s);
        try s.synchronize();

        var i8_matches: u32 = 0;
        var i8_surv: u64 = 0;
        for (0..M) |m| {
            i8_surv += surv_cnt.slice(u32)[m];
            if (ids_i8.slice(u32)[m] == ids_ref.slice(u32)[m]) i8_matches += 1;
        }
        std.debug.print("  [12] Certified I8_HEAD Shortlist (M=6, V=8192, K=5120): exact_match={d}/{d}, avg_surv={d:.1} ({s})\n", .{ i8_matches, M, @as(f64, @floatFromInt(i8_surv)) / @as(f64, M), if (i8_matches == M) "PASS" else "FAIL" });
        if (i8_matches != M) return error.ParityFailed;
    }

    std.debug.print("=== ALL 12 E2E KERNEL PARITY SUITES PASSED ===\n\n", .{});
}

test "dsv41 hip rope table matches window and compressed YaRN endpoints" {
    const cfg: Config = .{};
    var win: [4 * 64]f32 = undefined;
    var comp: [4 * 64]f32 = undefined;
    fillRopeTable(&win, &cfg, .window, 4);
    fillRopeTable(&comp, &cfg, .compressed, 4);
    // Position 0: cos == 1.0, sin == 0.0 for all 32 pairs
    for (0..32) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), win[i], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), win[32 + i], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), comp[i], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), comp[32 + i], 1e-6);
    }
    // Position 1 pair 0: cos^2 + sin^2 == 1.0
    const norm_w = win[64] * win[64] + win[96] * win[96];
    const norm_c = comp[64] * comp[64] + comp[96] * comp[96];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm_w, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm_c, 1e-6);
}
