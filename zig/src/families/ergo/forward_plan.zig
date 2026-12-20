//! Stage 7 Ergo native forward schedule, 3-way SKU KV-headroom planner, and
//! exact single-layer CPU MoE reference (`sigmoid_topk`, `ReLU^2`, per-expert
//! RMSNorm `eps=1e-12`, canonical `2*sqrt(2)` sum, gated spherical residual).
const std = @import("std");
const scfg = @import("serving_config.zig");
const sioq_v098 = @import("sioq_v098.zig");
const parallel = @import("parallel.zig");

pub const SkuKind = enum {
    nax_3p4bpw, // Existing verified 437.40 GiB Ergo-SiOQ-3.4bpw-nax
    nax_1m, // Target 350-380 GiB Ergo-SiOQ-1M-nax
    nax_dynamoe, // Target cold CPT-I8 + adaptive MXFP4 hot pool
};

pub const KvDtype = enum { bf16, q8 };

pub const KvBudget = struct {
    sku: SkuKind,
    weight_bytes: u64,
    host_ram_bytes: u64,
    ctx_tokens: u32,
    kv_bytes: u64,
    headroom_bytes: i64,
    fits: bool,
};

/// Computes exact Ergo hybrid KV cache footprint (48 local sliding-window 512 + 16 global causal).
pub fn estimateKvBytes(cfg: scfg.Config, ctx_tokens: u32, kv_dtype: KvDtype) u64 {
    const elem_bytes: u64 = switch (kv_dtype) {
        .bf16 => 2,
        .q8 => 1,
    };
    const per_tok_per_layer: u64 = 2 * @as(u64, cfg.num_key_value_heads) * @as(u64, cfg.head_dim) * elem_bytes;
    const local_layers: u64 = cfg.localLayerCount();
    const global_layers: u64 = cfg.globalLayerCount();
    const local_toks: u64 = @min(ctx_tokens, cfg.sliding_window);
    const local_bytes = local_layers * local_toks * per_tok_per_layer;
    const global_bytes = global_layers * @as(u64, ctx_tokens) * per_tok_per_layer;
    return local_bytes + global_bytes;
}

pub fn planKvBudget(cfg: scfg.Config, sku: SkuKind, weight_bytes: u64, host_ram_bytes: u64, ctx_tokens: u32, kv_dtype: KvDtype, runtime_reserve_bytes: u64) KvBudget {
    const kv_bytes = estimateKvBytes(cfg, ctx_tokens, kv_dtype);
    const used: i128 = @as(i128, weight_bytes) + @as(i128, kv_bytes) + @as(i128, runtime_reserve_bytes);
    const headroom: i128 = @as(i128, host_ram_bytes) - used;
    return .{
        .sku = sku,
        .weight_bytes = weight_bytes,
        .host_ram_bytes = host_ram_bytes,
        .ctx_tokens = ctx_tokens,
        .kv_bytes = kv_bytes,
        .headroom_bytes = @intCast(std.math.clamp(headroom, std.math.minInt(i64), std.math.maxInt(i64))),
        .fits = headroom >= 0,
    };
}

pub const LayerStep = struct {
    layer: u32,
    is_local: bool,
    is_moe: bool,
    is_dspark_tap: bool,
    attn_window: u32, // 0 = full causal
};

pub fn buildSchedule(a: std.mem.Allocator, cfg: scfg.Config) ![]LayerStep {
    try cfg.validate();
    const steps = try a.alloc(LayerStep, cfg.num_hidden_layers);
    for (0..cfg.num_hidden_layers) |i| {
        const l: u32 = @intCast(i);
        const local = cfg.isLocalLayer(l);
        steps[i] = .{
            .layer = l,
            .is_local = local,
            .is_moe = cfg.isMoeLayer(l),
            .is_dspark_tap = cfg.dspark.isTapLayer(l),
            .attn_window = if (local) cfg.sliding_window else 0,
        };
    }
    return steps;
}

/// Numerically stable gated spherical residual coefficients matching `k_ergo_spherical_res_mix`.
pub fn sphericalCoefs(s: f32) struct { branch: f32, res: f32 } {
    const sig: f32 = if (s >= 0.0)
        1.0 / (1.0 + @exp(-s))
    else
        @exp(s) / (1.0 + @exp(s));
    const res: f32 = if (s < 1.0)
        @sqrt(@max(1.0 - sig * sig, 0.0))
    else blk: {
        const es = @exp(-s);
        break :blk sig * @sqrt(2.0 * es + es * es);
    };
    return .{ .branch = sig, .res = res };
}

pub fn rmsNormInPlace(x: []f32, w: []const f32, eps: f32) void {
    var sq: f32 = 0.0;
    for (x) |v| sq += v * v;
    const inv_rms: f32 = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, w) |*v, g| v.* = (v.* * inv_rms) * g;
}

/// Exact single-token, single-layer Ergo MoE reference step (`sigmoid_topk`, ReLU^2,
/// per-expert output RMSNorm `eps=1e-12`, routed scaling `2*sqrt(2)`, spherical residual).
pub fn forwardMoeLayerRef(
    a: std.mem.Allocator,
    residual: []f32,
    x_norm: []const f32,
    router_logits: []const f32,
    expert_up_out: []const []const f32,
    expert_dn_out: []const []const f32,
    expert_norm_w: []const f32,
    shared_out: []const f32,
    topk: usize,
    routed_scaling: f32,
    eps: f32,
    res_scale: f32,
) !void {
    const H = residual.len;
    const E = router_logits.len;
    if (x_norm.len != H or expert_norm_w.len != H or shared_out.len != H) return error.BadShape;
    if (topk == 0 or topk > E or expert_up_out.len != E or expert_dn_out.len != E) return error.BadShape;

    // Select top-k experts by sigmoid(logit) in descending score order (deterministic tie-break by id).
    const Scored = struct { id: usize, score: f32 };
    const scores = try a.alloc(Scored, E);
    defer a.free(scores);
    for (router_logits, 0..) |z, ei| {
        const sig: f32 = if (z >= 0.0) 1.0 / (1.0 + @exp(-z)) else @exp(z) / (1.0 + @exp(z));
        scores[ei] = .{ .id = ei, .score = sig };
    }
    std.mem.sort(Scored, scores, {}, struct {
        fn lessThan(_: void, x: Scored, y: Scored) bool {
            if (x.score != y.score) return x.score > y.score;
            return x.id < y.id;
        }
    }.lessThan);

    var wsum: f32 = 0.0;
    for (scores[0..topk]) |sc| wsum += sc.score;
    const norm_inv: f32 = if (wsum > 0.0) routed_scaling / wsum else 0.0;

    // Backing buffers for canonical reduction over [0, E)
    var backing = try a.alloc(f32, E * H);
    defer a.free(backing);
    @memset(backing, 0.0);
    const slices = try a.alloc([]const f32, E);
    defer a.free(slices);
    for (0..E) |ei| slices[ei] = backing[ei * H ..][0..H];

    const tmp = try a.alloc(f32, H);
    defer a.free(tmp);
    for (scores[0..topk]) |sc| {
        const ei = sc.id;
        if (expert_up_out[ei].len == 0 or expert_dn_out[ei].len != H) return error.BadShape;
        @memcpy(tmp, expert_dn_out[ei]);
        rmsNormInPlace(tmp, expert_norm_w, eps);
        const w = sc.score * norm_inv;
        const dst = backing[ei * H ..][0..H];
        for (0..H) |c| dst[c] = tmp[c] * w;
    }

    const branch = try a.alloc(f32, H);
    defer a.free(branch);
    try parallel.reduceExpertsCanonical(a, @intCast(E), slices, &.{1}, branch);
    for (0..H) |c| branch[c] += shared_out[c];

    const coef = sphericalCoefs(res_scale);
    for (0..H) |c| residual[c] = coef.res * residual[c] + coef.branch * branch[c];
}

test "ergo forward_plan: 3-way Stage 7 512 GiB KV headroom and DSpark schedule" {
    const a = std.testing.allocator;
    const cfg: scfg.Config = .{};
    const gib: u64 = 1 << 30;
    const host_512 = 512 * gib;
    const reserve = 24 * gib;

    // 1M context on 16 global layers + 48x512 local ring:
    // Global BF16 KV = 16 * 1048576 * (2 * 8 * 128 * 2) = 64 GiB!
    // Global Q8 KV   = 32 GiB!
    const kv_1m_bf16 = estimateKvBytes(cfg, 1048576, .bf16);
    const kv_1m_q8 = estimateKvBytes(cfg, 1048576, .q8);
    try std.testing.expect(kv_1m_bf16 > 64 * gib and kv_1m_bf16 < 65 * gib);
    try std.testing.expect(kv_1m_q8 > 32 * gib and kv_1m_q8 < 33 * gib);

    // Existing Ergo-SiOQ-3.4bpw-nax (437.40 GiB): fits 1M Q8? (437.4 + 32.0 + 24 = 493.4 <= 512!)
    const b_34_q8 = planKvBudget(cfg, .nax_3p4bpw, 469_652_782_336, host_512, 1048576, .q8, reserve);
    try std.testing.expect(b_34_q8.fits);
    // BF16 1M KV does not fit on 3.4bpw (437.4 + 64.1 + 24 = 525.5 > 512), fits on 1M-nax (380 GiB)!
    const b_34_bf16 = planKvBudget(cfg, .nax_3p4bpw, 469_652_782_336, host_512, 1048576, .bf16, reserve);
    try std.testing.expect(!b_34_bf16.fits);
    const b_1m_bf16 = planKvBudget(cfg, .nax_1m, 380 * gib, host_512, 1048576, .bf16, reserve);
    try std.testing.expect(b_1m_bf16.fits);

    const sched = try buildSchedule(a, cfg);
    defer a.free(sched);
    try std.testing.expectEqual(@as(usize, 64), sched.len);
    try std.testing.expect(!sched[0].is_moe and sched[0].is_local);
    try std.testing.expect(sched[1].is_moe and sched[1].is_dspark_tap);
    try std.testing.expect(!sched[3].is_local and sched[3].attn_window == 0);
    try std.testing.expect(sched[61].is_dspark_tap);
}

test "ergo forward_plan: exact single-layer MoE ref runs sigmoid_topk + RMSNorm + spherical mix" {
    const a = std.testing.allocator;
    const H: usize = 8;
    const E: usize = 4;
    var res = [H]f32{ 1, -1, 0.5, -0.5, 2, -2, 0.25, -0.25 };
    const x_norm = [H]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 };
    const logits = [E]f32{ -1.0, 2.0, 0.5, 1.5 };
    const up0 = [4]f32{ 1, 2, 0, 1 };
    const dn0 = [H]f32{ 0.5, -0.5, 1.0, -1.0, 0.25, -0.25, 0.5, -0.5 };
    const norm_w: [H]f32 = @splat(1.0);
    const shared: [H]f32 = @splat(0.1);
    const ups = [_][]const f32{ &up0, &up0, &up0, &up0 };
    const dns = [_][]const f32{ &dn0, &dn0, &dn0, &dn0 };
    try forwardMoeLayerRef(a, &res, &x_norm, &logits, &ups, &dns, &norm_w, &shared, 2, 2.8284271, 1e-12, 1.5);
    for (res) |v| try std.testing.expect(std.math.isFinite(v));
    // Verify spherical identity: alpha^2 + beta^2 == 1
    for ([_]f32{ -2.0, 0.0, 0.9, 1.0, 5.0, 20.0 }) |s| {
        const c = sphericalCoefs(s);
        const norm2 = c.branch * c.branch + c.res * c.res;
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm2, 1e-5);
    }
    _ = sioq_v098;
}
