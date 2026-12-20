//! Launches of the SiOQ v0.9.3 CPT-I8 CurveTQ + DynaMoE Hot MXFP4 expert kernels (dsv41_sioq_cpt.cu, sm_121a).
const std = @import("std");
const cuda = @import("cuda");

pub const HotExpertPtrs = extern struct {
    w1p: u64 = 0,
    w1s: u64 = 0,
    w3p: u64 = 0,
    w3s: u64 = 0,
    w2p: u64 = 0,
    w2s: u64 = 0,
};

/// Per-local-slot cold MixedK / elided-w2 metadata entry (16 B, matches CUDA `struct CptExpertMeta`).
/// `data_off == CPT_EXPERT_ELIDED_OFF` (`~0`) is a fail-closed sentinel for permanently pinned hot experts.
pub const CptExpertMeta = extern struct {
    data_off: u64 = 0,
    scale_off: u32 = 0,
    rate_q4: u16 = 0,
    flags: u16 = 0,
};

pub const CPT_EXPERT_ELIDED_OFF: u64 = std.math.maxInt(u64);

pub const CptUp = extern struct {
    w1: u64,
    s1: u64,
    w3: u64,
    s3: u64,
    x: u64,
    wts: u64,
    pair_tok: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    hot_table: u64 = 0,
    act_out: u64,
    per_expert_data_w1: u64,
    per_expert_data_w3: u64,
    per_expert_scale_w1: u32,
    per_expert_scale_w3: u32,
    hidden: u32,
    inter: u32,
    nslots: u32,
    topk: u32,
    rate_q4_w1: u32,
    rate_q4_w3: u32,
    state_bits_w1: u32,
    state_bits_w3: u32,
    cb_w1: u32,
    cb_w3: u32,
    limit: f32,
    scale_modes_packed: u32 = 0,
    hq_codes: u64 = 0,
    hq_scales: u64 = 0,
    meta_w1: u64 = 0,
    meta_w3: u64 = 0,
    scale_mult_w1: f32 = 1.0,
    scale_mult_w3: f32 = 1.0,
    xq_codes: u64 = 0,
    xq_scales: u64 = 0,
};

pub const CptDown = extern struct {
    w2: u64,
    s2: u64,
    act: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    hot_table: u64 = 0,
    part: u64,
    per_expert_data: u64,
    per_expert_scale: u32,
    hidden: u32,
    inter: u32,
    nslots: u32,
    rate_q4: u32,
    state_bits: u32,
    cb: u32,
    scale_mode: u32 = 0,
    meta_w2: u64 = 0,
    scale_mult_w2: f32 = 1.0,
    pad0: u32 = 0,
    act_q_codes: u64 = 0,
    act_q_scales: u64 = 0,
};

pub const HotGateUp = extern struct {
    x: u64,
    x_ld: i64,
    xs: u64,
    xs_ld: i64,
    hot_table: u64,
    wts: u64,
    pair_tok: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    codes: u64,
    scales: u64,
    n: c_int,
    k: c_int,
    topk: c_int,
    nslots: c_int,
};

pub const HotDown = extern struct {
    x: u64,
    xs: u64,
    hot_table: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    part: u64,
    n: c_int,
    k: c_int,
    nslots: c_int,
    pad0: c_int = 0,
};

pub const Tally = extern struct {
    offs: u64,
    active: u64,
    nactive: u64,
    tally: u64,
    layer: u32,
    nslots: u32,
};

comptime {
    std.debug.assert(@sizeOf(HotExpertPtrs) == 48);
    std.debug.assert(@sizeOf(CptExpertMeta) == 16);
    std.debug.assert(@offsetOf(CptExpertMeta, "data_off") == 0);
    std.debug.assert(@offsetOf(CptExpertMeta, "scale_off") == 8);
    std.debug.assert(@offsetOf(CptExpertMeta, "rate_q4") == 12);
    std.debug.assert(@offsetOf(CptExpertMeta, "flags") == 14);
    std.debug.assert(@sizeOf(CptUp) == 224);
    std.debug.assert(@sizeOf(CptDown) == 136);
    std.debug.assert(@sizeOf(HotGateUp) == 112);
    std.debug.assert(@sizeOf(HotDown) == 72);
    std.debug.assert(@sizeOf(Tally) == 40);
    // P14: GB10 sm_121a hard opt-in shared memory ceiling (101,376 B).
    const gb10_max_smem: u32 = 101_376;
    std.debug.assert(hotTile(2, .decode).smem <= gb10_max_smem);
    std.debug.assert(hotTile(1, .decode).smem <= gb10_max_smem);
    std.debug.assert(hotTile(2, .prompt).smem <= gb10_max_smem);
    std.debug.assert(hotTile(1, .prompt).smem <= gb10_max_smem);
    std.debug.assert(hotTileR4(2).smem <= gb10_max_smem);
    std.debug.assert(hotTileR4(1).smem <= gb10_max_smem);
}

/// A staged hot MXFP4 pair tile (mirrors release_moe_tile.cuh ExCfg<BM, BN, NB, 4>).
pub const HotTile = struct { pairs: u32, cols: u32, threads: u32, smem: u32 };
pub const HotSize = enum { decode, prompt };

pub fn hotTile(nb: u32, size: HotSize) HotTile {
    const bm: u32 = if (size == .decode) 16 else 64;
    const bn: u32 = if (size == .decode) 32 else 64;
    const kg: u32 = 4;
    const stage = (bm * 32 * kg + nb * bn * 16 * kg + bm * kg + nb * bn * kg + 127) & ~@as(u32, 127);
    return .{ .pairs = bm, .cols = bn, .threads = if (size == .decode) 32 else 128, .smem = 4 * stage + bm * 16 };
}

/// High-occupancy R4 prefill hot MXFP4 tile (mirrors HotExCfgR4 in dsv41_sioq_cpt.cu):
/// - gateup (nb=2): BM=64, BN=64, KG=2, ST=3, 128 threads, 26,752 B SMEM (2-3 CTAs/SM = 8-12 warps/SM)
/// - down   (nb=1): BM=64, BN=128, KG=2, ST=4, 256 threads, 35,328 B SMEM (2 CTAs/SM = 16 warps/SM, 2x less A traffic)
pub fn hotTileR4(nb: u32) HotTile {
    const bm: u32 = 64;
    const bn: u32 = if (nb == 2) 64 else 128;
    const kg: u32 = 2;
    const st: u32 = if (nb == 2) 3 else 4;
    const stage = (bm * 32 * kg + nb * bn * 16 * kg + bm * kg + nb * bn * kg + 127) & ~@as(u32, 127);
    return .{
        .pairs = bm,
        .cols = bn,
        .threads = if (nb == 2) 128 else 256,
        .smem = st * stage + bm * 16,
    };
}

fn optionalFunction(m: cuda.Module, name: [:0]const u8) ?cuda.Function {
    var f: cuda.abi.Function = null;
    if (m.d.api.cuModuleGetFunction(&f, m.handle, name.ptr) != cuda.abi.success) return null;
    return .{ .d = m.d, .handle = f };
}

pub const Functions = struct {
    cpt_gateup: cuda.Function,
    cpt_down: cuda.Function,
    cpt_gateup_cta: ?cuda.Function = null,
    cpt_down_cta: ?cuda.Function = null,
    cpt_gateup_fp8: cuda.Function,
    cpt_down_fp8: cuda.Function,
    cpt_gateup_fp8_cta: ?cuda.Function = null,
    cpt_down_fp8_cta: ?cuda.Function = null,
    cpt_gateup_dec: cuda.Function,
    cpt_gateup_dec1: cuda.Function,
    cpt_gateup_dec_fp8: ?cuda.Function = null,
    cpt_gateup_dec1_fp8: ?cuda.Function = null,
    cpt_down_dec: cuda.Function,
    cpt_down_dec1: cuda.Function,
    cpt_down_dec_fp8: ?cuda.Function = null,
    hot_gateup: cuda.Function,
    hot_down: cuda.Function,
    hot_gateup_cta: cuda.Function,
    hot_down_cta: cuda.Function,
    hot_gateup_pf: cuda.Function,
    hot_down_pf: cuda.Function,
    hot_gateup_pf_r4: ?cuda.Function = null,
    hot_down_pf_r4: ?cuda.Function = null,
    tally: cuda.Function,

    pub fn resolve(m: cuda.Module) !Functions {
        const f: Functions = .{
            .cpt_gateup = try m.function("tf_dsv41_sioq_cpt_gateup"),
            .cpt_down = try m.function("tf_dsv41_sioq_cpt_down"),
            .cpt_gateup_cta = optionalFunction(m, "tf_dsv41_sioq_cpt_gateup_cta"),
            .cpt_down_cta = optionalFunction(m, "tf_dsv41_sioq_cpt_down_cta"),
            .cpt_gateup_fp8 = try m.function("tf_dsv41_sioq_cpt_gateup_fp8"),
            .cpt_down_fp8 = try m.function("tf_dsv41_sioq_cpt_down_fp8"),
            .cpt_gateup_fp8_cta = optionalFunction(m, "tf_dsv41_sioq_cpt_gateup_fp8_cta"),
            .cpt_down_fp8_cta = optionalFunction(m, "tf_dsv41_sioq_cpt_down_fp8_cta"),
            .cpt_gateup_dec = try m.function("tf_dsv41_sioq_cpt_gateup_dec"),
            .cpt_gateup_dec1 = try m.function("tf_dsv41_sioq_cpt_gateup_dec1"),
            .cpt_gateup_dec_fp8 = optionalFunction(m, "tf_dsv41_sioq_cpt_gateup_dec_fp8"),
            .cpt_gateup_dec1_fp8 = optionalFunction(m, "tf_dsv41_sioq_cpt_gateup_dec1_fp8"),
            .cpt_down_dec = try m.function("tf_dsv41_sioq_cpt_down_dec"),
            .cpt_down_dec1 = try m.function("tf_dsv41_sioq_cpt_down_dec1"),
            .cpt_down_dec_fp8 = optionalFunction(m, "tf_dsv41_sioq_cpt_down_dec_fp8"),
            .hot_gateup = try m.function("tf_dsv41_sioq_hot_gateup"),
            .hot_down = try m.function("tf_dsv41_sioq_hot_down"),
            .hot_gateup_cta = try m.function("tf_dsv41_sioq_hot_gateup_cta"),
            .hot_down_cta = try m.function("tf_dsv41_sioq_hot_down_cta"),
            .hot_gateup_pf = try m.function("tf_dsv41_sioq_hot_gateup_pf"),
            .hot_down_pf = try m.function("tf_dsv41_sioq_hot_down_pf"),
            .hot_gateup_pf_r4 = optionalFunction(m, "tf_dsv41_sioq_hot_gateup_pf_r4"),
            .hot_down_pf_r4 = optionalFunction(m, "tf_dsv41_sioq_hot_down_pf_r4"),
            .tally = try m.function("tf_dsv41_sioq_tally"),
        };
        const gu_pf_smem = hotTile(2, .prompt).smem;
        const dn_pf_smem = hotTile(1, .prompt).smem;
        if (gu_pf_smem > 48 * 1024) try f.hot_gateup_pf.allowDynamicShared(gu_pf_smem);
        if (dn_pf_smem > 48 * 1024) try f.hot_down_pf.allowDynamicShared(dn_pf_smem);
        if (f.hot_gateup_pf_r4) |fr4| {
            const smem = hotTileR4(2).smem;
            if (smem > 48 * 1024) try fr4.allowDynamicShared(smem);
        }
        if (f.hot_down_pf_r4) |fr4| {
            const smem = hotTileR4(1).smem;
            if (smem > 48 * 1024) try fr4.allowDynamicShared(smem);
        }
        return f;
    }
};

pub const min_prompt_window_rows: u32 = 16;
pub const default_prompt_window_rows: u32 = 64;
pub const max_prompt_window_rows: u32 = 128;

var cached_prompt_window_rows: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);
var cached_hot_cpasync: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_down_dec1: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_pf_cta: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_fp8_cta: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_fp8_dec: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_hot_pf_cpasync: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_scale_mult_init: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_scale_mult_bits: [3]std.atomic.Value(u32) = .{
    std.atomic.Value(u32).init(@bitCast(@as(f32, 1.0))),
    std.atomic.Value(u32).init(@bitCast(@as(f32, 1.0))),
    std.atomic.Value(u32).init(@bitCast(@as(f32, 1.0))),
};

/// Parses `TF_DSV41_CPT_SCALE_MULT` (`"w1,w3,w2"` or single scalar `"m"`; default `{1.0, 1.0, 1.0}`).
/// Non-finite or non-positive values fail closed to `{1.0, 1.0, 1.0}`.
pub fn parseCptScaleMult(raw: ?[]const u8) [3]f32 {
    const def = [3]f32{ 1.0, 1.0, 1.0 };
    const text = raw orelse return def;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return def;

    var out: [3]f32 = def;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |part| {
        if (count >= 3) return def;
        const tok = std.mem.trim(u8, part, " \t\r\n");
        const v = std.fmt.parseFloat(f32, tok) catch return def;
        if (!std.math.isFinite(v) or v <= 0.0) return def;
        out[count] = v;
        count += 1;
    }
    if (count == 1) return .{ out[0], out[0], out[0] };
    if (count == 3) return out;
    return def;
}

/// Cached process-wide `TF_DSV41_CPT_SCALE_MULT` (Phase 2A Stage 1 forward-only de-shrink diagnostic hook).
pub fn cptScaleMult() [3]f32 {
    if (cached_cpt_scale_mult_init.load(.acquire) != 0) {
        return .{
            @bitCast(cached_cpt_scale_mult_bits[0].load(.monotonic)),
            @bitCast(cached_cpt_scale_mult_bits[1].load(.monotonic)),
            @bitCast(cached_cpt_scale_mult_bits[2].load(.monotonic)),
        };
    }
    const raw: ?[]const u8 = if (std.c.getenv("TF_DSV41_CPT_SCALE_MULT")) |s| std.mem.span(s) else null;
    const parsed = parseCptScaleMult(raw);
    for (0..3) |i| cached_cpt_scale_mult_bits[i].store(@bitCast(parsed[i]), .monotonic);
    cached_cpt_scale_mult_init.store(1, .release);
    return parsed;
}

pub fn parseBoolFlagDefault(raw: ?[]const u8, default_val: bool) bool {
    const text = raw orelse return default_val;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return default_val;
    if (std.mem.eql(u8, trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "true") or
        std.ascii.eqlIgnoreCase(trimmed, "yes") or
        std.ascii.eqlIgnoreCase(trimmed, "on")) return true;
    if (std.mem.eql(u8, trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "false") or
        std.ascii.eqlIgnoreCase(trimmed, "no") or
        std.ascii.eqlIgnoreCase(trimmed, "off")) return false;
    return default_val;
}

pub fn parseBoolFlag(raw: ?[]const u8) bool {
    return parseBoolFlagDefault(raw, false);
}

/// `TF_DS_HOT_CPASYNC`: enable 4-stage cp.async CTA-tiled hot MXFP4 expert kernels (default true; set =0 to disable).
pub fn hotCpAsyncEnabled() bool {
    const cur = cached_hot_cpasync.load(.acquire);
    if (cur != 0) return cur == 2;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DS_HOT_CPASYNC")) |s| std.mem.span(s) else null;
    const on = parseBoolFlagDefault(raw, true);
    cached_hot_cpasync.store(if (on) 2 else 1, .release);
    return on;
}

/// `TF_DS_CPT_DOWN_DEC1=1`: enable 128-thread 4-way K-split `cpt_down_dec1` for n_rows <= 1 (default 0 for A-B-B-A).
pub fn cptDownDec1Enabled() bool {
    const cur = cached_cpt_down_dec1.load(.acquire);
    if (cur != 0) return cur == 2;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DS_CPT_DOWN_DEC1")) |s| std.mem.span(s) else null;
    const on = parseBoolFlag(raw);
    cached_cpt_down_dec1.store(if (on) 2 else 1, .release);
    return on;
}

/// `TF_DS_CPT_PF_CTA`: enable persistent 1-D `(cold_slot, rtile_BM64, col_BN64)` CTA-tiled CPT prefill kernels (default true; set =0 to disable).
pub fn cptPfCtaEnabled() bool {
    const cur = cached_cpt_pf_cta.load(.acquire);
    if (cur != 0) return cur == 2;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DS_CPT_PF_CTA")) |s| std.mem.span(s) else null;
    const on = parseBoolFlagDefault(raw, true);
    cached_cpt_pf_cta.store(if (on) 2 else 1, .release);
    return on;
}

/// Persistent CTA cap for `tf_dsv41_sioq_cpt_{gateup,down}_cta`: 2 CTAs/SM x 48 SMs on GB10 (`__launch_bounds__(256, 2)`).
pub const cpt_pf_cta_max_grid: u32 = 96;

/// `TF_DS_CPT_FP8_CTA`: enable persistent sm_121a block-scaled FP8 TC prefill kernels `cpt_{gateup,down}_fp8_cta` (default true; =0 reverts to legacy).
pub fn cptFp8CtaEnabled() bool {
    const cur = cached_cpt_fp8_cta.load(.acquire);
    if (cur != 0) return cur == 2;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DS_CPT_FP8_CTA")) |s| std.mem.span(s) else null;
    const on = parseBoolFlagDefault(raw, true);
    cached_cpt_fp8_cta.store(if (on) 2 else 1, .release);
    return on;
}

/// `TF_DS_CPT_FP8_DEC`: enable dedicated 0-spill CPT-FP8 decode kernels `cpt_{gateup,down}_dec{,1}_fp8` (default true; =0 reverts to legacy).
pub fn cptFp8DecEnabled() bool {
    const cur = cached_cpt_fp8_dec.load(.acquire);
    if (cur != 0) return cur == 2;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DS_CPT_FP8_DEC")) |s| std.mem.span(s) else null;
    const on = parseBoolFlagDefault(raw, true);
    cached_cpt_fp8_dec.store(if (on) 2 else 1, .release);
    return on;
}

/// Persistent CTA caps for `tf_dsv41_sioq_cpt_{gateup,down}_fp8_cta`:
/// - gateup (BM=64, BN=64, 3 CTAs/SM x 48 SMs = 144 CTAs)
/// - down   (BM=64, BN=128, 2 CTAs/SM x 48 SMs = 96 CTAs)
pub const cpt_fp8_gu_cta_max_grid: u32 = 144;
pub const cpt_fp8_dn_cta_max_grid: u32 = 96;

pub fn cptFp8CtaGridX(out_dim: u32, bn: u32, max_active: u32, n_rows: u32, topk: u32, cap: u32) u32 {
    const cols: u64 = @as(u64, out_dim) / @as(u64, bn);
    const pairs: u64 = @as(u64, n_rows) * @as(u64, @max(topk, 1));
    const max_rtiles: u64 = (pairs + 63) / 64 + @as(u64, max_active);
    return @intCast(@max(@as(u64, 1), @min(max_rtiles * cols, @as(u64, cap))));
}

/// `TF_DS_HOT_PF_CPASYNC=0`: opt out of high-occupancy L2-hinted cp.async `hot_{gateup,down}_pf_r4` (default ON — Round 4 winner: c1 +1.2%, pp4K +2.6%, 0-byte exact).
pub fn hotPfCpAsyncEnabled() bool {
    const cur = cached_hot_pf_cpasync.load(.acquire);
    if (cur != 0) return cur == 2;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DS_HOT_PF_CPASYNC")) |s| std.mem.span(s) else null;
    const on = parseBoolFlagDefault(raw, true);
    cached_hot_pf_cpasync.store(if (on) 2 else 1, .release);
    return on;
}

/// Bounded persistent CTA caps for `tf_dsv41_sioq_hot_{gateup,down}_pf_r4` (2 waves on 48 SMs).
pub const hot_pf_r4_gateup_max_grid: u32 = 288;
pub const hot_pf_r4_down_max_grid: u32 = 192;

/// Bounded CTA grid size for `tf_dsv41_sioq_hot_{gateup,down}_pf_r4`.
pub fn hotPfR4GridX(n: u32, max_active: u32, n_rows: u32, topk: u32, nb: u32) u32 {
    const t = hotTileR4(nb);
    const blocks: u64 = (@as(u64, n) + t.cols - 1) / t.cols;
    const pairs: u64 = @as(u64, n_rows) * @as(u64, @max(topk, 1));
    const max_rtiles: u64 = (pairs + t.pairs - 1) / t.pairs + @as(u64, max_active);
    const cap: u64 = if (nb == 2) hot_pf_r4_gateup_max_grid else hot_pf_r4_down_max_grid;
    return @intCast(@max(@as(u64, 1), @min(max_rtiles * blocks, cap)));
}

/// 1-D persistent CTA grid size for `tf_dsv41_sioq_cpt_{gateup,down}_cta`: `min(total_tiles_upper, 96)`.
/// Builds `sh_lut12_bf16[4096]` at most 96 times per layer instead of 4096, then strides `tile_idx += gridDim.x`.
pub fn cptPfCtaGridX(out_dim: u32, max_active: u32, n_rows: u32, topk: u32) u32 {
    const cols: u64 = @as(u64, out_dim) / 64;
    const pairs: u64 = @as(u64, n_rows) * @as(u64, @max(topk, 1));
    const max_rtiles: u64 = (pairs + 63) / 64 + @as(u64, max_active);
    return @intCast(@max(@as(u64, 1), @min(max_rtiles * cols, @as(u64, cpt_pf_cta_max_grid))));
}

/// Parses `TF_DS_PROMPT_WINDOW_ROWS` (MiaAI 0051): rows <= window use the 64-thread CPT decode kernel
/// instead of the 256-thread prefill GEMM (unset/invalid -> 64; valid range 16..128).
pub fn parsePromptWindowRows(raw: ?[]const u8) u32 {
    const text = raw orelse return default_prompt_window_rows;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return default_prompt_window_rows;
    const v = std.fmt.parseInt(u32, trimmed, 10) catch return default_prompt_window_rows;
    if (v < min_prompt_window_rows or v > max_prompt_window_rows) return default_prompt_window_rows;
    return v;
}

pub fn promptWindowRows() u32 {
    const cur = cached_prompt_window_rows.load(.acquire);
    if (cur != 0) return cur;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DS_PROMPT_WINDOW_ROWS")) |s| std.mem.span(s) else null;
    const parsed = parsePromptWindowRows(raw);
    cached_prompt_window_rows.store(parsed, .release);
    return parsed;
}

pub const Ops = struct {
    f: *const Functions,
    s: cuda.Stream,

    pub fn cptGateUp(o: Ops, p: CptUp, max_active: u32, n_rows: u32) !void {
        if (p.hidden == 0 or p.inter == 0 or (p.hidden & 127) != 0 or (p.inter & 127) != 0) return error.Shape;
        // Decode kernels initialize shared LUT from cb_w1 only; prevent silent W3 codebook mismatch.
        if (p.cb_w1 != p.cb_w3) return error.Shape;
        // FP8 prefill kernel requires state_bits == 12; generic prefill kernel uses i8 LUT only.
        if (p.cb_w1 == 2 and (p.state_bits_w1 != 12 or p.state_bits_w3 != 12)) return error.Shape;
        if (max_active == 0) return;
        const win_rows = promptWindowRows();
        var lp = p;
        const sm = cptScaleMult();
        if (sm[0] != 1.0) lp.scale_mult_w1 *= sm[0];
        if (sm[1] != 1.0) lp.scale_mult_w3 *= sm[1];
        const expert_minor = (lp.meta_w1 != 0 or lp.meta_w3 != 0);
        const dec_gx: u32 = if (expert_minor) max_active else lp.inter / 32;
        const dec_gy: u32 = if (expert_minor) lp.inter / 32 else max_active;
        var args: cuda.Args = .{};
        args.add(lp);
        if (n_rows <= 1) {
            if (lp.cb_w1 == 2 and lp.state_bits_w1 == 12 and cptFp8DecEnabled()) {
                if (o.f.cpt_gateup_dec1_fp8) |f_d1| {
                    try cuda.launch.launch(f_d1, .{
                        .grid = .{ .x = dec_gx, .y = dec_gy },
                        .block = .{ .x = 128 },
                        .pdl = @import("kernels_ops.zig").pdlEnabled(),
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_gateup_dec1, .{
                .grid = .{ .x = dec_gx, .y = dec_gy },
                .block = .{ .x = 128 },
            }, o.s, &args);
        } else if (n_rows <= win_rows) {
            if (lp.cb_w1 == 2 and lp.state_bits_w1 == 12 and cptFp8DecEnabled()) {
                if (o.f.cpt_gateup_dec_fp8) |f_d| {
                    try cuda.launch.launch(f_d, .{
                        .grid = .{ .x = dec_gx, .y = dec_gy },
                        .block = .{ .x = 64 },
                        .pdl = @import("kernels_ops.zig").pdlEnabled(),
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_gateup_dec, .{
                .grid = .{ .x = dec_gx, .y = dec_gy },
                .block = .{ .x = 64 },
            }, o.s, &args);
        } else if (lp.cb_w1 == 2 and lp.cb_w3 == 2 and lp.state_bits_w1 == 12 and lp.state_bits_w3 == 12) {
            if (cptFp8CtaEnabled() and lp.xq_codes != 0 and lp.xq_scales != 0 and lp.hq_codes != 0 and lp.hq_scales != 0) {
                if (o.f.cpt_gateup_fp8_cta) |f_fp8_cta| {
                    try cuda.launch.launch(f_fp8_cta, .{
                        .grid = .{ .x = cptFp8CtaGridX(lp.inter, 64, max_active, n_rows, lp.topk, cpt_fp8_gu_cta_max_grid) },
                        .block = .{ .x = 256 },
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_gateup_fp8, .{
                .grid = .{ .x = lp.inter / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        } else {
            if (cptPfCtaEnabled() and n_rows > 4) {
                if (o.f.cpt_gateup_cta) |f_cta| {
                    try cuda.launch.launch(f_cta, .{
                        .grid = .{ .x = cptPfCtaGridX(lp.inter, max_active, n_rows, lp.topk) },
                        .block = .{ .x = 256 },
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_gateup, .{
                .grid = .{ .x = lp.inter / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        }
    }

    pub fn cptDown(o: Ops, p: CptDown, max_active: u32, n_rows: u32, topk: u32) !void {
        if (p.hidden == 0 or p.inter == 0 or (p.hidden & 127) != 0 or (p.inter & 127) != 0) return error.Shape;
        if (p.cb == 2 and p.state_bits != 12) return error.Shape;
        if (max_active == 0) return;
        const win_rows = promptWindowRows();
        var lp = p;
        const sm = cptScaleMult();
        if (sm[2] != 1.0) lp.scale_mult_w2 *= sm[2];
        const expert_minor = (lp.meta_w2 != 0);
        const dec_gx: u32 = if (expert_minor) max_active else lp.hidden / 32;
        const dec_gy: u32 = if (expert_minor) lp.hidden / 32 else max_active;
        var args: cuda.Args = .{};
        args.add(lp);
        if (n_rows <= 1 and cptDownDec1Enabled()) {
            try cuda.launch.launch(o.f.cpt_down_dec1, .{
                .grid = .{ .x = dec_gx, .y = dec_gy },
                .block = .{ .x = 128 },
            }, o.s, &args);
        } else if (n_rows <= win_rows) {
            if (lp.cb == 2 and lp.state_bits == 12 and cptFp8DecEnabled()) {
                if (o.f.cpt_down_dec_fp8) |f_d| {
                    try cuda.launch.launch(f_d, .{
                        .grid = .{ .x = dec_gx, .y = dec_gy },
                        .block = .{ .x = 64 },
                        .pdl = @import("kernels_ops.zig").pdlEnabled(),
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_down_dec, .{
                .grid = .{ .x = dec_gx, .y = dec_gy },
                .block = .{ .x = 64 },
            }, o.s, &args);
        } else if (lp.cb == 2 and lp.state_bits == 12) {
            if (cptFp8CtaEnabled() and lp.act_q_codes != 0 and lp.act_q_scales != 0) {
                if (o.f.cpt_down_fp8_cta) |f_fp8_cta| {
                    try cuda.launch.launch(f_fp8_cta, .{
                        .grid = .{ .x = cptFp8CtaGridX(lp.hidden, 128, max_active, n_rows, topk, cpt_fp8_dn_cta_max_grid) },
                        .block = .{ .x = 256 },
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_down_fp8, .{
                .grid = .{ .x = lp.hidden / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        } else {
            if (cptPfCtaEnabled() and n_rows > 4) {
                if (o.f.cpt_down_cta) |f_cta| {
                    try cuda.launch.launch(f_cta, .{
                        .grid = .{ .x = cptPfCtaGridX(lp.hidden, max_active, n_rows, topk) },
                        .block = .{ .x = 256 },
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_down, .{
                .grid = .{ .x = lp.hidden / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        }
    }

    pub fn hotGateUp(o: Ops, p: HotGateUp, max_active: u32, n_rows: u32) !void {
        if (p.n <= 0 or p.k <= 0 or @rem(p.n, 32) != 0 or @rem(p.k, 32) != 0) return error.Shape;
        if (max_active == 0) return;
        var args: cuda.Args = .{};
        args.add(p);
        if (hotCpAsyncEnabled()) {
            if (n_rows <= 16) {
                const t = hotTile(2, .decode);
                const blocks: u64 = @intCast(@divExact(p.n, 32));
                const grid_x: u32 = @intCast(@max(1, @min(@as(u64, max_active) * blocks, 4096)));
                try cuda.launch.launch(o.f.hot_gateup_cta, .{
                    .grid = .{ .x = grid_x },
                    .block = .{ .x = t.threads },
                    .shared = t.smem,
                }, o.s, &args);
            } else {
                if (hotPfCpAsyncEnabled()) {
                    if (o.f.hot_gateup_pf_r4) |f_r4| {
                        const t = hotTileR4(2);
                        const grid_x = hotPfR4GridX(@intCast(p.n), max_active, n_rows, @intCast(@max(p.topk, 1)), 2);
                        try cuda.launch.launch(f_r4, .{
                            .grid = .{ .x = grid_x },
                            .block = .{ .x = t.threads },
                            .shared = t.smem,
                        }, o.s, &args);
                        return;
                    }
                }
                const t = hotTile(2, .prompt);
                const blocks: u64 = (@as(u64, @intCast(p.n)) + t.cols - 1) / t.cols;
                const pairs: u64 = @as(u64, n_rows) * @as(u64, @intCast(@max(p.topk, 1)));
                const max_rtiles: u64 = (pairs + t.pairs - 1) / t.pairs + max_active;
                const grid_x: u32 = @intCast(@max(1, @min(max_rtiles * blocks, 4096)));
                try cuda.launch.launch(o.f.hot_gateup_pf, .{
                    .grid = .{ .x = grid_x },
                    .block = .{ .x = t.threads },
                    .shared = t.smem,
                }, o.s, &args);
            }
            return;
        }
        const warps: u64 = @as(u64, max_active) * @as(u64, @intCast(@divExact(p.n, 32)));
        const grid_x: u32 = @intCast(@max(1, @min((warps + 3) / 4, 4096)));
        try cuda.launch.launch(o.f.hot_gateup, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
        }, o.s, &args);
    }

    pub fn hotDown(o: Ops, p: HotDown, max_active: u32, n_rows: u32, topk: u32) !void {
        if (p.n <= 0 or p.k <= 0 or @rem(p.n, 32) != 0 or @rem(p.k, 32) != 0) return error.Shape;
        if (max_active == 0) return;
        var args: cuda.Args = .{};
        args.add(p);
        if (hotCpAsyncEnabled()) {
            if (n_rows <= 16) {
                const t = hotTile(1, .decode);
                const blocks: u64 = @intCast(@divExact(p.n, 32));
                const grid_x: u32 = @intCast(@max(1, @min(@as(u64, max_active) * blocks, 4096)));
                try cuda.launch.launch(o.f.hot_down_cta, .{
                    .grid = .{ .x = grid_x },
                    .block = .{ .x = t.threads },
                    .shared = t.smem,
                }, o.s, &args);
            } else {
                if (hotPfCpAsyncEnabled()) {
                    if (o.f.hot_down_pf_r4) |f_r4| {
                        const t = hotTileR4(1);
                        const grid_x = hotPfR4GridX(@intCast(p.n), max_active, n_rows, topk, 1);
                        try cuda.launch.launch(f_r4, .{
                            .grid = .{ .x = grid_x },
                            .block = .{ .x = t.threads },
                            .shared = t.smem,
                        }, o.s, &args);
                        return;
                    }
                }
                const t = hotTile(1, .prompt);
                const blocks: u64 = (@as(u64, @intCast(p.n)) + t.cols - 1) / t.cols;
                const pairs: u64 = @as(u64, n_rows) * @as(u64, @max(topk, 1));
                const max_rtiles: u64 = (pairs + t.pairs - 1) / t.pairs + max_active;
                const grid_x: u32 = @intCast(@max(1, @min(max_rtiles * blocks, 4096)));
                try cuda.launch.launch(o.f.hot_down_pf, .{
                    .grid = .{ .x = grid_x },
                    .block = .{ .x = t.threads },
                    .shared = t.smem,
                }, o.s, &args);
            }
            return;
        }
        const warps: u64 = @as(u64, max_active) * @as(u64, @intCast(@divExact(p.n, 32)));
        const grid_x: u32 = @intCast(@max(1, @min((warps + 3) / 4, 4096)));
        try cuda.launch.launch(o.f.hot_down, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
        }, o.s, &args);
    }

    pub fn tally(o: Ops, p: Tally) !void {
        var args: cuda.Args = .{};
        args.add(p);
        try cuda.launch.launch(o.f.tally, .{
            .grid = .{ .x = 1 },
            .block = .{ .x = 256 },
        }, o.s, &args);
    }
};

test "dsv41 cuda sioq: TF_DS_PROMPT_WINDOW_ROWS defaults to 64 and accepts 16..128" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows(null));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows(""));
    try t.expectEqual(@as(u32, 16), parsePromptWindowRows("16"));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows(" 64 "));
    try t.expectEqual(@as(u32, 128), parsePromptWindowRows("128"));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows("15"));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows("129"));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows("bad"));
    // CPT-FP8 persistent CTA grid sizing (144 for BM64xBN64 GateUp, 96 for BM64xBN128 Down)
    try t.expectEqual(@as(u32, 144), cptFp8CtaGridX(2304, 64, 192, 512, 6, cpt_fp8_gu_cta_max_grid));
    try t.expectEqual(@as(u32, 96), cptFp8CtaGridX(5120, 128, 192, 512, 6, cpt_fp8_dn_cta_max_grid));
    try t.expectEqual(@as(u32, 10), cptFp8CtaGridX(128, 64, 4, 8, 2, cpt_fp8_gu_cta_max_grid));
    try t.expectEqual(@as(u32, 1), cptFp8CtaGridX(128, 128, 0, 0, 0, cpt_fp8_dn_cta_max_grid));
}

test "dsv41 cuda sioq: hot cp.async tile smem matches release ExCfg and flags honor defaults" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 26_368), hotTile(2, .decode).smem);
    try t.expectEqual(@as(u32, 17_664), hotTile(1, .decode).smem);
    try t.expectEqual(@as(u32, 69_632), hotTile(2, .prompt).smem);
    try t.expectEqual(@as(u32, 52_224), hotTile(1, .prompt).smem);
    try t.expect(hotTile(2, .prompt).smem <= 101_376);
    try t.expect(hotTile(1, .prompt).smem <= 101_376);
    // Default-false flag (TF_DS_CPT_DOWN_DEC1)
    try t.expect(!parseBoolFlag(null));
    try t.expect(!parseBoolFlag("0"));
    try t.expect(!parseBoolFlag("false"));
    try t.expect(parseBoolFlag("1"));
    try t.expect(parseBoolFlag(" true "));
    // Default-true flags (TF_DS_HOT_CPASYNC, TF_DS_CPT_PF_CTA) with =0 escape hatch
    try t.expect(parseBoolFlagDefault(null, true));
    try t.expect(parseBoolFlagDefault("", true));
    try t.expect(parseBoolFlagDefault("1", true));
    try t.expect(!parseBoolFlagDefault("0", true));
    try t.expect(!parseBoolFlagDefault(" false ", true));
    try t.expect(!parseBoolFlagDefault("off", true));
    // Persistent CPT prefill CTA grid sizing (capped at 96 = 2 CTAs/SM x 48 SMs on GB10)
    try t.expectEqual(@as(u32, 96), cptPfCtaGridX(2304, 192, 512, 6));
    try t.expectEqual(@as(u32, 96), cptPfCtaGridX(5120, 192, 512, 6));
    try t.expectEqual(@as(u32, 10), cptPfCtaGridX(128, 4, 8, 2));
    try t.expectEqual(@as(u32, 1), cptPfCtaGridX(64, 0, 0, 0));
}

test "dsv41 cuda sioq: R4 hot prefill SMEM and grid sizing" {
    const t = std.testing;
    // S-R4-2: hot_{gateup,down}_pf_r4 tiles fit <=48 KiB (2-3 CTAs/SM on GB10)
    const gu_r4 = hotTileR4(2);
    const dn_r4 = hotTileR4(1);
    try t.expectEqual(@as(u32, 64), gu_r4.pairs);
    try t.expectEqual(@as(u32, 64), gu_r4.cols);
    try t.expectEqual(@as(u32, 128), gu_r4.threads);
    try t.expectEqual(@as(u32, 26_752), gu_r4.smem);
    try t.expectEqual(@as(u32, 64), dn_r4.pairs);
    try t.expectEqual(@as(u32, 128), dn_r4.cols);
    try t.expectEqual(@as(u32, 256), dn_r4.threads);
    try t.expectEqual(@as(u32, 35_328), dn_r4.smem);
    try t.expect(gu_r4.smem * 3 <= 101_376);
    try t.expect(dn_r4.smem * 2 <= 101_376);
    try t.expectEqual(@as(u32, 288), hotPfR4GridX(2304, 192, 512, 6, 2));
    try t.expectEqual(@as(u32, 192), hotPfR4GridX(5120, 192, 512, 6, 1));
    try t.expectEqual(@as(u32, 10), hotPfR4GridX(256, 4, 32, 2, 1));
}

test "dsv41 cuda sioq: cptGateUp rejects mismatched cb_w1 != cb_w3 before launch" {
    const t = std.testing;
    const ops: Ops = .{ .f = undefined, .s = undefined };
    const p: CptUp = .{
        .w1 = 0,
        .s1 = 0,
        .w3 = 0,
        .s3 = 0,
        .x = 0,
        .wts = 0,
        .pair_tok = 0,
        .offs = 0,
        .active = 0,
        .nactive = 0,
        .act_out = 0,
        .per_expert_data_w1 = 0,
        .per_expert_data_w3 = 0,
        .per_expert_scale_w1 = 0,
        .per_expert_scale_w3 = 0,
        .hidden = 5120,
        .inter = 2304,
        .nslots = 192,
        .topk = 6,
        .rate_q4_w1 = 8,
        .rate_q4_w3 = 8,
        .state_bits_w1 = 12,
        .state_bits_w3 = 12,
        .cb_w1 = 2,
        .cb_w3 = 1,
        .limit = 10.0,
    };
    try t.expectError(error.Shape, ops.cptGateUp(p, 1, 1));
}

test "dsv41 cuda sioq: TF_DSV41_CPT_SCALE_MULT parses 3-tuple or scalar and fails closed to 1.0" {
    const t = std.testing;
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult(null));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult(""));
    try t.expectEqual([3]f32{ 1.05, 1.05, 1.05 }, parseCptScaleMult("1.05"));
    try t.expectEqual([3]f32{ 1.02, 1.04, 1.08 }, parseCptScaleMult(" 1.02 , 1.04 , 1.08 "));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("1.02,1.04"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("1.0,1.0,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("0,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("-1.0,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("nan,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("inf,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("bad"));
}
