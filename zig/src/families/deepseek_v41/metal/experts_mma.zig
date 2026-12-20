//! DeepSeek V4.1 routed experts for prompt chunks on simdgroup MMA or M5 tensor units: tiles, act_quant, gate+up, down.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ex = @import("experts.zig");

pub const Ref = ex.Ref;
pub const Route = ex.Route;
pub const ExpertPtrs = ex.ExpertPtrs;
pub const use = ex.use;
pub const topk = ex.topk;
/// Pair positions of one expert a simdgroup carries (the source's XM_RT).
pub const row_tile = 16;
pub const row_tile_64 = 64;

pub const PrefillMode = enum {
    exact,
    bf16,
    int8_experts,
    int8,
};

pub const Int8Op = struct {
    /// bit 0 (0x1): dense attention projections (wkv, wq_a, wq_b, wo_a, wo_b)
    pub const attn: u32 = 0x1;
    /// bit 1 (0x2): dense shared MLP projections (shared_experts gate/up/down, dense FFN)
    pub const shared: u32 = 0x2;
    /// bit 2 (0x4): routed MoE experts (xi8 / DynaMoE INT8 experts)
    pub const experts: u32 = 0x4;
    /// bit 3 (0x8): remaining dense projections (indexer ix_wq_b, engram wkv, other)
    pub const other: u32 = 0x8;
    pub const all: u32 = 0xF;
};

/// Default row threshold for opt-in INT8 prefill (`TF_DSV41_PREFILL_INT8_MIN_ROWS` remains overridable).
/// Phase 1 B1 alternating A/B/B/A on M5 Ultra: INT8 trails BF16 at 128..2K and crosses over at >= 4K chunks.
pub const default_int8_min_rows: u32 = 2048;

pub const Int8Config = struct {
    mode: PrefillMode = .bf16,
    min_rows: u32 = default_int8_min_rows,
    mask: u32 = 0,

    pub fn defaultMask(mode: PrefillMode) u32 {
        return switch (mode) {
            .exact, .bf16 => 0x0,
            .int8_experts => Int8Op.experts,
            .int8 => Int8Op.all,
        };
    }

    pub fn allow(self: Int8Config, op_bit: u32, rows: u32) bool {
        if (self.mode == .exact or self.mode == .bf16) return false;
        return (self.mask & op_bit) != 0 and rows >= self.min_rows;
    }
};

pub fn parseU32Auto(raw: []const u8) ?u32 {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return null;
    if (s.len > 2 and s[0] == '0' and (s[1] == 'x' or s[1] == 'X')) {
        return std.fmt.parseInt(u32, s[2..], 16) catch null;
    }
    return std.fmt.parseInt(u32, s, 10) catch null;
}

pub fn resolveInt8Config(mode: PrefillMode, min_rows_env: ?[]const u8, mask_env: ?[]const u8) Int8Config {
    const min_rows = if (min_rows_env) |s| (parseU32Auto(s) orelse default_int8_min_rows) else default_int8_min_rows;
    const mask = if (mode == .exact or mode == .bf16)
        0x0
    else if (mask_env) |s|
        (parseU32Auto(s) orelse Int8Config.defaultMask(mode))
    else
        Int8Config.defaultMask(mode);
    return .{ .mode = mode, .min_rows = min_rows, .mask = mask };
}

var int8_env_init = std.atomic.Value(bool).init(false);
var int8_min_rows_cache = std.atomic.Value(u32).init(default_int8_min_rows);
var int8_mask_has_cache = std.atomic.Value(bool).init(false);
var int8_mask_val_cache = std.atomic.Value(u32).init(0);
var prefill_log_once = std.atomic.Value(bool).init(false);

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    return std.mem.span(raw);
}

fn loadInt8Env() struct { min_rows: u32, mask_override: ?u32 } {
    if (!@import("builtin").is_test and int8_env_init.load(.acquire)) {
        return .{
            .min_rows = int8_min_rows_cache.load(.monotonic),
            .mask_override = if (int8_mask_has_cache.load(.monotonic)) int8_mask_val_cache.load(.monotonic) else null,
        };
    }
    const min_rows = if (envSlice("TF_DSV41_PREFILL_INT8_MIN_ROWS")) |s| (parseU32Auto(s) orelse default_int8_min_rows) else default_int8_min_rows;
    const mask_override = if (envSlice("TF_DSV41_PREFILL_INT8_MASK")) |s| parseU32Auto(s) else null;
    if (!@import("builtin").is_test) {
        int8_min_rows_cache.store(min_rows, .monotonic);
        if (mask_override) |m| {
            int8_mask_val_cache.store(m, .monotonic);
            int8_mask_has_cache.store(true, .monotonic);
        } else {
            int8_mask_has_cache.store(false, .monotonic);
        }
        int8_env_init.store(true, .release);
    }
    return .{ .min_rows = min_rows, .mask_override = mask_override };
}

pub fn int8MinRows() u32 {
    return loadInt8Env().min_rows;
}

pub fn int8Config(mode: PrefillMode) Int8Config {
    const env = loadInt8Env();
    const mask = if (mode == .exact or mode == .bf16)
        0x0
    else
        env.mask_override orelse Int8Config.defaultMask(mode);
    return .{ .mode = mode, .min_rows = env.min_rows, .mask = mask };
}

pub fn prefillMode(device: mtl.Device) PrefillMode {
    const mode: PrefillMode = blk: {
        if (!units(device)) break :blk .exact;
        if (std.c.getenv("TF_DSV41_PREFILL_MODE")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.ascii.eqlIgnoreCase(s, "exact")) break :blk .exact;
            if (std.ascii.eqlIgnoreCase(s, "bf16") or std.ascii.eqlIgnoreCase(s, "fp16")) break :blk .bf16;
            if (std.ascii.eqlIgnoreCase(s, "int8_experts") or std.ascii.eqlIgnoreCase(s, "i8_experts")) break :blk .int8_experts;
            if (std.ascii.eqlIgnoreCase(s, "int8") or std.ascii.eqlIgnoreCase(s, "i8")) break :blk .int8;
        }
        if (std.c.getenv("TF_DSV41_EXACT_PREFILL")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) break :blk .exact;
        }
        if (std.c.getenv("TF_DSV41_PREFILL_INT8")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) break :blk .int8;
        }
        break :blk .bf16;
    };
    const cfg = int8Config(mode);
    if (!@import("builtin").is_test and !prefill_log_once.swap(true, .acq_rel)) {
        std.log.info("dsv41 metal: prefill_mode={s}, int8_min_rows={d}, int8_mask=0x{x} (0x1=attn 0x2=shared 0x4=experts 0x8=other)", .{
            @tagName(cfg.mode), cfg.min_rows, cfg.mask,
        });
    }
    return mode;
}

const XmArgs = extern struct { K: u32, N: u32, topk: u32, pairs: u32, limit: f32 };

pub const Call = struct { rows: u32, k: u32 = ex.hidden, n: u32 = ex.width, experts: u32 = ex.experts };

/// Whether this GPU takes the tensor-unit kernels: generation 17 (M5, the one checked) and Metal 4.1 (macOS 27).
pub fn units(device: mtl.Device) bool {
    return device.tensorUnits() and device.generation() == 17 and mtl.objc.osVersion().major >= 27;
}

/// Most tiles a chunk can make: full tiles, plus one partial per active expert.
pub fn maxTiles(c: Call) u32 {
    const pairs = c.rows * topk;
    return pairs / row_tile + @min(c.experts, pairs);
}

pub fn maxTiles64(c: Call) u32 {
    const pairs = c.rows * topk;
    return pairs / row_tile_64 + @min(c.experts, pairs);
}

/// Scratch by buffer: tiles, act_quant codes and scales, act, out, and on tensor units (`u`) down's halves and scales.
pub fn bytes(c: Call, u: bool) [6]usize {
    const pairs = @as(usize, c.rows) * topk;
    const codes = @as(usize, c.rows) * c.k * @as(usize, if (u) 2 else 1);
    const dq = if (u) 2 * pairs * c.n + 4 * pairs * c.n / 32 else 0;
    return .{ 16 * (1 + maxTiles(c)), codes, 4 * @as(usize, c.rows) * c.k / 32, 2 * (pairs * c.n + 1), 2 * (pairs * c.k + 1), dq };
}

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.k % 32 != 0 or c.k == 0 or c.k > 8192 or c.n % 32 != 0 or c.n == 0) return error.BadExpertShape;
}

/// The decode experts source (with `head`, `edits`), then the MMA kernels, and with `u` the tensor-unit kernels.
pub fn source(a: std.mem.Allocator, head: []const u8, edits: []const [2][]const u8, u: bool) ![]u8 {
    const base = try ex.source(a, head, edits);
    defer a.free(base);
    const mma = try std.mem.replaceOwned(u8, a, sources.dsv41.xmma, "#include \"experts.metal\"\n", base);
    if (!u) return mma;
    defer a.free(mma);
    return std.mem.concat(a, u8, &.{ mma, sources.dsv41.xunits });
}

pub const Pipelines = struct {
    tiles: mtl.Pipeline,
    quant: mtl.Pipeline,
    up: mtl.Pipeline,
    down: mtl.Pipeline,
    /// The tensor-unit kernels when the source has them: act_quant to halves, gate+up, down's input halves, down.
    xu: ?[4]mtl.Pipeline = null,
    /// Fast BM=64 BF16 NAX kernels: tiles_64, xbf_gather, xbf_up, xbf_down.
    xbf: ?[4]mtl.Pipeline = null,
    /// Promoted Inactive-SG skip (`mlx #4352`) BF16 NAX kernels: xbf_up_sgskip, xbf_down_sgskip (default on; `TF_DSV41_XBF_INACTIVE_SG_SKIP=0` rollback).
    xbf_sgskip: ?[2]mtl.Pipeline = null,
    use_xbf_sgskip: bool = true,
    /// Opt-in BM=64 BK=128 INT8 NAX kernels: xi8_quant, xi8_quant_gather, xi8_up, xi8_down.
    xi8: ?[4]mtl.Pipeline = null,

    /// The tensor-unit kernels where units() allows them and they build, else the simdgroup ones.
    pub fn load(a: std.mem.Allocator, device: mtl.Device) !Pipelines {
        if (units(device)) {
            const text = try source(a, "", &.{}, true);
            defer a.free(text);
            if (loadSource(device, text, true)) |p| return p else |err| std.log.warn("dsv41 xmma: tensor-unit kernels did not build ({t}); simdgroup kernels run", .{err});
        }
        const text = try source(a, "", &.{}, false);
        defer a.free(text);
        return loadSource(device, text, false);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8, u: bool) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = .{
            .tiles = try mtl.Pipeline.init(device, lib, "tf_dsv41_xm_tiles", false),
            .quant = try mtl.Pipeline.init(device, lib, "tf_dsv41_xm_quant", false),
            .up = try mtl.Pipeline.init(device, lib, "tf_dsv41_xm_up", false),
            .down = try mtl.Pipeline.init(device, lib, "tf_dsv41_xm_down", false),
        };
        errdefer p.deinit();
        if (u) {
            var xu: [4]mtl.Pipeline = undefined;
            var n: usize = 0;
            errdefer for (xu[0..n]) |*q| q.deinit();
            for (&xu, [_][]const u8{ "tf_dsv41_xu_quant", "tf_dsv41_xu_up", "tf_dsv41_xu_dprep", "tf_dsv41_xu_down" }) |*q, name| {
                q.* = try mtl.Pipeline.init(device, lib, name, false);
                n += 1;
            }
            p.xu = xu;
            var xbf: [4]mtl.Pipeline = undefined;
            var nb: usize = 0;
            var xbf_ok = true;
            for (&xbf, [_][]const u8{ "tf_dsv41_xm_tiles_64", "tf_dsv41_xbf_gather", "tf_dsv41_xbf_up", "tf_dsv41_xbf_down" }) |*q, name| {
                if (mtl.Pipeline.init(device, lib, name, false)) |pl| {
                    q.* = pl;
                    nb += 1;
                } else |_| {
                    xbf_ok = false;
                    break;
                }
            }
            if (xbf_ok) p.xbf = xbf else for (xbf[0..nb]) |*q| q.deinit();
            const want_sgskip: bool = blk: {
                const raw = std.c.getenv("TF_DSV41_XBF_INACTIVE_SG_SKIP") orelse break :blk true;
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (s.len == 0) break :blk true;
                break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "no"));
            };
            p.use_xbf_sgskip = want_sgskip;
            if (xbf_ok) {
                const up_sg = mtl.Pipeline.init(device, lib, "tf_dsv41_xbf_up_sgskip", false) catch null;
                const dn_sg = mtl.Pipeline.init(device, lib, "tf_dsv41_xbf_down_sgskip", false) catch null;
                if (up_sg != null and dn_sg != null) {
                    p.xbf_sgskip = .{ up_sg.?, dn_sg.? };
                } else {
                    if (up_sg) |x| x.deinit();
                    if (dn_sg) |x| x.deinit();
                }
            }

            var xi8: [4]mtl.Pipeline = undefined;
            var ni: usize = 0;
            var xi8_ok = true;
            for (&xi8, [_][]const u8{ "tf_dsv41_xi8_quant", "tf_dsv41_xi8_quant_gather", "tf_dsv41_xi8_up", "tf_dsv41_xi8_down" }) |*q, name| {
                if (mtl.Pipeline.init(device, lib, name, false)) |pl| {
                    q.* = pl;
                    ni += 1;
                } else |_| {
                    xi8_ok = false;
                    break;
                }
            }
            if (xi8_ok) p.xi8 = xi8 else for (xi8[0..ni]) |*q| q.deinit();
        }
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.tiles.deinit();
        p.quant.deinit();
        p.up.deinit();
        p.down.deinit();
        if (p.xu) |*xu| for (xu) |*q| q.deinit();
        p.xu = null;
        if (p.xbf) |*xbf| for (xbf) |*q| q.deinit();
        p.xbf = null;
        if (p.xbf_sgskip) |*sgs| for (sgs) |*q| q.deinit();
        p.xbf_sgskip = null;
        if (p.xi8) |*xi8| for (xi8) |*q| q.deinit();
        p.xi8 = null;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

/// The tile table from a plan's slots (`ex.plan`'s layout): entry 0 is the count, then {expert, first, rows}.
pub fn tiles(p: *const Pipelines, e: mtl.ComputeEncoder, r: Route, table: Ref) void {
    e.setPipeline(p.tiles);
    bind(e, &.{ r.slots, r.nslots, table });
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

/// act_quant of the source rows x [rows][k] into codes [rows][k] (lane order; halves on units), scales [rows][k / 32].
pub fn quant(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, codes: Ref, scales: Ref, c: Call) void {
    e.setPipeline(if (p.xu) |xu| xu[0] else p.quant);
    bind(e, &.{ x, codes, scales });
    e.setValue([2]u32{ c.k, c.rows }, 3);
    e.dispatchThreads(mtl.Size.of(c.k / 32, c.rows, 1), mtl.Size.of(32, 1, 1));
}

/// Gate and up with the V4.1 epilogue into act [pair position][width] (bf16, act_quant applied).
pub fn up(p: *const Pipelines, e: mtl.ComputeEncoder, codes: Ref, scales: Ref, table: Ref, r: Route, tile_table: Ref, act: Ref, c: Call) void {
    e.setPipeline(if (p.xu) |xu| xu[1] else p.up);
    bind(e, &.{ codes, scales, table, tile_table, r.pairs, act });
    e.setValue(XmArgs{ .K = c.k, .N = c.n, .topk = topk, .pairs = c.rows * topk, .limit = ex.swiglu_limit }, 6);
    e.setBuffer(r.weights.buf, r.weights.off, 7);
    e.dispatchGroups(mtl.Size.of(c.n / 32, maxTiles(c), 1), mtl.Size.of(if (p.xu != null) 512 else 64, 1, 1));
}

/// Down: act [pair position][width] to out [pair position][hidden]; `c.k` is hidden, `c.n` the width; dq: bytes()[5].
pub fn down(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, dq: Ref, table: Ref, tile_table: Ref, out: Ref, c: Call) void {
    const pairs = c.rows * topk;
    const args = XmArgs{ .K = c.n, .N = c.k, .topk = topk, .pairs = pairs, .limit = 0 };
    if (p.xu) |xu| {
        const ds: Ref = .{ .buf = dq.buf, .off = dq.off + 2 * @as(usize, pairs) * c.n };
        e.setPipeline(xu[2]);
        bind(e, &.{ act, dq, ds });
        e.setValue([2]u32{ c.n, pairs }, 3);
        e.dispatchThreads(mtl.Size.of(c.n / 4, pairs, 1), mtl.Size.of(32, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(xu[3]);
        bind(e, &.{ act, table, tile_table, out });
        e.setValue(args, 4);
        e.setBuffer(dq.buf, dq.off, 5);
        e.setBuffer(ds.buf, ds.off, 6);
        e.dispatchGroups(mtl.Size.of((c.k + 63) / 64, maxTiles(c), 1), mtl.Size.of(512, 1, 1));
        return;
    }
    e.setPipeline(p.down);
    bind(e, &.{ act, table, tile_table, out });
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(c.k / 32, maxTiles(c), 1), mtl.Size.of(32, 1, 1));
}

pub fn xgathBytes(c: Call, u: bool) usize {
    if (!u) return 0;
    const pairs_pad = @as(usize, c.rows) * topk + 64;
    return pairs_pad * c.k * 2;
}

pub fn tiles64(p: *const Pipelines, e: mtl.ComputeEncoder, r: Route, table: Ref) void {
    e.setPipeline(p.xbf.?[0]);
    bind(e, &.{ r.slots, r.nslots, table });
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn gatherBf16(p: *const Pipelines, e: mtl.ComputeEncoder, hq2: Ref, r: Route, xgath: Ref, c: Call) void {
    const pairs = c.rows * topk;
    e.setPipeline(p.xbf.?[1]);
    bind(e, &.{ hq2, r.pairs, xgath });
    e.setValue([4]u32{ c.k, pairs, topk, 0 }, 3);
    e.dispatchGroups(mtl.Size.of((c.k + 255) / 256, pairs, 1), mtl.Size.of(32, 1, 1));
}

pub fn upBf16(p: *const Pipelines, e: mtl.ComputeEncoder, xgath: Ref, table: Ref, r: Route, tile_table: Ref, act: Ref, c: Call) void {
    e.setPipeline(if (p.use_xbf_sgskip and p.xbf_sgskip != null) p.xbf_sgskip.?[0] else p.xbf.?[2]);
    bind(e, &.{ xgath, table, tile_table, r.pairs, act });
    e.setValue(XmArgs{ .K = c.k, .N = c.n, .topk = topk, .pairs = c.rows * topk, .limit = ex.swiglu_limit }, 5);
    e.setBuffer(r.weights.buf, r.weights.off, 6);
    e.dispatchGroups(mtl.Size.of(c.n / 32, maxTiles64(c), 1), mtl.Size.of(128, 1, 1));
}

pub fn downBf16(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, tile_table: Ref, out: Ref, c: Call) void {
    const pairs = c.rows * topk;
    e.setPipeline(if (p.use_xbf_sgskip and p.xbf_sgskip != null) p.xbf_sgskip.?[1] else p.xbf.?[3]);
    bind(e, &.{ act, table, tile_table, out });
    e.setValue(XmArgs{ .K = c.n, .N = c.k, .topk = topk, .pairs = pairs, .limit = 0 }, 4);
    e.dispatchGroups(mtl.Size.of((c.k + 63) / 64, maxTiles64(c), 1), mtl.Size.of(128, 1, 1));
}

pub fn quantI8(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, xi8: Ref, xsc: Ref, rows: u32, k: u32) void {
    e.setPipeline(p.xi8.?[0]);
    bind(e, &.{ x, xi8, xsc });
    e.setValue([2]u32{ k, rows }, 3);
    e.dispatchGroups(mtl.Size.of(k / 128, rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn quantGatherI8(p: *const Pipelines, e: mtl.ComputeEncoder, hq2: Ref, r: Route, xgath: Ref, c: Call) void {
    const pairs = c.rows * topk;
    const pairs_pad = @as(usize, pairs) + 64;
    const xsc: Ref = .{ .buf = xgath.buf, .off = xgath.off + pairs_pad * c.k };
    e.setPipeline(p.xi8.?[1]);
    bind(e, &.{ hq2, r.pairs, xgath, xsc });
    e.setValue([4]u32{ c.k, pairs, topk, 0 }, 4);
    e.dispatchGroups(mtl.Size.of(c.k / 128, pairs, 1), mtl.Size.of(32, 1, 1));
}

pub fn upI8(p: *const Pipelines, e: mtl.ComputeEncoder, xgath: Ref, table: Ref, r: Route, tile_table: Ref, act: Ref, c: Call) void {
    const pairs = c.rows * topk;
    const pairs_pad = @as(usize, pairs) + 64;
    const xsc: Ref = .{ .buf = xgath.buf, .off = xgath.off + pairs_pad * c.k };
    e.setPipeline(p.xi8.?[2]);
    bind(e, &.{ xgath, xsc, table, tile_table, r.pairs, act });
    e.setValue(XmArgs{ .K = c.k, .N = c.n, .topk = topk, .pairs = pairs, .limit = ex.swiglu_limit }, 6);
    e.setBuffer(r.weights.buf, r.weights.off, 7);
    e.dispatchGroups(mtl.Size.of(c.n / 32, maxTiles64(c), 1), mtl.Size.of(128, 1, 1));
}

pub fn downI8(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, dq: Ref, table: Ref, tile_table: Ref, out: Ref, c: Call) void {
    const pairs = c.rows * topk;
    const act_sc: Ref = .{ .buf = dq.buf, .off = dq.off + @as(usize, pairs) * c.n };
    quantI8(p, e, act, dq, act_sc, pairs, c.n);
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(p.xi8.?[3]);
    bind(e, &.{ dq, act_sc, table, tile_table, out });
    e.setValue(XmArgs{ .K = c.n, .N = c.k, .topk = topk, .pairs = pairs, .limit = 0 }, 5);
    e.dispatchGroups(mtl.Size.of((c.k + 63) / 64, maxTiles64(c), 1), mtl.Size.of(128, 1, 1));
}

test "dsv41 metal xbf_sgskip 0-ULP GPU parity vs xbf_up and xbf_down across partial and full tiles" {
    const a = std.testing.allocator;
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    if (!units(dev)) return error.SkipZigTest;
    const queue = try dev.queue();
    defer queue.deinit();
    var p = try Pipelines.load(a, dev);
    defer p.deinit();
    if (p.xbf == null or p.xbf_sgskip == null) return error.SkipZigTest;

    const K: u32 = 256;
    const N: u32 = 128;
    const rows: u32 = 16; // 96 pairs -> tests partial tiles (nr = 1, 7, 16, 17, 32, 48, 63, 64)
    const pairs: u32 = rows * topk;
    const opts = mtl.ResourceOptions.shared;

    const xgath = try dev.buffer(@as(usize, pairs + 64) * K * 2, opts);
    defer xgath.deinit();
    const w1p = try dev.buffer(@as(usize, N) * (K / 2), opts);
    defer w1p.deinit();
    const w1s = try dev.buffer(@as(usize, N) * (K / 32), opts);
    defer w1s.deinit();
    const w3p = try dev.buffer(@as(usize, N) * (K / 2), opts);
    defer w3p.deinit();
    const w3s = try dev.buffer(@as(usize, N) * (K / 32), opts);
    defer w3s.deinit();
    const w2p = try dev.buffer(@as(usize, K) * (N / 2), opts);
    defer w2p.deinit();
    const w2s = try dev.buffer(@as(usize, K) * (N / 32), opts);
    defer w2s.deinit();
    const table = try dev.buffer(@sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    const tiles_buf = try dev.buffer(4 * 16 * 4, opts);
    defer tiles_buf.deinit();
    const pairs_buf = try dev.buffer(@as(usize, pairs) * 4, opts);
    defer pairs_buf.deinit();
    const wts_buf = try dev.buffer(@as(usize, pairs) * 4, opts);
    defer wts_buf.deinit();
    const act_ref = try dev.buffer(@as(usize, pairs) * N * 2, opts);
    defer act_ref.deinit();
    const act_sg = try dev.buffer(@as(usize, pairs) * N * 2, opts);
    defer act_sg.deinit();
    const out_ref = try dev.buffer(@as(usize, pairs) * K * 2, opts);
    defer out_ref.deinit();
    const out_sg = try dev.buffer(@as(usize, pairs) * K * 2, opts);
    defer out_sg.deinit();

    var prng = std.Random.DefaultPrng.init(4352);
    const rnd = prng.random();
    for (xgath.slice(u16, @as(usize, pairs + 64) * K)) |*v| {
        const f: f32 = rnd.floatNorm(f32) * 0.5;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    for ([_]mtl.Buffer{ w1p, w3p, w2p }) |b| rnd.bytes(b.contents()[0..b.length()]);
    for ([_]mtl.Buffer{ w1s, w3s, w2s }) |b| for (b.contents()[0..b.length()]) |*s| {
        s.* = 120 + rnd.uintLessThan(u8, 3);
    };
    table.slice(ExpertPtrs, 1)[0] = .{
        .w1p = w1p.gpuAddress(),
        .w1s = w1s.gpuAddress(),
        .w3p = w3p.gpuAddress(),
        .w3s = w3s.gpuAddress(),
        .w2p = w2p.gpuAddress(),
        .w2s = w2s.gpuAddress(),
    };
    for (pairs_buf.slice(u32, pairs), 0..) |*pr, i| pr.* = @intCast(i);
    for (wts_buf.slice(f32, pairs)) |*w| w.* = 0.25 + rnd.float(f32) * 0.5;

    const dummy = pairs_buf;
    const route: Route = .{
        .ids = .{ .buf = dummy },
        .weights = .{ .buf = wts_buf },
        .slots = .{ .buf = dummy },
        .nslots = .{ .buf = dummy },
        .pairs = .{ .buf = pairs_buf },
        .where = .{ .buf = dummy },
    };
    const call: Call = .{ .rows = rows, .k = K, .n = N, .experts = 1 };

    for ([_]u32{ 1, 7, 16, 17, 32, 33, 48, 63, 64 }) |nr| {
        const tb = tiles_buf.slice([4]u32, 2);
        tb[0] = .{ 1, 0, 0, 0 };
        tb[1] = .{ 0, 0, nr, 0 };
        @memset(act_ref.contents()[0..act_ref.length()], 0);
        @memset(act_sg.contents()[0..act_sg.length()], 0);
        @memset(out_ref.contents()[0..out_ref.length()], 0);
        @memset(out_sg.contents()[0..out_sg.length()], 0);

        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        p.use_xbf_sgskip = false;
        upBf16(&p, enc, .{ .buf = xgath }, .{ .buf = table }, route, .{ .buf = tiles_buf }, .{ .buf = act_ref }, call);
        p.use_xbf_sgskip = true;
        upBf16(&p, enc, .{ .buf = xgath }, .{ .buf = table }, route, .{ .buf = tiles_buf }, .{ .buf = act_sg }, call);
        enc.barrier();
        p.use_xbf_sgskip = false;
        downBf16(&p, enc, .{ .buf = act_ref }, .{ .buf = table }, .{ .buf = tiles_buf }, .{ .buf = out_ref }, call);
        p.use_xbf_sgskip = true;
        downBf16(&p, enc, .{ .buf = act_sg }, .{ .buf = table }, .{ .buf = tiles_buf }, .{ .buf = out_sg }, call);
        enc.end();
        cb.commit();
        cb.wait();

        const n_act: usize = @as(usize, nr) * N;
        const n_out: usize = @as(usize, nr) * K;
        try std.testing.expectEqualSlices(u16, act_ref.slice(u16, n_act), act_sg.slice(u16, n_act));
        try std.testing.expectEqualSlices(u16, out_ref.slice(u16, n_out), out_sg.slice(u16, n_out));
    }
}
