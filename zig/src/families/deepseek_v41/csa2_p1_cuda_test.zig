//! Host unit & contract tests for Wave 2 P1 CUDA:
//!   - 2D TC "Throwaway-Logit" CSA2 Indexer + 12-bit radix topk=512 (0-ULP (score_bits, ~pos) ties)
//!   - GB10 <= 101,376 B SMEM asserts & opt-in enforcement
//!   - Strict >= 8,192 blocks & >= 128 rows gate (DankAttn #51) + decode top-k preserved (ik #3090)
//!   - 64-row slicing past 131K tokens (yasakani #94) + zero [Q, K] HBM scratch
//!   - 8-query BlockUnion shared-KV sparse MLA (<= 1,280 unique records, exact online softmax rescaling,
//!     and automatic overflow fallback to exact per-query path when union > 1,280).

const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const csa2_tc = dk.ops.csa2_tc;
const block = @import("block.zig");
const block_prefill = @import("block_prefill.zig");
const buffers = @import("buffers.zig");
const check = @import("calls_check.zig");
const Config = @import("config.zig").Config;

fn loadWidths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    for (0..40) |L| try w.gm.put(a, @intCast(L), .{ (1 << 3) | (1 << 4), (1 << 3) | (1 << 4) });
    return w;
}

/// Host mirror of `radix12_compact_512` (6-pass 12+10+10+11+11+10 radix select on 64-bit `(score_bits, ~pos)`).
fn hostRadixCompact512(keys: []const u64, out: *[512]u64) u32 {
    std.debug.assert(keys.len > 512);
    const shifts = [_]u6{ 52, 42, 32, 21, 10, 0 };
    const bits = [_]u5{ 12, 10, 10, 11, 11, 10 };
    var hist: [4096]u32 = undefined;
    var prefix: u64 = 0;
    var pmask: u64 = 0;
    var above: u32 = 0;

    for (shifts, bits) |shift, nb| {
        const nbins: usize = @as(usize, 1) << nb;
        const bmask: u64 = nbins - 1;
        @memset(hist[0..nbins], 0);
        for (keys) |k| {
            if (k != 0 and (k & pmask) == prefix) {
                const bin: usize = @intCast((k >> shift) & bmask);
                hist[bin] += 1;
            }
        }
        const need: u32 = 512 - above;
        var run: u32 = 0;
        var chosen: usize = 0;
        var b: usize = nbins;
        while (b > 0) {
            b -= 1;
            if (run + hist[b] >= need) {
                chosen = b;
                break;
            }
            run += hist[b];
        }
        above += run;
        prefix |= @as(u64, chosen) << shift;
        pmask |= bmask << shift;
        if (above + hist[chosen] == 512) break;
    }

    var cursor: usize = 0;
    var min_ord: u32 = std.math.maxInt(u32);
    for (keys) |k| {
        if (k != 0 and (k & pmask) >= prefix) {
            out[cursor] = k;
            const ord: u32 = @intCast(k >> 32);
            if (ord < min_ord) min_ord = ord;
            cursor += 1;
        }
    }
    std.debug.assert(cursor == 512);
    return min_ord;
}

/// Host mirror of `dsv41_csa2_tc_index` streaming throwaway-logit filter (`BN = 64`, `RING_CAP = 1024`).
fn hostStreamingTcTop512(scores: []const f32, out_pos: *[512]i32) void {
    var ring: [1024]u64 = @splat(0);
    var fill: usize = 0;
    var seen: usize = 0;
    var thresh: u32 = 0;

    var k0: usize = 0;
    while (k0 < scores.len) : (k0 += 64) {
        const end = @min(scores.len, k0 + 64);
        for (k0..end) |pos| {
            const ord = csa2_tc.scoreBits(scores[pos]);
            if (seen < 512 or ord > thresh) {
                ring[fill] = csa2_tc.packKey(scores[pos], @intCast(pos));
                fill += 1;
            }
            seen += 1;
        }
        if (fill > 1024 - 64) {
            var compacted: [512]u64 = undefined;
            thresh = hostRadixCompact512(ring[0..fill], &compacted);
            @memcpy(ring[0..512], &compacted);
            fill = 512;
        }
    }
    var kept: [512]u64 = @splat(0);
    if (fill > 512) {
        _ = hostRadixCompact512(ring[0..fill], &kept);
    } else {
        @memcpy(kept[0..fill], ring[0..fill]);
    }
    for (kept, 0..) |k, i| {
        out_pos[i] = if (k == 0) std.math.maxInt(i32) else csa2_tc.unpackPos(k);
    }
    std.mem.sort(i32, out_pos, {}, std.sort.asc(i32));
    for (out_pos) |*p| if (p.* == std.math.maxInt(i32)) {
        p.* = -1;
    };
}

fn hostBruteForceTop512(a: std.mem.Allocator, scores: []const f32, out_pos: *[512]i32) !void {
    const keys = try a.alloc(u64, scores.len);
    defer a.free(keys);
    for (scores, 0..) |s, pos| keys[pos] = csa2_tc.packKey(s, @intCast(pos));
    std.mem.sort(u64, keys, {}, std.sort.desc(u64));
    const take = @min(scores.len, 512);
    for (0..512) |i| out_pos[i] = if (i < take) csa2_tc.unpackPos(keys[i]) else std.math.maxInt(i32);
    std.mem.sort(i32, out_pos, {}, std.sort.asc(i32));
    for (out_pos) |*p| if (p.* == std.math.maxInt(i32)) {
        p.* = -1;
    };
}

/// Host mirror of `dsv41_csa2_block_union_plan` (<= 1,280 unique records, else -1 overflow sentinel).
const HostUnionPlan = struct {
    phys: [1280]i32 = @splat(-1),
    mask: [1280]u8 = @splat(0),
    cnt: i32 = 0,
};

fn hostBlockUnionPlan(sel: [8][]const i32) HostUnionPlan {
    var ht_key: [2048]i32 = @splat(-1);
    var ht_mask: [2048]u8 = @splat(0);
    var unique: usize = 0;

    for (0..8) |q| {
        for (sel[q]) |tk| {
            if (tk < 0) continue;
            var slot: usize = @intCast((@as(u32, @bitCast(tk)) *% 2654435761) & 2047);
            for (0..2048) |_| {
                if (ht_key[slot] == tk) {
                    ht_mask[slot] |= @as(u8, 1) << @intCast(q);
                    break;
                }
                if (ht_key[slot] == -1) {
                    if (unique >= 1280) return .{ .cnt = -1 };
                    ht_key[slot] = tk;
                    ht_mask[slot] = @as(u8, 1) << @intCast(q);
                    unique += 1;
                    break;
                }
                slot = (slot + 1) & 2047;
            }
        }
    }

    var packed_list: [1280]u64 = undefined;
    var n: usize = 0;
    for (0..2048) |i| {
        if (ht_key[i] >= 0) {
            packed_list[n] = (@as(u64, @as(u32, @bitCast(ht_key[i]))) << 8) | ht_mask[i];
            n += 1;
        }
    }
    std.debug.assert(n == unique);
    std.mem.sort(u64, packed_list[0..n], {}, std.sort.asc(u64));

    var res: HostUnionPlan = .{ .cnt = @intCast(n) };
    for (0..n) |i| {
        res.phys[i] = @intCast(packed_list[i] >> 8);
        res.mask[i] = @truncate(packed_list[i]);
    }
    return res;
}

/// Exact per-tile online softmax attention over KV bank `[NK, D]` (no lazy rescaling).
fn exactOnlineSoftmaxQuery(q: []const f32, k_bank: []const []const f32, v_bank: []const []const f32, ids: []const i32, scale: f32, out: []f32) void {
    @memset(out, 0);
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0;
    const tile: usize = 32;
    var t0: usize = 0;
    while (t0 < ids.len) : (t0 += tile) {
        const t1 = @min(ids.len, t0 + tile);
        var s: [32]f32 = @splat(-std.math.inf(f32));
        var tmax: f32 = -std.math.inf(f32);
        for (t0..t1, 0..) |idx, j| {
            const id = ids[idx];
            if (id < 0) continue;
            var dot: f32 = 0;
            for (q, k_bank[@intCast(id)]) |qv, kv| dot += qv * kv;
            s[j] = dot * scale;
            tmax = @max(tmax, s[j]);
        }
        if (tmax == -std.math.inf(f32)) continue;
        const m_new = @max(m, tmax);
        const alpha: f32 = if (m == -std.math.inf(f32)) 0 else @exp(m - m_new);
        for (out) |*ov| ov.* *= alpha;
        var rsum: f32 = 0;
        for (t0..t1, 0..) |idx, j| {
            const id = ids[idx];
            if (id < 0) continue;
            const p = @exp(s[j] - m_new);
            rsum += p;
            for (out, v_bank[@intCast(id)]) |*ov, vv| ov.* += p * vv;
        }
        m = m_new;
        l = l * alpha + rsum;
    }
    if (l > 0) for (out) |*ov| {
        ov.* /= l;
    };
}

/// BlockUnion 8-query shared-KV attention (with exact online softmax rescaling & overflow fallback).
fn blockUnionAttention8(qs: [8][]const f32, k_bank: []const []const f32, v_bank: []const []const f32, sel: [8][]const i32, scale: f32, outs: *[8][]f32) HostUnionPlan {
    const plan = hostBlockUnionPlan(sel);
    if (plan.cnt < 0) {
        // Automatic overflow fallback -> exact per-query path.
        for (0..8) |q| exactOnlineSoftmaxQuery(qs[q], k_bank, v_bank, sel[q], scale, outs[q]);
        return plan;
    }
    var m: [8]f32 = @splat(-std.math.inf(f32));
    var l: [8]f32 = @splat(0);
    for (0..8) |q| @memset(outs[q], 0);
    const u_len: usize = @intCast(plan.cnt);
    var tile_lo: usize = 0;
    while (tile_lo < u_len) : (tile_lo += 32) {
        const tile_hi = @min(u_len, tile_lo + 32);
        for (0..8) |q| {
            const qbit = @as(u8, 1) << @intCast(q);
            var s: [32]f32 = @splat(-std.math.inf(f32));
            var tmax: f32 = -std.math.inf(f32);
            for (tile_lo..tile_hi, 0..) |u, j| {
                if ((plan.mask[u] & qbit) == 0) continue;
                var dot: f32 = 0;
                for (qs[q], k_bank[@intCast(plan.phys[u])]) |qv, kv| dot += qv * kv;
                s[j] = dot * scale;
                tmax = @max(tmax, s[j]);
            }
            if (tmax == -std.math.inf(f32)) continue;
            const m_new = @max(m[q], tmax);
            const alpha: f32 = if (m[q] == -std.math.inf(f32)) 0 else @exp(m[q] - m_new);
            for (outs[q]) |*ov| ov.* *= alpha;
            var rsum: f32 = 0;
            for (tile_lo..tile_hi, 0..) |u, j| {
                if ((plan.mask[u] & qbit) == 0) continue;
                const p = @exp(s[j] - m_new);
                rsum += p;
                for (outs[q], v_bank[@intCast(plan.phys[u])]) |*ov, vv| ov.* += p * vv;
            }
            m[q] = m_new;
            l[q] = l[q] * alpha + rsum;
        }
    }
    for (0..8) |q| if (l[q] > 0) for (outs[q]) |*ov| {
        ov.* /= l[q];
    };
    return plan;
}

test "P1 CUDA: 0-ULP deterministic (score_bits, ~pos) ordering and 12-bit radix topk=512 parity" {
    // 1. Canonical float ordering: -inf < -1 < -0 == +0 < +1 < +inf < NaN, and missing sentinel 0 < -inf.
    const ninf = csa2_tc.scoreBits(-std.math.inf(f32));
    const neg1 = csa2_tc.scoreBits(-1.0);
    const neg0 = csa2_tc.scoreBits(-0.0);
    const pos0 = csa2_tc.scoreBits(0.0);
    const pos1 = csa2_tc.scoreBits(1.0);
    const pinf = csa2_tc.scoreBits(std.math.inf(f32));
    const qnan = csa2_tc.scoreBits(std.math.nan(f32));
    try t.expect(0 < ninf);
    try t.expect(ninf < neg1);
    try t.expect(neg1 < neg0);
    try t.expectEqual(neg0, pos0);
    try t.expect(pos0 < pos1);
    try t.expect(pos1 < pinf);
    try t.expect(pinf < qnan);

    // 2. Deterministic tie-breaking: equal scores strictly prefer lower pos (~pos larger).
    try t.expect(csa2_tc.packKey(3.25, 17) > csa2_tc.packKey(3.25, 18));
    try t.expect(csa2_tc.packKey(-0.0, 0) > csa2_tc.packKey(0.0, 1));
    try t.expectEqual(@as(i32, 12345), csa2_tc.unpackPos(csa2_tc.packKey(-2.5, 12345)));

    // 3. Adversarial 100%-identical-score ties across 10,000 keys -> exact positions 0..511.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const all_tie = try a.alloc(f32, 10_000);
    @memset(all_tie, 1.5);
    var got_tie: [512]i32 = undefined;
    hostStreamingTcTop512(all_tie, &got_tie);
    for (0..512) |i| try t.expectEqual(@as(i32, @intCast(i)), got_tie[i]);

    // 4. Random + heavy-tie + special-float mix over 9,000 keys: streaming 12-bit radix matches brute force 0-ULP!
    var rng = std.Random.DefaultPrng.init(0xD541_C5A2);
    const scores = try a.alloc(f32, 9_000);
    for (scores, 0..) |*s, i| {
        if (i % 97 == 0) {
            s.* = 4.0; // dense ties near top
        } else if (i % 211 == 0) {
            s.* = -0.0;
        } else if (i % 503 == 0) {
            s.* = 0.0;
        } else {
            s.* = rng.random().floatNorm(f32) * 3.0;
        }
    }
    var got: [512]i32 = undefined;
    var want: [512]i32 = undefined;
    hostStreamingTcTop512(scores, &got);
    try hostBruteForceTop512(a, scores, &want);
    try t.expectEqualSlices(i32, &want, &got);
}

test "P1 CUDA: GB10 < 101,376 B SMEM asserts and runtime opt-in refusal" {
    try t.expect(csa2_tc.index_smem <= csa2_tc.gb10_smem_cap);
    try t.expect(csa2_tc.merge_smem <= 49_152);
    try t.expect(csa2_tc.plan_smem <= 49_152);
    try t.expect(csa2_tc.attn_smem <= csa2_tc.gb10_smem_cap);
    try t.expectEqual(@as(u32, 60_800), csa2_tc.index_smem);
    try t.expectEqual(@as(u32, 67_072), csa2_tc.attn_smem);

    // Fake driver verifies resolveCsa2Tc accepts GB10 optin (101,376 B) and refuses smaller SMEM caps.
    const abi = cuda.abi;
    const Fake = struct {
        var optin_calls: usize = 0;
        fn getFunc(out: *abi.Function, _: abi.Module, _: [*:0]const u8) callconv(.c) abi.Result {
            out.* = @ptrFromInt(1);
            return abi.success;
        }
        fn getAttr(out: *c_int, attr: abi.FunctionAttribute, _: abi.Function) callconv(.c) abi.Result {
            out.* = if (attr == .shared_size_bytes) 0 else 256;
            return abi.success;
        }
        fn setAttr(_: abi.Function, attr: abi.FunctionAttribute, _: c_int) callconv(.c) abi.Result {
            if (attr == .max_dynamic_shared_size_bytes) optin_calls += 1;
            return abi.success;
        }
    };
    var drv: cuda.Driver = undefined;
    drv.api.cuModuleGetFunction = Fake.getFunc;
    drv.api.cuFuncGetAttribute = Fake.getAttr;
    drv.api.cuFuncSetAttribute = Fake.setAttr;
    const mod: cuda.Module = .{ .d = &drv, .handle = @ptrFromInt(1) };

    var fns: dk.ops.Functions = undefined;
    Fake.optin_calls = 0;
    try t.expectError(error.SharedMemoryTooSmall, fns.resolveCsa2Tc(mod, csa2_tc.attn_smem - 1));
    try fns.resolveCsa2Tc(mod, csa2_tc.gb10_smem_cap);
    try t.expect(fns.csa2_tc_index != null and fns.csa2_tc_merge != null);
    try t.expect(fns.csa2_block_union_plan != null and fns.csa2_block_union_attn != null);
    try t.expect(Fake.optin_calls >= 2);
}

test "P1 CUDA: strict >= 8,192 blocks & >= 128 rows gate (DankAttn #51) and 64-row >131K slicing (yasakani #94)" {
    // 1. Direct gate truth table.
    try t.expect(!csa2_tc.indexEligible(false, false, true, false, false, 256, 16384, 512)); // default off
    try t.expect(!csa2_tc.indexEligible(true, false, true, false, false, 256, 8191, 512)); // < 8,192 blocks
    try t.expect(!csa2_tc.indexEligible(true, false, true, false, false, 127, 8192, 512)); // < 128 rows
    try t.expect(!csa2_tc.indexEligible(true, true, true, false, false, 256, 16384, 512)); // decode row-mode refused
    try t.expect(!csa2_tc.indexEligible(true, false, true, true, false, 256, 16384, 512)); // candidate source L20
    try t.expect(!csa2_tc.indexEligible(true, false, false, false, true, 256, 16384, 512)); // reindex layer
    try t.expect(csa2_tc.indexEligible(true, false, true, false, false, 128, 8192, 512)); // exact threshold passes!

    // 2. Slicing policy: <= 131K uses up to 256 rows; > 131K strictly slices into 64-row passes.
    try t.expectEqual(@as(i64, 256), csa2_tc.sliceRows(131_072, 2048));
    try t.expectEqual(@as(i64, 64), csa2_tc.sliceRows(131_073, 2048));
    try t.expectEqual(@as(i64, 64), csa2_tc.sliceRows(262_144, 256));

    // 3. Full prefill emitter verification.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try loadWidths(a);
    var layers: [40]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);

    // Below 8,192 blocks (start=8192, n=128 => end=8320 => ratio=2 nvis=4160 < 8192): NEVER engages TC!
    const o_on: block.Options = .{ .limit = 262_144, .rope_rows = 262_144 + 64, .index_tc = true };
    const cs_below = try block_prefill.emitPrefill(a, &cfg, &w, o_on, &layers, 128, 8192, false);
    for (cs_below) |c| try t.expect(!std.mem.eql(u8, c.name, "tf_dsv41_csa2_tc_v1.index_tc"));

    // Past 131K (start=131_072, n=256 => end=131_328 > 131K): engages 64-row slices on L=2,8,14 (3 layers x 4 slices = 12 calls),
    // allocates ZERO L.ix.stream (-256 MiB freed!), and keeps L.ix.tc_ring <= 8 MiB!
    const cs_long = try block_prefill.emitPrefill(a, &cfg, &w, o_on, &layers, 256, 131_072, false);
    var tc_calls: usize = 0;
    for (cs_long) |c| {
        if (std.mem.eql(u8, c.name, "tf_dsv41_csa2_tc_v1.index_tc")) {
            tc_calls += 1;
            // Verify 64-row slice width (arg 8 = rows).
            try t.expectEqual(@as(i64, 64), c.args[8].arg.i);
        }
        // No Triton _stream or glue.stream_merge when TC handles L=2,8,14!
        try t.expect(!std.mem.eql(u8, c.name, "_stream"));
        try t.expect(!std.mem.eql(u8, c.name, "glue.stream_merge"));
    }
    try t.expectEqual(@as(usize, 3 * 4), tc_calls);
    var plan: buffers.Plan = .{ .a = a };
    try plan.add(cs_long);
    try t.expect(!plan.sizes.contains("L.ix.stream"));
    try t.expect(plan.sizes.get("L.ix.tc_ring").? <= (8 << 20));

    // Default (index_tc = false): emits 0 index_tc calls.
    var o_off = o_on;
    o_off.index_tc = false;
    const cs_off = try block_prefill.emitPrefill(a, &cfg, &w, o_off, &layers, 256, 131_072, false);
    for (cs_off) |c| try t.expect(!std.mem.eql(u8, c.name, "tf_dsv41_csa2_tc_v1.index_tc"));

    // Decode window keeps existing CUB/cluster top-k (ik #3090 guardrail): 0 index_tc calls!
    const cs_dec = try block.emit(a, &cfg, &w, o_on, &layers, 8, 32768, false);
    var saw_dec_topk = false;
    for (cs_dec) |c| {
        try t.expect(!std.mem.eql(u8, c.name, "tf_dsv41_csa2_tc_v1.index_tc"));
        if (std.mem.eql(u8, c.name, "tf_dsv41_attn_cuda_v1.topk")) saw_dec_topk = true;
    }
    try t.expect(saw_dec_topk);
}

test "P1 CUDA: BlockUnion 8-query shared-KV exact online softmax & >1,280 overflow fallback" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Build synthetic KV bank (5,000 entries, D=16) with high dynamic range to catch any lazy-rescaling drift.
    const D: usize = 16;
    const NK: usize = 5000;
    var rng = std.Random.DefaultPrng.init(0xB10C_0001);
    const k_bank = try a.alloc([]const f32, NK);
    const v_bank = try a.alloc([]const f32, NK);
    for (0..NK) |i| {
        const kr = try a.alloc(f32, D);
        const vr = try a.alloc(f32, D);
        const boost: f32 = if (i % 73 == 0) 6.0 else 1.0; // forces large max jumps across tiles (exact rescale stress)
        for (kr) |*x| x.* = rng.random().floatNorm(f32) * boost;
        for (vr) |*x| x.* = rng.random().floatNorm(f32);
        k_bank[i] = kr;
        v_bank[i] = vr;
    }
    var qs: [8][]const f32 = undefined;
    var out_bu: [8][]f32 = undefined;
    var out_ref: [8][]f32 = undefined;
    for (0..8) |q| {
        const qr = try a.alloc(f32, D);
        for (qr) |*x| x.* = rng.random().floatNorm(f32);
        qs[q] = qr;
        out_bu[q] = try a.alloc(f32, D);
        out_ref[q] = try a.alloc(f32, D);
    }
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));

    // Case 1: Overlapping 8-query selections (unique = 722 <= 1,280) -> fast BlockUnion path, exact match.
    var sel1: [8][]const i32 = undefined;
    for (0..8) |q| {
        const s = try a.alloc(i32, 512);
        for (0..512) |j| s[j] = @intCast(q * 30 + j);
        sel1[q] = s;
    }
    const p1 = blockUnionAttention8(qs, k_bank, v_bank, sel1, scale, &out_bu);
    try t.expectEqual(@as(i32, 512 + 7 * 30), p1.cnt);
    for (0..8) |q| {
        exactOnlineSoftmaxQuery(qs[q], k_bank, v_bank, sel1[q], scale, out_ref[q]);
        for (out_ref[q], out_bu[q]) |rv, bv| try t.expectApproxEqAbs(rv, bv, 1e-5);
    }

    // Case 2: Exact boundary unique == 1,280 -> accepted (no overflow!), exact match.
    var sel2: [8][]const i32 = undefined;
    for (0..8) |q| {
        const s = try a.alloc(i32, 160);
        for (0..160) |j| s[j] = @intCast(q * 160 + j);
        sel2[q] = s;
    }
    const p2 = blockUnionAttention8(qs, k_bank, v_bank, sel2, scale, &out_bu);
    try t.expectEqual(@as(i32, 1280), p2.cnt);
    for (0..8) |q| {
        exactOnlineSoftmaxQuery(qs[q], k_bank, v_bank, sel2[q], scale, out_ref[q]);
        for (out_ref[q], out_bu[q]) |rv, bv| try t.expectApproxEqAbs(rv, bv, 1e-5);
    }

    // Case 3: Overflow unique == 1,281 (and disjoint 4,096) -> u_cnt == -1 sentinel triggers exact per-query fallback!
    var sel3: [8][]const i32 = undefined;
    for (0..8) |q| {
        const len: usize = if (q == 7) 161 else 160;
        const s = try a.alloc(i32, len);
        for (0..len) |j| s[j] = @intCast(q * 160 + j);
        sel3[q] = s;
    }
    const p3 = blockUnionAttention8(qs, k_bank, v_bank, sel3, scale, &out_bu);
    try t.expectEqual(@as(i32, -1), p3.cnt);
    for (0..8) |q| {
        exactOnlineSoftmaxQuery(qs[q], k_bank, v_bank, sel3[q], scale, out_ref[q]);
        try t.expectEqualSlices(f32, out_ref[q], out_bu[q]); // exact fallback = bit-identical!
    }

    // Emitter wiring check: block_union = true emits plan + attn on all 38 compressed layers, keeps _fused on L0/L1.
    const cfg: Config = .{};
    const w = try loadWidths(a);
    var layers: [40]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    const o_bu: block.Options = .{ .limit = 16384, .rope_rows = 16384 + 64, .block_union = true };
    const cs_bu = try block_prefill.emitPrefill(a, &cfg, &w, o_bu, &layers, 64, 4096, false);
    var plans: usize = 0;
    var attns: usize = 0;
    var fused: usize = 0;
    for (cs_bu) |c| {
        if (std.mem.eql(u8, c.name, "tf_dsv41_csa2_tc_v1.block_union_plan")) plans += 1;
        if (std.mem.eql(u8, c.name, "tf_dsv41_csa2_tc_v1.block_union_attn")) attns += 1;
        if (std.mem.eql(u8, c.name, "_fused")) fused += 1;
    }
    try t.expectEqual(@as(usize, 38), plans);
    try t.expectEqual(@as(usize, 38), attns);
    try t.expectEqual(@as(usize, 2), fused); // L0, L1 SWA-only layers stay on _fused

    // Split-KV pool must keep _fused so longpf.attendBlocks stays intact.
    var o_split = o_bu;
    o_split.pool = .{ .comp_pages = 64, .ik_pages = 64, .pts = 64, .split = true };
    const cs_split = try block_prefill.emitPrefill(a, &cfg, &w, o_split, &layers, 64, 4096, false);
    for (cs_split) |c| {
        try t.expect(!std.mem.eql(u8, c.name, "tf_dsv41_csa2_tc_v1.block_union_plan"));
        try t.expect(!std.mem.eql(u8, c.name, "tf_dsv41_csa2_tc_v1.block_union_attn"));
    }
}

test "P1 CUDA: replay dispatch launches exact grid, threads=256, and GB10 SMEM budgets" {
    const abi = cuda.abi;
    const LaunchRec = struct { gx: u32, gy: u32, bx: u32, shared: u32 };
    const Fake = struct {
        var recs: [8]LaunchRec = undefined;
        var count: usize = 0;
        fn launch(_: abi.Function, gx: u32, gy: u32, _: u32, bx: u32, _: u32, _: u32, shared: u32, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            recs[count] = .{ .gx = gx, .gy = gy, .bx = bx, .shared = shared };
            count += 1;
            return abi.success;
        }
    };
    var drv: cuda.Driver = undefined;
    drv.api.cuLaunchKernel = Fake.launch;
    var k: dk.Kernels = undefined;
    k.ops.csa2_tc_index = .{ .d = &drv, .handle = @ptrFromInt(1) };
    k.ops.csa2_tc_merge = .{ .d = &drv, .handle = @ptrFromInt(2) };
    k.ops.csa2_block_union_plan = .{ .d = &drv, .handle = @ptrFromInt(3) };
    k.ops.csa2_block_union_attn = .{ .d = &drv, .handle = @ptrFromInt(4) };
    const stream: cuda.Stream = .{ .d = &drv, .handle = null };
    var scratch: dk.replay.Scratch = .{ .ptr = 0, .len = 0 };

    const s1 = [_]i64{1};
    const s2 = [_]i64{ 64, 512 };
    const st2 = [_]i64{ 512, 1 };
    const t_i32_1: dk.replay.Tensor = .{ .ptr = 0x1000, .dtype = .i32, .shape = &s1, .stride = &s1 };
    const t_i32_2: dk.replay.Tensor = .{ .ptr = 0x2000, .dtype = .i32, .shape = &s2, .stride = &st2 };
    const t_u8: dk.replay.Tensor = .{ .ptr = 0x3000, .dtype = .u8, .shape = &s2, .stride = &st2 };
    const t_f32: dk.replay.Tensor = .{ .ptr = 0x4000, .dtype = .f32, .shape = &s2, .stride = &st2 };
    const t_bf16: dk.replay.Tensor = .{ .ptr = 0x5000, .dtype = .bf16, .shape = &s2, .stride = &st2 };

    Fake.count = 0;
    // 1. index_tc with nsplits=4 -> launches index (grid=(1, 4), smem=60800) + merge (grid=(64, 1), smem=18688).
    const ok1 = try dk.replay.call(&k, stream, "tf_dsv41_csa2_tc_v1", "index_tc", &.{
        .{ .tensor = t_bf16 },  .{ .tensor = t_f32 },   .{ .tensor = t_u8 },    .none,                .{ .tensor = t_i32_1 },
        .{ .tensor = t_i32_2 }, .{ .tensor = t_i32_2 }, .{ .tensor = t_i32_1 }, .{ .int = 64 },       .{ .int = 16384 },
        .{ .int = 2 },          .{ .int = 0 },          .{ .int = 4 },          .{ .float = 0x1p-6 },
    }, &.{}, &scratch);
    try t.expect(ok1);
    try t.expectEqual(@as(usize, 2), Fake.count);
    try t.expectEqual(LaunchRec{ .gx = 1, .gy = 4, .bx = 256, .shared = csa2_tc.index_smem }, Fake.recs[0]);
    try t.expectEqual(LaunchRec{ .gx = 64, .gy = 1, .bx = 256, .shared = csa2_tc.merge_smem }, Fake.recs[1]);

    // 2. block_union_plan (rows=64 -> 8 groups, smem=32832).
    const ok2 = try dk.replay.call(&k, stream, "tf_dsv41_csa2_tc_v1", "block_union_plan", &.{
        .{ .tensor = t_i32_2 }, .{ .tensor = t_i32_1 }, .none, .{ .tensor = t_i32_2 }, .{ .tensor = t_u8 }, .{ .tensor = t_i32_1 },
        .{ .int = 64 },         .{ .int = 0 },
    }, &.{}, &scratch);
    try t.expect(ok2);
    try t.expectEqual(LaunchRec{ .gx = 8, .gy = 1, .bx = 256, .shared = csa2_tc.plan_smem }, Fake.recs[2]);

    // 3. block_union_attn (rows=64, H=32 -> grid=(8, 8), smem=67072).
    const ok3 = try dk.replay.call(&k, stream, "tf_dsv41_csa2_tc_v1", "block_union_attn", &.{
        .{ .tensor = t_bf16 },  .{ .tensor = t_u8 },    .{ .tensor = t_u8 },    .{ .tensor = t_i32_2 },      .{ .tensor = t_i32_1 },
        .{ .tensor = t_i32_2 }, .{ .tensor = t_u8 },    .{ .tensor = t_i32_1 }, .{ .tensor = t_u8 },         .{ .tensor = t_u8 },
        .{ .tensor = t_i32_1 }, .{ .tensor = t_i32_1 }, .none,                  .{ .tensor = t_f32 },        .{ .tensor = t_f32 },
        .{ .tensor = t_bf16 },  .{ .int = 64 },         .{ .int = 32 },         .{ .int = 8 },               .{ .int = 64 },
        .{ .int = 256 },        .{ .int = 128 },        .{ .int = 0 },          .{ .float = 0.04419417382 },
    }, &.{}, &scratch);
    try t.expect(ok3);
    try t.expectEqual(LaunchRec{ .gx = 8, .gy = 8, .bx = 256, .shared = csa2_tc.attn_smem }, Fake.recs[3]);
}
