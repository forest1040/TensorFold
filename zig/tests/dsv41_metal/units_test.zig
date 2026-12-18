//! The grouped experts' tensor-unit rule: safe groups sum exactly in any order; on an M5 so does the tensor unit.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");

const xm = pkg.pipelines.xmma;
const testing = std.testing;
const bound: i64 = (1 << 24) - 1;

/// xu_exact's rule on magnitudes in one unit: 12 * sum < 2^24 * the lowest set bit among them.
fn safe(mags: []const u64) bool {
    return use(mags) < 1;
}

/// 12 * sum over 2^24 * the lowest set bit: below 1 is safe.
fn use(mags: []const u64) f64 {
    var bits: u64 = 0;
    var sum: u64 = 0;
    for (mags) |m| bits |= m;
    for (mags) |m| sum += m;
    if (bits == 0) return 0;
    return @as(f64, @floatFromInt(12 * sum)) / @as(f64, @floatFromInt((@as(u64, 1) << 24) * (bits & (~bits +% 1))));
}

/// fp4 E2M1 magnitudes times 2, by code.
const fp4x2 = [8]i64{ 0, 1, 2, 3, 4, 6, 8, 12 };

/// The largest E4M3 magnitude (value * 512) at most v; down's largest value of at most 8 significant bits at most v.
fn e4Floor(v: u64) u64 {
    return @min(leading(v, 4), 229376);
}
fn b8Floor(v: u64) u64 {
    return leading(v, 8);
}
fn leading(v: u64, bits: u6) u64 {
    if (v < @as(u64, 1) << bits) return v;
    const s: u6 = @intCast(64 - @clz(v) - bits);
    return (v >> s) << s;
}

/// A group of 16 rows near the bound (a quarter just past it): magnitudes, signs and fp4 weights, and each row's scale.
const Group = struct {
    mag: [16][32]u64 = undefined,
    sx: [32]i64 = undefined,
    w: [32][32]u8 = undefined,
    exp: [16]i32 = undefined,

    /// Rows share the roles of their positions (top, mid, low, zero) and signs; columns make sums swing and cancel.
    fn make(rng: std.Random, down: bool) Group {
        var g: Group = .{};
        var pos: [32]usize = undefined;
        var rank: [32]usize = undefined;
        for (&pos, 0..) |*p, i| p.* = i;
        rng.shuffle(usize, &pos);
        for (pos, 0..) |p, i| rank[p] = i;
        var role: [32]u8 = @splat(1);
        const top = 1 + rng.uintLessThan(usize, 12);
        const low = 1 + rng.uintLessThan(usize, 4);
        for (pos[0..top]) |p| role[p] = 0;
        for (pos[top .. top + low]) |p| role[p] = 2;
        for (pos[top + low .. @min(32, top + low + rng.uintLessThan(usize, 6))]) |p| role[p] = 3;
        for (&g.sx) |*s| s.* = if (rng.boolean()) 1 else -1;
        const past = rng.uintLessThan(u8, 4) == 0;
        const shift: i32 = if (down) 0 else rng.uintLessThan(u8, 3);
        for (0..16) |r| {
            const d: i64 = switch (rng.uintLessThan(u8, 6)) {
                0, 1 => 1 + rng.uintLessThan(u32, 4),
                2, 3 => 1 + rng.uintLessThan(u32, 2000),
                else => 1 + rng.uintLessThan(u32, 1_000_000),
            };
            var rem: i64 = if (past) @divTrunc(bound + 12 * d, 12) + 1 else @divTrunc(bound - 12 * d, 12);
            const v = &g.mag[r];
            v.* = @splat(0);
            for (0..32) |k| if (role[k] == 2) {
                v[k] = 1 + 2 * @as(u64, rng.uintLessThan(u8, if (down) 4 else 2));
                rem -= @intCast(v[k]);
            };
            var left: usize = 0;
            for (role) |x| left += @intFromBool(x < 2);
            var first = !down;
            for ([_]u8{ 0, 1 }) |want_role| for (0..32) |k| if (role[k] == want_role) {
                const cap: i64 = if (down) (1 << 20) - 1 else 229376;
                const share = @as(f64, @floatFromInt(@max(rem, 0))) / @as(f64, @floatFromInt(left));
                var want: i64 = if (left == 1) rem else @intFromFloat(share * (if (want_role == 0) 1 + rng.float(f64) else rng.float(f64)));
                if (first) want = 229376; // up: one 448 keeps act_quant's scale a power of two, so its codes are these
                first = false;
                want = std.math.clamp(want, 0, @min(@max(rem, 0), cap));
                v[k] = if (down) b8Floor(@intCast(want)) else e4Floor(@intCast(want));
                rem -= @intCast(v[k]);
                left -= 1;
            };
            const top_v = std.mem.max(u64, v);
            g.exp[r] = if (down) 9 - @as(i32, @intCast(63 - @clz(top_v))) else shift - 9;
        }
        var big: usize = 0;
        for (0..32) |k| if (role[k] == 0 and g.mag[0][k] > g.mag[0][big]) {
            big = k;
        };
        for (0..32) |n| {
            const split = rng.uintLessThan(usize, 32);
            for (0..32) |k| {
                const t: i64 = switch (n % 8) {
                    0 => 1,
                    1 => if (rng.boolean()) 1 else -1,
                    2 => if (k < 16) 1 else -1,
                    3 => if ((k / 8) % 2 == 0) 1 else -1,
                    4 => if (rank[k] < 16) 1 else -1,
                    5 => if (k < split) 1 else -1,
                    6 => if (role[k] == 0) 1 else if (role[k] == 2 or rng.uintLessThan(u8, 3) == 0) -1 else 1,
                    else => if (k == big) -1 else 1,
                };
                const code: u8 = if (role[k] == 2) (if (rng.boolean()) 1 else 3) else (if (rng.uintLessThan(u8, 5) == 0) 6 else 7);
                g.w[n][k] = code | @as(u8, if (g.sx[k] * t < 0) 8 else 0);
            }
        }
        return g;
    }

    fn value(g: *const Group, r: usize, k: usize) f32 {
        return std.math.ldexp(@as(f32, @floatFromInt(g.sx[k] * @as(i64, @intCast(g.mag[r][k])))), g.exp[r]);
    }

    /// The exact sum of row r times column n, in units of 2^(exp - 1) (the fp4 values are halves of fp4x2).
    fn exact(g: *const Group, r: usize, n: usize) i64 {
        var s: i64 = 0;
        for (0..32) |k| {
            const c = g.w[n][k];
            const w = fp4x2[c & 7] * @as(i64, if (c & 8 != 0) -1 else 1);
            s += g.sx[k] * @as(i64, @intCast(g.mag[r][k])) * w;
        }
        return s;
    }
};

test "dsv41 metal units: a safe group's fp32 sum is exact in every order; past the bound some order rounds" {
    var prng = std.Random.DefaultPrng.init(0x5afe);
    const rng = prng.random();
    var safe_rows: usize = 0;
    var past_rows: usize = 0;
    var rounded: usize = 0;
    for (0..200) |gi| {
        const g = Group.make(rng, gi % 2 == 1);
        for (0..16) |r| {
            const ok = safe(&g.mag[r]);
            if (ok) safe_rows += 1 else past_rows += 1;
            for (0..32) |n| {
                const want = std.math.ldexp(@as(f64, @floatFromInt(g.exact(r, n))), g.exp[r] - 1);
                var terms: [32]f32 = undefined;
                for (&terms, 0..) |*t, k| {
                    const c = g.w[n][k];
                    t.* = g.value(r, k) * @as(f32, @floatFromInt(fp4x2[c & 7])) * 0.5 * @as(f32, if (c & 8 != 0) -1 else 1);
                }
                var differs = false;
                for (0..6) |o| {
                    if (o > 0) rng.shuffle(f32, &terms);
                    var s: f32 = 0;
                    for (terms) |t| s += t;
                    if (@as(f64, s) != want) differs = true;
                }
                if (ok) try testing.expect(!differs);
                rounded += @intFromBool(differs);
            }
        }
    }
    std.debug.print("PASS dsv41 metal units rule: {d} safe rows exact in 6 orders of every sum; {d} rows past the bound, {d} sums rounding in some order\n", .{ safe_rows, past_rows, rounded });
    try testing.expect(rounded > 0);
}

/// Group g's sums before the scale fma: the tensor unit as xu_chain runs it, decode's fmas as its fallback does.
const probe =
    \\template <bool FP8>
    \\inline void xu_probe(device const half* xh, device const float* sb, device const bfloat* bb, device const uchar* w,
    \\                     device float* tu, device float* ch, uint lane, uint g) {
    \\  matmul2d<xu_shape, execution_simdgroup> op;
    \\  xu_wt wt((device uchar*)(w + 512 * g), dextents<int32_t, 2>(32, 32));
    \\  const short2 home = xu_home(lane);
    \\  const uint hx = home.x, hy = home.y;
    \\  const uint4 x0 = *(device const uint4*)(xh + 512 * g + 32 * hy + 2 * hx);
    \\  const uint4 x1 = *(device const uint4*)(xh + 512 * g + 32 * (hy + 8) + 2 * hx);
    \\  auto wg = wt.slice<32, 32>(0, 0);
    \\  auto left = op.get_left_input_cooperative_tensor<half, metal_fp4_e2m1_format, float>();
    \\  auto acc = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
    \\                                                   metal::remove_addrspace_t<decltype(wg)>, float>();
    \\  for (int i = 0; i < 16; ++i) {
    \\    const uint j = (i & 3) + 4 * (i >> 3);
    \\    left[i] = as_type<half2>(((i >> 2) & 1 ? x1 : x0)[j >> 1])[j & 1];
    \\  }
    \\  op.run(left, wg, acc);
    \\  for (int i = 0; i < 16; ++i) {
    \\    const uint row = hy + 8 * ((i >> 2) & 1), col = hx + (i & 3) + 16 * (i >> 3);
    \\    tu[512 * g + 32 * row + col] = acc[i] * (FP8 ? 0x1p-14f : fabs(sb[16 * g + row]) * 0x1p-14f);
    \\  }
    \\  for (uint o = lane; o < 512; o += 32)
    \\    ch[512 * g + o] = xu_exact_sum<FP8>(w + 512 * g + 16 * (o % 32), xh + 512 * g + 32 * (o / 32), bb + 512 * g + 32 * (o / 32));
    \\}
    \\kernel void xu_probe_up(device const half* xh [[buffer(0)]], device const float* sb [[buffer(1)]],
    \\    device const bfloat* bb [[buffer(2)]], device const uchar* w [[buffer(3)]], device float* tu [[buffer(4)]],
    \\    device float* ch [[buffer(5)]], uint lane [[thread_index_in_simdgroup]], uint g [[threadgroup_position_in_grid]]) {
    \\  xu_probe<true>(xh, sb, bb, w, tu, ch, lane, g);
    \\}
    \\kernel void xu_probe_down(device const half* xh [[buffer(0)]], device const float* sb [[buffer(1)]],
    \\    device const bfloat* bb [[buffer(2)]], device const uchar* w [[buffer(3)]], device float* tu [[buffer(4)]],
    \\    device float* ch [[buffer(5)]], uint lane [[thread_index_in_simdgroup]], uint g [[threadgroup_position_in_grid]]) {
    \\  xu_probe<false>(xh, sb, bb, w, tu, ch, lane, g);
    \\}
;

const Tally = struct { sums: usize = 0, tu: usize = 0, chain: usize = 0, apart: usize = 0, near: usize = 0 };

test "dsv41 metal units: near the bound, the tensor unit and decode's fmas give every safe group's exact sum" {
    const device = try mtl.Device.init();
    if (!xm.units(device)) return error.SkipZigTest;
    const queue = try device.queue();
    const a = testing.allocator;
    const units = try xm.source(a, "", &.{}, true);
    defer a.free(units);
    const text = try std.mem.concat(a, u8, &.{ units, probe });
    defer a.free(text);
    const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const names = [_][]const u8{ "tf_dsv41_xu_quant", "tf_dsv41_xu_dprep", "xu_probe_up", "xu_probe_down" };
    var pipes: [4]mtl.Pipeline = undefined;
    for (&pipes, names) |*p, name| p.* = try mtl.Pipeline.init(device, lib, name, false);
    defer for (pipes) |p| p.deinit();
    const G = 8192;
    const sh = mtl.ResourceOptions.shared;
    const bufs = [_]usize{ 2 * 512 * G, 2 * 512 * G, 4 * 16 * G, 512 * G, 4 * 512 * G, 4 * 512 * G };
    var b: [6]mtl.Buffer = undefined; // bf16 rows, halves, block scales, weights, tensor unit, chain
    for (&b, bufs) |*x, len| x.* = try device.buffer(len, sh);
    defer for (b) |x| x.deinit();
    const groups = try a.alloc(Group, G);
    defer a.free(groups);
    const batches = if (std.c.getenv("TF_DSV41_UNITS_BATCHES")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 2 else 2;
    var prng = std.Random.DefaultPrng.init(0xb0e2);
    const rng = prng.random();
    var flags: usize = 0;
    var tallies: [2][2]Tally = @splat(@splat(.{})); // [layout][safe]
    for (0..2 * batches) |bi| {
        const down = bi % 2 == 1;
        const rows = b[0].slice(u16, 512 * G);
        const wts = b[3].slice(u8, 512 * G);
        for (groups, 0..) |*g, gi| {
            g.* = Group.make(rng, down);
            for (0..16) |r| for (0..32) |k| {
                rows[512 * gi + 32 * r + k] = @truncate(@as(u32, @bitCast(g.value(r, k))) >> 16);
            };
            for (0..32) |n| for (0..16) |j| {
                wts[512 * gi + 16 * n + j] = g.w[n][2 * j] | g.w[n][2 * j + 1] << 4;
            };
        }
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pipes[if (down) 1 else 0]);
        for (0..3) |i| e.setBuffer(b[i], 0, i);
        e.setValue([2]u32{ 32, 16 * G }, 3);
        e.dispatchThreads(mtl.Size.of(if (down) 8 else 1, 16 * G, 1), mtl.Size.of(32, 1, 1));
        e.setPipeline(pipes[if (down) 3 else 2]);
        for ([_]usize{ 1, 2, 0, 3, 4, 5 }, 0..) |buf, i| e.setBuffer(b[buf], 0, i);
        e.dispatchGroups(mtl.Size.of(G, 1, 1), mtl.Size.of(32, 1, 1));
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("command buffer failed: {s}\n", .{msg});
            return error.CommandBufferFailed;
        }
        const scales = b[2].slice(f32, 16 * G);
        const tu = b[4].slice(f32, 512 * G);
        const chain = b[5].slice(f32, 512 * G);
        for (groups, 0..) |*g, gi| for (0..16) |r| {
            const ok = !std.math.signbit(scales[16 * gi + r]);
            flags += @intFromBool(ok != safe(&g.mag[r]));
            const t = &tallies[@intFromBool(down)][@intFromBool(ok)];
            t.near += @intFromBool(ok and use(&g.mag[r]) >= 0.999);
            for (0..32) |n| {
                const exact = std.math.ldexp(@as(f64, @floatFromInt(g.exact(r, n))), (if (down) g.exp[r] else -9) - 1 - 14);
                const want: f32 = @floatCast(exact);
                const o = 512 * gi + 32 * r + n;
                t.sums += 1;
                t.tu += @intFromBool(@as(u32, @bitCast(tu[o])) != @as(u32, @bitCast(want)));
                t.chain += @intFromBool(@as(u32, @bitCast(chain[o])) != @as(u32, @bitCast(want)));
                t.apart += @intFromBool(@as(u32, @bitCast(tu[o])) != @as(u32, @bitCast(chain[o])));
            }
        };
    }
    for (tallies, [_][]const u8{ "up (act_quant codes)", "down (dprep halves)" }) |l, name| {
        std.debug.print("PASS dsv41 metal units near the bound, {s}: safe {d} sums ({d} rows within 0.1% of it), tensor unit vs exact {d}, chain vs exact {d}; past the bound {d} sums, tensor unit vs chain {d}\n", .{ name, l[1].sums, l[1].near, l[1].tu, l[1].chain, l[0].sums, l[0].apart });
        try testing.expectEqual(@as(usize, 0), l[1].tu + l[1].chain);
        try testing.expect(l[0].apart > 0);
    }
    try testing.expectEqual(@as(usize, 0), flags);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

fn cosineAndRelErr(ref: []const u16, got: []const u16) struct { cos: f64, rel_l2: f64, max_abs: f64 } {
    var dot: f64 = 0;
    var nr: f64 = 0;
    var ng: f64 = 0;
    var diff2: f64 = 0;
    var max_a: f64 = 0;
    for (ref, got) |rb, gb| {
        const r: f64 = bf16ToF32(rb);
        const g: f64 = bf16ToF32(gb);
        dot += r * g;
        nr += r * r;
        ng += g * g;
        const d = @abs(r - g);
        diff2 += d * d;
        if (d > max_a) max_a = d;
    }
    const denom = @sqrt(nr * ng);
    return .{
        .cos = if (denom > 0) dot / denom else 1.0,
        .rel_l2 = if (nr > 0) @sqrt(diff2 / nr) else 0.0,
        .max_abs = max_a,
    };
}

fn cosineAndRelErrBfVsF16(ref_bf: []const u16, got_f16: []const f16) struct { cos: f64, rel_l2: f64, max_abs: f64 } {
    var dot: f64 = 0;
    var nr: f64 = 0;
    var ng: f64 = 0;
    var diff2: f64 = 0;
    var max_a: f64 = 0;
    for (ref_bf, got_f16) |rb, gh| {
        const r: f64 = bf16ToF32(rb);
        const g: f64 = @floatCast(gh);
        dot += r * g;
        nr += r * r;
        ng += g * g;
        const d = @abs(r - g);
        diff2 += d * d;
        if (d > max_a) max_a = d;
    }
    const denom = @sqrt(nr * ng);
    return .{
        .cos = if (denom > 0) dot / denom else 1.0,
        .rel_l2 = if (nr > 0) @sqrt(diff2 / nr) else 0.0,
        .max_abs = max_a,
    };
}

test "dsv41 metal fast prefill parity & speed: fp8_mma + experts_mma (exact vs bf16 vs int8)" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    if (!xm.units(device)) return error.SkipZigTest;
    const queue = try device.queue();

    // 1. Dense FP8 projection: R=4096, K=5120, N=2304 (matches 4K prefill chunk!)
    {
        var fp8p = try pkg.pipelines.fp8_mma.Pipelines.load(device);
        defer fp8p.deinit();
        try testing.expect(fp8p.fp16_bf16 != null);
        try testing.expect(fp8p.x_to_fp16 != null);
        try testing.expect(fp8p.w_to_fp16 != null);
        try testing.expect(fp8p.quant_i8 != null);
        try testing.expect(fp8p.w_to_i8 != null);
        try testing.expect(fp8p.i8_bf16 != null);

        const R: u32 = 4096;
        const K: u32 = 5120;
        const N: u32 = 2304;
        const sh = mtl.ResourceOptions.shared;
        var bx = try device.buffer(2 * @as(usize, R) * K, sh);
        defer bx.deinit();
        var bw = try device.buffer(@as(usize, N) * K, sh);
        defer bw.deinit();
        var bs = try device.buffer(@as(usize, N / 32) * (K / 32), sh);
        defer bs.deinit();
        var bxh = try device.buffer(2 * @as(usize, R) * K, sh);
        defer bxh.deinit();
        var bxsc = try device.buffer(4 * @as(usize, R) * (K / 128), sh);
        defer bxsc.deinit();
        var bwtmp = try device.buffer(pkg.pipelines.fp8_mma.w_tmp_bytes, sh);
        defer bwtmp.deinit();
        var by_ex = try device.buffer(2 * @as(usize, R) * N, sh);
        defer by_ex.deinit();
        var by_bf = try device.buffer(2 * @as(usize, R) * N, sh);
        defer by_bf.deinit();
        var by_i8 = try device.buffer(2 * @as(usize, R) * N, sh);
        defer by_i8.deinit();

        var prng = std.Random.DefaultPrng.init(0x51a7);
        const rng = prng.random();
        for (bx.slice(u16, R * K)) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
        for (bw.slice(u8, N * K)) |*v| {
            // valid non-NaN E4M3 codes (0..0x7E with random sign)
            const mag = rng.uintLessThan(u8, 0x70);
            v.* = mag | (if (rng.boolean()) @as(u8, 0x80) else 0);
        }
        for (bs.slice(u8, (N / 32) * (K / 32))) |*v| v.* = @intCast(117 + rng.uintLessThan(u8, 6));

        const call: pkg.pipelines.fp8_mma.Call = .{ .k = K, .n = N, .rows = R, .out = .bf16 };
        const runMode = struct {
            fn go(q: mtl.Queue, p: *const pkg.pipelines.fp8_mma.Pipelines, mode: u8, x: mtl.Buffer, w: mtl.Buffer, s: mtl.Buffer, y: mtl.Buffer, xh: mtl.Buffer, xsc: mtl.Buffer, wtmp: mtl.Buffer, c: pkg.pipelines.fp8_mma.Call) !f64 {
                // 1 warm + 3 timed
                var best_ms: f64 = 1e9;
                for (0..4) |it| {
                    const cb = q.commandBuffer();
                    const e = cb.compute(.serial);
                    switch (mode) {
                        0 => try pkg.pipelines.fp8_mma.encode(p, e, .{ .buf = x }, .{ .buf = w }, .{ .buf = s }, .{ .buf = y }, c),
                        1 => try pkg.pipelines.fp8_mma.encodeFast(p, e, .{ .buf = x }, .{ .buf = w }, .{ .buf = s }, .{ .buf = y }, .{ .buf = xh }, .{ .buf = wtmp }, c),
                        else => try pkg.pipelines.fp8_mma.encodeInt8(p, e, .{ .buf = x }, .{ .buf = w }, .{ .buf = s }, .{ .buf = y }, .{ .buf = xh }, .{ .buf = xsc }, .{ .buf = wtmp }, c),
                    }
                    e.end();
                    cb.commit();
                    cb.wait();
                    if (cb.failure()) |msg| {
                        std.debug.print("fp8 mode {d} CB failed: {s}\n", .{ mode, msg });
                        return error.CommandBufferFailed;
                    }
                    if (it > 0) best_ms = @min(best_ms, cb.gpuSeconds() * 1e3);
                }
                return best_ms;
            }
        }.go;

        const t_ex = try runMode(queue, &fp8p, 0, bx, bw, bs, by_ex, bxh, bxsc, bwtmp, call);
        const t_bf = try runMode(queue, &fp8p, 1, bx, bw, bs, by_bf, bxh, bxsc, bwtmp, call);
        const t_i8 = try runMode(queue, &fp8p, 2, bx, bw, bs, by_i8, bxh, bxsc, bwtmp, call);

        const s_bf = cosineAndRelErr(by_ex.slice(u16, R * N), by_bf.slice(u16, R * N));
        const s_i8 = cosineAndRelErr(by_ex.slice(u16, R * N), by_i8.slice(u16, R * N));
        const flops: f64 = 2.0 * @as(f64, R) * @as(f64, N) * @as(f64, K);
        std.debug.print(
            "FP8_MMA ({d}x{d}x{d}):\n  exact={d:.3}ms ({d:.1} TFLOPs)\n  fp16 ={d:.3}ms ({d:.2}x, {d:.1} TFLOPs, cos={d:.6}, relL2={d:.5})\n  int8 ={d:.3}ms ({d:.2}x, {d:.1} TOPS,   cos={d:.6}, relL2={d:.5})\n",
            .{ R, N, K, t_ex, flops / (t_ex * 1e9), t_bf, t_ex / t_bf, flops / (t_bf * 1e9), s_bf.cos, s_bf.rel_l2, t_i8, t_ex / t_i8, flops / (t_i8 * 1e9), s_i8.cos, s_i8.rel_l2 },
        );
        try testing.expect(s_bf.cos > 0.99999);
        try testing.expect(s_bf.rel_l2 < 0.005);
        try testing.expect(s_i8.cos > 0.999);
        try testing.expect(s_i8.rel_l2 < 0.03);
    }

    // 2. Routed MXFP4 Experts: R=256, topk=6, experts=24 (avg 64 pairs/expert!), K=5120, N=2304
    {
        var xp = try xm.Pipelines.load(a, device);
        defer xp.deinit();
        var exp = try pkg.pipelines.experts.Pipelines.load(a, device);
        defer exp.deinit();
        try testing.expect(xp.xu != null);
        try testing.expect(xp.xbf != null);
        try testing.expect(xp.xi8 != null);

        const R: u32 = 256;
        const K: u32 = 5120;
        const N: u32 = 2304;
        const E: u32 = 24;
        const P: u32 = R * xm.topk;
        const sh = mtl.ResourceOptions.shared;

        var bhn2 = try device.buffer(2 * @as(usize, R) * K, sh);
        defer bhn2.deinit();
        var bhq2 = try device.buffer(2 * @as(usize, R) * K, sh);
        defer bhq2.deinit();
        var bpicks = try device.buffer(4 * P, sh);
        defer bpicks.deinit();
        var bwts = try device.buffer(4 * P, sh);
        defer bwts.deinit();
        var bslots = try device.buffer(12 * P, sh);
        defer bslots.deinit();
        var bnslots = try device.buffer(4, sh);
        defer bnslots.deinit();
        var bpairs = try device.buffer(4 * P, sh);
        defer bpairs.deinit();
        var bwhere = try device.buffer(4 * P, sh);
        defer bwhere.deinit();

        const xb = xm.bytes(.{ .rows = R, .k = K, .n = N, .experts = E }, true);
        var btiles = try device.buffer(xb[0], sh);
        defer btiles.deinit();
        var bxc = try device.buffer(xb[1], sh);
        defer bxc.deinit();
        var bxs = try device.buffer(xb[2], sh);
        defer bxs.deinit();
        var bdq = try device.buffer(xb[5], sh);
        defer bdq.deinit();
        var bxgath = try device.buffer(xm.xgathBytes(.{ .rows = R, .k = K, .n = N, .experts = E }, true), sh);
        defer bxgath.deinit();
        var bact_ex = try device.buffer(xb[3], sh);
        defer bact_ex.deinit();
        var bact_bf = try device.buffer(xb[3], sh);
        defer bact_bf.deinit();
        var bact_i8 = try device.buffer(xb[3], sh);
        defer bact_i8.deinit();
        var beout_ex = try device.buffer(xb[4], sh);
        defer beout_ex.deinit();
        var beout_bf = try device.buffer(xb[4], sh);
        defer beout_bf.deinit();
        var beout_i8 = try device.buffer(xb[4], sh);
        defer beout_i8.deinit();

        // Allocate 1 shared backing MXFP4 weight template aliased across E experts (or distinct? 4 distinct templates fit in 75 MB!)
        const TPL: usize = 4;
        const wp_bytes: usize = @as(usize, N) * (K / 2);
        const ws_bytes: usize = @as(usize, N) * (K / 32);
        const w2p_bytes: usize = @as(usize, K) * (N / 2);
        const w2s_bytes: usize = @as(usize, K) * (N / 32);
        const stride: usize = wp_bytes + ws_bytes + wp_bytes + ws_bytes + w2p_bytes + w2s_bytes;
        var bwbuf = try device.buffer(TPL * stride, sh);
        defer bwbuf.deinit();
        var btbl = try device.buffer(E * @sizeOf(xm.ExpertPtrs), sh);
        defer btbl.deinit();

        var prng = std.Random.DefaultPrng.init(0xc0de);
        const rng = prng.random();
        // Use exact E4M3-representable multiples of 0.25 in [-1.5, +1.5] so act_quant(hn2) == hn2 bit-for-bit!
        for (bhn2.slice(u16, R * K), bhq2.slice(u16, R * K)) |*v, *q| {
            const iv: i32 = @as(i32, rng.intRangeAtMost(i8, -6, 6));
            const b = f32ToBf16(@as(f32, @floatFromInt(iv)) * 0.25);
            v.* = b;
            q.* = b;
        }
        for (0..R) |r| {
            for (0..xm.topk) |k| {
                bpicks.slice(u32, P)[r * xm.topk + k] = @intCast((r * 7 + k * 3) % E);
                bwts.slice(f32, P)[r * xm.topk + k] = 0.25 + 0.1 * @as(f32, @floatFromInt(k));
            }
        }
        for (0..TPL) |t| {
            const base = t * stride;
            const raw = bwbuf.slice(u8, TPL * stride);
            for (raw[base .. base + wp_bytes]) |*b| b.* = rng.int(u8);
            for (raw[base + wp_bytes .. base + wp_bytes + ws_bytes]) |*b| b.* = @intCast(120 + rng.uintLessThan(u8, 4));
            const o3 = base + wp_bytes + ws_bytes;
            for (raw[o3 .. o3 + wp_bytes]) |*b| b.* = rng.int(u8);
            for (raw[o3 + wp_bytes .. o3 + wp_bytes + ws_bytes]) |*b| b.* = @intCast(120 + rng.uintLessThan(u8, 4));
            const o2 = o3 + wp_bytes + ws_bytes;
            for (raw[o2 .. o2 + w2p_bytes]) |*b| b.* = rng.int(u8);
            for (raw[o2 + w2p_bytes .. o2 + w2p_bytes + w2s_bytes]) |*b| b.* = @intCast(120 + rng.uintLessThan(u8, 4));
        }
        const gpu_base = bwbuf.gpuAddress();
        const tbl = btbl.slice(xm.ExpertPtrs, E);
        for (0..E) |ei| {
            const off = (ei % TPL) * stride;
            tbl[ei] = .{
                .w1p = gpu_base + off,
                .w1s = gpu_base + off + wp_bytes,
                .w3p = gpu_base + off + wp_bytes + ws_bytes,
                .w3s = gpu_base + off + 2 * wp_bytes + ws_bytes,
                .w2p = gpu_base + off + 2 * (wp_bytes + ws_bytes),
                .w2s = gpu_base + off + 2 * (wp_bytes + ws_bytes) + w2p_bytes,
            };
        }

        const route: xm.Route = .{
            .ids = .{ .buf = bpicks },
            .weights = .{ .buf = bwts },
            .slots = .{ .buf = bslots },
            .nslots = .{ .buf = bnslots },
            .pairs = .{ .buf = bpairs },
            .where = .{ .buf = bwhere },
        };
        const call: xm.Call = .{ .rows = R, .k = K, .n = N, .experts = E };
        const dcall: pkg.pipelines.experts.Call = .{ .rows = R, .k = K, .n = N, .experts = E };

        // Run route plan once
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            pkg.pipelines.experts.plan(&exp, e, route, dcall);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.debug.print("setup CB failed: {s}\n", .{msg});
                return error.CommandBufferFailed;
            }
        }

        const runEx = struct {
            fn go(q: mtl.Queue, p: *const xm.Pipelines, mode: u8, bw: mtl.Buffer, tblb: mtl.Buffer, hn2: mtl.Buffer, hq2: mtl.Buffer, rt: xm.Route, tiles: mtl.Buffer, xc: mtl.Buffer, xs: mtl.Buffer, dq: mtl.Buffer, xgath: mtl.Buffer, act: mtl.Buffer, eout: mtl.Buffer, c: xm.Call) !struct { up: f64, dn: f64 } {
                var best_up: f64 = 1e9;
                var best_dn: f64 = 1e9;
                for (0..6) |it| {
                    const cb1 = q.commandBuffer();
                    const e1 = cb1.compute(.serial);
                    pkg.pipelines.experts.use(e1, &.{bw});
                    switch (mode) {
                        0 => {
                            xm.tiles(p, e1, rt, .{ .buf = tiles });
                            xm.quant(p, e1, .{ .buf = hn2 }, .{ .buf = xc }, .{ .buf = xs }, c);
                            xm.up(p, e1, .{ .buf = xc }, .{ .buf = xs }, .{ .buf = tblb }, rt, .{ .buf = tiles }, .{ .buf = act }, c);
                        },
                        1 => {
                            xm.tiles64(p, e1, rt, .{ .buf = tiles });
                            xm.gatherBf16(p, e1, .{ .buf = hq2 }, rt, .{ .buf = xgath }, c);
                            xm.upBf16(p, e1, .{ .buf = xgath }, .{ .buf = tblb }, rt, .{ .buf = tiles }, .{ .buf = act }, c);
                        },
                        else => {
                            xm.tiles64(p, e1, rt, .{ .buf = tiles });
                            xm.quantGatherI8(p, e1, .{ .buf = hq2 }, rt, .{ .buf = xgath }, c);
                            xm.upI8(p, e1, .{ .buf = xgath }, .{ .buf = tblb }, rt, .{ .buf = tiles }, .{ .buf = act }, c);
                        },
                    }
                    e1.end();
                    cb1.commit();
                    cb1.wait();
                    if (cb1.failure()) |msg| {
                        std.debug.print("experts up mode {d} CB failed: {s}\n", .{ mode, msg });
                        return error.CommandBufferFailed;
                    }
                    const cb2 = q.commandBuffer();
                    const e2 = cb2.compute(.serial);
                    pkg.pipelines.experts.use(e2, &.{bw});
                    switch (mode) {
                        0 => xm.down(p, e2, .{ .buf = act }, .{ .buf = dq }, .{ .buf = tblb }, .{ .buf = tiles }, .{ .buf = eout }, c),
                        1 => xm.downBf16(p, e2, .{ .buf = act }, .{ .buf = tblb }, .{ .buf = tiles }, .{ .buf = eout }, c),
                        else => xm.downI8(p, e2, .{ .buf = act }, .{ .buf = dq }, .{ .buf = tblb }, .{ .buf = tiles }, .{ .buf = eout }, c),
                    }
                    e2.end();
                    cb2.commit();
                    cb2.wait();
                    if (cb2.failure()) |msg| {
                        std.debug.print("experts dn mode {d} CB failed: {s}\n", .{ mode, msg });
                        return error.CommandBufferFailed;
                    }
                    if (it >= 2) {
                        best_up = @min(best_up, cb1.gpuSeconds() * 1e3);
                        best_dn = @min(best_dn, cb2.gpuSeconds() * 1e3);
                    }
                }
                return .{ .up = best_up, .dn = best_dn };
            }
        }.go;

        const t_ex = try runEx(queue, &xp, 0, bwbuf, btbl, bhn2, bhq2, route, btiles, bxc, bxs, bdq, bxgath, bact_ex, beout_ex, call);
        const t_bf = try runEx(queue, &xp, 1, bwbuf, btbl, bhn2, bhq2, route, btiles, bxc, bxs, bdq, bxgath, bact_bf, beout_bf, call);
        const t_i8 = try runEx(queue, &xp, 2, bwbuf, btbl, bhn2, bhq2, route, btiles, bxc, bxs, bdq, bxgath, bact_i8, beout_i8, call);
        const tot_ex = t_ex.up + t_ex.dn;
        const tot_bf = t_bf.up + t_bf.dn;
        const tot_i8 = t_i8.up + t_i8.dn;

        const up_bf = cosineAndRelErr(bact_ex.slice(u16, P * N), bact_bf.slice(u16, P * N));
        const dn_bf = cosineAndRelErr(beout_ex.slice(u16, P * K), beout_bf.slice(u16, P * K));
        const up_i8 = cosineAndRelErr(bact_ex.slice(u16, P * N), bact_i8.slice(u16, P * N));
        const dn_i8 = cosineAndRelErr(beout_ex.slice(u16, P * K), beout_i8.slice(u16, P * K));
        std.debug.print(
            "EXPERTS_MMA (R={d}, E={d}, pairs/E={d}):\n  exact={d:.3}ms (up={d:.3} dn={d:.3})\n  fp16 ={d:.3}ms ({d:.2}x, up={d:.3} dn={d:.3}, up_cos={d:.6}, dn_cos={d:.6}, dn_relL2={d:.5})\n  int8 ={d:.3}ms ({d:.2}x, up={d:.3} dn={d:.3}, up_cos={d:.6}, dn_cos={d:.6}, dn_relL2={d:.5})\n",
            .{ R, E, P / E, tot_ex, t_ex.up, t_ex.dn, tot_bf, tot_ex / tot_bf, t_bf.up, t_bf.dn, up_bf.cos, dn_bf.cos, dn_bf.rel_l2, tot_i8, tot_ex / tot_i8, t_i8.up, t_i8.dn, up_i8.cos, dn_i8.cos, dn_i8.rel_l2 },
        );
        try testing.expect(up_bf.cos > 0.99999);
        try testing.expect(dn_bf.cos > 0.99999);
        try testing.expect(dn_bf.rel_l2 < 0.005);
        try testing.expect(up_i8.cos > 0.999);
        try testing.expect(dn_i8.cos > 0.999);
        try testing.expect(dn_i8.rel_l2 < 0.03);
    }
}
