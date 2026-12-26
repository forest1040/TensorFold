//! The shared expert on the real Neural Engine: its values, a prompt's state on both queue kinds, a failed evaluation.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");
const ff = @import("fixture_fwd.zig");
const pt = @import("prompt_test.zig");
const ref = @import("ref.zig");

const testing = std.testing;
const Ane = pkg.ane_shared.SharedAne;
const Prompt = pkg.prompt.Prompt;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn say(ok: bool, comptime fmt: []const u8, args: anytype) void {
    std.debug.print("{s} dsv41 metal ane: ", .{if (ok) "PASS" else "FAIL"});
    std.debug.print(fmt ++ "\n", args);
}

/// The offload as a server opens it, taking runs of 32 rows and up; `point` is TF_DSV41_ANE_BINARY_POINT.
fn open(p: *Prompt, f: *ff.Fwd, q: mtl.Queue, point: [*:0]const u8) !*Ane {
    _ = setenv("TF_DSV41_ANE_BINARY_POINT", point, 1);
    defer _ = unsetenv("TF_DSV41_ANE_BINARY_POINT");
    _ = setenv("TF_DSV41_ANE_SHARED", "1", 1);
    defer _ = unsetenv("TF_DSV41_ANE_SHARED");
    _ = setenv("TF_DSV41_ANE_MIN_ROWS", "32", 1);
    defer _ = unsetenv("TF_DSV41_ANE_MIN_ROWS");
    p.initAne(testing.allocator, f.r.device, q, &f.r.c, f.model().layers);
    return p.ane orelse error.NoOffload;
}

/// An FP8 weight as float64s, [n][k].
fn weight(a: std.mem.Allocator, w: anytype) ![]f64 {
    const out = try a.alloc(f64, @as(usize, w.n) * w.k);
    const codes = w.w.buf.contents() + w.w.off;
    const scales = w.s.buf.contents() + w.s.off;
    for (out, 0..) |*v, i| v.* = @as(f64, ref.e4m3(codes[i])) * ref.e8m0(scales[i / w.k / 32 * (w.k / 32) + i % w.k / 32]);
    return out;
}

test "dsv41 metal ane: the shared expert's values against float64, on rows past a slice and at the SwiGLU's limit" {
    if (!mtl.ane.available()) return error.SkipZigTest;
    const a = testing.allocator;
    const f = try ff.Fwd.initWith(a, testing.io, fixture.promptConfig(), pt.limit, 71);
    defer f.deinit();
    const c = &f.r.c;
    const H: usize = c.hidden;
    const W: usize = c.expert_width;
    const rows = 200; // a slice of 128 and part of another
    const before = 3; // rows ahead of the first, which no launch may read
    const dev = f.r.device;
    const bx = try dev.buffer((before + rows) * H * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    const by = try dev.buffer(rows * H * 4, mtl.ResourceOptions.shared);
    defer by.deinit();
    const bo = try dev.buffer(rows * H * 2, mtl.ResourceOptions.shared);
    defer bo.deinit();
    var prng = std.Random.DefaultPrng.init(5);
    const xs = bx.slice(u16, (before + rows) * H);
    for (xs, 0..) |*x, i| x.* = ref.toBf(prng.random().floatNorm(f32) * @as(f32, if (i / H % 4 == 0) 8 else 0.5));
    const ys = by.slice(f32, rows * H);
    for (ys) |*y| y.* = 0.05 * prng.random().floatNorm(f32); // about the smaller rows' own size
    var o = pt.head_opts;
    o.chunk = 300;
    const q4: ?mtl.Queue = dev.queue4() catch null;
    defer if (q4) |q| q.deinit();
    const h = try a.alloc(f64, W);
    defer a.free(h);
    for ([_]?mtl.Queue{ f.r.queue, q4 }, 3..) |queue, kind| for ([_]usize{ 0, c.layers - 1 }, [_][*:0]const u8{ "0", "20" }) |layer, point| {
        const q = queue orelse continue;
        var run = try pt.Run.init(a, f, o, 0);
        defer run.deinit();
        const sh = try open(&run.p, f, q, point);
        var ch: pkg.prompt_chunk.Chunk = .{};
        ch.open(q);
        var e = ch.e;
        const done = try sh.submit(&ch, &e, q, @intCast(layer), bx, before * H * 2, rows, c.hidden);
        try sh.waitAndJoin(&ch, &e, q, done, by, 0, bo, 0, rows, c.hidden);
        ch.close();
        try ch.wait();
        try testing.expect(!sh.checkAndDisableOnFailure());
        const m = &f.model().layers[layer];
        var w: [3][]f64 = undefined;
        for (&w, m.shared) |*to, from| to.* = try weight(a, from);
        defer for (w) |x| a.free(x);
        const out = bo.slice(u16, rows * H);
        var worst: f64 = 0;
        var limited: usize = 0;
        for (0..rows) |r| {
            const x = xs[(before + r) * H ..][0..H];
            for (h, 0..) |*v, j| {
                var g: f64 = 0;
                var u: f64 = 0;
                for (x, w[0][j * H ..][0..H], w[2][j * H ..][0..H]) |b, p, s| {
                    g += p * ref.bf(b);
                    u += s * ref.bf(b);
                }
                limited += @intFromBool(g > c.swiglu_limit or @abs(u) > c.swiglu_limit);
                g = @min(g, c.swiglu_limit);
                v.* = g / (1 + @exp(-g)) * std.math.clamp(u, -c.swiglu_limit, c.swiglu_limit);
            }
            var off: f64 = 0;
            var size: f64 = 0;
            for (0..H) |k| {
                var want: f64 = 0;
                for (h, w[1][k * W ..][0..W]) |v, s| want += s * v;
                const err = ref.bf(out[r * H + k]) - ys[r * H + k] - want;
                off += err * err;
                size += want * want;
            }
            worst = @max(worst, @sqrt(off / size));
        }
        const ok = worst < 0.1 and limited > 0;
        say(ok, "metal {d}, layer {d}, binary point {s}: {d} rows, each within {d:.5} of its own size; {d} values at the limit", .{ kind, layer, point, rows, worst, limited });
        try testing.expect(ok);
    };
}

test "dsv41 metal ane: a prompt leaves the same state each time and on both queue kinds, near Metal's own" {
    if (!mtl.ane.available()) return error.SkipZigTest;
    const a = testing.allocator;
    const f = try ff.Fwd.initWith(a, testing.io, fixture.promptConfig(), pt.limit, 71);
    defer f.deinit();
    const c = &f.r.c;
    const hist = try ff.ids(a, c, 900, 72);
    defer a.free(hist);
    const q4: ?mtl.Queue = f.r.device.queue4() catch null;
    defer if (q4) |q| q.deinit();
    for ([_]u32{ 64, 300 }) |chunk| {
        var o = pt.head_opts;
        o.chunk = chunk;
        var runs: [4]pt.Run = undefined;
        var made: usize = 0;
        defer for (runs[0..made]) |*r| r.deinit();
        for (&runs, [_]?mtl.Queue{ f.r.queue, f.r.queue, f.r.queue, q4 }) |*r, queue| {
            var env = pt.env(f);
            env.queue = queue orelse continue;
            r.* = try pt.Run.init(a, f, o, 0);
            made += 1;
            if (made > 1) _ = try open(&r.p, f, env.queue, "0"); // the first runs on Metal alone
            for ([_]usize{ 451, hist.len }) |n| try r.p.run(env, &r.slot, &r.tail, hist[0..n]);
            if (r.p.ane) |sh| try testing.expect(sh.inner.calls > 0 and sh.isActive());
        }
        const metal = runs[0].p.logits(c);
        const ane = runs[1].p.logits(c);
        var apart: f32 = 0;
        var most: f32 = 0;
        for (metal, ane) |x, y| {
            apart = @max(apart, @abs(x - y));
            most = @max(most, @abs(x));
        }
        var bad: usize = 0;
        for (runs[2..made]) |*r| {
            const d = pt.runDiff(c, r, &runs[1]);
            bad += d[0] + d[1] + d[2] + pt.tailDiff(&r.tail, &runs[1].tail);
        }
        const ok = bad == 0 and apart > 0 and apart < most / 10;
        say(ok, "chunk {d}: {d} offloaded runs, {d} values differ among them; logits within {d:.3} of Metal's, which reach {d:.3}", .{ chunk, made - 1, bad, apart, most });
        try testing.expect(ok);
    }
}

test "dsv41 metal ane: a prompt chunk whose evaluation fails runs again on Metal as if the offload were off by then" {
    if (!mtl.ane.available()) return error.SkipZigTest;
    const a = testing.allocator;
    const f = try ff.Fwd.initWith(a, testing.io, fixture.promptConfig(), pt.limit, 71);
    defer f.deinit();
    const c = &f.r.c;
    const hist = try ff.ids(a, c, 900, 72);
    defer a.free(hist);
    const small = try mtl.ane.Surface.init(f.r.device, 1); // an input no program takes
    defer small.deinit();
    const q4: ?mtl.Queue = f.r.device.queue4() catch null;
    defer if (q4) |q| q.deinit();
    for ([_]?mtl.Queue{ f.r.queue, q4 }, 3..) |queue, kind| for ([_]u32{ 128, 300 }) |chunk| for ([_]bool{ false, true }) |decoder| {
        var env = pt.env(f);
        env.queue = queue orelse continue;
        var o = pt.head_opts;
        o.chunk = chunk;
        var off = try pt.Run.init(a, f, o, 0);
        defer off.deinit();
        var fails = try pt.Run.init(a, f, o, 0);
        defer fails.deinit();
        const layer = if (decoder) off.p.d else 1; // the layers after it run on what it left
        for ([_]*pt.Run{ &off, &fails }) |r| {
            const sh = try open(&r.p, f, env.queue, "0");
            // the first turn is offloaded; the second starts at an odd row, on the window and carry it left
            try r.p.run(env, &r.slot, &r.tail, hist[0..451]);
            if (r == &fails) {
                const at = &sh.inner.requests[layer * sh.inner.slices];
                at.deinit();
                at.* = try sh.inner.programs[layer].request(small, sh.inner.outputs[0]);
            } else if (!decoder) sh.active.store(false, .release);
            try r.p.encode(env, &r.slot, &r.tail, hist, @intCast(hist.len));
            if (r == &off) sh.active.store(false, .release);
            try r.p.finish(env, &r.slot, &r.tail);
        }
        const d = pt.runDiff(c, &fails, &off);
        const bad = d[0] + d[1] + d[2] + pt.tailDiff(&fails.tail, &off.tail);
        const sh = fails.p.ane.?;
        const ok = bad == 0 and !sh.isActive() and sh.fallbacks.load(.monotonic) == 1;
        say(ok, "metal {d}, chunk {d}, layer {d} fails: {d} values differ, {d} chunks run again", .{ kind, chunk, layer, bad, sh.fallbacks.load(.monotonic) });
        try testing.expect(ok);
    };
}
