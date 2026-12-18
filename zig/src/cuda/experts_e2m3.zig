//! SiOQ v0.9 OCP FP6 E2M3 (6.25 bpw, per-32 UE8M0 scales) grouped MoE host module & packer.
const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const grouped = @import("grouped.zig");
const driver = @import("driver.zig");
const experts = @import("experts.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const Plan = grouped.Plan;
const Epi = experts.Epi;
const Rows = experts.Rows;
const Layer = experts.Layer;

pub const E2M3Experts = struct {
    mod: Module,
    up_waves: Function,
    up_half: Function,
    down_f32: Function,
    down_bf16: Function,
    fact_up: Function,
    fact_down_f32: Function,
    fact_down_bf16: Function,
    split_fn: ?Function = null,
    split_plan_hot_fn: ?Function = null,
    remap_items_fn: ?Function = null,
    resident_up_waves: usize,
    resident_up_half: usize,
    resident_down_f32: usize,
    resident_down_bf16: usize,

    pub const cols: usize = 32;
    pub const block_u4: usize = 50; // 48 uint4 codes (6x32 u32) + 2 uint4 UE8M0 scales (32 bytes)
    pub const words: usize = block_u4 * 4; // 200 u32 = 800 bytes per (cb, k32, part)
    pub const fact_smem: u32 = 41984; // 2 * (512 + 800) * 16 B = 41,984 B (< 48 KiB)

    pub fn load(d: *const Driver, sms: usize) !E2M3Experts {
        var mod = try Module.load(d, kernels.experts_e2m3);
        errdefer mod.unload();
        const up_waves = try mod.function("tf_e2m3_decode_swiglu");
        const up_half = try mod.function("tf_e2m3_decode_half_swiglu");
        const down_f32 = try mod.function("tf_e2m3_decode_down_f32");
        const down_bf16 = try mod.function("tf_e2m3_decode_down_bf16");
        const fact_up = try mod.function("tf_e2m3_fact_swiglu");
        const fact_down_f32 = try mod.function("tf_e2m3_fact_down_f32");
        const fact_down_bf16 = try mod.function("tf_e2m3_fact_down_bf16");
        const split_fn = mod.function("tf_sioq_dynamoe_split") catch null;
        const split_plan_hot_fn = mod.function("tf_sioq_dynamoe_split_plan_hot") catch null;
        const remap_items_fn = mod.function("tf_sioq_dynamoe_remap_items") catch null;
        try fact_up.allowDynamicShared(fact_smem);
        try fact_down_f32.allowDynamicShared(fact_smem);
        try fact_down_bf16.allowDynamicShared(fact_smem);
        return .{
            .mod = mod,
            .up_waves = up_waves,
            .up_half = up_half,
            .down_f32 = down_f32,
            .down_bf16 = down_bf16,
            .fact_up = fact_up,
            .fact_down_f32 = fact_down_f32,
            .fact_down_bf16 = fact_down_bf16,
            .split_fn = split_fn,
            .split_plan_hot_fn = split_plan_hot_fn,
            .remap_items_fn = remap_items_fn,
            .resident_up_waves = @max(1, try up_waves.occupancy(128, 0)) * sms,
            .resident_up_half = @max(1, try up_half.occupancy(128, 0)) * sms,
            .resident_down_f32 = @max(1, try down_f32.occupancy(128, 0)) * sms,
            .resident_down_bf16 = @max(1, try down_bf16.occupancy(128, 0)) * sms,
        };
    }

    pub fn unload(e: *E2M3Experts) void {
        e.mod.unload();
    }

    pub fn bytes(count: usize, n: usize, k: usize, parts: usize) usize {
        return count * (n / cols) * (k / 32) * parts * words * 4;
    }

    /// Decode rows (16-pair items): SwiGLU gate-up (half or equal waves), down to f32 or bf16.
    pub fn run(e: *const E2M3Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        const gate = epi == .up;
        const kg = (if (gate) l.dims else l.width) / 32;
        const nb = (if (gate) l.width else l.dims) / cols;
        if (items == 0 or nb == 0) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(if (gate) l.limit else @as(f32, 0.0));
        a.add(skip);
        if (gate) {
            const use_half = 2 * items * nb <= e.resident_up_half * 4;
            const units = items * nb * @as(usize, if (use_half) 2 else 1);
            const res = if (use_half) e.resident_up_half else e.resident_up_waves;
            const grid = @max(1, @min((units + 3) / 4, res));
            try launch_.launch(if (use_half) e.up_half else e.up_waves, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &a);
        } else {
            const is_f32 = epi == .down_f32;
            const res = if (is_f32) e.resident_down_f32 else e.resident_down_bf16;
            const grid = @max(1, @min((items * nb + 3) / 4, res));
            try launch_.launch(if (is_f32) e.down_f32 else e.down_bf16, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &a);
        }
    }

    /// Prompt rows (64-pair items, 0-ULP identical to decode!).
    pub fn runPrompt(e: *const E2M3Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        const gate = epi == .up;
        const kg = (if (gate) l.dims else l.width) / 32;
        const nb = (if (gate) l.width else l.dims) / cols;
        if (items == 0 or nb == 0) return;
        const wn: usize = if (gate) 4 else 8;
        const nbt = (nb + wn - 1) / wn;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(if (gate) l.limit else @as(f32, 0.0));
        a.add(skip);
        const func = switch (epi) {
            .up => e.fact_up,
            .down_f32 => e.fact_down_f32,
            .down_bf16 => e.fact_down_bf16,
        };
        try launch_.launch(func, .{
            .grid = .{ .x = @intCast(items * nbt), .y = 1, .z = 1 },
            .block = .{ .x = @intCast(wn * 32), .y = 1, .z = 1 },
            .shared = fact_smem,
        }, s, &a);
    }

    inline fn readCode6(raw: []const u8, row_off: usize, col: usize) u32 {
        const grp4 = col >> 2;
        const sub: u5 = @intCast((col & 3) * 6);
        const bp = row_off + grp4 * 3;
        const bits24: u32 = @as(u32, raw[bp]) | (@as(u32, raw[bp + 1]) << 8) | (@as(u32, raw[bp + 2]) << 16);
        return (bits24 >> sub) & 0x3F;
    }

    inline fn readCode6Split42(raw: []const u8, row_off: usize, lo_bytes: usize, col: usize) u32 {
        const lb: u32 = raw[row_off + (col >> 1)];
        const lo4: u32 = if ((col & 1) == 0) (lb & 0x0F) else (lb >> 4);
        const hb: u32 = raw[row_off + lo_bytes + (col >> 2)];
        const hi2: u32 = (hb >> @intCast((col & 3) * 2)) & 0x03;
        return lo4 | (hi2 << 4);
    }

    inline fn pack16Codes(c: [16]u32) [3]u32 {
        const w0: u32 = c[0] | (c[1] << 6) | (c[2] << 12) | (c[3] << 18) | (c[4] << 24) | ((c[5] & 0x3) << 30);
        const w1: u32 = (c[5] >> 2) | (c[6] << 4) | (c[7] << 10) | (c[8] << 16) | (c[9] << 22) | ((c[10] & 0xF) << 28);
        const w2: u32 = (c[10] >> 4) | (c[11] << 2) | (c[12] << 8) | (c[13] << 14) | (c[14] << 20) | (c[15] << 26);
        return .{ w0, w1, w2 };
    }

    /// Pack SiOQ row-major or v0.9.6 split 4+2 FP6 E2M3 ([n, k*3/4] U8) and UE8M0 scales ([n, k/32] U8) into [n/32][k/32][parts][200] u32.
    fn packPartMode(out: []u32, parts: usize, part: usize, raw_codes: []const u8, scales: []const u8, n: usize, k: usize, comptime split_4_2: bool) void {
        const kg = k / 32;
        const lo_bytes = k / 2;
        const row_bytes = (k / 4) * 3;
        std.debug.assert(n % cols == 0 and k % 32 == 0 and part < parts);
        std.debug.assert(out.len == (n / cols) * kg * parts * words);
        std.debug.assert(raw_codes.len == n * row_bytes and scales.len == n * kg);
        for (0..n / cols) |cb| for (0..kg) |g| {
            const block = out[((cb * kg + g) * parts + part) * words ..][0..words];
            for (0..8) |gq| for (0..4) |t| {
                const lane = gq * 4 + t;
                for (0..2) |jh| {
                    var c: [16]u32 = undefined;
                    for (0..2) |jj| {
                        const j = jh * 2 + jj;
                        const row = cb * cols + j * 8 + gq;
                        const row_off = row * row_bytes;
                        for (0..2) |h| for (0..4) |q| {
                            const col = g * 32 + h * 16 + t * 4 + q;
                            c[jj * 8 + h * 4 + q] = if (split_4_2)
                                readCode6Split42(raw_codes, row_off, lo_bytes, col)
                            else
                                readCode6(raw_codes, row_off, col);
                        };
                    }
                    const ws = pack16Codes(c);
                    block[(jh * 3 + 0) * 32 + lane] = ws[0];
                    block[(jh * 3 + 1) * 32 + lane] = ws[1];
                    block[(jh * 3 + 2) * 32 + lane] = ws[2];
                }
            };
            const sc = std.mem.sliceAsBytes(block[192..200]);
            for (0..4) |t| for (0..4) |j| for (0..2) |cc| {
                const row = cb * cols + j * 8 + t * 2 + cc;
                sc[(t * 4 + j) * 2 + cc] = scales[row * kg + g];
            };
        };
    }

    pub fn packOne(out: []u32, raw_codes: []const u8, scales: []const u8, n: usize, k: usize) void {
        packPartMode(out, 1, 0, raw_codes, scales, n, k, false);
    }

    pub fn packOneSplit42(out: []u32, raw_codes: []const u8, scales: []const u8, n: usize, k: usize) void {
        packPartMode(out, 1, 0, raw_codes, scales, n, k, true);
    }

    pub fn packGateUp(out: []u32, gate: [2][]const u8, up: [2][]const u8, n: usize, k: usize) void {
        packPartMode(out, 2, 0, gate[0], gate[1], n, k, false);
        packPartMode(out, 2, 1, up[0], up[1], n, k, false);
    }

    pub fn packGateUpSplit42(out: []u32, gate: [2][]const u8, up: [2][]const u8, n: usize, k: usize) void {
        packPartMode(out, 2, 0, gate[0], gate[1], n, k, true);
        packPartMode(out, 2, 1, up[0], up[1], n, k, true);
    }
};

test "E2M3Experts packOne places every 6-bit code and UE8M0 scale where experts_e2m3.cu reads it" {
    const gpa = std.testing.allocator;
    const n: usize = 32;
    const k: usize = 64;
    const row_bytes = (k / 4) * 3;
    const raw = try gpa.alloc(u8, n * row_bytes);
    defer gpa.free(raw);
    for (raw, 0..) |*b, i| b.* = @truncate(i * 37 + 11);
    const scales = try gpa.alloc(u8, n * (k / 32));
    defer gpa.free(scales);
    for (scales, 0..) |*b, i| b.* = @truncate(120 + (i % 15));
    const out = try gpa.alloc(u32, (n / 32) * (k / 32) * E2M3Experts.words);
    defer gpa.free(out);
    E2M3Experts.packOne(out, raw, scales, n, k);
    // Spot check g=1, gq=5, t=2, j=3 (jh=1, jj=1), h=1, q=2 -> col = 32 + 16 + 8 + 2 = 58, row = 24 + 5 = 29
    const lane = 5 * 4 + 2;
    const block = out[E2M3Experts.words..][0..E2M3Experts.words];
    const w2 = block[5 * 32 + lane];
    const got = (w2 >> 20) & 0x3F;
    const exp = E2M3Experts.readCode6(raw, 29 * row_bytes, 58);
    try std.testing.expectEqual(exp, got);
    // Scale for t=2, j=3, c=1 -> row = 24 + 4 + 1 = 29, g=1
    const sc = std.mem.sliceAsBytes(block[192..200]);
    try std.testing.expectEqual(scales[29 * 2 + 1], sc[(2 * 4 + 3) * 2 + 1]);

    // Convert raw to split 4+2 and verify packOneSplit42 matches packOne bit-for-bit!
    const raw_split = try gpa.alloc(u8, n * row_bytes);
    defer gpa.free(raw_split);
    const lo_bytes = k / 2;
    for (0..n) |r| {
        const sp = raw[r * row_bytes ..][0..row_bytes];
        const lo = raw_split[r * row_bytes ..][0..lo_bytes];
        const hi = raw_split[r * row_bytes + lo_bytes ..][0 .. k / 4];
        for (0..k / 4) |g4| {
            const b24: u32 = @as(u32, sp[g4 * 3]) | (@as(u32, sp[g4 * 3 + 1]) << 8) | (@as(u32, sp[g4 * 3 + 2]) << 16);
            const c0: u8 = @truncate(b24 & 0x3F);
            const c1: u8 = @truncate((b24 >> 6) & 0x3F);
            const c2: u8 = @truncate((b24 >> 12) & 0x3F);
            const c3: u8 = @truncate((b24 >> 18) & 0x3F);
            lo[g4 * 2 + 0] = (c0 & 0x0F) | ((c1 & 0x0F) << 4);
            lo[g4 * 2 + 1] = (c2 & 0x0F) | ((c3 & 0x0F) << 4);
            hi[g4] = ((c0 >> 4) & 3) | (((c1 >> 4) & 3) << 2) | (((c2 >> 4) & 3) << 4) | (((c3 >> 4) & 3) << 6);
        }
    }
    const out_split = try gpa.alloc(u32, (n / 32) * (k / 32) * E2M3Experts.words);
    defer gpa.free(out_split);
    E2M3Experts.packOneSplit42(out_split, raw_split, scales, n, k);
    try std.testing.expectEqualSlices(u32, out, out_split);
}
