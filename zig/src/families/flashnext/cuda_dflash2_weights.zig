//! Validated BF16 model.safetensors upload for Flash Next's external DFlash2 drafter (qmmf-packed linears + raw arena).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg = @import("cuda_dflash2_config.zig");
const projection = @import("cuda_projection.zig");

pub const tensor_count: usize = 6 + 15 * cfg.layers_n; // 81
const Projection = projection.Projection;

pub const QuantMode = enum { bf16, mxfp8, nvfp4 };

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToE4m3fnUnsigned(x: f32) u8 {
    if (!(x > 0.0)) return 0;
    if (x >= 448.0) return 0x7E;
    const u: u32 = @bitCast(x);
    const exp: i32 = @as(i32, @intCast((u >> 23) & 0xFF)) - 127;
    if (exp < -9) return 0;
    if (exp <= -7) {
        const m: i32 = @intFromFloat(@round(x * 512.0));
        if (m <= 0) return 0;
        if (m >= 8) return 0x08;
        return @intCast(m);
    }
    var e4: u32 = @intCast(exp + 7);
    const frac = u & 0x7FFFFF;
    var man = frac >> 20;
    const rem = frac & 0xFFFFF;
    if (rem > 0x80000 or (rem == 0x80000 and (man & 1) != 0)) {
        man += 1;
        if (man == 8) {
            man = 0;
            e4 += 1;
        }
    }
    if (e4 > 15 or (e4 == 15 and man >= 7)) return 0x7E;
    return @intCast((e4 << 3) | man);
}

inline fn f32ToE4m3fnSigned(x: f32) u8 {
    const sign: u8 = if (x < 0.0) 0x80 else 0;
    return sign | f32ToE4m3fnUnsigned(@abs(x));
}

inline fn e4m3fnToF32(b: u8) f32 {
    const exp: u32 = (b >> 3) & 0xF;
    const man: u32 = b & 0x7;
    if (exp == 0) return @as(f32, @floatFromInt(man)) * (1.0 / 512.0);
    if (exp == 15 and man == 7) return 0.0;
    return @bitCast(((exp + 120) << 23) | (man << 20));
}

inline fn f32ToE2m1(qv: f32) u4 {
    const sign: u4 = if (qv < 0.0) 8 else 0;
    const a = @abs(qv);
    const mag: u4 = if (a < 0.25) 0 else if (a < 0.75) 1 else if (a < 1.25) 2 else if (a < 1.75) 3 else if (a < 2.5) 4 else if (a < 3.5) 5 else if (a < 5.0) 6 else 7;
    return sign | mag;
}

inline fn ue8m0Byte(amax: f32) u8 {
    const req = amax * (1.0 / 448.0);
    if (!(req > 0.0)) return 1;
    const u: u32 = @bitCast(req);
    var exp: u32 = (u >> 23) & 0xFF;
    if ((u & 0x7FFFFF) != 0) exp += 1;
    return @intCast(std.math.clamp(exp, 1, 254));
}

inline fn ue8m0ToF32(b: u8) f32 {
    return @bitCast(@as(u32, b) << 23);
}

fn quantizeNvfp4Range(src: []const u8, codes: []u8, scales: []u8, k: usize, gs: f32, r0: usize, r1: usize) void {
    const inv_gs6: f32 = if (gs > 0.0) 1.0 / (6.0 * gs) else 0.0;
    const half_k = k / 2;
    const sg = k / 16;
    for (r0..r1) |row| {
        const s_off = row * k * 2;
        const c_off = row * half_k;
        const sc_off = row * sg;
        for (0..sg) |g| {
            var vals: [16]f32 = undefined;
            var bmax: f32 = 0.0;
            const base = s_off + g * 32;
            for (0..16) |j| {
                const v = bf16ToF32(std.mem.readInt(u16, src[base + j * 2 ..][0..2], .little));
                vals[j] = v;
                const a = @abs(v);
                if (a > bmax) bmax = a;
            }
            const sc_u8 = f32ToE4m3fnUnsigned(bmax * inv_gs6);
            scales[sc_off + g] = sc_u8;
            const sc_dec = e4m3fnToF32(sc_u8) * gs;
            const inv: f32 = if (sc_dec > 0.0) 1.0 / sc_dec else 0.0;
            for (0..8) |j| {
                const lo: u8 = f32ToE2m1(vals[j * 2] * inv);
                const hi: u8 = f32ToE2m1(vals[j * 2 + 1] * inv);
                codes[c_off + g * 8 + j] = lo | (hi << 4);
            }
        }
    }
}

fn quantizeMxfp8Range(src: []const u8, codes: []u8, scales: []u8, k: usize, r0: usize, r1: usize) void {
    const sg = k / 32;
    for (r0..r1) |row| {
        const s_off = row * k * 2;
        const c_off = row * k;
        const sc_off = row * sg;
        for (0..sg) |g| {
            var vals: [32]f32 = undefined;
            var bmax: f32 = 0.0;
            const base = s_off + g * 64;
            for (0..32) |j| {
                const v = bf16ToF32(std.mem.readInt(u16, src[base + j * 2 ..][0..2], .little));
                vals[j] = v;
                const a = @abs(v);
                if (a > bmax) bmax = a;
            }
            const sc_u8 = ue8m0Byte(bmax);
            scales[sc_off + g] = sc_u8;
            const inv: f32 = 1.0 / ue8m0ToF32(sc_u8);
            for (0..32) |j| codes[c_off + g * 32 + j] = f32ToE4m3fnSigned(vals[j] * inv);
        }
    }
}

/// Quantize row-major BF16 `[n, k]` bytes into a qmmf-packed NVFP4, MXFP8, or BF16 Projection.
pub fn quantizeBf16Rows(gpa: std.mem.Allocator, d: *const cuda.Driver, bytes: []const u8, n: usize, k: usize, mode: QuantMode) !Projection {
    if (mode == .bf16) {
        return projection.dense(gpa, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = bytes });
    }
    const max_threads: usize = 8;
    const n_threads: usize = if (n >= 512) @min(max_threads, n / 128) else 1;
    if (mode == .nvfp4) {
        var amax: f32 = 0.0;
        const total_elems = n * k;
        for (0..total_elems) |i| {
            const v = @abs(bf16ToF32(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)));
            if (v > amax) amax = v;
        }
        const gs: f32 = if (amax > 0.0) amax / (6.0 * 448.0) else 1.0;
        const codes = try gpa.alloc(u8, n * (k / 2));
        defer gpa.free(codes);
        const scales = try gpa.alloc(u8, n * (k / 16));
        defer gpa.free(scales);
        if (n_threads > 1) {
            var threads: [max_threads]?std.Thread = @splat(null);
            const per = (n + n_threads - 1) / n_threads;
            for (0..n_threads) |ti| {
                const r0 = @min(n, ti * per);
                const r1 = @min(n, r0 + per);
                if (r0 < r1) threads[ti] = std.Thread.spawn(.{}, quantizeNvfp4Range, .{ bytes, codes, scales, k, gs, r0, r1 }) catch blk: {
                    quantizeNvfp4Range(bytes, codes, scales, k, gs, r0, r1);
                    break :blk null;
                };
            }
            for (threads[0..n_threads]) |mt| if (mt) |t| t.join();
        } else {
            quantizeNvfp4Range(bytes, codes, scales, k, gs, 0, n);
        }
        return projection.nvfp4(
            gpa,
            d,
            .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 2, 1, 1, 1 }, .bytes = codes },
            .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k / 16, 1, 1, 1 }, .bytes = scales },
            gs,
        );
    }
    const codes = try gpa.alloc(u8, n * k);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * (k / 32));
    defer gpa.free(scales);
    if (n_threads > 1) {
        var threads: [max_threads]?std.Thread = @splat(null);
        const per = (n + n_threads - 1) / n_threads;
        for (0..n_threads) |ti| {
            const r0 = @min(n, ti * per);
            const r1 = @min(n, r0 + per);
            if (r0 < r1) threads[ti] = std.Thread.spawn(.{}, quantizeMxfp8Range, .{ bytes, codes, scales, k, r0, r1 }) catch blk: {
                quantizeMxfp8Range(bytes, codes, scales, k, r0, r1);
                break :blk null;
            };
        }
        for (threads[0..n_threads]) |mt| if (mt) |t| t.join();
    } else {
        quantizeMxfp8Range(bytes, codes, scales, k, 0, n);
    }
    return projection.mxfp8(
        gpa,
        d,
        .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = codes },
        .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 32, 1, 1, 1 }, .bytes = scales },
    );
}

pub const Conv = struct {
    base: u64 = 0,
    proj: Projection = undefined,

    fn free(c: *Conv) void {
        c.proj.free();
    }
};

pub const Layer = struct {
    in_norm: u64 = 0,
    post_norm: u64 = 0,
    q_norm: u64 = 0,
    k_norm: u64 = 0,
    q_proj: Projection = undefined,
    k_proj: Projection = undefined,
    v_proj: Projection = undefined,
    o_proj: Projection = undefined,
    gate_proj: Projection = undefined,
    up_proj: Projection = undefined,
    down_proj: Projection = undefined,
    attn_conv: Conv = .{},
    mlp_conv: Conv = .{},

    fn free(l: *Layer) void {
        l.q_proj.free();
        l.k_proj.free();
        l.v_proj.free();
        l.o_proj.free();
        l.gate_proj.free();
        l.up_proj.free();
        l.down_proj.free();
        l.attn_conv.free();
        l.mlp_conv.free();
    }
};

pub const Weights = struct {
    arena: cuda.DeviceBuffer,
    used: usize = 0,
    fc: Projection = undefined,
    hidden_norm: u64 = 0,
    norm: u64 = 0,
    hidden_proj: Projection = undefined,
    pred_cb: u64 = 0,
    succ_cb: u64 = 0,
    layers: [cfg.layers_n]Layer = undefined,
    layers_loaded: usize = 0,
    fc_loaded: bool = false,
    hp_loaded: bool = false,

    pub fn deinit(w: *Weights) void {
        for (w.layers[0..w.layers_loaded]) |*l| l.free();
        if (w.hp_loaded) w.hidden_proj.free();
        if (w.fc_loaded) w.fc.free();
        w.arena.free();
        w.* = undefined;
    }

    fn alloc(w: *Weights, len: usize) !u64 {
        const at = std.mem.alignForward(usize, w.used, 256);
        const end = try std.math.add(usize, at, len);
        if (end > w.arena.len) return error.DFlash2WeightsOverflow;
        w.used = end;
        return w.arena.ptr + at;
    }

    fn putRaw(w: *Weights, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dims: []const usize) !u64 {
        var name: [256]u8 = undefined;
        const text = try std.fmt.bufPrint(&name, fmt, args);
        const bytes = (try ck.expect(text, .bf16, dims)).bytes;
        const ptr = try w.alloc(bytes.len);
        try w.arena.upload(ptr - w.arena.ptr, bytes);
        return ptr;
    }

    fn putLinear(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, n: usize, k: usize, mode: QuantMode) !Projection {
        var name: [256]u8 = undefined;
        const text = try std.fmt.bufPrint(&name, fmt, args);
        const t = try ck.expect(text, .bf16, &.{ n, k });
        return quantizeBf16Rows(gpa, d, t.bytes, n, k, mode);
    }

    /// Raw arena bytes needed for norms, conv base kernels, and selector codebooks (each 256-byte aligned).
    pub fn rawArenaBytes() usize {
        const a = std.mem.alignForward;
        var total: usize = 0;
        // hidden_norm, norm, pred_cb, succ_cb
        total += a(usize, cfg.hidden * 2, 256);
        total += a(usize, cfg.hidden * 2, 256);
        total += a(usize, cfg.vocab * cfg.rank * 2, 256);
        total += a(usize, cfg.vocab * cfg.rank * 2, 256);
        // per layer: in_norm, post_norm, q_norm, k_norm, attn_conv.base, mlp_conv.base
        const per_layer = 2 * a(usize, cfg.hidden * 2, 256) +
            2 * a(usize, cfg.head_dim * 2, 256) +
            2 * a(usize, 2 * 2 * cfg.hidden * 2, 256);
        return total + cfg.layers_n * per_layer;
    }

    /// Total device bytes for all 81 tensors of a Flash Next DFlash2 checkpoint.
    pub fn deviceBytes() u64 {
        var linear_bytes: u64 = 0;
        const add = struct {
            fn f(acc: *u64, n: usize, k: usize) void {
                acc.* += @as(u64, cuda.nvfp4.padded(n)) * k * 2;
            }
        }.f;
        add(&linear_bytes, cfg.hidden, cfg.taps_n * cfg.hidden); // fc
        add(&linear_bytes, cfg.rank, cfg.hidden); // hidden_proj
        for (0..cfg.layers_n) |_| {
            add(&linear_bytes, cfg.query_width, cfg.hidden); // q_proj
            add(&linear_bytes, cfg.kv_width, cfg.hidden); // k_proj
            add(&linear_bytes, cfg.kv_width, cfg.hidden); // v_proj
            add(&linear_bytes, cfg.hidden, cfg.query_width); // o_proj
            add(&linear_bytes, cfg.intermediate, cfg.hidden); // gate_proj
            add(&linear_bytes, cfg.intermediate, cfg.hidden); // up_proj
            add(&linear_bytes, cfg.hidden, cfg.intermediate); // down_proj
            add(&linear_bytes, cfg.dyn_width, cfg.hidden); // attn_conv.proj
            add(&linear_bytes, cfg.dyn_width, cfg.hidden); // mlp_conv.proj
        }
        return rawArenaBytes() + linear_bytes;
    }

    pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint) !Weights {
        return loadWithMode(gpa, d, ck, .bf16);
    }

    pub fn loadWithMode(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint, mode: QuantMode) !Weights {
        var w: Weights = .{ .arena = try cuda.DeviceBuffer.alloc(d, rawArenaBytes()) };
        errdefer w.deinit();
        // Keep tiny sensitive projections (hidden_proj) in MXFP8 when quantizing to NVFP4.
        const small_mode: QuantMode = if (mode == .nvfp4) .mxfp8 else mode;
        w.fc = try putLinear(gpa, d, ck, "fc.weight", .{}, cfg.hidden, cfg.taps_n * cfg.hidden, mode);
        w.fc_loaded = true;
        w.hidden_norm = try w.putRaw(ck, "hidden_norm.weight", .{}, &.{cfg.hidden});
        w.norm = try w.putRaw(ck, "norm.weight", .{}, &.{cfg.hidden});
        w.hidden_proj = try putLinear(gpa, d, ck, "candidate_selector.hidden_projection.weight", .{}, cfg.rank, cfg.hidden, small_mode);
        w.hp_loaded = true;
        w.pred_cb = try w.putRaw(ck, "candidate_selector.predecessor_codebook", .{}, &.{ cfg.vocab, cfg.rank });
        w.succ_cb = try w.putRaw(ck, "candidate_selector.successor_codebook", .{}, &.{ cfg.vocab, cfg.rank });
        for (0..cfg.layers_n) |i| {
            var l: Layer = .{
                .in_norm = try w.putRaw(ck, "layers.{d}.input_layernorm.weight", .{i}, &.{cfg.hidden}),
                .post_norm = try w.putRaw(ck, "layers.{d}.post_attention_layernorm.weight", .{i}, &.{cfg.hidden}),
                .q_norm = try w.putRaw(ck, "layers.{d}.self_attn.q_norm.weight", .{i}, &.{cfg.head_dim}),
                .k_norm = try w.putRaw(ck, "layers.{d}.self_attn.k_norm.weight", .{i}, &.{cfg.head_dim}),
                .q_proj = Projection.empty(d),
                .k_proj = Projection.empty(d),
                .v_proj = Projection.empty(d),
                .o_proj = Projection.empty(d),
                .gate_proj = Projection.empty(d),
                .up_proj = Projection.empty(d),
                .down_proj = Projection.empty(d),
                .attn_conv = .{ .base = try w.putRaw(ck, "layers.{d}.attention_conv.base_kernel", .{i}, &.{ 2, 2, cfg.hidden }), .proj = Projection.empty(d) },
                .mlp_conv = .{ .base = try w.putRaw(ck, "layers.{d}.mlp_conv.base_kernel", .{i}, &.{ 2, 2, cfg.hidden }), .proj = Projection.empty(d) },
            };
            errdefer l.free();
            l.q_proj = try putLinear(gpa, d, ck, "layers.{d}.self_attn.q_proj.weight", .{i}, cfg.query_width, cfg.hidden, mode);
            l.k_proj = try putLinear(gpa, d, ck, "layers.{d}.self_attn.k_proj.weight", .{i}, cfg.kv_width, cfg.hidden, mode);
            l.v_proj = try putLinear(gpa, d, ck, "layers.{d}.self_attn.v_proj.weight", .{i}, cfg.kv_width, cfg.hidden, mode);
            l.o_proj = try putLinear(gpa, d, ck, "layers.{d}.self_attn.o_proj.weight", .{i}, cfg.hidden, cfg.query_width, mode);
            l.gate_proj = try putLinear(gpa, d, ck, "layers.{d}.mlp.gate_proj.weight", .{i}, cfg.intermediate, cfg.hidden, mode);
            l.up_proj = try putLinear(gpa, d, ck, "layers.{d}.mlp.up_proj.weight", .{i}, cfg.intermediate, cfg.hidden, mode);
            l.down_proj = try putLinear(gpa, d, ck, "layers.{d}.mlp.down_proj.weight", .{i}, cfg.hidden, cfg.intermediate, mode);
            l.attn_conv.proj = try putLinear(gpa, d, ck, "layers.{d}.attention_conv.kernel_projection.weight", .{i}, cfg.dyn_width, cfg.hidden, mode);
            l.mlp_conv.proj = try putLinear(gpa, d, ck, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}, cfg.dyn_width, cfg.hidden, mode);
            w.layers[i] = l;
            w.layers_loaded = i + 1;
        }
        if (ck.unused() != 0) return error.UnexpectedCheckpointTensors;
        return w;
    }
};

test "Flash Next DFlash2 weight accounting matches the 754 MiB Cyber-Frost-35B-DFlash2 checkpoint" {
    const bytes = Weights.deviceBytes();
    // 395,158,784 BF16 parameters = 790,317,568 bytes (+ tiny 256-byte alignment padding)
    try std.testing.expect(bytes >= 790_317_568);
    try std.testing.expect(bytes < 791_000_000);
}
