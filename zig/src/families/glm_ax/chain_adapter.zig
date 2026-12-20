//! Fit the target's next normalized hidden state from paired prompt activations.
//! Only recursive MTP inputs use the estimate. Target verification is unchanged.
const std = @import("std");
pub const width = 6144;
const stride = 4;
const Sum = struct { x: f32 = 0, p: f32 = 0, y: f32 = 0, xx: f32 = 0, pp: f32 = 0, xp: f32 = 0, xy: f32 = 0, py: f32 = 0 };
const Coeff = struct { x: f32 = 1, p: f32 = 0, bias: f32 = 0 };

fn value(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}
fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}

pub const Adapter = struct {
    allocator: std.mem.Allocator,
    blend: f32,
    sums: [width]Sum = @splat(.{}),
    coefficients: [width]Coeff = @splat(.{}),
    samples: usize = 0,
    validation: usize = 0,
    raw_error: f64 = 0,
    mapped_error: f64 = 0,
    applied: usize = 0,

    pub fn create(a: std.mem.Allocator, blend: f32) !*Adapter {
        const model = try a.create(Adapter);
        model.* = .{ .allocator = a, .blend = blend };
        return model;
    }
    pub fn deinit(self: *Adapter) void {
        self.allocator.destroy(self);
    }
    // Preserve adjacent hidden rows before the MTP reuses the forward scratch.
    pub fn capture(self: *const Adapter, hidden: []const u16, count: usize) ![]u16 {
        const samples = (count - 1 + stride - 1) / stride;
        const out = try self.allocator.alloc(u16, samples * 2 * width);
        for (0..samples) |i| {
            const pos = i * stride * width;
            @memcpy(out[i * 2 * width ..][0 .. 2 * width], hidden[pos..][0 .. 2 * width]);
        }
        return out;
    }
    pub fn train(self: *Adapter, paired: []const u16, predicted: []const u16) void {
        const count = paired.len / (2 * width);
        for (0..count) |i| {
            if (i % 8 == 0) continue;
            const p = paired[i * 2 * width ..][0..width];
            const y = paired[(i * 2 + 1) * width ..][0..width];
            const x = predicted[i * stride * width ..][0..width];
            for (&self.sums, x, p, y) |*s, xb, pb, yb| {
                const xv = value(xb);
                const pv = value(pb);
                const yv = value(yb);
                s.x += xv;
                s.p += pv;
                s.y += yv;
                s.xx += xv * xv;
                s.pp += pv * pv;
                s.xp += xv * pv;
                s.xy += xv * yv;
                s.py += pv * yv;
            }
            self.samples += 1;
        }
        if (self.samples < 24) return;
        const inv = 1.0 / @as(f32, @floatFromInt(self.samples));
        for (&self.coefficients, self.sums) |*c, s| {
            const xx = @max(0, s.xx - s.x * s.x * inv);
            const pp = @max(0, s.pp - s.p * s.p * inv);
            const xp = s.xp - s.x * s.p * inv;
            const ridge = (xx + pp) * 0.025 + 0.001;
            const xy = s.xy - s.x * s.y * inv + ridge;
            const py = s.py - s.p * s.y * inv;
            const det = (xx + ridge) * (pp + ridge) - xp * xp;
            if (!(det > 0)) {
                c.* = .{};
                continue;
            }
            const a = (xy * (pp + ridge) - py * xp) / det;
            const b = (py * (xx + ridge) - xy * xp) / det;
            c.* = .{ .x = 1 + self.blend * (a - 1), .p = self.blend * b, .bias = self.blend * (s.y - a * s.x - b * s.p) * inv };
        }
        for (0..count) |i| {
            if (i % 8 != 0) continue;
            const p = paired[i * 2 * width ..][0..width];
            const y = paired[(i * 2 + 1) * width ..][0..width];
            const x = predicted[i * stride * width ..][0..width];
            var raw: f64 = 0;
            var mapped: f64 = 0;
            for (&self.coefficients, x, p, y) |c, xb, pb, yb| {
                const d0 = value(xb) - value(yb);
                const d1 = value(xb) * c.x + value(pb) * c.p + c.bias - value(yb);
                raw += d0 * d0;
                mapped += d1 * d1;
            }
            self.raw_error += raw;
            self.mapped_error += mapped;
            self.validation += 1;
        }
    }
    pub fn apply(self: *Adapter, out: []u16, predicted: []const u16, previous: []const u16) void {
        for (&self.coefficients, out, predicted, previous) |c, *dst, x, p| {
            dst.* = bf16(c.x * value(x) + c.p * value(p) + c.bias);
        }
        self.applied += 1;
    }
};
