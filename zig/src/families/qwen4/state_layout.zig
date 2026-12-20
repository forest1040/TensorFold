//! Checked per-stream device layout: shared KV prefixes and independent recurrent, convolution and lexical frames.
const std = @import("std");
const cfg = @import("config.zig");
const loop_cfg = @import("loop4hc_config.zig");
const kv_asym = @import("core").sioq_kv_asym;
pub const Range = struct { offset: usize = 0, bytes: usize = 0 };
pub const Layer = struct {
    conv: Range = .{},
    recurrent: Range = .{},
    ple: Range = .{},
    key: Range = .{},
    value: Range = .{},
    index: Range = .{},
    pooled: Range = .{},
    history: Range = .{},
};
fn reserve(end: *usize, count: usize, elem: usize) !Range {
    const bytes = try std.math.mul(usize, count, elem);
    const start = (try std.math.add(usize, end.*, 15)) & ~@as(usize, 15);
    end.* = try std.math.add(usize, start, bytes);
    return .{ .offset = start, .bytes = bytes };
}
fn product(values: []const usize) !usize {
    var out: usize = 1;
    for (values) |value| out = try std.math.mul(usize, out, value);
    return out;
}
pub const Layout = struct {
    layers: [cfg.max_layers]Layer = @splat(.{}),
    count: usize,
    capacity: usize,
    state_bytes: usize = 0,
    kv_bytes: usize = 0,
    history_bytes: usize = 0,
    ratio: usize,
    pub fn isKvAsym(l: Layout, c: *const cfg.Config) bool {
        if (c.head_dim != 256 or !kv_asym.envEnabled()) return false;
        const bf16_k = std.math.mul(usize, std.math.mul(usize, l.capacity, c.kv_heads) catch return false, c.head_dim * 2) catch return false;
        for (l.layers[0..l.count]) |layer| {
            if (layer.key.bytes != 0) return layer.key.bytes != bf16_k;
        }
        return false;
    }
    fn reserveLayer(out: *Layout, c: *const cfg.Config, slot: usize, phys: usize, include_ple: bool, use_asym: bool) !void {
        const layer = &out.layers[slot];
        switch (c.kinds[phys]) {
            .linear_attention => {
                layer.conv = try reserve(&out.state_bytes, try product(&.{ c.conv - 1, c.convWidth() }), 2);
                layer.recurrent = try reserve(&out.state_bytes, try product(&.{ c.value_heads, c.value_dim, c.key_dim }), 4);
            },
            .indexed_attention => {
                if (use_asym and c.head_dim == 256) {
                    layer.key = try reserve(&out.kv_bytes, try kv_asym.keyBufferBytes(out.capacity, c.kv_heads, c.head_dim), 1);
                    layer.value = try reserve(&out.kv_bytes, try kv_asym.valueBufferBytes(out.capacity, c.kv_heads, c.head_dim), 1);
                } else {
                    layer.key = try reserve(&out.kv_bytes, try product(&.{ out.capacity, c.kv_heads, c.head_dim }), 2);
                    layer.value = try reserve(&out.kv_bytes, try product(&.{ out.capacity, c.kv_heads, c.head_dim }), 2);
                }
                layer.index = try reserve(&out.kv_bytes, try product(&.{ out.capacity, c.index_dim }), 2);
                layer.pooled = try reserve(&out.kv_bytes, try product(&.{ @max(@as(usize, 1), out.capacity / c.index_ratio), c.index_dim }), 2);
            },
        }
        if (include_ple and c.ple[phys]) {
            layer.ple = try reserve(&out.state_bytes, try product(&.{ c.ple_conv - 1, c.ngram, c.wide() }), 2);
            layer.history = try reserve(&out.history_bytes, c.ngram - 1, 4);
        }
    }
    pub fn of(c: *const cfg.Config, capacity: usize) !Layout {
        if (capacity == 0 or capacity > c.context) return error.Qwen4StateCapacity;
        const use_asym = kv_asym.envEnabled() and c.head_dim == 256;
        var out: Layout = .{ .count = c.layers, .capacity = capacity, .ratio = c.index_ratio };
        for (0..c.layers) |i| try out.reserveLayer(c, i, i, true, use_asym);
        return out;
    }
    pub fn ofSchedule(c: *const cfg.Config, schedule: *const loop_cfg.Schedule, capacity: usize) !Layout {
        if (capacity == 0 or capacity > c.context) return error.Qwen4StateCapacity;
        if (schedule.len == 0 or schedule.len > cfg.max_layers) return error.Qwen4StateCapacity;
        const use_asym = kv_asym.envEnabled() and c.head_dim == 256;
        var out: Layout = .{ .count = schedule.len, .capacity = capacity, .ratio = c.index_ratio };
        for (schedule.slice(), 0..) |step, slot| {
            if (step.state_slot != slot or step.physical_layer >= c.layers) return error.Qwen4StateCapacity;
            if ((c.kinds[step.physical_layer] == .indexed_attention) != step.is_qsa) return error.Qwen4StateCapacity;
            try out.reserveLayer(c, slot, step.physical_layer, step.pass_index == 0, use_asym);
        }
        return out;
    }
    /// KV beyond the prefix and an incomplete pooled block never become part of a kept prompt state.
    pub fn savedBytes(l: Layout, c: *const cfg.Config, at: usize) !usize {
        if (at > l.capacity or l.count == 0 or l.count > cfg.max_layers) return error.Qwen4StateCapacity;
        const use_asym = l.isKvAsym(c);
        var bytes = try std.math.add(usize, l.state_bytes, l.history_bytes);
        for (l.layers[0..l.count], 0..) |layer, i| {
            _ = i;
            if (layer.key.bytes == 0) continue;
            const keys = if (use_asym)
                try std.math.add(usize, try kv_asym.keyBufferBytes(at, c.kv_heads, c.head_dim), try kv_asym.valueBufferBytes(at, c.kv_heads, c.head_dim))
            else
                try product(&.{ at, c.kv_heads, c.head_dim, 4 });
            const raw = try product(&.{ at, c.index_dim, 2 });
            const pool = try product(&.{ at / l.ratio, c.index_dim, 2 });
            bytes = try std.math.add(usize, bytes, try std.math.add(usize, keys, try std.math.add(usize, raw, pool)));
        }
        return bytes;
    }
    pub fn deviceBytes(l: Layout, window: usize) !usize {
        if (window == 0 or window > 128) return error.Qwen4Window;
        // One mutable frame and base/row snapshots. KV storage is shared only inside this stream.
        return std.math.add(usize, l.kv_bytes, try std.math.mul(usize, window + 2, l.state_bytes));
    }
};
