//! Muse-Glimmer-1.5-30B HIP hybrid 3:1 SWA/NoPE verbatim BF16 KV cache allocator.
const std = @import("std");
const hip = @import("hip");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");

const Config = cfg_mod.Config;

pub const KvCache = struct {
    gpa: std.mem.Allocator,
    config: Config,
    plan: layout.KvPlan,
    streams: usize,
    max_chunk_rows: usize,
    stream_bufs: []hip.DeviceBuffer,

    pub fn init(
        gpa: std.mem.Allocator,
        r: *const hip.Runtime,
        s: hip.Stream,
        cfg: *const Config,
        context: usize,
        streams: usize,
        max_chunk_rows: usize,
    ) !KvCache {
        if (streams == 0 or max_chunk_rows == 0) return error.UnsupportedOption;
        const plan = try layout.kvPlanForChunk(cfg, context, max_chunk_rows);
        const stream_len = std.math.cast(usize, plan.stream_bytes) orelse return error.OutOfMemory;
        const bufs = try gpa.alloc(hip.DeviceBuffer, streams);
        errdefer gpa.free(bufs);
        var built: usize = 0;
        errdefer for (bufs[0..built]) |*b| b.free();
        for (bufs) |*b| {
            b.* = try hip.DeviceBuffer.alloc(r, stream_len);
            built += 1;
            try b.fill8Async(0, s);
        }
        try s.synchronize();
        return .{
            .gpa = gpa,
            .config = cfg.*,
            .plan = plan,
            .streams = streams,
            .max_chunk_rows = max_chunk_rows,
            .stream_bufs = bufs,
        };
    }

    pub fn deinit(kv: *KvCache) void {
        for (kv.stream_bufs) |*b| b.free();
        kv.gpa.free(kv.stream_bufs);
        kv.* = undefined;
    }

    pub fn kPtr(kv: *const KvCache, slot: usize, layer: usize) u64 {
        return kv.stream_bufs[slot].base() + kv.plan.per_layer[layer].k_offset;
    }

    pub fn vPtr(kv: *const KvCache, slot: usize, layer: usize) u64 {
        return kv.stream_bufs[slot].base() + kv.plan.per_layer[layer].v_offset;
    }

    pub fn slotsForLayer(kv: *const KvCache, layer: usize) u64 {
        return kv.plan.per_layer[layer].slots;
    }

    pub fn ringWindowForLayer(kv: *const KvCache, layer: usize) u32 {
        return if (kv.plan.per_layer[layer].is_full) 0 else @intCast(kv.config.sliding_window);
    }

    pub fn totalBytes(kv: *const KvCache) u64 {
        return kv.plan.stream_bytes * @as(u64, kv.streams);
    }
};
