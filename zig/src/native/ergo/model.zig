//! Native Ergo `SIOQ0001 v0.9.8` Metal model: zero-copy shard mappings,
//! deduplicated SplitMix64 H128 sign cache, and strict safe/precise pipelines.
const std = @import("std");
const mtl = @import("metal");
const ergo = @import("ergo");
const scfg = ergo.serving_config;
const sv98 = ergo.sioq_v098;
const ms = ergo.metal_sioq_v098;
const K = ms.KernelNames;

pub const pipeline_names = [_][:0]const u8{
    K.rot_h128_i8_blk128,
    K.cpt_r13_prefill_bm256,
    K.cpt_r13_prefill_bm128,
    K.cpt_r13_decode_stripe32,
    K.cpt_r13_moe_indexed,
    K.hi6_lut64_decode,
    K.hi6_lut64_prefill,
    K.hi6_decode,
    K.hi6_prefill,
    K.relu2_expert_norm,
    K.spherical_res_mix,
    K.embed_lookup,
    K.rmsnorm_f32,
    K.residual_norm_f32,
    K.qk_norm_rope_store,
    K.gqa_attn_f32,
    K.bf16_matvec,
    K.sigmoid_topk_router,
    K.expert_rmsnorm_sum_f32,
    K.argmax_f32,
};

pub const Pipelines = struct {
    rot_h128_i8_blk128: mtl.Pipeline,
    cpt_r13_prefill_bm256: mtl.Pipeline,
    cpt_r13_prefill_bm128: mtl.Pipeline,
    cpt_r13_decode_stripe32: mtl.Pipeline,
    cpt_r13_moe_indexed: mtl.Pipeline,
    hi6_lut64_decode: mtl.Pipeline,
    hi6_lut64_prefill: mtl.Pipeline,
    hi6_decode: mtl.Pipeline,
    hi6_prefill: mtl.Pipeline,
    relu2_expert_norm: mtl.Pipeline,
    spherical_res_mix: mtl.Pipeline,
    embed_lookup: mtl.Pipeline,
    rmsnorm_f32: mtl.Pipeline,
    residual_norm_f32: mtl.Pipeline,
    qk_norm_rope_store: mtl.Pipeline,
    gqa_attn_f32: mtl.Pipeline,
    bf16_matvec: mtl.Pipeline,
    sigmoid_topk_router: mtl.Pipeline,
    expert_rmsnorm_sum_f32: mtl.Pipeline,
    argmax_f32: mtl.Pipeline,

    const field_names = [_][]const u8{
        "rot_h128_i8_blk128",
        "cpt_r13_prefill_bm256",
        "cpt_r13_prefill_bm128",
        "cpt_r13_decode_stripe32",
        "cpt_r13_moe_indexed",
        "hi6_lut64_decode",
        "hi6_lut64_prefill",
        "hi6_decode",
        "hi6_prefill",
        "relu2_expert_norm",
        "spherical_res_mix",
        "embed_lookup",
        "rmsnorm_f32",
        "residual_norm_f32",
        "qk_norm_rope_store",
        "gqa_attn_f32",
        "bf16_matvec",
        "sigmoid_topk_router",
        "expert_rmsnorm_sum_f32",
        "argmax_f32",
    };

    pub fn load(device: mtl.Device) !Pipelines {
        var opts = mtl.CompileOptions.mlx();
        opts.math_functions = .precise;
        const lib = try mtl.Library.fromSource(device, ms.metal_source, opts);
        defer lib.deinit();

        var out: Pipelines = undefined;
        var built: usize = 0;
        errdefer inline for (field_names, 0..) |fname, i| {
            if (i < built) @field(out, fname).deinit();
        };
        inline for (field_names, 0..) |fname, i| {
            @field(out, fname) = try mtl.Pipeline.init(device, lib, pipeline_names[i], false);
            built += 1;
        }
        return out;
    }

    pub fn deinit(self: *Pipelines) void {
        inline for (field_names) |fname| {
            @field(self, fname).deinit();
        }
    }
};

pub const SignKey = struct {
    seed: u64,
    cols: u32,
};

pub const SignCache = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    map: std.AutoHashMapUnmanaged(SignKey, mtl.Buffer) = .empty,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device) SignCache {
        return .{ .gpa = gpa, .device = device };
    }

    pub fn getOrCreate(self: *SignCache, seed: u64, cols: u32) !mtl.Buffer {
        const key: SignKey = .{ .seed = seed, .cols = cols };
        if (self.map.get(key)) |buf| return buf;
        const bytes = @as(usize, cols) * 4;
        const buf = try self.device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        sv98.fillSplitMixSignsF32(seed, buf.slice(f32, cols));
        buf.didModifyAll();
        try self.map.put(self.gpa, key, buf);
        return buf;
    }

    pub fn appendBuffers(self: *const SignCache, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        var it = self.map.valueIterator();
        while (it.next()) |buf| try list.append(gpa, buf.*);
    }

    pub fn deinit(self: *SignCache) void {
        var it = self.map.valueIterator();
        while (it.next()) |buf| buf.deinit();
        self.map.deinit(self.gpa);
    }
};

pub const TensorSlice = struct {
    buf: mtl.Buffer,
    data_off: usize,
    scale_off: usize,
    entry: sv98.TensorEntry,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    config: scfg.Config,
    manifest: sv98.Manifest,
    kv_is_q8: bool,
    qk_scale_global: f32,
    maps: []mtl.MappedFile,
    shard_bufs: []mtl.Buffer,
    pipes: Pipelines,
    signs: SignCache,
    load_seconds: f64 = 0,

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        dir: []const u8,
        cfg: scfg.Config,
        manifest_in: sv98.Manifest,
        kv_is_q8: bool,
    ) !*Model {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var mf = manifest_in;
        errdefer mf.deinit(gpa);

        const t0 = std.Io.Clock.awake.now(io);
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();

        const shard_count: usize = mf.shard_count;
        const maps = try gpa.alloc(mtl.MappedFile, shard_count);
        errdefer gpa.free(maps);
        var mapped: usize = 0;
        errdefer for (maps[0..mapped]) |m| m.deinit();

        const shard_bufs = try gpa.alloc(mtl.Buffer, shard_count);
        errdefer gpa.free(shard_bufs);
        var bufs_built: usize = 0;
        errdefer for (shard_bufs[0..bufs_built]) |b| b.deinit();

        var path_buf: [1024]u8 = undefined;
        for (0..shard_count) |si| {
            const p = std.fmt.bufPrint(&path_buf, "{s}/model-{d:0>5}.sioq\x00", .{ dir, si }) catch return error.NameTooLong;
            const path_z: [*:0]const u8 = @ptrCast(p.ptr);
            maps[si] = try mtl.MappedFile.open(path_z);
            mapped += 1;
            const b = try device.bufferNoCopy(@ptrCast(maps[si].bytes.ptr), maps[si].bytes.len, mtl.ResourceOptions.shared);
            shard_bufs[si] = b;
            bufs_built += 1;
        }

        var pipes = try Pipelines.load(device);
        errdefer pipes.deinit();

        var signs = SignCache.init(gpa, device);
        errdefer signs.deinit();

        // Pre-populate H128 sign buffers for every rotated tensor (shared MoE seed deduplicates to 1 buffer).
        try warmSigns(&signs, mf.lm_head);
        for (mf.layers) |le| {
            try warmSigns(&signs, le.wqkv);
            try warmSigns(&signs, le.wo);
            try warmSigns(&signs, le.dense_up);
            try warmSigns(&signs, le.dense_down);
            try warmSigns(&signs, le.shared_up);
            try warmSigns(&signs, le.shared_down);
            try warmSigns(&signs, le.moe_up);
            try warmSigns(&signs, le.moe_down);
        }

        const qk_scale_raw: f32 = @floatCast(@sqrt(@as(f64, cfg.global_attention_scale)));
        const qk_scale_global = roundBf16(qk_scale_raw);

        const elapsed_ns = std.Io.Clock.awake.now(io).toNanoseconds() - t0.toNanoseconds();
        const m = try gpa.create(Model);
        m.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .config = cfg,
            .manifest = mf,
            .kv_is_q8 = kv_is_q8,
            .qk_scale_global = qk_scale_global,
            .maps = maps,
            .shard_bufs = shard_bufs,
            .pipes = pipes,
            .signs = signs,
            .load_seconds = @as(f64, @floatFromInt(elapsed_ns)) / 1e9,
        };
        return m;
    }

    pub fn slice(self: *const Model, e: sv98.TensorEntry) TensorSlice {
        const sh = self.manifest.shards[e.shard_idx];
        return .{
            .buf = self.shard_bufs[e.shard_idx],
            .data_off = @intCast(sh.payload_offset + e.data_off),
            .scale_off = @intCast(sh.payload_offset + e.scale_off),
            .entry = e,
        };
    }

    pub fn totalBytes(self: *const Model) u64 {
        return self.manifest.total_payload_bytes;
    }

    pub fn appendBuffers(self: *const Model, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        for (self.shard_bufs) |b| try list.append(gpa, b);
        try self.signs.appendBuffers(gpa, list);
    }

    pub fn deinit(self: *Model) void {
        self.signs.deinit();
        self.pipes.deinit();
        for (self.shard_bufs) |b| b.deinit();
        self.gpa.free(self.shard_bufs);
        for (self.maps) |m| m.deinit();
        self.gpa.free(self.maps);
        self.manifest.deinit(self.gpa);
        self.queue.deinit();
        self.device.deinit();
        self.gpa.destroy(self);
    }
};

fn warmSigns(signs: *SignCache, opt: ?sv98.TensorEntry) !void {
    const e = opt orelse return;
    if (e.rotation == 1) {
        _ = try signs.getOrCreate(e.rot_seed_right, e.cols);
    }
}

fn roundBf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0) return x;
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = (bits +% 0x7FFF +% lsb) & 0xFFFF0000;
    return @bitCast(rounded);
}
