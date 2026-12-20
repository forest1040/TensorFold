//! Ergo Metal runtime state: per-stream hybrid KV cache (local sliding ring + global linear)
//! and FP32/INT8 scratch buffers for decode (M<=16) and chunked prefill (M<=512).
const std = @import("std");
const mtl = @import("metal");
const ergo = @import("ergo");
const scfg = ergo.serving_config;

/// Maximum rows in a single decode/verify window.
pub const window_rows: u32 = 16;
/// Maximum rows in a single chunked prefill forward.
pub const prompt_rows: u32 = 512;
/// Routed MoE sub-batch size inside prefill (keeps routed scratch small on 512 GiB hosts).
pub const moe_batch_rows: u32 = 32;

/// Ring buffer slots for local sliding-window layers (window + one prompt chunk, aligned to 64).
pub fn slidingRingSlots(cfg: scfg.Config) usize {
    return std.mem.alignForward(usize, @as(usize, cfg.sliding_window) + prompt_rows, 64);
}

/// Linear KV slots for global causal layers.
pub fn globalSlots(capacity: usize) usize {
    return std.mem.alignForward(usize, @max(capacity, 1), 64);
}

/// Bytes required for one stream's hybrid KV cache (excluding scratch).
pub fn kvCacheBytes(cfg: scfg.Config, capacity: usize, kv_is_q8: bool) u64 {
    const elem_bytes: u64 = if (kv_is_q8) 1 else 2;
    const scale_bytes_per_slot: u64 = if (kv_is_q8) 2 * @as(u64, cfg.num_key_value_heads) * 4 else 0;
    const per_slot: u64 = 2 * @as(u64, cfg.num_key_value_heads) * @as(u64, cfg.head_dim) * elem_bytes + scale_bytes_per_slot;
    const local_layers: u64 = cfg.localLayerCount();
    const global_layers: u64 = cfg.globalLayerCount();
    return local_layers * slidingRingSlots(cfg) * per_slot + global_layers * globalSlots(capacity) * per_slot;
}

pub const LayerKv = struct {
    k: mtl.Buffer,
    v: mtl.Buffer,
    k_scales: ?mtl.Buffer = null,
    v_scales: ?mtl.Buffer = null,
    ring_slots: u32, // 0 = linear global cache
    slots: usize,

    pub fn deinit(self: *LayerKv) void {
        self.k.deinit();
        self.v.deinit();
        if (self.k_scales) |b| b.deinit();
        if (self.v_scales) |b| b.deinit();
    }

    pub fn appendBuffers(self: *const LayerKv, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.append(gpa, self.k);
        try list.append(gpa, self.v);
        if (self.k_scales) |b| try list.append(gpa, b);
        if (self.v_scales) |b| try list.append(gpa, b);
    }
};

pub const Cache = struct {
    gpa: std.mem.Allocator,
    layers: []LayerKv,
    logits: mtl.Buffer, // FP32 [vocab] (last row logits, shared for CPU inspection)
    argmax_out: mtl.Buffer, // u32 [window_rows] (shared)
    capacity: usize,
    kv_is_q8: bool,
    len: usize = 0,
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, cfg: scfg.Config, capacity: usize, kv_is_q8: bool) !Cache {
        const layers = try gpa.alloc(LayerKv, cfg.num_hidden_layers);
        errdefer gpa.free(layers);
        var built: usize = 0;
        errdefer for (layers[0..built]) |*lkv| lkv.deinit();

        const elem_bytes: usize = if (kv_is_q8) 1 else 2;
        const nkv: usize = cfg.num_key_value_heads;
        const hd: usize = cfg.head_dim;
        const ring = slidingRingSlots(cfg);
        const full = globalSlots(capacity);

        for (0..cfg.num_hidden_layers) |li| {
            const is_local = cfg.isLocalLayer(@intCast(li));
            const slots = if (is_local) ring else full;
            const kv_bytes = @max(slots * nkv * hd * elem_bytes, 16);
            const k = try device.buffer(kv_bytes, mtl.ResourceOptions.private);
            errdefer k.deinit();
            const v = try device.buffer(kv_bytes, mtl.ResourceOptions.private);
            errdefer v.deinit();
            var k_sc: ?mtl.Buffer = null;
            var v_sc: ?mtl.Buffer = null;
            if (kv_is_q8) {
                const sc_bytes = @max(slots * nkv * 4, 16);
                k_sc = try device.buffer(sc_bytes, mtl.ResourceOptions.private);
                errdefer k_sc.?.deinit();
                v_sc = try device.buffer(sc_bytes, mtl.ResourceOptions.private);
            }
            layers[li] = .{
                .k = k,
                .v = v,
                .k_scales = k_sc,
                .v_scales = v_sc,
                .ring_slots = if (is_local) @intCast(slots) else 0,
                .slots = slots,
            };
            built += 1;
        }

        const logits = try device.buffer(@max(@as(usize, cfg.vocab_size) * 4, 16), mtl.ResourceOptions.shared);
        errdefer logits.deinit();
        const argmax_out = try device.buffer(@max(@as(usize, window_rows) * 4, 16), mtl.ResourceOptions.shared);
        return .{
            .gpa = gpa,
            .layers = layers,
            .logits = logits,
            .argmax_out = argmax_out,
            .capacity = capacity,
            .kv_is_q8 = kv_is_q8,
        };
    }

    pub fn setResident(self: *Cache, hook: ?mtl.ResidencySet.Follow) void {
        if (self.follow) |f| {
            for (self.layers) |*lkv| {
                f.leave(f.ctx, lkv.k);
                f.leave(f.ctx, lkv.v);
                if (lkv.k_scales) |b| f.leave(f.ctx, b);
                if (lkv.v_scales) |b| f.leave(f.ctx, b);
            }
            f.leave(f.ctx, self.logits);
            f.leave(f.ctx, self.argmax_out);
        }
        self.follow = hook;
        if (hook) |f| {
            for (self.layers) |*lkv| {
                f.join(f.ctx, lkv.k);
                f.join(f.ctx, lkv.v);
                if (lkv.k_scales) |b| f.join(f.ctx, b);
                if (lkv.v_scales) |b| f.join(f.ctx, b);
            }
            f.join(f.ctx, self.logits);
            f.join(f.ctx, self.argmax_out);
        }
    }

    pub fn appendBuffers(self: *const Cache, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        for (self.layers) |*lkv| try lkv.appendBuffers(gpa, list);
        try list.append(gpa, self.logits);
        try list.append(gpa, self.argmax_out);
    }

    pub fn deinit(self: *Cache) void {
        self.setResident(null);
        for (self.layers) |*lkv| lkv.deinit();
        self.gpa.free(self.layers);
        self.logits.deinit();
        self.argmax_out.deinit();
    }
};

pub const Scratch = struct {
    max_rows: u32,
    moe_rows: u32,
    ids: mtl.Buffer, // u32 [max_rows] (shared)
    positions: mtl.Buffer, // u32 [max_rows] (shared)
    resid: mtl.Buffer, // f32 [max_rows * H]
    x_norm: mtl.Buffer, // f32 [max_rows * H]
    qkv: mtl.Buffer, // f32 [max_rows * (Nq + 2*Nkv) * D]
    q: mtl.Buffer, // f32 [max_rows * Nq * D]
    attn_out: mtl.Buffer, // f32 [max_rows * Nq * D]
    branch: mtl.Buffer, // f32 [max_rows * H]
    dense_h: mtl.Buffer, // f32 [max_rows * max(dense_inter, shared_inter)]
    shared_out: mtl.Buffer, // f32 [max_rows * H]
    router_logits: mtl.Buffer, // f32 [moe_rows * E]
    pick: mtl.Buffer, // i32 [moe_rows * topk]
    wts: mtl.Buffer, // f32 [moe_rows * topk]
    moe_up: mtl.Buffer, // f32 [moe_rows * topk * moe_inter]
    moe_dn: mtl.Buffer, // f32 [moe_rows * topk * H]
    act_i8: mtl.Buffer, // i8 [max_act_elems]
    act_sc: mtl.Buffer, // f32 [max_act_elems / 128]
    dummy_zero: mtl.Buffer, // 16 B placeholder when optional buffers are unused
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn init(device: mtl.Device, cfg: scfg.Config, max_rows: u32) !Scratch {
        const r: usize = @max(max_rows, 1);
        const mr: usize = @min(r, moe_batch_rows);
        const h: usize = cfg.hidden_size;
        const nq: usize = cfg.num_attention_heads;
        const nkv: usize = cfg.num_key_value_heads;
        const hd: usize = cfg.head_dim;
        const q_dim = nq * hd;
        const qkv_dim = (nq + 2 * nkv) * hd;
        const dense_w = @max(@as(usize, cfg.dense_intermediate_size), @as(usize, cfg.shared_intermediate_size));
        const slots = mr * @as(usize, cfg.top_k);
        const moe_i: usize = cfg.moe_intermediate_size;
        // Worst-case activation quantization buffer across dense/shared/qkv/wo/moe.
        const max_act_elems = @max(
            @max(r * h, r * q_dim),
            @max(r * dense_w, slots * moe_i),
        );
        const max_act_blks = @max((max_act_elems + 127) / 128, 1);

        const ids = try device.buffer(@max(r * 4, 16), mtl.ResourceOptions.shared);
        errdefer ids.deinit();
        const positions = try device.buffer(@max(r * 4, 16), mtl.ResourceOptions.shared);
        errdefer positions.deinit();
        const resid = try device.buffer(@max(r * h * 4, 16), mtl.ResourceOptions.private);
        errdefer resid.deinit();
        const x_norm = try device.buffer(@max(r * h * 4, 16), mtl.ResourceOptions.private);
        errdefer x_norm.deinit();
        const qkv = try device.buffer(@max(r * qkv_dim * 4, 16), mtl.ResourceOptions.private);
        errdefer qkv.deinit();
        const q = try device.buffer(@max(r * q_dim * 4, 16), mtl.ResourceOptions.private);
        errdefer q.deinit();
        const attn_out = try device.buffer(@max(r * q_dim * 4, 16), mtl.ResourceOptions.private);
        errdefer attn_out.deinit();
        const branch = try device.buffer(@max(r * h * 4, 16), mtl.ResourceOptions.private);
        errdefer branch.deinit();
        const dense_h = try device.buffer(@max(r * dense_w * 4, 16), mtl.ResourceOptions.private);
        errdefer dense_h.deinit();
        const shared_out = try device.buffer(@max(r * h * 4, 16), mtl.ResourceOptions.private);
        errdefer shared_out.deinit();
        const router_logits = try device.buffer(@max(mr * @as(usize, cfg.num_experts) * 4, 16), mtl.ResourceOptions.private);
        errdefer router_logits.deinit();
        const pick = try device.buffer(@max(slots * 4, 16), mtl.ResourceOptions.private);
        errdefer pick.deinit();
        const wts = try device.buffer(@max(slots * 4, 16), mtl.ResourceOptions.private);
        errdefer wts.deinit();
        const moe_up = try device.buffer(@max(slots * moe_i * 4, 16), mtl.ResourceOptions.private);
        errdefer moe_up.deinit();
        const moe_dn = try device.buffer(@max(slots * h * 4, 16), mtl.ResourceOptions.private);
        errdefer moe_dn.deinit();
        const act_i8 = try device.buffer(@max(max_act_elems, 16), mtl.ResourceOptions.private);
        errdefer act_i8.deinit();
        const act_sc = try device.buffer(@max(max_act_blks * 4, 16), mtl.ResourceOptions.private);
        errdefer act_sc.deinit();
        const dummy_zero = try device.buffer(16, mtl.ResourceOptions.shared);
        @memset(dummy_zero.contents()[0..16], 0);

        return .{
            .max_rows = max_rows,
            .moe_rows = @intCast(mr),
            .ids = ids,
            .positions = positions,
            .resid = resid,
            .x_norm = x_norm,
            .qkv = qkv,
            .q = q,
            .attn_out = attn_out,
            .branch = branch,
            .dense_h = dense_h,
            .shared_out = shared_out,
            .router_logits = router_logits,
            .pick = pick,
            .wts = wts,
            .moe_up = moe_up,
            .moe_dn = moe_dn,
            .act_i8 = act_i8,
            .act_sc = act_sc,
            .dummy_zero = dummy_zero,
        };
    }

    pub fn appendBuffers(self: *const Scratch, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.appendSlice(gpa, &.{
            self.ids,
            self.positions,
            self.resid,
            self.x_norm,
            self.qkv,
            self.q,
            self.attn_out,
            self.branch,
            self.dense_h,
            self.shared_out,
            self.router_logits,
            self.pick,
            self.wts,
            self.moe_up,
            self.moe_dn,
            self.act_i8,
            self.act_sc,
            self.dummy_zero,
        });
    }

    pub fn deinit(self: *Scratch) void {
        self.ids.deinit();
        self.positions.deinit();
        self.resid.deinit();
        self.x_norm.deinit();
        self.qkv.deinit();
        self.q.deinit();
        self.attn_out.deinit();
        self.branch.deinit();
        self.dense_h.deinit();
        self.shared_out.deinit();
        self.router_logits.deinit();
        self.pick.deinit();
        self.wts.deinit();
        self.moe_up.deinit();
        self.moe_dn.deinit();
        self.act_i8.deinit();
        self.act_sc.deinit();
        self.dummy_zero.deinit();
    }
};
