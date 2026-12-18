//! DeepSeek-V4.1 CUDA runtime PEFT LoRA overlay (Phase C + P13 Graph-Captured Multi-LoRA & _ExpertLoRABank).
//!
//! Mirrors `metal/lora.zig` using `core.runtime_lora`, never merging into quantized base weights:
//!   - Fixed `max_loras = 4` device slot tables (`entry_table_dev`, `expert_bank_table_dev`) and fixed-address
//!     device metadata (`meta_dev`) staged via async H2D BEFORE CUDA graph replay -> 0 CUDA graph breaks!
//!   - Strict 0-ULP Base vs LoRA parity: `meta.active_mask == 0` exits in 1 warp check before touching outputs.
//!   - Stacked `_ExpertLoRABank` contiguous `[num_active_experts, rank, K/N]` layout for 1-launch routed MoE LoRA.
//!   - TP-aware (zero extra allReduce):
//!     * Replicated slots (`wq_a`, `wkv`): full A[rank, K] and B[rank, N] on each rank.
//!     * Column-sharded slots (`wq_b`, `ix_wq_b`, `shared_w1`, `shared_w3`): full A[rank, K], rank-sliced B[rank, n_lo..n_hi].
//!     * Row-sharded slots (`wo_b`, `shared_w2`): rank-sliced A[rank, k_lo..k_hi], full B[rank, N], added into pre-allReduce
//!       partial so existing TP allReduce sums `(x_0 @ A_0^T) @ B^T + (x_1 @ A_1^T) @ B^T = (x @ A^T) @ B^T`.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Config = @import("config.zig").Config;
const part = @import("partition.zig");
const hs = @import("host_stage.zig");
const ops_mod = @import("dsv41_kernels").ops;

const rl = core.runtime_lora;

/// Fixed maximum concurrent LoRA adapter slots in graph-captured device tables (`exllamav3 #749`, `TRT-LLM #21632`).
/// Row slot 0 is strictly reserved for base (no LoRA); slots 1..max_loras map to table indices 0..max_loras-1.
pub const max_loras: usize = 4;

/// Fixed-address device metadata staged via `cuMemcpyHtoDAsync` before every graphed or eager window.
/// Must match `struct Dsv41LoraMeta` in `zig/kernels/cuda/deepseek_v41/glue.cu` byte-for-byte.
pub const DeviceMeta = extern struct {
    active_mask: u64 = 0,
    row_slot: [64]u8 = @splat(0),
    slot_scale: [max_loras]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    max_rank: u32 = 0,
    _pad: [3]u32 = .{ 0, 0, 0 },

    /// Build metadata for a single active adapter slot (1-based `slot_id` in `1..max_loras`) and bitmask `row_mask`.
    /// When `row_mask == 0`, returns all-zero `active_mask` and `row_slot` (guaranteed 0-ULP base fast-exit).
    pub fn fromMask(row_mask: u64, slot_id: u8, max_rank: u32, slot_scales: [max_loras]f32) DeviceMeta {
        var m: DeviceMeta = .{
            .active_mask = row_mask,
            .slot_scale = slot_scales,
            .max_rank = max_rank,
        };
        if (row_mask == 0 or slot_id == 0 or slot_id > max_loras) {
            m.active_mask = 0;
            return m;
        }
        if (row_mask == std.math.maxInt(u64)) {
            @memset(&m.row_slot, slot_id);
        } else {
            for (0..64) |r| {
                if (((row_mask >> @intCast(r)) & 1) != 0) m.row_slot[r] = slot_id;
            }
        }
        return m;
    }

    /// Build heterogeneous multi-LoRA batch metadata from per-row 1-based slot IDs (`0` = base, `1..max_loras` = adapter).
    pub fn fromRowSlots(row_slots: []const u8, max_rank: u32, slot_scales: [max_loras]f32) DeviceMeta {
        var m: DeviceMeta = .{
            .active_mask = 0,
            .slot_scale = slot_scales,
            .max_rank = max_rank,
        };
        const n = @min(row_slots.len, 64);
        for (0..n) |r| {
            const s = row_slots[r];
            if (s >= 1 and s <= max_loras and slot_scales[s - 1] != 0.0) {
                m.row_slot[r] = s;
                m.active_mask |= (@as(u64, 1) << @intCast(r));
            }
        }
        return m;
    }
};

/// Fixed-address per-(layer, module_slot, adapter_slot) device descriptor.
/// Must match `struct Dsv41LoraEntry` in `glue.cu` byte-for-byte.
pub const DeviceEntry = extern struct {
    a_ptr: u64 = 0,
    b_ptr: u64 = 0,
    rank: u32 = 0,
    scale: f32 = 0.0,
};

/// Contiguous stacked `_ExpertLoRABank` descriptor for routed MoE experts (`exllamav3 #750`).
/// Must match `struct Dsv41LoraExpertBank` in `glue.cu` byte-for-byte.
pub const ExpertBankDesc = extern struct {
    a_bank_ptr: u64 = 0,
    b_bank_ptr: u64 = 0,
    exp_to_bank: u64 = 0,
    exp_scales: u64 = 0,
    num_experts: u32 = 0,
    rank: u32 = 0,
    scale: f32 = 0.0,
    _pad: u32 = 0,
};

comptime {
    if (@sizeOf(DeviceMeta) != 104) @compileError("DeviceMeta ABI mismatch with glue.cu Dsv41LoraMeta");
    if (@offsetOf(DeviceMeta, "row_slot") != 8) @compileError("DeviceMeta.row_slot ABI offset mismatch");
    if (@offsetOf(DeviceMeta, "slot_scale") != 72) @compileError("DeviceMeta.slot_scale ABI offset mismatch");
    if (@offsetOf(DeviceMeta, "max_rank") != 88) @compileError("DeviceMeta.max_rank ABI offset mismatch");
    if (@sizeOf(DeviceEntry) != 24) @compileError("DeviceEntry ABI mismatch with glue.cu Dsv41LoraEntry");
    if (@sizeOf(ExpertBankDesc) != 48) @compileError("ExpertBankDesc ABI mismatch with glue.cu Dsv41LoraExpertBank");
}

pub const Slot = enum(u8) {
    wq_a = 0,
    wkv = 1,
    wq_b = 2,
    wo_b = 3,
    ix_wq_b = 4,
    shared_w1 = 5,
    shared_w2 = 6,
    shared_w3 = 7,

    pub const count = 8;

    pub fn parseWeightName(w: []const u8) ?struct { layer: u32, slot: Slot } {
        // Matches CUDA emitter names like "L14.attn.wo_b", "L14.attn.wq_a",
        // "L14.ffn.shared_experts.w1", "L14.shared.0.w1", and "L14.moe.shared.0.w1".
        if (w.len < 4 or w[0] != 'L') return null;
        const dot = std.mem.indexOfScalar(u8, w, '.') orelse return null;
        const l = std.fmt.parseInt(u32, w[1..dot], 10) catch return null;
        const suf = w[dot + 1 ..];
        inline for (0..Slot.count) |si| {
            const sl: Slot = @fromBackingInt(@intCast(si));
            if (std.mem.eql(u8, suf, sl.suffix())) return .{ .layer = l, .slot = sl };
        }
        if (std.mem.eql(u8, suf, "moe.shared.0.w1") or std.mem.eql(u8, suf, "shared.0.w1") or std.mem.eql(u8, suf, "ffn.shared.w1")) return .{ .layer = l, .slot = .shared_w1 };
        if (std.mem.eql(u8, suf, "moe.shared.0.w2") or std.mem.eql(u8, suf, "shared.0.w2") or std.mem.eql(u8, suf, "ffn.shared.w2")) return .{ .layer = l, .slot = .shared_w2 };
        if (std.mem.eql(u8, suf, "moe.shared.0.w3") or std.mem.eql(u8, suf, "shared.0.w3") or std.mem.eql(u8, suf, "ffn.shared.w3")) return .{ .layer = l, .slot = .shared_w3 };
        return null;
    }

    pub fn suffix(s: Slot) []const u8 {
        return switch (s) {
            .wq_a => "attn.wq_a",
            .wkv => "attn.wkv",
            .wq_b => "attn.wq_b",
            .wo_b => "attn.wo_b",
            .ix_wq_b => "attn.ix_wq_b",
            .shared_w1 => "ffn.shared_experts.w1",
            .shared_w2 => "ffn.shared_experts.w2",
            .shared_w3 => "ffn.shared_experts.w3",
        };
    }
};

/// Parse a routed-expert module name like `"layers.14.ffn.experts.7.w2"` -> `{ layer = 14, expert = 7 }`.
pub fn parseRoutedW2Module(module: []const u8) ?struct { layer: u32, expert: u32 } {
    if (!std.mem.startsWith(u8, module, "layers.")) return null;
    const rest = module["layers.".len..];
    const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot1], 10) catch return null;
    const after_l = rest[dot1 + 1 ..];
    const exp_prefix = "ffn.experts.";
    if (!std.mem.startsWith(u8, after_l, exp_prefix)) return null;
    const after_e = after_l[exp_prefix.len..];
    const dot2 = std.mem.indexOfScalar(u8, after_e, '.') orelse return null;
    const expert = std.fmt.parseInt(u32, after_e[0..dot2], 10) catch return null;
    const tail = after_e[dot2 + 1 ..];
    if (!std.mem.eql(u8, tail, "w2")) return null;
    return .{ .layer = layer, .expert = expert };
}

pub const Pair = struct {
    a_ptr: u64,
    b_ptr: u64,
    k: u32,
    n: u32,
    rank: u32,
    scale: f32,
};

/// Host-side contiguous layout planner for stacked routed-expert `_ExpertLoRABank` slabs.
pub const ExpertBankLayout = struct {
    num_experts: u32,
    num_active: u32,
    rank: u32,
    k: u32,
    n: u32,
    a_off: usize,
    b_off: usize,
    map_off: usize,
    scales_off: usize,
    total_bytes: usize,

    pub fn plan(base_off: usize, num_experts: u32, num_active: u32, rank: u32, k: u32, n: u32) ExpertBankLayout {
        var off = std.mem.alignForward(usize, base_off, 256);
        const a_off = off;
        off += @as(usize, num_active) * rank * k * @sizeOf(u16);
        off = std.mem.alignForward(usize, off, 256);
        const b_off = off;
        off += @as(usize, num_active) * rank * n * @sizeOf(u16);
        off = std.mem.alignForward(usize, off, 256);
        const map_off = off;
        off += @as(usize, num_experts) * @sizeOf(i32);
        off = std.mem.alignForward(usize, off, 256);
        const scales_off = off;
        off += @as(usize, num_active) * @sizeOf(f32);
        off = std.mem.alignForward(usize, off, 256);
        return .{
            .num_experts = num_experts,
            .num_active = num_active,
            .rank = rank,
            .k = k,
            .n = n,
            .a_off = a_off,
            .b_off = b_off,
            .map_off = map_off,
            .scales_off = scales_off,
            .total_bytes = off - base_off,
        };
    }
};

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
}

pub const Adapter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    /// Primary slot 0 backing buffer (kept for compatibility; additional slots 1..3 live in `slot_bufs`).
    buf: cuda.DeviceBuffer,
    slot_bufs: [max_loras]?cuda.DeviceBuffer = @splat(null),
    slot_active: [max_loras]bool = @splat(false),
    slot_ranks: [max_loras]u32 = @splat(0),
    slot_scales: [max_loras]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    slot_digests: [max_loras][32]u8 = @splat(@splat(0)),
    slot_tags_hi: [max_loras]u23 = @splat(1),
    slot_aliases: [max_loras]?[]u8 = @splat(null),
    /// Fixed-address device table `[layers][Slot.count][max_loras]DeviceEntry` (never relocated -> 0 graph breaks!).
    entry_table_dev: cuda.DeviceBuffer,
    /// Fixed-address host mirror of `entry_table_dev` for O(1) slot presence queries & multi-slot updates.
    entry_table_host: []DeviceEntry,
    /// Fixed-address device table `[layers][max_loras]ExpertBankDesc` for stacked routed-expert LoRA banks.
    expert_bank_table_dev: cuda.DeviceBuffer,
    expert_bank_table_host: []ExpertBankDesc,
    /// Per-(layer, slot) presence bitmap across the `max_loras = 4` adapter slots (bit s = 1 iff slot s has overlay).
    slot_present_mask: []u8,
    /// Per-layer presence bitmap for routed-expert `_ExpertLoRABank` across `max_loras = 4` slots.
    expert_bank_present_mask: []u8,
    /// Fixed-address device metadata updated via async H2D BEFORE graph replay.
    meta_dev: cuda.DeviceBuffer,
    meta_stages: [2]hs.Stage = @splat(.{}),
    meta_half: u1 = 0,
    last_staged_meta: DeviceMeta = .{},
    meta_staged_once: bool = false,
    /// Shared scratch for stage A intermediate activations `H[rows, rank_stride]` (or `[pairs, rank_stride]`).
    scratch: cuda.DeviceBuffer,
    scratch_rows: u32,
    /// Stride between rows in `scratch` (max rank across all loaded slots, >= 1).
    rank: u32,
    layers: u32,
    experts: u32,
    scale_mult: f32,
    /// Content-derived SHA-256 identity over slot 0 adapter weights/config + canonical `scale_mult`.
    cache_digest: [32]u8 = @splat(0),
    /// Non-zero 23-bit cache tag placed into bits 9..31 of CUDA `sessions.Store` entry tags.
    cache_tag_hi: u23 = 1,
    alias: ?[]u8 = null,
    /// Legacy slot 0 dense table (indexed by `layer * Slot.count + slot`).
    table: []?Pair,
    module_count: u32,
    routed_module_count: u32 = 0,

    pub const CacheIdentity = struct {
        digest: [32]u8,
        tag_hi: u23,
    };

    /// Derive a non-zero 23-bit session tag prefix from a 32-byte cache digest (0 is strictly reserved for base).
    pub fn cacheTagHiFromDigest(digest: [32]u8) u23 {
        const raw: u23 = @truncate(std.mem.readInt(u32, digest[0..4], .little));
        return if (raw == 0) 1 else raw;
    }

    /// Deterministically bind an adapter's content digest and `scale_mult` into a KV cache namespace.
    pub fn computeCacheIdentity(adapter_digest: [32]u8, scale_mult: f32) CacheIdentity {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("dsv41-lora-kv-v1\x00");
        h.update(&adapter_digest);
        const scale_bits: u32 = if (scale_mult == 0.0) 0 else @bitCast(scale_mult);
        var sb: [4]u8 = undefined;
        std.mem.writeInt(u32, &sb, scale_bits, .little);
        h.update(&sb);
        var digest: [32]u8 = undefined;
        h.final(&digest);
        return .{ .digest = digest, .tag_hi = cacheTagHiFromDigest(digest) };
    }

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        c: *const Config,
        rank_id: usize,
        world: usize,
        adapter_dir: []const u8,
        scale_mult: f32,
        alias_opt: ?[]const u8,
        max_rows: u32,
    ) !*Adapter {
        var tmp = std.heap.ArenaAllocator.init(gpa);
        defer tmp.deinit();
        const ta = tmp.allocator();

        const dense_targets = @as(usize, c.layers) * Slot.count;
        const routed_targets = @as(usize, c.layers) * @as(usize, c.experts);
        const targets = try ta.alloc(rl.Target, dense_targets + routed_targets);
        var nt: usize = 0;
        const dims = [Slot.count][2]usize{
            .{ c.q_lora, c.hidden },
            .{ c.head_dim, c.hidden },
            .{ @as(usize, c.heads) * c.head_dim, c.q_lora },
            .{ c.hidden, @as(usize, c.o_groups) * c.o_lora },
            .{ @as(usize, c.index_heads) * c.index_dim, c.q_lora },
            .{ c.expert_width, c.hidden },
            .{ c.hidden, c.expert_width },
            .{ c.expert_width, c.hidden },
        };
        for (0..c.layers) |l| {
            inline for (0..Slot.count) |si| {
                const slot: Slot = @fromBackingInt(@intCast(si));
                const name = try std.fmt.allocPrint(ta, "layers.{d}.{s}", .{ l, slot.suffix() });
                targets[nt] = .{
                    .module = name,
                    .n = dims[si][0],
                    .k = dims[si][1],
                    .storage = .{ .dense = .bf16 },
                };
                nt += 1;
            }
            for (0..c.experts) |ex| {
                const name = try std.fmt.allocPrint(ta, "layers.{d}.ffn.experts.{d}.w2", .{ l, ex });
                targets[nt] = .{
                    .module = name,
                    .n = c.hidden,
                    .k = c.expert_width,
                    .storage = .{ .dense = .bf16 },
                };
                nt += 1;
            }
        }

        var base_digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash("deepseek_v41", &base_digest, .{});
        const base_id = rl.BaseIdentity.fromDigest(base_digest);
        var prepared = try rl.load(gpa, io, base_id, adapter_dir, targets[0..nt]);
        defer prepared.deinit();

        // Compute rank-local slice geometry per slot (matching block_attn.zig / release_moe.zig).
        const SliceInfo = struct { k_lo: usize, k_len: usize, n_lo: usize, n_len: usize };
        const head_sh = try part.outputShare(c.heads, c.o_groups, rank_id, world);
        const ogrp_sh = try part.outputGroups(c.o_groups, rank_id, world);
        const sw_sh = try part.expertShare(c, rank_id, world);

        const sliceFor = struct {
            fn f(sl: Slot, cfg: *const Config, hsh: part.Share, osh: part.Share, ssh: part.Share) SliceInfo {
                return switch (sl) {
                    .wq_a => .{ .k_lo = 0, .k_len = cfg.hidden, .n_lo = 0, .n_len = cfg.q_lora },
                    .wkv => .{ .k_lo = 0, .k_len = cfg.hidden, .n_lo = 0, .n_len = cfg.head_dim },
                    .wq_b => .{ .k_lo = 0, .k_len = cfg.q_lora, .n_lo = hsh.lo * cfg.head_dim, .n_len = hsh.len * cfg.head_dim },
                    .wo_b => .{ .k_lo = osh.lo * cfg.o_lora, .k_len = osh.len * cfg.o_lora, .n_lo = 0, .n_len = cfg.hidden },
                    .ix_wq_b => .{ .k_lo = 0, .k_len = cfg.q_lora, .n_lo = 0, .n_len = cfg.index_heads * cfg.index_dim },
                    .shared_w1, .shared_w3 => .{ .k_lo = 0, .k_len = cfg.hidden, .n_lo = ssh.lo, .n_len = ssh.len },
                    .shared_w2 => .{ .k_lo = ssh.lo, .k_len = ssh.len, .n_lo = 0, .n_len = cfg.hidden },
                };
            }
        }.f;

        const table = try gpa.alloc(?Pair, dense_targets);
        errdefer gpa.free(table);
        @memset(table, null);

        const entry_table_host = try gpa.alloc(DeviceEntry, dense_targets * max_loras);
        errdefer gpa.free(entry_table_host);
        @memset(entry_table_host, .{});

        const expert_bank_table_host = try gpa.alloc(ExpertBankDesc, @as(usize, c.layers) * max_loras);
        errdefer gpa.free(expert_bank_table_host);
        @memset(expert_bank_table_host, .{});

        const slot_present_mask = try gpa.alloc(u8, dense_targets);
        errdefer gpa.free(slot_present_mask);
        @memset(slot_present_mask, 0);

        const expert_bank_present_mask = try gpa.alloc(u8, c.layers);
        errdefer gpa.free(expert_bank_present_mask);
        @memset(expert_bank_present_mask, 0);

        const Parsed = struct { l: u32, sl: Slot, si: SliceInfo, a_off: usize, b_off: usize, ov_idx: usize };
        const RoutedParsed = struct { l: u32, exp: u32, ov_idx: usize };
        var parsed: std.ArrayListUnmanaged(Parsed) = .empty;
        var routed_per_layer = try ta.alloc(std.ArrayListUnmanaged(RoutedParsed), c.layers);
        for (routed_per_layer) |*rl_list| rl_list.* = .empty;

        var total_bytes: usize = 0;

        for (prepared.overlays, 0..) |ov, oi| {
            if (parseRoutedW2Module(ov.module)) |rm| {
                if (rm.layer < c.layers and rm.expert < c.experts) {
                    try routed_per_layer[rm.layer].append(ta, .{ .l = rm.layer, .exp = rm.expert, .ov_idx = oi });
                }
                continue;
            }
            if (!std.mem.startsWith(u8, ov.module, "layers.")) continue;
            const rest = ov.module["layers.".len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
            const l = std.fmt.parseInt(u32, rest[0..dot], 10) catch continue;
            if (l >= c.layers) continue;
            const suf = rest[dot + 1 ..];
            var found_slot: ?Slot = null;
            inline for (0..Slot.count) |si| {
                const sl: Slot = @fromBackingInt(@intCast(si));
                if (std.mem.eql(u8, suf, sl.suffix())) found_slot = sl;
            }
            const sl = found_slot orelse continue;
            const info = sliceFor(sl, c, head_sh, ogrp_sh, sw_sh);
            total_bytes = std.mem.alignForward(usize, total_bytes, 256);
            const a_off = total_bytes;
            total_bytes += ov.rank * info.k_len * @sizeOf(u16);
            total_bytes = std.mem.alignForward(usize, total_bytes, 256);
            const b_off = total_bytes;
            total_bytes += ov.rank * info.n_len * @sizeOf(u16);
            try parsed.append(ta, .{ .l = l, .sl = sl, .si = info, .a_off = a_off, .b_off = b_off, .ov_idx = oi });
        }

        // Plan contiguous stacked `_ExpertLoRABank` slabs per layer for any routed expert w2 overlays.
        const layer_bank_layouts = try ta.alloc(?ExpertBankLayout, c.layers);
        @memset(layer_bank_layouts, null);
        for (0..c.layers) |l| {
            const list = routed_per_layer[l].items;
            if (list.len == 0) continue;
            const rk: u32 = @intCast(prepared.overlays[list[0].ov_idx].rank);
            const layout = ExpertBankLayout.plan(total_bytes, c.experts, @intCast(list.len), rk, @intCast(sw_sh.len), c.hidden);
            total_bytes += layout.total_bytes;
            layer_bank_layouts[l] = layout;
        }

        const host = try ta.alloc(u8, @max(total_bytes, 256));
        @memset(host, 0);

        for (parsed.items) |p| {
            const ov = prepared.overlays[p.ov_idx];
            // Copy rank-sliced A: [rank, k_lo..k_lo+k_len] in BF16.
            const a_dst: [*]u16 = @ptrCast(@alignCast(host.ptr + p.a_off));
            for (0..ov.rank) |r| {
                const src_row = ov.a[r * ov.k + p.si.k_lo ..][0..p.si.k_len];
                for (src_row, 0..) |v, k| a_dst[r * p.si.k_len + k] = f32ToBf16(v);
            }
            // Transpose & slice B: [n_lo..n_lo+n_len, rank] -> [rank, n_len] in BF16.
            const b_dst: [*]u16 = @ptrCast(@alignCast(host.ptr + p.b_off));
            for (0..p.si.n_len) |col| {
                const src_row = ov.b[(p.si.n_lo + col) * ov.rank ..][0..ov.rank];
                for (0..ov.rank) |r| b_dst[r * p.si.n_len + col] = f32ToBf16(src_row[r]);
            }
        }

        var routed_mod_count: u32 = 0;
        for (0..c.layers) |l| {
            const layout = layer_bank_layouts[l] orelse continue;
            const list = routed_per_layer[l].items;
            const a_bank: [*]u16 = @ptrCast(@alignCast(host.ptr + layout.a_off));
            const b_bank: [*]u16 = @ptrCast(@alignCast(host.ptr + layout.b_off));
            const map_dst: [*]i32 = @ptrCast(@alignCast(host.ptr + layout.map_off));
            const scales_dst: [*]f32 = @ptrCast(@alignCast(host.ptr + layout.scales_off));
            @memset(map_dst[0..c.experts], -1);
            for (list, 0..) |rp, bidx| {
                const ov = prepared.overlays[rp.ov_idx];
                map_dst[rp.exp] = @intCast(bidx);
                scales_dst[bidx] = @floatCast(ov.scale * @as(f64, scale_mult));
                const a_dst = a_bank + bidx * layout.rank * layout.k;
                for (0..ov.rank) |r| {
                    const src_row = ov.a[r * ov.k + sw_sh.lo ..][0..sw_sh.len];
                    for (src_row, 0..) |v, k| a_dst[r * layout.k + k] = f32ToBf16(v);
                }
                const b_dst = b_bank + bidx * layout.rank * layout.n;
                for (0..layout.n) |col| {
                    const src_row = ov.b[col * ov.rank ..][0..ov.rank];
                    for (0..ov.rank) |r| b_dst[r * layout.n + col] = f32ToBf16(src_row[r]);
                }
                routed_mod_count += 1;
            }
        }

        var buf = try cuda.DeviceBuffer.alloc(d, host.len);
        errdefer buf.free();
        try buf.upload(0, host);

        var mod_count: u32 = 0;
        for (parsed.items) |p| {
            const ov = prepared.overlays[p.ov_idx];
            const idx = @as(usize, p.l) * Slot.count + @backingInt(p.sl);
            const eff_scale: f32 = @floatCast(ov.scale * @as(f64, scale_mult));
            table[idx] = .{
                .a_ptr = buf.ptr + p.a_off,
                .b_ptr = buf.ptr + p.b_off,
                .k = @intCast(p.si.k_len),
                .n = @intCast(p.si.n_len),
                .rank = @intCast(ov.rank),
                .scale = eff_scale,
            };
            entry_table_host[idx * max_loras + 0] = .{
                .a_ptr = buf.ptr + p.a_off,
                .b_ptr = buf.ptr + p.b_off,
                .rank = @intCast(ov.rank),
                .scale = eff_scale,
            };
            slot_present_mask[idx] |= 1;
            mod_count += 1;
        }

        for (0..c.layers) |l| {
            const layout = layer_bank_layouts[l] orelse continue;
            expert_bank_table_host[l * max_loras + 0] = .{
                .a_bank_ptr = buf.ptr + layout.a_off,
                .b_bank_ptr = buf.ptr + layout.b_off,
                .exp_to_bank = buf.ptr + layout.map_off,
                .exp_scales = buf.ptr + layout.scales_off,
                .num_experts = c.experts,
                .rank = layout.rank,
                .scale = scale_mult,
            };
            expert_bank_present_mask[l] |= 1;
        }

        var entry_table_dev = try cuda.DeviceBuffer.alloc(d, @max(entry_table_host.len * @sizeOf(DeviceEntry), 256));
        errdefer entry_table_dev.free();
        try entry_table_dev.upload(0, std.mem.sliceAsBytes(entry_table_host));

        var expert_bank_table_dev = try cuda.DeviceBuffer.alloc(d, @max(expert_bank_table_host.len * @sizeOf(ExpertBankDesc), 256));
        errdefer expert_bank_table_dev.free();
        try expert_bank_table_dev.upload(0, std.mem.sliceAsBytes(expert_bank_table_host));

        var meta_dev = try cuda.DeviceBuffer.alloc(d, 256);
        errdefer meta_dev.free();
        const zero_meta: DeviceMeta = .{};
        try meta_dev.upload(0, std.mem.asBytes(&zero_meta));

        const eff_rank: u32 = @max(@as(u32, @intCast(prepared.rank)), 1);
        const scratch_rows: u32 = @max(max_rows, 2048);
        const scratch_bytes = std.mem.alignForward(usize, @as(usize, scratch_rows) * eff_rank * @sizeOf(f32), 256);
        var scratch = try cuda.DeviceBuffer.alloc(d, @max(scratch_bytes, 256));
        errdefer scratch.free();

        const alias_copy: ?[]u8 = if (alias_opt) |al| (if (al.len > 0) try gpa.dupe(u8, al) else null) else null;
        errdefer if (alias_copy) |ac| gpa.free(ac);

        const cache_id = computeCacheIdentity(prepared.adapter.digest, scale_mult);

        const self = try gpa.create(Adapter);
        self.* = .{
            .gpa = gpa,
            .d = d,
            .buf = buf,
            .entry_table_dev = entry_table_dev,
            .entry_table_host = entry_table_host,
            .expert_bank_table_dev = expert_bank_table_dev,
            .expert_bank_table_host = expert_bank_table_host,
            .slot_present_mask = slot_present_mask,
            .expert_bank_present_mask = expert_bank_present_mask,
            .meta_dev = meta_dev,
            .scratch = scratch,
            .scratch_rows = scratch_rows,
            .rank = eff_rank,
            .layers = c.layers,
            .experts = c.experts,
            .scale_mult = scale_mult,
            .cache_digest = cache_id.digest,
            .cache_tag_hi = cache_id.tag_hi,
            .alias = alias_copy,
            .table = table,
            .module_count = mod_count,
            .routed_module_count = routed_mod_count,
        };
        self.slot_active[0] = true;
        self.slot_ranks[0] = eff_rank;
        self.slot_scales[0] = 1.0;
        self.slot_digests[0] = cache_id.digest;
        self.slot_tags_hi[0] = cache_id.tag_hi;
        self.slot_aliases[0] = alias_copy;
        if (rank_id == 0) {
            std.log.scoped(.dsv41).info("cuda runtime LoRA loaded ({d} dense + {d} routed-bank modules, rank {d}, max_loras={d}, scale_mult {d:.3}, {d} KiB/rank GPU, alias={s}, tag_hi=0x{x:0>6})", .{
                mod_count,
                routed_mod_count,
                self.rank,
                max_loras,
                scale_mult,
                total_bytes >> 10,
                if (alias_copy) |ac| ac else "<all-requests>",
                self.cache_tag_hi,
            });
        }
        return self;
    }

    pub fn deinit(self: *Adapter) void {
        for (&self.meta_stages) |*st| st.close() catch {};
        self.meta_dev.free();
        self.expert_bank_table_dev.free();
        self.entry_table_dev.free();
        self.scratch.free();
        self.buf.free();
        for (self.slot_bufs[1..]) |*mb| if (mb.*) |*b| b.free();
        for (self.slot_aliases[1..]) |ma| if (ma) |ac| self.gpa.free(ac);
        self.gpa.free(self.expert_bank_present_mask);
        self.gpa.free(self.slot_present_mask);
        self.gpa.free(self.expert_bank_table_host);
        self.gpa.free(self.entry_table_host);
        self.gpa.free(self.table);
        if (self.alias) |ac| self.gpa.free(ac);
        self.gpa.destroy(self);
    }

    /// Wait for any in-flight pinned H2D metadata transfers before tearing down buffers.
    pub fn drain(self: *Adapter) !void {
        for (&self.meta_stages) |*st| try st.wait();
    }

    /// Fixed device pointer of `DeviceEntry[max_loras]` for `(layer, slot)`.
    pub fn entriesDevPtr(self: *const Adapter, layer: u32, slot: Slot) u64 {
        const idx = (@as(usize, layer) * Slot.count + @backingInt(slot)) * max_loras;
        return self.entry_table_dev.ptr + idx * @sizeOf(DeviceEntry);
    }

    /// Fixed device pointer of `ExpertBankDesc[max_loras]` for `layer`.
    pub fn expertBanksDevPtr(self: *const Adapter, layer: u32) u64 {
        const idx = @as(usize, layer) * max_loras;
        return self.expert_bank_table_dev.ptr + idx * @sizeOf(ExpertBankDesc);
    }

    pub fn hasAnySlot(self: *const Adapter, layer: u32, slot: Slot) bool {
        if (layer >= self.layers) return false;
        return self.slot_present_mask[@as(usize, layer) * Slot.count + @backingInt(slot)] != 0;
    }

    pub fn hasAnyExpertBank(self: *const Adapter, layer: u32) bool {
        if (layer >= self.layers) return false;
        return self.expert_bank_present_mask[layer] != 0;
    }

    pub fn get(self: *const Adapter, layer: u32, slot: Slot) ?Pair {
        if (layer >= self.layers) return null;
        return self.table[@as(usize, layer) * Slot.count + @backingInt(slot)];
    }

    /// Stage `DeviceMeta` to fixed `meta_dev` via pinned async H2D BEFORE CUDA graph replay (0 graph breaks!).
    pub fn stageMeta(self: *Adapter, stream: cuda.Stream, row_mask: u64) !void {
        const meta = DeviceMeta.fromMask(row_mask, 1, self.rank, self.slot_scales);
        return self.stageMetaValue(stream, meta);
    }

    /// Stage heterogeneous per-row adapter slot metadata to fixed `meta_dev` BEFORE graph replay.
    pub fn stageMetaSlots(self: *Adapter, stream: cuda.Stream, row_slots: []const u8) !void {
        const meta = DeviceMeta.fromRowSlots(row_slots, self.rank, self.slot_scales);
        return self.stageMetaValue(stream, meta);
    }

    pub fn stageMetaValue(self: *Adapter, stream: cuda.Stream, meta: DeviceMeta) !void {
        if (self.meta_staged_once and std.mem.eql(u8, std.mem.asBytes(&self.last_staged_meta), std.mem.asBytes(&meta))) {
            return;
        }
        const st = &self.meta_stages[self.meta_half];
        const dst = try st.take(stream.d, @sizeOf(DeviceMeta));
        @memcpy(dst, std.mem.asBytes(&meta));
        try st.copyTo(self.meta_dev, 0, stream);
        self.meta_half +%= 1;
        self.last_staged_meta = meta;
        self.meta_staged_once = true;
    }

    /// Graph-safe dense BF16-input LoRA dispatch: reads fixed `entry_table_dev` + `meta_dev` with 0 host branches on `row_mask`!
    /// Falls back cleanly to legacy scalar-mask kernels when running on an older fatbin lacking `lora_a_graph`.
    pub fn applyGraphed(
        self: *const Adapter,
        ops: ops_mod.Ops,
        layer: u32,
        slot: Slot,
        x_ptr: u64,
        y_ptr: u64,
        k_dim: usize,
        n_dim: usize,
        rows: usize,
        f32_out: bool,
        fallback_row_mask: u64,
    ) !void {
        if (rows == 0 or !self.hasAnySlot(layer, slot)) return;
        const has_graph_kernels = ops.f.lora_a_graph != null and (if (f32_out) ops.f.lora_b_f32_graph != null else ops.f.lora_b_bf16_graph != null);
        if (!has_graph_kernels) {
            return self.apply(ops, layer, slot, x_ptr, y_ptr, rows, f32_out, fallback_row_mask);
        }
        const entries4 = self.entriesDevPtr(layer, slot);
        const out_elem: usize = if (f32_out) 4 else 2;
        var r0: usize = 0;
        while (r0 < rows) {
            const rn = @min(rows - r0, @as(usize, self.scratch_rows));
            const xp = x_ptr + r0 * k_dim * 2;
            const yp = y_ptr + r0 * n_dim * out_elem;
            try ops.loraAGraph(xp, entries4, self.scratch.ptr, self.meta_dev.ptr, k_dim, rn, self.rank, r0);
            if (f32_out) {
                try ops.loraBAddF32Graph(self.scratch.ptr, entries4, yp, self.meta_dev.ptr, n_dim, rn, self.rank, r0);
            } else {
                try ops.loraBAddBf16Graph(self.scratch.ptr, entries4, yp, self.meta_dev.ptr, n_dim, rn, self.rank, r0);
            }
            r0 += rn;
        }
    }

    /// Graph-safe dense FP8-input LoRA dispatch (used for CUDA `shared_w2` reading `L.rel.sq`/`L.rel.sqs` directly).
    pub fn applyFp8Graphed(
        self: *const Adapter,
        ops: ops_mod.Ops,
        layer: u32,
        slot: Slot,
        x_codes_ptr: u64,
        x_scales_ptr: u64,
        y_ptr: u64,
        k_dim: usize,
        n_dim: usize,
        rows: usize,
        f32_out: bool,
    ) !void {
        if (rows == 0 or !self.hasAnySlot(layer, slot)) return;
        if (ops.f.lora_a_fp8_graph == null) return;
        const entries4 = self.entriesDevPtr(layer, slot);
        const out_elem: usize = if (f32_out) 4 else 2;
        var r0: usize = 0;
        while (r0 < rows) {
            const rn = @min(rows - r0, @as(usize, self.scratch_rows));
            const xcp = x_codes_ptr + r0 * k_dim;
            const xsp = x_scales_ptr + r0 * (k_dim >> 5);
            const yp = y_ptr + r0 * n_dim * out_elem;
            try ops.loraAFp8Graph(xcp, xsp, entries4, self.scratch.ptr, self.meta_dev.ptr, k_dim, rn, self.rank, r0);
            if (f32_out) {
                try ops.loraBAddF32Graph(self.scratch.ptr, entries4, yp, self.meta_dev.ptr, n_dim, rn, self.rank, r0);
            } else {
                try ops.loraBAddBf16Graph(self.scratch.ptr, entries4, yp, self.meta_dev.ptr, n_dim, rn, self.rank, r0);
            }
            r0 += rn;
        }
    }

    /// Graph-safe grouped `_ExpertLoRABank` dispatch for routed expert `w2` partials (1 launch over all `pairs = R * topk`!).
    pub fn applyExpertBankGraphed(
        self: *const Adapter,
        ops: ops_mod.Ops,
        layer: u32,
        x_codes_ptr: u64,
        x_scales_ptr: u64,
        pair_tok_ptr: u64,
        picks_ptr: u64,
        y_part_ptr: u64,
        k_dim: usize,
        n_dim: usize,
        pairs: usize,
        topk: usize,
    ) !void {
        if (pairs == 0 or !self.hasAnyExpertBank(layer)) return;
        if (ops.f.lora_expert_bank_a_fp8_graph == null or ops.f.lora_expert_bank_b_bf16_graph == null) return;
        const banks4 = self.expertBanksDevPtr(layer);
        var p0: usize = 0;
        while (p0 < pairs) {
            const pn = @min(pairs - p0, @as(usize, self.scratch_rows));
            const xcp = x_codes_ptr + p0 * k_dim;
            const xsp = x_scales_ptr + p0 * (k_dim >> 5);
            const ptp = pair_tok_ptr + p0 * @sizeOf(i32);
            const ypp = y_part_ptr + p0 * n_dim * @sizeOf(u16);
            try ops.loraExpertBankAFp8Graph(xcp, xsp, ptp, picks_ptr, banks4, self.scratch.ptr, self.meta_dev.ptr, k_dim, pn, topk, self.rank);
            try ops.loraExpertBankBAddBf16Graph(self.scratch.ptr, ptp, picks_ptr, banks4, ypp, self.meta_dev.ptr, n_dim, pn, topk, self.rank);
            p0 += pn;
        }
    }

    /// Legacy scalar-mask launch `y += scale * (x @ A^T) @ B^T` for active rows on `ops.stream`.
    pub fn apply(
        self: *const Adapter,
        ops: ops_mod.Ops,
        layer: u32,
        slot: Slot,
        x_ptr: u64,
        y_ptr: u64,
        rows: usize,
        f32_out: bool,
        row_mask: u64,
    ) !void {
        if (rows == 0 or row_mask == 0) return;
        const pair = self.get(layer, slot) orelse return;
        if (pair.scale == 0.0) return;
        var r0: usize = 0;
        const out_elem: usize = if (f32_out) 4 else 2;
        while (r0 < rows) {
            const rn = @min(rows - r0, @as(usize, self.scratch_rows));
            const mask_chunk: u64 = if (row_mask == 0xFFFFFFFFFFFFFFFF)
                0xFFFFFFFFFFFFFFFF
            else if (r0 < 64)
                (row_mask >> @intCast(r0))
            else
                0;
            if (mask_chunk != 0) {
                const xp = x_ptr + r0 * @as(usize, pair.k) * 2;
                const yp = y_ptr + r0 * @as(usize, pair.n) * out_elem;
                try ops.loraA(xp, pair.a_ptr, self.scratch.ptr, pair.k, rn, pair.rank, mask_chunk);
                if (f32_out) {
                    try ops.loraBAddF32(self.scratch.ptr, pair.b_ptr, yp, pair.n, rn, pair.rank, pair.scale, mask_chunk);
                } else {
                    try ops.loraBAddBf16(self.scratch.ptr, pair.b_ptr, yp, pair.n, rn, pair.rank, pair.scale, mask_chunk);
                }
            }
            r0 += rn;
        }
    }
};

test "cuda lora cache identity: deterministic, scale-sensitive, canonical zero, non-zero clamp" {
    const t = std.testing;
    const d1: [32]u8 = @splat(0x11);
    const d2: [32]u8 = @splat(0x22);

    const a1 = Adapter.computeCacheIdentity(d1, 1.0);
    const a1_again = Adapter.computeCacheIdentity(d1, 1.0);
    try t.expectEqualSlices(u8, &a1.digest, &a1_again.digest);
    try t.expectEqual(a1.tag_hi, a1_again.tag_hi);
    try t.expect(a1.tag_hi != 0);

    // Different scale produces a different digest and tag_hi.
    const a1_half = Adapter.computeCacheIdentity(d1, 0.5);
    try t.expect(!std.mem.eql(u8, &a1.digest, &a1_half.digest));
    try t.expect(a1.tag_hi != a1_half.tag_hi);
    try t.expect(a1_half.tag_hi != 0);

    // Different adapter digest produces a different digest and tag_hi.
    const a2 = Adapter.computeCacheIdentity(d2, 1.0);
    try t.expect(!std.mem.eql(u8, &a1.digest, &a2.digest));
    try t.expect(a1.tag_hi != a2.tag_hi);

    // +0.0 and -0.0 canonicalize identically.
    const z_pos = Adapter.computeCacheIdentity(d1, 0.0);
    const z_neg = Adapter.computeCacheIdentity(d1, -0.0);
    try t.expectEqualSlices(u8, &z_pos.digest, &z_neg.digest);
    try t.expectEqual(z_pos.tag_hi, z_neg.tag_hi);
    try t.expect(z_pos.tag_hi != 0);

    // Zero low 23 bits clamps to 1 (0 is strictly reserved for base).
    var zero_lo: [32]u8 = @splat(0);
    zero_lo[3] = 0x80; // bit 31 set, bits 0..22 still 0
    try t.expectEqual(@as(u23, 1), Adapter.cacheTagHiFromDigest(zero_lo));
}

test "cuda lora P13: max_loras=4 DeviceMeta zero-mask parity, heterogeneous slots, weight parser, and _ExpertLoRABank layout" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 4), max_loras);

    // 1. mask == 0 strictly produces zero active_mask and all-zero row_slot (0-ULP base fast-exit).
    const scales = [max_loras]f32{ 1.0, 0.5, 0.25, 0.0 };
    const m0 = DeviceMeta.fromMask(0, 1, 16, scales);
    try t.expectEqual(@as(u64, 0), m0.active_mask);
    for (m0.row_slot) |rs| try t.expectEqual(@as(u8, 0), rs);

    // 2. Partial bitmask sets exact rows to slot 1 while leaving base rows at 0.
    const m_part = DeviceMeta.fromMask(0b1010, 1, 16, scales);
    try t.expectEqual(@as(u64, 0b1010), m_part.active_mask);
    try t.expectEqual(@as(u8, 0), m_part.row_slot[0]);
    try t.expectEqual(@as(u8, 1), m_part.row_slot[1]);
    try t.expectEqual(@as(u8, 0), m_part.row_slot[2]);
    try t.expectEqual(@as(u8, 1), m_part.row_slot[3]);

    // 3. Heterogeneous multi-LoRA batch assigns independent slots 1..4 per row; zero-scale slot 4 is skipped.
    const m_het = DeviceMeta.fromRowSlots(&.{ 0, 1, 2, 3, 4, 0 }, 32, scales);
    try t.expectEqual(@as(u64, 0b001110), m_het.active_mask);
    try t.expectEqual(@as(u8, 0), m_het.row_slot[0]);
    try t.expectEqual(@as(u8, 1), m_het.row_slot[1]);
    try t.expectEqual(@as(u8, 2), m_het.row_slot[2]);
    try t.expectEqual(@as(u8, 3), m_het.row_slot[3]);
    try t.expectEqual(@as(u8, 0), m_het.row_slot[4]); // slot 4 has scale 0.0 -> disabled

    // 4. Weight parser matches CUDA release emitter's "L<N>.moe.shared.0.w{1,2,3}" and routed expert w2 modules.
    try t.expectEqual(Slot.shared_w1, Slot.parseWeightName("L14.moe.shared.0.w1").?.slot);
    try t.expectEqual(@as(u32, 14), Slot.parseWeightName("L14.moe.shared.0.w2").?.layer);
    try t.expectEqual(Slot.shared_w3, Slot.parseWeightName("L39.moe.shared.0.w3").?.slot);
    const rm = parseRoutedW2Module("layers.22.ffn.experts.383.w2").?;
    try t.expectEqual(@as(u32, 22), rm.layer);
    try t.expectEqual(@as(u32, 383), rm.expert);
    try t.expect(parseRoutedW2Module("layers.22.attn.wq_a") == null);

    // 5. _ExpertLoRABank layout aligns all 4 contiguous sub-slabs to 256 bytes without overlap.
    const lay = ExpertBankLayout.plan(128, 384, 6, 16, 2304, 5120);
    try t.expectEqual(@as(usize, 0), lay.a_off % 256);
    try t.expectEqual(@as(usize, 0), lay.b_off % 256);
    try t.expectEqual(@as(usize, 0), lay.map_off % 256);
    try t.expectEqual(@as(usize, 0), lay.scales_off % 256);
    try t.expect(lay.b_off >= lay.a_off + 6 * 16 * 2304 * 2);
    try t.expect(lay.map_off >= lay.b_off + 6 * 16 * 5120 * 2);
    try t.expect(lay.scales_off >= lay.map_off + 384 * 4);
    try t.expect(lay.total_bytes >= (lay.scales_off - 128) + 6 * 4);
}
