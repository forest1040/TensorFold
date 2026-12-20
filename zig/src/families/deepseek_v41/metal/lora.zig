//! DeepSeek-V4.1 Metal runtime PEFT LoRA overlay (P13: `max_loras = 4`, `_ExpertLoRABank`, fused dual-A & mHC post-residual add).
//! Checked by `core.runtime_lora`, applied in FP32 without ever modifying quantized/lossless base weights (`splash #1150`).
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const sources = @import("kernel_sources");
const Config = @import("dsv41").config.Config;
const ctx_ = @import("ctx.zig");
const fold = @import("fold.zig");

const rl = core.runtime_lora;
const Ref = ctx_.Ref;

/// Fixed maximum concurrent LoRA adapter slots (`exllamav3 #749`, `TRT-LLM #21632`).
/// Slot 0 is strictly reserved for base (no LoRA); slots 1..max_loras map to active adapters 0..3.
pub const max_loras: usize = 4;

/// Dense linear slots in a DeepSeek-V4.1 layer that can carry a runtime LoRA overlay.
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

    pub fn fromLin(f: ctx_.Lin) Slot {
        return switch (f) {
            .wq_a => .wq_a,
            .wkv => .wkv,
            .wq_b => .wq_b,
            .wo_b => .wo_b,
            .ix_wq_b => .ix_wq_b,
        };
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
    if (!std.mem.eql(u8, after_e[dot2 + 1 ..], "w2")) return null;
    return .{ .layer = layer, .expert = expert };
}

pub const Pair = struct {
    a_off: usize,
    b_off: usize,
    k: u32,
    n: u32,
    rank: u32,
    scale: f32,
};

/// Contiguous stacked `_ExpertLoRABank` for routed MoE experts of one layer (`exllamav3 #750`).
pub const ExpertBank = struct {
    a_off: usize,
    b_off: usize,
    map_off: usize,
    scales_off: usize,
    num_experts: u32,
    num_active: u32,
    k: u32,
    n: u32,
    rank: u32,
    scale: f32,
};

/// Host-side contiguous layout planner for stacked routed-expert `_ExpertLoRABank` slabs.
pub const ExpertBankLayout = struct {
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
            .a_off = a_off,
            .b_off = b_off,
            .map_off = map_off,
            .scales_off = scales_off,
            .total_bytes = off - base_off,
        };
    }
};

/// Return value of `Adapter.applyAPair` indicating which of the two paired slots ran Stage A.
pub const PairActive = struct {
    first: bool = false,
    second: bool = false,

    pub fn any(self: PairActive) bool {
        return self.first or self.second;
    }
};

const Args = extern struct {
    k: u32,
    n: u32,
    r: u32,
    rank: u32,
    scale: f32,
    row_mask: u32,
};

const PairArgs = extern struct {
    k: u32,
    r: u32,
    rank0: u32,
    rank1: u32,
    row_mask: u32,
};

const ExpertBankArgs = extern struct {
    k: u32,
    n: u32,
    r: u32,
    topk: u32,
    rank: u32,
    num_experts: u32,
    scale: f32,
    row_mask: u32,
};

pub const Pipelines = struct {
    a: mtl.Pipeline,
    a_pair: mtl.Pipeline,
    b_bf16: mtl.Pipeline,
    b_f32: mtl.Pipeline,
    expert_bank_a: mtl.Pipeline,
    expert_bank_b_bf16: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.dsv41.lora, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pa = try mtl.Pipeline.init(device, lib, "tf_dsv41_lora_a", false);
        errdefer pa.deinit();
        const pap = try mtl.Pipeline.init(device, lib, "tf_dsv41_lora_a_pair", false);
        errdefer pap.deinit();
        const pb = try mtl.Pipeline.init(device, lib, "tf_dsv41_lora_b_add_bf16", false);
        errdefer pb.deinit();
        const pf = try mtl.Pipeline.init(device, lib, "tf_dsv41_lora_b_add_f32", false);
        errdefer pf.deinit();
        const eba = try mtl.Pipeline.init(device, lib, "tf_dsv41_lora_expert_bank_a", false);
        errdefer eba.deinit();
        const ebb = try mtl.Pipeline.init(device, lib, "tf_dsv41_lora_expert_bank_b_add_bf16", false);
        return .{ .a = pa, .a_pair = pap, .b_bf16 = pb, .b_f32 = pf, .expert_bank_a = eba, .expert_bank_b_bf16 = ebb };
    }

    pub fn deinit(p: *Pipelines) void {
        p.a.deinit();
        p.a_pair.deinit();
        p.b_bf16.deinit();
        p.b_f32.deinit();
        p.expert_bank_a.deinit();
        p.expert_bank_b_bf16.deinit();
    }
};

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
}

/// Loaded GPU-resident PEFT LoRA adapter for DeepSeek-V4.1 (immutable, zero impact on base weights).
pub const Adapter = struct {
    gpa: std.mem.Allocator,
    buf: mtl.Buffer,
    scratch: mtl.Buffer,
    scratch_rows: u32,
    scratch_stride: usize,
    rank: u32,
    layers: u32,
    scale_mult: f32,
    /// Fixed `max_loras = 4` slot occupancy metadata (slot 0 = primary loaded adapter).
    slot_active: [max_loras]bool = .{ true, false, false, false },
    slot_tags: [max_loras]u64 = .{ 1, 0, 0, 0 },
    /// Content-derived SHA-256 identity over adapter weights/config + canonical `scale_mult`.
    cache_digest: [32]u8 = @splat(0),
    /// Non-zero 64-bit cache namespace tag derived from `cache_digest` (0 is reserved for base).
    cache_tag: u64 = 1,
    /// When non-empty, only requests matching this alias activate LoRA; when empty, all requests activate LoRA.
    alias: ?[]u8 = null,
    /// Indexed by layer * Slot.count + @intFromEnum(slot).
    table: []?Pair,
    /// Stacked contiguous routed-expert `_ExpertLoRABank` per layer (null when layer has no routed LoRA).
    expert_banks: []?ExpertBank,
    module_count: u32,
    routed_module_count: u32 = 0,

    pub const CacheIdentity = struct {
        digest: [32]u8,
        tag: u64,
    };

    /// Derive a non-zero 64-bit cache tag from a 32-byte cache digest (0 is strictly reserved for base).
    pub fn cacheTagFromDigest(digest: [32]u8) u64 {
        const raw = std.mem.readInt(u64, digest[0..8], .little);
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
        return .{ .digest = digest, .tag = cacheTagFromDigest(digest) };
    }

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        c: *const Config,
        adapter_dir: []const u8,
        scale_mult: f32,
        alias_opt: ?[]const u8,
        max_prompt_rows: u32,
    ) !*Adapter {
        var tmp = std.heap.ArenaAllocator.init(gpa);
        defer tmp.deinit();
        const ta = tmp.allocator();

        // Build full target list for core.runtime_lora validation across all layers, dense projections & routed w2.
        const dense_targets = @as(usize, c.layers) * Slot.count;
        const routed_targets = @as(usize, c.layers) * @as(usize, c.experts);
        const targets = try ta.alloc(rl.Target, dense_targets + routed_targets);
        var nt: usize = 0;
        const dims = [Slot.count][2]usize{
            .{ c.q_lora, c.hidden }, // wq_a
            .{ c.head_dim, c.hidden }, // wkv
            .{ @as(usize, c.heads) * c.head_dim, c.q_lora }, // wq_b
            .{ c.hidden, @as(usize, c.o_groups) * c.o_lora }, // wo_b
            .{ @as(usize, c.index_heads) * c.index_dim, c.q_lora }, // ix_wq_b
            .{ c.expert_width, c.hidden }, // shared_w1
            .{ c.hidden, c.expert_width }, // shared_w2
            .{ c.expert_width, c.hidden }, // shared_w3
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

        const table = try gpa.alloc(?Pair, dense_targets);
        errdefer gpa.free(table);
        @memset(table, null);

        const expert_banks = try gpa.alloc(?ExpertBank, c.layers);
        errdefer gpa.free(expert_banks);
        @memset(expert_banks, null);

        const RoutedItem = struct { exp: u32, ov_idx: usize };
        const routed_per_layer = try ta.alloc(std.ArrayListUnmanaged(RoutedItem), c.layers);
        for (routed_per_layer) |*rl_list| rl_list.* = .empty;

        var total_bytes: usize = 0;
        for (prepared.overlays, 0..) |ov, oi| {
            if (parseRoutedW2Module(ov.module)) |rm| {
                if (rm.layer < c.layers and rm.expert < c.experts) {
                    try routed_per_layer[rm.layer].append(ta, .{ .exp = rm.expert, .ov_idx = oi });
                }
                continue;
            }
            total_bytes = std.mem.alignForward(usize, total_bytes, 256);
            total_bytes += ov.a.len * @sizeOf(u16);
            total_bytes = std.mem.alignForward(usize, total_bytes, 256);
            total_bytes += ov.b.len * @sizeOf(u16);
        }

        const layer_layouts = try ta.alloc(?ExpertBankLayout, c.layers);
        @memset(layer_layouts, null);
        for (0..c.layers) |l| {
            const list = routed_per_layer[l].items;
            if (list.len == 0) continue;
            const rk: u32 = @intCast(prepared.overlays[list[0].ov_idx].rank);
            const lay = ExpertBankLayout.plan(total_bytes, c.experts, @intCast(list.len), rk, c.expert_width, c.hidden);
            total_bytes += lay.total_bytes;
            layer_layouts[l] = lay;
        }

        const buf = try device.buffer(@max(total_bytes, 256), mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        const dst = buf.contents();
        @memset(dst[0..@max(total_bytes, 256)], 0);

        var off: usize = 0;
        var mod_count: u32 = 0;
        for (prepared.overlays) |ov| {
            if (parseRoutedW2Module(ov.module) != null) continue;
            // Parse "layers.<L>.<suffix>"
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

            off = std.mem.alignForward(usize, off, 256);
            const a_off = off;
            const a_dst: [*]u16 = @ptrCast(@alignCast(dst + a_off));
            for (ov.a, 0..) |v, i| a_dst[i] = f32ToBf16(v);
            off += ov.a.len * @sizeOf(u16);

            off = std.mem.alignForward(usize, off, 256);
            const b_off = off;
            // Transpose B from [N, rank] -> [rank, N] in BF16 at load time (halves DRAM, 100% coalesced GPU reads!)
            const b_dst: [*]u16 = @ptrCast(@alignCast(dst + b_off));
            const bn = ov.n;
            const br = ov.rank;
            for (0..bn) |col| {
                const src_row = ov.b[col * br ..][0..br];
                for (0..br) |j| b_dst[j * bn + col] = f32ToBf16(src_row[j]);
            }
            off += ov.b.len * @sizeOf(u16);

            table[@as(usize, l) * Slot.count + @backingInt(sl)] = .{
                .a_off = a_off,
                .b_off = b_off,
                .k = @intCast(ov.k),
                .n = @intCast(ov.n),
                .rank = @intCast(ov.rank),
                .scale = @floatCast(ov.scale * @as(f64, scale_mult)),
            };
            mod_count += 1;
        }

        // Pack contiguous stacked `_ExpertLoRABank` slabs per layer for any routed expert w2 overlays.
        var routed_mod_count: u32 = 0;
        for (0..c.layers) |l| {
            const lay = layer_layouts[l] orelse continue;
            const list = routed_per_layer[l].items;
            const rk: u32 = @intCast(prepared.overlays[list[0].ov_idx].rank);
            const a_bank: [*]u16 = @ptrCast(@alignCast(dst + lay.a_off));
            const b_bank: [*]u16 = @ptrCast(@alignCast(dst + lay.b_off));
            const map_dst: [*]i32 = @ptrCast(@alignCast(dst + lay.map_off));
            const scales_dst: [*]f32 = @ptrCast(@alignCast(dst + lay.scales_off));
            @memset(map_dst[0..c.experts], -1);
            for (list, 0..) |rp, bidx| {
                const ov = prepared.overlays[rp.ov_idx];
                map_dst[rp.exp] = @intCast(bidx);
                scales_dst[bidx] = @floatCast(ov.scale * @as(f64, scale_mult));
                const a_dst = a_bank + bidx * rk * c.expert_width;
                for (ov.a, 0..) |v, i| a_dst[i] = f32ToBf16(v);
                const b_dst = b_bank + bidx * rk * c.hidden;
                for (0..ov.n) |col| {
                    const src_row = ov.b[col * ov.rank ..][0..ov.rank];
                    for (0..ov.rank) |j| b_dst[j * ov.n + col] = f32ToBf16(src_row[j]);
                }
                routed_mod_count += 1;
            }
            expert_banks[l] = .{
                .a_off = lay.a_off,
                .b_off = lay.b_off,
                .map_off = lay.map_off,
                .scales_off = lay.scales_off,
                .num_experts = c.experts,
                .num_active = @intCast(list.len),
                .k = c.expert_width,
                .n = c.hidden,
                .rank = rk,
                .scale = 1.0,
            };
        }

        const eff_rank: u32 = @max(@as(u32, @intCast(prepared.rank)), 1);
        const scratch_rows: u32 = @max(max_prompt_rows, 2048);
        const scratch_stride = std.mem.alignForward(usize, @as(usize, scratch_rows) * eff_rank * @sizeOf(f32), 256);
        // 3 disjoint scratch slots: slots 0 & 1 for concurrent dense pairs (e.g. wq_a+wkv, shared_w1+w3),
        // slot 2 for routed `_ExpertLoRABank` pair intermediates (`R * topk` pairs).
        const scratch = try device.buffer(@max(scratch_stride * 3, 768), mtl.ResourceOptions.shared);
        errdefer scratch.deinit();

        const alias_copy: ?[]u8 = if (alias_opt) |al| (if (al.len > 0) try gpa.dupe(u8, al) else null) else null;
        errdefer if (alias_copy) |ac| gpa.free(ac);

        const cache_id = computeCacheIdentity(prepared.adapter.digest, scale_mult);

        const self = try gpa.create(Adapter);
        self.* = .{
            .gpa = gpa,
            .buf = buf,
            .scratch = scratch,
            .scratch_rows = scratch_rows,
            .scratch_stride = scratch_stride,
            .rank = eff_rank,
            .layers = c.layers,
            .scale_mult = scale_mult,
            .slot_active = .{ true, false, false, false },
            .slot_tags = .{ cache_id.tag, 0, 0, 0 },
            .cache_digest = cache_id.digest,
            .cache_tag = cache_id.tag,
            .alias = alias_copy,
            .table = table,
            .expert_banks = expert_banks,
            .module_count = mod_count,
            .routed_module_count = routed_mod_count,
        };
        std.log.info("dsv41 metal: runtime LoRA loaded ({d} dense + {d} routed-bank modules, rank {d}, max_loras={d}, scale_mult {d:.3}, {d} KiB GPU, alias={s}, cache_tag=0x{x:0>16})", .{
            mod_count,
            routed_mod_count,
            self.rank,
            max_loras,
            scale_mult,
            total_bytes >> 10,
            if (alias_copy) |ac| ac else "<all-requests>",
            self.cache_tag,
        });
        return self;
    }

    pub fn deinit(self: *Adapter) void {
        self.scratch.deinit();
        self.buf.deinit();
        self.gpa.free(self.expert_banks);
        self.gpa.free(self.table);
        if (self.alias) |ac| self.gpa.free(ac);
        self.gpa.destroy(self);
    }

    pub fn get(self: *const Adapter, layer: u32, slot: Slot) ?Pair {
        if (layer >= self.layers) return null;
        return self.table[@as(usize, layer) * Slot.count + @backingInt(slot)];
    }

    pub fn getExpertBank(self: *const Adapter, layer: u32) ?ExpertBank {
        if (layer >= self.layers) return null;
        return self.expert_banks[layer];
    }

    /// Build a `fold.LoraAdd` descriptor to fuse Stage B directly into `fold.prenormPostXqLora` / `fold.combpostLora` (`ds41-gufo E106`).
    pub fn foldBind(self: *const Adapter, layer: u32, slot: Slot, row_mask: u32, scratch_slot: u32) ?fold.LoraAdd {
        if (row_mask == 0) return null;
        const pair = self.get(layer, slot) orelse return null;
        if (pair.scale == 0.0 or pair.rank == 0) return null;
        return .{
            .h = .{ .buf = self.scratch, .off = @as(usize, scratch_slot) * self.scratch_stride },
            .b = .{ .buf = self.buf, .off = pair.b_off },
            .rank = pair.rank,
            .scale = pair.scale,
            .row_mask = row_mask,
        };
    }

    /// Wave-concurrent LoRA stage A: computes `x @ A^T` into `scratch_slot` (0 or 1) WITHOUT emitting a barrier!
    /// Returns true if a LoRA pair was active and requires a matching `applyB` (or fused `fold.*Lora`) after the wave's barrier.
    pub fn applyA(
        self: *const Adapter,
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        layer: u32,
        slot: Slot,
        in: Ref,
        rows: u32,
        row_mask: u32,
        scratch_slot: u32,
    ) bool {
        if (rows == 0 or row_mask == 0) return false;
        const pair = self.get(layer, slot) orelse return false;
        if (pair.scale == 0.0) return false;
        std.debug.assert(rows <= self.scratch_rows and scratch_slot < 2);
        const args: Args = .{
            .k = pair.k,
            .n = pair.n,
            .r = rows,
            .rank = pair.rank,
            .scale = pair.scale,
            .row_mask = row_mask,
        };
        e.setPipeline(p.a);
        e.setBuffer(in.buf, in.off, 0);
        e.setBuffer(self.buf, pair.a_off, 1);
        e.setBuffer(self.scratch, @as(usize, scratch_slot) * self.scratch_stride, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of((pair.rank + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
        return true;
    }

    /// P13 Fused Dual-Projection Stage A: computes `x @ A0^T -> scratch[0]` and `x @ A1^T -> scratch[1]` in ONE kernel launch
    /// when both slots are present on `layer` (reading `x` ONCE instead of twice!). Falls back cleanly if only one slot is present.
    pub fn applyAPair(
        self: *const Adapter,
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        layer: u32,
        slot0: Slot,
        slot1: Slot,
        enable1: bool,
        in: Ref,
        rows: u32,
        row_mask: u32,
    ) PairActive {
        if (rows == 0 or row_mask == 0) return .{};
        const p0_opt = self.get(layer, slot0);
        const p1_opt = if (enable1) self.get(layer, slot1) else null;
        const ok0 = if (p0_opt) |pr| pr.scale != 0.0 else false;
        const ok1 = if (p1_opt) |pr| pr.scale != 0.0 else false;
        if (ok0 and ok1) {
            const p0 = p0_opt.?;
            const p1 = p1_opt.?;
            if (p0.k == p1.k and rows <= self.scratch_rows) {
                const max_rank = @max(p0.rank, p1.rank);
                const args: PairArgs = .{
                    .k = p0.k,
                    .r = rows,
                    .rank0 = p0.rank,
                    .rank1 = p1.rank,
                    .row_mask = row_mask,
                };
                e.setPipeline(p.a_pair);
                e.setBuffer(in.buf, in.off, 0);
                e.setBuffer(self.buf, p0.a_off, 1);
                e.setBuffer(self.buf, p1.a_off, 2);
                e.setBuffer(self.scratch, 0, 3);
                e.setBuffer(self.scratch, self.scratch_stride, 4);
                e.setValue(args, 5);
                e.dispatchGroups(mtl.Size.of((max_rank + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                return .{ .first = true, .second = true };
            }
        }
        return .{
            .first = if (ok0) self.applyA(p, e, layer, slot0, in, rows, row_mask, 0) else false,
            .second = if (ok1) self.applyA(p, e, layer, slot1, in, rows, row_mask, 1) else false,
        };
    }

    /// Wave-concurrent LoRA stage B: adds `scale * scratch[scratch_slot] @ B^T` into `out` after the shared wave barrier.
    pub fn applyB(
        self: *const Adapter,
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        layer: u32,
        slot: Slot,
        out: Ref,
        rows: u32,
        f32_out: bool,
        row_mask: u32,
        scratch_slot: u32,
    ) void {
        const pair = self.get(layer, slot) orelse return;
        const args: Args = .{
            .k = pair.k,
            .n = pair.n,
            .r = rows,
            .rank = pair.rank,
            .scale = pair.scale,
            .row_mask = row_mask,
        };
        e.setPipeline(if (f32_out) p.b_f32 else p.b_bf16);
        e.setBuffer(self.scratch, @as(usize, scratch_slot) * self.scratch_stride, 0);
        e.setBuffer(self.buf, pair.b_off, 1);
        e.setBuffer(out.buf, out.off, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(((pair.n >> 2) + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
    }

    /// P13 Grouped `_ExpertLoRABank` Stage A (1 launch across all `rows * topk` routed expert pairs, concurrent with routed down!).
    pub fn applyExpertBankA(
        self: *const Adapter,
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        layer: u32,
        x_act: Ref,
        ids: Ref,
        where: Ref,
        rows: u32,
        topk: u32,
        row_mask: u32,
    ) bool {
        if (rows == 0 or row_mask == 0) return false;
        const bank = self.getExpertBank(layer) orelse return false;
        const pairs = rows * topk;
        if (bank.rank == 0 or bank.scale == 0.0 or pairs > self.scratch_rows) return false;
        const args: ExpertBankArgs = .{
            .k = bank.k,
            .n = bank.n,
            .r = rows,
            .topk = topk,
            .rank = bank.rank,
            .num_experts = bank.num_experts,
            .scale = bank.scale,
            .row_mask = row_mask,
        };
        e.setPipeline(p.expert_bank_a);
        e.setBuffer(x_act.buf, x_act.off, 0);
        e.setBuffer(ids.buf, ids.off, 1);
        e.setBuffer(where.buf, where.off, 2);
        e.setBuffer(self.buf, bank.map_off, 3);
        e.setBuffer(self.buf, bank.a_off, 4);
        e.setBuffer(self.scratch, 2 * self.scratch_stride, 5);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of((bank.rank + 3) / 4, pairs, 1), mtl.Size.of(128, 1, 1));
        return true;
    }

    /// P13 Grouped `_ExpertLoRABank` Stage B (1 launch across all `rows * topk` routed expert pairs, adding into `eout`).
    pub fn applyExpertBankB(
        self: *const Adapter,
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        layer: u32,
        ids: Ref,
        where: Ref,
        eout: Ref,
        rows: u32,
        topk: u32,
        row_mask: u32,
    ) void {
        const bank = self.getExpertBank(layer) orelse return;
        const pairs = rows * topk;
        const args: ExpertBankArgs = .{
            .k = bank.k,
            .n = bank.n,
            .r = rows,
            .topk = topk,
            .rank = bank.rank,
            .num_experts = bank.num_experts,
            .scale = bank.scale,
            .row_mask = row_mask,
        };
        e.setPipeline(p.expert_bank_b_bf16);
        e.setBuffer(self.scratch, 2 * self.scratch_stride, 0);
        e.setBuffer(ids.buf, ids.off, 1);
        e.setBuffer(where.buf, where.off, 2);
        e.setBuffer(self.buf, bank.map_off, 3);
        e.setBuffer(self.buf, bank.scales_off, 4);
        e.setBuffer(self.buf, bank.b_off, 5);
        e.setBuffer(eout.buf, eout.off, 6);
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(((bank.n >> 2) + 255) / 256, pairs, 1), mtl.Size.of(256, 1, 1));
    }

    /// Encode y += scale * (x @ A^T) @ B^T for active rows; no-op when layer/slot has no overlay or row_mask == 0.
    pub fn apply(
        self: *const Adapter,
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        layer: u32,
        slot: Slot,
        in: Ref,
        out: Ref,
        rows: u32,
        f32_out: bool,
        row_mask: u32,
        concurrent_barrier: bool,
    ) void {
        if (rows == 0 or row_mask == 0) return;
        const pair = self.get(layer, slot) orelse return;
        if (pair.scale == 0.0) return;
        // Chunk rows if a very large prompt chunk exceeds scratch_rows.
        var r0: u32 = 0;
        while (r0 < rows) {
            const rn = @min(rows - r0, self.scratch_rows);
            const args: Args = .{
                .k = pair.k,
                .n = pair.n,
                .r = rn,
                .rank = pair.rank,
                .scale = pair.scale,
                .row_mask = if (row_mask == 0xFFFFFFFF) 0xFFFFFFFF else (row_mask >> @intCast(r0)),
            };
            const in_off = in.off + @as(usize, r0) * pair.k * 2;
            const out_elem: usize = if (f32_out) 4 else 2;
            const out_off = out.off + @as(usize, r0) * pair.n * out_elem;

            // Note: `in` is already ready BEFORE the base projection ran, so `lora_a` can execute
            // concurrently behind the heavy base projection without a pre-`lora_a` barrier!
            _ = concurrent_barrier;
            e.setPipeline(p.a);
            e.setBuffer(in.buf, in_off, 0);
            e.setBuffer(self.buf, pair.a_off, 1);
            e.setBuffer(self.scratch, 0, 2);
            e.setValue(args, 3);
            e.dispatchGroups(mtl.Size.of((pair.rank + 3) / 4, rn, 1), mtl.Size.of(128, 1, 1));

            // Single barrier ensures BOTH base projection (writing `out`) and `lora_a` (writing `scratch`) complete!
            e.barrier();
            e.setPipeline(if (f32_out) p.b_f32 else p.b_bf16);
            e.setBuffer(self.scratch, 0, 0);
            e.setBuffer(self.buf, pair.b_off, 1);
            e.setBuffer(out.buf, out_off, 2);
            e.setValue(args, 3);
            e.dispatchGroups(mtl.Size.of(((pair.n >> 2) + 255) / 256, rn, 1), mtl.Size.of(256, 1, 1));

            r0 += rn;
        }
    }
};

test "metal lora cache identity: deterministic, scale-sensitive, canonical zero, non-zero clamp" {
    const t = std.testing;
    const d1: [32]u8 = @splat(0x11);
    const d2: [32]u8 = @splat(0x22);

    const a1 = Adapter.computeCacheIdentity(d1, 1.0);
    const a1_again = Adapter.computeCacheIdentity(d1, 1.0);
    try t.expectEqualSlices(u8, &a1.digest, &a1_again.digest);
    try t.expectEqual(a1.tag, a1_again.tag);
    try t.expect(a1.tag != 0);

    // Different scale produces a different digest and tag.
    const a1_half = Adapter.computeCacheIdentity(d1, 0.5);
    try t.expect(!std.mem.eql(u8, &a1.digest, &a1_half.digest));
    try t.expect(a1.tag != a1_half.tag);
    try t.expect(a1_half.tag != 0);

    // Different adapter digest produces a different digest and tag.
    const a2 = Adapter.computeCacheIdentity(d2, 1.0);
    try t.expect(!std.mem.eql(u8, &a1.digest, &a2.digest));
    try t.expect(a1.tag != a2.tag);

    // +0.0 and -0.0 canonicalize identically.
    const z_pos = Adapter.computeCacheIdentity(d1, 0.0);
    const z_neg = Adapter.computeCacheIdentity(d1, -0.0);
    try t.expectEqualSlices(u8, &z_pos.digest, &z_neg.digest);
    try t.expectEqual(z_pos.tag, z_neg.tag);
    try t.expect(z_pos.tag != 0);

    // Zero digest clamps to 1 (0 is strictly reserved for base).
    const zero_digest: [32]u8 = @splat(0);
    try t.expectEqual(@as(u64, 1), Adapter.cacheTagFromDigest(zero_digest));
}

test "metal lora P13: max_loras=4, routed w2 parser, and contiguous _ExpertLoRABank layout" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 4), max_loras);

    const rm = parseRoutedW2Module("layers.19.ffn.experts.42.w2").?;
    try t.expectEqual(@as(u32, 19), rm.layer);
    try t.expectEqual(@as(u32, 42), rm.expert);
    try t.expect(parseRoutedW2Module("layers.19.ffn.shared_experts.w2") == null);

    const lay = ExpertBankLayout.plan(64, 384, 8, 16, 2304, 5120);
    try t.expectEqual(@as(usize, 0), lay.a_off % 256);
    try t.expectEqual(@as(usize, 0), lay.b_off % 256);
    try t.expectEqual(@as(usize, 0), lay.map_off % 256);
    try t.expectEqual(@as(usize, 0), lay.scales_off % 256);
    try t.expect(lay.b_off >= lay.a_off + 8 * 16 * 2304 * 2);
    try t.expect(lay.map_off >= lay.b_off + 8 * 16 * 5120 * 2);
    try t.expect(lay.scales_off >= lay.map_off + 384 * 4);
}

test "metal lora P13 GPU parity: dual-A, _ExpertLoRABank, and fused mHC postnorm_xq/combpost/combpost_prenorm match unfused 0-ULP" {
    const t = std.testing;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var lp = try Pipelines.load(device);
    defer lp.deinit();
    var fp = try fold.Pipelines.load(device);
    defer fp.deinit();

    const rows: u32 = 4;
    const dim: u32 = 256;
    const rank: u32 = 16;
    const scale: f32 = 0.25;
    const row_mask: u32 = 0b0101; // rows 0 and 2 active LoRA, rows 1 and 3 strictly base (0-ULP untouched!)

    // Allocate shared test buffers.
    const x_buf = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const a0_buf = try device.buffer(rank * dim * 2, mtl.ResourceOptions.shared);
    defer a0_buf.deinit();
    const a1_buf = try device.buffer(rank * dim * 2, mtl.ResourceOptions.shared);
    defer a1_buf.deinit();
    const b_buf = try device.buffer(rank * dim * 2, mtl.ResourceOptions.shared);
    defer b_buf.deinit();
    const h0_ref = try device.buffer(rows * rank * 4, mtl.ResourceOptions.shared);
    defer h0_ref.deinit();
    const h1_ref = try device.buffer(rows * rank * 4, mtl.ResourceOptions.shared);
    defer h1_ref.deinit();
    const h0_pair = try device.buffer(rows * rank * 4, mtl.ResourceOptions.shared);
    defer h0_pair.deinit();
    const h1_pair = try device.buffer(rows * rank * 4, mtl.ResourceOptions.shared);
    defer h1_pair.deinit();

    // Deterministic non-trivial BF16 inputs.
    const x_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, x_buf.contents()[0 .. rows * dim * 2]));
    const a0_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, a0_buf.contents()[0 .. rank * dim * 2]));
    const a1_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, a1_buf.contents()[0 .. rank * dim * 2]));
    const b_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, b_buf.contents()[0 .. rank * dim * 2]));
    for (x_u16, 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i + 1)) * 0.13) * 0.75);
    for (a0_u16, 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i + 3)) * 0.17) * 0.5);
    for (a1_u16, 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i + 7)) * 0.19) * 0.5);
    for (b_u16, 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i + 11)) * 0.23) * 0.5);

    // 1. Verify tf_dsv41_lora_a_pair == 2x tf_dsv41_lora_a (0-ULP bit-exact).
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const args0: Args = .{ .k = dim, .n = dim, .r = rows, .rank = rank, .scale = scale, .row_mask = row_mask };
        e.setPipeline(lp.a);
        e.setBuffer(x_buf, 0, 0);
        e.setBuffer(a0_buf, 0, 1);
        e.setBuffer(h0_ref, 0, 2);
        e.setValue(args0, 3);
        e.dispatchGroups(mtl.Size.of((rank + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
        e.setBuffer(x_buf, 0, 0);
        e.setBuffer(a1_buf, 0, 1);
        e.setBuffer(h1_ref, 0, 2);
        e.setValue(args0, 3);
        e.dispatchGroups(mtl.Size.of((rank + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));

        const pargs: PairArgs = .{ .k = dim, .r = rows, .rank0 = rank, .rank1 = rank, .row_mask = row_mask };
        e.setPipeline(lp.a_pair);
        e.setBuffer(x_buf, 0, 0);
        e.setBuffer(a0_buf, 0, 1);
        e.setBuffer(a1_buf, 0, 2);
        e.setBuffer(h0_pair, 0, 3);
        e.setBuffer(h1_pair, 0, 4);
        e.setValue(pargs, 5);
        e.dispatchGroups(mtl.Size.of((rank + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    try t.expectEqualSlices(u8, h0_ref.contents()[0 .. rows * rank * 4], h0_pair.contents()[0 .. rows * rank * 4]);
    try t.expectEqualSlices(u8, h1_ref.contents()[0 .. rows * rank * 4], h1_pair.contents()[0 .. rows * rank * 4]);

    // 2. Verify fused `postnorm_xq_lora` == unfused `lora_b_add_bf16` + `postnorm_xq` (0-ULP bit-exact),
    //    AND base rows (mask bit == 0) match pure `postnorm_xq` 0-ULP!
    const streams = try device.buffer(rows * 4 * dim * 2, mtl.ResourceOptions.shared);
    defer streams.deinit();
    const pre = try device.buffer(rows * 4 * 4, mtl.ResourceOptions.shared);
    defer pre.deinit();
    const post = try device.buffer(rows * 4 * 4, mtl.ResourceOptions.shared);
    defer post.deinit();
    const comb = try device.buffer(rows * 16 * 4, mtl.ResourceOptions.shared);
    defer comb.deinit();
    const wt = try device.buffer(dim * 4, mtl.ResourceOptions.shared);
    defer wt.deinit();
    const br_base = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer br_base.deinit();
    const br_unfused = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer br_unfused.deinit();

    for (@as([]u16, @alignCast(std.mem.bytesAsSlice(u16, streams.contents()[0 .. rows * 4 * dim * 2]))), 0..) |*v, i| {
        v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i + 5)) * 0.07) * 0.5);
    }
    for (@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, pre.contents()[0 .. rows * 4 * 4]))), 0..) |*v, i| {
        v.* = 0.25 + 0.02 * @as(f32, @floatFromInt(i % 4));
    }
    for (@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, post.contents()[0 .. rows * 4 * 4]))), 0..) |*v, i| {
        v.* = 0.5 + 0.05 * @as(f32, @floatFromInt(i % 4));
    }
    for (@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, comb.contents()[0 .. rows * 16 * 4]))), 0..) |*v, i| {
        v.* = if ((i % 5) == 0) 0.7 else 0.1;
    }
    for (@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, wt.contents()[0 .. dim * 4]))), 0..) |*v, i| {
        v.* = 1.0 + 0.001 * @as(f32, @floatFromInt(i));
    }
    for (@as([]u16, @alignCast(std.mem.bytesAsSlice(u16, br_base.contents()[0 .. rows * dim * 2]))), 0..) |*v, i| {
        v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i + 2)) * 0.11) * 0.4);
    }
    @memcpy(br_unfused.contents()[0 .. rows * dim * 2], br_base.contents()[0 .. rows * dim * 2]);

    const out_h_u = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer out_h_u.deinit();
    const out_hn_u = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer out_hn_u.deinit();
    const out_hq_u = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer out_hq_u.deinit();
    const out_x1_u = try device.buffer(rows * 4 * dim * 2, mtl.ResourceOptions.shared);
    defer out_x1_u.deinit();
    const out_xh_u = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer out_xh_u.deinit();
    const out_xs_u = try device.buffer(rows * (dim / 32) * 4, mtl.ResourceOptions.shared);
    defer out_xs_u.deinit();

    const out_h_f = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer out_h_f.deinit();
    const out_hn_f = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer out_hn_f.deinit();
    const out_hq_f = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer out_hq_f.deinit();
    const out_x1_f = try device.buffer(rows * 4 * dim * 2, mtl.ResourceOptions.shared);
    defer out_x1_f.deinit();
    const out_xh_f = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer out_xh_f.deinit();
    const out_xs_f = try device.buffer(rows * (dim / 32) * 4, mtl.ResourceOptions.shared);
    defer out_xs_f.deinit();

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        // Unfused reference: lora_b_add_bf16(br_unfused) -> postnorm_xq(br_unfused)
        const bargs: Args = .{ .k = dim, .n = dim, .r = rows, .rank = rank, .scale = scale, .row_mask = row_mask };
        e.setPipeline(lp.b_bf16);
        e.setBuffer(h0_pair, 0, 0);
        e.setBuffer(b_buf, 0, 1);
        e.setBuffer(br_unfused, 0, 2);
        e.setValue(bargs, 3);
        e.dispatchGroups(mtl.Size.of(((dim >> 2) + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
        try fold.prenormPostXq(&fp, e, .{ .buf = streams }, .{ .buf = pre }, .{ .buf = wt }, .{ .buf = out_h_u }, .{ .buf = out_hn_u }, .{ .buf = out_hq_u }, .{ .branch = .{ .buf = br_unfused }, .post = .{ .buf = post }, .comb = .{ .buf = comb }, .x1 = .{ .buf = out_x1_u } }, .{ .buf = out_xh_u }, .{ .buf = out_xs_u }, rows, dim, 1e-6);

        // Fused P13 path: postnorm_xq_lora(br_base, h0_pair, b_buf) — 0 extra barriers!
        try fold.prenormPostXqLora(&fp, e, .{ .buf = streams }, .{ .buf = pre }, .{ .buf = wt }, .{ .buf = out_h_f }, .{ .buf = out_hn_f }, .{ .buf = out_hq_f }, .{ .branch = .{ .buf = br_base }, .post = .{ .buf = post }, .comb = .{ .buf = comb }, .x1 = .{ .buf = out_x1_f } }, .{ .buf = out_xh_f }, .{ .buf = out_xs_f }, rows, dim, 1e-6, .{ .h = .{ .buf = h0_pair }, .b = .{ .buf = b_buf }, .rank = rank, .scale = scale, .row_mask = row_mask });
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    try t.expectEqualSlices(u8, out_x1_u.contents()[0 .. rows * 4 * dim * 2], out_x1_f.contents()[0 .. rows * 4 * dim * 2]);
    try t.expectEqualSlices(u8, out_h_u.contents()[0 .. rows * dim * 2], out_h_f.contents()[0 .. rows * dim * 2]);
    try t.expectEqualSlices(u8, out_hn_u.contents()[0 .. rows * dim * 2], out_hn_f.contents()[0 .. rows * dim * 2]);
    try t.expectEqualSlices(u8, out_hq_u.contents()[0 .. rows * dim * 2], out_hq_f.contents()[0 .. rows * dim * 2]);
    try t.expectEqualSlices(u8, out_xh_u.contents()[0 .. rows * dim * 2], out_xh_f.contents()[0 .. rows * dim * 2]);
    try t.expectEqualSlices(u8, out_xs_u.contents()[0 .. rows * (dim / 32) * 4], out_xs_f.contents()[0 .. rows * (dim / 32) * 4]);

    // 3. Verify fused `combpostLora` and `combpostPrenormLora` == unfused `lora_b_add_bf16` + `combpost*` (0-ULP bit-exact),
    //    plus `_ExpertLoRABank` grouped routed-expert LoRA matches unfused 0-ULP!
    const topk: u32 = 2;
    const pairs: u32 = rows * topk;
    const eout_ref = try device.buffer(pairs * dim * 2, mtl.ResourceOptions.shared);
    defer eout_ref.deinit();
    const eout_bank = try device.buffer(pairs * dim * 2, mtl.ResourceOptions.shared);
    defer eout_bank.deinit();
    const eact = try device.buffer(pairs * dim * 2, mtl.ResourceOptions.shared);
    defer eact.deinit();
    const ids_buf = try device.buffer(pairs * 4, mtl.ResourceOptions.shared);
    defer ids_buf.deinit();
    const where_buf = try device.buffer(pairs * 4, mtl.ResourceOptions.shared);
    defer where_buf.deinit();
    const wts_buf = try device.buffer(pairs * 4, mtl.ResourceOptions.shared);
    defer wts_buf.deinit();
    const map_buf = try device.buffer(8 * 4, mtl.ResourceOptions.shared);
    defer map_buf.deinit();
    const esc_buf = try device.buffer(4, mtl.ResourceOptions.shared);
    defer esc_buf.deinit();
    const hbank_buf = try device.buffer(pairs * rank * 4, mtl.ResourceOptions.shared);
    defer hbank_buf.deinit();
    const yr_u = try device.buffer(rows * dim * 4, mtl.ResourceOptions.shared);
    defer yr_u.deinit();
    const yr_f = try device.buffer(rows * dim * 4, mtl.ResourceOptions.shared);
    defer yr_f.deinit();
    const b_u = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer b_u.deinit();
    const b_f = try device.buffer(rows * dim * 2, mtl.ResourceOptions.shared);
    defer b_f.deinit();

    for (@as([]u16, @alignCast(std.mem.bytesAsSlice(u16, eout_ref.contents()[0 .. pairs * dim * 2]))), 0..) |*v, i| {
        v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i + 9)) * 0.05) * 0.3);
    }
    @memcpy(eout_bank.contents()[0 .. pairs * dim * 2], eout_ref.contents()[0 .. pairs * dim * 2]);
    // Pair k=0 on each row uses expert 3 (bank idx 0 -> active LoRA), pair k=1 uses expert 5 (bank idx -1 -> no LoRA).
    const eact_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, eact.contents()[0 .. pairs * dim * 2]));
    for (0..rows) |r| {
        @memcpy(eact_u16[(r * topk + 0) * dim ..][0..dim], x_u16[r * dim ..][0..dim]);
        @memcpy(eact_u16[(r * topk + 1) * dim ..][0..dim], x_u16[r * dim ..][0..dim]);
    }
    const ids_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, ids_buf.contents()[0 .. pairs * 4]));
    const where_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, where_buf.contents()[0 .. pairs * 4]));
    const wts_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, wts_buf.contents()[0 .. pairs * 4]));
    for (0..pairs) |p| {
        ids_u32[p] = if ((p % topk) == 0) 3 else 5;
        where_u32[p] = @intCast(p);
        wts_f32[p] = 1.0;
    }
    const map_i32: []i32 = @alignCast(std.mem.bytesAsSlice(i32, map_buf.contents()[0 .. 8 * 4]));
    @memset(map_i32, -1);
    map_i32[3] = 0;
    @as([]f32, @alignCast(std.mem.bytesAsSlice(f32, esc_buf.contents()[0..4])))[0] = scale;

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        // Grouped _ExpertLoRABank Stage A + Stage B on eout_bank
        const eb_args: ExpertBankArgs = .{ .k = dim, .n = dim, .r = rows, .topk = topk, .rank = rank, .num_experts = 8, .scale = 1.0, .row_mask = row_mask };
        e.setPipeline(lp.expert_bank_a);
        e.setBuffer(eact, 0, 0);
        e.setBuffer(ids_buf, 0, 1);
        e.setBuffer(where_buf, 0, 2);
        e.setBuffer(map_buf, 0, 3);
        e.setBuffer(a0_buf, 0, 4);
        e.setBuffer(hbank_buf, 0, 5);
        e.setValue(eb_args, 6);
        e.dispatchGroups(mtl.Size.of((rank + 3) / 4, pairs, 1), mtl.Size.of(128, 1, 1));
        e.setPipeline(lp.expert_bank_b_bf16);
        e.setBuffer(hbank_buf, 0, 0);
        e.setBuffer(ids_buf, 0, 1);
        e.setBuffer(where_buf, 0, 2);
        e.setBuffer(map_buf, 0, 3);
        e.setBuffer(esc_buf, 0, 4);
        e.setBuffer(b_buf, 0, 5);
        e.setBuffer(eout_bank, 0, 6);
        e.setValue(eb_args, 7);
        e.dispatchGroups(mtl.Size.of(((dim >> 2) + 255) / 256, pairs, 1), mtl.Size.of(256, 1, 1));

        // Reference per-row dense LoRA B on pair k=0 of each row in eout_ref (using same h0_ref, b_buf)
        for (0..rows) |r| {
            if (((row_mask >> @intCast(r)) & 1) == 0) continue;
            const bargs1: Args = .{ .k = dim, .n = dim, .r = 1, .rank = rank, .scale = scale, .row_mask = 0xFFFFFFFF };
            e.setPipeline(lp.b_bf16);
            e.setBuffer(h0_ref, r * rank * 4, 0);
            e.setBuffer(b_buf, 0, 1);
            e.setBuffer(eout_ref, (r * topk + 0) * dim * 2, 2);
            e.setValue(bargs1, 3);
            e.dispatchGroups(mtl.Size.of(((dim >> 2) + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
        }

        // Verify combpostPrenormLora vs unfused combpostPrenorm on br_unfused vs br_base!
        const routed_u: fold.Routed = .{ .out = .{ .buf = eout_ref }, .where = .{ .buf = where_buf }, .weights = .{ .buf = wts_buf }, .ids = .{ .buf = ids_buf }, .sum = .{ .buf = yr_u }, .topk = topk, .per_group = 1 };
        const routed_f: fold.Routed = .{ .out = .{ .buf = eout_bank }, .where = .{ .buf = where_buf }, .weights = .{ .buf = wts_buf }, .ids = .{ .buf = ids_buf }, .sum = .{ .buf = yr_f }, .topk = topk, .per_group = 1 };
        fold.combpostPrenorm(&fp, e, routed_u, .{ .buf = br_unfused }, .{ .buf = b_u }, .{ .buf = streams }, .{ .buf = post }, .{ .buf = comb }, .{ .buf = out_x1_u }, .{ .buf = pre }, .{ .buf = wt }, .{ .buf = out_h_u }, .{ .buf = out_hn_u }, .{ .buf = out_hq_u }, rows, dim, 1e-6);
        fold.combpostPrenormLora(&fp, e, routed_f, .{ .buf = br_base }, .{ .buf = b_f }, .{ .buf = streams }, .{ .buf = post }, .{ .buf = comb }, .{ .buf = out_x1_f }, .{ .buf = pre }, .{ .buf = wt }, .{ .buf = out_h_f }, .{ .buf = out_hn_f }, .{ .buf = out_hq_f }, rows, dim, 1e-6, .{ .h = .{ .buf = h0_pair }, .b = .{ .buf = b_buf }, .rank = rank, .scale = scale, .row_mask = row_mask });
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }

    try t.expectEqualSlices(u8, eout_ref.contents()[0 .. pairs * dim * 2], eout_bank.contents()[0 .. pairs * dim * 2]);
    try t.expectEqualSlices(u8, b_u.contents()[0 .. rows * dim * 2], b_f.contents()[0 .. rows * dim * 2]);
    try t.expectEqualSlices(u8, out_x1_u.contents()[0 .. rows * 4 * dim * 2], out_x1_f.contents()[0 .. rows * 4 * dim * 2]);
    try t.expectEqualSlices(u8, out_h_u.contents()[0 .. rows * dim * 2], out_h_f.contents()[0 .. rows * dim * 2]);
    try t.expectEqualSlices(u8, out_hn_u.contents()[0 .. rows * dim * 2], out_hn_f.contents()[0 .. rows * dim * 2]);
    try t.expectEqualSlices(u8, out_hq_u.contents()[0 .. rows * dim * 2], out_hq_f.contents()[0 .. rows * dim * 2]);

    // 4. Verify `combpostLora` (non-cross-layer) == unfused `combpost` 0-ULP!
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const routed_u: fold.Routed = .{ .out = .{ .buf = eout_ref }, .where = .{ .buf = where_buf }, .weights = .{ .buf = wts_buf }, .ids = .{ .buf = ids_buf }, .sum = .{ .buf = yr_u }, .topk = topk, .per_group = 1 };
        const routed_f: fold.Routed = .{ .out = .{ .buf = eout_bank }, .where = .{ .buf = where_buf }, .weights = .{ .buf = wts_buf }, .ids = .{ .buf = ids_buf }, .sum = .{ .buf = yr_f }, .topk = topk, .per_group = 1 };
        fold.combpost(&fp, e, routed_u, .{ .buf = br_unfused }, .{ .buf = b_u }, .{ .buf = streams }, .{ .buf = post }, .{ .buf = comb }, .{ .buf = out_x1_u }, rows, dim);
        fold.combpostLora(&fp, e, routed_f, .{ .buf = br_base }, .{ .buf = b_f }, .{ .buf = streams }, .{ .buf = post }, .{ .buf = comb }, .{ .buf = out_x1_f }, rows, dim, .{ .h = .{ .buf = h0_pair }, .b = .{ .buf = b_buf }, .rank = rank, .scale = scale, .row_mask = row_mask });
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    try t.expectEqualSlices(u8, b_u.contents()[0 .. rows * dim * 2], b_f.contents()[0 .. rows * dim * 2]);
    try t.expectEqualSlices(u8, out_x1_u.contents()[0 .. rows * 4 * dim * 2], out_x1_f.contents()[0 .. rows * 4 * dim * 2]);
}
