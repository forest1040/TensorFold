//! DeepSeek-V4.1 Metal runtime PEFT LoRA overlay: checked by core.runtime_lora, applied in fp32 without modifying base weights.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const sources = @import("kernel_sources");
const Config = @import("dsv41").config.Config;
const ctx_ = @import("ctx.zig");

const rl = core.runtime_lora;
const Ref = ctx_.Ref;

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

pub const Pair = struct {
    a_off: usize,
    b_off: usize,
    k: u32,
    n: u32,
    rank: u32,
    scale: f32,
};

const Args = extern struct {
    k: u32,
    n: u32,
    r: u32,
    rank: u32,
    scale: f32,
    row_mask: u32,
};

pub const Pipelines = struct {
    a: mtl.Pipeline,
    b_bf16: mtl.Pipeline,
    b_f32: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.dsv41.lora, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pa = try mtl.Pipeline.init(device, lib, "tf_dsv41_lora_a", false);
        errdefer pa.deinit();
        const pb = try mtl.Pipeline.init(device, lib, "tf_dsv41_lora_b_add_bf16", false);
        errdefer pb.deinit();
        const pf = try mtl.Pipeline.init(device, lib, "tf_dsv41_lora_b_add_f32", false);
        return .{ .a = pa, .b_bf16 = pb, .b_f32 = pf };
    }

    pub fn deinit(p: *Pipelines) void {
        p.a.deinit();
        p.b_bf16.deinit();
        p.b_f32.deinit();
    }
};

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
    /// When non-empty, only requests matching this alias activate LoRA; when empty, all requests activate LoRA.
    alias: ?[]u8 = null,
    /// Indexed by layer * Slot.count + @intFromEnum(slot).
    table: []?Pair,
    module_count: u32,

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

        // Build full target list for core.runtime_lora validation across all layers & dense projections.
        const max_targets = @as(usize, c.layers) * Slot.count;
        const targets = try ta.alloc(rl.Target, max_targets);
        var nt: usize = 0;
        const dims = [Slot.count][2]usize{
            .{ c.q_lora, c.hidden },                        // wq_a
            .{ c.head_dim, c.hidden },                      // wkv
            .{ @as(usize, c.heads) * c.head_dim, c.q_lora }, // wq_b
            .{ c.hidden, @as(usize, c.o_groups) * c.o_lora }, // wo_b
            .{ @as(usize, c.index_heads) * c.index_dim, c.q_lora }, // ix_wq_b
            .{ c.expert_width, c.hidden },                  // shared_w1
            .{ c.hidden, c.expert_width },                  // shared_w2
            .{ c.expert_width, c.hidden },                  // shared_w3
        };
        for (0..c.layers) |l| {
            inline for (0..Slot.count) |si| {
                const slot: Slot = @enumFromInt(si);
                const name = try std.fmt.allocPrint(ta, "layers.{d}.{s}", .{ l, slot.suffix() });
                targets[nt] = .{
                    .module = name,
                    .n = dims[si][0],
                    .k = dims[si][1],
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

        const table = try gpa.alloc(?Pair, max_targets);
        errdefer gpa.free(table);
        @memset(table, null);

        var total_bytes: usize = 0;
        for (prepared.overlays) |ov| {
            total_bytes = std.mem.alignForward(usize, total_bytes, 256);
            total_bytes += ov.a.len * @sizeOf(u16);
            total_bytes = std.mem.alignForward(usize, total_bytes, 256);
            total_bytes += ov.b.len * @sizeOf(u16);
        }
        const buf = try device.buffer(@max(total_bytes, 256), mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        const dst = buf.contents();

        var off: usize = 0;
        var mod_count: u32 = 0;
        for (prepared.overlays) |ov| {
            // Parse "layers.<L>.<suffix>"
            if (!std.mem.startsWith(u8, ov.module, "layers.")) continue;
            const rest = ov.module["layers.".len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
            const l = std.fmt.parseInt(u32, rest[0..dot], 10) catch continue;
            if (l >= c.layers) continue;
            const suf = rest[dot + 1 ..];
            var found_slot: ?Slot = null;
            inline for (0..Slot.count) |si| {
                const sl: Slot = @enumFromInt(si);
                if (std.mem.eql(u8, suf, sl.suffix())) found_slot = sl;
            }
            const sl = found_slot orelse continue;

            off = std.mem.alignForward(usize, off, 256);
            const a_off = off;
            const a_dst: [*]u16 = @ptrCast(@alignCast(dst + a_off));
            for (ov.a, 0..) |v, i| {
                const bits: u32 = @bitCast(v);
                a_dst[i] = @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
            }
            off += ov.a.len * @sizeOf(u16);

            off = std.mem.alignForward(usize, off, 256);
            const b_off = off;
            // Transpose B from [N, rank] -> [rank, N] in BF16 at load time (halves DRAM, 100% coalesced GPU reads!)
            const b_dst: [*]u16 = @ptrCast(@alignCast(dst + b_off));
            const bn = ov.n;
            const br = ov.rank;
            for (0..bn) |col| {
                const src_row = ov.b[col * br ..][0..br];
                for (0..br) |j| {
                    const bits: u32 = @bitCast(src_row[j]);
                    b_dst[j * bn + col] = @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
                }
            }
            off += ov.b.len * @sizeOf(u16);

            table[@as(usize, l) * Slot.count + @intFromEnum(sl)] = .{
                .a_off = a_off,
                .b_off = b_off,
                .k = @intCast(ov.k),
                .n = @intCast(ov.n),
                .rank = @intCast(ov.rank),
                .scale = @floatCast(ov.scale * @as(f64, scale_mult)),
            };
            mod_count += 1;
        }

        const scratch_rows: u32 = @max(max_prompt_rows, 2048);
        const scratch_stride = std.mem.alignForward(usize, @as(usize, scratch_rows) * prepared.rank * @sizeOf(f32), 256);
        // 2 disjoint scratch slots so two concurrent lora_a dispatches (e.g. wq_a+wkv, wq_b+ix_wq_b, shared_w1+w3) never alias!
        const scratch = try device.buffer(@max(scratch_stride * 2, 512), mtl.ResourceOptions.shared);
        errdefer scratch.deinit();

        const alias_copy: ?[]u8 = if (alias_opt) |al| (if (al.len > 0) try gpa.dupe(u8, al) else null) else null;
        errdefer if (alias_copy) |ac| gpa.free(ac);

        const self = try gpa.create(Adapter);
        self.* = .{
            .gpa = gpa,
            .buf = buf,
            .scratch = scratch,
            .scratch_rows = scratch_rows,
            .scratch_stride = scratch_stride,
            .rank = @intCast(prepared.rank),
            .layers = c.layers,
            .scale_mult = scale_mult,
            .alias = alias_copy,
            .table = table,
            .module_count = mod_count,
        };
        std.log.info("dsv41 metal: runtime LoRA loaded ({d} modules, rank {d}, scale_mult {d:.3}, {d} KiB GPU, alias={s})", .{
            mod_count,
            self.rank,
            scale_mult,
            total_bytes >> 10,
            if (alias_copy) |ac| ac else "<all-requests>",
        });
        return self;
    }

    pub fn deinit(self: *Adapter) void {
        self.scratch.deinit();
        self.buf.deinit();
        self.gpa.free(self.table);
        if (self.alias) |ac| self.gpa.free(ac);
        self.gpa.destroy(self);
    }

    pub fn get(self: *const Adapter, layer: u32, slot: Slot) ?Pair {
        if (layer >= self.layers) return null;
        return self.table[@as(usize, layer) * Slot.count + @intFromEnum(slot)];
    }

    /// Wave-concurrent LoRA stage A: computes `x @ A^T` into `scratch_slot` (0 or 1) WITHOUT emitting a barrier!
    /// Returns true if a LoRA pair was active and requires a matching `applyB` after the wave's shared `e.barrier()`.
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
