//! DeepSeek-V4.1 CUDA runtime PEFT LoRA overlay (Phase C, TP-aware, zero extra allReduce).
//!
//! Mirrors `metal/lora.zig` using `core.runtime_lora`:
//!   - Replicated slots (`wq_a`, `wkv`): full A[rank, K] and B[rank, N] on each rank.
//!   - Column-sharded slots (`wq_b`, `ix_wq_b`, `shared_w1`, `shared_w3`): full A[rank, K], rank-sliced B[rank, n_lo..n_hi].
//!   - Row-sharded slots (`wo_b`, `shared_w2`): rank-sliced A[rank, k_lo..k_hi], full B[rank, N], added into pre-allReduce
//!     partial `L.part` so the existing TP allReduce sums `(x_0 @ A_0^T) @ B^T + (x_1 @ A_1^T) @ B^T = (x @ A^T) @ B^T`!
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Config = @import("config.zig").Config;
const part = @import("partition.zig");
const ops_mod = @import("dsv41_kernels").ops;

const rl = core.runtime_lora;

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
        // Matches CUDA emitter names like "L14.attn.wo_b", "L14.attn.wq_a", "L14.ffn.shared_experts.w1", "L14.shared.0.w1"
        if (w.len < 4 or w[0] != 'L') return null;
        const dot = std.mem.indexOfScalar(u8, w, '.') orelse return null;
        const l = std.fmt.parseInt(u32, w[1..dot], 10) catch return null;
        const suf = w[dot + 1 ..];
        inline for (0..Slot.count) |si| {
            const sl: Slot = @enumFromInt(si);
            if (std.mem.eql(u8, suf, sl.suffix())) return .{ .layer = l, .slot = sl };
        }
        if (std.mem.eql(u8, suf, "shared.0.w1") or std.mem.eql(u8, suf, "ffn.shared.w1")) return .{ .layer = l, .slot = .shared_w1 };
        if (std.mem.eql(u8, suf, "shared.0.w2") or std.mem.eql(u8, suf, "ffn.shared.w2")) return .{ .layer = l, .slot = .shared_w2 };
        if (std.mem.eql(u8, suf, "shared.0.w3") or std.mem.eql(u8, suf, "ffn.shared.w3")) return .{ .layer = l, .slot = .shared_w3 };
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

pub const Pair = struct {
    a_ptr: u64,
    b_ptr: u64,
    k: u32,
    n: u32,
    rank: u32,
    scale: f32,
};

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
}

pub const Adapter = struct {
    gpa: std.mem.Allocator,
    buf: cuda.DeviceBuffer,
    scratch: cuda.DeviceBuffer,
    scratch_rows: u32,
    rank: u32,
    layers: u32,
    scale_mult: f32,
    alias: ?[]u8 = null,
    table: []?Pair,
    module_count: u32,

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

        const max_targets = @as(usize, c.layers) * Slot.count;
        const targets = try ta.alloc(rl.Target, max_targets);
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

        const table = try gpa.alloc(?Pair, max_targets);
        errdefer gpa.free(table);
        @memset(table, null);

        const Parsed = struct { l: u32, sl: Slot, si: SliceInfo, a_off: usize, b_off: usize, ov_idx: usize };
        var parsed: std.ArrayListUnmanaged(Parsed) = .empty;
        var total_bytes: usize = 0;

        for (prepared.overlays, 0..) |ov, oi| {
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
            const info = sliceFor(sl, c, head_sh, ogrp_sh, sw_sh);
            total_bytes = std.mem.alignForward(usize, total_bytes, 256);
            const a_off = total_bytes;
            total_bytes += ov.rank * info.k_len * @sizeOf(u16);
            total_bytes = std.mem.alignForward(usize, total_bytes, 256);
            const b_off = total_bytes;
            total_bytes += ov.rank * info.n_len * @sizeOf(u16);
            try parsed.append(ta, .{ .l = l, .sl = sl, .si = info, .a_off = a_off, .b_off = b_off, .ov_idx = oi });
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

        var buf = try cuda.DeviceBuffer.alloc(d, host.len);
        errdefer buf.free();
        try buf.upload(0, host);

        var mod_count: u32 = 0;
        for (parsed.items) |p| {
            const ov = prepared.overlays[p.ov_idx];
            table[@as(usize, p.l) * Slot.count + @intFromEnum(p.sl)] = .{
                .a_ptr = buf.ptr + p.a_off,
                .b_ptr = buf.ptr + p.b_off,
                .k = @intCast(p.si.k_len),
                .n = @intCast(p.si.n_len),
                .rank = @intCast(ov.rank),
                .scale = @floatCast(ov.scale * @as(f64, scale_mult)),
            };
            mod_count += 1;
        }

        const scratch_rows: u32 = @max(max_rows, 2048);
        const scratch_bytes = std.mem.alignForward(usize, @as(usize, scratch_rows) * @max(@as(usize, prepared.rank), 1) * @sizeOf(f32), 256);
        var scratch = try cuda.DeviceBuffer.alloc(d, @max(scratch_bytes, 256));
        errdefer scratch.free();

        const alias_copy: ?[]u8 = if (alias_opt) |al| (if (al.len > 0) try gpa.dupe(u8, al) else null) else null;
        errdefer if (alias_copy) |ac| gpa.free(ac);

        const self = try gpa.create(Adapter);
        self.* = .{
            .gpa = gpa,
            .buf = buf,
            .scratch = scratch,
            .scratch_rows = scratch_rows,
            .rank = @intCast(prepared.rank),
            .layers = c.layers,
            .scale_mult = scale_mult,
            .alias = alias_copy,
            .table = table,
            .module_count = mod_count,
        };
        if (rank_id == 0) {
            std.log.scoped(.dsv41).info("cuda runtime LoRA loaded ({d} modules, rank {d}, scale_mult {d:.3}, {d} KiB/rank GPU, alias={s})", .{
                mod_count,
                self.rank,
                scale_mult,
                total_bytes >> 10,
                if (alias_copy) |ac| ac else "<all-requests>",
            });
        }
        return self;
    }

    pub fn deinit(self: *Adapter) void {
        self.scratch.free();
        self.buf.free();
        self.gpa.free(self.table);
        if (self.alias) |ac| self.gpa.free(ac);
        self.gpa.destroy(self);
    }

    pub fn get(self: *const Adapter, layer: u32, slot: Slot) ?Pair {
        if (layer >= self.layers) return null;
        return self.table[@as(usize, layer) * Slot.count + @intFromEnum(slot)];
    }

    /// Launch y += scale * (x @ A^T) @ B^T for active rows on `ops.stream`.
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
