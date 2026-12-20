//! SiOQ v0.8 ("SIOQ0001") Zero-Copy Loader & Vulkan UMA Bridge for `vulkan_tf`.
//!
//! Maps 4 KiB-aligned `.sioq` shards via `mmap(MAP_PRIVATE)` and imports them
//! directly into Vulkan `VkBuffer`s via `VK_EXT_external_memory_host`
//! (`HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT` -> `HOST_ALLOCATION_BIT_EXT`),
//! automatically partitioning large shards (e.g. 15.5 GiB on RADV where
//! `maxMemoryAllocationSize` is ~4 GiB) at tensor boundaries so every tensor
//! resolves to a single contiguous 64-bit `VkDeviceAddress` with zero copies.
//! Falls back transparently to staged `allocDeviceBuffer` + `upload` on
//! discrete (non-UMA) GPUs.

const std = @import("std");
const builtin = @import("builtin");
const posix = std.posix;
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
pub const sioq = @import("sioq_loader");

pub const Error = error{
    InvalidArg,
    IoError,
    BadMagic,
    BadCrc,
    Unsupported,
    Overflow,
    OutOfMemory,
    ChunkTooSmall,
    GpuImportFailed,
};

pub const ShardChunk = struct {
    shard_index: u32,
    file_offset: u64,
    byte_len: u64,
    buf: gpu.Buffer,
    zero_copy: bool,
    anon_mem: ?[]align(std.heap.page_size_min) u8 = null,
};

pub const TensorEntry = struct {
    name: []const u8,
    shard_index: u32,
    tier: sioq.Tier,
    scale_mode: u32 = 0,
    rotation: u32 = 0,
    codebook: u32 = 0,
    tensor_flags: u8 = 0,
    rot_seed_right: u64 = 0,
    rows: u32,
    cols: u32,
    num_experts: u32,
    split_k_groups: u32,
    data_offset: u64,
    data_bytes: u64,
    scale_offset: u64,
    scale_bytes: u64,
    aux_offset: u64,
    aux_bytes: u64,
    payload_crc32: u32,
    aux_subtype: u8,
    aux_version: u8,
    aux_required: bool,
    // Resolved 64-bit VkDeviceAddresses (0 if byte_len == 0 or not uploaded yet).
    data_bda: u64 = 0,
    scale_bda: u64 = 0,
    aux_bda: u64 = 0,
    decoded_bf16_bytes: u64 = 0,

    /// Super-scale FP16 BDA for HI4 / HSQ4 (v0.9+ packed at front of `scales` when `aux_bytes == 0`,
    /// or legacy v0.8 split in `aux` when `aux_bytes > 0`).
    pub fn hi4SuperScalesBda(self: *const TensorEntry) u64 {
        return if (self.aux_bytes > 0) self.aux_bda else self.scale_bda;
    }

    /// Packed sub-scale BDA for HI4 / HSQ4 (follows FP16 super-scales in `scales` on v0.9+).
    pub fn hi4SubScalesBda(self: *const TensorEntry) u64 {
        if (self.aux_bytes > 0) return self.scale_bda;
        if (self.scale_bda == 0) return 0;
        const is_row_super = (self.tier == .hsq4) or
            (self.scale_mode == @backingInt(sioq.ScaleMode.hi4_row_u4)) or
            (self.scale_mode == @backingInt(sioq.ScaleMode.hsq4_row_u2_g8)) or
            (self.scale_mode == @backingInt(sioq.ScaleMode.hsq4_row_u4_g16));
        const super_bytes: u64 = if (is_row_super)
            @as(u64, self.rows) * 2
        else
            @as(u64, self.rows) * (@as(u64, self.cols) >> 7) * 2;
        return self.scale_bda + super_bytes;
    }

    pub fn hsq4SuperScalesBda(self: *const TensorEntry) u64 {
        return self.hi4SuperScalesBda();
    }

    pub fn hsq4SubScalesBda(self: *const TensorEntry) u64 {
        return self.hi4SubScalesBda();
    }

    pub fn isHsq4UnifG8(self: *const TensorEntry) bool {
        return self.tier == .hsq4 and self.scale_mode == @backingInt(sioq.ScaleMode.hsq4_row_u2_g8);
    }

    pub fn isHsq4GaussG16(self: *const TensorEntry) bool {
        return self.tier == .hsq4 and self.scale_mode == @backingInt(sioq.ScaleMode.hsq4_row_u4_g16);
    }
};

pub const ChunkPlan = struct {
    file_offset: u64,
    byte_len: u64,
};

pub const ShardFile = struct {
    shard_index: u32,
    header: sioq.FileHeader,
    payload_align: u32,
    mem: []align(std.heap.page_size_min) const u8,
    descs: []const sioq.TensorDesc,
    fd: std.c.fd_t = -1,
};

pub const SioqWeights = struct {
    a: std.mem.Allocator,
    ctx: ?*gpu.Context = null,
    header: sioq.FileHeader,
    shards: std.ArrayList(ShardFile) = .empty,
    chunks: std.ArrayList(ShardChunk) = .empty,
    decoded_bf16_bufs: std.ArrayList(gpu.Buffer) = .empty,
    tensors: std.ArrayList(TensorEntry) = .empty,
    by_name: std.StringHashMapUnmanaged(usize) = .empty,
    draft_vocab_map_idx: ?usize = null,
    ple_table_idx: ?usize = null,
    total_file_bytes: u64 = 0,
    zero_copy_bytes: u64 = 0,
    staged_bytes: u64 = 0,
    mmap_ns: u64 = 0,
    import_ns: u64 = 0,

    pub fn openHostOnly(a: std.mem.Allocator, dir_path: []const u8) Error!SioqWeights {
        return openInternal(a, null, dir_path, 0);
    }

    pub fn open(a: std.mem.Allocator, ctx: *gpu.Context, dir_path: []const u8) Error!SioqWeights {
        return openInternal(a, ctx, dir_path, 0);
    }

    /// Open only a single shard (or first `max_shards` shards) for fast bring-up / testing.
    pub fn openShards(a: std.mem.Allocator, ctx: ?*gpu.Context, dir_path: []const u8, max_shards: u32) Error!SioqWeights {
        return openInternal(a, ctx, dir_path, max_shards);
    }

    fn openInternal(a: std.mem.Allocator, ctx_opt: ?*gpu.Context, dir_path: []const u8, max_shards: u32) Error!SioqWeights {
        if (dir_path.len == 0) return error.InvalidArg;
        var self = SioqWeights{
            .a = a,
            .ctx = ctx_opt,
            .header = undefined,
        };
        errdefer self.deinit();

        const t0 = nowNs();

        // Map and validate shard 0 first to determine shard_count.
        const sh0 = try mapAndValidateShard(dir_path, 0);
        try self.shards.append(a, sh0);
        self.header = sh0.header;
        self.total_file_bytes += sh0.mem.len;

        const target_shards = if (max_shards > 0 and max_shards < sh0.header.shard_count)
            max_shards
        else
            sh0.header.shard_count;

        var s_idx: u32 = 1;
        while (s_idx < target_shards) : (s_idx += 1) {
            const sh = try mapAndValidateShard(dir_path, s_idx);
            if (sh.header.shard_count != sh0.header.shard_count or
                sh.header.version_major != sh0.header.version_major or
                sh.header.layout_abi != sh0.header.layout_abi)
            {
                posix.munmap(sh.mem);
                return error.InvalidArg;
            }
            try self.shards.append(a, sh);
            self.total_file_bytes += sh.mem.len;
        }

        // Collect tensor descriptors across all loaded shards (handles both
        // shard-0-global tables and per-shard tables cleanly).
        for (self.shards.items) |*sh| {
            for (sh.descs) |*d| {
                const eff_shard = if (d.shard_index < self.shards.items.len) d.shard_index else continue;
                if (!sioq.tierSupportedByVersion(d.tier, sioq.VERSION_MAJOR_V9)) return error.Unsupported;
                if (d.tier == @backingInt(sioq.Tier.hsq4)) {
                    if (d.scale_mode != @backingInt(sioq.ScaleMode.hsq4_row_u2_g8) and
                        d.scale_mode != @backingInt(sioq.ScaleMode.hsq4_row_u4_g16))
                    {
                        return error.Unsupported;
                    }
                    if (d.cols > sioq.INT8_K_MAX) return error.Overflow;
                    if (d.rows == 0 or d.cols == 0 or (d.cols & 127) != 0) return error.InvalidArg;
                    const need_data: u64 = @as(u64, d.rows) * (@as(u64, d.cols) >> 1);
                    const need_scales: u64 = @as(u64, d.rows) * 2 + @as(u64, d.rows) * (@as(u64, d.cols) >> 5);
                    if (d.data_bytes < need_data or d.scale_bytes < need_scales) return error.InvalidArg;
                } else if (d.tier == @backingInt(sioq.Tier.l0_bf16_top3)) {
                    if (d.scale_mode != 0 and d.scale_mode != @backingInt(sioq.ScaleMode.l0_top3_exp)) {
                        return error.Unsupported;
                    }
                    if (d.data_bytes == 0 or d.scale_bytes < 8) return error.InvalidArg;
                } else if (d.tier == @backingInt(sioq.Tier.aux_blob)) {
                    const sub = d.auxSubtype();
                    const is_known = (sub == @backingInt(sioq.AuxSubtype.draft_vocab_map)) or
                        (sub == @backingInt(sioq.AuxSubtype.ple_table)) or
                        (sub == @backingInt(sioq.AuxSubtype.expert_sensitivity)) or
                        (sub == 0x10); // __sioq_tensor_meta__
                    if (!is_known and d.auxIsRequired()) return error.Unsupported;
                }
                const target_sh = &self.shards.items[eff_shard];
                const sh_len: u64 = target_sh.mem.len;
                try validateSpan(d.data_offset, d.data_bytes, sh_len, target_sh.payload_align);
                try validateSpan(d.scale_offset, d.scale_bytes, sh_len, target_sh.payload_align);
                try validateSpan(d.aux_offset, d.aux_bytes, sh_len, target_sh.payload_align);

                const name = d.nameSlice();
                const entry_idx = self.tensors.items.len;
                try self.tensors.append(a, .{
                    .name = name,
                    .shard_index = eff_shard,
                    .tier = @fromBackingInt(@intCast(d.tier)),
                    .scale_mode = d.scale_mode,
                    .rotation = d.rotation,
                    .codebook = d.codebook,
                    .tensor_flags = d.reserved[0],
                    .rot_seed_right = d.rot_seed_right,
                    .rows = d.rows,
                    .cols = d.cols,
                    .num_experts = d.num_experts,
                    .split_k_groups = d.split_k_groups,
                    .data_offset = d.data_offset,
                    .data_bytes = d.data_bytes,
                    .scale_offset = d.scale_offset,
                    .scale_bytes = d.scale_bytes,
                    .aux_offset = d.aux_offset,
                    .aux_bytes = d.aux_bytes,
                    .payload_crc32 = d.payload_crc32,
                    .aux_subtype = d.auxSubtype(),
                    .aux_version = d.auxVersion(),
                    .aux_required = d.auxIsRequired(),
                });
                try self.by_name.put(a, name, entry_idx);

                if (d.tier == @backingInt(sioq.Tier.aux_blob)) {
                    if (d.auxSubtype() == @backingInt(sioq.AuxSubtype.draft_vocab_map)) {
                        self.draft_vocab_map_idx = entry_idx;
                    } else if (d.auxSubtype() == @backingInt(sioq.AuxSubtype.ple_table)) {
                        self.ple_table_idx = entry_idx;
                    }
                }
            }
        }

        const t1 = nowNs();
        self.mmap_ns = t1 -| t0;

        // If a Vulkan context is attached, import every shard's payload into VkBuffers
        // (zero-copy external host memory where supported, staging fallback otherwise).
        if (ctx_opt) |ctx| {
            try self.bindToGpu(ctx);
        }

        const t2 = nowNs();
        self.import_ns = t2 -| t1;
        return self;
    }

    fn bindToGpu(self: *SioqWeights, ctx: *gpu.Context) Error!void {
        const align_req: u64 = @max(ctx.caps.min_host_ptr_align, 4096);
        const max_alloc: u64 = if (ctx.caps.max_alloc_bytes > 0)
            alignDownU64(ctx.caps.max_alloc_bytes, align_req)
        else
            2 * 1024 * 1024 * 1024;
        // Cap individual zero-copy chunks at 2 GiB (or max_alloc if smaller) so RADV
        // handles multi-shard 15+ GiB files cleanly under the 4 GiB allocation limit.
        const preferred_chunk: u64 = @min(max_alloc, 2 * 1024 * 1024 * 1024);
        if (preferred_chunk < align_req) return error.ChunkTooSmall;

        for (self.shards.items, 0..) |*sh, si| {
            const plans = try planShardChunks(
                self.a,
                self.tensors.items,
                @intCast(si),
                @intCast(sh.mem.len),
                align_req,
                preferred_chunk,
                max_alloc,
            );
            defer self.a.free(plans);

            const chunk_start_idx = self.chunks.items.len;
            for (plans) |pl| {
                const host_ptr: [*]const u8 = sh.mem.ptr + @as(usize, @intCast(pl.file_offset));
                const byte_len: usize = @intCast(pl.byte_len);

                var imported: ?gpu.Buffer = null;
                if (ctx.caps.has_ext_host_mem) {
                    // Prefer HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT on Linux for mmap'd files,
                    // falling back to HOST_ALLOCATION_BIT_EXT.
                    if (comptime builtin.os.tag == .linux) {
                        imported = ctx.tryImportHostHandle(
                            host_ptr,
                            byte_len,
                            vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT,
                            false,
                        );
                    }
                    if (imported == null) {
                        imported = ctx.tryImportHostHandle(
                            host_ptr,
                            byte_len,
                            vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                            false,
                        );
                    }
                }

                if (imported == null and ctx.caps.has_ext_host_mem) {
                    // Linux RADV sets AMDGPU_GEM_USERPTR_ANONONLY, rejecting file-backed
                    // mmap VMAs. Allocate page-aligned anonymous memory, fill via parallel
                    // pread directly from the shard fd, and import zero-copy via
                    // VK_EXT_external_memory_host (zero GPU staging buffer, zero vkCmdCopyBuffer).
                    if (posix.mmap(
                        null,
                        byte_len,
                        .{ .READ = true, .WRITE = true },
                        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                        -1,
                        0,
                    )) |anon| {
                        var keep_anon = false;
                        defer if (!keep_anon) posix.munmap(anon);
                        if (comptime builtin.os.tag == .linux) {
                            const MADV_HUGEPAGE: c_int = 14;
                            _ = madvise(anon.ptr, byte_len, MADV_HUGEPAGE);
                        }
                        try parallelPreadAll(sh.fd, anon[0..byte_len], pl.file_offset);
                        if (ctx.tryImportHostHandle(
                            anon.ptr,
                            byte_len,
                            vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                            false,
                        )) |buf| {
                            try self.chunks.append(self.a, .{
                                .shard_index = @intCast(si),
                                .file_offset = pl.file_offset,
                                .byte_len = pl.byte_len,
                                .buf = buf,
                                .zero_copy = true,
                                .anon_mem = anon,
                            });
                            keep_anon = true;
                            self.zero_copy_bytes += pl.byte_len;
                            continue;
                        }
                    } else |_| {}
                }

                if (imported) |buf| {
                    try self.chunks.append(self.a, .{
                        .shard_index = @intCast(si),
                        .file_offset = pl.file_offset,
                        .byte_len = pl.byte_len,
                        .buf = buf,
                        .zero_copy = true,
                    });
                    self.zero_copy_bytes += pl.byte_len;
                } else {
                    const buf = ctx.allocDeviceBuffer(byte_len) catch return error.GpuImportFailed;
                    errdefer ctx.freeBuffer(buf);
                    ctx.upload(buf, 0, host_ptr[0..byte_len]) catch return error.GpuImportFailed;
                    try self.chunks.append(self.a, .{
                        .shard_index = @intCast(si),
                        .file_offset = pl.file_offset,
                        .byte_len = pl.byte_len,
                        .buf = buf,
                        .zero_copy = false,
                    });
                    self.staged_bytes += pl.byte_len;
                }
            }

            // Resolve every tensor in this shard to its 64-bit VkDeviceAddress.
            const shard_chunks = self.chunks.items[chunk_start_idx..];
            for (self.tensors.items) |*te| {
                if (te.shard_index != si) continue;
                if (te.tier == .l0_bf16_top3) continue;
                if (te.data_bytes > 0) {
                    te.data_bda = resolveBda(shard_chunks, te.data_offset, te.data_bytes) orelse return error.GpuImportFailed;
                }
                if (te.scale_bytes > 0) {
                    te.scale_bda = resolveBda(shard_chunks, te.scale_offset, te.scale_bytes) orelse return error.GpuImportFailed;
                }
                if (te.aux_bytes > 0) {
                    te.aux_bda = resolveBda(shard_chunks, te.aux_offset, te.aux_bytes) orelse return error.GpuImportFailed;
                }
            }
        }

        // SiOQ v0.9.3: Losslessly decode L0_BF16_TOP3 tensors into GPU BF16 staging buffers.
        for (self.tensors.items) |*te| {
            if (te.tier != .l0_bf16_top3) continue;
            const n_elems: usize = @intCast(te.data_bytes);
            const bf16_bytes: usize = std.math.mul(usize, n_elems, @sizeOf(u16)) catch return error.Overflow;
            const host_bf16 = try self.a.alloc(u16, n_elems);
            defer self.a.free(host_bf16);
            try self.decodeBf16Host(te, host_bf16);

            const buf = ctx.allocDeviceBuffer(bf16_bytes) catch return error.GpuImportFailed;
            errdefer ctx.freeBuffer(buf);
            ctx.upload(buf, 0, std.mem.sliceAsBytes(host_bf16)) catch return error.GpuImportFailed;
            try self.decoded_bf16_bufs.append(self.a, buf);
            self.staged_bytes += bf16_bytes;
            te.data_bda = buf.gpu_addr;
            te.scale_bda = 0;
            te.aux_bda = 0;
            te.decoded_bf16_bytes = bf16_bytes;
        }
    }

    pub fn deinit(self: *SioqWeights) void {
        if (self.ctx) |ctx| {
            for (self.decoded_bf16_bufs.items) |b| {
                ctx.freeBuffer(b);
            }
            for (self.chunks.items) |ch| {
                ctx.freeBuffer(ch.buf);
            }
        }
        self.decoded_bf16_bufs.deinit(self.a);
        for (self.chunks.items) |ch| {
            if (ch.anon_mem) |am| posix.munmap(am);
        }
        self.chunks.deinit(self.a);
        self.by_name.deinit(self.a);
        self.tensors.deinit(self.a);
        for (self.shards.items) |sh| {
            posix.munmap(sh.mem);
            if (sh.fd >= 0) _ = std.c.close(sh.fd);
        }
        self.shards.deinit(self.a);
    }

    pub fn find(self: *const SioqWeights, name: []const u8) ?*const TensorEntry {
        const idx = self.by_name.get(name) orelse return null;
        return &self.tensors.items[idx];
    }

    pub fn hostDataSlice(self: *const SioqWeights, t: *const TensorEntry) ?[]const u8 {
        if (t.data_bytes == 0 or t.shard_index >= self.shards.items.len) return null;
        const mem = self.shards.items[t.shard_index].mem;
        const off: usize = @intCast(t.data_offset);
        const len: usize = @intCast(t.data_bytes);
        return mem[off..][0..len];
    }

    pub fn hostScaleSlice(self: *const SioqWeights, t: *const TensorEntry) ?[]const u8 {
        if (t.scale_bytes == 0 or t.shard_index >= self.shards.items.len) return null;
        const mem = self.shards.items[t.shard_index].mem;
        const off: usize = @intCast(t.scale_offset);
        const len: usize = @intCast(t.scale_bytes);
        return mem[off..][0..len];
    }

    pub fn hostAuxSlice(self: *const SioqWeights, t: *const TensorEntry) ?[]const u8 {
        if (t.aux_bytes == 0 or t.shard_index >= self.shards.items.len) return null;
        const mem = self.shards.items[t.shard_index].mem;
        const off: usize = @intCast(t.aux_offset);
        const len: usize = @intCast(t.aux_bytes);
        return mem[off..][0..len];
    }

    /// Decode a `Tier.l0_bf16_top3` tensor (or copy `Tier.native_bf16`) losslessly into `out_bf16`.
    pub fn decodeBf16Host(self: *const SioqWeights, t: *const TensorEntry, out_bf16: []u16) Error!void {
        if (t.tier == .native_bf16) {
            const raw = self.hostDataSlice(t) orelse return error.InvalidArg;
            if (raw.len != out_bf16.len * @sizeOf(u16)) return error.InvalidArg;
            @memcpy(std.mem.sliceAsBytes(out_bf16), raw);
            return;
        }
        if (t.tier != .l0_bf16_top3) return error.Unsupported;
        const raw_sm = self.hostDataSlice(t) orelse return error.InvalidArg;
        const exp_stream = self.hostScaleSlice(t) orelse return error.InvalidArg;
        sioq.l0Bf16Top3Decode(raw_sm, exp_stream, out_bf16) catch |e| return switch (e) {
            error.InvalidArg, error.KeyMismatch, error.NotFound => error.InvalidArg,
            error.IoError => error.IoError,
            error.BadMagic => error.BadMagic,
            error.BadCrc => error.BadCrc,
            error.Unsupported => error.Unsupported,
            error.Overflow => error.Overflow,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    /// Allocate and decode a `Tier.l0_bf16_top3` (or `Tier.native_bf16`) tensor into host BF16 words.
    pub fn decodeBf16Alloc(self: *const SioqWeights, a: std.mem.Allocator, t: *const TensorEntry) Error![]u16 {
        const n_elems: usize = switch (t.tier) {
            .l0_bf16_top3 => @intCast(t.data_bytes),
            .native_bf16 => blk: {
                if ((t.data_bytes & 1) != 0) return error.InvalidArg;
                break :blk @intCast(t.data_bytes >> 1);
            },
            else => return error.Unsupported,
        };
        const out = try a.alloc(u16, n_elems);
        errdefer a.free(out);
        try self.decodeBf16Host(t, out);
        return out;
    }

    pub fn draftVocabMap(self: *const SioqWeights) ?*const TensorEntry {
        const idx = self.draft_vocab_map_idx orelse return null;
        return &self.tensors.items[idx];
    }

    pub fn pleTable(self: *const SioqWeights) ?*const TensorEntry {
        const idx = self.ple_table_idx orelse return null;
        return &self.tensors.items[idx];
    }

    pub fn weightsSha256Hex(self: *const SioqWeights, out: *[64]u8) []const u8 {
        const hex = "0123456789abcdef";
        for (self.header.weights_sha256, 0..) |b, i| {
            out[i * 2] = hex[b >> 4];
            out[i * 2 + 1] = hex[b & 0xF];
        }
        return out[0..64];
    }

    pub fn verifyTensorCrc(self: *const SioqWeights, t: *const TensorEntry) bool {
        var crc: u32 = 0;
        if (self.hostDataSlice(t)) |s| crc = sioq.crc32c(s, crc);
        if (self.hostScaleSlice(t)) |s| crc = sioq.crc32c(s, crc);
        if (self.hostAuxSlice(t)) |s| crc = sioq.crc32c(s, crc);
        return crc == t.payload_crc32;
    }

    pub fn drafterMatchesTarget(drafter: *const SioqWeights, target: *const SioqWeights) bool {
        if (isAllZero(&drafter.header.drafter_target_sha256)) return false;
        if (!isAllZero(&target.header.weights_sha256) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.weights_sha256))
        {
            return true;
        }
        if (!isAllZero(&target.header.source_sha256) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.source_sha256))
        {
            return true;
        }
        return false;
    }
};

fn isAllZero(buf: []const u8) bool {
    var acc: u8 = 0;
    for (buf) |b| acc |= b;
    return acc == 0;
}

fn nowNs() u64 {
    if (comptime builtin.os.tag == .linux) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
    }
    return 0;
}

pub fn alignDownU64(v: u64, align_b: u64) u64 {
    return v & ~(align_b - 1);
}

pub fn alignUpU64(v: u64, align_b: u64) u64 {
    return (v + align_b - 1) & ~(align_b - 1);
}

fn validateSpan(offset: u64, bytes: u64, file_size: u64, align_b: u32) Error!void {
    if (bytes == 0) return;
    if ((offset & (@as(u64, align_b) - 1)) != 0 or offset > file_size or bytes > file_size - offset) {
        return error.InvalidArg;
    }
}

fn resolveBda(chunks: []const ShardChunk, offset: u64, bytes: u64) ?u64 {
    for (chunks) |ch| {
        if (offset >= ch.file_offset and offset + bytes <= ch.file_offset + ch.byte_len) {
            return ch.buf.gpu_addr + (offset - ch.file_offset);
        }
    }
    return null;
}

/// Partition a shard's tensor spans into page-aligned contiguous chunks each
/// <= `preferred_chunk` (or <= `max_alloc` if a single tensor span exceeds
/// `preferred_chunk`) such that no tensor payload, scale, or aux span crosses
/// a Vulkan `VkBuffer` boundary.
pub fn planShardChunks(
    a: std.mem.Allocator,
    tensors: []const TensorEntry,
    shard_index: u32,
    file_size: u64,
    align_req: u64,
    preferred_chunk: u64,
    max_alloc: u64,
) Error![]ChunkPlan {
    const Span = struct { start: u64, end: u64 };
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(a);

    for (tensors) |t| {
        if (t.shard_index != shard_index) continue;
        if (t.tier == .l0_bf16_top3) continue;
        if (t.data_bytes > 0) {
            try spans.append(a, .{
                .start = alignDownU64(t.data_offset, align_req),
                .end = @min(file_size, alignUpU64(t.data_offset + t.data_bytes, align_req)),
            });
        }
        if (t.scale_bytes > 0) {
            try spans.append(a, .{
                .start = alignDownU64(t.scale_offset, align_req),
                .end = @min(file_size, alignUpU64(t.scale_offset + t.scale_bytes, align_req)),
            });
        }
        if (t.aux_bytes > 0) {
            try spans.append(a, .{
                .start = alignDownU64(t.aux_offset, align_req),
                .end = @min(file_size, alignUpU64(t.aux_offset + t.aux_bytes, align_req)),
            });
        }
    }

    var plans: std.ArrayList(ChunkPlan) = .empty;
    errdefer plans.deinit(a);
    if (spans.items.len == 0) return plans.toOwnedSlice(a);

    std.mem.sort(Span, spans.items, {}, struct {
        fn lt(_: void, lhs: Span, rhs: Span) bool {
            return lhs.start < rhs.start or (lhs.start == rhs.start and lhs.end < rhs.end);
        }
    }.lt);

    var cur_start = spans.items[0].start;
    var cur_end = spans.items[0].end;
    if (cur_end - cur_start > max_alloc) return error.ChunkTooSmall;

    for (spans.items[1..]) |sp| {
        const sp_len = sp.end - sp.start;
        if (sp_len > max_alloc) return error.ChunkTooSmall;
        const merged_end = @max(cur_end, sp.end);
        const cap = if (cur_end - cur_start > preferred_chunk or sp_len > preferred_chunk) max_alloc else preferred_chunk;
        if (merged_end - cur_start <= cap) {
            cur_end = merged_end;
        } else {
            // Ensure previous chunk ends strictly <= file_size and aligned.
            try plans.append(a, .{ .file_offset = cur_start, .byte_len = cur_end - cur_start });
            cur_start = sp.start;
            cur_end = sp.end;
        }
    }
    try plans.append(a, .{ .file_offset = cur_start, .byte_len = cur_end - cur_start });
    return plans.toOwnedSlice(a);
}

fn mapAndValidateShard(dir_path: []const u8, shard_idx: u32) Error!ShardFile {
    var path_buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir_path, shard_idx }) catch
        return error.InvalidArg;
    path_buf[s.len] = 0;
    const path: [:0]const u8 = path_buf[0..s.len :0];
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.IoError;
    var keep_fd = false;
    defer if (!keep_fd) {
        _ = std.c.close(fd);
    };

    const fsize: usize = blk: {
        if (comptime builtin.os.tag == .linux) {
            var sx: std.os.linux.Statx = undefined;
            if (std.c.statx(fd, "", 0x1000, .{ .SIZE = true }, &sx) != 0 or sx.size < @sizeOf(sioq.FileHeader)) {
                return error.BadMagic;
            }
            break :blk @intCast(sx.size);
        } else {
            var sb: std.c.Stat = undefined;
            if (std.c.fstat(fd, &sb) != 0 or sb.size < @sizeOf(sioq.FileHeader)) return error.BadMagic;
            break :blk @intCast(sb.size);
        }
    };

    const mapped = posix.mmap(
        null,
        fsize,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        fd,
        0,
    ) catch return error.IoError;
    errdefer posix.munmap(mapped);

    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), mapped[0..@sizeOf(sioq.FileHeader)]);

    const valid_magic =
        (hdr.magic == sioq.MAGIC_V5 and hdr.version_major == sioq.VERSION_MAJOR_V5) or
        (hdr.magic == sioq.MAGIC_V6 and (hdr.version_major >= sioq.VERSION_MAJOR_V6 and
            hdr.version_major <= sioq.VERSION_MAJOR_V9));
    if (!valid_magic or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return error.BadMagic;

    var hdr_copy = hdr;
    hdr_copy.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr_copy), 0) != hdr.header_crc32) return error.BadCrc;

    if ((hdr.flags & sioq.HdrFlags.HAS_KV_PROFILE) != 0) {
        var kvp: sioq.KvProfile = undefined;
        @memcpy(std.mem.asBytes(&kvp), hdr.reserved[0..16]);
        if (!kvp.isValid()) return error.BadCrc;
    }

    if (hdr.shard_index != shard_idx or hdr.shard_count == 0 or hdr.shard_count > sioq.MAX_SHARDS or
        !sioq.isValidLayoutAbi(hdr.layout_abi))
    {
        return error.InvalidArg;
    }

    const eff_align = if (hdr.payload_align_bytes != 0)
        hdr.payload_align_bytes
    else
        sioq.abiDefaultAlign(hdr.layout_abi);
    if (eff_align != 64 and eff_align != 4096 and eff_align != 16384) return error.InvalidArg;

    const table_bytes = std.math.mul(u64, hdr.tensor_count, @sizeOf(sioq.TensorDesc)) catch return error.Overflow;
    if (hdr.tensor_table_offset > mapped.len or table_bytes > mapped.len - hdr.tensor_table_offset) {
        return error.InvalidArg;
    }

    const descs: []const sioq.TensorDesc = if (hdr.tensor_count > 0) blk: {
        const raw_ptr: [*]const u8 = mapped.ptr + @as(usize, @intCast(hdr.tensor_table_offset));
        const desc_ptr: [*]const sioq.TensorDesc = @ptrCast(@alignCast(raw_ptr));
        break :blk desc_ptr[0..hdr.tensor_count];
    } else &.{};

    keep_fd = true;
    return .{
        .shard_index = shard_idx,
        .header = hdr,
        .payload_align = eff_align,
        .mem = mapped,
        .descs = descs,
        .fd = fd,
    };
}

extern "c" fn pread(fd: std.c.fd_t, buf: [*]u8, count: usize, offset: i64) isize;
extern "c" fn madvise(addr: *anyopaque, length: usize, advice: c_int) c_int;

const PreadTask = struct {
    fd: std.c.fd_t,
    dst: [*]u8,
    len: usize,
    file_off: u64,
    failed: bool = false,
};

fn preadWorker(task: *PreadTask) void {
    var done: usize = 0;
    while (done < task.len) {
        const want = @min(task.len - done, 16 * 1024 * 1024);
        const rc = pread(task.fd, task.dst + done, want, @intCast(task.file_off + done));
        if (rc <= 0) {
            task.failed = true;
            return;
        }
        done += @intCast(rc);
    }
}

fn parallelPreadAll(fd: std.c.fd_t, dst: []u8, file_off: u64) Error!void {
    if (dst.len == 0) return;
    if (fd < 0) return error.IoError;
    const max_threads: usize = 16;
    const min_slice: usize = 16 * 1024 * 1024;
    const n_threads: usize = @min(max_threads, @max(@as(usize, 1), dst.len / min_slice));
    if (n_threads <= 1) {
        var t = PreadTask{ .fd = fd, .dst = dst.ptr, .len = dst.len, .file_off = file_off };
        preadWorker(&t);
        if (t.failed) return error.IoError;
        return;
    }

    var tasks: [max_threads]PreadTask = undefined;
    var threads: [max_threads]?std.Thread = @splat(null);
    const chunk_len = ((dst.len + n_threads - 1) / n_threads + 4095) & ~@as(usize, 4095);

    var spawned: usize = 0;
    for (0..n_threads) |i| {
        const off = i * chunk_len;
        if (off >= dst.len) break;
        const len = @min(chunk_len, dst.len - off);
        tasks[i] = .{
            .fd = fd,
            .dst = dst.ptr + off,
            .len = len,
            .file_off = file_off + off,
        };
        threads[i] = std.Thread.spawn(.{}, preadWorker, .{&tasks[i]}) catch null;
        if (threads[i] == null) {
            preadWorker(&tasks[i]);
        }
        spawned = i + 1;
    }

    var any_fail = false;
    for (0..spawned) |i| {
        if (threads[i]) |th| th.join();
        if (tasks[i].failed) any_fail = true;
    }
    if (any_fail) return error.IoError;
}

// ============================================================================
// Host Unit Tests (No Vulkan Device Required)
// ============================================================================

test "sioq_weights: planShardChunks respects max_alloc and never splits a tensor" {
    const a = std.testing.allocator;
    const align_b: u64 = 4096;
    const g1: u64 = 1024 * 1024; // 1 MiB for fast synthetic chunk test
    const entries = [_]TensorEntry{
        .{
            .name = "t0",
            .shard_index = 0,
            .tier = .affine_q4_g64,
            .rows = 1024,
            .cols = 1024,
            .num_experts = 1,
            .split_k_groups = 16,
            .data_offset = 4096,
            .data_bytes = 700 * 1024,
            .scale_offset = 716800,
            .scale_bytes = 4096,
            .aux_offset = 0,
            .aux_bytes = 0,
            .payload_crc32 = 0,
            .aux_subtype = 0,
            .aux_version = 0,
            .aux_required = false,
        },
        .{
            .name = "t1",
            .shard_index = 0,
            .tier = .affine_q6_g64,
            .rows = 1024,
            .cols = 1024,
            .num_experts = 1,
            .split_k_groups = 16,
            .data_offset = 720896,
            .data_bytes = 700 * 1024,
            .scale_offset = 1441792,
            .scale_bytes = 4096,
            .aux_offset = 0,
            .aux_bytes = 0,
            .payload_crc32 = 0,
            .aux_subtype = 0,
            .aux_version = 0,
            .aux_required = false,
        },
    };
    const plans = try planShardChunks(a, &entries, 0, 2 * g1, align_b, g1, g1);
    defer a.free(plans);
    try std.testing.expectEqual(@as(usize, 2), plans.len);
    for (plans) |p| {
        try std.testing.expectEqual(@as(u64, 0), p.file_offset % align_b);
        try std.testing.expectEqual(@as(u64, 0), p.byte_len % align_b);
        try std.testing.expect(p.byte_len <= g1);
    }
    // Both tensors must reside wholly inside one chunk each.
    try std.testing.expect(entries[0].data_offset >= plans[0].file_offset);
    try std.testing.expect(entries[0].scale_offset + entries[0].scale_bytes <= plans[0].file_offset + plans[0].byte_len);
    try std.testing.expect(entries[1].data_offset >= plans[1].file_offset);
    try std.testing.expect(entries[1].scale_offset + entries[1].scale_bytes <= plans[1].file_offset + plans[1].byte_len);
}

test "sioq_weights: host open validates SIOQ0001 v0.8 header CRC, tiers, and AUX blobs" {
    const a = std.testing.allocator;
    const tmp_dir = "/tmp/vulkan_tf_sioq_unit_test";
    _ = std.c.mkdir(tmp_dir, 0o755);

    const file_size: usize = 16384;
    const img = try a.alloc(u8, file_size);
    defer a.free(img);
    @memset(img, 0);

    // Payload 1 (Q4_g64) at 4096..8192, scales at 8192..12288.
    const w_off: usize = 4096;
    const w_len: usize = 256;
    const s_off: usize = 8192;
    const s_len: usize = 32;
    for (0..w_len) |i| img[w_off + i] = @truncate(i * 7 + 3);
    for (0..s_len) |i| img[s_off + i] = @truncate(i + 1);
    var crc0 = sioq.crc32c(img[w_off..][0..w_len], 0);
    crc0 = sioq.crc32c(img[s_off..][0..s_len], crc0);

    // Payload 2 (AUX_BLOB draft_vocab_map) at 12288..12352.
    const a_off: usize = 12288;
    const a_len: usize = 64;
    for (0..a_len) |i| img[a_off + i] = @truncate(i);
    const crc1 = sioq.crc32c(img[a_off..][0..a_len], 0);

    var d0 = std.mem.zeroes(sioq.TensorDesc);
    const n0 = "layers.0.mlp.gate_proj";
    @memcpy(d0.name[0..n0.len], n0);
    d0.shard_index = 0;
    d0.tier = @backingInt(sioq.Tier.affine_q4_g64);
    d0.rows = 8;
    d0.cols = 64;
    d0.num_experts = 1;
    d0.data_offset = w_off;
    d0.data_bytes = w_len;
    d0.scale_offset = s_off;
    d0.scale_bytes = s_len;
    d0.payload_crc32 = crc0;

    var d1 = std.mem.zeroes(sioq.TensorDesc);
    const n1 = "aux.draft_vocab_map";
    @memcpy(d1.name[0..n1.len], n1);
    d1.shard_index = 0;
    d1.tier = @backingInt(sioq.Tier.aux_blob);
    d1.data_offset = a_off;
    d1.data_bytes = a_len;
    d1.payload_crc32 = crc1;
    d1.reserved[8] = @backingInt(sioq.AuxSubtype.draft_vocab_map);
    d1.reserved[9] = 1;

    var hdr = std.mem.zeroes(sioq.FileHeader);
    hdr.magic = sioq.MAGIC_V8;
    hdr.version_major = sioq.VERSION_MAJOR_V8;
    hdr.version_minor = sioq.VERSION_MINOR;
    hdr.header_bytes = @sizeOf(sioq.FileHeader);
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 2;
    hdr.tensor_table_offset = @sizeOf(sioq.FileHeader);
    hdr.payload_offset = 4096;
    hdr.payload_bytes = file_size - 4096;
    hdr.flags = sioq.HdrFlags.WEIGHTS_SHA256 | sioq.HdrFlags.HAS_AUX_OPTIONAL;
    hdr.layout_abi = @backingInt(sioq.LayoutAbi.amd_gfx115x);
    hdr.payload_align_bytes = 4096;
    hdr.weights_sha256[0] = 0xAB;
    hdr.weights_sha256[31] = 0xCD;
    hdr.header_crc32 = sioq.crc32c(std.mem.asBytes(&hdr), 0);

    @memcpy(img[0..@sizeOf(sioq.FileHeader)], std.mem.asBytes(&hdr));
    @memcpy(img[256..512], std.mem.asBytes(&d0));
    @memcpy(img[512..768], std.mem.asBytes(&d1));

    const path = tmp_dir ++ "/model-00000.sioq";
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    try std.testing.expect(fd >= 0);
    _ = std.c.write(fd, img.ptr, img.len);
    _ = std.c.close(fd);
    defer _ = std.c.unlink(path);

    var sw = try SioqWeights.openHostOnly(a, tmp_dir);
    defer sw.deinit();

    try std.testing.expectEqual(@as(usize, 2), sw.tensors.items.len);
    const t0 = sw.find(n0).?;
    try std.testing.expectEqual(sioq.Tier.affine_q4_g64, t0.tier);
    try std.testing.expect(sw.verifyTensorCrc(t0));
    try std.testing.expect(sw.draftVocabMap() != null);
    try std.testing.expectEqualStrings(n1, sw.draftVocabMap().?.name);

    var hex: [64]u8 = undefined;
    const hstr = sw.weightsSha256Hex(&hex);
    try std.testing.expect(std.mem.startsWith(u8, hstr, "ab"));
    try std.testing.expect(std.mem.endsWith(u8, hstr, "cd"));
}

test "sioq_weights v0.9: canonical ABI (16), HI4_ROW_U4 aux_bytes==0 packed scales, and Xe2 ABI" {
    const a = std.testing.allocator;
    const tmp_dir = "/tmp/vulkan_tf_sioq_v09_test";
    _ = std.c.mkdir(tmp_dir, 0o755);
    defer _ = std.c.rmdir(tmp_dir);

    const file_size: usize = 16384;
    const img = try a.alloc(u8, file_size);
    defer a.free(img);
    @memset(img, 0);

    // HI4_ROW_U4 tensor: 16x128 -> codes = 1024B @ 4096, scales = [32B super_f16 | 64B sub_u4] = 96B @ 8192, aux_bytes = 0
    const w_off: usize = 4096;
    const w_len: usize = 1024;
    const s_off: usize = 8192;
    const s_len: usize = 96;
    for (0..w_len) |i| img[w_off + i] = @truncate((i * 7 + 3) & 0xFF);
    for (0..s_len) |i| img[s_off + i] = @truncate((i * 11 + 1) & 0xFF);
    const crc0 = sioq.crc32c(img[s_off..][0..s_len], sioq.crc32c(img[w_off..][0..w_len], 0));

    var d0 = std.mem.zeroes(sioq.TensorDesc);
    const n0 = "layers.0.mlp.experts.0.w1";
    @memcpy(d0.name[0..n0.len], n0);
    d0.tier = @backingInt(sioq.Tier.hi4);
    d0.act_mode = 2; // SIOQ_ACT_I8_ROT
    d0.rotation = 1; // SIOQ_ROT_H128
    d0.scale_mode = @backingInt(sioq.ScaleMode.hi4_row_u4);
    d0.rows = 16;
    d0.cols = 128;
    d0.num_experts = 1;
    d0.data_offset = w_off;
    d0.data_bytes = w_len;
    d0.scale_offset = s_off;
    d0.scale_bytes = s_len;
    d0.aux_bytes = 0;
    d0.rot_seed_right = 0x510C0009;
    d0.payload_crc32 = crc0;
    d0.reserved[0] = sioq.TensorFlags.MSE_CLIPPED | sioq.TensorFlags.SHARED_MOE_SEED;

    var hdr = std.mem.zeroes(sioq.FileHeader);
    hdr.magic = sioq.MAGIC_V9;
    hdr.version_major = sioq.VERSION_MAJOR_V9;
    hdr.version_minor = sioq.VERSION_MINOR;
    hdr.header_bytes = @sizeOf(sioq.FileHeader);
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 1;
    hdr.tensor_table_offset = @sizeOf(sioq.FileHeader);
    hdr.payload_offset = 4096;
    hdr.payload_bytes = file_size - 4096;
    hdr.flags = sioq.HdrFlags.CANONICAL | sioq.HdrFlags.WEIGHTS_SHA256;
    hdr.layout_abi = @backingInt(sioq.LayoutAbi.canonical);
    hdr.payload_align_bytes = 4096;
    hdr.header_crc32 = sioq.crc32c(std.mem.asBytes(&hdr), 0);

    @memcpy(img[0..@sizeOf(sioq.FileHeader)], std.mem.asBytes(&hdr));
    @memcpy(img[256..512], std.mem.asBytes(&d0));

    const path = tmp_dir ++ "/model-00000.sioq";
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    try std.testing.expect(fd >= 0);
    _ = std.c.write(fd, img.ptr, img.len);
    _ = std.c.close(fd);
    defer _ = std.c.unlink(path);

    var sw = try SioqWeights.openHostOnly(a, tmp_dir);
    defer sw.deinit();
    const t0 = sw.find(n0).?;
    try std.testing.expectEqual(sioq.Tier.hi4, t0.tier);
    try std.testing.expectEqual(@backingInt(sioq.ScaleMode.hi4_row_u4), t0.scale_mode);
    try std.testing.expectEqual(@as(u64, 0), t0.aux_bytes);
    try std.testing.expect(sw.verifyTensorCrc(t0));
    var t_sim = t0.*;
    t_sim.scale_bda = 0x1000_0000;
    try std.testing.expectEqual(@as(u64, 0x1000_0000), t_sim.hi4SuperScalesBda());
    try std.testing.expectEqual(@as(u64, 0x1000_0020), t_sim.hi4SubScalesBda()); // + 16*2B
}

test "sioq_weights v0.9.3: HSQ4 (Unif-G8 & Gauss-G16) and L0_BF16_TOP3 exact decode" {
    const a = std.testing.allocator;
    const tmp_dir = "/tmp/vulkan_tf_sioq_v093_test";
    _ = std.c.mkdir(tmp_dir, 0o755);
    defer _ = std.c.rmdir(tmp_dir);

    const file_size: usize = 24576;
    const img = try a.alloc(u8, file_size);
    defer a.free(img);
    @memset(img, 0);

    // Tensor 0: HSQ4-Unif-G8 (16x128) -> codes 1024B @ 4096, scales = [32B super_f16 | 64B sub_u2] = 96B @ 8192
    const w0_off: usize = 4096;
    const w0_len: usize = 1024;
    const s0_off: usize = 8192;
    const s0_len: usize = 96;
    for (0..w0_len) |i| img[w0_off + i] = @truncate((i * 5 + 1) & 0xFF);
    for (0..s0_len) |i| img[s0_off + i] = @truncate((i * 3 + 2) & 0xFF);
    const crc0 = sioq.crc32c(img[s0_off..][0..s0_len], sioq.crc32c(img[w0_off..][0..w0_len], 0));

    // Tensor 1: L0_BF16_TOP3 (5 elements) -> raw_sm @ 12288, exp_stream @ 16384
    const src_bf = [_]u16{ 0x3F80, 0xBF80, 0x3F00, 0x3E80, 0x4120 };
    const w1_off: usize = 12288;
    const w1_len: usize = src_bf.len;
    const s1_off: usize = 16384;
    const s1_len: usize = 8 + 8 + 32 + 1;
    for (src_bf, 0..) |w, i| img[w1_off + i] = @intCast(((w >> 8) & 0x80) | (w & 0x7F));
    img[s1_off + 0] = 127;
    img[s1_off + 1] = 126;
    img[s1_off + 2] = 125;
    std.mem.writeInt(u32, img[s1_off + 4 ..][0..4], 1, .little);
    std.mem.writeInt(u32, img[s1_off + 8 ..][0..4], 0, .little);
    std.mem.writeInt(u32, img[s1_off + 12 ..][0..4], 1, .little);
    img[s1_off + 16] = 0x90;
    img[s1_off + 17] = 0x03;
    img[s1_off + 48] = 130;
    const crc1 = sioq.crc32c(img[s1_off..][0..s1_len], sioq.crc32c(img[w1_off..][0..w1_len], 0));

    var d0 = std.mem.zeroes(sioq.TensorDesc);
    const n0 = "layers.0.mlp.experts.0.hsq4";
    @memcpy(d0.name[0..n0.len], n0);
    d0.tier = @backingInt(sioq.Tier.hsq4);
    d0.act_mode = 2; // i8_rot
    d0.rotation = 1; // h128
    d0.scale_mode = @backingInt(sioq.ScaleMode.hsq4_row_u2_g8);
    d0.rows = 16;
    d0.cols = 128;
    d0.num_experts = 1;
    d0.data_offset = w0_off;
    d0.data_bytes = w0_len;
    d0.scale_offset = s0_off;
    d0.scale_bytes = s0_len;
    d0.payload_crc32 = crc0;

    var d1 = std.mem.zeroes(sioq.TensorDesc);
    const n1 = "model.norm.weight";
    @memcpy(d1.name[0..n1.len], n1);
    d1.tier = @backingInt(sioq.Tier.l0_bf16_top3);
    d1.scale_mode = @backingInt(sioq.ScaleMode.l0_top3_exp);
    d1.rows = 5;
    d1.cols = 1;
    d1.num_experts = 1;
    d1.data_offset = w1_off;
    d1.data_bytes = w1_len;
    d1.scale_offset = s1_off;
    d1.scale_bytes = s1_len;
    d1.payload_crc32 = crc1;

    var hdr = std.mem.zeroes(sioq.FileHeader);
    hdr.magic = sioq.MAGIC_V9;
    hdr.version_major = sioq.VERSION_MAJOR_V9;
    hdr.version_minor = sioq.VERSION_MINOR;
    hdr.header_bytes = @sizeOf(sioq.FileHeader);
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 2;
    hdr.tensor_table_offset = @sizeOf(sioq.FileHeader);
    hdr.payload_offset = 4096;
    hdr.payload_bytes = file_size - 4096;
    hdr.flags = sioq.HdrFlags.CANONICAL;
    hdr.layout_abi = @backingInt(sioq.LayoutAbi.amd_gfx115x);
    hdr.payload_align_bytes = 4096;
    hdr.header_crc32 = sioq.crc32c(std.mem.asBytes(&hdr), 0);

    @memcpy(img[0..@sizeOf(sioq.FileHeader)], std.mem.asBytes(&hdr));
    @memcpy(img[256..512], std.mem.asBytes(&d0));
    @memcpy(img[512..768], std.mem.asBytes(&d1));

    const path = tmp_dir ++ "/model-00000.sioq";
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    try std.testing.expect(fd >= 0);
    _ = std.c.write(fd, img.ptr, img.len);
    _ = std.c.close(fd);
    defer _ = std.c.unlink(path);

    var sw = try SioqWeights.openHostOnly(a, tmp_dir);
    defer sw.deinit();

    const t0 = sw.find(n0).?;
    try std.testing.expectEqual(sioq.Tier.hsq4, t0.tier);
    try std.testing.expect(t0.isHsq4UnifG8());
    try std.testing.expect(!t0.isHsq4GaussG16());
    try std.testing.expect(sw.verifyTensorCrc(t0));
    var t0_sim = t0.*;
    t0_sim.scale_bda = 0x2000_0000;
    try std.testing.expectEqual(@as(u64, 0x2000_0000), t0_sim.hsq4SuperScalesBda());
    try std.testing.expectEqual(@as(u64, 0x2000_0020), t0_sim.hsq4SubScalesBda());

    const t1 = sw.find(n1).?;
    try std.testing.expectEqual(sioq.Tier.l0_bf16_top3, t1.tier);
    try std.testing.expect(sw.verifyTensorCrc(t1));
    const dec = try sw.decodeBf16Alloc(a, t1);
    defer a.free(dec);
    try std.testing.expectEqualSlices(u16, &src_bf, dec);
}
