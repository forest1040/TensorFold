//! Full GLM-5.3 (glm_ax) SiOQ v0.9.3 Zero-Copy SIOQ0001 Loader & Metal 4.1 Direct-to-INT8 NAX Dispatch.
//!
//! Maps 16 KiB-aligned `model-NNNNN.sioq` shards via `mmap` -> `MTLDevice.newBufferWithBytesNoCopy`
//! and dispatches:
//!   - `INT8_UNROT`     (group = 1024): `embed_tokens`, `embed_q` [64, 512, 192], `unembed_out` [64, 256, 512]
//!   - `HI8_ROW`        (group = 2048 H128, 2049 HWIDE): dense, MLA `x_proj`/`q_b`/`o_proj`/`wq_b`, shared, `lm_head`, MTP `eh_proj`
//!   - `HI4_ROW_U4`     (group = 4096 H128, 4097 HWIDE): 76 MoE layers (+ MTP L78) routed experts [256, N, K]
//!   - `HSQ4-Unif-G8`   (group = 4098 H128, 4100 HWIDE, 4102 UNROT): SiOQ v0.9.3 Speed/Both 4-bit (u2 G8 sub-scales)
//!   - `HSQ4-Gauss-G16` (group = 4099 H128, 4101 HWIDE, 4103 UNROT): SiOQ v0.9.3 Quality 4-bit (16B Gaussian LUT + u4 G16 sub-scales)
//!   - Lossless BF16/FP32 & `L0_BF16_TOP3` norms, routers (`gate.weight`), `e_score_correction_bias`, `k_norm.bias`.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const sioq = @import("../../core/sioq_loader.zig");
const MetalDynaMoe = @import("../glm/metal_sioq_dynamoe.zig").MetalDynaMoe;
const ck = @import("../../core/checkpoint_metal.zig");
const rows_mod = @import("../../core/row_projection.zig");
const route = @import("../../core/moe_route.zig");
const cfg = @import("engine_config.zig");
const wts = @import("weights.zig");

pub const INT8_UNROT_GROUP: usize = 1024;
pub const INT4_UNROT_GROUP: usize = 1025;
pub const HI8_H128_GROUP: usize = 2048;
pub const HI8_HWIDE_GROUP: usize = 2049;
pub const HI4_H128_GROUP: usize = 4096;
pub const HI4_HWIDE_GROUP: usize = 4097;
pub const HSQ4_G8_H128_GROUP: usize = 4098;
pub const HSQ4_G16_H128_GROUP: usize = 4099;
pub const HSQ4_G8_HWIDE_GROUP: usize = 4100;
pub const HSQ4_G16_HWIDE_GROUP: usize = 4101;
pub const HSQ4_G8_UNROT_GROUP: usize = 4102;
pub const HSQ4_G16_UNROT_GROUP: usize = 4103;
pub const SEED_RIGHT: u64 = 0x510C000800000001;

// SIOQ wire rotation constants (matching sioq_format.h SIOQ_ROT_*)
const ROT_NONE: u32 = 0;
const ROT_H128: u32 = 1;
const ROT_HWIDE: u32 = 2;

const MAX_K: usize = 16384;
const XROT_F32_BYTES: usize = 4 * 1024 * 1024; // 4 MiB: covers 16x16384 dense & 128x2048 MoE
const ACT_I8_BYTES: usize = 256 * 1024 * 1024; // 256 MiB: covers 8192x64x512 heads & 8192x16384 dense & 65536x2048 MoE
const ACT_SC_BYTES: usize = 4 * 1024 * 1024; // 4 MiB: covers 1M float scales

pub fn isSioqLinear(w: wts.Linear) bool {
    return w.group >= 1024;
}

pub fn isHsq4Group(group: usize) bool {
    return group >= HSQ4_G8_H128_GROUP and group <= HSQ4_G16_UNROT_GROUP;
}

fn isHwideGroup(group: usize) bool {
    return group == HI8_HWIDE_GROUP or group == HI4_HWIDE_GROUP or
        group == HSQ4_G8_HWIDE_GROUP or group == HSQ4_G16_HWIDE_GROUP;
}

fn hsq4Mode(group: usize) u32 {
    return switch (group) {
        HSQ4_G8_H128_GROUP, HSQ4_G8_HWIDE_GROUP, HSQ4_G8_UNROT_GROUP => 1,
        HSQ4_G16_H128_GROUP, HSQ4_G16_HWIDE_GROUP, HSQ4_G16_UNROT_GROUP => 2,
        else => 0,
    };
}

pub fn headerKvProfile(hdr: *const sioq.FileHeader) ?sioq.KvProfile {
    if ((hdr.flags & sioq.HdrFlags.HAS_KV_PROFILE) == 0) return null;
    var p: sioq.KvProfile = undefined;
    @memcpy(std.mem.asBytes(&p), hdr.reserved[0..16]);
    if (!p.isValid()) return null;
    return p;
}

fn rotWideWidth(k: u32) u32 {
    var w: u32 = 4096;
    while (w > 128 and (w > k or (k % w) != 0)) : (w >>= 1) {}
    return w;
}

fn fillSplitMixSigns(seed: u64, out: []i8) void {
    var z: u64 = seed;
    for (out) |*dst| {
        z = z +% 0x9E3779B97F4A7C15;
        var x: u64 = z;
        x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
        x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
        x = x ^ (x >> 31);
        dst.* = if ((x & 1) != 0) -1 else 1;
    }
}

/// Fast check whether `dir` contains a valid v0.6..v0.9 `SIOQ0001` container (`model-00000.sioq`).
pub fn hasContainer(dir: []const u8) bool {
    var path_buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-00000.sioq", .{dir}) catch return false;
    path_buf[s.len] = 0;
    const fd = platform.c.open(path_buf[0..s.len :0].ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return false;
    defer _ = platform.c.close(fd);
    var hdr_bytes: [@sizeOf(sioq.FileHeader)]u8 = undefined;
    var got: usize = 0;
    while (got < hdr_bytes.len) {
        const n = platform.c.pread(fd, (&hdr_bytes)[got..].ptr, hdr_bytes.len - got, @intCast(got));
        if (n <= 0) return false;
        got += @intCast(n);
    }
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_bytes);
    if (hdr.magic != sioq.MAGIC_V9 or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return false;
    if (hdr.version_major < sioq.VERSION_MAJOR_V6 or hdr.version_major > sioq.VERSION_MAJOR_V9) return false;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return false;
    return hdr.shard_count > 0 and hdr.shard_count <= sioq.MAX_SHARDS;
}

const MappedFile = struct {
    mem: []align(std.heap.page_size_min) u8,
    file_len: usize,
};

fn mapShardRWPrivate(dir: []const u8, idx: u32) !MappedFile {
    var path_buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir, idx }) catch return error.NameTooLong;
    path_buf[s.len] = 0;
    const fd = platform.c.open(path_buf[0..s.len :0].ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.OpenFailed;
    defer _ = platform.c.close(fd);
    const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
    if (end < @sizeOf(sioq.FileHeader)) return error.BadSioq;
    const fsize: usize = @intCast(end);
    const aligned = std.mem.alignForward(usize, fsize, std.heap.pageSize());
    // Metal newBufferWithBytesNoCopy requires PROT_READ|PROT_WRITE + MAP_PRIVATE (COW, never mutates file)
    const mem = try std.posix.mmap(null, aligned, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE }, fd, 0);
    return .{ .mem = mem, .file_len = fsize };
}

fn validateHeader(mem: []const u8, expected_idx: u32) !sioq.FileHeader {
    if (mem.len < @sizeOf(sioq.FileHeader)) return error.BadSioq;
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), mem[0..@sizeOf(sioq.FileHeader)]);
    if (hdr.magic != sioq.MAGIC_V9 or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return error.BadSioq;
    if (hdr.version_major < sioq.VERSION_MAJOR_V6 or hdr.version_major > sioq.VERSION_MAJOR_V9) return error.BadSioq;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    if (hdr.shard_index != expected_idx or hdr.shard_count == 0 or hdr.shard_count > sioq.MAX_SHARDS) return error.BadSioq;
    return hdr;
}

const FwhtArgs = extern struct { rows: u32, k: u32, ldx: u32, pad: u32 = 0 };
const HwideArgs = extern struct { rows: u32, k: u32, ldx: u32, rot_width: u32 };
const MmArgs = extern struct { rows: i32, n: i32, k: i32, ldy: i32, experts: i32, topk: i32, lim: f32, pad: i32 = 0 };
const GxSioqArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    topk: u32,
    heads: u32,
    in_stride: u32,
    out_stride: u32,
    pad0: u32 = 0,
};
const SioqOwnerArgs = extern struct {
    rows: u32,
    topk: u32,
    glu_gx: u32,
    down_gx: u32,
};
const NormRotArgs = extern struct {
    rows: u32,
    width: u32,
    in_stride: u32,
    heads: u32,
    eps: f32,
    pad0: u32 = 0,
};

pub const Context = struct {
    maps: [sioq.MAX_SHARDS]?MappedFile = @splat(null),
    bufs: [sioq.MAX_SHARDS]?mtl.Buffer = @splat(null),
    shard_count: usize = 0,
    mapped_bytes: usize = 0,
    has_damp_kv: bool = false,
    l0_aux_buf: ?mtl.Buffer = null,

    // From glm_hint.metal (Metal 4.1 NAX zero-drain & Wide-FWHT)
    act_rot_h128_i8_tok: mtl.Pipeline,
    act_rot_hwide_i8_tok: mtl.Pipeline,
    hi8_prefill_row: mtl.Pipeline,
    moe_hi4_glu_row_32: mtl.Pipeline,
    moe_hi4_glu_row_64: mtl.Pipeline,
    moe_hi4_down_row_32: mtl.Pipeline,
    moe_hi4_down_row_64: mtl.Pipeline,
    moe_hsq4_g8_glu_row_32: mtl.Pipeline,
    moe_hsq4_g8_glu_row_64: mtl.Pipeline,
    moe_hsq4_g8_down_row_32: mtl.Pipeline,
    moe_hsq4_g8_down_row_64: mtl.Pipeline,
    moe_hsq4_g16_glu_row_32: mtl.Pipeline,
    moe_hsq4_g16_glu_row_64: mtl.Pipeline,
    moe_hsq4_g16_down_row_32: mtl.Pipeline,
    moe_hsq4_g16_down_row_64: mtl.Pipeline,

    // From glm_ax_sioq.metal (parallel f16 rot, embed, zero-spill decode, batched heads NAX, owner-dedup MoE)
    act_rot_h128_f16: mtl.Pipeline,
    act_rot_hwide_f16: mtl.Pipeline,
    swiglu_rot_hwide_f16: mtl.Pipeline,
    prep_rot: mtl.Pipeline,
    add_norm_rot: mtl.Pipeline,
    moe_add_norm_rot: mtl.Pipeline,
    add_partials: mtl.Pipeline,
    add_norm_h128: mtl.Pipeline,
    add_norm_h128_1pass: mtl.Pipeline,
    moe_normalize_rot: mtl.Pipeline,
    embed_i8: mtl.Pipeline,
    hi8_decode_r: [8]mtl.Pipeline,
    hi8_decode4_r: [2]mtl.Pipeline,
    hi8_decode_gen: mtl.Pipeline,
    hi8_nax_r8: mtl.Pipeline,
    hi4_decode_r: [8]mtl.Pipeline,
    hi4_decode1c_r: [3]mtl.Pipeline,
    hi4_decode4_r: [2]mtl.Pipeline,
    hi4_decode_gen: mtl.Pipeline,
    hi4_nax_r8: mtl.Pipeline,
    nax_min_rows: usize = 6,
    hi4_prefill_row: mtl.Pipeline,
    heads_i8_r: [8]mtl.Pipeline,
    heads_i8_gen: mtl.Pipeline,
    heads_act_i8: mtl.Pipeline,
    heads_i8_prefill: mtl.Pipeline,
    heads_hi4_r: [8]mtl.Pipeline,
    heads_hi4_gen: mtl.Pipeline,
    heads_hi4_prefill: mtl.Pipeline,
    moe_hi4_glu_decode: mtl.Pipeline,
    moe_hi4_down_decode: mtl.Pipeline,
    moe_hi4_glu_r1: mtl.Pipeline,
    moe_hi4_glu_r2: mtl.Pipeline,
    moe_hi4_glu_r3: mtl.Pipeline,
    moe_hi4_glu_r24: mtl.Pipeline,
    moe_hi4_glu_r58: mtl.Pipeline,
    moe_hi4_down_r1: mtl.Pipeline,
    moe_hi4_down_r2: mtl.Pipeline,
    moe_hi4_down_r3: mtl.Pipeline,
    moe_hi4_down_r24: mtl.Pipeline,
    moe_hi4_down_r58: mtl.Pipeline,
    build_owners: mtl.Pipeline,
    moe_hi4_glu_indirect: mtl.Pipeline,
    moe_hi4_down_indirect: mtl.Pipeline,

    // SiOQ v0.9.3 HSQ4-Unif-G8 & HSQ4-Gauss-G16 decode, NAX prefill, batched heads & MoE pipelines
    hsq4_g8_decode_r: [8]mtl.Pipeline,
    hsq4_g8_decode_gen: mtl.Pipeline,
    hsq4_g16_decode_r: [8]mtl.Pipeline,
    hsq4_g16_decode_gen: mtl.Pipeline,
    hsq4_g8_prefill_row: mtl.Pipeline,
    hsq4_g16_prefill_row: mtl.Pipeline,
    heads_hsq4_g8_gen: mtl.Pipeline,
    heads_hsq4_g16_gen: mtl.Pipeline,
    heads_hsq4_g8_prefill: mtl.Pipeline,
    heads_hsq4_g16_prefill: mtl.Pipeline,
    moe_hsq4_g8_glu_r1: mtl.Pipeline,
    moe_hsq4_g8_glu_decode: mtl.Pipeline,
    moe_hsq4_g8_down_r1: mtl.Pipeline,
    moe_hsq4_g8_down_decode: mtl.Pipeline,
    moe_hsq4_g16_glu_r1: mtl.Pipeline,
    moe_hsq4_g16_glu_decode: mtl.Pipeline,
    moe_hsq4_g16_down_r1: mtl.Pipeline,
    moe_hsq4_g16_down_decode: mtl.Pipeline,
    moe_hsq4_g16_dynamoe_glu: mtl.Pipeline,
    moe_hsq4_g16_dynamoe_down: mtl.Pipeline,
    dynamoe: ?*MetalDynaMoe = null,

    // Shared scratch buffers (two half Xrot buffers for concurrent shared/indexer overlap + indirect MoE owner table!)
    signs_buf: mtl.Buffer,
    xrot_f32: mtl.Buffer,
    xrot_alt: mtl.Buffer,
    act_i8: mtl.Buffer,
    act_sc: mtl.Buffer,
    owners_ind: mtl.Buffer,
    owners_recs: mtl.Buffer,

    pub fn deinit(self: *Context) void {
        self.act_rot_h128_i8_tok.deinit();
        self.act_rot_hwide_i8_tok.deinit();
        self.hi8_prefill_row.deinit();
        self.moe_hi4_glu_row_32.deinit();
        self.moe_hi4_glu_row_64.deinit();
        self.moe_hi4_down_row_32.deinit();
        self.moe_hi4_down_row_64.deinit();
        self.moe_hsq4_g8_glu_row_32.deinit();
        self.moe_hsq4_g8_glu_row_64.deinit();
        self.moe_hsq4_g8_down_row_32.deinit();
        self.moe_hsq4_g8_down_row_64.deinit();
        self.moe_hsq4_g16_glu_row_32.deinit();
        self.moe_hsq4_g16_glu_row_64.deinit();
        self.moe_hsq4_g16_down_row_32.deinit();
        self.moe_hsq4_g16_down_row_64.deinit();
        self.act_rot_h128_f16.deinit();
        self.act_rot_hwide_f16.deinit();
        self.swiglu_rot_hwide_f16.deinit();
        self.prep_rot.deinit();
        self.add_norm_rot.deinit();
        self.moe_add_norm_rot.deinit();
        self.add_partials.deinit();
        self.add_norm_h128.deinit();
        self.add_norm_h128_1pass.deinit();
        self.moe_normalize_rot.deinit();
        self.embed_i8.deinit();
        for (&self.hi8_decode_r) |*p| p.deinit();
        for (&self.hi8_decode4_r) |*p| p.deinit();
        self.hi8_decode_gen.deinit();
        self.hi8_nax_r8.deinit();
        for (&self.hi4_decode_r) |*p| p.deinit();
        for (&self.hi4_decode1c_r) |*p| p.deinit();
        for (&self.hi4_decode4_r) |*p| p.deinit();
        self.hi4_decode_gen.deinit();
        self.hi4_nax_r8.deinit();
        self.hi4_prefill_row.deinit();
        for (&self.heads_i8_r) |*p| p.deinit();
        self.heads_i8_gen.deinit();
        self.heads_act_i8.deinit();
        self.heads_i8_prefill.deinit();
        for (&self.heads_hi4_r) |*p| p.deinit();
        self.heads_hi4_gen.deinit();
        self.heads_hi4_prefill.deinit();
        self.moe_hi4_glu_decode.deinit();
        self.moe_hi4_down_decode.deinit();
        self.moe_hi4_glu_r1.deinit();
        self.moe_hi4_glu_r2.deinit();
        self.moe_hi4_glu_r3.deinit();
        self.moe_hi4_glu_r24.deinit();
        self.moe_hi4_glu_r58.deinit();
        self.moe_hi4_down_r1.deinit();
        self.moe_hi4_down_r2.deinit();
        self.moe_hi4_down_r3.deinit();
        self.moe_hi4_down_r24.deinit();
        self.moe_hi4_down_r58.deinit();
        self.build_owners.deinit();
        self.moe_hi4_glu_indirect.deinit();
        self.moe_hi4_down_indirect.deinit();
        for (&self.hsq4_g8_decode_r) |*p| p.deinit();
        self.hsq4_g8_decode_gen.deinit();
        for (&self.hsq4_g16_decode_r) |*p| p.deinit();
        self.hsq4_g16_decode_gen.deinit();
        self.hsq4_g8_prefill_row.deinit();
        self.hsq4_g16_prefill_row.deinit();
        self.heads_hsq4_g8_gen.deinit();
        self.heads_hsq4_g16_gen.deinit();
        self.heads_hsq4_g8_prefill.deinit();
        self.heads_hsq4_g16_prefill.deinit();
        self.moe_hsq4_g8_glu_r1.deinit();
        self.moe_hsq4_g8_glu_decode.deinit();
        self.moe_hsq4_g8_down_r1.deinit();
        self.moe_hsq4_g8_down_decode.deinit();
        self.moe_hsq4_g16_glu_r1.deinit();
        self.moe_hsq4_g16_glu_decode.deinit();
        self.moe_hsq4_g16_down_r1.deinit();
        self.moe_hsq4_g16_down_decode.deinit();
        self.moe_hsq4_g16_dynamoe_glu.deinit();
        self.moe_hsq4_g16_dynamoe_down.deinit();
        if (self.dynamoe) |dm| dm.deinit();
        if (self.l0_aux_buf) |b| b.deinit();
        self.signs_buf.deinit();
        self.xrot_f32.deinit();
        self.xrot_alt.deinit();
        self.act_i8.deinit();
        self.act_sc.deinit();
        self.owners_ind.deinit();
        self.owners_recs.deinit();
        for (0..self.shard_count) |si| {
            if (self.bufs[si]) |b| b.deinit();
            if (self.maps[si]) |m| std.posix.munmap(m.mem);
        }
    }

    pub fn embed(self: *const Context, e: mtl.ComputeEncoder, E: wts.Linear, ids: mtl.Buffer, resid: mtl.Buffer, n: usize) void {
        e.setPipeline(self.embed_i8);
        e.setBuffer(ids, 0, 0);
        e.setBuffer(E.w, E.w_off, 1);
        e.setBuffer(E.scales, E.s_off, 2);
        e.setBuffer(resid, 0, 3);
        e.setValue(GxSioqArgs{
            .rows = @intCast(n),
            .n = @intCast(E.n),
            .k = @intCast(E.k),
            .topk = 1,
            .heads = 1,
            .in_stride = @intCast(E.k),
            .out_stride = @intCast(E.k),
        }, 4);
        e.dispatchThreads(mtl.Size.of(E.k, n, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn project(self: *const Context, e: mtl.ComputeEncoder, w: wts.Linear, in: mtl.Buffer, in_off: usize, out: mtl.Buffer, out_off: usize, n_rows: usize) void {
        self.projectWithBuf(e, w, in, in_off, out, out_off, n_rows, self.xrot_f32);
    }

    pub fn projectAlt(self: *const Context, e: mtl.ComputeEncoder, w: wts.Linear, in: mtl.Buffer, in_off: usize, out: mtl.Buffer, out_off: usize, n_rows: usize) void {
        self.projectWithBuf(e, w, in, in_off, out, out_off, n_rows, self.xrot_alt);
    }

    fn dispatchLinearDecode(self: *const Context, e: mtl.ComputeEncoder, w: wts.Linear, xrot_buf: mtl.Buffer, out: mtl.Buffer, out_off: usize, n_rows: usize) void {
        self.dispatchLinearDecodeStride(e, w, xrot_buf, out, out_off, n_rows, w.n);
    }

    fn dispatchLinearDecodeStride(self: *const Context, e: mtl.ComputeEncoder, w: wts.Linear, xrot_buf: mtl.Buffer, out: mtl.Buffer, out_off: usize, n_rows: usize, out_stride: usize) void {
        const k: u32 = @intCast(w.k);
        const n: u32 = @intCast(w.n);
        const args = GxSioqArgs{
            .rows = @intCast(n_rows),
            .n = n,
            .k = k,
            .topk = 1,
            .heads = 1,
            .in_stride = k,
            .out_stride = @intCast(out_stride),
        };
        const hmode = hsq4Mode(w.group);
        if (w.bits == 4 and hmode != 0) {
            const pipe = if (hmode == 1)
                (if (n_rows >= 1 and n_rows <= 8) self.hsq4_g8_decode_r[n_rows - 1] else self.hsq4_g8_decode_gen)
            else
                (if (n_rows >= 1 and n_rows <= 8) self.hsq4_g16_decode_r[n_rows - 1] else self.hsq4_g16_decode_gen);
            e.setPipeline(pipe);
            e.setBuffer(xrot_buf, 0, 0);
            e.setBuffer(w.w, w.w_off, 1);
            e.setBuffer(w.scales, w.s_off, 2);
            e.setBuffer(w.biases, w.b_off, 3);
            e.setBuffer(out, out_off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(mtl.Size.of((w.n + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        const use_nax = n_rows >= self.nax_min_rows and n_rows <= 8 and (w.k % 64) == 0 and (n_rows >= 7 or w.n >= 6144);
        if (use_nax) {
            if (w.bits == 4) {
                e.setPipeline(self.hi4_nax_r8);
                e.setBuffer(xrot_buf, 0, 0);
                e.setBuffer(w.w, w.w_off, 1);
                e.setBuffer(w.scales, w.s_off, 2);
                e.setBuffer(w.biases, w.b_off, 3);
                e.setBuffer(out, out_off, 4);
                e.setValue(args, 5);
                e.dispatchGroups(mtl.Size.of((w.n + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
            } else {
                e.setPipeline(self.hi8_nax_r8);
                e.setBuffer(xrot_buf, 0, 0);
                e.setBuffer(w.w, w.w_off, 1);
                e.setBuffer(w.scales, w.s_off, 2);
                e.setBuffer(out, out_off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of((w.n + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
            }
            return;
        }
        if (w.bits == 4) {
            if (n_rows >= 1 and n_rows <= 3 and w.n <= 6144) {
                e.setPipeline(self.hi4_decode1c_r[n_rows - 1]);
                e.setBuffer(xrot_buf, 0, 0);
                e.setBuffer(w.w, w.w_off, 1);
                e.setBuffer(w.scales, w.s_off, 2);
                e.setBuffer(w.biases, w.b_off, 3);
                e.setBuffer(out, out_off, 4);
                e.setValue(args, 5);
                e.dispatchGroups(mtl.Size.of((w.n + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(if (n_rows >= 1 and n_rows <= 8) self.hi4_decode_r[n_rows - 1] else self.hi4_decode_gen);
                e.setBuffer(xrot_buf, 0, 0);
                e.setBuffer(w.w, w.w_off, 1);
                e.setBuffer(w.scales, w.s_off, 2);
                e.setBuffer(w.biases, w.b_off, 3);
                e.setBuffer(out, out_off, 4);
                e.setValue(args, 5);
                e.dispatchGroups(mtl.Size.of((w.n + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
            }
        } else if (n_rows <= 2 and w.n >= 32768) {
            // 4 rows/sg (16 cols/TG) for lm_head / lm_head_hi8 at R=1..2: 2x fewer TGs, 4x fewer Xrot reads!
            e.setPipeline(self.hi8_decode4_r[n_rows - 1]);
            e.setBuffer(xrot_buf, 0, 0);
            e.setBuffer(w.w, w.w_off, 1);
            e.setBuffer(w.scales, w.s_off, 2);
            e.setBuffer(out, out_off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of((w.n + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(if (n_rows >= 1 and n_rows <= 8) self.hi8_decode_r[n_rows - 1] else self.hi8_decode_gen);
            e.setBuffer(xrot_buf, 0, 0);
            e.setBuffer(w.w, w.w_off, 1);
            e.setBuffer(w.scales, w.s_off, 2);
            e.setBuffer(out, out_off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of((w.n + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
        }
    }

    /// Split-Vocab lm_head: rotates input ONCE, then runs HI8 core [0..N_hi8) and HI4 tail [N_hi8..V) concurrently!
    pub fn projectSplitHead(
        self: *const Context,
        e: mtl.ComputeEncoder,
        head_hi8: wts.Linear,
        head_hi4: wts.Linear,
        in: mtl.Buffer,
        in_off: usize,
        out: mtl.Buffer,
        out_off: usize,
        n_rows: usize,
    ) void {
        const k: u32 = @intCast(head_hi8.k);
        const rw: u32 = rotWideWidth(k);
        const total_v: usize = head_hi8.n + head_hi4.n;
        if (n_rows <= 16) {
            const tg_t: usize = if (rw >= 4096) 512 else 256;
            e.setPipeline(self.act_rot_hwide_f16);
            e.setBuffer(in, in_off, 0);
            e.setBuffer(self.signs_buf, 0, 1);
            e.setBuffer(self.xrot_f32, 0, 2);
            e.setValue(HwideArgs{ .rows = @intCast(n_rows), .k = k, .ldx = k, .rot_width = rw }, 3);
            e.dispatchGroups(mtl.Size.of(head_hi8.k / rw, n_rows, 1), mtl.Size.of(tg_t, 1, 1));
            e.barrierBuffers(&.{self.xrot_f32});
            self.dispatchLinearDecodeStride(e, head_hi8, self.xrot_f32, out, out_off, n_rows, total_v);
            if (head_hi4.n > 0) {
                self.dispatchLinearDecodeStride(e, head_hi4, self.xrot_f32, out, out_off + head_hi8.n * 2, n_rows, total_v);
            }
            return;
        }
        const chunk_max: usize = ACT_I8_BYTES / head_hi8.k;
        var r0: usize = 0;
        while (r0 < n_rows) {
            const nb: usize = @min(chunk_max, n_rows - r0);
            const cur_in_off = in_off + r0 * head_hi8.k * 2;
            const cur_out_off = out_off + r0 * total_v * 2;
            e.setPipeline(self.act_rot_hwide_i8_tok);
            e.setBuffer(in, cur_in_off, 0);
            e.setBuffer(self.signs_buf, 0, 1);
            e.setBuffer(self.act_i8, 0, 2);
            e.setBuffer(self.act_sc, 0, 3);
            e.setValue(HwideArgs{ .rows = @intCast(nb), .k = k, .ldx = k, .rot_width = rw }, 4);
            e.dispatchGroups(mtl.Size.of(nb, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrierBuffers(&.{ self.act_i8, self.act_sc });

            const T: usize = (nb + 63) / 64;
            const NC8: usize = (head_hi8.n + 63) / 64;
            e.setPipeline(self.hi8_prefill_row);
            e.setBuffer(self.act_i8, 0, 0);
            e.setBuffer(self.act_sc, 0, 1);
            e.setBuffer(head_hi8.w, head_hi8.w_off, 2);
            e.setBuffer(head_hi8.scales, head_hi8.s_off, 3);
            e.setBuffer(out, cur_out_off, 4);
            e.setValue(MmArgs{
                .rows = @intCast(nb),
                .n = @intCast(head_hi8.n),
                .k = @intCast(head_hi8.k),
                .ldy = @intCast(total_v),
                .experts = 1,
                .topk = 1,
                .lim = 0,
            }, 5);
            e.dispatchGroups(mtl.Size.of(T * NC8, 1, 1), mtl.Size.of(128, 1, 1));

            if (head_hi4.n > 0) {
                const NC4: usize = (head_hi4.n + 63) / 64;
                const hm4 = hsq4Mode(head_hi4.group);
                e.setPipeline(switch (hm4) {
                    1 => self.hsq4_g8_prefill_row,
                    2 => self.hsq4_g16_prefill_row,
                    else => self.hi4_prefill_row,
                });
                e.setBuffer(self.act_i8, 0, 0);
                e.setBuffer(self.act_sc, 0, 1);
                e.setBuffer(head_hi4.w, head_hi4.w_off, 2);
                e.setBuffer(head_hi4.scales, head_hi4.s_off, 3);
                e.setBuffer(head_hi4.biases, head_hi4.b_off, 4);
                e.setBuffer(out, cur_out_off + head_hi8.n * 2, 5);
                e.setValue(GxSioqArgs{
                    .rows = @intCast(nb),
                    .n = @intCast(head_hi4.n),
                    .k = @intCast(head_hi4.k),
                    .topk = 1,
                    .heads = 1,
                    .in_stride = @intCast(head_hi4.k),
                    .out_stride = @intCast(total_v),
                }, 6);
                e.dispatchGroups(mtl.Size.of(T * NC4, 1, 1), mtl.Size.of(128, 1, 1));
            }
            r0 += nb;
            if (r0 < n_rows) e.barrier();
        }
    }

    pub fn projectPreRotated(self: *const Context, e: mtl.ComputeEncoder, w: wts.Linear, out: mtl.Buffer, out_off: usize, n_rows: usize) void {
        self.dispatchLinearDecode(e, w, self.xrot_f32, out, out_off, n_rows);
    }

    pub fn projectPreRotatedAlt(self: *const Context, e: mtl.ComputeEncoder, w: wts.Linear, out: mtl.Buffer, out_off: usize, n_rows: usize) void {
        self.dispatchLinearDecode(e, w, self.xrot_alt, out, out_off, n_rows);
    }

    pub fn prepRot(
        self: *const Context,
        e: mtl.ComputeEncoder,
        qa: mtl.Buffer,
        kva_off: usize,
        w_qa: wts.Tensor,
        w_kva: wts.Tensor,
        inv: mtl.Buffer,
        rowtab: mtl.Buffer,
        qr: mtl.Buffer,
        cache_buf: mtl.Buffer,
        cache_off: usize,
        n_rows: usize,
        in_stride: usize,
        eps: f32,
    ) void {
        e.setPipeline(self.prep_rot);
        e.setBuffer(qa, 0, 0);
        e.setBuffer(qa, kva_off, 1);
        e.setBuffer(w_qa.buffer, w_qa.offset, 2);
        e.setBuffer(w_kva.buffer, w_kva.offset, 3);
        e.setBuffer(inv, 0, 4);
        e.setBuffer(rowtab, 0, 5);
        e.setBuffer(self.signs_buf, 0, 6);
        e.setBuffer(qr, 0, 7);
        e.setBuffer(cache_buf, cache_off, 8);
        e.setBuffer(self.xrot_f32, 0, 9);
        e.setValue(NormRotArgs{ .rows = @intCast(n_rows), .width = 2048, .in_stride = @intCast(in_stride), .heads = 0, .eps = eps }, 10);
        e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn addNormRot(
        self: *const Context,
        e: mtl.ComputeEncoder,
        resid: mtl.Buffer,
        y: mtl.Buffer,
        y_off: usize,
        w_norm: wts.Tensor,
        out_x: mtl.Buffer,
        xrot_dst: mtl.Buffer,
        n_rows: usize,
        width: usize,
        eps: f32,
    ) void {
        e.setPipeline(self.add_norm_rot);
        e.setBuffer(resid, 0, 0);
        e.setBuffer(y, y_off, 1);
        e.setBuffer(w_norm.buffer, w_norm.offset, 2);
        e.setBuffer(self.signs_buf, 0, 3);
        e.setBuffer(out_x, 0, 4);
        e.setBuffer(xrot_dst, 0, 5);
        e.setValue(NormRotArgs{ .rows = @intCast(n_rows), .width = @intCast(width), .in_stride = 0, .heads = 0, .eps = eps }, 6);
        e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn moeAddNormRot(
        self: *const Context,
        e: mtl.ComputeEncoder,
        resid: mtl.Buffer,
        ey: mtl.Buffer,
        wts_buf: mtl.Buffer,
        shared: mtl.Buffer,
        w_norm: wts.Tensor,
        out_x: mtl.Buffer,
        xrot_dst: mtl.Buffer,
        n_rows: usize,
        width: usize,
        topk: usize,
        eps: f32,
    ) void {
        e.setPipeline(self.moe_add_norm_rot);
        e.setBuffer(resid, 0, 0);
        e.setBuffer(ey, 0, 1);
        e.setBuffer(wts_buf, 0, 2);
        e.setBuffer(shared, 0, 3);
        e.setBuffer(w_norm.buffer, w_norm.offset, 4);
        e.setBuffer(self.signs_buf, 0, 5);
        e.setBuffer(out_x, 0, 6);
        e.setBuffer(xrot_dst, 0, 7);
        e.setValue(NormRotArgs{ .rows = @intCast(n_rows), .width = @intCast(width), .in_stride = 0, .heads = @intCast(topk), .eps = eps }, 8);
        e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn addPartials(self: *const Context, e: mtl.ComputeEncoder, resid: mtl.Buffer, y: mtl.Buffer, y_off: usize, partials: mtl.Buffer, n_rows: usize) void {
        e.setPipeline(self.add_partials);
        e.setBuffer(resid, 0, 0);
        e.setBuffer(y, y_off, 1);
        e.setBuffer(partials, 0, 2);
        e.dispatchGroups(mtl.Size.of(32, n_rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn addNormH128(self: *const Context, e: mtl.ComputeEncoder, resid: mtl.Buffer, partials: mtl.Buffer, w_norm: wts.Tensor, out_x: mtl.Buffer, xrot_dst: mtl.Buffer, n_rows: usize, eps: f32) void {
        e.setPipeline(self.add_norm_h128);
        e.setBuffer(resid, 0, 0);
        e.setBuffer(partials, 0, 1);
        e.setBuffer(w_norm.buffer, w_norm.offset, 2);
        e.setBuffer(self.signs_buf, 0, 3);
        e.setBuffer(out_x, 0, 4);
        e.setBuffer(xrot_dst, 0, 5);
        e.setValue(NormRotArgs{ .rows = @intCast(n_rows), .width = 6144, .in_stride = 0, .heads = 0, .eps = eps }, 6);
        e.dispatchGroups(mtl.Size.of(48, n_rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn addNormH128OnePass(self: *const Context, e: mtl.ComputeEncoder, resid: mtl.Buffer, y: mtl.Buffer, y_off: usize, w_norm: wts.Tensor, out_x: mtl.Buffer, xrot_dst: mtl.Buffer, n_rows: usize, eps: f32) void {
        e.setPipeline(self.add_norm_h128_1pass);
        e.setBuffer(resid, 0, 0);
        e.setBuffer(y, y_off, 1);
        e.setBuffer(w_norm.buffer, w_norm.offset, 2);
        e.setBuffer(self.signs_buf, 0, 3);
        e.setBuffer(out_x, 0, 4);
        e.setBuffer(xrot_dst, 0, 5);
        e.setValue(NormRotArgs{ .rows = @intCast(n_rows), .width = 6144, .in_stride = 0, .heads = 0, .eps = eps }, 6);
        e.dispatchGroups(mtl.Size.of(1, n_rows, 1), mtl.Size.of(768, 1, 1));
    }

    pub fn moeNormalizeRot(self: *const Context, e: mtl.ComputeEncoder, resid: mtl.Buffer, partials: mtl.Buffer, w_norm: wts.Tensor, out_x: mtl.Buffer, xrot_dst: mtl.Buffer, n_rows: usize, eps: f32) void {
        e.setPipeline(self.moe_normalize_rot);
        e.setBuffer(resid, 0, 0);
        e.setBuffer(partials, 0, 1);
        e.setBuffer(w_norm.buffer, w_norm.offset, 2);
        e.setBuffer(self.signs_buf, 0, 3);
        e.setBuffer(out_x, 0, 4);
        e.setBuffer(xrot_dst, 0, 5);
        e.setValue(NormRotArgs{ .rows = @intCast(n_rows), .width = 6144, .in_stride = 0, .heads = 0, .eps = eps }, 6);
        e.dispatchGroups(mtl.Size.of(3, n_rows, 1), mtl.Size.of(256, 1, 1));
    }

    fn projectWithBuf(self: *const Context, e: mtl.ComputeEncoder, w: wts.Linear, in: mtl.Buffer, in_off: usize, out: mtl.Buffer, out_off: usize, n_rows: usize, xrot_buf: mtl.Buffer) void {
        const k: u32 = @intCast(w.k);
        const rw: u32 = if (isHwideGroup(w.group)) rotWideWidth(k) else 128;

        if (n_rows <= 16) {
            if (rw == 128) {
                e.setPipeline(self.act_rot_h128_f16);
                e.setBuffer(in, in_off, 0);
                e.setBuffer(self.signs_buf, 0, 1);
                e.setBuffer(xrot_buf, 0, 2);
                e.setValue(HwideArgs{ .rows = @intCast(n_rows), .k = k, .ldx = k, .rot_width = 128 }, 3);
                e.dispatchGroups(mtl.Size.of(w.k / 128, n_rows, 1), mtl.Size.of(32, 1, 1));
            } else {
                const tg_t: usize = if (rw >= 4096) 512 else 256;
                e.setPipeline(self.act_rot_hwide_f16);
                e.setBuffer(in, in_off, 0);
                e.setBuffer(self.signs_buf, 0, 1);
                e.setBuffer(xrot_buf, 0, 2);
                e.setValue(HwideArgs{ .rows = @intCast(n_rows), .k = k, .ldx = k, .rot_width = rw }, 3);
                e.dispatchGroups(mtl.Size.of(w.k / rw, n_rows, 1), mtl.Size.of(tg_t, 1, 1));
            }
            e.barrierBuffers(&.{xrot_buf});
            self.dispatchLinearDecode(e, w, xrot_buf, out, out_off, n_rows);
            return;
        }

        // Prefill chunking if needed (always fits 8192x16384 in 256 MiB ACT_I8_BYTES!)
        const max_chunk: usize = @min(ACT_I8_BYTES / w.k, ACT_SC_BYTES / 4);
        var r0: usize = 0;
        while (r0 < n_rows) {
            const nb: usize = @min(max_chunk, n_rows - r0);
            const cur_in_off = in_off + r0 * w.k * 2;
            const cur_out_off = out_off + r0 * w.n * 2;
            if (rw > 128) {
                e.setPipeline(self.act_rot_hwide_i8_tok);
                e.setBuffer(in, cur_in_off, 0);
                e.setBuffer(self.signs_buf, 0, 1);
                e.setBuffer(self.act_i8, 0, 2);
                e.setBuffer(self.act_sc, 0, 3);
                e.setValue(HwideArgs{ .rows = @intCast(nb), .k = k, .ldx = k, .rot_width = rw }, 4);
                e.dispatchGroups(mtl.Size.of(nb, 1, 1), mtl.Size.of(256, 1, 1));
            } else {
                e.setPipeline(self.act_rot_h128_i8_tok);
                e.setBuffer(in, cur_in_off, 0);
                e.setBuffer(self.signs_buf, 0, 1);
                e.setBuffer(self.act_i8, 0, 2);
                e.setBuffer(self.act_sc, 0, 3);
                e.setValue(FwhtArgs{ .rows = @intCast(nb), .k = k, .ldx = k }, 4);
                e.dispatchGroups(mtl.Size.of(nb, 1, 1), mtl.Size.of(256, 1, 1));
            }
            e.barrierBuffers(&.{ self.act_i8, self.act_sc });

            const T: usize = (nb + 63) / 64;
            const NC: usize = (w.n + 63) / 64;
            if (w.bits == 4) {
                e.setPipeline(switch (hsq4Mode(w.group)) {
                    1 => self.hsq4_g8_prefill_row,
                    2 => self.hsq4_g16_prefill_row,
                    else => self.hi4_prefill_row,
                });
                e.setBuffer(self.act_i8, 0, 0);
                e.setBuffer(self.act_sc, 0, 1);
                e.setBuffer(w.w, w.w_off, 2);
                e.setBuffer(w.scales, w.s_off, 3);
                e.setBuffer(w.biases, w.b_off, 4);
                e.setBuffer(out, cur_out_off, 5);
                e.setValue(GxSioqArgs{
                    .rows = @intCast(nb),
                    .n = @intCast(w.n),
                    .k = @intCast(w.k),
                    .topk = 1,
                    .heads = 1,
                    .in_stride = @intCast(w.k),
                    .out_stride = @intCast(w.n),
                }, 6);
                e.dispatchGroups(mtl.Size.of(T * NC, 1, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(self.hi8_prefill_row);
                e.setBuffer(self.act_i8, 0, 0);
                e.setBuffer(self.act_sc, 0, 1);
                e.setBuffer(w.w, w.w_off, 2);
                e.setBuffer(w.scales, w.s_off, 3);
                e.setBuffer(out, cur_out_off, 4);
                e.setValue(MmArgs{
                    .rows = @intCast(nb),
                    .n = @intCast(w.n),
                    .k = @intCast(w.k),
                    .ldy = @intCast(w.n),
                    .experts = 1,
                    .topk = 1,
                    .lim = 0,
                }, 5);
                e.dispatchGroups(mtl.Size.of(T * NC, 1, 1), mtl.Size.of(128, 1, 1));
            }
            r0 += nb;
            if (r0 < n_rows) e.barrier();
        }
    }

    pub fn heads(
        self: *const Context,
        e: mtl.ComputeEncoder,
        w: wts.Linear,
        in: mtl.Buffer,
        in_stride: usize,
        out: mtl.Buffer,
        out_stride: usize,
        n_rows: usize,
        batch: usize,
    ) void {
        const args = GxSioqArgs{
            .rows = @intCast(n_rows),
            .n = @intCast(w.n),
            .k = @intCast(w.k),
            .topk = 1,
            .heads = @intCast(batch),
            .in_stride = @intCast(in_stride),
            .out_stride = @intCast(out_stride),
        };
        if (n_rows <= 16) {
            if (w.bits == 4) {
                const hmode = hsq4Mode(w.group);
                if (hmode != 0) {
                    e.setPipeline(if (hmode == 1) self.heads_hsq4_g8_gen else self.heads_hsq4_g16_gen);
                    e.setBuffer(in, 0, 0);
                    e.setBuffer(w.w, w.w_off, 1);
                    e.setBuffer(w.scales, w.s_off, 2);
                    e.setBuffer(w.biases, w.b_off, 3);
                    e.setBuffer(out, 0, 4);
                    e.setValue(args, 5);
                    e.dispatchGroups(mtl.Size.of((w.n + 3) / 4, batch, (n_rows + 7) / 8), mtl.Size.of(128, 1, 1));
                    return;
                }
                if (n_rows >= 1 and n_rows <= 8) {
                    e.setPipeline(self.heads_hi4_r[n_rows - 1]);
                    e.setBuffer(in, 0, 0);
                    e.setBuffer(w.w, w.w_off, 1);
                    e.setBuffer(w.scales, w.s_off, 2);
                    e.setBuffer(w.biases, w.b_off, 3);
                    e.setBuffer(out, 0, 4);
                    e.setValue(args, 5);
                    const gx: usize = (w.n + 15) / 16;
                    e.dispatchGroups(mtl.Size.of(gx, batch, 1), mtl.Size.of(128, 1, 1));
                } else {
                    e.setPipeline(self.heads_hi4_gen);
                    e.setBuffer(in, 0, 0);
                    e.setBuffer(w.w, w.w_off, 1);
                    e.setBuffer(w.scales, w.s_off, 2);
                    e.setBuffer(w.biases, w.b_off, 3);
                    e.setBuffer(out, 0, 4);
                    e.setValue(args, 5);
                    e.dispatchGroups(mtl.Size.of((w.n + 3) / 4, batch, (n_rows + 7) / 8), mtl.Size.of(128, 1, 1));
                }
                return;
            }
            if (n_rows >= 1 and n_rows <= 8) {
                e.setPipeline(self.heads_i8_r[n_rows - 1]);
                e.setBuffer(in, 0, 0);
                e.setBuffer(w.w, w.w_off, 1);
                e.setBuffer(w.scales, w.s_off, 2);
                e.setBuffer(out, 0, 3);
                e.setValue(args, 4);
                const gx: usize = if (w.k == 192) (w.n + 15) / 16 else (w.n + 7) / 8;
                e.dispatchGroups(mtl.Size.of(gx, batch, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(self.heads_i8_gen);
                e.setBuffer(in, 0, 0);
                e.setBuffer(w.w, w.w_off, 1);
                e.setBuffer(w.scales, w.s_off, 2);
                e.setBuffer(out, 0, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of((w.n + 3) / 4, batch, (n_rows + 7) / 8), mtl.Size.of(128, 1, 1));
            }
            return;
        }

        // Metal 4.1 NAX batched head prefill (chunked to fit ACT_I8_BYTES if n_rows > 8192)
        const max_chunk: usize = @min(ACT_I8_BYTES / (batch * w.k), ACT_SC_BYTES / (batch * 4));
        var r0: usize = 0;
        while (r0 < n_rows) {
            const nb = @min(max_chunk, n_rows - r0);
            var ca = args;
            ca.rows = @intCast(nb);
            const in_off = r0 * batch * in_stride * 2;
            const out_off = r0 * batch * out_stride * 2;

            e.setPipeline(self.heads_act_i8);
            e.setBuffer(in, in_off, 0);
            e.setBuffer(self.act_i8, 0, 1);
            e.setBuffer(self.act_sc, 0, 2);
            e.setValue(ca, 3);
            e.dispatchGroups(mtl.Size.of(nb, batch, 1), mtl.Size.of(64, 1, 1));
            e.barrier();

            if (w.bits == 4) {
                e.setPipeline(switch (hsq4Mode(w.group)) {
                    1 => self.heads_hsq4_g8_prefill,
                    2 => self.heads_hsq4_g16_prefill,
                    else => self.heads_hi4_prefill,
                });
                e.setBuffer(self.act_i8, 0, 0);
                e.setBuffer(self.act_sc, 0, 1);
                e.setBuffer(w.w, w.w_off, 2);
                e.setBuffer(w.scales, w.s_off, 3);
                e.setBuffer(w.biases, w.b_off, 4);
                e.setBuffer(out, out_off, 5);
                e.setValue(ca, 6);
                e.dispatchGroups(mtl.Size.of((w.n + 63) / 64, (nb + 63) / 64, batch), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(self.heads_i8_prefill);
                e.setBuffer(self.act_i8, 0, 0);
                e.setBuffer(self.act_sc, 0, 1);
                e.setBuffer(w.w, w.w_off, 2);
                e.setBuffer(w.scales, w.s_off, 3);
                e.setBuffer(out, out_off, 4);
                e.setValue(ca, 5);
                e.dispatchGroups(mtl.Size.of((w.n + 63) / 64, (nb + 63) / 64, batch), mtl.Size.of(128, 1, 1));
            }
            r0 += nb;
            if (r0 < n_rows) e.barrier();
        }
    }

    pub fn moeDecode(
        self: *const Context,
        e: mtl.ComputeEncoder,
        moe: wts.Moe,
        x_in: mtl.Buffer,
        pick: mtl.Buffer,
        ea: mtl.Buffer,
        ey: mtl.Buffer,
        n_rows: usize,
        topk: usize,
    ) void {
        self.moeDecodeImpl(e, moe, x_in, pick, ea, ey, null, undefined, undefined, n_rows, topk);
    }

    pub fn actRotH128(self: *const Context, e: mtl.ComputeEncoder, x_in: mtl.Buffer, k: usize, n_rows: usize) void {
        e.setPipeline(self.act_rot_h128_f16);
        e.setBuffer(x_in, 0, 0);
        e.setBuffer(self.signs_buf, 0, 1);
        e.setBuffer(self.xrot_f32, 0, 2);
        e.setValue(HwideArgs{ .rows = @intCast(n_rows), .k = @intCast(k), .ldx = @intCast(k), .rot_width = 128 }, 3);
        e.dispatchGroups(mtl.Size.of(k / 128, n_rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn swigluRotAlt(self: *const Context, e: mtl.ComputeEncoder, gu: mtl.Buffer, sd: wts.Linear, n_rows: usize) void {
        const sk: u32 = @intCast(sd.k);
        const rw: u32 = if (isHwideGroup(sd.group)) rotWideWidth(sk) else 128;
        e.setPipeline(self.swiglu_rot_hwide_f16);
        e.setBuffer(gu, 0, 0);
        e.setBuffer(self.signs_buf, 0, 1);
        e.setBuffer(self.xrot_alt, 0, 2);
        e.setValue(HwideArgs{ .rows = @intCast(n_rows), .k = sk, .ldx = sk, .rot_width = rw }, 3);
        e.dispatchGroups(mtl.Size.of(sd.k / rw, n_rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn moeDecodePreRotatedWithShared(
        self: *const Context,
        e: mtl.ComputeEncoder,
        moe: wts.Moe,
        pick: mtl.Buffer,
        ea: mtl.Buffer,
        ey: mtl.Buffer,
        shared_down: wts.Linear,
        s_shared: mtl.Buffer,
        n_rows: usize,
        topk: usize,
    ) void {
        const slots = n_rows * topk;
        const gate = moe.gate.one;
        const up = moe.up.one;
        const down = moe.down.one;

        // 1. ZERO act_rot launches & ZERO barriers! xrot_f32 (H128 of s.x) and xrot_alt (SwiGLU+HWIDE of s.gate) are ALREADY ready!
        const g_hmode = hsq4Mode(gate.group);
        const dm_layer: ?usize = if (g_hmode == 2 and self.dynamoe != null and self.dynamoe.?.hot_hsq4_p2b)
            self.dynamoe.?.resolveLayer(@intFromPtr(gate.w.id) ^ gate.w_off)
        else
            null;
        if (dm_layer) |li| {
            const dm = self.dynamoe.?;
            if (li == 0) dm.maybeAdaptOnLayer0();
            const map_off = li * dm.n_experts * 4;
            e.setPipeline(self.moe_hsq4_g16_dynamoe_glu);
            e.setBuffer(self.xrot_f32, 0, 0);
            e.setBuffer(pick, 0, 1);
            e.setBuffer(gate.w, gate.w_off, 2);
            e.setBuffer(gate.scales, gate.s_off, 3);
            e.setBuffer(gate.biases, gate.b_off, 4);
            e.setBuffer(up.w, up.w_off, 5);
            e.setBuffer(up.scales, up.s_off, 6);
            e.setBuffer(up.biases, up.b_off, 7);
            e.setBuffer(ea, 0, 8);
            e.setValue(GxSioqArgs{
                .rows = @intCast(n_rows),
                .n = @intCast(gate.n),
                .k = @intCast(gate.k),
                .topk = @intCast(topk),
                .heads = 1,
                .in_stride = @intCast(gate.k),
                .out_stride = @intCast(gate.n),
            }, 9);
            e.setBuffer(dm.buf_hot_map, map_off, 10);
            e.setBuffer(dm.buf_hwg, 0, 11);
            e.setBuffer(dm.buf_hsg, 0, 12);
            e.setBuffer(dm.buf_hwu, 0, 13);
            e.setBuffer(dm.buf_hsu, 0, 14);
            e.setBuffer(dm.buf_hist, map_off, 15);
            e.setBuffer(dm.buf_hit_tot, 0, 16);
            e.dispatchGroups(mtl.Size.of((gate.n + 7) / 8, slots, 1), mtl.Size.of(128, 1, 1));
            self.dispatchLinearDecode(e, shared_down, self.xrot_alt, s_shared, 0, n_rows);
            e.barrierBuffers(&.{ea});

            e.setPipeline(self.act_rot_h128_f16);
            e.setBuffer(ea, 0, 0);
            e.setBuffer(self.signs_buf, 0, 1);
            e.setBuffer(self.xrot_f32, 0, 2);
            e.setValue(HwideArgs{ .rows = @intCast(slots), .k = @intCast(down.k), .ldx = @intCast(down.k), .rot_width = 128 }, 3);
            e.dispatchGroups(mtl.Size.of(down.k / 128, slots, 1), mtl.Size.of(32, 1, 1));
            e.barrierBuffers(&.{self.xrot_f32});

            e.setPipeline(self.moe_hsq4_g16_dynamoe_down);
            e.setBuffer(self.xrot_f32, 0, 0);
            e.setBuffer(pick, 0, 1);
            e.setBuffer(down.w, down.w_off, 2);
            e.setBuffer(down.scales, down.s_off, 3);
            e.setBuffer(down.biases, down.b_off, 4);
            e.setBuffer(ey, 0, 5);
            e.setValue(GxSioqArgs{
                .rows = @intCast(n_rows),
                .n = @intCast(down.n),
                .k = @intCast(down.k),
                .topk = @intCast(topk),
                .heads = 1,
                .in_stride = @intCast(down.k),
                .out_stride = @intCast(down.n),
            }, 6);
            e.setBuffer(dm.buf_hot_map, map_off, 7);
            e.setBuffer(dm.buf_hwd, 0, 8);
            e.setBuffer(dm.buf_hsd, 0, 9);
            e.dispatchGroups(mtl.Size.of((down.n + 7) / 8, slots, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (g_hmode == 1) {
            e.setPipeline(if (n_rows == 1) self.moe_hsq4_g8_glu_r1 else self.moe_hsq4_g8_glu_decode);
        } else if (g_hmode == 2) {
            e.setPipeline(if (n_rows == 1) self.moe_hsq4_g16_glu_r1 else self.moe_hsq4_g16_glu_decode);
        } else if (n_rows == 1) {
            e.setPipeline(self.moe_hi4_glu_r1);
        } else if (n_rows == 2) {
            e.setPipeline(self.moe_hi4_glu_r2);
        } else if (n_rows == 3) {
            e.setPipeline(self.moe_hi4_glu_r3);
        } else if (n_rows <= 4) {
            e.setPipeline(self.moe_hi4_glu_r24);
        } else if (n_rows <= 8) {
            e.setPipeline(self.moe_hi4_glu_r58);
        } else {
            e.setPipeline(self.moe_hi4_glu_decode);
        }
        e.setBuffer(self.xrot_f32, 0, 0);
        e.setBuffer(pick, 0, 1);
        e.setBuffer(gate.w, gate.w_off, 2);
        e.setBuffer(gate.scales, gate.s_off, 3);
        e.setBuffer(gate.biases, gate.b_off, 4);
        e.setBuffer(up.w, up.w_off, 5);
        e.setBuffer(up.scales, up.s_off, 6);
        e.setBuffer(up.biases, up.b_off, 7);
        e.setBuffer(ea, 0, 8);
        e.setValue(GxSioqArgs{
            .rows = @intCast(n_rows),
            .n = @intCast(gate.n),
            .k = @intCast(gate.k),
            .topk = @intCast(topk),
            .heads = 1,
            .in_stride = @intCast(gate.k),
            .out_stride = @intCast(gate.n),
        }, 9);
        e.dispatchGroups(mtl.Size.of((gate.n + 7) / 8, slots, 1), mtl.Size.of(128, 1, 1));
        self.dispatchLinearDecode(e, shared_down, self.xrot_alt, s_shared, 0, n_rows);
        e.barrierBuffers(&.{ea});

        // 2. Parallel H128 rotate ea [slots, moe_inter] -> half4 xrot_f32
        e.setPipeline(self.act_rot_h128_f16);
        e.setBuffer(ea, 0, 0);
        e.setBuffer(self.signs_buf, 0, 1);
        e.setBuffer(self.xrot_f32, 0, 2);
        e.setValue(HwideArgs{ .rows = @intCast(slots), .k = @intCast(down.k), .ldx = @intCast(down.k), .rot_width = 128 }, 3);
        e.dispatchGroups(mtl.Size.of(down.k / 128, slots, 1), mtl.Size.of(32, 1, 1));
        e.barrierBuffers(&.{self.xrot_f32});

        // 3. ZERO-SPILL split HI4_ROW_U4 / HSQ4 Down (fast uint4 16B loads + M=1 Xrot hoist!) -> ey [slots, H]
        const d_hmode = hsq4Mode(down.group);
        if (d_hmode == 1) {
            e.setPipeline(if (n_rows == 1) self.moe_hsq4_g8_down_r1 else self.moe_hsq4_g8_down_decode);
        } else if (d_hmode == 2) {
            e.setPipeline(if (n_rows == 1) self.moe_hsq4_g16_down_r1 else self.moe_hsq4_g16_down_decode);
        } else if (n_rows == 1) {
            e.setPipeline(self.moe_hi4_down_r1);
        } else if (n_rows == 2) {
            e.setPipeline(self.moe_hi4_down_r2);
        } else if (n_rows == 3) {
            e.setPipeline(self.moe_hi4_down_r3);
        } else if (n_rows <= 4) {
            e.setPipeline(self.moe_hi4_down_r24);
        } else if (n_rows <= 8) {
            e.setPipeline(self.moe_hi4_down_r58);
        } else {
            e.setPipeline(self.moe_hi4_down_decode);
        }
        e.setBuffer(self.xrot_f32, 0, 0);
        e.setBuffer(pick, 0, 1);
        e.setBuffer(down.w, down.w_off, 2);
        e.setBuffer(down.scales, down.s_off, 3);
        e.setBuffer(down.biases, down.b_off, 4);
        e.setBuffer(ey, 0, 5);
        e.setValue(GxSioqArgs{
            .rows = @intCast(n_rows),
            .n = @intCast(down.n),
            .k = @intCast(down.k),
            .topk = @intCast(topk),
            .heads = 1,
            .in_stride = @intCast(down.k),
            .out_stride = @intCast(down.n),
        }, 6);
        e.dispatchGroups(mtl.Size.of((down.n + 7) / 8, slots, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn moeDecodeWithShared(
        self: *const Context,
        e: mtl.ComputeEncoder,
        moe: wts.Moe,
        x_in: mtl.Buffer,
        pick: mtl.Buffer,
        ea: mtl.Buffer,
        ey: mtl.Buffer,
        shared_down: wts.Linear,
        s_act: mtl.Buffer,
        s_shared: mtl.Buffer,
        n_rows: usize,
        topk: usize,
    ) void {
        self.moeDecodeImpl(e, moe, x_in, pick, ea, ey, shared_down, s_act, s_shared, n_rows, topk);
    }

    fn moeDecodeImpl(
        self: *const Context,
        e: mtl.ComputeEncoder,
        moe: wts.Moe,
        x_in: mtl.Buffer,
        pick: mtl.Buffer,
        ea: mtl.Buffer,
        ey: mtl.Buffer,
        shared_down_opt: ?wts.Linear,
        s_act: mtl.Buffer,
        s_shared: mtl.Buffer,
        n_rows: usize,
        topk: usize,
    ) void {
        const slots = n_rows * topk;
        const gate = moe.gate.one;
        const up = moe.up.one;
        const down = moe.down.one;

        // 1. ALL CONCURRENT: rotate x_in -> xrot_f32 and rotate s_act -> xrot_alt!
        e.setPipeline(self.act_rot_h128_f16);
        e.setBuffer(x_in, 0, 0);
        e.setBuffer(self.signs_buf, 0, 1);
        e.setBuffer(self.xrot_f32, 0, 2);
        e.setValue(HwideArgs{ .rows = @intCast(n_rows), .k = @intCast(gate.k), .ldx = @intCast(gate.k), .rot_width = 128 }, 3);
        e.dispatchGroups(mtl.Size.of(gate.k / 128, n_rows, 1), mtl.Size.of(32, 1, 1));

        if (shared_down_opt) |sd| {
            const sk: u32 = @intCast(sd.k);
            const rw: u32 = if (isHwideGroup(sd.group)) rotWideWidth(sk) else 128;
            if (rw == 128) {
                e.setPipeline(self.act_rot_h128_f16);
                e.setBuffer(s_act, 0, 0);
                e.setBuffer(self.signs_buf, 0, 1);
                e.setBuffer(self.xrot_alt, 0, 2);
                e.setValue(HwideArgs{ .rows = @intCast(n_rows), .k = sk, .ldx = sk, .rot_width = 128 }, 3);
                e.dispatchGroups(mtl.Size.of(sd.k / 128, n_rows, 1), mtl.Size.of(32, 1, 1));
            } else {
                e.setPipeline(self.act_rot_hwide_f16);
                e.setBuffer(s_act, 0, 0);
                e.setBuffer(self.signs_buf, 0, 1);
                e.setBuffer(self.xrot_alt, 0, 2);
                e.setValue(HwideArgs{ .rows = @intCast(n_rows), .k = sk, .ldx = sk, .rot_width = rw }, 3);
                e.dispatchGroups(mtl.Size.of(sd.k / rw, n_rows, 1), mtl.Size.of(256, 1, 1));
            }
        }

        if (shared_down_opt != null) {
            e.barrierBuffers(&.{ self.xrot_f32, self.xrot_alt });
        } else {
            e.barrierBuffers(&.{self.xrot_f32});
        }

        // 2. CONCURRENT: ZERO-SPILL split HI4_ROW_U4 / HSQ4 GLU (r1=128T 2col, r24/r58=64T 1col!) AND shared_experts.down!
        const g_hmode = hsq4Mode(gate.group);
        const dm_layer: ?usize = if (g_hmode == 2 and self.dynamoe != null and self.dynamoe.?.hot_hsq4_p2b)
            self.dynamoe.?.resolveLayer(@intFromPtr(gate.w.id) ^ gate.w_off)
        else
            null;
        if (dm_layer) |li| {
            const dm = self.dynamoe.?;
            if (li == 0) dm.maybeAdaptOnLayer0();
            const map_off = li * dm.n_experts * 4;
            e.setPipeline(self.moe_hsq4_g16_dynamoe_glu);
            e.setBuffer(self.xrot_f32, 0, 0);
            e.setBuffer(pick, 0, 1);
            e.setBuffer(gate.w, gate.w_off, 2);
            e.setBuffer(gate.scales, gate.s_off, 3);
            e.setBuffer(gate.biases, gate.b_off, 4);
            e.setBuffer(up.w, up.w_off, 5);
            e.setBuffer(up.scales, up.s_off, 6);
            e.setBuffer(up.biases, up.b_off, 7);
            e.setBuffer(ea, 0, 8);
            e.setValue(GxSioqArgs{
                .rows = @intCast(n_rows),
                .n = @intCast(gate.n),
                .k = @intCast(gate.k),
                .topk = @intCast(topk),
                .heads = 1,
                .in_stride = @intCast(gate.k),
                .out_stride = @intCast(gate.n),
            }, 9);
            e.setBuffer(dm.buf_hot_map, map_off, 10);
            e.setBuffer(dm.buf_hwg, 0, 11);
            e.setBuffer(dm.buf_hsg, 0, 12);
            e.setBuffer(dm.buf_hwu, 0, 13);
            e.setBuffer(dm.buf_hsu, 0, 14);
            e.setBuffer(dm.buf_hist, map_off, 15);
            e.setBuffer(dm.buf_hit_tot, 0, 16);
            e.dispatchGroups(mtl.Size.of((gate.n + 7) / 8, slots, 1), mtl.Size.of(128, 1, 1));
            if (shared_down_opt) |sd| {
                self.dispatchLinearDecode(e, sd, self.xrot_alt, s_shared, 0, n_rows);
            }
            e.barrierBuffers(&.{ea});

            e.setPipeline(self.act_rot_h128_f16);
            e.setBuffer(ea, 0, 0);
            e.setBuffer(self.signs_buf, 0, 1);
            e.setBuffer(self.xrot_f32, 0, 2);
            e.setValue(HwideArgs{ .rows = @intCast(slots), .k = @intCast(down.k), .ldx = @intCast(down.k), .rot_width = 128 }, 3);
            e.dispatchGroups(mtl.Size.of(down.k / 128, slots, 1), mtl.Size.of(32, 1, 1));
            e.barrierBuffers(&.{self.xrot_f32});

            e.setPipeline(self.moe_hsq4_g16_dynamoe_down);
            e.setBuffer(self.xrot_f32, 0, 0);
            e.setBuffer(pick, 0, 1);
            e.setBuffer(down.w, down.w_off, 2);
            e.setBuffer(down.scales, down.s_off, 3);
            e.setBuffer(down.biases, down.b_off, 4);
            e.setBuffer(ey, 0, 5);
            e.setValue(GxSioqArgs{
                .rows = @intCast(n_rows),
                .n = @intCast(down.n),
                .k = @intCast(down.k),
                .topk = @intCast(topk),
                .heads = 1,
                .in_stride = @intCast(down.k),
                .out_stride = @intCast(down.n),
            }, 6);
            e.setBuffer(dm.buf_hot_map, map_off, 7);
            e.setBuffer(dm.buf_hwd, 0, 8);
            e.setBuffer(dm.buf_hsd, 0, 9);
            e.dispatchGroups(mtl.Size.of((down.n + 7) / 8, slots, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (g_hmode == 1) {
            e.setPipeline(if (n_rows == 1) self.moe_hsq4_g8_glu_r1 else self.moe_hsq4_g8_glu_decode);
        } else if (g_hmode == 2) {
            e.setPipeline(if (n_rows == 1) self.moe_hsq4_g16_glu_r1 else self.moe_hsq4_g16_glu_decode);
        } else if (n_rows == 1) {
            e.setPipeline(self.moe_hi4_glu_r1);
        } else if (n_rows == 2) {
            e.setPipeline(self.moe_hi4_glu_r2);
        } else if (n_rows == 3) {
            e.setPipeline(self.moe_hi4_glu_r3);
        } else if (n_rows <= 4) {
            e.setPipeline(self.moe_hi4_glu_r24);
        } else if (n_rows <= 8) {
            e.setPipeline(self.moe_hi4_glu_r58);
        } else {
            e.setPipeline(self.moe_hi4_glu_decode);
        }
        e.setBuffer(self.xrot_f32, 0, 0);
        e.setBuffer(pick, 0, 1);
        e.setBuffer(gate.w, gate.w_off, 2);
        e.setBuffer(gate.scales, gate.s_off, 3);
        e.setBuffer(gate.biases, gate.b_off, 4);
        e.setBuffer(up.w, up.w_off, 5);
        e.setBuffer(up.scales, up.s_off, 6);
        e.setBuffer(up.biases, up.b_off, 7);
        e.setBuffer(ea, 0, 8);
        e.setValue(GxSioqArgs{
            .rows = @intCast(n_rows),
            .n = @intCast(gate.n),
            .k = @intCast(gate.k),
            .topk = @intCast(topk),
            .heads = 1,
            .in_stride = @intCast(gate.k),
            .out_stride = @intCast(gate.n),
        }, 9);
        e.dispatchGroups(mtl.Size.of((gate.n + 7) / 8, slots, 1), mtl.Size.of(128, 1, 1));
        if (shared_down_opt) |sd| {
            self.dispatchLinearDecode(e, sd, self.xrot_alt, s_shared, 0, n_rows);
        }
        e.barrierBuffers(&.{ea});

        // 3. Parallel H128 rotate ea [slots, moe_inter] -> half4 xrot_f32
        e.setPipeline(self.act_rot_h128_f16);
        e.setBuffer(ea, 0, 0);
        e.setBuffer(self.signs_buf, 0, 1);
        e.setBuffer(self.xrot_f32, 0, 2);
        e.setValue(HwideArgs{ .rows = @intCast(slots), .k = @intCast(down.k), .ldx = @intCast(down.k), .rot_width = 128 }, 3);
        e.dispatchGroups(mtl.Size.of(down.k / 128, slots, 1), mtl.Size.of(32, 1, 1));
        e.barrierBuffers(&.{self.xrot_f32});

        // 4. ZERO-SPILL split HI4_ROW_U4 / HSQ4 Down -> ey [slots, H]
        const d_hmode = hsq4Mode(down.group);
        if (d_hmode == 1) {
            e.setPipeline(if (n_rows == 1) self.moe_hsq4_g8_down_r1 else self.moe_hsq4_g8_down_decode);
        } else if (d_hmode == 2) {
            e.setPipeline(if (n_rows == 1) self.moe_hsq4_g16_down_r1 else self.moe_hsq4_g16_down_decode);
        } else if (n_rows == 1) {
            e.setPipeline(self.moe_hi4_down_r1);
        } else if (n_rows == 2) {
            e.setPipeline(self.moe_hi4_down_r2);
        } else if (n_rows == 3) {
            e.setPipeline(self.moe_hi4_down_r3);
        } else if (n_rows <= 4) {
            e.setPipeline(self.moe_hi4_down_r24);
        } else if (n_rows <= 8) {
            e.setPipeline(self.moe_hi4_down_r58);
        } else {
            e.setPipeline(self.moe_hi4_down_decode);
        }
        e.setBuffer(self.xrot_f32, 0, 0);
        e.setBuffer(pick, 0, 1);
        e.setBuffer(down.w, down.w_off, 2);
        e.setBuffer(down.scales, down.s_off, 3);
        e.setBuffer(down.biases, down.b_off, 4);
        e.setBuffer(ey, 0, 5);
        e.setValue(GxSioqArgs{
            .rows = @intCast(n_rows),
            .n = @intCast(down.n),
            .k = @intCast(down.k),
            .topk = @intCast(topk),
            .heads = 1,
            .in_stride = @intCast(down.k),
            .out_stride = @intCast(down.n),
        }, 6);
        e.dispatchGroups(mtl.Size.of((down.n + 7) / 8, slots, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn moePrefill(
        self: *const Context,
        e: mtl.ComputeEncoder,
        moe: wts.Moe,
        x_in: mtl.Buffer,
        offsets: mtl.Buffer,
        order: mtl.Buffer,
        ea: mtl.Buffer,
        ey: mtl.Buffer,
        n_rows: usize,
        experts: usize,
        topk: usize,
    ) void {
        const gate = moe.gate.one;
        const up = moe.up.one;
        const down = moe.down.one;
        const slots: u32 = @intCast(n_rows * topk);
        const ex: u32 = @intCast(experts);
        const bm_gu: u32 = if (slots / ex < 200) 32 else 64;
        const bm_dn: u32 = if (slots / ex < 64) 32 else 64;
        const no_limit: f32 = std.math.inf(f32);

        // 1. H128 rotate + per-token INT8 quant of x_in [n_rows, H]
        e.setPipeline(self.act_rot_h128_i8_tok);
        e.setBuffer(x_in, 0, 0);
        e.setBuffer(self.signs_buf, 0, 1);
        e.setBuffer(self.act_i8, 0, 2);
        e.setBuffer(self.act_sc, 0, 3);
        e.setValue(FwhtArgs{ .rows = @intCast(n_rows), .k = @intCast(gate.k), .ldx = @intCast(gate.k) }, 4);
        e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        // 2. Zero-drain NAX HI4_ROW_U4 / HSQ4 gather GLU -> ea [slots, moe_inter]
        {
            const tiles = @min(slots, (slots + bm_gu - 1) / bm_gu + ex - 1);
            const ct_tot: u32 = @intCast((gate.n + 31) / 32);
            const groups = (ct_tot + 31) / 32;
            const g_hmode = hsq4Mode(gate.group);
            e.setPipeline(switch (g_hmode) {
                1 => if (bm_gu == 64) self.moe_hsq4_g8_glu_row_64 else self.moe_hsq4_g8_glu_row_32,
                2 => if (bm_gu == 64) self.moe_hsq4_g16_glu_row_64 else self.moe_hsq4_g16_glu_row_32,
                else => if (bm_gu == 64) self.moe_hi4_glu_row_64 else self.moe_hi4_glu_row_32,
            });
            e.setBuffer(self.act_i8, 0, 0);
            e.setBuffer(self.act_sc, 0, 1);
            e.setBuffer(gate.w, gate.w_off, 2);
            e.setBuffer(gate.scales, gate.s_off, 3);
            e.setBuffer(gate.biases, gate.b_off, 4);
            e.setBuffer(up.w, up.w_off, 5);
            e.setBuffer(up.scales, up.s_off, 6);
            e.setBuffer(up.biases, up.b_off, 7);
            e.setBuffer(ea, 0, 8);
            e.setBuffer(offsets, 0, 9);
            e.setBuffer(order, 0, 10);
            e.setValue(MmArgs{
                .rows = @intCast(slots),
                .n = @intCast(gate.n),
                .k = @intCast(gate.k),
                .ldy = @intCast(gate.n),
                .experts = @intCast(experts),
                .topk = @intCast(topk),
                .lim = no_limit,
            }, 11);
            e.dispatchGroups(mtl.Size.of(groups * 32 * tiles, 1, 1), mtl.Size.of(128, 1, 1));
        }
        e.barrier();

        // 3. H128 rotate + per-token INT8 quant of ea [slots, moe_inter]
        e.setPipeline(self.act_rot_h128_i8_tok);
        e.setBuffer(ea, 0, 0);
        e.setBuffer(self.signs_buf, 0, 1);
        e.setBuffer(self.act_i8, 0, 2);
        e.setBuffer(self.act_sc, 0, 3);
        e.setValue(FwhtArgs{ .rows = slots, .k = @intCast(down.k), .ldx = @intCast(down.k) }, 4);
        e.dispatchGroups(mtl.Size.of(slots, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        // 4. Zero-drain NAX HI4_ROW_U4 / HSQ4 gather + scatter down -> ey [slots, H]
        {
            const tiles = @min(slots, (slots + bm_dn - 1) / bm_dn + ex - 1);
            const ct_tot: u32 = @intCast((down.n + 63) / 64);
            const groups = (ct_tot + 31) / 32;
            const d_hmode = hsq4Mode(down.group);
            e.setPipeline(switch (d_hmode) {
                1 => if (bm_dn == 64) self.moe_hsq4_g8_down_row_64 else self.moe_hsq4_g8_down_row_32,
                2 => if (bm_dn == 64) self.moe_hsq4_g16_down_row_64 else self.moe_hsq4_g16_down_row_32,
                else => if (bm_dn == 64) self.moe_hi4_down_row_64 else self.moe_hi4_down_row_32,
            });
            e.setBuffer(self.act_i8, 0, 0);
            e.setBuffer(self.act_sc, 0, 1);
            e.setBuffer(down.w, down.w_off, 2);
            e.setBuffer(down.scales, down.s_off, 3);
            e.setBuffer(down.biases, down.b_off, 4);
            e.setBuffer(ey, 0, 5);
            e.setBuffer(offsets, 0, 6);
            e.setBuffer(order, 0, 7);
            e.setValue(MmArgs{
                .rows = @intCast(slots),
                .n = @intCast(down.n),
                .k = @intCast(down.k),
                .ldy = @intCast(down.n),
                .experts = @intCast(experts),
                .topk = @intCast(topk),
                .lim = 0,
            }, 8);
            e.dispatchGroups(mtl.Size.of(groups * 32 * tiles, 1, 1), mtl.Size.of(128, 1, 1));
        }
    }
};

const Lookup = struct {
    descs: []const sioq.TensorDesc,
    map: std.StringHashMapUnmanaged(usize),
    maps: []const ?MappedFile,
    bufs: []const ?mtl.Buffer,
    l0_buf: ?mtl.Buffer = null,
    l0_at: usize = 0,

    fn get(self: *const Lookup, name: []const u8) !*const sioq.TensorDesc {
        const idx = self.map.get(name) orelse {
            std.log.err("glm_ax sioq: missing tensor {s}", .{name});
            return error.MissingGlmTensor;
        };
        return &self.descs[idx];
    }

    fn has(self: *const Lookup, name: []const u8) bool {
        return self.map.get(name) != null;
    }

    fn tensor(self: *Lookup, prefix: []const u8, suffix: []const u8, count: usize) !wts.Tensor {
        var buf: [256]u8 = undefined;
        const full = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix });
        const d = try self.get(full);
        if (d.tier == @intFromEnum(sioq.Tier.l0_bf16_top3)) {
            const n: usize = @intCast(d.data_bytes);
            if (n != count) {
                std.log.err("glm_ax sioq: {s} l0_bf16_top3 count {d} != {d}", .{ full, n, count });
                return error.UnexpectedGlmTensor;
            }
            const aux_buf = self.l0_buf orelse return error.UnexpectedGlmTensor;
            const off = self.l0_at;
            self.l0_at = std.mem.alignForward(usize, off + n * 2, 256);
            const mf = self.maps[d.shard_index].?.mem;
            const raw_sm = mf[@intCast(d.data_offset)..@intCast(d.data_offset + d.data_bytes)];
            const exp_stream = mf[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)];
            const dst: [*]u16 = @ptrCast(@alignCast(aux_buf.contents() + off));
            try sioq.l0Bf16Top3Decode(raw_sm, exp_stream, dst[0..n]);
            return .{
                .buffer = aux_buf,
                .offset = off,
                .bytes = n * 2,
                .dtype = .bf16,
                .shape = .{ count, 1, 1, 1, 1 },
                .rank = 1,
            };
        }
        const dt: ck.DType = switch (d.tier) {
            @intFromEnum(sioq.Tier.native_bf16) => .bf16,
            @intFromEnum(sioq.Tier.native_fp32) => .f32,
            else => {
                std.log.err("glm_ax sioq: {s} unexpected native tier {d}", .{ full, d.tier });
                return error.UnexpectedGlmTensor;
            },
        };
        const t = wts.Tensor{
            .buffer = self.bufs[d.shard_index].?,
            .offset = @intCast(d.data_offset),
            .bytes = @intCast(d.data_bytes),
            .dtype = dt,
            .shape = .{ count, 1, 1, 1, 1 },
            .rank = 1,
        };
        if (t.count() != count) {
            std.log.err("glm_ax sioq: {s} count {d} != {d}", .{ full, t.count(), count });
            return error.UnexpectedGlmTensor;
        }
        return t;
    }

    fn linear(self: *const Lookup, prefix: []const u8, suffix: []const u8, stack: usize, n: usize, k: usize) !wts.Linear {
        var buf: [256]u8 = undefined;
        const full = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix });
        const d = try self.get(full);
        if (d.num_experts != stack or d.rows != n or d.cols != k) {
            std.log.err("glm_ax sioq: {s} shape [{d},{d},{d}] != [{d},{d},{d}]", .{ full, d.num_experts, d.rows, d.cols, stack, n, k });
            return error.UnexpectedGlmTensor;
        }
        const sh_buf = self.bufs[d.shard_index].?;
        if (d.tier == @intFromEnum(sioq.Tier.hsq4)) {
            const is_g8 = d.scale_mode == @intFromEnum(sioq.ScaleMode.hsq4_row_u2_g8);
            const is_g16 = d.scale_mode == @intFromEnum(sioq.ScaleMode.hsq4_row_u4_g16);
            if (!is_g8 and !is_g16) return error.UnsupportedGlmQuantization;
            const grp: usize = switch (d.rotation) {
                ROT_NONE => if (is_g8) HSQ4_G8_UNROT_GROUP else HSQ4_G16_UNROT_GROUP,
                ROT_H128 => if (is_g8) HSQ4_G8_H128_GROUP else HSQ4_G16_H128_GROUP,
                ROT_HWIDE => if (is_g8) HSQ4_G8_HWIDE_GROUP else HSQ4_G16_HWIDE_GROUP,
                else => return error.UnsupportedGlmQuantization,
            };
            const sub_off: u64 = if (d.aux_bytes > 0)
                d.aux_offset
            else
                d.scale_offset + @as(u64, stack * n) * 2;
            return .{
                .w = sh_buf,
                .w_off = @intCast(d.data_offset),
                .scales = sh_buf,
                .s_off = @intCast(d.scale_offset),
                .biases = sh_buf,
                .b_off = @intCast(sub_off),
                .n = n,
                .k = k,
                .group = grp,
                .bits = 4,
            };
        }
        if (d.tier == @intFromEnum(sioq.Tier.hi4)) {
            if (d.scale_mode != @intFromEnum(sioq.ScaleMode.hi4_row_u4)) return error.UnsupportedGlmQuantization;
            const grp: usize = switch (d.rotation) {
                ROT_NONE => INT4_UNROT_GROUP,
                ROT_H128 => HI4_H128_GROUP,
                ROT_HWIDE => HI4_HWIDE_GROUP,
                else => return error.UnsupportedGlmQuantization,
            };
            const sub_off: u64 = if (d.aux_bytes > 0)
                d.aux_offset
            else
                d.scale_offset + @as(u64, stack * n) * 2;
            return .{
                .w = sh_buf,
                .w_off = @intCast(d.data_offset),
                .scales = sh_buf,
                .s_off = @intCast(d.scale_offset),
                .biases = sh_buf,
                .b_off = @intCast(sub_off),
                .n = n,
                .k = k,
                .group = grp,
                .bits = 4,
            };
        }
        if (d.tier == @intFromEnum(sioq.Tier.hi8)) {
            const grp: usize = switch (d.rotation) {
                ROT_NONE => INT8_UNROT_GROUP,
                ROT_H128 => HI8_H128_GROUP,
                ROT_HWIDE => HI8_HWIDE_GROUP,
                else => return error.UnsupportedGlmQuantization,
            };
            return .{
                .w = sh_buf,
                .w_off = @intCast(d.data_offset),
                .scales = sh_buf,
                .s_off = @intCast(d.scale_offset),
                .biases = sh_buf,
                .b_off = @intCast(d.scale_offset),
                .n = n,
                .k = k,
                .group = grp,
                .bits = 8,
            };
        }
        return error.UnsupportedGlmQuantization;
    }
};

fn routerPack(device: mtl.Device, t: wts.Tensor, experts: usize, hidden: usize) !mtl.Buffer {
    if (t.dtype != .bf16 or t.count() != experts * hidden) return error.UnexpectedGlmTensor;
    const buf = try device.buffer(experts * hidden * 2, mtl.ResourceOptions.shared);
    route.pack(t.host(u16), buf.slice(u16, experts * hidden), experts, hidden);
    return buf;
}

fn biasCopyF32(device: mtl.Device, t: wts.Tensor, experts: usize) !mtl.Buffer {
    if (t.count() != experts) return error.UnexpectedGlmTensor;
    const buf = try device.buffer(experts * 4, mtl.ResourceOptions.shared);
    const out = buf.slice(f32, experts);
    switch (t.dtype) {
        .f32 => @memcpy(out, t.host(f32)),
        .bf16 => for (out, t.host(u16)) |*o, h| {
            o.* = @bitCast(@as(u32, h) << 16);
        },
        else => {
            buf.deinit();
            return error.UnexpectedGlmTensor;
        },
    }
    return buf;
}

fn loadLayer(lu: *Lookup, device: mtl.Device, f: *const cfg.Config, p: []const u8, full: bool, moe: bool) !wts.Layer {
    const h: usize = f.hidden;
    var ab: [96]u8 = undefined;
    const a = try std.fmt.bufPrint(&ab, "{s}self_attn", .{p});
    const x_rows: usize = f.q_lora + f.kv_lora + f.rope + if (full) (f.i_dim + wts.iw_rows) else 0;

    var l: wts.Layer = undefined;
    l.input_norm = try lu.tensor(p, "input_layernorm.weight", h);
    l.post_norm = try lu.tensor(p, "post_attention_layernorm.weight", h);
    l.attn = .{
        .x = try lu.linear(a, ".x_proj", 1, x_rows, h),
        .q_b = try lu.linear(a, ".q_b_proj", 1, f.heads * f.qHead(), f.q_lora),
        .embed_q = try lu.linear(a, ".embed_q", f.heads, f.kv_lora, f.nope),
        .unembed = try lu.linear(a, ".unembed_out", f.heads, f.v_dim, f.kv_lora),
        .o = try lu.linear(a, ".o_proj", 1, h, f.heads * f.v_dim),
        .q_norm = try lu.tensor(a, ".q_a_layernorm.weight", f.q_lora),
        .kv_norm = try lu.tensor(a, ".kv_a_layernorm.weight", f.kv_lora),
    };
    if (full) {
        l.attn.indexer = .{
            .wq_b = try lu.linear(a, ".indexer.wq_b", 1, f.i_heads * f.i_dim, f.q_lora),
            .k_norm = try lu.tensor(a, ".indexer.k_norm.weight", f.i_dim),
            .k_bias = try lu.tensor(a, ".indexer.k_norm.bias", f.i_dim),
        };
    }

    var mb: [96]u8 = undefined;
    const m = try std.fmt.bufPrint(&mb, "{s}mlp", .{p});
    if (!moe) {
        l.ffn = .{ .dense = .{
            .gate_up = try lu.linear(m, ".gate_up_proj", 1, 2 * f.dense_inter, h),
            .down = try lu.linear(m, ".down_proj", 1, h, f.dense_inter),
        } };
        return l;
    }

    const e: usize = f.experts;
    const gate_w = try lu.tensor(m, ".gate.weight", e * h);
    const r = try routerPack(device, gate_w, e, h);
    errdefer r.deinit();
    const bias = try biasCopyF32(device, try lu.tensor(m, ".gate.e_score_correction_bias", e), e);
    errdefer bias.deinit();

    l.ffn = .{ .moe = .{
        .router = r,
        .gate_w = gate_w,
        .bias = bias,
        .gate = .{ .one = try lu.linear(m, ".switch_mlp.gate_proj", e, f.moe_inter, h), .experts = e },
        .up = .{ .one = try lu.linear(m, ".switch_mlp.up_proj", e, f.moe_inter, h), .experts = e },
        .down = .{ .one = try lu.linear(m, ".switch_mlp.down_proj", e, h, f.moe_inter), .experts = e },
        .shared = .{
            .gate_up = try lu.linear(m, ".shared_experts.gate_up_proj", 1, 2 * f.moe_inter, h),
            .down = try lu.linear(m, ".shared_experts.down_proj", 1, h, f.moe_inter),
        },
        .pairs = @splat(null),
        .prompt_params = @splat(null),
        .shared_packed = @splat(null),
        .compressed = false,
    } };
    return l;
}

pub const Loaded = struct {
    weights: wts.Weights,
    ctx: Context,
    has_mtp: bool,
};

/// Zero-copy mmap all `model-NNNNN.sioq` shards into Metal buffers, build `Weights` & compile Metal 4.1 NAX pipelines.
pub fn load(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    dir: []const u8,
    f: *const cfg.Config,
    layers: usize,
    want_mtp: bool,
) !Loaded {
    var maps: [sioq.MAX_SHARDS]?MappedFile = @splat(null);
    var bufs: [sioq.MAX_SHARDS]?mtl.Buffer = @splat(null);
    var shard_count: usize = 0;
    var ownership_moved = false;
    errdefer if (!ownership_moved) {
        for (0..shard_count) |si| {
            if (bufs[si]) |b| b.deinit();
            if (maps[si]) |m| std.posix.munmap(m.mem);
        }
    };

    const m0 = try mapShardRWPrivate(dir, 0);
    maps[0] = m0;
    shard_count = 1;
    const hdr0 = try validateHeader(m0.mem, 0);
    if (hdr0.shard_count > sioq.MAX_SHARDS) return error.BadSioq;

    var mapped_bytes: usize = m0.mem.len;
    var si: u32 = 1;
    while (si < hdr0.shard_count) : (si += 1) {
        const ms = try mapShardRWPrivate(dir, si);
        maps[si] = ms;
        shard_count = si + 1;
        _ = try validateHeader(ms.mem, si);
        mapped_bytes += ms.mem.len;
    }

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    for (0..shard_count) |idx| {
        const mf = maps[idx].?;
        bufs[idx] = try device.bufferNoCopy(@ptrCast(mf.mem.ptr), mf.mem.len, opts);
    }

    const raw_ptr: [*]const u8 = m0.mem.ptr + @as(usize, @intCast(hdr0.tensor_table_offset));
    const desc_ptr: [*]const sioq.TensorDesc = @ptrCast(@alignCast(raw_ptr));
    const descs = desc_ptr[0..hdr0.tensor_count];

    var name_map: std.StringHashMapUnmanaged(usize) = .empty;
    defer name_map.deinit(gpa);
    try name_map.ensureTotalCapacity(gpa, @intCast(descs.len));
    var l0_need: usize = 0;
    for (descs, 0..) |*d, i| {
        name_map.putAssumeCapacity(d.nameSlice(), i);
        if (d.tier == @intFromEnum(sioq.Tier.l0_bf16_top3)) {
            l0_need = std.mem.alignForward(usize, l0_need + @as(usize, @intCast(d.data_bytes)) * 2, 256);
        }
    }

    const l0_aux_buf: ?mtl.Buffer = if (l0_need > 0) try device.buffer(l0_need, opts) else null;
    errdefer if (!ownership_moved) if (l0_aux_buf) |b| b.deinit();

    const has_damp_kv = if (headerKvProfile(&hdr0)) |p| sioq.kvProfileHasDamp(p) else false;

    var lu = Lookup{ .descs = descs, .map = name_map, .maps = &maps, .bufs = &bufs, .l0_buf = l0_aux_buf };
    const mtp_l78 = lu.has("model.layers.78.eh_proj");
    const mtp_pref = lu.has("mtp.eh_proj");
    const has_mtp = want_mtp and f.mtp > 0 and (mtp_l78 or mtp_pref);
    const mtp_prefix: []const u8 = if (mtp_l78) "model.layers.78." else "mtp.";

    const h: usize = f.hidden;
    const whole = layers == f.layers;
    const has_split_head = whole and lu.has("lm_head_hi8") and lu.has("lm_head_hi4");
    const split_hi8_n: usize = if (has_split_head) lu.descs[lu.map.get("lm_head_hi8").?].rows else 0;
    var w = wts.Weights{
        .embed = try lu.linear("model.", "embed_tokens", 1, f.vocab, h),
        .head = if (!whole) null else if (has_split_head) try lu.linear("", "lm_head_hi8", 1, split_hi8_n, h) else try lu.linear("", "lm_head", 1, f.vocab, h),
        .head_hi4 = if (has_split_head) try lu.linear("", "lm_head_hi4", 1, f.vocab - split_hi8_n, h) else null,
        .norm = if (whole) try lu.tensor("model.", "norm.weight", h) else null,
        .layers = try gpa.alloc(wts.Layer, layers + @intFromBool(has_mtp)),
        .main = layers,
        .mtp = null,
        .packed_meta = null,
    };
    var made: usize = 0;
    errdefer {
        for (w.layers[0..made]) |l| if (l.ffn == .moe) {
            l.ffn.moe.router.deinit();
            l.ffn.moe.bias.deinit();
        };
        gpa.free(w.layers);
    }

    for (w.layers[0..layers], 0..) |*l, i| {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{i});
        l.* = try loadLayer(&lu, device, f, p, f.full.isSet(i), f.isMoe(@intCast(i)));
        made += 1;
    }
    if (has_mtp) {
        w.layers[layers] = try loadLayer(&lu, device, f, mtp_prefix, true, true);
        made += 1;
        const norm_suffix: []const u8 = if (lu.has("model.layers.78.shared_head.norm.weight"))
            "shared_head.norm.weight"
        else
            "shared_head_norm.weight";
        w.mtp = .{
            .eh = try lu.linear(mtp_prefix, "eh_proj", 1, h, 2 * h),
            .enorm = try lu.tensor(mtp_prefix, "enorm.weight", h),
            .hnorm = try lu.tensor(mtp_prefix, "hnorm.weight", h),
            .norm = try lu.tensor(mtp_prefix, norm_suffix, h),
        };
    }

    // Compile Metal 4.1 NAX pipelines from glm_hint.metal & glm_ax_sioq.metal
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const lib_hint = try mtl.Library.fromSource(device, sources.glm_hint, mtl.CompileOptions.mlx());
    defer lib_hint.deinit();
    const lib_ax = try mtl.Library.fromSource(device, sources.glm_ax_sioq, mtl.CompileOptions.mlx());
    defer lib_ax.deinit();

    const signs_buf = try device.buffer(MAX_K, opts);
    errdefer signs_buf.deinit();
    fillSplitMixSigns(SEED_RIGHT, signs_buf.slice(i8, MAX_K));
    const xrot_f32 = try device.buffer(XROT_F32_BYTES, opts);
    errdefer xrot_f32.deinit();
    const xrot_alt = try device.buffer(XROT_F32_BYTES, opts);
    errdefer xrot_alt.deinit();
    const act_i8 = try device.buffer(ACT_I8_BYTES, opts);
    errdefer act_i8.deinit();
    const act_sc = try device.buffer(ACT_SC_BYTES, opts);
    errdefer act_sc.deinit();
    const owners_ind = try device.buffer(64, opts);
    errdefer owners_ind.deinit();
    const owners_recs = try device.buffer(128 * 40, opts);
    errdefer owners_recs.deinit();

    const ctx = Context{
        .maps = maps,
        .bufs = bufs,
        .shard_count = shard_count,
        .mapped_bytes = mapped_bytes,
        .has_damp_kv = has_damp_kv,
        .l0_aux_buf = l0_aux_buf,
        .act_rot_h128_i8_tok = try mtl.Pipeline.init(device, lib_hint, "k_sioq_act_rot_h128_i8_tok", false),
        .act_rot_hwide_i8_tok = try mtl.Pipeline.init(device, lib_hint, "k_sioq_act_rot_hwide_i8_tok", false),
        .hi8_prefill_row = try mtl.Pipeline.init(device, lib_hint, "k_sioq_hi8_prefill_row", false),
        .moe_hi4_glu_row_32 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hi4_gather_glu_row_32", false),
        .moe_hi4_glu_row_64 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hi4_gather_glu_row_64", false),
        .moe_hi4_down_row_32 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hi4_gather_scatter_row_32", false),
        .moe_hi4_down_row_64 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hi4_gather_scatter_row_64", false),
        .moe_hsq4_g8_glu_row_32 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hsq4_g8_gather_glu_row_32", false),
        .moe_hsq4_g8_glu_row_64 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hsq4_g8_gather_glu_row_64", false),
        .moe_hsq4_g8_down_row_32 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hsq4_g8_gather_scatter_row_32", false),
        .moe_hsq4_g8_down_row_64 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hsq4_g8_gather_scatter_row_64", false),
        .moe_hsq4_g16_glu_row_32 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hsq4_g16_gather_glu_row_32", false),
        .moe_hsq4_g16_glu_row_64 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hsq4_g16_gather_glu_row_64", false),
        .moe_hsq4_g16_down_row_32 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hsq4_g16_gather_scatter_row_32", false),
        .moe_hsq4_g16_down_row_64 = try mtl.Pipeline.init(device, lib_hint, "k_sioq_moe_hsq4_g16_gather_scatter_row_64", false),
        .act_rot_h128_f16 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_act_rot_h128_f16", false),
        .act_rot_hwide_f16 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_act_rot_hwide_f16", false),
        .swiglu_rot_hwide_f16 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_swiglu_rot_hwide_f16", false),
        .prep_rot = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_prep_rot", false),
        .add_norm_rot = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_add_norm_rot", false),
        .moe_add_norm_rot = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_add_norm_rot", false),
        .add_partials = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_add_partials", false),
        .add_norm_h128 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_add_norm_h128", false),
        .add_norm_h128_1pass = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_add_norm_h128_1pass", false),
        .moe_normalize_rot = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_normalize_rot", false),
        .embed_i8 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_embed_i8", false),
        .hi8_decode_r = .{
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode_r1", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode_r2", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode_r3", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode_r4", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode_r5", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode_r6", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode_r7", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode_r8", false),
        },
        .hi8_decode4_r = .{
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode4_r1", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode4_r2", false),
        },
        .hi8_decode_gen = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_decode_gen", false),
        .hi8_nax_r8 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi8_nax_r8", false),
        .hi4_decode_r = .{
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode_r1", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode_r2", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode_r3", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode_r4", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode_r5", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode_r6", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode_r7", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode_r8", false),
        },
        .hi4_decode1c_r = .{
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode1c_r1", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode1c_r2", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode1c_r3", false),
        },
        .hi4_decode4_r = .{
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode4_r1", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode4_r2", false),
        },
        .hi4_decode_gen = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_decode_gen", false),
        .hi4_nax_r8 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_nax_r8", false),
        .nax_min_rows = if (std.c.getenv("GLM_AX_SIOQ_NAX_MIN_R")) |raw| (std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 6) else 6,
        .hi4_prefill_row = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hi4_prefill_row", false),
        .heads_i8_r = .{
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_r1", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_r2", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_r3", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_r4", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_r5", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_r6", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_r7", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_r8", false),
        },
        .heads_i8_gen = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_gen", false),
        .heads_act_i8 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_act_i8", false),
        .heads_i8_prefill = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_i8_prefill", false),
        .heads_hi4_r = .{
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_r1", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_r2", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_r3", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_r4", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_r5", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_r6", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_r7", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_r8", false),
        },
        .heads_hi4_gen = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_gen", false),
        .heads_hi4_prefill = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hi4_prefill", false),
        .moe_hi4_glu_decode = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_glu_decode", false),
        .moe_hi4_down_decode = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_down_decode", false),
        .moe_hi4_glu_r1 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_glu_r1", false),
        .moe_hi4_glu_r2 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_glu_r2", false),
        .moe_hi4_glu_r3 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_glu_r3", false),
        .moe_hi4_glu_r24 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_glu_r24", false),
        .moe_hi4_glu_r58 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_glu_r58", false),
        .moe_hi4_down_r1 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_down_r1", false),
        .moe_hi4_down_r2 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_down_r2", false),
        .moe_hi4_down_r3 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_down_r3", false),
        .moe_hi4_down_r24 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_down_r24", false),
        .moe_hi4_down_r58 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_down_r58", false),
        .build_owners = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_build_owners", false),
        .moe_hi4_glu_indirect = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_glu_indirect", false),
        .moe_hi4_down_indirect = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hi4_down_indirect", false),
        .hsq4_g8_decode_r = .{
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_decode_r1", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_decode_r2", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_decode_r3", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_decode_r4", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_decode_r5", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_decode_r6", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_decode_r7", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_decode_r8", false),
        },
        .hsq4_g8_decode_gen = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_decode_gen", false),
        .hsq4_g16_decode_r = .{
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_decode_r1", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_decode_r2", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_decode_r3", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_decode_r4", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_decode_r5", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_decode_r6", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_decode_r7", false),
            try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_decode_r8", false),
        },
        .hsq4_g16_decode_gen = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_decode_gen", false),
        .hsq4_g8_prefill_row = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g8_prefill_row", false),
        .hsq4_g16_prefill_row = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_hsq4_g16_prefill_row", false),
        .heads_hsq4_g8_gen = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hsq4_g8_gen", false),
        .heads_hsq4_g16_gen = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hsq4_g16_gen", false),
        .heads_hsq4_g8_prefill = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hsq4_g8_prefill", false),
        .heads_hsq4_g16_prefill = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_heads_hsq4_g16_prefill", false),
        .moe_hsq4_g8_glu_r1 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g8_glu_r1", false),
        .moe_hsq4_g8_glu_decode = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g8_glu_decode", false),
        .moe_hsq4_g8_down_r1 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g8_down_r1", false),
        .moe_hsq4_g8_down_decode = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g8_down_decode", false),
        .moe_hsq4_g16_glu_r1 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g16_glu_r1", false),
        .moe_hsq4_g16_glu_decode = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g16_glu_decode", false),
        .moe_hsq4_g16_down_r1 = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g16_down_r1", false),
        .moe_hsq4_g16_down_decode = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g16_down_decode", false),
        .moe_hsq4_g16_dynamoe_glu = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g16_dynamoe_glu_decode", false),
        .moe_hsq4_g16_dynamoe_down = try mtl.Pipeline.init(device, lib_ax, "gx_sioq_moe_hsq4_g16_dynamoe_down_decode", false),
        .dynamoe = MetalDynaMoe.initAuto(gpa, device, dir) catch |err| blk: {
            std.log.warn("glm_ax sioq-dynamoe metal: disabled ({})", .{err});
            break :blk null;
        },
        .signs_buf = signs_buf,
        .xrot_f32 = xrot_f32,
        .xrot_alt = xrot_alt,
        .act_i8 = act_i8,
        .act_sc = act_sc,
        .owners_ind = owners_ind,
        .owners_recs = owners_recs,
    };
    ownership_moved = true;

    std.log.info(
        "glm_ax sioq v0.9.3: zero-copy mmap {d} shards ({d:.2} GiB, {d} tensors, MTP={s}, damp_kv={s}, weights_sha256={x})",
        .{
            shard_count,
            @as(f64, @floatFromInt(mapped_bytes)) / (1024.0 * 1024.0 * 1024.0),
            hdr0.tensor_count,
            if (has_mtp) "on" else "off",
            if (has_damp_kv) "on" else "off",
            hdr0.weights_sha256[0..8],
        },
    );

    return .{ .weights = w, .ctx = ctx, .has_mtp = has_mtp };
}
