//! Zero-copy 16 KiB page-aligned dense weight pack cache (`.eqpc`) for Ergo models.
//!
//! Persists packed Ergo dense Metal buffers (Q8_g64 NAX, Q4_g64 `qk4`, sparse neuron-major Q8,
//! BF16 norms/router/embeddings) at 16 KiB page boundaries and maps them directly via
//! `newBufferWithBytesNoCopy` (zero memcpy, zero safetensors repacking).
//! Routed MoE weights stay in their zero-copy `.sioq` / `.tfq5` shards.
//!
//! Cache path: `${MLX_TF_CACHE_DIR:-$HOME/.cache/tensorfold/pack_cache}/ergo_<hash>.eqpc`
//! Disable with `MLX_TF_NO_CACHE=1`.
const std = @import("std");
const mtl = @import("metal4.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
const st = @import("safetensors.zig");
const tfq5_mod = @import("tfq5.zig");
const sioq_mod = @import("sioq_store.zig");
const sioq7_mod = @import("sioq7_store.zig");

const ModelConfig = cfg_mod.ModelConfig;
const ModelWeights = w_mod.ModelWeights;
const LayerWeights = w_mod.LayerWeights;
const LinearWeight = w_mod.LinearWeight;
const ErgoDenseMode = w_mod.ErgoDenseMode;
const SbDType = w_mod.SbDType;
const BufferRef = mtl.BufferRef;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn getpid() c_int;
extern "c" fn mkdir(path: [*:0]const u8, mode: u16) c_int;
extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn rename(old_path: [*:0]const u8, new_path: [*:0]const u8) c_int;
extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;

const O_RDONLY: c_int = 0;
const O_WRONLY: c_int = 0x0001;
const O_CREAT: c_int = 0x0200;
const O_TRUNC: c_int = 0x0400;
const SEEK_END: c_int = 2;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;
const MAP_PRIVATE: c_int = 2;

pub const page_size: usize = 16384;
const cache_magic: [8]u8 = "EQPC0001".*;
const cache_version: u32 = 1;

const LinearKind = enum(u32) {
    none = 0,
    bf16 = 1,
    q8 = 2,
    qk4 = 3,
    sparse_q8_nm = 4,
    q6 = 5,
};

const RefDesc = extern struct {
    buf_idx: u32 = 0,
    _pad: u32 = 0,
    off: u64 = 0,
};

const LinearDesc = extern struct {
    kind: u32 = 0,
    n: u32 = 0,
    k: u32 = 0,
    _pad: u32 = 0,
    ref0: RefDesc = .{},
    ref1: RefDesc = .{},
};

const BufDesc = extern struct {
    file_off: u64 = 0,
    byte_len: u64 = 0,
};

const ErgoLayerDesc = extern struct {
    is_local: u32 = 0,
    is_moe: u32 = 0,
    attention_norm: RefDesc = .{},
    q_norm: RefDesc = .{},
    k_norm: RefDesc = .{},
    post_attention_norm: RefDesc = .{},
    post_attention_residual_scale: RefDesc = .{},
    ffn_norm: RefDesc = .{},
    post_ffn_norm: RefDesc = .{},
    post_ffn_residual_scale: RefDesc = .{},
    gate_kernel_t: RefDesc = .{},
    router_bias: RefDesc = .{},
    expert_output_norm: RefDesc = .{},
    shared_output_norm: RefDesc = .{},
    wqkv: LinearDesc = .{},
    wo: LinearDesc = .{},
    dense_up: LinearDesc = .{},
    dense_down: LinearDesc = .{},
    shared_up: LinearDesc = .{},
    shared_down: LinearDesc = .{},
};

const FileHeader = extern struct {
    magic: [8]u8 = cache_magic,
    version: u32 = cache_version,
    dense_mode: u32 = 0,
    num_buffers: u32 = 0,
    num_layers: u32 = 0,
    embed_dtype: u32 = 0,
    _pad: u32 = 0,
    config_hash: u64 = 0,
    dense_bytes: u64 = 0,
    embed_codes: RefDesc = .{},
    final_norm: RefDesc = .{},
    lm_head: LinearDesc = .{},
};

fn align16K(n: usize) usize {
    return (n + page_size - 1) & ~(page_size - 1);
}

fn fnvUpdate(h: *u64, bytes: []const u8) void {
    var x = h.*;
    for (bytes) |b| {
        x ^= @as(u64, b);
        x *%= 0x100000001b3;
    }
    h.* = x;
}

pub fn isDisabled() bool {
    const v = getenv("MLX_TF_NO_CACHE") orelse return false;
    const s = std.mem.span(v);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn computeCacheKey(a: std.mem.Allocator, model_dir: []const u8, c: ModelConfig, mode: ErgoDenseMode) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, &cache_magic);
    fnvUpdate(&h, model_dir);
    fnvUpdate(&h, @tagName(mode));
    const mat_envs = [_][*:0]const u8{ "MLX_TF_ERGO_Q_WQKV", "MLX_TF_ERGO_Q_WO", "MLX_TF_ERGO_Q_SHARED", "MLX_TF_ERGO_Q_L00", "MLX_TF_ERGO_Q_LMHEAD" };
    for (mat_envs) |ek| {
        if (getenv(ek)) |ev| {
            fnvUpdate(&h, std.mem.span(ek));
            fnvUpdate(&h, "=");
            fnvUpdate(&h, std.mem.span(ev));
        }
    }
    fnvUpdate(&h, std.mem.asBytes(&c.num_layers));
    fnvUpdate(&h, std.mem.asBytes(&c.hidden_size));
    fnvUpdate(&h, std.mem.asBytes(&c.vocab_size));
    fnvUpdate(&h, std.mem.asBytes(&c.num_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.num_kv_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.head_dim));
    fnvUpdate(&h, std.mem.asBytes(&c.moe_shared_intermediate_size));
    fnvUpdate(&h, std.mem.asBytes(&c.first_dense_intermediate_size));

    if (std.fs.path.join(a, &.{ model_dir, "config.json" })) |p| {
        defer a.free(p);
        if (st.mapFile(a, p)) |raw| {
            defer st.unmapFile(raw);
            fnvUpdate(&h, raw);
        } else |_| {}
    } else |_| {}

    const probes = [_][]const u8{
        "non_moe.sioq",
        "model.safetensors.index.json",
        "model.safetensors",
        "model-00001-of-00008.safetensors",
    };
    for (probes) |name| {
        if (std.fs.path.join(a, &.{ model_dir, name })) |p| {
            defer a.free(p);
            if (a.dupeSentinel(u8, p, 0)) |zp| {
                defer a.free(zp);
                const fd = open(zp.ptr, O_RDONLY);
                if (fd >= 0) {
                    const sz = lseek(fd, 0, SEEK_END);
                    _ = close(fd);
                    fnvUpdate(&h, name);
                    fnvUpdate(&h, std.mem.asBytes(&sz));
                }
            } else |_| {}
        } else |_| {}
    }
    return h;
}

fn cacheFilePath(a: std.mem.Allocator, hash: u64, mode: ErgoDenseMode) ![]u8 {
    var dir_owned: ?[]u8 = null;
    defer if (dir_owned) |d| a.free(d);
    const cache_dir: []const u8 = if (getenv("MLX_TF_CACHE_DIR")) |ev|
        std.mem.span(ev)
    else blk: {
        const home = getenv("HOME") orelse return error.NoHomeDir;
        dir_owned = try std.fmt.allocPrint(a, "{s}/.cache/tensorfold/pack_cache", .{std.mem.span(home)});
        break :blk dir_owned.?;
    };
    return std.fmt.allocPrint(a, "{s}/ergo_{s}_{x:0>16}.eqpc", .{ cache_dir, @tagName(mode), hash });
}

fn makeDirP(a: std.mem.Allocator, path: []const u8) !void {
    var cur: std.ArrayList(u8) = .empty;
    defer cur.deinit(a);
    for (path, 0..) |ch, i| {
        try cur.append(a, ch);
        if (ch == '/' and i > 0) {
            try cur.append(a, 0);
            _ = mkdir(@ptrCast(cur.items.ptr), 0o755);
            cur.items.len -= 1;
        }
    }
    try cur.append(a, 0);
    _ = mkdir(@ptrCast(cur.items.ptr), 0o755);
}

fn writeAllFd(fd: c_int, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const chunk = @min(bytes.len - off, 64 * 1024 * 1024);
        const n = write(fd, bytes.ptr + off, chunk);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

fn refToDesc(bufs: []const mtl.Buffer, ref: BufferRef) ?RefDesc {
    for (bufs, 0..) |b, i| {
        if (b.id == ref.buf_id) {
            return .{ .buf_idx = @intCast(i), .off = @intCast(ref.offset) };
        }
    }
    return null;
}

fn linearToDesc(bufs: []const mtl.Buffer, lw: LinearWeight) ?LinearDesc {
    return switch (lw) {
        .bf16 => |m| .{
            .kind = @backingInt(LinearKind.bf16),
            .n = m.n,
            .k = m.k,
            .ref0 = refToDesc(bufs, m.ref) orelse return null,
        },
        .q8 => |m| .{
            .kind = @backingInt(LinearKind.q8),
            .n = m.n,
            .k = m.k,
            .ref0 = refToDesc(bufs, m.ref) orelse return null,
        },
        .q6 => |m| .{
            .kind = @backingInt(LinearKind.q6),
            .n = m.n,
            .k = m.k,
            .ref0 = refToDesc(bufs, m.ref) orelse return null,
        },
        .qk4 => |m| .{
            .kind = @backingInt(LinearKind.qk4),
            .n = m.n,
            .k = m.k,
            .ref0 = refToDesc(bufs, m.ref) orelse return null,
        },
        .sparse_q8_nm => |m| .{
            .kind = @backingInt(LinearKind.sparse_q8_nm),
            .n = m.n,
            .k = m.k,
            .ref0 = refToDesc(bufs, m.weights) orelse return null,
            .ref1 = refToDesc(bufs, m.scales) orelse return null,
        },
        else => null,
    };
}

fn descToRef(bufs: []const mtl.Buffer, d: RefDesc) !BufferRef {
    if (d.buf_idx >= bufs.len or d.off > bufs[d.buf_idx].len) return error.CacheCorrupt;
    return bufs[d.buf_idx].view(@intCast(d.off));
}

fn descToLinear(bufs: []const mtl.Buffer, d: LinearDesc) !LinearWeight {
    return switch (d.kind) {
        @backingInt(LinearKind.bf16) => .{ .bf16 = .{ .ref = try descToRef(bufs, d.ref0), .n = d.n, .k = d.k } },
        @backingInt(LinearKind.q8) => .{ .q8 = .{ .ref = try descToRef(bufs, d.ref0), .n = d.n, .k = d.k } },
        @backingInt(LinearKind.q6) => .{ .q6 = .{ .ref = try descToRef(bufs, d.ref0), .n = d.n, .k = d.k } },
        @backingInt(LinearKind.qk4) => .{ .qk4 = .{ .ref = try descToRef(bufs, d.ref0), .n = d.n, .k = d.k } },
        @backingInt(LinearKind.sparse_q8_nm) => .{ .sparse_q8_nm = .{
            .weights = try descToRef(bufs, d.ref0),
            .scales = try descToRef(bufs, d.ref1),
            .n = d.n,
            .k = d.k,
        } },
        else => error.CacheCorrupt,
    };
}

/// Attempt instant zero-copy mmap load of packed Ergo dense weights.
/// Attaches routed MoE layers from the already-opened `sq_ptr` / `t5_ptr`.
pub fn tryLoad(
    w: *ModelWeights,
    ctx: *mtl.Context,
    c: ModelConfig,
    model_dir: []const u8,
    mode: ErgoDenseMode,
    t5_ptr: ?*const tfq5_mod.Store,
    sq_ptr: ?*const sioq_mod.Store,
    s7_ptr: ?*const sioq7_mod.Store,
) bool {
    if (isDisabled() or mode == .bf16 or !ctx.has_metal4 or ctx.force_simd) return false;
    const a = w.a;
    const hash = computeCacheKey(a, model_dir, c, mode);
    const override_path = if (getenv("MLX_TF_EQPC_PATH")) |ev| std.mem.span(ev) else null;
    const path = if (override_path) |op|
        (a.dupe(u8, op) catch return false)
    else
        (cacheFilePath(a, hash, mode) catch return false);
    defer a.free(path);
    const zpath = a.dupeSentinel(u8, path, 0) catch return false;
    defer a.free(zpath);

    const fd = open(zpath.ptr, O_RDONLY);
    if (fd < 0) return false;
    const sz_i64 = lseek(fd, 0, SEEK_END);
    if (sz_i64 < @as(i64, @intCast(page_size))) {
        _ = close(fd);
        return false;
    }
    const file_size: usize = @intCast(sz_i64);
    const raw_ptr = mmap(null, file_size, PROT_READ, MAP_SHARED, fd, 0);
    _ = close(fd);
    if (raw_ptr == null or @intFromPtr(raw_ptr) == std.math.maxInt(usize)) return false;

    const base: [*]u8 = @ptrCast(raw_ptr.?);
    const mmap_slice = base[0..file_size];

    const hdr: *const FileHeader = @ptrCast(@alignCast(base));
    if (!std.mem.eql(u8, &hdr.magic, &cache_magic) or
        hdr.version != cache_version or
        hdr.dense_mode != @backingInt(mode) or
        (override_path == null and hdr.config_hash != hash) or
        hdr.num_layers != c.num_layers or
        hdr.num_buffers == 0)
    {
        _ = munmap(@ptrCast(base), file_size);
        return false;
    }

    const buf_descs_off = @sizeOf(FileHeader);
    const buf_descs_bytes = @as(usize, hdr.num_buffers) * @sizeOf(BufDesc);
    const layer_descs_off = buf_descs_off + buf_descs_bytes;
    const layer_descs_bytes = @as(usize, hdr.num_layers) * @sizeOf(ErgoLayerDesc);
    if (layer_descs_off + layer_descs_bytes > file_size) {
        _ = munmap(@ptrCast(base), file_size);
        return false;
    }

    const buf_descs: [*]const BufDesc = @ptrCast(@alignCast(base + buf_descs_off));
    const layer_descs: [*]const ErgoLayerDesc = @ptrCast(@alignCast(base + layer_descs_off));

    w.mmap_backing = mmap_slice;
    const cleanupOnFail = struct {
        fn rollback(mw: *ModelWeights) void {
            for (mw.buffers.items) |b| b.deinit();
            mw.buffers.clearRetainingCapacity();
            if (mw.mmap_backing) |mb| {
                _ = munmap(@ptrCast(mb.ptr), mb.len);
                mw.mmap_backing = null;
            }
        }
    }.rollback;

    for (0..hdr.num_buffers) |bi| {
        const bd = buf_descs[bi];
        const foff: usize = @intCast(bd.file_off);
        const blen: usize = @intCast(bd.byte_len);
        if (foff % page_size != 0 or blen % page_size != 0 or foff > file_size or blen > file_size - foff) {
            cleanupOnFail(w);
            return false;
        }
        const mbuf = ctx.allocBufferNoCopy(base + foff, blen) catch {
            cleanupOnFail(w);
            return false;
        };
        w.buffers.append(a, mbuf) catch {
            mbuf.deinit();
            cleanupOnFail(w);
            return false;
        };
    }

    const bufs = w.buffers.items;
    const e_codes = descToRef(bufs, hdr.embed_codes) catch {
        cleanupOnFail(w);
        return false;
    };
    const e_dt: SbDType = switch (hdr.embed_dtype) {
        0 => .bf16,
        1 => .f16,
        2 => .f32,
        else => {
            cleanupOnFail(w);
            return false;
        },
    };
    w.embed = .{
        .codes = e_codes,
        .scales = e_codes,
        .biases = e_codes,
        .bits = 0,
        .gs = 64,
        .sb_dtype = e_dt,
    };
    w.final_norm = descToRef(bufs, hdr.final_norm) catch {
        cleanupOnFail(w);
        return false;
    };
    w.lm_head = descToLinear(bufs, hdr.lm_head) catch {
        cleanupOnFail(w);
        return false;
    };

    const H = c.hidden_size;
    const E = c.n_routed_experts;
    for (0..c.num_layers) |li| {
        const ld = layer_descs[li];
        const is_local = (ld.is_local != 0);
        const is_moe = (ld.is_moe != 0);
        w.layers[li] = .{
            .kind = .full,
            .is_moe = is_moe,
            .input_norm = undefined,
            .post_attn_norm = undefined,
            .ergo = .{
                .is_local = is_local,
                .is_moe = is_moe,
            },
        };
        const el = &w.layers[li].ergo;
        el.attention_norm = descToRef(bufs, ld.attention_norm) catch {
            cleanupOnFail(w);
            return false;
        };
        el.q_norm = descToRef(bufs, ld.q_norm) catch {
            cleanupOnFail(w);
            return false;
        };
        el.k_norm = descToRef(bufs, ld.k_norm) catch {
            cleanupOnFail(w);
            return false;
        };
        el.post_attention_norm = descToRef(bufs, ld.post_attention_norm) catch {
            cleanupOnFail(w);
            return false;
        };
        el.post_attention_residual_scale = descToRef(bufs, ld.post_attention_residual_scale) catch {
            cleanupOnFail(w);
            return false;
        };
        el.ffn_norm = descToRef(bufs, ld.ffn_norm) catch {
            cleanupOnFail(w);
            return false;
        };
        el.post_ffn_norm = descToRef(bufs, ld.post_ffn_norm) catch {
            cleanupOnFail(w);
            return false;
        };
        el.post_ffn_residual_scale = descToRef(bufs, ld.post_ffn_residual_scale) catch {
            cleanupOnFail(w);
            return false;
        };
        el.wqkv = descToLinear(bufs, ld.wqkv) catch {
            cleanupOnFail(w);
            return false;
        };
        el.wo = descToLinear(bufs, ld.wo) catch {
            cleanupOnFail(w);
            return false;
        };

        if (!is_moe) {
            el.dense_up = descToLinear(bufs, ld.dense_up) catch {
                cleanupOnFail(w);
                return false;
            };
            el.dense_down = descToLinear(bufs, ld.dense_down) catch {
                cleanupOnFail(w);
                return false;
            };
        } else {
            el.gate_kernel_t = descToRef(bufs, ld.gate_kernel_t) catch {
                cleanupOnFail(w);
                return false;
            };
            el.router_bias = descToRef(bufs, ld.router_bias) catch {
                cleanupOnFail(w);
                return false;
            };
            el.expert_output_norm = descToRef(bufs, ld.expert_output_norm) catch {
                cleanupOnFail(w);
                return false;
            };
            el.shared_output_norm = descToRef(bufs, ld.shared_output_norm) catch {
                cleanupOnFail(w);
                return false;
            };
            el.shared_up = descToLinear(bufs, ld.shared_up) catch {
                cleanupOnFail(w);
                return false;
            };
            el.shared_down = descToLinear(bufs, ld.shared_down) catch {
                cleanupOnFail(w);
                return false;
            };

            if (s7_ptr) |s7| {
                if (s7.findMoeLayer(li)) |ml| {
                    if (ml.num_experts != E or ml.hidden_size != H or ml.moe_inter != c.moe_intermediate_size) {
                        cleanupOnFail(w);
                        return false;
                    }
                    el.sioq7_moe = ml;
                }
            }
            if (el.sioq7_moe == null) {
                if (sq_ptr) |sq| {
                    if (sq.findMoeLayer(li)) |ml| {
                        if (ml.has_gate or ml.num_experts != E or ml.hidden_size != H or ml.moe_inter != c.moe_intermediate_size) {
                            cleanupOnFail(w);
                            return false;
                        }
                        el.tfq5_moe = ml;
                    }
                }
            }
            if (el.sioq7_moe == null and el.tfq5_moe == null) {
                if (t5_ptr) |t5| {
                    if (t5.findMoeLayer(li)) |ml| {
                        if (ml.has_gate or ml.num_experts != E or ml.hidden_size != H or ml.moe_inter != c.moe_intermediate_size) {
                            cleanupOnFail(w);
                            return false;
                        }
                        el.tfq5_moe = ml;
                    }
                }
            }
        }
    }

    w.total_bytes += @intCast(hdr.dense_bytes);
    std.debug.print("Ergo dense pack cache HIT: {s} ({d:.2} GiB zero-copy mmap)\n", .{
        path,
        @as(f64, @floatFromInt(file_size)) / (1024.0 * 1024.0 * 1024.0),
    });
    return true;
}

/// Atomically persist packed Ergo dense Metal buffers into a 16 KiB page-aligned `.eqpc` file.
pub fn save(
    a: std.mem.Allocator,
    c: ModelConfig,
    model_dir: []const u8,
    mode: ErgoDenseMode,
    w: *const ModelWeights,
) !void {
    if (isDisabled() or mode == .bf16 or w.mmap_backing != null) return;
    const bufs = w.buffers.items;
    if (bufs.len == 0) return;

    const hash = computeCacheKey(a, model_dir, c, mode);
    const dst_path = try cacheFilePath(a, hash, mode);
    defer a.free(dst_path);

    if (std.fs.path.dirname(dst_path)) |parent| {
        try makeDirP(a, parent);
    }

    const raw_hdr_bytes = @sizeOf(FileHeader) + bufs.len * @sizeOf(BufDesc) + c.num_layers * @sizeOf(ErgoLayerDesc);
    const hdr_aligned = align16K(raw_hdr_bytes);
    const hdr_buf = try a.alloc(u8, hdr_aligned);
    defer a.free(hdr_buf);
    @memset(hdr_buf, 0);

    const hdr: *FileHeader = @ptrCast(@alignCast(hdr_buf.ptr));
    hdr.* = .{
        .magic = cache_magic,
        .version = cache_version,
        .dense_mode = @backingInt(mode),
        .num_buffers = @intCast(bufs.len),
        .num_layers = @intCast(c.num_layers),
        .embed_dtype = @backingInt(w.embed.sb_dtype),
        .config_hash = hash,
        .dense_bytes = 0,
        .embed_codes = refToDesc(bufs, w.embed.codes) orelse return error.CacheUnserializable,
        .final_norm = refToDesc(bufs, w.final_norm) orelse return error.CacheUnserializable,
        .lm_head = linearToDesc(bufs, w.lm_head) orelse return error.CacheUnserializable,
    };

    const buf_descs: [*]BufDesc = @ptrCast(@alignCast(hdr_buf.ptr + @sizeOf(FileHeader)));
    var cur_off: usize = hdr_aligned;
    var total_dense: usize = 0;
    for (bufs, 0..) |b, i| {
        const aligned_len = align16K(b.len);
        buf_descs[i] = .{ .file_off = @intCast(cur_off), .byte_len = @intCast(aligned_len) };
        cur_off += aligned_len;
        total_dense += b.len;
    }
    hdr.dense_bytes = @intCast(total_dense);

    const layer_descs: [*]ErgoLayerDesc = @ptrCast(@alignCast(hdr_buf.ptr + @sizeOf(FileHeader) + bufs.len * @sizeOf(BufDesc)));
    for (0..c.num_layers) |li| {
        const el = w.layers[li].ergo;
        var ld = ErgoLayerDesc{
            .is_local = if (el.is_local) 1 else 0,
            .is_moe = if (el.is_moe) 1 else 0,
            .attention_norm = refToDesc(bufs, el.attention_norm) orelse return error.CacheUnserializable,
            .q_norm = refToDesc(bufs, el.q_norm) orelse return error.CacheUnserializable,
            .k_norm = refToDesc(bufs, el.k_norm) orelse return error.CacheUnserializable,
            .post_attention_norm = refToDesc(bufs, el.post_attention_norm) orelse return error.CacheUnserializable,
            .post_attention_residual_scale = refToDesc(bufs, el.post_attention_residual_scale) orelse return error.CacheUnserializable,
            .ffn_norm = refToDesc(bufs, el.ffn_norm) orelse return error.CacheUnserializable,
            .post_ffn_norm = refToDesc(bufs, el.post_ffn_norm) orelse return error.CacheUnserializable,
            .post_ffn_residual_scale = refToDesc(bufs, el.post_ffn_residual_scale) orelse return error.CacheUnserializable,
            .wqkv = linearToDesc(bufs, el.wqkv) orelse return error.CacheUnserializable,
            .wo = linearToDesc(bufs, el.wo) orelse return error.CacheUnserializable,
        };
        if (!el.is_moe) {
            ld.dense_up = linearToDesc(bufs, el.dense_up) orelse return error.CacheUnserializable;
            ld.dense_down = linearToDesc(bufs, el.dense_down) orelse return error.CacheUnserializable;
        } else {
            ld.gate_kernel_t = refToDesc(bufs, el.gate_kernel_t) orelse return error.CacheUnserializable;
            ld.router_bias = refToDesc(bufs, el.router_bias) orelse return error.CacheUnserializable;
            ld.expert_output_norm = refToDesc(bufs, el.expert_output_norm) orelse return error.CacheUnserializable;
            ld.shared_output_norm = refToDesc(bufs, el.shared_output_norm) orelse return error.CacheUnserializable;
            ld.shared_up = linearToDesc(bufs, el.shared_up) orelse return error.CacheUnserializable;
            ld.shared_down = linearToDesc(bufs, el.shared_down) orelse return error.CacheUnserializable;
        }
        layer_descs[li] = ld;
    }

    const tmp_path = try std.fmt.allocPrint(a, "{s}.tmp.{d}", .{ dst_path, getpid() });
    defer a.free(tmp_path);
    const ztmp = try a.dupeSentinel(u8, tmp_path, 0);
    defer a.free(ztmp);
    const zdst = try a.dupeSentinel(u8, dst_path, 0);
    defer a.free(zdst);

    const fd = open(ztmp.ptr, O_WRONLY | O_CREAT | O_TRUNC, @as(c_uint, 0o644));
    if (fd < 0) return error.CacheOpenFailed;
    errdefer {
        _ = close(fd);
        _ = unlink(ztmp.ptr);
    }

    try writeAllFd(fd, hdr_buf);
    const zero_page = std.mem.zeroes([page_size]u8);
    for (bufs) |b| {
        try writeAllFd(fd, b.ptr[0..b.len]);
        const rem = align16K(b.len) - b.len;
        if (rem > 0) try writeAllFd(fd, zero_page[0..rem]);
    }
    _ = close(fd);

    if (rename(ztmp.ptr, zdst.ptr) != 0) {
        _ = unlink(ztmp.ptr);
        return error.CacheRenameFailed;
    }
    std.debug.print("Ergo dense pack cache SAVED: {s} ({d:.2} GiB)\n", .{
        dst_path,
        @as(f64, @floatFromInt(cur_off)) / (1024.0 * 1024.0 * 1024.0),
    });
}
