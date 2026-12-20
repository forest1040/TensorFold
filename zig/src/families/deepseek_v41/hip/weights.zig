//! DeepSeek-V4.1-Flash-1214 HIP Model Weight Loader (Strix Halo gfx1151 unified GTT).
//!
//! Uses `hipHostMalloc(..., hipHostMallocMapped)` + `hipHostGetDevicePointer` (zero GTT creep,
//! zero `hipHostRegisterMapped` KFD freeze) and applies runtime channel-safe `+64` BF16 pitch
//! padding (`H=5120 -> 5184 BF16 = 10,368 B != 2048 B` multiple) to 5120-wide BF16 matrices
//! (`head.weight`, `gate.weight`, `compressor.{wkv,wgate}`, `indexer.weights_proj`).

const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const dsv41_cfg = @import("../config.zig");
const kern = @import("kernels.zig");

const Runtime = hip.Runtime;
const abi = hip.abi;
const st = core.safetensors;
const tfq6_fmt = core.tfq6_format;
const Config = dsv41_cfg.Config;

/// GPU buffer in Strix Halo's unified GTT pool: either host-mapped (`hipHostMallocMapped`) for
/// small CPU<->GPU staging, or GPU-native (`hipMalloc`, `is_device=true`) for 2 MiB hugepages
/// and full L2/32 MiB MALL caching (700+ GB/s hot, 212-226 GB/s cold, zero CPU snoop penalty!).
pub const MappedBuf = struct {
    r: *const Runtime,
    host: abi.DevicePtr = null,
    dev: u64 = 0,
    len: usize = 0,
    is_device: bool = false,

    pub fn alloc(r: *const Runtime, len: usize) hip.Error!MappedBuf {
        if (len == 0) return .{ .r = r };
        var host_ptr: abi.DevicePtr = null;
        try hip.runtime.check(r.api.hipHostMalloc(&host_ptr, len, abi.host_malloc_mapped));
        errdefer _ = r.api.hipHostFree(host_ptr);
        if (host_ptr == null) return error.Invalid;
        var dev_ptr: abi.DevicePtr = null;
        try hip.runtime.check(r.api.hipHostGetDevicePointer(&dev_ptr, host_ptr, 0));
        if (dev_ptr == null) return error.Invalid;
        return .{
            .r = r,
            .host = host_ptr,
            .dev = @intFromPtr(dev_ptr),
            .len = len,
            .is_device = false,
        };
    }

    pub fn allocDevice(r: *const Runtime, len: usize) hip.Error!MappedBuf {
        if (len == 0) return .{ .r = r, .is_device = true };
        var dev_ptr: abi.DevicePtr = null;
        try hip.runtime.check(r.api.hipMalloc(&dev_ptr, len));
        if (dev_ptr == null) return error.Invalid;
        return .{
            .r = r,
            .host = null,
            .dev = @intFromPtr(dev_ptr),
            .len = len,
            .is_device = true,
        };
    }

    pub fn zeroDevice(self: MappedBuf) hip.Error!void {
        if (self.len == 0) return;
        if (self.is_device) {
            try hip.runtime.check(self.r.api.hipMemset(@ptrFromInt(self.dev), 0, self.len));
        } else {
            @memset(self.bytes(), 0);
        }
    }

    pub fn fromBytes(r: *const Runtime, src: []const u8) hip.Error!MappedBuf {
        var b = try alloc(r, src.len);
        errdefer b.free();
        if (src.len > 0) @memcpy(b.bytes(), src);
        return b;
    }

    pub fn fromBytesDevice(r: *const Runtime, src: []const u8) hip.Error!MappedBuf {
        var b = try allocDevice(r, src.len);
        errdefer b.free();
        if (src.len > 0) {
            try hip.runtime.check(r.api.hipMemcpyHtoD(@ptrFromInt(b.dev), src.ptr, src.len));
        }
        return b;
    }

    /// Uploads a `[N, K]` BF16 matrix with channel-safe row pitch `stride_elems >= K`.
    pub fn fromBf16Padded(r: *const Runtime, src: []const u8, n_rows: u32, k_cols: u32, stride_elems: u32) hip.Error!MappedBuf {
        const expected = @as(usize, n_rows) * k_cols * 2;
        if (src.len != expected or stride_elems < k_cols) return error.Invalid;
        const dst_bytes = @as(usize, n_rows) * stride_elems * 2;
        var b = try alloc(r, dst_bytes);
        errdefer b.free();
        const dst = b.bytes();
        if (stride_elems == k_cols) {
            @memcpy(dst, src);
        } else {
            const row_src = @as(usize, k_cols) * 2;
            const row_dst = @as(usize, stride_elems) * 2;
            for (0..n_rows) |row| {
                const s_off = row * row_src;
                const d_off = row * row_dst;
                @memcpy(dst[d_off .. d_off + row_src], src[s_off .. s_off + row_src]);
                @memset(dst[d_off + row_src .. d_off + row_dst], 0);
            }
        }
        return b;
    }

    /// Uploads a `[N, K]` matrix (1 B/elem for FP8 or 2 B/elem for BF16) with channel-safe row pitch
    /// into GPU-native `hipMalloc` (2 MiB hugepages + full L2/32 MiB MALL caching).
    pub fn fromPaddedDevice(r: *const Runtime, gpa: std.mem.Allocator, src: []const u8, n_rows: u32, k_cols: u32, stride_elems: u32, elem_bytes: usize) !MappedBuf {
        const expected = @as(usize, n_rows) * k_cols * elem_bytes;
        if (src.len != expected or stride_elems < k_cols) return error.Invalid;
        if (stride_elems == k_cols) {
            return fromBytesDevice(r, src);
        }
        const row_src = @as(usize, k_cols) * elem_bytes;
        const row_dst = @as(usize, stride_elems) * elem_bytes;
        const dst_bytes = @as(usize, n_rows) * row_dst;
        var b = try allocDevice(r, dst_bytes);
        errdefer b.free();

        // Stream in <= 64 MiB chunks to avoid doubling peak host RAM on 1.34 GiB lm_head
        const rows_per_chunk: usize = @max(@as(usize, 1), (64 << 20) / row_dst);
        const stage = try gpa.alloc(u8, @min(@as(usize, n_rows), rows_per_chunk) * row_dst);
        defer gpa.free(stage);
        var row0: usize = 0;
        while (row0 < n_rows) {
            const rc = @min(rows_per_chunk, @as(usize, n_rows) - row0);
            for (0..rc) |ri| {
                const s_off = (row0 + ri) * row_src;
                const d_off = ri * row_dst;
                @memcpy(stage[d_off .. d_off + row_src], src[s_off .. s_off + row_src]);
                @memset(stage[d_off + row_src .. d_off + row_dst], 0);
            }
            const dev_dst: abi.DevicePtr = @ptrFromInt(b.dev + row0 * row_dst);
            try hip.runtime.check(r.api.hipMemcpyHtoD(dev_dst, stage.ptr, rc * row_dst));
            row0 += rc;
        }
        return b;
    }

    pub fn bytes(self: MappedBuf) []u8 {
        if (self.len == 0 or self.is_device) return &.{};
        return @as([*]u8, @ptrCast(self.host.?))[0..self.len];
    }

    pub fn slice(self: MappedBuf, comptime T: type) []T {
        const b = self.bytes();
        return @alignCast(std.mem.bytesAsSlice(T, b));
    }

    pub fn free(self: *MappedBuf) void {
        if (self.is_device) {
            if (self.dev != 0) _ = self.r.api.hipFree(@ptrFromInt(self.dev));
        } else if (self.host != null) {
            _ = self.r.api.hipHostFree(self.host);
        }
        self.host = null;
        self.dev = 0;
        self.len = 0;
    }
};

/// Blockwise FP8 (F8_E4M3 + F8_E8M0 32x32) weight pair with channel-safe row stride.
pub const Fp8Weight = struct {
    w: MappedBuf = .{ .r = undefined },
    s: MappedBuf = .{ .r = undefined },
    n: u32 = 0,
    k: u32 = 0,
    stride: u32 = 0,

    pub fn deinit(self: *Fp8Weight) void {
        self.w.free();
        self.s.free();
    }
};

/// Channel-safe BF16 matrix weight (`stride >= k`, avoiding 2048 B LPDDR5X channel multiples).
pub const Bf16Weight = struct {
    buf: MappedBuf = .{ .r = undefined },
    n: u32 = 0,
    k: u32 = 0,
    stride: u32 = 0,

    pub fn deinit(self: *Bf16Weight) void {
        self.buf.free();
    }
};

/// TFQ v6 A8 Hadamard MoE layer weights (`moe_L{00..39}.tffp6`).
pub const Tfq6MoeLayer = struct {
    words: MappedBuf = .{ .r = undefined },
    scales: MappedBuf = .{ .r = undefined },
    su_sv: MappedBuf = .{ .r = undefined },
    metas: MappedBuf = .{ .r = undefined },
    experts: u32 = 0,
    prefers_a8: bool = true,
    total_bytes: usize = 0,

    pub fn deinit(self: *Tfq6MoeLayer) void {
        self.metas.free();
        self.su_sv.free();
        self.scales.free();
        self.words.free();
    }
};

pub const LayerWeights = struct {
    layer_id: u32,
    compress_ratio: u32,
    is_kv_source: bool,
    is_index_source: bool,

    // mHC & Norms
    hc_attn_fn: MappedBuf,
    hc_attn_scale: MappedBuf,
    hc_attn_base: MappedBuf,
    attn_norm: MappedBuf,

    hc_ffn_fn: MappedBuf,
    hc_ffn_scale: MappedBuf,
    hc_ffn_base: MappedBuf,
    ffn_norm: MappedBuf,

    // Attention
    wq_a: Fp8Weight,
    q_norm: MappedBuf,
    wq_b: Fp8Weight,
    wkv: Fp8Weight,
    kv_norm: MappedBuf,
    attn_sink: MappedBuf,
    wo_a: Fp8Weight,
    wo_b: Fp8Weight,

    // Optional KV source compressor & index key projection
    comp_norm: ?MappedBuf = null,
    comp_wkv: ?Bf16Weight = null,
    comp_wgate: ?Bf16Weight = null,
    ix_wk: ?Bf16Weight = null,
    ix_k_norm: ?MappedBuf = null,

    // Optional Index source query & weight projection
    ix_wq_b: ?Fp8Weight = null,
    ix_weights_proj: ?Bf16Weight = null,

    // MoE Router, Shared Expert, and Routed TFQ6 Experts
    gate_w: Bf16Weight,
    gate_bias: MappedBuf,
    shared_w1: Fp8Weight,
    shared_w2: Fp8Weight,
    shared_w3: Fp8Weight,
    routed_tfq6: Tfq6MoeLayer,

    pub fn deinit(self: *LayerWeights) void {
        self.routed_tfq6.deinit();
        self.shared_w3.deinit();
        self.shared_w2.deinit();
        self.shared_w1.deinit();
        self.gate_bias.free();
        self.gate_w.deinit();
        if (self.ix_weights_proj) |*x| x.deinit();
        if (self.ix_wq_b) |*x| x.deinit();
        if (self.ix_k_norm) |*x| x.free();
        if (self.ix_wk) |*x| x.deinit();
        if (self.comp_wgate) |*x| x.deinit();
        if (self.comp_wkv) |*x| x.deinit();
        if (self.comp_norm) |*x| x.free();
        self.wo_b.deinit();
        self.wo_a.deinit();
        self.attn_sink.free();
        self.kv_norm.free();
        self.wkv.deinit();
        self.wq_b.deinit();
        self.q_norm.free();
        self.wq_a.deinit();
        self.ffn_norm.free();
        self.hc_ffn_base.free();
        self.hc_ffn_scale.free();
        self.hc_ffn_fn.free();
        self.attn_norm.free();
        self.hc_attn_base.free();
        self.hc_attn_scale.free();
        self.hc_attn_fn.free();
    }
};

/// Packed 128-expert OCP MXFP4 weights for one DSpark MTP stage (`mtp.{0,1,2}.ffn.experts.*`).
pub const Mxfp4Experts = struct {
    w1_codes: MappedBuf = .{ .r = undefined },
    w1_scales: MappedBuf = .{ .r = undefined },
    w3_codes: MappedBuf = .{ .r = undefined },
    w3_scales: MappedBuf = .{ .r = undefined },
    w2_codes: MappedBuf = .{ .r = undefined },
    w2_scales: MappedBuf = .{ .r = undefined },

    pub fn deinit(self: *Mxfp4Experts) void {
        self.w2_scales.free();
        self.w2_codes.free();
        self.w3_scales.free();
        self.w3_codes.free();
        self.w1_scales.free();
        self.w1_codes.free();
    }
};

pub const DsparkStageWeights = struct {
    hc_attn_fn: MappedBuf,
    hc_attn_scale: MappedBuf,
    hc_attn_base: MappedBuf,
    attn_norm: MappedBuf,
    hc_ffn_fn: MappedBuf,
    hc_ffn_scale: MappedBuf,
    hc_ffn_base: MappedBuf,
    ffn_norm: MappedBuf,
    wq_a: Fp8Weight,
    q_norm: MappedBuf,
    wq_b: Fp8Weight,
    wkv: Fp8Weight,
    kv_norm: MappedBuf,
    attn_sink: MappedBuf,
    wo_a: Fp8Weight,
    wo_b: Fp8Weight,
    gate_w: Bf16Weight,
    gate_bias: MappedBuf,
    shared_w1: Fp8Weight,
    shared_w2: Fp8Weight,
    shared_w3: Fp8Weight,
    experts: Mxfp4Experts,

    pub fn deinit(self: *DsparkStageWeights) void {
        self.experts.deinit();
        self.shared_w3.deinit();
        self.shared_w2.deinit();
        self.shared_w1.deinit();
        self.gate_bias.free();
        self.gate_w.deinit();
        self.wo_b.deinit();
        self.wo_a.deinit();
        self.attn_sink.free();
        self.kv_norm.free();
        self.wkv.deinit();
        self.wq_b.deinit();
        self.q_norm.free();
        self.wq_a.deinit();
        self.ffn_norm.free();
        self.hc_ffn_base.free();
        self.hc_ffn_scale.free();
        self.hc_ffn_fn.free();
        self.attn_norm.free();
        self.hc_attn_base.free();
        self.hc_attn_scale.free();
        self.hc_attn_fn.free();
    }
};

pub const DsparkWeights = struct {
    gpa: std.mem.Allocator,
    main_proj: Fp8Weight,
    main_norm: MappedBuf,
    final_norm: MappedBuf,
    stages: [3]DsparkStageWeights,
    markov_embed: []u16, // host [vocab, 256] BF16 for ultra-fast top-64 Markov chain (< 50 us!)
    markov_head: []u16, // host [vocab, 256] BF16
    total_bytes: usize,

    pub fn deinit(self: *DsparkWeights) void {
        self.gpa.free(self.markov_head);
        self.gpa.free(self.markov_embed);
        for (&self.stages) |*st_w| st_w.deinit();
        self.final_norm.free();
        self.main_norm.free();
        self.main_proj.deinit();
    }
};

pub const ModelWeights = struct {
    gpa: std.mem.Allocator,
    cfg: Config,
    embed: MappedBuf,
    final_norm: MappedBuf,
    head: Bf16Weight,
    layers: []LayerWeights,
    dspark: ?DsparkWeights = null,
    total_nonmoe_bytes: usize,
    total_moe_bytes: usize,

    pub fn deinit(self: *ModelWeights) void {
        if (self.dspark) |*ds| ds.deinit();
        for (self.layers) |*l| l.deinit();
        self.gpa.free(self.layers);
        self.head.deinit();
        self.final_norm.free();
        self.embed.free();
    }
};

const ShardSet = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    files: std.ArrayList(st.File) = .empty,

    fn openNonMoe(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !ShardSet {
        var set: ShardSet = .{ .gpa = gpa, .io = io };
        errdefer set.close();
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var names: std.ArrayList([]u8) = .empty;
        defer {
            for (names.items) |n| gpa.free(n);
            names.deinit(gpa);
        }
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (e.kind != .file and e.kind != .sym_link) continue;
            if (!std.mem.startsWith(u8, e.name, "nonmoe-")) continue;
            if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
            try names.append(gpa, try std.fs.path.join(gpa, &.{ dir, e.name }));
        }
        if (names.items.len == 0) return error.NoNonMoeShards;
        std.mem.sort([]u8, names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        for (names.items) |p| {
            try set.files.append(gpa, try st.File.open(gpa, io, p));
        }
        return set;
    }

    fn close(self: *ShardSet) void {
        for (self.files.items) |*f| f.close(self.io);
        self.files.deinit(self.gpa);
    }

    fn get(self: *const ShardSet, name: []const u8) !st.Tensor {
        for (self.files.items) |*f| {
            if (f.get(name)) |t| return t;
        }
        std.log.err("missing tensor: {s}", .{name});
        return error.MissingTensor;
    }
};

fn loadRaw(r: *const Runtime, set: *const ShardSet, name: []const u8, total_bytes: *usize) !MappedBuf {
    const t = try set.get(name);
    total_bytes.* += t.bytes.len;
    return MappedBuf.fromBytesDevice(r, t.bytes);
}

fn loadBf16(r: *const Runtime, gpa: std.mem.Allocator, set: *const ShardSet, name: []const u8, pad_elems: u32, total_bytes: *usize) !Bf16Weight {
    const t = try set.get(name);
    if (t.rank != 2) return error.BadTensorShape;
    const n: u32 = @intCast(t.shape[0]);
    const k: u32 = @intCast(t.shape[1]);
    const stride = kern.channelSafeStrideBf16(k, pad_elems);
    const buf = try MappedBuf.fromPaddedDevice(r, gpa, t.bytes, n, k, stride, 2);
    total_bytes.* += buf.len;
    return .{ .buf = buf, .n = n, .k = k, .stride = stride };
}

fn loadFp8(r: *const Runtime, gpa: std.mem.Allocator, set: *const ShardSet, prefix: []const u8, total_bytes: *usize) !Fp8Weight {
    const w_name = try std.fmt.allocPrint(gpa, "{s}.weight", .{prefix});
    defer gpa.free(w_name);
    const s_name = try std.fmt.allocPrint(gpa, "{s}.scale", .{prefix});
    defer gpa.free(s_name);
    const tw = try set.get(w_name);
    const ts = try set.get(s_name);
    if (tw.rank != 2) return error.BadTensorShape;
    const n: u32 = @intCast(tw.shape[0]);
    const k: u32 = @intCast(tw.shape[1]);
    const stride = kern.channelSafeStrideFp8(k);
    var wb = try MappedBuf.fromPaddedDevice(r, gpa, tw.bytes, n, k, stride, 1);
    errdefer wb.free();
    const sb = try MappedBuf.fromBytesDevice(r, ts.bytes);
    total_bytes.* += wb.len + sb.len;
    return .{
        .w = wb,
        .s = sb,
        .n = n,
        .k = k,
        .stride = stride,
    };
}

fn readExactAt(io: std.Io, file: std.Io.File, offset: u64, dst: []u8) !void {
    const chunk_max: usize = 64 << 20;
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(chunk_max, dst.len - done);
        const n = try file.readPositionalAll(io, dst[done .. done + want], offset + done);
        if (n != want) return error.UnexpectedEof;
        done += n;
    }
}

fn readFileToDevice(r: *const Runtime, gpa: std.mem.Allocator, io: std.Io, file: std.Io.File, offset: u64, len: usize) !MappedBuf {
    var b = try MappedBuf.allocDevice(r, len);
    errdefer b.free();
    if (len == 0) return b;
    const chunk_max: usize = 64 << 20;
    const stage = try gpa.alloc(u8, @min(chunk_max, len));
    defer gpa.free(stage);
    var done: usize = 0;
    while (done < len) {
        const want = @min(stage.len, len - done);
        const n = try file.readPositionalAll(io, stage[0..want], offset + done);
        if (n != want) return error.UnexpectedEof;
        try hip.runtime.check(r.api.hipMemcpyHtoD(@ptrFromInt(b.dev + done), stage.ptr, want));
        done += want;
    }
    return b;
}

/// Parses `moe_L{layer:02}.tffp6` and streams scales, su_sv, weights directly into GTT `MappedBuf`s.
pub fn loadTfq6MoeLayer(
    r: *const Runtime,
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    layer_id: u32,
    expected_experts: u32,
) !Tfq6MoeLayer {
    const path = try std.fmt.allocPrint(gpa, "{s}/moe_L{d:0>2}.tffp6", .{ dir, layer_id });
    defer gpa.free(path);
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var hdr_bytes: [@sizeOf(tfq6_fmt.Tfp6Header)]u8 = undefined;
    try readExactAt(io, file, 0, &hdr_bytes);
    const hdr = std.mem.bytesToValue(tfq6_fmt.Tfp6Header, &hdr_bytes);
    if (hdr.magic != tfq6_fmt.magic_tfp6 or hdr.version != tfq6_fmt.format_version) {
        return error.InvalidTfq6Shard;
    }

    const meta_bytes_len: usize = @intCast(@as(u64, hdr.num_tensors) * @sizeOf(tfq6_fmt.Tfp6TensorMeta));
    const meta_raw = try gpa.alloc(u8, meta_bytes_len);
    defer gpa.free(meta_raw);
    try readExactAt(io, file, hdr.off_meta, meta_raw);
    const tmetas = std.mem.bytesAsSlice(tfq6_fmt.Tfp6TensorMeta, meta_raw);

    const emetas = try gpa.alloc(tfq6_fmt.ExpertMeta, expected_experts);
    defer gpa.free(emetas);
    for (emetas) |*em| {
        em.* = std.mem.zeroes(tfq6_fmt.ExpertMeta);
        em.gate_su_off = tfq6_fmt.no_vec;
        em.gate_sv_off = tfq6_fmt.no_vec;
        em.up_su_off = tfq6_fmt.no_vec;
        em.up_sv_off = tfq6_fmt.no_vec;
        em.down_su_off = tfq6_fmt.no_vec;
        em.down_sv_off = tfq6_fmt.no_vec;
    }

    for (tmetas) |*tm| {
        const name = tm.nameSlice();
        if (name.len < 6 or name[0] != 'e') continue;
        const dot = std.mem.indexOfScalar(u8, name, '.') orelse continue;
        const eid = std.fmt.parseInt(u32, name[1..dot], 10) catch continue;
        if (eid >= expected_experts) continue;
        const kind = name[dot + 1 ..];
        const em = &emetas[eid];
        if (std.mem.eql(u8, kind, "gate")) {
            em.gate_word_off = tm.word_off;
            em.gate_sc_off = tm.sc_off;
            em.gate_su_off = tm.su_off;
            em.gate_sv_off = tm.sv_off;
            em.gate_rate_x2 = tm.rate_x2;
            if (tm.hasSu()) em.flags |= 1;
            if (tm.hasSv()) em.flags |= 2;
        } else if (std.mem.eql(u8, kind, "up")) {
            em.up_word_off = tm.word_off;
            em.up_sc_off = tm.sc_off;
            em.up_su_off = tm.su_off;
            em.up_sv_off = tm.sv_off;
            em.up_rate_x2 = tm.rate_x2;
            if (tm.hasSu()) em.flags |= 4;
            if (tm.hasSv()) em.flags |= 8;
        } else if (std.mem.eql(u8, kind, "down")) {
            em.down_word_off = tm.word_off;
            em.down_sc_off = tm.sc_off;
            em.down_su_off = tm.su_off;
            em.down_sv_off = tm.sv_off;
            em.down_rate_x2 = tm.rate_x2;
            if (tm.hasSu()) em.flags |= 16;
            if (tm.hasSv()) em.flags |= 32;
        }
    }

    var emetas_buf = try MappedBuf.fromBytesDevice(r, std.mem.sliceAsBytes(emetas));
    errdefer emetas_buf.free();

    const sc_bytes: usize = @intCast(hdr.total_scale_halfs * 2);
    const susv_bytes: usize = @intCast(hdr.off_weights - hdr.off_su_sv);
    const w_bytes: usize = @intCast(hdr.total_weight_words * 4);

    var scales_buf = try readFileToDevice(r, gpa, io, file, hdr.off_scales, sc_bytes);
    errdefer scales_buf.free();

    var susv_buf = try readFileToDevice(r, gpa, io, file, hdr.off_su_sv, susv_bytes);
    errdefer susv_buf.free();

    var words_buf = try readFileToDevice(r, gpa, io, file, hdr.off_weights, w_bytes);
    errdefer words_buf.free();

    return .{
        .words = words_buf,
        .scales = scales_buf,
        .su_sv = susv_buf,
        .metas = emetas_buf,
        .experts = expected_experts,
        .prefers_a8 = (hdr.flags & tfq6_fmt.flag_a8_hadamard) != 0,
        .total_bytes = sc_bytes + susv_bytes + w_bytes + emetas_buf.len,
    };
}

fn loadMxfp4Stack(
    r: *const Runtime,
    aa: std.mem.Allocator,
    set: *const ShardSet,
    stage: u32,
    experts: u32,
    proj: []const u8,
    total_bytes: *usize,
) !struct { codes: MappedBuf, scales: MappedBuf } {
    const t0_w = try set.get(try std.fmt.allocPrint(aa, "mtp.{d}.ffn.experts.0.{s}.weight", .{ stage, proj }));
    const t0_s = try set.get(try std.fmt.allocPrint(aa, "mtp.{d}.ffn.experts.0.{s}.scale", .{ stage, proj }));
    const w_each = t0_w.bytes.len;
    const s_each = t0_s.bytes.len;

    var w_buf = try MappedBuf.allocDevice(r, @as(usize, experts) * w_each);
    errdefer w_buf.free();
    var s_buf = try MappedBuf.allocDevice(r, @as(usize, experts) * s_each);
    errdefer s_buf.free();

    for (0..experts) |e| {
        const tw = try set.get(try std.fmt.allocPrint(aa, "mtp.{d}.ffn.experts.{d}.{s}.weight", .{ stage, e, proj }));
        const ts = try set.get(try std.fmt.allocPrint(aa, "mtp.{d}.ffn.experts.{d}.{s}.scale", .{ stage, e, proj }));
        if (tw.bytes.len != w_each or ts.bytes.len != s_each) return error.BadTensorShape;
        try hip.runtime.check(r.api.hipMemcpyHtoD(@ptrFromInt(w_buf.dev + e * w_each), tw.bytes.ptr, w_each));
        try hip.runtime.check(r.api.hipMemcpyHtoD(@ptrFromInt(s_buf.dev + e * s_each), ts.bytes.ptr, s_each));
    }
    total_bytes.* += w_buf.len + s_buf.len;
    return .{ .codes = w_buf, .scales = s_buf };
}

fn loadDsparkWeights(
    r: *const Runtime,
    gpa: std.mem.Allocator,
    set: *const ShardSet,
    cfg: *const Config,
    pad_bf16: u32,
) !DsparkWeights {
    var ds_bytes: usize = 0;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();

    var main_proj = try loadFp8(r, aa, set, "mtp.0.main_proj", &ds_bytes);
    errdefer main_proj.deinit();
    var main_norm = try loadRaw(r, set, "mtp.0.main_norm.weight", &ds_bytes);
    errdefer main_norm.free();
    var final_norm = try loadRaw(r, set, "mtp.2.norm.weight", &ds_bytes);
    errdefer final_norm.free();

    var stages: [3]DsparkStageWeights = undefined;
    var loaded_stages: usize = 0;
    errdefer for (stages[0..loaded_stages]) |*st_w| st_w.deinit();

    const nm = struct {
        fn f(a: std.mem.Allocator, idx: u32, suf: []const u8) ![]u8 {
            return std.fmt.allocPrint(a, "mtp.{d}.{s}", .{ idx, suf });
        }
    }.f;

    for (0..3) |si| {
        const idx: u32 = @intCast(si);
        var st_arena = std.heap.ArenaAllocator.init(gpa);
        defer st_arena.deinit();
        const sa = st_arena.allocator();

        const w1 = try loadMxfp4Stack(r, sa, set, idx, cfg.dspark_experts, "w1", &ds_bytes);
        const w3 = try loadMxfp4Stack(r, sa, set, idx, cfg.dspark_experts, "w3", &ds_bytes);
        const w2 = try loadMxfp4Stack(r, sa, set, idx, cfg.dspark_experts, "w2", &ds_bytes);

        stages[si] = .{
            .hc_attn_fn = try loadRaw(r, set, try nm(sa, idx, "hc_attn_fn"), &ds_bytes),
            .hc_attn_scale = try loadRaw(r, set, try nm(sa, idx, "hc_attn_scale"), &ds_bytes),
            .hc_attn_base = try loadRaw(r, set, try nm(sa, idx, "hc_attn_base"), &ds_bytes),
            .attn_norm = try loadRaw(r, set, try nm(sa, idx, "attn_norm.weight"), &ds_bytes),
            .hc_ffn_fn = try loadRaw(r, set, try nm(sa, idx, "hc_ffn_fn"), &ds_bytes),
            .hc_ffn_scale = try loadRaw(r, set, try nm(sa, idx, "hc_ffn_scale"), &ds_bytes),
            .hc_ffn_base = try loadRaw(r, set, try nm(sa, idx, "hc_ffn_base"), &ds_bytes),
            .ffn_norm = try loadRaw(r, set, try nm(sa, idx, "ffn_norm.weight"), &ds_bytes),
            .wq_a = try loadFp8(r, sa, set, try nm(sa, idx, "attn.wq_a"), &ds_bytes),
            .q_norm = try loadRaw(r, set, try nm(sa, idx, "attn.q_norm.weight"), &ds_bytes),
            .wq_b = try loadFp8(r, sa, set, try nm(sa, idx, "attn.wq_b"), &ds_bytes),
            .wkv = try loadFp8(r, sa, set, try nm(sa, idx, "attn.wkv"), &ds_bytes),
            .kv_norm = try loadRaw(r, set, try nm(sa, idx, "attn.kv_norm.weight"), &ds_bytes),
            .attn_sink = try loadRaw(r, set, try nm(sa, idx, "attn.attn_sink"), &ds_bytes),
            .wo_a = try loadFp8(r, sa, set, try nm(sa, idx, "attn.wo_a"), &ds_bytes),
            .wo_b = try loadFp8(r, sa, set, try nm(sa, idx, "attn.wo_b"), &ds_bytes),
            .gate_w = try loadBf16(r, gpa, set, try nm(sa, idx, "ffn.gate.weight"), pad_bf16, &ds_bytes),
            .gate_bias = try loadRaw(r, set, try nm(sa, idx, "ffn.gate.bias"), &ds_bytes),
            .shared_w1 = try loadFp8(r, sa, set, try nm(sa, idx, "ffn.shared_experts.w1"), &ds_bytes),
            .shared_w2 = try loadFp8(r, sa, set, try nm(sa, idx, "ffn.shared_experts.w2"), &ds_bytes),
            .shared_w3 = try loadFp8(r, sa, set, try nm(sa, idx, "ffn.shared_experts.w3"), &ds_bytes),
            .experts = .{
                .w1_codes = w1.codes,
                .w1_scales = w1.scales,
                .w3_codes = w3.codes,
                .w3_scales = w3.scales,
                .w2_codes = w2.codes,
                .w2_scales = w2.scales,
            },
        };
        loaded_stages += 1;
    }

    const me_t = try set.get("mtp.2.markov_head.embed.weight");
    const mh_t = try set.get("mtp.2.markov_head.head.weight");
    const me = try gpa.alloc(u16, me_t.bytes.len / 2);
    errdefer gpa.free(me);
    @memcpy(std.mem.sliceAsBytes(me), me_t.bytes);
    const mh = try gpa.alloc(u16, mh_t.bytes.len / 2);
    errdefer gpa.free(mh);
    @memcpy(std.mem.sliceAsBytes(mh), mh_t.bytes);
    ds_bytes += me_t.bytes.len + mh_t.bytes.len;

    std.debug.print("[dsv41-hip] loaded DSpark MTP.0..2 + Markov head ({d:.2} GiB)\n", .{
        @as(f64, @floatFromInt(ds_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });

    return .{
        .gpa = gpa,
        .main_proj = main_proj,
        .main_norm = main_norm,
        .final_norm = final_norm,
        .stages = stages,
        .markov_embed = me,
        .markov_head = mh,
        .total_bytes = ds_bytes,
    };
}

/// Loads `DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw` (`num_layers <= cfg.layers`) into unified GTT.
pub fn loadModel(
    r: *const Runtime,
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    max_layers: ?u32,
    pad_bf16: u32,
    load_dspark: bool,
) !ModelWeights {
    const cfg = try Config.read(gpa, io, dir);
    const n_layers: u32 = if (max_layers) |m| @min(m, cfg.layers) else cfg.layers;

    var shards = try ShardSet.openNonMoe(gpa, io, dir);
    defer shards.close();

    var nonmoe_bytes: usize = 0;
    var moe_bytes: usize = 0;

    var embed_buf = try loadRaw(r, &shards, "embed.weight", &nonmoe_bytes);
    errdefer embed_buf.free();
    var norm_buf = try loadRaw(r, &shards, "norm.weight", &nonmoe_bytes);
    errdefer norm_buf.free();
    var head_w = try loadBf16(r, gpa, &shards, "head.weight", pad_bf16, &nonmoe_bytes);
    errdefer head_w.deinit();

    const layers = try gpa.alloc(LayerWeights, n_layers);
    var loaded: usize = 0;
    errdefer {
        for (layers[0..loaded]) |*l| l.deinit();
        gpa.free(layers);
    }

    for (0..n_layers) |li| {
        const l: u32 = @intCast(li);
        const ratio = cfg.compressRatio(l);
        const is_kv = ratio > 0 and cfg.isKvSource(l);
        const is_ix = ratio > 0 and cfg.isIndexSource(l);

        const nm = struct {
            fn f(a: std.mem.Allocator, idx: u32, suf: []const u8) ![]u8 {
                return std.fmt.allocPrint(a, "layers.{d}.{s}", .{ idx, suf });
            }
        }.f;

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const aa = arena.allocator();

        var lw: LayerWeights = .{
            .layer_id = l,
            .compress_ratio = ratio,
            .is_kv_source = is_kv,
            .is_index_source = is_ix,
            .hc_attn_fn = try loadRaw(r, &shards, try nm(aa, l, "hc_attn_fn"), &nonmoe_bytes),
            .hc_attn_scale = try loadRaw(r, &shards, try nm(aa, l, "hc_attn_scale"), &nonmoe_bytes),
            .hc_attn_base = try loadRaw(r, &shards, try nm(aa, l, "hc_attn_base"), &nonmoe_bytes),
            .attn_norm = try loadRaw(r, &shards, try nm(aa, l, "attn_norm.weight"), &nonmoe_bytes),
            .hc_ffn_fn = try loadRaw(r, &shards, try nm(aa, l, "hc_ffn_fn"), &nonmoe_bytes),
            .hc_ffn_scale = try loadRaw(r, &shards, try nm(aa, l, "hc_ffn_scale"), &nonmoe_bytes),
            .hc_ffn_base = try loadRaw(r, &shards, try nm(aa, l, "hc_ffn_base"), &nonmoe_bytes),
            .ffn_norm = try loadRaw(r, &shards, try nm(aa, l, "ffn_norm.weight"), &nonmoe_bytes),
            .wq_a = try loadFp8(r, aa, &shards, try nm(aa, l, "attn.wq_a"), &nonmoe_bytes),
            .q_norm = try loadRaw(r, &shards, try nm(aa, l, "attn.q_norm.weight"), &nonmoe_bytes),
            .wq_b = try loadFp8(r, aa, &shards, try nm(aa, l, "attn.wq_b"), &nonmoe_bytes),
            .wkv = try loadFp8(r, aa, &shards, try nm(aa, l, "attn.wkv"), &nonmoe_bytes),
            .kv_norm = try loadRaw(r, &shards, try nm(aa, l, "attn.kv_norm.weight"), &nonmoe_bytes),
            .attn_sink = try loadRaw(r, &shards, try nm(aa, l, "attn.attn_sink"), &nonmoe_bytes),
            .wo_a = try loadFp8(r, aa, &shards, try nm(aa, l, "attn.wo_a"), &nonmoe_bytes),
            .wo_b = try loadFp8(r, aa, &shards, try nm(aa, l, "attn.wo_b"), &nonmoe_bytes),
            .gate_w = try loadBf16(r, gpa, &shards, try nm(aa, l, "ffn.gate.weight"), pad_bf16, &nonmoe_bytes),
            .gate_bias = try loadRaw(r, &shards, try nm(aa, l, "ffn.gate.bias"), &nonmoe_bytes),
            .shared_w1 = try loadFp8(r, aa, &shards, try nm(aa, l, "ffn.shared_experts.w1"), &nonmoe_bytes),
            .shared_w2 = try loadFp8(r, aa, &shards, try nm(aa, l, "ffn.shared_experts.w2"), &nonmoe_bytes),
            .shared_w3 = try loadFp8(r, aa, &shards, try nm(aa, l, "ffn.shared_experts.w3"), &nonmoe_bytes),
            .routed_tfq6 = try loadTfq6MoeLayer(r, gpa, io, dir, l, cfg.experts),
        };
        moe_bytes += lw.routed_tfq6.total_bytes;

        if (is_kv) {
            lw.comp_norm = try loadRaw(r, &shards, try nm(aa, l, "attn.compressor.norm.weight"), &nonmoe_bytes);
            lw.comp_wkv = try loadBf16(r, gpa, &shards, try nm(aa, l, "attn.compressor.wkv.weight"), pad_bf16, &nonmoe_bytes);
            if (ratio > 1) {
                lw.comp_wgate = try loadBf16(r, gpa, &shards, try nm(aa, l, "attn.compressor.wgate.weight"), pad_bf16, &nonmoe_bytes);
            }
            lw.ix_wk = try loadBf16(r, gpa, &shards, try nm(aa, l, "attn.indexer.wk.weight"), pad_bf16, &nonmoe_bytes);
            lw.ix_k_norm = try loadRaw(r, &shards, try nm(aa, l, "attn.indexer.k_norm.weight"), &nonmoe_bytes);
        }
        if (is_ix) {
            lw.ix_wq_b = try loadFp8(r, aa, &shards, try nm(aa, l, "attn.indexer.wq_b"), &nonmoe_bytes);
            lw.ix_weights_proj = try loadBf16(r, gpa, &shards, try nm(aa, l, "attn.indexer.weights_proj.weight"), pad_bf16, &nonmoe_bytes);
        }

        layers[li] = lw;
        loaded += 1;
        if ((li + 1) % 10 == 0 or li + 1 == n_layers) {
            std.debug.print("[dsv41-hip] loaded {d}/{d} layers (nonmoe={d:.2} GiB, tfq6_moe={d:.2} GiB)\n", .{
                li + 1,
                n_layers,
                @as(f64, @floatFromInt(nonmoe_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(moe_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });
        }
    }

    var dspark_opt: ?DsparkWeights = null;
    if (load_dspark) {
        dspark_opt = try loadDsparkWeights(r, gpa, &shards, &cfg, pad_bf16);
    }

    return .{
        .gpa = gpa,
        .cfg = cfg,
        .embed = embed_buf,
        .final_norm = norm_buf,
        .head = head_w,
        .layers = layers,
        .dspark = dspark_opt,
        .total_nonmoe_bytes = nonmoe_bytes + if (dspark_opt) |d| d.total_bytes else 0,
        .total_moe_bytes = moe_bytes,
    };
}

test "dsv41 hip weight loader constants match TFQ6 ExpertMeta ABI" {
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(tfq6_fmt.ExpertMeta));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(tfq6_fmt.Tfp6Header));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(tfq6_fmt.Tfp6TensorMeta));
}
