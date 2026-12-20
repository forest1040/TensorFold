//! A slot's per-layer state on Metal: the window ring, and at KV sources the compressed pool, index keys and carry.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const Config = @import("dsv41").config.Config;
const pipelines = @import("pipelines.zig");

/// P16 opt-in Hadamard H32 + Q5_G32 KV cache constants (`352 B/row` for `D=512`, `-65.6%` vs BF16, `-31.25%` vs FP8).
pub const q5_block_elems: u32 = 32;
pub const q5_block_bytes: u32 = 22; // 2 B FP16 scale + 20 B (5 x u32) packed 32 x 5-bit codes
pub const q5_sink_rows: u32 = 4; // kw6 Sink-4 exact BF16 compressed rows per KV source

var q5_test_override: std.atomic.Value(i8) = .init(-1);

/// Parse `TF_DSV41_KV_Q5_HADAMARD`: strictly opt-in (default `false`).
pub fn parseQ5Hadamard(raw: ?[]const u8) bool {
    const s = std.mem.trim(u8, raw orelse return false, " \t\r\n");
    if (s.len == 0) return false;
    return std.ascii.eqlIgnoreCase(s, "1") or std.ascii.eqlIgnoreCase(s, "true") or
        std.ascii.eqlIgnoreCase(s, "yes") or std.ascii.eqlIgnoreCase(s, "on");
}

/// Returns true iff opt-in `TF_DSV41_KV_Q5_HADAMARD=1` is active (strictly default `false`).
pub fn q5Enabled() bool {
    const ov = q5_test_override.load(.acquire);
    if (ov >= 0) return ov != 0;
    const raw = std.c.getenv("TF_DSV41_KV_Q5_HADAMARD") orelse return false;
    return parseQ5Hadamard(std.mem.span(raw));
}

pub fn setQ5OverrideForTest(v: ?bool) void {
    q5_test_override.store(if (v) |b| @intFromBool(b) else -1, .release);
}

/// Bytes per compressed KV row in `Region.pool`: `D * 2` (`1024 B`) for BF16, or `(D/32) * 22` (`352 B`) for Q5 Hadamard.
pub fn poolRowBytesFor(c: *const Config, q5: bool) usize {
    if (!q5) return @as(usize, c.head_dim) * 2;
    return @as(usize, c.head_dim / q5_block_elems) * q5_block_bytes;
}

/// Bytes per compressed KV row in `Region.pool` under the active mode.
pub fn poolRowBytes(c: *const Config) usize {
    return poolRowBytesFor(c, q5Enabled());
}

/// Bytes of a KV source's Sink-4 exact BF16 buffer (`4 * head_dim * 2` = `4 KiB` for `D=512`).
pub fn sinkBytes(c: *const Config) usize {
    return @as(usize, q5_sink_rows) * c.head_dim * 2;
}

/// Load optional `SIQKVMN1` (`SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4`) per-channel KV means `[layers][head_dim] f32`.
/// Checks `TF_DSV41_KV_MEAN_PATH`, `<pack_dir>/kv_channel_mean.siqkvmn1`, and `SioqLoader` AUX blobs.
/// Returns `null` (0-ULP zero-mean no-op) when absent or mismatched.
pub fn loadKvChannelMean(a: std.mem.Allocator, device: mtl.Device, pack_dir: []const u8, c: *const Config) ?mtl.Buffer {
    if (!q5Enabled()) return null;
    if (tryLoadKvMeanFromBlobPath(a, device, pack_dir, c)) |buf| return buf;
    var ldr = core.sioq_loader.SioqLoader.open(pack_dir) catch return null;
    defer ldr.close();
    const tbl = (core.sioq_kv_mean.KvChannelMeanTable.fromLoader(&ldr) catch return null) orelse return null;
    return uploadKvMeanTable(a, device, &tbl, c);
}

fn tryLoadKvMeanFromBlobPath(a: std.mem.Allocator, device: mtl.Device, pack_dir: []const u8, c: *const Config) ?mtl.Buffer {
    const owned_path: ?[]u8 = if (std.c.getenv("TF_DSV41_KV_MEAN_PATH")) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len == 0) break :blk null;
        break :blk a.dupe(u8, s) catch return null;
    } else std.fmt.allocPrint(a, "{s}/kv_channel_mean.siqkvmn1", .{pack_dir}) catch return null;
    const path = owned_path orelse return null;
    defer a.free(path);
    const path_z = a.allocSentinel(u8, path.len, 0) catch return null;
    defer a.free(path_z);
    @memcpy(path_z, path);
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end <= 64 or end > 64 * 1024 * 1024) return null;
    _ = std.c.lseek(fd, 0, std.c.SEEK.SET);
    const blob = a.alloc(u8, @intCast(end)) catch return null;
    defer a.free(blob);
    var got: usize = 0;
    while (got < blob.len) {
        const n = std.c.read(fd, blob.ptr + got, blob.len - got);
        if (n <= 0) return null;
        got += @intCast(n);
    }
    const tbl = core.sioq_kv_mean.KvChannelMeanTable.fromBlob(blob) catch return null;
    return uploadKvMeanTable(a, device, &tbl, c);
}

pub fn uploadKvMeanTable(a: std.mem.Allocator, device: mtl.Device, tbl: *const core.sioq_kv_mean.KvChannelMeanTable, c: *const Config) ?mtl.Buffer {
    if (!tbl.has_k or tbl.header.num_layers != c.layers or tbl.header.num_kv_heads != 1 or tbl.header.head_dim != c.head_dim) return null;
    const bytes: usize = @as(usize, c.layers) * c.head_dim * 4;
    const buf = device.buffer(bytes, mtl.ResourceOptions.shared) catch return null;
    const dst = buf.slice(f32, @as(usize, c.layers) * c.head_dim);
    @memset(dst, 0);
    const tmp = a.alloc(f32, c.head_dim) catch {
        buf.deinit();
        return null;
    };
    defer a.free(tmp);
    for (0..c.layers) |l| {
        const ok = tbl.readMuK(@intCast(l), 0, tmp) catch {
            buf.deinit();
            return null;
        };
        if (ok) @memcpy(dst[l * c.head_dim ..][0..c.head_dim], tmp);
    }
    if (!@import("builtin").is_test) {
        std.log.info("dsv41 kv_q5: loaded SIQKVMN1 per-channel KV means ({d} layers x {d} dims, {d} KiB)", .{ c.layers, c.head_dim, bytes / 1024 });
    }
    return buf;
}

/// Window slots a layer keeps: the attention window plus one launch's rows, so no row's keys are overwritten early.
pub fn windowSlots(c: *const Config) u32 {
    return c.window + pipelines.max_rows;
}

/// Bytes of one index key: 64 bytes of E2M1 codes, then four E8M0 scales.
pub const index_key_bytes = 68;

/// One layer's regions. The window is mirrored (slot s and s + slots hold one key) so any 128 positions are one run.
pub const Region = struct {
    window: mtl.Buffer,
    /// compressed latents [positions / ratio][head_dim] bf16, at KV sources only, from byte `pool_off`
    pool: ?mtl.Buffer = null,
    /// index keys [positions / ratio][68], at KV sources only, from byte `keys_off`
    keys: ?mtl.Buffer = null,
    /// where this slot's rows start in `pool` and `keys` (nonzero only in a shared pool's run)
    pool_off: usize = 0,
    keys_off: usize = 0,
    /// false: `pool` and `keys` are the shared pool's buffers, released by their owner
    owned: bool = true,
    /// the ratio-2 compressor's carry: kv [2][head_dim] then score [2][head_dim], fp32
    carry: ?mtl.Buffer = null,
    /// the ratio-2 compressor's inputs of the last launch: kv [rows][head_dim] then score [rows][head_dim], fp32
    inputs: ?mtl.Buffer = null,
    /// P16 opt-in Sink-4 exact BF16 compressed rows `[4][head_dim]` (allocated only when `q5Enabled()` is true)
    sink: ?mtl.Buffer = null,
    /// cached static GPU base addresses (set once in `make()`, eliminates 1,120 ObjC gpuAddress() calls/round)
    window_addr: u64 = 0,
    pool_base: u64 = 0,
    keys_base: u64 = 0,
    carry_addr: u64 = 0,
    inputs_addr: u64 = 0,
};

const Ref = pipelines.glue.Ref;

/// The slot's compressed latents as a kernel binds them: row 0 at its first row.
pub fn poolRef(r: *const Region) Ref {
    return .{ .buf = r.pool.?, .off = r.pool_off };
}

/// The slot's index keys as a kernel binds them: row 0 at its first row.
pub fn keysRef(r: *const Region) Ref {
    return .{ .buf = r.keys.?, .off = r.keys_off };
}

/// The slot's first `n` bytes of compressed latents on the host.
pub fn poolBytes(r: *const Region, n: usize) []u8 {
    return r.pool.?.contents()[r.pool_off..][0..n];
}

/// The slot's first `n` bytes of index keys on the host.
pub fn keysBytes(r: *const Region, n: usize) []u8 {
    return r.keys.?.contents()[r.keys_off..][0..n];
}

/// The compressed rows a KV source holds for `limit` positions.
pub fn poolRows(c: *const Config, layer: u32, limit: u32) u32 {
    return limit / c.compressRatio(layer) + 1;
}

/// Bytes of a slot's DSpark taps: [max_rows][targets][hidden] bf16, the launch's rows (the drafter's main_hidden).
pub fn tapBytes(c: *const Config) usize {
    return @as(usize, pipelines.max_rows) * c.dspark_targets.len * c.hidden * 2;
}

/// A shared pool's buffers by layer (null at layers that are not KV sources).
pub const Shared = struct { pools: []const ?mtl.Buffer, keys: []const ?mtl.Buffer };

pub const Slot = struct {
    regions: []Region,
    limit: u32,
    a: std.mem.Allocator,
    /// the last launch's DSpark taps (null without targets): row r, target t at (r * targets + t) * hidden
    taps: ?mtl.Buffer = null,
    /// true once this slot's buffers have joined the queue's residency set (allows skipping per-CB useResources)
    resident: bool = false,

    /// Every backbone layer's regions for positions [0, limit) and the taps, zeroed; the carry's scores start at -inf.
    pub fn init(a: std.mem.Allocator, device: mtl.Device, c: *const Config, limit: u32) !Slot {
        return make(a, device, c, limit, null, 0);
    }

    /// As `init`, but only allocates window rings for `first_layer..` and KV pool/keys for sources referenced by them.
    pub fn initTail(a: std.mem.Allocator, device: mtl.Device, c: *const Config, limit: u32, first_layer: u32) !Slot {
        return make(a, device, c, limit, null, first_layer);
    }

    /// As `init`, but each KV source's latents and keys are the shared pool's buffers; no positions until `bind`.
    pub fn initShared(a: std.mem.Allocator, device: mtl.Device, c: *const Config, shared: Shared) !Slot {
        return make(a, device, c, 0, shared, 0);
    }

    fn tailUsesSource(c: *const Config, first_layer: u32, layer: u32) bool {
        if (first_layer == 0) return true;
        for (first_layer..c.layers) |l| if (c.kvSource(@intCast(l)) == layer) return true;
        return false;
    }

    fn make(a: std.mem.Allocator, device: mtl.Device, c: *const Config, limit: u32, shared: ?Shared, first_layer: u32) !Slot {
        const regions = try a.alloc(Region, c.layers);
        errdefer a.free(regions);
        var made: usize = 0;
        errdefer for (regions[0..made]) |*r| free(r);
        const opts = mtl.ResourceOptions.shared;
        for (regions, 0..) |*r, l| {
            const layer: u32 = @intCast(l);
            const wbytes = if (layer >= first_layer) 2 * @as(usize, windowSlots(c)) * c.head_dim * 2 else 256;
            r.* = .{ .window = try device.buffer(wbytes, opts), .owned = shared == null };
            r.window_addr = r.window.gpuAddress();
            made = l + 1;
            @memset(r.window.contents()[0..wbytes], 0);
            if (!c.isKvSource(layer) or !tailUsesSource(c, first_layer, layer)) continue;
            if (shared) |sh| {
                r.pool = sh.pools[l] orelse return error.NoPoolBuffer;
                r.keys = sh.keys[l] orelse return error.NoPoolBuffer;
            } else {
                const rows = poolRows(c, layer, limit);
                const row_bytes = poolRowBytes(c);
                r.pool = try device.buffer(@as(usize, rows) * row_bytes, opts);
                @memset(r.pool.?.contents()[0 .. @as(usize, rows) * row_bytes], 0);
                r.keys = try device.buffer(@as(usize, rows) * index_key_bytes, opts);
                @memset(r.keys.?.contents()[0 .. @as(usize, rows) * index_key_bytes], 0);
            }
            if (q5Enabled()) {
                const sb = sinkBytes(c);
                r.sink = try device.buffer(sb, opts);
                @memset(r.sink.?.contents()[0..sb], 0);
            }
            r.pool_base = r.pool.?.gpuAddress();
            r.keys_base = r.keys.?.gpuAddress();
            if (c.compressRatio(layer) > 1) {
                r.carry = try device.buffer(4 * @as(usize, c.head_dim) * 4, opts);
                r.carry_addr = r.carry.?.gpuAddress();
                resetCarry(r, c);
                r.inputs = try device.buffer(inputBytes(c), opts);
                r.inputs_addr = r.inputs.?.gpuAddress();
                @memset(r.inputs.?.contents()[0..inputBytes(c)], 0);
            }
        }
        var taps: ?mtl.Buffer = null;
        if (tapBytes(c) > 0) {
            taps = try device.buffer(tapBytes(c), opts);
            @memset(taps.?.contents()[0..tapBytes(c)], 0);
        }
        return .{ .regions = regions, .limit = limit, .a = a, .taps = taps };
    }

    /// The slot's rows become `rows` x the run's first block at each KV source; it holds `limit` positions.
    pub fn bind(s: *Slot, c: *const Config, first: u64, limit: u32) void {
        const row_bytes = poolRowBytes(c);
        for (s.regions, 0..) |*r, l| if (r.pool != null and !r.owned) {
            const row0: usize = @intCast(first / c.compressRatio(@intCast(l)));
            r.pool_off = row0 * row_bytes;
            r.keys_off = row0 * index_key_bytes;
            if (r.sink) |sb| @memset(sb.contents()[0..sb.length()], 0);
        };
        s.limit = limit;
    }

    fn free(r: *Region) void {
        if (r.inputs) |b| b.deinit();
        if (r.sink) |b| b.deinit();
        r.window.deinit();
        if (r.owned) if (r.pool) |b| b.deinit();
        if (r.owned) if (r.keys) |b| b.deinit();
        if (r.carry) |b| b.deinit();
    }

    pub fn deinit(s: *Slot) void {
        for (s.regions) |*r| free(r);
        s.a.free(s.regions);
        if (s.taps) |t| t.deinit();
    }

    /// The region a layer's compressed attention reads: its KV source's.
    pub fn source(s: *const Slot, c: *const Config, layer: u32) ?*const Region {
        const src = c.kvSource(layer) orelse return null;
        return &s.regions[src];
    }

    /// Every region of `from` copied over this slot's, in a blit on `cb` (test resets; slots that own their buffers).
    pub fn copyFrom(s: *const Slot, cb: mtl.CommandBuffer, from: *const Slot) void {
        const b = cb.blit();
        for (s.regions, from.regions) |to, fr| {
            std.debug.assert(to.owned and fr.owned);
            b.copy(fr.window, 0, to.window, 0, to.window.length());
            inline for (.{ "pool", "keys", "carry", "sink" }) |f| {
                if (@field(to, f)) |t| b.copy(@field(fr, f).?, 0, t, 0, t.length());
            }
        }
        if (s.taps) |t| b.copy(from.taps.?, 0, t, 0, t.length());
        b.end();
    }
};

/// Bytes of a ratio-2 region's compressor inputs: kv then score rows of one launch, fp32.
pub fn inputBytes(c: *const Config) usize {
    return 2 * @as(usize, pipelines.max_rows) * c.head_dim * 4;
}

/// A carry as a new slot's: kv 0, scores -inf.
pub fn resetCarry(r: *const Region, c: *const Config) void {
    const v = (r.carry orelse return).slice(f32, 4 * c.head_dim);
    @memset(v[0 .. 2 * c.head_dim], 0);
    @memset(v[2 * c.head_dim ..], -std.math.inf(f32));
}

/// After keeping `kept` rows of a launch from `start`: the carry holds the last kept even row, as if none followed.
pub fn rewindCarry(r: *const Region, c: *const Config, start: u64, kept: u32) void {
    const inputs = r.inputs orelse return;
    if (kept == 0 or (start + kept) % 2 == 0) return; // an even next row overwrites both slots before pooling
    const D: usize = c.head_dim;
    const v = r.carry.?.slice(f32, 4 * D);
    const in = inputs.slice(f32, 2 * pipelines.max_rows * D);
    @memcpy(v[0..D], in[(kept - 1) * D ..][0..D]);
    @memcpy(v[2 * D ..][0..D], in[(pipelines.max_rows + kept - 1) * D ..][0..D]);
}

/// The two window slots of position `pos`.
pub fn windowRows(c: *const Config, pos: u32) [2]u32 {
    const n = windowSlots(c);
    return .{ pos % n, pos % n + n };
}

test "dsv41 kv: SWA window boundaries (window-1, window, window+1) and mirrored ring wrap" {
    const t = std.testing;
    const dspark_plan = @import("dspark_plan.zig");
    const c: Config = .{};
    const w = c.window;
    const n = windowSlots(&c);
    try t.expectEqual(@as(u32, 128), w);
    try t.expectEqual(@as(u32, w + pipelines.max_rows), n);

    // Exact SWA boundaries: window - 1, window, window + 1, and ring wrap edges n - 1, n, n + 1
    for ([_]u32{ w - 1, w, w + 1, n - 1, n, n + 1, 2 * n - 1, 2 * n, 2 * n + 1 }) |pos| {
        const pair = windowRows(&c, pos);
        try t.expectEqual(pos % n, pair[0]);
        try t.expectEqual(pair[0] + n, pair[1]);
        try t.expect(pair[0] < n and pair[1] >= n and pair[1] < 2 * n);
    }
    // Wrap at n maps back to slot 0 and n; window-1, window, window+1 map to distinct slots without collision
    try t.expectEqual([2]u32{ n - 1, 2 * n - 1 }, windowRows(&c, n - 1));
    try t.expectEqual([2]u32{ 0, n }, windowRows(&c, n));
    try t.expectEqual([2]u32{ 1, n + 1 }, windowRows(&c, n + 1));
    // A full window ending at pos fits contiguously in the mirrored buffer [0, 2*n)
    for ([_]u32{ w - 1, w, w + 1, n, n + 1 }) |pos| {
        const start = pos + 1 -| w;
        const span = pos + 1 - start;
        const first_slot = start % n;
        try t.expect(first_slot + span <= 2 * n);
        // Active launch of max_rows starting at pos+1 never overwrites the oldest live window slot at `start`
        for (0..pipelines.max_rows) |delta| {
            const next_pos: u32 = pos + 1 + @as(u32, @intCast(delta));
            if (next_pos - start < n) {
                try t.expect(windowRows(&c, next_pos)[0] != windowRows(&c, start)[0]);
            }
        }
    }

    // DSpark context window boundaries at window-1, window, window+1 (and clobber protection past window)
    var run: dspark_plan.Run = .{};
    run.land(0, w - 1);
    const ctx_m1 = run.context(w, w - 1);
    try t.expectEqual(@as(u64, 0), ctx_m1.first);
    try t.expectEqual(w - 1, ctx_m1.count);
    run.land(w - 1, 1);
    const ctx_eq = run.context(w, w);
    try t.expectEqual(@as(u64, 0), ctx_eq.first);
    try t.expectEqual(w, ctx_eq.count);
    run.land(w, 1);
    const ctx_p1 = run.context(w, w + 1);
    try t.expectEqual(@as(u64, 1), ctx_p1.first);
    try t.expectEqual(w, ctx_p1.count);
    // Landing position w+1 clobbers ring slots 0 and 1, so a rewound query at w-1 starts at 2
    run.land(w + 1, 1);
    const ctx_clob = run.context(w, w - 1);
    try t.expectEqual(@as(u64, 2), ctx_clob.first);
    try t.expectEqual(w - 3, ctx_clob.count);
}

test "dsv41 kv: KV and index source-layer metadata wiring matches release Config" {
    const t = std.testing;
    const c: Config = .{};
    try c.validateRelease();

    // Hard-coded Metal kernel constants match release Config metadata
    try t.expectEqual(c.window, pipelines.attn.window);
    try t.expectEqual(c.index_topk, pipelines.attn.max_selected);
    try t.expectEqual(@as(u32, 512), c.head_dim);
    try t.expectEqual(@as(u32, 4), c.hc_mult);

    // Every backbone layer has consistent SWA vs compressed KV/index source-layer wiring
    var kv_src_count: u32 = 0;
    var ix_src_count: u32 = 0;
    var cand_masked_count: u32 = 0;
    for (0..c.layers) |li| {
        const layer: u32 = @intCast(li);
        const ratio = c.compressRatio(layer);
        if (ratio == 0) {
            try t.expectEqual(@as(?u32, null), c.kvSource(layer));
            try t.expectEqual(@as(?u32, null), c.indexSource(layer));
            try t.expect(!c.isKvSource(layer));
            try t.expect(!c.isIndexSource(layer));
            try t.expect(!c.usesCandidates(layer));
            try t.expectEqual(@import("dsv41").config.Mode.swa, c.mode(layer));
        } else {
            const kvs = c.kvSource(layer) orelse return error.TestUnexpectedResult;
            const ixs = c.indexSource(layer) orelse return error.TestUnexpectedResult;
            try t.expect(kvs <= layer and c.isKvSource(kvs));
            try t.expect(ixs <= layer and c.isIndexSource(ixs));
            try t.expectEqual(ratio, c.compressRatio(kvs));
            try t.expectEqual(ratio, c.compressRatio(ixs));
            if (c.isKvSource(layer)) {
                kv_src_count += 1;
                // Check poolRows across SWA window boundaries
                for ([_]u32{ c.window - 1, c.window, c.window + 1, 4096 }) |lim| {
                    try t.expectEqual(lim / ratio + 1, poolRows(&c, layer, lim));
                }
            }
            if (c.isIndexSource(layer)) {
                ix_src_count += 1;
                if (c.usesCandidates(layer)) {
                    cand_masked_count += 1;
                    try t.expect(layer > c.candidate_source);
                } else {
                    try t.expect(layer <= c.candidate_source);
                }
            }
        }
    }
    try t.expectEqual(@as(u32, 4), kv_src_count);
    try t.expectEqual(@as(u32, 8), ix_src_count);
    try t.expectEqual(@as(u32, 4), cand_masked_count);
    try t.expect(c.isCandidateSource(20));
    try t.expectEqualSlices(u32, &.{ 2, 8, 14, 20 }, c.kv_sources.items());
    try t.expectEqualSlices(u32, &.{ 2, 8, 14, 20, 24, 28, 32, 36 }, c.index_sources.items());
}

test "dsv41 P16 opt-in Hadamard Q5 KV + Sink-4 + SIQKVMN1 GPU roundtrip, SQNR, and memory savings" {
    const t = std.testing;
    const alloc = t.allocator;
    const c: Config = .{};
    // Strictly opt-in default false
    try t.expect(!parseQ5Hadamard(null));
    try t.expect(!parseQ5Hadamard(""));
    try t.expect(!parseQ5Hadamard("0"));
    try t.expect(!parseQ5Hadamard("false"));
    try t.expect(parseQ5Hadamard("1"));
    try t.expect(parseQ5Hadamard("true"));

    // Exact byte savings: 352 B/row vs 1024 B/row BF16 (-65.6%) and vs 512 B/row FP8 (-31.25%)
    try t.expectEqual(@as(usize, 1024), poolRowBytesFor(&c, false));
    try t.expectEqual(@as(usize, 352), poolRowBytesFor(&c, true));
    try t.expectEqual(@as(usize, 4096), sinkBytes(&c));

    const device = mtl.Device.init() catch return;
    defer device.deinit();
    const queue = device.queue() catch return;
    defer queue.deinit();

    var cp = try pipelines.compress.Pipelines.load(device);
    defer cp.deinit();
    var gp = try pipelines.glue.Pipelines.load(device, @import("kernel_sources").dsv41.glue_tmp);
    defer gp.deinit();

    const D: u32 = 512;
    const rows: u32 = 12; // rows 0..3 -> Sink-4 exact BF16; rows 4..11 -> Q5 Hadamard
    const row_bytes = poolRowBytesFor(&c, true);
    const opts = mtl.ResourceOptions.shared;

    // Build realistic DC-offset latent vectors + CRC32C-sealed SIQKVMN1 table
    var mu_all = try alloc.alloc(f32, @as(usize, c.layers) * D);
    defer alloc.free(mu_all);
    @memset(mu_all, 0);
    for (0..D) |d| {
        const spike: f32 = if ((d % 32) == 0) 12.0 else 2.5;
        mu_all[d] = if ((d & 1) == 0) spike else -spike;
    }
    const blob = try core.sioq_kv_mean.packKvChannelMean(alloc, .fp32, c.layers, 1, D, mu_all, null);
    defer alloc.free(blob);
    const tbl = try core.sioq_kv_mean.KvChannelMeanTable.fromBlob(blob);
    const mu_buf = uploadKvMeanTable(alloc, device, &tbl, &c) orelse return error.TestUnexpectedResult;
    defer mu_buf.deinit();

    const x_buf = try device.buffer(rows * D * 2, opts);
    defer x_buf.deinit();
    const pool_raw = try device.buffer(rows * row_bytes, opts);
    defer pool_raw.deinit();
    const pool_mu = try device.buffer(rows * row_bytes, opts);
    defer pool_mu.deinit();
    const sink_buf = try device.buffer(sinkBytes(&c), opts);
    defer sink_buf.deinit();
    const dest_buf = try device.buffer(rows * 4, opts);
    defer dest_buf.deinit();
    const sel_buf = try device.buffer(rows * 4, opts);
    defer sel_buf.deinit();
    const out_raw = try device.buffer(rows * D * 2, opts);
    defer out_raw.deinit();
    const out_mu = try device.buffer(rows * D * 2, opts);
    defer out_mu.deinit();
    const gsel_buf = try device.buffer(rows * 4, opts);
    defer gsel_buf.deinit();

    const x_u16 = x_buf.slice(u16, rows * D);
    const dest_i32 = dest_buf.slice(i32, rows);
    const sel_i32 = sel_buf.slice(i32, rows);
    var rng: u32 = 0x51A0_2026;
    for (0..rows) |r| {
        dest_i32[r] = @intCast(r);
        sel_i32[r] = @intCast(r);
        for (0..D) |d| {
            rng = rng *% 1664525 +% 1013904223;
            const noise: f32 = ((@as(f32, @floatFromInt(rng >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.4;
            const v = mu_all[d] + noise;
            const bits: u32 = @bitCast(v);
            x_u16[r * D + d] = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        }
    }

    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    // Pass 1: without SIQKVMN1 mean (null -> 0-ULP no-op)
    pipelines.compress.q5Pack(&cp, e, .{ .buf = x_buf }, .{ .buf = pool_raw }, .{ .buf = sink_buf }, .{ .buf = dest_buf }, null, rows, D, q5_sink_rows);
    pipelines.glue.gatherKvQ5(&gp, e, .{ .buf = pool_raw }, .{ .buf = sink_buf }, .{ .buf = sel_buf }, .{ .buf = out_raw }, .{ .buf = gsel_buf }, null, 1, rows, D, q5_sink_rows);
    // Pass 2: with SIQKVMN1 mean
    pipelines.compress.q5Pack(&cp, e, .{ .buf = x_buf }, .{ .buf = pool_mu }, .{ .buf = sink_buf }, .{ .buf = dest_buf }, .{ .buf = mu_buf }, rows, D, q5_sink_rows);
    pipelines.glue.gatherKvQ5(&gp, e, .{ .buf = pool_mu }, .{ .buf = sink_buf }, .{ .buf = sel_buf }, .{ .buf = out_mu }, .{ .buf = gsel_buf }, .{ .buf = mu_buf }, 1, rows, D, q5_sink_rows);
    e.end();
    cb.commit();
    cb.wait();

    // 1. Sink-4 rows (0..3) MUST be 0-ULP bit-exact BF16!
    const raw_u16 = out_raw.slice(u16, rows * D);
    const mu_u16 = out_mu.slice(u16, rows * D);
    for (0..q5_sink_rows) |r| {
        for (0..D) |d| {
            try t.expectEqual(x_u16[r * D + d], raw_u16[r * D + d]);
            try t.expectEqual(x_u16[r * D + d], mu_u16[r * D + d]);
        }
    }
    // 2. Identity gsel verified
    const gsel_i32 = gsel_buf.slice(i32, rows);
    for (0..rows) |r| try t.expectEqual(@as(i32, @intCast(r)), gsel_i32[r]);

    // 3. Measure SQNR on rows 4..11: Q5 H32 high SQNR (>22 dB raw) and SIQKVMN1 improves SQNR by > 10 dB!
    var sig: f64 = 0;
    var err_raw: f64 = 0;
    var err_mu: f64 = 0;
    for (q5_sink_rows..rows) |r| {
        for (0..D) |d| {
            const x_f: f32 = @bitCast(@as(u32, x_u16[r * D + d]) << 16);
            const r_f: f32 = @bitCast(@as(u32, raw_u16[r * D + d]) << 16);
            const m_f: f32 = @bitCast(@as(u32, mu_u16[r * D + d]) << 16);
            sig += @as(f64, x_f) * @as(f64, x_f);
            err_raw += (@as(f64, x_f) - @as(f64, r_f)) * (@as(f64, x_f) - @as(f64, r_f));
            err_mu += (@as(f64, x_f) - @as(f64, m_f)) * (@as(f64, x_f) - @as(f64, m_f));
        }
    }
    const sqnr_raw = 10.0 * std.math.log10(sig / @max(err_raw, 1e-18));
    const sqnr_mu = 10.0 * std.math.log10(sig / @max(err_mu, 1e-18));
    std.debug.print("[dsv41_kv_q5] Sink-4=0-ULP exact | Q5_H32 raw SQNR={d:.2} dB | Q5_H32+SIQKVMN1 SQNR={d:.2} dB (+{d:.2} dB)\n", .{ sqnr_raw, sqnr_mu, sqnr_mu - sqnr_raw });
    try t.expect(sqnr_raw > 22.0);
    try t.expect(sqnr_mu > sqnr_raw + 10.0);
}
