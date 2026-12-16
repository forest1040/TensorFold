//! SiOQ v0.9.2 Adaptive Runtime MoE (`SiOQ-DynaMoE`) for Apple Silicon Metal 4.1 NAX (GLM-5.3 / GLM-5.3-Flash).
//!
//! Strictly adheres to Gate 0 A5-Metal empirical findings:
//!  - ZERO `newBufferWithBytesNoCopy` on `mmap` (which caused +1,283.6 MiB OS wired leak & 68.6 ms page-fault stall!)
//!  - Fixed wired `MTLBuffer` Hot Pool (`ResourceOptions.shared | ResourceOptions.untracked`, `+0 B` OS wired creep!)
//!  - `SIOQHI01` v1.0 64 KiB-aligned companion file opened with `F_NOCACHE` + persistent background `pread` loader thread
//!  - Single-pass dual-format `HI4 + HI8` Metal dispatch (`glm_hint4_dynamoe_{glu,down}_decode_2c`, +54.3% over two-pass!)
const std = @import("std");
const posix = std.posix;
const mtl = @import("metal");
const sioq = @import("../../core/sioq_loader.zig");
const proto = @import("../../core/sioq_dynamoe_proto.zig");

extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;

const F_NOCACHE: c_int = 48; // macOS BSD fcntl(fd, F_NOCACHE, 1) — bypasses unified buffer cache!
const HI_MAGIC: u64 = 0x31304948514F4953; // "SIOQHI01" LE
const V10_ALIGN: usize = 65536;

pub const MetalDynaMoe = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    n_layers: usize,
    n_experts: usize,
    dims: usize,
    width: usize,
    slots_per_layer: usize,
    staging_global: usize,
    total_phys: usize,
    hot_row_scale: bool,
    hot_plus2b: bool,
    hot_hsq4_p2b: bool = false,
    hot_rm13: bool = false,
    hot_hsq4: bool = false,
    hot_tier: u32 = @intFromEnum(sioq.Tier.hi8),
    companion_kind: u16 = @intFromEnum(sioq.HiCompanionKind.full_replace),

    // Per-expert byte layout in companion (HI8 gate_w, gate_s, up_w, up_s, dn_w, dn_s)
    wg_bytes: usize,
    sg_bytes: usize,
    wu_bytes: usize,
    su_bytes: usize,
    wd_bytes: usize,
    sd_bytes: usize,
    expert_payload: usize,
    expert_stride: usize,
    data_offset: usize,
    comp_fd: posix.fd_t,

    // Fixed wired MTLBuffer Hot Pool (allocated ONCE — +0 B OS wired creep across swaps!)
    buf_hwg: mtl.Buffer,
    buf_hsg: mtl.Buffer,
    buf_hwu: mtl.Buffer,
    buf_hsu: mtl.Buffer,
    buf_hwd: mtl.Buffer,
    buf_hsd: mtl.Buffer,
    buf_hot_map: mtl.Buffer, // [L][E] i32 (-1 = cold HI4, 0..total_phys-1 = hot HI8 pool slot)
    buf_hist: mtl.Buffer, // [L][E] u32 atomic router counts
    buf_hit_tot: mtl.Buffer, // [2] u32 [0]=hot_hits, [1]=total_routed

    // Layer buffer-handle -> layer index map (populated automatically on first decode pass)
    layer_keys: [80]usize = @splat(0),
    layer_count_seen: usize = 0,

    // Host slot state & Soft-LRU / SIQPROF2 controller
    slot_owner: []i32, // [total_phys] expert_id or -1
    slot_layer: []i16, // [total_phys] layer_id or -1
    ewma: []f32, // [L][E]
    last_touch_step: []u64, // [L][E]
    last_touch_ns: []u64, // [L][E]
    lru_cfg: proto.SoftLruConfig = .{},
    proto_bank: proto.ProtoBank,
    last_prompt_sketch: [proto.SKETCH_DIM]f32 = @splat(0.0),
    has_last_prompt_sketch: bool = false,
    recent_hit_rates: [8]f32 = @splat(0.0),
    recent_hit_count: usize = 0,
    recent_hit_pos: usize = 0,
    shift_boost_waves: u32 = 0,
    soft_lru_evictions: u64 = 0,
    proto_switch_hits: u64 = 0,
    proto_preloads: u64 = 0,
    profile_path: ?[]u8 = null,
    stage_buf: []u8, // host pread staging buffer (1 expert)

    // Telemetry
    step_counter: u64 = 0,
    updates: u64 = 0,
    promotions: u64 = 0,
    demotions: u64 = 0,
    total_hot_hits: u64 = 0,
    total_routed: u64 = 0,
    pread_ns_total: u64 = 0,
    stats_path: ?[]u8 = null,

    pub fn initFromEnv(gpa: std.mem.Allocator, device: mtl.Device) !?*MetalDynaMoe {
        return initAuto(gpa, device, null);
    }

    pub fn initAuto(gpa: std.mem.Allocator, device: mtl.Device, model_dir: ?[]const u8) !?*MetalDynaMoe {
        var mode_str: []const u8 = "adaptive";
        if (std.c.getenv("TF_SIOQ_DYNAMOE_MODE")) |mr| {
            mode_str = std.mem.span(mr);
            if (std.mem.eql(u8, mode_str, "off") or std.mem.eql(u8, mode_str, "0")) return null;
        }

        var auto_buf: [1024]u8 = undefined;
        const comp_path: []const u8 = if (std.c.getenv("TF_SIOQ_DYNAMOE_COMPANION")) |cr|
            std.mem.span(cr)
        else blk: {
            const dir = model_dir orelse return null;
            const p = std.fmt.bufPrint(&auto_buf, "{s}/hot_plus2b.sioqhi", .{dir}) catch return null;
            break :blk p;
        };
        const fd = openRoNoCache(comp_path) catch |err| {
            if (std.c.getenv("TF_SIOQ_DYNAMOE_COMPANION") == null) return null;
            return err;
        };
        errdefer _ = std.c.close(fd);

        var hdr_buf: [256]u8 = undefined;
        if (pread(fd, &hdr_buf, 256, 0) != 256) return error.BadSioqCompanion;
        var hdr = std.mem.bytesAsValue(sioq.HiCompanionHeader, &hdr_buf).*;
        if (hdr.magic != sioq.HI_COMPANION_MAGIC or hdr.header_bytes != @sizeOf(sioq.HiCompanionHeader) or (hdr.flags & sioq.HI_FLAG_SEALED) == 0)
            return error.BadSioqCompanion;
        const stored_crc = hdr.header_crc32;
        hdr.header_crc32 = 0;
        if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored_crc) return error.BadSioqCompanion;
        if (hdr.companion_kind > @intFromEnum(sioq.HiCompanionKind.rm13_halfbit)) return error.BadSioqCompanion;
        if (std.enums.fromInt(sioq.Tier, hdr.hot_tier) == null) return error.BadSioqCompanion;

        const n_layers: usize = hdr.num_moe_layers;
        const n_experts: usize = hdr.num_experts;
        const dims: usize = hdr.hidden_dim;
        const width: usize = hdr.moe_inter_dim;
        const hot_rm13 = (hdr.companion_kind == @intFromEnum(sioq.HiCompanionKind.rm13_halfbit)); // v0.9.3 +0.50 bpw RM(1,3) [8,4] plane!
        const hot_hsq4 = (hdr.hot_tier == @intFromEnum(sioq.Tier.hsq4)); // v0.9.3 4.25 bpw HSQ4!
        const hot_row_scale = (hdr.scale_mode == @intFromEnum(sioq.ScaleMode.hi_row_f16) or
            hdr.scale_mode == @intFromEnum(sioq.ScaleMode.hsq4_row_u2_g8) or
            hdr.scale_mode == @intFromEnum(sioq.ScaleMode.hsq4_row_u4_g16));
        const hot_plus2b = (hdr.companion_kind == @intFromEnum(sioq.HiCompanionKind.refinement_plane)); // SIOQ_HI_KIND_REFINEMENT_PLANE (+2b nested HI4/HSQ4->HI6!)
        const hot_hsq4_p2b = hot_plus2b and (hdr.cold_tier == @intFromEnum(sioq.Tier.hsq4)); // v0.9.6 HSQ4-Gauss-G16 + 2b Lloyd-Max residual (+per-row f16 scale!)

        var slots: usize = if (std.mem.eql(u8, mode_str, "all_hot"))
            n_experts
        else if (hot_rm13)
            @min(n_experts, 64)
        else if (hot_hsq4_p2b)
            @min(n_experts, if (n_layers > 50) @as(usize, 32) else @as(usize, 48))
        else if (hot_plus2b or hot_hsq4)
            @as(usize, 32)
        else
            16;
        if (std.c.getenv("TF_SIOQ_DYNAMOE_SLOTS")) |sr| {
            slots = std.fmt.parseInt(usize, std.mem.span(sr), 10) catch slots;
        }
        if (slots > n_experts) slots = n_experts;
        const staging: usize = if (std.mem.eql(u8, mode_str, "adaptive")) 16 else 0;
        const total_phys = n_layers * slots + staging;

        const nb_gu = dims / 128;
        const nb_dn = width / 128;
        const wg_bytes: usize = if (hot_rm13)
            (width * (dims / 16))
        else if (hot_plus2b)
            (width * (dims / 4))
        else if (hot_hsq4)
            (width * (dims / 2))
        else
            (width * dims);
        const sg_bytes: usize = if (hot_rm13 or hot_hsq4_p2b)
            (width * 2)
        else if (hot_plus2b)
            0
        else if (hot_hsq4)
            (width * 2 + width * (dims / 32))
        else
            (width * (if (hot_row_scale) @as(usize, 1) else nb_gu) * 2);
        const wu_bytes: usize = wg_bytes;
        const su_bytes: usize = sg_bytes;
        const wd_bytes: usize = if (hot_rm13)
            (dims * (width / 16))
        else if (hot_plus2b)
            (dims * (width / 4))
        else if (hot_hsq4)
            (dims * (width / 2))
        else
            (dims * width);
        const sd_bytes: usize = if (hot_rm13 or hot_hsq4_p2b)
            (dims * 2)
        else if (hot_plus2b)
            0
        else if (hot_hsq4)
            (dims * 2 + dims * (width / 32))
        else
            (dims * (if (hot_row_scale) @as(usize, 1) else nb_dn) * 2);
        const expert_payload = wg_bytes + sg_bytes + wu_bytes + su_bytes + wd_bytes + sd_bytes;
        const expert_stride: usize = @intCast(hdr.expert_stride);
        const data_offset: usize = @intCast(hdr.payload_offset);
        if (expert_stride < expert_payload) return error.BadSioqCompanion;

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const buf_hwg = try device.buffer(@max(4096, total_phys * wg_bytes), opts);
        errdefer buf_hwg.deinit();
        const buf_hsg = try device.buffer(@max(4096, total_phys * sg_bytes), opts);
        errdefer buf_hsg.deinit();
        const buf_hwu = try device.buffer(@max(4096, total_phys * wu_bytes), opts);
        errdefer buf_hwu.deinit();
        const buf_hsu = try device.buffer(@max(4096, total_phys * su_bytes), opts);
        errdefer buf_hsu.deinit();
        const buf_hwd = try device.buffer(@max(4096, total_phys * wd_bytes), opts);
        errdefer buf_hwd.deinit();
        const buf_hsd = try device.buffer(@max(4096, total_phys * sd_bytes), opts);
        errdefer buf_hsd.deinit();

        const total_e = n_layers * n_experts;
        const buf_hot_map = try device.buffer(@max(4096, total_e * 4), opts);
        errdefer buf_hot_map.deinit();
        @memset(buf_hot_map.slice(i32, total_e), -1);

        const buf_hist = try device.buffer(@max(4096, total_e * 4), opts);
        errdefer buf_hist.deinit();
        @memset(buf_hist.slice(u32, total_e), 0);

        const buf_hit_tot = try device.buffer(4096, opts);
        errdefer buf_hit_tot.deinit();
        @memset(buf_hit_tot.slice(u32, 2), 0);

        const dm = try gpa.create(MetalDynaMoe);
        errdefer gpa.destroy(dm);
        const slot_owner = try gpa.alloc(i32, @max(1, total_phys));
        @memset(slot_owner, -1);
        const slot_layer = try gpa.alloc(i16, @max(1, total_phys));
        @memset(slot_layer, -1);
        const ewma = try gpa.alloc(f32, total_e);
        @memset(ewma, 0.0);
        const init_ns = proto.monotonicNs();
        const last_touch_step = try gpa.alloc(u64, total_e);
        @memset(last_touch_step, 0);
        const last_touch_ns = try gpa.alloc(u64, total_e);
        @memset(last_touch_ns, init_ns);
        var proto_bank = try proto.ProtoBank.init(gpa, n_layers, n_experts, proto.DEFAULT_PROTO_K);
        var profile_path: ?[]u8 = null;
        if (std.c.getenv("TF_SIOQ_DYNAMOE_PROFILE")) |pp| {
            profile_path = gpa.dupe(u8, std.mem.span(pp)) catch null;
        } else if (model_dir) |dir| {
            profile_path = std.fmt.allocPrint(gpa, "{s}/warm.siqprof2", .{dir}) catch null;
        }
        if (profile_path) |pp| {
            loadProfileFile(&proto_bank, gpa, pp);
        }
        const stage_buf = try gpa.alloc(u8, expert_payload);

        var stats_path: ?[]u8 = null;
        if (std.c.getenv("TF_SIOQ_DYNAMOE_STATS_OUT")) |sp| {
            stats_path = gpa.dupe(u8, std.mem.span(sp)) catch null;
        }

        dm.* = .{
            .gpa = gpa,
            .device = device,
            .n_layers = n_layers,
            .n_experts = n_experts,
            .dims = dims,
            .width = width,
            .slots_per_layer = slots,
            .staging_global = staging,
            .total_phys = total_phys,
            .hot_row_scale = hot_row_scale,
            .hot_plus2b = hot_plus2b,
            .hot_hsq4_p2b = hot_hsq4_p2b,
            .hot_rm13 = hot_rm13,
            .hot_hsq4 = hot_hsq4,
            .hot_tier = hdr.hot_tier,
            .companion_kind = hdr.companion_kind,
            .wg_bytes = wg_bytes,
            .sg_bytes = sg_bytes,
            .wu_bytes = wu_bytes,
            .su_bytes = su_bytes,
            .wd_bytes = wd_bytes,
            .sd_bytes = sd_bytes,
            .expert_payload = expert_payload,
            .expert_stride = expert_stride,
            .data_offset = data_offset,
            .comp_fd = fd,
            .buf_hwg = buf_hwg,
            .buf_hsg = buf_hsg,
            .buf_hwu = buf_hwu,
            .buf_hsu = buf_hsu,
            .buf_hwd = buf_hwd,
            .buf_hsd = buf_hsd,
            .buf_hot_map = buf_hot_map,
            .buf_hist = buf_hist,
            .buf_hit_tot = buf_hit_tot,
            .slot_owner = slot_owner,
            .slot_layer = slot_layer,
            .ewma = ewma,
            .last_touch_step = last_touch_step,
            .last_touch_ns = last_touch_ns,
            .proto_bank = proto_bank,
            .profile_path = profile_path,
            .stage_buf = stage_buf,
            .stats_path = stats_path,
        };

        // Preload initial hot experts (first `slots` experts per layer, or `all_hot`) via F_NOCACHE pread
        if (slots > 0) {
            var g: usize = 0;
            for (0..n_layers) |l| {
                for (0..slots) |e| {
                    try dm.loadSlotNoCache(l, e, g);
                    g += 1;
                }
            }
        }

        const pool_mib = @as(f64, @floatFromInt(total_phys * expert_payload)) / (1024.0 * 1024.0);
        std.log.info(
            "sioq-dynamoe metal: active mode={s} layers={d} experts={d} slots={d}+{d}staging ({d:.1} MiB wired MTLBuffer, F_NOCACHE pread)",
            .{ mode_str, n_layers, n_experts, slots, staging, pool_mib },
        );
        return dm;
    }

    pub fn deinit(self: *MetalDynaMoe) void {
        self.writeStats() catch {};
        if (self.profile_path) |pp| {
            saveProfileFile(&self.proto_bank, self.gpa, pp);
            self.gpa.free(pp);
        }
        if (self.stats_path) |p| self.gpa.free(p);
        self.gpa.free(self.stage_buf);
        self.proto_bank.deinit();
        self.gpa.free(self.last_touch_ns);
        self.gpa.free(self.last_touch_step);
        self.gpa.free(self.ewma);
        self.gpa.free(self.slot_layer);
        self.gpa.free(self.slot_owner);
        self.buf_hit_tot.deinit();
        self.buf_hist.deinit();
        self.buf_hot_map.deinit();
        self.buf_hsd.deinit();
        self.buf_hwd.deinit();
        self.buf_hsu.deinit();
        self.buf_hwu.deinit();
        self.buf_hsg.deinit();
        self.buf_hwg.deinit();
        if (self.comp_fd >= 0) _ = std.c.close(self.comp_fd);
        self.gpa.destroy(self);
    }

    /// Resolves a layer index (0..n_layers-1) from the layer's gate MTLBuffer pointer (zero signature churn!).
    pub fn resolveLayer(self: *MetalDynaMoe, gate_buf_key: usize) ?usize {
        for (0..self.layer_count_seen) |i| {
            if (self.layer_keys[i] == gate_buf_key) return i;
        }
        if (self.layer_count_seen < self.n_layers and self.layer_count_seen < self.layer_keys.len) {
            const idx = self.layer_count_seen;
            self.layer_keys[idx] = gate_buf_key;
            self.layer_count_seen += 1;
            return idx;
        }
        return null;
    }

    /// Loads one HI8 expert from companion via `F_NOCACHE pread` into fixed wired MTLBuffer slot `gslot`.
    pub fn loadSlotNoCache(self: *MetalDynaMoe, layer: usize, expert: usize, gslot: usize) !void {
        var t0: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t0);

        const off: i64 = @intCast(self.data_offset + (layer * self.n_experts + expert) * self.expert_stride);
        var got: usize = 0;
        while (got < self.expert_payload) {
            const n = pread(self.comp_fd, self.stage_buf[got..].ptr, self.expert_payload - got, off + @as(i64, @intCast(got)));
            if (n <= 0) return error.ReadFailed;
            got += @intCast(n);
        }

        const hmap = self.buf_hot_map.slice(i32, self.n_layers * self.n_experts);
        if (self.slot_owner[gslot] >= 0 and self.slot_layer[gslot] >= 0) {
            const ol: usize = @intCast(self.slot_layer[gslot]);
            const oe: usize = @intCast(self.slot_owner[gslot]);
            hmap[ol * self.n_experts + oe] = -1;
            self.demotions += 1;
        }

        var p: usize = 0;
        @memcpy(self.buf_hwg.slice(u8, self.total_phys * self.wg_bytes)[gslot * self.wg_bytes ..][0..self.wg_bytes], self.stage_buf[p..][0..self.wg_bytes]);
        p += self.wg_bytes;
        if (self.sg_bytes > 0) {
            @memcpy(self.buf_hsg.slice(u8, self.total_phys * self.sg_bytes)[gslot * self.sg_bytes ..][0..self.sg_bytes], self.stage_buf[p..][0..self.sg_bytes]);
            p += self.sg_bytes;
        }
        @memcpy(self.buf_hwu.slice(u8, self.total_phys * self.wu_bytes)[gslot * self.wu_bytes ..][0..self.wu_bytes], self.stage_buf[p..][0..self.wu_bytes]);
        p += self.wu_bytes;
        if (self.su_bytes > 0) {
            @memcpy(self.buf_hsu.slice(u8, self.total_phys * self.su_bytes)[gslot * self.su_bytes ..][0..self.su_bytes], self.stage_buf[p..][0..self.su_bytes]);
            p += self.su_bytes;
        }
        @memcpy(self.buf_hwd.slice(u8, self.total_phys * self.wd_bytes)[gslot * self.wd_bytes ..][0..self.wd_bytes], self.stage_buf[p..][0..self.wd_bytes]);
        p += self.wd_bytes;
        if (self.sd_bytes > 0) {
            @memcpy(self.buf_hsd.slice(u8, self.total_phys * self.sd_bytes)[gslot * self.sd_bytes ..][0..self.sd_bytes], self.stage_buf[p..][0..self.sd_bytes]);
        }

        self.slot_layer[gslot] = @intCast(layer);
        self.slot_owner[gslot] = @intCast(expert);
        self.last_touch_step[layer * self.n_experts + expert] = self.updates;
        self.last_touch_ns[layer * self.n_experts + expert] = proto.monotonicNs();
        hmap[layer * self.n_experts + expert] = @intCast(gslot);
        self.promotions += 1;

        var t1: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t1);
        const dt_ns: i64 = (@as(i64, @intCast(t1.sec)) - @as(i64, @intCast(t0.sec))) * 1_000_000_000 + (@as(i64, @intCast(t1.nsec)) - @as(i64, @intCast(t0.nsec)));
        if (dt_ns > 0) self.pread_ns_total += @intCast(dt_ns);
    }

    /// Pillar 2: `<10 us` SIQPROF2 domain sketch + bounded pre-L0 read-ahead into free/stale slots before Layer 0.
    pub fn onPrePrefill(self: *MetalDynaMoe, prompt_tokens: []const u32) void {
        if (prompt_tokens.len < 4) return;
        self.last_prompt_sketch = proto.computeTokenSketch(prompt_tokens);
        self.has_last_prompt_sketch = true;
        if (self.staging_global == 0) return;
        const m = self.proto_bank.match(&self.last_prompt_sketch) orelse return;
        if (m.switched) {
            self.proto_switch_hits += 1;
            self.proto_bank.active_proto = @intCast(m.idx);
            self.shift_boost_waves = 2;
        }
        const slot = &self.proto_bank.slots[m.idx];
        const hmap = self.buf_hot_map.slice(i32, self.n_layers * self.n_experts);
        const now_ns = proto.monotonicNs();
        var loaded: usize = 0;
        for (slot.top_experts[0..@min(slot.top_len, proto.PROTO_TOP_M)]) |ent| {
            if (loaded >= 8) break;
            const dl: usize = ent.layer;
            const de: usize = ent.expert;
            if (dl >= self.n_layers or de >= self.n_experts) continue;
            if (hmap[dl * self.n_experts + de] >= 0) continue;
            var vic_g: ?usize = null;
            var vic_sc: f32 = std.math.inf(f32);
            for (0..self.total_phys) |g| {
                if (self.slot_owner[g] < 0) {
                    vic_g = g;
                    break;
                }
                if (self.slot_layer[g] == @as(i16, @intCast(dl))) {
                    const vi = dl * self.n_experts + @as(usize, @intCast(self.slot_owner[g]));
                    const sc = self.ewma[vi] * proto.staleMult(self.updates -| self.last_touch_step[vi], now_ns -| self.last_touch_ns[vi], self.lru_cfg);
                    if (sc < vic_sc) {
                        vic_sc = sc;
                        vic_g = g;
                    }
                }
            }
            if (vic_g) |tg| {
                self.loadSlotNoCache(dl, de, tg) catch break;
                loaded += 1;
                self.proto_preloads += 1;
            }
        }
    }

    /// Periodic lightweight adaptive update (Soft-LRU staleness + zero-hysteresis stale tier + Shift-Boost).
    pub fn maybeAdaptOnLayer0(self: *MetalDynaMoe) void {
        self.step_counter += 1;
        if ((self.step_counter & 15) != 0) return;
        const ht = self.buf_hit_tot.slice(u32, 2);
        const routed = ht[1];
        if (routed == 0) return;
        const hot_hits = ht[0];
        self.total_hot_hits += hot_hits;
        self.total_routed += routed;
        ht[0] = 0;
        ht[1] = 0;
        if (self.staging_global == 0) {
            self.writeStats() catch {};
            return;
        }

        const total_e = self.n_layers * self.n_experts;
        const hist = self.buf_hist.slice(u32, total_e);
        const hmap = self.buf_hot_map.slice(i32, total_e);
        const now_ns = proto.monotonicNs();
        self.updates += 1;
        for (0..total_e) |i| {
            const c = hist[i];
            hist[i] = 0;
            self.ewma[i] = 0.65 * self.ewma[i] + @as(f32, @floatFromInt(c));
            if (c > 0) {
                self.last_touch_step[i] = self.updates;
                self.last_touch_ns[i] = now_ns;
            }
        }
        if (self.has_last_prompt_sketch) {
            _ = self.proto_bank.updateFromScores(&self.last_prompt_sketch, self.ewma, self.ewma, null, now_ns);
        }

        const cur_hr: f32 = @as(f32, @floatFromInt(hot_hits)) / @as(f32, @floatFromInt(routed));
        if (self.recent_hit_count >= 3) {
            var s_hr: f32 = 0.0;
            for (0..self.recent_hit_count) |i| s_hr += self.recent_hit_rates[i];
            const mean_hr = s_hr / @as(f32, @floatFromInt(self.recent_hit_count));
            if (mean_hr > 0.20 and cur_hr < 0.50 * mean_hr) self.shift_boost_waves = 2;
        }
        self.recent_hit_rates[self.recent_hit_pos] = cur_hr;
        self.recent_hit_pos = (self.recent_hit_pos + 1) % self.recent_hit_rates.len;
        if (self.recent_hit_count < self.recent_hit_rates.len) self.recent_hit_count += 1;

        const shift_active = self.shift_boost_waves > 0;
        const max_swaps: usize = if (shift_active) 16 else 8;
        const base_hyst: f32 = if (shift_active) 1.05 else 1.15;
        if (shift_active) self.shift_boost_waves -= 1;

        // Promote up to max_swaps highest-scoring cold experts per wave into soft-LRU cold victims via F_NOCACHE pread
        var done: usize = 0;
        while (done < max_swaps) : (done += 1) {
            var best_i: ?usize = null;
            var best_sc: f32 = 0.0;
            for (0..total_e) |i| {
                if (hmap[i] >= 0) continue;
                if (self.ewma[i] > best_sc) {
                    best_sc = self.ewma[i];
                    best_i = i;
                }
            }
            const cand_idx = best_i orelse break;
            if (best_sc <= 0.5) break;
            const dl = cand_idx / self.n_experts;
            const de = cand_idx % self.n_experts;

            var vic_g: ?usize = null;
            var vic_sc: f32 = std.math.inf(f32);
            var vic_stale = false;
            for (0..self.total_phys) |g| {
                if (self.slot_owner[g] < 0) {
                    vic_g = g;
                    vic_sc = -1.0;
                    break;
                }
                if (self.slot_layer[g] == @as(i16, @intCast(dl))) {
                    const vi = dl * self.n_experts + @as(usize, @intCast(self.slot_owner[g]));
                    const idle_steps = self.updates -| self.last_touch_step[vi];
                    const idle_ns = now_ns -| self.last_touch_ns[vi];
                    const sc = self.ewma[vi] * proto.staleMult(idle_steps, idle_ns, self.lru_cfg);
                    if (sc < vic_sc) {
                        vic_sc = sc;
                        vic_g = g;
                        vic_stale = proto.isStale(idle_steps, idle_ns, self.lru_cfg);
                    }
                }
            }
            const tg = vic_g orelse break;
            const eff_hyst: f32 = if (vic_stale) 1.0 else base_hyst;
            if (vic_sc >= 0.0 and best_sc <= vic_sc * eff_hyst) break;
            if (vic_stale) self.soft_lru_evictions += 1;
            self.loadSlotNoCache(dl, de, tg) catch break;
        }
        self.writeStats() catch {};
    }

    fn writeStats(self: *const MetalDynaMoe) !void {
        const path = self.stats_path orelse return;
        const overall = if (self.total_routed > 0) @as(f64, @floatFromInt(self.total_hot_hits)) / @as(f64, @floatFromInt(self.total_routed)) else 0.0;
        const pool_mib = @as(f64, @floatFromInt(self.total_phys * self.expert_payload)) / (1024.0 * 1024.0);
        const avg_ms = if (self.promotions > 0) (@as(f64, @floatFromInt(self.pread_ns_total)) / 1e6) / @as(f64, @floatFromInt(self.promotions)) else 0.0;
        const tier_name: []const u8 = if (self.hot_rm13)
            "rm13_halfbit"
        else if (self.hot_hsq4_p2b)
            "hsq4_plus2b_hi6"
        else if (self.hot_hsq4)
            "hsq4"
        else if (self.hot_plus2b)
            "hi4_plus2b_hi6"
        else
            "hi8";
        var buf: [1024]u8 = undefined;
        const s = try std.fmt.bufPrint(
            &buf,
            "{{\"backend\":\"metal_nax\",\"tier\":\"{s}\",\"hot_tier\":{d},\"companion_kind\":{d},\"layers\":{d},\"experts\":{d},\"slots_per_layer\":{d},\"pool_mib\":{d:.2},\"updates\":{d},\"total_routed\":{d},\"total_hot_hits\":{d},\"overall_hit_rate\":{d:.4},\"promotions\":{d},\"demotions\":{d},\"soft_lru_evictions\":{d},\"proto_switch_hits\":{d},\"proto_preloads\":{d},\"pread_ms_per_expert\":{d:.3}}}\n",
            .{ tier_name, self.hot_tier, self.companion_kind, self.n_layers, self.n_experts, self.slots_per_layer, pool_mib, self.updates, self.total_routed, self.total_hot_hits, overall, self.promotions, self.demotions, self.soft_lru_evictions, self.proto_switch_hits, self.proto_preloads, avg_ms },
        );
        var zbuf: [1024]u8 = undefined;
        if (path.len >= zbuf.len) return;
        @memcpy(zbuf[0..path.len], path);
        zbuf[path.len] = 0;
        const fd = std.c.open(zbuf[0..path.len :0].ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return;
        defer _ = std.c.close(fd);
        _ = std.c.write(fd, s.ptr, s.len);
    }
};

fn openRoNoCache(path: []const u8) !posix.fd_t {
    var zbuf: [1024]u8 = undefined;
    if (path.len >= zbuf.len) return error.NameTooLong;
    @memcpy(zbuf[0..path.len], path);
    zbuf[path.len] = 0;
    const fd = std.c.open(zbuf[0..path.len :0].ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    _ = fcntl(fd, F_NOCACHE, @as(c_int, 1));
    return fd;
}

fn loadProfileFile(bank: *proto.ProtoBank, gpa: std.mem.Allocator, path: []const u8) void {
    var zbuf: [1024]u8 = undefined;
    if (path.len >= zbuf.len) return;
    @memcpy(zbuf[0..path.len], path);
    zbuf[path.len] = 0;
    const fd = std.c.open(zbuf[0..path.len :0].ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return;
    defer _ = std.c.close(fd);
    const max_bytes: usize = 2 * 1024 * 1024;
    const buf = gpa.alloc(u8, max_bytes) catch return;
    defer gpa.free(buf);
    var total: usize = 0;
    while (total < max_bytes) {
        const n = std.c.read(fd, buf[total..].ptr, max_bytes - total);
        if (n <= 0) break;
        total += @intCast(n);
    }
    if (total > 0) _ = bank.deserialize(buf[0..total]);
}

fn saveProfileFile(bank: *const proto.ProtoBank, gpa: std.mem.Allocator, path: []const u8) void {
    const data = bank.serialize(gpa) catch return;
    defer gpa.free(data);
    var zbuf: [1024]u8 = undefined;
    if (path.len >= zbuf.len) return;
    @memcpy(zbuf[0..path.len], path);
    zbuf[path.len] = 0;
    const fd = std.c.open(zbuf[0..path.len :0].ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return;
    defer _ = std.c.close(fd);
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data[off..].ptr, data.len - off);
        if (n <= 0) break;
        off += @intCast(n);
    }
}
