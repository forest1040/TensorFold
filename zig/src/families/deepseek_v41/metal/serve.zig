//! DeepSeek-V4.1 on Metal as the lanes serve it (serve_lanes.Model): the target, DSpark's pass, costs and hooks.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const host = @import("dsv41");
const weights = @import("weights.zig");
const dspark = @import("dspark.zig");
const prompt = @import("prompt.zig");
const target_ = @import("target.zig");
const pass_ = @import("pass.zig");
const early_ = @import("early.zig");
const pipelines = @import("pipelines.zig");
const vision_prepare = @import("vision_prepare.zig");
const pool = @import("pool.zig");
const pool_bufs = @import("pool_bufs.zig");
const snapshots = @import("snapshots.zig");
const kv = @import("kv.zig");
const calib = @import("calib.zig");
const round_prof = @import("round_prof.zig");
const environment = @import("sys").environment;

const serve_lanes = host.serve_lanes;
const iface = host.iface;
const lanes_ = host.lanes;
const api = host.api;
const Allocator = std.mem.Allocator;

pub const env_prefix_disk_dir = "TF_DSV41_PREFIX_DISK_DIR";

/// Resolve `--prompt-cache-dir` with `TF_DSV41_PREFIX_DISK_DIR` fallback (`null` = pure in-RAM).
pub fn resolvePromptCacheDirWithEnv(flag: ?[]const u8, env_val: ?[]const u8) ?[]const u8 {
    if (flag) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0) return s;
    }
    if (env_val) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0) return s;
    }
    return null;
}

/// Resolve `--prompt-cache-dir` from an explicit flag or process `TF_DSV41_PREFIX_DISK_DIR` (`null` = pure in-RAM).
pub fn resolvePromptCacheDir(flag: ?[]const u8) ?[]const u8 {
    const env_val: ?[]const u8 = if (std.c.getenv(env_prefix_disk_dir)) |raw| std.mem.span(raw) else null;
    return resolvePromptCacheDirWithEnv(flag, env_val);
}

/// The parts a served model borrows; `owner` (boot.zig's model, or a test's rig) is closed after them.
pub const Parts = struct {
    env: target_.Env,
    top: *const weights.Top,
    /// the drafter's weights (null: serial windows, no drafts)
    dspark: ?*const dspark.Weights,
    owner: ?Owner = null,
    /// the weights' residency owner the target's buffers join (null: none join)
    resident: ?*mtl.resident.Resident = null,
    /// what a request's images may hold (null: the server is told of no image input)
    images: ?Images = null,
    /// optional MCDMA RoCE front-stage client for disaggregated EXL3 tail serving (ownership transfers to Target)
    front: ?*host.front_rpc.Client = null,
};

/// Image input as served: the decoder's io and a request's limits.
pub const Images = struct { io: std.Io, tokens: u32 = 4096, count: u32 = 4 };

pub const Owner = struct { ctx: *anyopaque, close: *const fn (ctx: *anyopaque) void };

/// Slot precedence: a stage link is one seat; a fixed --parallel wins; else TF_DSV41_SLOTS may override.
pub fn resolveSlots(stage_link_set: bool, lanes_fixed: bool, lanes: u32, env_slots: ?u32) u32 {
    if (stage_link_set) return 1;
    const asked = if (!lanes_fixed) env_slots orelse lanes else lanes;
    return @max(1, @min(asked, 16));
}

/// Budget ceiling for `logBudget`: the active residency load limit when wired, else Apple Silicon's
/// `min(maxWorkingSet - 10 GiB, 92% RAM)` (matching `model_weights.safeResidencyLimit`), falling back to 70% RAM / 230 GiB.
pub fn budgetCeiling(resident_limit: ?u64, max_working_set: u64, total_ram: ?u64) u64 {
    const GiB: u64 = 1 << 30;
    const headroom: u64 = 10 * GiB;
    if (resident_limit) |lim| return if (total_ram) |ram| @min(lim, ram) else lim;
    if (max_working_set > headroom) {
        const ws = max_working_set - headroom;
        if (total_ram) |ram| {
            const by_ram = (std.math.mul(u64, ram, 92) catch return ws) / 100;
            return @min(ws, by_ram);
        }
        return ws;
    }
    if (total_ram) |ram| return (std.math.mul(u64, ram, 70) catch return 230 * GiB) / 100;
    return 230 * GiB;
}

/// Peak after one reading: a reset restarts at the live value, else the high-water mark climbs.
pub fn updatePeak(peak: *u64, used: u64, reset_peak: bool) u64 {
    if (reset_peak) {
        peak.* = used;
        return used;
    }
    peak.* = @max(peak.*, used);
    return peak.*;
}

pub const Options = struct {
    slots: u32 = 4,
    limit: u32,
    /// DSpark's pass when the checkpoint has one (false: serial windows through the same lanes)
    drafts: bool = true,
    cache_bytes: u64 = 0,
    prompt: prompt.Opts = .{},
    /// prompts a chunk at a time between the other streams' rounds (serve_lanes.stepsFromEnv); false: whole prompts
    steps: bool = false,
    /// --decode-share (serve_lanes.Model.decode_share)
    decode_share: ?f64 = null,
    /// greedy windows' next passes queued behind them (the lanes' speculative pass, on unless TF_DSV41_SPEC_DRAFT=0)
    early: bool = true,
    /// drafts on the GPU over the whole vocabulary (TF_DSV41_MARKOV_GPU, on by default at boot)
    gpu_chain: bool = false,
    /// top-K GPU Markov chain width for filtered sampling (TF_DSV41_MARKOV_TOPK; 0: full-vocab; 1..256: top-K)
    markov_topk: u32 = 64,
    /// the drafts of a pass after a window that verified fewer (0: every pass makes the config's block)
    narrow: u32 = 0,
    /// TF_DSV41_POOL_TOKENS: the slots share one pool of positions (null: `limit` positions a slot)
    pool: ?pool.Setting = null,
    /// the device and weights a stored cost table is specific to (0: none named)
    identity: u64 = 0,
    /// time each decode round and the drafter's passes (TF_DSV41_ROUND_PROF)
    round_prof: bool = false,
    /// log 3-node disaggregated front RDMA + tail GPU timings (TF_DSV41_3NODE_TIMING)
    front_timing: bool = false,
    /// --prompt-cache-dir: segmented on-disk radix prefix cache dir (null falls back to TF_DSV41_PREFIX_DISK_DIR; unset = pure in-RAM)
    prompt_cache_dir: ?[]const u8 = null,
};

/// A position's draft candidates the pass keeps (the shape the lanes size their buffers by).
const candidates = 64;

/// EXL3 verifies at most eight rows: the fast-decode contract's `rows <= 8` and a block drafter's block + 1.
pub const exl3_forward_rows: u32 = 8;

/// The widest decode window a pack may verify: eight for EXL3, the release's sixteen otherwise.
pub fn forwardRows(c: *const host.config.Config) u32 {
    return if (c.format == .exl3) @min(pipelines.max_rows, exl3_forward_rows) else pipelines.max_rows;
}

pub const Metal = struct {
    a: Allocator,
    parts: Parts,
    opt: Options,
    t: *target_.Target,
    dp: ?*dspark.Pass = null,
    /// the idle ticker's target: the weights' residency set (the target's buffers joined it), on a queue of its own
    warm: ?mtl.keepalive.Target = null,
    ad: pass_.Pass = undefined,
    early: ?*early_.Early = null,
    rp: ?*round_prof.RoundProf = null,
    prep: Prep = undefined,
    /// the highest device allocation seen by the memory hook
    peak: u64 = 0,
    /// optional segmented on-disk radix prefix pool (`--prompt-cache-dir` / `TF_DSV41_PREFIX_DISK_DIR`; null = pure in-RAM)
    radix_prefix: ?*pool.PrefixPool = null,
    /// isolated segmented on-disk radix prefix pool for dual-model runtime LoRA alias slots (null when unused)
    lora_radix_prefix: ?*pool.PrefixPool = null,
    /// in-flight shared-prefix donor tracker partitioned by adapter_tag (`P9` waiter coalescing)
    inflight: snapshots.InflightCoalescer = .{},

    const Prep = struct { io: std.Io, cfg: @import("vision.zig").Config };

    const SnapBlobHead = extern struct {
        magic: u64 = 0x314E534D34565344, // "DSV4MSN1"
        bytes_len: u64,
        taps_len: u64,
        logits_len: u64,
    };

    fn loraRadixDir(buf: []u8, disk_dir: []const u8, cache_tag: u64) ![]const u8 {
        const trimmed = if (disk_dir.len > 1) std.mem.trimEnd(u8, disk_dir, "/") else disk_dir;
        return std.fmt.bufPrint(buf, "{s}/lora_{x:0>16}", .{ trimmed, cache_tag });
    }

    fn radixConfigFor(c: *const host.config.Config, identity: u64, cache_bytes: u64, disk_dir: []const u8, lora_digest: ?[32]u8) pool.radix_cache.Config {
        var model_hash: [32]u8 = undefined;
        var mh = std.crypto.hash.sha2.Sha256.init(.{});
        mh.update(std.mem.asBytes(&identity));
        mh.update(std.mem.asBytes(&c.layers));
        mh.update(std.mem.asBytes(&c.hidden));
        mh.update(std.mem.asBytes(&c.vocab));
        mh.update(std.mem.asBytes(&c.head_dim));
        if (lora_digest) |ld| {
            mh.update("dsv41-lora-radix-v1\x00");
            mh.update(&ld);
        }
        mh.final(&model_hash);

        var abi_hash: [32]u8 = undefined;
        var ah = std.crypto.hash.sha2.Sha256.init(.{});
        ah.update("dsv41-metal-radix-prefix-v1");
        ah.update(std.mem.asBytes(&c.layers));
        ah.update(std.mem.asBytes(&c.head_dim));
        ah.update(std.mem.asBytes(&c.window));
        const ikb: u32 = kv.index_key_bytes;
        ah.update(std.mem.asBytes(&ikb));
        const prow: u32 = @intCast(kv.poolRowBytes(c));
        ah.update(std.mem.asBytes(&prow));
        const seg_tok: u32 = pool.block;
        ah.update(std.mem.asBytes(&seg_tok));
        ah.final(&abi_hash);

        var tok_hash: [32]u8 = undefined;
        var th = std.crypto.hash.sha2.Sha256.init(.{});
        th.update("dsv41-tokenizer");
        th.update(std.mem.asBytes(&c.vocab));
        th.final(&tok_hash);

        const q5_fmt: u8 = if (kv.q5Enabled()) 5 else 1;
        var kvp: core.sioq_loader.KvProfile = .{
            .global_k_fmt = q5_fmt,
            .global_v_fmt = q5_fmt,
            .swa_kv_fmt = 1,
            .flags = 0,
            .auto_q8_ctx_thr = 0,
            .swa_window = c.window,
            .profile_crc32c = 0,
        };
        kvp.profile_crc32c = kvp.computeCrc();

        return .{
            .segment_tokens = pool.block,
            .ram_cap_bytes = cache_bytes,
            .disk_dir = disk_dir,
            .model_hash = model_hash,
            .engine_kv_abi_hash = abi_hash,
            .tokenizer_template_hash = tok_hash,
            .kv_profile = kvp,
            .num_layers = c.layers,
            .num_kv_heads = 1,
            .head_dim = c.head_dim,
        };
    }

    pub fn open(a: Allocator, parts: Parts, opt_in: Options) !*Metal {
        var opt = opt_in;
        if (std.c.getenv("TF_DSV41_PROMPT_CHUNK")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.fmt.parseInt(u32, s, 10)) |v| {
                if (v >= 256 and v <= 16384 and (v % 64) == 0) opt.prompt.chunk = v;
            } else |_| {}
        }
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        m.* = .{ .a = a, .parts = parts, .opt = opt, .t = undefined };
        m.t = try target_.Target.init(a, parts.env, .{ .slots = opt.slots, .limit = opt.limit, .prompt = opt.prompt, .cache_bytes = opt.cache_bytes, .identity = opt.identity, .resident = parts.resident, .pool = opt.pool, .front = parts.front, .front_timing = opt.front_timing });
        errdefer m.t.deinit();
        if (kv.q5Enabled()) {
            const per_pos = pool_bufs.bytesPerBlock(parts.env.c) / pool.block;
            std.log.info("dsv41 kv_q5: opt-in Hadamard H32 Q5_G32 KV + Sink-4/Win-128 active ({d} B/row, {d} B/pos vs 2730 B/pos BF16; SIQKVMN1={s})", .{
                kv.poolRowBytes(parts.env.c),
                per_pos,
                if (parts.env.model.kv_mean != null) "loaded" else "absent(0-ULP no-op)",
            });
        }
        if (opt.cache_bytes > 0) {
            if (resolvePromptCacheDir(opt.prompt_cache_dir)) |disk_dir| {
                const lora_opt = parts.env.lora;
                const dedicated_lora = if (lora_opt) |la| la.alias == null else false;
                const dual_lora = if (lora_opt) |la| la.alias != null else false;
                const lora_cap: u64 = if (dual_lora) opt.cache_bytes / 2 else opt.cache_bytes;
                const base_cap: u64 = if (dual_lora) opt.cache_bytes - lora_cap else opt.cache_bytes;

                var primary_dir_buf: [1024]u8 = undefined;
                const primary_dir: []const u8 = if (dedicated_lora)
                    (loraRadixDir(&primary_dir_buf, disk_dir, lora_opt.?.cache_tag) catch disk_dir)
                else
                    disk_dir;
                const primary_lora_digest: ?[32]u8 = if (dedicated_lora) lora_opt.?.cache_digest else null;
                const rcfg = radixConfigFor(parts.env.c, opt.identity, base_cap, primary_dir, primary_lora_digest);
                if (pool.PrefixPool.init(a, opt.slots, rcfg)) |rp| {
                    m.radix_prefix = rp;
                    if (m.t.pool) |*p| p.attachPrefixPool(rp);
                    const st = rp.stats();
                    if (!@import("builtin").is_test) std.log.info(
                        "dsv41 metal: segmented radix prefix cache active at {s} (segment={d} tok, warm_disk_segs={d}, rejected={d})",
                        .{ primary_dir, pool.block, st.scan_loaded, st.scan_rejected },
                    );
                } else |err| {
                    if (!@import("builtin").is_test) std.log.warn(
                        "dsv41 metal: failed to open radix prefix cache at {s} ({s}); falling back to RAM-only cache",
                        .{ primary_dir, @errorName(err) },
                    );
                }

                if (dual_lora and lora_cap > 0) {
                    const la = lora_opt.?;
                    var lora_dir_buf: [1024]u8 = undefined;
                    if (loraRadixDir(&lora_dir_buf, disk_dir, la.cache_tag)) |lora_dir| {
                        const lcfg = radixConfigFor(parts.env.c, opt.identity, lora_cap, lora_dir, la.cache_digest);
                        if (pool.PrefixPool.init(a, opt.slots, lcfg)) |lrp| {
                            m.lora_radix_prefix = lrp;
                            const st = lrp.stats();
                            if (!@import("builtin").is_test) std.log.info(
                                "dsv41 metal: LoRA segmented radix prefix cache active at {s} (segment={d} tok, warm_disk_segs={d}, rejected={d})",
                                .{ lora_dir, pool.block, st.scan_loaded, st.scan_rejected },
                            );
                        } else |err| {
                            if (!@import("builtin").is_test) std.log.warn(
                                "dsv41 metal: failed to open LoRA radix prefix cache at {s} ({s}); LoRA will use RAM/snapshot cache",
                                .{ lora_dir, @errorName(err) },
                            );
                        }
                    } else |_| {}
                }
            }
        }
        errdefer {
            if (m.lora_radix_prefix) |lrp| {
                lrp.deinit();
                m.lora_radix_prefix = null;
            }
            if (m.radix_prefix) |rp| {
                if (m.t.pool) |*p| p.attachPrefixPool(null);
                rp.deinit();
                m.radix_prefix = null;
            }
        }
        if (opt.round_prof) {
            // a diagnostic: without memory for it the server runs unprofiled
            m.rp = round_prof.RoundProf.init(a) catch null;
            m.t.prof = m.rp;
        }
        errdefer if (m.rp) |p| p.deinit();
        const e = parts.env;
        if (opt.drafts) if (parts.dspark) |w| {
            m.dp = try dspark.Pass.init(a, e.device, e.queue, e.c, e.p, e.s, e.tables, parts.top, w, .{ .slots = opt.slots, .candidates = @min(candidates, e.c.vocab), .gpu_chain = opt.gpu_chain, .markov_topk = opt.markov_topk, .narrow = opt.narrow });
            errdefer m.dp.?.deinit();
            m.dp.?.soft_target = m.t;
            m.ad = .{ .x = m.dp.?, .t = m.t };
            if (opt.early) m.early = try early_.Early.init(a, m.dp.?);
            m.ad.early = m.early;
            m.t.behind = m.ad.behind();
            m.dp.?.prof = m.rp;
        };
        try m.holdWarm();
        m.logBudget() catch |err| std.log.warn("dsv41 budget: {t}", .{err});
        return m;
    }

    /// The idle ticker's target: macOS unwires an idle model in 1-2 s and a request then re-wires all of it first.
    fn holdWarm(m: *Metal) !void {
        const r = m.parts.resident orelse return;
        var t = r.target();
        // a plain queue of its own: the ticker's thread never commits on the family's queue mid-round
        t.queue = try m.parts.env.device.queue();
        m.warm = t;
    }

    /// The server's ticker target (null without a residency owner): idle ticks, and probes while a long prompt runs.
    pub fn keepalive(m: *Metal) ?api.keepalive.Target {
        return if (m.warm != null) .{ .ctx = &m.warm.?, .tick = mtl.keepalive.Target.tick, .probe = mtl.keepalive.Target.busy } else null;
    }

    /// The lanes' view: one slot a stream, rows of 16 a forward, the release's DSpark shape on one device.
    pub fn model(m: *Metal) serve_lanes.Model {
        const dshape = m.dsparkShape();
        return .{
            .ptr = m,
            .vision = m.vision(),
            .name = "dsv41-metal",
            .slots = m.opt.slots,
            .limit = m.opt.limit,
            .world = 1,
            .prefill_step = m.opt.prompt.chunk,
            .forward_rows = forwardRows(m.parts.env.c),
            .shape = dshape,
            .target = targetFn,
            .pass = passFn,
            .draft_kv = if (m.dp) |d| .{ .bytes = d.rings.len * d.rings[0].length(), .dtype = .bf16, .scope = .rank } else null,
            .calibrate = calibrate,
            .spec_default = m.early != null,
            .spec_nucleus_default = m.early != null,
            .memory = .{ .ctx = m, .read = memory },
            .health = .{ .ctx = m, .read = healthy },
            .keepalive = m.keepalive(),
            .close = close,
            // a cost table measured on this machine (TF_DSV41_CALIB or TF_DSV41_CALIB_FILE), else the defaults
            .calib_id = m.opt.identity,
            .calib = knobs(),
            .steps = m.opt.steps,
            .decode_share = m.opt.decode_share,
            .prompt_cache = m.opt.cache_bytes > 0,
            .lora_cache_isolated = m.parts.env.lora != null,
            .kv_xfer = if (host.sioq_kv_xfer.isEnabled() and m.t.front == null) .{ .ctx = m, .export_kv = exportKvFn } else null,
        };
    }

    fn exportKvFn(ctx: *anyopaque, gpa: Allocator, prompt_ids: []const u32, lora_active: bool, compact_fp8: bool) anyerror!api.KvXferExport {
        return self(ctx).t.exportSioqKv(gpa, prompt_ids, lora_active, compact_fp8);
    }

    /// The server's image input: PNG, JPEG or WebP bytes to the tower's patches (null: no tower, or no limits given).
    fn vision(m: *Metal) ?api.Vision {
        const v = m.parts.env.vision orelse return null;
        const lim = m.parts.images orelse return null;
        m.prep = .{ .io = lim.io, .cfg = v.w.cfg };
        return .{ .ctx = &m.prep, .prepare = prepare, .image_token = v.w.cfg.image_token_id, .image_tokens = lim.tokens, .max_images = lim.count, .explain = explain };
    }

    /// The server's words for this family's prepare errors it cannot word.
    fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.TooFewTokens => "the visual-token budget is too small",
            else => null,
        };
    }

    fn prepare(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const p: *const Prep = @ptrCast(@alignCast(ctx));
        const got = try vision_prepare.prepare(p.io, a, bytes, max_tokens, p.cfg);
        return .{ .pixels = got.pixels, .gh = got.gh, .gw = got.gw, .tokens = got.tokens, .hash = got.hash };
    }

    fn dsparkShape(m: *const Metal) host.dspark.Shape {
        const c = m.parts.env.c;
        return .{ .block = c.dspark_block, .noise = c.dspark_noise_token, .window = c.window, .rank = c.dspark_markov_rank, .hidden = c.hidden, .candidates = @min(candidates, c.vocab) };
    }

    /// TF_DSV41_CALIB and its neighbours; unset or blank keeps TF_DSV41_CALIB_FILE when set, else defaults.
    fn knobs() host.calib_env.Knobs {
        var k = host.calib_env.Knobs.fromEnv();
        const no_mode = std.mem.trim(u8, k.mode orelse "", " \t\r\n").len == 0;
        const no_file = std.mem.trim(u8, k.file orelse "", " \t\r\n").len == 0;
        if (no_mode and no_file) k.mode = "default";
        return k;
    }

    fn self(ctx: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ctx));
    }

    fn radixPoolFor(m: *const Metal, adapter_tag: u64) ?*pool.PrefixPool {
        if (adapter_tag == 0) {
            // In dedicated LoRA mode (alias == null), `m.radix_prefix` is LoRA-namespaced, never base.
            if (m.parts.env.lora) |la| if (la.alias == null) return null;
            return m.radix_prefix;
        }
        if (m.lora_radix_prefix) |lrp| return lrp;
        // Dedicated LoRA mode (alias == null): single `m.radix_prefix` is LoRA-namespaced.
        if (m.parts.env.lora) |la| {
            if (la.alias == null and adapter_tag == la.cache_tag) return m.radix_prefix;
        }
        return null;
    }

    fn targetFn(ctx: *anyopaque) iface.Target {
        const m = self(ctx);
        if (m.radix_prefix == null and m.lora_radix_prefix == null) return m.t.target();
        return .{ .ptr = m, .vtable = if (m.t.front != null) &radix_tail_vtable else &radix_full_vtable };
    }

    const radix_full_vtable: iface.Target.VTable = .{
        .prefill = radixPrefill,
        .window = radixWindow,
        .keep = radixKeep,
        .taps = radixTaps,
        .release = radixRelease,
        .resumed = radixResumed,
        .history = radixHistory,
        .begin = radixBegin,
        .piece = radixPiece,
        .finish = radixFinish,
        .images = radixImages,
        .lora = radixLora,
        .admit = radixAdmit,
        .warm = radixWarm,
        .first_mask = radixFirstMask,
        .scored_prompt = radixScoredPrompt,
        .prompt_rows = radixPromptRows,
        .skip_draft = radixSkipDraft,
        .hold_copies = radixHoldCopies,
        .arm_allowed = radixArmAllowed,
    };

    const radix_tail_vtable: iface.Target.VTable = .{
        .prefill = radixPrefill,
        .window = radixWindow,
        .keep = radixKeep,
        .taps = radixTaps,
        .release = radixRelease,
        .resumed = radixResumed,
        .history = radixHistory,
        .images = radixImages,
        .lora = radixLora,
    };

    fn encodeSnapBlob(a: Allocator, bytes: []const u8, taps: []const u16, logits: ?[]const f32) ![]u8 {
        const l_len: usize = if (logits) |l| l.len else 0;
        const head: SnapBlobHead = .{
            .bytes_len = bytes.len,
            .taps_len = taps.len,
            .logits_len = l_len,
        };
        const total = @sizeOf(SnapBlobHead) + bytes.len + taps.len * 2 + l_len * 4;
        const out = try a.alloc(u8, total);
        var off: usize = 0;
        @memcpy(out[off..][0..@sizeOf(SnapBlobHead)], std.mem.asBytes(&head));
        off += @sizeOf(SnapBlobHead);
        if (bytes.len > 0) {
            @memcpy(out[off..][0..bytes.len], bytes);
            off += bytes.len;
        }
        if (taps.len > 0) {
            @memcpy(out[off..][0 .. taps.len * 2], std.mem.sliceAsBytes(taps));
            off += taps.len * 2;
        }
        if (logits) |l| {
            @memcpy(out[off..][0 .. l.len * 4], std.mem.sliceAsBytes(l));
        }
        return out;
    }

    fn hydrateSnapshotFromRadix(m: *Metal, slot: u32, ids: []const u32) void {
        if (slot >= m.t.slots.len or ids.len < pool.block) return;
        const s = &m.t.slots[slot];
        if (s.prompt_rows_mode) return;
        if (!m.t.cache.on()) return;
        const adapter_tag = m.t.slotAdapterTag(s);
        const rp = m.radixPoolFor(adapter_tag) orelse return;

        var match = rp.matchPrefix(ids) catch return;
        defer match.deinit(m.a);
        if (match.matched_tokens == 0 or match.segment_ids.len == 0) return;

        // Pin active serving slot prefix segments against eviction.
        rp.pinSeat(slot, match.segment_ids) catch {};

        const prefix = ids[0..match.matched_tokens];
        // Skip hydration if `m.t.cache` already holds an entry covering this prefix under the same adapter tag in RAM.
        for (m.t.cache.entries.items) |e| {
            if (e.adapter_tag == adapter_tag and e.ids.len == prefix.len and std.mem.eql(u32, e.ids, prefix)) return;
        }

        const deepest_sid = match.segment_ids[match.segment_ids.len - 1];
        const blob = (rp.loadSegment(deepest_sid) catch return) orelse return;
        if (blob.len < @sizeOf(SnapBlobHead)) return;

        var head: SnapBlobHead = undefined;
        @memcpy(std.mem.asBytes(&head), blob[0..@sizeOf(SnapBlobHead)]);
        if (head.magic != (SnapBlobHead{ .bytes_len = 0, .taps_len = 0, .logits_len = 0 }).magic) return;
        const b_len: usize = @intCast(head.bytes_len);
        const t_len: usize = @intCast(head.taps_len);
        const l_len: usize = @intCast(head.logits_len);
        const expected = @sizeOf(SnapBlobHead) + b_len + t_len * 2 + l_len * 4;
        if (blob.len != expected) return;

        const st = &m.t.cache;
        const need: u64 = prefix.len * 4 + b_len + t_len * 2 + l_len * 4;
        if (need > st.cap) return;

        while (st.held + need > st.cap and st.entries.items.len > 0) {
            var old_idx: usize = 0;
            for (st.entries.items, 0..) |e, i| {
                if (e.tick < st.entries.items[old_idx].tick) old_idx = i;
            }
            const dropped = st.entries.swapRemove(old_idx);
            const drop_sz: u64 = dropped.ids.len * 4 + dropped.bytes.len + dropped.taps.len * 2 + if (dropped.logits) |l| l.len * 4 else 0;
            st.held -|= drop_sz;
            if (st.arc) |*arc| arc.remove(dropped.key_tag);
            st.a.free(dropped.ids);
            st.a.free(dropped.bytes);
            st.a.free(dropped.taps);
            if (dropped.logits) |l| st.a.free(l);
            st.a.destroy(dropped);
        }

        const e = st.a.create(snapshots.Entry) catch return;
        errdefer st.a.destroy(e);
        const ids_copy = st.a.dupe(u32, prefix) catch return;
        errdefer st.a.free(ids_copy);
        const bytes_copy = st.a.alloc(u8, b_len) catch return;
        errdefer st.a.free(bytes_copy);
        const taps_copy = st.a.alloc(u16, t_len) catch return;
        errdefer st.a.free(taps_copy);
        var logits_copy: ?[]f32 = null;
        errdefer if (logits_copy) |lc| st.a.free(lc);

        var off: usize = @sizeOf(SnapBlobHead);
        if (b_len > 0) {
            @memcpy(bytes_copy, blob[off..][0..b_len]);
            off += b_len;
        }
        if (t_len > 0) {
            @memcpy(std.mem.sliceAsBytes(taps_copy), blob[off..][0 .. t_len * 2]);
            off += t_len * 2;
        }
        if (l_len > 0) {
            const lc = st.a.alloc(f32, l_len) catch return;
            @memcpy(std.mem.sliceAsBytes(lc), blob[off..][0 .. l_len * 4]);
            logits_copy = lc;
        }

        const key_tag = st.keyFor(prefix, adapter_tag).tag64();

        st.tick += 1;
        e.* = .{
            .ids = ids_copy,
            .key_tag = key_tag,
            .adapter_tag = adapter_tag,
            .bytes = bytes_copy,
            .taps = taps_copy,
            .logits = logits_copy,
            .tick = st.tick,
        };
        st.entries.append(st.a, e) catch {
            st.a.free(ids_copy);
            st.a.free(bytes_copy);
            st.a.free(taps_copy);
            if (logits_copy) |lc| st.a.free(lc);
            st.a.destroy(e);
            return;
        };
        st.held += need;
        if (st.arc) |*arc| arc.recordInsert(key_tag, need);
    }

    fn captureSlotToRadix(m: *Metal, slot: u32, pin_slot: bool) void {
        if (slot >= m.t.slots.len) return;
        const s = &m.t.slots[slot];
        if (s.prompt_rows_mode) return;
        const adapter_tag = m.t.slotAdapterTag(s);
        const rp = m.radixPoolFor(adapter_tag) orelse return;
        const hist = s.hist.items;
        if (hist.len < pool.block) return;

        // Index any segment-aligned cached snapshot entries matching prefixes of this slot's history under this adapter tag.
        for (m.t.cache.entries.items) |e| {
            if (e.adapter_tag != adapter_tag) continue;
            if (e.ids.len == 0 or e.ids.len > hist.len or !std.mem.eql(u32, e.ids, hist[0..e.ids.len])) continue;
            const aligned_raw = (e.ids.len % pool.block) == 0;
            const aligned_alias = if (e.alias_ids) |al| (al.len >= pool.block and (al.len % pool.block) == 0) else false;
            if (!aligned_raw and !aligned_alias) continue;
            const blob = encodeSnapBlob(m.a, e.bytes, e.taps, e.logits) catch continue;
            defer m.a.free(blob);
            if (aligned_raw) _ = rp.insertSegment(e.ids, blob) catch {};
            if (aligned_alias) _ = rp.insertSegment(e.alias_ids.?, blob) catch {};
        }

        if (pin_slot) {
            var match = rp.matchPrefix(hist) catch return;
            defer match.deinit(m.a);
            if (match.segment_ids.len > 0) rp.pinSeat(slot, match.segment_ids) catch {};
        }
    }

    fn monotonicSeconds() f64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) / 1e9;
    }

    fn radixPrefill(ctx: *anyopaque, slot: u32, ids: []const u32, smp: ?lanes_.Sampling, draw: u64) anyerror!u32 {
        const m = self(ctx);
        const adapter_tag = if (slot < m.t.slots.len) m.t.slotAdapterTag(&m.t.slots[slot]) else 0;
        m.inflight.register(m.a, slot, adapter_tag, ids, monotonicSeconds()) catch {};
        defer m.inflight.unregister(m.a, slot);
        m.hydrateSnapshotFromRadix(slot, ids);
        const choice = try m.t.target().prefill(slot, ids, smp, draw);
        m.captureSlotToRadix(slot, true);
        m.inflight.markPublished(slot);
        return choice;
    }

    fn radixBegin(ctx: *anyopaque, slot: u32, ids: []const u32) anyerror!iface.Target.Begun {
        const m = self(ctx);
        const adapter_tag = if (slot < m.t.slots.len) m.t.slotAdapterTag(&m.t.slots[slot]) else 0;
        m.inflight.register(m.a, slot, adapter_tag, ids, monotonicSeconds()) catch {};
        m.hydrateSnapshotFromRadix(slot, ids);
        return m.t.target().begin(slot, ids);
    }

    fn radixPiece(ctx: *anyopaque, slot: u32, ids: []const u32, start: u64, end: u64, save: bool) anyerror!void {
        const m = self(ctx);
        try m.t.target().piece(slot, ids, start, end, save);
        if (save) {
            m.captureSlotToRadix(slot, true);
            m.inflight.markPublished(slot);
        }
    }

    fn radixFinish(ctx: *anyopaque, slot: u32, ids: []const u32, smp: ?lanes_.Sampling, draw: u64) anyerror!u32 {
        const m = self(ctx);
        defer m.inflight.unregister(m.a, slot);
        const choice = try m.t.target().finish(slot, ids, smp, draw);
        m.captureSlotToRadix(slot, true);
        m.inflight.markPublished(slot);
        return choice;
    }

    fn radixScoredPrompt(ctx: *anyopaque, slot: u32, ids: []const u32, smp: ?lanes_.Sampling, draw: u64, k: u8, row: *lanes_.logprob.Row, finish_: bool) anyerror!u32 {
        const m = self(ctx);
        if (!finish_) m.hydrateSnapshotFromRadix(slot, ids);
        const choice = try m.t.target().scoredPrompt(slot, ids, smp, draw, k, row, finish_);
        m.captureSlotToRadix(slot, true);
        return choice;
    }

    fn radixPromptRows(ctx: *anyopaque, slot: u32, ids: []const u32, smp: ?lanes_.Sampling, draw: u64, k: u8, out: *std.ArrayList(lanes_.logprob.Row), first: ?*lanes_.logprob.Row, first_k: u8) anyerror!u32 {
        return self(ctx).t.target().promptRows(slot, ids, smp, draw, k, out, first, first_k);
    }

    fn radixWindow(ctx: *anyopaque, segments: []const iface.Segment, choices: [][]u32) anyerror!void {
        return self(ctx).t.target().window(segments, choices);
    }

    fn radixKeep(ctx: *anyopaque, slot: u32, path: []const u32) anyerror!void {
        return self(ctx).t.target().keep(slot, path);
    }

    fn radixTaps(ctx: *anyopaque, slot: u32) iface.Taps {
        return self(ctx).t.target().taps(slot);
    }

    fn radixRelease(ctx: *anyopaque, slot: u32) void {
        const m = self(ctx);
        m.inflight.unregister(m.a, slot);
        m.t.target().release(slot);
        m.captureSlotToRadix(slot, false);
        if (m.radix_prefix) |rp| rp.unpinSeat(slot);
        if (m.lora_radix_prefix) |lrp| lrp.unpinSeat(slot);
    }

    fn radixResumed(ctx: *anyopaque, slot: u32) u64 {
        return self(ctx).t.target().resumedRows(slot);
    }

    fn radixHistory(ctx: *anyopaque, slot: u32, start: u64, rows: u32) ?iface.Taps {
        return self(ctx).t.target().history(slot, start, rows);
    }

    fn radixImages(ctx: *anyopaque, slot: u32, images: []const lanes_.stream.Image) anyerror!void {
        return self(ctx).t.target().setImages(slot, images);
    }

    fn radixLora(ctx: *anyopaque, slot: u32, active: bool) void {
        self(ctx).t.target().setLora(slot, active) catch {};
    }

    fn radixAdmit(ctx: *anyopaque, slot: u32, max_new: u64) void {
        self(ctx).t.target().admit(slot, max_new);
    }

    fn radixWarm(ctx: *anyopaque, asks: []const iface.Warm) void {
        self(ctx).t.target().warm(asks);
    }

    fn radixSkipDraft(ctx: *anyopaque, slot: u32, path: []const u32) bool {
        return self(ctx).t.target().skipDraft(slot, path);
    }

    fn radixHoldCopies(ctx: *anyopaque, slot: u32, path: []const u32) bool {
        return self(ctx).t.target().holdCopies(slot, path);
    }

    fn radixArmAllowed(ctx: *anyopaque, slot: u32) bool {
        return self(ctx).t.target().armAllowed(slot);
    }

    fn radixFirstMask(ctx: *anyopaque, slot: u32, bits: []const u32) void {
        const tg = self(ctx).t.target();
        if (tg.vtable.first_mask) |f| f(tg.ptr, slot, bits);
    }

    fn passFn(ctx: *anyopaque) ?iface.Pass {
        const m = self(ctx);
        return if (m.dp != null) m.ad.pass() else null;
    }

    fn calibrate(ctx: *anyopaque, a: Allocator, io: std.Io, dir: []const u8, k: host.calib_env.Knobs, want: host.calib_env.Shape) anyerror!host.calib_lanes.Boot {
        return self(ctx).calibrateReport(a, io, dir, k, want, null);
    }

    /// `calibrate`, with what the measurement did written to `report` (the tests bound it).
    pub fn calibrateReport(m: *Metal, a: Allocator, io: std.Io, dir: []const u8, k: host.calib_env.Knobs, want: host.calib_env.Shape, report: ?*calib.Report) !host.calib_lanes.Boot {
        return calib.run(a, io, dir, k, want, .{ .t = m.t, .ad = if (m.dp != null) &m.ad else null, .slots = m.opt.slots, .limit = m.opt.limit, .vocab = m.parts.env.c.vocab, .shape = m.dsparkShape(), .report = report });
    }

    /// The device's allocated bytes now, the wired weights and the 230 GiB budget beside them.
    fn memory(ctx: ?*anyopaque, reset_peak: bool) ?api.Memory {
        const m = self(ctx.?);
        const used = m.parts.env.device.allocated();
        const peak = updatePeak(&m.peak, used, reset_peak);
        const wired = if (m.parts.resident) |r| r.held.bytes else 0;
        const limit = if (m.parts.resident) |r| r.held.limit else null;
        return .{ .active = used, .cache = m.t.cache.held, .peak = peak, .pinned = wired, .limit = limit };
    }

    fn gib(x: u64) f64 {
        return @as(f64, @floatFromInt(x)) / (1 << 30);
    }

    /// Weights, KV (2,730 B a position), Engram, cache, prompt scratch, slots and the 2 GiB margin against this Mac's ceiling.
    fn logBudget(m: *Metal) !void {
        const c = m.parts.env.c;
        const pool_bytes: u64 = if (m.opt.pool) |p| @as(u64, p.blocks) * pool_bufs.bytesPerBlock(c) else 0;
        const engram_cap = @min(try environment.read(u32, "TF_DSV41_ENGRAM_CACHE", 4_194_304), 8_388_608);
        const engram_bytes = @as(u64, engram_cap) * 280 * @as(u64, c.engram_layers.len);
        const wired = if (m.parts.resident) |r| r.held.bytes else 0;
        const scratch: u64 = if (m.t.pr) |p| @as(u64, p.s.buf.length()) + @as(u64, p.b.buf.length()) else 0;
        const rope: u64 = @as(u64, m.parts.env.tables.window.length()) + @as(u64, m.parts.env.tables.compressed.length());
        const decode: u64 = @as(u64, m.parts.env.s.buf.length());
        var slots: u64 = 0;
        for (m.t.slots) |*s| {
            for (s.kv.regions) |r| {
                slots += @as(u64, r.window.length());
                if (r.owned) {
                    if (r.pool) |b| slots += @as(u64, b.length());
                    if (r.keys) |b| slots += @as(u64, b.length());
                }
                if (r.carry) |b| slots += @as(u64, b.length());
                if (r.inputs) |b| slots += @as(u64, b.length());
            }
            if (s.kv.taps) |b| slots += @as(u64, b.length());
        }
        const target_bytes = pool_bytes +| scratch +| rope +| decode +| slots;
        const counted = if (wired > 0) wired else target_bytes;
        const total = counted +| engram_bytes +| m.opt.cache_bytes +| (2 << 30);
        const ceiling = budgetCeiling(
            if (m.parts.resident) |r| r.held.limit else null,
            m.parts.env.device.maxWorkingSet(),
            mtl.ResidencySet.totalRam(),
        );
        std.log.info("dsv41 budget: weights+target {d:.1} GiB wired (KV {d:.2} GiB, {d} B/pos inside), Engram {d:.2} GiB, cache cap {d:.2} GiB, margin 2.0 GiB: {d:.1} GiB of {d:.1} GiB", .{ gib(counted), gib(pool_bytes), pool_bufs.bytesPerBlock(c) / pool.block, gib(engram_bytes), gib(m.opt.cache_bytes), gib(total), gib(ceiling) });
        if (m.parts.resident == null) std.log.warn("dsv41 budget: weights are unwired; the total omits them and cannot be trusted", .{});
        if (total > ceiling) std.log.warn("dsv41 budget: {d:.1} GiB exceeds the {d:.1} GiB ceiling; lower the prompt cache or pool", .{ gib(total), gib(ceiling) });
    }

    fn healthy(ctx: *anyopaque) bool {
        return !self(ctx).t.failed;
    }

    fn close(ctx: *anyopaque) void {
        const m = self(ctx);
        if (m.early) |e| {
            var buf: [160]u8 = undefined;
            std.log.info("dsv41 metal: {s}", .{e.describe(&buf)});
            e.deinit();
        }
        m.t.behind = null;
        if (m.warm) |w| w.queue.deinit();
        if (m.dp) |p| p.deinit();
        if (m.rp) |p| p.log();
        if (m.lora_radix_prefix) |lrp| {
            lrp.deinit();
            m.lora_radix_prefix = null;
        }
        if (m.radix_prefix) |rp| {
            if (m.t.pool) |*p| p.attachPrefixPool(null);
            rp.deinit();
            m.radix_prefix = null;
        }
        m.inflight.deinit(m.a);
        m.t.deinit();
        if (m.rp) |p| p.deinit();
        if (m.parts.owner) |o| o.close(o.ctx);
        m.a.destroy(m);
    }
};

test "serve slots: a fixed --parallel beats TF_DSV41_SLOTS and a stage link is one seat" {
    try std.testing.expectEqual(@as(u32, 4), resolveSlots(false, true, 4, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(false, false, 64, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(false, false, 4, 1));
    try std.testing.expectEqual(@as(u32, 8), resolveSlots(false, false, 8, null));
    try std.testing.expectEqual(@as(u32, 16), resolveSlots(false, false, 64, null));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(true, true, 4, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(true, false, 8, null));
}

test "memory peak: high-water mark climbs, a reset restarts at the live value" {
    var peak: u64 = 0;
    try std.testing.expectEqual(@as(u64, 100), updatePeak(&peak, 100, false));
    try std.testing.expectEqual(@as(u64, 250), updatePeak(&peak, 250, false));
    try std.testing.expectEqual(@as(u64, 250), updatePeak(&peak, 120, false));
    try std.testing.expectEqual(@as(u64, 120), updatePeak(&peak, 120, true));
    try std.testing.expectEqual(@as(u64, 120), peak);
    try std.testing.expectEqual(@as(u64, 120), updatePeak(&peak, 90, false));
    try std.testing.expectEqual(@as(u64, 300), updatePeak(&peak, 300, false));
}

test "serve prompt-cache-dir: explicit flag beats TF_DSV41_PREFIX_DISK_DIR, blank falls back, unset stays null" {
    try std.testing.expectEqual(@as(?[]const u8, null), resolvePromptCacheDirWithEnv(null, null));
    try std.testing.expectEqual(@as(?[]const u8, null), resolvePromptCacheDirWithEnv("  ", "\t\n"));
    try std.testing.expectEqualStrings("/var/cache/flag", resolvePromptCacheDirWithEnv("/var/cache/flag", "/var/cache/env").?);
    try std.testing.expectEqualStrings("/var/cache/env", resolvePromptCacheDirWithEnv(null, " /var/cache/env ").?);
    try std.testing.expectEqualStrings("/var/cache/env", resolvePromptCacheDirWithEnv("  ", "/var/cache/env").?);
}

test "serve radix target: every hook the plain target has passes through" {
    inline for (@typeInfo(iface.Target.VTable).@"struct".field_names) |name| {
        if (@typeInfo(@FieldType(iface.Target.VTable, name)) != .optional) continue;
        errdefer std.debug.print("the prompt-cache wrapper drops {s}\n", .{name});
        if (@field(target_.Target.full_vtable, name) != null) try std.testing.expect(@field(Metal.radix_full_vtable, name) != null);
    }
}

test "serve radix snap blob: roundtrip encodes exact bytes, taps, and optional logits" {
    const t = std.testing;
    const bytes = [_]u8{ 1, 2, 3, 4, 5 };
    const taps = [_]u16{ 10, 20, 30 };
    const logits = [_]f32{ 0.5, -1.25 };
    const blob = try Metal.encodeSnapBlob(t.allocator, &bytes, &taps, &logits);
    defer t.allocator.free(blob);
    try t.expectEqual(@sizeOf(Metal.SnapBlobHead) + bytes.len + taps.len * 2 + logits.len * 4, blob.len);
    var head: Metal.SnapBlobHead = undefined;
    @memcpy(std.mem.asBytes(&head), blob[0..@sizeOf(Metal.SnapBlobHead)]);
    try t.expectEqual(@as(u64, bytes.len), head.bytes_len);
    try t.expectEqual(@as(u64, taps.len), head.taps_len);
    try t.expectEqual(@as(u64, logits.len), head.logits_len);
    try t.expectEqualSlices(u8, &bytes, blob[@sizeOf(Metal.SnapBlobHead)..][0..bytes.len]);
}

test "serve radix lora isolation: distinct model_hash and lora_<hex16> disk_dir" {
    const t = std.testing;
    const cfg: host.config.Config = .{};
    const d1: [32]u8 = @splat(0x33);
    const d2: [32]u8 = @splat(0x44);

    const base_cfg = Metal.radixConfigFor(&cfg, 99, 1024, "/tmp/radix", null);
    const lora1_cfg = Metal.radixConfigFor(&cfg, 99, 512, "/tmp/radix/lora_000000000000abcd", d1);
    const lora2_cfg = Metal.radixConfigFor(&cfg, 99, 512, "/tmp/radix/lora_0000000000001234", d2);

    try t.expect(!std.mem.eql(u8, &base_cfg.model_hash, &lora1_cfg.model_hash));
    try t.expect(!std.mem.eql(u8, &lora1_cfg.model_hash, &lora2_cfg.model_hash));

    var dir_buf: [128]u8 = undefined;
    try t.expectEqualStrings("/tmp/radix/lora_000000000000abcd", try Metal.loraRadixDir(&dir_buf, "/tmp/radix/", 0xabcd));
    try t.expectEqualStrings("/tmp/radix/lora_000000000000abcd", try Metal.loraRadixDir(&dir_buf, "/tmp/radix", 0xabcd));
}

test "serve budget ceiling: uses active residency limit or device working set across 256 GiB and 512 GiB Macs" {
    const GiB: u64 = 1 << 30;
    // 512 GiB Mac Studio with wired residency limit 444 GiB: 312.8 GiB is well inside ceiling
    try std.testing.expectEqual(@as(u64, 444 * GiB), budgetCeiling(444 * GiB, 454 * GiB, 512 * GiB));
    // 512 GiB unwired falls back to min(maxWorkingSet - 10 GiB, 92% RAM)
    try std.testing.expectEqual(@as(u64, 444 * GiB), budgetCeiling(null, 454 * GiB, 512 * GiB));
    try std.testing.expectEqual(@as(u64, (512 * GiB * 92) / 100), budgetCeiling(null, 490 * GiB, 512 * GiB));
    // 256 GiB Mac Studio: tuned 240 GiB working set -> 230 GiB ceiling
    try std.testing.expectEqual(@as(u64, 230 * GiB), budgetCeiling(230 * GiB, 240 * GiB, 256 * GiB));
    try std.testing.expectEqual(@as(u64, 230 * GiB), budgetCeiling(null, 240 * GiB, 256 * GiB));
    // Resident limit clamped by RAM if RAM is smaller
    try std.testing.expectEqual(@as(u64, 256 * GiB), budgetCeiling(300 * GiB, 240 * GiB, 256 * GiB));
    // Unknown working set + unknown RAM falls back to 230 GiB
    try std.testing.expectEqual(@as(u64, 230 * GiB), budgetCeiling(null, 0, null));
}
