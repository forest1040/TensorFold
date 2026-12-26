//! Soft Thinking for DeepSeek V4.1 on Metal: inside `<think>`, a chosen token is fed back as a mixture of the best few.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const environment = @import("sys").environment;
const pipelines = @import("pipelines.zig");
const knobs = @import("soft_think_knobs.zig");
const embed = @import("soft_think_embed.zig");
const mix = @import("soft_think_mix.zig");
const slot_ = @import("soft_think_slot.zig");
pub const spec = @import("soft_think_spec.zig");

const Config = host.config.Config;
const Ref = pipelines.glue.Ref;

pub const max_k = knobs.max_k;
pub const RmsMode = knobs.RmsMode;
pub const SwitchMode = knobs.SwitchMode;
pub const MarginRange = knobs.MarginRange;
pub const StepRange = knobs.StepRange;
pub const Knobs = knobs.Knobs;
pub const RowSpec = embed.RowSpec;
pub const Launch = embed.Launch;
pub const TopKResult = mix.TopKResult;
pub const isOrdinaryToken = mix.isOrdinaryToken;
pub const promptEndsInOpenThink = mix.promptEndsInOpenThink;
pub const bf16ToF32 = mix.bf16ToF32;
pub const computeMeanEmbedRms = mix.computeMeanEmbedRms;
pub const selectTopKOrdinary = mix.selectTopKOrdinary;
pub const passesUncertaintyGate = mix.passesUncertaintyGate;
pub const mixCpuF64 = mix.mixCpuF64;
pub const max_rows = slot_.max_rows;
pub const Think = slot_.Think;
pub const SlotState = slot_.SlotState;

/// staged CPU rows per slot: one per window row, then the pending mixture's own
const cpu_seats: usize = max_rows + 1;

/// The target's share of Soft Thinking: the kernel, its row buffers and the knobs the next prompt takes.
pub const Runtime = struct {
    /// the knobs the next prompt takes: the hot file's over the environment's
    cfg: Knobs = .{},
    env: Knobs = .{},
    pipe: ?mtl.Pipeline = null,
    buf: ?mtl.Buffer = null,
    specs_off: usize = 0,
    dspark_specs_off: usize = 0,
    cpu_vecs_off: usize = 0,
    cpu_row_Cap: usize = 0,
    dim: u32 = 0,
    mean_rms: f32 = 0.0,
    hot_file: ?[]const u8 = null,
    test_embed: ?[]const u16 = null,
    /// the launch being built, when one of its rows is soft (`target_launch.run` clears it: never the next launch's)
    active_launch: ?Launch = null,
    /// DSpark's own launch, whose rows are not the target's
    active_dspark_launch: ?Launch = null,
    /// rows staged for the launch being built
    staged: usize = 0,
    total_soft_injections: u64 = 0,

    pub fn init(device: mtl.Device, c: *const Config, embed_ref: Ref, slots: u32) !Runtime {
        const env = Knobs.fromEnv();
        const hot = environment.rawText("TF_DSV41_SOFT_HOT_FILE");
        if (!env.enabled and hot == null) return .{};
        var rt = try initWithKnobsFull(device, c, embed_ref, slots, env.resolved(), hot != null);
        rt.env = env;
        rt.hot_file = hot;
        rt.reloadHotFile();
        const k = rt.cfg;
        std.log.info(
            "dsv41 soft_think: {s} (mode={s}, k={d}, alpha={d:.3}, temp={d:.3}, rms={s}, mean_rms={d:.5}, gpu={}, hot file {s})",
            .{ if (k.enabled) "enabled" else "off", @tagName(k.mode), k.k, k.alpha, k.temp, @tagName(k.rms_mode), rt.mean_rms, k.use_gpu, if (hot != null) "read at each prompt" else "none" },
        );
        return rt;
    }

    pub fn initWithKnobs(device: mtl.Device, c: *const Config, embed_ref: Ref, slots: u32, cfg: Knobs) !Runtime {
        return initWithKnobsFull(device, c, embed_ref, slots, cfg, false);
    }

    fn initWithKnobsFull(device: mtl.Device, c: *const Config, embed_ref: Ref, slots: u32, cfg: Knobs, force_full_alloc: bool) !Runtime {
        if (!cfg.enabled and !force_full_alloc) return .{ .cfg = cfg };
        if (c.hidden == 0 or c.hidden > 8192) return error.BadEmbedShape;
        const lib = try mtl.Library.fromSource(device, embed.shader_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_soft_embed", false);
        errdefer pipe.deinit();

        const specs_bytes = std.mem.alignForward(usize, max_rows * @sizeOf(RowSpec), 256);
        const total_specs_bytes = 2 * specs_bytes;
        const cpu_rows: usize = @max(@as(usize, slots), 1) * cpu_seats;
        const cpu_bytes = if (!cfg.use_gpu or force_full_alloc) cpu_rows * @as(usize, c.hidden) * 2 else 256;
        const buf = try device.buffer(total_specs_bytes + cpu_bytes, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        @memset(buf.contents()[0 .. total_specs_bytes + cpu_bytes], 0);

        var mean_rms: f32 = 0.0;
        if (cfg.rms_mode != .none or force_full_alloc) {
            const total_elems = @as(usize, c.vocab) * c.hidden;
            if (embed_ref.off + total_elems * 2 <= embed_ref.buf.length()) {
                const raw = (embed_ref.buf.contents() + embed_ref.off)[0 .. total_elems * 2];
                const embed_bf16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                mean_rms = computeMeanEmbedRms(embed_bf16, c);
            }
        }

        return .{
            .cfg = cfg,
            .pipe = pipe,
            .buf = buf,
            .specs_off = 0,
            .dspark_specs_off = specs_bytes,
            .cpu_vecs_off = total_specs_bytes,
            .cpu_row_Cap = cpu_rows,
            .dim = c.hidden,
            .mean_rms = mean_rms,
        };
    }

    pub fn deinit(rt: *Runtime) void {
        if (rt.pipe) |p| p.deinit();
        if (rt.buf) |b| b.deinit();
        rt.* = .{};
    }

    pub fn reloadHotFile(rt: *Runtime) void {
        var name: [std.c.PATH_MAX]u8 = undefined;
        const path = std.fmt.bufPrintSentinel(&name, "{s}", .{rt.hot_file orelse return}, 0) catch return;
        const fp = std.c.fopen(path, "rb") orelse return;
        defer _ = std.c.fclose(fp);
        var buf: [1024]u8 = undefined;
        const n = std.c.fread(&buf, 1, buf.len, fp);
        rt.cfg = Knobs.fromKeyValues(rt.env, buf[0..n]).resolved();
    }

    /// A prompt begins on `ss`'s slot: it takes the knobs of now to its end, whatever later prompts read.
    pub fn beginPrompt(rt: *Runtime, ss: *SlotState) void {
        rt.reloadHotFile();
        ss.* = .{ .cfg = rt.cfg };
    }

    pub fn specsSlice(rt: *const Runtime) []RowSpec {
        const b = rt.buf.?;
        const bytes = (b.contents() + rt.specs_off)[0 .. max_rows * @sizeOf(RowSpec)];
        return @alignCast(std.mem.bytesAsSlice(RowSpec, bytes));
    }

    fn dsparkSpecsSlice(rt: *const Runtime) []RowSpec {
        const b = rt.buf.?;
        const bytes = (b.contents() + rt.dspark_specs_off)[0 .. max_rows * @sizeOf(RowSpec)];
        return @alignCast(std.mem.bytesAsSlice(RowSpec, bytes));
    }

    /// DSpark's rows, `block` an ask: an anchor whose mixture is pending takes it, every other row its token.
    pub fn stageDsparkAnchors(rt: *Runtime, slots: anytype, asks: anytype, block: u32, noise_id: u32) bool {
        rt.active_dspark_launch = null;
        if (rt.pipe == null or rt.buf == null or block == 0) return false;
        const total = asks.len * @as(usize, block);
        if (total == 0 or total > max_rows) return false;
        const specs = rt.dsparkSpecsSlice()[0..total];
        var any_soft = false;
        for (asks, 0..) |a, j| {
            const base = j * @as(usize, block);
            specs[base] = .{ .mode = 0, .rep_id = a.anchor };
            for (1..block) |i| specs[base + i] = .{ .mode = 0, .rep_id = noise_id };
            if (a.slot < slots.len) {
                const ss = &slots[a.slot].soft;
                if (ss.cfg.enabled and ss.cfg.mode == .speculative and ss.cfg.spec_anchor and ss.pending.mode != 0 and ss.pending.rep_id == a.anchor) {
                    specs[base] = ss.pending;
                    any_soft = true;
                }
            }
        }
        if (!any_soft) return false;
        const b = rt.buf.?;
        rt.active_dspark_launch = .{
            .pipe = rt.pipe.?,
            .specs = .{ .buf = b, .off = rt.dspark_specs_off },
            .cpu_vecs = .{ .buf = b, .off = rt.cpu_vecs_off },
        };
        return true;
    }

    pub fn finishPrompt(rt: *const Runtime, ss: *SlotState, slot_idx: u32) void {
        _ = rt;
        if (ss.cfg.enabled and ss.cfg.spec_probe) {
            ss.probe.emitStderr(slot_idx, ss.cfg);
        }
    }

    fn cpuVecRow(rt: *const Runtime, cpu_slot: usize) []u16 {
        const b = rt.buf.?;
        const dim: usize = rt.dim;
        const off = rt.cpu_vecs_off + cpu_slot * dim * 2;
        return @alignCast(std.mem.bytesAsSlice(u16, (b.contents() + off)[0 .. dim * 2]));
    }

    fn embedSlice(c: *const Config, embed_ref: Ref) []const u16 {
        const total = @as(usize, c.vocab) * c.hidden;
        const bytes = (embed_ref.buf.contents() + embed_ref.off)[0 .. total * 2];
        return @alignCast(std.mem.bytesAsSlice(u16, bytes));
    }

    pub fn buildRowSpecAt(
        rt: *const Runtime,
        cfg: Knobs,
        slot_idx: u32,
        row_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        logits: []const f32,
        rep_id: u32,
        steps: u32,
        req_temp: f32,
    ) RowSpec {
        if (!cfg.enabled or !isOrdinaryToken(c, rep_id)) {
            return .{ .mode = 0, .rep_id = rep_id };
        }
        if (!cfg.use_gpu) {
            const cpu_slot: usize = @as(usize, slot_idx) * cpu_seats + row_idx;
            if (cpu_slot < rt.cpu_row_Cap) {
                const dst = rt.cpuVecRow(cpu_slot);
                if (mix.mixCpuF64At(logits, embedSlice(c, embed_ref), c, cfg, rep_id, rt.mean_rms, steps, req_temp, dst)) {
                    return .{ .mode = 2, .rep_id = rep_id, .cpu_slot = @intCast(cpu_slot) };
                }
            }
            return .{ .mode = 0, .rep_id = rep_id };
        }
        const tk = selectTopKOrdinary(logits, c, cfg.k, cfg.temp);
        if (!passesUncertaintyGate(cfg, &tk)) {
            return .{ .mode = 0, .rep_id = rep_id };
        }
        const eff_alpha = cfg.rowAlpha(tk.margin, steps, req_temp) orelse return .{ .mode = 0, .rep_id = rep_id };
        var sp: RowSpec = .{
            .mode = 1,
            .rep_id = rep_id,
            .k = tk.k,
            .rms_mode = @backingInt(cfg.rms_mode),
            .alpha = eff_alpha,
            .target_rms = rt.mean_rms,
        };
        @memcpy(sp.ids[0..tk.k], tk.ids[0..tk.k]);
        @memcpy(sp.weights[0..tk.k], tk.probs[0..tk.k]);
        return if (cfg.levels) |n| spec.stepped(sp, n) else sp;
    }

    /// Observe the first choice at the end of `endPrompt`.
    pub fn observePromptEnd(
        rt: *Runtime,
        ss: *SlotState,
        slot_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        prompt_ids: []const u32,
        logits: []const f32,
        choice: u32,
    ) void {
        if (!ss.cfg.enabled) return;
        ss.rows[0] = .{ .on = promptEndsInOpenThink(c, prompt_ids) };
        ss.n_rows = 1;
        rt.observeRow(ss, slot_idx, c, embed_ref, 0, logits, choice);
        rt.keepTo(ss, c, 0);
    }

    /// Start a launch's rows: none is soft until `stageRun` says so.
    pub fn beginLaunch(rt: *Runtime) void {
        rt.active_launch = null;
        rt.staged = 0;
    }

    /// The launch's next `ids.len` rows run on `ss`'s slot: the first is soft when it is `pending`'s choice.
    pub fn stageRun(rt: *Runtime, ss: *SlotState, ids: []const u32) void {
        rt.stageRunSpec(ss, 0, ids, true);
    }

    /// `stageRun` of a window at `seg_start`; a chain's rows may take their drafts' mixtures, a tree's may not.
    pub fn stageRunSpec(rt: *Runtime, ss: *SlotState, seg_start: u64, ids: []const u32, is_tree: bool) void {
        const any_soft = ss.stageWindowSpecs(seg_start, ids, is_tree);
        if (rt.pipe == null or rt.buf == null) return;
        const specs = rt.specsSlice()[rt.staged..][0..ids.len];
        @memcpy(specs, ss.staged_specs[0..ids.len]);
        rt.staged += ids.len;
        if (!any_soft) return;
        ss.injected = true;
        ss.had_soft_step = true;
        const b = rt.buf.?;
        rt.active_launch = .{
            .pipe = rt.pipe.?,
            .specs = .{ .buf = b, .off = rt.specs_off },
            .cpu_vecs = .{ .buf = b, .off = rt.cpu_vecs_off },
        };
    }

    /// Before `target_launch.run`: stage the rows of `group`'s windows.
    pub fn prepareLaunch(rt: *Runtime, slots: anytype, group: []const host.iface.Segment) void {
        rt.beginLaunch();
        for (group) |g| rt.stageRunSpec(&slots[g.slot].soft, g.start, g.tokens, false);
    }

    /// Row `row` chose `choice` from `logits`: its mixture is the next window's row 0 when this row is the last kept.
    pub fn observeRow(
        rt: *const Runtime,
        ss: *SlotState,
        slot_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        row: usize,
        logits: []const f32,
        choice: u32,
    ) void {
        if (!ss.cfg.enabled) return;
        ss.choices[row] = choice;
        const after = ss.rows[row].after(c, choice);
        const soft = after.on and isOrdinaryToken(c, choice);
        ss.specs[row] = if (soft) rt.buildRowSpecAt(ss.cfg, slot_idx, @intCast(row), c, embed_ref, logits, choice, after.steps, ss.req_temp) else .{ .rep_id = choice };
    }

    /// After `windowGroup` picks `choices` for a chain: the early exit row by row, then every row kept until `keep`.
    pub fn observeWindowSegment(
        rt: *Runtime,
        ss: *SlotState,
        slot_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        seg_tokens: []const u32,
        seg_logits: []const f32,
        masks: []const u32,
        choices: []u32,
    ) void {
        if (!ss.cfg.enabled) return;
        const n = seg_tokens.len;
        const V: usize = c.vocab;
        const words = masks.len / n;
        ss.beginWindow(c, seg_tokens, null);
        for (choices[0..n], 0..) |*ch, r| {
            const logits = seg_logits[r * V ..][0..V];
            ch.* = ss.earlyClose(c, r, logits, masks[r * words ..][0..words], ch.*);
            rt.observeRow(ss, slot_idx, c, embed_ref, r, logits, ch.*);
        }
        if (ss.cfg.mode == .speculative) {
            ss.last_was_chain_spec = true;
            const emb_opt: ?[]const u16 = if (rt.test_embed) |te| te else if (rt.buf != null and rt.dim > 0) embedSlice(c, embed_ref) else null;
            if (n > 1 and ss.rows[0].on) ss.probe.windows += 1;
            @memset(ss.stop_flags[0..n], false);
            for (0..n - 1) |r| {
                const want = &ss.specs[r];
                const ran = &ss.staged_specs[r + 1];
                if (choices[r] != seg_tokens[r + 1]) {
                    if (want.mode != 0) ss.probe.recordRow(r, false, false, null);
                    // a forced window keeps its rows whatever they chose; a drafted one ends here
                    if (ss.drafted_window) break;
                    continue;
                }
                if (want.mode == 0 and ran.mode == 0) continue;
                const v = spec.judge(ss.cfg, want, ran, emb_opt, c.hidden);
                ss.probe.recordRow(r, true, v.pass, v.ag);
                if (v.pass) continue;
                ss.stop_flags[r] = true; // the kept path ends here: the rows after it ran on a mixture the target refused
                break;
            }
            ss.draft_valid = false;
        }
        rt.keepTo(ss, c, n - 1);
    }

    /// The last window's kept rows end at `last`: the slot takes that row's state, choice and mixture.
    pub fn keepTo(rt: *Runtime, ss: *SlotState, c: *const Config, last: usize) void {
        if (!ss.cfg.enabled or last >= ss.n_rows) return;
        if (ss.injected) {
            ss.injected = false;
            ss.soft_steps += 1;
            rt.total_soft_injections += 1;
        }
        ss.kept = ss.rows[last];
        ss.next = ss.kept.after(c, ss.choices[last]);
        ss.pending = ss.specs[last];
        if (ss.pending.mode != 2) return;
        // the next window's launches may write this row's staged vector before its last one reads it
        const seat = @as(usize, ss.pending.cpu_slot) / cpu_seats * cpu_seats + max_rows;
        @memcpy(rt.cpuVecRow(seat), rt.cpuVecRow(ss.pending.cpu_slot));
        ss.pending.cpu_slot = @intCast(seat);
    }
};
