//! Standalone Kimi K3.1 Pro exact BF16 logit evaluator for KLD / Top-1 / PPL benchmarking.
//!
//! Modes:
//!   --mode sioq               Full 93-layer SiOQ + DynaMoE evaluation (reads TF_SIOQ_DYNAMOE_* env vars)
//!   --mode ref-stream         Layer-by-layer streaming over native upstream BF16+MXFP4 safetensors shards
//!   --mode sioq-stream-verify Layer-by-layer streaming over local .sioq shards (bit-exactness proof vs --mode sioq)
const std = @import("std");
const mtl = @import("metal");
const k3 = @import("kimi_k3");
const gpu_mod = @import("gpu.zig");
const Gpu = gpu_mod.Gpu;
const resident = gpu_mod.resident;

extern "c" fn usleep(usec: u32) c_int;
extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;

const O_WRONLY: c_int = 0x0001;
const O_CREAT: c_int = 0x0200;
const O_TRUNC: c_int = 0x0400;

fn writeAllFd(fd: c_int, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

fn openOutFile(path: []const u8, gpa: std.mem.Allocator) !c_int {
    const pz = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(pz);
    const fd = open(pz.ptr, O_WRONLY | O_CREAT | O_TRUNC, @as(c_int, 0o644));
    if (fd < 0) return error.OpenFailed;
    return fd;
}

fn scratchBuffers(sc: *const k3.round.Scratch, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
    const info = @typeInfo(k3.round.Scratch).@"struct";
    inline for (info.field_names, info.field_types) |f, T| if (T == mtl.Buffer) try out.append(gpa, @field(sc, f));
}

/// Single-file native safetensors source (zero-copy mmap + Metal no-copy buffer).
const SingleNativeShard = struct {
    arena: std.heap.ArenaAllocator,
    map: mtl.MappedFile,
    buffer: mtl.Buffer,
    entries: k3.shard_header.Entries,

    fn openShard(gpa: std.mem.Allocator, device: mtl.Device, path: []const u8) !SingleNativeShard {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const pz = try a.dupeSentinel(u8, path, 0);
        const map = try mtl.MappedFile.open(pz);
        errdefer map.deinit();
        const entries = try k3.shard_header.parse(a, map.bytes[0..map.size]);
        const buffer = try device.bufferNoCopy(
            map.bytes.ptr,
            map.bytes.len,
            mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked,
        );
        return .{ .arena = arena, .map = map, .buffer = buffer, .entries = entries };
    }

    fn deinit(s: *SingleNativeShard) void {
        s.buffer.deinit();
        s.map.deinit();
        s.arena.deinit();
    }

    fn source(s: *SingleNativeShard) k3.store.Source {
        return .{ .ptr = s, .getFn = getFn };
    }

    fn getFn(ptr: *anyopaque, name: []const u8, dtype: k3.store.DType, shape: []const u32) anyerror!k3.store.Tensor {
        const s: *SingleNativeShard = @ptrCast(@alignCast(ptr));
        const e = s.entries.get(name) orelse return error.MissingTensor;
        const dt: k3.store.DType = switch (e.dtype) {
            .bf16 => .bf16,
            .f32 => .f32,
            .u8 => .u8,
            else => return error.UnsupportedDType,
        };
        const t = k3.store.Tensor{
            .ref = .{ .buf = s.buffer, .off = e.offset },
            .dtype = dt,
            .shape = e.shape,
            .rank = e.rank,
        };
        if (shape.len == 0) {
            if (t.dtype != dtype) return error.TensorShape;
        } else try t.expect(dtype, shape);
        return t;
    }
};

fn readTokens(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(raw);
    if (raw.len % 4 != 0) return error.BadCorpusFile;
    const n = raw.len / 4;
    const out = try gpa.alloc(u32, n);
    @memcpy(std.mem.sliceAsBytes(out), raw);
    return out;
}

fn waitForFile(io: std.Io, path: []const u8) void {
    var waited_s: u32 = 0;
    while (true) {
        if (std.Io.Dir.cwd().statFile(io, path, .{})) |_| {
            return;
        } else |_| {}
        _ = usleep(200_000); // 200ms
        waited_s += 1;
        if (waited_s % 150 == 0) {
            std.debug.print("  [wait] waiting for {s} ({d}s)...\n", .{ path, waited_s / 5 });
        }
    }
}

fn runSioq(
    g: *Gpu,
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: k3.config.Config,
    model_dir: []const u8,
    tokens: []const u32,
    doc_len: u32,
    chunk_sz: u32,
    passes: u32,
    out_path: []const u8,
) !void {
    const t0 = mtl.clock.seconds();
    var sioq = try k3.sioq_dynamoe.SioqShards.open(gpa, io, g.device, model_dir, cfg);
    defer sioq.deinit();
    var graph = try k3.graph.Graph.load(gpa, g.device, g.queue, &g.k, cfg, sioq.source());
    defer graph.deinit();
    const dyn = try k3.sioq_dynamoe.Controller.init(gpa, g.device, model_dir, &cfg, graph.layers);
    defer dyn.deinit();

    const layers_idx = try gpa.alloc(u32, cfg.layers);
    defer gpa.free(layers_idx);
    for (layers_idx, 0..) |*li, i| li.* = @intCast(i);

    var state = try k3.state.State.init(gpa, g.device, cfg, .{ .slots = 1, .log_rows = 16, .max_ctx = doc_len }, layers_idx, cfg.kda_heads);
    defer state.deinit();
    var sc = try k3.round.Scratch.init(g.device, &cfg, chunk_sz);
    defer sc.deinit();

    var bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer bufs.deinit(gpa);
    try g.k.buffers(&bufs, gpa);
    try sioq.buffers(&bufs, gpa);
    try graph.buffers(&bufs, gpa);
    try dyn.buffers(&bufs, gpa);
    try state.buffers(&bufs, gpa);
    try scratchBuffers(&sc, &bufs, gpa);

    const set = try resident(g, &.{bufs.items});
    defer {
        g.queue.removeResidencySet(set);
        set.deinit();
    }

    std.debug.print(
        "[sioq] loaded in {d:.2}s | mode={s} hot_slots={d}/{d} profile_loaded={} passes={d} chunk={d}\n",
        .{ mtl.clock.seconds() - t0, @tagName(dyn.mode), dyn.active_hot_total, dyn.active_budget, dyn.profile_loaded, passes, chunk_sz },
    );

    const num_docs: usize = tokens.len / doc_len;
    const fd = try openOutFile(out_path, gpa);
    defer _ = close(fd);

    var local = k3.experts.Local.all(&g.k, &cfg);
    const stage: k3.forward.Stage = .{
        .first = 0,
        .last = cfg.layers,
        .layers = graph.layers,
        .head = &graph.head,
        .embed = graph.head.embed,
        .last_only_head = false,
    };

    const use_serial = if (std.c.getenv("TF_K3_SERIAL")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;

    for (0..passes) |p| {
        const tp0 = mtl.clock.seconds();
        const write_out = (p + 1 == passes);
        for (0..num_docs) |d| {
            state.reset(0);
            const doc_toks = tokens[d * doc_len .. (d + 1) * doc_len];
            var off: u32 = 0;
            while (off < doc_len) : (off += chunk_sz) {
                const rows = @min(chunk_sz, doc_len - off);
                const segs = [_]k3.round.Segment{.{ .slot = 0, .rows = rows, .commit = true }};
                try sc.load(&state, &segs, doc_toks[off .. off + rows]);
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = g.queue.commandBuffer();
                const enc = cb.compute(if (use_serial) .serial else .concurrent);
                const ctx = k3.layer.Ctx{
                    .k = &g.k,
                    .c = &cfg,
                    .sc = &sc,
                    .st = &state,
                    .experts = local.experts(),
                    .dyn = dyn,
                };
                try stage.encode(ctx, enc, null);
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure()) |msg| {
                    std.debug.print("GPU failure: {s}\n", .{msg});
                    return error.GpuFailed;
                }
                dyn.onRoundComplete();
                state.advance(0, rows, true, rows);

                if (write_out) {
                    const logits_u16 = sc.logits.slice(u16, @as(usize, rows) * cfg.vocab);
                    try writeAllFd(fd, std.mem.sliceAsBytes(logits_u16));
                }
            }
        }
        const hr: f64 = if (dyn.total_routed > 0) @as(f64, @floatFromInt(dyn.total_hot_hits)) / @as(f64, @floatFromInt(dyn.total_routed)) else 0.0;
        std.debug.print(
            "[sioq] pass {d}/{d} done in {d:.2}s | active_hot={d} hit_rate={d:.4} promo_commit={d} evict={d}\n",
            .{ p + 1, passes, mtl.clock.seconds() - tp0, dyn.active_hot_total, hr, dyn.promotions_committed, dyn.evictions },
        );
    }
    dyn.dumpStats();
}

fn runStream(
    g: *Gpu,
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: k3.config.Config,
    head_sioq_dir: []const u8,
    shards_dir: []const u8,
    is_sioq_verify: bool,
    tokens: []const u32,
    doc_len: u32,
    chunk_sz: u32,
    out_path: []const u8,
) !void {
    if (doc_len % chunk_sz != 0) return error.DocLenNotDivisibleByChunk;
    const num_docs: usize = tokens.len / doc_len;
    const chunks_per_doc: usize = doc_len / chunk_sz;
    const total_chunks: usize = num_docs * chunks_per_doc;
    const H: usize = cfg.hidden;
    const plane_elems: usize = @as(usize, chunk_sz) * H;
    const max_blocks: usize = (cfg.layers - 1) / cfg.block + 2; // 9 planes

    std.debug.print(
        "[{s}] docs={d} doc_len={d} chunk={d} total_chunks={d} host_stream_mib={d:.1}\n",
        .{
            if (is_sioq_verify) "sioq-stream-verify" else "ref-stream",
            num_docs,
            doc_len,
            chunk_sz,
            total_chunks,
            @as(f64, @floatFromInt(total_chunks * plane_elems * (2 + max_blocks) * 2)) / (1024.0 * 1024.0),
        },
    );

    // Allocate host residual-stream buffers for all chunks
    const host_prefix = try gpa.alloc(u16, total_chunks * plane_elems);
    defer gpa.free(host_prefix);
    const host_delta = try gpa.alloc(u16, total_chunks * plane_elems);
    defer gpa.free(host_delta);
    const host_blocks = try gpa.alloc(u16, total_chunks * max_blocks * plane_elems);
    defer gpa.free(host_blocks);
    @memset(host_delta, 0);
    @memset(host_blocks, 0);

    var sc = try k3.round.Scratch.init(g.device, &cfg, chunk_sz);
    defer sc.deinit();

    // 1. Load head.sioq (100% lossless BF16 embed_tokens, lm_head.interleaved, norm, output_attn_res_*)
    const head_path = try std.fs.path.join(gpa, &.{ head_sioq_dir, "head.sioq" });
    defer gpa.free(head_path);
    var head_sioq = try k3.sioq_dynamoe.SioqShards.openOne(gpa, g.device, head_path, cfg);
    defer head_sioq.deinit();
    var h = try k3.weights.head(&cfg, head_sioq.source(), gpa);
    var head_prep = k3.prepare.Owned{ .gpa = gpa };
    defer head_prep.deinit();
    try k3.prepare.head(&g.k, g.device, g.queue, &h, &head_prep);

    // Embed all chunks into host_prefix
    {
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(gpa);
        try g.k.buffers(&bufs, gpa);
        try head_sioq.buffers(&bufs, gpa);
        try bufs.appendSlice(gpa, head_prep.bufs.items);
        try scratchBuffers(&sc, &bufs, gpa);
        const set = try resident(g, &.{bufs.items});
        defer {
            g.queue.removeResidencySet(set);
            set.deinit();
        }
        for (0..total_chunks) |ch| {
            const tok_slice = tokens[ch * chunk_sz .. (ch + 1) * chunk_sz];
            @memcpy(sc.ids.slice(u32, chunk_sz), tok_slice);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = g.queue.commandBuffer();
            const enc = cb.compute(.serial);
            g.k.embedRows(enc, sc.ref("ids"), h.embed.ref, sc.ref("prefix"), chunk_sz, cfg.hidden);
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.debug.print("embed failure: {s}\n", .{msg});
                return error.GpuFailed;
            }
            @memcpy(host_prefix[ch * plane_elems ..][0..plane_elems], sc.prefix.slice(u16, plane_elems));
        }
    }
    std.debug.print("[stream] embedded {d} tokens across {d} chunks\n", .{ tokens.len, total_chunks });

    var local = k3.experts.Local.all(&g.k, &cfg);
    const t_all = mtl.clock.seconds();

    // 2. Stream through layers 0..92 one shard at a time
    for (0..cfg.layers) |li_usize| {
        const li: u32 = @intCast(li_usize);
        const tl0 = mtl.clock.seconds();

        {
            var native_shard: ?SingleNativeShard = null;
            var sioq_shard: ?k3.sioq_dynamoe.SioqShards = null;
            defer if (native_shard) |*s| s.deinit();
            defer if (sioq_shard) |*s| s.deinit();

            var src: k3.store.Source = undefined;
            var shard_buf: mtl.Buffer = undefined;

            if (is_sioq_verify) {
                const p = try std.fmt.allocPrint(gpa, "{s}/layer_{d:0>3}.sioq", .{ head_sioq_dir, li });
                defer gpa.free(p);
                sioq_shard = try k3.sioq_dynamoe.SioqShards.openOne(gpa, g.device, p, cfg);
                src = sioq_shard.?.source();
                shard_buf = sioq_shard.?.files.items[0].buffer;
            } else {
                const ready_p = try std.fmt.allocPrint(gpa, "{s}/layer_{d:0>3}.ready", .{ shards_dir, li });
                defer gpa.free(ready_p);
                waitForFile(io, ready_p);
                const shard_p = try std.fmt.allocPrint(gpa, "{s}/layer_{d:0>3}.safetensors", .{ shards_dir, li });
                defer gpa.free(shard_p);
                native_shard = try SingleNativeShard.openShard(gpa, g.device, shard_p);
                src = native_shard.?.source();
                shard_buf = native_shard.?.buffer;
            }

            var w = try k3.weights.layer(&cfg, li, src, g.device, gpa, 0, cfg.experts);
            defer if (w.mlp == .moe) w.mlp.moe.table.deinit();
            var prep = k3.prepare.Owned{ .gpa = gpa };
            defer prep.deinit();
            try k3.prepare.layer(&g.k, g.device, g.queue, &w, &prep);

            var state = try k3.state.State.init(gpa, g.device, cfg, .{ .slots = 1, .log_rows = 16, .max_ctx = doc_len }, &.{li}, cfg.kda_heads);
            defer state.deinit();

            var bufs: std.ArrayList(mtl.Buffer) = .empty;
            defer bufs.deinit(gpa);
            try g.k.buffers(&bufs, gpa);
            try bufs.append(gpa, shard_buf);
            try bufs.appendSlice(gpa, prep.bufs.items);
            if (w.mlp == .moe) try bufs.append(gpa, w.mlp.moe.table);
            try state.buffers(&bufs, gpa);
            try scratchBuffers(&sc, &bufs, gpa);

            const set = try resident(g, &.{bufs.items});
            defer {
                g.queue.removeResidencySet(set);
                set.deinit();
            }

            const nb_before: usize = cfg.blocksBefore(li);
            const nb_after: usize = li / cfg.block + 1;

            for (0..num_docs) |d| {
                state.reset(0);
                for (0..chunks_per_doc) |ci| {
                    const ch = d * chunks_per_doc + ci;
                    const tok_slice = tokens[ch * chunk_sz .. (ch + 1) * chunk_sz];
                    const segs = [_]k3.round.Segment{.{ .slot = 0, .rows = chunk_sz, .commit = true }};
                    try sc.load(&state, &segs, tok_slice);

                    @memcpy(sc.prefix.slice(u16, plane_elems), host_prefix[ch * plane_elems ..][0..plane_elems]);
                    @memcpy(sc.delta.slice(u16, plane_elems), host_delta[ch * plane_elems ..][0..plane_elems]);
                    if (nb_before > 0) {
                        const n_elems = nb_before * plane_elems;
                        @memcpy(sc.blocks.slice(u16, n_elems), host_blocks[ch * max_blocks * plane_elems ..][0..n_elems]);
                    }

                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    const cb = g.queue.commandBuffer();
                    const enc = cb.compute(.concurrent);
                    const ctx = k3.layer.Ctx{
                        .k = &g.k,
                        .c = &cfg,
                        .sc = &sc,
                        .st = &state,
                        .experts = local.experts(),
                        .dyn = null,
                    };
                    try k3.layer.encode(ctx, enc, li, &w);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (cb.failure()) |msg| {
                        std.debug.print("layer {d} GPU failure: {s}\n", .{ li, msg });
                        return error.GpuFailed;
                    }

                    @memcpy(host_prefix[ch * plane_elems ..][0..plane_elems], sc.prefix.slice(u16, plane_elems));
                    @memcpy(host_delta[ch * plane_elems ..][0..plane_elems], sc.delta.slice(u16, plane_elems));
                    {
                        const n_elems = nb_after * plane_elems;
                        @memcpy(host_blocks[ch * max_blocks * plane_elems ..][0..n_elems], sc.blocks.slice(u16, n_elems));
                    }
                    state.advance(0, chunk_sz, true, chunk_sz);
                }
            }
        }

        if (!is_sioq_verify) {
            const done_p = try std.fmt.allocPrint(gpa, "{s}/layer_{d:0>3}.done", .{ shards_dir, li });
            defer gpa.free(done_p);
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = done_p, .data = "ok\n" });
        }

        if (li == 0 or li == 1 or li == cfg.layers - 1 or (li % 10 == 0)) {
            std.debug.print(
                "[stream] layer {d:0>2}/{d} ({s}, {s}) done in {d:.2}s (elapsed {d:.1}s)\n",
                .{ li, cfg.layers, @tagName(cfg.kind(li)), if (cfg.isMoe(li)) "MoE" else "dense", mtl.clock.seconds() - tl0, mtl.clock.seconds() - t_all },
            );
        }
    }

    // 3. Final head projection -> write [total_tokens, vocab] BF16 logits
    const fd = try openOutFile(out_path, gpa);
    defer _ = close(fd);
    {
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(gpa);
        try g.k.buffers(&bufs, gpa);
        try head_sioq.buffers(&bufs, gpa);
        try bufs.appendSlice(gpa, head_prep.bufs.items);
        try scratchBuffers(&sc, &bufs, gpa);
        const set = try resident(g, &.{bufs.items});
        defer {
            g.queue.removeResidencySet(set);
            set.deinit();
        }
        const nb_final: usize = (cfg.layers - 1) / cfg.block + 1;
        var dummy_state = try k3.state.State.init(gpa, g.device, cfg, .{ .slots = 1, .log_rows = 16, .max_ctx = doc_len }, &.{}, cfg.kda_heads);
        defer dummy_state.deinit();

        for (0..total_chunks) |ch| {
            sc.rows = chunk_sz;
            @memcpy(sc.prefix.slice(u16, plane_elems), host_prefix[ch * plane_elems ..][0..plane_elems]);
            @memcpy(sc.delta.slice(u16, plane_elems), host_delta[ch * plane_elems ..][0..plane_elems]);
            @memcpy(sc.blocks.slice(u16, nb_final * plane_elems), host_blocks[ch * max_blocks * plane_elems ..][0 .. nb_final * plane_elems]);

            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = g.queue.commandBuffer();
            const enc = cb.compute(.serial);
            const ctx = k3.layer.Ctx{
                .k = &g.k,
                .c = &cfg,
                .sc = &sc,
                .st = &dummy_state,
                .experts = local.experts(),
                .dyn = null,
            };
            k3.layer.headMode(ctx, enc, &h, cfg.layers, false);
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.debug.print("head GPU failure: {s}\n", .{msg});
                return error.GpuFailed;
            }
            const logits_u16 = sc.logits.slice(u16, @as(usize, chunk_sz) * cfg.vocab);
            try writeAllFd(fd, std.mem.sliceAsBytes(logits_u16));
        }
    }
    std.debug.print("[stream] wrote logits -> {s} (total {d:.1}s)\n", .{ out_path, mtl.clock.seconds() - t_all });
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var mode: []const u8 = "";
    var model_dir: []const u8 = "";
    var shards_dir: []const u8 = "";
    var corpus_path: []const u8 = "";
    var out_path: []const u8 = "";
    var doc_len: u32 = 512;
    var chunk_sz: u32 = 64;
    var passes: u32 = 1;

    var i: usize = 1;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--mode")) {
            mode = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--model")) {
            model_dir = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--shards")) {
            shards_dir = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--corpus")) {
            corpus_path = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--out")) {
            out_path = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--doc-len")) {
            doc_len = try std.fmt.parseInt(u32, args[i + 1], 10);
        } else if (std.mem.eql(u8, args[i], "--chunk")) {
            chunk_sz = try std.fmt.parseInt(u32, args[i + 1], 10);
        } else if (std.mem.eql(u8, args[i], "--passes")) {
            passes = try std.fmt.parseInt(u32, args[i + 1], 10);
        } else {
            std.debug.print("unknown arg: {s}\n", .{args[i]});
            std.process.exit(2);
        }
    }

    if (mode.len == 0 or model_dir.len == 0 or corpus_path.len == 0 or out_path.len == 0) {
        std.debug.print("usage: tf-k3-kld --mode sioq|ref-stream|sioq-stream-verify --model DIR [--shards DIR] --corpus BIN --out BF16 [--doc-len 512] [--chunk 64] [--passes 1]\n", .{});
        std.process.exit(2);
    }

    const cfg_path = try std.fs.path.join(init.arena.allocator(), &.{ model_dir, "config.json" });
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, cfg_path, init.arena.allocator(), .limited(16 << 20));
    const cfg = try k3.config.parse(gpa, cfg_bytes);

    const tokens = try readTokens(init.io, gpa, corpus_path);
    defer gpa.free(tokens);
    if (tokens.len % doc_len != 0) return error.BadCorpusLength;
    for (tokens) |t| if (t >= cfg.vocab) return error.TokenOutOfRange;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var g = try Gpu.init();
    defer g.deinit();
    std.debug.print("tf-k3-kld on {s} | layers={d} vocab={d} tokens={d}\n", .{ g.device.name(), cfg.layers, cfg.vocab, tokens.len });

    if (std.mem.eql(u8, mode, "sioq")) {
        try runSioq(&g, gpa, init.io, cfg, model_dir, tokens, doc_len, chunk_sz, passes, out_path);
    } else if (std.mem.eql(u8, mode, "ref-stream")) {
        if (shards_dir.len == 0) return error.MissingShardsDir;
        try runStream(&g, gpa, init.io, cfg, model_dir, shards_dir, false, tokens, doc_len, chunk_sz, out_path);
    } else if (std.mem.eql(u8, mode, "sioq-stream-verify")) {
        try runStream(&g, gpa, init.io, cfg, model_dir, shards_dir, true, tokens, doc_len, chunk_sz, out_path);
    } else if (std.mem.eql(u8, mode, "bench-rows")) {
        try runBenchRows(&g, gpa, init.io, cfg, model_dir, tokens);
    } else if (std.mem.eql(u8, mode, "prof-parts")) {
        try runProfParts(&g, gpa, init.io, cfg, model_dir, tokens);
    } else {
        std.debug.print("unknown mode: {s}\n", .{mode});
        std.process.exit(2);
    }
}

fn runBenchRows(g: *Gpu, gpa: std.mem.Allocator, io: std.Io, cfg: k3.config.Config, model_dir: []const u8, tokens: []const u32) !void {
    var sioq = try k3.sioq_dynamoe.SioqShards.open(gpa, io, g.device, model_dir, cfg);
    defer sioq.deinit();
    var graph = try k3.graph.Graph.load(gpa, g.device, g.queue, &g.k, cfg, sioq.source());
    defer graph.deinit();
    const dyn = try k3.sioq_dynamoe.Controller.init(gpa, g.device, model_dir, &cfg, graph.layers);
    defer dyn.deinit();
    const layers_idx = try gpa.alloc(u32, cfg.layers);
    defer gpa.free(layers_idx);
    for (layers_idx, 0..) |*li, i| li.* = @intCast(i);
    var state = try k3.state.State.init(gpa, g.device, cfg, .{ .slots = 1, .log_rows = 16, .max_ctx = 512 }, layers_idx, cfg.kda_heads);
    defer state.deinit();
    var sc = try k3.round.Scratch.init(g.device, &cfg, 64);
    defer sc.deinit();
    var bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer bufs.deinit(gpa);
    try g.k.buffers(&bufs, gpa);
    try sioq.buffers(&bufs, gpa);
    try graph.buffers(&bufs, gpa);
    try dyn.buffers(&bufs, gpa);
    try state.buffers(&bufs, gpa);
    try scratchBuffers(&sc, &bufs, gpa);
    const set = try resident(g, &.{bufs.items});
    defer {
        g.queue.removeResidencySet(set);
        set.deinit();
    }
    var local = k3.experts.Local.all(&g.k, &cfg);
    const stage: k3.forward.Stage = .{
        .first = 0,
        .last = cfg.layers,
        .layers = graph.layers,
        .head = &graph.head,
        .embed = graph.head.embed,
        .last_only_head = false,
    };
    for ([_]u32{ 1, 2, 4, 8, 16, 32, 64 }) |r| {
        var best: f64 = 1e9;
        var sum: f64 = 0;
        var checksum: u64 = 0;
        const iters: usize = if (r <= 8) 5 else 3;
        for (0..iters) |it| {
            state.reset(0);
            const segs = [_]k3.round.Segment{.{ .slot = 0, .rows = r, .commit = true }};
            try sc.load(&state, &segs, tokens[0..r]);
            const t0 = mtl.clock.seconds();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = g.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            const ctx = k3.layer.Ctx{ .k = &g.k, .c = &cfg, .sc = &sc, .st = &state, .experts = local.experts(), .dyn = dyn };
            try stage.encode(ctx, enc, null);
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.debug.print("bench-rows r={d} fail: {s}\n", .{ r, msg });
                return error.GpuFailed;
            }
            const ms = (mtl.clock.seconds() - t0) * 1000.0;
            if (it > 0) {
                if (ms < best) best = ms;
                sum += ms;
            }
            if (it == 0) {
                const lg = sc.logits.slice(u16, @as(usize, r) * cfg.vocab);
                for (0..@min(lg.len, 1024)) |j| checksum = checksum *% 131 +% lg[j];
            }
        }
        const avg = sum / @as(f64, @floatFromInt(iters - 1));
        std.debug.print("[bench-rows] r={d:2} | best={d:6.1} ms avg={d:6.1} ms ({d:5.1} tok/s) | cksum=0x{x:0>16}\n", .{
            r, best, avg, @as(f64, @floatFromInt(r)) * 1000.0 / best, checksum,
        });
    }
}

fn runProfParts(g: *Gpu, gpa: std.mem.Allocator, io: std.Io, cfg: k3.config.Config, model_dir: []const u8, tokens: []const u32) !void {
    var sioq = try k3.sioq_dynamoe.SioqShards.open(gpa, io, g.device, model_dir, cfg);
    defer sioq.deinit();
    var graph = try k3.graph.Graph.load(gpa, g.device, g.queue, &g.k, cfg, sioq.source());
    defer graph.deinit();
    const dyn = try k3.sioq_dynamoe.Controller.init(gpa, g.device, model_dir, &cfg, graph.layers);
    defer dyn.deinit();
    const layers_idx = try gpa.alloc(u32, cfg.layers);
    defer gpa.free(layers_idx);
    for (layers_idx, 0..) |*li, i| li.* = @intCast(i);
    var state = try k3.state.State.init(gpa, g.device, cfg, .{ .slots = 1, .log_rows = 16, .max_ctx = 512 }, layers_idx, cfg.kda_heads);
    defer state.deinit();
    var sc = try k3.round.Scratch.init(g.device, &cfg, 16);
    defer sc.deinit();
    var bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer bufs.deinit(gpa);
    try g.k.buffers(&bufs, gpa);
    try sioq.buffers(&bufs, gpa);
    try graph.buffers(&bufs, gpa);
    try dyn.buffers(&bufs, gpa);
    try state.buffers(&bufs, gpa);
    try scratchBuffers(&sc, &bufs, gpa);
    const set = try resident(g, &.{bufs.items});
    defer {
        g.queue.removeResidencySet(set);
        set.deinit();
    }
    var local = k3.experts.Local.all(&g.k, &cfg);
    // Warm up once + time DSpark block concurrently!
    const ds_dir: []const u8 = if (std.c.getenv("TF_KIMI_DSPARK_DIR")) |p| std.mem.span(p) else "./Kimi-K3.1-Pro-DSpark";
    const ds = try k3.dspark.Drafter.init(gpa, io, g.device, g.queue, &g.k, &graph, ds_dir);
    defer ds.deinit();

    for ([_]u32{ 1, 4, 8 }) |r| {
        state.reset(0);
        const segs = [_]k3.round.Segment{.{ .slot = 0, .rows = r, .commit = true }};
        try sc.load(&state, &segs, tokens[0..r]);
        // Warmup full pass
        const stage: k3.forward.Stage = .{ .first = 0, .last = cfg.layers, .layers = graph.layers, .head = &graph.head, .embed = graph.head.embed, .last_only_head = false };
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = g.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            const ctx = k3.layer.Ctx{ .k = &g.k, .c = &cfg, .sc = &sc, .st = &state, .experts = local.experts(), .dyn = dyn };
            try stage.encode(ctx, enc, null);
            enc.end();
            cb.commit();
            cb.wait();
        }
        // Time each stage separately over all layers
        var t_attn: f64 = 0;
        var t_mlp: f64 = 0;
        var t_head: f64 = 0;
        var t_kda_only: f64 = 0;
        var t_mla_only: f64 = 0;
        for (0..2) |rep| {
            state.reset(0);
            try sc.load(&state, &segs, tokens[0..r]);
            const ctx = k3.layer.Ctx{ .k = &g.k, .c = &cfg, .sc = &sc, .st = &state, .experts = local.experts(), .dyn = dyn };
            // 1. Attention (all 93 layers)
            {
                const t0 = mtl.clock.seconds();
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = g.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                for (0..cfg.layers) |li| {
                    k3.layer.residual(ctx, enc, @intCast(li), &graph.layers[li], true);
                    enc.barrier();
                    switch (graph.layers[li].attn) {
                        .kda => |*a| k3.layer.kda(ctx, enc, @intCast(li), a),
                        .mla => |*a| k3.layer.mla(ctx, enc, @intCast(li), a),
                    }
                }
                enc.end();
                cb.commit();
                cb.wait();
                if (rep == 1) t_attn = (mtl.clock.seconds() - t0) * 1000.0;
            }
            // 1b. KDA only (69 layers)
            {
                const t0 = mtl.clock.seconds();
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = g.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                for (0..cfg.layers) |li| {
                    switch (graph.layers[li].attn) {
                        .kda => |*a| k3.layer.kda(ctx, enc, @intCast(li), a),
                        .mla => {},
                    }
                }
                enc.end();
                cb.commit();
                cb.wait();
                if (rep == 1) t_kda_only = (mtl.clock.seconds() - t0) * 1000.0;
            }
            // 1c. MLA only (24 layers)
            {
                const t0 = mtl.clock.seconds();
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = g.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                for (0..cfg.layers) |li| {
                    switch (graph.layers[li].attn) {
                        .mla => |*a| k3.layer.mla(ctx, enc, @intCast(li), a),
                        .kda => {},
                    }
                }
                enc.end();
                cb.commit();
                cb.wait();
                if (rep == 1) t_mla_only = (mtl.clock.seconds() - t0) * 1000.0;
            }
            // 2. MLP / MoE (all 93 layers)
            {
                const t0 = mtl.clock.seconds();
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = g.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                for (0..cfg.layers) |li| {
                    k3.layer.residual(ctx, enc, @intCast(li), &graph.layers[li], false);
                    enc.barrier();
                    switch (graph.layers[li].mlp) {
                        .dense => |*d| k3.layer.dense(ctx, enc, d),
                        .moe => |*m| try k3.layer.moe(ctx, enc, @intCast(li), m),
                    }
                }
                enc.end();
                cb.commit();
                cb.wait();
                if (rep == 1) t_mlp = (mtl.clock.seconds() - t0) * 1000.0;
            }
            // 3. Head (lm_head)
            {
                const t0 = mtl.clock.seconds();
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = g.queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                k3.layer.headMode(ctx, enc, &graph.head, cfg.layers, false);
                enc.end();
                cb.commit();
                cb.wait();
                if (rep == 1) t_head = (mtl.clock.seconds() - t0) * 1000.0;
            }
        }
        std.debug.print("[prof-parts] r={d} | attn={d:5.1} ms (kda69={d:5.1} mla24={d:5.1}) | moe_mlp={d:5.1} ms | head={d:4.1} ms | sum={d:5.1} ms\n", .{
            r, t_attn, t_kda_only, t_mla_only, t_mlp, t_head, t_attn + t_mlp + t_head,
        });
    }
}
