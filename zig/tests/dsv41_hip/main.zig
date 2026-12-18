//! DeepSeek-V4.1-Flash-1214 End-to-End HIP Runner & Benchmark Harness (`tf-dsv41-hip`).
//!
//! Modes:
//!   --self-test              Run all 8 GPU vs CPU FP32 kernel parity suites on gfx1151.
//!   --model <dir>            Load live DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw weights.
//!   --max-layers <N>         Load first N layers (default: 40 = full model).
//!   --prompt <text>          Prompt text (formatted with DeepSeek chat template or raw).
//!   --raw                    Send prompt without chat template wrapping.
//!   --max-tokens <N>         Greedy decode tokens to generate (default: 32).
//!   --bench-prefill <N>      Measure prefill throughput over N tokens (chunked WMMA).
//!   --determinism            Run decode twice at T=0 and verify bit-exact token identity.
//!   --profile                Print fine-grained stage breakdown (mHC/attn/CSA2/MoE/head).
//!   --pad-bf16 <elems>       Channel-safe BF16 row pad elements (default: 64 -> 5184).
//!   --ctx <N>                Max context length (default: 4096).
//!   --batch <N>              Max prefill chunk size (default: 64).

const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const tokenizer = @import("tokenizer");
const dsv41 = @import("dsv41_hip");
const sys = @import("sys");
const posix = sys.posix;

fn nowMs(io: std.Io) f64 {
    const ts = std.Io.Clock.awake.now(io);
    return @as(f64, @floatFromInt(ts.nanoseconds)) / 1_000_000.0;
}

fn writeAllFd(fd: posix.socket_t, data: []const u8) void {
    var off: usize = 0;
    while (off < data.len) {
        const rc = posix.system.write(fd, data[off..].ptr, data.len - off);
        if (rc <= 0) break;
        off += @intCast(rc);
    }
}

fn sendHttpJson(fd: posix.socket_t, status: []const u8, body: []const u8) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, body.len },
    ) catch return;
    writeAllFd(fd, hdr);
    writeAllFd(fd, body);
}

fn appendJsonEscaped(out: *std.ArrayList(u8), gpa: std.mem.Allocator, s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => if (ch < 0x20) {
                var ubuf: [6]u8 = undefined;
                const esc = std.fmt.bufPrint(&ubuf, "\\u00{x:0>2}", .{ch}) catch continue;
                try out.appendSlice(gpa, esc);
            } else {
                try out.append(gpa, ch);
            },
        }
    }
    try out.append(gpa, '"');
}

fn runHttpServer(
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *dsv41.Engine,
    model: *const dsv41.weights.ModelWeights,
    tok: *const tokenizer.Tokenizer,
    port: u16,
    use_dspark: bool,
    default_max_tokens: u32,
) !void {
    const addr: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 0, 0, 0, 0 }, .port = port } };
    var storage: std.Io.Threaded.PosixAddress = undefined;
    const addr_len = std.Io.Threaded.addressToPosix(&addr, &storage);
    const sock_rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (posix.errno(sock_rc) != .SUCCESS) return error.SocketFailed;
    const lfd: posix.socket_t = @intCast(sock_rc);
    defer _ = posix.system.close(lfd);

    const one: c_int = 1;
    try posix.setsockopt(lfd, posix.SOL.SOCKET, posix.SO.REUSEADDR, std.mem.asBytes(&one));
    if (posix.errno(posix.system.bind(lfd, &storage.any, addr_len)) != .SUCCESS) return error.BindFailed;
    if (posix.errno(posix.system.listen(lfd, 32)) != .SUCCESS) return error.ListenFailed;

    std.debug.print("[dsv41-hip] OpenAI HTTP server listening on 0.0.0.0:{d} (dspark={any}, blk={d})\n", .{
        port,
        use_dspark and model.dspark != null,
        eng.dspark_block,
    });

    var req_buf = try gpa.alloc(u8, 256 * 1024);
    defer gpa.free(req_buf);
    var req_id: u64 = 0;

    while (true) {
        const c_rc = posix.system.accept(lfd, null, null);
        if (posix.errno(c_rc) != .SUCCESS) continue;
        const cfd: posix.socket_t = @intCast(c_rc);
        defer _ = posix.system.close(cfd);

        var total_read: usize = 0;
        var header_end: ?usize = null;
        var content_len: usize = 0;
        while (total_read < req_buf.len) {
            const n_rc = posix.system.read(cfd, req_buf[total_read..].ptr, req_buf.len - total_read);
            if (n_rc <= 0) break;
            total_read += @intCast(n_rc);
            if (header_end == null) {
                if (std.mem.indexOf(u8, req_buf[0..total_read], "\r\n\r\n")) |idx| {
                    header_end = idx + 4;
                    var lines = std.mem.splitSequence(u8, req_buf[0..idx], "\r\n");
                    while (lines.next()) |line| {
                        if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
                            const val = std.mem.trim(u8, line["content-length:".len..], " \t");
                            content_len = std.fmt.parseInt(usize, val, 10) catch 0;
                        }
                    }
                }
            }
            if (header_end) |he| {
                if (total_read >= he + content_len) break;
            }
        }
        if (total_read == 0) continue;
        const req = req_buf[0..total_read];
        const first_line_end = std.mem.indexOf(u8, req, "\r\n") orelse continue;
        const first_line = req[0..first_line_end];

        if (std.mem.startsWith(u8, first_line, "GET /health")) {
            var b: [256]u8 = undefined;
            const body = std.fmt.bufPrint(&b, "{{\"status\":\"ok\",\"model\":\"DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw\",\"backend\":\"hip-gfx1151\",\"dspark\":{any}}}", .{use_dspark and model.dspark != null}) catch continue;
            sendHttpJson(cfd, "200 OK", body);
            continue;
        }
        if (std.mem.startsWith(u8, first_line, "GET /v1/models")) {
            const body = "{\"object\":\"list\",\"data\":[{\"id\":\"DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw\",\"object\":\"model\",\"owned_by\":\"tensorfold-hip\"}]}";
            sendHttpJson(cfd, "200 OK", body);
            continue;
        }
        if (!std.mem.startsWith(u8, first_line, "POST /v1/chat/completions")) {
            sendHttpJson(cfd, "404 Not Found", "{\"error\":{\"message\":\"not found\"}}");
            continue;
        }

        const he = header_end orelse continue;
        const body_slice = req[he..@min(req.len, he + content_len)];

        const Msg = struct { role: []const u8 = "user", content: []const u8 = "" };
        const ChatReq = struct {
            model: []const u8 = "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw",
            messages: []const Msg = &.{},
            max_tokens: ?u32 = null,
        };
        const parsed = std.json.parseFromSlice(ChatReq, gpa, body_slice, .{ .ignore_unknown_fields = true }) catch {
            sendHttpJson(cfd, "400 Bad Request", "{\"error\":{\"message\":\"invalid json\"}}");
            continue;
        };
        defer parsed.deinit();

        var p_ids: std.ArrayList(u32) = .empty;
        defer p_ids.deinit(gpa);
        try p_ids.append(gpa, model.cfg.bos);
        for (parsed.value.messages) |m| {
            if (std.mem.eql(u8, m.role, "assistant")) {
                try p_ids.append(gpa, model.cfg.assistant);
            } else if (std.mem.eql(u8, m.role, "user")) {
                try p_ids.append(gpa, model.cfg.user);
            }
            const enc_m = try tok.encode(gpa, m.content);
            defer gpa.free(enc_m);
            try p_ids.appendSlice(gpa, enc_m);
        }
        try p_ids.append(gpa, model.cfg.assistant);
        try p_ids.append(gpa, model.cfg.think_close);

        const req_max_toks: u32 = @min(parsed.value.max_tokens orelse default_max_tokens, 2048);
        var gen_slice: []u32 = &.{};
        var pf_ms: f64 = 0;
        var dec_ms: f64 = 0;

        if (use_dspark and model.dspark != null) {
            const ds_r = try eng.generateDspark(gpa, p_ids.items, req_max_toks);
            gen_slice = ds_r.tokens;
            pf_ms = ds_r.pf_ms;
            dec_ms = ds_r.dec_ms;
        } else {
            eng.resetKv();
            eng.timings = .{};
            const t_p0 = nowMs(io);
            var pos: u32 = 0;
            var nt: u32 = 0;
            while (pos < p_ids.items.len) {
                const ch: u32 = @intCast(@min(@as(usize, eng.max_batch), p_ids.items.len - pos));
                nt = try eng.forwardChunk(p_ids.items[pos .. pos + ch], pos, pos + ch == p_ids.items.len);
                pos += ch;
            }
            pf_ms = nowMs(io) - t_p0;
            var gl = try std.ArrayList(u32).initCapacity(gpa, req_max_toks);
            errdefer gl.deinit(gpa);
            const t_d0 = nowMs(io);
            for (0..req_max_toks) |_| {
                try gl.append(gpa, nt);
                if (nt == model.cfg.eos or gl.items.len >= req_max_toks) break;
                const one_t = [_]u32{nt};
                nt = try eng.forwardChunk(&one_t, pos, true);
                pos += 1;
            }
            dec_ms = nowMs(io) - t_d0;
            gen_slice = try gl.toOwnedSlice(gpa);
        }
        defer gpa.free(gen_slice);

        const finish_eos = gen_slice.len > 0 and gen_slice[gen_slice.len - 1] == model.cfg.eos;
        const clean_toks = if (finish_eos) gen_slice[0 .. gen_slice.len - 1] else gen_slice;
        const decoded = try tok.decode(gpa, clean_toks, false);
        defer gpa.free(decoded);

        const steps_f: f64 = @floatFromInt(if (gen_slice.len > 1) gen_slice.len - 1 else 1);
        const tps: f64 = if (dec_ms > 0.0) steps_f / (dec_ms / 1000.0) else 0.0;
        req_id += 1;

        var resp: std.ArrayList(u8) = .empty;
        defer resp.deinit(gpa);
        const head_json = try std.fmt.allocPrint(
            gpa,
            "{{\"id\":\"chatcmpl-hip-{d}\",\"object\":\"chat.completion\",\"model\":\"DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":",
            .{req_id},
        );
        defer gpa.free(head_json);
        try resp.appendSlice(gpa, head_json);
        try appendJsonEscaped(&resp, gpa, decoded);
        const tail_json = try std.fmt.allocPrint(
            gpa,
            "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"tokens_per_second\":{d:.2},\"dspark_rounds\":{d},\"dspark_accepted\":{d},\"dspark_proposed\":{d}}}}}",
            .{
                if (finish_eos) "stop" else "length",
                p_ids.items.len,
                gen_slice.len,
                p_ids.items.len + gen_slice.len,
                pf_ms,
                dec_ms,
                tps,
                eng.timings.dspark_rounds,
                eng.timings.dspark_accepted,
                eng.timings.dspark_proposed,
            },
        );
        defer gpa.free(tail_json);
        try resp.appendSlice(gpa, tail_json);
        sendHttpJson(cfd, "200 OK", resp.items);
        std.debug.print("[dsv41-hip] HTTP #{d}: prompt={d} gen={d} pf={d:.1}ms dec={d:.1}ms ({d:.2} tok/s)\n", .{
            req_id,
            p_ids.items.len,
            gen_slice.len,
            pf_ms,
            dec_ms,
            tps,
        });
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var do_self_test = false;
    var do_suite = false;
    var model_dir: ?[]const u8 = null;
    var prompt_text: []const u8 = "Explain why 2 + 2 = 4 in one concise sentence.";
    var raw_prompt = false;
    var max_tokens: u32 = 32;
    var max_layers: ?u32 = null;
    var bench_prefill: u32 = 0;
    var check_det = false;
    var profile = false;
    var pad_bf16: u32 = 64;
    var max_ctx: u32 = 4096;
    var max_batch: u32 = 512;
    var use_q4_head = true;
    var use_tfq6_wmma = true;
    var use_nt_fp8 = false;
    var use_dspark = false;
    var dspark_block: u32 = 3;
    var do_serve = false;
    var serve_port: u16 = 8089;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--self-test")) {
            do_self_test = true;
        } else if (std.mem.eql(u8, a, "--suite")) {
            do_suite = true;
        } else if (std.mem.eql(u8, a, "--serve")) {
            do_serve = true;
        } else if (std.mem.eql(u8, a, "--port") and i + 1 < args.len) {
            i += 1;
            serve_port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "--dspark")) {
            use_dspark = true;
        } else if (std.mem.eql(u8, a, "--dspark-block") and i + 1 < args.len) {
            i += 1;
            dspark_block = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--raw")) {
            raw_prompt = true;
        } else if (std.mem.eql(u8, a, "--determinism")) {
            check_det = true;
        } else if (std.mem.eql(u8, a, "--profile")) {
            profile = true;
        } else if (std.mem.eql(u8, a, "--no-q4-head")) {
            use_q4_head = false;
        } else if (std.mem.eql(u8, a, "--no-tfq6-wmma")) {
            use_tfq6_wmma = false;
        } else if (std.mem.eql(u8, a, "--nt-fp8")) {
            use_nt_fp8 = true;
        } else if (std.mem.eql(u8, a, "--no-nt-fp8")) {
            use_nt_fp8 = false;
        } else if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt_text = args[i];
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-layers") and i + 1 < args.len) {
            i += 1;
            max_layers = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--bench-prefill") and i + 1 < args.len) {
            i += 1;
            bench_prefill = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--pad-bf16") and i + 1 < args.len) {
            i += 1;
            pad_bf16 = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--ctx") and i + 1 < args.len) {
            i += 1;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--batch") and i + 1 < args.len) {
            i += 1;
            max_batch = try std.fmt.parseInt(u32, args[i], 10);
        }
    }

    var r = try hip.Runtime.open();
    defer r.close();
    try hip.runtime.check(r.api.hipSetDevice(0));

    var dev_name: [128]u8 = @splat(0);
    _ = r.api.hipDeviceGetName(&dev_name, dev_name.len, 0);
    const name_len = std.mem.indexOfScalar(u8, &dev_name, 0) orelse dev_name.len;
    std.debug.print("[dsv41-hip] GPU[0]: {s}\n", .{dev_name[0..name_len]});

    var kernels = try dsv41.Kernels.load(&r);
    defer kernels.unload();
    std.debug.print("[dsv41-hip] Loaded 4 embedded HSACO modules (dsv41_e2e + topk512 + route + tfq6)\n", .{});

    if (do_self_test or model_dir == null) {
        try dsv41.engine.runParitySelfTest(&r, &kernels);
        if (model_dir == null) return;
    }

    const dir = model_dir.?;
    const t_load0 = nowMs(io);
    var model = try dsv41.weights.loadModel(&r, gpa, io, dir, max_layers, pad_bf16, use_dspark);
    defer model.deinit();
    const load_s = (nowMs(io) - t_load0) / 1000.0;
    std.debug.print("[dsv41-hip] Model loaded in {d:.2}s (layers={d}, dspark={any}, head_stride={d}, total={d:.2} GiB)\n", .{
        load_s,
        model.layers.len,
        model.dspark != null,
        model.head.stride,
        @as(f64, @floatFromInt(model.total_nonmoe_bytes + model.total_moe_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });

    var eng = try dsv41.Engine.init(&r, &kernels, &model, max_ctx, max_batch);
    defer eng.deinit();
    eng.profile_stages = profile;
    eng.use_q4_head = use_q4_head;
    eng.use_tfq6_wmma = use_tfq6_wmma;
    eng.use_nt_fp8 = use_nt_fp8;
    eng.dspark_block = dspark_block;

    // Optional prefill benchmark (chunked WMMA)
    if (bench_prefill > 0) {
        eng.resetKv();
        eng.timings = .{};
        const p_ids = try gpa.alloc(u32, bench_prefill);
        defer gpa.free(p_ids);
        for (p_ids, 0..) |*id, idx| id.* = @intCast(1000 + (idx % 4096));

        const t0 = nowMs(io);
        var pos: u32 = 0;
        var last_tok: u32 = 0;
        while (pos < bench_prefill) {
            const chunk = @min(max_batch, bench_prefill - pos);
            const is_last = (pos + chunk == bench_prefill);
            last_tok = try eng.forwardChunk(p_ids[pos .. pos + chunk], pos, is_last);
            pos += chunk;
        }
        const elapsed_ms = nowMs(io) - t0;
        const pp_tps = @as(f64, @floatFromInt(bench_prefill)) / (elapsed_ms / 1000.0);
        std.debug.print("[dsv41-hip] Prefill pp{d} (batch={d}, tfq6_wmma={any}): {d:.2} ms ({d:.2} tok/s), next_tok={d}, P10 gathers={d} reuses={d}\n", .{
            bench_prefill,
            max_batch,
            use_tfq6_wmma,
            elapsed_ms,
            pp_tps,
            last_tok,
            eng.timings.p10_gather_count,
            eng.timings.p10_reuse_count,
        });
        if (profile) {
            const nt_f: f64 = @floatFromInt(bench_prefill);
            std.debug.print("[dsv41-hip] Prefill Stage Breakdown (ms total / ms per tok):\n", .{});
            std.debug.print("  mHC (mix+pre+post): {d:.2} ms ({d:.3} ms/tok)\n", .{ @as(f64, @floatFromInt(eng.timings.mhc_ns)) / 1e6, @as(f64, @floatFromInt(eng.timings.mhc_ns)) / 1e6 / nt_f });
            std.debug.print("  Attn Proj (FP8):    {d:.2} ms ({d:.3} ms/tok)\n", .{ @as(f64, @floatFromInt(eng.timings.attn_proj_ns)) / 1e6, @as(f64, @floatFromInt(eng.timings.attn_proj_ns)) / 1e6 / nt_f });
            std.debug.print("  CSA2 Idx+MLA Attn:  {d:.2} ms ({d:.3} ms/tok)\n", .{ @as(f64, @floatFromInt(eng.timings.csa2_ns)) / 1e6, @as(f64, @floatFromInt(eng.timings.csa2_ns)) / 1e6 / nt_f });
            std.debug.print("  MoE Shared (FP8):   {d:.2} ms ({d:.3} ms/tok)\n", .{ @as(f64, @floatFromInt(eng.timings.shared_moe_ns)) / 1e6, @as(f64, @floatFromInt(eng.timings.shared_moe_ns)) / 1e6 / nt_f });
            std.debug.print("  MoE Routed (TFQ6):  {d:.2} ms ({d:.3} ms/tok)\n", .{ @as(f64, @floatFromInt(eng.timings.routed_moe_ns)) / 1e6, @as(f64, @floatFromInt(eng.timings.routed_moe_ns)) / 1e6 / nt_f });
            std.debug.print("  lm_head:            {d:.2} ms\n", .{@as(f64, @floatFromInt(eng.timings.lm_head_ns)) / 1e6});
        }
    }

    // Load tokenizer.json and run real greedy generation
    const tok_path = try std.fs.path.join(gpa, &.{ dir, "tokenizer.json" });
    defer gpa.free(tok_path);
    var tok = try tokenizer.loadTokenizer(io, gpa, tok_path);
    defer tok.deinit();

    if (do_serve) {
        try runHttpServer(gpa, io, &eng, &model, &tok, serve_port, use_dspark, max_tokens);
        return;
    }

    var prompt_ids_list: std.ArrayList(u32) = .empty;
    defer prompt_ids_list.deinit(gpa);
    if (!raw_prompt) {
        try prompt_ids_list.append(gpa, model.cfg.bos);
        try prompt_ids_list.append(gpa, model.cfg.user);
    }
    const enc = try tok.encode(gpa, prompt_text);
    defer gpa.free(enc);
    try prompt_ids_list.appendSlice(gpa, enc);
    if (!raw_prompt) {
        try prompt_ids_list.append(gpa, model.cfg.assistant);
        try prompt_ids_list.append(gpa, model.cfg.think_close);
    }

    const prompt_ids = prompt_ids_list.items;
    std.debug.print("[dsv41-hip] Prompt ({d} tokens): \"{s}\"\n", .{ prompt_ids.len, prompt_text });

    const runs: usize = if (check_det) 2 else 1;
    var first_gen: ?[]u32 = null;
    defer if (first_gen) |fg| gpa.free(fg);

    for (0..runs) |run_idx| {
        eng.resetKv();
        eng.timings = .{};

        // Prefill prompt
        const t_pf0 = nowMs(io);
        var pos: u32 = 0;
        var next_tok: u32 = 0;
        while (pos < prompt_ids.len) {
            const chunk: u32 = @intCast(@min(@as(usize, max_batch), prompt_ids.len - pos));
            const is_last = (pos + chunk == prompt_ids.len);
            next_tok = try eng.forwardChunk(prompt_ids[pos .. pos + chunk], pos, is_last);
            pos += chunk;
        }
        const pf_ms = nowMs(io) - t_pf0;

        // Decode loop
        var gen = try std.ArrayList(u32).initCapacity(gpa, max_tokens);
        defer gen.deinit(gpa);
        const t_dec0 = nowMs(io);
        eng.timings = .{};
        for (0..max_tokens) |_| {
            try gen.append(gpa, next_tok);
            if (next_tok == model.cfg.eos) break;
            if (gen.items.len >= max_tokens) break;
            const one = [_]u32{next_tok};
            next_tok = try eng.forwardChunk(&one, pos, true);
            pos += 1;
        }
        const dec_ms = nowMs(io) - t_dec0;
        const dec_steps = if (gen.items.len > 1) gen.items.len - 1 else 1;
        const dec_tps = @as(f64, @floatFromInt(dec_steps)) / (dec_ms / 1000.0);
        const ms_per_tok = dec_ms / @as(f64, @floatFromInt(dec_steps));

        const decoded = try tok.decode(gpa, gen.items, false);
        defer gpa.free(decoded);

        std.debug.print("[dsv41-hip] Run {d}: prefill={d:.2} ms ({d:.1} tok/s), decode={d} toks in {d:.2} ms ({d:.2} ms/tok, {d:.2} tok/s)\n", .{
            run_idx + 1,
            pf_ms,
            @as(f64, @floatFromInt(prompt_ids.len)) / (pf_ms / 1000.0),
            gen.items.len,
            dec_ms,
            ms_per_tok,
            dec_tps,
        });
        std.debug.print("[dsv41-hip] Generated IDs: {any}\n", .{gen.items});
        std.debug.print("[dsv41-hip] Output:\n{s}\n", .{decoded});

        if (profile and eng.timings.steps > 0) {
            const stp: f64 = @floatFromInt(eng.timings.steps);
            std.debug.print("[dsv41-hip] Decode Stage Breakdown (ms/tok avg over {d} steps):\n", .{eng.timings.steps});
            std.debug.print("  mHC (mix+pre+post): {d:.2} ms\n", .{@as(f64, @floatFromInt(eng.timings.mhc_ns)) / 1e6 / stp});
            std.debug.print("  Attn Proj (FP8):    {d:.2} ms\n", .{@as(f64, @floatFromInt(eng.timings.attn_proj_ns)) / 1e6 / stp});
            std.debug.print("  CSA2 Idx+MLA Attn:  {d:.2} ms\n", .{@as(f64, @floatFromInt(eng.timings.csa2_ns)) / 1e6 / stp});
            std.debug.print("  MoE Shared (FP8):   {d:.2} ms\n", .{@as(f64, @floatFromInt(eng.timings.shared_moe_ns)) / 1e6 / stp});
            std.debug.print("  MoE Routed (TFQ6):  {d:.2} ms\n", .{@as(f64, @floatFromInt(eng.timings.routed_moe_ns)) / 1e6 / stp});
            std.debug.print("  lm_head ({s}):  {d:.2} ms\n", .{ if (use_q4_head) "I8_CERT" else "BF16+64", @as(f64, @floatFromInt(eng.timings.lm_head_ns)) / 1e6 / stp });
            if (eng.timings.q4_steps > 0) {
                std.debug.print("  I8_HEAD stats: avg_surv={d:.1}, fallbacks={d}/{d}\n", .{
                    @as(f64, @floatFromInt(eng.timings.q4_surv_total)) / @as(f64, @floatFromInt(eng.timings.q4_steps)),
                    eng.timings.q4_fallbacks,
                    eng.timings.q4_steps,
                });
            }
        }

        if (run_idx == 0) {
            first_gen = try gpa.dupe(u32, gen.items);
        } else if (first_gen) |fg| {
            const match = std.mem.eql(u32, fg, gen.items);
            std.debug.print("[dsv41-hip] T=0 Determinism Check (Run 1 vs Run 2): {s}\n", .{if (match) "BIT-EXACT PASS" else "MISMATCH FAIL"});
            if (!match) return error.DeterminismFailed;
        }
    }

    // DSpark lossless T=0 speculative decode + bit-exact parity check against raw decode!
    if (use_dspark and model.dspark != null) {
        const ds_res = try eng.generateDspark(gpa, prompt_ids, max_tokens);
        defer gpa.free(ds_res.tokens);
        const ds_steps = if (ds_res.tokens.len > 1) ds_res.tokens.len - 1 else 1;
        const ds_tps = @as(f64, @floatFromInt(ds_steps)) / (ds_res.dec_ms / 1000.0);
        const ds_ms_per_tok = ds_res.dec_ms / @as(f64, @floatFromInt(ds_steps));
        const rds: f64 = if (eng.timings.dspark_rounds > 0) @floatFromInt(eng.timings.dspark_rounds) else 1.0;
        const acc_rate: f64 = if (eng.timings.dspark_proposed > 0) 100.0 * @as(f64, @floatFromInt(eng.timings.dspark_accepted)) / @as(f64, @floatFromInt(eng.timings.dspark_proposed)) else 0.0;
        const tok_per_round: f64 = @as(f64, @floatFromInt(eng.timings.dspark_accepted + eng.timings.dspark_rounds)) / rds;
        std.debug.print("[dsv41-hip] DSpark Run: prefill+ingest={d:.2} ms, decode={d} toks in {d:.2} ms ({d:.2} ms/tok, {d:.2} tok/s), rounds={d}, accept={d}/{d} ({d:.1}%, {d:.2} tok/rd)\n", .{
            ds_res.pf_ms,
            ds_res.tokens.len,
            ds_res.dec_ms,
            ds_ms_per_tok,
            ds_tps,
            eng.timings.dspark_rounds,
            eng.timings.dspark_accepted,
            eng.timings.dspark_proposed,
            acc_rate,
            tok_per_round,
        });
        std.debug.print("  DSpark Timing (ms/rd, blk={d}): draft={d:.2} ms, verify(M={d})={d:.2} ms, ingest={d:.2} ms | I8_HEAD surv={d:.1} fb={d}/{d}\n", .{
            eng.dspark_block,
            @as(f64, @floatFromInt(eng.timings.dspark_draft_ns)) / 1e6 / rds,
            eng.dspark_block + 1,
            @as(f64, @floatFromInt(eng.timings.dspark_verify_ns)) / 1e6 / rds,
            @as(f64, @floatFromInt(eng.timings.dspark_ingest_ns)) / 1e6 / rds,
            if (eng.timings.q4_steps > 0) @as(f64, @floatFromInt(eng.timings.q4_surv_total)) / @as(f64, @floatFromInt(eng.timings.q4_steps)) else 0.0,
            eng.timings.q4_fallbacks,
            eng.timings.q4_steps,
        });
        if (first_gen) |fg| {
            const ds_match = std.mem.eql(u32, fg, ds_res.tokens);
            std.debug.print("[dsv41-hip] DSpark vs Raw T=0 Bit-Exact Parity: {s}\n", .{if (ds_match) "BIT-EXACT PASS" else "MISMATCH FAIL"});
            if (!ds_match) {
                std.debug.print("  Raw IDs:    {any}\n", .{fg});
                std.debug.print("  DSpark IDs: {any}\n", .{ds_res.tokens});
                if (!do_suite) return error.DsparkParityFailed;
            }
        }
    }

    // Optional multi-prompt quality + pp1024 suite (reuses resident 40-layer weights!)
    if (do_suite) {
        const suite_prompts = [_][]const u8{
            "Write a clean Python function `is_prime(n: int) -> bool` using trial division up to sqrt(n).",
            "What is the capital of France and which river flows through it? Answer in one short sentence.",
        };
        for (suite_prompts, 0..) |sp, si| {
            var sp_ids: std.ArrayList(u32) = .empty;
            defer sp_ids.deinit(gpa);
            try sp_ids.append(gpa, model.cfg.bos);
            try sp_ids.append(gpa, model.cfg.user);
            const enc_sp = try tok.encode(gpa, sp);
            defer gpa.free(enc_sp);
            try sp_ids.appendSlice(gpa, enc_sp);
            try sp_ids.append(gpa, model.cfg.assistant);
            try sp_ids.append(gpa, model.cfg.think_close);

            eng.resetKv();
            eng.timings = .{};
            const t_p0 = nowMs(io);
            var p: u32 = 0;
            var nt: u32 = 0;
            while (p < sp_ids.items.len) {
                const ch: u32 = @intCast(@min(@as(usize, max_batch), sp_ids.items.len - p));
                nt = try eng.forwardChunk(sp_ids.items[p .. p + ch], p, p + ch == sp_ids.items.len);
                p += ch;
            }
            const p_ms = nowMs(io) - t_p0;
            var g_ids = try std.ArrayList(u32).initCapacity(gpa, max_tokens);
            defer g_ids.deinit(gpa);
            const t_d0 = nowMs(io);
            for (0..max_tokens) |_| {
                try g_ids.append(gpa, nt);
                if (nt == model.cfg.eos or g_ids.items.len >= max_tokens) break;
                const one = [_]u32{nt};
                nt = try eng.forwardChunk(&one, p, true);
                p += 1;
            }
            const d_ms = nowMs(io) - t_d0;
            const d_steps = if (g_ids.items.len > 1) g_ids.items.len - 1 else 1;
            const d_txt = try tok.decode(gpa, g_ids.items, false);
            defer gpa.free(d_txt);
            std.debug.print("[dsv41-hip] Suite[{d}] Raw ({d} prompt toks, prefill={d:.1} ms, decode={d} toks @ {d:.2} tok/s): \"{s}\"\n{s}\n", .{
                si + 1,
                sp_ids.items.len,
                p_ms,
                g_ids.items.len,
                @as(f64, @floatFromInt(d_steps)) / (d_ms / 1000.0),
                sp,
                d_txt,
            });

            if (use_dspark and model.dspark != null) {
                const orig_blk = eng.dspark_block;
                defer eng.dspark_block = orig_blk;
                const blks = [_]u32{ 5, 3 };
                for (blks) |blk| {
                    eng.dspark_block = blk;
                    const s_ds = try eng.generateDspark(gpa, sp_ids.items, max_tokens);
                    defer gpa.free(s_ds.tokens);
                    const s_steps = if (s_ds.tokens.len > 1) s_ds.tokens.len - 1 else 1;
                    const s_tps = @as(f64, @floatFromInt(s_steps)) / (s_ds.dec_ms / 1000.0);
                    const s_rds: f64 = if (eng.timings.dspark_rounds > 0) @floatFromInt(eng.timings.dspark_rounds) else 1.0;
                    const s_acc: f64 = if (eng.timings.dspark_proposed > 0) 100.0 * @as(f64, @floatFromInt(eng.timings.dspark_accepted)) / @as(f64, @floatFromInt(eng.timings.dspark_proposed)) else 0.0;
                    const s_tpr: f64 = @as(f64, @floatFromInt(eng.timings.dspark_accepted + eng.timings.dspark_rounds)) / s_rds;
                    const s_match = std.mem.eql(u32, g_ids.items, s_ds.tokens);
                    std.debug.print("[dsv41-hip] Suite[{d}] DSpark(blk={d}): decode={d} toks in {d:.2} ms ({d:.2} tok/s), accept={d}/{d} ({d:.1}%, {d:.2} tok/rd), draft={d:.2}ms verify={d:.2}ms ingest={d:.2}ms | I8_HEAD surv={d:.1} fb={d}/{d} | parity={s}\n", .{
                        si + 1,
                        blk,
                        s_ds.tokens.len,
                        s_ds.dec_ms,
                        s_tps,
                        eng.timings.dspark_accepted,
                        eng.timings.dspark_proposed,
                        s_acc,
                        s_tpr,
                        @as(f64, @floatFromInt(eng.timings.dspark_draft_ns)) / 1e6 / s_rds,
                        @as(f64, @floatFromInt(eng.timings.dspark_verify_ns)) / 1e6 / s_rds,
                        @as(f64, @floatFromInt(eng.timings.dspark_ingest_ns)) / 1e6 / s_rds,
                        if (eng.timings.q4_steps > 0) @as(f64, @floatFromInt(eng.timings.q4_surv_total)) / @as(f64, @floatFromInt(eng.timings.q4_steps)) else 0.0,
                        eng.timings.q4_fallbacks,
                        eng.timings.q4_steps,
                        if (s_match) "BIT-EXACT PASS" else "MISMATCH FAIL",
                    });
                }
            }
        }

        // Prefill pp512 benchmark
        {
            eng.resetKv();
            eng.timings = .{};
            const pp512_n: u32 = 512;
            const pp512_ids = try gpa.alloc(u32, pp512_n);
            defer gpa.free(pp512_ids);
            for (pp512_ids, 0..) |*id, idx| id.* = @intCast(500 + (idx % 4096));
            const t_p5 = nowMs(io);
            _ = try eng.forwardChunk(pp512_ids, 0, true);
            const p5_ms = nowMs(io) - t_p5;
            std.debug.print("[dsv41-hip] Suite Prefill pp512: {d:.2} ms ({d:.2} tok/s)\n", .{
                p5_ms,
                @as(f64, @floatFromInt(pp512_n)) / (p5_ms / 1000.0),
            });
        }

        // Long-context sparse P10 benchmark: pp1024 + 16 decode tokens (triggers P10 38->8 KV gather!)
        eng.resetKv();
        eng.timings = .{};
        const pp_n: u32 = 1024;
        const pp_ids = try gpa.alloc(u32, pp_n);
        defer gpa.free(pp_ids);
        for (pp_ids, 0..) |*id, idx| id.* = @intCast(500 + (idx % 4096));
        const t_pp0 = nowMs(io);
        var ppos: u32 = 0;
        var pnt: u32 = 0;
        while (ppos < pp_n) {
            const ch = @min(max_batch, pp_n - ppos);
            pnt = try eng.forwardChunk(pp_ids[ppos .. ppos + ch], ppos, ppos + ch == pp_n);
            ppos += ch;
        }
        const pp_ms = nowMs(io) - t_pp0;
        std.debug.print("[dsv41-hip] Suite Prefill pp1024: {d:.2} ms ({d:.2} tok/s), P10 gathers={d} reuses={d}\n", .{
            pp_ms,
            @as(f64, @floatFromInt(pp_n)) / (pp_ms / 1000.0),
            eng.timings.p10_gather_count,
            eng.timings.p10_reuse_count,
        });
        eng.timings = .{};
        const t_sd0 = nowMs(io);
        for (0..8) |_| {
            const one = [_]u32{pnt};
            pnt = try eng.forwardChunk(&one, ppos, true);
            ppos += 1;
        }
        const sd_ms = nowMs(io) - t_sd0;
        std.debug.print("[dsv41-hip] Suite Sparse Decode @ctx=1024 (8 steps): {d:.2} ms ({d:.2} ms/tok, {d:.2} tok/s), P10 gathers={d} reuses={d}\n", .{
            sd_ms,
            sd_ms / 8.0,
            8.0 / (sd_ms / 1000.0),
            eng.timings.p10_gather_count,
            eng.timings.p10_reuse_count,
        });
    }
}
