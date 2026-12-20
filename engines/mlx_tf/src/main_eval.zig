//! Evaluation subcommand: dumps final pre-lm_head BF16 hidden states for exact FP32 lm_head + FP64 KL/PPL evaluation.
const main_mod = @import("main.zig");
const mtl = @import("metal4.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const Model = main_mod.Model;
const nowMs = main_mod.nowMs;

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;

const O_WRONLY: c_int = 1;
const O_CREAT: c_int = 0x0200;
const O_TRUNC: c_int = 0x0400;

fn writeAllFd(fd: c_int, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = write(fd, bytes.ptr + off, bytes.len - off);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

pub fn cmdEvalHidden(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var tokens_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var seq_len: usize = 1024;
    var chunk_size: u32 = 256;
    var max_seqs: usize = 0;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--tokens") and i + 1 < rest.len) {
            i += 1;
            tokens_path = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--out") and i + 1 < rest.len) {
            i += 1;
            out_path = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--seq-len") and i + 1 < rest.len) {
            i += 1;
            seq_len = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--chunk") and i + 1 < rest.len) {
            i += 1;
            chunk_size = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--max-seqs") and i + 1 < rest.len) {
            i += 1;
            max_seqs = try std.fmt.parseInt(usize, rest[i], 10);
        }
    }

    if (tokens_path == null or out_path == null) {
        std.debug.print("usage: mlx_tf eval-hidden MODEL_DIR --tokens TOKENS.u32 --out HIDDEN.bf16 [--seq-len 1024] [--chunk 256] [--max-seqs 0]\n", .{});
        return 2;
    }

    const tok_bytes = try st.mapFile(a, tokens_path.?);
    defer st.unmapFile(tok_bytes);
    if (tok_bytes.len % (seq_len * 4) != 0) {
        std.debug.print("tokens file size {d} is not a multiple of seq_len*4 ({d})\n", .{ tok_bytes.len, seq_len * 4 });
        return 2;
    }
    const total_seqs = tok_bytes.len / (seq_len * 4);
    const n_seqs = if (max_seqs > 0) @min(max_seqs, total_seqs) else total_seqs;
    const all_tokens: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, tok_bytes));

    const t0 = nowMs();
    var m = try Model.init(a, ctx, model_dir, .{
        .max_context = @intCast(seq_len + 16),
        .max_rows = @max(chunk_size, 256),
    });
    defer m.deinit();
    const load_ms = nowMs() - t0;
    std.debug.print("eval-hidden: loaded {s} on {s} in {d:.0} ms ({d:.2} GiB weights) | seqs={d} seq_len={d} chunk={d}\n", .{
        model_dir,
        ctx.deviceName(),
        load_ms,
        @as(f64, @floatFromInt(m.w.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
        n_seqs,
        seq_len,
        chunk_size,
    });

    const zout = try a.dupeSentinel(u8, out_path.?, 0);
    defer a.free(zout);
    const fd = open(zout.ptr, O_WRONLY | O_CREAT | O_TRUNC, @as(c_int, 0o644));
    if (fd < 0) return error.OpenOutFailed;
    defer _ = close(fd);

    const H = m.c.hidden_size;
    const dump_f32_res = (getenv("MLX_TF_STOP_LAYER") != null);
    const te0 = nowMs();
    for (0..n_seqs) |s| {
        const ts0 = nowMs();
        m.reset();
        const seq_toks = all_tokens[s * seq_len ..][0..seq_len];
        var offset: usize = 0;
        while (offset < seq_len) {
            const n: u32 = @intCast(@min(seq_len - offset, chunk_size));
            // want_logits=true ensures final layer runs residual_norm with next_w=final_norm into normed_buf for ALL n rows
            _ = try m.forwardCommitChain(seq_toks[offset..][0..n], !dump_f32_res, false);
            const h_bytes: []const u8 = if (dump_f32_res)
                m.ergo_res_buf.ptr[0 .. @as(usize, n) * H * 4]
            else
                m.normed_buf.ptr[0 .. @as(usize, n) * H * 2];
            try writeAllFd(fd, h_bytes);
            offset += n;
        }
        const seq_ms = nowMs() - ts0;
        const tps = @as(f64, @floatFromInt(seq_len)) / (seq_ms / 1e3);
        if ((s + 1) % 4 == 0 or s == 0 or s + 1 == n_seqs) {
            std.debug.print("  seq {d:2}/{d}: {d:.1} ms ({d:.1} tok/s, elapsed {d:.1} s)\n", .{
                s + 1, n_seqs, seq_ms, tps, (nowMs() - te0) / 1e3,
            });
        }
    }

    const tot_s = (nowMs() - te0) / 1e3;
    std.debug.print("eval-hidden: DONE {d} seqs ({d} tokens) in {d:.1} s ({d:.1} tok/s) -> {s}\n", .{
        n_seqs, n_seqs * seq_len, tot_s, @as(f64, @floatFromInt(n_seqs * seq_len)) / tot_s, out_path.?,
    });
    return 0;
}
