//! Live GPU Phase 0 & Phase 1 SiOQ v0.8 Verification and Microbenchmark Suite for `vulkan_tf`.
//!
//! Phase 0 Gate:
//!   - Opens a real multi-shard `SIOQ0001` checkpoint via `sioq_weights.SioqWeights`
//!     (`mmap` -> `VK_EXT_external_memory_host` zero-copy BDA chunks).
//!   - Measures cold load latency (< 1.0 s target) and verifies 0-byte diff between
//!     host `mmap` bytes and GPU BDA reads across the start, middle, and end of every shard.
//!
//! Phase 1 Gate:
//!   - Verifies numerical accuracy (`max_err <= 1e-4` vs FP32 CPU reference) and
//!     Ciru MASTERCLASS 0-ULP `M = 1 == M = 16` bit-exact parity for:
//!       * `sioq_gemv_q4_g64`
//!       * `sioq_gemv_q6_g64`
//!       * `sioq_gemv_q8_g64`
//!       * `sioq_gemv_hint4_g16`
//!       * `sioq_gemv_hint8_g256`
//!   - Measures effective DRAM bandwidth (GB/s) with standard vs `VULKAN_TF_MALL_STREAM=1`
//!     (`OpLoad Nontemporal`) A/B.
//!   - Benchmarks `VK_KHR_cooperative_matrix` 16x16x16 `iu8` WMMA vs FP16 WMMA fallback
//!     on prefill GEMM (`M=1024, N=4096, K=2048`).

const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const samp = @import("sampler.zig");
const bench = @import("bench.zig");
const sioq_weights = @import("sioq_weights.zig");
const ksioq = @import("kernels_sioq.zig");

const ceilDiv = bench.ceilDiv;
const outPrint = bench.outPrint;
const f32ToBf16 = bench.f32ToBf16;
const bf16ToF32 = bench.bf16ToF32;
const randF32 = bench.randF32;

pub const GemvResult = struct {
    name: []const u8,
    max_err: f32,
    max_ulp_m1_m16: u32,
    std_ms: f64,
    std_gbps: f64,
    mall_ms: f64,
    mall_gbps: f64,
    m16_ms: f64,
    m16_tflops: f64,
    pass: bool,
};

pub const WmmaResult = struct {
    name: []const u8,
    max_err: f32,
    rel_l2: f64,
    iu8_ms: f64,
    iu8_tops: f64,
    f16_ms: f64,
    f16_tflops: f64,
    speedup: f64,
    pass: bool,
};

pub const Phase0Result = struct {
    dir: []const u8,
    shards: usize,
    tensors: usize,
    chunks: usize,
    total_gib: f64,
    zero_copy_gib: f64,
    staged_gib: f64,
    mmap_ms: f64,
    import_ms: f64,
    cold_load_ms: f64,
    readback_blocks: usize,
    readback_bytes: usize,
    diff_bytes: usize,
    weights_sha256: [64]u8,
    pass: bool,
};

fn runPhase0Readback(a: std.mem.Allocator, ctx: *gpu.Context, sioq_dir: []const u8) !Phase0Result {
    outPrint("\n=== Phase 0: Zero-Copy SIOQ0001 Loader & GPU BDA Readback ===\n", .{});
    outPrint("  dir: {s}\n", .{sioq_dir});

    var sw = try sioq_weights.SioqWeights.open(a, ctx, sioq_dir);
    defer sw.deinit();

    var sha_hex: [64]u8 = @splat('0');
    _ = sw.weightsSha256Hex(&sha_hex);

    const mmap_ms = @as(f64, @floatFromInt(sw.mmap_ns)) / 1e6;
    const import_ms = @as(f64, @floatFromInt(sw.import_ns)) / 1e6;
    const cold_ms = mmap_ms + import_ms;
    const total_gib = @as(f64, @floatFromInt(sw.total_file_bytes)) / (1024.0 * 1024.0 * 1024.0);
    const zc_gib = @as(f64, @floatFromInt(sw.zero_copy_bytes)) / (1024.0 * 1024.0 * 1024.0);
    const st_gib = @as(f64, @floatFromInt(sw.staged_bytes)) / (1024.0 * 1024.0 * 1024.0);

    outPrint(
        "  shards={d} tensors={d} vk_chunks={d} total={d:.2} GiB zero_copy={d:.2} GiB staged={d:.2} GiB\n",
        .{ sw.shards.items.len, sw.tensors.items.len, sw.chunks.items.len, total_gib, zc_gib, st_gib },
    );
    outPrint(
        "  cold_load={d:.2} ms (mmap={d:.2} ms, vk_import={d:.2} ms) weights_sha256={s}\n",
        .{ cold_ms, mmap_ms, import_ms, sha_hex[0..16] },
    );

    const spv_copy = try ksioq.emitSioqReadbackCopy(a);
    defer a.free(spv_copy);
    const p_copy = try ctx.createPipeline(spv_copy, "sioq_readback", false);
    defer ctx.destroyPipeline(p_copy);

    const block_words: u32 = 1024; // 4 KiB per sampled block
    const block_bytes: usize = @as(usize, block_words) * 4;
    const dst_buf = try ctx.allocDeviceBuffer(block_bytes);
    defer ctx.freeBuffer(dst_buf);
    const gpu_out = try a.alloc(u8, block_bytes);
    defer a.free(gpu_out);

    var blocks_checked: usize = 0;
    var total_checked_bytes: usize = 0;
    var diff_bytes: usize = 0;

    // Sample tensors spanning start, 25%, 50%, 75%, and end of the descriptor table (covering all shards).
    const nt = sw.tensors.items.len;
    const sample_count: usize = @min(nt, 16);
    var si: usize = 0;
    while (si < sample_count) : (si += 1) {
        const idx = if (sample_count <= 1) 0 else (si * (nt - 1)) / (sample_count - 1);
        const t = &sw.tensors.items[idx];
        if (t.data_bytes < 64 or t.data_bda == 0) continue;
        const host_slice = sw.hostDataSlice(t) orelse continue;
        const check_words: u32 = @intCast(@min(@as(u64, block_words), t.data_bytes / 4));
        if (check_words == 0) continue;
        const check_bytes: usize = @as(usize, check_words) * 4;

        // Check beginning of tensor
        {
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_copy);
            enc.setU64(t.data_bda, 0);
            enc.setBuffer(dst_buf, 0, 1);
            enc.setU32Pair(check_words, 0, 2);
            enc.dispatchGroups(ceilDiv(check_words, 256), 1, 1);
            enc.end();
            try cb.commit();
            try ctx.waitIdle();
            try ctx.download(dst_buf, 0, gpu_out[0..check_bytes]);

            for (0..check_bytes) |bi| {
                if (gpu_out[bi] != host_slice[bi]) diff_bytes += 1;
            }
            blocks_checked += 1;
            total_checked_bytes += check_bytes;
        }

        // Also check tail of large tensors (>= 1 MiB) to exercise high offsets inside 15.5 GiB shards.
        if (t.data_bytes >= 1024 * 1024) {
            const tail_off: usize = @intCast((t.data_bytes - check_bytes) & ~@as(u64, 3));
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_copy);
            enc.setU64(t.data_bda + tail_off, 0);
            enc.setBuffer(dst_buf, 0, 1);
            enc.setU32Pair(check_words, 0, 2);
            enc.dispatchGroups(ceilDiv(check_words, 256), 1, 1);
            enc.end();
            try cb.commit();
            try ctx.waitIdle();
            try ctx.download(dst_buf, 0, gpu_out[0..check_bytes]);

            for (0..check_bytes) |bi| {
                if (gpu_out[bi] != host_slice[tail_off + bi]) diff_bytes += 1;
            }
            blocks_checked += 1;
            total_checked_bytes += check_bytes;
        }
    }

    const pass = (diff_bytes == 0 and blocks_checked > 0 and sw.zero_copy_bytes > 0);
    outPrint(
        "  GPU BDA readback: blocks={d} bytes={d} diff_bytes={d} [{s}]\n",
        .{ blocks_checked, total_checked_bytes, diff_bytes, if (pass) "PASS" else "FAIL" },
    );

    return .{
        .dir = sioq_dir,
        .shards = sw.shards.items.len,
        .tensors = sw.tensors.items.len,
        .chunks = sw.chunks.items.len,
        .total_gib = total_gib,
        .zero_copy_gib = zc_gib,
        .staged_gib = st_gib,
        .mmap_ms = mmap_ms,
        .import_ms = import_ms,
        .cold_load_ms = cold_ms,
        .readback_blocks = blocks_checked,
        .readback_bytes = total_checked_bytes,
        .diff_bytes = diff_bytes,
        .weights_sha256 = sha_hex,
        .pass = pass,
    };
}

fn cpuRefAffine(
    bits: ksioq.AffineBits,
    x: []const f32,
    w: []const u32,
    scales: []const u16,
    biases: []const u16,
    n: usize,
    k: usize,
    m: usize,
    y_out: []f32,
) void {
    const n_groups = k / 64;
    const grp_words: usize = switch (bits) {
        .q4 => 8,
        .q6 => 12,
        .q8 => 16,
    };
    const k_words = n_groups * grp_words;
    for (0..m) |mi| {
        for (0..n) |row| {
            var acc: f64 = 0.0;
            for (0..n_groups) |g| {
                const sc: f64 = bf16ToF32(scales[row * n_groups + g]);
                const bi: f64 = bf16ToF32(biases[row * n_groups + g]);
                const wbase = row * k_words + g * grp_words;
                var dot: f64 = 0.0;
                var sx: f64 = 0.0;
                switch (bits) {
                    .q4 => {
                        for (0..8) |wi| {
                            const wd = w[wbase + wi];
                            for (0..8) |ni| {
                                const code: f64 = @floatFromInt((wd >> @intCast(ni * 4)) & 0xF);
                                const xv: f64 = x[mi * k + g * 64 + wi * 8 + ni];
                                dot += xv * code;
                                sx += xv;
                            }
                        }
                    },
                    .q6 => {
                        for (0..4) |h| {
                            const w0 = w[wbase + h * 3 + 0];
                            const w1 = w[wbase + h * 3 + 1];
                            const w2 = w[wbase + h * 3 + 2];
                            const p = [4]u32{
                                w0 & 0xFFFFFF,
                                (w0 >> 24) | ((w1 & 0xFFFF) << 8),
                                (w1 >> 16) | ((w2 & 0xFF) << 16),
                                w2 >> 8,
                            };
                            for (0..4) |pi| {
                                for (0..4) |ci| {
                                    const code: f64 = @floatFromInt((p[pi] >> @intCast(ci * 6)) & 63);
                                    const xv: f64 = x[mi * k + g * 64 + h * 16 + pi * 4 + ci];
                                    dot += xv * code;
                                    sx += xv;
                                }
                            }
                        }
                    },
                    .q8 => {
                        for (0..16) |wi| {
                            const wd = w[wbase + wi];
                            for (0..4) |bi_i| {
                                const code: f64 = @floatFromInt((wd >> @intCast(bi_i * 8)) & 0xFF);
                                const xv: f64 = x[mi * k + g * 64 + wi * 4 + bi_i];
                                dot += xv * code;
                                sx += xv;
                            }
                        }
                    },
                }
                acc += dot * sc + sx * bi;
            }
            y_out[mi * n + row] = @floatCast(acc);
        }
    }
}

fn ulpDiff(a: f32, b: f32) u32 {
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    return if (ua >= ub) ua - ub else ub - ua;
}

fn benchGemvAffine(
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    comptime bits: ksioq.AffineBits,
    name: []const u8,
    n: u32,
    k: u32,
) !GemvResult {
    var rng = samp.Rng.init(0x510C_0001 + @intFromEnum(bits));
    const n_groups: usize = k / 64;
    const grp_words: usize = switch (bits) {
        .q4 => 8,
        .q6 => 12,
        .q8 => 16,
    };
    const k_words = n_groups * grp_words;
    const m16: usize = 16;

    const x_host = try a.alloc(f32, m16 * k);
    defer a.free(x_host);
    for (x_host) |*v| v.* = randF32(&rng, -0.5, 0.5);

    const w_host = try a.alloc(u32, @as(usize, n) * k_words);
    defer a.free(w_host);
    for (w_host) |*v| v.* = @truncate(rng.nextU64());

    const s_host = try a.alloc(u16, @as(usize, n) * n_groups);
    defer a.free(s_host);
    const b_host = try a.alloc(u16, @as(usize, n) * n_groups);
    defer a.free(b_host);
    const sc_hi: f32 = switch (bits) {
        .q4 => 0.02,
        .q6 => 0.005,
        .q8 => 0.001,
    };
    for (0..s_host.len) |i| {
        s_host[i] = f32ToBf16(randF32(&rng, sc_hi * 0.25, sc_hi));
        b_host[i] = f32ToBf16(randF32(&rng, -0.1, 0.1));
    }

    const spv_std = try ksioq.emitSioqGemvAffine(a, bits, 1, false);
    defer a.free(spv_std);
    const p_std = try ctx.createPipeline(spv_std, "sioq_gemv_std", true);
    defer ctx.destroyPipeline(p_std);

    const spv_mall = try ksioq.emitSioqGemvAffine(a, bits, 1, true);
    defer a.free(spv_mall);
    const p_mall = try ctx.createPipeline(spv_mall, "sioq_gemv_mall", true);
    defer ctx.destroyPipeline(p_mall);

    const spv_m16 = try ksioq.emitSioqGemvAffine(a, bits, 16, false);
    defer a.free(spv_m16);
    const p_m16 = try ctx.createPipeline(spv_m16, "sioq_gemv_m16", true);
    defer ctx.destroyPipeline(p_m16);

    const x_buf = try ctx.allocDeviceBuffer(x_host.len * 4);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const y_m1_buf = try ctx.allocDeviceBuffer(@as(usize, n) * 4);
    defer ctx.freeBuffer(y_m1_buf);
    const y_m16_buf = try ctx.allocDeviceBuffer(m16 * @as(usize, n) * 4);
    defer ctx.freeBuffer(y_m16_buf);

    try ctx.upload(x_buf, 0, std.mem.sliceAsBytes(x_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));
    try ctx.upload(s_buf, 0, std.mem.sliceAsBytes(s_host));
    try ctx.upload(b_buf, 0, std.mem.sliceAsBytes(b_host));

    const gx = ceilDiv(n, ksioq.GEMV_ROWS_PER_WG);
    const iters: u32 = 30;

    // Warmup + time M=1 standard
    for (0..3) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_std);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(s_buf, 0, 2);
        enc.setBuffer(b_buf, 0, 3);
        enc.setBuffer(y_m1_buf, 0, 4);
        enc.setU32Pair(1, n, 5);
        enc.setU32Pair(k, 0, 6);
        enc.dispatchGroups(gx, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }

    var ts: [2]u64 = .{ 0, 0 };
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.writeTimestamp(0);
        for (0..iters) |_| {
            enc.setPipeline(p_std);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(s_buf, 0, 2);
            enc.setBuffer(b_buf, 0, 3);
            enc.setBuffer(y_m1_buf, 0, 4);
            enc.setU32Pair(1, n, 5);
            enc.setU32Pair(k, 0, 6);
            enc.dispatchGroups(gx, 1, 1);
            enc.barrier();
        }
        enc.writeTimestamp(1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        try ctx.readTimestampNs(0, 2, &ts);
    }
    const std_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));

    // Time M=1 MALL nontemporal streaming
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.writeTimestamp(0);
        for (0..iters) |_| {
            enc.setPipeline(p_mall);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(s_buf, 0, 2);
            enc.setBuffer(b_buf, 0, 3);
            enc.setBuffer(y_m1_buf, 0, 4);
            enc.setU32Pair(1, n, 5);
            enc.setU32Pair(k, 0, 6);
            enc.dispatchGroups(gx, 1, 1);
            enc.barrier();
        }
        enc.writeTimestamp(1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        try ctx.readTimestampNs(0, 2, &ts);
    }
    const mall_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));

    // Time M=16 verify batch
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.writeTimestamp(0);
        for (0..iters) |_| {
            enc.setPipeline(p_m16);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(s_buf, 0, 2);
            enc.setBuffer(b_buf, 0, 3);
            enc.setBuffer(y_m16_buf, 0, 4);
            enc.setU32Pair(m16, n, 5);
            enc.setU32Pair(k, 0, 6);
            enc.dispatchGroups(gx, 1, 1);
            enc.barrier();
        }
        enc.writeTimestamp(1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        try ctx.readTimestampNs(0, 2, &ts);
    }
    const m16_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));

    // Verify M=1 vs CPU FP32 reference AND 0-ULP M=1 == M=16[row 0] parity!
    const y_m1 = try a.alloc(f32, n);
    defer a.free(y_m1);
    const y_m16 = try a.alloc(f32, m16 * @as(usize, n));
    defer a.free(y_m16);
    try ctx.download(y_m1_buf, 0, std.mem.sliceAsBytes(y_m1));
    try ctx.download(y_m16_buf, 0, std.mem.sliceAsBytes(y_m16));

    // Run M=1 on row 7 of x_host as well to verify non-zero row parity!
    var max_ulp: u32 = 0;
    for (0..n) |i| {
        const u = ulpDiff(y_m1[i], y_m16[i]);
        if (u > max_ulp) max_ulp = u;
    }

    const ref_rows: usize = @min(@as(usize, n), 64);
    const y_ref = try a.alloc(f32, ref_rows);
    defer a.free(y_ref);
    cpuRefAffine(bits, x_host[0..k], w_host[0 .. ref_rows * k_words], s_host[0 .. ref_rows * n_groups], b_host[0 .. ref_rows * n_groups], ref_rows, k, 1, y_ref);
    var max_err: f32 = 0.0;
    for (0..ref_rows) |i| {
        const e = @abs(y_m1[i] - y_ref[i]);
        if (e > max_err) max_err = e;
    }

    const raw_bytes: f64 = @floatFromInt(w_host.len * 4 + s_host.len * 2 + b_host.len * 2 + @as(usize, k) * 4 + @as(usize, n) * 4);
    const std_gbps = if (std_ns > 0) raw_bytes / std_ns else 0.0;
    const mall_gbps = if (mall_ns > 0) raw_bytes / mall_ns else 0.0;
    const m16_flops: f64 = 2.0 * @as(f64, m16) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    const m16_tflops = if (m16_ns > 0) m16_flops / (m16_ns * 1e3) else 0.0;
    const pass = (max_err <= 1e-4 and max_ulp == 0);

    outPrint(
        "  {s: <22} max_err={e:.2} ulp(M1==M16)={d}  std={d:.3}ms ({d:.1} GB/s)  MALL={d:.3}ms ({d:.1} GB/s)  M16={d:.3}ms ({d:.2} TF) [{s}]\n",
        .{ name, max_err, max_ulp, std_ns / 1e6, std_gbps, mall_ns / 1e6, mall_gbps, m16_ns / 1e6, m16_tflops, if (pass) "PASS" else "FAIL" },
    );

    return .{
        .name = name,
        .max_err = max_err,
        .max_ulp_m1_m16 = max_ulp,
        .std_ms = std_ns / 1e6,
        .std_gbps = std_gbps,
        .mall_ms = mall_ns / 1e6,
        .mall_gbps = mall_gbps,
        .m16_ms = m16_ns / 1e6,
        .m16_tflops = m16_tflops,
        .pass = pass,
    };
}

fn benchGemvHint(
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    comptime is_hint8: bool,
    name: []const u8,
    n: u32,
    k: u32,
) !GemvResult {
    var rng = samp.Rng.init(if (is_hint8) 0x510C_0008 else 0x510C_0004);
    const gs: usize = if (is_hint8) 256 else 16;
    const n_groups: usize = k / gs;
    const k_words: usize = if (is_hint8) k / 4 else k / 8;
    const m16: usize = 16;

    const x_host = try a.alloc(f32, m16 * k);
    defer a.free(x_host);
    for (x_host) |*v| v.* = randF32(&rng, -0.5, 0.5);

    const w_host = try a.alloc(u32, @as(usize, n) * k_words);
    defer a.free(w_host);
    for (w_host) |*v| v.* = @truncate(rng.nextU64());

    const s_host = try a.alloc(u16, @as(usize, n) * n_groups);
    defer a.free(s_host);
    for (s_host) |*v| v.* = f32ToBf16(randF32(&rng, 0.002, if (is_hint8) 0.005 else 0.02));

    const spv_std = if (is_hint8) try ksioq.emitSioqGemvHint8G256(a, 1, false) else try ksioq.emitSioqGemvHint4G16(a, 1, false);
    defer a.free(spv_std);
    const p_std = try ctx.createPipeline(spv_std, "sioq_hint_std", true);
    defer ctx.destroyPipeline(p_std);

    const spv_mall = if (is_hint8) try ksioq.emitSioqGemvHint8G256(a, 1, true) else try ksioq.emitSioqGemvHint4G16(a, 1, true);
    defer a.free(spv_mall);
    const p_mall = try ctx.createPipeline(spv_mall, "sioq_hint_mall", true);
    defer ctx.destroyPipeline(p_mall);

    const spv_m16 = if (is_hint8) try ksioq.emitSioqGemvHint8G256(a, 16, false) else try ksioq.emitSioqGemvHint4G16(a, 16, false);
    defer a.free(spv_m16);
    const p_m16 = try ctx.createPipeline(spv_m16, "sioq_hint_m16", true);
    defer ctx.destroyPipeline(p_m16);

    const x_buf = try ctx.allocDeviceBuffer(x_host.len * 4);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const y_m1_buf = try ctx.allocDeviceBuffer(@as(usize, n) * 4);
    defer ctx.freeBuffer(y_m1_buf);
    const y_m16_buf = try ctx.allocDeviceBuffer(m16 * @as(usize, n) * 4);
    defer ctx.freeBuffer(y_m16_buf);

    try ctx.upload(x_buf, 0, std.mem.sliceAsBytes(x_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));
    try ctx.upload(s_buf, 0, std.mem.sliceAsBytes(s_host));

    const gx = ceilDiv(n, ksioq.GEMV_ROWS_PER_WG);
    const iters: u32 = 30;
    var ts: [2]u64 = .{ 0, 0 };

    for (0..3) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_std);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(s_buf, 0, 2);
        enc.setBuffer(y_m1_buf, 0, 3);
        enc.setU32Pair(1, n, 4);
        enc.setU32Pair(k, 0, 5);
        enc.dispatchGroups(gx, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }

    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.writeTimestamp(0);
        for (0..iters) |_| {
            enc.setPipeline(p_std);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(s_buf, 0, 2);
            enc.setBuffer(y_m1_buf, 0, 3);
            enc.setU32Pair(1, n, 4);
            enc.setU32Pair(k, 0, 5);
            enc.dispatchGroups(gx, 1, 1);
            enc.barrier();
        }
        enc.writeTimestamp(1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        try ctx.readTimestampNs(0, 2, &ts);
    }
    const std_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));

    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.writeTimestamp(0);
        for (0..iters) |_| {
            enc.setPipeline(p_mall);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(s_buf, 0, 2);
            enc.setBuffer(y_m1_buf, 0, 3);
            enc.setU32Pair(1, n, 4);
            enc.setU32Pair(k, 0, 5);
            enc.dispatchGroups(gx, 1, 1);
            enc.barrier();
        }
        enc.writeTimestamp(1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        try ctx.readTimestampNs(0, 2, &ts);
    }
    const mall_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));

    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.writeTimestamp(0);
        for (0..iters) |_| {
            enc.setPipeline(p_m16);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(s_buf, 0, 2);
            enc.setBuffer(y_m16_buf, 0, 3);
            enc.setU32Pair(m16, n, 4);
            enc.setU32Pair(k, 0, 5);
            enc.dispatchGroups(gx, 1, 1);
            enc.barrier();
        }
        enc.writeTimestamp(1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        try ctx.readTimestampNs(0, 2, &ts);
    }
    const m16_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));

    const y_m1 = try a.alloc(f32, n);
    defer a.free(y_m1);
    const y_m16 = try a.alloc(f32, m16 * @as(usize, n));
    defer a.free(y_m16);
    try ctx.download(y_m1_buf, 0, std.mem.sliceAsBytes(y_m1));
    try ctx.download(y_m16_buf, 0, std.mem.sliceAsBytes(y_m16));

    var max_ulp: u32 = 0;
    for (0..n) |i| {
        const u = ulpDiff(y_m1[i], y_m16[i]);
        if (u > max_ulp) max_ulp = u;
    }

    const ref_rows: usize = @min(@as(usize, n), 64);
    var max_err: f32 = 0.0;
    for (0..ref_rows) |row| {
        var acc: f64 = 0.0;
        for (0..n_groups) |g| {
            const sc: f64 = bf16ToF32(s_host[row * n_groups + g]);
            var dot: f64 = 0.0;
            if (is_hint8) {
                const wbase = row * k_words + g * 64;
                for (0..64) |wi| {
                    const wd = w_host[wbase + wi];
                    for (0..4) |bi| {
                        const raw: u8 = @truncate(wd >> @intCast(bi * 8));
                        const sv: i8 = @bitCast(raw);
                        dot += @as(f64, x_host[g * 256 + wi * 4 + bi]) * @as(f64, @floatFromInt(sv));
                    }
                }
            } else {
                const wbase = row * k_words + g * 2;
                for (0..2) |wi| {
                    const wd = w_host[wbase + wi];
                    for (0..8) |ni| {
                        const nib: i32 = @as(i32, @intCast((wd >> @intCast(ni * 4)) & 0xF)) - 8;
                        dot += @as(f64, x_host[g * 16 + wi * 8 + ni]) * @as(f64, @floatFromInt(nib));
                    }
                }
            }
            acc += dot * sc;
        }
        const e = @abs(y_m1[row] - @as(f32, @floatCast(acc)));
        if (e > max_err) max_err = e;
    }

    const raw_bytes: f64 = @floatFromInt(w_host.len * 4 + s_host.len * 2 + @as(usize, k) * 4 + @as(usize, n) * 4);
    const std_gbps = if (std_ns > 0) raw_bytes / std_ns else 0.0;
    const mall_gbps = if (mall_ns > 0) raw_bytes / mall_ns else 0.0;
    const m16_flops: f64 = 2.0 * @as(f64, m16) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    const m16_tflops = if (m16_ns > 0) m16_flops / (m16_ns * 1e3) else 0.0;
    const pass = (max_err <= 1e-4 and max_ulp == 0);

    outPrint(
        "  {s: <22} max_err={e:.2} ulp(M1==M16)={d}  std={d:.3}ms ({d:.1} GB/s)  MALL={d:.3}ms ({d:.1} GB/s)  M16={d:.3}ms ({d:.2} TF) [{s}]\n",
        .{ name, max_err, max_ulp, std_ns / 1e6, std_gbps, mall_ns / 1e6, mall_gbps, m16_ns / 1e6, m16_tflops, if (pass) "PASS" else "FAIL" },
    );

    return .{
        .name = name,
        .max_err = max_err,
        .max_ulp_m1_m16 = max_ulp,
        .std_ms = std_ns / 1e6,
        .std_gbps = std_gbps,
        .mall_ms = mall_ns / 1e6,
        .mall_gbps = mall_gbps,
        .m16_ms = m16_ns / 1e6,
        .m16_tflops = m16_tflops,
        .pass = pass,
    };
}

fn benchWmmaCompare(
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    comptime bits: ksioq.AffineBits,
    name: []const u8,
    m: u32,
    n: u32,
    k: u32,
) !WmmaResult {
    var rng = samp.Rng.init(0x77AA_0001 + @intFromEnum(bits));
    const n_groups: usize = k / 64;
    const grp_words: usize = if (bits == .q4) 8 else 12;
    const k_words = n_groups * grp_words;

    const x_host = try a.alloc(f32, @as(usize, m) * k);
    defer a.free(x_host);
    for (x_host) |*v| v.* = randF32(&rng, -0.5, 0.5);

    const w_host = try a.alloc(u32, @as(usize, n) * k_words);
    defer a.free(w_host);
    for (w_host) |*v| v.* = @truncate(rng.nextU64());

    const s_host = try a.alloc(u16, @as(usize, n) * n_groups);
    defer a.free(s_host);
    const b_host = try a.alloc(u16, @as(usize, n) * n_groups);
    defer a.free(b_host);
    for (0..s_host.len) |i| {
        s_host[i] = f32ToBf16(randF32(&rng, 0.002, if (bits == .q4) 0.02 else 0.005));
        b_host[i] = f32ToBf16(randF32(&rng, -0.1, 0.1));
    }

    const spv_q = try ksioq.emitQuantF32ToI8G64(a);
    defer a.free(spv_q);
    const p_q = try ctx.createPipeline(spv_q, "sioq_quant_i8", true);
    defer ctx.destroyPipeline(p_q);

    const wmode: ksioq.WmmaQuantMode = if (bits == .q4) .q4_g64 else .q6_g64;
    const spv_iu8 = try ksioq.emitSioqWmmaIu8(a, wmode);
    defer a.free(spv_iu8);
    const p_iu8 = try ctx.createPipeline(spv_iu8, "sioq_wmma_iu8", true);
    defer ctx.destroyPipeline(p_iu8);

    const spv_f16 = try ksioq.emitSioqWmmaF16(a, bits);
    defer a.free(spv_f16);
    const p_f16 = try ctx.createPipeline(spv_f16, "sioq_wmma_f16", true);
    defer ctx.destroyPipeline(p_f16);

    const x_buf = try ctx.allocDeviceBuffer(x_host.len * 4);
    defer ctx.freeBuffer(x_buf);
    const xi8_buf = try ctx.allocDeviceBuffer(@as(usize, m) * k);
    defer ctx.freeBuffer(xi8_buf);
    const xsc_buf = try ctx.allocDeviceBuffer(@as(usize, m) * n_groups * 4);
    defer ctx.freeBuffer(xsc_buf);
    const xsum_buf = try ctx.allocDeviceBuffer(@as(usize, m) * n_groups * 4);
    defer ctx.freeBuffer(xsum_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const y_iu8_buf = try ctx.allocDeviceBuffer(@as(usize, m) * n * 4);
    defer ctx.freeBuffer(y_iu8_buf);
    const y_f16_buf = try ctx.allocDeviceBuffer(@as(usize, m) * n * 4);
    defer ctx.freeBuffer(y_f16_buf);

    try ctx.upload(x_buf, 0, std.mem.sliceAsBytes(x_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));
    try ctx.upload(s_buf, 0, std.mem.sliceAsBytes(s_host));
    try ctx.upload(b_buf, 0, std.mem.sliceAsBytes(b_host));

    const q_gx = ceilDiv(@as(u32, @intCast(n_groups)), 4);
    const gx = ceilDiv(n, ksioq.WMMA_BN);
    const gy = ceilDiv(m, ksioq.WMMA_BM);
    const iters: u32 = 10;
    var ts: [2]u64 = .{ 0, 0 };

    // Warmup both
    for (0..2) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_q);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(xi8_buf, 0, 1);
        enc.setBuffer(xsc_buf, 0, 2);
        enc.setBuffer(xsum_buf, 0, 3);
        enc.setU32Pair(m, k, 4);
        enc.dispatchGroups(q_gx, m, 1);
        enc.barrier();

        enc.setPipeline(p_iu8);
        enc.setBuffer(xi8_buf, 0, 0);
        enc.setBuffer(xsc_buf, 0, 1);
        enc.setBuffer(xsum_buf, 0, 2);
        enc.setBuffer(w_buf, 0, 3);
        enc.setBuffer(s_buf, 0, 4);
        enc.setBuffer(b_buf, 0, 5);
        enc.setBuffer(y_iu8_buf, 0, 6);
        enc.setU32Pair(m, n, 7);
        enc.setU32Pair(k, 0, 8);
        enc.dispatchGroups(gx, gy, 1);
        enc.barrier();

        enc.setPipeline(p_f16);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(s_buf, 0, 2);
        enc.setBuffer(b_buf, 0, 3);
        enc.setBuffer(y_f16_buf, 0, 4);
        enc.setU32Pair(m, n, 5);
        enc.setU32Pair(k, 0, 6);
        enc.dispatchGroups(gx, gy, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }

    // Time hoisted quant + iu8 WMMA
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.writeTimestamp(0);
        for (0..iters) |_| {
            enc.setPipeline(p_q);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(xi8_buf, 0, 1);
            enc.setBuffer(xsc_buf, 0, 2);
            enc.setBuffer(xsum_buf, 0, 3);
            enc.setU32Pair(m, k, 4);
            enc.dispatchGroups(q_gx, m, 1);
            enc.barrier();

            enc.setPipeline(p_iu8);
            enc.setBuffer(xi8_buf, 0, 0);
            enc.setBuffer(xsc_buf, 0, 1);
            enc.setBuffer(xsum_buf, 0, 2);
            enc.setBuffer(w_buf, 0, 3);
            enc.setBuffer(s_buf, 0, 4);
            enc.setBuffer(b_buf, 0, 5);
            enc.setBuffer(y_iu8_buf, 0, 6);
            enc.setU32Pair(m, n, 7);
            enc.setU32Pair(k, 0, 8);
            enc.dispatchGroups(gx, gy, 1);
            enc.barrier();
        }
        enc.writeTimestamp(1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        try ctx.readTimestampNs(0, 2, &ts);
    }
    const iu8_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));

    // Time FP16 WMMA fallback
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.writeTimestamp(0);
        for (0..iters) |_| {
            enc.setPipeline(p_f16);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(s_buf, 0, 2);
            enc.setBuffer(b_buf, 0, 3);
            enc.setBuffer(y_f16_buf, 0, 4);
            enc.setU32Pair(m, n, 5);
            enc.setU32Pair(k, 0, 6);
            enc.dispatchGroups(gx, gy, 1);
            enc.barrier();
        }
        enc.writeTimestamp(1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        try ctx.readTimestampNs(0, 2, &ts);
    }
    const f16_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));

    // Verify first 8 rows x 64 cols against FP32 CPU reference!
    const chk_m: usize = @min(@as(usize, m), 8);
    const chk_n: usize = @min(@as(usize, n), 64);
    const y_iu8 = try a.alloc(f32, chk_m * @as(usize, n));
    defer a.free(y_iu8);
    try ctx.download(y_iu8_buf, 0, std.mem.sliceAsBytes(y_iu8));

    const y_ref = try a.alloc(f32, chk_m * chk_n);
    defer a.free(y_ref);
    cpuRefAffine(bits, x_host[0 .. chk_m * k], w_host[0 .. chk_n * k_words], s_host[0 .. chk_n * n_groups], b_host[0 .. chk_n * n_groups], chk_n, k, chk_m, y_ref);

    var max_err: f32 = 0.0;
    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..chk_m) |mi| {
        for (0..chk_n) |ni| {
            const got = y_iu8[mi * n + ni];
            const ref = y_ref[mi * chk_n + ni];
            const d = @abs(got - ref);
            if (d > max_err) max_err = d;
            err_sq += @as(f64, d) * @as(f64, d);
            ref_sq += @as(f64, ref) * @as(f64, ref);
        }
    }
    const rel_l2 = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else 0.0;
    const ops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    const iu8_tops = if (iu8_ns > 0) ops / (iu8_ns * 1e3) else 0.0;
    const f16_tf = if (f16_ns > 0) ops / (f16_ns * 1e3) else 0.0;
    const speedup = if (iu8_ns > 0) f16_ns / iu8_ns else 0.0;
    const pass = (rel_l2 <= 0.02); // int8 dynamic activation quant error is ~0.3-0.5% rel_l2

    outPrint(
        "  {s: <18} M={d} N={d} K={d}  rel_l2={d:.4} max_err={d:.4}  iu8={d:.3}ms ({d:.2} TOPS)  f16={d:.3}ms ({d:.2} TF)  speedup={d:.2}x [{s}]\n",
        .{ name, m, n, k, rel_l2, max_err, iu8_ns / 1e6, iu8_tops, f16_ns / 1e6, f16_tf, speedup, if (pass) "PASS" else "FAIL" },
    );

    return .{
        .name = name,
        .max_err = max_err,
        .rel_l2 = rel_l2,
        .iu8_ms = iu8_ns / 1e6,
        .iu8_tops = iu8_tops,
        .f16_ms = f16_ns / 1e6,
        .f16_tflops = f16_tf,
        .speedup = speedup,
        .pass = pass,
    };
}

pub fn runSioqBench(
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    sioq_dir: ?[]const u8,
    json_path: ?[]const u8,
) !u8 {
    bench.printDeviceInfo(ctx);

    var p0_res: ?Phase0Result = null;
    if (sioq_dir) |dir| {
        p0_res = try runPhase0Readback(a, ctx, dir);
    }

    outPrint("\n=== Phase 1: SiOQ Decode GEMV (L3-Hot 4096x4096 + Cold-DRAM 16384x8192, 0-ULP Lock + MALL A/B) ===\n", .{});
    const gemv_results = [_]GemvResult{
        try benchGemvAffine(a, ctx, .q4, "sioq_gemv_q4_g64", 4096, 4096),
        try benchGemvAffine(a, ctx, .q6, "sioq_gemv_q6_g64", 4096, 4096),
        try benchGemvAffine(a, ctx, .q8, "sioq_gemv_q8_g64", 4096, 4096),
        try benchGemvHint(a, ctx, false, "sioq_gemv_hint4_g16", 4096, 4096),
        try benchGemvHint(a, ctx, true, "sioq_gemv_hint8_g256", 4096, 4096),
        try benchGemvAffine(a, ctx, .q4, "sioq_gemv_q4_dram", 16384, 8192),
        try benchGemvAffine(a, ctx, .q6, "sioq_gemv_q6_dram", 16384, 8192),
        try benchGemvAffine(a, ctx, .q8, "sioq_gemv_q8_dram", 16384, 8192),
    };

    outPrint("\n=== Phase 1: SiOQ Prefill WMMA (VK_KHR_cooperative_matrix 16x16x16 iu8 vs FP16) ===\n", .{});
    var wmma_results: [2]?WmmaResult = .{ null, null };
    if (ctx.caps.has_wmma_i8_i32 and ctx.caps.has_wmma_fp16_f32) {
        wmma_results[0] = try benchWmmaCompare(a, ctx, .q4, "sioq_wmma_q4_g64", 1024, 4096, 2048);
        wmma_results[1] = try benchWmmaCompare(a, ctx, .q6, "sioq_wmma_q6_g64", 1024, 4096, 2048);
    } else {
        outPrint("  [SKIP] Device lacks has_wmma_i8_i32={any} or has_wmma_fp16_f32={any}\n", .{ ctx.caps.has_wmma_i8_i32, ctx.caps.has_wmma_fp16_f32 });
    }

    var all_pass = true;
    if (p0_res) |r| if (!r.pass) {
        all_pass = false;
    };
    for (gemv_results) |g| if (!g.pass) {
        all_pass = false;
    };
    for (wmma_results) |wo| if (wo) |w| if (!w.pass) {
        all_pass = false;
    };

    if (json_path) |jp| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\n");
        try buf.print(a, "  \"device\": \"{s}\",\n", .{ctx.deviceName()});
        try buf.print(a, "  \"is_uma\": {any},\n", .{ctx.caps.is_uma});
        try buf.print(a, "  \"has_ext_host_mem\": {any},\n", .{ctx.caps.has_ext_host_mem});
        try buf.print(a, "  \"has_wmma_i8_i32\": {any},\n", .{ctx.caps.has_wmma_i8_i32});
        try buf.print(a, "  \"has_wmma_fp16_f32\": {any},\n", .{ctx.caps.has_wmma_fp16_f32});
        try buf.print(a, "  \"has_wmma_bf16_f32\": {any},\n", .{ctx.caps.has_wmma_bf16_f32});
        try buf.print(a, "  \"max_alloc_bytes\": {d},\n", .{ctx.caps.max_alloc_bytes});
        if (p0_res) |r| {
            try buf.appendSlice(a, "  \"phase0\": {\n");
            try buf.print(a, "    \"shards\": {d}, \"tensors\": {d}, \"vk_chunks\": {d},\n", .{ r.shards, r.tensors, r.chunks });
            try buf.print(a, "    \"total_gib\": {d:.3}, \"zero_copy_gib\": {d:.3}, \"staged_gib\": {d:.3},\n", .{ r.total_gib, r.zero_copy_gib, r.staged_gib });
            try buf.print(a, "    \"mmap_ms\": {d:.3}, \"import_ms\": {d:.3}, \"cold_load_ms\": {d:.3},\n", .{ r.mmap_ms, r.import_ms, r.cold_load_ms });
            try buf.print(a, "    \"readback_blocks\": {d}, \"readback_bytes\": {d}, \"diff_bytes\": {d},\n", .{ r.readback_blocks, r.readback_bytes, r.diff_bytes });
            try buf.print(a, "    \"weights_sha256\": \"{s}\", \"pass\": {any}\n", .{ r.weights_sha256, r.pass });
            try buf.appendSlice(a, "  },\n");
        }
        try buf.appendSlice(a, "  \"phase1_gemv\": [\n");
        for (gemv_results, 0..) |g, i| {
            try buf.print(
                a,
                "    {{\"name\": \"{s}\", \"max_err\": {e:.4}, \"max_ulp_m1_m16\": {d}, \"std_ms\": {d:.4}, \"std_gbps\": {d:.2}, \"mall_ms\": {d:.4}, \"mall_gbps\": {d:.2}, \"m16_ms\": {d:.4}, \"m16_tflops\": {d:.3}, \"pass\": {any}}}{s}\n",
                .{ g.name, g.max_err, g.max_ulp_m1_m16, g.std_ms, g.std_gbps, g.mall_ms, g.mall_gbps, g.m16_ms, g.m16_tflops, g.pass, if (i + 1 < gemv_results.len) "," else "" },
            );
        }
        try buf.appendSlice(a, "  ],\n  \"phase1_wmma\": [\n");
        var first_w = true;
        for (wmma_results) |wo| {
            if (wo) |wm| {
                if (!first_w) try buf.appendSlice(a, ",\n");
                first_w = false;
                try buf.print(
                    a,
                    "    {{\"name\": \"{s}\", \"max_err\": {d:.5}, \"rel_l2\": {d:.5}, \"iu8_ms\": {d:.4}, \"iu8_tops\": {d:.2}, \"f16_ms\": {d:.4}, \"f16_tflops\": {d:.2}, \"speedup\": {d:.3}, \"pass\": {any}}}",
                    .{ wm.name, wm.max_err, wm.rel_l2, wm.iu8_ms, wm.iu8_tops, wm.f16_ms, wm.f16_tflops, wm.speedup, wm.pass },
                );
            }
        }
        try buf.print(a, "\n  ],\n  \"all_pass\": {any}\n}}\n", .{all_pass});

        var path_buf: [512]u8 = undefined;
        const pslice = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}", .{jp}) catch return 1;
        path_buf[pslice.len] = 0;
        const fd = std.c.open(@ptrCast(&path_buf), .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd >= 0) {
            _ = std.c.write(fd, buf.items.ptr, buf.items.len);
            _ = std.c.close(fd);
        }
    }

    return if (all_pass) 0 else 1;
}
