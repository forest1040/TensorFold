//! Host unit tests for Muse-Glimmer-1.5 HIP 50L ViT and Split-KV grid.z Flash-Decoding:
//! config/shape validation, 809 tensor count & 3,843,691,520 B audit, Split-K grid.z plan & clamping,
//! spanOverlap math, window perm/2D RoPE, fake HIP runtime loading all 13 vision + 3 attention symbols,
//! rocBLAS GEMM reuse smoke test (image + video), and safetensors fail-closed loader.
const std = @import("std");
const core = @import("core");
const hip = @import("hip");
const cfg_mod = @import("cuda_config.zig");
const kernels = @import("hip_kernels.zig");
const fwd = @import("hip_forward.zig");
const vision = @import("hip_vision.zig");
const native = @import("hip_native.zig");
const t = std.testing;

test "muse_glimmer hip_vision: default 50L config, tensor count 806+2+1, exact BF16 bytes, and validation" {
    const cfg: vision.VisionConfig = .{};
    try vision.validateConfig(&cfg);
    try t.expectEqual(@as(u32, 1536), cfg.hidden_size);
    try t.expectEqual(@as(u32, 8960), cfg.intermediate_size);
    try t.expectEqual(@as(u32, 16), cfg.num_attention_heads);
    try t.expectEqual(@as(u32, 96), cfg.headDim());
    try t.expectEqual(@as(u32, 50), cfg.num_hidden_layers);
    try t.expectEqual(@as(u32, 1176), cfg.patchInputDim());
    try t.expectEqual(@as(u32, 6144), cfg.out_hidden_size);
    try t.expectEqual(@as(u32, 4096), cfg.projector_hidden_size);
    try t.expectEqual(@as(u32, 6656), cfg.text_hidden_size);
    try t.expectEqual(@as(u32, 2), cfg.videoPoolFactor());

    // Exact full-attention mask: every 4th layer (i % 4 == 3) plus final layer 49.
    for (0..50) |i| {
        try t.expectEqual((i % 4 == 3) or (i == 49), cfg.is_full_layer[i]);
    }

    // 806 vision_tower (6 stem + 50 * 16) + 2 vision_adapter + 1 vision_projection = 809.
    try t.expectEqual(@as(usize, 809), vision.expectedVisionTensorCount(&cfg));
    try t.expectEqual(@as(u64, 3_843_691_520), try vision.visionWeightBytes(&cfg));

    // Reject invalid head_dim, merge_size, out_hidden_size, eps, and rope_theta.
    var bad = cfg;
    bad.num_attention_heads = 12;
    try t.expectError(error.UnsupportedVisionHeadDim, vision.validateConfig(&bad));
    bad = cfg;
    bad.merge_size = 4;
    try t.expectError(error.InvalidConfig, vision.validateConfig(&bad));
    bad = cfg;
    bad.out_hidden_size = 3072;
    try t.expectError(error.InvalidConfig, vision.validateConfig(&bad));
    bad = cfg;
    bad.layer_norm_eps = 0.0;
    try t.expectError(error.InvalidConfig, vision.validateConfig(&bad));
    bad = cfg;
    bad.rope_theta = -1.0;
    try t.expectError(error.InvalidConfig, vision.validateConfig(&bad));

    // explain() covers vision errors cleanly.
    for ([_]anyerror{
        error.VisionNotEnabled,
        error.MissingVisionConfig,
        error.InvalidVisionGrid,
        error.InvalidVisionPixels,
        error.UnsupportedVisionHeadDim,
    }) |err| {
        try t.expect(native.VisionHandle.explain(err) != null);
    }
}

test "muse_glimmer hip splitk: grid.z plan, 32 MiB cap, chooseSplits, and alignment guards" {
    const cfg: cfg_mod.Config = .{
        .hidden = 6656,
        .heads = 32,
        .kv_heads = 2,
        .head_dim = 128,
        .layers = 64,
        .intermediate = 26624,
        .vocab = 202048,
        .max_position = 32768,
        .sliding_window = 512,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-5,
        .qk_scale_factor = 1.0,
        .output_multiplier = 1.0,
        .final_logit_softcapping = 30.0,
        .dtype = .bf16,
    };

    // gfx1151 (40 CUs, target_blocks = 80) across single-row and copy-drafts windows.
    try t.expectEqual(@as(u32, 40), kernels.chooseSplits(1, 2, 32768, 40));
    try t.expectEqual(@as(u32, 5), kernels.chooseSplits(8, 2, 32768, 40));
    try t.expectEqual(@as(u32, 3), kernels.chooseSplits(16, 2, 32768, 40));
    try t.expectEqual(@as(u32, 1), kernels.chooseSplits(64, 2, 32768, 40));
    // Short context clamped by max_len.
    try t.expectEqual(@as(u32, 1), kernels.chooseSplits(1, 2, 32, 40));
    try t.expectEqual(@as(u32, 2), kernels.chooseSplits(1, 2, 128, 40));
    // Extreme CU count clamped by attn_max_splits (128).
    try t.expectEqual(kernels.attn_max_splits, kernels.chooseSplits(1, 2, 65536, 4096));
    // Zero inputs return 1 safely.
    try t.expectEqual(@as(u32, 1), kernels.chooseSplits(0, 2, 32768, 40));
    try t.expectEqual(@as(u32, 1), kernels.chooseSplits(1, 0, 32768, 40));
    try t.expectEqual(@as(u32, 1), kernels.chooseSplits(1, 2, 0, 40));

    // Bounded scratch plan on gfx1151 (40 CUs): exact peak row*splits = 78 (at r=39, sp=2).
    const plan_gfx1151 = fwd.splitkPlan(&cfg, 512, 32768, 40);
    try t.expectEqual(@as(u64, 78), plan_gfx1151.row_splits);
    try t.expect(plan_gfx1151.total_bytes > 0);
    try t.expect(plan_gfx1151.total_bytes <= fwd.max_splitk_bytes);

    // Hard 32 MiB cap enforced even with huge CU count.
    const plan_huge = fwd.splitkPlan(&cfg, 64, 65536, 4096);
    try t.expect(plan_huge.total_bytes <= fwd.max_splitk_bytes);
    try t.expect(plan_huge.row_splits > 0);

    // Unsupported head_dim or non-divisible GQA returns empty plan.
    var bad_cfg = cfg;
    bad_cfg.head_dim = 64;
    try t.expectEqual(@as(u64, 0), fwd.splitkPlan(&bad_cfg, 16, 4096, 40).total_bytes);
    bad_cfg = cfg;
    bad_cfg.kv_heads = 3;
    try t.expectEqual(@as(u64, 0), fwd.splitkPlan(&bad_cfg, 16, 4096, 40).total_bytes);

    // 16B alignment and geometry guards for fast GQA / Split-K dispatch.
    try t.expect(fwd.canUseFastGqa(&cfg, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000));
    try t.expect(fwd.canUseFastGqa(&cfg, 0x1000, 0x2000, 0x3000, 0, 0x5000));
    try t.expect(!fwd.canUseFastGqa(&cfg, 0x1002, 0x2000, 0x3000, 0x4000, 0x5000));
    try t.expect(!fwd.canUseFastGqa(&cfg, 0x1000, 0x2004, 0x3000, 0x4000, 0x5000));
    try t.expect(!fwd.canUseFastGqa(&cfg, 0x1000, 0x2000, 0x3000, 0x4008, 0x5000));
    try t.expect(!fwd.canUseFastGqa(&bad_cfg, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000));
}

test "muse_glimmer hip_vision: window permutation bijection and 2D RoPE unit-circle invariants" {
    const cfg: vision.VisionConfig = .{};
    const gh: u32 = 36;
    const gw: u32 = 34; // crosses 32x32 window boundaries in both axes
    const n: usize = @as(usize, gh) * gw;
    const perm = try t.allocator.alloc(u32, n);
    defer t.allocator.free(perm);
    const inv_perm = try t.allocator.alloc(u32, n);
    defer t.allocator.free(inv_perm);
    const bounds = try t.allocator.alloc([2]u32, n);
    defer t.allocator.free(bounds);

    vision.buildWindowPermAndBounds(&cfg, gh, gw, perm, inv_perm, bounds);
    for (0..n) |i| {
        try t.expectEqual(@as(u32, @intCast(i)), inv_perm[perm[i]]);
        const sb = bounds[i];
        try t.expect(sb[0] <= i and i < sb[1] and sb[1] <= n);
        try t.expect(sb[1] - sb[0] <= 32 * 32);
    }
    try t.expectEqual([2]u32{ 0, 1024 }, bounds[0]);
    try t.expectEqual([2]u32{ @intCast(n - 8), @intCast(n) }, bounds[n - 1]);

    const half_d: usize = cfg.headDim() / 2;
    const cos_t = try t.allocator.alloc(f32, n * half_d);
    defer t.allocator.free(cos_t);
    const sin_t = try t.allocator.alloc(f32, n * half_d);
    defer t.allocator.free(sin_t);
    vision.buildRope2dTables(&cfg, gw, perm, cos_t, sin_t);
    for (0..n * half_d) |k| {
        const mag = cos_t[k] * cos_t[k] + sin_t[k] * sin_t[k];
        try t.expectApproxEqAbs(@as(f32, 1.0), mag, 1e-6);
    }
}

test "muse_glimmer hip_vision: spanOverlap math across chunk boundaries" {
    const sp: vision.VisSpan = .{ .pos = 10, .count = 8, .src_row = 4 };
    try t.expect(vision.spanOverlap(sp, 0, 10) == null);
    try t.expect(vision.spanOverlap(sp, 18, 5) == null);
    try t.expectEqual(vision.Overlap{ .count = 3, .src_row = 4, .dst_row = 10 }, vision.spanOverlap(sp, 0, 13).?);
    try t.expectEqual(vision.Overlap{ .count = 4, .src_row = 6, .dst_row = 0 }, vision.spanOverlap(sp, 12, 4).?);
    try t.expectEqual(vision.Overlap{ .count = 2, .src_row = 10, .dst_row = 0 }, vision.spanOverlap(sp, 16, 10).?);
    try t.expectEqual(vision.Overlap{ .count = 8, .src_row = 4, .dst_row = 5 }, vision.spanOverlap(sp, 5, 20).?);
    try t.expect(vision.spanOverlap(.{ .pos = 10, .count = 0, .src_row = 0 }, 0, 20) == null);
    try t.expect(vision.spanOverlap(.{ .pos = std.math.maxInt(u32) - 1, .count = 10, .src_row = 0 }, 0, 10) == null);
}

test "muse_glimmer hip_vision: fake HIP runtime loads all 13 vision symbols, launches Split-K grid.z, and encodes image+video via rocBLAS" {
    const Rec = struct {
        const Call = struct { sym: []const u8, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint };
        var loaded_mods: usize = 0;
        var loaded_fns: usize = 0;
        var calls: std.ArrayList(Call) = .empty;
        var fn_names: [32][]const u8 = undefined;
        var allocs: std.AutoHashMapUnmanaged(usize, []align(16) u8) = .empty;
        var gpa: std.mem.Allocator = undefined;
        var blas_calls: usize = 0;

        fn memAlloc(out: *hip.abi.DevicePtr, bytes: usize) callconv(.c) hip.abi.Result {
            const buf = gpa.alignedAlloc(u8, .@"16", @max(bytes, 16)) catch return 2;
            const addr: usize = @intFromPtr(buf.ptr);
            allocs.put(gpa, addr, buf) catch {
                gpa.free(buf);
                return 2;
            };
            out.* = @ptrCast(buf.ptr);
            return 0;
        }
        fn memFree(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
            if (ptr == null) return 0;
            if (allocs.fetchRemove(@intFromPtr(ptr))) |kv| {
                gpa.free(kv.value);
                return 0;
            }
            return 1;
        }
        fn htod(dst: hip.abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) hip.abi.Result {
            if (n > 0) @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], src[0..n]);
            return 0;
        }
        fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
            return 0;
        }
        fn loadMod(out: *hip.abi.Module, _: [*]const u8) callconv(.c) hip.abi.Result {
            loaded_mods += 1;
            out.* = @ptrFromInt(0x5000 + loaded_mods);
            return 0;
        }
        fn unloadMod(_: hip.abi.Module) callconv(.c) hip.abi.Result {
            return 0;
        }
        fn getFn(out: *hip.abi.Function, _: hip.abi.Module, cname: [*:0]const u8) callconv(.c) hip.abi.Result {
            const idx = loaded_fns;
            loaded_fns += 1;
            fn_names[idx] = std.mem.span(cname);
            out.* = @ptrFromInt(idx + 1);
            return 0;
        }
        fn launch(func: hip.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
            const idx = @intFromPtr(func) - 1;
            calls.append(gpa, .{ .sym = fn_names[idx], .gx = gx, .gy = gy, .gz = gz, .bx = bx, .by = by }) catch return 2;
            return 0;
        }
        fn fakeGemmEx(_: ?*anyopaque, _: c_int, _: c_int, _: c_int, _: c_int, _: c_int, _: ?*const anyopaque, _: ?*const anyopaque, _: c_int, _: c_int, _: ?*const anyopaque, _: c_int, _: c_int, _: ?*const anyopaque, _: ?*const anyopaque, _: c_int, _: c_int, _: ?*anyopaque, _: c_int, _: c_int, _: c_int, _: c_int, _: i32, _: u32) callconv(.c) c_int {
            blas_calls += 1;
            return 0;
        }
        fn fakeCreate(_: *?*anyopaque) callconv(.c) c_int {
            return 0;
        }
        fn fakeDestroy(_: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
        fn fakeSetStream(_: ?*anyopaque, _: hip.abi.Stream) callconv(.c) c_int {
            return 0;
        }
        fn fakeStrided(_: ?*anyopaque, _: c_int, _: c_int, _: c_int, _: c_int, _: c_int, _: ?*const anyopaque, _: ?*const anyopaque, _: c_int, _: c_int, _: i64, _: ?*const anyopaque, _: c_int, _: c_int, _: i64, _: ?*const anyopaque, _: ?*const anyopaque, _: c_int, _: c_int, _: i64, _: ?*anyopaque, _: c_int, _: c_int, _: i64, _: c_int, _: c_int, _: c_int, _: i32, _: u32) callconv(.c) c_int {
            return 0;
        }
    };
    Rec.gpa = t.allocator;
    Rec.loaded_mods = 0;
    Rec.loaded_fns = 0;
    Rec.blas_calls = 0;
    Rec.calls = .empty;
    Rec.allocs = .empty;
    defer {
        Rec.calls.deinit(t.allocator);
        var it = Rec.allocs.valueIterator();
        while (it.next()) |sl| t.allocator.free(sl.*);
        Rec.allocs.deinit(t.allocator);
    }

    var r: hip.Runtime = undefined;
    r.api.hipMalloc = Rec.memAlloc;
    r.api.hipFree = Rec.memFree;
    r.api.hipMemcpyHtoD = Rec.htod;
    r.api.hipStreamSynchronize = Rec.sync;
    r.api.hipModuleLoadData = Rec.loadMod;
    r.api.hipModuleUnload = Rec.unloadMod;
    r.api.hipModuleGetFunction = Rec.getFn;
    r.api.hipModuleLaunchKernel = Rec.launch;

    const fake_img align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var vops = try vision.VisionOps.loadImage(&r, &fake_img);
    try t.expectEqual(@as(usize, 1), Rec.loaded_mods);
    try t.expectEqual(kernels.vision_contracts.len, Rec.loaded_fns);
    for (kernels.vision_contracts, 0..) |spec, i| {
        try t.expectEqualStrings(spec.symbol, Rec.fn_names[i]);
    }

    const s: hip.Stream = .{ .r = &r, .handle = null };
    const spans = [_]vision.VisSpan{
        .{ .pos = 2, .count = 4, .src_row = 0 },
        .{ .pos = 10, .count = 6, .src_row = 4 },
        .{ .pos = 30, .count = 4, .src_row = 10 },
    };
    const injected = try vision.injectSpans(&vops, s, 0x1000, &spans, 4, 10, 6656, 0x2000);
    try t.expectEqual(@as(usize, 2), injected);
    try t.expectEqualStrings("tf_mg_embed_override", Rec.calls.items[0].sym);
    try t.expectEqual(@as(c_uint, (6656 + 31) / 32), Rec.calls.items[0].gx);

    // Verify Split-K grid.z launch geometry for copy-drafts window (c_rows = 8, splits = 5).
    var kops: kernels.Ops = undefined;
    var kmod = try hip.Module.load(&r, &fake_img);
    kops.ops_mod = kmod;
    kops.attn_mod = kmod;
    kops.gqa_decode_splitk_partial = try kmod.function("tf_mg_gqa_decode_splitk_partial");
    kops.gqa_decode_splitk_reduce = try kmod.function("tf_mg_gqa_decode_splitk_reduce");
    const sk_start = Rec.calls.items.len;
    try kops.launchGqaDecodeSplitkPartial(s, 8, 5, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 32, 2, 32768, 0, 0.088388, .bf16);
    try kops.launchGqaDecodeSplitkReduce(s, 8, 5, 0x4000, 0x5000, 0x6000, 0x8000, 0x9000, 0x7000, 32, 32768, .bf16);
    try t.expectEqualStrings("tf_mg_gqa_decode_splitk_partial", Rec.calls.items[sk_start].sym);
    try t.expectEqual(@as(c_uint, 2), Rec.calls.items[sk_start].gx);
    try t.expectEqual(@as(c_uint, 5), Rec.calls.items[sk_start].gy);
    try t.expectEqual(@as(c_uint, 8), Rec.calls.items[sk_start].gz);
    try t.expectEqual(@as(c_uint, 256), Rec.calls.items[sk_start].bx);
    try t.expectEqualStrings("tf_mg_gqa_decode_splitk_reduce", Rec.calls.items[sk_start + 1].sym);
    try t.expectEqual(@as(c_uint, 32), Rec.calls.items[sk_start + 1].gx);
    try t.expectEqual(@as(c_uint, 1), Rec.calls.items[sk_start + 1].gy);
    try t.expectEqual(@as(c_uint, 8), Rec.calls.items[sk_start + 1].gz);
    try t.expectEqual(@as(c_uint, 128), Rec.calls.items[sk_start + 1].bx);

    // Full VisionTower.encode() smoke test for 1-layer micro ViT (image pool=1 & video pool=2) via fake rocBLAS.
    const cfg: vision.VisionConfig = .{
        .hidden_size = 96,
        .intermediate_size = 192,
        .num_attention_heads = 1,
        .num_hidden_layers = 1,
        .patch_size = 2,
        .patch_temporal = 2,
        .merge_size = 2,
        .pos_emb_height = 2,
        .pos_emb_width = 2,
        .out_hidden_size = 384,
        .projector_hidden_size = 64,
        .text_hidden_size = 96,
    };
    const max_w_bytes = @as(usize, cfg.out_hidden_size) * @as(usize, cfg.projector_hidden_size) * 2;
    var w_arena = try hip.DeviceBuffer.alloc(&r, max_w_bytes);
    defer w_arena.free();
    @memset(@as([*]u8, @ptrCast(w_arena.ptr.?))[0..max_w_bytes], 0);
    const wp = w_arena.base();
    const layers = try t.allocator.alloc(vision.LayerWeights, 1);
    layers[0] = .{
        .norm1_w = wp, .norm1_b = wp, .q_w = wp, .q_b = wp,
        .k_w = wp, .k_b = wp, .v_w = wp, .v_b = wp,
        .proj_w = wp, .proj_b = wp, .norm2_w = wp, .norm2_b = wp,
        .fc1_w = wp, .fc1_b = wp, .fc2_w = wp, .fc2_b = wp,
    };
    const vw: vision.VisionWeights = .{
        .patch_w = wp, .pos_emb = wp,
        .ln_pre_w = wp, .ln_pre_b = wp,
        .ln_post_w = wp, .ln_post_b = wp,
        .layers = layers,
        .adapter_fc1_w = wp, .adapter_fc2_w = wp, .proj_w = wp,
        .loaded_tensors = vision.expectedVisionTensorCount(&cfg),
    };
    var vt = try vision.VisionTower.initWithParts(t.allocator, &r, cfg, vw, vops);
    defer vt.deinit();

    const blas: hip.blas.Blas = .{
        .lib = undefined,
        .api = .{
            .rocblas_create_handle = Rec.fakeCreate,
            .rocblas_destroy_handle = Rec.fakeDestroy,
            .rocblas_set_stream = Rec.fakeSetStream,
            .rocblas_gemm_ex = Rec.fakeGemmEx,
            .rocblas_gemm_strided_batched_ex = Rec.fakeStrided,
        },
        .handle = @ptrFromInt(0xB1A5),
        .stream = s,
    };

    const gh: u32 = 4;
    const gw: u32 = 4;
    const n_patches = gh * gw;
    const pixels = try t.allocator.alloc(f32, @as(usize, n_patches) * cfg.patchInputDim());
    defer t.allocator.free(pixels);
    @memset(pixels, 0.25);

    var dst_buf = try hip.DeviceBuffer.alloc(&r, 16 * cfg.text_hidden_size * 2);
    defer dst_buf.free();

    const img_toks = try vt.encode(s, &blas, pixels, gh, gw, 1, dst_buf.base());
    try t.expectEqual(@as(u32, 4), img_toks);
    // 1 block * 6 GEMMs + 2 adapter + 1 proj = 9 rocBLAS calls.
    try t.expectEqual(@as(usize, 9), Rec.blas_calls);

    const calls_before_vid = Rec.calls.items.len;
    const vid_toks = try vt.encode(s, &blas, pixels, gh, gw, 2, dst_buf.base());
    try t.expectEqual(@as(u32, 1), vid_toks);
    try t.expectEqual(@as(usize, 18), Rec.blas_calls);
    var saw_pool = false;
    for (Rec.calls.items[calls_before_vid..]) |c| {
        if (std.mem.eql(u8, c.sym, "tf_mg_vis_video_pool")) saw_pool = true;
    }
    try t.expect(saw_pool);

    // Invalid grid & pixel count fail closed.
    try t.expectError(error.InvalidVisionGrid, vt.encode(s, &blas, pixels, 3, 4, 1, dst_buf.base()));
    try t.expectError(error.InvalidVisionGrid, vt.encode(s, &blas, pixels, 4, 4, 3, dst_buf.base()));
    try t.expectError(error.InvalidVisionPixels, vt.encode(s, &blas, pixels[0..4], 4, 4, 1, dst_buf.base()));
}

test "muse_glimmer hip_vision: safetensors loader verifies exact 25 micro tensors and fails closed when missing" {
    const io = std.testing.io;
    const cfg: vision.VisionConfig = .{
        .hidden_size = 96,
        .intermediate_size = 192,
        .num_attention_heads = 1,
        .num_hidden_layers = 1,
        .patch_size = 2,
        .patch_temporal = 2,
        .merge_size = 2,
        .pos_emb_height = 2,
        .pos_emb_width = 2,
        .out_hidden_size = 384,
        .projector_hidden_size = 64,
        .text_hidden_size = 96,
    };
    const dm: usize = cfg.hidden_size;
    const fm: usize = cfg.intermediate_size;
    const kp: usize = cfg.patchInputDim();
    const npos: usize = @as(usize, cfg.pos_emb_height) * cfg.pos_emb_width;
    const pm: usize = cfg.projector_hidden_size;
    const out_h: usize = cfg.out_hidden_size;
    const h_txt: usize = cfg.text_hidden_size;

    const max_elems = @max(pm * out_h, @max(fm * dm, @max(h_txt * pm, dm * kp)));
    const zeros = try t.allocator.alloc(u16, max_elems);
    defer t.allocator.free(zeros);
    @memset(zeros, 0x3F80);

    var tensors: std.ArrayList(core.checkpoint_fixture.Entry) = .empty;
    defer tensors.deinit(t.allocator);
    const Add = struct {
        fn add(list: *std.ArrayList(core.checkpoint_fixture.Entry), a: std.mem.Allocator, z: []const u16, name: []const u8, shape: []const usize) !void {
            var count: usize = 1;
            for (shape) |d| count *= d;
            try list.append(a, .{ .name = name, .dtype = "BF16", .shape = shape, .bytes = std.mem.sliceAsBytes(z[0..count]) });
        }
    };
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.patch_embedder.patch_embedding.weight", &.{ dm, kp });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.patch_embedder.position_embedding_table.weight", &.{ npos, dm });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.ln_pre.weight", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.ln_pre.bias", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.ln_post.weight", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.ln_post.bias", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.norm1.weight", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.norm1.bias", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.attn.q_proj.weight", &.{ dm, dm });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.attn.q_proj.bias", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.attn.k_proj.weight", &.{ dm, dm });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.attn.k_proj.bias", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.attn.v_proj.weight", &.{ dm, dm });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.attn.v_proj.bias", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.attn.proj.weight", &.{ dm, dm });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.attn.proj.bias", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.norm2.weight", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.norm2.bias", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.mlp.fc1.weight", &.{ fm, dm });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.mlp.fc1.bias", &.{fm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.mlp.fc2.weight", &.{ dm, fm });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_tower.layers.0.mlp.fc2.bias", &.{dm});
    try Add.add(&tensors, t.allocator, zeros, "model.vision_adapter.fc1.weight", &.{ pm, out_h });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_adapter.fc2.weight", &.{ pm, pm });
    try Add.add(&tensors, t.allocator, zeros, "model.vision_projection.weight", &.{ h_txt, pm });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try core.checkpoint_fixture.write(t.allocator, io, tmp.dir, "model.safetensors", tensors.items);
    const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(dir);

    const Mem = struct {
        var map: std.AutoHashMapUnmanaged(usize, []align(16) u8) = .empty;
        var gpa: std.mem.Allocator = undefined;
        fn alloc(out: *hip.abi.DevicePtr, bytes: usize) callconv(.c) hip.abi.Result {
            const buf = gpa.alignedAlloc(u8, .@"16", @max(bytes, 16)) catch return 2;
            const addr: usize = @intFromPtr(buf.ptr);
            map.put(gpa, addr, buf) catch {
                gpa.free(buf);
                return 2;
            };
            out.* = @ptrCast(buf.ptr);
            return 0;
        }
        fn free(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
            if (ptr == null) return 0;
            if (map.fetchRemove(@intFromPtr(ptr))) |kv| {
                gpa.free(kv.value);
                return 0;
            }
            return 1;
        }
        fn htod(dst: hip.abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) hip.abi.Result {
            if (n > 0) @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], src[0..n]);
            return 0;
        }
    };
    Mem.gpa = t.allocator;
    Mem.map = .empty;
    defer {
        var it = Mem.map.valueIterator();
        while (it.next()) |sl| t.allocator.free(sl.*);
        Mem.map.deinit(t.allocator);
    }
    var r: hip.Runtime = undefined;
    r.api.hipMalloc = Mem.alloc;
    r.api.hipFree = Mem.free;
    r.api.hipMemcpyHtoD = Mem.htod;

    var vw = try vision.VisionWeights.loadFromSafetensors(t.allocator, io, &r, dir, &cfg);
    defer vw.deinit(t.allocator);
    try t.expectEqual(@as(usize, 25), vw.loaded_tensors);
    try t.expectEqual(vision.expectedVisionTensorCount(&cfg), vw.loaded_tensors);
    try t.expectEqual(try vision.visionWeightBytes(&cfg), vw.device_bytes);

    // Drop projection tensor -> must fail closed with MissingTensor.
    try core.checkpoint_fixture.write(t.allocator, io, tmp.dir, "model.safetensors", tensors.items[0 .. tensors.items.len - 1]);
    try t.expectError(error.MissingTensor, vision.VisionWeights.loadFromSafetensors(t.allocator, io, &r, dir, &cfg));
}
