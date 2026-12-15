//! Build script for TensorFold `mlx_tf`:
//! Builds the standalone `mlx_tf` CLI/server binary and `libmlxtf.dylib` C ABI shared library.
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const shaders_mod = b.createModule(.{
        .root_source_file = b.path("kernels/embed.zig"),
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    const ane_flags: []const []const u8 = &.{ "-O3", "-fobjc-arc" };
    exe_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane_dspark.m"), .flags = ane_flags });
    exe_mod.linkSystemLibrary("objc", .{});
    exe_mod.linkFramework("Metal", .{});
    exe_mod.linkFramework("CoreML", .{});
    exe_mod.linkFramework("Foundation", .{});
    exe_mod.linkFramework("ImageIO", .{});
    exe_mod.linkFramework("CoreGraphics", .{});
    exe_mod.linkFramework("CoreFoundation", .{});
    exe_mod.linkFramework("IOSurface", .{});

    const exe = b.addExecutable(.{
        .name = "mlx_tf",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    lib_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane_dspark.m"), .flags = ane_flags });
    lib_mod.linkSystemLibrary("objc", .{});
    lib_mod.linkFramework("Metal", .{});
    lib_mod.linkFramework("CoreML", .{});
    lib_mod.linkFramework("Foundation", .{});
    lib_mod.linkFramework("ImageIO", .{});
    lib_mod.linkFramework("CoreGraphics", .{});
    lib_mod.linkFramework("CoreFoundation", .{});
    lib_mod.linkFramework("IOSurface", .{});

    const lib = b.addLibrary(.{
        .name = "mlxtf",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    b.installArtifact(lib);

    const vision_config = b.createModule(.{ .root_source_file = b.path("src/vision_config.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const vision_root = b.createModule(.{ .root_source_file = b.path("../../zig/engine_vision_config_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "vision_config", .module = vision_config }} });
    const vision_tests = b.addRunArtifact(b.addTest(.{ .root_module = vision_root }));
    const vision_guards = b.addRunArtifact(b.addTest(.{ .root_module = vision_config }));
    const vision_step = b.step("test-vision-config-host", "Published and refused vision config geometry without a GPU");
    vision_step.dependOn(&vision_tests.step);
    vision_step.dependOn(&vision_guards.step);

    const bounds_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_bounds_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    });
    const bounds_test = b.addTest(.{ .root_module = bounds_mod, .filters = &.{"TFP5 header:"} });
    const bounds_step = b.step("test-tfq5-bounds-host", "Run TFQ header and shard bounds tests without a GPU");
    bounds_step.dependOn(&b.addRunArtifact(bounds_test).step);
    const tfpn_mod = b.createModule(.{ .root_source_file = b.path("src/tfq3.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const tfpn_test = b.addTest(.{ .root_module = tfpn_mod, .filters = &.{"tfpnShardSpans refuses"} });
    bounds_step.dependOn(&b.addRunArtifact(tfpn_test).step);

    const test_filter = b.option([]const u8, "test-filter", "Only tests containing this text");
    const mla_fixture = b.createModule(.{ .root_source_file = b.path("../../zig/mla_published_fixture.zig") });
    const mla_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/weights_mla_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }), .filters = if (test_filter) |filter| &.{filter} else &.{"MLA"} });
    mla_tests.root_module.addImport("mla_published_fixture", mla_fixture);
    b.step("test-mla-host", "Check split-MLA assembly before device upload").dependOn(&b.addRunArtifact(mla_tests).step);

    const config_parse_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/config_json_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = if (test_filter) |filter| &.{filter} else &.{} });
    const config_parse_step = b.step("test-config-parse-host", "Check config.json arch selection and model_type refusal without Metal");
    config_parse_step.dependOn(&b.addRunArtifact(config_parse_test).step);

    const request_shape_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/server_request_shape_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }), .filters = &.{} });
    const request_shape_step = b.step("test-request-shape-host", "Check HTTP request-shape refusals without Metal");
    request_shape_step.dependOn(&b.addRunArtifact(request_shape_test).step);

    const config_malformed_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/config_json_malformed_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = if (test_filter) |filter| &.{filter} else &.{} });
    const config_malformed_step = b.step("test-config-malformed-host", "Check config.json malformed-input handling without Metal");
    config_malformed_step.dependOn(&b.addRunArtifact(config_malformed_test).step);

    const prefill = b.step("test-prefill-exact-host", "Prefill defaults, workspace bounds and Metal-free macOS object emission");
    const prefill_test = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/prefill_host_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) }));
    prefill.dependOn(&prefill_test.step);
    const prefill_object = b.addObject(.{ .name = "prefill_compile", .root_module = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    _ = prefill_object.getEmittedBin();
    prefill.dependOn(&prefill_object.step);

    const prefill_gpu_source = b.path("src/prefill_exact_gpu.zig");
    const prefill_gpu_object = b.addObject(.{ .name = "prefill_gpu_compile", .root_module = b.createModule(.{
        .root_source_file = prefill_gpu_source,
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    _ = prefill_gpu_object.getEmittedBin();
    prefill.dependOn(&prefill_gpu_object.step);
    const prefill_gpu_module = b.createModule(.{
        .root_source_file = prefill_gpu_source,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    });
    prefill_gpu_module.linkSystemLibrary("objc", .{});
    prefill_gpu_module.linkFramework("Metal", .{});
    prefill_gpu_module.linkFramework("Foundation", .{});
    const prefill_gpu = b.addRunArtifact(b.addExecutable(.{ .name = "prefill_exact_gpu", .root_module = prefill_gpu_module }));
    if (b.option([]const u8, "prefill-model", "Local model directory for exact prefill GPU qualification")) |dir| prefill_gpu.addArg(dir);
    b.step("prefill-exact-gpu", "Compare full logit/token traces against default prefill on an M5 with local model weights").dependOn(&prefill_gpu.step);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(vision_step);
    const ergo_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/ergo_ref_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    test_step.dependOn(&ergo_ref.step);
    b.step("test-ergo-ref-host", "Ergo's bf16 roundings in its reference math, without Metal").dependOn(&ergo_ref.step);

    const exact_accel = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/exact_accel_host_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    test_step.dependOn(&exact_accel.step);
    const exact_accel_step = b.step("test-exact-accel-host", "Encoder cache, Ergo RoPE, overlap exactness, no Metal");
    exact_accel_step.dependOn(&exact_accel.step);

    const pack_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/pack_validate.zig"),
        .link_libc = true,
        .target = b.graph.host,
        .optimize = .Debug,
    }), .filters = if (test_filter) |filter| &.{filter} else &.{} });
    const pack_validate_step = b.step("test-pack-validate-host", "Check byte-backed pack sources without Metal");
    pack_validate_step.dependOn(&b.addRunArtifact(pack_test).step);
    const pack_experts_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/pack_experts_test.zig"),
        .link_libc = true,
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = &.{"packQkExperts"} });
    pack_validate_step.dependOn(&b.addRunArtifact(pack_experts_test).step);
    const affine_spec_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/affine_spec_test.zig"),
        .link_libc = true,
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = &.{"affineSpecOf"} });
    pack_validate_step.dependOn(&b.addRunArtifact(affine_spec_test).step);
    const loader_check = b.addObject(.{ .name = "weights-loader-check", .root_module = b.createModule(.{
        .root_source_file = b.path("src/weights_loader_check.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    b.step("check-weights-loader", "Compile the actual Metal loader without linking frameworks").dependOn(&loader_check.step);

    const model_check = b.addObject(.{ .name = "model-forward-check", .root_module = b.createModule(.{
        .root_source_file = b.path("src/model_compile_check.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    const model_check_step = b.step("check-model-macos", "Compile Metal 4 encoder, model forwards for macOS arm64");
    model_check_step.dependOn(&model_check.step);
    const host_config = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/ergo_config_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    const host_config_run = b.addRunArtifact(host_config);
    test_step.dependOn(&host_config_run.step);
    b.step("test-config-host", "Check model configuration without Metal").dependOn(&host_config_run.step);

    const host_tok = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tokenizer_ergo_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const host_tok_run = b.addRunArtifact(host_tok);
    test_step.dependOn(&host_tok_run.step);
    b.step("test-tokenizer-host", "Check mlx_tf tokenizer without Metal").dependOn(&host_tok_run.step);

    const host_st = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/safetensors.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const host_st_run = b.addRunArtifact(host_st);
    test_step.dependOn(&host_st_run.step);
    b.step("test-safetensors-host", "Check safetensors and non_moe.sioq loader without Metal").dependOn(&host_st_run.step);

    const test_tfq5_mod = b.createModule(.{
        .root_source_file = b.path("src/tfq5.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_tfq5_mod.linkSystemLibrary("objc", .{});
    test_tfq5_mod.linkFramework("Metal", .{});
    test_tfq5_mod.linkFramework("Foundation", .{});
    const test_tfq5 = b.addTest(.{ .root_module = test_tfq5_mod });
    test_step.dependOn(&b.addRunArtifact(test_tfq5).step);

    const test_ergo_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_ergo_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane_dspark.m"), .flags = ane_flags });
    test_ergo_mod.linkSystemLibrary("objc", .{});
    test_ergo_mod.linkFramework("Metal", .{});
    test_ergo_mod.linkFramework("CoreML", .{});
    test_ergo_mod.linkFramework("Foundation", .{});
    test_ergo_mod.linkFramework("CoreFoundation", .{});
    test_ergo_mod.linkFramework("IOSurface", .{});
    const test_ergo = b.addTest(.{ .root_module = test_ergo_mod });
    test_step.dependOn(&b.addRunArtifact(test_ergo).step);

    const test_sioq_mod = b.createModule(.{
        .root_source_file = b.path("src/sioq_store.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_sioq_mod.linkSystemLibrary("objc", .{});
    test_sioq_mod.linkFramework("Metal", .{});
    test_sioq_mod.linkFramework("Foundation", .{});
    const test_sioq = b.addTest(.{ .root_module = test_sioq_mod });
    test_step.dependOn(&b.addRunArtifact(test_sioq).step);

    const test_ergo_dyn_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_sioq_dynamoe.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_ergo_dyn_mod.linkSystemLibrary("objc", .{});
    test_ergo_dyn_mod.linkFramework("Metal", .{});
    test_ergo_dyn_mod.linkFramework("Foundation", .{});
    const test_ergo_dyn = b.addTest(.{ .root_module = test_ergo_dyn_mod });
    const run_ergo_dyn = b.addRunArtifact(test_ergo_dyn);
    test_step.dependOn(&run_ergo_dyn.step);
    b.step("test-ergo-dynamoe", "Run Ergo SiOQ v0.9.2 POP25 + HI4 DynaMoE Metal GPU parity test").dependOn(&run_ergo_dyn.step);

    const test_qk8_mod = b.createModule(.{
        .root_source_file = b.path("src/qk8_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_qk8_mod.linkSystemLibrary("objc", .{});
    test_qk8_mod.linkFramework("Metal", .{});
    test_qk8_mod.linkFramework("Foundation", .{});
    const test_qk8 = b.addTest(.{ .root_module = test_qk8_mod });
    test_step.dependOn(&b.addRunArtifact(test_qk8).step);

    const test_sioq7_mod = b.createModule(.{
        .root_source_file = b.path("src/sioq7_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_sioq7_mod.linkSystemLibrary("objc", .{});
    test_sioq7_mod.linkFramework("Metal", .{});
    test_sioq7_mod.linkFramework("Foundation", .{});
    const test_sioq7 = b.addTest(.{ .root_module = test_sioq7_mod });
    test_step.dependOn(&b.addRunArtifact(test_sioq7).step);

    const test_ane_mod = b.createModule(.{
        .root_source_file = b.path("src/ane.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    test_ane_mod.linkSystemLibrary("objc", .{});
    test_ane_mod.linkFramework("Metal", .{});
    test_ane_mod.linkFramework("Foundation", .{});
    test_ane_mod.linkFramework("CoreFoundation", .{});
    test_ane_mod.linkFramework("IOSurface", .{});
    const test_ane_run = b.addRunArtifact(b.addTest(.{ .root_module = test_ane_mod }));
    test_step.dependOn(&test_ane_run.step);
    b.step("test-ane", "Run Apple Neural Engine IOSurface + Ergo ReLU^2 tests").dependOn(&test_ane_run.step);

    const test_v08_kv_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_kv_disk_cache.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_v08_kv_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane_dspark.m"), .flags = ane_flags });
    test_v08_kv_mod.linkSystemLibrary("objc", .{});
    test_v08_kv_mod.linkFramework("Metal", .{});
    test_v08_kv_mod.linkFramework("CoreML", .{});
    test_v08_kv_mod.linkFramework("Foundation", .{});
    test_v08_kv_mod.linkFramework("CoreFoundation", .{});
    test_v08_kv_mod.linkFramework("IOSurface", .{});
    const test_v08_kv_run = b.addRunArtifact(b.addTest(.{ .root_module = test_v08_kv_mod }));
    test_step.dependOn(&test_v08_kv_run.step);

    const test_sam_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/sam_lookup.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    }) }));
    test_step.dependOn(&test_sam_run.step);
    const v08_step = b.step("test-v08", "Run SiOQ v0.8 GPU & KV/SAM tests");
    v08_step.dependOn(&b.addRunArtifact(test_qk8).step);
    v08_step.dependOn(&b.addRunArtifact(test_sioq7).step);
    v08_step.dependOn(&test_v08_kv_run.step);
    v08_step.dependOn(&test_sam_run.step);
}
