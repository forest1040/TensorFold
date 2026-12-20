//! Build wiring for DeepSeek-V4.1-Flash-1214 HIP backend (`dsv41_e2e`, `topk512`, `route`, `tfq6`).
//! Provides:
//!   - `test-dsv41-hip-host`: CPU host unit tests over inert stub HSACO objects (runs without GPU/hipcc).
//!   - `tf-dsv41-hip`: installable live GPU runner/benchmark executable embedding compiled `.hsaco` objects.

const std = @import("std");
const hip_build = @import("hip.zig");

const stub_objects_src =
    \\pub const arch = "";
    \\pub const e2e: []align(8) const u8 = &.{};
    \\pub const topk512: []align(8) const u8 = &.{};
    \\pub const route: []align(8) const u8 = &.{};
    \\pub const tfq6: []align(8) const u8 = &.{};
    \\
;

pub fn steps(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cc: hip_build.Hipcc,
    hip_arch: []const u8,
    host_hip: *std.Build.Module,
    gpu_hip: *std.Build.Module,
    test_step: *std.Build.Step,
    hip_host_step: *std.Build.Step,
) void {
    // 1. Host tests with inert stub objects (no hipcc or GPU required)
    const stub_objs = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("dsv41_hip_objects_stub.zig", stub_objects_src),
    });
    const host_core = host_hip.import_table.get("core").?;
    const host_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/hip.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = host_hip },
            .{ .name = "core", .module = host_core },
            .{ .name = "dsv41_hip_objects", .module = stub_objs },
        },
    });
    const host_run = b.addRunArtifact(b.addTest(.{ .root_module = host_mod }));
    b.step("test-dsv41-hip-host", "DeepSeek-V4.1 HIP channel-safe pitch, MALL policy, RoPE and TFQ6 ABI host tests").dependOn(&host_run.step);
    hip_host_step.dependOn(&host_run.step);
    test_step.dependOn(&host_run.step);

    // 2. Real GPU HSACO code objects (compiled on demand when building `tf-dsv41-hip`)
    const files = b.addWriteFiles();
    _ = files.addCopyFile(hip_build.compile(b, cc, hip_arch, b.path("zig/kernels/hip/deepseek_v41/dsv41_e2e_gfx1151.hip"), "dsv41_e2e.hsaco"), "dsv41_e2e.hsaco");
    _ = files.addCopyFile(hip_build.compile(b, cc, hip_arch, b.path("zig/kernels/hip/deepseek_v41/topk512.hip"), "dsv41_topk512.hsaco"), "dsv41_topk512.hsaco");
    _ = files.addCopyFile(hip_build.compileStrict(b, cc, hip_arch, b.path("zig/kernels/hip/deepseek_v41/route.hip"), "dsv41_route.hsaco"), "dsv41_route.hsaco");
    _ = files.addCopyFile(hip_build.compileStrict(b, cc, hip_arch, b.path("zig/kernels/hip/quant/tfq6_moe.hip"), "dsv41_tfq6.hsaco"), "dsv41_tfq6.hsaco");

    const gpu_objs = b.createModule(.{
        .root_source_file = files.add("dsv41_hip_objects.zig", b.fmt(
            \\pub const arch = "{s}";
            \\const d_e2e align(8) = @embedFile("dsv41_e2e.hsaco").*;
            \\const d_topk align(8) = @embedFile("dsv41_topk512.hsaco").*;
            \\const d_route align(8) = @embedFile("dsv41_route.hsaco").*;
            \\const d_tfq6 align(8) = @embedFile("dsv41_tfq6.hsaco").*;
            \\pub const e2e: []align(8) const u8 = &d_e2e;
            \\pub const topk512: []align(8) const u8 = &d_topk;
            \\pub const route: []align(8) const u8 = &d_route;
            \\pub const tfq6: []align(8) const u8 = &d_tfq6;
            \\
        , .{hip_arch})),
    });

    const gpu_core = gpu_hip.import_table.get("core").?;
    const gpu_tok = gpu_core.import_table.get("tokenizer").?;
    const gpu_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/hip.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = gpu_hip },
            .{ .name = "core", .module = gpu_core },
            .{ .name = "dsv41_hip_objects", .module = gpu_objs },
        },
    });
    const exe = b.addExecutable(.{
        .name = "tf-dsv41-hip",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/dsv41_hip/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "hip", .module = gpu_hip },
                .{ .name = "core", .module = gpu_core },
                .{ .name = "tokenizer", .module = gpu_tok },
                .{ .name = "dsv41_hip", .module = gpu_mod },
            },
        }),
    });
    b.step("tf-dsv41-hip", "Build DeepSeek-V4.1-Flash-1214 end-to-end HIP runner/benchmark (-Dhip-arch)").dependOn(&b.addInstallArtifact(exe, .{}).step);
}
