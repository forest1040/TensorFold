//! Ergo Metal module construction shared by native and release targets.
//! Re-exports `sioq_loader` through `core` (`tensorfold.zig`) so `core/sioq_loader.zig` belongs to one module;
//! `config_fields` is attached globally by `qwen35_layers.zig`.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, engine: *std.Build.Module) *std.Build.Module {
    const canon = @import("cuda_engines.zig").canonModule(b, target, optimize);
    const shim = b.addWriteFiles().add("ergo_sioq_loader.zig",
        \\const sl = @import("core").sioq_loader;
        \\pub const ActMode = sl.ActMode;
        \\pub const FileHeader = sl.FileHeader;
        \\pub const MAGIC_V9 = sl.MAGIC_V9;
        \\pub const MAX_SHARDS = sl.MAX_SHARDS;
        \\pub const ScaleMode = sl.ScaleMode;
        \\pub const TensorDesc = sl.TensorDesc;
        \\pub const TensorFlags = sl.TensorFlags;
        \\pub const Tier = sl.Tier;
        \\pub const VERSION_MAJOR_V9 = sl.VERSION_MAJOR_V9;
        \\pub const VERSION_MINOR = sl.VERSION_MINOR;
        \\pub const crc32c = sl.crc32c;
        \\pub const isValidLayoutAbi = sl.isValidLayoutAbi;
        \\pub const rotationIsValid = sl.rotationIsValid;
        \\pub const scaleModeSupportedByVersionMinor = sl.scaleModeSupportedByVersionMinor;
        \\pub const tierSupportedByVersionMinor = sl.tierSupportedByVersionMinor;
        \\
    );
    const sioq_loader = b.createModule(.{
        .root_source_file = shim,
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "core", .module = engine }},
    });
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/ergo/ergo.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "canon", .module = canon },
            .{ .name = "sioq_loader", .module = sioq_loader },
        },
    });
}
