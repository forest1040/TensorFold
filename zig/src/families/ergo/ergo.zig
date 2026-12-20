//! Native Amazon Ergo (1.1T) family: config, MXFP4 + SIOQ0001 v0.9.8 manifest/refs, Metal 4.1 NAX kernels, and forward/pair plans.
const std = @import("std");
pub const config = @import("config.zig");
pub const mxfp4 = @import("mxfp4.zig");
pub const parallel = @import("parallel.zig");
pub const serving_config = @import("serving_config.zig");
pub const sioq_v098 = @import("sioq_v098.zig");
pub const metal_sioq_v098 = @import("metal_sioq_v098.zig");
pub const forward_plan = @import("forward_plan.zig");
pub const DSparkConfig = serving_config.DSparkConfig;
pub const model_type = serving_config.model_type;
pub const architecture = serving_config.architecture;
pub const formats: []const []const u8 = &.{ "sioq-v098", "tfq5", "bf16" };

/// Pass-1 native Metal `SIOQ0001 v0.9.8` loader, kernels, and forward planner are wired in-tree.
pub const synthetic_only = false;
/// Family status label reported to callers.
pub const status = "native-sioq-v098-pass1";

test "ergo native sioq-v098 family exports loader, Metal 4.1 NAX kernels, and retains pair admission" {
    try std.testing.expect(!synthetic_only);
    try std.testing.expectEqualStrings("native-sioq-v098-pass1", status);
    const c = try config.Config.parseJson(std.testing.allocator, config.synthetic_sample);
    try std.testing.expectEqualDeep(config.Config{}, c);
    // BF16/MXFP4 baseline geometry exceeds one 512 GiB host; 512 + 256 GiB pair fits.
    const gib: u64 = 1 << 30;
    try std.testing.expectError(error.ErgoRequiresPair, parallel.checkAdmission(c, &.{512 * gib}));
    try parallel.checkAdmission(c, &.{ 512 * gib, 256 * gib });
}

test {
    _ = config;
    _ = mxfp4;
    _ = parallel;
    _ = serving_config;
    _ = sioq_v098;
    _ = metal_sioq_v098;
    _ = forward_plan;
}
