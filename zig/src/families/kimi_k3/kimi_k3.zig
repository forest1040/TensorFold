//! Kimi K3 on Metal: KDA and MLA layers, latent MoE with MXFP4 experts, attention residuals, mixed lane rounds.
const std = @import("std");

pub const config = @import("config.zig");
pub const kernels = @import("kernels.zig");
pub const store = @import("store.zig");
pub const shard_header = @import("shard_header.zig");
pub const shards = @import("shards.zig");
pub const weights = @import("weights.zig");
pub const prepare = @import("prepare.zig");
pub const state = @import("state.zig");
pub const round = @import("round.zig");
pub const experts = @import("experts.zig");
pub const layer = @import("layer.zig");
pub const parallel = @import("parallel.zig");
pub const forward = @import("forward.zig");
pub const graph = @import("graph.zig");
pub const backend = @import("backend.zig");
pub const snapshot = @import("snapshot.zig");
pub const sioq_dynamoe = @import("sioq_dynamoe.zig");
pub const sioq_v098 = @import("sioq_v098.zig");
pub const dspark = @import("dspark.zig");

test {
    std.testing.refAllDecls(@This());
}
