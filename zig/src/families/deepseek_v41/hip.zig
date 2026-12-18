//! DeepSeek-V4.1-Flash-1214 HIP backend root (AMD Strix Halo gfx1151, Wave32, 0 VGPR spills).

pub const config = @import("config.zig");
pub const kernels = @import("hip/kernels.zig");
pub const weights = @import("hip/weights.zig");
pub const engine = @import("hip/engine.zig");

pub const Config = config.Config;
pub const Kernels = kernels.Kernels;
pub const MallPolicy = kernels.MallPolicy;
pub const ModelWeights = weights.ModelWeights;
pub const Engine = engine.Engine;

test {
    _ = kernels;
    _ = weights;
    _ = engine;
}
