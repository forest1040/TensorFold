// Native TensorFold CUDA SM12.1 backend for Mistral 5 Nano (NemoChonk).
pub const sioq = @import("cuda_sioq.zig");
pub const tp = @import("tp.zig");
pub const config = @import("../config.zig");
pub const kernel_types = @import("kernel_types.zig");
pub const kernels = @import("kernels.zig");
pub const shards = @import("shards.zig");
pub const weight_types = @import("weight_types.zig");
pub const weights = @import("weights.zig");
pub const state = @import("state.zig");
pub const round = @import("round.zig");
pub const layer = @import("layer.zig");
pub const taps = @import("taps.zig");
pub const backend_taps = @import("backend_taps.zig");
pub const forward = @import("forward.zig");
pub const tree_draft = @import("tree_draft.zig");
pub const dflash2_config = @import("dflash2_config.zig");
pub const dflash2_kernels = @import("dflash2_kernels.zig");
pub const dflash2_weights = @import("dflash2_weights.zig");
pub const dflash2_state = @import("dflash2_state.zig");
pub const dflash2_forward = @import("dflash2_forward.zig");
pub const dflash2 = @import("dflash2.zig");
pub const vision = @import("vision.zig");
pub const snapshot = @import("snapshot.zig");
pub const backend = @import("backend.zig");

test {
    _ = config;
    _ = sioq;
    _ = tp;
    _ = taps;
    _ = dflash2_config;
    _ = dflash2_kernels;
    _ = dflash2_state;
    _ = vision;
    // Force full semantic type-checking of NemoChonk CUDA SiOQ loader/forward/serve wiring on host.
    _ = &weights.Model.loadSioq;
    _ = &vision.loadFromSioq;
    _ = &vision.encodeSlotImages;
    _ = &vision.scatterSpans;
    _ = &dflash2.Drafter.init;
    _ = &layer.runGdp;
    _ = &layer.runDsa;
    _ = &layer.runMoeRouted;
}
