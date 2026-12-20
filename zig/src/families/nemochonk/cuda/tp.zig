//! TP=2 sharding plan, exact SiOQ v0.9.8 tensor classification, PCIe-safe NCCL
//! communicator wrapper, and VRAM budget estimator for NemoChonk CUDA.
//!
//! Runtime execution across two GPUs (`--tp 2`) additionally requires updating
//! hardcoded full-model constants in `zig/kernels/cuda/nemochonk/`:
//!   - `nc_gdp_common.cuh`: `H_NUM=24` and derived `K_OFF`/`V_OFF`/`G_OFF`/`D_OFF`/`B_OFF`/`QKVG_STRIDE`
//!   - `nc_dsa.cu` / `nc_dsa_mma.cu`: `N_HEADS=16` and `qkv_row + 4096` / `4608`
//!   - `nc_experts_dec.cu`: bounds/NOWHERE guard in `nc_xp_w1_r1` / `nc_xp_w2_r1`
//!   - Volta `sm_70`: replacing unconditional `mma.sync.m16n8k16.bf16` / `bf16x2` intrinsics
//!     in `nc_common.cuh` + `common/qmm_frag.cuh`, and linking `sioq_hsq4_g16` + `sioq_sm70_hi6`
//!     fatbins in `zig/build/nemochonk_cuda.zig`.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const sioq_mod = @import("cuda_sioq.zig");
const round = @import("round.zig");

const Config = config.Config;

pub const Range = struct {
    start: u32,
    count: u32,
};

pub const ShardMode = enum {
    replicate,
    row_slice,
    col_slice,
    expert_slice,
};

pub const ShardSpec = struct {
    mode: ShardMode = .replicate,
    start: u32 = 0,
    count: u32 = 0,

    pub fn toSioqSlice(self: ShardSpec) sioq_mod.SliceSpec {
        return switch (self.mode) {
            .replicate => .full,
            .row_slice => .{ .rows = .{ .start = self.start, .count = self.count } },
            .col_slice => .{ .cols = .{ .start = self.start, .count = self.count } },
            .expert_slice => .{ .experts = .{ .start = self.start, .count = self.count } },
        };
    }
};

/// Verified TP=1 / TP=2 geometry plan for NemoChonk (`Nano-95B` & `Flash-422B`).
///
/// Strategy for `tp_size == 2` (minimizes AllReduce count while keeping peak VRAM balanced):
///   - GDP (32 layers): head-parallel (`24 -> 12` heads/rank); `wo` row-parallel (1 AllReduce/layer on `m_out`).
///   - DSA (8 layers): Q-head-parallel (`16 -> 8` Q heads/rank, `kv_heads=1` replicated); `wo` row-parallel (1 AllReduce/layer on `m_out`).
///   - Dense FFN (4 layers): width-parallel (`12288 -> 6144`); `w2` row-parallel (1 AllReduce/layer on `f_out`).
///   - MoE routed experts (28 target + optional MTP): expert-parallel EP=2 (`512 -> 256` experts/rank), zero duplication of the 44.625 GiB MXFP4 pool.
///     `gate`, `router_biases`, `down_proj`, `expert_norm`, `up_proj` stay replicated; partial weighted `xp_out` (`L=768`) is summed via AllReduce.
///   - MoE shared experts: width-parallel (`4096 -> 2048`); `shared_w2` row-parallel (1 AllReduce/layer on `s_out`).
///   - `tok_embeddings` & `output` (`lm_head`): vocab-row-parallel (`262144 -> 131072`/rank).
///   - Small 1D norms, `wide_residual` logits, and DSA indexer weights stay replicated.
pub const Plan = struct {
    tp_size: u32,
    rank: u32,
    gdp_heads_local: u32,
    attn_heads_local: u32,
    dense_inter_local: u32,
    shared_inter_local: u32,
    experts: Range,
    vocab: Range,

    pub fn init(c: Config, tp_size: u32, rank: u32) !Plan {
        if (tp_size != 1 and tp_size != 2) return error.UnsupportedTpSize;
        if (rank >= tp_size) return error.InvalidTpRank;
        if (tp_size == 1) {
            return .{
                .tp_size = 1,
                .rank = 0,
                .gdp_heads_local = c.gdp_heads,
                .attn_heads_local = c.attn_heads,
                .dense_inter_local = c.dense_inter,
                .shared_inter_local = c.moe_inter,
                .experts = .{ .start = 0, .count = c.experts },
                .vocab = .{ .start = 0, .count = c.vocab },
            };
        }

        if (c.gdp_heads % tp_size != 0) return error.TpGeometryMismatch;
        if (c.attn_heads % tp_size != 0) return error.TpGeometryMismatch;
        if (c.dense_inter % tp_size != 0) return error.TpGeometryMismatch;
        if (c.moe_inter % tp_size != 0) return error.TpGeometryMismatch;
        if (c.experts % tp_size != 0) return error.TpGeometryMismatch;
        if (c.vocab % tp_size != 0) return error.TpGeometryMismatch;

        const gdp_local = c.gdp_heads / tp_size;
        const attn_local = c.attn_heads / tp_size;
        const dense_local = c.dense_inter / tp_size;
        const shared_local = c.moe_inter / tp_size;
        const exp_local = c.experts / tp_size;
        const vocab_local = c.vocab / tp_size;

        // SiOQ v0.9.8 HI6 column-slicing and FWHT-128 sign slicing require K_local % 128 == 0.
        if (((gdp_local * c.gdp_v_dim) & 127) != 0) return error.TpAlignmentMismatch;
        if (((attn_local * c.head_dim) & 127) != 0) return error.TpAlignmentMismatch;
        if ((dense_local & 127) != 0) return error.TpAlignmentMismatch;
        if ((shared_local & 127) != 0) return error.TpAlignmentMismatch;

        return .{
            .tp_size = tp_size,
            .rank = rank,
            .gdp_heads_local = gdp_local,
            .attn_heads_local = attn_local,
            .dense_inter_local = dense_local,
            .shared_inter_local = shared_local,
            .experts = .{ .start = rank * exp_local, .count = exp_local },
            .vocab = .{ .start = rank * vocab_local, .count = vocab_local },
        };
    }

    pub fn localConfig(self: Plan, c: Config) Config {
        if (self.tp_size == 1) return c;
        var out = c;
        out.gdp_heads = self.gdp_heads_local;
        out.attn_heads = self.attn_heads_local;
        out.dense_inter = self.dense_inter_local;
        // `moe_inter` remains full because routed MXFP4 experts are expert-sharded (EP=2),
        // not width-sharded; `shared_inter_local` carries the sharded shared-expert width.
        return out;
    }

    pub fn gdpQRange(self: Plan, c: *const Config) Range {
        const n = self.gdp_heads_local * c.gdp_qk_dim;
        return .{ .start = self.rank * n, .count = n };
    }
    pub fn gdpKRange(self: Plan, c: *const Config) Range {
        const n = self.gdp_heads_local * c.gdp_householder * c.gdp_qk_dim;
        return .{ .start = self.rank * n, .count = n };
    }
    pub fn gdpVRange(self: Plan, c: *const Config) Range {
        const n = self.gdp_heads_local * c.gdp_householder * c.gdp_v_dim;
        return .{ .start = self.rank * n, .count = n };
    }
    pub fn gdpOutRange(self: Plan, c: *const Config) Range {
        const n = self.gdp_heads_local * c.gdp_v_dim;
        return .{ .start = self.rank * n, .count = n };
    }
    pub fn gdpDecayRange(self: Plan) Range {
        return .{ .start = self.rank * self.gdp_heads_local, .count = self.gdp_heads_local };
    }
    pub fn gdpBetaRange(self: Plan, c: *const Config) Range {
        const n = self.gdp_heads_local * c.gdp_householder;
        return .{ .start = self.rank * n, .count = n };
    }
    pub fn dsaQRange(self: Plan, c: *const Config) Range {
        const n = self.attn_heads_local * c.head_dim;
        return .{ .start = self.rank * n, .count = n };
    }
    pub fn denseRange(self: Plan) Range {
        return .{ .start = self.rank * self.dense_inter_local, .count = self.dense_inter_local };
    }
    pub fn sharedRange(self: Plan) Range {
        return .{ .start = self.rank * self.shared_inter_local, .count = self.shared_inter_local };
    }

    pub fn ownsExpert(self: Plan, expert_id: u32) bool {
        return expert_id >= self.experts.start and expert_id < self.experts.start + self.experts.count;
    }

    pub fn localExpertId(self: Plan, expert_id: u32) ?u32 {
        if (!self.ownsExpert(expert_id)) return null;
        return expert_id - self.experts.start;
    }

    /// Classify a `SIOQ0001 v0.9.8` tensor name into its exact TP shard slice.
    pub fn classifyTensor(self: Plan, raw_name: []const u8, c: *const Config) ShardSpec {
        if (self.tp_size == 1) return .{};
        const name = if (std.mem.endsWith(u8, raw_name, ".weight"))
            raw_name[0 .. raw_name.len - ".weight".len]
        else
            raw_name;

        // Vocab-row sharded embeddings & LM head.
        if (std.mem.eql(u8, name, "tok_embeddings") or std.mem.eql(u8, name, "output")) {
            return .{ .mode = .row_slice, .start = self.vocab.start, .count = self.vocab.count };
        }

        // Stacked MXFP4 routed experts (EP=2).
        if (std.mem.endsWith(u8, name, ".experts.w1") or
            std.mem.endsWith(u8, name, ".experts.w2") or
            std.mem.endsWith(u8, name, ".ffn.experts.w1") or
            std.mem.endsWith(u8, name, ".ffn.experts.w2"))
        {
            return .{ .mode = .expert_slice, .start = self.experts.start, .count = self.experts.count };
        }

        // Shared experts (width-sharded).
        if (std.mem.endsWith(u8, name, ".shared_experts.w1")) {
            const r = self.sharedRange();
            return .{ .mode = .row_slice, .start = r.start, .count = r.count };
        }
        if (std.mem.endsWith(u8, name, ".shared_experts.w2")) {
            const r = self.sharedRange();
            return .{ .mode = .col_slice, .start = r.start, .count = r.count };
        }

        // Dense FFN (width-sharded).
        if (std.mem.endsWith(u8, name, ".ffn.ffn.w1")) {
            const r = self.denseRange();
            return .{ .mode = .row_slice, .start = r.start, .count = r.count };
        }
        if (std.mem.endsWith(u8, name, ".ffn.ffn.w2")) {
            const r = self.denseRange();
            return .{ .mode = .col_slice, .start = r.start, .count = r.count };
        }

        // Parse sublayer index for `layers.<sublayer>.attention.*` or `mtp_layers.0.attention.*`.
        const mixer_is_dsa = isDsaTensor(name, c);
        if (mixer_is_dsa) {
            // DSA has kv_heads=1 (MQA): wk/wv/indexer stay replicated, wq/wo shard across Q heads.
            if (std.mem.endsWith(u8, name, ".attention.wq")) {
                const r = self.dsaQRange(c);
                return .{ .mode = .row_slice, .start = r.start, .count = r.count };
            }
            if (std.mem.endsWith(u8, name, ".attention.wo")) {
                const r = self.dsaQRange(c);
                return .{ .mode = .col_slice, .start = r.start, .count = r.count };
            }
            return .{};
        }

        // GDP mixer tensors (head-parallel).
        if (std.mem.endsWith(u8, name, ".attention.wq") or std.mem.endsWith(u8, name, ".attention.q_conv1d")) {
            const r = self.gdpQRange(c);
            return .{ .mode = .row_slice, .start = r.start, .count = r.count };
        }
        if (std.mem.endsWith(u8, name, ".attention.wk") or std.mem.endsWith(u8, name, ".attention.k_conv1d")) {
            const r = self.gdpKRange(c);
            return .{ .mode = .row_slice, .start = r.start, .count = r.count };
        }
        if (std.mem.endsWith(u8, name, ".attention.wv") or std.mem.endsWith(u8, name, ".attention.v_conv1d")) {
            const r = self.gdpVRange(c);
            return .{ .mode = .row_slice, .start = r.start, .count = r.count };
        }
        if (std.mem.endsWith(u8, name, ".attention.wo_gate") or std.mem.endsWith(u8, name, ".attention.o_norm")) {
            const r = self.gdpOutRange(c);
            return .{ .mode = .row_slice, .start = r.start, .count = r.count };
        }
        if (std.mem.endsWith(u8, name, ".attention.wo")) {
            const r = self.gdpOutRange(c);
            return .{ .mode = .col_slice, .start = r.start, .count = r.count };
        }
        if (std.mem.endsWith(u8, name, ".attention.w_decay") or
            std.mem.endsWith(u8, name, ".attention.decay.A_log") or
            std.mem.endsWith(u8, name, ".attention.decay.dt_bias"))
        {
            const r = self.gdpDecayRange();
            return .{ .mode = .row_slice, .start = r.start, .count = r.count };
        }
        if (std.mem.endsWith(u8, name, ".attention.w_beta")) {
            const r = self.gdpBetaRange(c);
            return .{ .mode = .row_slice, .start = r.start, .count = r.count };
        }

        // All norms, wide_residual logits, router gate/biases/down/up/norm stay replicated.
        return .{};
    }

    /// Count of NCCL AllReduces per forward pass across all blocks (excluding optional MTP).
    pub fn allReduceCount(self: Plan, c: *const Config) u32 {
        if (self.tp_size == 1) return 0;
        // 1 (vocab-sharded tok_embeddings) + 1 per mixer (GDP/DSA) + 1 per dense FFN
        // + 2 per MoE (lat_sum + shared_experts.w2) + 1 (argmax reduction).
        return 1 + c.num_blocks + c.num_dense_ffn + (2 * c.num_moe) + 1;
    }
};

fn isDsaTensor(name: []const u8, c: *const Config) bool {
    if (std.mem.startsWith(u8, name, "mtp_layers.")) return true;
    if (!std.mem.startsWith(u8, name, "layers.")) return false;
    const rest = name["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const sub = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
    for (c.blocks()) |blk| {
        if (blk.mixer_sub == sub) return blk.mixer == .dsa;
    }
    return false;
}

pub const VramParams = struct {
    pack_bytes: u64,
    per_gpu_vram_bytes: u64,
    rows_max: u32 = 2048,
    max_ctx: u32 = 16384,
    slots: u32 = 1,
    has_mtp: bool = false,
    has_sioq: bool = true,
    /// When false, models the "experts-only" baseline (only MXFP4 routed pool split, all else replicated).
    full_tp_shard: bool = true,
    /// Driver + CUDA context + NCCL ring overhead per GPU (conservatively 512 MiB on Volta PCIe).
    runtime_overhead_bytes: u64 = 512 * 1024 * 1024,
    /// Max K/N for SiOQ activation quantization and FP32 staging buffers.
    sioq_max_k: u32 = 12288,
    sioq_max_n: u32 = 12288,
    sioq_max_logit_rows: u32 = 64,
};

pub const VramBudget = struct {
    weights_per_gpu: u64,
    state_per_gpu: u64,
    scratch_per_gpu: u64,
    sioq_runner_per_gpu: u64,
    comm_per_gpu: u64,
    runtime_overhead: u64,
    total_per_gpu: u64,
    headroom_bytes: i64,
    fits: bool,
};

fn align256u64(n: u64) u64 {
    return (@max(n, 16) + 255) & ~@as(u64, 255);
}

/// Exact per-GPU VRAM budget matching `state.zig`, `round.zig`, and `cuda_sioq.zig`.
pub fn estimateVram(c: *const Config, plan: Plan, p: VramParams) VramBudget {
    const tp: u64 = plan.tp_size;
    // Routed MXFP4 experts: 17/32 bytes/param (E2M1 4-bit + UE8M0 1B/32).
    const exp_layer_bytes: u64 = (@as(u64, c.experts) * c.moe_inter * c.latent * 2 * 17) / 32;
    const exp_layers: u64 = @as(u64, c.num_moe) + @as(u64, @intFromBool(p.has_mtp and c.mtp != null));
    const routed_exp_bytes = exp_layers * exp_layer_bytes;

    // Small replicated tensors under full TP=2: gate, router_biases, down_proj, expert_norm, up_proj,
    // DSA wk/wv/ix_wk/indexer, 1D norms, wide_residual logits (~0.70 GiB worst-case on Nano-95B).
    const replicated_non_exp: u64 = if (p.full_tp_shard and tp > 1) blk: {
        const moe_repl_per_layer: u64 = (@as(u64, c.experts) * c.hidden +
            @as(u64, c.latent) * c.hidden +
            @as(u64, c.hidden) * c.latent) * 2;
        const dsa_repl_per_layer: u64 = (2 * @as(u64, c.kv_heads) * c.head_dim + c.ix_dim +
            @as(u64, c.ix_heads) * c.ix_dim + c.ix_heads) * c.hidden * 2;
        break :blk (exp_layers * moe_repl_per_layer) + (@as(u64, c.num_dsa) * dsa_repl_per_layer);
    } else 0;

    const weights_per_gpu: u64 = if (tp == 1)
        p.pack_bytes
    else if (p.full_tp_shard) blk: {
        const clamped_repl = @min(replicated_non_exp, p.pack_bytes);
        const sharded = p.pack_bytes - clamped_repl;
        break :blk clamped_repl + (sharded + tp - 1) / tp;
    } else blk: {
        const clamped_exp = @min(routed_exp_bytes, p.pack_bytes);
        const rest = p.pack_bytes - clamped_exp;
        break :blk rest + (clamped_exp + tp - 1) / tp;
    };

    // State bytes (GDP halved under TP=2; DSA KV/IX replicated because kv_heads=1).
    const n: u64 = p.slots;
    const lr: u64 = 16;
    const h_gdp: u64 = plan.gdp_heads_local;
    const dk: u64 = c.gdp_qk_dim;
    const dv: u64 = c.gdp_v_dim;
    const nh: u64 = c.gdp_householder;
    const head_ch: u64 = dk + nh * dk + nh * dv;
    const gdp_one =
        align256u64(n * h_gdp * dv * dk * 4) +
        align256u64(n * h_gdp * (c.gdp_conv - 1) * head_ch * 2) +
        align256u64(n * lr * h_gdp * 4) +
        align256u64(n * lr * h_gdp * nh * dk * 4) +
        align256u64(n * lr * h_gdp * nh * dv * 4) +
        align256u64(n * lr * h_gdp * head_ch * 2);
    const dsa_one =
        align256u64(n * p.max_ctx * 1024) +
        align256u64(n * p.max_ctx * 132);
    const state_per_gpu = @as(u64, c.num_gdp) * gdp_one +
        (@as(u64, c.num_dsa) + @as(u64, @intFromBool(p.has_mtp))) * dsa_one;

    // Scratch bytes matching `round.zig` (full local config for TP=1, sharded head/dense dims for TP=2).
    const r: u64 = p.rows_max;
    const h: u64 = c.hidden;
    const pairs: u64 = r * c.topk;
    const logits_rows: u64 = @min(r, 16);
    const max_ix_raw: u64 = @max(@as(u64, 1), (32 * 1024 * 1024) / (@as(u64, p.max_ctx) * 4));
    const ix_rows: u64 = @min(r, if (max_ix_raw >= 64) (max_ix_raw & ~@as(u64, 63)) else max_ix_raw);
    const partial_rows: u64 = @min(r, 32);
    const chunk_bytes: u64 = @max(14 * 1024 * 1024, if (r >= 32) round.gdpChunkArgs(p.rows_max, 0, 1e-5).total_bytes else 16);
    const tiles_stride: u64 = c.experts + pairs / 16 + 32;
    const lbf_tmp: u64 = if (p.has_sioq)
        0
    else
        align256u64(@as(u64, c.gdpQkvgDbDim()) * h * 2) + align256u64(@as(u64, c.moe_inter) * h * 2);

    const scratch_per_gpu =
        align256u64(r * 4) + // ids
        align256u64(r * 32) + // gseg
        align256u64(r * 16) + // mrows
        align256u64(r * 3 * h * 2) + // streams
        align256u64(r * h * 2) * 7 + // x_mixer..h_final
        align256u64(r * c.gdpQkvgDbDim() * 2) + // qkvg
        align256u64(r * c.gdp_heads * 16) + // gdp_gb
        align256u64(r * c.gdpOutDim() * 4) + // gdp_u
        align256u64(r * c.gdpOutDim() * 2) + // gdp_y
        align256u64(chunk_bytes) + // gdp_chunk_scr
        align256u64(r * c.dsaQkvIxDim() * 2) + // dsa_qkv
        align256u64(r * c.dsaOutDim() * 2) + // dsa_y
        align256u64(r * h * 2) + // ix_qn
        align256u64(r * c.ix_heads * c.ix_dim * 2) + // ix_q
        align256u64(r * c.ix_heads * 2) + // ix_w
        align256u64(ix_rows * p.max_ctx * 4) + // ix_scores
        align256u64(r * c.dsa_topk * 4) + // topk_idx
        align256u64(partial_rows * c.attn_heads * 16 * (c.head_dim + 2) * 4) + // dsa_partial
        align256u64(r * plan.dense_inter_local * 2) + // dense_act
        align256u64(r * c.experts * 4) + // rlogits
        align256u64(pairs * 4) * 4 + // tids, tw, pairs, where
        align256u64(@as(u64, c.experts) * 12) + // slots
        align256u64(64) + // nslots
        align256u64(tiles_stride * 48) + // xp_tiles
        align256u64(r * c.latent * 2) * 2 + // lat_in, lat_norm
        align256u64(pairs * c.moe_inter * 2) + // xp_act
        align256u64(pairs * c.latent * 2) + // xp_out
        align256u64(r * plan.shared_inter_local * 2) + // sh_act
        align256u64(r * 4) + // mtp_sync_ids
        align256u64(r * 2 * h * 2) + // mtp_cat
        align256u64(r * h * 2) * 2 + // mtp_res, mtp_h_out
        align256u64(h * 2) + // mtp_h_b
        align256u64(16 * h * 2) * 2 + // mtp_h_pool, mtp_h_in
        align256u64((r + 8) * 16) + // mtp_mrows
        align256u64(16 * 64) + // draft_top4
        align256u64(logits_rows * plan.vocab.count * 4) + // logits (sharded vocab under TP=2)
        align256u64(@max(logits_rows * 2048 * 8, 2048 * 8)) + // argmax_part
        align256u64(r * 4) + // tokens
        lbf_tmp;

    const sioq_runner_per_gpu: u64 = if (p.has_sioq) blk: {
        const k_loc: u64 = p.sioq_max_k;
        const n_loc: u64 = p.sioq_max_n;
        const max_out_elems: u64 = @max(r * n_loc, @as(u64, p.sioq_max_logit_rows) * plan.vocab.count);
        break :blk (r * k_loc) + (r * @max(@as(u64, 1), k_loc >> 7) * 4) + (max_out_elems * 4) + 16;
    } else 0;

    // TP=2 staging buffer: worst-case all-reduce tensor ([rows_max, H] BF16) + 8-byte argmax slot.
    const comm_per_gpu: u64 = if (tp > 1) align256u64(r * h * 2) + 256 else 0;
    const total = weights_per_gpu + state_per_gpu + scratch_per_gpu + sioq_runner_per_gpu + comm_per_gpu + p.runtime_overhead_bytes;
    const headroom: i64 = @as(i64, @intCast(p.per_gpu_vram_bytes)) - @as(i64, @intCast(total));
    return .{
        .weights_per_gpu = weights_per_gpu,
        .state_per_gpu = state_per_gpu,
        .scratch_per_gpu = scratch_per_gpu,
        .sioq_runner_per_gpu = sioq_runner_per_gpu,
        .comm_per_gpu = comm_per_gpu,
        .runtime_overhead = p.runtime_overhead_bytes,
        .total_per_gpu = total,
        .headroom_bytes = headroom,
        .fits = headroom >= 0,
    };
}

/// Deterministic argmax tie-break across TP=2 ranks: higher value wins; on ties, lower token ID wins.
pub const ArgmaxPair = struct {
    val: f32,
    tok: u32,
};

pub fn reduceArgmax(a: ArgmaxPair, b: ArgmaxPair) ArgmaxPair {
    if (b.val > a.val) return b;
    if (b.val == a.val and b.tok < a.tok) return b;
    return a;
}

/// PCIe-safe TP=2 communicator using TensorFold's `cuda.nccl` binding.
/// NCCL selects PCIe P2P or SHM/host-pinned transport automatically without
/// requiring manual `cuCtxEnablePeerAccess` calls.
pub const Comm = struct {
    group: cuda.tp_group.Group,
    argmax_dev: cuda.DeviceBuffer,
    argmax_host: cuda.HostBuffer,

    pub fn open(d: *const cuda.Driver, rank: usize, world: usize) !Comm {
        if (world != 2 or rank >= world) return error.UnsupportedTpSize;
        var group = try cuda.tp_group.Group.open(d, rank, world);
        errdefer group.close();
        var argmax_dev = try cuda.DeviceBuffer.alloc(d, world * @sizeOf(ArgmaxPair));
        errdefer argmax_dev.free();
        var argmax_host = try cuda.HostBuffer.alloc(d, world * @sizeOf(ArgmaxPair));
        errdefer argmax_host.free();
        return .{ .group = group, .argmax_dev = argmax_dev, .argmax_host = argmax_host };
    }

    pub fn close(self: *Comm) void {
        self.argmax_host.free();
        self.argmax_dev.free();
        self.group.close();
        self.* = undefined;
    }

    pub fn allReduceBf16(self: *const Comm, s: cuda.Stream, ptr: u64, count: usize) !void {
        if (count == 0) return;
        const r = self.group.lib.api.ncclAllReduce(ptr, ptr, count, .bf16, .sum, self.group.comm, s.handle);
        try self.group.lib.check(r, "ncclAllReduce(bf16)");
    }

    pub fn allReduceF32(self: *const Comm, s: cuda.Stream, ptr: u64, count: usize) !void {
        if (count == 0) return;
        const r = self.group.lib.api.ncclAllReduce(ptr, ptr, count, .f32, .sum, self.group.comm, s.handle);
        try self.group.lib.check(r, "ncclAllReduce(f32)");
    }

    pub fn allGatherF32(self: *const Comm, s: cuda.Stream, send_ptr: u64, recv_ptr: u64, count_per_rank: usize) !void {
        if (count_per_rank == 0) return;
        const r = self.group.lib.api.ncclAllGather(send_ptr, recv_ptr, count_per_rank, .f32, self.group.comm, s.handle);
        try self.group.lib.check(r, "ncclAllGather(f32)");
    }

    pub fn allReduceArgmax(self: *Comm, s: cuda.Stream, local: ArgmaxPair) !ArgmaxPair {
        const host = self.argmax_host.slice(ArgmaxPair)[0..self.group.world];
        host[self.group.rank] = local;
        const off = self.group.rank * @sizeOf(ArgmaxPair);
        try self.argmax_dev.upload(off, std.mem.asBytes(&local));
        try self.group.allGather(s, self.argmax_dev.ptr + off, self.argmax_dev.ptr, @sizeOf(ArgmaxPair));
        try self.argmax_dev.download(0, std.mem.sliceAsBytes(host));
        var best = host[0];
        for (host[1..]) |cand| best = reduceArgmax(best, cand);
        return best;
    }
};

test "nemochonk tp2 plan geometry and tensor classification" {
    const sample =
        \\{
        \\  "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
        \\  "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
        \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768},
        \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6}
        \\}
    ;
    const c = try config.parse(std.testing.allocator, sample);

    // Invalid TP args fail closed.
    try std.testing.expectError(error.UnsupportedTpSize, Plan.init(c, 3, 0));
    try std.testing.expectError(error.InvalidTpRank, Plan.init(c, 2, 2));

    // Odd / unaligned geometry rejected.
    var bad = c;
    bad.gdp_heads = 23;
    try std.testing.expectError(error.TpGeometryMismatch, Plan.init(bad, 2, 0));
    var bad_align = c;
    bad_align.dense_inter = 12300; // /2 = 6150, not % 128 == 0
    try std.testing.expectError(error.TpAlignmentMismatch, Plan.init(bad_align, 2, 0));

    // Valid TP=2 plans for rank 0 and rank 1.
    const p0 = try Plan.init(c, 2, 0);
    const p1 = try Plan.init(c, 2, 1);
    try std.testing.expectEqual(@as(u32, 12), p0.gdp_heads_local);
    try std.testing.expectEqual(@as(u32, 8), p0.attn_heads_local);
    try std.testing.expectEqual(@as(u32, 6144), p0.dense_inter_local);
    try std.testing.expectEqual(@as(u32, 2048), p0.shared_inter_local);
    try std.testing.expectEqual(@as(u32, 0), p0.experts.start);
    try std.testing.expectEqual(@as(u32, 256), p0.experts.count);
    try std.testing.expectEqual(@as(u32, 256), p1.experts.start);
    try std.testing.expectEqual(@as(u32, 256), p1.experts.count);
    try std.testing.expect(p0.ownsExpert(0) and p0.ownsExpert(255) and !p0.ownsExpert(256));
    try std.testing.expect(p1.ownsExpert(256) and p1.ownsExpert(511) and !p1.ownsExpert(255));
    try std.testing.expectEqual(@as(?u32, 44), p1.localExpertId(300));
    try std.testing.expectEqual(@as(u32, 102), p0.allReduceCount(&c));

    // Vocab & output sharding.
    const emb1 = p1.classifyTensor("tok_embeddings.weight", &c);
    try std.testing.expectEqual(ShardMode.row_slice, emb1.mode);
    try std.testing.expectEqual(@as(u32, 131072), emb1.start);
    try std.testing.expectEqual(@as(u32, 131072), emb1.count);

    // Block 0 (sublayer 0) is GDP; block 3 (sublayer 5) is DSA.
    const gdp_wq = p1.classifyTensor("layers.0.attention.wq.weight", &c);
    try std.testing.expectEqual(ShardMode.row_slice, gdp_wq.mode);
    try std.testing.expectEqual(@as(u32, 1536), gdp_wq.start);
    try std.testing.expectEqual(@as(u32, 1536), gdp_wq.count);
    const gdp_wo = p1.classifyTensor("layers.0.attention.wo.weight", &c);
    try std.testing.expectEqual(ShardMode.col_slice, gdp_wo.mode);
    try std.testing.expectEqual(@as(u32, 768), gdp_wo.start);
    try std.testing.expectEqual(@as(u32, 768), gdp_wo.count);

    const dsa_wq = p1.classifyTensor("layers.5.attention.wq.weight", &c);
    try std.testing.expectEqual(ShardMode.row_slice, dsa_wq.mode);
    try std.testing.expectEqual(@as(u32, 2048), dsa_wq.start);
    try std.testing.expectEqual(@as(u32, 2048), dsa_wq.count);
    // MQA KV stays replicated!
    try std.testing.expectEqual(ShardMode.replicate, p1.classifyTensor("layers.5.attention.wk.weight", &c).mode);
    try std.testing.expectEqual(ShardMode.replicate, p1.classifyTensor("layers.5.attention.wv.weight", &c).mode);

    // Dense FFN width-sharded, MoE experts expert-sharded, shared experts width-sharded.
    try std.testing.expectEqual(ShardMode.row_slice, p1.classifyTensor("layers.1.ffn.ffn.w1.weight", &c).mode);
    try std.testing.expectEqual(ShardMode.col_slice, p1.classifyTensor("layers.1.ffn.ffn.w2.weight", &c).mode);
    const xp = p1.classifyTensor("layers.5.experts.w1", &c);
    try std.testing.expectEqual(ShardMode.expert_slice, xp.mode);
    try std.testing.expectEqual(@as(u32, 256), xp.start);
    try std.testing.expectEqual(ShardMode.row_slice, p0.classifyTensor("layers.5.shared_experts.w1.weight", &c).mode);
    try std.testing.expectEqual(ShardMode.col_slice, p0.classifyTensor("layers.5.shared_experts.w2.weight", &c).mode);
    try std.testing.expectEqual(ShardMode.replicate, p0.classifyTensor("layers.5.gate.weight", &c).mode);
    try std.testing.expectEqual(ShardMode.replicate, p0.classifyTensor("layers.5.router_biases", &c).mode);

    // Deterministic argmax tie-break.
    const r = reduceArgmax(.{ .val = 1.5, .tok = 42 }, .{ .val = 1.5, .tok = 17 });
    try std.testing.expectEqual(@as(u32, 17), r.tok);
}

test "nemochonk nano-95b vram budget on 2x 32 GiB V100" {
    const sample =
        \\{
        \\  "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
        \\  "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
        \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768},
        \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6}
        \\}
    ;
    const c = try config.parse(std.testing.allocator, sample);
    const p2 = try Plan.init(c, 2, 0);
    const pack_5419: u64 = 58_186_068_787; // 54.19 GiB
    const v100_32g: u64 = 32 * 1024 * 1024 * 1024;

    // Full TP=2 sharding fits 2x 32 GiB V100 with > 2 GiB headroom at R=2048, ctx=16K.
    const full_16k = estimateVram(&c, p2, .{ .pack_bytes = pack_5419, .per_gpu_vram_bytes = v100_32g, .rows_max = 2048, .max_ctx = 16384 });
    try std.testing.expect(full_16k.fits);
    try std.testing.expect(full_16k.headroom_bytes > 2 * 1024 * 1024 * 1024);

    // Even ctx=128K fits at R=512 under full TP=2 sharding.
    const full_128k = estimateVram(&c, p2, .{ .pack_bytes = pack_5419, .per_gpu_vram_bytes = v100_32g, .rows_max = 512, .max_ctx = 131072 });
    try std.testing.expect(full_128k.fits);

    // Experts-only split (replicating all non-expert tensors of the 54.19 GiB pack) OOMs!
    const exp_only = estimateVram(&c, p2, .{
        .pack_bytes = pack_5419,
        .per_gpu_vram_bytes = v100_32g,
        .rows_max = 2048,
        .max_ctx = 16384,
        .full_tp_shard = false,
    });
    try std.testing.expect(!exp_only.fits);

    // Force full semantic type-checking of NCCL Comm methods on host.
    comptime {
        _ = &Comm.open;
        _ = &Comm.allReduceBf16;
        _ = &Comm.allReduceF32;
        _ = &Comm.allGatherF32;
        _ = &Comm.allReduceArgmax;
    }
}
