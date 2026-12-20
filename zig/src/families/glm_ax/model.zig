//! A native GLM-5.3 model on MLX affine weights: config, the checkpoint in Metal buffers, and every pipeline.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const cfg = @import("engine_config.zig");
const ck = @import("../../core/checkpoint_metal.zig");
const shards = @import("../../core/checkpoint.zig");
const rows = @import("../../core/row_projection.zig");
const route = @import("../../core/moe_route.zig");
const mm_groups = @import("../glm/mm_groups.zig");
const affine_mm = @import("../../core/affine_mm.zig");
const frags = @import("../../core/frags.zig");
const file_cache = @import("../../core/checkpoint_file_cache.zig");
const weights = @import("weights.zig");
const sioq_ax = @import("sioq_ax.zig");
const st = @import("state.zig");

// Views into a common shard can share the weight buffer and still refer to different matrices.
const LinearKey = [8]usize;
fn linearKey(w: rows.Weights) LinearKey {
    return .{ @intFromPtr(w.w.id), w.w_off, @intFromPtr(w.scales.id), w.s_off, @intFromPtr(w.biases.id), w.b_off, w.n, w.k };
}

pub const own_names = [_][:0]const u8{ "gx_norm", "gx_norm16", "gx_add", "gx_prep", "gx_qrope", "gx_attend", "gx_merge", "gx_index_key", "gx_index_scores", "gx_index_topk", "gx_index_qrope", "gx_swiglu", "gx_add_norm", "gx_moe_add_norm", "gx_heads_gemv", "gx_route_rows", "gx_moe_gu", "gx_moe_down", "gx_absorb", "gx_stream", "gx_moe_partials", "gx_moe_normalize", "gx_index_select_scan", "gx_index_write_scan", "gx_index_both_scans", "gx_mtp_cache_key", "gx_radix_hist", "gx_radix_choose", "gx_radix_counts", "gx_radix_offsets", "gx_radix_write" };
pub const Own = enum { norm, norm16, add, prep, qrope, attend, merge, index_key, index_scores, index_topk, index_qrope, swiglu, add_norm, moe_add_norm, heads_gemv, route_rows, moe_gu, moe_down, absorb, stream, moe_partials, moe_normalize, index_select_scan, index_write_scan, index_both_scans, mtp_cache_key, radix_hist, radix_choose, radix_counts, radix_offsets, radix_write };
pub const glue_names = [_][:0]const u8{ "s5_embed", "s5_swiglu", "s5_moe_add", "s5_sort", "s5_rows_by_order", "s5_copy32", "s5_widen", "gx_route_counts", "gx_route_order", "gx_route_tile", "gx_route_prefix", "gx_route_scatter" };
pub const Glue = enum { embed, swiglu, moe_add, sort, rows_by_order, copy32, widen, route_counts, route_order, route_tile, route_prefix, route_scatter };

/// What to load: the first `layers` main layers (null: all, with the head), the MTP layer, and at most `shards`
/// main shard files in name order (null: every one the index names).
/// `require_mtp`: drafts were asked for, so a checkpoint without the MTP head is refused rather than served undrafted.
pub const Options = struct { layers: ?u32 = null, mtp: bool = true, shards: ?usize = null, require_mtp: bool = false };

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    config: cfg.Config,
    checkpoint: ck.Checkpoint,
    sioq: ?sioq_ax.Context = null,
    weights: weights.Weights,
    own: [own_names.len]mtl.Pipeline,
    glue: [glue_names.len]mtl.Pipeline,
    rows: rows.Pipelines,
    route: [3]mtl.Pipeline,
    mm: affine_mm.Pipes,
    prompt_groups: ?mm_groups.Pipes,
    /// A prompt chunk's sparse MLA on the tensor units (glm_ax_sparse.metal).
    sparse_nax: mtl.Pipeline,
    prompt_split: [2]?mtl.Pipeline,
    prompt_fused_mla: ?mtl.Pipeline,
    neighbor: [4]?mtl.Pipeline,
    prompt_value_tiles: bool,
    /// A prompt block's index scores on the tensor units (glm_ax_sparse.metal).
    index_nax: mtl.Pipeline,
    filter: [8]?mtl.Pipeline,
    filter_from: usize,
    filter_audit: bool,
    index_heads_from: usize,
    index_heads: ?mtl.Pipeline,
    index_head_tiles: ?mtl.Pipeline,
    index_head_tiles_v2: bool,
    decode_filter: [4]?mtl.Pipeline,
    index_residual: bool,
    /// Decode rows' attention on the tensor units: a key list's blocks, then their merge (glm_ax_sparse.metal).
    sparse_split: mtl.Pipeline,
    index_overlap: usize,
    value_four_only: bool,
    head_geometry: usize,
    head_kernels: [6]?mtl.Pipeline,
    encoder_mode: usize,
    value_simds: usize,
    score_value_kernels: [8]?mtl.Pipeline,
    head_bank: usize,
    bank_kernels: [7]?mtl.Pipeline,
    sparse_local: usize,
    local_splits: [3]?mtl.Pipeline,
    tune_sparse: bool,
    narrow_decode: bool,
    sparse_combine: mtl.Pipeline,
    combine_tile: usize,
    combine_unembed: mtl.Pipeline,
    /// core/qwen_vision.metal's bf16 tensor-unit GEMM, y = x w^T (fp32 sums, bf16 out), by (M % 64 == 0, N % 128 == 0).
    gemm: [4]mtl.Pipeline,
    /// The fused decode MoE on core/row_projection.metal's row reduction (glm_ax_moe.metal): gate/up/SwiGLU, down.
    moe_rows: [4]mtl.Pipeline,
    split_k: [3]?mtl.Pipeline,
    short_router: usize,
    router_kernels: [3]?mtl.Pipeline,
    index_scan: usize,
    norm_tile: usize,
    dense_by_shape: bool,
    dense_table: [5][4]u8,
    dense_plan: usize,
    pair_tables: [2]?mtl.Pipeline,
    device_draft: usize,
    verify_max: [2]?mtl.Pipeline,
    sample_full: ?mtl.Pipeline,
    draft_pipelines: [2]?mtl.Pipeline,
    owner_layout: usize,
    packed_expand: ?mtl.Pipeline,
    packed_expand_selected: ?mtl.Pipeline,
    owner_selector: ?mtl.Pipeline,
    owner_projection: ?mtl.Pipeline,
    dictionary_mask: usize,
    dict_tiles: [7]u8,
    dict_pipelines: [12]?mtl.Pipeline,
    dictionary_kernel: ?mtl.Pipeline,
    wide_dictionary: ?mtl.Pipeline,
    unpack_mask: usize,
    unpack_rows: usize,
    unpack_kernels: [7]?mtl.Pipeline,
    window_kernels: [9]?mtl.Pipeline,
    window_plan: usize,
    verify_wide: [3]?mtl.Pipeline,
    dense_plans: [18]?mtl.Pipeline,
    output_plan: usize,
    plan_kernels: [9]?mtl.Pipeline,
    output_columns: usize,
    output_tiles: [78]?mtl.Buffer,
    prompt_output_tiles: [78]?mtl.Buffer,
    static_linears: std.AutoHashMapUnmanaged(LinearKey, mtl.Buffer),
    static_verify: bool,
    shared_pipes: [3]?mtl.Pipeline,
    prompt_linear_pack: ?mtl.Pipeline,
    prompt_output_pipe: ?mtl.Pipeline,
    verify_frag: [2]?mtl.Pipeline,
    verify_frag_parts: usize,
    prompt_dictionary_glu: ?mtl.Pipeline,
    prompt_dictionary_down: ?mtl.Pipeline,
    prompt_seg128: [4]?mtl.Pipeline,
    prompt_seg64: [4]?mtl.Pipeline,
    prompt_seg_mode: u8, // 0=off, 1=auto (64<=4K, 128>4K), 2=64, 3=128
    prompt_output_bytes: usize,
    prompt_value_sums: bool,
    prompt_head_sums: ?mtl.Pipeline,
    prompt_scheduled: [3]?mtl.Pipeline,
    prompt_heads_group: ?mtl.Pipeline,
    output_kernels: [9]?mtl.Pipeline,
    three_row_tile: ?mtl.Pipeline,
    dense_tile: ?mtl.Pipeline,
    compact_geometry: usize,
    compact_pipelines: [6]?mtl.Pipeline,
    fixed_geometry: usize,
    fixed_pipelines: [6]?mtl.Pipeline,
    prepared_mask: usize,
    prepared_kernels: [2]?mtl.Pipeline,
    owner_parts: usize,
    owner_part_kernels: [5]?mtl.Pipeline,
    owner_cap: usize,
    capped_members: [2]?mtl.Pipeline,
    pair_four: bool,
    pair_columns: usize,
    pair_kernels: [3]?mtl.Pipeline,
    pair_dict: [2]?mtl.Pipeline,
    wide_stages: usize,
    wide_plans: [4]u8,
    wide_members: usize,
    wide_kernels: [4]?mtl.Pipeline,
    member_mode: usize,
    member_pipeline: ?mtl.Pipeline,
    expert_stripe: usize,
    stripe_pipelines: [4]?mtl.Pipeline,
    expert_tile: ?mtl.Pipeline,
    expert_columns: usize,
    /// The rope's 32 inverse frequencies, fp32.
    inv: mtl.Buffer,
    df: [@import("dflash2.zig").names.len]mtl.Pipeline = undefined,
    df_loaded: bool = false,
    tap_at: [cfg.max_layers]i8 = @splat(-1),
    taps: u32 = 0,
    window_costs: []const @import("lanes").config.Cost = &.{},
    load_seconds: f64 = 0,

    fn lessThan(_: void, a: [:0]u8, b: [:0]u8) bool {
        return std.mem.lessThan(u8, a, b);
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !*Model {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const t0 = std.Io.Timestamp.now(io, .awake);
        const k8v: []const u8 = if (std.c.getenv("GLM_AX_K8")) |v| std.mem.span(v) else "";
        if (k8v.len != 0 and !std.mem.eql(u8, k8v, "idx")) return error.InvalidGlmK8;
        st.k8i = std.mem.eql(u8, k8v, "idx");
        if (st.k8i) std.log.info("glm_ax: hybrid q8 index cache + bf16 latent KV enabled", .{});
        const k8i_def: []const u8 = if (st.k8i) "#define GX_K8I 1\n" else "";
        const fast_norm_def: []const u8 = if (std.c.getenv("GLM_AX_FAST_NORM") != null) "#define GX_FAST_NORM 1\n" else "";
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.gpa = gpa;
        m.prompt_split = @splat(null);
        m.prompt_fused_mla = null;
        m.neighbor = @splat(null);
        m.filter = @splat(null);
        m.filter_from = 16384;
        m.filter_audit = std.c.getenv("GLM_AX_PREFILL_FILTER_AUDIT") != null;
        errdefer for (m.filter) |slot| {
            if (slot) |entry| entry.deinit();
        };
        errdefer for (m.neighbor) |entry| {
            if (entry) |p| p.deinit();
        };
        m.prompt_value_tiles = std.c.getenv("GLM_AX_PROMPT_VALUE_TILES") != null;
        errdefer for (m.prompt_split) |maybe| {
            if (maybe) |pipeline| pipeline.deinit();
        };
        m.prompt_groups = null;
        errdefer if (m.prompt_groups) |pipes| {
            for (pipes) |p| p.deinit();
        };
        m.index_heads = null;
        m.index_head_tiles = null;
        m.index_head_tiles_v2 = false;
        errdefer if (m.index_head_tiles) |pipeline| pipeline.deinit();
        m.decode_filter = @splat(null);
        errdefer for (m.decode_filter) |entry| if (entry) |pipeline| pipeline.deinit();
        m.index_heads_from = if (std.c.getenv("GLM_AX_INDEX_HEADS_FROM")) |raw|
            try std.fmt.parseInt(usize, std.mem.span(raw), 10)
        else
            0;
        if (m.index_heads_from != 0 and std.c.getenv("GLM_AX_INDEX_HEADS") == null) return error.InvalidIndexHeadsThreshold;
        m.index_residual = std.c.getenv("GLM_AX_INDEX_RESIDUAL") != null;
        errdefer if (m.index_heads) |pipeline| pipeline.deinit();
        m.combine_tile = 0;
        if (std.c.getenv("GLM_AX_COMBINE_TILE")) |raw| {
            m.combine_tile = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
            if (m.combine_tile < 8 or m.combine_tile > 256 or 256 % m.combine_tile != 0) return error.InvalidCombineTile;
            std.log.info("glm_ax: fused attention output, {d} columns per workgroup", .{m.combine_tile});
        }
        m.narrow_decode = std.c.getenv("GLM_AX_NARROW_DECODE") != null;
        if (m.narrow_decode) std.log.info("glm_ax: narrow dense projections for decode windows of 8 to 16 rows", .{});
        m.tune_sparse = std.c.getenv("GLM_AX_SPARSE_PARTS") != null;
        m.load_seconds = 0;
        m.df_loaded = false;
        m.tap_at = @splat(-1);
        m.taps = 0;
        m.window_costs = &.{};
        m.split_k = @splat(null);
        errdefer for (m.split_k) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.index_scan = 0;
        if (std.c.getenv("GLM_AX_INDEX_SCAN")) |raw| {
            m.index_scan = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
            if (m.index_scan < 1 or m.index_scan > 3) return error.InvalidIndexScan;
        }
        m.norm_tile = 0;
        if (std.c.getenv("GLM_AX_NORM_TILE")) |raw| {
            m.norm_tile = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
            if (m.norm_tile != 32 and m.norm_tile != 64 and m.norm_tile != 128 and m.norm_tile != 256) return error.InvalidNormTile;
        }
        m.index_overlap = 0;
        if (std.c.getenv("GLM_AX_INDEX_OVERLAP")) |raw| {
            m.index_overlap = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
            if (m.index_overlap < 1 or m.index_overlap > 3) return error.InvalidIndexOverlap;
        }
        m.value_four_only = std.c.getenv("GLM_AX_VALUE_FOUR_ONLY") != null;
        m.head_geometry = 0;
        m.head_kernels = @splat(null);
        errdefer for (m.head_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.encoder_mode = 0;
        if (std.c.getenv("GLM_AX_ENCODER_MODE")) |raw| {
            m.encoder_mode = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
            if (m.encoder_mode < 1 or m.encoder_mode > 5) return error.InvalidEncoderMode;
        }
        m.value_simds = 0;
        m.score_value_kernels = @splat(null);
        errdefer for (m.score_value_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.head_bank = 0;
        m.bank_kernels = @splat(null);
        errdefer for (m.bank_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.sparse_local = 0;
        m.local_splits = @splat(null);
        errdefer for (m.local_splits) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.short_router = 0;
        m.router_kernels = @splat(null);
        m.dense_by_shape = false;
        m.dense_table = @splat(@splat(0));
        if (std.c.getenv("GLM_AX_DENSE_TABLE")) |raw| {
            const digits = std.mem.span(raw);
            if (digits.len != 20) return error.InvalidDenseTable;
            for (digits, 0..) |digit, i| {
                if (digit < '0' or digit > '9') return error.InvalidDenseTable;
                m.dense_table[i / 4][i % 4] = digit - '0';
            }
            m.dense_by_shape = true;
        }
        m.dense_plan = 0;
        m.pair_tables = @splat(null);
        errdefer for (m.pair_tables) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.device_draft = if (std.c.getenv("GLM_AX_DEVICE_DRAFT")) |raw| try std.fmt.parseInt(usize, std.mem.span(raw), 10) else 0;
        if (m.device_draft > 3) return error.InvalidDeviceDraft;
        m.verify_max = @splat(null);
        m.sample_full = null;
        errdefer if (m.sample_full) |p| p.deinit();
        errdefer for (m.verify_max) |opt| {
            if (opt) |pipeline| pipeline.deinit();
        };
        m.draft_pipelines = @splat(null);
        errdefer for (m.draft_pipelines) |opt| {
            if (opt) |p| p.deinit();
        };
        m.owner_layout = if (std.c.getenv("GLM_AX_OWNER_LAYOUT")) |raw| try std.fmt.parseInt(usize, std.mem.span(raw), 10) else 0;
        if (m.owner_layout > 3) return error.InvalidOwnerLayout;
        m.packed_expand = null;
        m.packed_expand_selected = null;
        errdefer if (m.packed_expand) |p| p.deinit();
        errdefer if (m.packed_expand_selected) |p| p.deinit();
        m.owner_selector = null;
        m.owner_projection = null;
        errdefer if (m.owner_selector) |pipeline| pipeline.deinit();
        errdefer if (m.owner_projection) |pipeline| pipeline.deinit();
        m.dictionary_mask = 0;
        m.dict_tiles = @splat(0);
        m.dict_pipelines = @splat(null);
        errdefer for (m.dict_pipelines) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.dictionary_kernel = null;
        m.wide_dictionary = null;
        errdefer if (m.wide_dictionary) |pipeline| pipeline.deinit();
        errdefer if (m.dictionary_kernel) |pipeline| pipeline.deinit();
        m.unpack_mask = 0;
        m.unpack_rows = 0;
        m.unpack_kernels = @splat(null);
        errdefer for (m.unpack_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.window_plan = 0;
        m.verify_wide = @splat(null);
        errdefer for (m.verify_wide) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.window_kernels = @splat(null);
        errdefer for (m.window_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.dense_plans = @splat(null);
        errdefer for (m.dense_plans) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.output_plan = 0;
        m.plan_kernels = @splat(null);
        m.output_columns = 0;
        m.output_tiles = @splat(null);
        m.prompt_output_tiles = @splat(null);
        m.static_linears = .empty;
        m.static_verify = std.c.getenv("GLM_AX_VERIFY_FRAG_LINEAR") != null;
        if (m.static_verify and (std.c.getenv("GLM_AX_VERIFY_FRAG_PARTS") == null or
            std.c.getenv("GLM_AX_STATIC_PROMPT_LINEARS") == null)) return error.InvalidVerifyFragFormat;
        if (std.c.getenv("GLM_AX_STATIC_PROMPT_LINEARS") != null and
            (std.c.getenv("GLM_AX_PROMPT_STREAM_LINEARS") == null or
                std.c.getenv("GLM_AX_PACK_PROMPT_OUTPUT") == null or std.c.getenv("GLM_AX_PROMPT_COLUMN_GROUPS") == null))
            return error.InvalidStaticPromptFormat;
        m.shared_pipes = @splat(null);
        m.prompt_linear_pack = null;
        m.prompt_output_pipe = null;
        m.verify_frag = @splat(null);
        m.verify_frag_parts = 0;
        if (std.c.getenv("GLM_AX_VERIFY_FRAG_PARTS")) |raw| {
            m.verify_frag_parts = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
            switch (m.verify_frag_parts) {
                4, 8, 16, 32 => {},
                else => return error.InvalidVerifyFragParts,
            }
            if (std.c.getenv("GLM_AX_PROMPT_COLUMN_GROUPS") == null or std.c.getenv("GLM_AX_PACK_PROMPT_OUTPUT") == null or
                std.c.getenv("GLM_AX_PROMPT_FRAGMENT_OUTPUT") == null) return error.InvalidVerifyFragFormat;
        }
        m.prompt_dictionary_glu = null;
        m.prompt_dictionary_down = null;
        m.prompt_seg128 = @splat(null);
        m.prompt_seg64 = @splat(null);
        m.prompt_seg_mode = 0;
        m.prompt_output_bytes = 0;
        m.prompt_value_sums = false;
        m.prompt_head_sums = null;
        m.prompt_scheduled = @splat(null);
        m.prompt_heads_group = null;
        m.output_kernels = @splat(null);
        errdefer m.freeOutputTiles();
        m.three_row_tile = null;
        errdefer if (m.three_row_tile) |pipeline| pipeline.deinit();
        m.dense_tile = null;
        m.compact_geometry = 0;
        m.compact_pipelines = @splat(null);
        errdefer for (m.compact_pipelines) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.fixed_geometry = 0;
        m.fixed_pipelines = @splat(null);
        errdefer for (m.fixed_pipelines) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.prepared_mask = 0;
        m.prepared_kernels = @splat(null);
        errdefer for (m.prepared_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.owner_parts = 0;
        m.owner_part_kernels = @splat(null);
        errdefer for (m.owner_part_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.owner_cap = 0;
        m.capped_members = @splat(null);
        errdefer for (m.capped_members) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.pair_four = std.c.getenv("GLM_AX_PAIR_FOUR") != null;
        m.pair_columns = 0;
        m.pair_kernels = @splat(null);
        errdefer for (m.pair_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.pair_dict = @splat(null);
        errdefer for (m.pair_dict) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.wide_stages = if (std.c.getenv("GLM_AX_WIDE_STAGES")) |raw| try std.fmt.parseInt(usize, std.mem.span(raw), 10) else 0;
        if (m.wide_stages > 3) return error.InvalidWideStages;
        m.wide_plans = @splat(5);
        if (std.c.getenv("GLM_AX_WIDE_PLANS")) |raw| {
            const digits = std.mem.span(raw);
            if (digits.len != m.wide_plans.len or m.wide_stages & 1 == 0) return error.InvalidWidePlans;
            for (digits, &m.wide_plans) |digit, *plan| {
                if (digit < '1' or digit > '9') return error.InvalidWidePlans;
                plan.* = digit - '0';
            }
        }
        m.wide_members = 0;
        m.wide_kernels = @splat(null);
        errdefer for (m.wide_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.member_mode = 0;
        m.member_pipeline = null;
        errdefer if (m.member_pipeline) |pipeline| pipeline.deinit();
        m.expert_stripe = 0;
        m.stripe_pipelines = @splat(null);
        errdefer for (m.stripe_pipelines) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        };
        m.expert_tile = null;
        m.expert_columns = 4;
        errdefer if (m.dense_tile) |pipeline| pipeline.deinit();
        errdefer if (m.expert_tile) |pipeline| pipeline.deinit();
        m.config = try cfg.read(gpa, io, dir);
        const c = &m.config;
        m.device = try mtl.Device.init();
        errdefer m.device.deinit();
        m.queue = try m.device.queue();
        errdefer m.queue.deinit();
        m.checkpoint = ck.Checkpoint.init(gpa);
        errdefer m.checkpoint.deinit();
        m.sioq = null;
        errdefer if (m.sioq) |*sq| sq.deinit();
        if (sioq_ax.hasContainer(dir)) {
            const loaded = try sioq_ax.load(gpa, m.device, dir, c, o.layers orelse c.layers, o.mtp);
            if (o.require_mtp and !loaded.has_mtp) {
                var tmp_w = loaded.weights;
                var tmp_ctx = loaded.ctx;
                tmp_w.deinit(gpa);
                tmp_ctx.deinit();
                std.log.err("glm_ax: drafts are on but SiOQ container {s} has no MTP head: serve with --no-drafts", .{dir});
                return error.GlmMtpHeadMissing;
            }
            if (!loaded.has_mtp) c.mtp = 0;
            m.weights = loaded.weights;
            m.sioq = loaded.ctx;
        } else {
            const files = try shards.shardFiles(gpa, io, dir);
            defer shards.freeShardFiles(gpa, files);
            std.mem.sort([:0]u8, files, {}, lessThan);
            var main: usize = 0;
            var has_mtp = false;
            for (files) |path| {
                const is_mtp = std.mem.indexOf(u8, std.fs.path.basename(path), "mtp") != null;
                if (is_mtp) {
                    has_mtp = true;
                    if (!o.mtp) continue;
                } else {
                    if (o.shards) |most| if (main >= most) continue;
                    main += 1;
                }
                const before = m.checkpoint.files.items.len;
                try m.checkpoint.addFileSplit(m.device, path, "", null, weights.later);
                // a shard with stacked parts stays open for them: its copied pages leave the file cache now, not at
                // the end of the load (else ~390 GB of cache stand beside the buffers and macOS compresses the process)
                if (m.checkpoint.files.items.len > before) file_cache.release(m.checkpoint.files.items[before].fd);
            }
            const mtp = o.mtp and c.mtp > 0 and has_mtp and m.checkpoint.has("mtp.eh_proj.weight");
            if (o.require_mtp and !mtp) {
                std.log.err("glm_ax: drafts are on but {s} has no MTP head (num_nextn_predict_layers {d}, model-mtp shards {s}, mtp.eh_proj.weight {s}): serve with --no-drafts or a folder holding the head under mtp.* names", .{ dir, c.mtp, if (has_mtp) "present" else "absent", if (m.checkpoint.has("mtp.eh_proj.weight")) "present" else "absent" });
                return error.GlmMtpHeadMissing;
            }
            if (!mtp) c.mtp = 0;
            m.weights = try weights.load(gpa, m.device, &m.checkpoint, c, o.layers orelse c.layers, mtp);
        }
        errdefer m.weights.deinit(gpa);
        if (m.sioq == null) {
            if (std.c.getenv("GLM_AX_DICTIONARY_MASK")) |raw| {
                m.dictionary_mask = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.dictionary_mask == 0 or m.dictionary_mask > 3) return error.InvalidDictionaryMask;
                var total_bytes: usize = 0;
                var banks: usize = 0;
                var largest_table: usize = 0;
                for (m.weights.layers[0..m.weights.main]) |*layer| {
                    if (layer.ffn != .moe) continue;
                    const moe = &layer.ffn.moe;
                    for ([_]rows.Experts{ moe.gate, moe.up, moe.down }, 0..) |bank, i| {
                        const bit: usize = if (i == 2) 2 else 1;
                        if (m.dictionary_mask & bit == 0) continue;
                        const pairs = moe.pairs[i] orelse allocate: {
                            const encoded = try weights.AffinePairs.encode(gpa, m.device, bank, null);
                            errdefer encoded.buffer.deinit();
                            try m.checkpoint.own(encoded.buffer, encoded.table_offset + 65536 * 4);
                            break :allocate encoded;
                        };
                        const size = pairs.table_offset + 65536 * 4;
                        if (std.c.getenv("GLM_AX_PROMPT_WIDE_DOWN") != null) {
                            const corrected = try pairs.correctedDownTable(m.device);
                            m.checkpoint.own(corrected, pairs.count * 8) catch |err| {
                                corrected.deinit();
                                return err;
                            };
                            moe.prompt_params[i] = corrected;
                            total_bytes += pairs.count * 8;
                        }
                        moe.pairs[i] = pairs;
                        total_bytes += size;
                        banks += 1;
                        largest_table = @max(largest_table, pairs.count);
                    }
                }
                std.log.info("glm_ax: exact affine tables for {d} banks, {d} extra bytes, largest table {d} pairs", .{ banks, total_bytes, largest_table });
            }
        }
        m.checkpoint.closeFiles();
        {
            const gx_src = try std.mem.concat(gpa, u8, &.{ k8i_def, fast_norm_def, ks.glm_ax });
            defer gpa.free(gx_src);
            const lib = try mtl.Library.fromSource(m.device, gx_src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            if (m.weights.packed_meta != null) {
                m.packed_expand = try mtl.Pipeline.init(m.device, lib, "gx_unpack_pairs", false);
                m.packed_expand_selected = try mtl.Pipeline.init(m.device, lib, "gx_unpack_pairs_selected", false);
            }
            var made: usize = 0;
            errdefer for (m.own[0..made]) |p| p.deinit();
            if (std.c.getenv("GLM_AX_HEAD_GEOMETRY")) |raw| {
                m.head_geometry = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                switch (m.head_geometry) {
                    1, 2, 4, 6, 8 => {},
                    else => return error.InvalidHeadGeometry,
                }
                const names = [_][:0]const u8{ "gx_fixed_heads_0_1", "gx_fixed_heads_0_2", "gx_fixed_heads_0_4", "gx_fixed_heads_1_1", "gx_fixed_heads_1_2", "gx_fixed_heads_1_4" };
                for (names, 0..) |name, j| m.head_kernels[j] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            for (own_names, 0..) |n, i| {
                m.own[i] = try mtl.Pipeline.init(m.device, lib, n, false);
                made += 1;
            }
        }
        errdefer for (m.own) |p| p.deinit();
        {
            const lib = try mtl.Library.fromSource(m.device, ks.step5_glue, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
            defer lib.deinit();
            var made: usize = 0;
            errdefer for (m.glue[0..made]) |p| p.deinit();
            for (glue_names, 0..) |n, i| {
                m.glue[i] = try mtl.Pipeline.init(m.device, lib, n, false);
                made += 1;
            }
        }
        errdefer for (m.glue) |p| p.deinit();
        m.rows = try rows.Pipelines.load(m.device);
        errdefer m.rows.deinit();
        {
            const text = try route.source(gpa, .{ .hidden = c.hidden, .experts = c.experts, .topk = c.topk, .round_logits = true });
            defer gpa.free(text);
            const lib = try mtl.Library.fromSource(m.device, text, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
            defer lib.deinit();
            if (m.owner_layout != 0)
                m.owner_selector = try mtl.Pipeline.init(m.device, lib, "gx_route_owner_records", false);
            m.route[0] = try mtl.Pipeline.init(m.device, lib, route.names[0], false);
            errdefer m.route[0].deinit();
            m.route[1] = try mtl.Pipeline.init(m.device, lib, route.names[1], false);
            errdefer m.route[1].deinit();
            m.route[2] = try mtl.Pipeline.init(m.device, lib, "gx_route_picks_only", false);
        }
        errdefer for (m.route) |p| p.deinit();
        {
            const text = try affine_mm.source(m.device, gpa, .{ .bits = 4, .group = 64, .glu = .glm_ax });
            defer gpa.free(text);
            const grouped = if (std.c.getenv("GLM_AX_PROMPT_COLUMN_GROUPS") != null)
                try std.mem.concat(gpa, u8, &.{ text, ks.glm_mm_groups, if (std.c.getenv("GLM_AX_PROMPT_PAIRED_OUTPUT_CODES") != null)
                    "\n#define GX_PAIR_OUTPUT_CODES 1\n"
                else
                    "\n#define GX_PAIR_OUTPUT_CODES 0\n", if (std.c.getenv("GLM_AX_PACK_PROMPT_OUTPUT") != null) ks.glm_ax_prompt_output else "" })
            else
                null;
            defer if (grouped) |source| gpa.free(source);
            const lib = try mtl.Library.fromSource(m.device, grouped orelse text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            if (grouped != null) {
                var pipes: mm_groups.Pipes = undefined;
                var count: usize = 0;
                errdefer for (pipes[0..count]) |p| p.deinit();
                for (mm_groups.names, 0..) |name, i| {
                    pipes[i] = try mtl.Pipeline.init(m.device, lib, name, false);
                    count += 1;
                }
                m.prompt_groups = pipes;
            }
            if (m.sioq == null and grouped != null and std.c.getenv("GLM_AX_PACK_PROMPT_OUTPUT") != null) try m.packPromptOutputs(lib);
            var made: usize = 0;
            errdefer for (m.mm[0..made]) |p| p.deinit();
            for (affine_mm.names, 0..) |n, i| {
                m.mm[i] = try mtl.Pipeline.init(m.device, lib, n, false);
                made += 1;
            }
        }
        errdefer for (m.mm) |p| p.deinit();
        {
            const text = try frags.source(m.device, gpa, ks.glm_ax_sparse);
            defer gpa.free(text);
            const fp16_pv = std.c.getenv("GLM_AX_DECODE_FP16_PV") != null;
            const tuned = if (std.c.getenv("GLM_AX_SPARSE_PARTS")) |raw| blk: {
                const parts = try std.fmt.parseInt(u8, std.mem.span(raw), 10);
                if (parts < 1 or parts > 3) return error.InvalidSparseParts;
                std.log.info("glm_ax: short-window attention with {d} BF16 probability parts and width-dependent key splits", .{parts});
                break :blk try std.fmt.allocPrint(gpa, "{s}{s}#define GLM_SPLIT_PROB_PARTS {d}\n{s}", .{ k8i_def, if (fp16_pv) "#define GLM_FP16_PV 1\n" else "", parts, text });
            } else if (fp16_pv or st.k8i) blk: {
                if (fp16_pv) std.log.info("glm_ax: decode attention 2-pass FP16 (hi+lo) PV enabled", .{});
                break :blk try std.fmt.allocPrint(gpa, "{s}{s}{s}", .{ k8i_def, if (fp16_pv) "#define GLM_FP16_PV 1\n" else "", text });
            } else null;
            defer if (tuned) |src| gpa.free(src);
            const lib = try mtl.Library.fromSource(m.device, tuned orelse text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            if (std.c.getenv("GLM_AX_PROMPT_FUSED_FP16_MLA") != null) {
                m.prompt_fused_mla = try mtl.Pipeline.init(m.device, lib, "gx_prompt_fused_fp16_mla", false);
                std.log.info("glm_ax: fused 2-pass FP16 (hi+lo) NAX prompt sparse MLA enabled", .{});
            }
            if (std.c.getenv("GLM_AX_PROMPT_SPLIT_SCORES") != null) {
                if (m.prompt_value_tiles and std.c.getenv("GLM_AX_PROMPT_VALUE_MPP") != null)
                    std.log.info("glm_ax: prompt MPP value pipeline enabled", .{});
                const causal_values = m.prompt_value_tiles and std.c.getenv("GLM_AX_PROMPT_CAUSAL_VALUES") != null;
                if (causal_values) std.log.info("glm_ax: causal prefix value pipeline enabled", .{});
                m.prompt_value_sums = !causal_values and m.prompt_value_tiles and
                    std.c.getenv("GLM_AX_PROMPT_VALUE_MPP") != null and std.c.getenv("GLM_AX_PROMPT_VALUE_SUMS") != null;
                const kernels = if (m.prompt_value_sums)
                    [2][:0]const u8{ "gx_prompt_scores", "gx_prompt_value_sums" }
                else if (causal_values)
                    [2][:0]const u8{ "gx_prompt_scores", if (std.c.getenv("GLM_AX_PROMPT_VALUE_MPP") != null) "gx_prompt_value_causal_mpp" else "gx_prompt_value_causal" }
                else if (m.prompt_value_tiles and std.c.getenv("GLM_AX_PROMPT_VALUE_MPP") != null)
                    [2][:0]const u8{ "gx_prompt_scores", "gx_prompt_value_mpp" }
                else if (m.prompt_value_tiles)
                    [2][:0]const u8{ "gx_prompt_scores", "gx_prompt_value_tiles" }
                else if (std.c.getenv("GLM_AX_PROMPT_SCORE_TRANSPOSE") != null)
                    [2][:0]const u8{ "gx_prompt_transposed_scores", "gx_prompt_transposed_values" }
                else
                    [2][:0]const u8{ "gx_prompt_scores", "gx_prompt_values" };
                if (std.c.getenv("GLM_AX_PROMPT_NEIGHBOR_KV") != null) {
                    if (!m.prompt_value_sums) return error.NeighborKVNeedsValueSums;
                    const names = [_][:0]const u8{ "gx_neighbor_map", "gx_neighbor_gather", "gx_neighbor_scores", "gx_neighbor_values" };
                    for (names, &m.neighbor) |name, *p| p.* = try mtl.Pipeline.init(m.device, lib, name, false);
                }
                for (kernels, &m.prompt_split) |name, *pipeline|
                    pipeline.* = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            m.sparse_nax = try mtl.Pipeline.init(m.device, lib, "gx_sparse_nax", false);
            errdefer m.sparse_nax.deinit();
            m.index_nax = try mtl.Pipeline.init(m.device, lib, "gx_index_nax", false);
            if (std.c.getenv("GLM_AX_PREFILL_FILTER")) |raw| {
                m.filter_from = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.filter_from < 4096 or m.filter_from > 65536) return error.InvalidIndexFilterStart;
                const names = [_][:0]const u8{ "gx_filter_sample", "gx_filter_cutoff", "gx_filter_compact", "gx_filter_rank", "gx_filter_retry_flags", "gx_filter_retry", "gx_filter_publish", "gx_filter_check" };
                for (names, &m.filter) |name, *slot| slot.* = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (std.c.getenv("GLM_AX_INDEX_HEADS") != null) {
                m.index_heads = try mtl.Pipeline.init(m.device, lib, "gx_index_heads", false);
                std.log.info("glm_ax: head-tiled decode index scores enabled", .{});
            }
            if (std.c.getenv("GLM_AX_INDEX_HEAD_TILES")) |raw| {
                const v2 = std.mem.eql(u8, std.mem.span(raw), "2");
                m.index_head_tiles_v2 = v2;
                m.index_head_tiles = try mtl.Pipeline.init(m.device, lib, if (v2) "gx_index_head_tiles_v2" else "gx_index_head_tiles", false);
                std.log.info("glm_ax: NAX 32x32 head-tile decode indexer enabled (v{d})", .{@as(u32, if (v2) 2 else 1)});
            }
            if (std.c.getenv("GLM_AX_DECODE_FILTER") != null) {
                const df_names = [_][:0]const u8{ "gx_decode_index_batch", "gx_decode_filter_sample", "gx_decode_filter_compact", "gx_decode_filter_retry" };
                for (df_names, &m.decode_filter) |name, *slot| slot.* = try mtl.Pipeline.init(m.device, lib, name, false);
                std.log.info("glm_ax: batched multi-row decode Q8 indexer + filtered top-k enabled", .{});
            }
            if (std.c.getenv("GLM_AX_VALUE_SIMDS")) |raw| {
                m.value_simds = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                const packed_probs = m.value_simds >= 10;
                const simds = if (packed_probs) m.value_simds - 10 else m.value_simds;
                if (simds != 1 and simds != 2 and simds != 4) return error.InvalidValueSimds;
                if (packed_probs) {
                    const parts = std.c.getenv("GLM_AX_SPARSE_PARTS") orelse return error.InvalidProbabilityParts;
                    if (!std.mem.eql(u8, std.mem.span(parts), "2")) return error.InvalidProbabilityParts;
                }
                const names = [_][:0]const u8{ "gx_scores_by_key", "gx_values_1", "gx_values_2", "gx_values_4", "gx_probs_by_key", "gx_probs_values_1", "gx_probs_values_2", "gx_probs_values_4" };
                const start: usize = if (packed_probs) 4 else 0;
                for (names[start..][0..4], start..) |name, j| m.score_value_kernels[j] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (std.c.getenv("GLM_AX_HEAD_BANK")) |raw| {
                m.head_bank = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.head_bank < 1 or m.head_bank > 6) return error.InvalidHeadBank;
                const names = [_][:0]const u8{ "gx_gather_selected", "gx_head_bank_1", "gx_head_bank_2", "gx_head_bank_3", "gx_head_bank_4", "gx_head_bank_5", "gx_head_bank_6" };
                for (names, 0..) |name, j| m.bank_kernels[j] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (std.c.getenv("GLM_AX_SPARSE_LOCAL")) |raw| {
                m.sparse_local = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.sparse_local < 1 or m.sparse_local > 3) return error.InvalidSparseLocal;
                const names = [_][:0]const u8{ "gx_local_split_1", "gx_local_split_2", "gx_local_split_3" };
                for (names, 0..) |name, j| m.local_splits[j] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            m.sparse_split = try mtl.Pipeline.init(m.device, lib, "gx_sparse_split", false);
            m.sparse_combine = try mtl.Pipeline.init(m.device, lib, "gx_sparse_combine", false);
            m.combine_unembed = try mtl.Pipeline.init(m.device, lib, "gx_combine_unembed", false);
        }
        errdefer m.sparse_nax.deinit();
        errdefer m.index_nax.deinit();
        {
            const text = try frags.source(m.device, gpa, ks.core_qwen_vision);
            defer gpa.free(text);
            const lib = try mtl.Library.fromSource(m.device, text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            for (&m.gemm, [_][:0]const u8{ "qwv_gemm_bf16_nt_00", "qwv_gemm_bf16_nt_01", "qwv_gemm_bf16_nt_10", "qwv_gemm_bf16_nt_11" }) |*p, name| p.* = try mtl.Pipeline.init(m.device, lib, name, false);
        }
        errdefer for (m.gemm) |p| p.deinit();
        {
            const text = try std.mem.concat(gpa, u8, &.{ ks.core_row_projection, ks.glm_ax_moe, ks.glm_ax_split_k });
            defer gpa.free(text);
            const lib = try mtl.Library.fromSource(m.device, text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            if (std.c.getenv("GLM_AX_VERIFY_MAX") != null) {
                for ([_][:0]const u8{ "gx_verify_max_blocks", "gx_verify_max_rows" }, 0..) |name, i|
                    m.verify_max[i] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (std.c.getenv("GLM_AX_GPU_SAMPLE") != null) {
                const slib = try mtl.Library.fromSource(m.device, ks.nemotron_sample, mtl.CompileOptions.mlx());
                defer slib.deinit();
                m.sample_full = try mtl.Pipeline.init(m.device, slib, "tf_sample_full", false);
                std.log.info("glm_ax: GPU sampled verifier (tf_sample_full) enabled", .{});
            }
            if (m.device_draft != 0) {
                for ([_][:0]const u8{ "gx_draft_blocks", "gx_draft_pick" }, 0..) |name, j|
                    m.draft_pipelines[j] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (m.owner_layout != 0)
                m.owner_projection = try mtl.Pipeline.init(m.device, lib, "gx_recorded_dictionary", false);
            if (std.c.getenv("GLM_AX_DICT_TILES")) |raw| {
                const digits = std.mem.span(raw);
                if (m.dictionary_mask != 3 or digits.len != m.dict_tiles.len) return error.InvalidDictionaryTiles;
                for (digits, &m.dict_tiles) |digit, *tile| {
                    if (digit < '0' or digit > '9') return error.InvalidDictionaryTiles;
                    tile.* = digit - '0';
                }
                inline for (.{ "n", "w" }, 0..) |width, wi| {
                    inline for (.{ 6144, 2048 }, 0..) |k, ki| {
                        inline for (.{ 1, 2, 4 }, 0..) |cols, ci| {
                            const use_w8 = wi == 1 and cols == 2 and std.c.getenv("GLM_AX_WIDE_CAP8") != null;
                            const name: [:0]const u8 = if (use_w8)
                                std.fmt.comptimePrint("gx_dict_w8_2_{d}", .{k})
                            else
                                std.fmt.comptimePrint("gx_dict_{s}_{d}_{d}", .{ width, cols, k });
                            m.dict_pipelines[wi * 6 + ki * 3 + ci] = try mtl.Pipeline.init(m.device, lib, name, false);
                        }
                    }
                }
            }
            if (m.dictionary_mask != 0)
                m.dictionary_kernel = try mtl.Pipeline.init(m.device, lib, "gx_indexed_dictionary", false);
            if (std.c.getenv("GLM_AX_PAIR_TABLES") != null) {
                const names = [_][:0]const u8{ "gx_pairs_direct", "gx_pairs_dictionary" };
                for (names, 0..) |name, j| m.pair_tables[j] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (std.c.getenv("GLM_AX_UNPACK_MASK")) |raw| {
                m.unpack_mask = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.unpack_mask == 0 or m.unpack_mask > 7) return error.InvalidUnpackMask;
                if (std.c.getenv("GLM_AX_UNPACK_ROWS")) |width_text| {
                    m.unpack_rows = try std.fmt.parseInt(usize, std.mem.span(width_text), 10);
                    if (m.unpack_rows < 2 or m.unpack_rows > 4) return error.InvalidUnpackRows;
                }
                const mode = try std.fmt.parseInt(u8, std.mem.span(std.c.getenv("GLM_AX_UNPACK_METHOD") orelse return error.InvalidUnpackMethod), 10);
                if (mode != 1 and mode != 2) return error.InvalidUnpackMethod;
                const prefix = if (mode == 1) "#define TF_GLM_UNPACK 1\n" else "#define TF_GLM_UNPACK 2\n";
                const alt = try std.mem.concat(gpa, u8, &.{ prefix, text });
                defer gpa.free(alt);
                const library = try mtl.Library.fromSource(m.device, alt, mtl.CompileOptions.mlx());
                defer library.deinit();
                const names = [_][:0]const u8{ "gx_indexed_members", "gx_dp_2048_2_2_0", "gx_dp_2048_2_2_1", "gx_dp_6144_2_2_0", "gx_dp_6144_2_2_1", "gx_op_2_2_0", "gx_op_2_4_1" };
                for (names, 0..) |name, j| m.unpack_kernels[j] = try mtl.Pipeline.init(m.device, library, name, false);
            }
            if (std.c.getenv("GLM_AX_SHORT_ROUTER")) |raw| {
                m.short_router = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.short_router < 1 or m.short_router > 3) return error.InvalidShortRouter;
                const names = [_][:0]const u8{ "gx_short_router_1", "gx_short_router_2", "gx_short_router_3" };
                for (names, 0..) |name, j| m.router_kernels[j] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (std.c.getenv("GLM_AX_WINDOW_PLAN")) |raw| {
                m.window_plan = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.window_plan < 1 or m.window_plan > 6) return error.InvalidWindowPlan;
                inline for (.{ 2048, 6144, 16384 }, 0..) |k, i| {
                    inline for (.{ 1, 2, 4 }, 0..) |cols, j| {
                        const name = std.fmt.comptimePrint("gx_window_{d}_{d}", .{ k, cols });
                        m.window_kernels[3 * i + j] = try mtl.Pipeline.init(m.device, lib, name, false);
                    }
                }
            }
            if (std.c.getenv("GLM_AX_VERIFY_REUSE")) |raw| {
                const option = std.mem.span(raw);
                const dense = std.mem.eql(u8, option, "dense") or std.mem.eql(u8, option, "both");
                const output = std.mem.eql(u8, option, "output") or std.mem.eql(u8, option, "both");
                if (!dense and !output) return error.InvalidVerifyReuse;
                inline for (.{ 2048, 6144, 16384 }, 0..) |k, j| {
                    if (if (k == 16384) output else dense) {
                        const name = std.fmt.comptimePrint("gx_verify_wide_{d}", .{k});
                        m.verify_wide[j] = try mtl.Pipeline.init(m.device, lib, name, false);
                    }
                }
            }
            if (std.c.getenv("GLM_AX_DENSE_PLAN")) |raw| {
                m.dense_plan = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.dense_plan < 1 or m.dense_plan > 9) return error.InvalidDensePlan;
            }
            if (m.dense_plan != 0 or m.dense_by_shape) {
                inline for (.{ 2048, 6144 }, 0..) |k, ki| {
                    inline for (.{ "1_1_0", "1_2_0", "1_4_0", "2_1_0", "2_2_0", "2_4_0", "2_1_1", "2_2_1", "2_4_1" }, 0..) |suffix, index| {
                        const name = std.fmt.comptimePrint("gx_dp_{d}_{s}", .{ k, suffix });
                        m.dense_plans[ki * 9 + index] = try mtl.Pipeline.init(m.device, lib, name, false);
                    }
                }
            }
            if (std.c.getenv("GLM_AX_OUTPUT_PLAN")) |raw| {
                m.output_plan = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.output_plan < 1 or m.output_plan > 10) return error.InvalidOutputPlan;
                const names = [_][:0]const u8{ "gx_op_1_1_0", "gx_op_1_2_0", "gx_op_1_4_0", "gx_op_2_1_0", "gx_op_2_2_0", "gx_op_2_4_0", "gx_op_2_1_1", "gx_op_2_2_1", "gx_op_2_4_1" };
                for (names, 0..) |name, j| m.plan_kernels[j] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (m.sioq == null) if (std.c.getenv("GLM_AX_OUTPUT_COLUMNS")) |raw| {
                m.output_columns = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.output_columns != 1 and m.output_columns != 2 and m.output_columns != 4) return error.InvalidOutputTile;
                try m.packOutputTiles(lib);
            };
            if (std.c.getenv("GLM_AX_THREE_ROWS") != null) {
                m.three_row_tile = try mtl.Pipeline.init(m.device, lib, "gx_dense_three_rows", false);
                std.log.info("glm_ax: three-row dense verifier reads each weight tile once", .{});
            }
            if (std.c.getenv("GLM_AX_COMPACT_EXPERT")) |raw| {
                m.compact_geometry = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.compact_geometry != 1 and m.compact_geometry != 2 and m.compact_geometry != 4) return error.InvalidExpertGeometry;
                const names = [_][:0]const u8{ "gx_compact_gate_1", "gx_compact_down_1", "gx_compact_gate_2", "gx_compact_down_2", "gx_compact_gate_4", "gx_compact_down_4" };
                for (names, 0..) |name, i| m.compact_pipelines[i] = try mtl.Pipeline.init(m.device, lib, name, false);
                std.log.info("glm_ax: compact expert list, {d} columns per SIMD group", .{m.compact_geometry});
            }
            if (std.c.getenv("GLM_AX_FIXED_EXPERT")) |raw| {
                m.fixed_geometry = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.fixed_geometry != 1 and m.fixed_geometry != 2 and m.fixed_geometry != 4) return error.InvalidExpertGeometry;
                const names = [_][:0]const u8{ "gx_fixed_gate_1", "gx_fixed_down_1", "gx_fixed_gate_2", "gx_fixed_down_2", "gx_fixed_gate_4", "gx_fixed_down_4" };
                for (names, 0..) |name, i| m.fixed_pipelines[i] = try mtl.Pipeline.init(m.device, lib, name, false);
                std.log.info("glm_ax: model-specific expert projection, {d} columns per SIMD group", .{m.fixed_geometry});
            }
            if (std.c.getenv("GLM_AX_PAIR_COLUMNS")) |raw| {
                m.pair_columns = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.pair_columns != 1 and m.pair_columns != 2 and m.pair_columns != 4) return error.InvalidPairColumns;
                const names = [_][:0]const u8{ "gx_pair_members_1", "gx_pair_members_2", "gx_pair_members_4" };
                for (names, 0..) |name, i| m.pair_kernels[i] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (std.c.getenv("GLM_AX_PAIR_DICT") != null or std.c.getenv("GLM_AX_SINGLE_DICT") != null) {
                m.pair_dict[0] = try mtl.Pipeline.init(m.device, lib, "gx_pair_dict_n_2", false);
                if (std.c.getenv("GLM_AX_PAIR_DICT") != null) {
                    m.pair_dict[1] = try mtl.Pipeline.init(m.device, lib, "gx_pair_dict_w_2", false);
                    std.log.info("glm_ax: fused dictionary decode gate+up+SwiGLU enabled (all widths)", .{});
                } else {
                    std.log.info("glm_ax: 1-row fused dictionary decode gate+up+SwiGLU enabled", .{});
                }
            }
            if (std.c.getenv("GLM_AX_WIDE_MEMBERS")) |raw| {
                m.wide_members = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.wide_members < 1 or m.wide_members > 4) return error.InvalidExpertMembers;
                if (m.dictionary_mask != 0 and m.wide_members == 3) {
                    const wd_name: [:0]const u8 = if (std.c.getenv("GLM_AX_WIDE_CAP8") != null) "gx_wide_dictionary_8" else "gx_wide_dictionary_3";
                    m.wide_dictionary = try mtl.Pipeline.init(m.device, lib, wd_name, false);
                }
                const names = [_][:0]const u8{ "gx_wide_members_1", "gx_wide_members_2", "gx_wide_members_3", "gx_wide_members_4" };
                for (names, 0..) |name, i| m.wide_kernels[i] = try mtl.Pipeline.init(m.device, lib, name, false);
            }
            if (std.c.getenv("GLM_AX_EXPERT_MEMBERS")) |raw| {
                m.member_mode = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.member_mode == 0 or m.member_mode > 3) return error.InvalidExpertMembers;
                m.member_pipeline = try mtl.Pipeline.init(m.device, lib, "gx_indexed_members", false);
                if (std.c.getenv("GLM_AX_PREPARE_EXPERT")) |mask| {
                    m.prepared_mask = try std.fmt.parseInt(usize, std.mem.span(mask), 10);
                    if (m.prepared_mask == 0 or m.prepared_mask > 3) return error.InvalidPreparedMask;
                    const names = [_][:0]const u8{ "gx_prepare_expert_input", "gx_indexed_prepared" };
                    for (names, 0..) |name, j| m.prepared_kernels[j] = try mtl.Pipeline.init(m.device, lib, name, false);
                }
                if (std.c.getenv("GLM_AX_OWNER_PARTS")) |method| {
                    m.owner_parts = try std.fmt.parseInt(usize, std.mem.span(method), 10);
                    if (m.owner_parts < 1 or m.owner_parts > 9) return error.InvalidOwnerParts;
                    const names = [_][:0]const u8{ "gx_owner_1_1", "gx_owner_2_4", "gx_owner_1_2", "gx_owner_3_4", "gx_owner_2_2" };
                    for (names, 0..) |name, i| m.owner_part_kernels[i] = try mtl.Pipeline.init(m.device, lib, name, false);
                }
                if (std.c.getenv("GLM_AX_OWNER_CAP")) |cap| {
                    m.owner_cap = try std.fmt.parseInt(usize, std.mem.span(cap), 10);
                    if (m.owner_cap != 2 and m.owner_cap != 3) return error.InvalidOwnerCap;
                    const names = [_][:0]const u8{ "gx_indexed_cap_two", "gx_indexed_cap_three" };
                    for (names, 0..) |name, j| m.capped_members[j] = try mtl.Pipeline.init(m.device, lib, name, false);
                }
                std.log.info("glm_ax: share expert weights across matching slots, mask {d}", .{m.member_mode});
            }
            if (std.c.getenv("GLM_AX_EXPERT_STRIPE")) |raw| {
                m.expert_stripe = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (m.expert_stripe != 1 and m.expert_stripe != 8 and m.expert_stripe != 32 and m.expert_stripe != 128) return error.InvalidExpertStripe;
                const names = [_][:0]const u8{ "gx_expert_stripe_1", "gx_expert_stripe_8", "gx_expert_stripe_32", "gx_expert_stripe_128" };
                for (names, 0..) |name, i| m.stripe_pipelines[i] = try mtl.Pipeline.init(m.device, lib, name, false);
                std.log.info("glm_ax: interleaved routed expert slots, {d} column groups per stripe", .{m.expert_stripe});
            }
            if (std.c.getenv("GLM_AX_SPLIT_K") != null) {
                const names = [_][:0]const u8{ "gx_split_query_two", "gx_split_query_one", "gx_split_output" };
                for (names, 0..) |name, j| m.split_k[j] = try mtl.Pipeline.init(m.device, lib, name, false);
                std.log.info("glm_ax: split-K query at two through four rows, attention output at three", .{});
            }
            if (std.c.getenv("GLM_AX_TILE_COLUMNS")) |raw| {
                const cols = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
                if (cols != 2 and cols != 4 and cols != 8) return error.InvalidExpertTile;
                m.dense_tile = try mtl.Pipeline.init(m.device, lib, "gx_dense_r2_s4", false);
                m.expert_columns = cols;
                if (cols != 4) m.expert_tile = try mtl.Pipeline.init(m.device, lib, if (cols == 2) "gx_indexed_r2_s4" else "gx_indexed_r8_s2", false);
                std.log.info("glm_ax: verifier dense tile 2 columns/4 simdgroups, expert tile {d} columns/simdgroup", .{cols});
            }
            m.moe_rows[0] = try mtl.Pipeline.init(m.device, lib, "gx_moe_gu_rows", false);
            errdefer m.moe_rows[0].deinit();
            for (m.moe_rows[1..], [_][:0]const u8{ "gx_moe_down_rows", "gx_moe_gu_set", "gx_moe_down_set" }) |*p, name| p.* = try mtl.Pipeline.init(m.device, lib, name, false);
        }
        errdefer for (m.moe_rows) |p| p.deinit();
        if (std.c.getenv("GLM_AX_DSPARK") != null or std.c.getenv("GLM_AX_DFLASH2") != null) {
            const dflash2 = @import("dflash2.zig");
            const lib = try mtl.Library.fromSource(m.device, ks.glm_ax_dflash2, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
            defer lib.deinit();
            var made: usize = 0;
            errdefer for (m.df[0..made]) |p| p.deinit();
            for (dflash2.names, 0..) |n, i| {
                m.df[i] = try mtl.Pipeline.init(m.device, lib, n, false);
                made += 1;
            }
            m.df_loaded = true;
        }
        errdefer if (m.df_loaded) {
            for (m.df) |pipeline| pipeline.deinit();
        };
        m.inv = try m.device.buffer(c.rope / 2 * 4, mtl.ResourceOptions.shared);
        for (m.inv.slice(f32, c.rope / 2), 0..) |*v, i| {
            v.* = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(c.rope))));
        }
        if (m.norm_tile != 0 or m.index_scan != 0 or m.output_plan != 0 or m.short_router != 0)
            std.log.info("glm_ax: short verifier norm threads={d}, index scan={d}, output plan={d}, router={d}", .{ m.norm_tile, m.index_scan, m.output_plan, m.short_router });
        m.load_seconds = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
        return m;
    }

    pub fn pipe(m: *const Model, g: Glue) mtl.Pipeline {
        return m.glue[@backingInt(g)];
    }

    pub fn kernel(m: *const Model, g: Own) mtl.Pipeline {
        return m.own[@backingInt(g)];
    }

    fn freeOutputTiles(m: *Model) void {
        var tiles = m.static_linears.valueIterator();
        while (tiles.next()) |tile| tile.deinit();
        m.static_linears.deinit(m.gpa);
        for (m.output_tiles) |entry| if (entry) |buffer| buffer.deinit();
        for (m.prompt_output_tiles) |entry| if (entry) |buffer| buffer.deinit();
        for (m.shared_pipes) |entry| if (entry) |pipeline| pipeline.deinit();
        if (m.prompt_linear_pack) |pipeline| pipeline.deinit();
        if (m.prompt_output_pipe) |pipeline| pipeline.deinit();
        for (m.verify_frag) |entry| if (entry) |pipeline| pipeline.deinit();
        if (m.prompt_head_sums) |pipeline| pipeline.deinit();
        if (m.prompt_dictionary_glu) |pipeline| pipeline.deinit();
        if (m.prompt_dictionary_down) |pipeline| pipeline.deinit();
        for (m.prompt_seg128) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.prompt_seg64) |entry| if (entry) |pipeline| pipeline.deinit();
        if (m.prompt_heads_group) |pipeline| pipeline.deinit();
        for (m.prompt_scheduled) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        for (m.head_kernels) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.score_value_kernels) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.bank_kernels) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.local_splits) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.router_kernels) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.pair_tables) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.unpack_kernels) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.window_kernels) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.verify_wide) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.dense_plans) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.plan_kernels) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.output_kernels) |entry| if (entry) |pipeline| pipeline.deinit();
    }

    pub fn cachedLinear(m: *const Model, w: rows.Weights) ?mtl.Buffer {
        if (m.static_linears.count() == 0 or w.bits != 4 or w.group != 64) return null;
        return m.static_linears.get(linearKey(w));
    }

    fn packLinear(m: *Model, pack: mtl.Pipeline, w: rows.Weights) !mtl.Buffer {
        const bytes = w.n * w.k / 4096 * 640 * @sizeOf(u32);
        const buf = try m.device.buffer(bytes, mtl.ResourceOptions.private);
        errdefer buf.deinit();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pack);
        e.setBuffer(w.w, w.w_off, 0);
        e.setBuffer(w.scales, w.s_off, 1);
        e.setBuffer(w.biases, w.b_off, 2);
        e.setBuffer(buf, 0, 3);
        e.setValue(@as(u32, @intCast(w.k)), 4);
        e.dispatchThreads(mtl.Size.of(w.n * w.k / 8, 1, 1), mtl.Size.of(256, 1, 1));
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.OutputPackFailed;
        m.prompt_output_bytes += bytes;
        return buf;
    }

    fn cacheLinear(m: *Model, pack: mtl.Pipeline, w: rows.Weights) !void {
        if (w.bits != 4 or w.group != 64 or w.n % 64 != 0 or w.k % 64 != 0 or w.n > 32768 or w.k > 16384) return;
        const key = linearKey(w);
        if (m.static_linears.contains(key)) return;
        try m.static_linears.ensureUnusedCapacity(m.gpa, 1);
        m.static_linears.putAssumeCapacity(key, try m.packLinear(pack, w));
    }

    fn packPromptOutputs(m: *Model, lib: mtl.Library) !void {
        const fragment_output = std.c.getenv("GLM_AX_PROMPT_FRAGMENT_OUTPUT") != null;
        if (m.verify_frag_parts != 0) {
            m.verify_frag[0] = try mtl.Pipeline.init(m.device, lib, "gx_verify_frag_parts", false);
            m.verify_frag[1] = try mtl.Pipeline.init(m.device, lib, "gx_verify_frag_merge", false);
        }
        const pack = try mtl.Pipeline.init(m.device, lib, if (fragment_output) "gx_pack_fragq" else "gx_pack_prompt_output", false);
        defer pack.deinit();
        if (std.c.getenv("GLM_AX_PROMPT_STREAM_LINEARS") != null) {
            if (!fragment_output) return error.InvalidOutputShape;
            m.prompt_linear_pack = try mtl.Pipeline.init(m.device, lib, "gx_pack_fragq", false);
        }
        if (std.c.getenv("GLM_AX_PROMPT_EXPERT_TILES") != null) {
            const resident = std.c.getenv("GLM_AX_PROMPT_EXPERT_RESIDENCY") != null;
            const shuffle = std.c.getenv("GLM_AX_PROMPT_SHUFFLE_GLU") != null;
            const names = [3][:0]const u8{
                if (shuffle) "gx_shuffle_route_tiles" else "gx_prompt_route_tiles",
                if (shuffle) "gx_half_shuffle_glu" else if (resident) "gx_scheduled_glu_resident_64" else "gx_scheduled_glu_64",
                if (resident) "gx_scheduled_down_resident_64" else "gx_scheduled_down_64",
            };
            for (names, 0..) |name, i| m.prompt_scheduled[i] = try mtl.Pipeline.init(m.device, lib, name, false);
        }
        if (std.c.getenv("GLM_AX_PROMPT_HEAD_GROUPS") != null)
            m.prompt_heads_group = try mtl.Pipeline.init(m.device, lib, "gx_prompt_heads_group4", false);
        if (std.c.getenv("GLM_AX_PROMPT_HEAD_SUMS") != null)
            m.prompt_head_sums = try mtl.Pipeline.init(m.device, lib, "gx_prompt_heads_output_sums", false);
        if (std.c.getenv("GLM_AX_PROMPT_DICT_DOWN") != null) {
            const wide = std.c.getenv("GLM_AX_PROMPT_WIDE_DOWN") != null;
            if (wide and std.c.getenv("GLM_AX_PROMPT_SHUFFLE_GLU") == null) return error.InvalidOutputShape;
            if (wide and std.c.getenv("GLM_AX_PROMPT_DICT_GLU") != null)
                m.prompt_dictionary_glu = try mtl.Pipeline.init(m.device, lib, "gx_half_shuffle_glu_pairs", false);
            m.prompt_dictionary_down = try mtl.Pipeline.init(m.device, lib, if (wide) "gx_wide_down_pairs" else "gx_scheduled_down_pairs", false);
        }
        if (std.c.getenv("GLM_AX_PROMPT_SEG128")) |raw| {
            const v = std.mem.span(raw);
            m.prompt_seg_mode = if (std.mem.eql(u8, v, "64")) 2 else if (std.mem.eql(u8, v, "128")) 3 else 1;
            const seg128_names = [4][:0]const u8{
                "gx_moe_seg128_glu",  "gx_moe_seg128_glu_pairs",
                "gx_moe_seg128_down", "gx_moe_seg128_down_pairs",
            };
            const seg64_names = [4][:0]const u8{
                "gx_moe_seg64_glu",  "gx_moe_seg64_glu_pairs",
                "gx_moe_seg64_down", "gx_moe_seg64_down_pairs",
            };
            for (seg128_names, 0..) |name, idx| m.prompt_seg128[idx] = try mtl.Pipeline.init(m.device, lib, name, false);
            for (seg64_names, 0..) |name, idx| m.prompt_seg64[idx] = try mtl.Pipeline.init(m.device, lib, name, false);
            std.log.info("glm_ax: TG-shared NAX MoE FFN enabled (mode={s})", .{v});
        }
        if (std.c.getenv("GLM_AX_PROMPT_STREAM_SHARED") != null) {
            const shared_names = [3][:0]const u8{ "gx_shared_gate_up", "gx_shared_down", "gx_pack_expert_weights" };
            for (shared_names, 0..) |name, index| m.shared_pipes[index] = try mtl.Pipeline.init(m.device, lib, name, false);
        }
        m.prompt_output_pipe = try mtl.Pipeline.init(m.device, lib, if (fragment_output) "gx_frag_output" else "gx_prompt_packed_output", false);
        if (m.weights.main > m.prompt_output_tiles.len) return error.InvalidOutputShape;
        const cache_shared = std.c.getenv("GLM_AX_STATIC_PROMPT_LINEARS") != null and m.shared_pipes[2] != null and std.c.getenv("GLM_AX_NO_STATIC_SHARED") == null;
        var shared_cached_bytes: usize = 0;
        for (m.weights.layers[0..m.weights.main], 0..) |*l, i| {
            const w = l.attn.o;
            if (w.n != 6144 or w.k != 16384 or w.bits != 4 or w.group != 64) return error.InvalidOutputShape;
            m.prompt_output_tiles[i] = try m.packLinear(pack, w);
            if (std.c.getenv("GLM_AX_STATIC_PROMPT_LINEARS") != null) {
                try m.cacheLinear(pack, l.attn.x);
                try m.cacheLinear(pack, l.attn.q_b);
                if (l.attn.indexer) |ix| try m.cacheLinear(pack, ix.wq_b);
                if (l.ffn == .dense or m.static_verify) {
                    const mlp = if (l.ffn == .dense) l.ffn.dense else l.ffn.moe.shared;
                    try m.cacheLinear(pack, mlp.gate_up);
                    try m.cacheLinear(pack, mlp.down);
                }
            }
            if (cache_shared and l.ffn == .moe) {
                const moe = &l.ffn.moe;
                inline for (.{ .{ moe.shared.gate_up, true, 0 }, .{ moe.shared.down, false, 1 } }) |entry| {
                    const sw = entry[0];
                    const glu = entry[1];
                    const slot = entry[2];
                    const bytes = sw.n * sw.k / 4096 * 576 * @sizeOf(u32);
                    const buf = try m.device.buffer(bytes, mtl.ResourceOptions.private);
                    errdefer buf.deinit();
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    const cb = m.queue.commandBuffer();
                    const e = cb.compute(.serial);
                    const half_n = sw.n / @as(usize, if (glu) 2 else 1);
                    const split = if (glu) half_n * sw.k else 0;
                    e.setPipeline(m.shared_pipes[2].?);
                    e.setBuffer(sw.w, sw.w_off, 0);
                    e.setBuffer(sw.scales, sw.s_off, 1);
                    e.setBuffer(sw.biases, sw.b_off, 2);
                    e.setBuffer(sw.w, sw.w_off + split / 2, 3);
                    e.setBuffer(sw.scales, sw.s_off + split / 64 * 2, 4);
                    e.setBuffer(sw.biases, sw.b_off + split / 64 * 2, 5);
                    e.setBuffer(buf, 0, 6);
                    e.setValue([2]u32{ @intCast(sw.k), @intFromBool(glu) }, 7);
                    e.dispatchThreads(mtl.Size.of(sw.n * sw.k / 8, 1, 1), mtl.Size.of(256, 1, 1));
                    e.end();
                    cb.commit();
                    cb.wait();
                    if (cb.failure() != null) return error.OutputPackFailed;
                    try m.checkpoint.own(buf, bytes);
                    moe.shared_packed[slot] = buf;
                    shared_cached_bytes += bytes;
                }
            }
        }
        std.log.info("glm_ax: packed {d} immutable prompt output weight bytes", .{m.prompt_output_bytes});
        if (m.static_linears.count() != 0) std.log.info("glm_ax: cached {d} immutable affine projectors", .{m.static_linears.count()});
        if (shared_cached_bytes != 0) std.log.info("glm_ax: cached {d} immutable packed shared-expert bytes", .{shared_cached_bytes});
    }

    fn packOutputTiles(m: *Model, lib: mtl.Library) !void {
        if (m.weights.main > m.output_tiles.len) return error.InvalidOutputShape;
        const pack = try mtl.Pipeline.init(m.device, lib, "gx_pack_output", false);
        defer pack.deinit();
        const names = [_][:0]const u8{ "gx_ot_2_1", "gx_ot_2_2", "gx_ot_2_4", "gx_ot_3_1", "gx_ot_3_2", "gx_ot_3_4", "gx_ot_4_1", "gx_ot_4_2", "gx_ot_4_4" };
        for (names, 0..) |name, j| m.output_kernels[j] = try mtl.Pipeline.init(m.device, lib, name, false);
        for (m.weights.layers[0..m.weights.main], 0..) |layer, i| {
            const w = layer.attn.o;
            if (w.k != 16384 or w.n != 6144 or w.bits != 4 or w.group != 64) return error.InvalidOutputShape;
            const buf = try m.device.buffer(w.n * w.k / 64 * 36, mtl.ResourceOptions.private);
            m.output_tiles[i] = buf;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = m.queue.commandBuffer();
            const e = cb.compute(.concurrent);
            e.setPipeline(pack);
            e.setBuffer(w.w, w.w_off, 0);
            e.setBuffer(w.scales, w.s_off, 1);
            e.setBuffer(w.biases, w.b_off, 2);
            e.setBuffer(buf, 0, 3);
            e.dispatchThreads(mtl.Size.of(w.n * w.k / 8, 1, 1), mtl.Size.of(256, 1, 1));
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.OutputPackFailed;
        }
    }

    /// The drafter's layers, in its features' order: each one's tap slot.
    pub fn setTaps(m: *Model, taps: []const u32) !void {
        if (taps.len > 8) return error.TooManyTaps;
        m.tap_at = @splat(-1);
        for (taps, 0..) |l, i| {
            if (l >= m.weights.main) return error.TapPastTheStack;
            m.tap_at[l] = @intCast(i);
        }
        m.taps = @intCast(taps.len);
    }

    pub fn deinit(m: *Model) void {
        for (m.verify_max) |opt| if (opt) |p| p.deinit();
        if (m.sample_full) |p| p.deinit();
        for (m.draft_pipelines) |opt| if (opt) |p| p.deinit();
        if (m.packed_expand) |p| p.deinit();
        if (m.packed_expand_selected) |p| p.deinit();
        if (m.owner_selector) |pipeline| pipeline.deinit();
        if (m.owner_projection) |pipeline| pipeline.deinit();
        if (m.wide_dictionary) |pipeline| pipeline.deinit();
        for (m.dict_pipelines) |entry| if (entry) |pipeline| pipeline.deinit();
        if (m.dictionary_kernel) |pipeline| pipeline.deinit();
        m.freeOutputTiles();
        if (m.df_loaded) {
            for (m.df) |pipeline| pipeline.deinit();
        }
        m.inv.deinit();
        for (m.prompt_split) |maybe| {
            if (maybe) |pipeline| pipeline.deinit();
        }
        if (m.prompt_fused_mla) |pipeline| pipeline.deinit();
        for (m.neighbor) |entry| if (entry) |p| p.deinit();
        for (m.filter) |slot| if (slot) |entry| entry.deinit();
        m.sparse_nax.deinit();
        m.index_nax.deinit();
        if (m.index_heads) |pipeline| pipeline.deinit();
        if (m.index_head_tiles) |pipeline| pipeline.deinit();
        for (m.decode_filter) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.split_k) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        if (m.three_row_tile) |pipeline| pipeline.deinit();
        if (m.dense_tile) |pipeline| pipeline.deinit();
        for (m.compact_pipelines) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        for (m.fixed_pipelines) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        for (m.prepared_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        for (m.pair_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        for (m.pair_dict) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        for (m.wide_kernels) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        for (m.owner_part_kernels) |entry| if (entry) |pipeline| pipeline.deinit();
        for (m.capped_members) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        if (m.member_pipeline) |pipeline| pipeline.deinit();
        for (m.stripe_pipelines) |entry| {
            if (entry) |pipeline| pipeline.deinit();
        }
        if (m.expert_tile) |pipeline| pipeline.deinit();
        m.sparse_split.deinit();
        m.sparse_combine.deinit();
        m.combine_unembed.deinit();
        for (m.gemm) |p| p.deinit();
        for (m.moe_rows) |p| p.deinit();
        if (m.prompt_groups) |pipes| {
            for (pipes) |p| p.deinit();
        }
        for (m.mm) |p| p.deinit();
        for (m.route) |p| p.deinit();
        m.rows.deinit();
        for (m.glue) |p| p.deinit();
        for (m.own) |p| p.deinit();
        m.weights.deinit(m.gpa);
        if (m.sioq) |*sq| sq.deinit();
        m.checkpoint.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }
};
