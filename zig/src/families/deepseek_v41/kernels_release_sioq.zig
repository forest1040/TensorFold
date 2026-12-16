//! Launches of the SiOQ v0.9.3 CPT-I8 CurveTQ + DynaMoE Hot MXFP4 expert kernels (dsv41_sioq_cpt.cu, sm_121a).
const std = @import("std");
const cuda = @import("cuda");

pub const HotExpertPtrs = extern struct {
    w1p: u64 = 0,
    w1s: u64 = 0,
    w3p: u64 = 0,
    w3s: u64 = 0,
    w2p: u64 = 0,
    w2s: u64 = 0,
};

pub const CptUp = extern struct {
    w1: u64,
    s1: u64,
    w3: u64,
    s3: u64,
    x: u64,
    wts: u64,
    pair_tok: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    hot_table: u64 = 0,
    act_out: u64,
    per_expert_data_w1: u64,
    per_expert_data_w3: u64,
    per_expert_scale_w1: u32,
    per_expert_scale_w3: u32,
    hidden: u32,
    inter: u32,
    nslots: u32,
    topk: u32,
    rate_q4_w1: u32,
    rate_q4_w3: u32,
    state_bits_w1: u32,
    state_bits_w3: u32,
    cb_w1: u32,
    cb_w3: u32,
    limit: f32,
    scale_modes_packed: u32 = 0,
    hq_codes: u64 = 0,
    hq_scales: u64 = 0,
};

pub const CptDown = extern struct {
    w2: u64,
    s2: u64,
    act: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    hot_table: u64 = 0,
    part: u64,
    per_expert_data: u64,
    per_expert_scale: u32,
    hidden: u32,
    inter: u32,
    nslots: u32,
    rate_q4: u32,
    state_bits: u32,
    cb: u32,
    scale_mode: u32 = 0,
};

pub const HotGateUp = extern struct {
    x: u64,
    x_ld: i64,
    xs: u64,
    xs_ld: i64,
    hot_table: u64,
    wts: u64,
    pair_tok: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    codes: u64,
    scales: u64,
    n: c_int,
    k: c_int,
    topk: c_int,
    nslots: c_int,
};

pub const HotDown = extern struct {
    x: u64,
    xs: u64,
    hot_table: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    part: u64,
    n: c_int,
    k: c_int,
    nslots: c_int,
    pad0: c_int = 0,
};

pub const Tally = extern struct {
    offs: u64,
    active: u64,
    nactive: u64,
    tally: u64,
    layer: u32,
    nslots: u32,
};

comptime {
    std.debug.assert(@sizeOf(HotExpertPtrs) == 48);
    std.debug.assert(@sizeOf(CptUp) == 184);
    std.debug.assert(@sizeOf(CptDown) == 104);
    std.debug.assert(@sizeOf(HotGateUp) == 112);
    std.debug.assert(@sizeOf(HotDown) == 72);
    std.debug.assert(@sizeOf(Tally) == 40);
}

pub const Functions = struct {
    cpt_gateup: cuda.Function,
    cpt_down: cuda.Function,
    cpt_gateup_fp8: cuda.Function,
    cpt_down_fp8: cuda.Function,
    cpt_gateup_dec: cuda.Function,
    cpt_gateup_dec1: cuda.Function,
    cpt_down_dec: cuda.Function,
    hot_gateup: cuda.Function,
    hot_down: cuda.Function,
    tally: cuda.Function,

    pub fn resolve(m: cuda.Module) !Functions {
        return .{
            .cpt_gateup = try m.function("tf_dsv41_sioq_cpt_gateup"),
            .cpt_down = try m.function("tf_dsv41_sioq_cpt_down"),
            .cpt_gateup_fp8 = try m.function("tf_dsv41_sioq_cpt_gateup_fp8"),
            .cpt_down_fp8 = try m.function("tf_dsv41_sioq_cpt_down_fp8"),
            .cpt_gateup_dec = try m.function("tf_dsv41_sioq_cpt_gateup_dec"),
            .cpt_gateup_dec1 = try m.function("tf_dsv41_sioq_cpt_gateup_dec1"),
            .cpt_down_dec = try m.function("tf_dsv41_sioq_cpt_down_dec"),
            .hot_gateup = try m.function("tf_dsv41_sioq_hot_gateup"),
            .hot_down = try m.function("tf_dsv41_sioq_hot_down"),
            .tally = try m.function("tf_dsv41_sioq_tally"),
        };
    }
};

pub const Ops = struct {
    f: *const Functions,
    s: cuda.Stream,

    pub fn cptGateUp(o: Ops, p: CptUp, max_active: u32, n_rows: u32) !void {
        if (p.hidden == 0 or p.inter == 0 or (p.hidden & 127) != 0 or (p.inter & 127) != 0) return error.Shape;
        if (max_active == 0) return;
        var args: cuda.Args = .{};
        args.add(p);
        if (n_rows <= 1) {
            try cuda.launch.launch(o.f.cpt_gateup_dec1, .{
                .grid = .{ .x = p.inter / 32, .y = max_active },
                .block = .{ .x = 128 },
            }, o.s, &args);
        } else if (n_rows <= 16) {
            try cuda.launch.launch(o.f.cpt_gateup_dec, .{
                .grid = .{ .x = p.inter / 32, .y = max_active },
                .block = .{ .x = 64 },
            }, o.s, &args);
        } else if (p.cb_w1 == 2 and p.cb_w3 == 2 and p.state_bits_w1 == 12 and p.state_bits_w3 == 12) {
            try cuda.launch.launch(o.f.cpt_gateup_fp8, .{
                .grid = .{ .x = p.inter / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        } else {
            try cuda.launch.launch(o.f.cpt_gateup, .{
                .grid = .{ .x = p.inter / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        }
    }

    pub fn cptDown(o: Ops, p: CptDown, max_active: u32, n_rows: u32) !void {
        if (p.hidden == 0 or p.inter == 0 or (p.hidden & 127) != 0 or (p.inter & 127) != 0) return error.Shape;
        if (max_active == 0) return;
        var args: cuda.Args = .{};
        args.add(p);
        if (n_rows <= 16) {
            try cuda.launch.launch(o.f.cpt_down_dec, .{
                .grid = .{ .x = p.hidden / 32, .y = max_active },
                .block = .{ .x = 64 },
            }, o.s, &args);
        } else if (p.cb == 2 and p.state_bits == 12) {
            try cuda.launch.launch(o.f.cpt_down_fp8, .{
                .grid = .{ .x = p.hidden / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        } else {
            try cuda.launch.launch(o.f.cpt_down, .{
                .grid = .{ .x = p.hidden / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        }
    }

    pub fn hotGateUp(o: Ops, p: HotGateUp, max_active: u32) !void {
        if (p.n <= 0 or p.k <= 0 or @rem(p.n, 32) != 0 or @rem(p.k, 32) != 0) return error.Shape;
        if (max_active == 0) return;
        const warps: u64 = @as(u64, max_active) * @as(u64, @intCast(@divExact(p.n, 32)));
        const grid_x: u32 = @intCast(@max(1, @min((warps + 3) / 4, 4096)));
        var args: cuda.Args = .{};
        args.add(p);
        try cuda.launch.launch(o.f.hot_gateup, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
        }, o.s, &args);
    }

    pub fn hotDown(o: Ops, p: HotDown, max_active: u32) !void {
        if (p.n <= 0 or p.k <= 0 or @rem(p.n, 32) != 0 or @rem(p.k, 32) != 0) return error.Shape;
        if (max_active == 0) return;
        const warps: u64 = @as(u64, max_active) * @as(u64, @intCast(@divExact(p.n, 32)));
        const grid_x: u32 = @intCast(@max(1, @min((warps + 3) / 4, 4096)));
        var args: cuda.Args = .{};
        args.add(p);
        try cuda.launch.launch(o.f.hot_down, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
        }, o.s, &args);
    }

    pub fn tally(o: Ops, p: Tally) !void {
        var args: cuda.Args = .{};
        args.add(p);
        try cuda.launch.launch(o.f.tally, .{
            .grid = .{ .x = 1 },
            .block = .{ .x = 256 },
        }, o.s, &args);
    }
};
