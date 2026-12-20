//! Host unit tests for SiOQ v0.9.8 HI6 + 64B int8 LUT (`SIOQ_TIER_HI6 = 23`, `SIOQ_SCALE_HI6_LUT64_G128 = 22`)
//! dense loading, fail-closed validation, TP slicing, widths classification, and dispatch emission in `deepseek_v41`.
const std = @import("std");
const testing = std.testing;
const core = @import("core");
const sioq = core.sioq_loader;
const st = core.safetensors;
const Config = @import("config.zig").Config;
const Pack = @import("pack.zig").Pack;
const pk = @import("pack.zig");
const projection = @import("projection.zig");
const plan = @import("plan.zig");
const plan_release = @import("plan_release.zig");
const stage_release = @import("stage_release.zig");
const named = @import("named.zig");
const load = @import("cuda_weights.zig");
const gate_forward = @import("gate_forward.zig");
const block = @import("block.zig");
const rd = @import("release_dense.zig");
const rm = @import("release_moe.zig");
const kr = @import("dsv41_kernels").release;

const Crc32c = std.hash.crc.@"CRC-32/ISCSI";

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

const Hi6Spec = struct {
    name: []const u8,
    rows: u32,
    cols: u32,
    rotation: u32 = 0,
    rot_seed_right: u64 = 0,
    codes: []const u8,
    scales: []const u8,
};

fn buildSioqV098Hi6Shard(
    gpa: std.mem.Allocator,
    version_minor: u16,
    specs: []const Hi6Spec,
) ![]u8 {
    const align_bytes: usize = 4096;
    const desc_count = specs.len + 1; // +1 for __sioq_tensor_meta__
    const table_off: usize = @sizeOf(sioq.FileHeader);
    const payload_off: usize = alignUp(table_off + desc_count * @sizeOf(sioq.TensorDesc), align_bytes);

    const data_offs = try gpa.alloc(usize, specs.len);
    defer gpa.free(data_offs);
    const scale_offs = try gpa.alloc(usize, specs.len);
    defer gpa.free(scale_offs);

    var meta_alloc: usize = align_bytes;
    var json_bytes: []u8 = &.{};
    defer if (json_bytes.len > 0) gpa.free(json_bytes);

    var cursor: usize = 0;
    while (true) {
        cursor = alignUp(payload_off + meta_alloc, align_bytes);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(gpa);
        try buf.appendSlice(gpa, "{\"__metadata__\":{\"format\":\"sioq\",\"version\":\"0.9.8\"}");
        for (specs, 0..) |sp, i| {
            const d_off = cursor;
            data_offs[i] = d_off;
            cursor = alignUp(d_off + sp.codes.len, align_bytes);
            const s_off = cursor;
            scale_offs[i] = s_off;
            cursor = alignUp(s_off + sp.scales.len, align_bytes);
            try buf.appendSlice(gpa, ",\"");
            try buf.appendSlice(gpa, sp.name);
            try buf.appendSlice(gpa, "\":{\"dtype\":\"U8\",\"shape\":[");
            var tmp: [64]u8 = undefined;
            try buf.appendSlice(gpa, try std.fmt.bufPrint(&tmp, "{d},{d}],\"data_offsets\":[{d},{d}]}}", .{
                sp.rows,
                (sp.cols / 4) * 3,
                d_off,
                d_off + sp.codes.len,
            }));
        }
        try buf.append(gpa, '}');
        if (buf.items.len <= meta_alloc) {
            if (json_bytes.len > 0) gpa.free(json_bytes);
            json_bytes = try buf.toOwnedSlice(gpa);
            break;
        }
        meta_alloc = alignUp(buf.items.len, align_bytes);
        buf.deinit(gpa);
    }

    const img = try gpa.alloc(u8, cursor);
    errdefer gpa.free(img);
    @memset(img, 0);

    @memcpy(img[payload_off..][0..json_bytes.len], json_bytes);
    var meta_desc: sioq.TensorDesc = std.mem.zeroes(sioq.TensorDesc);
    @memcpy(meta_desc.name[0..st.sioq_meta_name.len], st.sioq_meta_name);
    meta_desc.tier = @backingInt(sioq.Tier.aux_blob);
    meta_desc.data_offset = payload_off;
    meta_desc.data_bytes = json_bytes.len;
    meta_desc.payload_crc32 = Crc32c.hash(json_bytes);
    meta_desc.reserved[8] = st.sioq_meta_aux_kind;
    meta_desc.reserved[9] = 1;
    meta_desc.reserved[10] = 0;
    @memcpy(img[table_off..][0..@sizeOf(sioq.TensorDesc)], std.mem.asBytes(&meta_desc));

    for (specs, 0..) |sp, i| {
        const d_off = data_offs[i];
        const s_off = scale_offs[i];
        @memcpy(img[d_off..][0..sp.codes.len], sp.codes);
        @memcpy(img[s_off..][0..sp.scales.len], sp.scales);
        var d: sioq.TensorDesc = std.mem.zeroes(sioq.TensorDesc);
        @memcpy(d.name[0..sp.name.len], sp.name);
        d.tier = @backingInt(sioq.Tier.hi6);
        d.act_mode = @backingInt(sioq.ActMode.i8_blk128);
        d.rotation = sp.rotation;
        d.scale_mode = @backingInt(sioq.ScaleMode.hi6_lut64_g128);
        d.rows = sp.rows;
        d.cols = sp.cols;
        d.data_offset = d_off;
        d.data_bytes = sp.codes.len;
        d.scale_offset = s_off;
        d.scale_bytes = sp.scales.len;
        d.rot_seed_right = sp.rot_seed_right;
        d.payload_crc32 = Crc32c.hash(sp.codes);
        const slot_off = table_off + (i + 1) * @sizeOf(sioq.TensorDesc);
        @memcpy(img[slot_off..][0..@sizeOf(sioq.TensorDesc)], std.mem.asBytes(&d));
    }

    var hdr: sioq.FileHeader = std.mem.zeroes(sioq.FileHeader);
    hdr.magic = sioq.MAGIC_V8;
    hdr.version_major = sioq.VERSION_MAJOR_V9;
    hdr.version_minor = version_minor;
    hdr.header_bytes = @sizeOf(sioq.FileHeader);
    hdr.tensor_count = @intCast(desc_count);
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.layout_abi = @backingInt(sioq.LayoutAbi.canonical);
    hdr.payload_align_bytes = align_bytes;
    hdr.tensor_table_offset = table_off;
    hdr.payload_offset = payload_off;
    hdr.payload_bytes = cursor - payload_off;
    hdr.header_crc32 = Crc32c.hash(std.mem.asBytes(&hdr));
    @memcpy(img[0..@sizeOf(sioq.FileHeader)], std.mem.asBytes(&hdr));
    return img;
}

fn fillValidHi6Payload(codes: []u8, scales: []u8) void {
    for (codes, 0..) |*b, i| b.* = @truncate(i * 13 + 5);
    for (scales[0..64], 0..) |*b, i| {
        const v: i8 = @intCast(@as(i32, @intCast(i)) - 31); // strictly in [-31, 32], never -128 (0x80)
        b.* = @bitCast(v);
    }
    var i: usize = 64;
    var k: usize = 0;
    while (i + 1 < scales.len) : ({
        i += 2;
        k += 1;
    }) {
        const h: f16 = @floatCast(@as(f32, @floatFromInt(1 + (k % 7))) * 0.25);
        std.mem.writeInt(u16, scales[i..][0..2], @bitCast(h), .little);
    }
}

test "dsv41 HI6+LUT64: SIOQ v0.9.8 metadata parse, plan, full/sliced staging, and ROT_H128 signs" {
    const a = testing.allocator;
    const io = testing.io;
    const rows: u32 = 4;
    const cols: u32 = 256;
    const row_codes: usize = (cols / 4) * 3; // 192 = 128 lo + 64 hi
    const row_scales: usize = (cols / 128) * 2; // 4 bytes

    var codes: [rows * row_codes]u8 = undefined;
    var scales: [64 + rows * row_scales]u8 = undefined;
    fillValidHi6Payload(&codes, &scales);

    const seed: u64 = 0x123456789ABCDEF0;
    const shard = try buildSioqV098Hi6Shard(a, 8, &.{
        .{ .name = "layers.0.attn.wkv.weight", .rows = rows, .cols = cols, .rotation = 0, .codes = &codes, .scales = &scales },
        .{ .name = "head.weight", .rows = rows, .cols = cols, .rotation = 1, .rot_seed_right = seed, .codes = &codes, .scales = &scales },
    });
    defer a.free(shard);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00000.sioq", .data = shard });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var p = try Pack.open(a, io, dir);
    defer p.deinit();

    const m_attn = p.getHi6("layers.0.attn.wkv.weight").?;
    try testing.expectEqual(@as(u32, 0), m_attn.rotation);
    try testing.expectEqual(@as(u32, rows), m_attn.rows);
    try testing.expectEqual(@as(u32, cols), m_attn.cols);

    const m_head = p.getHi6("head.weight").?;
    try testing.expectEqual(@as(u32, 1), m_head.rotation);
    try testing.expectEqual(seed, m_head.rot_seed_right);

    const rel_attn = try projection.releaseOf(&p, "layers.0.attn.wkv");
    try testing.expect(rel_attn == .hi6_lut64);

    // Stage full matrix (ROT_NONE)
    var img_full = try stage_release.group(a, io, &p, .{ .hi6_lut64 = .{
        .meta = m_attn,
        .n = rows,
        .k = cols,
        .rows = .{ .lo = 0, .len = rows },
        .cols = .{ .lo = 0, .len = cols },
    } });
    defer img_full.deinit(a);
    try testing.expectEqualSlices(u8, &codes, img_full.w);
    try testing.expectEqualSlices(u8, &scales, img_full.s);

    // Stage row slice [1..3) and 128-col slice [128..256) (ROT_NONE): planar [lo][hi] + verbatim 64B LUT + sliced FP16 scales
    var img_sl = try stage_release.group(a, io, &p, .{ .hi6_lut64 = .{
        .meta = m_attn,
        .n = rows,
        .k = cols,
        .rows = .{ .lo = 1, .len = 2 },
        .cols = .{ .lo = 128, .len = 128 },
    } });
    defer img_sl.deinit(a);
    try testing.expectEqualSlices(u8, scales[0..64], img_sl.s[0..64]);
    for (0..2) |r| {
        const sr = 1 + r;
        try testing.expectEqualSlices(u8, codes[sr * row_codes + 64 ..][0..64], img_sl.w[r * 96 ..][0..64]);
        try testing.expectEqualSlices(u8, codes[sr * row_codes + 128 + 32 ..][0..32], img_sl.w[r * 96 + 64 ..][0..32]);
        try testing.expectEqualSlices(u8, scales[64 + sr * 4 + 2 ..][0..2], img_sl.s[64 + r * 2 ..][0..2]);
    }

    // ROT_H128 with column slice must fail closed
    try testing.expectError(error.SplitNotOnBlocks, stage_release.group(a, io, &p, .{ .hi6_lut64 = .{
        .meta = m_head,
        .n = rows,
        .k = cols,
        .rows = .{ .lo = 0, .len = rows },
        .cols = .{ .lo = 128, .len = 128 },
    } }));

    // Verify deterministic SplitMix64 sign sequence for ROT_H128
    var signs: [cols]f32 = undefined;
    named.fillHi6RotSigns(seed, &signs);
    for (signs) |v| try testing.expect(v == 1.0 or v == -1.0);
    named.fillHi6RotSigns(0, &signs);
    for (signs) |v| try testing.expectEqual(@as(f32, 1.0), v);
}

test "dsv41 HI6+LUT64: fail-closed rejection of LUT=-128, truncated scales, NaN scale, bad version/mode/rot, protected gate" {
    const a = testing.allocator;
    const io = testing.io;
    const rows: u32 = 2;
    const cols: u32 = 128;
    const n_codes: usize = rows * (cols / 4) * 3;
    const n_scales: usize = 64 + rows * (cols / 128) * 2;

    var codes: [n_codes]u8 = undefined;
    var scales: [n_scales]u8 = undefined;
    fillValidHi6Payload(&codes, &scales);

    // 1. Direct validator rejections
    try pk.validateHi6LutAndScales(&scales, rows, cols);

    var bad_lut = scales;
    bad_lut[17] = 0x80; // -128 forbidden in symmetric int8 LUT
    try testing.expectError(error.InvalidHi6Lut, pk.validateHi6LutAndScales(&bad_lut, rows, cols));

    // Truncated scales (< 64 and short tail)
    try testing.expectError(error.BadScales, pk.validateHi6LutAndScales(scales[0..32], rows, cols));
    try testing.expectError(error.BadScales, pk.validateHi6LutAndScales(scales[0 .. n_scales - 2], rows, cols));

    // Non-finite FP16 scale (+Inf / NaN)
    var bad_sc = scales;
    std.mem.writeInt(u16, bad_sc[64..66], 0x7C00, .little);
    try testing.expectError(error.NonFiniteScale, pk.validateHi6LutAndScales(&bad_sc, rows, cols));
    std.mem.writeInt(u16, bad_sc[64..66], 0x7E00, .little);
    try testing.expectError(error.NonFiniteScale, pk.validateHi6LutAndScales(&bad_sc, rows, cols));

    // 2. Descriptor-level rejections
    const ok_meta: pk.Hi6Meta = .{
        .file = 0,
        .rows = rows,
        .cols = cols,
        .rotation = 0,
        .act_mode = @backingInt(sioq.ActMode.i8_blk128),
        .rot_seed_right = 0,
        .data_offset = 4096,
        .data_bytes = n_codes,
        .scale_offset = 8192,
        .scale_bytes = n_scales,
        .aux_bytes = 0,
        .version_major = 9,
        .version_minor = 8,
    };
    try pk.validateHi6Meta(ok_meta, 16384);

    var m = ok_meta;
    m.version_minor = 7;
    try testing.expectError(error.UnsupportedSioqVersion, pk.validateHi6Meta(m, 16384));

    m = ok_meta;
    m.act_mode = @backingInt(sioq.ActMode.bf16);
    try testing.expectError(error.UnsupportedActMode, pk.validateHi6Meta(m, 16384));

    m = ok_meta;
    m.rotation = 2;
    try testing.expectError(error.UnsupportedRotation, pk.validateHi6Meta(m, 16384));

    m = ok_meta;
    m.aux_bytes = 16;
    try testing.expectError(error.BadScales, pk.validateHi6Meta(m, 16384));

    m = ok_meta;
    m.scale_bytes = 63;
    try testing.expectError(error.BadScales, pk.validateHi6Meta(m, 16384));

    // 3. Shard with v0.9.7 minor rejected at Pack.open
    const bad_ver_shard = try buildSioqV098Hi6Shard(a, 7, &.{
        .{ .name = "layers.0.attn.wkv.weight", .rows = rows, .cols = cols, .codes = &codes, .scales = &scales },
    });
    defer a.free(bad_ver_shard);
    var tmp_ver = testing.tmpDir(.{});
    defer tmp_ver.cleanup();
    try tmp_ver.dir.writeFile(io, .{ .sub_path = "model-00000.sioq", .data = bad_ver_shard });
    const dir_ver = try tmp_ver.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_ver);
    try testing.expectError(error.UnsupportedSioqVersion, Pack.open(a, io, dir_ver));

    // 4. Shard with LUT=-128 rejected at stage_release
    const bad_lut_shard = try buildSioqV098Hi6Shard(a, 8, &.{
        .{ .name = "layers.0.attn.wkv.weight", .rows = rows, .cols = cols, .codes = &codes, .scales = &bad_lut },
    });
    defer a.free(bad_lut_shard);
    var tmp_lut = testing.tmpDir(.{});
    defer tmp_lut.cleanup();
    try tmp_lut.dir.writeFile(io, .{ .sub_path = "model-00000.sioq", .data = bad_lut_shard });
    const dir_lut = try tmp_lut.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_lut);
    var p_lut = try Pack.open(a, io, dir_lut);
    defer p_lut.deinit();
    try testing.expectError(error.InvalidHi6Lut, stage_release.group(a, io, &p_lut, .{ .hi6_lut64 = .{
        .meta = p_lut.getHi6("layers.0.attn.wkv.weight").?,
        .n = rows,
        .k = cols,
        .rows = .{ .lo = 0, .len = rows },
        .cols = .{ .lo = 0, .len = cols },
    } }));

    // 5. Protected BF16 prefix refused in plan_release
    var p_gate = Pack.init(a);
    defer p_gate.deinit();
    try p_gate.hi6_meta.put(p_gate.arena.allocator(), "layers.0.ffn.gate.weight", ok_meta);
    const c: Config = .{ .format = .release_fp8 };
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var b: plan.Builder = .{ .a = arena.allocator(), .c = &c, .pack = &p_gate, .o = .{ .rank = 0, .world = 1 } };
    try testing.expectError(error.UnexpectedTensor, plan_release.group(&b, .wq_a, "layers.0.ffn.gate", .whole, null, null, .{ rows, cols }));
}

test "dsv41 HI6+LUT64: widths classification, release_dense/release_moe emission, and replay shape guards" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. gate_forward.widths distinguishes HI6+LUT64 ROT_NONE vs ROT_H128 and rejects truncated scale tensor
    var w: load.Weights = .{ .gpa = testing.allocator };
    defer {
        var it = w.map.keyIterator();
        while (it.next()) |k| testing.allocator.free(k.*);
        w.map.deinit(testing.allocator);
    }
    const empty_pl: plan.Plan = .{
        .arena = std.heap.ArenaAllocator.init(testing.allocator),
        .rank = 0,
        .world = 1,
        .layers = &.{},
        .top = &.{},
        .head = null,
        .dspark = null,
        .leftovers = &.{},
    };
    defer @constCast(&empty_pl).arena.deinit();

    try w.map.put(testing.allocator, try testing.allocator.dupe(u8, "L0.attn.wkv.w"), .{ .ptr = 1, .len = 0, .kind = .u8, .sha256 = @splat(0), .shape = .{ 4, 192, 1, 1 }, .rank = 2 });
    try w.map.put(testing.allocator, try testing.allocator.dupe(u8, "L0.attn.wkv.s"), .{ .ptr = 1, .len = 0, .kind = .u8, .sha256 = @splat(0), .shape = .{ 64 + 4 * 4, 1, 1, 1 }, .rank = 1 });
    try w.map.put(testing.allocator, try testing.allocator.dupe(u8, "head.w"), .{ .ptr = 1, .len = 0, .kind = .u8, .sha256 = @splat(0), .shape = .{ 4, 192, 1, 1 }, .rank = 2 });
    try w.map.put(testing.allocator, try testing.allocator.dupe(u8, "head.s"), .{ .ptr = 1, .len = 0, .kind = .u8, .sha256 = @splat(0), .shape = .{ 64 + 4 * 4, 1, 1, 1 }, .rank = 1 });
    try w.map.put(testing.allocator, try testing.allocator.dupe(u8, "head.rot"), .{ .ptr = 1, .len = 0, .kind = .f32, .sha256 = @splat(0), .shape = .{ 256, 1, 1, 1 }, .rank = 1 });

    const wd = try gate_forward.widths(a, &w, &empty_pl);
    try testing.expectEqual(rd.Form.hi6_lut64, wd.release.get("L0.attn.wkv").?);
    try testing.expectEqual(rd.Form.hi6_lut64_h128, wd.release.get("head").?);

    w.map.getPtr("L0.attn.wkv.s").?.shape[0] = 63;
    try testing.expectError(error.UnexpectedTensor, gate_forward.widths(a, &w, &empty_pl));

    // 2. release_dense emits tf_dsv41_rel_v1.hi6_lut64 with zero FP8 actq calls
    const cfg: Config = .{ .format = .release_fp8 };
    var bw: block.Widths = .{};
    try bw.release.put(a, "L0.attn.wkv", .hi6_lut64);
    try bw.release.put(a, "head", .hi6_lut64_h128);
    var e: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &bw, .o = .{ .format = .release_fp8, .world = 1 }, .n = 4, .start = 0 };
    const x = try e.buf("L.x", .{}, .bf16, &.{ 4, cfg.hidden });
    const y = try e.buf("L.kv", .{}, .bf16, &.{ 4, cfg.head_dim });
    try rd.upstream(&e, "L0.attn.wkv", x, cfg.hidden, cfg.head_dim, y);
    try testing.expectEqual(@as(usize, 1), e.out.items.len);
    try testing.expectEqualStrings(rd.ext ++ ".hi6_lut64", e.out.items[0].name);
    try testing.expectEqual(@import("block_calls.zig").Role.empty, e.out.items[0].args[3].arg.t.role);

    const logits = try e.buf("w.logits", .{}, .f32, &.{ 4, cfg.vocab });
    try rd.upstream(&e, "head", x, cfg.hidden, cfg.vocab, logits);
    try testing.expectEqual(@as(usize, 2), e.out.items.len);
    try testing.expectEqualStrings(rd.ext ++ ".hi6_lut64", e.out.items[1].name);
    try testing.expectEqualStrings("head.rot", e.out.items[1].args[3].arg.t.role.weight);

    // 3. release_moe routes HI6+LUT64 shared_experts with BF16 inputs and swiglu_bf16
    inline for (.{ "w1", "w2", "w3" }) |proj_name| try bw.release.put(a, "L3.moe.shared.0." ++ proj_name, .hi6_lut64);
    var em: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &bw, .o = .{ .format = .release_fp8, .world = 1 }, .n = 1, .start = 0 };
    try rm.body(&em, 3, 1, try em.buf("w.out", .{}, .bf16, &.{ 1, cfg.hidden }), "bias", try em.buf("L.moe", .{}, .f32, &.{ 1, cfg.hidden }));
    var n_hi6: usize = 0;
    var n_swiglu_bf16: usize = 0;
    for (em.out.items) |c| {
        if (std.mem.eql(u8, c.name, rd.ext ++ ".hi6_lut64")) n_hi6 += 1;
        if (std.mem.eql(u8, c.name, rd.ext ++ ".swiglu_bf16")) n_swiglu_bf16 += 1;
    }
    try testing.expectEqual(@as(usize, 3), n_hi6);
    try testing.expectEqual(@as(usize, 1), n_swiglu_bf16);

    // 4. Glue ABI sizes
    try testing.expectEqual(@as(usize, 64), @sizeOf(kr.ActqI8Blk128));
    try testing.expectEqual(@as(usize, 48), @sizeOf(kr.ScatterF32));
}
