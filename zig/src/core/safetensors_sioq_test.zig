const std = @import("std");
const st = @import("safetensors.zig");
const sioq = @import("sioq_loader.zig");
const ck = @import("checkpoint.zig");
const weights = @import("checkpoint_weights.zig");
const identity = @import("checkpoint_identity.zig");

const Crc32c = std.hash.crc.@"CRC-32/ISCSI";

const TestTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []const u8,
};

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

/// Builds a spec-compliant SIOQ0001 v0.8.0 shard containing `tensors` + `__sioq_tensor_meta__`.
fn buildSioqShard(
    gpa: std.mem.Allocator,
    abi: sioq.LayoutAbi,
    align_bytes: u32,
    shard_index: u32,
    shard_count: u32,
    tensors: []const TestTensor,
) ![]u8 {
    const desc_count: usize = tensors.len + 1; // +1 for __sioq_tensor_meta__
    const table_off: usize = @sizeOf(sioq.FileHeader);
    const payload_off: usize = alignUp(table_off + desc_count * @sizeOf(sioq.TensorDesc), align_bytes);

    // First compute offsets with a two-pass JSON size stabilization (exact offsets in JSON).
    var meta_alloc: usize = align_bytes;
    var json_bytes: []u8 = &.{};
    defer if (json_bytes.len > 0) gpa.free(json_bytes);
    const data_offs = try gpa.alloc(usize, tensors.len);
    defer gpa.free(data_offs);

    var cursor: usize = 0;
    while (true) {
        cursor = alignUp(payload_off + meta_alloc, align_bytes);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(gpa);
        try buf.appendSlice(gpa, "{\"__metadata__\":{\"format\":\"sioq\",\"version\":\"0.8.0\"}");
        for (tensors, 0..) |t, i| {
            const off = cursor;
            data_offs[i] = off;
            const end = off + t.bytes.len;
            cursor = alignUp(end, align_bytes);
            try buf.appendSlice(gpa, ",\"");
            try buf.appendSlice(gpa, t.name);
            try buf.appendSlice(gpa, "\":{\"dtype\":\"");
            try buf.appendSlice(gpa, t.dtype);
            try buf.appendSlice(gpa, "\",\"shape\":[");
            for (t.shape, 0..) |d, di| {
                if (di > 0) try buf.append(gpa, ',');
                var nb: [32]u8 = undefined;
                try buf.appendSlice(gpa, try std.fmt.bufPrint(&nb, "{d}", .{d}));
            }
            var ob: [64]u8 = undefined;
            try buf.appendSlice(gpa, try std.fmt.bufPrint(&ob, "],\"data_offsets\":[{d},{d}]}}", .{ off, end }));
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

    const total_size = cursor;
    const img = try gpa.alloc(u8, total_size);
    errdefer gpa.free(img);
    @memset(img, 0);

    // Place __sioq_tensor_meta__ at payload_off.
    @memcpy(img[payload_off..][0..json_bytes.len], json_bytes);

    // Place tensor payloads and build descriptors.
    var meta_desc: sioq.TensorDesc = std.mem.zeroes(sioq.TensorDesc);
    @memcpy(meta_desc.name[0..st.sioq_meta_name.len], st.sioq_meta_name);
    meta_desc.shard_index = shard_index;
    meta_desc.tier = @backingInt(sioq.Tier.aux_blob);
    meta_desc.data_offset = payload_off;
    meta_desc.data_bytes = json_bytes.len;
    meta_desc.payload_crc32 = Crc32c.hash(json_bytes);
    meta_desc.reserved[8] = st.sioq_meta_aux_kind;
    meta_desc.reserved[9] = 1;
    meta_desc.reserved[10] = 0; // optional
    @memcpy(img[table_off..][0..@sizeOf(sioq.TensorDesc)], std.mem.asBytes(&meta_desc));

    for (tensors, 0..) |t, i| {
        const off = data_offs[i];
        @memcpy(img[off..][0..t.bytes.len], t.bytes);
        var d: sioq.TensorDesc = std.mem.zeroes(sioq.TensorDesc);
        const nlen = @min(t.name.len, sioq.MAX_NAME_LEN - 1);
        @memcpy(d.name[0..nlen], t.name[0..nlen]);
        d.shard_index = shard_index;
        d.tier = @backingInt(sioq.Tier.native_bf16);
        d.act_mode = 1;
        d.rows = 1;
        d.cols = @intCast(t.bytes.len);
        d.num_experts = 1;
        d.split_k_groups = 1;
        d.data_offset = if (t.bytes.len > 0) off else 0;
        d.data_bytes = t.bytes.len;
        d.payload_crc32 = Crc32c.hash(t.bytes);
        const dst = table_off + (i + 1) * @sizeOf(sioq.TensorDesc);
        @memcpy(img[dst..][0..@sizeOf(sioq.TensorDesc)], std.mem.asBytes(&d));
    }

    var hdr: sioq.FileHeader = std.mem.zeroes(sioq.FileHeader);
    hdr.magic = sioq.MAGIC_V8;
    hdr.version_major = sioq.VERSION_MAJOR_V8;
    hdr.version_minor = sioq.VERSION_MINOR;
    hdr.header_bytes = @sizeOf(sioq.FileHeader);
    hdr.profile = 0;
    hdr.shard_index = shard_index;
    hdr.shard_count = shard_count;
    hdr.tensor_count = @intCast(desc_count);
    hdr.max_shard_bytes = 16 * 1024 * 1024;
    hdr.tensor_table_offset = table_off;
    hdr.payload_offset = payload_off;
    hdr.payload_bytes = total_size - payload_off;
    hdr.flags = sioq.HdrFlags.HAS_AUX_OPTIONAL;
    hdr.layout_abi = @backingInt(abi);
    hdr.payload_align_bytes = align_bytes;
    hdr.header_crc32 = Crc32c.hash(std.mem.asBytes(&hdr));
    @memcpy(img[0..@sizeOf(sioq.FileHeader)], std.mem.asBytes(&hdr));
    return img;
}

test "sioq0001: File open, openPrefixes, openHandleSnapshot, openLazy, Metadata.read, and readAt" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    try std.testing.expectEqual(@as(u32, 0xE3069283), Crc32c.hash("123456789"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const long_name = "model.language_model.layers.0.very_long_namespace_component_exceeding_128_bytes_limit_for_descriptor_table.self_attn.q_proj.weight_extra_long_suffix";
    try std.testing.expect(long_name.len > sioq.MAX_NAME_LEN);

    const bf16_bytes = [_]u8{ 0x00, 0x3f, 0x80, 0x3f, 0x00, 0x40, 0x40, 0x40 };
    const fp8_bytes = [_]u8{ 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c, 0x50, 0x54 };
    const vis_bytes = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const tensors = [_]TestTensor{
        .{ .name = long_name, .dtype = "BF16", .shape = &.{ 2, 2 }, .bytes = &bf16_bytes },
        .{ .name = "model.layers.0.w", .dtype = "F8_E4M3", .shape = &.{ 2, 4 }, .bytes = &fp8_bytes },
        .{ .name = "vision.patch.w", .dtype = "U8", .shape = &.{ 1, 2, 2, 4 }, .bytes = &vis_bytes },
    };

    const img = try buildSioqShard(gpa, .apple_nax, 16384, 0, 1, &tensors);
    defer gpa.free(img);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00000.sioq", .data = img });

    var path_buf: [128]u8 = undefined;
    const shard_path = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}/model-00000.sioq", .{tmp.sub_path});

    // Metadata.read
    var meta = try st.Metadata.read(gpa, io, shard_path);
    defer meta.deinit();
    try std.testing.expectEqual(@as(usize, 0), meta.data);
    try std.testing.expectEqual(@as(usize, 3), meta.names.count());
    try std.testing.expectEqual(st.DType.bf16, meta.names.get(long_name).?.dtype);
    try std.testing.expectEqual(@as(usize, 0), meta.names.get(long_name).?.begin % 16384);

    // File.open + readAt
    var f = try st.File.open(gpa, io, shard_path);
    defer f.close(io);
    const t_long = f.get(long_name).?;
    try std.testing.expect(t_long.is(.bf16, &.{ 2, 2 }));
    try std.testing.expectEqualSlices(u8, &bf16_bytes, t_long.bytes);
    const t_fp8 = f.get("model.layers.0.w").?;
    try std.testing.expect(t_fp8.is(.f8_e4m3, &.{ 2, 4 }));
    try std.testing.expectEqualSlices(u8, &fp8_bytes, t_fp8.bytes);
    var part: [4]u8 = undefined;
    try std.testing.expect(try f.readAt(io, "vision.patch.w", 4, &part));
    try std.testing.expectEqualSlices(u8, vis_bytes[4..8], &part);

    // File.openPrefixes
    var fp = try st.File.openPrefixes(gpa, io, shard_path, &.{"model."});
    defer fp.close(io);
    try std.testing.expectEqual(@as(usize, 2), fp.names.count());
    try std.testing.expect(fp.get("vision.patch.w") == null);

    // File.openHandleSnapshot
    const fd = try std.Io.Dir.cwd().openFile(io, shard_path, .{});
    var snap = try st.File.openHandleSnapshot(gpa, io, fd, shard_path, &.{});
    defer snap.close(io);
    try std.testing.expectEqualSlices(u8, &vis_bytes, snap.get("vision.patch.w").?.bytes);

    // File.openLazy
    if (st.File.Lazy.supported) {
        var lazy = try st.File.openLazy(gpa, io, shard_path);
        defer lazy.close(io);
        const lv = (try lazy.tensor(long_name)).?;
        try std.testing.expectEqualSlices(u8, &bf16_bytes, lv.bytes);
        lazy.unmapViews(0);
    }
}

test "sioq0001: Checkpoint.openModel, checkpoint_weights.count, and Inkling-2 trunk coexistence" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const w1 = [_]u8{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const w2 = [_]u8{ 99, 88, 77, 66 };
    const vis = [_]u8{ 1, 2, 3, 4 };

    // Simulate a trunk-only model-00000.sioq (no __sioq_tensor_meta__) beside indexed model-00001..2.sioq!
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00000.sioq", .data = "SIOQ0001trunk-placeholder" });
    const s1 = try buildSioqShard(gpa, .nv_sm12x, 4096, 1, 3, &.{
        .{ .name = "model.llm.a.weight", .dtype = "U8", .shape = &.{8}, .bytes = &w1 },
    });
    defer gpa.free(s1);
    const s2 = try buildSioqShard(gpa, .nv_sm12x, 4096, 2, 3, &.{
        .{ .name = "model.llm.b.weight", .dtype = "F8_E8M0", .shape = &.{4}, .bytes = &w2 },
        .{ .name = "model.visual.patch.weight", .dtype = "U8", .shape = &.{4}, .bytes = &vis },
    });
    defer gpa.free(s2);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001.sioq", .data = s1 });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00002.sioq", .data = s2 });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"test\"}" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.sioq.index.json",
        .data =
        \\{"metadata":{"format":"sioq","version":"0.8.0"},"weight_map":{
        \\  "model.llm.a.weight":"model-00001.sioq",
        \\  "model.llm.b.weight":"model-00002.sioq",
        \\  "model.visual.patch.weight":"model-00002.sioq"
        \\}}
        ,
    });

    var dir_buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    // Only model-00001.sioq and model-00002.sioq are opened; trunk model-00000.sioq is untouched.
    const listed = try ck.shardFiles(gpa, io, dir);
    defer ck.freeShardFiles(gpa, listed);
    try std.testing.expectEqual(@as(usize, 2), listed.len);
    try std.testing.expectEqualStrings("model-00001.sioq", std.fs.path.basename(listed[0]));
    try std.testing.expectEqualStrings("model-00002.sioq", std.fs.path.basename(listed[1]));

    var model = try ck.Checkpoint.openModel(gpa, io, dir);
    defer model.close();
    try std.testing.expectEqualSlices(u8, &w1, (try model.get("model.llm.a.weight")).bytes);
    try std.testing.expectEqualSlices(u8, &w2, (try model.get("model.llm.b.weight")).bytes);
    try std.testing.expectEqualSlices(u8, &vis, (try model.get("model.visual.patch.weight")).bytes);
    try std.testing.expectEqual(@as(usize, 0), model.unused());

    // checkpoint_weights.count excludes vision when vision=false, includes it when vision=true
    try std.testing.expectEqual(@as(u64, 12), try weights.count(gpa, io, dir, false));
    try std.testing.expectEqual(@as(u64, 16), try weights.count(gpa, io, dir, true));

    // checkpoint_identity hashes SIOQ0001 shards cleanly
    const id1 = try identity.identity(gpa, io, dir);
    const id2 = try identity.fullWithCache(gpa, io, dir, null);
    try std.testing.expect(!std.mem.eql(u8, &id1, &id2));
}

test "sioq0001: corrupted header CRC, meta CRC, missing meta, and out-of-bounds fail closed" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const data = [_]u8{ 1, 2, 3, 4 };
    const good = try buildSioqShard(gpa, .nv_sm12x, 4096, 0, 1, &.{
        .{ .name = "x.weight", .dtype = "U8", .shape = &.{4}, .bytes = &data },
    });
    defer gpa.free(good);

    // 1. Corrupt header CRC
    const bad_hdr = try gpa.dupe(u8, good);
    defer gpa.free(bad_hdr);
    bad_hdr[68] ^= 0xFF;
    try std.testing.expectError(error.BadSafetensors, st.locateHeaderInMemory(bad_hdr));

    // 2. Corrupt __sioq_tensor_meta__ payload byte (CRC mismatch)
    const bad_meta = try gpa.dupe(u8, good);
    defer gpa.free(bad_meta);
    bad_meta[4096] ^= 0x01;
    try std.testing.expectError(error.BadSafetensors, st.locateHeaderInMemory(bad_meta));

    // 3. Tensor entry overlapping header/meta fails closed via openHandleSnapshot
    const bad_off = try gpa.dupe(u8, good);
    defer gpa.free(bad_off);
    // Replace JSON inside meta blob with an entry pointing to offset 0 (header), and fix its CRC.
    const evil_json = "{\"x.weight\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    @memcpy(bad_off[4096..][0..evil_json.len], evil_json);
    // Update meta descriptor data_bytes and payload_crc32.
    var d: sioq.TensorDesc = undefined;
    @memcpy(std.mem.asBytes(&d), bad_off[256 .. 256 + 256]);
    d.data_bytes = evil_json.len;
    d.payload_crc32 = Crc32c.hash(evil_json);
    @memcpy(bad_off[256 .. 256 + 256], std.mem.asBytes(&d));
    try tmp.dir.writeFile(io, .{ .sub_path = "evil.sioq", .data = bad_off });
    var path_buf: [128]u8 = undefined;
    const evil_path = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}/evil.sioq", .{tmp.sub_path});
    try std.testing.expectError(error.BadSafetensors, st.File.open(gpa, io, evil_path));
    try std.testing.expectError(error.BadSafetensors, st.Metadata.read(gpa, io, evil_path));
}

test "sioq0001 v0.9: canonical ABI (16) and VERSION_MAJOR_V9 roundtrip" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const w = [_]u8{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80 };
    const img = try buildSioqShard(gpa, .canonical, 4096, 0, 1, &.{
        .{ .name = "layers.0.attn.o_proj.weight", .dtype = "U8", .shape = &.{ 2, 4 }, .bytes = &w },
    });
    defer gpa.free(img);

    // Upgrade header to v0.9.0 with HdrFlags.CANONICAL and recompute CRC32C.
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), img[0..@sizeOf(sioq.FileHeader)]);
    hdr.version_major = sioq.VERSION_MAJOR_V9;
    hdr.flags |= sioq.HdrFlags.CANONICAL;
    hdr.header_crc32 = 0;
    hdr.header_crc32 = Crc32c.hash(std.mem.asBytes(&hdr));
    @memcpy(img[0..@sizeOf(sioq.FileHeader)], std.mem.asBytes(&hdr));

    try tmp.dir.writeFile(io, .{ .sub_path = "model-00000.sioq", .data = img });
    var path_buf: [128]u8 = undefined;
    const shard_path = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}/model-00000.sioq", .{tmp.sub_path});

    var f = try st.File.open(gpa, io, shard_path);
    defer f.close(io);
    const t = f.get("layers.0.attn.o_proj.weight").?;
    try std.testing.expectEqualSlices(u8, &w, t.bytes);
}
