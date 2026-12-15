//! Exact rank-2 post-branch orthogonal projection overlay (`W' = (I - s * B B^T) W`) for Flash Next (Qwen4-35B-A3B).
//! Reads an `edit.safetensors` file (e.g. OpenUncensored/Qwen4-35B-A3B-Uncensored) with per-layer `[dims, k]` FP32
//! basis `B` (`k <= 2`) and scalar strength `s`, transposing `B` to contiguous `[2, dims]` SoA vectors (`b0`, `b1`)
//! packed into one flat GPU upload buffer so CUDA (`sm_70`, `sm_121a`) and HIP (`gfx1151`) share the exact same loader.
const std = @import("std");
const env = @import("sys").environment;

pub const LayerSlot = struct {
    /// Byte offset inside the packed FP32 basis buffer (`b0[0..dims]` followed by `b1[0..dims]`), or `none`.
    attn_off: usize = none,
    attn_scale: f32 = 0,
    moe_off: usize = none,
    moe_scale: f32 = 0,

    pub const none: usize = std.math.maxInt(usize);

    pub fn hasAttn(self: LayerSlot) bool {
        return self.attn_off != none and self.attn_scale != 0;
    }

    pub fn hasMoe(self: LayerSlot) bool {
        return self.moe_off != none and self.moe_scale != 0;
    }
};

pub const HostEdit = struct {
    gpa: std.mem.Allocator,
    dims: usize,
    layers: []LayerSlot,
    /// Flat packed FP32 `[slot_count * 2 * dims]`: each slot holds `b0[0..dims]` then `b1[0..dims]`.
    packed_b: []f32,
    active_layers: usize,
    scale_mult: f32,

    pub fn deinit(self: *HostEdit) void {
        self.gpa.free(self.layers);
        self.gpa.free(self.packed_b);
        self.* = undefined;
    }
};

const TensorSpan = struct {
    begin: usize,
    end: usize,
    rank: usize,
    shape: [4]usize,
};

fn parseUsize(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |n| if (n >= 0) std.math.cast(usize, n) else null,
        else => null,
    };
}

fn findTensor(obj: std.json.ObjectMap, name: []const u8, data_len: usize) !?TensorSpan {
    const val = obj.get(name) orelse return null;
    if (val != .object) return error.BadRank2Edit;
    const o = val.object;
    const dtype_v = o.get("dtype") orelse return error.BadRank2Edit;
    if (dtype_v != .string or !std.mem.eql(u8, dtype_v.string, "F32")) return error.UnsupportedRank2DType;
    const shape_v = o.get("shape") orelse return error.BadRank2Edit;
    if (shape_v != .array or shape_v.array.items.len > 4) return error.BadRank2Edit;
    var span: TensorSpan = .{ .begin = 0, .end = 0, .rank = shape_v.array.items.len, .shape = @splat(1) };
    var elems: usize = 1;
    for (shape_v.array.items, 0..) |dv, i| {
        const d = parseUsize(dv) orelse return error.BadRank2Edit;
        span.shape[i] = d;
        elems = std.math.mul(usize, elems, d) catch return error.BadRank2Edit;
    }
    const offs_v = o.get("data_offsets") orelse return error.BadRank2Edit;
    if (offs_v != .array or offs_v.array.items.len != 2) return error.BadRank2Edit;
    span.begin = parseUsize(offs_v.array.items[0]) orelse return error.BadRank2Edit;
    span.end = parseUsize(offs_v.array.items[1]) orelse return error.BadRank2Edit;
    const nbytes = std.math.mul(usize, elems, 4) catch return error.BadRank2Edit;
    if (span.end < span.begin or span.end - span.begin != nbytes or span.end > data_len) return error.BadRank2Edit;
    return span;
}

fn readF32Scalar(data: []const u8, span: TensorSpan) !f32 {
    if (span.end - span.begin != 4) return error.BadRank2Edit;
    const bits = std.mem.readInt(u32, data[span.begin..][0..4], .little);
    const val: f32 = @bitCast(bits);
    if (!std.math.isFinite(val)) return error.BadRank2Edit;
    return val;
}

fn extractBasisSoA(data: []const u8, span: TensorSpan, dims: usize, out_2d: []f32) !void {
    if (span.rank != 2 or span.shape[0] != dims or (span.shape[1] != 1 and span.shape[1] != 2)) return error.BadRank2Shape;
    const k = span.shape[1];
    @memset(out_2d, 0);
    const raw = data[span.begin..span.end];
    for (0..dims) |r| {
        const b0_bits = std.mem.readInt(u32, raw[(r * k + 0) * 4 ..][0..4], .little);
        const b0: f32 = @bitCast(b0_bits);
        if (!std.math.isFinite(b0)) return error.BadRank2Edit;
        out_2d[r] = b0;
        if (k == 2) {
            const b1_bits = std.mem.readInt(u32, raw[(r * k + 1) * 4 ..][0..4], .little);
            const b1: f32 = @bitCast(b1_bits);
            if (!std.math.isFinite(b1)) return error.BadRank2Edit;
            out_2d[dims + r] = b1;
        }
    }
}

fn loadPrefix(obj: std.json.ObjectMap, data: []const u8, prefix: []const u8, dims: usize, tmp: []f32) !?f32 {
    var b_name_buf: [160]u8 = undefined;
    var s_name_buf: [160]u8 = undefined;
    const b_name = std.fmt.bufPrint(&b_name_buf, "{s}.B", .{prefix}) catch return error.BadRank2Edit;
    const s_name = std.fmt.bufPrint(&s_name_buf, "{s}.s", .{prefix}) catch return error.BadRank2Edit;
    const b_span = (try findTensor(obj, b_name, data.len)) orelse return null;
    const s_span = (try findTensor(obj, s_name, data.len)) orelse return error.BadRank2Edit;
    const s = try readF32Scalar(data, s_span);
    try extractBasisSoA(data, b_span, dims, tmp);
    return s;
}

pub fn loadFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8, n_layers: usize, dims: usize, scale_mult: f32) !HostEdit {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    return loadBytes(gpa, bytes, n_layers, dims, scale_mult);
}

pub fn loadBytes(gpa: std.mem.Allocator, bytes: []const u8, n_layers: usize, dims: usize, scale_mult: f32) !HostEdit {
    if (bytes.len < 8) return error.BadRank2Edit;
    const hdr_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
    const hdr_len = std.math.cast(usize, hdr_len_u64) orelse return error.BadRank2Edit;
    if (hdr_len == 0 or 8 + hdr_len > bytes.len) return error.BadRank2Edit;
    const hdr_json = bytes[8..][0..hdr_len];
    const data = bytes[8 + hdr_len ..];

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), hdr_json, .{});
    if (parsed != .object) return error.BadRank2Edit;
    const obj = parsed.object;

    const layers = try gpa.alloc(LayerSlot, n_layers);
    errdefer gpa.free(layers);
    @memset(layers, .{});

    var packed_list: std.ArrayList(f32) = .empty;
    errdefer packed_list.deinit(gpa);

    const tmp_attn = try gpa.alloc(f32, 2 * dims);
    defer gpa.free(tmp_attn);
    const tmp_moe = try gpa.alloc(f32, 2 * dims);
    defer gpa.free(tmp_moe);

    var active_layers: usize = 0;
    const roots = [_][]const u8{ "model.language_model.layers.", "model.layers." };
    var pbuf: [160]u8 = undefined;
    for (0..n_layers) |l| {
        var has_any = false;
        var attn_loaded = false;

        // 1. Attention or GDN output projection
        var attn_s: ?f32 = null;
        for (roots) |root| {
            for ([_][]const u8{ "self_attn.o_proj.weight", "linear_attn.out_proj.weight" }) |leaf| {
                const pfx = std.fmt.bufPrint(&pbuf, "{s}{d}.{s}", .{ root, l, leaf }) catch unreachable;
                if (try loadPrefix(obj, data, pfx, dims, tmp_attn)) |s| {
                    attn_s = s;
                    break;
                }
            }
            if (attn_s != null) break;
        }
        if (attn_s) |s| {
            const off_bytes = packed_list.items.len * @sizeOf(f32);
            try packed_list.appendSlice(gpa, tmp_attn);
            layers[l].attn_off = off_bytes;
            layers[l].attn_scale = s * scale_mult;
            attn_loaded = true;
            has_any = true;
        }

        // 2. MoE branch (shared_expert.down_proj.weight / experts.down_proj)
        var moe_s: ?f32 = null;
        for (roots) |root| {
            for ([_][]const u8{ "mlp.shared_expert.down_proj.weight", "mlp.experts.down_proj" }) |leaf| {
                const pfx = std.fmt.bufPrint(&pbuf, "{s}{d}.{s}", .{ root, l, leaf }) catch unreachable;
                if (try loadPrefix(obj, data, pfx, dims, tmp_moe)) |s| {
                    moe_s = s;
                    break;
                }
            }
            if (moe_s != null) break;
        }
        if (moe_s) |s| {
            if (attn_loaded and std.mem.eql(u8, std.mem.sliceAsBytes(tmp_attn), std.mem.sliceAsBytes(tmp_moe))) {
                // Identical basis between attn and MoE writers: share GPU slot (halves VRAM!)
                layers[l].moe_off = layers[l].attn_off;
            } else {
                const off_bytes = packed_list.items.len * @sizeOf(f32);
                try packed_list.appendSlice(gpa, tmp_moe);
                layers[l].moe_off = off_bytes;
            }
            layers[l].moe_scale = s * scale_mult;
            has_any = true;
        }

        if (has_any) active_layers += 1;
    }

    if (active_layers == 0) return error.EmptyRank2Edit;
    return .{
        .gpa = gpa,
        .dims = dims,
        .layers = layers,
        .packed_b = try packed_list.toOwnedSlice(gpa),
        .active_layers = active_layers,
        .scale_mult = scale_mult,
    };
}

/// Loads `TF_FLASHNEXT_LORA_FILE` if set (with optional `TF_FLASHNEXT_LORA_SCALE`, default `1.0`).
pub fn loadFromEnv(gpa: std.mem.Allocator, io: std.Io, n_layers: usize, dims: usize) !?HostEdit {
    const raw_path = env.Process.get(.{}, "TF_FLASHNEXT_LORA_FILE") orelse return null;
    const path = std.mem.trim(u8, raw_path, " \t\r\n");
    if (path.len == 0) return null;
    const scale_mult: f32 = if (env.Process.get(.{}, "TF_FLASHNEXT_LORA_SCALE")) |raw_s|
        std.fmt.parseFloat(f32, std.mem.trim(u8, raw_s, " \t\r\n")) catch 1.0
    else
        1.0;
    return try loadFile(gpa, io, path, n_layers, dims, scale_mult);
}
