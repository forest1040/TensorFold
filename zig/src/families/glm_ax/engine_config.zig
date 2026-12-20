//! GLM-5.3's shape for the affine engine: glm_dsa's config.json reader, one Mac.
const std = @import("std");
const dsa = @import("../glm_dsa/config.zig");
const sioq = @import("../../core/sioq_loader.zig");

pub const Config = dsa.Config;
pub const max_layers = dsa.max_layers;
/// The longest context the engine serves.
pub const max_context = 1_048_576;

pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
    defer gpa.free(bytes);
    return dsa.parse(gpa, bytes);
}

fn isSioqV098Header(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    defer f.close(io);
    var hdr_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
    const n = f.readPositionalAll(io, &hdr_buf, 0) catch return false;
    if (n != hdr_buf.len) return false;
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_buf);
    if (hdr.magic != sioq.MAGIC_V9 or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return false;
    return hdr.version_major == sioq.VERSION_MAJOR_V9 and hdr.version_minor >= 8;
}

/// True when `dir` holds MLX shards (model*.safetensors) or legacy SiOQ shards (< v0.9.8) and no EXLR8 manifest.
/// `SIOQ0001 v0.9.8+` containers are routed to `glm_dsa`'s native v0.9.8 loader instead.
pub fn isMlx(io: std.Io, dir: []const u8) bool {
    var buf: [1024]u8 = undefined;
    const m = std.fmt.bufPrint(&buf, "{s}/manifests", .{dir}) catch return false;
    if (std.Io.Dir.cwd().access(io, m, .{})) |_| return false else |_| {}
    const sioq0 = std.fmt.bufPrint(&buf, "{s}/model-00000.sioq", .{dir}) catch return false;
    if (std.Io.Dir.cwd().access(io, sioq0, .{})) |_| {
        return !isSioqV098Header(io, sioq0);
    } else |_| {}
    const idx = std.fmt.bufPrint(&buf, "{s}/model.safetensors.index.json", .{dir}) catch return false;
    if (std.Io.Dir.cwd().access(io, idx, .{})) |_| return true else |_| {}
    const one = std.fmt.bufPrint(&buf, "{s}/model.safetensors", .{dir}) catch return false;
    if (std.Io.Dir.cwd().access(io, one, .{})) |_| return true else |_| {}
    return false;
}
