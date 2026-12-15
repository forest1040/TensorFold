//! Metal non-loading switch admission planner and device allocation ledger (`POST /v1/switch`).
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;

/// Metal process device allocation ledger for live model switching.
pub fn owned() api.Owned {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return .{};
    defer device.deinit();
    return .{ .device = device.allocated(), .host = 0 };
}

const c_sysctl = if (@import("builtin").os.tag == .macos) struct {
    extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*const anyopaque, newlen: usize) c_int;
} else struct {};

fn readSysctlU64(name: [*:0]const u8) u64 {
    if (@import("builtin").os.tag != .macos) return 0;
    var val: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (c_sysctl.sysctlbyname(name, &val, &len, null, 0) == 0) return val;
    var val32: u32 = 0;
    len = @sizeOf(u32);
    if (c_sysctl.sysctlbyname(name, &val32, &len, null, 0) == 0) return val32;
    return 0;
}

/// Computes macOS safe wired ceiling: min(working_set, iogpu.wired_limit_mb, max(70% RAM, operator_limit_bytes)).
/// Defaults to 70% RAM when no operator limit is set; never exceeds iogpu.wired_limit_mb or Metal working_set.
pub fn safeWiredCap(working_set: u64, total_ram: u64, wired_limit_mb: u64) u64 {
    return safeWiredCapWithLimit(working_set, total_ram, wired_limit_mb, 0);
}

pub fn safeWiredCapWithLimit(working_set: u64, total_ram: u64, wired_limit_mb: u64, operator_limit_bytes: u64) u64 {
    var cap = working_set;
    if (wired_limit_mb > 0) cap = @min(cap, wired_limit_mb * (1 << 20));
    if (total_ram > 0) {
        const default_70 = (total_ram * 70) / 100;
        const soft_cap = if (operator_limit_bytes > 0) @max(default_70, operator_limit_bytes) else default_70;
        cap = @min(cap, soft_cap);
    }
    return cap;
}

fn readOperatorLimitBytes() u64 {
    for ([_][:0]const u8{ "TF_METAL_WIRED_CAP_GB", "GLM_LOAD_LIMIT_GB" }) |name| {
        if (platform.c.getenv(name)) |ptr| {
            const trimmed = std.mem.trim(u8, std.mem.span(ptr), " \t\r\n");
            if (std.fmt.parseFloat(f64, trimmed)) |gb| {
                if (gb > 0 and gb < 4096) return @intFromFloat(gb * 1_000_000_000.0);
            } else |_| {}
        }
    }
    return 0;
}

/// Real Metal KV pool estimate accounting for context length and --parallel (fixes Draft 1 4 GiB underpricing).
pub fn estimateKvBytes(ctx_tokens: u64, parallel: u64) u64 {
    // 30 KiB/token measured across 1M-context MLA/GQA pools (~28.6 GiB per 1M pool).
    const per_tok: u64 = 30 * 1024;
    const eff_lanes: u64 = @max(@as(u64, 1), @min(parallel, 8));
    // Shared paged KV pool scales sub-linearly with --parallel (1 full window + 25% per extra lane).
    const scaled_tok = ctx_tokens +| ((ctx_tokens * (eff_lanes - 1)) / 4);
    return @max(@as(u64, 512) << 20, scaled_tok *| per_tok);
}

/// Non-loading Metal switch admission plan: sums checkpoint shard bytes + real KV + drafter against safe wired cap.
pub fn plan(a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Plan {
    _ = a;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch {
        problem.* = "no Metal device available for switch planning";
        return null;
    };
    defer device.deinit();
    var dir = std.Io.Dir.openDirAbsolute(io, asked.dir, .{ .iterate = true }) catch {
        problem.* = "candidate checkpoint directory could not be opened";
        return null;
    };
    defer dir.close(io);
    var weight_bytes: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".sioq") and !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (dir.statFile(io, entry.name, .{})) |st| weight_bytes +|= st.size else |_| {}
    }
    var drafter_bytes: u64 = 0;
    if (asked.drafter) |ddir| if (asked.drafts) {
        if (std.Io.Dir.openDirAbsolute(io, ddir, .{ .iterate = true })) |*dd_val| {
            var dd = dd_val.*;
            defer dd.close(io);
            var dit = dd.iterate();
            while (dit.next(io) catch null) |entry| {
                if (entry.kind != .file) continue;
                if (!std.mem.endsWith(u8, entry.name, ".sioq") and !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
                if (dd.statFile(io, entry.name, .{})) |st| drafter_bytes +|= st.size else |_| {}
            }
        } else |_| {}
    };
    const working = device.maxWorkingSet();
    const total_ram = std.process.totalSystemMemory() catch working;
    const wired_mb = readSysctlU64("iogpu.wired_limit_mb");
    const safe_cap = safeWiredCapWithLimit(working, total_ram, wired_mb, readOperatorLimitBytes());
    const alloc_now = device.allocated();
    // safe_cap already enforces the 70% RAM / iogpu.wired_limit_mb ceiling; keep a 4 GiB switch margin
    // rather than double-subtracting 16 GiB so 164 GiB models that boot at startup can switch back cleanly.
    const reserve = @max(platform.memory_policy.margin, @as(u64, 4) << 30);
    const ctx_u64: u64 = if (asked.context) |c| (if (c > 0) @intCast(c) else 8192) else 8192;
    const parallel_u64: u64 = @max(@as(u64, 1), @as(u64, asked.lanes));
    const scratch_bytes: u64 = @max(@as(u64, 512) << 20, weight_bytes / 40);
    const kv_floor_bytes: u64 = estimateKvBytes(ctx_u64, parallel_u64);
    const total_need: u64 = weight_bytes +| drafter_bytes +| scratch_bytes +| kv_floor_bytes;
    return .{
        .open = asked,
        .context = ctx_u64,
        .weights = weight_bytes,
        .device_need = total_need,
        .device = .{
            .capacity = safe_cap,
            .available = safe_cap -| alloc_now,
            .owned = alloc_now,
            .limit = safe_cap,
            .reserve = reserve,
        },
        .host = .{ .capacity = total_ram, .available = total_ram -| alloc_now, .owned = 0, .reserve = 0 },
        .release = .metal_device_ledger,
        .persistent = .{ .device = (@as(u64, 1) << 30) +| drafter_bytes, .host = 0 },
    };
}
