//! HIP non-loading switch admission planner and process-owned allocation ledger (R3 W4 — AMD Strix Halo gfx1151).
//! - Computes `owned()` exclusively from process alloc/free counters (`hip.memory.usage(false)`), NEVER `hipMemGetInfo`.
//! - Bounds UMA capacity by `min(MemAvailable_or_MemTotal, mem_info_vram_total + mem_info_gtt_total)`.
//! - Accounts for `.sioq` + `.safetensors` shards, drafter weights, scratch, and real KV pool floor.
const std = @import("std");
const hip = @import("hip");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;

/// HIP process-owned allocation ledger with R3 N1 named process-pool attribution.
pub fn owned() api.Owned {
    const u = hip.usage(false);
    return .{
        .device = u.device,
        .host = u.host,
        .pools_device = u.pools_device,
        .pools_host = u.pools_host,
    };
}

fn dirWeightBytes(io: std.Io, dir_path: []const u8) u64 {
    return hip.admission.weightBytes(io, dir_path);
}

fn readProcMemInfo(a: Allocator, io: std.Io) ?hip.admission.MemInfo {
    const text = std.Io.Dir.cwd().readFileAlloc(io, "/proc/meminfo", a, .limited(1 << 20)) catch return null;
    defer a.free(text);
    return hip.admission.meminfo(text);
}

/// Non-loading HIP switch admission plan (Strix Halo UMA + discrete ROCm GPUs).
pub fn plan(a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Plan {
    if (asked.tp > 1 or asked.rank > 0) {
        problem.* = "HIP SiOQ-Switch supports --tp 1 only";
        return null;
    }
    const weight_bytes = dirWeightBytes(io, asked.dir);
    if (weight_bytes == 0) {
        problem.* = "candidate checkpoint directory has no .sioq or .safetensors weight shards";
        return null;
    }
    var drafter_bytes: u64 = 0;
    if (asked.drafter) |ddir| if (asked.drafts) {
        drafter_bytes = dirWeightBytes(io, ddir);
    };

    var rt = hip.Runtime.open() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "no HIP runtime available for switch planning ({s})", .{@errorName(e)});
        return null;
    };
    defer rt.close();

    const dev_id: c_int = if (asked.device) |d| @intCast(d) else 0;
    const ctx = hip.Context.init(&rt, dev_id) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "failed to open HIP device {d} for switch planning ({s})", .{ dev_id, @errorName(e) });
        return null;
    };
    const integrated = (ctx.attribute(.integrated) catch 0) != 0;
    const owned_now = owned();

    var capacity: u64 = 0;
    var available: u64 = 0;
    var reserve: u64 = @as(u64, 4) << 30;
    if (integrated) {
        // Strix Halo / ROCm APU UMA: NEVER rely on hipMemGetInfo alone!
        // Bound capacity by min(host MemTotal, vram_total + gtt_total) and free by min(MemAvailable, sysfs_free).
        const vram_tot = hip.admission.vramBytes(a, io, ctx) orelse 0;
        const gtt_tot = hip.admission.gttTotalBytes(a, io, ctx) orelse 0;
        const vram_used = hip.admission.vramUsedBytes(a, io, ctx) orelse 0;
        const gtt_used = hip.admission.gttUsedBytes(a, io, ctx) orelse 0;
        const sysfs_tot = vram_tot +| gtt_tot;
        const sysfs_free = (vram_tot -| vram_used) +| (gtt_tot -| gtt_used);
        const host_mem = readProcMemInfo(a, io);
        if (host_mem) |hm| {
            capacity = if (sysfs_tot > 0) @min(hm.total, sysfs_tot) else hm.total;
            available = if (sysfs_tot > 0) @min(hm.available, sysfs_free) else hm.available;
        } else if (sysfs_tot > 0) {
            capacity = sysfs_tot;
            available = sysfs_free;
        } else {
            const card = ctx.memInfo() catch {
                problem.* = "cannot read HIP UMA memory capacity from sysfs or /proc/meminfo";
                return null;
            };
            capacity = card.total;
            available = card.free;
        }
        reserve = @as(u64, 6) << 30;
    } else {
        const card = ctx.memInfo() catch {
            problem.* = "cannot read discrete HIP device memory";
            return null;
        };
        capacity = card.total;
        available = card.free;
        reserve = @as(u64, 1) << 30;
    }

    const native_ctx = hip.admission.modelContext(a, io, asked.dir);
    const ctx_u64: u64 = if (asked.context) |c| (if (c > 0) @intCast(c) else if (native_ctx > 0) @intCast(native_ctx) else 16384) else 16384;
    const parallel_u64: u64 = @max(@as(u64, 1), @as(u64, asked.lanes));
    const scratch_bytes: u64 = @max(@as(u64, 512) << 20, weight_bytes / 32);
    const kv_floor_bytes: u64 = @min(@as(u64, 8) << 30, ctx_u64 * 32 * 1024 * @min(parallel_u64, 4));
    const total_need: u64 = weight_bytes +| drafter_bytes +| scratch_bytes +| kv_floor_bytes;

    return .{
        .open = asked,
        .context = ctx_u64,
        .weights = weight_bytes,
        .device_need = total_need,
        .device = .{
            .capacity = capacity,
            .available = available,
            .owned = owned_now.device,
            .reserve = reserve,
        },
        .host = .{
            .capacity = capacity,
            .available = available,
            .owned = owned_now.host,
            .reserve = 0,
        },
        .release = .hip_process_ledger,
        .persistent = .{ .device = drafter_bytes, .host = 0 },
    };
}
