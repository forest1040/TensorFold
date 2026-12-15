//! Process-wide atomic phase timers for SiOQ-Switch `load_ms` decomposition (Phase 0 & telemetry).
const std = @import("std");

pub const Phases = struct {
    plan_ms: u64 = 0,
    kernel_ms: u64 = 0,
    map_ms: u64 = 0,
    init_ms: u64 = 0,
    warm_ms: u64 = 0,
    residency_ms: u64 = 0,
    disk_read_bytes: u64 = 0,
};

var plan_ms: std.atomic.Value(u64) = .init(0);
var kernel_ms: std.atomic.Value(u64) = .init(0);
var map_ms: std.atomic.Value(u64) = .init(0);
var init_ms: std.atomic.Value(u64) = .init(0);
var warm_ms: std.atomic.Value(u64) = .init(0);
var residency_ms: std.atomic.Value(u64) = .init(0);
var disk_read_bytes: std.atomic.Value(u64) = .init(0);

pub fn reset() void {
    plan_ms.store(0, .release);
    kernel_ms.store(0, .release);
    map_ms.store(0, .release);
    init_ms.store(0, .release);
    warm_ms.store(0, .release);
    residency_ms.store(0, .release);
    disk_read_bytes.store(0, .release);
}

pub fn addPlanMs(ms: u64) void {
    _ = plan_ms.fetchAdd(ms, .acq_rel);
}
pub fn addKernelMs(ms: u64) void {
    _ = kernel_ms.fetchAdd(ms, .acq_rel);
}
pub fn addMapMs(ms: u64) void {
    _ = map_ms.fetchAdd(ms, .acq_rel);
}
pub fn addInitMs(ms: u64) void {
    _ = init_ms.fetchAdd(ms, .acq_rel);
}
pub fn addWarmMs(ms: u64) void {
    _ = warm_ms.fetchAdd(ms, .acq_rel);
}
pub fn addResidencyMs(ms: u64) void {
    _ = residency_ms.fetchAdd(ms, .acq_rel);
}
pub fn addDiskReadBytes(bytes: u64) void {
    _ = disk_read_bytes.fetchAdd(bytes, .acq_rel);
}

pub fn snapshot() Phases {
    return .{
        .plan_ms = plan_ms.load(.acquire),
        .kernel_ms = kernel_ms.load(.acquire),
        .map_ms = map_ms.load(.acquire),
        .init_ms = init_ms.load(.acquire),
        .warm_ms = warm_ms.load(.acquire),
        .residency_ms = residency_ms.load(.acquire),
        .disk_read_bytes = disk_read_bytes.load(.acquire),
    };
}
