//! Process-wide Linux pre-pin CPU affinity mask and pinned-core slots for worker-pool restoration.
const std = @import("std");
const builtin = @import("builtin");

const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};

pub const Role = enum(u8) { plan, roce, bulk };

const role_count = @typeInfo(Role).@"enum".field_names.len;

const State = if (is_linux) struct {
    const CpuSet = linux.cpu_set_t;
    const word_bits = @bitSizeOf(usize);
    const cpu_bits: usize = @sizeOf(CpuSet) * 8;
    const empty: u8 = 0;
    const capturing: u8 = 1;
    const ready: u8 = 2;

    var saved_state: std.atomic.Value(u8) = .init(empty);
    var saved_mask: CpuSet = @splat(0);
    var pinned: [role_count]std.atomic.Value(i32) = .{ .init(-1), .init(-1), .init(-1) };

    fn current() ?CpuSet {
        var set: CpuSet = @splat(0);
        if (linux.errno(linux.sched_getaffinity(0, @sizeOf(CpuSet), &set)) != .SUCCESS) return null;
        return set;
    }

    fn countBits(mask: CpuSet) usize {
        var n: usize = 0;
        for (mask) |w| n += @popCount(w);
        return n;
    }
} else struct {};

pub const Mask = if (is_linux) State.CpuSet else void;

/// Captures the calling thread's allowed CPU mask once, prior to single-core pinning (no-op off Linux).
pub fn captureAllowedOnce() void {
    if (comptime !is_linux) return;
    if (State.saved_state.load(.acquire) == State.ready) return;
    if (State.saved_state.cmpxchgStrong(State.empty, State.capturing, .acq_rel, .acquire) != null) {
        while (State.saved_state.load(.acquire) == State.capturing) std.atomic.spinLoopHint();
        return;
    }
    if (State.current()) |set| {
        State.saved_mask = set;
        State.saved_state.store(State.ready, .release);
    } else {
        State.saved_state.store(State.empty, .release);
    }
}

/// Records the CPU that `role` successfully pinned itself to (no-op off Linux or out of range).
pub fn recordPinned(role: Role, cpu: u32) void {
    if (comptime !is_linux) return;
    if (cpu >= State.cpu_bits) return;
    State.pinned[@backingInt(role)].store(@intCast(cpu), .release);
}

/// Clears `role`'s recorded pinned CPU after its thread stops or setup rolls back (no-op off Linux).
pub fn clearPinned(role: Role) void {
    if (comptime !is_linux) return;
    State.pinned[@backingInt(role)].store(-1, .release);
}

/// Returns the recorded pinned CPU for each role, or null when unpinned.
pub fn pinnedCpus() [role_count]?u32 {
    var out: [role_count]?u32 = @splat(null);
    if (comptime !is_linux) return out;
    for (0..role_count) |i| {
        const v = State.pinned[i].load(.acquire);
        if (v >= 0) out[i] = @intCast(v);
    }
    return out;
}

/// Returns the saved pre-pin mask if captured, otherwise null (always null off Linux).
pub fn savedMask() ?Mask {
    if (comptime !is_linux) return null;
    return if (State.saved_state.load(.acquire) == State.ready) State.saved_mask else null;
}

/// Returns `base` minus `exclude`, or null when fewer than 2 CPUs remain.
pub fn workerMask(base: Mask, exclude: []const ?u32) ?Mask {
    if (comptime !is_linux) return null;
    var out = base;
    for (exclude) |maybe| {
        const cpu = maybe orelse continue;
        if (cpu < State.cpu_bits) out[cpu / State.word_bits] &= ~(@as(usize, 1) << @intCast(cpu % State.word_bits));
    }
    return if (State.countBits(out) >= 2) out else null;
}

/// Best-effort restores a worker thread's allowed CPUs minus pinned roles when >= 2 remain (no-op off Linux).
pub fn restoreWorker() void {
    if (comptime !is_linux) return;
    const saved = savedMask();
    const excl = pinnedCpus();
    var any_excl = false;
    for (excl) |c| if (c != null) {
        any_excl = true;
        break;
    };
    if (saved == null and !any_excl) return;
    const base = saved orelse (State.current() orelse return);
    const next = workerMask(base, &excl) orelse return;
    _ = linux.syscall3(.sched_setaffinity, 0, @sizeOf(Mask), @intFromPtr(&next));
}
