//! Unit, isolation, security, auth-scope, and default-off tests for SiOQ-Switch server modules.
const std = @import("std");
const builtin = @import("builtin");
const auth_scope = @import("auth_scope.zig");
const switch_env = @import("sioq_switch_env.zig");
const types = @import("sioq_switch_types.zig");
const policy = @import("sioq_switch_policy.zig");
const kv_park = @import("sioq_kv_park.zig");
const lora_bank = @import("sioq_lora_bank.zig");
const prefetch = @import("model_switch_prefetch.zig");
const sched_mod = @import("sioq_switch_sched.zig");
const Server = @import("server.zig").Server;
const t = std.testing;

test "sioq_switch: default-off when TF_SIOQ_* env vars are unset" {
    const cfg = try switch_env.load();
    try t.expectEqual(@as(u32, 1), cfg.residency_slots);
    try t.expect(!cfg.keep_page_cache);
    try t.expect(cfg.standby_cap_gb == null);
    try t.expect(cfg.kv_dir == null);
    try t.expect(cfg.lora_bank_dir == null);
    try t.expect(!cfg.enabled());
    try t.expectEqual(@as(usize, 1), try policy.maxResidencySlots());
}

test "sioq_switch: auth scopes gate switch and adapter mutations while exposing read telemetry" {
    const unscoped = (try auth_scope.parseLabel("plain")).scopes;
    const infer = (try auth_scope.parseLabel("app[inference]")).scopes;
    const reader = (try auth_scope.parseLabel("obs[read]")).scopes;
    const switcher = (try auth_scope.parseLabel("ctl[switch]")).scopes;
    const admin = (try auth_scope.parseLabel("root[admin]")).scopes;

    for ([_][2][]const u8{
        .{ "POST", "/v1/switch" },
        .{ "POST", "/v1/switch/prefetch" },
        .{ "POST", "/v1/sioq/switch/config" },
        .{ "POST", "/v1/sioq/adapters/load" },
        .{ "DELETE", "/v1/sioq/adapters/my-lora" },
    }) |pair| {
        try t.expect(!auth_scope.allows(unscoped, pair[0], pair[1]));
        try t.expect(!auth_scope.allows(infer, pair[0], pair[1]));
        try t.expect(!auth_scope.allows(reader, pair[0], pair[1]));
        try t.expect(auth_scope.allows(switcher, pair[0], pair[1]));
        try t.expect(auth_scope.allows(admin, pair[0], pair[1]));
    }

    for ([_][]const u8{
        "/v1/sioq/switch/cost?model=foo",
        "/v1/sioq/switch/stats",
        "/v1/sioq/adapters",
    }) |path| {
        try t.expect(!auth_scope.allows(infer, "GET", path));
        try t.expect(auth_scope.allows(reader, "GET", path));
        try t.expect(auth_scope.allows(admin, "GET", path));
        try t.expect(auth_scope.allows(unscoped, "GET", path));
    }
}

test "sioq_switch: HostKvPark enforces key isolation, LRU budget, and pool hooks" {
    const Tracker = struct {
        var bytes: usize = 0;
        fn retain(n: usize) void {
            bytes += n;
        }
        fn release(n: usize) void {
            bytes -= n;
        }
    };
    Tracker.bytes = 0;
    var park = kv_park.HostKvPark.init(t.allocator, 1024, .{ .retain = Tracker.retain, .release = Tracker.release });
    defer {
        park.deinit();
        t.expectEqual(@as(usize, 0), Tracker.bytes) catch unreachable;
    }

    const w_sha: [32]u8 = @splat(0xAA);
    const l_sha: [32]u8 = @splat(0xBB);
    const k_base: kv_park.ParkKey = .{ .weights_sha256 = w_sha, .kv_layout_digest = l_sha, .adapter_salt = 0, .dynmoe_epoch = 1, .prefix_hash = 42 };
    const k_lora: kv_park.ParkKey = .{ .weights_sha256 = w_sha, .kv_layout_digest = l_sha, .adapter_salt = 999, .dynmoe_epoch = 1, .prefix_hash = 42 };
    const k_ep2: kv_park.ParkKey = .{ .weights_sha256 = w_sha, .kv_layout_digest = l_sha, .adapter_salt = 0, .dynmoe_epoch = 2, .prefix_hash = 42 };

    const p1: [512]u8 = @splat(1);
    const p2: [512]u8 = @splat(2);
    const p3: [512]u8 = @splat(3);
    try t.expect(try park.put(k_base, &p1, 32768));
    try t.expect(try park.put(k_lora, &p2, 32768));
    try t.expectEqual(@as(usize, 1024), Tracker.bytes);
    try t.expectEqualSlices(u8, &p1, park.get(k_base).?);
    try t.expectEqualSlices(u8, &p2, park.get(k_lora).?);
    try t.expect(park.get(k_ep2) == null);
    _ = park.get(k_base);
    try t.expect(try park.put(k_ep2, &p3, 32768));
    try t.expectEqual(@as(u64, 1), park.evictions);
    try t.expect(park.get(k_lora) == null);
    try t.expectEqualSlices(u8, &p3, park.get(k_ep2).?);
    try t.expectEqual(@as(u64, 16) << 30, kv_park.HostKvPark.defaultBudgetBytes(false, 256 << 30, 32 << 30));
    try t.expectEqual(@as(u64, 6) << 30, kv_park.HostKvPark.defaultBudgetBytes(true, 256 << 30, 256 << 30));
    try t.expectEqual(@as(u64, 0), kv_park.HostKvPark.defaultBudgetBytes(true, 128 << 30, 128 << 30));
}

test "sioq_switch: LoRA bank blocks traversal, symlink escape, invalid safetensors, and isolates KV salts" {
    const gpa = t.allocator;
    const io = t.io;
    try t.expect(lora_bank.Bank.isValidAlias("adapter-v1"));
    for ([_][]const u8{ "../etc/passwd", "/abs/path", "sub/dir", "..", ".", "a..b", "" }) |bad| {
        try t.expect(!lora_bank.Bank.isValidAlias(bad));
    }

    var bank = try lora_bank.Bank.init(gpa, io);
    defer bank.deinit();

    // Real safetensors header validation via core parser rejects malformed bytes.
    try t.expectError(error.InvalidAdapterFormat, bank.mountBytes("bad", 0, "not-safetensors", 0));

    // Symlink escape outside bank dir is refused by canonical containment check.
    if (comptime builtin.os.tag != .windows) {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "bank");
        try tmp.dir.writeFile(io, .{ .sub_path = "outside.safetensors", .data = "secret" });
        var root_buf: [std.fs.max_path_bytes]u8 = undefined;
        const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
        const bank_dir = try std.fs.path.join(gpa, &.{ root, "bank" });
        defer gpa.free(bank_dir);
        const outside = try std.fs.path.join(gpa, &.{ root, "outside.safetensors" });
        defer gpa.free(outside);
        const link = try std.fs.path.join(gpa, &.{ bank_dir, "escape.safetensors" });
        defer gpa.free(link);
        var bank_d = try tmp.dir.openDir(io, "bank", .{});
        defer bank_d.close(io);
        try bank_d.symLink(io, outside, "escape.safetensors", .{});
        try t.expectError(error.AdapterNotFound, lora_bank.Bank.resolveBankPath(gpa, io, bank_dir, "escape"));
        try t.expectError(error.InvalidAlias, lora_bank.Bank.resolveBankPath(gpa, io, bank_dir, "../outside"));
    }

    const hdr_x = "{\"layers.0.attn.B\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"layers.0.attn.s\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[16,24]}}";
    const hdr_y = "{\"layers.0.moe.B\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"layers.0.moe.s\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[16,24]}}";
    var bytes_x: [8 + hdr_x.len + 24]u8 = @splat(0x11);
    std.mem.writeInt(u64, bytes_x[0..8], hdr_x.len, .little);
    @memcpy(bytes_x[8 .. 8 + hdr_x.len], hdr_x);
    var bytes_y: [8 + hdr_y.len + 24]u8 = @splat(0x22);
    std.mem.writeInt(u64, bytes_y[0..8], hdr_y.len, .little);
    @memcpy(bytes_y[8 .. 8 + hdr_y.len], hdr_y);

    const mx = try bank.mountBytes("adapter-x", 0, &bytes_x, 4);
    try t.expectEqual(@as(u8, 1), mx.slot_id);
    const key = @import("ids.zig").Key.of("test-secret");
    const salt_x1 = lora_bank.Bank.kvSalt(&key, 0, mx.digest);

    const ref_x = bank.acquireRef("adapter-x").?;
    try t.expectEqual(@as(?u8, 1), bank.unmount("adapter-x"));
    try t.expectEqual(lora_bank.SlotState.draining, bank.slots[0].state.load(.acquire));
    const my = try bank.mountBytes("adapter-y", 0, &bytes_y, 3);
    try t.expectEqual(@as(u8, 2), my.slot_id);
    bank.releaseRef(ref_x.slot_id);
    try t.expectEqual(lora_bank.SlotState.free, bank.slots[0].state.load(.acquire));

    try t.expectEqual(@as(?u8, 2), bank.unmount("adapter-y"));
    const my_reused = try bank.mountBytes("adapter-y-reused", 0, &bytes_y, 2);
    try t.expectEqual(@as(u8, 1), my_reused.slot_id);
    try t.expect(salt_x1 != lora_bank.Bank.kvSalt(&key, 0, my_reused.digest));
    const mx_remount = try bank.mountBytes("adapter-x-remount", 0, &bytes_x, 2);
    try t.expectEqual(@as(u8, 2), mx_remount.slot_id);
    try t.expectEqual(salt_x1, lora_bank.Bank.kvSalt(&key, 0, mx_remount.digest));

    var slot = &bank.slots[0];
    for (0..12) |_| slot.noteDraftAcceptance(1, 7);
    try t.expectEqual(lora_bank.DraftMode.off, slot.draft_mode);
    for (0..25) |_| slot.noteDraftAcceptance(6, 7);
    try t.expectEqual(lora_bank.DraftMode.full, slot.draft_mode);
}

test "sioq_switch: Waiter inline errors, priority subqueues, feasibility, quantum, and fairness" {
    var w_err: types.Waiter = .{ .model_idx = 0, .sla = .interactive, .arrive_ns = 0, .est_service_s = 1.0, .est_prefill_s = 0.1 };
    w_err.setErr("switch_failed", "out of memory on candidate");
    try t.expectEqualStrings("switch_failed", w_err.err_code);
    try t.expectEqualStrings("out of memory on candidate", w_err.errMsg());

    var dummy_srv: Server = undefined;
    dummy_srv.switch_state = null;
    dummy_srv.switch_sched = null;
    var sc: sched_mod.Scheduler = .{
        .gpa = t.allocator,
        .io = t.io,
        .srv = &dummy_srv,
        .policy = .bw_umb,
        .dwell_mult = 1.0,
        .max_batch = 4,
    };
    sc.models[0] = .{ .dir = @constCast("/m/a"), .alias = @constCast("model-a"), .weight_bytes = 32 << 30 };
    sc.models[1] = .{ .dir = @constCast("/m/b"), .alias = @constCast("model-b"), .weight_bytes = 180 << 30 };
    sc.model_count = 2;
    sc.current_idx = 0;
    sc.round_visited[0] = true;

    var w_batch: types.Waiter = .{ .model_idx = 0, .sla = .batch, .arrive_ns = 10, .est_service_s = 10.0, .est_prefill_s = 0.2, .fifo_seq = 1 };
    var w_agent: types.Waiter = .{ .model_idx = 0, .sla = .agent, .arrive_ns = 20, .est_service_s = 4.0, .est_prefill_s = 0.2, .fifo_seq = 2 };
    var w_inter: types.Waiter = .{ .model_idx = 0, .sla = .interactive, .arrive_ns = 30, .est_service_s = 1.5, .est_prefill_s = 0.1, .fifo_seq = 3 };
    sc.pushQueue(&w_batch, false);
    sc.pushQueue(&w_agent, false);
    sc.pushQueue(&w_inter, false);
    try t.expectEqual(@as(?*types.Waiter, &w_inter), sc.popQueuePriority(0));
    try t.expectEqual(@as(?*types.Waiter, &w_agent), sc.popQueuePriority(0));
    try t.expectEqual(@as(?*types.Waiter, &w_batch), sc.popQueuePriority(0));
    try t.expectEqual(@as(?*types.Waiter, null), sc.popQueuePriority(0));

    sc.cost_ewma_s[0][1] = 32.0;
    var w_infeas: types.Waiter = .{ .model_idx = 1, .sla = .interactive, .arrive_ns = 0, .est_service_s = 1.5, .est_prefill_s = 0.2 };
    sc.pushQueue(&w_infeas, false);
    try t.expect(!policy.waveUtility(sc.viewLocked(), 1, 5 * std.time.ns_per_s).feasible_urgent);

    sc.last_switch_cost_s = 10.0;
    sc.served_lane_s = 3.0;
    sc.last_switch_ns = 0;
    sc.pushQueue(&w_batch, false);
    try t.expectEqual(@as(?usize, 0), policy.selectNextModel(sc.viewLocked(), 5 * std.time.ns_per_s));

    sc.served_lane_s = 10.5;
    try t.expectEqual(@as(?usize, 1), policy.selectNextModel(sc.viewLocked(), 12 * std.time.ns_per_s));
}

test "sioq_switch: parseSwitchBody validates model and preempt fields" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = prefetch.parseSwitchBody(a, "{\"model\":\"model-b\",\"preempt\":true}");
    try t.expectEqualStrings("model-b", ok.ok.model);
    try t.expect(ok.ok.preempt);
    try t.expect(prefetch.parseSwitchBody(a, "{\"model\":\"model-b\",\"preempt\":\"yes\"}") == .bad);
    try t.expect(prefetch.parseSwitchBody(a, "{}") == .bad);
}
