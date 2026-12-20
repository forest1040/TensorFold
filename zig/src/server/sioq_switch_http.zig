//! HTTP handlers for SiOQ-Switch control, adapter, and scheduler-routed inference endpoints.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const log = @import("log.zig");
const routes = @import("routes.zig");
const http_body = @import("http_body.zig");
const request_gate = @import("request_gate.zig");
const openai = @import("openai.zig");
const ClientOut = @import("openai_client.zig").ClientOut;
const anthropic = @import("anthropic.zig");
const responses = @import("responses.zig");
const auth_scope = @import("auth_scope.zig");
const auth_scope_reply = @import("auth_scope_reply.zig");
const cancel_ids = @import("cancel_ids.zig");
const errors = @import("errors.zig");
const prefetch = @import("model_switch_prefetch.zig");
const types = @import("sioq_switch_types.zig");
const policy_mod = @import("sioq_switch_policy.zig");
const lora_bank = @import("sioq_lora_bank.zig");
const Scheduler = @import("sioq_switch_sched.zig").Scheduler;
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;

fn requireControlAuth(srv: *Server, conn: *Conn, a: Allocator, what: []const u8) bool {
    const keyed = if (srv.keys) |k| k.enabled() else false;
    if (keyed) {
        if (!auth_scope.maySwitch(conn.key_scopes)) {
            auth_scope_reply.deny(conn, false, .route);
            return false;
        }
        return true;
    }
    if (!cancel_ids.allowed(false, conn)) {
        const msg = std.fmt.allocPrint(a, "without API keys, only a direct loopback caller may {s}", .{what}) catch return false;
        routes.sendValue(conn, a, 403, routes.errorValue(a, msg, "permission_error", "loopback_only") catch return false);
        return false;
    }
    return true;
}

fn sendPre200Refusal(conn: *Conn, a: Allocator, is_anthropic: bool, msg: []const u8, code: []const u8, eta_s: u64, resident: []const u8) void {
    const body_val = if (is_anthropic) blk: {
        const inner = json.newObject(a) catch return;
        inner.put(a, "type", .{ .string = "overloaded_error" }) catch return;
        inner.put(a, "message", .{ .string = msg }) catch return;
        const o = json.newObject(a) catch return;
        o.put(a, "type", .{ .string = "error" }) catch return;
        o.put(a, "error", .{ .object = inner }) catch return;
        break :blk Value{ .object = o };
    } else (routes.errorValue(a, msg, "server_error", code) catch return);
    const body = json.stringify(a, body_val, .{}) catch return;
    conn.close = true;
    conn.startResponse(503, null) catch return;
    conn.addHeader("Content-Type", "application/json") catch return;
    var retry_buf: [24]u8 = undefined;
    conn.addHeader("Retry-After", std.fmt.bufPrint(&retry_buf, "{d}", .{@max(@as(u64, 1), eta_s)}) catch "5") catch return;
    var eta_buf: [24]u8 = undefined;
    conn.addHeader("X-SiOQ-Switch-Eta-Ms", std.fmt.bufPrint(&eta_buf, "{d}", .{eta_s * 1000}) catch "5000") catch return;
    conn.addHeader("X-SiOQ-Resident", resident) catch return;
    var len_buf: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len_buf, "{d}", .{body.len}) catch return) catch return;
    conn.addHeader("Connection", "close") catch return;
    conn.finish(body) catch {};
}

fn checkPreAdmission(sc: *Scheduler, conn: *Conn, a: Allocator, target_idx: usize, sla: types.SlaClass, is_anthropic: bool) bool {
    sc.mutex.lockUncancelable(sc.io);
    const cur = sc.current_idx;
    const is_same = (target_idx == cur);
    const cur_pinned = sc.models[cur].pinned;
    const cur_bytes = sc.models[cur].weight_bytes;
    const tgt_bytes = sc.models[target_idx].weight_bytes;
    const ratio_guard = sc.evict_ratio_guard;
    const c_sw = policy_mod.estSwitchS(sc.viewLocked(), cur, target_idx);
    const cur_alias = sc.models[cur].alias;
    const fail_fast = sc.fail_fast_503 or (if (conn.header("x-sioq-fail-fast")) |h| std.mem.eql(u8, h, "1") else false);
    sc.mutex.unlock(sc.io);

    if (is_same) return true;
    if (cur_pinned) {
        sc.mutex.lockUncancelable(sc.io);
        sc.pin_vetoes += 1;
        sc.mutex.unlock(sc.io);
        sendPre200Refusal(conn, a, is_anthropic, "resident model is pinned on this node", "pinned_resident", @intFromFloat(@ceil(c_sw)), cur_alias);
        return false;
    }
    if (ratio_guard > 0.0 and tgt_bytes > 0 and cur_bytes > 0) {
        const ratio = @as(f64, @floatFromInt(cur_bytes)) / @as(f64, @floatFromInt(tgt_bytes));
        if (ratio > ratio_guard and sla != .interactive) {
            sc.mutex.lockUncancelable(sc.io);
            sc.pin_vetoes += 1;
            sc.mutex.unlock(sc.io);
            sendPre200Refusal(conn, a, is_anthropic, "resident model exceeds eviction size-ratio guard", "pinned_resident", @intFromFloat(@ceil(c_sw)), cur_alias);
            return false;
        }
    }
    if (fail_fast and c_sw > sla.deadlineS()) {
        sc.mutex.lockUncancelable(sc.io);
        sc.fast_fails_503 += 1;
        sc.mutex.unlock(sc.io);
        sendPre200Refusal(conn, a, is_anthropic, "model switch time exceeds SLA deadline on this node", "switch_infeasible", @intFromFloat(@ceil(c_sw)), cur_alias);
        return false;
    }
    return true;
}

fn maxTokensField(body: Value) ?i64 {
    if (body != .object) return null;
    const mt = body.get("max_completion_tokens") orelse body.get("max_tokens") orelse return null;
    return mt.int64();
}

/// Handles `GET /v1/sioq/switch/cost`.
pub fn getCost(srv: *Server, conn: *Conn, a: Allocator) void {
    const sc = srv.switch_sched orelse return routes.unknown(conn, a);
    sc.mutex.lockUncancelable(sc.io);
    defer sc.mutex.unlock(sc.io);
    const now_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds();
    const view = sc.viewLocked();
    const o = json.newObject(a) catch return;
    o.put(a, "object", .{ .string = "sioq_switch_cost" }) catch return;
    o.put(a, "sioq_only", .{ .bool = true }) catch return;
    o.put(a, "active_model", .{ .string = sc.models[sc.current_idx].alias }) catch return;
    o.put(a, "gate", .{ .string = @tagName(sc.gate) }) catch return;
    o.put(a, "active_lanes", json.intValue(a, sc.active_count) catch return) catch return;
    o.put(a, "max_lanes", json.intValue(a, sc.max_batch) catch return) catch return;
    o.put(a, "pinned", .{ .bool = sc.models[sc.current_idx].pinned }) catch return;
    o.put(a, "switch_epoch", json.intValue(a, sc.switch_epoch.load(.acquire)) catch return) catch return;
    const as_of_ms: u64 = @intCast(@max(@as(i128, 0), @divTrunc(std.Io.Clock.real.now(sc.io).toNanoseconds(), std.time.ns_per_ms)));
    o.put(a, "as_of_ms", json.intValue(a, as_of_ms) catch return) catch return;
    if (sc.switching_to) |st| {
        o.put(a, "switching_to", .{ .string = sc.models[st].alias }) catch return;
        const elapsed_ms = prefetch.nsToMs(now_ns - sc.switch_start_ns);
        const est_ms: u64 = @intFromFloat(policy_mod.estSwitchS(view, sc.current_idx, st) * 1000.0);
        o.put(a, "eta_ms", json.intValue(a, est_ms -| elapsed_ms) catch return) catch return;
    } else {
        o.put(a, "switching_to", .null) catch return;
        o.put(a, "eta_ms", json.intValue(a, @as(u64, 0)) catch return) catch return;
    }
    const models_obj = json.newObject(a) catch return;
    for (0..sc.model_count) |m| {
        const mo = json.newObject(a) catch return;
        const is_res = (m == sc.current_idx);
        const c_sw_s = policy_mod.estSwitchS(view, sc.current_idx, m);
        const c_sw_ms: u64 = @intFromFloat(c_sw_s * 1000.0);
        const qd = policy_mod.modelQLen(view, m);
        const est_q_ms: u64 = @intFromFloat(@as(f64, @floatFromInt(qd)) * sc.models[m].emp_service_s[1] * 1000.0 / @as(f64, @floatFromInt(@max(@as(usize, 1), sc.max_batch))));
        mo.put(a, "resident", .{ .bool = is_res }) catch return;
        mo.put(a, "pinned", .{ .bool = sc.models[m].pinned }) catch return;
        mo.put(a, "weight_bytes", json.intValue(a, sc.models[m].weight_bytes) catch return) catch return;
        mo.put(a, "est_switch_ms", json.intValue(a, c_sw_ms) catch return) catch return;
        mo.put(a, "queue_depth", json.intValue(a, qd) catch return) catch return;
        mo.put(a, "est_ttft_ms", json.intValue(a, c_sw_ms + est_q_ms + 250) catch return) catch return;
        mo.put(a, "interactive_feasible", .{ .bool = c_sw_s <= types.SlaClass.interactive.deadlineS() and !(!is_res and sc.models[sc.current_idx].pinned) }) catch return;
        models_obj.put(a, sc.models[m].alias, .{ .object = mo }) catch return;
    }
    o.put(a, "models", .{ .object = models_obj }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// Handles `GET /v1/sioq/switch/stats`.
pub fn getStats(srv: *Server, conn: *Conn, a: Allocator) void {
    const sc = srv.switch_sched orelse return routes.unknown(conn, a);
    sc.mutex.lockUncancelable(sc.io);
    defer sc.mutex.unlock(sc.io);
    const o = json.newObject(a) catch return;
    o.put(a, "object", .{ .string = "sioq_switch_scheduler_stats" }) catch return;
    o.put(a, "sioq_only", .{ .bool = true }) catch return;
    o.put(a, "policy", .{ .string = @tagName(sc.policy) }) catch return;
    o.put(a, "gate", .{ .string = @tagName(sc.gate) }) catch return;
    o.put(a, "current_model", .{ .string = sc.models[sc.current_idx].alias }) catch return;
    o.put(a, "kappa", .{ .float = sc.dwell_mult }) catch return;
    o.put(a, "switches", json.intValue(a, sc.switches) catch return) catch return;
    o.put(a, "switch_time_total_ms", json.intValue(a, sc.switch_time_total_ms) catch return) catch return;
    o.put(a, "prefetches", json.intValue(a, sc.prefetches) catch return) catch return;
    o.put(a, "fast_fails_503", json.intValue(a, sc.fast_fails_503) catch return) catch return;
    o.put(a, "pin_vetoes", json.intValue(a, sc.pin_vetoes) catch return) catch return;
    o.put(a, "peer_drops", json.intValue(a, sc.peer_drops) catch return) catch return;
    o.put(a, "requests_completed", json.intValue(a, sc.requests_completed) catch return) catch return;
    o.put(a, "interactive_completed", json.intValue(a, sc.interactive_completed) catch return) catch return;
    o.put(a, "interactive_sla_pass", json.intValue(a, sc.interactive_sla_pass) catch return) catch return;
    o.put(a, "kv_park_evictions", json.intValue(a, sc.kv_park_evictions.load(.acquire)) catch return) catch return;
    o.put(a, "kv_park_restores", json.intValue(a, sc.kv_park_restores.load(.acquire)) catch return) catch return;
    const mlist = a.alloc(Value, sc.model_count) catch return;
    for (0..sc.model_count) |i| mlist[i] = .{ .string = sc.models[i].alias };
    o.put(a, "models", .{ .array = mlist }) catch return;
    const n_hist = @min(sc.switch_hist_count, sc.switch_hist.len);
    const start_hist = if (sc.switch_hist_count > sc.switch_hist.len) sc.switch_hist_count - sc.switch_hist.len else 0;
    const hlist = a.alloc(Value, n_hist) catch return;
    for (0..n_hist) |i| {
        const r = sc.switch_hist[(start_hist + i) % sc.switch_hist.len];
        const ho = json.newObject(a) catch return;
        ho.put(a, "from", .{ .string = sc.models[r.from_idx].alias }) catch return;
        ho.put(a, "to", .{ .string = sc.models[r.to_idx].alias }) catch return;
        ho.put(a, "preempt", .{ .bool = r.preempt }) catch return;
        prefetch.appendTiming(a, ho, r.timing) catch return;
        hlist[i] = .{ .object = ho };
    }
    o.put(a, "switch_history", .{ .array = hlist }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// Handles `POST /v1/sioq/switch/config`.
pub fn postConfig(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) void {
    const sc = srv.switch_sched orelse return routes.unknown(conn, a);
    if (!requireControlAuth(srv, conn, a, "reconfigure the SiOQ switch scheduler")) return;
    const parsed = json.parse(a, raw) catch return routes.sendValue(conn, a, 400, routes.errorValue(a, "invalid json", "invalid_request_error", "invalid_request") catch return);
    const v = switch (parsed) {
        .ok => |x| x,
        .err => return routes.sendValue(conn, a, 400, routes.errorValue(a, "invalid json", "invalid_request_error", "invalid_request") catch return),
    };
    sc.mutex.lockUncancelable(sc.io);
    defer sc.mutex.unlock(sc.io);
    if (v == .object) {
        if (v.get("policy")) |pv| if (pv == .string) {
            if (types.Policy.parse(pv.string)) |pol| sc.policy = pol;
        };
        if (v.get("kappa")) |kv| if (kv.float64()) |kf| if (kf >= 0.0 and kf <= 10.0) {
            sc.dwell_mult = kf;
        };
        if (v.get("fail_fast_503")) |ff| if (ff == .bool) {
            sc.fail_fast_503 = ff.bool;
        };
        if (v.get("evict_ratio_guard")) |rg| if (rg.float64()) |rf| if (rf >= 0.0 and rf <= 100.0) {
            sc.evict_ratio_guard = rf;
        };
        if (v.get("pin_model")) |pm| {
            for (0..sc.model_count) |i| sc.models[i].pinned = false;
            if (pm == .string and pm.string.len > 0) {
                for (0..sc.model_count) |i| {
                    if (std.mem.eql(u8, sc.models[i].alias, pm.string) or std.mem.eql(u8, sc.models[i].dir, pm.string)) {
                        sc.models[i].pinned = true;
                    }
                }
            }
        }
        if (v.get("reset")) |rv| if (rv == .bool and rv.bool) {
            sc.switches = 0;
            sc.switch_time_total_ms = 0;
            sc.prefetches = 0;
            sc.fast_fails_503 = 0;
            sc.pin_vetoes = 0;
            sc.peer_drops = 0;
            sc.requests_completed = 0;
            sc.interactive_completed = 0;
            sc.interactive_sla_pass = 0;
            sc.switch_hist_count = 0;
            sc.served_lane_s = 0.0;
            sc.completed_in_visit = 0;
            sc.last_switch_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds();
            sc.last_switch_cost_s = 0.0;
        };
    }
    const o = json.newObject(a) catch return;
    o.put(a, "ok", .{ .bool = true }) catch return;
    o.put(a, "policy", .{ .string = @tagName(sc.policy) }) catch return;
    o.put(a, "current_model", .{ .string = sc.models[sc.current_idx].alias }) catch return;
    o.put(a, "kappa", .{ .float = sc.dwell_mult }) catch return;
    o.put(a, "fail_fast_503", .{ .bool = sc.fail_fast_503 }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// Handles `GET /v1/sioq/adapters`.
pub fn getAdapters(srv: *Server, conn: *Conn, a: Allocator) void {
    const sc = srv.switch_sched orelse return routes.unknown(conn, a);
    const bank = &sc.lora_bank;
    bank.mutex.lockUncancelable(bank.io);
    defer bank.mutex.unlock(bank.io);
    bank.reapDrainingLocked();
    const o = json.newObject(a) catch return;
    o.put(a, "object", .{ .string = "sioq_lora_bank" }) catch return;
    o.put(a, "max_slots", json.intValue(a, lora_bank.max_slots) catch return) catch return;
    var items: std.ArrayListUnmanaged(Value) = .empty;
    for (&bank.slots) |*slot| {
        const st = slot.state.load(.acquire);
        if (st == .free) continue;
        const so = json.newObject(a) catch return;
        so.put(a, "slot", json.intValue(a, slot.id) catch return) catch return;
        so.put(a, "alias", .{ .string = a.dupe(u8, slot.alias()) catch return }) catch return;
        so.put(a, "state", .{ .string = @tagName(st) }) catch return;
        so.put(a, "kind", .{ .string = @tagName(slot.kind) }) catch return;
        so.put(a, "rank", json.intValue(a, slot.rank) catch return) catch return;
        so.put(a, "base_idx", json.intValue(a, slot.base_idx) catch return) catch return;
        so.put(a, "refs", json.intValue(a, slot.refs.load(.acquire)) catch return) catch return;
        const hex = std.fmt.allocPrint(a, "{s}", .{std.fmt.bytesToHex(slot.content_digest[0..8], .lower)}) catch return;
        so.put(a, "digest_prefix", .{ .string = hex }) catch return;
        items.append(a, .{ .object = so }) catch return;
    }
    o.put(a, "adapters", .{ .array = items.items }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// Handles `POST /v1/sioq/adapters/load` with strict alias sandboxing and fail-closed `cache_salt` guard.
pub fn postAdapterLoad(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) void {
    const sc = srv.switch_sched orelse return routes.unknown(conn, a);
    if (!requireControlAuth(srv, conn, a, "mount a SiOQ LoRA adapter")) return;
    if (!srv.info.cache_salt) {
        return routes.sendValue(conn, a, 501, routes.errorValue(a, "adapter bank requires cache_salt support", "unsupported_error", "cache_salt_required") catch return);
    }
    const parsed = json.parse(a, raw) catch return routes.sendValue(conn, a, 400, routes.errorValue(a, "invalid json", "invalid_request_error", "invalid_request") catch return);
    const v = switch (parsed) {
        .ok => |x| x,
        .err => return routes.sendValue(conn, a, 400, routes.errorValue(a, "invalid json", "invalid_request_error", "invalid_request") catch return),
    };
    if (v != .object) return routes.sendValue(conn, a, 400, routes.errorValue(a, "expected JSON object", "invalid_request_error", "invalid_request") catch return);
    const alias_v = v.get("alias") orelse return routes.sendValue(conn, a, 400, routes.errorValue(a, "missing alias", "invalid_request_error", "missing_alias") catch return);
    if (alias_v != .string or !lora_bank.Bank.isValidAlias(alias_v.string)) {
        return routes.sendValue(conn, a, 404, routes.errorValue(a, "adapter alias not found", "invalid_request_error", "adapter_not_found") catch return);
    }
    const base_idx: usize = blk: {
        if (v.get("base_model")) |bm| if (bm == .string) {
            sc.mutex.lockUncancelable(sc.io);
            defer sc.mutex.unlock(sc.io);
            for (0..sc.model_count) |i| {
                if (std.mem.eql(u8, sc.models[i].alias, bm.string) or std.mem.eql(u8, sc.models[i].dir, bm.string)) break :blk i;
            }
            return routes.sendValue(conn, a, 400, routes.errorValue(a, "base_model is not in the allowlist", "invalid_request_error", "unknown_base_model") catch return);
        };
        break :blk sc.current_idx;
    };
    const bank_dir = sc.lora_bank.bank_dir orelse {
        return routes.sendValue(conn, a, 404, routes.errorValue(a, "adapter bank directory is not configured", "invalid_request_error", "adapter_not_found") catch return);
    };
    const t0 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    const file_path = lora_bank.Bank.resolveBankPath(a, srv.io, bank_dir, alias_v.string) catch {
        return routes.sendValue(conn, a, 404, routes.errorValue(a, "adapter alias not found inside bank directory", "invalid_request_error", "adapter_not_found") catch return);
    };
    const bytes = std.Io.Dir.cwd().readFileAlloc(srv.io, file_path, a, .limited(lora_bank.max_adapter_bytes)) catch {
        return routes.sendValue(conn, a, 404, routes.errorValue(a, "adapter file could not be read", "invalid_request_error", "adapter_not_found") catch return);
    };
    const t1 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    const stage_ms = prefetch.nsToMs(t1 - t0);
    const mounted = sc.lora_bank.mountBytes(alias_v.string, base_idx, bytes, stage_ms) catch |err| {
        const status_code: u16 = switch (err) {
            error.BankFull => 507,
            error.AliasAlreadyMounted => 409,
            else => 400,
        };
        return routes.sendValue(conn, a, status_code, routes.errorValue(a, @errorName(err), "invalid_request_error", @errorName(err)) catch return);
    };
    sc.mutex.lockUncancelable(sc.io);
    sc.addVirtualAliasWithDigest(alias_v.string, base_idx, mounted.slot_id, mounted.digest) catch {};
    sc.mutex.unlock(sc.io);
    log.line("sioq_lora_bank: mounted alias={s} slot={d} kind={s} stage={d}ms", .{ alias_v.string, mounted.slot_id, @tagName(mounted.kind), stage_ms });
    const o = json.newObject(a) catch return;
    o.put(a, "mounted", .{ .bool = true }) catch return;
    o.put(a, "alias", .{ .string = alias_v.string }) catch return;
    o.put(a, "slot", json.intValue(a, mounted.slot_id) catch return) catch return;
    o.put(a, "base_idx", json.intValue(a, base_idx) catch return) catch return;
    o.put(a, "kind", .{ .string = @tagName(mounted.kind) }) catch return;
    o.put(a, "stage_ms", json.intValue(a, stage_ms) catch return) catch return;
    o.put(a, "publish_ms", json.intValue(a, mounted.publish_ms) catch return) catch return;
    const hex = std.fmt.allocPrint(a, "{s}", .{std.fmt.bytesToHex(mounted.digest[0..8], .lower)}) catch return;
    o.put(a, "digest_prefix", .{ .string = hex }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// Handles `DELETE /v1/sioq/adapters/{alias}`.
pub fn deleteAdapter(srv: *Server, conn: *Conn, a: Allocator, alias_name: []const u8) void {
    const sc = srv.switch_sched orelse return routes.unknown(conn, a);
    if (!requireControlAuth(srv, conn, a, "unmount a SiOQ LoRA adapter")) return;
    sc.mutex.lockUncancelable(sc.io);
    sc.removeVirtualAlias(alias_name);
    sc.mutex.unlock(sc.io);
    _ = sc.lora_bank.unmount(alias_name) orelse {
        return routes.sendValue(conn, a, 404, routes.errorValue(a, "adapter alias is not mounted", "invalid_request_error", "adapter_not_found") catch return);
    };
    const o = json.newObject(a) catch return;
    o.put(a, "unmounted", .{ .bool = true }) catch return;
    o.put(a, "alias", .{ .string = alias_name }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// Routes OpenAI `/v1/chat/completions` and `/v1/completions` through the opt-in scheduler.
pub fn handleOpenAi(srv: *Server, conn: *Conn, a: Allocator, is_chat: bool) void {
    const sc = srv.switch_sched orelse return;
    var cx: errors.Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, srv.requestBodyLimit(@import("audio.zig").bodyLimit(srv.info))) catch {
        const err = openai.errorBody(a, &cx, if (is_chat) "messages" else "prompt") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    if (auth_scope.witnessDenial(conn.key_scopes, body)) |why| return auth_scope_reply.deny(conn, false, why);
    const req_model: ?[]const u8 = if (body == .object) (if (body.get("model")) |mv| (if (mv == .string) mv.string else null) else null) else null;
    const resolved = sc.resolveTarget(req_model) orelse return routes.sendValue(conn, a, 400, routes.errorValue(a, "requested model is not in the SiOQ-Switch allowlist", "invalid_request_error", "unknown_model") catch return);
    const sla = types.SlaClass.parse(conn.header("x-sla-class"));
    if (!checkPreAdmission(sc, conn, a, resolved.model_idx, sla, false)) return;
    sc.mutex.lockUncancelable(sc.io);
    const body_bytes = if (conn.header("content-length")) |cl| std.fmt.parseInt(usize, std.mem.trim(u8, cl, " \t"), 10) catch 0 else 0;
    const est = policy_mod.estimateService(&sc.models[resolved.model_idx], sla, body_bytes, maxTokensField(body));
    sc.mutex.unlock(sc.io);
    var waiter: types.Waiter = .{
        .model_idx = resolved.model_idx,
        .adapter_id = resolved.adapter_id,
        .sla = sla,
        .arrive_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds(),
        .est_service_s = est.svc_s,
        .est_prefill_s = est.prefill_s,
    };
    while (true) {
        if (!sc.acquire(&waiter, conn, false)) {
            if (waiter.cancelled_by_peer) return;
            const msg = if (waiter.err_len > 0) waiter.errMsg() else "SiOQ-Switch failed to load target model";
            return routes.sendValue(conn, a, 503, routes.errorValue(a, msg, "server_error", waiter.err_code) catch return);
        }
        const group: api.load_ledger.RouteGroup = if (is_chat) .chat_completions else .completions;
        var entered = request_gate.enter(srv, a, conn.key_digest, group, .{ .text = true, .embedding = false, .rerank = false, .systemone = false });
        conn.lease = if (entered.held.lease) |*l| l else null;
        if (entered.refusal) |refusal| {
            conn.lease = null;
            entered.held.release();
            sc.release(&waiter, false);
            if (refusal == .switching and !conn.peerGone()) continue;
            return routes.sendValue(conn, a, 503, routes.errorValue(a, "engine busy during wave admission", "server_error", "engine_busy") catch return);
        }
        var client: ClientOut = .{ .conn = conn, .a = a, .startup_at = @import("core").startup_receipt.offset() };
        openai.run(srv, a, client.out(), .{ .conn = conn, .delta = is_chat and srv.config.sse_keepalive_delta }, is_chat, body);
        conn.lease = null;
        entered.held.release();
        sc.release(&waiter, !conn.broken);
        return;
    }
}

/// Routes Anthropic `/v1/messages` through the opt-in scheduler.
pub fn handleAnthropic(srv: *Server, conn: *Conn, a: Allocator) void {
    const sc = srv.switch_sched orelse return;
    const raw = switch (http_body.read(conn, a, srv.requestBodyLimit(http_body.limit)) catch return) {
        .ok => |b| b,
        .refused => |m| return routes.sendValue(conn, a, 400, routes.errorValue(a, m, "invalid_request_error", "invalid_request") catch return),
    };
    const body = switch (json.parse(a, if (raw.len == 0) "{}" else raw) catch return) {
        .ok => |v| v,
        .err => |m| return routes.sendValue(conn, a, 400, routes.errorValue(a, m, "invalid_request_error", "invalid_request") catch return),
    };
    const req_model: ?[]const u8 = if (body == .object) (if (body.get("model")) |mv| (if (mv == .string) mv.string else null) else null) else null;
    const resolved = sc.resolveTarget(req_model) orelse return routes.sendValue(conn, a, 400, routes.errorValue(a, "requested model is not in the SiOQ-Switch allowlist", "invalid_request_error", "unknown_model") catch return);
    const sla = types.SlaClass.parse(conn.header("x-sla-class"));
    if (!checkPreAdmission(sc, conn, a, resolved.model_idx, sla, true)) return;
    sc.mutex.lockUncancelable(sc.io);
    const est = policy_mod.estimateService(&sc.models[resolved.model_idx], sla, raw.len, maxTokensField(body));
    sc.mutex.unlock(sc.io);
    var waiter: types.Waiter = .{
        .model_idx = resolved.model_idx,
        .adapter_id = resolved.adapter_id,
        .sla = sla,
        .arrive_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds(),
        .est_service_s = est.svc_s,
        .est_prefill_s = est.prefill_s,
    };
    while (true) {
        if (!sc.acquire(&waiter, conn, false)) {
            if (waiter.cancelled_by_peer) return;
            const msg = if (waiter.err_len > 0) waiter.errMsg() else "SiOQ-Switch failed to load target model";
            return sendPre200Refusal(conn, a, true, msg, waiter.err_code, 5, sc.models[sc.current_idx].alias);
        }
        var entered = request_gate.enter(srv, a, conn.key_digest, .messages, .{ .text = true, .embedding = false, .rerank = false, .systemone = false });
        conn.lease = if (entered.held.lease) |*l| l else null;
        if (entered.refusal) |refusal| {
            conn.lease = null;
            entered.held.release();
            sc.release(&waiter, false);
            if (refusal == .switching and !conn.peerGone()) continue;
            return sendPre200Refusal(conn, a, true, "engine busy during wave admission", "engine_busy", 2, sc.models[sc.current_idx].alias);
        }
        anthropic.postParsed(srv, conn, a, body);
        conn.lease = null;
        entered.held.release();
        sc.release(&waiter, !conn.broken);
        return;
    }
}

/// Routes OpenAI `/v1/responses` through the opt-in scheduler.
pub fn handleResponses(srv: *Server, conn: *Conn, a: Allocator) void {
    const sc = srv.switch_sched orelse return;
    const raw = switch (http_body.read(conn, a, srv.requestBodyLimit(http_body.limit)) catch return) {
        .ok => |b| b,
        .refused => |m| return responses.refuse(conn, a, m, 400, null),
    };
    const body = switch (json.parse(a, if (raw.len == 0) "{}" else raw) catch return) {
        .ok => |v| v,
        .err => return responses.refuse(conn, a, "the request body is not JSON", 400, null),
    };
    const req_model: ?[]const u8 = if (body == .object) (if (body.get("model")) |mv| (if (mv == .string) mv.string else null) else null) else null;
    const resolved = sc.resolveTarget(req_model) orelse return responses.refuse(conn, a, "requested model is not in the SiOQ-Switch allowlist", 400, "model");
    const sla = types.SlaClass.parse(conn.header("x-sla-class"));
    if (!checkPreAdmission(sc, conn, a, resolved.model_idx, sla, false)) return;
    sc.mutex.lockUncancelable(sc.io);
    const est = policy_mod.estimateService(&sc.models[resolved.model_idx], sla, raw.len, maxTokensField(body));
    sc.mutex.unlock(sc.io);
    var waiter: types.Waiter = .{
        .model_idx = resolved.model_idx,
        .adapter_id = resolved.adapter_id,
        .sla = sla,
        .arrive_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds(),
        .est_service_s = est.svc_s,
        .est_prefill_s = est.prefill_s,
    };
    while (true) {
        if (!sc.acquire(&waiter, conn, false)) {
            if (waiter.cancelled_by_peer) return;
            const msg = if (waiter.err_len > 0) waiter.errMsg() else "SiOQ-Switch failed to load target model";
            return sendPre200Refusal(conn, a, false, msg, waiter.err_code, 5, sc.models[sc.current_idx].alias);
        }
        var entered = request_gate.enter(srv, a, conn.key_digest, .responses, .{ .text = true, .embedding = false, .rerank = false, .systemone = false });
        conn.lease = if (entered.held.lease) |*l| l else null;
        if (entered.refusal) |refusal| {
            conn.lease = null;
            entered.held.release();
            sc.release(&waiter, false);
            if (refusal == .switching and !conn.peerGone()) continue;
            return sendPre200Refusal(conn, a, false, "engine busy during wave admission", "engine_busy", 2, sc.models[sc.current_idx].alias);
        }
        responses.postParsed(srv, conn, a, body, &entered.held);
        conn.lease = null;
        entered.held.release();
        sc.release(&waiter, !conn.broken);
        return;
    }
}
