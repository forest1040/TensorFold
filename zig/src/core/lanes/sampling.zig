//! The keyed host sampler (Python exact_sampling.py) bit for bit: libm's exp and log, numpy's sum order.
const std = @import("std");
const Allocator = std.mem.Allocator;
const selection = @import("sampling_selection.zig");

extern "c" fn exp(x: f64) f64;
extern "c" fn log(x: f64) f64;

pub const Sampling = struct {
    seed: u64,
    temperature: f64 = 1.0,
    top_k: u32 = 20,
    top_p: f64 = 0.95,
    min_p: f64 = 0.0,

    /// ln(min_p), -inf when off.
    pub fn minLog(s: Sampling) f64 {
        return if (s.min_p > 0.0) log(s.min_p) else -std.math.inf(f64);
    }

    /// The rule every GPU sampler reads (gpu_rule.rule); backends that cannot import lanes reach it through here.
    pub fn gpuRule(s: Sampling) @import("gpu_rule.zig").Rule {
        return @import("gpu_rule.zig").rule(s);
    }
};

/// OpenAI's presence and frequency penalties: a reply's token loses presence + frequency * its count, greedy too.
pub const Penalties = struct {
    presence: f32 = 0,
    frequency: f32 = 0,
    repetition: f32 = 1.0,

    pub fn repetitionActive(p: Penalties) bool {
        return p.repetition != 1.0;
    }

    pub fn active(p: Penalties) bool {
        return p.presence != 0 or p.frequency != 0;
    }

    /// What a token held `count` times (at least once) loses from its logit.
    pub fn of(p: Penalties, count: u32) f32 {
        return p.presence + p.frequency * @as(f32, @floatFromInt(count));
    }
};

test "penalties: off by default, presence once and frequency a count" {
    try std.testing.expect(!(Penalties{}).active());
    const p: Penalties = .{ .presence = 1.5, .frequency = 0.25 };
    try std.testing.expect(p.active());
    try std.testing.expectEqual(@as(f32, 1.75), p.of(1));
    try std.testing.expectEqual(@as(f32, 2.5), p.of(4));
}

/// A reproducible seed from the prompt: sha256 of the ids joined by commas and "|salt", first 8 bytes, 63 bits.
pub fn seedFor(tokens: []const u32, salt: i64) u64 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [32]u8 = undefined;
    for (tokens, 0..) |t, i| {
        if (i > 0) h.update(",");
        h.update(std.fmt.bufPrint(&buf, "{d}", .{t}) catch unreachable);
    }
    h.update(std.fmt.bufPrint(&buf, "|{d}", .{salt}) catch unreachable);
    const digest = h.finalResult();
    return std.mem.readInt(u64, digest[0..8], .little) & ((@as(u64, 1) << 63) - 1);
}

pub fn mix(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// splitmix64 of (seed, position, id): the bits every keyed sampler starts from.
pub fn keyBits(seed: u64, position: u64, id: u64) u64 {
    return mix(keyBase(seed, position) ^ id);
}

/// keyBits before the id, shared by every candidate of one draw.
pub fn keyBase(seed: u64, position: u64) u64 {
    return mix(mix(seed +% 0x9E3779B97F4A7C15) ^ (position *% 0xD1B54A32D192ED03));
}

/// Uniform (0, 1] double from the key's top 53 bits (Python `uniform`).
pub fn uniform(seed: u64, position: u64, id: u64) f64 {
    return uniformOf(keyBits(seed, position, id));
}

fn uniformOf(x: u64) f64 {
    return @as(f64, @floatFromInt(x >> 11)) * 0x1p-53 + 0x1p-54;
}

/// numpy's float64 pairwise sum (`np.add.reduce` on a contiguous row).
pub fn pairwiseSum(a: []const f64) f64 {
    if (a.len < 8) {
        var res: f64 = -0.0;
        for (a) |v| res += v;
        return res;
    }
    if (a.len <= 128) {
        var r: [8]f64 = a[0..8].*;
        var i: usize = 8;
        while (i < a.len - (a.len % 8)) : (i += 8) {
            inline for (0..8) |j| r[j] += a[i + j];
        }
        var res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while (i < a.len) : (i += 1) res += a[i];
        return res;
    }
    var n2 = a.len / 2;
    n2 -= n2 % 8;
    return pairwiseSum(a[0..n2]) + pairwiseSum(a[n2..]);
}

pub const Candidate = selection.Candidate;

/// The id drawn among candidates `ids` with float64 logits `values` (Python `choose`, and `choose_rows` row by row).
pub fn choose(gpa: Allocator, values: []const f64, ids: []const u64, position: u64, s: Sampling) !u64 {
    if (values.len != ids.len) return error.MismatchedSamplingInputs;
    const width = ids.len;
    if (width == 0) return error.NoAllowedToken;
    if (s.temperature <= 0) {
        if (selection.greedy(values, ids)) |id| return id;
    } else if (s.top_k > 0 and s.top_k <= width / 2) {
        if (try selection.topK(gpa, values, ids, s.top_k)) |selected| {
            defer gpa.free(selected);
            return chooseOrdered(gpa, selected, position, s);
        }
    } else if (race(values, ids, position, s)) |id| return id
    else if (try chooseTopPFast(gpa, values, ids, position, s)) |id| return id;
    const order = try gpa.alloc(Candidate, width);
    defer gpa.free(order);
    for (order, values, ids) |*o, v, id| o.* = .{ .value = v, .id = id };
    std.mem.sort(Candidate, order, {}, selection.byValueThenId);
    return chooseOrdered(gpa, order, position, s);
}

/// Exact O(V) 64-bin histogram nucleus sampler (`top_p < 1.0`, `top_k == 0`) avoiding O(V log V) 129K sort.
/// Bins `[max_x - 16, max_x]` at 0.25-logit resolution; unconditionally accepts bins strictly before the
/// nucleus boundary and sorts ONLY the narrow boundary bin(s) (typically 5–150 tokens!), with a strict
/// interval certificate so the chosen Gumbel-max token is mathematically bit-identical to full-vocab sort.
fn chooseTopPFast(gpa: Allocator, values: []const f64, ids: []const u64, position: u64, s: Sampling) !?u64 {
    const width = ids.len;
    if (!(s.temperature > 0) or s.top_k != 0 or !(s.top_p > 0.0 and s.top_p < 1.0) or width < 512) return null;
    const t = @max(s.temperature, 1e-6);
    var max_v: f64 = -std.math.inf(f64);
    for (values) |v| {
        if (!std.math.isFinite(v)) return null;
        if (v > max_v) max_v = v;
    }
    const max_x = max_v / t;
    if (!std.math.isFinite(max_x)) return null;
    const inv_t = 1.0 / t;
    const exp_neg24: f64 = 3.775134544279098e-11; // exact exp(-24.0)

    var bin_cnt: [64]usize = @splat(0);
    var bin_sum: [64]f64 = @splat(0.0);
    var mid_sum: f64 = 0.0;
    var lo_cnt: usize = 0;

    for (values) |v| {
        const d = max_x - v * inv_t;
        if (d < 16.0) {
            const b: usize = @min(@as(usize, 63), @as(usize, @intFromFloat(@max(0.0, d * 4.0))));
            bin_cnt[b] += 1;
            bin_sum[b] += exp(-d);
        } else if (d < 24.0) {
            mid_sum += exp(-d);
        } else {
            lo_cnt += 1;
        }
    }

    var all_bin_sum: f64 = 0.0;
    for (bin_sum) |bs| all_bin_sum += bs;
    const total_lo = all_bin_sum + mid_sum;
    if (total_lo <= 0.0 or !std.math.isFinite(total_lo)) return null;
    const tail_ub = @as(f64, @floatFromInt(lo_cnt)) * exp_neg24;
    const eps_sum = @max(mid_sum * 1e-9, total_lo * 1e-10);
    const total_hi = total_lo + tail_ub + eps_sum;
    const total_min = @max(total_lo - eps_sum, 1e-300);

    // Find b_lo (first bin where cumulative mass could reach top_p under total_min)
    // and b_hi (first bin where cumulative mass is guaranteed to strictly exceed top_p under total_hi).
    var cum_pre: f64 = 0.0;
    var b_lo: usize = 64;
    var b_hi: usize = 64;
    var pre_lo_sum: f64 = 0.0;
    for (0..64) |b| {
        const next_cum = cum_pre + bin_sum[b];
        if (b_lo == 64 and next_cum / total_min >= s.top_p) {
            b_lo = b;
            pre_lo_sum = cum_pre;
        }
        if (next_cum / total_hi > s.top_p) {
            b_hi = b;
            break;
        }
        cum_pre = next_cum;
    }
    if (b_hi >= 64 or b_lo > b_hi) return null;

    var cut_cnt: usize = 0;
    for (b_lo .. b_hi + 1) |b| cut_cnt += bin_cnt[b];
    if (cut_cnt == 0 or cut_cnt > 16384) return null;

    const cut = try gpa.alloc(Candidate, cut_cnt);
    defer gpa.free(cut);

    const has_min_p = s.min_p > 0.0;
    const min_floor = if (has_min_p) max_x + s.minLog() else -std.math.inf(f64);
    const base = keyBase(s.seed, position);
    var have_best = false;
    var best_id: u64 = 0;
    var best_val: f64 = -std.math.inf(f64);
    var best_score: f64 = -std.math.inf(f64);

    // One pass: collect ONLY boundary bins [b_lo..b_hi] AND score all unconditionally kept bins [0..b_lo) directly!
    var at: usize = 0;
    for (values, ids) |v, id| {
        const x = v * inv_t;
        const d = max_x - x;
        if (d < 16.0) {
            const b: usize = @min(@as(usize, 63), @as(usize, @intFromFloat(@max(0.0, d * 4.0))));
            if (b < b_lo) {
                if (!has_min_p or x >= min_floor) {
                    const gumbel = -log(-log(uniformOf(mix(base ^ id))));
                    const score = x + gumbel;
                    if (!have_best or score > best_score or (score == best_score and (v > best_val or (v == best_val and id < best_id)))) {
                        have_best = true;
                        best_id = id;
                        best_val = v;
                        best_score = score;
                    }
                }
            } else if (b <= b_hi) {
                cut[at] = .{ .value = v, .id = id };
                at += 1;
            }
        }
    }
    if (at != cut_cnt) return null;

    std.mem.sort(Candidate, cut, {}, selection.byValueThenId);

    // Find exact cutoff inside the sorted boundary bins [b_lo..b_hi]
    var run_sum: f64 = pre_lo_sum;
    var k_in_cut: usize = 0;
    var prev_sum: f64 = pre_lo_sum;
    for (cut) |o| {
        const p = exp(o.value * inv_t - max_x);
        if (run_sum / total_lo < s.top_p) {
            k_in_cut += 1;
            prev_sum = run_sum;
        }
        run_sum += p;
    }
    if (k_in_cut == 0 or k_in_cut > cut_cnt) return null;
    // Exact boundary sum for the k_in_cut-th element
    var end_sum: f64 = pre_lo_sum;
    for (cut[0..k_in_cut]) |o| end_sum += exp(o.value * inv_t - max_x);
    // Strict interval certificate (accounting for summation rounding of pre_lo_sum)
    const pre_err = pre_lo_sum * 1e-11;
    if ((end_sum - pre_err) / total_hi <= s.top_p) return null;
    if ((b_lo > 0 or k_in_cut > 1) and (prev_sum + pre_err) / total_min >= s.top_p) return null;

    for (cut[0..k_in_cut]) |o| {
        const x = o.value * inv_t;
        if (!has_min_p or x >= min_floor or (!have_best and b_lo == 0 and o.id == cut[0].id)) {
            const gumbel = -log(-log(uniformOf(mix(base ^ o.id))));
            const score = x + gumbel;
            if (!have_best or score > best_score or (score == best_score and (o.value > best_val or (o.value == best_val and o.id < best_id)))) {
                have_best = true;
                best_id = o.id;
                best_val = o.value;
                best_score = score;
            }
        }
    }
    return if (have_best) best_id else null;
}

/// ``choose`` over candidates already in its order (by value, then the lower id at a tie).
pub fn chooseOrdered(gpa: Allocator, order: []const Candidate, position: u64, s: Sampling) !u64 {
    const width = order.len;
    if (width == 0) return error.NoAllowedToken;
    if (s.temperature <= 0) return order[0].id; // temperature 0 is greedy: the first maximum, ties to the lower id
    const k = @max(1, @min(if (s.top_k != 0) @as(usize, s.top_k) else width, width));
    const scaled = try gpa.alloc(f64, k);
    defer gpa.free(scaled);
    const t = @max(s.temperature, 1e-6);
    for (scaled, order[0..k]) |*x, o| x.* = o.value / t;
    const keep = try kept(gpa, scaled, s);
    var best: usize = 0;
    var best_score = -std.math.inf(f64);
    for (0..keep) |j| {
        const gumbel = -log(-log(uniform(s.seed, position, order[j].id)));
        const score = scaled[j] + gumbel;
        if (j == 0 or score > best_score) {
            best = j;
            best_score = score;
        }
    }
    return order[best].id;
}

/// How many of the sorted, scaled candidates the sampler keeps: top_p's cumulative cut, then min_p's floor.
pub fn kept(gpa: Allocator, scaled: []const f64, s: Sampling) !usize {
    var keep = scaled.len;
    if (s.top_p > 0.0 and s.top_p < 1.0) {
        const probs = try gpa.alloc(f64, scaled.len);
        defer gpa.free(probs);
        for (probs, scaled) |*p, x| p.* = exp(x - scaled[0]);
        const total = pairwiseSum(probs);
        var cum: f64 = 0.0;
        var below: usize = 0;
        for (probs) |*p| {
            p.* /= total;
            cum += p.*;
            if (cum < s.top_p) below += 1;
        }
        keep = @min(keep, below + 1);
    }
    if (s.min_p > 0.0) {
        const floor = scaled[0] + s.minLog();
        var n: usize = 0;
        for (scaled[0..keep]) |x| {
            if (x >= floor) n += 1;
        }
        keep = n;
    }
    return keep;
}

const Lead = struct { value: f64, id: u64, score: f64 };

/// ``chooseOrdered``'s winner over the sorted row in one pass when no rank cut applies; null leaves it to the sort.
fn race(values: []const f64, ids: []const u64, position: u64, s: Sampling) ?u64 {
    if (!(s.temperature > 0) or (s.top_k != 0 and s.top_k < ids.len) or (s.top_p > 0.0 and s.top_p < 1.0)) return null;
    const t = @max(s.temperature, 1e-6);
    var floor = -std.math.inf(f64);
    if (s.min_p > 0.0) {
        var top = -std.math.inf(f64);
        for (values) |v| top = @max(top, v);
        floor = top / t + s.minLog();
    }
    const base = keyBase(s.seed, position);
    const bounds = skipBounds();
    var lead: ?Lead = null;
    for (values, ids) |v, id| {
        const x = v / t;
        if (!std.math.isFinite(x)) return null; // nonfinite rows keep the full sort
        if (!(x >= floor)) continue; // min_p keeps a prefix of the sorted order, every x at or above the floor
        const u = uniformOf(mix(base ^ id));
        if (lead) |b| {
            if (beneath(bounds, b.score - x, u, x, b.score)) continue;
            const score = x + -log(-log(u));
            if (score < b.score) continue;
            const first = selection.byValueThenId({}, .{ .value = v, .id = id }, .{ .value = b.value, .id = b.id });
            if (score == b.score and !first) continue; // a tied score goes to the earlier candidate in sorted order
            lead = .{ .value = v, .id = id, .score = score };
        } else lead = .{ .value = v, .id = id, .score = x + -log(-log(u)) };
    }
    if (lead) |b| return b.id;
    return selection.greedy(values, ids); // min_p kept nothing: the sorted loop returns its first candidate
}

/// Score gaps d: a uniform below skipBounds()'s entry has Gumbel noise under d - 0.5, so it cannot close the gap.
pub const skip_gaps = [_]f64{ 40, 32, 16, 8, 4, 2, 1 };

pub fn skipBounds() [skip_gaps.len]f64 {
    var bounds: [skip_gaps.len]f64 = undefined;
    for (&bounds, skip_gaps) |*b, d| b.* = exp(-exp(-(d - 0.5)));
    return bounds;
}

/// Whether a candidate `d` under the lead's score provably scores below it, before taking its logs.
fn beneath(bounds: [skip_gaps.len]f64, d: f64, u: f64, x: f64, lead: f64) bool {
    if (!(@abs(x) <= 1e6 and @abs(lead) <= 1e6)) return false; // rounding stays far inside the 0.5 margin
    for (skip_gaps, bounds) |g, b| {
        if (d >= g) return u < b;
    }
    return false;
}

test "seeds keep 63 bits and uniforms fall in (0, 1]" {
    try std.testing.expect(seedFor(&.{ 1, 2, 3 }, 0) < (@as(u64, 1) << 63));
    const u = uniform(7, 11, 13);
    try std.testing.expect(u > 0.0 and u <= 1.0);
}

test "temperature 0 draws greedily, an exact tie going to the lower id" {
    const a = std.testing.allocator;
    const values = [_]f64{ 1.5, 3.0, -2.0, 3.0 };
    const ids = [_]u64{ 10, 35, 50, 93 };
    for (0..64) |position| try std.testing.expectEqual(@as(u64, 35), try choose(a, &values, &ids, position, .{ .seed = 7, .temperature = 0 }));
}

test {
    _ = @import("sampling_selection_test.zig");
    _ = @import("sampling_race_test.zig");
    _ = @import("sampling_identity_test.zig");
}
