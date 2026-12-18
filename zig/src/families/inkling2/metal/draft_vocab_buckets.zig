//! Script-range dynamic draft vocabulary bucketing (omlx #6260) for Inkling-2-Mini DFlash2 Q4 head.
//! Reorders the 200,058 valid vocab rows into 4 monotonic cumulative script tiers:
//!   0: ASCII + special/added + partial UTF-8 lead/continuation bytes (~105.4K, -47.3% logits work!)
//!   1: + Latin Extended & common typography (~120.4K)
//!   2: + CJK / Kana / Hangul (~148.8K)
//!   3: + Cyrillic / Arabic / Emoji / Other (full 200,058)
const std = @import("std");

pub const BucketTable = struct {
    perm_to_orig: []u32,
    tok_bucket: []u8,
    limits: [4]u32,

    pub fn deinit(self: *BucketTable, gpa: std.mem.Allocator) void {
        gpa.free(self.perm_to_orig);
        gpa.free(self.tok_bucket);
        self.* = undefined;
    }
};

/// Inverse GPT-2 byte-level BPE unicode-to-byte table (codepoints 0..324 -> byte or 0xffff).
fn buildGpt2Inverse() [325]u16 {
    var table: [325]u16 = @splat(0xffff);
    var used: [256]bool = @splat(false);
    for (33..127) |b| {
        table[b] = @intCast(b);
        used[b] = true;
    }
    for (161..173) |b| {
        table[b] = @intCast(b);
        used[b] = true;
    }
    for (174..256) |b| {
        table[b] = @intCast(b);
        used[b] = true;
    }
    var n: usize = 0;
    for (0..256) |b| {
        if (!used[b]) {
            table[256 + n] = @intCast(b);
            n += 1;
        }
    }
    return table;
}

const gpt2_inv = buildGpt2Inverse();

/// Classifies a GPT-2 byte-encoded token string into bucket 0..3.
pub fn classifyGpt2Token(token: []const u8) u8 {
    var raw_buf: [512]u8 = undefined;
    var raw_len: usize = 0;
    var view = std.unicode.Utf8View.init(token) catch return 0;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (cp < gpt2_inv.len and gpt2_inv[cp] != 0xffff) {
            if (raw_len < raw_buf.len) {
                raw_buf[raw_len] = @intCast(gpt2_inv[cp]);
                raw_len += 1;
            }
        } else {
            // Direct non-GPT2 unicode character (e.g. raw special/unicode token).
            return classifyCodepoint(cp);
        }
    }
    const raw = raw_buf[0..raw_len];
    var all_ascii = true;
    for (raw) |b| {
        if (b >= 0x80) {
            all_ascii = false;
            break;
        }
    }
    if (all_ascii) return 0;
    // Partial/incomplete UTF-8 byte sequences MUST stay in bucket 0 so any multi-byte token can start.
    const utf8 = std.unicode.Utf8View.init(raw) catch return 0;
    var uit = utf8.iterator();
    var bucket: u8 = 0;
    while (uit.nextCodepoint()) |cp| {
        const b = classifyCodepoint(cp);
        if (b > bucket) bucket = b;
    }
    return bucket;
}

fn classifyCodepoint(cp: u21) u8 {
    if (cp < 0x80) return 0;
    if (cp <= 0x024F or (cp >= 0x2000 and cp <= 0x206F)) return 1;
    if ((cp >= 0x3000 and cp <= 0x9FFF) or
        (cp >= 0xAC00 and cp <= 0xD7AF) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF00 and cp <= 0xFFEF))
    {
        return 2;
    }
    return 3;
}

/// Parses `<model_dir>/tokenizer.json` and builds a monotonic 4-tier bucket permutation for `valid_vocab`.
pub fn loadFromModelDir(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, valid_vocab: u32) !?BucketTable {
    if (valid_vocab == 0) return null;
    const path = try std.fs.path.join(gpa, &.{ model_dir, "tokenizer.json" });
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return null;
    defer gpa.free(bytes);
    return try parseTokenizerJson(gpa, bytes, valid_vocab);
}

pub fn parseTokenizerJson(gpa: std.mem.Allocator, json_bytes: []const u8, valid_vocab: u32) !?BucketTable {
    var doc = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch return null;
    defer doc.deinit();
    if (doc.value != .object) return null;
    const model_val = doc.value.object.get("model") orelse return null;
    if (model_val != .object) return null;
    const vocab_val = model_val.object.get("vocab") orelse return null;
    if (vocab_val != .object) return null;

    const n: usize = @intCast(valid_vocab);
    const tok_bucket = try gpa.alloc(u8, n);
    errdefer gpa.free(tok_bucket);
    @memset(tok_bucket, 0);

    var vit = vocab_val.object.iterator();
    var seen: usize = 0;
    while (vit.next()) |entry| {
        if (entry.value_ptr.* != .integer) continue;
        const id_i = entry.value_ptr.integer;
        if (id_i < 0 or id_i >= n) continue;
        const id: usize = @intCast(id_i);
        tok_bucket[id] = classifyGpt2Token(entry.key_ptr.*);
        seen += 1;
    }
    if (seen < n / 2) {
        gpa.free(tok_bucket);
        return null;
    }
    // Always pin added/special tokens to bucket 0 so stop/EOS/chat markers are always reachable.
    if (doc.value.object.get("added_tokens")) |added_val| {
        if (added_val == .array) {
            for (added_val.array.items) |item| {
                if (item != .object) continue;
                const id_v = item.object.get("id") orelse continue;
                if (id_v != .integer or id_v.integer < 0 or id_v.integer >= n) continue;
                tok_bucket[@intCast(id_v.integer)] = 0;
            }
        }
    }

    var counts = [4]usize{ 0, 0, 0, 0 };
    for (tok_bucket) |b| counts[@min(b, 3)] += 1;
    var offsets = [4]usize{ 0, counts[0], counts[0] + counts[1], counts[0] + counts[1] + counts[2] };
    const limits = [4]u32{
        @intCast(counts[0]),
        @intCast(counts[0] + counts[1]),
        @intCast(counts[0] + counts[1] + counts[2]),
        valid_vocab,
    };

    const perm_to_orig = try gpa.alloc(u32, n);
    errdefer gpa.free(perm_to_orig);
    for (tok_bucket, 0..) |b, id| {
        const bi = @min(b, 3);
        perm_to_orig[offsets[bi]] = @intCast(id);
        offsets[bi] += 1;
    }
    return .{
        .perm_to_orig = perm_to_orig,
        .tok_bucket = tok_bucket,
        .limits = limits,
    };
}

/// Scans `pending` and the tail of `context` (up to `lookback` tokens) to pick the minimal active bucket 0..3.
pub fn selectBucket(tok_bucket: []const u8, pending: u32, context: []const u32, lookback: usize) u8 {
    var b: u8 = if (pending < tok_bucket.len) tok_bucket[pending] else 3;
    if (b == 3) return 3;
    const start = if (context.len > lookback) context.len - lookback else 0;
    for (context[start..]) |tok| {
        const tb: u8 = if (tok < tok_bucket.len) tok_bucket[tok] else 3;
        if (tb > b) {
            b = tb;
            if (b == 3) return 3;
        }
    }
    return b;
}

test "draft_vocab_buckets classifies GPT-2 ASCII, partial UTF-8, Latin, CJK, and Cyrillic accurately" {
    // "Ġhello" -> " hello" (ASCII -> bucket 0)
    try std.testing.expectEqual(@as(u8, 0), classifyGpt2Token("Ġhello"));
    // Single lead byte 0xE4 (GPT-2 char U+00E4 = 'ä' -> raw byte 0xE4, incomplete UTF-8 -> bucket 0)
    try std.testing.expectEqual(@as(u8, 0), classifyGpt2Token("ä"));
    // "cafÃ©" -> raw UTF-8 "café" (Latin-1 U+00E9 -> bucket 1)
    try std.testing.expectEqual(@as(u8, 1), classifyGpt2Token("cafÃ©"));
    // "ä¸Ń" -> raw UTF-8 0xE4 0xB8 0xAD = U+4E2D '中' (CJK -> bucket 2)
    try std.testing.expectEqual(@as(u8, 2), classifyGpt2Token("ä¸\xc5\x83"));
    // "ÐŁ" -> raw UTF-8 0xD0 0x9F = U+041F 'П' (Cyrillic -> bucket 3)
    try std.testing.expectEqual(@as(u8, 3), classifyGpt2Token("Ð\xc5\x81"));

    const sample_json =
        \\{"model":{"vocab":{"Ġhello":0,"cafÃ©":1,"ä¸Ń":2,"ÐŁ":3,"<eos>":4}},"added_tokens":[{"id":4,"content":"<eos>"}]}
    ;
    var tbl = (try parseTokenizerJson(std.testing.allocator, sample_json, 5)).?;
    defer tbl.deinit(std.testing.allocator);
    try std.testing.expectEqual([4]u32{ 2, 3, 4, 5 }, tbl.limits);
    try std.testing.expectEqual(@as(u8, 0), selectBucket(tbl.tok_bucket, 0, &.{ 0, 4 }, 16));
    try std.testing.expectEqual(@as(u8, 1), selectBucket(tbl.tok_bucket, 0, &.{ 0, 1 }, 16));
    try std.testing.expectEqual(@as(u8, 2), selectBucket(tbl.tok_bucket, 2, &.{0}, 16));
    try std.testing.expectEqual(@as(u8, 3), selectBucket(tbl.tok_bucket, 0, &.{ 3, 0 }, 16));
}
