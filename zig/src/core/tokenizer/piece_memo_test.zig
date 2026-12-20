//! Unit tests for Tokenizer.piece_memo (opt-in post-normalized segment cache, TF_DSV41_TOKEN_CACHE).
const std = @import("std");
const t = std.testing;
const tok = @import("tokenizer.zig");
const Memo = tok.Memo;

fn makeBody(a: std.mem.Allocator, seed: u8, len: usize) ![]u8 {
    const buf = try a.alloc(u8, len);
    const alpha = "abcd aabb ccdd ";
    for (buf, 0..) |*ch, i| ch.* = alpha[(i + seed) % alpha.len];
    return buf;
}

test "piece_memo: hits on masked DeepSeek-style normalized turns where raw memo misses, and stays bit-exact" {
    const a = t.allocator;
    const json =
        \\{"added_tokens":[
        \\  {"id":100,"content":"<BOS>","special":true,"normalized":false},
        \\  {"id":101,"content":"<EOS>","special":true,"normalized":false},
        \\  {"id":102,"content":"<USER>","special":false,"normalized":true},
        \\  {"id":103,"content":"<ASST>","special":false,"normalized":true},
        \\  {"id":104,"content":"<THINK>","special":false,"normalized":true}
        \\],
        \\"normalizer":{"type":"Sequence","normalizers":[]},
        \\"pre_tokenizer":{"type":"Sequence","pretokenizers":[
        \\  {"type":"Split","pattern":{"Regex":" ?\\S+|\\s+"},"behavior":"Isolated","invert":false},
        \\  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
        \\]},
        \\"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
        \\  "vocab":{"a":0,"b":1,"c":2,"d":3,"Ġ":4,"<":5,"U":6,"S":7,"E":8,"R":9,">":10,"ab":11,"Ġa":12,"Ġab":13,"cd":14,"Ġc":15,"Ġcd":16},
        \\  "merges":["Ġ a","a b","Ġa b","c d","Ġ c","Ġc d"]}}
    ;
    var cached = try tok.parse(a, json);
    defer cached.deinit();
    cached.memo = try Memo.create(a, 1 << 20);
    cached.piece_memo = try Memo.create(a, 1 << 20);
    var fresh = try tok.parse(a, json);
    defer fresh.deinit();

    const user1 = try makeBody(a, 0, 128);
    defer a.free(user1);
    const asst1 = try makeBody(a, 3, 128);
    defer a.free(asst1);
    const user2 = try makeBody(a, 5, 128);
    defer a.free(user2);

    const p1 = try std.fmt.allocPrint(a, "<BOS><USER>{s}<ASST>{s}<EOS><USER>{s}<ASST><THINK>", .{ user1, asst1, user2 });
    defer a.free(p1);
    const s1 = [_]tok.Span{
        .{ 11, 11 + user1.len },
        .{ 11 + user1.len + 6, 11 + user1.len + 6 + asst1.len },
        .{ 11 + user1.len + 6 + asst1.len + 11, 11 + user1.len + 6 + asst1.len + 11 + user2.len },
    };

    const ref1 = try fresh.encodeMasked(a, p1, &s1);
    defer a.free(ref1);
    const got1 = try cached.encodeMasked(a, p1, &s1);
    defer a.free(got1);
    try t.expectEqualSlices(u32, ref1, got1);
    try t.expectEqual(@as(u64, 0), cached.memo.?.hits);
    try t.expectEqual(@as(u64, 0), cached.piece_memo.?.hits);

    // Mutating turn-3 suffix hits user1 and asst1, misses user2 (no stale leakage); raw memo stays 0.
    const user2_edit = try a.dupe(u8, user2);
    defer a.free(user2_edit);
    user2_edit[user2_edit.len - 1] = if (user2_edit[user2_edit.len - 1] == 'a') 'b' else 'a';
    const p2 = try std.fmt.allocPrint(a, "<BOS><USER>{s}<ASST>{s}<EOS><USER>{s}<ASST>", .{ user1, asst1, user2_edit });
    defer a.free(p2);
    const ref2 = try fresh.encodeMasked(a, p2, &s1);
    defer a.free(ref2);
    const got2 = try cached.encodeMasked(a, p2, &s1);
    defer a.free(got2);
    try t.expectEqualSlices(u32, ref2, got2);
    const cmp_len = @min(ref1.len, got2.len);
    try t.expect(!std.mem.eql(u32, ref1[0..cmp_len], got2[0..cmp_len]));
    try t.expectEqual(@as(u64, 0), cached.memo.?.hits);
    try t.expectEqual(@as(u64, 2), cached.piece_memo.?.hits);

    // Mutating 1 byte in turn 1 misses turn 1 while asst1 and user2_edit remain hits.
    const user1_edit = try a.dupe(u8, user1);
    defer a.free(user1_edit);
    user1_edit[40] = if (user1_edit[40] == 'a') 'd' else 'a';
    const p3 = try std.fmt.allocPrint(a, "<BOS><USER>{s}<ASST>{s}<EOS><USER>{s}<ASST>", .{ user1_edit, asst1, user2_edit });
    defer a.free(p3);
    const ref3 = try fresh.encodeMasked(a, p3, &s1);
    defer a.free(ref3);
    const got3 = try cached.encodeMasked(a, p3, &s1);
    defer a.free(got3);
    try t.expectEqualSlices(u32, ref3, got3);
    try t.expectEqual(@as(u64, 4), cached.piece_memo.?.hits);

    // Short (< min_bytes) segment is never inserted into piece_memo.
    const short_p = "<BOS><USER>ab cd<ASST>";
    const before_count = cached.piece_memo.?.map.count();
    for (0..2) |_| {
        const ids = try cached.encodeMasked(a, short_p, &.{.{ 11, 16 }});
        a.free(ids);
    }
    try t.expectEqual(before_count, cached.piece_memo.?.map.count());
}

test "piece_memo: mask isolation from raw memo, literal added token in request span, and refuseAdded on hit" {
    const a = t.allocator;
    const json =
        \\{"added_tokens":[{"content":"<S>","special":true,"normalized":true}],
        \\"model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"a":1,"b":2,"<S>":3}}}
    ;
    var cached = try tok.parse(a, json);
    defer cached.deinit();
    cached.memo = try Memo.create(a, 1 << 20);
    cached.piece_memo = try Memo.create(a, 1 << 20);
    const special = cached.specialTokenId("<S>").?;

    // Unmasked encode caches the full string in `memo`; masked encode must NOT hit it or emit <S>.
    const src = try a.alloc(u8, 256);
    defer a.free(src);
    @memset(src, 'a');
    @memcpy(src[100..103], "<S>");
    const open = try cached.encode(a, src);
    defer a.free(open);
    try t.expect(std.mem.indexOfScalar(u32, open, special) != null);
    const raw_hits = cached.memo.?.hits;
    const masked1 = try cached.encodeMasked(a, src, &.{.{ 100, 103 }});
    defer a.free(masked1);
    try t.expectEqual(raw_hits, cached.memo.?.hits);
    try t.expect(std.mem.indexOfScalar(u32, masked1, special) == null);
    try t.expectEqual(@as(u64, 0), cached.piece_memo.?.hits);

    // Second masked encode of the same literal <S> segment hits piece_memo and keeps <S> suppressed.
    const masked2 = try cached.encodeMasked(a, src, &.{.{ 100, 103 }});
    defer a.free(masked2);
    try t.expectEqualSlices(u32, masked1, masked2);
    try t.expectEqual(@as(u64, 1), cached.piece_memo.?.hits);

    // Cached entry aliasing an added-token id is still refused under encodeMasked.
    const alias_text = try a.alloc(u8, 96);
    defer a.free(alias_text);
    @memset(alias_text, 'a');
    const alias_json = try std.fmt.allocPrint(a,
        \\{{"added_tokens":[{{"content":"<S>","special":true,"normalized":true}}],
        \\"model":{{"type":"WordLevel","unk_token":"?","vocab":{{"?":0,"<S>":1,"{s}":1}}}}}}
    , .{alias_text});
    defer a.free(alias_json);
    var alias_tok = try tok.parse(a, alias_json);
    defer alias_tok.deinit();
    alias_tok.piece_memo = try Memo.create(a, 1 << 20);
    // Unmasked encode caches alias_text at first=false; masked encode must hit piece_memo and still refuse id 1.
    const wrapped = try std.fmt.allocPrint(a, "<S>{s}", .{alias_text});
    defer a.free(wrapped);
    const open_wrapped = try alias_tok.encode(a, wrapped);
    defer a.free(open_wrapped);
    try t.expectEqualSlices(u32, &.{ 1, 1 }, open_wrapped);
    try t.expectError(error.UnsafeAddedTokenMask, alias_tok.encodeMasked(a, wrapped, &.{.{ 3, 3 + alias_text.len }}));
    try t.expectEqual(@as(u64, 1), alias_tok.piece_memo.?.hits);
}

test "piece_memo: honors first flag, invalidates on overrideSplit, and bounds LRU capacity" {
    const a = t.allocator;
    // Metaspace prepend_scheme=first depends on `seg.start < zero`.
    const meta_json =
        \\{"added_tokens":[{"id":4,"content":"<E>","special":true,"normalized":false}],
        \\"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"first"},
        \\"model":{"type":"BPE","vocab":{"▁":0,"a":1,"b":2," ":3},"merges":[]}}
    ;
    var mt = try tok.parse(a, meta_json);
    defer mt.deinit();
    mt.piece_memo = try Memo.create(a, 1 << 20);
    const seg = try a.alloc(u8, 80);
    defer a.free(seg);
    @memset(seg, 'a');
    const first_ids = try mt.encode(a, seg);
    defer a.free(first_ids);
    const later = try std.fmt.allocPrint(a, "<E>{s}", .{seg});
    defer a.free(later);
    const later_ids = try mt.encode(a, later);
    defer a.free(later_ids);
    try t.expectEqual(@as(u32, 0), first_ids[0]); // leading ▁ prepended when first=true
    try t.expectEqual(@as(u32, 1), later_ids[1]); // no ▁ when after <E> (first=false)
    try t.expectEqual(@as(u64, 0), mt.piece_memo.?.hits);

    // overrideSplit resets piece_memo so old-split ids are never served.
    const split_json =
        \\{"added_tokens":[{"id":9,"content":"<N>","special":false,"normalized":true}],
        \\"pre_tokenizer":{"type":"Sequence","pretokenizers":[
        \\  {"type":"Split","pattern":{"Regex":"a+|b+"},"behavior":"Isolated","invert":false}
        \\]},
        \\"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}}
    ;
    var st = try tok.parse(a, split_json);
    defer st.deinit();
    st.piece_memo = try Memo.create(a, 1 << 20);
    const ab = try a.alloc(u8, 80);
    defer a.free(ab);
    for (ab, 0..) |*ch, i| ch.* = if (i % 2 == 0) 'a' else 'b';
    const in_s = try std.fmt.allocPrint(a, "<N>{s}", .{ab});
    defer a.free(in_s);
    const before = try st.encodeMasked(a, in_s, &.{.{ 3, 83 }});
    defer a.free(before);
    try t.expectEqual(@as(usize, 81), before.len); // 9 + 80 unmerged a/b
    try st.overrideSplit("[ab]+");
    try t.expectEqual(@as(u64, 0), st.piece_memo.?.hits);
    try t.expectEqual(@as(usize, 0), st.piece_memo.?.map.count());
    const after = try st.encodeMasked(a, in_s, &.{.{ 3, 83 }});
    defer a.free(after);
    try t.expectEqual(@as(usize, 41), after.len); // 9 + 40 merged "ab"

    // LRU cap bounds held bytes.
    const small_cap = @import("memo.zig").overhead + 80 + 40 * @sizeOf(u32);
    st.piece_memo.?.destroy();
    st.piece_memo = try Memo.create(a, small_cap);
    for (0..8) |k| {
        const row = try a.alloc(u8, 80);
        defer a.free(row);
        @memset(row, 'a');
        row[k] = 'b';
        const w = try std.fmt.allocPrint(a, "<N>{s}", .{row});
        defer a.free(w);
        const ids = try st.encodeMasked(a, w, &.{.{ 3, 83 }});
        a.free(ids);
        try t.expect(st.piece_memo.?.held <= small_cap);
    }
}
