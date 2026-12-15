//! Keep a speculative verifier window inside one serial attention reduction span.
//! This is an opt-in width cap before drafts enter the lane engine, never a
//! post-hoc replacement of logits or accepted tokens.
const std = @import("std");

pub fn span(index_topk: usize, start: usize, rows: usize, tuned: bool, normal_splits: usize) usize {
    std.debug.assert(index_topk > 0 and rows > 0 and normal_splits > 0);
    const width = @min(index_topk, start + rows);
    const splits: usize = if (!tuned) normal_splits else if (rows == 1) 32 else if (rows >= 5) 8 else 16;
    return @max(32, std.mem.alignForward(usize, (width + splits - 1) / splits, 32));
}

/// Maximum safe total rows, including the pending token. A candidate width is
/// safe only if the native batch span equals every row's native serial span.
pub fn safeRows(index_topk: usize, start: usize, offered: usize, tuned: bool, normal_splits: usize) usize {
    std.debug.assert(offered > 0);
    var safe: usize = 1;
    for (2..offered + 1) |rows| {
        const batched = span(index_topk, start, rows, tuned, normal_splits);
        var all_equal = true;
        for (0..rows) |r| {
            if (span(index_topk, start + r, 1, tuned, normal_splits) != batched) {
                all_equal = false;
                break;
            }
        }
        if (all_equal) safe = rows;
    }
    return safe;
}

pub fn needsSerialFallback(index_topk: usize, start: usize, submitted: usize, tuned: bool, normal_splits: usize) bool {
    return submitted > safeRows(index_topk, start, submitted, tuned, normal_splits);
}

test "default geometry cuts before every reduction transition" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 32), span(2048, 508, 1, false, 16));
    try t.expectEqual(@as(usize, 64), span(2048, 508, 8, false, 16));
    try t.expectEqual(@as(usize, 4), safeRows(2048, 508, 8, false, 16));
    try t.expectEqual(@as(usize, 1), safeRows(2048, 511, 8, false, 16));
    try t.expectEqual(@as(usize, 8), safeRows(2048, 512, 8, false, 16));
    for ([_]usize{ 1020, 1532 }) |before| {
        try t.expectEqual(@as(usize, 4), safeRows(2048, before, 8, false, 16));
        try t.expectEqual(@as(usize, 8), safeRows(2048, before + 4, 8, false, 16));
    }
    // Saturation at the actual checkpoint's 2048 selected keys does not add
    // a split transition; the same span persists at long positions.
    for ([_]usize{ 2040, 2047, 2048, 2049, 65535, 1047552 }) |start|
        try t.expectEqual(@as(usize, 8), safeRows(2048, start, 8, false, 16));
}

test "tuned split counts are derived from row width and model opts" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 32), span(2048, 508, 1, true, 16));
    try t.expectEqual(@as(usize, 96), span(2048, 508, 8, true, 16));
    try t.expectEqual(@as(usize, 4), safeRows(2048, 508, 8, true, 16));
    try t.expectEqual(@as(usize, 1), safeRows(2048, 2048, 8, true, 16));
    try t.expectEqual(@as(usize, 1), safeRows(2048, 1047552, 8, true, 16));
}

test "all admitted widths have each serial row's span" {
    const t = std.testing;
    for ([_]usize{ 511, 512, 513, 1023, 1024, 1025, 1535, 1536, 1537, 2047, 2048, 2049, 65536 }) |start| {
        for ([_]bool{ false, true }) |tuned| {
            const safe = safeRows(2048, start, 16, tuned, 16);
            const batched = span(2048, start, safe, tuned, 16);
            for (0..safe) |r| try t.expectEqual(batched, span(2048, start + r, 1, tuned, 16));
        }
    }
}

test "copied or forced windows bypassing the draft cap use serial forwards" {
    const t = std.testing;
    try t.expect(!needsSerialFallback(2048, 508, 2, false, 16));
    try t.expect(needsSerialFallback(2048, 508, 8, false, 16));
    try t.expect(!needsSerialFallback(2048, 512, 8, false, 16));
    try t.expect(!needsSerialFallback(2048, 2048, 8, false, 16));
    try t.expect(!needsSerialFallback(2048, 1047552, 8, false, 16));
    try t.expect(needsSerialFallback(2048, 1047552, 8, true, 16));
}
