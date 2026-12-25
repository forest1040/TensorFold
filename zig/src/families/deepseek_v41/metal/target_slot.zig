//! A target slot's device state, prompt tail, ids and taps; re-exported by target.zig.
const std = @import("std");
const mtl = @import("metal");
const kv = @import("kv.zig");
const prompt = @import("prompt.zig");
const vrows = @import("vision_rows.zig");

/// A slot: its device state, prompt tail, ids (rows run, the last window's included until its keep) and taps.
pub const Slot = struct {
    kv: kv.Slot,
    tail: prompt.Tail,
    hist: std.ArrayList(u32) = .empty,
    /// the last window: its first position and rows; `open` until its keep
    base: u64 = 0,
    rows: u32 = 0,
    open: bool = false,
    /// the taps of the last `ring rows` committed positions, position p at row p % ring rows
    ring: []u16,
    /// the taps `taps` names after a prompt: its last rows in order
    ptaps: mtl.Buffer,
    ptaps_rows: u32 = 0,
    after_prompt: bool = false,
    /// the most positions any request wrote here since the slot was last cleared
    high: u64 = 0,
    live: bool = false,
    prompt_rows_mode: bool = false,
    /// every launch since the request began completed (a release keeps only a whole state)
    whole: bool = false,
    /// the images `setImages` named for the next prompt (their pixels borrowed until it is prefilled)
    images: []vrows.Image = &.{},
    /// the ViT rows of this prompt's images, read by the encoder's prompt passes until the prompt ends
    image_rows: ?vrows.Rows = null,
    /// the rows the last prompt took from kept state
    resumed: u32 = 0,
    /// P9 visible-transcript / canonical-BPE alias splice delta: `s.hist.items.len - caller_ids.len` (`0` for non-aliased prompts).
    alias_delta: i64 = 0,
    /// True when this slot restored a snapshot from an isolated Soft Thinking namespace (`adapter_tag != base_tag`).
    resumed_from_soft: bool = false,
    /// a prompt begun in pieces (prompt_steps.zig) and not yet finished: its rows from `tail.end` are still to run
    filling: bool = false,
    /// a begun prompt's choice logits when a kept state held the whole prompt (its entry may go before `finish`)
    hit: std.ArrayList(f32) = .empty,
    hit_on: bool = false,
    /// when the begun prompt began (its wall time on the profile line)
    began: u64 = 0,
    /// the target's launches when the begun prompt's last piece ran (Stats.most_between: other slots' rounds between)
    mark: u64 = 0,
    /// whether the runtime PEFT LoRA overlay is active for this slot's request
    lora_on: bool = false,
    /// first-token grammar allowed bitmask (`Target.first_mask`), consumed by `endPrompt`; empty = unconstrained
    first_mask: []const u32 = &.{},
    /// LatentLoop Soft Thinking per-slot state (inert when `TF_DSV41_SOFT_THINK=0`)
    soft: @import("soft_think.zig").SlotState = .{},

    pub inline fn physPos(s: *const Slot, caller_pos: u64) u64 {
        return @intCast(@as(i64, @intCast(caller_pos)) + s.alias_delta);
    }

    pub inline fn callerPos(s: *const Slot, phys_pos: u64) u64 {
        return @intCast(@as(i64, @intCast(phys_pos)) - s.alias_delta);
    }

    pub fn deinit(s: *Slot, a: std.mem.Allocator) void {
        s.kv.deinit();
        s.tail.deinit();
        s.ptaps.deinit();
        a.free(s.ring);
        s.hist.deinit(a);
        s.hit.deinit(a);
        a.free(s.images);
        if (s.image_rows) |*r| r.deinit();
    }

    pub fn appendBuffers(s: *const Slot, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        for (s.kv.regions) |r| {
            try out.append(a, r.window);
            if (r.owned) inline for (.{ "pool", "keys" }) |f| if (@field(r, f)) |b| try out.append(a, b);
            inline for (.{ "carry", "inputs", "sink" }) |f| if (@field(r, f)) |b| try out.append(a, b);
        }
        if (s.kv.taps) |b| try out.append(a, b);
        try out.appendSlice(a, &.{ s.tail.x, s.tail.pre, s.ptaps });
    }
};
