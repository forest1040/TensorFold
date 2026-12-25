//! TF_DSV41_COPY_SKIP_DRAFT: a slot whose lookup copy passes the verbatim bar asks no DSpark pass for its window.
const lanes = @import("lanes");
const lookup = @import("lookup.zig");
const ln = @import("lanes.zig");

/// The next window is the copy alone: the engine's priced ask (windows.copyProposal's key) passed the bar.
pub fn carries(x: *ln.Lanes, s: *lanes.Stream) bool {
    const p = lookup.Proposer.of(s.proposer) orelse return false;
    const cfg = x.engine_cfg orelse return false;
    if (!p.planner.set.skip_draft or !s.drafts or s.hold_copies or cfg.max_copy == 0 or s.force.items.len > 0 or (cfg.root_copies and s.root_copy_miss)) return false;
    const limit = @min(@as(i64, cfg.max_copy), s.draftRoom() - 1);
    _ = p.proposer().propose(s.context.items, limit) catch return false;
    return p.skipsDraft(s.context.items.len);
}
