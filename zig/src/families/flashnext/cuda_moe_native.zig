const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The MoE pass's native experts: NVFP4, block-FP8 or BF16 pairs, shared on rank 0.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mixed = @import("cuda_mixed_experts.zig").NS(S);
        const nvfp4_tile = @import("cuda_nvfp4_tile.zig");
        const shared = @import("cuda_batch_side.zig").NS(S);
        const exchange = @import("cuda_moe_exchange.zig").NS(S);
        const Kernels = @import("cuda_batch_kernels.zig").NS(S).Kernels;

        const dims = wt.dims;
        const experts_n = wt.experts_n;

        /// moeBlockKeep's native layer: each routed pair's fp32 row into y [pairs, dims], the shared slot's on rank 0.
        pub fn run(self: anytype, layer: usize, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan) !void {
            const s = self.s;
            if (native.exl3) |*el| {
                const ek = if (self.k.exl3) |*t| t else return error.UnsupportedQuantization;
                if (s.exl3_scratch == 0) return error.UnsupportedQuantization;
                const owned = &native.experts;
                const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
                const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
                if (clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
                const side = try shared.fork(self, native, n);
                if (n >= 64 and cuda.exl3_experts.prompt.eligible(el.layer)) {
                    const psc = try cuda.exl3_experts.prompt.scratch(s.exl3_scratch, el.layer, n, s.slots);
                    try ek.prompt.run(ek, self.k.router, self.stream, el.layer, s.mixed, dims, picks, n, psc, plan, s.y, el.layer.experts);
                } else {
                    const tile: usize = if (n >= 32 and el.layer.codebook == .mul1) 32 else 16;
                    const sc = try cuda.exl3_experts.fusedScratch(s.exl3_scratch, el.layer, n, s.slots);
                    try ek.runWith(self.stream, el.layer, s.mixed, dims, .bf16, picks, 0, n, 0, sc, s.y, .{ .router = &self.k.router, .plan = plan, .tile = tile });
                }
                if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").NS(S).run(self, native, n);
                if (native.world != 1) {
                    const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                    if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
                    try collective.sum(self.stream, s.y, pairs * dims);
                }
                return;
            }
            if (native.tfq5) |*tl| {
                const tk = if (self.k.tfq5) |*t| t else return error.UnsupportedQuantization;
                const owned = &native.experts;
                const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
                const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
                if (clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
                const mma = cuda.tfq5_prompt.mmaTile(self.k.forms.tfq5_mma, n);
                const grouped = self.k.tfq5_grouped != null and (mma != null or cuda.tfq5_prompt.takes(n));
                // a grouped or MMA pass keeps the shared expert on its side stream
                const sx = if (grouped) null else @import("cuda_shared_moe.zig").NS(S).take(self, native, tk, tl.layer, n);
                const side = if (sx != null) null else try shared.fork(self, native, n);
                const sl: u32 = @intCast(s.slots);
                if (grouped) {
                    // TF_FLASHNEXT_TFQ5_MMA: every width on FP16 MMA, decode included, so no row depends on its pass
                    const p: cuda.tfq5_prompt.Pass = .{ .x = s.mixed, .x_stride = dims, .picks = picks, .pick_stride = sl, .ey = s.y, .out_slot_stride = sl, .rows = n, .top_k = sl - 1, .mode = .swiglu_plain, .in_f32 = false, .out_f32 = true, .mma = mma };
                    try cuda.tfq5_prompt.launch(self.k.tfq5_grouped.?, self.k.router, plan, self.stream, tl.layer, p, s.moe_act, @import("cuda_scratch_sizes.zig").NS(S).moeActBytes(s.cap, s.slots));
                } else if (sx) |sh| {
                    try cuda.tfq5_shared.launch(tk, tk.shared.?, self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, .swiglu_plain, sh);
                } else try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, .swiglu_plain, false, true);
                if (sx == null) {
                    if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").NS(S).run(self, native, n);
                }
                if (native.world != 1) {
                    const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                    if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
                    try collective.sum(self.stream, s.y, pairs * dims);
                }
                return;
            }
            if (native.tfq3) |*tl| {
                const tk = if (self.k.tfq3) |*t| t else return error.UnsupportedQuantization;
                const owned = &native.experts;
                const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
                const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
                if (clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
                const side = try shared.fork(self, native, n);
                const sl: u32 = @intCast(s.slots);
                if (n >= 64 and native.world == 1 and tk.opt != null and self.k.forms.tfq3Mma(tl.layer.has_tfq4)) {
                    try tk.moeGrouped(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, 1, true, .{
                        .router = &self.k.router,
                        .plan = plan,
                        .act_rot = s.moe_act,
                        .act_rot_elems = pairs * tl.layer.inter,
                        .route_experts = tl.layer.experts + 1,
                    });
                } else if (self.k.forms.tfq3Mma(tl.layer.has_tfq4)) {
                    const mma = self.k.tfq3_mma orelse return error.UnsupportedQuantization;
                    const e = owned.count + 1;
                    const skip: i32 = @intCast(owned.count);
                    try mma.run(tk, self.k.router, self.stream, tl.layer, s.mixed, dims, picks, sl, plan, s.moe_act, s.y, sl, n, e, skip, cuda.tfq3.moe_mma.tileFor(n), 0.0, 1, true);
                } else {
                    try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, 1, true);
                }
                if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").NS(S).run(self, native, n);
                if (native.world != 1) {
                    const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                    if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
                    try collective.sum(self.stream, s.y, pairs * dims);
                }
                return;
            }
            if (native.int4) |*int4_layer| return @import("cuda_int4_moe.zig").NS(S).run(self, native, int4_layer, n, pairs, plan);
            const owned = &native.experts;
            // Tensor-sharded TP=2 holds all experts_n experts at half intermediate width (0% skew, 0 ownPicks, 0 s.y memset).
            const tensor_sharded = native.world != 1 and owned.first == 0 and owned.count == experts_n;
            // Last id is skipped by routed kernels; at one rank the opt-in leaves it out of the routed plan.
            const routed_only = self.k.forms.routed_plan and (native.world == 1 or tensor_sharded);
            const e = owned.count + @as(usize, @intFromBool(!routed_only));
            const item_pairs = pairs - @as(usize, @intFromBool(routed_only)) * n;
            const skip: i32 = @intCast(owned.count);
            const picks = if (native.world == 1 or tensor_sharded) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
            const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
            if (!(tensor_sharded and native.split_shared) and clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
            const nv4_pt = if (owned.format == .nvfp4) nvfp4_tile.size(self.k, n) else 0;
            const nv4_sx: ?cuda.nvfp4_shared.Shared = if (owned.format == .nvfp4 and self.k.native_lane.sm70_cublas == null and nv4_pt == 16 and !owned.view().relu2)
                nvfp4SharedTake(self, native, n)
            else
                null;
            const side = if (nv4_sx != null) null else try shared.fork(self, native, n);
            switch (owned.format) {
                .nvfp4 => {
                    if (self.k.native_lane.sm70_cublas != null and owned.rot_up_seed == 0 and owned.rot_dn_seed == 0 and
                        (self.m.dynamoe == null or (self.m.dynamoe.?.isRefinementPlane() and self.k.native_lane.sm70_cublas.?.hasPlus2b())))
                    {
                        const sc = self.k.native_lane.sm70_cublas.?;
                        if (!owned.view().relu2) {
                            if (self.m.dynamoe) |dm| {
                                if (dm.activeBudget() > 0) {
                                    const sf = self.k.nvfp4.shared orelse return error.UnsupportedQuantization;
                                    const count_fn = sf.count_only orelse return error.UnsupportedQuantization;
                                    try dm.countOnly(self.stream, count_fn, layer, picks, s.wts, pairs);
                                }
                            }
                            const pt: usize = if (n <= 32) 8 else 64;
                            if (sc.w6_moe and pt == 8 and pairs <= 256 and e <= 257) {
                                try sc.runAlignSmall(self.stream, picks, pairs, e, pt, plan);
                            } else {
                                try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
                            }
                            const items = cuda.grouped.maxItems(item_pairs, e, pt);
                            const mixed_f16: u64 = if (self.mixed_f16 and n <= 32) sc.f16Mixed() else 0;
                            if (self.m.dynamoe) |dm| {
                                if (dm.activeBudget() > 0) {
                                    try sc.runQpn2MoePlus2b(self.stream, s.mixed, mixed_f16, owned.view(), plan, s.moe_act, s.y, n, items, s.slots, skip, dm.refPoolUpPtr(), dm.refPoolDnPtr(), dm.layerSlotMapPtr(layer));
                                } else {
                                    try sc.runQpn2Moe(self.stream, s.mixed, mixed_f16, owned.view(), plan, s.moe_act, s.y, n, items, s.slots, skip);
                                }
                            } else {
                                try sc.runQpn2Moe(self.stream, s.mixed, mixed_f16, owned.view(), plan, s.moe_act, s.y, n, items, s.slots, skip);
                            }
                        } else {
                            const pt = nv4_pt;
                            try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
                            const items = cuda.grouped.maxItems(item_pairs, e, pt);
                            try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
                            try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
                        }
                    } else {
                        const pt = nv4_pt;
                        const up_x = if (owned.rot_up_seed != 0) blk: {
                            try launchFwht128(self, s.mixed, s.mixed_rot, n, dims, owned.rot_up_seed);
                            break :blk s.mixed_rot;
                        } else s.mixed;
                        if (self.m.dynamoe) |dm| {
                            if (dm.isRefinementPlane() and dm.activeBudget() > 0) {
                                // SiOQ v0.9.2 Option B (+2b nested E2M1->E2M3): ONE SINGLE PASS (zero second bucket, zero E2M3 launch)!
                                const sf = self.k.nvfp4.shared orelse return error.UnsupportedQuantization;
                                const count_fn = sf.count_only orelse return error.UnsupportedQuantization;
                                try dm.countOnly(self.stream, count_fn, layer, picks, s.wts, pairs);
                                const use_prompt = pt != 16;
                                const p2b_tile: usize = if (use_prompt) 64 else 16;
                                try self.k.router.route(self.stream, picks, pairs, e, p2b_tile, plan);
                                const items_p2b = cuda.grouped.maxItems(item_pairs, e, p2b_tile);
                                const smap = dm.layerSlotMapPtr(layer);
                                if (!use_prompt) {
                                    if (nv4_sx) |sh| {
                                        try cuda.nvfp4_shared.launchUpPlus2bSx(sf, self.stream, .{ .x = up_x, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items_p2b, skip, sh, s.mixed, n, dm.refPoolUpPtr(), smap);
                                    } else {
                                        try cuda.nvfp4_shared.launchWavesPlus2b(sf, self.stream, true, .{ .x = up_x, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items_p2b, skip, dm.refPoolUpPtr(), smap);
                                    }
                                    if (owned.rot_dn_seed != 0) try launchFwht128(self, s.moe_act, s.moe_act, pairs, owned.width, owned.rot_dn_seed);
                                    if (nv4_sx) |sh| {
                                        try cuda.nvfp4_shared.launchDownPlus2bSx(sf, self.stream, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items_p2b, skip, sh, n, dm.refPoolDnPtr(), smap);
                                    } else {
                                        try cuda.nvfp4_shared.launchWavesPlus2b(sf, self.stream, false, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items_p2b, skip, dm.refPoolDnPtr(), smap);
                                    }
                                } else {
                                    try cuda.nvfp4_shared.launchFactPlus2b(sf, self.stream, true, .{ .x = up_x, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items_p2b, skip, dm.refPoolUpPtr(), smap);
                                    if (owned.rot_dn_seed != 0) try launchFwht128(self, s.moe_act, s.moe_act, pairs, owned.width, owned.rot_dn_seed);
                                    try cuda.nvfp4_shared.launchFactPlus2b(sf, self.stream, false, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items_p2b, skip, dm.refPoolDnPtr(), smap);
                                }
                            } else {
                                // SiOQ v0.9.2 Adaptive Runtime MoE (Option A full-replace FP6_E2M3): fused decode split+w^2+hot-plan + fused NVFP4 shared expert!
                                // D8 fix: preserve .limit on hotLayerView and apply rot_dn_seed FWHT uniformly AFTER both cold & hot .up!
                                const e2m3_k = if (self.k.e2m3) |*ek| ek else return error.UnsupportedQuantization;
                                const hot_prompt = pt != 16;
                                const has_hot = dm.activeBudget() > 0;
                                const use_fused_hot = has_hot and !hot_prompt and pairs <= 2048 and e2m3_k.split_plan_hot_fn != null;
                                if (use_fused_hot) {
                                    try dm.splitAndPlanHot(self.stream, e2m3_k.split_plan_hot_fn.?, layer, picks, s.wts, s.picks_ep, pairs, skip, 16);
                                } else {
                                    const split_fn = e2m3_k.split_fn orelse return error.UnsupportedQuantization;
                                    try dm.splitAndCount(self.stream, split_fn, layer, picks, s.wts, s.picks_ep, s.picks_hot, pairs, skip);
                                }
                                // 1) Up passes (Cold NVFP4 + optional Hot FP6_E2M3) BEFORE rot_dn_seed FWHT!
                                try self.k.router.route(self.stream, s.picks_ep, pairs, e, pt, plan);
                                const items_cold = cuda.grouped.maxItems(item_pairs, e, pt);
                                if (nv4_sx) |sh| {
                                    const sf = self.k.nvfp4.shared.?;
                                    try cuda.nvfp4_shared.launchUp(&self.k.nvfp4, sf, self.stream, .{ .x = up_x, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items_cold, skip, sh, s.mixed, n);
                                } else {
                                    try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = up_x, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items_cold, skip);
                                }
                                // Hot .up pass (uses global pool view with inherited .limit!)
                                const hot_tile: usize = if (hot_prompt) cuda.experts.promptTile(.e2m3) else 16;
                                const max_loc = dm.maxLayerSlots();
                                const e_hot = max_loc + 1;
                                const skip_hot_local: i32 = @intCast(max_loc);
                                const skip_hot: i32 = @intCast(dm.physSlots());
                                const hot_view = dm.hotLayerView(layer, owned.view().limit);
                                var items_hot: usize = 0;
                                if (has_hot) {
                                    if (use_fused_hot) {
                                        const hplan = dm.hotPlan();
                                        items_hot = cuda.grouped.maxItems(item_pairs, max_loc, 16);
                                        try e2m3_k.run(self.stream, .up, .{ .x = up_x, .stride = dims, .slots = s.slots }, hot_view, hplan, s.moe_act, items_hot, skip_hot);
                                    } else {
                                        // Need a second router pass only after cold .down finishes if sharing `plan`;
                                        // when rot_dn_seed == 0 (fast path), run cold .down now before reusing `plan`.
                                        if (owned.rot_dn_seed != 0) {
                                            // Re-route cold plan after hot if rotated (rare path)
                                            try self.k.router.route(self.stream, s.picks_hot, pairs, e_hot, hot_tile, plan);
                                            items_hot = cuda.grouped.maxItems(item_pairs, e_hot, hot_tile);
                                            if (e2m3_k.remap_items_fn) |rf| try dm.remapHotItems(self.stream, rf, layer, plan, items_hot, skip_hot_local, skip_hot);
                                            if (hot_prompt) {
                                                try e2m3_k.runPrompt(self.stream, .up, .{ .x = up_x, .stride = dims, .slots = s.slots }, hot_view, plan, s.moe_act, items_hot, skip_hot);
                                            } else {
                                                try e2m3_k.run(self.stream, .up, .{ .x = up_x, .stride = dims, .slots = s.slots }, hot_view, plan, s.moe_act, items_hot, skip_hot);
                                            }
                                            try launchFwht128(self, s.moe_act, s.moe_act, pairs, owned.width, owned.rot_dn_seed);
                                            if (hot_prompt) {
                                                try e2m3_k.runPrompt(self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, hot_view, plan, s.y, items_hot, skip_hot);
                                            } else {
                                                try e2m3_k.run(self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, hot_view, plan, s.y, items_hot, skip_hot);
                                            }
                                            try self.k.router.route(self.stream, s.picks_ep, pairs, e, pt, plan);
                                        }
                                    }
                                }
                                if (owned.rot_dn_seed != 0 and (!has_hot or use_fused_hot)) {
                                    try launchFwht128(self, s.moe_act, s.moe_act, pairs, owned.width, owned.rot_dn_seed);
                                }
                                // 2) Cold .down pass
                                if (nv4_sx) |sh| {
                                    const sf = self.k.nvfp4.shared.?;
                                    try cuda.nvfp4_shared.launchDown(&self.k.nvfp4, sf, self.stream, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items_cold, skip, sh, n);
                                } else {
                                    try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items_cold, skip);
                                }
                                // 3) Hot .down pass (and un-rotated non-fused hot .up+.down reusing `plan` cleanly)
                                if (has_hot) {
                                    if (use_fused_hot) {
                                        const hplan = dm.hotPlan();
                                        try e2m3_k.run(self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, hot_view, hplan, s.y, items_hot, skip_hot);
                                    } else if (owned.rot_dn_seed == 0) {
                                        try self.k.router.route(self.stream, s.picks_hot, pairs, e_hot, hot_tile, plan);
                                        items_hot = cuda.grouped.maxItems(item_pairs, e_hot, hot_tile);
                                        if (e2m3_k.remap_items_fn) |rf| try dm.remapHotItems(self.stream, rf, layer, plan, items_hot, skip_hot_local, skip_hot);
                                        if (hot_prompt) {
                                            try e2m3_k.runPrompt(self.stream, .up, .{ .x = up_x, .stride = dims, .slots = s.slots }, hot_view, plan, s.moe_act, items_hot, skip_hot);
                                            try e2m3_k.runPrompt(self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, hot_view, plan, s.y, items_hot, skip_hot);
                                        } else {
                                            try e2m3_k.run(self.stream, .up, .{ .x = up_x, .stride = dims, .slots = s.slots }, hot_view, plan, s.moe_act, items_hot, skip_hot);
                                            try e2m3_k.run(self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, hot_view, plan, s.y, items_hot, skip_hot);
                                        }
                                    }
                                }
                            }
                        } else {
                            // Keep the interleaved 11-slot scan: only E and the routed launch bound change.
                            try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
                            const items = cuda.grouped.maxItems(item_pairs, e, pt);
                            if (nv4_sx) |sh| {
                                const sf = self.k.nvfp4.shared.?;
                                try cuda.nvfp4_shared.launchUp(&self.k.nvfp4, sf, self.stream, .{ .x = up_x, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip, sh, s.mixed, n);
                                if (owned.rot_dn_seed != 0) try launchFwht128(self, s.moe_act, s.moe_act, pairs, owned.width, owned.rot_dn_seed);
                                try cuda.nvfp4_shared.launchDown(&self.k.nvfp4, sf, self.stream, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip, sh, n);
                            } else {
                                try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = up_x, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
                                if (owned.rot_dn_seed != 0) try launchFwht128(self, s.moe_act, s.moe_act, pairs, owned.width, owned.rot_dn_seed);
                                try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
                            }
                        }
                    }
                },
                .e2m3 => {
                    const e2m3_k = if (self.k.e2m3) |*ek| ek else return error.UnsupportedQuantization;
                    const prompt = nvfp4_tile.size(self.k, n) != 16;
                    const tile: usize = if (prompt) cuda.experts.promptTile(.e2m3) else 16;
                    try self.k.router.route(self.stream, picks, pairs, e, tile, plan);
                    const items = cuda.grouped.maxItems(item_pairs, e, tile);
                    const up_x = if (owned.rot_up_seed != 0) blk: {
                        try launchFwht128(self, s.mixed, s.mixed_rot, n, dims, owned.rot_up_seed);
                        break :blk s.mixed_rot;
                    } else s.mixed;
                    if (prompt) {
                        try e2m3_k.runPrompt(self.stream, .up, .{ .x = up_x, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
                        if (owned.rot_dn_seed != 0) try launchFwht128(self, s.moe_act, s.moe_act, pairs, owned.width, owned.rot_dn_seed);
                        try e2m3_k.runPrompt(self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
                    } else {
                        try e2m3_k.run(self.stream, .up, .{ .x = up_x, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
                        if (owned.rot_dn_seed != 0) try launchFwht128(self, s.moe_act, s.moe_act, pairs, owned.width, owned.rot_dn_seed);
                        try e2m3_k.run(self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
                    }
                },
                .fp8g => try fp8(self.k, self.stream, s.picks, s.mixed, owned.view(), plan, pairs, n, s.y, s.moe_act, s.slots, native.world),
                .bf16 => {
                    const k = if (self.k.bf16) |*b| b else return error.UnsupportedQuantization;
                    const prompt = nvfp4_tile.size(self.k, n) != 16;
                    const tile = if (prompt) cuda.experts.promptTile(.bf16) else 16;
                    try self.k.router.route(self.stream, picks, pairs, e, tile, plan);
                    const items = cuda.grouped.maxItems(pairs, e, tile);
                    try k.run(self.stream, prompt, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
                    try k.run(self.stream, prompt, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
                },
                else => return error.UnsupportedQuantization,
            }
            if (nv4_sx == null) {
                if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").NS(S).run(self, native, n);
            }
            if (native.world != 1) {
                const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                try @import("cuda_batch_moe.zig").NS(S).sumSlots(self, 0, n);
                try collective.sum(self.stream, s.moe_f32, n * dims);
                self.pending_f32 = true;
            }
        }

        fn nvfp4SharedEnabled() bool {
            const raw = std.c.getenv("TF_FLASHNEXT_NVFP4_SHARED_MOE") orelse return true;
            return !std.mem.eql(u8, std.mem.span(raw), "0");
        }

        fn nvfp4SharedTake(self: anytype, native: *const mixed.Owned, n: usize) ?cuda.nvfp4_shared.Shared {
            if (cuda.kernels.built_sm == 70 or self.k.native_lane.sm70_cublas != null) return null;
            if (!nvfp4SharedEnabled()) return null;
            if (self.k.nvfp4.shared == null or self.k.nvfp4.warps != 4) return null;
            if (native.rank != 0 or native.split_shared) return null;
            const s = self.s;
            const sh: cuda.nvfp4_shared.Shared = .{
                .gate = native.shared[0].native orelse return null,
                .up = native.shared[1].native orelse return null,
                .down = native.shared[2].native orelse return null,
                .act = s.shared_act,
                .y = s.y + (s.slots - 1) * dims * 4,
                .ldy = s.slots * dims,
            };
            return if (cuda.nvfp4_shared.fits(sh, n, dims)) sh else null;
        }

        /// Online orthonormal 1D FWHT-128 activation transform (safe in-place when x_out == x_in).
        fn launchFwht128(self: anytype, x_in: u64, x_out: u64, rows: usize, k_cols: usize, seed: u64) !void {
            if (rows == 0 or k_cols == 0) return;
            var a: cuda.Args = .{};
            a.add(x_in);
            a.add(x_out);
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, @intCast(k_cols)));
            a.add(@as(i32, @intCast(k_cols)));
            a.add(@as(i32, @intCast(k_cols)));
            a.add(seed);
            try cuda.launch.launch(self.k.fwht128, .{
                .pdl = self.k.pdl,
                .grid = .{ .x = @intCast(rows), .y = @intCast(k_cols / 128), .z = 1 },
                .block = .{ .x = 32, .y = 1, .z = 1 },
            }, self.stream, &a);
        }

        /// Rank 0 down/sharedScatter write every MoE slot; other ranks need y cleared for the rank sum.
        pub fn clearsY(world: usize, rank: usize) bool {
            return world != 1 or rank != 0;
        }

        /// `picks` as this rank's expert ids into `out`: its own experts from 0.
        fn ownPicks(self: anytype, picks: u64, out: u64, pairs: usize, first: usize, count: usize) !u64 {
            var a: cuda.Args = .{};
            a.add(picks);
            a.add(out);
            for ([_]usize{ pairs, first, count }) |v| a.add(@as(i32, @intCast(v)));
            try cuda.launch.launch(self.k.ep_picks, .{ .pdl = self.k.pdl, .grid = .{ .x = @intCast((pairs + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &a);
            return out;
        }

        /// Block-FP8 pairs (W8A16) at NVFP4's decode/prompt tile: `act` bf16, `out` fp32; the shared slot is skipped.
        pub fn fp8(k: *const Kernels, stream: cuda.Stream, picks: u64, x: u64, layer: cuda.experts.Layer, plan: cuda.grouped.Plan, pairs: usize, n: usize, out: u64, act: u64, slot_n: usize, world: usize) !void {
            if (layer.format != .fp8g) return error.UnsupportedQuantization;
            const routed_only = k.forms.routed_plan and world == 1;
            const e = experts_n + @as(usize, @intFromBool(!routed_only));
            const item_pairs = pairs - @as(usize, @intFromBool(routed_only)) * n;
            const prompt = nvfp4_tile.size(k, n) != 16;
            const tile: usize = if (prompt) cuda.experts.promptTile(.fp8g) else 16;
            try k.router.route(stream, picks, pairs, e, tile, plan);
            const items = cuda.grouped.maxItems(item_pairs, e, tile);
            try k.fp8.run(stream, .up, .{ .x = x, .stride = layer.dims, .slots = slot_n }, layer, plan, prompt, act, items, experts_n);
            try k.fp8.run(stream, .down_f32, .{ .x = act, .stride = layer.width }, layer, plan, prompt, out, items, experts_n);
        }
    };
}

test {
    _ = @import("cuda_fp8_switch_test.zig");
}
