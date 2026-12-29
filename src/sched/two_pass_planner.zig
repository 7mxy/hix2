//! Shared decode-first two-pass step planner for paged-KV + Radix LRU engines.
//! Pass 1 reserves KV lookahead blocks for all active decode slots first (evicting
//! Radix LRU leaves when needed) so prefill chunks never starve active decodes.
const std = @import("std");
const chunk_policy = @import("chunk_policy.zig");
const step_pipeline = @import("step_pipeline.zig");

pub const QueueRole = step_pipeline.QueueRole;

pub const OffloadChunkHint = struct {
    offload_active: bool = false,
    offload_prefetch_ratio: f32 = 0.0,
    itl_budget_scale: f32 = 1.0,
};

/// Dual-queue / `SET_CU_MASK` planning hint fed from `StepPipelineState.dual_queue`
/// or `hal.DualQueueSet` so each planned step records role assignment and barrier safety.
pub const DualQueueHint = struct {
    split_mode: bool = false,
    scratch_disjoint: bool = false,
    cu_mask_restricted: bool = false,

    pub fn fromAdapter(adapter: *const step_pipeline.DualQueueEngineAdapter) DualQueueHint {
        return .{
            .split_mode = adapter.split_mode,
            .scratch_disjoint = adapter.allRanksScratchDisjoint(),
            .cu_mask_restricted = adapter.cu_mask_restricted,
        };
    }
};

pub const StepSlotView = struct {
    in_use: bool = false,
    req_id: u64 = 0,
    is_prefill: bool = false,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    seq_pos: u32 = 0,
    owned_blocks: usize = 0,
    dec_lookahead: u32 = 1,
};

pub fn Planner(comptime max_slots: usize, comptime kv_block_size: u32) type {
    return struct {
        pub const StepPlan = struct {
            dec_indices: [max_slots]usize = undefined,
            n_dec: usize = 0,
            reserved_dec_blocks: u32 = 0,
            max_dec_kv_len: u32 = 0,
            pf_index: ?usize = null,
            any_in_use: bool = false,
            newest_active_index: ?usize = null,
            active_queue_role: QueueRole = .unified,
            prefill_queue_role: ?QueueRole = null,
            cu_mask_restricted: bool = false,
            allow_verify_mega: bool = true,
            allow_stream_k_barrier: bool = true,
            allow_concurrent_queues: bool = false,
        };

        pub fn applyDualQueueHint(plan: *StepPlan, dual_q: DualQueueHint) void {
            const barrier_ok = step_pipeline.canUseInterCtaBarrier(dual_q.cu_mask_restricted);
            plan.cu_mask_restricted = dual_q.cu_mask_restricted;
            plan.allow_verify_mega = barrier_ok;
            plan.allow_stream_k_barrier = barrier_ok;
            if (!dual_q.split_mode) {
                plan.active_queue_role = .unified;
                plan.prefill_queue_role = null;
                plan.allow_concurrent_queues = false;
                return;
            }
            const has_dec = plan.n_dec > 0;
            const has_pf = plan.pf_index != null;
            if (has_dec and has_pf) {
                plan.active_queue_role = .decode;
                plan.prefill_queue_role = if (dual_q.scratch_disjoint) .prefill else null;
                plan.allow_concurrent_queues = dual_q.scratch_disjoint;
            } else if (has_dec) {
                plan.active_queue_role = .decode;
                plan.prefill_queue_role = null;
                plan.allow_concurrent_queues = false;
            } else if (has_pf) {
                plan.active_queue_role = .prefill;
                plan.prefill_queue_role = null;
                plan.allow_concurrent_queues = false;
            } else {
                plan.active_queue_role = .decode;
                plan.prefill_queue_role = null;
                plan.allow_concurrent_queues = false;
            }
        }

        pub fn extraBlocksForLen(owned_blocks: usize, max_seq_len: u32, end_pos: u32) u32 {
            const clamped = @min(max_seq_len, end_pos);
            const req_blks = std.math.divCeil(u32, clamped, kv_block_size) catch unreachable;
            return req_blks -| @as(u32, @intCast(owned_blocks));
        }

        pub fn prefillChunkTargetAdaptive(
            pf_rem: u32,
            max_chunk: u32,
            n_dec: usize,
            pf_kv_len: u32,
            max_dec_kv_len: u32,
            offload: OffloadChunkHint,
        ) u32 {
            return chunk_policy.selectAdaptivePrefillChunk(.{
                .pf_remaining = pf_rem,
                .pf_kv_len = pf_kv_len,
                .n_dec = n_dec,
                .max_dec_kv_len = max_dec_kv_len,
                .min_chunk = @min(@as(u32, 64), max_chunk),
                .max_scratch_chunk = max_chunk,
                .align_step = kv_block_size,
                .offload_active = offload.offload_active,
                .offload_prefetch_ratio = offload.offload_prefetch_ratio,
                .itl_budget_scale = offload.itl_budget_scale,
            });
        }

        pub fn prefillChunkTargetWithContext(
            pf_rem: u32,
            max_chunk: u32,
            n_dec: usize,
            pf_kv_len: u32,
            max_dec_kv_len: u32,
        ) u32 {
            return prefillChunkTargetAdaptive(pf_rem, max_chunk, n_dec, pf_kv_len, max_dec_kv_len, .{});
        }

        pub fn prefillChunkTarget(pf_rem: u32, max_chunk: u32, n_dec: usize) u32 {
            return prefillChunkTargetWithContext(pf_rem, max_chunk, n_dec, 0, 0);
        }

        pub fn prefillAvailChunkCapWithContext(
            pf_rem: u32,
            max_chunk: u32,
            n_dec: usize,
            free_blocks: u32,
            reserved_dec_blocks: u32,
            owned_blocks: usize,
            seq_pos: u32,
            max_dec_kv_len: u32,
            offload: OffloadChunkHint,
        ) u32 {
            var chunk_cap = prefillChunkTargetAdaptive(pf_rem, max_chunk, n_dec, seq_pos, max_dec_kv_len, offload);
            const free_for_pf: u32 = free_blocks -| reserved_dec_blocks;
            const block_cap_toks: u32 = (@as(u32, @intCast(owned_blocks)) *| kv_block_size) -| seq_pos;
            const avail_toks: u32 = free_for_pf *| kv_block_size +| block_cap_toks;
            if (avail_toks > 0) chunk_cap = @min(chunk_cap, avail_toks);
            return chunk_cap;
        }

        pub fn prefillAvailChunkCap(
            pf_rem: u32,
            max_chunk: u32,
            n_dec: usize,
            free_blocks: u32,
            reserved_dec_blocks: u32,
            owned_blocks: usize,
            seq_pos: u32,
        ) u32 {
            return prefillAvailChunkCapWithContext(
                pf_rem,
                max_chunk,
                n_dec,
                free_blocks,
                reserved_dec_blocks,
                owned_blocks,
                seq_pos,
                0,
                .{},
            );
        }

        pub fn planTwoPassStepWithDualQueue(
            slots: []const StepSlotView,
            max_seq_len: u32,
            max_chunk: u32,
            prefer_prefill: bool,
            kv_pool: anytype,
            offload: OffloadChunkHint,
            dual_q: DualQueueHint,
        ) StepPlan {
            var plan = planTwoPassStepWithOffload(slots, max_seq_len, max_chunk, prefer_prefill, kv_pool, offload);
            applyDualQueueHint(&plan, dual_q);
            return plan;
        }

        pub fn planTwoPassStepWithOffload(
            slots: []const StepSlotView,
            max_seq_len: u32,
            max_chunk: u32,
            prefer_prefill: bool,
            kv_pool: anytype,
            offload: OffloadChunkHint,
        ) StepPlan {
            var plan = StepPlan{};
            var free_rem: u32 = kv_pool.freeBlocksCount();
            var newest_req_id: u64 = 0;

            for (slots, 0..) |sl, idx| {
                if (!sl.in_use) continue;
                plan.any_in_use = true;
                if (plan.newest_active_index == null or sl.req_id > newest_req_id) {
                    plan.newest_active_index = idx;
                    newest_req_id = sl.req_id;
                }
                if (!sl.is_prefill and plan.n_dec < max_slots) {
                    const need_b = extraBlocksForLen(sl.owned_blocks, max_seq_len, sl.seq_pos + sl.dec_lookahead);
                    if (need_b > free_rem) {
                        _ = kv_pool.evictRadixLru(need_b - free_rem);
                        free_rem = kv_pool.freeBlocksCount() -| plan.reserved_dec_blocks;
                    }
                    if (need_b <= free_rem) {
                        free_rem -= need_b;
                        plan.reserved_dec_blocks += need_b;
                        plan.dec_indices[plan.n_dec] = idx;
                        plan.n_dec += 1;
                        plan.max_dec_kv_len = @max(plan.max_dec_kv_len, sl.seq_pos);
                    }
                }
            }

            for (slots, 0..) |sl, idx| {
                if (!sl.in_use or !sl.is_prefill) continue;
                const pf_rem: u32 = @intCast(sl.prompt_len -| sl.processed_pos);
                const chunk_target = prefillChunkTargetAdaptive(pf_rem, max_chunk, plan.n_dec, sl.seq_pos, plan.max_dec_kv_len, offload);
                const evict_target = if (plan.n_dec == 0 or prefer_prefill)
                    extraBlocksForLen(sl.owned_blocks, max_seq_len, sl.seq_pos + chunk_target)
                else
                    extraBlocksForLen(sl.owned_blocks, max_seq_len, sl.seq_pos + 1);
                if (evict_target > free_rem) {
                    _ = kv_pool.evictRadixLru(evict_target - free_rem);
                    free_rem = kv_pool.freeBlocksCount() -| plan.reserved_dec_blocks;
                }
                const min_need = extraBlocksForLen(sl.owned_blocks, max_seq_len, sl.seq_pos + 1);
                if (min_need <= free_rem) {
                    plan.pf_index = idx;
                    break;
                }
            }

            return plan;
        }

        pub fn planTwoPassStep(
            slots: []const StepSlotView,
            max_seq_len: u32,
            max_chunk: u32,
            prefer_prefill: bool,
            kv_pool: anytype,
        ) StepPlan {
            return planTwoPassStepWithOffload(slots, max_seq_len, max_chunk, prefer_prefill, kv_pool, .{});
        }
    };
}

test "two_pass_planner reserves decode blocks before prefill across block sizes" {
    const P = Planner(8, 16);
    const MockPool = struct {
        free_blocks: u32,
        evictable_blocks: u32,
        evict_calls: u32 = 0,

        pub fn freeBlocksCount(self: *const @This()) u32 {
            return self.free_blocks;
        }

        pub fn evictRadixLru(self: *@This(), target_blocks: usize) usize {
            self.evict_calls += 1;
            const take: u32 = @intCast(@min(target_blocks, @as(usize, self.evictable_blocks)));
            self.evictable_blocks -= take;
            self.free_blocks += take;
            return take;
        }
    };

    var pool = MockPool{ .free_blocks = 1, .evictable_blocks = 0 };
    const slots = [_]StepSlotView{
        .{ .in_use = true, .req_id = 1, .is_prefill = true, .prompt_len = 64, .processed_pos = 16, .seq_pos = 16, .owned_blocks = 1 },
        .{ .in_use = true, .req_id = 2, .is_prefill = false, .prompt_len = 16, .processed_pos = 16, .seq_pos = 15, .owned_blocks = 1, .dec_lookahead = 2 },
    };
    const plan = P.planTwoPassStep(&slots, 4096, 512, true, &pool);
    try std.testing.expectEqual(@as(usize, 1), plan.n_dec);
    try std.testing.expectEqual(@as(u32, 1), plan.reserved_dec_blocks);
    try std.testing.expectEqual(@as(?usize, null), plan.pf_index);
}

test "two_pass_planner adapts mixed prefill chunk and eviction target to KV length and decode slots" {
    const P = Planner(16, 16);
    const MockPool = struct {
        free_blocks: u32,
        evictable_blocks: u32,
        evict_requested: usize = 0,

        pub fn freeBlocksCount(self: *const @This()) u32 {
            return self.free_blocks;
        }

        pub fn evictRadixLru(self: *@This(), target_blocks: usize) usize {
            self.evict_requested += target_blocks;
            const take: u32 = @intCast(@min(target_blocks, @as(usize, self.evictable_blocks)));
            self.evictable_blocks -= take;
            self.free_blocks += take;
            return take;
        }
    };

    const k64: u32 = 64 * 1024;
    const k128: u32 = 128 * 1024;
    const k200: u32 = 200 * 1024;
    const k262: u32 = 262_144;

    // Pure prefill expands to max_scratch_chunk (2048).
    try std.testing.expectEqual(@as(u32, 2048), P.prefillChunkTargetWithContext(4096, 2048, 0, k262, 0));

    // Existing prefillAvailChunkCap wrapper uses seq_pos as pf_kv_len immediately.
    try std.testing.expectEqual(@as(u32, 384), P.prefillAvailChunkCap(4096, 2048, 1, 256, 0, k64 / 16, k64));
    try std.testing.expectEqual(@as(u32, 256), P.prefillAvailChunkCap(4096, 2048, 1, 256, 0, k128 / 16, k128));
    try std.testing.expectEqual(@as(u32, 192), P.prefillAvailChunkCap(4096, 2048, 1, 256, 0, k200 / 16, k200));
    try std.testing.expectEqual(@as(u32, 128), P.prefillAvailChunkCap(4096, 2048, 1, 256, 0, k262 / 16, k262));

    // Offload HRM hint lifts mixed chunk at 128K without exceeding mixed cap.
    try std.testing.expectEqual(@as(u32, 320), P.prefillAvailChunkCapWithContext(
        4096,
        2048,
        1,
        256,
        0,
        k128 / 16,
        k128,
        0,
        .{ .offload_active = true, .offload_prefetch_ratio = 320.0 },
    ));

    // planTwoPassStep records max_dec_kv_len and shrinks the eviction target for an arriving
    // short prefill from 512 tok (32 blks) to 128 tok (8 blks); passing plan.max_dec_kv_len
    // into prefillAvailChunkCapWithContext ensures the runtime cap matches even with ample free blocks.
    var pool = MockPool{ .free_blocks = 0, .evictable_blocks = 64 };
    const slots = [_]StepSlotView{
        .{ .in_use = true, .req_id = 1, .is_prefill = true, .prompt_len = 4096, .processed_pos = 0, .seq_pos = 0, .owned_blocks = 0 },
        .{ .in_use = true, .req_id = 2, .is_prefill = false, .prompt_len = k262, .processed_pos = k262, .seq_pos = k262, .owned_blocks = k262 / 16 + 1, .dec_lookahead = 1 },
    };
    const plan = P.planTwoPassStep(&slots, 512 * 1024, 2048, true, &pool);
    try std.testing.expectEqual(@as(usize, 1), plan.n_dec);
    try std.testing.expectEqual(@as(?usize, 0), plan.pf_index);
    try std.testing.expectEqual(k262, plan.max_dec_kv_len);
    try std.testing.expectEqual(@as(usize, 8), pool.evict_requested);
    try std.testing.expectEqual(@as(u32, 128), P.prefillAvailChunkCapWithContext(
        4096,
        2048,
        plan.n_dec,
        256,
        plan.reserved_dec_blocks,
        0,
        0,
        plan.max_dec_kv_len,
        .{},
    ));

    // planTwoPassStepWithOffload forwards the HRM hint into eviction sizing as well.
    var off_pool = MockPool{ .free_blocks = 0, .evictable_blocks = 64 };
    const off_slots = [_]StepSlotView{
        .{ .in_use = true, .req_id = 1, .is_prefill = true, .prompt_len = k128 + 4096, .processed_pos = k128, .seq_pos = k128, .owned_blocks = k128 / 16 },
        .{ .in_use = true, .req_id = 2, .is_prefill = false, .prompt_len = 64, .processed_pos = 64, .seq_pos = 64, .owned_blocks = 5, .dec_lookahead = 1 },
    };
    const off_plan = P.planTwoPassStepWithOffload(
        &off_slots,
        512 * 1024,
        2048,
        true,
        &off_pool,
        .{ .offload_active = true, .offload_prefetch_ratio = 320.0 },
    );
    try std.testing.expectEqual(@as(?usize, 0), off_plan.pf_index);
    try std.testing.expectEqual(@as(usize, 20), off_pool.evict_requested); // 320 / 16 = 20 blocks
}

test "two_pass_planner records dual-queue roles and disables barriers under SET_CU_MASK" {
    const P = Planner(8, 16);
    const MockPool = struct {
        free_blocks: u32,
        pub fn freeBlocksCount(self: *const @This()) u32 {
            return self.free_blocks;
        }
        pub fn evictRadixLru(_: *@This(), _: usize) usize {
            return 0;
        }
    };

    var pool = MockPool{ .free_blocks = 128 };
    const mixed_slots = [_]StepSlotView{
        .{ .in_use = true, .req_id = 1, .is_prefill = true, .prompt_len = 256, .processed_pos = 0, .seq_pos = 0, .owned_blocks = 0 },
        .{ .in_use = true, .req_id = 2, .is_prefill = false, .prompt_len = 64, .processed_pos = 64, .seq_pos = 64, .owned_blocks = 5, .dec_lookahead = 1 },
    };

    // Unified legacy default preserves `.unified` role and enabled barriers.
    const u_plan = P.planTwoPassStepWithDualQueue(&mixed_slots, 4096, 512, true, &pool, .{}, .{});
    try std.testing.expectEqual(QueueRole.unified, u_plan.active_queue_role);
    try std.testing.expect(u_plan.prefill_queue_role == null);
    try std.testing.expect(!u_plan.allow_concurrent_queues);
    try std.testing.expect(u_plan.allow_verify_mega);
    try std.testing.expect(u_plan.allow_stream_k_barrier);

    // Split + disjoint + restricted CU mask enables concurrent queues and disables barriers.
    var ps = step_pipeline.StepPipelineState.init(true);
    ps.dual_queue.split_mode = true;
    ps.dual_queue.rank_count = 1;
    ps.dual_queue.scratch_disjoint[0] = true;
    ps.dual_queue.cu_mask_restricted = true;
    ps.dual_queue.rank_cu_mask_restricted[0] = true;
    const s_plan = P.planTwoPassStepWithDualQueue(
        &mixed_slots,
        4096,
        512,
        true,
        &pool,
        .{},
        DualQueueHint.fromAdapter(&ps.dual_queue),
    );
    try std.testing.expectEqual(QueueRole.decode, s_plan.active_queue_role);
    try std.testing.expectEqual(@as(?QueueRole, .prefill), s_plan.prefill_queue_role);
    try std.testing.expect(s_plan.allow_concurrent_queues);
    try std.testing.expect(s_plan.cu_mask_restricted);
    try std.testing.expect(!s_plan.allow_verify_mega);
    try std.testing.expect(!s_plan.allow_stream_k_barrier);

    // Split + non-disjoint scratch disallows concurrent queues.
    const nd_plan = P.planTwoPassStepWithDualQueue(
        &mixed_slots,
        4096,
        512,
        true,
        &pool,
        .{},
        .{ .split_mode = true, .scratch_disjoint = false, .cu_mask_restricted = true },
    );
    try std.testing.expectEqual(QueueRole.decode, nd_plan.active_queue_role);
    try std.testing.expect(nd_plan.prefill_queue_role == null);
    try std.testing.expect(!nd_plan.allow_concurrent_queues);
    try std.testing.expect(!nd_plan.allow_verify_mega);

    // Pure prefill routes exclusively to `.prefill`.
    const pf_only = [_]StepSlotView{
        .{ .in_use = true, .req_id = 3, .is_prefill = true, .prompt_len = 256, .processed_pos = 0, .seq_pos = 0, .owned_blocks = 0 },
    };
    const pf_plan = P.planTwoPassStepWithDualQueue(
        &pf_only,
        4096,
        512,
        true,
        &pool,
        .{},
        .{ .split_mode = true, .scratch_disjoint = true, .cu_mask_restricted = false },
    );
    try std.testing.expectEqual(QueueRole.prefill, pf_plan.active_queue_role);
    try std.testing.expect(pf_plan.prefill_queue_role == null);
    try std.testing.expect(!pf_plan.allow_concurrent_queues);
    try std.testing.expect(pf_plan.allow_verify_mega);
    try std.testing.expect(pf_plan.allow_stream_k_barrier);
}
