//! Shared decode-first two-pass step planner for paged-KV + Radix LRU engines.
//! Pass 1 reserves KV lookahead blocks for all active decode slots first (evicting
//! Radix LRU leaves when needed) so prefill chunks never starve active decodes.
const std = @import("std");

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
            pf_index: ?usize = null,
            any_in_use: bool = false,
            newest_active_index: ?usize = null,
        };

        pub fn extraBlocksForLen(owned_blocks: usize, max_seq_len: u32, end_pos: u32) u32 {
            const clamped = @min(max_seq_len, end_pos);
            const req_blks = std.math.divCeil(u32, clamped, kv_block_size) catch unreachable;
            return req_blks -| @as(u32, @intCast(owned_blocks));
        }

        pub fn prefillChunkTarget(pf_rem: u32, max_chunk: u32, n_dec: usize) u32 {
            const cap = if (n_dec > 0) @min(max_chunk, 512) else max_chunk;
            return @min(pf_rem, cap);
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
            var chunk_cap = prefillChunkTarget(pf_rem, max_chunk, n_dec);
            const free_for_pf: u32 = free_blocks -| reserved_dec_blocks;
            const block_cap_toks: u32 = (@as(u32, @intCast(owned_blocks)) *| kv_block_size) -| seq_pos;
            const avail_toks: u32 = free_for_pf *| kv_block_size +| block_cap_toks;
            if (avail_toks > 0) chunk_cap = @min(chunk_cap, avail_toks);
            return chunk_cap;
        }

        pub fn planTwoPassStep(
            slots: []const StepSlotView,
            max_seq_len: u32,
            max_chunk: u32,
            prefer_prefill: bool,
            kv_pool: anytype,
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
                    }
                }
            }

            for (slots, 0..) |sl, idx| {
                if (!sl.in_use or !sl.is_prefill) continue;
                const pf_rem: u32 = @intCast(sl.prompt_len -| sl.processed_pos);
                const chunk_target = prefillChunkTarget(pf_rem, max_chunk, plan.n_dec);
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
