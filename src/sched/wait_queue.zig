const std = @import("std");

/// Host-to-VRAM KV restore token cost divisor relative to full prefill compute.
pub const RESTORE_COST_DIV: usize = 8;

/// Default starvation promotion threshold (5 seconds) for queued requests.
pub const DEFAULT_MAX_WAIT_NS: u64 = 5_000_000_000;

pub const WaitCandidate = struct {
    index: usize,
    arrival_seq: u64,
    enqueued_ns: u64,
    is_preempted: bool,
    prompt_len: usize,
    prefix_hit_tokens: usize,
    restore_tokens: usize = 0,
    need_blocks: usize = 0,
};

pub fn effectiveCost(c: WaitCandidate) usize {
    const rem_compute = c.prompt_len -| c.prefix_hit_tokens;
    return rem_compute + (c.restore_tokens / RESTORE_COST_DIV);
}

pub fn isAged(c: WaitCandidate, now_ns: u64, max_wait_ns: u64) bool {
    if (max_wait_ns == 0) return false;
    return (now_ns -| c.enqueued_ns) >= max_wait_ns;
}

/// Returns true when candidate `a` should be admitted ahead of `b`.
/// Ordering tiers:
///   1. Preempted requests (oldest `arrival_seq` first) to prevent thrashing.
///   2. Starvation-aged requests (`now_ns - enqueued_ns >= max_wait_ns`, oldest first).
///   3. Lowest effective prefill+restore cost (maximizing radix prefix reuse),
///      breaking ties by `arrival_seq`.
pub fn isAhead(a: WaitCandidate, b: WaitCandidate, now_ns: u64, max_wait_ns: u64) bool {
    if (a.is_preempted != b.is_preempted) return a.is_preempted;
    if (a.is_preempted) {
        return a.arrival_seq < b.arrival_seq;
    }

    const a_aged = isAged(a, now_ns, max_wait_ns);
    const b_aged = isAged(b, now_ns, max_wait_ns);
    if (a_aged != b_aged) return a_aged;
    if (a_aged) {
        if (a.enqueued_ns != b.enqueued_ns) return a.enqueued_ns < b.enqueued_ns;
        return a.arrival_seq < b.arrival_seq;
    }

    const a_cost = effectiveCost(a);
    const b_cost = effectiveCost(b);
    if (a_cost != b_cost) return a_cost < b_cost;
    return a.arrival_seq < b.arrival_seq;
}

pub fn selectBestWaitingIndexForBudget(
    cands: []const WaitCandidate,
    now_ns: u64,
    max_wait_ns: u64,
    free_blocks: ?usize,
) ?usize {
    var best: ?WaitCandidate = null;
    for (cands) |cand| {
        if (free_blocks) |fb| {
            if (cand.need_blocks > fb) continue;
        }
        if (best == null or isAhead(cand, best.?, now_ns, max_wait_ns)) {
            best = cand;
        }
    }
    return if (best) |b| b.index else null;
}

pub fn selectBestWaitingIndex(cands: []const WaitCandidate, now_ns: u64, max_wait_ns: u64) usize {
    std.debug.assert(cands.len > 0);
    return selectBestWaitingIndexForBudget(cands, now_ns, max_wait_ns, null).?;
}

/// Upper bound on victim slots selected in a single chunk-boundary burst preemption plan.
pub const MAX_PLAN_PREEMPTIONS: usize = 16;

/// Per-slot client streaming buffer and async SDMA0 offload readiness snapshot
/// used by the TokenFlow chunk-boundary burst preemption planner.
pub const ClientBufferState = struct {
    slot_index: usize,
    arrival_seq: u64,
    buffered_tokens: usize,
    /// Optional per-client low-watermark override (defaults to `policy.low_watermark_tokens`).
    low_watermark_tokens: ?usize = null,
    /// True when the slot is actively decoding (distinct from prefill-only slots).
    is_decoding: bool = true,
    /// True when the slot's KV blocks are ready for asynchronous SDMA0 offload without stalling.
    sdma0_offload_ready: bool = false,
    /// Number of KV blocks currently held by this slot that preemption would reclaim.
    held_blocks: usize = 0,
    /// Number of decode tokens emitted so far (informational telemetry).
    emitted_tokens: usize = 0,

    pub fn slackTokens(self: ClientBufferState, default_low_watermark: usize) usize {
        const floor = self.low_watermark_tokens orelse default_low_watermark;
        return self.buffered_tokens -| floor;
    }

    pub fn isAboveLowWatermark(self: ClientBufferState, default_low_watermark: usize) bool {
        const floor = self.low_watermark_tokens orelse default_low_watermark;
        return self.buffered_tokens > floor;
    }
};

/// Tuning parameters for TokenFlow chunk-boundary burst preemption and graceful shedding.
pub const BurstPreemptPolicy = struct {
    /// Minimum client-buffered tokens preserved before a slot is eligible for preemption.
    low_watermark_tokens: usize = 32,
    /// Minimum active decoding slots that must remain running (never preempt the sole decoder).
    min_active_decoding_slots: usize = 1,
    /// Soft queue-depth threshold that triggers preemptive eviction of high-slack slots.
    burst_queue_threshold: usize = 16,
    /// Hard queue-depth cap beyond which excess queued arrivals are gracefully shed.
    hard_queue_cap: usize = 64,
    /// Maximum slots preempted at one chunk boundary (bounds async SDMA0 offload burst).
    max_preemptions_per_boundary: usize = 2,
    /// Minimum KV blocks a slot must hold to be worth reclaiming.
    min_reclaim_blocks: usize = 0,
    /// Break equal-slack ties in favor of slots whose async SDMA0 KV offload path is ready.
    prefer_sdma0_ready: bool = true,
};

pub const PreemptReason = enum {
    none,
    mid_chunk_deferred,
    no_burst_pressure,
    protected_sole_decoder,
    below_low_watermark,
    burst_preempt_and_shed,
    burst_preempt,
    graceful_shed_only,
};

/// Zero-alloc plan produced by `planBurstPreemption` for one scheduling boundary.
pub const PreemptDecision = struct {
    reason: PreemptReason = .none,
    preempt_slots: [MAX_PLAN_PREEMPTIONS]usize = @splat(0),
    preempt_count: usize = 0,
    /// Total KV blocks reclaimed across `victims()` (saturating).
    reclaimed_blocks: usize = 0,
    /// Excess queued arrivals to shed gracefully (`queued_depth -| hard_queue_cap`).
    shed_arrivals: usize = 0,
    /// True when burst pressure exists but preemption was refused mid-chunk to preserve `AqlGraph`.
    deferred_mid_chunk: bool = false,

    pub fn victims(self: *const PreemptDecision) []const usize {
        return self.preempt_slots[0..self.preempt_count];
    }

    pub fn shouldPreempt(self: *const PreemptDecision) bool {
        return self.preempt_count > 0;
    }

    pub fn shouldShed(self: *const PreemptDecision) bool {
        return self.shed_arrivals > 0;
    }
};

fn isBetterPreemptVictim(
    a: ClientBufferState,
    b: ClientBufferState,
    policy: BurstPreemptPolicy,
) bool {
    const a_slack = a.slackTokens(policy.low_watermark_tokens);
    const b_slack = b.slackTokens(policy.low_watermark_tokens);
    if (a_slack != b_slack) return a_slack > b_slack;

    if (policy.prefer_sdma0_ready and a.sdma0_offload_ready != b.sdma0_offload_ready) {
        return a.sdma0_offload_ready;
    }

    if (a.buffered_tokens != b.buffered_tokens) return a.buffered_tokens > b.buffered_tokens;
    if (a.held_blocks != b.held_blocks) return a.held_blocks > b.held_blocks;
    if (a.arrival_seq != b.arrival_seq) return a.arrival_seq > b.arrival_seq;
    return a.slot_index < b.slot_index;
}

fn containsPos(selected: []const usize, pos: usize) bool {
    for (selected) |s| {
        if (s == pos) return true;
    }
    return false;
}

/// Pure, zero-allocation TokenFlow burst preemption planner.
///
/// Guarantees:
///   - Preemption happens **only** when `on_chunk_boundary == true` so in-flight
///     `AqlGraph` executions stay valid mid-chunk.
///   - Never preempts the sole active decoding slot (`@max(min_active_decoding_slots, 1)`).
///   - Never preempts a slot at or below its client buffer low-watermark floor.
///   - Prioritizes deepest streaming buffer slack, breaking ties by async `SDMA0`
///     KV offload readiness, raw buffer depth, reclaimable blocks, and newest arrival.
///   - Always reports graceful arrival shedding (`queued_depth -| hard_queue_cap`)
///     when queue depth exceeds `hard_queue_cap`.
pub fn planBurstPreemption(
    slots: []const ClientBufferState,
    queued_depth: usize,
    needed_blocks: usize,
    on_chunk_boundary: bool,
    policy: BurstPreemptPolicy,
) PreemptDecision {
    const shed_arrivals = queued_depth -| policy.hard_queue_cap;
    const has_pressure = (queued_depth >= policy.burst_queue_threshold) or (needed_blocks > 0);
    if (!has_pressure) {
        return .{
            .reason = if (shed_arrivals > 0) .graceful_shed_only else .no_burst_pressure,
            .shed_arrivals = shed_arrivals,
        };
    }

    if (!on_chunk_boundary) {
        return .{
            .reason = .mid_chunk_deferred,
            .shed_arrivals = shed_arrivals,
            .deferred_mid_chunk = true,
        };
    }

    if (slots.len == 0) {
        return .{
            .reason = if (shed_arrivals > 0) .graceful_shed_only else .no_burst_pressure,
            .shed_arrivals = shed_arrivals,
        };
    }

    const min_decoders = @max(policy.min_active_decoding_slots, @as(usize, 1));
    var remaining_decoders: usize = 0;
    for (slots) |slot| {
        if (slot.is_decoding) remaining_decoders += 1;
    }

    const min_reclaim = if (needed_blocks > 0) @max(policy.min_reclaim_blocks, @as(usize, 1)) else policy.min_reclaim_blocks;
    const max_pick = @min(policy.max_preemptions_per_boundary, MAX_PLAN_PREEMPTIONS);
    var decision = PreemptDecision{
        .shed_arrivals = shed_arrivals,
    };
    var selected_pos: [MAX_PLAN_PREEMPTIONS]usize = undefined;
    var saw_protected_decoder = false;
    var saw_below_low_watermark = false;

    while (decision.preempt_count < max_pick) {
        if (needed_blocks > 0 and decision.reclaimed_blocks >= needed_blocks) break;

        var best_pos: ?usize = null;
        for (slots, 0..) |slot, pos| {
            if (containsPos(selected_pos[0..decision.preempt_count], pos)) continue;
            if (!slot.isAboveLowWatermark(policy.low_watermark_tokens)) {
                saw_below_low_watermark = true;
                continue;
            }
            if (slot.held_blocks < min_reclaim) continue;
            if (slot.is_decoding and remaining_decoders <= min_decoders) {
                saw_protected_decoder = true;
                continue;
            }
            if (best_pos == null or isBetterPreemptVictim(slot, slots[best_pos.?], policy)) {
                best_pos = pos;
            }
        }

        const pick_pos = best_pos orelse break;
        const victim = slots[pick_pos];
        selected_pos[decision.preempt_count] = pick_pos;
        decision.preempt_slots[decision.preempt_count] = victim.slot_index;
        decision.preempt_count += 1;
        decision.reclaimed_blocks = decision.reclaimed_blocks +| victim.held_blocks;
        if (victim.is_decoding) remaining_decoders -= 1;
    }

    if (decision.preempt_count > 0) {
        decision.reason = if (shed_arrivals > 0) .burst_preempt_and_shed else .burst_preempt;
    } else if (shed_arrivals > 0) {
        decision.reason = .graceful_shed_only;
    } else if (saw_protected_decoder) {
        decision.reason = .protected_sole_decoder;
    } else if (saw_below_low_watermark) {
        decision.reason = .below_low_watermark;
    } else {
        decision.reason = .no_burst_pressure;
    }

    return decision;
}

test "wait_queue orders by prefix-hit + restore-cost, preserves preempted, and prevents starvation" {
    const now: u64 = 10_000_000_000;
    const max_wait: u64 = DEFAULT_MAX_WAIT_NS;

    // 1. High prefix-hit request jumps ahead of cold prompt; restore cost adds 1/8 weight on top of remaining compute.
    const cands_hit = [_]WaitCandidate{
        .{ .index = 0, .arrival_seq = 1, .enqueued_ns = now - 100_000_000, .is_preempted = false, .prompt_len = 8192, .prefix_hit_tokens = 0, .restore_tokens = 0 },
        .{ .index = 1, .arrival_seq = 2, .enqueued_ns = now - 50_000_000, .is_preempted = false, .prompt_len = 8192, .prefix_hit_tokens = 7680, .restore_tokens = 0 },
        .{ .index = 2, .arrival_seq = 3, .enqueued_ns = now - 40_000_000, .is_preempted = false, .prompt_len = 8192, .prefix_hit_tokens = 4096, .restore_tokens = 2048 },
        .{ .index = 3, .arrival_seq = 4, .enqueued_ns = now - 30_000_000, .is_preempted = false, .prompt_len = 8192, .prefix_hit_tokens = 4096, .restore_tokens = 0 },
    };
    try std.testing.expectEqual(@as(usize, 512), effectiveCost(cands_hit[1]));
    try std.testing.expectEqual(@as(usize, 4352), effectiveCost(cands_hit[2]));
    try std.testing.expectEqual(@as(usize, 4096), effectiveCost(cands_hit[3]));
    try std.testing.expect(isAhead(cands_hit[3], cands_hit[2], now, max_wait));
    try std.testing.expectEqual(@as(usize, 1), selectBestWaitingIndex(&cands_hit, now, max_wait));

    // 2. Starvation aging promotes an old cold request ahead of a newer prefix-hit request.
    const cands_aged = [_]WaitCandidate{
        .{ .index = 0, .arrival_seq = 1, .enqueued_ns = now - 6_000_000_000, .is_preempted = false, .prompt_len = 16384, .prefix_hit_tokens = 0 },
        .{ .index = 1, .arrival_seq = 2, .enqueued_ns = now - 50_000_000, .is_preempted = false, .prompt_len = 8192, .prefix_hit_tokens = 8000 },
    };
    try std.testing.expectEqual(@as(usize, 0), selectBestWaitingIndex(&cands_aged, now, max_wait));

    // 3. Preempted request wins over both aged and high-hit requests to avoid eviction thrashing.
    const cands_preempt = [_]WaitCandidate{
        .{ .index = 0, .arrival_seq = 5, .enqueued_ns = now - 8_000_000_000, .is_preempted = false, .prompt_len = 4096, .prefix_hit_tokens = 4000 },
        .{ .index = 1, .arrival_seq = 2, .enqueued_ns = now - 1_000_000_000, .is_preempted = true, .prompt_len = 16384, .prefix_hit_tokens = 0 },
    };
    try std.testing.expectEqual(@as(usize, 1), selectBestWaitingIndex(&cands_preempt, now, max_wait));

    // 4. Streaming isAhead selection ranks beyond 256 queued entries without truncation.
    var large_cands: [300]WaitCandidate = undefined;
    for (&large_cands, 0..) |*c, idx| {
        c.* = .{
            .index = idx,
            .arrival_seq = idx + 1,
            .enqueued_ns = now - 50_000_000,
            .is_preempted = false,
            .prompt_len = 8192,
            .prefix_hit_tokens = if (idx == 299) 7936 else 0,
        };
    }
    var best_stream: ?WaitCandidate = null;
    for (large_cands) |cand| {
        if (best_stream == null or isAhead(cand, best_stream.?, now, max_wait)) {
            best_stream = cand;
        }
    }
    try std.testing.expectEqual(@as(usize, 299), best_stream.?.index);
    try std.testing.expectEqual(@as(usize, 299), selectBestWaitingIndex(&large_cands, now, max_wait));

    // 5. Budget-constrained admission skips infeasible top-ranked candidates and picks the best feasible one.
    const budget_cands = [_]WaitCandidate{
        .{ .index = 0, .arrival_seq = 1, .enqueued_ns = now - 8_000_000_000, .is_preempted = true, .prompt_len = 32768, .prefix_hit_tokens = 0, .need_blocks = 2048 },
        .{ .index = 1, .arrival_seq = 2, .enqueued_ns = now - 100_000_000, .is_preempted = false, .prompt_len = 8192, .prefix_hit_tokens = 4096, .need_blocks = 256 },
        .{ .index = 2, .arrival_seq = 3, .enqueued_ns = now - 50_000_000, .is_preempted = false, .prompt_len = 4096, .prefix_hit_tokens = 2048, .need_blocks = 128 },
    };
    try std.testing.expectEqual(@as(?usize, 0), selectBestWaitingIndexForBudget(&budget_cands, now, max_wait, null));
    try std.testing.expectEqual(@as(?usize, 2), selectBestWaitingIndexForBudget(&budget_cands, now, max_wait, 192));
    try std.testing.expectEqual(@as(?usize, null), selectBestWaitingIndexForBudget(&budget_cands, now, max_wait, 64));
}

test "planBurstPreemption refuses mid-chunk preemption while honoring graceful shedding" {
    const policy = BurstPreemptPolicy{
        .low_watermark_tokens = 32,
        .burst_queue_threshold = 16,
        .hard_queue_cap = 24,
        .max_preemptions_per_boundary = 2,
    };
    const slots = [_]ClientBufferState{
        .{ .slot_index = 0, .arrival_seq = 1, .buffered_tokens = 256, .sdma0_offload_ready = true, .held_blocks = 64 },
        .{ .slot_index = 1, .arrival_seq = 2, .buffered_tokens = 128, .sdma0_offload_ready = true, .held_blocks = 32 },
    };

    // Mid-chunk burst: zero preemptions (AqlGraph stays valid), deferral flagged.
    const d_mid = planBurstPreemption(&slots, 20, 64, false, policy);
    try std.testing.expect(!d_mid.shouldPreempt());
    try std.testing.expect(d_mid.deferred_mid_chunk);
    try std.testing.expectEqual(PreemptReason.mid_chunk_deferred, d_mid.reason);
    try std.testing.expectEqual(@as(usize, 0), d_mid.shed_arrivals);

    // Mid-chunk overflow burst: still zero preemptions, excess queued arrivals shed gracefully.
    const d_mid_shed = planBurstPreemption(&slots, 30, 64, false, policy);
    try std.testing.expect(!d_mid_shed.shouldPreempt());
    try std.testing.expect(d_mid_shed.deferred_mid_chunk);
    try std.testing.expectEqual(PreemptReason.mid_chunk_deferred, d_mid_shed.reason);
    try std.testing.expectEqual(@as(usize, 6), d_mid_shed.shed_arrivals);
    try std.testing.expect(d_mid_shed.shouldShed());

    // No pressure mid-chunk: not flagged as deferred.
    const d_idle = planBurstPreemption(&slots, 4, 0, false, policy);
    try std.testing.expect(!d_idle.shouldPreempt());
    try std.testing.expect(!d_idle.deferred_mid_chunk);
    try std.testing.expectEqual(PreemptReason.no_burst_pressure, d_idle.reason);
}

test "planBurstPreemption protects sole decoder and enforces low-watermark buffer floor" {
    const policy = BurstPreemptPolicy{
        .low_watermark_tokens = 64,
        .min_active_decoding_slots = 0, // Must still clamp to >= 1 to protect sole decoder.
        .burst_queue_threshold = 16,
        .hard_queue_cap = 64,
        .max_preemptions_per_boundary = 4,
    };

    // 1. Sole active decoding slot with massive buffer slack is never preempted.
    const sole = [_]ClientBufferState{
        .{ .slot_index = 7, .arrival_seq = 1, .buffered_tokens = 1024, .is_decoding = true, .sdma0_offload_ready = true, .held_blocks = 512 },
    };
    const d_sole = planBurstPreemption(&sole, 20, 128, true, policy);
    try std.testing.expect(!d_sole.shouldPreempt());
    try std.testing.expectEqual(PreemptReason.protected_sole_decoder, d_sole.reason);

    // 2. Sole decoder is protected while a prefill-only slot with headroom can be preempted.
    const mixed = [_]ClientBufferState{
        .{ .slot_index = 0, .arrival_seq = 1, .buffered_tokens = 1024, .is_decoding = true, .sdma0_offload_ready = true, .held_blocks = 256 },
        .{ .slot_index = 1, .arrival_seq = 2, .buffered_tokens = 128, .is_decoding = false, .sdma0_offload_ready = false, .held_blocks = 64 },
    };
    const d_mixed = planBurstPreemption(&mixed, 20, 32, true, policy);
    try std.testing.expectEqual(@as(usize, 1), d_mixed.preempt_count);
    try std.testing.expectEqual(@as(usize, 1), d_mixed.victims()[0]);
    try std.testing.expectEqual(@as(usize, 64), d_mixed.reclaimed_blocks);

    // 3. Slots at or below low watermark (including per-client override) are never preempted.
    const low_buf = [_]ClientBufferState{
        .{ .slot_index = 0, .arrival_seq = 1, .buffered_tokens = 64, .is_decoding = true, .sdma0_offload_ready = true, .held_blocks = 64 },
        .{ .slot_index = 1, .arrival_seq = 2, .buffered_tokens = 100, .low_watermark_tokens = 100, .is_decoding = true, .sdma0_offload_ready = true, .held_blocks = 64 },
        .{ .slot_index = 2, .arrival_seq = 3, .buffered_tokens = 16, .is_decoding = true, .sdma0_offload_ready = true, .held_blocks = 64 },
    };
    const d_low = planBurstPreemption(&low_buf, 20, 64, true, policy);
    try std.testing.expect(!d_low.shouldPreempt());
    try std.testing.expectEqual(PreemptReason.below_low_watermark, d_low.reason);
}

test "planBurstPreemption ranks by buffer slack then SDMA0 readiness and deterministic tie-breaks" {
    const base_policy = BurstPreemptPolicy{
        .low_watermark_tokens = 32,
        .burst_queue_threshold = 16,
        .hard_queue_cap = 64,
        .max_preemptions_per_boundary = 2,
        .prefer_sdma0_ready = true,
    };

    // Slots 0 & 2 share max slack (96); slot 2 is SDMA0-ready so it beats slot 0.
    // Slots 1 & 3 share slack (64); slot 3 has deeper raw buffer (via higher override) so it beats slot 1.
    // Slot 4 has largest raw buffer (120) but lower slack (20) due to high client low-watermark (100).
    const slots = [_]ClientBufferState{
        .{ .slot_index = 10, .arrival_seq = 5, .buffered_tokens = 128, .sdma0_offload_ready = false, .held_blocks = 32 },
        .{ .slot_index = 11, .arrival_seq = 6, .buffered_tokens = 96, .sdma0_offload_ready = true, .held_blocks = 32 },
        .{ .slot_index = 12, .arrival_seq = 4, .buffered_tokens = 128, .sdma0_offload_ready = true, .held_blocks = 32 },
        .{ .slot_index = 13, .arrival_seq = 7, .buffered_tokens = 112, .low_watermark_tokens = 48, .sdma0_offload_ready = true, .held_blocks = 32 },
        .{ .slot_index = 14, .arrival_seq = 8, .buffered_tokens = 120, .low_watermark_tokens = 100, .sdma0_offload_ready = true, .held_blocks = 32 },
    };

    const d = planBurstPreemption(&slots, 24, 0, true, base_policy);
    try std.testing.expectEqual(PreemptReason.burst_preempt, d.reason);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 12, 10 }, d.victims());

    // Without SDMA0 preference, slot 10 (newer arrival_seq=5 vs 4) wins the equal-slack tie.
    var no_sdma_policy = base_policy;
    no_sdma_policy.prefer_sdma0_ready = false;
    const d_no_sdma = planBurstPreemption(&slots, 24, 0, true, no_sdma_policy);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 10, 12 }, d_no_sdma.victims());

    // Stops early once needed_blocks is satisfied even before max_preemptions_per_boundary.
    const d_one = planBurstPreemption(&slots, 24, 32, true, base_policy);
    try std.testing.expectEqualSlices(usize, &[_]usize{12}, d_one.victims());
    try std.testing.expectEqual(@as(usize, 32), d_one.reclaimed_blocks);

    // Equal slack + SDMA0 + raw buffer + held_blocks: newer arrival_seq beats older, then lower slot_index.
    const ties = [_]ClientBufferState{
        .{ .slot_index = 2, .arrival_seq = 10, .buffered_tokens = 100, .sdma0_offload_ready = true, .held_blocks = 16 },
        .{ .slot_index = 5, .arrival_seq = 20, .buffered_tokens = 100, .sdma0_offload_ready = true, .held_blocks = 16 },
        .{ .slot_index = 1, .arrival_seq = 20, .buffered_tokens = 100, .sdma0_offload_ready = true, .held_blocks = 16 },
    };
    const d_tie = planBurstPreemption(&ties, 16, 16, true, base_policy);
    try std.testing.expectEqualSlices(usize, &[_]usize{1}, d_tie.victims());
}

test "planBurstPreemption handles zero-slot and overflow edges safely" {
    const policy = BurstPreemptPolicy{
        .low_watermark_tokens = 16,
        .burst_queue_threshold = 16,
        .hard_queue_cap = 32,
        .max_preemptions_per_boundary = std.math.maxInt(usize),
    };

    // Empty slots without overflow.
    const d_empty = planBurstPreemption(&.{}, 20, 64, true, policy);
    try std.testing.expect(!d_empty.shouldPreempt());
    try std.testing.expectEqual(@as(usize, 0), d_empty.shed_arrivals);
    try std.testing.expectEqual(PreemptReason.no_burst_pressure, d_empty.reason);

    // Empty slots with overflow queue depth: graceful shed only.
    const d_empty_shed = planBurstPreemption(&.{}, std.math.maxInt(usize), 64, true, policy);
    try std.testing.expect(!d_empty_shed.shouldPreempt());
    try std.testing.expectEqual(std.math.maxInt(usize) - 32, d_empty_shed.shed_arrivals);
    try std.testing.expectEqual(PreemptReason.graceful_shed_only, d_empty_shed.reason);

    // Saturating reclaimed_blocks + MAX_PLAN_PREEMPTIONS cap across 20 slots.
    var many: [20]ClientBufferState = undefined;
    for (&many, 0..) |*s, i| {
        s.* = .{
            .slot_index = 100 + i,
            .arrival_seq = i + 1,
            .buffered_tokens = std.math.maxInt(usize),
            .low_watermark_tokens = 16,
            .is_decoding = true,
            .sdma0_offload_ready = (i % 2 == 0),
            .held_blocks = std.math.maxInt(usize) / 2 + 100,
        };
    }
    const d_cap = planBurstPreemption(&many, 100, 0, true, policy);
    try std.testing.expectEqual(MAX_PLAN_PREEMPTIONS, d_cap.preempt_count);
    try std.testing.expectEqual(std.math.maxInt(usize), d_cap.reclaimed_blocks);
    try std.testing.expectEqual(@as(usize, 68), d_cap.shed_arrivals);
    try std.testing.expectEqual(PreemptReason.burst_preempt_and_shed, d_cap.reason);
}

test "planBurstPreemption deterministic multi-burst c=16+ simulation" {
    const policy = BurstPreemptPolicy{
        .low_watermark_tokens = 32,
        .min_active_decoding_slots = 1,
        .burst_queue_threshold = 16,
        .hard_queue_cap = 24,
        .max_preemptions_per_boundary = 2,
    };

    var active: [18]ClientBufferState = undefined;
    var active_len: usize = 18;
    for (0..active_len) |i| {
        active[i] = .{
            .slot_index = i,
            .arrival_seq = i + 1,
            .buffered_tokens = 24 + (i * 12), // slots 0..0 below/at floor; higher slots deep slack.
            .is_decoding = true,
            .sdma0_offload_ready = (i % 3 == 0),
            .held_blocks = 32,
        };
    }

    // Burst schedule: alternating mid-chunk and chunk-boundary ticks with c=16, c=28, c=18 bursts.
    const Tick = struct { queued: usize, needed_blocks: usize, boundary: bool };
    const ticks = [_]Tick{
        .{ .queued = 16, .needed_blocks = 64, .boundary = false },
        .{ .queued = 28, .needed_blocks = 64, .boundary = false },
        .{ .queued = 28, .needed_blocks = 64, .boundary = true },
        .{ .queued = 20, .needed_blocks = 32, .boundary = true },
        .{ .queued = 18, .needed_blocks = 32, .boundary = false },
        .{ .queued = 18, .needed_blocks = 64, .boundary = true },
        .{ .queued = 6, .needed_blocks = 0, .boundary = true },
    };

    var total_preempted: usize = 0;
    var total_shed: usize = 0;
    for (ticks) |t| {
        const d = planBurstPreemption(active[0..active_len], t.queued, t.needed_blocks, t.boundary, policy);
        total_shed += d.shed_arrivals;

        if (!t.boundary) {
            try std.testing.expectEqual(@as(usize, 0), d.preempt_count);
            if (t.queued >= policy.burst_queue_threshold or t.needed_blocks > 0) {
                try std.testing.expect(d.deferred_mid_chunk);
            }
            continue;
        }

        // Remove selected victims and verify invariants strictly on every boundary.
        for (d.victims()) |vic_slot| {
            var found = false;
            var j: usize = 0;
            while (j < active_len) : (j += 1) {
                if (active[j].slot_index == vic_slot) {
                    try std.testing.expect(active[j].isAboveLowWatermark(policy.low_watermark_tokens));
                    active[j] = active[active_len - 1];
                    active_len -= 1;
                    total_preempted += 1;
                    found = true;
                    break;
                }
            }
            try std.testing.expect(found);
        }

        var decoders_alive: usize = 0;
        for (active[0..active_len]) |s| {
            if (s.is_decoding) decoders_alive += 1;
        }
        try std.testing.expect(decoders_alive >= 1);
    }

    // Two mid-chunk/boundary ticks at queued=28 shed 4 each (total 8);
    // boundary ticks preempted 2 + 1 + 2 = 5 highest-slack slots.
    try std.testing.expectEqual(@as(usize, 8), total_shed);
    try std.testing.expectEqual(@as(usize, 5), total_preempted);
    try std.testing.expectEqual(@as(usize, 13), active_len);
}

test "planBurstPreemption skips zero-block victims for block-driven preemption" {
    const policy = BurstPreemptPolicy{
        .low_watermark_tokens = 32,
        .burst_queue_threshold = 16,
        .hard_queue_cap = 64,
        .max_preemptions_per_boundary = 2,
        .min_reclaim_blocks = 0,
    };

    const slots = [_]ClientBufferState{
        .{ .slot_index = 0, .arrival_seq = 1, .buffered_tokens = 512, .is_decoding = true, .sdma0_offload_ready = true, .held_blocks = 0 },
        .{ .slot_index = 1, .arrival_seq = 2, .buffered_tokens = 128, .is_decoding = true, .sdma0_offload_ready = false, .held_blocks = 24 },
        .{ .slot_index = 2, .arrival_seq = 3, .buffered_tokens = 64, .is_decoding = true, .sdma0_offload_ready = true, .held_blocks = 0 },
    };

    // Block-driven preemption skips held_blocks == 0 even with highest slack and SDMA0 readiness.
    const d_block = planBurstPreemption(&slots, 4, 16, true, policy);
    try std.testing.expectEqual(PreemptReason.burst_preempt, d_block.reason);
    try std.testing.expectEqualSlices(usize, &[_]usize{1}, d_block.victims());
    try std.testing.expectEqual(@as(usize, 24), d_block.reclaimed_blocks);

    // Block-driven preemption with only zero-block candidates preempts nobody.
    const zero_only = [_]ClientBufferState{
        .{ .slot_index = 0, .arrival_seq = 1, .buffered_tokens = 512, .is_decoding = true, .sdma0_offload_ready = true, .held_blocks = 0 },
        .{ .slot_index = 1, .arrival_seq = 2, .buffered_tokens = 256, .is_decoding = true, .sdma0_offload_ready = true, .held_blocks = 0 },
    };
    const d_none = planBurstPreemption(&zero_only, 4, 16, true, policy);
    try std.testing.expect(!d_none.shouldPreempt());
    try std.testing.expectEqual(@as(usize, 0), d_none.reclaimed_blocks);

    // Queue-only pressure (needed_blocks == 0) preserves min_reclaim_blocks == 0 eligibility.
    const d_queue = planBurstPreemption(&slots, 20, 0, true, policy);
    try std.testing.expectEqual(PreemptReason.burst_preempt, d_queue.reason);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 0, 1 }, d_queue.victims());
}
