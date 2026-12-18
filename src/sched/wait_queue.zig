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
