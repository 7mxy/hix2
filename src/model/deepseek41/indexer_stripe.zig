//! Lossless TP-striped DSA indexer key ownership (`pos % tp`) planner and
//! exact `(score desc, pos asc)` k-way top-k merge.
//!
//! Why local top-K is mathematically lossless for global top-K:
//! Under the strict total order `(score desc, pos asc)`, if candidate `(s, p)`
//! belongs to the global top-K across all positions `0..seq_len`, then strictly
//! fewer than `K` candidates across ALL ranks beat `(s, p)`. In particular,
//! strictly fewer than `K` candidates on its owning rank `r = p % tp` beat it,
//! so `(s, p)` is guaranteed to appear in rank `r`'s local top-K. Merging the
//! `tp` locally sorted top-K lists yields the bit-exact same top-K sequence as
//! unsharded global scoring while reclaiming `(tp - 1) / tp` of replicated
//! indexer key VRAM per rank (e.g. `75%` at `TP=4`).

const std = @import("std");

pub const MAX_TP_WORLD: usize = 16;

/// Owning TP rank for global key position `global_pos`.
pub inline fn ownerRank(global_pos: u32, tp_world: u32) u32 {
    std.debug.assert(tp_world >= 1);
    return global_pos % tp_world;
}

/// Rank-local row index corresponding to global key position `global_pos`.
pub inline fn localPos(global_pos: u32, tp_world: u32) u32 {
    std.debug.assert(tp_world >= 1);
    return global_pos / tp_world;
}

/// Global key position corresponding to `(rank, local_pos)` under `pos % tp`.
pub inline fn globalPos(local_pos: u32, rank: u32, tp_world: u32) u32 {
    std.debug.assert(tp_world >= 1 and rank < tp_world);
    return local_pos * tp_world + rank;
}

/// Number of key rows owned by `rank` when `seq_len` positions are striped by `pos % tp`.
pub fn shardLen(seq_len: u32, tp_world: u32, rank: u32) u32 {
    std.debug.assert(tp_world >= 1 and rank < tp_world);
    if (rank >= seq_len) return 0;
    return (seq_len - 1 - rank) / tp_world + 1;
}

/// Worst-case per-rank row capacity needed to hold any shard of `full_cap` rows.
pub fn maxShardCap(full_cap: usize, tp_world: u32) usize {
    if (tp_world <= 1 or full_cap == 0) return full_cap;
    const w: usize = tp_world;
    return (full_cap + w - 1) / w;
}

pub const StripedIndexPlan = struct {
    duplicated_bytes_per_rank: usize = 0,
    striped_bytes_per_rank: usize = 0,
    reclaimed_bytes_per_rank: usize = 0,
    extra_static_expert_slots: usize = 0,
};

/// Computes exact per-rank VRAM reclamation when indexer keys are striped by
/// `pos % tp` instead of replicated across every rank, and converts freed bytes
/// into additional static expert slots (zero hardcoded GPU constants).
pub fn planStripedIndexerVram(
    owner_caps: []const usize,
    idx_dim: usize,
    has_full_fp16_index_k: bool,
    has_i8_index_k: bool,
    scale_bytes_per_row: usize,
    tp_world: u32,
    per_slot_expert_bytes: usize,
) StripedIndexPlan {
    if (idx_dim == 0 or tp_world == 0) return .{};
    const row_bytes_fp16: usize = if (has_full_fp16_index_k) std.math.mul(usize, idx_dim, 2) catch return .{} else 0;
    const row_bytes_i8: usize = if (has_i8_index_k) std.math.add(usize, idx_dim, scale_bytes_per_row) catch return .{} else 0;
    const bytes_per_row: usize = std.math.add(usize, row_bytes_fp16, row_bytes_i8) catch return .{};
    if (bytes_per_row == 0) return .{};

    var dup_bytes: usize = 0;
    var stripe_bytes: usize = 0;
    for (owner_caps) |cap| {
        const dup_o = std.math.mul(usize, cap, bytes_per_row) catch return .{};
        const stripe_o = std.math.mul(usize, maxShardCap(cap, tp_world), bytes_per_row) catch return .{};
        dup_bytes = std.math.add(usize, dup_bytes, dup_o) catch return .{};
        stripe_bytes = std.math.add(usize, stripe_bytes, stripe_o) catch return .{};
    }
    const reclaimed = dup_bytes -| stripe_bytes;
    const extra_slots = if (per_slot_expert_bytes > 0) reclaimed / per_slot_expert_bytes else 0;
    return .{
        .duplicated_bytes_per_rank = dup_bytes,
        .striped_bytes_per_rank = stripe_bytes,
        .reclaimed_bytes_per_rank = reclaimed,
        .extra_static_expert_slots = extra_slots,
    };
}

pub const Candidate = struct {
    score: f32,
    pos: u32,
};

/// Strict total order matching GPU radix top-k: descending score, ascending pos.
/// NaN scores always sort strictly after finite/infinite numbers.
/// `+0.0` and `-0.0` compare equal and break ties by ascending `pos`.
pub inline fn isBetter(a: Candidate, b: Candidate) bool {
    const a_nan = std.math.isNan(a.score);
    const b_nan = std.math.isNan(b.score);
    if (a_nan != b_nan) return !a_nan;
    if (a_nan) return a.pos < b.pos;
    if (a.score != b.score) return a.score > b.score;
    return a.pos < b.pos;
}

/// Sort candidates in-place by exact `(score desc, pos asc)`.
pub fn sortCandidatesDescPosAsc(items: []Candidate) void {
    std.mem.sort(Candidate, items, {}, struct {
        fn lessThan(_: void, a: Candidate, b: Candidate) bool {
            return isBetter(a, b);
        }
    }.lessThan);
}

/// Selects up to `out.len` best candidates from one rank's local shard scores
/// (`scores[local_idx]` represents `global_pos = local_idx * tp_world + rank`).
/// Emits candidates sorted strictly by `(score desc, pos asc)`.
pub fn selectLocalTopK(
    scores: []const f32,
    rank: u32,
    tp_world: u32,
    out: []Candidate,
) usize {
    if (out.len == 0 or scores.len == 0 or tp_world == 0 or rank >= tp_world) return 0;
    const k = @min(out.len, scores.len);
    var filled: usize = 0;

    for (scores, 0..) |s, li| {
        const gpos = globalPos(@intCast(li), rank, tp_world);
        const cand: Candidate = .{ .score = s, .pos = gpos };
        if (filled < k) {
            out[filled] = cand;
            filled += 1;
            var j = filled - 1;
            while (j > 0 and isBetter(out[j], out[j - 1])) : (j -= 1) {
                std.mem.swap(Candidate, &out[j], &out[j - 1]);
            }
        } else if (isBetter(cand, out[k - 1])) {
            out[k - 1] = cand;
            var j = k - 1;
            while (j > 0 and isBetter(out[j], out[j - 1])) : (j -= 1) {
                std.mem.swap(Candidate, &out[j], &out[j - 1]);
            }
        }
    }
    return filled;
}

/// Zero-allocation k-way merge of up to `MAX_TP_WORLD` locally sorted `(score desc, pos asc)`
/// top-K candidate lists into the bit-exact global top-K position list.
pub fn mergeStripedTopK(
    rank_lists: []const []const Candidate,
    k: usize,
    out_positions: []u32,
) usize {
    const target = @min(k, out_positions.len);
    if (target == 0 or rank_lists.len == 0) return 0;
    std.debug.assert(rank_lists.len <= MAX_TP_WORLD);

    var cursors: [MAX_TP_WORLD]usize = @splat(0);
    var emitted: usize = 0;
    while (emitted < target) {
        var best_r: ?usize = null;
        var best_c: Candidate = undefined;
        for (rank_lists, 0..) |list, r| {
            const idx = cursors[r];
            if (idx >= list.len) continue;
            const c = list[idx];
            if (best_r == null or isBetter(c, best_c)) {
                best_r = r;
                best_c = c;
            }
        }
        const winner = best_r orelse break;
        out_positions[emitted] = best_c.pos;
        cursors[winner] += 1;
        emitted += 1;
    }
    return emitted;
}

/// Verifies a candidate slice is strictly sorted in `(score desc, pos asc)` order.
pub fn isStrictlySorted(list: []const Candidate) bool {
    if (list.len <= 1) return true;
    for (1..list.len) |i| {
        if (!isBetter(list[i - 1], list[i])) return false;
    }
    return true;
}

test "indexer_stripe pos % tp mapping is bijective across arbitrary tp and lengths" {
    const t = std.testing;
    for ([_]u32{ 1, 2, 4, 8 }) |tp| {
        for ([_]u32{ 0, 1, 2, 3, 4, 7, 13, 64, 257 }) |seq_len| {
            var total: u32 = 0;
            for (0..tp) |r_usize| {
                const r: u32 = @intCast(r_usize);
                const sl = shardLen(seq_len, tp, r);
                total += sl;
                for (0..sl) |li_usize| {
                    const li: u32 = @intCast(li_usize);
                    const g = globalPos(li, r, tp);
                    try t.expect(g < seq_len);
                    try t.expectEqual(r, ownerRank(g, tp));
                    try t.expectEqual(li, localPos(g, tp));
                }
            }
            try t.expectEqual(seq_len, total);
        }
    }
}

test "indexer_stripe planStripedIndexerVram reclaims 75% at 262K TP=4 into static expert slots" {
    const t = std.testing;
    // Representative DSv4.1 262K geometry: 2 ratio-1 owners + 2 ratio-2 owners, idx_dim=128.
    const caps = [_]usize{ 262_152, 262_152, 131_080, 131_080 };
    const slot_bytes: usize = 40 * 2_000_000; // 80 MB/expert-slot across 40 layers
    const plan_i8 = planStripedIndexerVram(&caps, 128, false, true, 4, 4, slot_bytes);
    // Reclaims ~75% of (786,464 * 132) = 103.81 MB -> ~77.86 MB freed per rank.
    try t.expectEqual(@as(usize, 786_464 * 132), plan_i8.duplicated_bytes_per_rank);
    try t.expectEqual(@as(usize, 196_616 * 132), plan_i8.striped_bytes_per_rank);
    try t.expectEqual(plan_i8.duplicated_bytes_per_rank - plan_i8.striped_bytes_per_rank, plan_i8.reclaimed_bytes_per_rank);
    try t.expect(plan_i8.reclaimed_bytes_per_rank * 4 == plan_i8.duplicated_bytes_per_rank * 3);

    // With full FP16 index_k included too (256 + 132 = 388 B/row), reclaims exactly 75%
    // (228.86 MB / 218.26 MiB per rank) -> >= 2 static expert slots at 80 MB/slot.
    const plan_full = planStripedIndexerVram(&caps, 128, true, true, 4, 4, slot_bytes);
    try t.expectEqual(@as(usize, 786_464 * 388), plan_full.duplicated_bytes_per_rank);
    try t.expectEqual(@as(usize, 196_616 * 388), plan_full.striped_bytes_per_rank);
    try t.expect(plan_full.reclaimed_bytes_per_rank * 4 == plan_full.duplicated_bytes_per_rank * 3);
    try t.expectEqual(@as(usize, 2), plan_full.extra_static_expert_slots);
    try t.expect(plan_full.extra_static_expert_slots * slot_bytes <= plan_full.reclaimed_bytes_per_rank);

    // TP=1 reclaims zero bytes.
    const plan_tp1 = planStripedIndexerVram(&caps, 128, true, true, 4, 1, slot_bytes);
    try t.expectEqual(@as(usize, 0), plan_tp1.reclaimed_bytes_per_rank);
    try t.expectEqual(@as(usize, 0), plan_tp1.extra_static_expert_slots);
}

test "indexer_stripe exact (score desc, pos asc) merge matches unsharded global top-K" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0xD5A_262_004);
    const rng = prng.random();

    // Test multiple TP worlds, including heavy score ties, negative values, -0.0/+0.0, and NaN.
    for ([_]u32{ 1, 2, 4, 8 }) |tp| {
        for ([_]usize{ 1, 5, 19, 64, 129 }) |seq_len| {
            var all_scores: [129]f32 = undefined;
            var global_cands: [129]Candidate = undefined;
            for (0..seq_len) |i| {
                const mode = rng.uintLessThan(u8, 6);
                const s: f32 = switch (mode) {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1.5, // frequent ties across ranks
                    3 => -2.25,
                    4 => std.math.nan(f32),
                    else => @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -5, 5))) * 0.5,
                };
                all_scores[i] = s;
                global_cands[i] = .{ .score = s, .pos = @intCast(i) };
            }
            sortCandidatesDescPosAsc(global_cands[0..seq_len]);

            for ([_]usize{ 1, 4, 16, 32 }) |k_req| {
                const k = @min(k_req, seq_len);
                var shard_scores: [129]f32 = undefined;
                var local_bufs: [MAX_TP_WORLD][32]Candidate = undefined;
                var rank_slices: [MAX_TP_WORLD][]const Candidate = undefined;

                for (0..tp) |r_usize| {
                    const r: u32 = @intCast(r_usize);
                    const sl = shardLen(@intCast(seq_len), tp, r);
                    for (0..sl) |li| {
                        shard_scores[li] = all_scores[globalPos(@intCast(li), r, tp)];
                    }
                    const n_local = selectLocalTopK(shard_scores[0..sl], r, tp, local_bufs[r_usize][0..k]);
                    try t.expect(isStrictlySorted(local_bufs[r_usize][0..n_local]));
                    rank_slices[r_usize] = local_bufs[r_usize][0..n_local];
                }

                var merged_pos: [32]u32 = undefined;
                const n_merged = mergeStripedTopK(rank_slices[0..tp], k, merged_pos[0..k]);
                try t.expectEqual(k, n_merged);
                for (0..k) |i| {
                    try t.expectEqual(global_cands[i].pos, merged_pos[i]);
                }
            }
        }
    }
}
