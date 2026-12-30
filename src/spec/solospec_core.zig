//! Shared host-side core for NVIDIA SoloSpec speculative decoding across
//! Two-Pass (Qwen4) and One-Pass (Muse-Glimmer-1.5) runtimes and Metal/HIP backends.
//!
//! Algorithm & adapter specification credited to NVIDIA Research (NVlabs/SoloSpec).

const std = @import("std");
const util = @import("util");
const spec = @import("spec.zig");
const litetree = @import("litetree.zig");
const driver = @import("driver.zig");

pub const MAX_SOLOSPEC_BLOCK: usize = 32;
pub const MAX_ONEPASS_BATCH: usize = 32;
pub const CARRY_TOPK: usize = 8;
pub const CARRY_PARTS: usize = 64;
pub const DEFAULT_GLIMMER_MASK_TOKEN_ID: u32 = 201818;

/// Per-slot carry state and request-local deterministic PRNG shared by all SoloSpec runtimes.
pub const SoloSpecSlotState = struct {
    last_req_id: u64 = 0,
    has_carry: bool = false,
    carry_len: usize = 0,
    carry_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0),
    carry_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0),
    pending_draft_len: usize = 0,
    pending_drafts: [MAX_SOLOSPEC_BLOCK]u32 = @splat(0),
    prng_state: u64 = 0,
    prng_inited: bool = false,

    pub fn reset(self: *SoloSpecSlotState) void {
        self.last_req_id = 0;
        self.has_carry = false;
        self.carry_len = 0;
        @memset(&self.carry_ids, 0);
        @memset(&self.carry_wts, 0.0);
        self.pending_draft_len = 0;
        @memset(&self.pending_drafts, 0);
        self.prng_state = 0;
        self.prng_inited = false;
    }

    pub fn ensurePrng(self: *SoloSpecSlotState, seed: u64) *u64 {
        if (!self.prng_inited) {
            const mixed = util.common.splitmix64Mix(seed ^ 0x5010_5EC0_81C3_4E55);
            self.prng_state = if (mixed != 0) mixed else 0x5010_5EC0_81C3_4E55;
            self.prng_inited = true;
        }
        return &self.prng_state;
    }

    /// Shifts unverified rows `[commit_n .. row_count - 2]` into prediction carry for the next block.
    pub fn shiftCarryFromVerify(
        self: *SoloSpecSlotState,
        ver_carry_ids: *const [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
        ver_carry_wts: *const [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
        row_count: usize,
        commit_n: usize,
    ) void {
        const next_carry_len = if (row_count > commit_n + 1) (row_count - commit_n - 1) else 0;
        self.has_carry = (next_carry_len > 0);
        self.carry_len = next_carry_len;
        if (next_carry_len > 0) {
            const src_row_start = commit_n * CARRY_TOPK;
            const elem_cnt = next_carry_len * CARRY_TOPK;
            @memcpy(self.carry_ids[0..elem_cnt], ver_carry_ids[src_row_start .. src_row_start + elem_cnt]);
            @memcpy(self.carry_wts[0..elem_cnt], ver_carry_wts[src_row_start .. src_row_start + elem_cnt]);
        }
    }
};

/// Cumulative runtime counters reported by `snapshotMetrics`.
pub const SoloSpecStats = struct {
    steps: u64 = 0,
    proposed: u64 = 0,
    accepted: u64 = 0,
    full_accepts: u64 = 0,
    onepass_draft_hits: u64 = 0,

    pub fn recordStep(self: *SoloSpecStats, k_proposed: usize, n_accepted: usize, full_accept: bool) void {
        self.steps += 1;
        self.proposed += k_proposed;
        self.accepted += n_accepted;
        if (full_accept) self.full_accepts += 1;
    }
};

/// Policy governing Pass 1 (lossy draft) vs Pass 2 (exact full `top_k` verify) MoE routing.
/// When `draft_topk == 0` and `adapter_moe_topk == null`, or under strict zero-eager decode,
/// Pass 1 uses exact `full_topk` with zero behavior change.
pub const LossyMoeDraftPolicy = struct {
    full_topk: u32,
    draft_topk: u32 = 0,
    adapter_moe_topk: ?u32 = null,
    has_expert_pager: bool = false,
    enforce_zero_eager: bool = false,
    min_vram_slots: usize = 0,

    pub fn effectivePass1TopK(self: LossyMoeDraftPolicy) u32 {
        if (self.enforce_zero_eager) return self.full_topk;
        if (self.draft_topk > 0 and self.draft_topk < self.full_topk) return self.draft_topk;
        if (self.adapter_moe_topk) |ak| {
            if (ak > 0 and ak < self.full_topk) return ak;
        }
        return self.full_topk;
    }

    /// Pass 2 verification always executes exact full base-model routing.
    pub fn effectivePass2TopK(self: LossyMoeDraftPolicy) u32 {
        return self.full_topk;
    }

    pub fn activeBlockTopK(self: LossyMoeDraftPolicy, is_draft_pass: bool) u32 {
        return if (is_draft_pass) self.effectivePass1TopK() else self.effectivePass2TopK();
    }

    pub fn isLossyDraftActive(self: LossyMoeDraftPolicy) bool {
        return self.effectivePass1TopK() < self.full_topk;
    }

    /// Maximum unique experts budgeted for a Pass 1 draft block of width `block_w`.
    pub fn pass1ExpertSlotBudget(self: LossyMoeDraftPolicy, block_w: usize) usize {
        const cap_k: usize = @max(@as(usize, 1), @as(usize, self.effectivePass1TopK()));
        const raw: usize = std.math.mul(usize, block_w, cap_k) catch std.math.maxInt(usize);
        if (!self.has_expert_pager or self.min_vram_slots == 0) return raw;
        return @min(raw, self.min_vram_slots);
    }
};

pub const BlockExpertUnionStats = struct {
    unique_before: usize = 0,
    unique_after: usize = 0,
    kept_resident: usize = 0,
    dropped_pairs: usize = 0,
};

/// Applies Pass 1 `draft_topk` capping and builds a block-shared expert union across
/// `[m_tokens, policy.full_topk]` routing slots. Experts are prioritized by:
///   1. VRAM residency (`resident_mask`, when provided)
///   2. Token occurrence count descending
///   3. Summed routing weight descending
///   4. Lower expert ID (deterministic tie-break)
/// Dropped slots are rewritten to `out_uniq[0]` with weight `0.0`, and each token's
/// surviving weights are renormalized to preserve its original row weight sum.
pub fn computeBlockExpertUnion(
    allocator: std.mem.Allocator,
    policy: LossyMoeDraftPolicy,
    rids: []u32,
    rwts: []f32,
    m_tokens: usize,
    n_experts: u32,
    resident_mask: ?[]const bool,
    out_uniq: []u32,
) !BlockExpertUnionStats {
    const full_k: usize = @intCast(policy.full_topk);
    const pairs = std.math.mul(usize, m_tokens, full_k) catch return error.InvalidShape;
    if (rids.len < pairs or rwts.len < pairs) return error.InvalidShape;
    if (pairs == 0 or n_experts == 0) return .{};

    const ne: usize = @intCast(n_experts);
    const orig_row_sums = try allocator.alloc(f32, m_tokens);
    defer allocator.free(orig_row_sums);
    @memset(orig_row_sums, 0.0);

    const seen_before = try allocator.alloc(bool, ne);
    defer allocator.free(seen_before);
    @memset(seen_before, false);
    var unique_before: usize = 0;
    for (0..m_tokens) |t| {
        const base = t * full_k;
        var row_sum: f32 = 0.0;
        for (0..full_k) |k| {
            const eid = rids[base + k];
            const w = @max(@as(f32, 0.0), rwts[base + k]);
            row_sum += w;
            if (eid < n_experts and !seen_before[eid]) {
                seen_before[eid] = true;
                unique_before += 1;
            }
        }
        orig_row_sums[t] = row_sum;
    }

    if (out_uniq.len == 0) {
        return .{ .unique_before = unique_before, .dropped_pairs = pairs };
    }

    // Stage 1: per-token Pass 1 top-k pruning (no-op when eff_k == full_k).
    const eff_k: usize = @intCast(policy.effectivePass1TopK());
    var dropped_pairs: usize = 0;
    if (eff_k < full_k) {
        const slot_active = try allocator.alloc(bool, full_k);
        defer allocator.free(slot_active);
        for (0..m_tokens) |t| {
            const base = t * full_k;
            @memset(slot_active, false);
            for (0..eff_k) |_| {
                var best_idx: ?usize = null;
                var best_w: f32 = -1.0;
                for (0..full_k) |k| {
                    if (slot_active[k]) continue;
                    const eid = rids[base + k];
                    if (eid >= n_experts) continue;
                    const w = @max(@as(f32, 0.0), rwts[base + k]);
                    if (best_idx == null or w > best_w) {
                        best_idx = k;
                        best_w = w;
                    }
                }
                if (best_idx) |bi| slot_active[bi] = true else break;
            }
            for (0..full_k) |k| {
                if (!slot_active[k]) {
                    if (rwts[base + k] > 0.0 or rids[base + k] < n_experts) dropped_pairs += 1;
                    rwts[base + k] = 0.0;
                }
            }
        }
    }

    // Stage 2: block-shared expert frequency/weight union with residency preference.
    const counts = try allocator.alloc(u32, ne);
    defer allocator.free(counts);
    @memset(counts, 0);
    const wt_sums = try allocator.alloc(f32, ne);
    defer allocator.free(wt_sums);
    @memset(wt_sums, 0.0);

    for (0..pairs) |pi| {
        const eid = rids[pi];
        if (eid < n_experts and rwts[pi] > 0.0) {
            counts[eid] += 1;
            wt_sums[eid] += rwts[pi];
        }
    }

    const Cand = struct { eid: u32, resident: bool, count: u32, wt: f32 };
    var cands: std.ArrayList(Cand) = .empty;
    defer cands.deinit(allocator);
    for (0..ne) |ei| {
        if (counts[ei] == 0) continue;
        const is_res = if (resident_mask) |rm| (ei < rm.len and rm[ei]) else false;
        try cands.append(allocator, .{
            .eid = @intCast(ei),
            .resident = is_res,
            .count = counts[ei],
            .wt = wt_sums[ei],
        });
    }
    if (cands.items.len == 0) {
        return .{ .unique_before = unique_before, .dropped_pairs = dropped_pairs };
    }

    std.sort.block(Cand, cands.items, {}, struct {
        fn lessThan(_: void, a: Cand, b: Cand) bool {
            if (a.resident != b.resident) return a.resident;
            if (a.count != b.count) return a.count > b.count;
            if (a.wt != b.wt) return a.wt > b.wt;
            return a.eid < b.eid;
        }
    }.lessThan);

    const budget = policy.pass1ExpertSlotBudget(m_tokens);
    if (budget == 0) {
        return .{ .unique_before = unique_before, .dropped_pairs = pairs };
    }
    const cap = @min(cands.items.len, @min(budget, out_uniq.len));
    const kept = try allocator.alloc(bool, ne);
    defer allocator.free(kept);
    @memset(kept, false);
    var kept_resident: usize = 0;
    for (0..cap) |ci| {
        out_uniq[ci] = cands.items[ci].eid;
        kept[cands.items[ci].eid] = true;
        if (cands.items[ci].resident) kept_resident += 1;
    }

    const fallback_eid = out_uniq[0];
    for (0..m_tokens) |t| {
        const base = t * full_k;
        var kept_sum: f32 = 0.0;
        for (0..full_k) |k| {
            const eid = rids[base + k];
            const w = @max(@as(f32, 0.0), rwts[base + k]);
            if (w > 0.0 and eid < n_experts and kept[eid]) {
                kept_sum += w;
            } else {
                if (w > 0.0) dropped_pairs += 1;
                rids[base + k] = fallback_eid;
                rwts[base + k] = 0.0;
            }
        }
        const orig_sum = orig_row_sums[t];
        if (kept_sum > 0.0 and orig_sum > 0.0) {
            const scale = orig_sum / kept_sum;
            for (0..full_k) |k| {
                rwts[base + k] *= scale;
            }
        }
    }

    return .{
        .unique_before = unique_before,
        .unique_after = cap,
        .kept_resident = kept_resident,
        .dropped_pairs = dropped_pairs,
    };
}

/// Only run single-stream SoloSpec when the engine has exactly one active request
/// (no concurrent decode batch, no active prefill masked by alternating strict turns,
/// and no queued requests waiting behind a single slot).
pub fn shouldRunSoloSpecStep(
    n_decode: usize,
    strict_bg_dec: usize,
    pf_toks_this_step: usize,
    active_slots: usize,
    waiting_len: usize,
) bool {
    return n_decode == 1 and
        strict_bg_dec == 1 and
        pf_toks_this_step == 0 and
        active_slots == 1 and
        waiting_len == 0;
}

pub const OnePassWidths = struct {
    verify_width: u32,
    draft_width: u32,
};

/// Resolves the draft length `D` for a One-Pass packed `[V verify | D draft]` forward pass.
/// Ensures `V_max + D <= max_packed` where `V_max = D + 1` (so `2*D + 1 <= max_packed`).
pub fn resolveOnePassDraftLen(
    block_mode: litetree.SoloSpecBlockMode,
    trained_width: u32,
    max_packed: u32,
) u32 {
    const cap_packed: u32 = @max(@as(u32, 3), @min(max_packed, @as(u32, MAX_ONEPASS_BATCH)));
    const max_draft: u32 = (cap_packed - 1) / 2;
    const raw_width: u32 = block_mode.explicitSize() orelse @max(@as(u32, 2), trained_width);
    const raw_draft: u32 = raw_width -| 1;
    return @max(@as(u32, 1), @min(raw_draft, max_draft));
}

/// Resolves asymmetric or symmetric `(V, D)` widths for One-Pass packed execution.
/// In `.auto`, prefers adapter `recommended_width`/`recommended_draft_width` (e.g. `V=3, D=5, M=8`
/// on `Muse-Glimmer-1.5-30B-SoloSpec-MLX`), otherwise falls back to symmetric `V=D+1`.
pub fn resolveOnePassWidths(
    block_mode: litetree.SoloSpecBlockMode,
    trained_width: u32,
    rec_width: ?u32,
    rec_draft_width: ?u32,
    max_packed: u32,
) OnePassWidths {
    const cap_packed: u32 = @max(@as(u32, 3), @min(max_packed, @as(u32, MAX_ONEPASS_BATCH)));
    const eff_trained: u32 = @max(@as(u32, 2), trained_width);
    if (block_mode.explicitSize()) |eb| {
        const v: u32 = @max(@as(u32, 2), @min(eb, @min(eff_trained, (cap_packed + 1) / 2)));
        const d: u32 = @max(@as(u32, 1), @min(v - 1, cap_packed - v));
        return .{ .verify_width = v, .draft_width = d };
    }
    if (rec_width != null and rec_draft_width != null and rec_width.? > 0 and rec_draft_width.? > 0) {
        const v: u32 = @max(@as(u32, 2), @min(rec_width.?, @min(eff_trained, cap_packed - 1)));
        const d: u32 = @max(@as(u32, 1), @min(rec_draft_width.?, cap_packed - v));
        return .{ .verify_width = v, .draft_width = d };
    }
    const d = resolveOnePassDraftLen(.auto, eff_trained, cap_packed);
    return .{ .verify_width = d + 1, .draft_width = d };
}

/// Packed One-Pass SoloSpec batch layout `[0..V)` verify (causal, LoRA OFF) + `[V..V+D)` draft
/// (attends to prefix + all verify `[0..V)` + bidirectional across draft `[V..V+D)`, LoRA ON).
pub const OnePassBatchLayout = struct {
    verify_len: usize,
    draft_len: usize,
    total_m: usize,
    lora_row_start: u32,
    lora_row_end: u32,

    pub fn init(verify_len: usize, draft_len: usize, max_packed: usize) !OnePassBatchLayout {
        if (verify_len == 0 or verify_len > max_packed or max_packed > 64) return error.InvalidOnePassLayout;
        if (verify_len + draft_len > max_packed) return error.InvalidOnePassLayout;
        return .{
            .verify_len = verify_len,
            .draft_len = draft_len,
            .total_m = verify_len + draft_len,
            .lora_row_start = @intCast(verify_len),
            .lora_row_end = @intCast(verify_len + draft_len),
        };
    }

    /// Populates logical RoPE / SWA query positions for `drop_p_prime = true`:
    /// verify rows `[0..V)` use `[start_pos .. start_pos + V - 1]`,
    /// draft rows `[V..V+D)` use `[start_pos + 1 .. start_pos + D]`.
    pub fn buildPackedPositions(self: OnePassBatchLayout, start_pos: u32, out_pos: []u32) !void {
        if (out_pos.len < self.total_m) return error.BufferTooSmall;
        for (0..self.verify_len) |i| {
            out_pos[i] = start_pos + @as(u32, @intCast(i));
        }
        for (0..self.draft_len) |j| {
            out_pos[self.verify_len + j] = start_pos + 1 + @as(u32, @intCast(j));
        }
    }

    /// Populates `out_masks[0..total_m]`, where bit `j` means query row `i` may attend
    /// to packed key `pos_start + j`. Keys `< pos_start` are always visible (subject to SWA window).
    pub fn buildIntraBlockMasks(self: OnePassBatchLayout, out_masks: []u64) !void {
        if (out_masks.len < self.total_m) return error.BufferTooSmall;
        for (0..self.verify_len) |i| {
            out_masks[i] = if (i >= 63) std.math.maxInt(u64) else ((@as(u64, 1) << @intCast(i + 1)) - 1);
        }
        const all_mask: u64 = if (self.total_m >= 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(self.total_m)) - 1;
        for (self.verify_len..self.total_m) |i| {
            out_masks[i] = all_mask;
        }
    }

    /// Returns true if query row `q_row` can attend to physical key slot `k_pos` given `start_pos`,
    /// optional logical query `positions` (`drop_p_prime` RoPE/SWA coords), and sliding `window` (`0` = global).
    pub fn allowsAttention(
        self: OnePassBatchLayout,
        masks: []const u64,
        positions: ?[]const u32,
        start_pos: usize,
        q_row: usize,
        k_pos: usize,
        window: usize,
    ) bool {
        if (q_row >= self.total_m or k_pos >= start_pos + self.total_m) return false;
        const q_pos: usize = if (positions) |ps| ps[q_row] else (start_pos + q_row);
        if (window != 0 and q_pos + 1 > window and k_pos < q_pos + 1 - window) return false;
        if (k_pos < start_pos) return true;
        const rel = k_pos - start_pos;
        if (rel >= 64) return false;
        return ((masks[q_row] >> @intCast(rel)) & 1) != 0;
    }
};

/// Result of verifying a fixed-width One-Pass chain `[c0, c1, ..., c_{V-1}]` (with `MASK` padding).
/// Matches `mlx_muse15_solospec.py`: returns `kept` in `1..V` and `bonus = choices[kept - 1]`.
pub const OnePassChainOutcome = struct {
    kept: usize,
    bonus: u32,
};

pub fn verifyOnePassChainGreedy(chain: []const u32, choices: []const u32, mask_token_id: u32) OnePassChainOutcome {
    const v = chain.len;
    std.debug.assert(v >= 1 and choices.len >= v);
    var kept: usize = 1;
    while (kept < v) : (kept += 1) {
        if (chain[kept] == mask_token_id or choices[kept - 1] != chain[kept]) break;
    }
    return .{
        .kept = kept,
        .bonus = choices[kept - 1],
    };
}

/// Matches `mlx_muse15_solospec.py::next_chain_from_dropped`:
/// `out_chain[0] = bonus`; for `m in 1..verify_width`: `out_chain[m] = draft_ids[kept + m - 1]`
/// while `kept + m - 1 < draft_ids.len`, else `mask_token_id`. Returns contiguous non-MASK tail count.
pub fn buildNextChainFromDropped(
    draft_ids: []const u32,
    kept: usize,
    bonus: u32,
    mask_token_id: u32,
    verify_width: usize,
    out_chain: []u32,
) usize {
    std.debug.assert(verify_width >= 1 and out_chain.len >= verify_width);
    std.debug.assert(kept >= 1);
    out_chain[0] = bonus;
    var live_tail: usize = 0;
    for (1..verify_width) |m| {
        const idx = kept + m - 1;
        if (idx < draft_ids.len) {
            out_chain[m] = draft_ids[idx];
            live_tail += 1;
        } else {
            out_chain[m] = mask_token_id;
        }
    }
    return live_tail;
}

/// Result of verifying `ver_tokens[0..V]` against greedy target predictions `ver_preds[0..V]`.
pub const GreedyVerifyOutcome = struct {
    n_accepted: usize,
    bonus_or_fix_tok: u32,
    full_accept: bool,
};

pub fn verifyGreedyDrafts(draft_tokens: []const u32, ver_preds: []const u32) GreedyVerifyOutcome {
    const vr = driver.verifyGreedyPreds(draft_tokens, ver_preds);
    return .{
        .n_accepted = vr.n_accepted,
        .bonus_or_fix_tok = vr.bonus_or_fix_tok,
        .full_accept = (vr.n_accepted == draft_tokens.len),
    };
}

pub fn verifyGreedyVerifyRows(ver_tokens: []const u32, ver_preds: []const u32) GreedyVerifyOutcome {
    std.debug.assert(ver_tokens.len >= 1 and ver_preds.len >= ver_tokens.len);
    return verifyGreedyDrafts(ver_tokens[1..], ver_preds);
}

/// Samples one draft token row while suppressing `mask_token_id` after softcapping.
pub fn sampleDraftRowExcludingMask(
    allocator: std.mem.Allocator,
    vs: *spec.VerifyScratch,
    row_logits: []const f32,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id: u32,
    rng: *u64,
) !u32 {
    const vocab_size = row_logits.len;
    if (vocab_size > 512 and top_k == 0 and top_p > 0.0 and top_p < 1.0) {
        var sp: spec.SparseProbRow = .{};
        if (spec.tryPrepareSparseProbRowFromLogits(row_logits, softcap, temp, top_k, top_p, mask_token_id, &sp)) {
            return sp.sample(rng);
        }
    }
    try vs.ensure(allocator, vocab_size);
    spec.prepareProbRowFromLogits(
        row_logits,
        vs.t_row[0..vocab_size],
        vs.q[0..vocab_size],
        vs.tmp_idx[0..vocab_size],
        softcap,
        temp,
        top_k,
        top_p,
        mask_token_id,
    );
    return spec.sampleCategorical(vs.q[0..vocab_size], rng);
}

/// Lossless stochastic speculative verification suppressing `mask_token_id`.
pub fn verifyStochasticRows(
    allocator: std.mem.Allocator,
    vs: *spec.VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_k_rows: []const f32,
    target_logits_k1_rows: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id: u32,
    rng: *u64,
) !spec.VerifyResult {
    const k = draft_tokens.len;
    return spec.verifyStochasticF32WithMaskAndScratch(
        allocator,
        vs,
        draft_tokens,
        draft_logits_k_rows,
        target_logits_k1_rows[0 .. (k + 1) * vocab_size],
        vocab_size,
        softcap,
        temp,
        top_k,
        top_p,
        mask_token_id,
        rng,
    );
}

inline fn applySoftcap(raw_v: f32, softcap: f32) f32 {
    return if (softcap > 0.0)
        @floatCast(std.math.tanh(@as(f64, raw_v) / @as(f64, softcap)) * @as(f64, softcap))
    else
        raw_v;
}

/// Greedy argmax over a row with optional softcap (matching GPU lowest-ID tie break).
fn argmaxSoftcap(logits: []const f32, softcap: f32) u32 {
    if (softcap <= 0.0) return spec.argmaxF32(logits);
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    for (logits, 0..) |raw_v, idx| {
        const v = applySoftcap(raw_v, softcap);
        if (idx == 0 or v > best_v) {
            best_v = v;
            best_i = @intCast(idx);
        }
    }
    return best_i;
}

/// Greedy argmax over a row excluding `mask_token_id`.
pub fn argmaxExcludingMask(logits: []const f32, mask_token_id: u32) u32 {
    return argmaxSoftcapExcludingMask(logits, 0.0, mask_token_id);
}

/// Greedy argmax over a row with optional softcap, excluding `mask_token_id`.
fn argmaxSoftcapExcludingMask(logits: []const f32, softcap: f32, mask_token_id: u32) u32 {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    var found = false;
    for (logits, 0..) |raw_v, idx| {
        const id: u32 = @intCast(idx);
        if (id == mask_token_id) continue;
        const v = applySoftcap(raw_v, softcap);
        if (!found or v > best_v) {
            best_v = v;
            best_i = id;
            found = true;
        }
    }
    return best_i;
}

// ---------------------------------------------------------------------------
// §10A Portable CPU Reference / Fallback Backend
// ---------------------------------------------------------------------------

pub const SoloSpecCpuStepConfig = struct {
    vocab_size: usize,
    mask_token_id: u32,
    softcap: f32 = 0.0,
    temperature: f64 = 0.0,
    top_k: u32 = 0,
    top_p: f64 = 1.0,
    carry_topk: usize = CARRY_TOPK,
};

pub const SoloSpecCpuStepOutcome = struct {
    k_proposed: usize,
    n_accepted: usize,
    commit_n: usize,
    full_accept: bool,
    bonus_or_fix_tok: u32,
    emitted: [MAX_SOLOSPEC_BLOCK]u32 = @splat(0),
};

/// Portable CPU top-K prediction carry extraction matching `solospec_adapter.extractCarryFromLogitsHost`.
pub fn extractCarryTopKCpu(
    logits: []const f32,
    m_tokens: usize,
    vocab_size: usize,
    softcap: f32,
    mask_token_id: u32,
    topk: usize,
    out_ids: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
    out_wts: *[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
) void {
    const eff_k = @min(topk, CARRY_TOPK);
    std.debug.assert(m_tokens <= MAX_SOLOSPEC_BLOCK);
    std.debug.assert(logits.len >= m_tokens * vocab_size);
    for (0..m_tokens) |t| {
        const row = logits[t * vocab_size ..][0..vocab_size];
        var best_v: [CARRY_TOPK]f32 = @splat(-std.math.inf(f32));
        var best_id: [CARRY_TOPK]u32 = @splat(0);
        var selected: [CARRY_TOPK]bool = @splat(false);
        for (row, 0..) |raw_v, vid_usize| {
            const vid: u32 = @intCast(vid_usize);
            if (vid == mask_token_id) continue;
            const val: f32 = if (softcap > 0.0)
                @floatCast(std.math.tanh(@as(f64, raw_v) / @as(f64, softcap)) * @as(f64, softcap))
            else
                raw_v;
            if (!std.math.isFinite(val)) continue;
            var ins: ?usize = null;
            for (0..eff_k) |k| {
                if (!selected[k] or val > best_v[k]) {
                    ins = k;
                    break;
                }
            }
            if (ins) |pos| {
                var j: usize = eff_k - 1;
                while (j > pos) : (j -= 1) {
                    best_v[j] = best_v[j - 1];
                    best_id[j] = best_id[j - 1];
                    selected[j] = selected[j - 1];
                }
                best_v[pos] = val;
                best_id[pos] = vid;
                selected[pos] = true;
            }
        }
        const fallback_id: u32 = if (selected[0]) best_id[0] else 0;
        const max_v: f32 = if (selected[0]) best_v[0] else 0.0;
        var sum_e: f32 = 0.0;
        for (0..eff_k) |k| {
            if (selected[k]) {
                const e = @exp(best_v[k] - max_v);
                out_ids[t * CARRY_TOPK + k] = best_id[k];
                out_wts[t * CARRY_TOPK + k] = e;
                sum_e += e;
            } else {
                out_ids[t * CARRY_TOPK + k] = fallback_id;
                out_wts[t * CARRY_TOPK + k] = 0.0;
            }
        }
        const inv: f32 = if (sum_e > 0.0) 1.0 / sum_e else 1.0;
        for (0..eff_k) |k| out_wts[t * CARRY_TOPK + k] *= inv;
        for (eff_k..CARRY_TOPK) |k| {
            out_ids[t * CARRY_TOPK + k] = fallback_id;
            out_wts[t * CARRY_TOPK + k] = 0.0;
        }
    }
}

/// Pass 1 portable CPU draft token selection from `draft_logits[(1..1+k_draft) * vocab_size]`.
/// Excludes `cfg.mask_token_id` after softcapping on both greedy and stochastic paths.
pub fn proposeDraftsCpu(
    allocator: std.mem.Allocator,
    vs: *spec.VerifyScratch,
    cfg: SoloSpecCpuStepConfig,
    draft_logits: []const f32,
    k_draft: usize,
    rng: *u64,
    out_draft_toks: []u32,
) !void {
    const v = cfg.vocab_size;
    std.debug.assert(k_draft <= out_draft_toks.len);
    std.debug.assert(draft_logits.len >= (1 + k_draft) * v);
    const is_stoch = (cfg.temperature > 0.0);
    for (0..k_draft) |di| {
        const row = draft_logits[(1 + di) * v ..][0..v];
        out_draft_toks[di] = if (is_stoch)
            try sampleDraftRowExcludingMask(
                allocator,
                vs,
                row,
                cfg.softcap,
                cfg.temperature,
                cfg.top_k,
                cfg.top_p,
                cfg.mask_token_id,
                rng,
            )
        else
            argmaxSoftcapExcludingMask(row, cfg.softcap, cfg.mask_token_id);
    }
}

/// Pass 2 portable CPU verification + carry shift + stats accounting for Two-Pass SoloSpec.
/// Matches exact Qwen4 SoloSpec accept/verify semantics without any HAL/GPU dependency.
pub fn verifyAndCommitTwoPassCpu(
    allocator: std.mem.Allocator,
    vs: *spec.VerifyScratch,
    slot: *SoloSpecSlotState,
    stats: *SoloSpecStats,
    cfg: SoloSpecCpuStepConfig,
    draft_tokens: []const u32,
    draft_logits: []const f32,
    target_logits: []const f32,
    rng: *u64,
) !SoloSpecCpuStepOutcome {
    const v = cfg.vocab_size;
    const k_draft = draft_tokens.len;
    const block_w = k_draft + 1;
    std.debug.assert(block_w <= MAX_SOLOSPEC_BLOCK);
    std.debug.assert(target_logits.len >= block_w * v);

    var outcome = SoloSpecCpuStepOutcome{
        .k_proposed = k_draft,
        .n_accepted = 0,
        .commit_n = 1,
        .full_accept = false,
        .bonus_or_fix_tok = 0,
    };

    const is_stoch = (cfg.temperature > 0.0);
    if (!is_stoch) {
        var ver_preds: [MAX_SOLOSPEC_BLOCK]u32 = undefined;
        for (0..block_w) |row_i| {
            ver_preds[row_i] = argmaxSoftcap(target_logits[row_i * v ..][0..v], cfg.softcap);
        }
        const gv = verifyGreedyDrafts(draft_tokens, ver_preds[0..block_w]);
        outcome.n_accepted = gv.n_accepted;
        outcome.bonus_or_fix_tok = gv.bonus_or_fix_tok;
        outcome.full_accept = (k_draft > 0 and gv.full_accept);
    } else {
        std.debug.assert(draft_logits.len >= block_w * v);
        const vr = try verifyStochasticRows(
            allocator,
            vs,
            draft_tokens,
            draft_logits[v .. block_w * v],
            target_logits[0 .. block_w * v],
            v,
            cfg.softcap,
            cfg.temperature,
            cfg.top_k,
            cfg.top_p,
            cfg.mask_token_id,
            rng,
        );
        outcome.n_accepted = vr.n_accepted;
        outcome.bonus_or_fix_tok = vr.bonus_or_fix_tok;
        outcome.full_accept = (k_draft > 0 and vr.n_accepted == k_draft);
    }

    var ver_carry_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(cfg.mask_token_id);
    var ver_carry_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);
    extractCarryTopKCpu(
        target_logits[0 .. block_w * v],
        block_w,
        v,
        cfg.softcap,
        cfg.mask_token_id,
        cfg.carry_topk,
        &ver_carry_ids,
        &ver_carry_wts,
    );

    outcome.commit_n = driver.copyEmittedTokens(
        draft_tokens,
        outcome.n_accepted,
        outcome.bonus_or_fix_tok,
        &outcome.emitted,
    );
    slot.shiftCarryFromVerify(&ver_carry_ids, &ver_carry_wts, block_w, outcome.commit_n);
    stats.recordStep(k_draft, outcome.n_accepted, outcome.full_accept);
    return outcome;
}

/// Portable CPU executor for one packed One-Pass SoloSpec step (`[V verify | D draft]`).
/// Matches exact Muse-Glimmer-1.5 One-Pass chain verify, draft tail carryover, and lossless
/// stochastic verification semantics.
pub fn stepOnePassCpu(
    allocator: std.mem.Allocator,
    vs: *spec.VerifyScratch,
    slot: *SoloSpecSlotState,
    stats: *SoloSpecStats,
    cfg: SoloSpecCpuStepConfig,
    anchor_tok: u32,
    verify_width: usize,
    draft_len: usize,
    packed_logits: []const f32,
    prev_draft_logits: ?[]f32,
    rng: *u64,
) !SoloSpecCpuStepOutcome {
    const v = cfg.vocab_size;
    const layout = try OnePassBatchLayout.init(verify_width, draft_len, MAX_ONEPASS_BATCH);
    std.debug.assert(packed_logits.len >= layout.total_m * v);

    var packed_toks: [MAX_ONEPASS_BATCH]u32 = undefined;
    packed_toks[0] = anchor_tok;
    @memset(packed_toks[1..layout.total_m], cfg.mask_token_id);
    const live_in: usize = @min(slot.pending_draft_len, layout.verify_len -| 1);
    if (live_in > 0) {
        @memcpy(packed_toks[1 .. 1 + live_in], slot.pending_drafts[0..live_in]);
    }
    var k_live: usize = 0;
    while (1 + k_live < layout.verify_len and packed_toks[1 + k_live] != cfg.mask_token_id) : (k_live += 1) {}

    const is_stoch = (cfg.temperature > 0.0);
    var n_acc: usize = 0;
    var kept: usize = 1;
    var bonus_or_fix: u32 = 0;
    if (!is_stoch) {
        var ver_preds: [MAX_ONEPASS_BATCH]u32 = undefined;
        for (0..layout.verify_len) |i| {
            ver_preds[i] = argmaxSoftcap(packed_logits[i * v ..][0..v], cfg.softcap);
        }
        const oc = verifyOnePassChainGreedy(packed_toks[0..layout.verify_len], ver_preds[0..layout.verify_len], cfg.mask_token_id);
        kept = oc.kept;
        n_acc = kept - 1;
        bonus_or_fix = oc.bonus;
    } else if (k_live == 0) {
        bonus_or_fix = try sampleDraftRowExcludingMask(
            allocator,
            vs,
            packed_logits[0..v],
            cfg.softcap,
            cfg.temperature,
            cfg.top_k,
            cfg.top_p,
            cfg.mask_token_id,
            rng,
        );
    } else {
        const pdl = prev_draft_logits orelse return error.MissingPrevDraftLogits;
        std.debug.assert(pdl.len >= k_live * v);
        const vr = try verifyStochasticRows(
            allocator,
            vs,
            packed_toks[1 .. 1 + k_live],
            pdl[0 .. k_live * v],
            packed_logits[0 .. (k_live + 1) * v],
            v,
            cfg.softcap,
            cfg.temperature,
            cfg.top_k,
            cfg.top_p,
            cfg.mask_token_id,
            rng,
        );
        n_acc = vr.n_accepted;
        kept = n_acc + 1;
        bonus_or_fix = vr.bonus_or_fix_tok;
    }

    var outcome = SoloSpecCpuStepOutcome{
        .k_proposed = k_live,
        .n_accepted = n_acc,
        .commit_n = kept,
        .full_accept = (k_live > 0 and n_acc == k_live),
        .bonus_or_fix_tok = bonus_or_fix,
    };
    _ = driver.copyEmittedTokens(packed_toks[1..layout.verify_len], n_acc, bonus_or_fix, &outcome.emitted);
    stats.recordStep(k_live, n_acc, outcome.full_accept);

    if (layout.draft_len > 0) {
        const d_base = packed_logits[layout.verify_len * v .. layout.total_m * v];
        if (!is_stoch) {
            var draft_ids: [MAX_ONEPASS_BATCH]u32 = undefined;
            for (0..layout.draft_len) |di| {
                draft_ids[di] = argmaxSoftcapExcludingMask(d_base[di * v ..][0..v], cfg.softcap, cfg.mask_token_id);
            }
            var next_chain: [MAX_ONEPASS_BATCH]u32 = undefined;
            const live_tail = buildNextChainFromDropped(
                draft_ids[0..layout.draft_len],
                kept,
                bonus_or_fix,
                cfg.mask_token_id,
                layout.verify_len,
                next_chain[0..layout.verify_len],
            );
            if (layout.verify_len > 1) {
                @memcpy(slot.pending_drafts[0 .. layout.verify_len - 1], next_chain[1..layout.verify_len]);
            }
            slot.pending_draft_len = live_tail;
            if (live_tail > 0) stats.onepass_draft_hits += 1;
        } else {
            const pdl = prev_draft_logits orelse return error.MissingPrevDraftLogits;
            var live_tail: usize = 0;
            for (1..layout.verify_len) |mi| {
                const idx = kept + mi - 1;
                if (idx < layout.draft_len) {
                    const src_row = d_base[idx * v ..][0..v];
                    std.debug.assert(pdl.len >= mi * v);
                    @memcpy(pdl[(mi - 1) * v ..][0..v], src_row);
                    slot.pending_drafts[mi - 1] = try sampleDraftRowExcludingMask(
                        allocator,
                        vs,
                        src_row,
                        cfg.softcap,
                        cfg.temperature,
                        cfg.top_k,
                        cfg.top_p,
                        cfg.mask_token_id,
                        rng,
                    );
                    live_tail += 1;
                } else {
                    slot.pending_drafts[mi - 1] = cfg.mask_token_id;
                }
            }
            slot.pending_draft_len = live_tail;
            if (live_tail > 0) stats.onepass_draft_hits += 1;
        }
    } else {
        slot.pending_draft_len = 0;
    }
    return outcome;
}

test "OnePassBatchLayout masks verify causally and draft bidirectionally with SWA support" {
    const lay = try OnePassBatchLayout.init(4, 3, MAX_ONEPASS_BATCH);
    try std.testing.expectEqual(@as(usize, 7), lay.total_m);
    try std.testing.expectEqual(@as(u32, 4), lay.lora_row_start);
    try std.testing.expectEqual(@as(u32, 7), lay.lora_row_end);

    var masks: [7]u64 = undefined;
    try lay.buildIntraBlockMasks(&masks);
    try std.testing.expectEqual(@as(u64, 0b0000001), masks[0]);
    try std.testing.expectEqual(@as(u64, 0b0000011), masks[1]);
    try std.testing.expectEqual(@as(u64, 0b0000111), masks[2]);
    try std.testing.expectEqual(@as(u64, 0b0001111), masks[3]);
    try std.testing.expectEqual(@as(u64, 0b1111111), masks[4]);
    try std.testing.expectEqual(@as(u64, 0b1111111), masks[5]);
    try std.testing.expectEqual(@as(u64, 0b1111111), masks[6]);

    // Verify row 1 cannot see verify row 2 or draft rows; draft row 4 sees prefix, verify, and all draft rows.
    try std.testing.expect(lay.allowsAttention(&masks, null, 10, 1, 5, 0));
    try std.testing.expect(lay.allowsAttention(&masks, null, 10, 1, 11, 0));
    try std.testing.expect(!lay.allowsAttention(&masks, null, 10, 1, 12, 0));
    try std.testing.expect(!lay.allowsAttention(&masks, null, 10, 1, 14, 0));
    try std.testing.expect(lay.allowsAttention(&masks, null, 10, 4, 16, 0));
    // Sliding window of 8 from query pos 10+4=14 excludes keys < 7.
    try std.testing.expect(!lay.allowsAttention(&masks, null, 10, 4, 6, 8));
    try std.testing.expect(lay.allowsAttention(&masks, null, 10, 4, 7, 8));

    // Exact Oneiron Muse-Glimmer-1.5 V=3, D=5, M=8 packed positions + SWA boundary + chain progression.
    const w_rec = resolveOnePassWidths(.auto, 12, 3, 5, 32);
    try std.testing.expectEqual(@as(u32, 3), w_rec.verify_width);
    try std.testing.expectEqual(@as(u32, 5), w_rec.draft_width);
    const w_sym = resolveOnePassWidths(.auto, 12, null, null, 32);
    try std.testing.expectEqual(@as(u32, 12), w_sym.verify_width);
    try std.testing.expectEqual(@as(u32, 11), w_sym.draft_width);
    const w_b8 = resolveOnePassWidths(.b8, 12, 3, 5, 32);
    try std.testing.expectEqual(@as(u32, 8), w_b8.verify_width);
    try std.testing.expectEqual(@as(u32, 7), w_b8.draft_width);

    const lay_m8 = try OnePassBatchLayout.init(3, 5, MAX_ONEPASS_BATCH);
    var masks_m8: [8]u64 = undefined;
    var pos_m8: [8]u32 = undefined;
    try lay_m8.buildIntraBlockMasks(&masks_m8);
    try lay_m8.buildPackedPositions(2048, &pos_m8);
    try std.testing.expectEqualSlices(u32, &.{ 2048, 2049, 2050, 2049, 2050, 2051, 2052, 2053 }, &pos_m8);
    // At base=2048, window=2048: verify row 0 (pos=2048) excludes key 0; draft row 3 (pos=2049) excludes key 1.
    try std.testing.expect(!lay_m8.allowsAttention(&masks_m8, &pos_m8, 2048, 0, 0, 2048));
    try std.testing.expect(lay_m8.allowsAttention(&masks_m8, &pos_m8, 2048, 0, 1, 2048));
    try std.testing.expect(!lay_m8.allowsAttention(&masks_m8, &pos_m8, 2048, 3, 1, 2048));
    try std.testing.expect(lay_m8.allowsAttention(&masks_m8, &pos_m8, 2048, 3, 2, 2048));
    try std.testing.expect(lay_m8.allowsAttention(&masks_m8, &pos_m8, 2048, 3, 2055, 2048));

    // Cold step [first, MASK, MASK]: always kept=1, bonus=choices[0].
    const mask_id = DEFAULT_GLIMMER_MASK_TOKEN_ID;
    const cold_chain = [_]u32{ 42, mask_id, mask_id };
    const cold_choices = [_]u32{ 100, 101, 102 };
    const cold_out = verifyOnePassChainGreedy(&cold_chain, &cold_choices, mask_id);
    try std.testing.expectEqual(@as(usize, 1), cold_out.kept);
    try std.testing.expectEqual(@as(u32, 100), cold_out.bonus);

    // Next chain from dropped D=[d0,d1,d2,d3,d4] for kept=1,2,3 (d0 is never read).
    const drafts = [_]u32{ 999, 201, 202, 203, 204 };
    var next_c: [3]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 2), buildNextChainFromDropped(&drafts, 1, 100, mask_id, 3, &next_c));
    try std.testing.expectEqualSlices(u32, &.{ 100, 201, 202 }, &next_c);
    try std.testing.expectEqual(@as(usize, 2), buildNextChainFromDropped(&drafts, 2, 101, mask_id, 3, &next_c));
    try std.testing.expectEqualSlices(u32, &.{ 101, 202, 203 }, &next_c);
    try std.testing.expectEqual(@as(usize, 2), buildNextChainFromDropped(&drafts, 3, 102, mask_id, 3, &next_c));
    try std.testing.expectEqualSlices(u32, &.{ 102, 203, 204 }, &next_c);
    // Partial verify with shorter draft tail pads missing slot with MASK.
    const short_drafts = [_]u32{ 999, 301, 302 };
    try std.testing.expectEqual(@as(usize, 1), buildNextChainFromDropped(&short_drafts, 2, 55, mask_id, 3, &next_c));
    try std.testing.expectEqualSlices(u32, &.{ 55, 302, mask_id }, &next_c);

    // Width resolution preserves V_max + D <= 32 (for trained_width=16 -> D=15, V_max=16, total=31).
    try std.testing.expectEqual(@as(u32, 15), resolveOnePassDraftLen(.auto, 16, 32));
    try std.testing.expectEqual(@as(u32, 7), resolveOnePassDraftLen(.b8, 16, 32));
    try std.testing.expectEqual(@as(u32, 15), resolveOnePassDraftLen(.b32, 16, 32));
    try std.testing.expectError(error.InvalidOnePassLayout, OnePassBatchLayout.init(0, 4, 32));
    try std.testing.expectError(error.InvalidOnePassLayout, OnePassBatchLayout.init(20, 16, 32));
}

test "verifyGreedyVerifyRows, argmaxExcludingMask, and SoloSpecSlotState behave deterministically" {
    const ver_toks = [_]u32{ 10, 20, 30, 40 };
    const preds_full = [_]u32{ 20, 30, 40, 50 };
    const out_full = verifyGreedyVerifyRows(&ver_toks, &preds_full);
    try std.testing.expectEqual(@as(usize, 3), out_full.n_accepted);
    try std.testing.expectEqual(@as(u32, 50), out_full.bonus_or_fix_tok);
    try std.testing.expect(out_full.full_accept);

    const preds_rej = [_]u32{ 20, 99, 40, 50 };
    const out_rej = verifyGreedyVerifyRows(&ver_toks, &preds_rej);
    try std.testing.expectEqual(@as(usize, 1), out_rej.n_accepted);
    try std.testing.expectEqual(@as(u32, 99), out_rej.bonus_or_fix_tok);
    try std.testing.expect(!out_rej.full_accept);

    try std.testing.expectEqual(@as(u32, 1), argmaxExcludingMask(&.{ 0.1, 2.0, 99.0, 0.5 }, 2));
    // With softcap=4.0, 200.0 and 500.0 both saturate to 4.0; lowest token ID wins (matching GPU).
    try std.testing.expectEqual(@as(u32, 0), argmaxSoftcap(&.{ 200.0, 500.0, 1.0 }, 4.0));
    try std.testing.expectEqual(@as(u32, 1), argmaxSoftcap(&.{ 200.0, 500.0, 1.0 }, 0.0));
    try std.testing.expectEqual(@as(u32, 1), argmaxSoftcapExcludingMask(&.{ 999.0, 200.0, 500.0 }, 4.0, 0));

    var s1 = SoloSpecSlotState{};
    var s2 = SoloSpecSlotState{};
    const r1 = s1.ensurePrng(42);
    const r2 = s2.ensurePrng(42);
    try std.testing.expectEqual(r1.*, r2.*);
    _ = util.sampling.nextPrngU01(r1, 0);
    try std.testing.expectEqual(r1.*, s1.ensurePrng(42).*);
    s1.pending_draft_len = 3;
    s1.reset();
    try std.testing.expectEqual(@as(usize, 0), s1.pending_draft_len);
    try std.testing.expect(!s1.prng_inited);

    try std.testing.expect(shouldRunSoloSpecStep(1, 1, 0, 1, 0));
    try std.testing.expect(!shouldRunSoloSpecStep(2, 2, 0, 2, 0));
    try std.testing.expect(!shouldRunSoloSpecStep(1, 1, 0, 1, 1));
}

test "SoloSpec CPU backend: carry extraction, shift, and Two-Pass greedy/stochastic parity" {
    const V: usize = 6;
    const mask_id: u32 = 4;
    const cfg = SoloSpecCpuStepConfig{
        .vocab_size = V,
        .mask_token_id = mask_id,
        .softcap = 4.0,
        .carry_topk = 3,
    };

    // Carry extraction excludes mask_id, ignores NaN, applies softcap, normalizes top-K, and pads.
    var cids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0);
    var cwts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0);
    const carry_row = [_]f32{ 0.5, 3.0, std.math.nan(f32), 2.0, 999.0, 1.0 };
    extractCarryTopKCpu(&carry_row, 1, V, cfg.softcap, mask_id, 3, &cids, &cwts);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 5 }, cids[0..3]);
    try std.testing.expectEqual(@as(u32, 1), cids[3]);
    try std.testing.expectEqual(@as(f32, 0.0), cwts[3]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cwts[0] + cwts[1] + cwts[2], 1e-6);
    try std.testing.expect(cwts[0] > cwts[1] and cwts[1] > cwts[2]);

    // Two-Pass greedy partial accept + carry shift (block_w=5 -> commit_n=3 -> carry rows 3..3 = 1).
    var vs = spec.VerifyScratch{};
    defer vs.deinit(std.testing.allocator);
    var slot = SoloSpecSlotState{};
    var stats = SoloSpecStats{};
    const rng = slot.ensurePrng(1337);

    const draft_logits = [_]f32{
        0, 0, 0, 0, 0, 0, // row 0 (anchor unused)
        0, 5, 0, 0, 99, 0, // draft 0 -> token 1 (mask 4 suppressed)
        0, 0, 6, 0, 99, 0, // draft 1 -> token 2
        0, 0, 0, 7, 99, 0, // draft 2 -> token 3
        0, 0, 0, 0, 99, 8, // draft 3 -> token 5
    };
    const target_logits = [_]f32{
        0, 5, 0, 0, 0, 0, // accepts draft 0 (1)
        0, 0, 6, 0, 0, 0, // accepts draft 1 (2)
        9, 0, 0, 0, 0, 0, // rejects draft 2 (3) -> fix 0
        0, 0, 0, 0, 0, 4, // carried row 3 (top1=5)
        0, 2, 0, 0, 0, 0, // row 4
    };
    var drafts: [4]u32 = undefined;
    try proposeDraftsCpu(std.testing.allocator, &vs, cfg, &draft_logits, 4, rng, &drafts);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 5 }, &drafts);

    const out = try verifyAndCommitTwoPassCpu(std.testing.allocator, &vs, &slot, &stats, cfg, &drafts, &draft_logits, &target_logits, rng);
    try std.testing.expectEqual(@as(usize, 4), out.k_proposed);
    try std.testing.expectEqual(@as(usize, 2), out.n_accepted);
    try std.testing.expectEqual(@as(usize, 3), out.commit_n);
    try std.testing.expect(!out.full_accept);
    try std.testing.expectEqual(@as(u32, 0), out.bonus_or_fix_tok);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 0 }, out.emitted[0..out.commit_n]);
    try std.testing.expect(slot.has_carry);
    try std.testing.expectEqual(@as(usize, 1), slot.carry_len);
    try std.testing.expectEqual(@as(u32, 5), slot.carry_ids[0]);
    try std.testing.expectEqual(@as(u64, 1), stats.steps);
    try std.testing.expectEqual(@as(u64, 4), stats.proposed);
    try std.testing.expectEqual(@as(u64, 2), stats.accepted);
    try std.testing.expectEqual(@as(u64, 0), stats.full_accepts);

    // Two-Pass greedy full accept clears carry (commit_n=block_w).
    const target_full = [_]f32{
        0, 5, 0, 0, 0, 0,
        0, 0, 6, 0, 0, 0,
        0, 0, 0, 7, 0, 0,
        0, 0, 0, 0, 0, 8,
        0, 0, 9, 0, 0, 0,
    };
    const out_full = try verifyAndCommitTwoPassCpu(std.testing.allocator, &vs, &slot, &stats, cfg, &drafts, &draft_logits, &target_full, rng);
    try std.testing.expectEqual(@as(usize, 4), out_full.n_accepted);
    try std.testing.expectEqual(@as(usize, 5), out_full.commit_n);
    try std.testing.expect(out_full.full_accept);
    try std.testing.expectEqual(@as(u32, 2), out_full.bonus_or_fix_tok);
    try std.testing.expect(!slot.has_carry);
    try std.testing.expectEqual(@as(usize, 0), slot.carry_len);
    try std.testing.expectEqual(@as(u64, 1), stats.full_accepts);

    // Two-Pass stochastic lossless parity: empirical distribution matches target softmax (mask excluded on draft).
    const stoch_cfg = SoloSpecCpuStepConfig{
        .vocab_size = 4,
        .mask_token_id = 3,
        .temperature = 1.0,
        .carry_topk = 2,
    };
    const s_drow = [_]f32{ 0.2, 2.1, -0.4, 50.0 };
    const s_trow = [_]f32{ 1.5, 0.3, 0.9, -0.2 };
    const s_dlogits = [_]f32{ 0, 0, 0, 0 } ++ s_drow;
    const s_tlogits = s_trow ++ s_trow;
    var target_probs: [4]f64 = undefined;
    spec.softmaxTempF64(&s_trow, 1.0, &target_probs);

    var counts: [4]usize = @splat(0);
    const trials: usize = 40_000;
    var s_slot = SoloSpecSlotState{};
    var s_stats = SoloSpecStats{};
    const s_rng = s_slot.ensurePrng(2026);
    var d1: [1]u32 = undefined;
    for (0..trials) |_| {
        try proposeDraftsCpu(std.testing.allocator, &vs, stoch_cfg, &s_dlogits, 1, s_rng, &d1);
        try std.testing.expect(d1[0] != stoch_cfg.mask_token_id);
        const so = try verifyAndCommitTwoPassCpu(std.testing.allocator, &vs, &s_slot, &s_stats, stoch_cfg, &d1, &s_dlogits, &s_tlogits, s_rng);
        counts[so.emitted[0]] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..4) |vi| {
        const emp = @as(f64, @floatFromInt(counts[vi])) / @as(f64, @floatFromInt(trials));
        tvd += 0.5 * @abs(emp - target_probs[vi]);
    }
    try std.testing.expect(tvd < 0.015);
}

test "SoloSpec CPU backend: One-Pass packed greedy chain progression and stochastic parity" {
    const V: usize = 4;
    const mask_id: u32 = 3;
    var vs = spec.VerifyScratch{};
    defer vs.deinit(std.testing.allocator);
    var slot = SoloSpecSlotState{};
    var stats = SoloSpecStats{};
    const rng = slot.ensurePrng(777);

    // V=3, D=5, total_m=8. Cold step: anchor=0, pending empty -> kept=1, bonus=1, next pending=[d1,d2]=[2,0].
    const g_cfg = SoloSpecCpuStepConfig{ .vocab_size = V, .mask_token_id = mask_id };
    const cold_logits = [_]f32{
        0, 5, 0, 0, // verify 0 -> choice 1 (bonus)
        0, 0, 5, 0, // verify 1 (masked)
        5, 0, 0, 0, // verify 2 (masked)
        0, 0, 0, 99, // draft 0 (ignored by next chain)
        0, 0, 5, 99, // draft 1 -> 2 (mask 3 suppressed)
        5, 0, 0, 99, // draft 2 -> 0
        0, 5, 0, 99, // draft 3 -> 1
        0, 0, 5, 99, // draft 4 -> 2
    };
    const c_out = try stepOnePassCpu(std.testing.allocator, &vs, &slot, &stats, g_cfg, 0, 3, 5, &cold_logits, null, rng);
    try std.testing.expectEqual(@as(usize, 0), c_out.k_proposed);
    try std.testing.expectEqual(@as(usize, 1), c_out.commit_n);
    try std.testing.expectEqualSlices(u32, &.{1}, c_out.emitted[0..1]);
    try std.testing.expectEqual(@as(usize, 2), slot.pending_draft_len);
    try std.testing.expectEqualSlices(u32, &.{ 2, 0 }, slot.pending_drafts[0..2]);
    try std.testing.expectEqual(@as(u64, 1), stats.onepass_draft_hits);

    // Warm step: packed verify = [1, 2, 0]. choices = [2, 0, 1] -> full accept (kept=3, bonus=1), next pending=[d3,d4]=[1,2].
    const warm_logits = [_]f32{
        0, 0, 5, 0, // verify 0 -> matches draft 2
        5, 0, 0, 0, // verify 1 -> matches draft 0
        0, 5, 0, 0, // verify 2 -> bonus 1
        0, 0, 0, 99, // draft 0
        0, 0, 0, 99, // draft 1
        0, 0, 0, 99, // draft 2
        0, 5, 0, 99, // draft 3 -> 1
        0, 0, 5, 99, // draft 4 -> 2
    };
    const w_out = try stepOnePassCpu(std.testing.allocator, &vs, &slot, &stats, g_cfg, 1, 3, 5, &warm_logits, null, rng);
    try std.testing.expectEqual(@as(usize, 2), w_out.k_proposed);
    try std.testing.expectEqual(@as(usize, 2), w_out.n_accepted);
    try std.testing.expectEqual(@as(usize, 3), w_out.commit_n);
    try std.testing.expect(w_out.full_accept);
    try std.testing.expectEqualSlices(u32, &.{ 2, 0, 1 }, w_out.emitted[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, slot.pending_drafts[0..2]);
    try std.testing.expectEqual(@as(u64, 2), stats.onepass_draft_hits);

    // One-Pass stochastic lossless verify with V=2, D=3 (even when kept=2, draft 2 feeds next step's verify 1).
    const s_cfg = SoloSpecCpuStepConfig{ .vocab_size = V, .mask_token_id = mask_id, .temperature = 1.0 };
    const s_trow = [_]f32{ 1.2, 0.4, 0.8, -0.3 };
    const s_drow = [_]f32{ 0.1, 2.0, -0.2, 40.0 };
    const s_packed = s_trow ++ s_trow ++ s_drow ++ s_drow ++ s_drow;
    var prev_dl: [2 * V]f32 = @splat(0);
    var s_slot = SoloSpecSlotState{};
    var s_stats = SoloSpecStats{};
    const s_rng = s_slot.ensurePrng(999);
    var target_probs: [V]f64 = undefined;
    spec.softmaxTempF64(&s_trow, 1.0, &target_probs);

    // Prime draft chain on step 0, then verify row 0 token distribution over many steps.
    _ = try stepOnePassCpu(std.testing.allocator, &vs, &s_slot, &s_stats, s_cfg, 0, 2, 3, &s_packed, &prev_dl, s_rng);
    var counts: [V]usize = @splat(0);
    const trials: usize = 40_000;
    for (0..trials) |_| {
        try std.testing.expectEqual(@as(usize, 1), s_slot.pending_draft_len);
        try std.testing.expect(s_slot.pending_drafts[0] != mask_id);
        const so = try stepOnePassCpu(std.testing.allocator, &vs, &s_slot, &s_stats, s_cfg, 0, 2, 3, &s_packed, &prev_dl, s_rng);
        counts[so.emitted[0]] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..V) |vi| {
        const emp = @as(f64, @floatFromInt(counts[vi])) / @as(f64, @floatFromInt(trials));
        tvd += 0.5 * @abs(emp - target_probs[vi]);
    }
    try std.testing.expect(tvd < 0.015);
}

test "LossyMoeDraftPolicy caps Pass 1 under expert_pager while Pass 2 verifies exact full top_k" {
    const alloc = std.testing.allocator;

    // Default policy (lossy off, no adapter override): Pass 1 and Pass 2 both exact full top_k.
    const exact_pol = LossyMoeDraftPolicy{ .full_topk = 8 };
    try std.testing.expect(!exact_pol.isLossyDraftActive());
    try std.testing.expectEqual(@as(u32, 8), exact_pol.effectivePass1TopK());
    try std.testing.expectEqual(@as(u32, 8), exact_pol.effectivePass2TopK());
    try std.testing.expectEqual(@as(u32, 8), exact_pol.activeBlockTopK(true));
    try std.testing.expectEqual(@as(u32, 8), exact_pol.activeBlockTopK(false));
    try std.testing.expectEqual(@as(usize, 64), exact_pol.pass1ExpertSlotBudget(8));

    // CLI draft_topk overrides adapter_moe_topk on Pass 1, Pass 2 remains exact full_topk.
    const lossy_pol = LossyMoeDraftPolicy{
        .full_topk = 8,
        .draft_topk = 3,
        .adapter_moe_topk = 4,
        .has_expert_pager = true,
        .min_vram_slots = 10,
    };
    try std.testing.expect(lossy_pol.isLossyDraftActive());
    try std.testing.expectEqual(@as(u32, 3), lossy_pol.effectivePass1TopK());
    try std.testing.expectEqual(@as(u32, 8), lossy_pol.effectivePass2TopK());
    try std.testing.expectEqual(@as(u32, 3), lossy_pol.activeBlockTopK(true));
    try std.testing.expectEqual(@as(u32, 8), lossy_pol.activeBlockTopK(false));
    try std.testing.expectEqual(@as(usize, 10), lossy_pol.pass1ExpertSlotBudget(8));

    // Zero-eager decode forces exact full_topk even if draft_topk/adapter_moe_topk are set.
    var ze_pol = lossy_pol;
    ze_pol.enforce_zero_eager = true;
    try std.testing.expect(!ze_pol.isLossyDraftActive());
    try std.testing.expectEqual(@as(u32, 8), ze_pol.effectivePass1TopK());

    // Adapter moe_top_k applies when CLI draft_topk == 0.
    const adapt_pol = LossyMoeDraftPolicy{ .full_topk = 8, .draft_topk = 0, .adapter_moe_topk = 4 };
    try std.testing.expectEqual(@as(u32, 4), adapt_pol.effectivePass1TopK());
    try std.testing.expectEqual(@as(u32, 8), adapt_pol.effectivePass2TopK());

    // computeBlockExpertUnion: 3 tokens x top_k=4 -> draft_topk=2, slot budget=3, resident={5}.
    const pol = LossyMoeDraftPolicy{
        .full_topk = 4,
        .draft_topk = 2,
        .has_expert_pager = true,
        .min_vram_slots = 3,
    };
    var rids = [_]u32{
        0, 1, 2, 3, // tok 0: top2 are {0:0.4, 1:0.3}
        1, 5, 4, 6, // tok 1: top2 are {1:0.4, 5:0.35}
        0, 7, 5, 8, // tok 2: top2 are {0:0.5, 7:0.25}
    };
    var rwts = [_]f32{
        0.4, 0.3,  0.2,  0.1,
        0.4, 0.35, 0.15, 0.1,
        0.5, 0.25, 0.15, 0.1,
    };
    const resident = [_]bool{ false, false, false, false, false, true, false, false, false };
    var uniq: [8]u32 = undefined;
    const st = try computeBlockExpertUnion(alloc, pol, &rids, &rwts, 3, 9, &resident, &uniq);
    try std.testing.expectEqual(@as(usize, 9), st.unique_before);
    try std.testing.expectEqual(@as(usize, 3), st.unique_after);
    try std.testing.expectEqual(@as(usize, 1), st.kept_resident);
    // Ranking among active experts after per-token top2: resident {5 (cnt=1)} first, then {0 (cnt=2, wt=0.9)}, {1 (cnt=2, wt=0.7)}.
    try std.testing.expectEqualSlices(u32, &.{ 5, 0, 1 }, uniq[0..3]);
    for (rids) |rid| try std.testing.expect(rid == 5 or rid == 0 or rid == 1);
    for (0..3) |t| {
        const base = t * 4;
        const rsum = rwts[base] + rwts[base + 1] + rwts[base + 2] + rwts[base + 3];
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), rsum, 1e-5);
    }

    // No-op preservation when lossy is off and budget covers all unique experts.
    var e_rids = [_]u32{ 2, 4, 3, 5 };
    var e_rwts = [_]f32{ 0.7, 0.3, 0.6, 0.4 };
    var e_uniq: [4]u32 = undefined;
    const e_st = try computeBlockExpertUnion(alloc, .{ .full_topk = 2 }, &e_rids, &e_rwts, 2, 8, null, &e_uniq);
    try std.testing.expectEqual(@as(usize, 4), e_st.unique_before);
    try std.testing.expectEqual(@as(usize, 4), e_st.unique_after);
    try std.testing.expectEqual(@as(usize, 0), e_st.dropped_pairs);
    try std.testing.expectEqualSlices(u32, &.{ 2, 4, 3, 5 }, &e_rids);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), e_rwts[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), e_rwts[3], 1e-6);

    // Invalid buffer lengths return error.InvalidShape.
    try std.testing.expectError(error.InvalidShape, computeBlockExpertUnion(alloc, pol, e_rids[0..2], &e_rwts, 2, 8, null, &e_uniq));
}

/// Shared device descriptor for one LoRA `(A, B)` projection slice across all SoloSpec runtimes.
pub const LoraSliceDevice = struct {
    a_va: u64 = 0,
    b_va: u64 = 0,
    r: u32 = 0,
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    scaling: f32 = 1.0,
    active: bool = false,
};

/// Shared tile/grid geometry for `hix2_solospec_lora_{down,up_add}_f16`.
/// Matches `HIX2_RDNA3` in `kernels/hip/common/hix2_rdna.h` when `use_wmma_tile` is true.
pub const LoraTileGeometry = struct {
    n_per_cta: u32,
    grid_y: u32,

    pub fn gridX(self: LoraTileGeometry, cols_or_rows: u32) u32 {
        return (cols_or_rows + self.n_per_cta - 1) / self.n_per_cta;
    }
};

pub fn computeLoraTileGeometry(use_wmma_tile: bool, wmma_m: usize, wmma_n: usize, m_tokens: u32) LoraTileGeometry {
    const tile_m: u32 = if (use_wmma_tile) @intCast(wmma_m) else 8;
    const n_per_cta: u32 = if (use_wmma_tile) @as(u32, @intCast(wmma_n)) * 4 else 4;
    return .{
        .n_per_cta = n_per_cta,
        .grid_y = (m_tokens + tile_m - 1) / tile_m,
    };
}

pub const VramEstimate = struct {
    bytes: u64,
    metadata_loaded: bool,
};

pub fn checkedAlignForward256(n: usize) !usize {
    const bumped = std.math.add(usize, n, 255) catch return error.ArithmeticOverflow;
    return bumped & ~@as(usize, 255);
}

pub fn checkedLoraTensorBytes(rows: u32, cols: u32) !usize {
    const elems = std.math.mul(usize, @as(usize, rows), @as(usize, cols)) catch return error.ArithmeticOverflow;
    const raw = std.math.mul(usize, elems, 2) catch return error.ArithmeticOverflow;
    const aligned = try checkedAlignForward256(raw);
    return std.math.add(usize, aligned, 256) catch return error.ArithmeticOverflow;
}

test "solospec_core shared LoRA tile geometry and checked VRAM sizing helpers" {
    const rdna2 = computeLoraTileGeometry(false, 16, 16, 17);
    try std.testing.expectEqual(@as(u32, 4), rdna2.n_per_cta);
    try std.testing.expectEqual(@as(u32, 3), rdna2.grid_y);
    try std.testing.expectEqual(@as(u32, 16), rdna2.gridX(64));

    const rdna3 = computeLoraTileGeometry(true, 16, 16, 17);
    try std.testing.expectEqual(@as(u32, 64), rdna3.n_per_cta);
    try std.testing.expectEqual(@as(u32, 2), rdna3.grid_y);
    try std.testing.expectEqual(@as(u32, 2), rdna3.gridX(65));

    try std.testing.expectEqual(@as(usize, 512), try checkedAlignForward256(257));
    try std.testing.expectEqual(@as(usize, 512), try checkedLoraTensorBytes(1, 1));
    try std.testing.expectError(error.ArithmeticOverflow, checkedLoraTensorBytes(std.math.maxInt(u32), std.math.maxInt(u32)));
}
