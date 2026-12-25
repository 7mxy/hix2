//! Shared host-side core for NVIDIA SoloSpec speculative decoding across
//! Two-Pass (Qwen4) and One-Pass (Muse-Glimmer-1.5) runtimes and Metal/HIP backends.
//!
//! Algorithm & adapter specification credited to NVIDIA Research (NVlabs/SoloSpec).

const std = @import("std");
const util = @import("util");
const spec = @import("spec.zig");
const litetree = @import("litetree.zig");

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
    const k_draft = draft_tokens.len;
    std.debug.assert(ver_preds.len > k_draft);
    var acc: usize = 0;
    while (acc < k_draft) : (acc += 1) {
        if (ver_preds[acc] != draft_tokens[acc]) break;
    }
    return .{
        .n_accepted = acc,
        .bonus_or_fix_tok = ver_preds[acc],
        .full_accept = (acc == k_draft),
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

/// Greedy argmax over a row excluding `mask_token_id`.
pub fn argmaxExcludingMask(logits: []const f32, mask_token_id: u32) u32 {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    var found = false;
    for (logits, 0..) |v, idx| {
        const id: u32 = @intCast(idx);
        if (id == mask_token_id) continue;
        if (!found or v > best_v) {
            best_v = v;
            best_i = id;
            found = true;
        }
    }
    return best_i;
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
