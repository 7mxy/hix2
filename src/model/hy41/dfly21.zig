//! DFly2.1 speculative drafter for Hy4.1-Flash-INT4 (KV-Share + Index-Share, 0 extra KV).
//!
//! Verified exact spec against `tencent/Hy4.1-flash-INT4/config.json`,
//! `Tencent/AngelSpec` `dfly21_hy_v4_1_flash_draft_config.json`, and
//! `vllm-project/vllm` `vllm/models/hy_v4/nvidia/dfly.py`:
//!   - 5 dense layers (`intermediate_size=9216`, FP8 `128x128`, NO iHC).
//!   - Draft layers 0..4 share KV + top-2048 indices with target sparse layers `[25, 29, 33, 37, 41]`.
//!   - Block size = 8 (1 anchor + 7 draft slots, `sample_from_anchor = true` -> 7 spec tokens/step).
//!   - `fuse012` adds `gate/gate1/gate2 * eh_proj(enorm(anchor) :: hnorm(prenorm_hidden))` to slots 0..2.
//!   - Private FP8 `128x128` `lm_head` + split hidden/embed INT4 `logit_correction` + `slot_scale[7]`
//!     + `confidence_head ([3072+128] -> 1)`.
//!   - Clean `--speculator none` bypass.

const std = @import("std");
const hy_cfg = @import("config.zig");
const hy_abi = @import("hy41_abi.zig");

pub const MAX_BLOCK_SIZE: usize = 8;
pub const MAX_SPEC_TOKENS: usize = 7;

pub const VerifyOutcome = struct {
    /// Number of draft tokens accepted strictly before the first mismatch (`0..n_draft`).
    accepted_count: u32,
    /// Total tokens to emit this step (`accepted_count + 1` bonus token).
    emit_count: u32,
    /// Tokens emitted in order: `[accepted drafts..., bonus token]`.
    emit_tokens: [MAX_BLOCK_SIZE]u32 = @splat(0),
    /// Token that seeds the next step's anchor.
    next_anchor: u32,
    /// Exact sequence position after committing accepted + bonus tokens.
    next_pos: u32,
};

pub const Dfly21Telemetry = struct {
    verify_steps: u64 = 0,
    proposed_tokens: u64 = 0,
    accepted_tokens: u64 = 0,
    bonus_tokens: u64 = 0,
    disabled_steps: u64 = 0,

    pub fn acceptRate(self: Dfly21Telemetry) f64 {
        if (self.proposed_tokens == 0) return 0.0;
        return @as(f64, @floatFromInt(self.accepted_tokens)) / @as(f64, @floatFromInt(self.proposed_tokens));
    }

    pub fn meanTokensPerStep(self: Dfly21Telemetry) f64 {
        if (self.verify_steps == 0) return 0.0;
        const total = self.accepted_tokens + self.bonus_tokens;
        return @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(self.verify_steps));
    }
};

pub const Dfly21State = struct {
    enabled: bool = true,
    cfg: hy_cfg.Dfly21Config = .{},
    extra_kv_bytes: u64 = 0, // Guaranteed 0: reuses target sparse KV + index_k!
    confidence_threshold: f32 = 0.25,
    telemetry: Dfly21Telemetry = .{},

    pub fn init(cfg: hy_cfg.Dfly21Config, enabled: bool) Dfly21State {
        return .{
            .enabled = enabled,
            .cfg = cfg,
            .extra_kv_bytes = 0,
        };
    }

    /// Build the key list for draft layer `dl` at block slot `slot ∈ [0..block_size-1]`:
    /// `[target_topk(<=2048) || causal draft block positions (anchor_pos .. anchor_pos + slot)]`,
    /// padded with `-1` to `cfg.keyListCapacity()` (2176).
    pub fn buildKeyList(
        self: *const Dfly21State,
        target_topk: []const i32,
        anchor_pos: u32,
        slot: u32,
        out_indices: []i32,
    ) !usize {
        if (slot >= self.cfg.block_size) return error.InvalidDraftSlot;
        const cap = self.cfg.keyListCapacity();
        if (out_indices.len < cap) return error.KeyListBufferTooSmall;
        const n_ctx = @min(target_topk.len, @as(usize, self.cfg.target_index_topk));
        var w: usize = 0;
        for (0..n_ctx) |i| {
            out_indices[w] = target_topk[i];
            w += 1;
        }
        const block_len = slot + 1;
        for (0..block_len) |b| {
            if (w >= cap) break;
            const b_u32 = std.math.cast(u32, b) orelse return error.PositionOverflow;
            const pos_u32 = try std.math.add(u32, anchor_pos, b_u32);
            out_indices[w] = std.math.cast(i32, pos_u32) orelse return error.PositionOverflow;
            w += 1;
        }
        while (w < cap) : (w += 1) out_indices[w] = -1;
        return cap;
    }

    /// Return the paired target sparse layer index whose KV cache & indexer output draft layer `dl` aliases.
    pub fn targetKvLayer(self: *const Dfly21State, draft_layer_idx: usize) !u32 {
        if (draft_layer_idx >= self.cfg.num_hidden_layers) return error.InvalidDraftLayer;
        return self.cfg.target_kv_layers[draft_layer_idx];
    }

    /// Lossless greedy speculative verification over `[anchor, d0..d_{k-1}]`.
    /// `target_argmax` has length `n_draft + 1` (slot `i` predicts token after input `i`).
    pub fn verifyGreedy(
        self: *Dfly21State,
        pos_before_anchor: u32,
        draft_tokens: []const u32,
        target_argmax: []const u32,
    ) !VerifyOutcome {
        if (draft_tokens.len > self.cfg.specTokensPerStep() or draft_tokens.len > MAX_SPEC_TOKENS) {
            return error.TooManyDraftTokens;
        }
        if (target_argmax.len < draft_tokens.len + 1) return error.TargetArgmaxTooShort;

        var outcome = VerifyOutcome{
            .accepted_count = 0,
            .emit_count = 0,
            .next_anchor = 0,
            .next_pos = pos_before_anchor,
        };

        var accepted: u32 = 0;
        for (draft_tokens, 0..) |d_tok, i| {
            const t_tok = target_argmax[i];
            if (d_tok == t_tok) {
                outcome.emit_tokens[accepted] = d_tok;
                accepted += 1;
            } else {
                // First mismatch: emit target's exact argmax as bonus token and stop.
                outcome.emit_tokens[accepted] = t_tok;
                outcome.accepted_count = accepted;
                outcome.emit_count = accepted + 1;
                outcome.next_anchor = t_tok;
                outcome.next_pos = pos_before_anchor + outcome.emit_count;
                self.recordStep(draft_tokens.len, accepted);
                return outcome;
            }
        }
        // All draft tokens matched! Emit target's bonus token at position `draft_tokens.len`.
        const bonus = target_argmax[draft_tokens.len];
        outcome.emit_tokens[accepted] = bonus;
        outcome.accepted_count = accepted;
        outcome.emit_count = accepted + 1;
        outcome.next_anchor = bonus;
        outcome.next_pos = pos_before_anchor + outcome.emit_count;
        self.recordStep(draft_tokens.len, accepted);
        return outcome;
    }

    pub fn recordStep(self: *Dfly21State, proposed: usize, accepted: u32) void {
        self.telemetry.verify_steps += 1;
        self.telemetry.proposed_tokens += proposed;
        self.telemetry.accepted_tokens += accepted;
        self.telemetry.bonus_tokens += 1;
    }

    pub fn recordDisabledStep(self: *Dfly21State) void {
        self.telemetry.disabled_steps += 1;
    }

    /// Adaptive early stop when `sigmoid(confidence_logit) < threshold`.
    pub fn shouldAcceptConfidence(self: *const Dfly21State, confidence_logit: f32) bool {
        const prob = 1.0 / (1.0 + @exp(-confidence_logit));
        return prob >= self.confidence_threshold;
    }
};

/// Build `Hix2Hy41Fp8B128Args` for batched TP vocab-slice DFly2.1 private LM head
/// with explicit `out_stride` (full `vocab_size`) so multi-token slices never collide.
pub fn makeDflyLmHeadArgs(
    w_e4m3_va: u64,
    w_scale_bf16_va: u64,
    x_va: u64,
    out_va: u64,
    m_tokens: u32,
    local_vocab_count: u32,
    k_in: u32,
    local_vocab_start: u32,
    full_vocab_stride: u32,
    out_is_f32: bool,
    x_is_bf16: bool,
) hy_abi.Hix2Hy41Fp8B128Args {
    return .{
        .w_e4m3_va = w_e4m3_va,
        .w_scale_bf16_va = w_scale_bf16_va,
        .x_f16_va = x_va,
        .out_va = out_va,
        .m_tokens = m_tokens,
        .n_out = local_vocab_count,
        .k_in = k_in,
        .out_row_offset = local_vocab_start,
        .out_is_f32 = @intFromBool(out_is_f32),
        .x_is_bf16 = @intFromBool(x_is_bf16),
        .out_stride = full_vocab_stride,
        .pad = 0,
    };
}

/// Build `Hix2Hy41DflyLcArgs` for batched TP vocab-slice `logit_correction.out_proj`
/// with explicit `out_stride` (full `vocab_size`).
pub fn makeDflyLcLogitArgs(
    w_packed_va: u64,
    w_scale_bf16_va: u64,
    slot_scale_va: u64,
    low_va: u64,
    logits_va: u64,
    batch_size: u32,
    local_vocab_count: u32,
    rank: u32,
    slot_id: u32,
    local_vocab_start: u32,
    full_vocab_stride: u32,
) hy_abi.Hix2Hy41DflyLcArgs {
    return .{
        .h_va = 0,
        .e_va = 0,
        .w_packed_va = w_packed_va,
        .w_scale_bf16_va = w_scale_bf16_va,
        .slot_scale_va = slot_scale_va,
        .low_va = low_va,
        .logits_va = logits_va,
        .batch_size = batch_size,
        .in_dim = rank,
        .out_dim = local_vocab_count,
        .rank = rank,
        .slot_id = slot_id,
        .out_row_offset = local_vocab_start,
        .out_stride = full_vocab_stride,
        .pad = 0,
    };
}

/// Pure-CPU reference for `fuse012` (adds `gate[s] * fused` to slots 0, 1, 2 only).
pub fn fuse012Ref(
    blocks: []f32,
    block_size: usize,
    hidden: usize,
    fused: []const f32,
    gate0: []const f32,
    gate1: []const f32,
    gate2: []const f32,
) void {
    const gates = [3][]const f32{ gate0, gate1, gate2 };
    const n_slots = @min(block_size, 3);
    for (0..n_slots) |s| {
        const off = s * hidden;
        for (0..hidden) |d| {
            blocks[off + d] += gates[s][d] * fused[d];
        }
    }
}

/// Pure-CPU reference for `logit_correction` low-rank delta with `slot_scale[slot]`.
pub fn applyLogitCorrectionSlotRef(
    base_logits: []f32,
    low_rank: []const f32,
    out_proj: []const f32, // [vocab, rank]
    slot_scale: f32,
) void {
    const rank = low_rank.len;
    for (base_logits, 0..) |*l, v| {
        var acc: f32 = 0.0;
        const row = out_proj[v * rank .. (v + 1) * rank];
        for (0..rank) |r| acc += row[r] * low_rank[r];
        l.* += acc * slot_scale;
    }
}
