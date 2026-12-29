const std = @import("std");
const abi = @import("abi");
const spec = @import("spec.zig");

pub const MAX_BLOCK_M: usize = abi.HIX2_SPEC_MAX_BLOCK_M;
pub const MAX_K: u32 = abi.HIX2_SPEC_MAX_BLOCK_M - 1;
pub const MAX_SPARSE_CAND: usize = abi.HIX2_SPEC_MAX_SPARSE_CAND;
pub const MAX_REJ_SIBLINGS: usize = 8;
pub const NEG_INF_LOGIT: f64 = -1.0e30;

pub const STREAM_TAG_LINEAR: u32 = 0x4C494E45;
pub const STREAM_TAG_TREE: u32 = 0x54524545;

// Philox-4x32-10 constants (Salmon et al. 2011 / Random123 standard).
const PHILOX_M0: u32 = 0xD2511F53;
const PHILOX_M1: u32 = 0xCD9E8D57;
const PHILOX_W0: u32 = 0x9E3779B9;
const PHILOX_W1: u32 = 0xBB67AE85;

comptime {
    if (@sizeOf(abi.Hix2SpecVerifyDecision) != 16) @compileError("Hix2SpecVerifyDecision must be 16 bytes");
    if (@offsetOf(abi.Hix2SpecVerifyDecision, "n_accepted") != 0) @compileError("n_accepted offset");
    if (@offsetOf(abi.Hix2SpecVerifyDecision, "bonus_or_fix_tok") != 4) @compileError("bonus_or_fix_tok offset");
    if (@offsetOf(abi.Hix2SpecVerifyDecision, "commit_bank_idx") != 8) @compileError("commit_bank_idx offset");
    if (@offsetOf(abi.Hix2SpecVerifyDecision, "flags") != 12) @compileError("flags offset");

    if (@sizeOf(abi.Hix2SpecBlockMaskDesc) != 528) @compileError("Hix2SpecBlockMaskDesc must be 528 bytes");
    if (@offsetOf(abi.Hix2SpecBlockMaskDesc, "m_tokens") != 512) @compileError("m_tokens offset");
    if (@offsetOf(abi.Hix2SpecBlockMaskDesc, "mode_flags") != 520) @compileError("mode_flags offset");

    if (@sizeOf(abi.Hix2SpecVerifyDesc) != 112) @compileError("Hix2SpecVerifyDesc must be 112 bytes");
    if (@offsetOf(abi.Hix2SpecVerifyDesc, "block_mask_va") != 32) @compileError("block_mask_va offset");
    if (@offsetOf(abi.Hix2SpecVerifyDesc, "seed") != 48) @compileError("seed offset");
    if (@offsetOf(abi.Hix2SpecVerifyDesc, "active_k") != 64) @compileError("active_k offset");
    if (@offsetOf(abi.Hix2SpecVerifyDesc, "anchor_tok") != 72) @compileError("anchor_tok offset");
    if (@offsetOf(abi.Hix2SpecVerifyDesc, "base_bank") != 76) @compileError("base_bank offset");

    if (@sizeOf(abi.Hix2SpecRollbackEntry) != 40) @compileError("Hix2SpecRollbackEntry must be 40 bytes");
    if (@sizeOf(abi.Hix2SpecRollbackDesc) != 40) @compileError("Hix2SpecRollbackDesc must be 40 bytes");
    if (@offsetOf(abi.Hix2SpecRollbackDesc, "fallback_bank") != 24) @compileError("fallback_bank offset");
}

pub fn philox4x32_10(c_in: [4]u32, key_in: [2]u32) [4]u32 {
    var c0 = c_in[0];
    var c1 = c_in[1];
    var c2 = c_in[2];
    var c3 = c_in[3];
    var k0 = key_in[0];
    var k1 = key_in[1];
    inline for (0..10) |_| {
        const p0: u64 = @as(u64, PHILOX_M0) * @as(u64, c0);
        const hi0: u32 = @truncate(p0 >> 32);
        const lo0: u32 = @truncate(p0);
        const p1: u64 = @as(u64, PHILOX_M1) * @as(u64, c2);
        const hi1: u32 = @truncate(p1 >> 32);
        const lo1: u32 = @truncate(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 +%= PHILOX_W0;
        k1 +%= PHILOX_W1;
    }
    return .{ c0, c1, c2, c3 };
}

/// Bit-identical 24-bit uniform draw in [0.0, 1.0) matching HIP & Metal kernels.
pub fn philoxU01F32(seed: u64, row_idx: u32, draw_idx: u32, stream_tag: u32) f32 {
    const out = philox4x32_10(
        .{ row_idx, draw_idx, stream_tag, 0 },
        .{ @truncate(seed), @truncate(seed >> 32) },
    );
    return @as(f32, @floatFromInt(out[0] >> 8)) * (1.0 / 16777216.0);
}

pub fn philoxU01F64(seed: u64, row_idx: u32, draw_idx: u32, stream_tag: u32) f64 {
    return @as(f64, philoxU01F32(seed, row_idx, draw_idx, stream_tag));
}

pub fn packDecisionFlags(status_bits: u32, last_node_idx: u32, active_k: u32) u32 {
    return (status_bits & 0xFFFF) |
        ((last_node_idx & abi.HIX2_SPEC_DEC_LAST_NODE_MASK) << abi.HIX2_SPEC_DEC_LAST_NODE_SHIFT) |
        ((active_k & abi.HIX2_SPEC_DEC_ACTIVE_K_MASK) << abi.HIX2_SPEC_DEC_ACTIVE_K_SHIFT);
}

pub const DecisionDecoded = struct {
    n_accepted: u32,
    bonus_or_fix_tok: u32,
    commit_bank_idx: u32,
    status_bits: u16,
    last_node_idx: u8,
    active_k_echo: u8,

    pub fn ok(self: DecisionDecoded) bool {
        return (self.status_bits & abi.HIX2_SPEC_DEC_OK) != 0;
    }

    pub fn invalidInput(self: DecisionDecoded) bool {
        return (self.status_bits & abi.HIX2_SPEC_DEC_INVALID_INPUT) != 0;
    }

    pub fn allAccepted(self: DecisionDecoded) bool {
        return (self.status_bits & abi.HIX2_SPEC_DEC_ALL_ACCEPTED) != 0;
    }

    pub fn isTreeMode(self: DecisionDecoded) bool {
        return (self.status_bits & abi.HIX2_SPEC_DEC_TREE_MODE) != 0;
    }

    pub fn isStochastic(self: DecisionDecoded) bool {
        return (self.status_bits & abi.HIX2_SPEC_DEC_STOCHASTIC) != 0;
    }

    pub fn usedFallback(self: DecisionDecoded) bool {
        return (self.status_bits & abi.HIX2_SPEC_DEC_FALLBACK_ARGMAX) != 0;
    }
};

pub fn decodeDecision(dec: abi.Hix2SpecVerifyDecision) DecisionDecoded {
    return .{
        .n_accepted = dec.n_accepted,
        .bonus_or_fix_tok = dec.bonus_or_fix_tok,
        .commit_bank_idx = dec.commit_bank_idx,
        .status_bits = @truncate(dec.flags & 0xFFFF),
        .last_node_idx = @truncate((dec.flags >> abi.HIX2_SPEC_DEC_LAST_NODE_SHIFT) & abi.HIX2_SPEC_DEC_LAST_NODE_MASK),
        .active_k_echo = @truncate((dec.flags >> abi.HIX2_SPEC_DEC_ACTIVE_K_SHIFT) & abi.HIX2_SPEC_DEC_ACTIVE_K_MASK),
    };
}

pub fn computeCommitBank(
    base_bank: u32,
    num_banks: u32,
    n_accepted: u32,
    last_node_idx: u32,
    bank_by_node: bool,
) u32 {
    const delta = if (bank_by_node) last_node_idx else n_accepted;
    const raw = base_bank +% delta;
    if (num_banks == 0) return raw;
    return raw % num_banks;
}

/// Builds a linear lower-triangular causal attention mask for `m = active_k + 1` tokens.
pub fn buildLinearBlockMask(active_k: u32) !abi.Hix2SpecBlockMaskDesc {
    if (active_k > MAX_K) return error.InvalidDraftDepth;
    var desc: abi.Hix2SpecBlockMaskDesc = std.mem.zeroes(abi.Hix2SpecBlockMaskDesc);
    const m: usize = @intCast(active_k + 1);
    for (0..m) |r| {
        desc.intra_mask[r] = if (r == 63) ~@as(u64, 0) else ((@as(u64, 1) << @intCast(r + 1)) - 1);
    }
    desc.m_tokens = @intCast(m);
    desc.depth_max = active_k;
    desc.mode_flags = 0;
    return desc;
}

/// Builds a causal tree block attention mask from `parents[0..m]` where
/// `parents[0] == 0` (root anchor) and every node `c > 0` satisfies `parents[c] < c`.
pub fn buildTreeBlockMask(parents: []const u32, bank_by_node: bool) !abi.Hix2SpecBlockMaskDesc {
    if (parents.len == 0 or parents.len > MAX_BLOCK_M) return error.InvalidTreeSize;
    var desc: abi.Hix2SpecBlockMaskDesc = std.mem.zeroes(abi.Hix2SpecBlockMaskDesc);
    var depths: [MAX_BLOCK_M]u32 = @splat(0);
    var max_depth: u32 = 0;

    desc.intra_mask[0] = 1;
    for (1..parents.len) |c| {
        const p = parents[c];
        if (p >= c) return error.InvalidTreeParentOrder;
        desc.intra_mask[c] = desc.intra_mask[p] | (@as(u64, 1) << @intCast(c));
        depths[c] = depths[p] + 1;
        if (depths[c] > max_depth) max_depth = depths[c];
    }
    desc.m_tokens = @intCast(parents.len);
    desc.depth_max = max_depth;
    desc.mode_flags = abi.HIX2_SPEC_MASK_FLAG_TREE |
        (if (bank_by_node) abi.HIX2_SPEC_MASK_FLAG_BANK_NODE else 0);
    return desc;
}

pub fn treeParentOf(mask: *const abi.Hix2SpecBlockMaskDesc, node: u32) ?u32 {
    if (node == 0 or node >= mask.m_tokens or node >= MAX_BLOCK_M) return null;
    const anc_mask = mask.intra_mask[node] & ((@as(u64, 1) << @intCast(node)) - 1);
    if (anc_mask == 0) return null;
    return 63 - @clz(anc_mask);
}

pub fn treeNextChild(mask: *const abi.Hix2SpecBlockMaskDesc, parent: u32, start_c: u32) ?u32 {
    var c: u32 = start_c;
    while (c < mask.m_tokens) : (c += 1) {
        if (treeParentOf(mask, c)) |p| {
            if (p == parent) return c;
        }
    }
    return null;
}

pub const VerifyDescOptions = struct {
    target_logits_va: u64,
    draft_logits_va: u64 = 0,
    draft_tokens_va: u64 = 0,
    draft_cand_ids_va: u64 = 0,
    block_mask_va: u64 = 0,
    out_decision_va: u64,
    seed: u64 = 0,
    vocab_size: u32,
    draft_vocab_size: u32 = 0,
    active_k: u32,
    max_k: u32,
    anchor_tok: u32 = 0,
    base_bank: u32 = 0,
    num_banks: u32 = 0,
    flags: u32 = 0,
    top_k: u32 = 0,
    mask_token_id: u32 = abi.HIX2_SPEC_MASK_TOKEN_NONE,
    softcap: f32 = 0.0,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
};

pub fn buildVerifyDesc(opts: VerifyDescOptions) !abi.Hix2SpecVerifyDesc {
    if (opts.vocab_size == 0) return error.InvalidVocabSize;
    if (opts.max_k > MAX_K or opts.active_k > opts.max_k) return error.InvalidDraftDepth;
    if (opts.target_logits_va == 0 or opts.out_decision_va == 0) return error.NullBufferVa;
    if ((opts.out_decision_va & 15) != 0) return error.UnalignedDecisionBuffer;
    if (opts.active_k > 0 and opts.draft_tokens_va == 0) return error.NullBufferVa;
    if ((opts.flags & abi.HIX2_SPEC_FLAG_DRAFT_SPARSE) != 0) {
        if (opts.draft_vocab_size == 0 or opts.draft_vocab_size > MAX_SPARSE_CAND or opts.draft_cand_ids_va == 0) {
            return error.InvalidSparseConfig;
        }
    }
    if ((opts.flags & abi.HIX2_SPEC_FLAG_DRAFT_HOT_IDS) != 0 and
        (opts.flags & abi.HIX2_SPEC_FLAG_DRAFT_SPARSE) == 0)
    {
        if (opts.draft_vocab_size == 0 or opts.draft_cand_ids_va == 0) {
            return error.InvalidHotIdsConfig;
        }
    }
    return .{
        .target_logits_va = opts.target_logits_va,
        .draft_logits_va = opts.draft_logits_va,
        .draft_tokens_va = opts.draft_tokens_va,
        .draft_cand_ids_va = opts.draft_cand_ids_va,
        .block_mask_va = opts.block_mask_va,
        .out_decision_va = opts.out_decision_va,
        .seed = opts.seed,
        .vocab_size = opts.vocab_size,
        .draft_vocab_size = if (opts.draft_vocab_size != 0) opts.draft_vocab_size else opts.vocab_size,
        .active_k = opts.active_k,
        .max_k = opts.max_k,
        .anchor_tok = opts.anchor_tok,
        .base_bank = opts.base_bank,
        .num_banks = opts.num_banks,
        .flags = opts.flags,
        .top_k = opts.top_k,
        .mask_token_id = opts.mask_token_id,
        .softcap = opts.softcap,
        .temperature = opts.temperature,
        .top_p = opts.top_p,
        .pad = 0,
    };
}

/// CPU greedy mirror matching `hix2_kir_spec_verify_greedy` (linear chain or causal tree).
pub fn verifyGreedyCpu(
    draft_tokens: []const u32,
    target_logits_rows: []const f32,
    vocab_size: usize,
    active_k: u32,
    block_mask: ?*const abi.Hix2SpecBlockMaskDesc,
    base_bank: u32,
    num_banks: u32,
    write_bank: bool,
) abi.Hix2SpecVerifyDecision {
    const tree_mode = (block_mask != null) and
        ((block_mask.?.mode_flags & abi.HIX2_SPEC_MASK_FLAG_TREE) != 0);
    const bank_by_node = tree_mode and
        ((block_mask.?.mode_flags & abi.HIX2_SPEC_MASK_FLAG_BANK_NODE) != 0);
    const m_tokens: u32 = if (tree_mode) block_mask.?.m_tokens else (active_k + 1);

    if (vocab_size == 0 or active_k > MAX_K or m_tokens == 0 or m_tokens > MAX_BLOCK_M or
        target_logits_rows.len < @as(usize, m_tokens) * vocab_size or
        (active_k > 0 and draft_tokens.len < m_tokens - 1))
    {
        return .{
            .n_accepted = 0,
            .bonus_or_fix_tok = 0,
            .commit_bank_idx = if (write_bank) computeCommitBank(base_bank, num_banks, 0, 0, false) else 0,
            .flags = packDecisionFlags(abi.HIX2_SPEC_DEC_INVALID_INPUT, 0, active_k),
        };
    }

    var cur: u32 = 0;
    var n_acc: u32 = 0;
    var out_tok: u32 = 0;
    while (true) {
        const row = target_logits_rows[@as(usize, cur) * vocab_size ..][0..vocab_size];
        const pred = spec.argmaxF32(row);
        var matched_child: ?u32 = null;
        if (n_acc < active_k) {
            if (tree_mode) {
                var c: u32 = cur + 1;
                while (treeNextChild(block_mask.?, cur, c)) |nc| {
                    if (draft_tokens[nc - 1] == pred) {
                        matched_child = nc;
                        break;
                    }
                    c = nc + 1;
                }
            } else if (cur + 1 < m_tokens and draft_tokens[cur] == pred) {
                matched_child = cur + 1;
            }
        }
        if (matched_child) |mc| {
            cur = mc;
            n_acc += 1;
        } else {
            out_tok = pred;
            break;
        }
    }

    var status: u32 = abi.HIX2_SPEC_DEC_OK;
    if (tree_mode) status |= abi.HIX2_SPEC_DEC_TREE_MODE;
    if (n_acc == active_k) status |= abi.HIX2_SPEC_DEC_ALL_ACCEPTED;
    return .{
        .n_accepted = n_acc,
        .bonus_or_fix_tok = out_tok,
        .commit_bank_idx = if (write_bank) computeCommitBank(base_bank, num_banks, n_acc, cur, bank_by_node) else 0,
        .flags = packDecisionFlags(status, cur, active_k),
    };
}

/// Per-slot descriptor for a ragged speculative verification batch (`c = 2..16+`).
/// Each slot owns a disjoint contiguous token/logit span `[token_offset, token_offset + span)`
/// inside the packed batch buffer where `span = draft_len + 1` (or `mask.m_tokens` in tree mode).
/// `proposal_count` tracks total drafted proposal nodes evaluated (0 defaults to `draft_len`
/// for linear chains; branching trees use `mask.m_tokens - 1`).
pub const RaggedSlotSpec = struct {
    slot_id: u32,
    token_offset: u32,
    draft_len: u32,
    pos_before: u32,
    base_bank: u32 = 0,
    num_banks: u32 = 0,
    bank_by_node: bool = false,
    kv_capacity: u32 = 0,
    proposal_count: u32 = 0,

    pub fn tokenSpan(self: RaggedSlotSpec) u32 {
        return self.draft_len + 1;
    }

    pub fn effectiveProposalCount(self: RaggedSlotSpec) u32 {
        return if (self.proposal_count > 0) self.proposal_count else self.draft_len;
    }
};

pub const RaggedSlotOutcome = struct {
    slot_id: u32,
    pos_before: u32,
    draft_len: u32,
    proposal_count: u32,
    n_accepted: u32,
    emitted_tokens: u32,
    pos_after: u32,
    kv_tail_rollback: u32,
    commit_bank_idx: u32,
    last_node_idx: u8,
    decision: abi.Hix2SpecVerifyDecision,
};

fn validateRaggedBatchWithMasks(
    slots: []const RaggedSlotSpec,
    block_masks: ?[]const ?*const abi.Hix2SpecBlockMaskDesc,
    total_tokens: usize,
) !void {
    if (block_masks) |bms| {
        if (bms.len != slots.len) return error.MaskCountMismatch;
    }
    var prev_end: usize = 0;
    for (slots, 0..) |slot, i| {
        if (slot.draft_len > MAX_K) return error.InvalidDraftDepth;
        const mask_opt = if (block_masks) |bms| bms[i] else null;
        const tree_mode = (mask_opt != null) and
            ((mask_opt.?.mode_flags & abi.HIX2_SPEC_MASK_FLAG_TREE) != 0);
        const span_u32: u32 = if (tree_mode) mask_opt.?.m_tokens else slot.tokenSpan();
        if (span_u32 == 0 or span_u32 > MAX_BLOCK_M) return error.InvalidTreeSize;
        if (tree_mode and span_u32 < slot.tokenSpan()) return error.InvalidTreeSize;
        const expected_proposals: u32 = if (tree_mode) span_u32 - 1 else slot.draft_len;
        if (slot.proposal_count != 0 and slot.proposal_count != expected_proposals) {
            return error.ProposalCountMismatch;
        }

        const start: usize = @intCast(slot.token_offset);
        if (i > 0 and start < prev_end) return error.OverlappingOrNonMonotonicSpan;
        const span_end = std.math.add(usize, start, @as(usize, span_u32)) catch
            return error.SpanOverflow;
        if (span_end > total_tokens) return error.SpanOutOfBounds;
        prev_end = span_end;

        for (slots[0..i]) |prev| {
            if (prev.slot_id == slot.slot_id) return error.DuplicateSlotId;
        }

        const max_pos_after = std.math.add(u32, slot.pos_before, span_u32) catch
            return error.PositionOverflow;
        if (slot.kv_capacity > 0 and max_pos_after > slot.kv_capacity) {
            return error.KvCapacityExceeded;
        }
    }
}

/// Validates structural invariants of a ragged speculative verify batch before dispatch:
/// bounded draft depths, non-overflowing monotonic non-overlapping token spans,
/// unique `slot_id`s, and safe `pos_before + draft_len + 1` KV progression.
pub fn validateRaggedBatch(slots: []const RaggedSlotSpec, total_tokens: usize) !void {
    return validateRaggedBatchWithMasks(slots, null, total_tokens);
}

/// Enforces per-slot decision and KV-tail invariants after ragged verification.
pub fn validateRaggedDecisionInvariants(
    slot: RaggedSlotSpec,
    dec: abi.Hix2SpecVerifyDecision,
    pos_after: u32,
    kv_tail_rollback: u32,
    write_bank: bool,
) !void {
    if (slot.draft_len > MAX_K) return error.InvalidDraftDepth;
    const d = decodeDecision(dec);
    if (!d.ok() or d.invalidInput()) return error.InvalidDecisionStatus;
    if (d.active_k_echo != slot.draft_len) return error.ActiveKMismatch;
    if (dec.n_accepted > slot.draft_len) return error.AcceptLenOutOfBounds;
    if (d.last_node_idx > MAX_K) return error.LastNodeOutOfBounds;
    if (!d.isTreeMode() and d.last_node_idx != dec.n_accepted) return error.LastNodeMismatch;
    if (d.allAccepted() != (dec.n_accepted == slot.draft_len)) return error.AllAcceptedFlagMismatch;

    const proposal_count = slot.effectiveProposalCount();
    if (proposal_count > MAX_K) return error.InvalidTreeSize;
    if (proposal_count < slot.draft_len) return error.ProposalCountMismatch;
    if (!d.isTreeMode() and proposal_count != slot.draft_len) return error.ProposalCountMismatch;

    const max_pos = std.math.add(u32, slot.pos_before, proposal_count + 1) catch
        return error.PositionOverflow;
    const expected_pos_after = std.math.add(u32, slot.pos_before, dec.n_accepted + 1) catch
        return error.PositionOverflow;
    const expected_tail = proposal_count - dec.n_accepted;
    if (pos_after != expected_pos_after) return error.PositionAdvanceMismatch;
    if (kv_tail_rollback != expected_tail) return error.KvTailRollbackMismatch;
    const recombined = std.math.add(u32, pos_after, kv_tail_rollback) catch
        return error.PositionOverflow;
    if (recombined != max_pos) return error.PositionInvariantBroken;
    if (slot.kv_capacity > 0 and max_pos > slot.kv_capacity) return error.KvCapacityExceeded;

    if (write_bank) {
        const expected_bank = computeCommitBank(
            slot.base_bank,
            slot.num_banks,
            dec.n_accepted,
            d.last_node_idx,
            slot.bank_by_node,
        );
        if (dec.commit_bank_idx != expected_bank) return error.CommitBankMismatch;
        if (slot.num_banks > 0 and dec.commit_bank_idx >= slot.num_banks) return error.CommitBankOutOfBounds;
    } else if (dec.commit_bank_idx != 0) {
        return error.UnexpectedCommitBank;
    }
}

/// CPU greedy verifier for a heterogeneous ragged batch of concurrent slots.
/// Validates batch layout before running, executes per-slot verification over
/// disjoint logits slices, and enforces exact per-slot position/KV-tail invariants.
pub fn verifyRaggedGreedyCpu(
    slots: []const RaggedSlotSpec,
    draft_tokens_by_slot: []const []const u32,
    target_logits_packed: []const f32,
    vocab_size: usize,
    block_masks: ?[]const ?*const abi.Hix2SpecBlockMaskDesc,
    write_bank: bool,
    out_outcomes: []RaggedSlotOutcome,
) !void {
    if (vocab_size == 0) return error.InvalidVocabSize;
    if (draft_tokens_by_slot.len != slots.len) return error.DraftSlotCountMismatch;
    if (out_outcomes.len != slots.len) return error.OutcomeCountMismatch;
    if (target_logits_packed.len % vocab_size != 0) return error.UnalignedLogitsBuffer;

    const total_tokens = target_logits_packed.len / vocab_size;
    try validateRaggedBatchWithMasks(slots, block_masks, total_tokens);

    for (slots, 0..) |slot, i| {
        const mask_opt = if (block_masks) |bms| bms[i] else null;
        const tree_mode = (mask_opt != null) and
            ((mask_opt.?.mode_flags & abi.HIX2_SPEC_MASK_FLAG_TREE) != 0);
        const span: usize = if (tree_mode) @intCast(mask_opt.?.m_tokens) else @intCast(slot.tokenSpan());
        const proposal_count: u32 = if (tree_mode) mask_opt.?.m_tokens - 1 else slot.draft_len;
        const start: usize = @intCast(slot.token_offset);
        const row_logits = target_logits_packed[start * vocab_size ..][0 .. span * vocab_size];
        const bank_by_node = tree_mode and
            ((mask_opt.?.mode_flags & abi.HIX2_SPEC_MASK_FLAG_BANK_NODE) != 0);

        const dec = verifyGreedyCpu(
            draft_tokens_by_slot[i],
            row_logits,
            vocab_size,
            slot.draft_len,
            mask_opt,
            slot.base_bank,
            slot.num_banks,
            write_bank,
        );
        const d = decodeDecision(dec);
        if (!d.ok() or d.invalidInput()) return error.InvalidDecisionStatus;
        if (dec.n_accepted > slot.draft_len) return error.AcceptLenOutOfBounds;

        const emitted = dec.n_accepted + 1;
        const pos_after = std.math.add(u32, slot.pos_before, emitted) catch
            return error.PositionOverflow;
        const kv_tail_rollback = proposal_count - dec.n_accepted;

        var checked_slot = slot;
        checked_slot.bank_by_node = bank_by_node;
        checked_slot.proposal_count = proposal_count;
        try validateRaggedDecisionInvariants(checked_slot, dec, pos_after, kv_tail_rollback, write_bank);

        out_outcomes[i] = .{
            .slot_id = slot.slot_id,
            .pos_before = slot.pos_before,
            .draft_len = slot.draft_len,
            .proposal_count = proposal_count,
            .n_accepted = dec.n_accepted,
            .emitted_tokens = emitted,
            .pos_after = pos_after,
            .kv_tail_rollback = kv_tail_rollback,
            .commit_bank_idx = dec.commit_bank_idx,
            .last_node_idx = d.last_node_idx,
            .decision = dec,
        };
    }
}

fn sampleCategoricalWithU(probs: []const f64, u: f64) u32 {
    var cum: f64 = 0.0;
    for (probs, 0..) |p, i| {
        if (p > 0.0) {
            cum += p;
            if (u < cum) return @intCast(i);
        }
    }
    return @intCast(probs.len - 1);
}

fn prepareDraftProbF64(
    draft_logits_f32: []const f32,
    cand_ids: ?[]const u32,
    row_idx: usize,
    draft_v: usize,
    vocab_size: usize,
    sparse_mode: bool,
    hot_mode: bool,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id: ?u32,
    work_f32: []f32,
    out_q: []f64,
    tmp_idx: []usize,
) void {
    if (sparse_mode) {
        const cids = cand_ids.?[row_idx * draft_v ..][0..draft_v];
        const scores = draft_logits_f32[row_idx * draft_v ..][0..draft_v];
        var q_sp: [MAX_SPARSE_CAND]f64 = @splat(0.0);
        var q_idx: [MAX_SPARSE_CAND]usize = undefined;
        for (scores, 0..) |rv, j| {
            const scv: f32 = if (softcap > 0.0)
                @floatCast(std.math.tanh(@as(f64, rv) / @as(f64, softcap)) * @as(f64, softcap))
            else
                rv;
            const masked = (mask_token_id != null and cids[j] == mask_token_id.?);
            work_f32[j] = if (masked) -std.math.inf(f32) else scv;
        }
        spec.softmaxTempF64(work_f32[0..draft_v], temp, q_sp[0..draft_v]);
        spec.applyTopKTopP(q_sp[0..draft_v], top_k, top_p, q_idx[0..draft_v]);
        @memset(out_q, 0.0);
        for (cids, 0..) |cid, j| {
            if (cid < vocab_size) out_q[cid] += q_sp[j];
        }
    } else if (hot_mode) {
        const hids = cand_ids.?[0..draft_v];
        const src = draft_logits_f32[row_idx * draft_v ..][0..draft_v];
        @memset(work_f32[0..vocab_size], -1.0e30);
        for (hids, 0..) |gid, j| {
            if (gid < vocab_size) {
                work_f32[gid] = src[j];
            }
        }
        spec.prepareProbRowFromLogits(
            work_f32[0..vocab_size],
            work_f32[0..vocab_size],
            out_q,
            tmp_idx,
            softcap,
            temp,
            top_k,
            top_p,
            mask_token_id,
        );
    } else {
        spec.prepareProbRowFromLogits(
            draft_logits_f32[row_idx * vocab_size ..][0..vocab_size],
            work_f32[0..vocab_size],
            out_q,
            tmp_idx,
            softcap,
            temp,
            top_k,
            top_p,
            mask_token_id,
        );
    }
}

/// CPU `f64` oracle matching `hix2_kir_spec_verify_stochastic` (Philox-4x32-10,
/// linear chain or causal tree, dense / hot-ids / sparse draft, softcap + mask).
pub fn verifyStochasticPhiloxF64(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits_f32: []const f32,
    cand_ids: ?[]const u32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    draft_vocab_size: usize,
    active_k: u32,
    block_mask: ?*const abi.Hix2SpecBlockMaskDesc,
    sparse_mode: bool,
    hot_mode: bool,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id: ?u32,
    seed: u64,
    base_bank: u32,
    num_banks: u32,
    write_bank: bool,
) !abi.Hix2SpecVerifyDecision {
    if (temp <= 0.0 or top_k == 1) {
        return verifyGreedyCpu(
            draft_tokens,
            target_logits_f32,
            vocab_size,
            active_k,
            block_mask,
            base_bank,
            num_banks,
            write_bank,
        );
    }
    const tree_mode = (block_mask != null) and
        ((block_mask.?.mode_flags & abi.HIX2_SPEC_MASK_FLAG_TREE) != 0);
    const bank_by_node = tree_mode and
        ((block_mask.?.mode_flags & abi.HIX2_SPEC_MASK_FLAG_BANK_NODE) != 0);
    const m_tokens: u32 = if (tree_mode) block_mask.?.m_tokens else (active_k + 1);
    const stream_tag: u32 = if (tree_mode) STREAM_TAG_TREE else STREAM_TAG_LINEAR;
    const draft_v = if (draft_vocab_size != 0) draft_vocab_size else vocab_size;

    const p = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p);
    const p_rem = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p_rem);
    const q = try allocator.alloc(f64, vocab_size);
    defer allocator.free(q);
    const work = try allocator.alloc(f32, @max(vocab_size, draft_v));
    defer allocator.free(work);
    const tmp_idx = try allocator.alloc(usize, vocab_size);
    defer allocator.free(tmp_idx);

    var cur: u32 = 0;
    var n_acc: u32 = 0;
    var out_tok: u32 = 0;
    while (true) {
        spec.prepareProbRowFromLogits(
            target_logits_f32[@as(usize, cur) * vocab_size ..][0..vocab_size],
            work[0..vocab_size],
            p,
            tmp_idx,
            softcap,
            temp,
            top_k,
            top_p,
            null,
        );
        @memcpy(p_rem, p);

        var child_opt: ?u32 = null;
        if (n_acc < active_k) {
            child_opt = if (tree_mode)
                treeNextChild(block_mask.?, cur, cur + 1)
            else if (cur + 1 < m_tokens)
                cur + 1
            else
                null;
        }
        if (child_opt == null) {
            const u_samp = philoxU01F64(seed, cur, 1, stream_tag);
            out_tok = sampleCategoricalWithU(p, u_samp);
            break;
        }

        var accepted_any = false;
        var child = child_opt.?;
        while (true) {
            const d_row: usize = child - 1;
            const dt = draft_tokens[d_row];
            prepareDraftProbF64(
                draft_logits_f32,
                cand_ids,
                d_row,
                draft_v,
                vocab_size,
                sparse_mode,
                hot_mode,
                softcap,
                temp,
                top_k,
                top_p,
                mask_token_id,
                work,
                q,
                tmp_idx,
            );
            const pv = p_rem[dt];
            const qv = q[dt];
            const u_acc = philoxU01F64(seed, if (tree_mode) child else cur, 0, stream_tag);
            if (qv > 0.0 and u_acc * qv < pv) {
                cur = child;
                n_acc += 1;
                accepted_any = true;
                break;
            }

            const next_child_opt: ?u32 = if (tree_mode)
                treeNextChild(block_mask.?, cur, child + 1)
            else
                null;
            var res_sum: f64 = 0.0;
            for (0..vocab_size) |v| {
                const d = @max(0.0, p_rem[v] - q[v]);
                p_rem[v] = d;
                res_sum += d;
            }
            if (next_child_opt) |nc| {
                if (res_sum > 0.0) {
                    const inv = 1.0 / res_sum;
                    for (p_rem) |*v_ref| v_ref.* *= inv;
                }
                child = nc;
                continue;
            }
            const u_samp = philoxU01F64(seed, if (tree_mode) child else cur, 1, stream_tag);
            if (res_sum > 0.0) {
                const inv = 1.0 / res_sum;
                for (p_rem) |*v_ref| v_ref.* *= inv;
                out_tok = sampleCategoricalWithU(p_rem, u_samp);
            } else {
                out_tok = sampleCategoricalWithU(p, u_samp);
            }
            accepted_any = false;
            break;
        }
        if (!accepted_any) break;
    }

    var status: u32 = abi.HIX2_SPEC_DEC_OK | abi.HIX2_SPEC_DEC_STOCHASTIC;
    if (tree_mode) status |= abi.HIX2_SPEC_DEC_TREE_MODE;
    if (n_acc == active_k) status |= abi.HIX2_SPEC_DEC_ALL_ACCEPTED;
    return .{
        .n_accepted = n_acc,
        .bonus_or_fix_tok = out_tok,
        .commit_bank_idx = if (write_bank) computeCommitBank(base_bank, num_banks, n_acc, cur, bank_by_node) else 0,
        .flags = packDecisionFlags(status, cur, active_k),
    };
}

/// EcoSpec (D8 P2) policy for scoring speculative draft candidates by expert
/// residency under tight VRAM / MoE-offload budgets.
///
/// EcoSpec only biases draft selection/ordering. Target verification MUST still
/// run exact greedy or Philox stochastic verification against the unperturbed
/// draft probability `raw_prob` so output correctness is never altered.
pub const EcoSpecPolicy = struct {
    /// Additive boost scaled by resident-expert fraction when VRAM pressure is active.
    resident_bonus: f32 = 0.25,
    /// Penalty applied per missing (non-resident) expert when VRAM pressure is active.
    miss_penalty_per_expert: f32 = 0.35,
    /// Penalty per MiB of estimated host/NVMe fetch bytes for missing experts.
    fetch_byte_penalty_per_mib: f32 = 0.01,
    /// VRAM utilization ratio `[0.0, 1.0]` at or above which residency biasing activates.
    pressure_threshold_ratio: f32 = 0.80,
    /// Minimum raw draft probability required to receive the resident bonus.
    min_prob_for_bonus: f32 = 0.05,

    pub fn validate(self: EcoSpecPolicy) !void {
        if (!std.math.isFinite(self.resident_bonus) or self.resident_bonus < 0.0) {
            return error.InvalidEcoSpecPolicy;
        }
        if (!std.math.isFinite(self.miss_penalty_per_expert) or self.miss_penalty_per_expert < 0.0) {
            return error.InvalidEcoSpecPolicy;
        }
        if (!std.math.isFinite(self.fetch_byte_penalty_per_mib) or self.fetch_byte_penalty_per_mib < 0.0) {
            return error.InvalidEcoSpecPolicy;
        }
        if (!std.math.isFinite(self.pressure_threshold_ratio) or
            self.pressure_threshold_ratio < 0.0 or self.pressure_threshold_ratio > 1.0)
        {
            return error.InvalidEcoSpecPolicy;
        }
        if (!std.math.isFinite(self.min_prob_for_bonus) or
            self.min_prob_for_bonus < 0.0 or self.min_prob_for_bonus > 1.0)
        {
            return error.InvalidEcoSpecPolicy;
        }
    }
};

pub const EcoSpecDraftCandidate = struct {
    token_id: u32,
    draft_prob: f32,
    experts_required: u16,
    experts_resident: u16,
    est_fetch_bytes: u64 = 0,
};

pub const EcoSpecDraftScore = struct {
    token_id: u32,
    raw_prob: f32,
    adjusted_score: f32,
    resident_experts: u16,
    missing_experts: u16,
    residency_ratio: f32,
    pressure_active: bool,
    exact_verify_required: bool,
};

/// Scores a single draft candidate preferring already-resident experts under VRAM
/// pressure while preserving `raw_prob` and flagging `exact_verify_required = true`.
/// Zero-allocation, pure, deterministic.
pub fn scoreResidentDraft(
    policy: EcoSpecPolicy,
    candidate: EcoSpecDraftCandidate,
    vram_used_ratio: f32,
) !EcoSpecDraftScore {
    try policy.validate();
    if (!std.math.isFinite(vram_used_ratio) or vram_used_ratio < 0.0 or vram_used_ratio > 1.0) {
        return error.InvalidVramRatio;
    }
    if (!std.math.isFinite(candidate.draft_prob) or candidate.draft_prob < 0.0 or candidate.draft_prob > 1.0) {
        return error.InvalidDraftProb;
    }
    if (candidate.experts_resident > candidate.experts_required) {
        return error.InvalidExpertCounts;
    }

    const missing: u16 = candidate.experts_required - candidate.experts_resident;
    const residency_ratio: f32 = if (candidate.experts_required == 0)
        1.0
    else
        @as(f32, @floatFromInt(candidate.experts_resident)) / @as(f32, @floatFromInt(candidate.experts_required));
    const pressure_active = vram_used_ratio >= policy.pressure_threshold_ratio;

    var adjusted_score: f32 = candidate.draft_prob;
    if (pressure_active) {
        const pressure_scale: f32 = if (policy.pressure_threshold_ratio >= 1.0)
            1.0
        else
            @min(1.0, 0.5 + 0.5 * ((vram_used_ratio - policy.pressure_threshold_ratio) / (1.0 - policy.pressure_threshold_ratio)));
        const bonus: f32 = if (candidate.draft_prob >= policy.min_prob_for_bonus)
            policy.resident_bonus * residency_ratio * pressure_scale
        else
            0.0;
        const miss_pen: f32 = policy.miss_penalty_per_expert * @as(f32, @floatFromInt(missing)) * pressure_scale;
        const fetch_mib: f32 = @as(f32, @floatFromInt(candidate.est_fetch_bytes)) / (1024.0 * 1024.0);
        const fetch_pen: f32 = if (missing > 0)
            policy.fetch_byte_penalty_per_mib * fetch_mib * pressure_scale
        else
            0.0;
        adjusted_score = candidate.draft_prob + bonus - miss_pen - fetch_pen;
    }

    return .{
        .token_id = candidate.token_id,
        .raw_prob = candidate.draft_prob,
        .adjusted_score = adjusted_score,
        .resident_experts = candidate.experts_resident,
        .missing_experts = missing,
        .residency_ratio = residency_ratio,
        .pressure_active = pressure_active,
        .exact_verify_required = true,
    };
}

/// Scores and deterministically ranks `candidates` into caller-provided buffers
/// (descending `adjusted_score`, tie-breaking by higher `raw_prob`, then smaller `token_id`).
/// Zero-allocation hot-path helper.
pub fn rankResidentDrafts(
    policy: EcoSpecPolicy,
    candidates: []const EcoSpecDraftCandidate,
    vram_used_ratio: f32,
    out_scores: []EcoSpecDraftScore,
    out_order: []usize,
) !usize {
    if (out_scores.len < candidates.len or out_order.len < candidates.len) {
        return error.OutputBufferTooSmall;
    }
    try policy.validate();
    for (candidates, 0..) |cand, i| {
        out_scores[i] = try scoreResidentDraft(policy, cand, vram_used_ratio);
        out_order[i] = i;
    }
    // Insertion sort: zero-alloc, stable, optimal for small draft widths (K <= 63).
    for (1..candidates.len) |i| {
        const key_idx = out_order[i];
        const key = out_scores[key_idx];
        var j = i;
        while (j > 0) {
            const prev = out_scores[out_order[j - 1]];
            const better = (key.adjusted_score > prev.adjusted_score) or
                (key.adjusted_score == prev.adjusted_score and key.raw_prob > prev.raw_prob) or
                (key.adjusted_score == prev.adjusted_score and key.raw_prob == prev.raw_prob and key.token_id < prev.token_id);
            if (!better) break;
            out_order[j] = out_order[j - 1];
            j -= 1;
        }
        out_order[j] = key_idx;
    }
    return candidates.len;
}

/// Enforces that an EcoSpec-scored candidate preserved exact verification metadata
/// and completed exact target verification without fallback corruption.
pub fn validateEcoSpecExactVerify(
    score: EcoSpecDraftScore,
    expected_raw_prob: f32,
    decision: abi.Hix2SpecVerifyDecision,
) !void {
    if (!score.exact_verify_required) return error.ExactVerifyRequired;
    if (!std.math.isFinite(expected_raw_prob) or score.raw_prob != expected_raw_prob) {
        return error.DraftProbMutated;
    }
    const d = decodeDecision(decision);
    if (!d.ok() or d.invalidInput()) return error.InvalidDecisionStatus;
}

test "verify_core ABI sizes, offsets, and Philox-4x32-10 KAT determinism" {
    // Official Random123 Philox-4x32-10 known-answer vector for counter=0, key=0.
    const z = philox4x32_10(.{ 0, 0, 0, 0 }, .{ 0, 0 });
    try std.testing.expectEqual(@as(u32, 0x6627e8d5), z[0]);
    try std.testing.expectEqual(@as(u32, 0xe169c58d), z[1]);
    try std.testing.expectEqual(@as(u32, 0xbc57ac4c), z[2]);
    try std.testing.expectEqual(@as(u32, 0x9b00dbd8), z[3]);

    // Determinism and exact [0, 1) range.
    const draw0 = philoxU01F32(0x1234_5678_9abc_def0, 3, 0, STREAM_TAG_LINEAR);
    const draw1 = philoxU01F32(0x1234_5678_9abc_def0, 3, 0, STREAM_TAG_LINEAR);
    const draw2 = philoxU01F32(0x1234_5678_9abc_def0, 3, 1, STREAM_TAG_LINEAR);
    try std.testing.expectEqual(draw0, draw1);
    try std.testing.expect(draw0 != draw2);
    try std.testing.expect(draw0 >= 0.0 and draw0 < 1.0);
    try std.testing.expect(draw2 >= 0.0 and draw2 < 1.0);
    try std.testing.expectEqual(@as(f64, draw0), philoxU01F64(0x1234_5678_9abc_def0, 3, 0, STREAM_TAG_LINEAR));

    // VerifyDescBuilder alignment & validation guards.
    const desc = try buildVerifyDesc(.{
        .target_logits_va = 0x1000,
        .draft_logits_va = 0x2000,
        .draft_tokens_va = 0x3000,
        .out_decision_va = 0x4000,
        .seed = 99,
        .vocab_size = 32000,
        .active_k = 3,
        .max_k = 7,
        .base_bank = 2,
        .num_banks = 4,
        .flags = abi.HIX2_SPEC_FLAG_WRITE_BANK_IDX,
    });
    try std.testing.expectEqual(@as(u32, 32000), desc.draft_vocab_size);
    try std.testing.expectError(error.UnalignedDecisionBuffer, buildVerifyDesc(.{
        .target_logits_va = 0x1000,
        .out_decision_va = 0x4004,
        .vocab_size = 16,
        .active_k = 0,
        .max_k = 4,
    }));
}

test "verify_core greedy parity vs spec.zig oracle and causal tree masks" {
    const V: usize = 6;
    const draft_toks = [_]u32{ 2, 4, 1 };
    const target_rows = [_]f32{
        -1.0, 0.0, 5.0, 1.0, 2.0, -3.0, // argmax 2 (accept)
        0.0, 1.0, 2.0, 0.5, 9.0, -1.0, // argmax 4 (accept)
        0.0, 2.0, 1.0, 8.0, 0.0, 0.0, // argmax 3 != 1 (fix=3)
        0.0, 0.0, 0.0, 0.0, 0.0, 7.0,
    };
    const oracle = spec.verifyGreedy(&draft_toks, &target_rows, V);
    const dec_raw = verifyGreedyCpu(&draft_toks, &target_rows, V, 3, null, 2, 4, true);
    const dec = decodeDecision(dec_raw);
    try std.testing.expect(dec.ok());
    try std.testing.expect(!dec.allAccepted());
    try std.testing.expectEqual(@as(u32, @intCast(oracle.n_accepted)), dec.n_accepted);
    try std.testing.expectEqual(oracle.bonus_or_fix_tok, dec.bonus_or_fix_tok);
    try std.testing.expectEqual(@as(u32, 0), dec.commit_bank_idx); // (2 + 2) % 4 = 0
    try std.testing.expectEqual(@as(u8, 2), dec.last_node_idx);
    try std.testing.expectEqual(@as(u8, 3), dec.active_k_echo);

    // Causal tree: root=0 -> children {1(tok=2), 2(tok=5)}; 1 -> {3(tok=4)}; 2 -> {4(tok=3)}.
    const parents = [_]u32{ 0, 0, 0, 1, 2 };
    const mask = try buildTreeBlockMask(&parents, true);
    try std.testing.expectEqual(@as(?u32, 0), treeParentOf(&mask, 1));
    try std.testing.expectEqual(@as(?u32, 0), treeParentOf(&mask, 2));
    try std.testing.expectEqual(@as(?u32, 1), treeParentOf(&mask, 3));
    try std.testing.expectEqual(@as(?u32, 2), treeParentOf(&mask, 4));
    try std.testing.expectError(error.InvalidTreeParentOrder, buildTreeBlockMask(&[_]u32{ 0, 2, 1 }, false));

    const tree_draft = [_]u32{ 2, 5, 4, 3 };
    const tree_logits = [_]f32{
        0, 0, 0, 0, 0, 8, // root picks 5 -> matches child node 2!
        0, 0, 0, 0, 0, 0, // node 1 unused
        0, 0, 0, 9, 0, 0, // node 2 picks 3 -> matches child node 4!
        0, 0, 0, 0, 0, 0, // node 3 unused
        0, 7, 0, 0, 0, 0, // node 4 bonus = 1
    };
    const tdec = decodeDecision(verifyGreedyCpu(&tree_draft, &tree_logits, V, 2, &mask, 1, 8, true));
    try std.testing.expect(tdec.ok());
    try std.testing.expect(tdec.isTreeMode());
    try std.testing.expect(tdec.allAccepted());
    try std.testing.expectEqual(@as(u32, 2), tdec.n_accepted);
    try std.testing.expectEqual(@as(u32, 1), tdec.bonus_or_fix_tok);
    try std.testing.expectEqual(@as(u8, 4), tdec.last_node_idx);
    try std.testing.expectEqual(@as(u32, 5), tdec.commit_bank_idx); // bank_by_node: (1 + 4) % 8
}

test "verify_core stochastic Philox f64 oracle preserves target distribution across linear, sparse, and tree modes" {
    const V: usize = 4;
    const target_rows = [_]f32{
        1.2,  0.3, -0.4, -0.9,
        -0.3, 0.9, 0.2,  -1.1,
    };
    const draft_row = [_]f32{ 0.1, 1.4, -0.2, -1.0 };
    var p_exact: [V]f64 = undefined;
    var q_exact: [V]f64 = undefined;
    spec.softmaxTempF64(target_rows[0..V], 1.0, &p_exact);
    spec.softmaxTempF64(&draft_row, 1.0, &q_exact);

    var rng: u64 = 0xCAFE_BABE_1234_5678;
    const N: usize = 12_000;
    var lin_counts: [V]usize = @splat(0);
    for (0..N) |step| {
        const dt = spec.sampleCategorical(&q_exact, &rng);
        const dec = try verifyStochasticPhiloxF64(
            std.testing.allocator,
            &[_]u32{dt},
            &draft_row,
            null,
            &target_rows,
            V,
            V,
            1,
            null,
            false,
            false,
            0.0,
            1.0,
            0,
            1.0,
            null,
            0x9E37_79B9_0000_0000 +% step,
            0,
            4,
            true,
        );
        const tok = if (dec.n_accepted >= 1) dt else dec.bonus_or_fix_tok;
        lin_counts[tok] += 1;
    }
    var tvd_lin: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(lin_counts[v])) / @as(f64, @floatFromInt(N));
        tvd_lin += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(tvd_lin < 0.015);

    // Verify sparse draft with softcap + mask_token_id against spec.zig oracle semantics.
    const cand_ids = [_]u32{ 1, 0, 2 };
    const sp_scores = [_]f32{ 1.4, 0.1, -0.2 };
    var q_sp: [3]f64 = undefined;
    spec.softmaxTempF64(&sp_scores, 1.0, &q_sp);
    var sp_counts: [V]usize = @splat(0);
    for (0..N) |step| {
        const dt = cand_ids[spec.sampleCategorical(&q_sp, &rng)];
        const dec = try verifyStochasticPhiloxF64(
            std.testing.allocator,
            &[_]u32{dt},
            &sp_scores,
            &cand_ids,
            &target_rows,
            V,
            3,
            1,
            null,
            true,
            false,
            0.0,
            1.0,
            0,
            1.0,
            null,
            0xABCD_0000_0000_0000 +% step,
            0,
            4,
            true,
        );
        const tok = if (dec.n_accepted >= 1) dt else dec.bonus_or_fix_tok;
        sp_counts[tok] += 1;
    }
    var tvd_sp: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(sp_counts[v])) / @as(f64, @floatFromInt(N));
        tvd_sp += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(tvd_sp < 0.015);

    // Verify 2-sibling causal tree preserves exact target distribution at root.
    const parents = [_]u32{ 0, 0, 0 };
    const tree_mask = try buildTreeBlockMask(&parents, true);
    var tree_target: [3 * V]f32 = undefined;
    @memcpy(tree_target[0..V], target_rows[0..V]);
    @memcpy(tree_target[V .. 2 * V], target_rows[V .. 2 * V]);
    @memcpy(tree_target[2 * V .. 3 * V], target_rows[V .. 2 * V]);
    var tree_draft_logits: [2 * V]f32 = undefined;
    @memcpy(tree_draft_logits[0..V], &draft_row);
    @memcpy(tree_draft_logits[V .. 2 * V], &draft_row);

    var tree_counts: [V]usize = @splat(0);
    for (0..N) |step| {
        const d0 = spec.sampleCategorical(&q_exact, &rng);
        const d1 = spec.sampleCategorical(&q_exact, &rng);
        const d_toks = [_]u32{ d0, d1 };
        const dec_raw = try verifyStochasticPhiloxF64(
            std.testing.allocator,
            &d_toks,
            &tree_draft_logits,
            null,
            &tree_target,
            V,
            V,
            1,
            &tree_mask,
            false,
            false,
            0.0,
            1.0,
            0,
            1.0,
            null,
            0x7777_0000_0000_0000 +% step,
            0,
            4,
            true,
        );
        const d = decodeDecision(dec_raw);
        const tok = if (d.n_accepted >= 1) d_toks[d.last_node_idx - 1] else d.bonus_or_fix_tok;
        tree_counts[tok] += 1;
    }
    var tvd_tree: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(tree_counts[v])) / @as(f64, @floatFromInt(N));
        tvd_tree += 0.5 * @abs(emp - p_exact[v]);
    }
    // Two independent sibling proposals from q under normalized residual rejection preserve exact p.
    try std.testing.expect(tvd_tree < 0.015);

    // Regression: 3-sibling tree with distinct proposal distributions requires iterative
    // residual normalization (unnormalized subtraction collapses residual mass to 0).
    const p3 = [_]f64{ 0.6, 0.3, 0.1 };
    const q3_0 = [_]f64{ 0.9, 0.05, 0.05 };
    const q3_1 = [_]f64{ 0.05, 0.8, 0.15 };
    const q3_2 = [_]f64{ 0.1, 0.1, 0.8 };
    const p3_logits = [_]f32{
        @floatCast(@log(p3[0])), @floatCast(@log(p3[1])), @floatCast(@log(p3[2])),
        0,                       0,                       0,
        0,                       0,                       0,
        0,                       0,                       0,
    };
    const q3_logits = [_]f32{
        @floatCast(@log(q3_0[0])), @floatCast(@log(q3_0[1])), @floatCast(@log(q3_0[2])),
        @floatCast(@log(q3_1[0])), @floatCast(@log(q3_1[1])), @floatCast(@log(q3_1[2])),
        @floatCast(@log(q3_2[0])), @floatCast(@log(q3_2[1])), @floatCast(@log(q3_2[2])),
    };
    const parents3 = [_]u32{ 0, 0, 0, 0 };
    const tree_mask3 = try buildTreeBlockMask(&parents3, true);
    var tree3_counts: [3]usize = @splat(0);
    for (0..N) |step| {
        const d_toks3 = [_]u32{
            spec.sampleCategorical(&q3_0, &rng),
            spec.sampleCategorical(&q3_1, &rng),
            spec.sampleCategorical(&q3_2, &rng),
        };
        const dec_raw = try verifyStochasticPhiloxF64(
            std.testing.allocator,
            &d_toks3,
            &q3_logits,
            null,
            &p3_logits,
            3,
            3,
            1,
            &tree_mask3,
            false,
            false,
            0.0,
            1.0,
            0,
            1.0,
            null,
            0x8888_0000_0000_0000 +% step,
            0,
            4,
            true,
        );
        const d = decodeDecision(dec_raw);
        const tok = if (d.n_accepted >= 1) d_toks3[d.last_node_idx - 1] else d.bonus_or_fix_tok;
        tree3_counts[tok] += 1;
    }
    var tvd_tree3: f64 = 0.0;
    for (0..3) |v| {
        const emp = @as(f64, @floatFromInt(tree3_counts[v])) / @as(f64, @floatFromInt(N));
        tvd_tree3 += 0.5 * @abs(emp - p3[v]);
    }
    try std.testing.expect(tvd_tree3 < 0.015);
}

fn nextXorshift64(state: *u64) u64 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state.* = x;
    return x;
}

test "verify_core ragged-batch invariants reject invalid spans, overflows, and mismatches" {
    // Reject overlapping/non-monotonic spans.
    const overlap_slots = [_]RaggedSlotSpec{
        .{ .slot_id = 0, .token_offset = 0, .draft_len = 3, .pos_before = 10 },
        .{ .slot_id = 1, .token_offset = 3, .draft_len = 2, .pos_before = 20 },
    };
    try std.testing.expectError(error.OverlappingOrNonMonotonicSpan, validateRaggedBatch(&overlap_slots, 16));

    // Reject duplicate slot_id.
    const dup_slots = [_]RaggedSlotSpec{
        .{ .slot_id = 7, .token_offset = 0, .draft_len = 1, .pos_before = 5 },
        .{ .slot_id = 7, .token_offset = 2, .draft_len = 1, .pos_before = 6 },
    };
    try std.testing.expectError(error.DuplicateSlotId, validateRaggedBatch(&dup_slots, 16));

    // Reject token_offset overflow.
    const ovf_span = [_]RaggedSlotSpec{
        .{ .slot_id = 0, .token_offset = std.math.maxInt(u32), .draft_len = 2, .pos_before = 0 },
    };
    try std.testing.expectError(error.SpanOutOfBounds, validateRaggedBatch(&ovf_span, 16));

    // Reject pos_before overflow.
    const ovf_pos = [_]RaggedSlotSpec{
        .{ .slot_id = 0, .token_offset = 0, .draft_len = 2, .pos_before = std.math.maxInt(u32) - 1 },
    };
    try std.testing.expectError(error.PositionOverflow, validateRaggedBatch(&ovf_pos, 16));

    // Reject kv_capacity exceeded.
    const cap_slots = [_]RaggedSlotSpec{
        .{ .slot_id = 0, .token_offset = 0, .draft_len = 3, .pos_before = 10, .kv_capacity = 13 },
    };
    try std.testing.expectError(error.KvCapacityExceeded, validateRaggedBatch(&cap_slots, 16));

    // Reject decision invariant violations.
    const s = RaggedSlotSpec{
        .slot_id = 2,
        .token_offset = 0,
        .draft_len = 3,
        .pos_before = 10,
        .base_bank = 1,
        .num_banks = 4,
    };
    const bad_acc = abi.Hix2SpecVerifyDecision{
        .n_accepted = 4, // > draft_len
        .bonus_or_fix_tok = 1,
        .commit_bank_idx = 1,
        .flags = packDecisionFlags(abi.HIX2_SPEC_DEC_OK, 4, 3),
    };
    try std.testing.expectError(error.AcceptLenOutOfBounds, validateRaggedDecisionInvariants(s, bad_acc, 15, 0, true));

    const bad_k_echo = abi.Hix2SpecVerifyDecision{
        .n_accepted = 1,
        .bonus_or_fix_tok = 2,
        .commit_bank_idx = 2,
        .flags = packDecisionFlags(abi.HIX2_SPEC_DEC_OK, 1, 2), // echo 2 != 3
    };
    try std.testing.expectError(error.ActiveKMismatch, validateRaggedDecisionInvariants(s, bad_k_echo, 12, 2, true));

    const bad_tail = abi.Hix2SpecVerifyDecision{
        .n_accepted = 1,
        .bonus_or_fix_tok = 2,
        .commit_bank_idx = 2,
        .flags = packDecisionFlags(abi.HIX2_SPEC_DEC_OK, 1, 3),
    };
    try std.testing.expectError(error.KvTailRollbackMismatch, validateRaggedDecisionInvariants(s, bad_tail, 12, 1, true));
}

test "verify_core ragged-batch property fuzz across c=2..16 matches single-slot oracle" {
    const V: usize = 8;
    const MAX_C: usize = 16;
    const MAX_DRAFT_SIM: usize = 7;
    var rng: u64 = 0xD1A2_E3F4_5566_7788;

    var slots: [MAX_C]RaggedSlotSpec = undefined;
    var draft_storage: [MAX_C][MAX_DRAFT_SIM]u32 = undefined;
    var draft_slices: [MAX_C][]const u32 = undefined;
    var logits_packed: [MAX_C * (MAX_DRAFT_SIM + 1) * V]f32 = undefined;
    var outcomes: [MAX_C]RaggedSlotOutcome = undefined;
    var cur_pos: [MAX_C]u32 = undefined;
    var cur_bank: [MAX_C]u32 = undefined;

    for (2..MAX_C + 1) |c| {
        for (0..c) |i| {
            cur_pos[i] = @intCast((nextXorshift64(&rng) % 64) + 1);
            cur_bank[i] = @intCast(nextXorshift64(&rng) % 8);
        }

        for (0..48) |round| {
            @memset(&logits_packed, -5.0);
            var token_offset: u32 = 0;

            for (0..c) |i| {
                const draft_len: u32 = @intCast(nextXorshift64(&rng) % (MAX_DRAFT_SIM + 1));
                const mode_pick = nextXorshift64(&rng) % 3; // 0=zero-acc, 1=partial, 2=full-acc
                const force_acc: u32 = if (draft_len == 0)
                    0
                else switch (mode_pick) {
                    0 => 0,
                    1 => @intCast((nextXorshift64(&rng) % draft_len)),
                    else => draft_len,
                };

                for (0..draft_len) |j| {
                    const tok: u32 = @intCast(nextXorshift64(&rng) % V);
                    draft_storage[i][j] = tok;
                    const row_base = (@as(usize, token_offset) + j) * V;
                    if (j < force_acc) {
                        logits_packed[row_base + tok] = 9.0;
                    } else {
                        const wrong_tok = (tok + 1) % V;
                        logits_packed[row_base + wrong_tok] = 9.0;
                    }
                }
                // Bonus / post-draft row
                const bonus_tok: u32 = @intCast(nextXorshift64(&rng) % V);
                logits_packed[(@as(usize, token_offset) + draft_len) * V + bonus_tok] = 9.0;

                // Intentionally leave occasional gaps between spans to verify non-tight packing.
                const pad: u32 = if (round % 4 == 0) 1 else 0;
                slots[i] = .{
                    .slot_id = @intCast(round * 32 + i),
                    .token_offset = token_offset,
                    .draft_len = draft_len,
                    .pos_before = cur_pos[i],
                    .base_bank = cur_bank[i],
                    .num_banks = 8,
                    .kv_capacity = cur_pos[i] + draft_len + 1 + 16,
                };
                draft_slices[i] = draft_storage[i][0..draft_len];
                token_offset += draft_len + 1 + pad;
            }

            try verifyRaggedGreedyCpu(
                slots[0..c],
                draft_slices[0..c],
                logits_packed[0 .. @as(usize, token_offset) * V],
                V,
                null,
                true,
                outcomes[0..c],
            );

            for (0..c) |i| {
                const s = slots[i];
                const out = outcomes[i];
                const single = verifyGreedyCpu(
                    draft_slices[i],
                    logits_packed[@as(usize, s.token_offset) * V ..][0 .. @as(usize, s.tokenSpan()) * V],
                    V,
                    s.draft_len,
                    null,
                    s.base_bank,
                    s.num_banks,
                    true,
                );
                try std.testing.expectEqual(single.n_accepted, out.n_accepted);
                try std.testing.expectEqual(single.bonus_or_fix_tok, out.decision.bonus_or_fix_tok);
                try std.testing.expectEqual(single.commit_bank_idx, out.commit_bank_idx);
                try std.testing.expectEqual(single.flags, out.decision.flags);
                try std.testing.expectEqual(s.pos_before + out.n_accepted + 1, out.pos_after);
                try std.testing.expectEqual(s.draft_len - out.n_accepted, out.kv_tail_rollback);
                try std.testing.expectEqual(s.pos_before + s.draft_len + 1, out.pos_after + out.kv_tail_rollback);

                cur_pos[i] = out.pos_after;
                cur_bank[i] = out.commit_bank_idx;
            }
        }
    }
}

test "verify_core branching tree mask KV rollback accounts for all m_tokens - 1 proposals" {
    const V: usize = 6;
    // Branching tree: root=0 -> {1(tok=2), 2(tok=5)}; 1 -> {3(tok=4)}; 2 -> {4(tok=3)}.
    // Max depth (draft_len) = 2, total tokens (m_tokens) = 5, proposals = 4.
    const parents = [_]u32{ 0, 0, 0, 1, 2 };
    const tree_mask = try buildTreeBlockMask(&parents, true);
    const tree_draft = [_]u32{ 2, 5, 4, 3 };
    const lin_draft = [_]u32{ 1, 4 };

    // Packed logits: slot 0 (branching tree, 5 rows) + slot 1 (linear, 3 rows) = 8 rows.
    const packed_logits = [_]f32{
        // Slot 0: accepts path 0 -> 2 -> 4 (n_accepted = 2, last_node_idx = 4, bonus = 1).
        0, 0, 0, 0, 0, 8,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 9, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 7, 0, 0, 0, 0,
        // Slot 1: linear accepts 1, rejects 4 (fix = 0).
        0, 8, 0, 0, 0, 0,
        9, 0, 0, 0, 0, 0,
        0, 0, 6, 0, 0, 0,
    };

    const slots = [_]RaggedSlotSpec{
        .{ .slot_id = 10, .token_offset = 0, .draft_len = 2, .pos_before = 100, .base_bank = 1, .num_banks = 8, .kv_capacity = 105 },
        .{ .slot_id = 11, .token_offset = 5, .draft_len = 2, .pos_before = 50, .base_bank = 3, .num_banks = 8, .kv_capacity = 53 },
    };
    const drafts = [_][]const u32{ &tree_draft, &lin_draft };
    const masks = [_]?*const abi.Hix2SpecBlockMaskDesc{ &tree_mask, null };
    var outcomes: [2]RaggedSlotOutcome = undefined;

    try verifyRaggedGreedyCpu(&slots, &drafts, &packed_logits, V, &masks, true, &outcomes);

    // Tree slot: depth=2 accepted fully, but 2 sibling proposal nodes (1, 3) must be rolled back!
    try std.testing.expectEqual(@as(u32, 2), outcomes[0].draft_len);
    try std.testing.expectEqual(@as(u32, 4), outcomes[0].proposal_count);
    try std.testing.expectEqual(@as(u32, 2), outcomes[0].n_accepted);
    try std.testing.expectEqual(@as(u32, 103), outcomes[0].pos_after);
    try std.testing.expectEqual(@as(u32, 2), outcomes[0].kv_tail_rollback);
    try std.testing.expectEqual(@as(u32, 105), outcomes[0].pos_after + outcomes[0].kv_tail_rollback);
    try std.testing.expectEqual(@as(u8, 4), outcomes[0].last_node_idx);
    try std.testing.expectEqual(@as(u32, 5), outcomes[0].commit_bank_idx);

    // Linear slot: unaffected, proposal_count == draft_len == 2.
    try std.testing.expectEqual(@as(u32, 2), outcomes[1].proposal_count);
    try std.testing.expectEqual(@as(u32, 1), outcomes[1].n_accepted);
    try std.testing.expectEqual(@as(u32, 52), outcomes[1].pos_after);
    try std.testing.expectEqual(@as(u32, 1), outcomes[1].kv_tail_rollback);
    try std.testing.expectEqual(@as(u32, 53), outcomes[1].pos_after + outcomes[1].kv_tail_rollback);

    // All-reject tree path rolls back all 4 proposal nodes (not just draft_len = 2).
    var rej_logits = packed_logits;
    rej_logits[0..V].* = .{ 9, 0, 0, 0, 0, 0 }; // root picks 0, matches neither child (2 or 5)
    try verifyRaggedGreedyCpu(&slots, &drafts, &rej_logits, V, &masks, true, &outcomes);
    try std.testing.expectEqual(@as(u32, 0), outcomes[0].n_accepted);
    try std.testing.expectEqual(@as(u32, 101), outcomes[0].pos_after);
    try std.testing.expectEqual(@as(u32, 4), outcomes[0].kv_tail_rollback);
    try std.testing.expectEqual(@as(u32, 105), outcomes[0].pos_after + outcomes[0].kv_tail_rollback);

    // Reject kv_capacity too small for full tree footprint (pos_before + m_tokens = 105 > 104).
    const tight_slots = [_]RaggedSlotSpec{
        .{ .slot_id = 10, .token_offset = 0, .draft_len = 2, .pos_before = 100, .kv_capacity = 104 },
    };
    const tight_drafts = [_][]const u32{&tree_draft};
    const tight_masks = [_]?*const abi.Hix2SpecBlockMaskDesc{&tree_mask};
    var tight_out: [1]RaggedSlotOutcome = undefined;
    try std.testing.expectError(
        error.KvCapacityExceeded,
        verifyRaggedGreedyCpu(&tight_slots, &tight_drafts, packed_logits[0 .. 5 * V], V, &tight_masks, false, &tight_out),
    );

    // Reject depth-only rollback on accepted tree decision when proposal_count=4 is set.
    var bad_tree_slot = slots[0];
    bad_tree_slot.bank_by_node = true;
    bad_tree_slot.proposal_count = 4;
    try std.testing.expectError(
        error.KvTailRollbackMismatch,
        validateRaggedDecisionInvariants(bad_tree_slot, outcomes[0].decision, 101, 2, true),
    );

    // Reject explicit proposal_count mismatch against mask.m_tokens - 1.
    var bad_prop_slots = tight_slots;
    bad_prop_slots[0].kv_capacity = 105;
    bad_prop_slots[0].proposal_count = 2;
    try std.testing.expectError(
        error.ProposalCountMismatch,
        verifyRaggedGreedyCpu(&bad_prop_slots, &tight_drafts, packed_logits[0 .. 5 * V], V, &tight_masks, false, &tight_out),
    );
}

test "verify_core EcoSpec resident-expert scoring prefers resident drafts under pressure and preserves exact verify" {
    const policy = EcoSpecPolicy{
        .resident_bonus = 0.25,
        .miss_penalty_per_expert = 0.35,
        .fetch_byte_penalty_per_mib = 0.01,
        .pressure_threshold_ratio = 0.80,
        .min_prob_for_bonus = 0.05,
    };

    const candidates = [_]EcoSpecDraftCandidate{
        // Slightly higher probability, but 2 cold experts requiring 8 MiB fetch.
        .{ .token_id = 10, .draft_prob = 0.45, .experts_required = 4, .experts_resident = 2, .est_fetch_bytes = 8 * 1024 * 1024 },
        // Slightly lower probability, but all 4 experts are VRAM-resident.
        .{ .token_id = 20, .draft_prob = 0.38, .experts_required = 4, .experts_resident = 4, .est_fetch_bytes = 0 },
        // Very low probability resident token must NOT receive the resident bonus.
        .{ .token_id = 30, .draft_prob = 0.01, .experts_required = 4, .experts_resident = 4, .est_fetch_bytes = 0 },
    };

    var scores: [3]EcoSpecDraftScore = undefined;
    var order: [3]usize = undefined;

    // Below pressure threshold: pure draft probability order [10, 20, 30], no bias.
    try std.testing.expectEqual(@as(usize, 3), try rankResidentDrafts(policy, &candidates, 0.50, &scores, &order));
    try std.testing.expect(!scores[0].pressure_active);
    try std.testing.expectEqual(@as(u32, 10), candidates[order[0]].token_id);
    try std.testing.expectEqual(@as(u32, 20), candidates[order[1]].token_id);
    try std.testing.expectEqual(@as(u32, 30), candidates[order[2]].token_id);
    try std.testing.expectEqual(candidates[0].draft_prob, scores[0].adjusted_score);

    // At pressure threshold (0.80): pressure_scale = 0.5 -> resident draft 20 overtakes cold draft 10.
    _ = try rankResidentDrafts(policy, &candidates, 0.80, &scores, &order);
    try std.testing.expect(scores[1].pressure_active);
    try std.testing.expect(scores[1].exact_verify_required);
    try std.testing.expectEqual(@as(u32, 20), candidates[order[0]].token_id);
    try std.testing.expectEqual(@as(u16, 0), scores[1].missing_experts);
    try std.testing.expectEqual(@as(u16, 2), scores[0].missing_experts);
    // Low-prob token 30 receives no bonus under pressure.
    try std.testing.expectEqual(@as(f32, 0.01), scores[2].adjusted_score);

    // Dense (0-expert) candidate keeps residency_ratio = 1.0 cleanly.
    const dense_s = try scoreResidentDraft(policy, .{
        .token_id = 40,
        .draft_prob = 0.50,
        .experts_required = 0,
        .experts_resident = 0,
    }, 0.95);
    try std.testing.expectEqual(@as(f32, 1.0), dense_s.residency_ratio);
    try std.testing.expect(dense_s.adjusted_score > 0.50);

    // Invalid inputs rejected cleanly.
    try std.testing.expectError(error.InvalidExpertCounts, scoreResidentDraft(policy, .{
        .token_id = 1,
        .draft_prob = 0.5,
        .experts_required = 2,
        .experts_resident = 3,
    }, 0.9));
    try std.testing.expectError(error.InvalidVramRatio, scoreResidentDraft(policy, candidates[0], 1.2));
    try std.testing.expectError(error.InvalidDraftProb, scoreResidentDraft(policy, .{
        .token_id = 1,
        .draft_prob = std.math.nan(f32),
        .experts_required = 2,
        .experts_resident = 2,
    }, 0.9));
    try std.testing.expectError(error.InvalidEcoSpecPolicy, scoreResidentDraft(.{ .pressure_threshold_ratio = -0.1 }, candidates[0], 0.9));

    // Exact verification safety: even though EcoSpec reorders draft 20 ahead of 10,
    // greedy verification still returns target argmax (10) and validateEcoSpecExactVerify passes.
    const V: usize = 32;
    var target_rows: [2 * V]f32 = @splat(0.0);
    target_rows[10] = 9.0; // true target prefers token 10, rejects reordered draft 20
    const dec = verifyGreedyCpu(&[_]u32{20}, &target_rows, V, 1, null, 0, 4, true);
    try validateEcoSpecExactVerify(scores[1], candidates[1].draft_prob, dec);
    try std.testing.expectEqual(@as(u32, 0), dec.n_accepted);
    try std.testing.expectEqual(@as(u32, 10), dec.bonus_or_fix_tok);

    // Mutated raw_prob or dropped exact_verify_required flag is rejected.
    var bad_score = scores[1];
    bad_score.exact_verify_required = false;
    try std.testing.expectError(error.ExactVerifyRequired, validateEcoSpecExactVerify(bad_score, candidates[1].draft_prob, dec));
    try std.testing.expectError(error.DraftProbMutated, validateEcoSpecExactVerify(scores[1], 0.99, dec));
}
