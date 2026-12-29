const std = @import("std");
const abi = @import("abi");

pub const MAX_ENTRIES: usize = abi.HIX2_SPEC_MAX_ROLLBACK_DESCS;

pub const StateKind = enum(u32) {
    kv = abi.HIX2_SPEC_STATE_KV,
    gdn = abi.HIX2_SPEC_STATE_GDN,
    gdp = abi.HIX2_SPEC_STATE_GDP,
    conv = abi.HIX2_SPEC_STATE_CONV,
    ple = abi.HIX2_SPEC_STATE_PLE,
    ring = abi.HIX2_SPEC_STATE_RING,
    generic = abi.HIX2_SPEC_STATE_GENERIC,
};

pub const CopyMode = enum(u32) {
    restore = abi.HIX2_SPEC_ROLLBACK_RESTORE,
    commit = abi.HIX2_SPEC_ROLLBACK_COMMIT,
};

const VaRange = struct {
    start: u64,
    end: u64,

    fn overlaps(a: VaRange, b: VaRange) bool {
        return a.start < b.end and b.start < a.end;
    }
};

fn checkedEnd(start: u64, len: u64) !u64 {
    return std.math.add(u64, start, len) catch return error.AddressRangeOverflow;
}

const EntryRanges = struct {
    live_r: VaRange,
    bank_r: VaRange,
    allow_same: bool,
    tail_bank_r: ?VaRange,
};

fn computeEntryRanges(e: abi.Hix2SpecRollbackEntry, num_banks: u32) !EntryRanges {
    if (e.nbytes == 0) return error.ZeroByteEntry;
    if (e.live_va == 0 or e.bank_base_va == 0) return error.NullBufferVa;
    if (e.bank_stride < e.nbytes) return error.BankStrideTooSmall;

    const live_end = try checkedEnd(e.live_va, e.nbytes);
    const live_r = VaRange{ .start = e.live_va, .end = live_end };

    const span_prev = std.math.mul(u64, @as(u64, num_banks - 1), e.bank_stride) catch
        return error.AddressRangeOverflow;
    const total_bank_span = try checkedEnd(span_prev, e.nbytes);
    const bank_end = try checkedEnd(e.bank_base_va, total_bank_span);
    const bank_r = VaRange{ .start = e.bank_base_va, .end = bank_end };

    const allow_same = (e.flags & abi.HIX2_SPEC_RB_ENTRY_ALLOW_SAME) != 0;
    const overlaps = live_r.overlaps(bank_r);
    if (overlaps and !(allow_same and e.live_va == e.bank_base_va)) {
        return error.LiveBankAlias;
    }
    const tail_bank_r: ?VaRange = if (overlaps and num_banks > 1)
        .{ .start = e.bank_base_va + e.bank_stride, .end = bank_end }
    else
        null;
    return .{
        .live_r = live_r,
        .bank_r = bank_r,
        .allow_same = overlaps,
        .tail_bank_r = tail_bank_r,
    };
}

fn entryRangesOverlap(a: EntryRanges, b: EntryRanges) bool {
    const a_second = if (a.allow_same) a.tail_bank_r else a.bank_r;
    const b_second = if (b.allow_same) b.tail_bank_r else b.bank_r;
    if (a.live_r.overlaps(b.live_r)) return true;
    if (b_second) |bs| {
        if (a.live_r.overlaps(bs)) return true;
    }
    if (a_second) |as| {
        if (as.overlaps(b.live_r)) return true;
        if (b_second) |bs| {
            if (as.overlaps(bs)) return true;
        }
    }
    return false;
}

pub const RollbackPlan = struct {
    entries: [MAX_ENTRIES]abi.Hix2SpecRollbackEntry = undefined,
    len: usize = 0,

    pub fn add(
        self: *RollbackPlan,
        kind: StateKind,
        live_va: u64,
        bank_base_va: u64,
        bank_stride: u64,
        nbytes: u64,
        allow_same_va: bool,
    ) !void {
        if (self.len >= MAX_ENTRIES) return error.TooManyRollbackEntries;
        if (nbytes == 0) return error.ZeroByteEntry;
        if (live_va == 0 or bank_base_va == 0) return error.NullBufferVa;
        if (bank_stride < nbytes) return error.BankStrideTooSmall;
        self.entries[self.len] = .{
            .live_va = live_va,
            .bank_base_va = bank_base_va,
            .bank_stride = bank_stride,
            .nbytes = nbytes,
            .kind = @backingInt(kind),
            .flags = if (allow_same_va) abi.HIX2_SPEC_RB_ENTRY_ALLOW_SAME else 0,
        };
        self.len += 1;
    }

    pub fn slice(self: *const RollbackPlan) []const abi.Hix2SpecRollbackEntry {
        return self.entries[0..self.len];
    }

    /// Proves non-aliasing across all live buffers and all `[0..num_banks)` slots
    /// before constructing a graph-capturable `Hix2SpecRollbackDesc`.
    pub fn validateNoAliasing(self: *const RollbackPlan, num_banks: u32) !void {
        if (num_banks == 0) return error.InvalidBankCount;
        var parsed: [MAX_ENTRIES]EntryRanges = undefined;
        for (self.slice(), 0..) |e, i| {
            const cur = try computeEntryRanges(e, num_banks);
            for (parsed[0..i]) |prev| {
                if (entryRangesOverlap(cur, prev)) return error.CrossEntryAlias;
            }
            parsed[i] = cur;
        }
    }

    pub fn buildDesc(
        self: *const RollbackPlan,
        entries_va: u64,
        decision_va: u64,
        num_banks: u32,
        fallback_bank: u32,
        mode: CopyMode,
        active_mask: u32,
    ) !abi.Hix2SpecRollbackDesc {
        if (entries_va == 0 and self.len > 0) return error.NullBufferVa;
        if (num_banks > 0) try self.validateNoAliasing(num_banks);
        return .{
            .entries_va = entries_va,
            .decision_va = decision_va,
            .num_entries = @intCast(self.len),
            .num_banks = num_banks,
            .fallback_bank = fallback_bank,
            .mode = @backingInt(mode),
            .active_mask = active_mask,
            .pad = 0,
        };
    }
};

/// Zero-alloc proof that every slot's rollback plan is internally valid AND
/// disjoint from every other slot's live and bank VA ranges across `c = 2..16+`.
pub fn validateRaggedRollbackPlans(plans: []const RollbackPlan, num_banks: u32) !void {
    if (num_banks == 0) return error.InvalidBankCount;
    for (plans, 0..) |*plan, pi| {
        try plan.validateNoAliasing(num_banks);
        for (plan.slice()) |e_cur| {
            const cur = try computeEntryRanges(e_cur, num_banks);
            for (plans[0..pi]) |*prev_plan| {
                for (prev_plan.slice()) |e_prev| {
                    const prev = try computeEntryRanges(e_prev, num_banks);
                    if (entryRangesOverlap(cur, prev)) return error.CrossSlotAlias;
                }
            }
        }
    }
}

/// Per-slot KV-tail state for ragged speculative batch rollback & checkpoint recovery.
/// `proposal_count` tracks total drafted proposal nodes written to KV (`0` defaults to
/// `draft_len` for linear chains; branching trees set `proposal_count = m_tokens - 1`).
pub const RaggedKvSlotState = struct {
    slot_id: u32,
    kv_base_idx: usize,
    kv_capacity: usize,
    pos_before: usize,
    draft_len: u32,
    checkpoint_pos: usize = 0,
    proposal_count: u32 = 0,

    pub fn effectiveProposalCount(self: RaggedKvSlotState) u32 {
        return if (self.proposal_count > 0) self.proposal_count else self.draft_len;
    }

    pub fn peakLen(self: RaggedKvSlotState) !usize {
        return std.math.add(usize, self.pos_before, @as(usize, self.effectiveProposalCount()) + 1) catch
            return error.PositionOverflow;
    }
};

pub const RaggedKvRollbackOutcome = struct {
    slot_id: u32,
    pos_after: usize,
    proposal_count: u32,
    kv_tail_rollback: u32,
    reclaimed_from_peak: usize,
    commit_bank_idx: u32,
};

/// Proves all ragged KV slots own disjoint, in-bounds `[kv_base_idx, kv_base_idx + kv_capacity)`
/// spans, have unique `slot_id`s, and satisfy `checkpoint_pos <= pos_before` and
/// `pos_before + effectiveProposalCount() + 1 <= kv_capacity`.
pub fn validateRaggedKvLayout(slots: []const RaggedKvSlotState, pool_total_tokens: usize) !void {
    for (slots, 0..) |slot, i| {
        if (slot.kv_capacity == 0) return error.InvalidSlotCapacity;
        if (slot.draft_len > abi.HIX2_SPEC_MAX_BLOCK_M - 1) return error.InvalidDraftDepth;
        const proposal_count = slot.effectiveProposalCount();
        if (proposal_count > abi.HIX2_SPEC_MAX_BLOCK_M - 1) return error.InvalidTreeSize;
        if (proposal_count < slot.draft_len) return error.ProposalCountMismatch;
        if (slot.checkpoint_pos > slot.pos_before) return error.CheckpointAheadOfPosition;

        const slot_end = std.math.add(usize, slot.kv_base_idx, slot.kv_capacity) catch
            return error.PoolRangeOverflow;
        if (slot_end > pool_total_tokens) return error.PoolOutOfBounds;

        const peak = try slot.peakLen();
        if (peak > slot.kv_capacity) return error.KvCapacityExceeded;

        for (slots[0..i]) |prev| {
            if (prev.slot_id == slot.slot_id) return error.DuplicateSlotId;
            const prev_end = prev.kv_base_idx + prev.kv_capacity;
            if (slot.kv_base_idx < prev_end and prev.kv_base_idx < slot_end) {
                return error.KvSlotAlias;
            }
        }
    }
}

/// Computes and verifies exact KV-tail rollback counts for one ragged batch slot,
/// accounting for all `proposal_count` nodes (including sibling branches in tree mode).
pub fn computeRaggedKvRollback(
    slot: RaggedKvSlotState,
    dec: abi.Hix2SpecVerifyDecision,
) !RaggedKvRollbackOutcome {
    if (slot.draft_len > abi.HIX2_SPEC_MAX_BLOCK_M - 1) return error.InvalidDraftDepth;
    const proposal_count = slot.effectiveProposalCount();
    if (proposal_count > abi.HIX2_SPEC_MAX_BLOCK_M - 1) return error.InvalidTreeSize;
    if (proposal_count < slot.draft_len) return error.ProposalCountMismatch;
    if (slot.checkpoint_pos > slot.pos_before) return error.CheckpointAheadOfPosition;
    if ((dec.flags & abi.HIX2_SPEC_DEC_OK) == 0 or
        (dec.flags & abi.HIX2_SPEC_DEC_INVALID_INPUT) != 0)
    {
        return error.InvalidDecisionStatus;
    }
    const is_tree = (dec.flags & abi.HIX2_SPEC_DEC_TREE_MODE) != 0;
    if (!is_tree and proposal_count != slot.draft_len) return error.ProposalCountMismatch;
    const active_k_echo: u32 = (dec.flags >> abi.HIX2_SPEC_DEC_ACTIVE_K_SHIFT) & abi.HIX2_SPEC_DEC_ACTIVE_K_MASK;
    if (active_k_echo != slot.draft_len) return error.ActiveKMismatch;
    if (dec.n_accepted > slot.draft_len) return error.AcceptLenOutOfBounds;

    const peak = try slot.peakLen();
    if (peak > slot.kv_capacity) return error.KvCapacityExceeded;

    const pos_after = std.math.add(usize, slot.pos_before, @as(usize, dec.n_accepted) + 1) catch
        return error.PositionOverflow;
    const kv_tail_rollback = proposal_count - dec.n_accepted;
    const reclaimed: usize = peak - pos_after;
    if (reclaimed != @as(usize, kv_tail_rollback)) return error.KvTailRollbackMismatch;

    return .{
        .slot_id = slot.slot_id,
        .pos_after = pos_after,
        .proposal_count = proposal_count,
        .kv_tail_rollback = kv_tail_rollback,
        .reclaimed_from_peak = reclaimed,
        .commit_bank_idx = dec.commit_bank_idx,
    };
}

/// Atomically validates all slots and decisions in a ragged batch before scrubbing
/// each slot's rejected speculative KV tail `[pos_after, peak)` to `sentinel` and
/// advancing `pos_before = pos_after`, `draft_len = 0`, `proposal_count = 0`.
pub fn applyRaggedKvTailRollback(
    slots: []RaggedKvSlotState,
    decisions: []const abi.Hix2SpecVerifyDecision,
    kv_pool: []u32,
    sentinel: u32,
    out_outcomes: []RaggedKvRollbackOutcome,
) !void {
    if (decisions.len != slots.len) return error.DecisionCountMismatch;
    if (out_outcomes.len != slots.len) return error.OutcomeCountMismatch;
    try validateRaggedKvLayout(slots, kv_pool.len);

    // Phase 1: validate every slot/decision before mutating any state.
    for (slots, 0..) |slot, i| {
        out_outcomes[i] = try computeRaggedKvRollback(slot, decisions[i]);
    }

    // Phase 2: scrub rejected KV tails and advance committed positions.
    for (slots, 0..) |*slot, i| {
        const outcome = out_outcomes[i];
        const peak = slot.pos_before + @as(usize, outcome.proposal_count) + 1;
        const tail_start = slot.kv_base_idx + outcome.pos_after;
        const tail_end = slot.kv_base_idx + peak;
        @memset(kv_pool[tail_start..tail_end], sentinel);
        slot.pos_before = outcome.pos_after;
        slot.draft_len = 0;
        slot.proposal_count = 0;
    }
}

/// Rolls a single slot back to its saved `checkpoint_pos`, scrubbing committed
/// and any tentative speculative tail tokens to `sentinel`. Returns tokens cleared.
pub fn rollbackSlotToCheckpoint(
    slot: *RaggedKvSlotState,
    kv_pool: []u32,
    sentinel: u32,
) !usize {
    if (slot.kv_capacity == 0) return error.InvalidSlotCapacity;
    if (slot.draft_len > abi.HIX2_SPEC_MAX_BLOCK_M - 1) return error.InvalidDraftDepth;
    const proposal_count = slot.effectiveProposalCount();
    if (proposal_count > abi.HIX2_SPEC_MAX_BLOCK_M - 1) return error.InvalidTreeSize;
    if (proposal_count < slot.draft_len) return error.ProposalCountMismatch;
    if (slot.checkpoint_pos > slot.pos_before) return error.CheckpointAheadOfPosition;

    const clear_end: usize = if (proposal_count > 0)
        try slot.peakLen()
    else
        slot.pos_before;
    if (clear_end > slot.kv_capacity) return error.KvCapacityExceeded;

    const slot_end = std.math.add(usize, slot.kv_base_idx, slot.kv_capacity) catch
        return error.PoolRangeOverflow;
    if (slot_end > kv_pool.len) return error.PoolOutOfBounds;

    const start = slot.kv_base_idx + slot.checkpoint_pos;
    const end = slot.kv_base_idx + clear_end;
    @memset(kv_pool[start..end], sentinel);
    const cleared = clear_end - slot.checkpoint_pos;
    slot.pos_before = slot.checkpoint_pos;
    slot.draft_len = 0;
    slot.proposal_count = 0;
    return cleared;
}

/// Host simulation of `hix2_kir_spec_rollback_copy` over a flat byte backing buffer.
pub fn simulateRollbackCopy(
    desc: abi.Hix2SpecRollbackDesc,
    entries: []const abi.Hix2SpecRollbackEntry,
    decision_opt: ?*const abi.Hix2SpecVerifyDecision,
    mem: []u8,
    base_va: u64,
) !u32 {
    if (desc.num_entries == 0) return 0;
    var bank_idx = if (decision_opt) |d| d.commit_bank_idx else desc.fallback_bank;
    if (desc.num_banks > 0) bank_idx %= desc.num_banks;
    const is_commit = desc.mode == abi.HIX2_SPEC_ROLLBACK_COMMIT;

    var copied_entries: u32 = 0;
    for (entries[0..desc.num_entries], 0..) |e, ei| {
        if (desc.active_mask != 0 and ei < 32 and ((desc.active_mask >> @intCast(ei)) & 1) == 0) continue;
        if (e.nbytes == 0) continue;
        const bank_va = e.bank_base_va + @as(u64, bank_idx) * e.bank_stride;
        const src_va = if (is_commit) e.live_va else bank_va;
        const dst_va = if (is_commit) bank_va else e.live_va;
        if (src_va == dst_va) continue;
        const s_off: usize = @intCast(src_va - base_va);
        const d_off: usize = @intCast(dst_va - base_va);
        const len: usize = @intCast(e.nbytes);
        if (s_off + len > mem.len or d_off + len > mem.len) return error.OutOfBounds;
        @memcpy(mem[d_off .. d_off + len], mem[s_off .. s_off + len]);
        copied_entries += 1;
    }
    return copied_entries;
}

test "rollback_core validates non-aliasing across KV/GDN/GDP/conv/PLE pools" {
    var plan = RollbackPlan{};
    try plan.add(.kv, 0x1000, 0x2000, 0x400, 0x200, false);
    try plan.add(.gdn, 0x4000, 0x5000, 0x200, 0x100, false);
    try plan.add(.gdp, 0x7000, 0x8000, 0x100, 0x100, false);
    try plan.add(.conv, 0x9000, 0xA000, 0x80, 0x40, false);
    try plan.add(.ple, 0xB000, 0xC000, 0x200, 0x200, false);
    try plan.validateNoAliasing(4);

    // Reject stride < nbytes.
    var bad_stride = RollbackPlan{};
    try std.testing.expectError(error.BankStrideTooSmall, bad_stride.add(.kv, 0x1000, 0x2000, 0x80, 0x100, false));

    // Reject live overlapping bank pool.
    var bad_alias = RollbackPlan{};
    try bad_alias.add(.gdn, 0x2200, 0x2000, 0x200, 0x100, false);
    try std.testing.expectError(error.LiveBankAlias, bad_alias.validateNoAliasing(4));

    // Reject cross-entry aliasing.
    var bad_cross = RollbackPlan{};
    try bad_cross.add(.kv, 0x1000, 0x2000, 0x100, 0x100, false);
    try bad_cross.add(.conv, 0x2150, 0x5000, 0x100, 0x80, false);
    try std.testing.expectError(error.CrossEntryAlias, bad_cross.validateNoAliasing(4));

    // Reject VA overflow.
    var bad_ovf = RollbackPlan{};
    try bad_ovf.add(.kv, 0x1000, std.math.maxInt(u64) - 0x40, 0x100, 0x80, false);
    try std.testing.expectError(error.AddressRangeOverflow, bad_ovf.validateNoAliasing(4));

    // Allow explicit same-VA bank-0 alias.
    var ok_same = RollbackPlan{};
    try ok_same.add(.ring, 0x1000, 0x1000, 0x100, 0x100, true);
    try ok_same.validateNoAliasing(4);

    // Reject a later entry that aliases bank 1..3 of an ALLOW_SAME bank-0 entry.
    var bad_same_tail = RollbackPlan{};
    try bad_same_tail.add(.ring, 0x1000, 0x1000, 0x100, 0x100, true);
    try bad_same_tail.add(.kv, 0x1100, 0x4000, 0x100, 0x100, false);
    try std.testing.expectError(error.CrossEntryAlias, bad_same_tail.validateNoAliasing(4));
}

test "rollback_core simulateRollbackCopy reads commit_bank_idx from VRAM decision" {
    var mem: [2048]u8 = @splat(0);
    const base_va: u64 = 0x10000;
    var plan = RollbackPlan{};
    // Entry 0 (KV): live @ +0 (64 B), banks @ +256 stride 64 (4 banks)
    try plan.add(.kv, base_va + 0, base_va + 256, 64, 64, false);
    // Entry 1 (GDN): live @ +64 (64 B), banks @ +512 stride 64 (4 banks)
    try plan.add(.gdn, base_va + 64, base_va + 512, 64, 64, false);

    // Seed bank 2 with known sentinel bytes.
    @memset(mem[256 + 2 * 64 ..][0..64], 0xA5);
    @memset(mem[512 + 2 * 64 ..][0..64], 0x5A);

    const dec = abi.Hix2SpecVerifyDecision{
        .n_accepted = 2,
        .bonus_or_fix_tok = 99,
        .commit_bank_idx = 6, // wraps modulo 4 -> bank 2!
        .flags = abi.HIX2_SPEC_DEC_OK,
    };
    const desc_restore = try plan.buildDesc(base_va + 1024, base_va + 1536, 4, 0, .restore, 0);
    const restored = try simulateRollbackCopy(desc_restore, plan.slice(), &dec, &mem, base_va);
    try std.testing.expectEqual(@as(u32, 2), restored);
    try std.testing.expectEqual(@as(u8, 0xA5), mem[0]);
    try std.testing.expectEqual(@as(u8, 0x5A), mem[64]);

    // Modify entry 1 live, commit with active_mask=0b10 (only GDN) to fallback bank 1.
    @memset(mem[64..128], 0xCC);
    const desc_commit = try plan.buildDesc(base_va + 1024, 0, 4, 1, .commit, 0b10);
    const committed = try simulateRollbackCopy(desc_commit, plan.slice(), null, &mem, base_va);
    try std.testing.expectEqual(@as(u32, 1), committed);
    try std.testing.expectEqual(@as(u8, 0x00), mem[256 + 64]); // KV bank 1 untouched
    try std.testing.expectEqual(@as(u8, 0xCC), mem[512 + 64]); // GDN bank 1 updated
}

fn nextXorshift64(state: *u64) u64 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state.* = x;
    return x;
}

fn makeOkDecision(n_accepted: u32, bonus_or_fix_tok: u32, bank_idx: u32, active_k: u32) abi.Hix2SpecVerifyDecision {
    var flags: u32 = abi.HIX2_SPEC_DEC_OK |
        ((n_accepted & abi.HIX2_SPEC_DEC_LAST_NODE_MASK) << abi.HIX2_SPEC_DEC_LAST_NODE_SHIFT) |
        ((active_k & abi.HIX2_SPEC_DEC_ACTIVE_K_MASK) << abi.HIX2_SPEC_DEC_ACTIVE_K_SHIFT);
    if (n_accepted == active_k) flags |= abi.HIX2_SPEC_DEC_ALL_ACCEPTED;
    return .{
        .n_accepted = n_accepted,
        .bonus_or_fix_tok = bonus_or_fix_tok,
        .commit_bank_idx = bank_idx,
        .flags = flags,
    };
}

test "rollback_core validates cross-slot non-aliasing across ragged RollbackPlans" {
    var p0 = RollbackPlan{};
    try p0.add(.kv, 0x10000, 0x20000, 0x400, 0x200, false);
    var p1 = RollbackPlan{};
    try p1.add(.kv, 0x30000, 0x40000, 0x400, 0x200, false);
    var p2 = RollbackPlan{};
    try p2.add(.gdn, 0x50000, 0x60000, 0x200, 0x100, false);
    try validateRaggedRollbackPlans(&[_]RollbackPlan{ p0, p1, p2 }, 4);

    // Reject bank overlap across two distinct slots.
    var bad_slot = RollbackPlan{};
    try bad_slot.add(.kv, 0x70000, 0x20800, 0x400, 0x200, false);
    try std.testing.expectError(error.CrossSlotAlias, validateRaggedRollbackPlans(&[_]RollbackPlan{ p0, bad_slot }, 4));
}

test "rollback_core ragged KV-tail and checkpoint property fuzz matches sequential decode" {
    const SENTINEL: u32 = 0xDEAD_BEEF;
    const MAX_C: usize = 16;
    const SLOT_CAP: usize = 256;
    const MAX_DRAFT_SIM: u32 = 7;

    var kv_pool: [MAX_C * SLOT_CAP]u32 = @splat(SENTINEL);
    var seq_hist: [MAX_C][SLOT_CAP]u32 = @splat(@splat(SENTINEL));
    var next_anchor: [MAX_C]u32 = undefined;
    var slots: [MAX_C]RaggedKvSlotState = undefined;
    var decisions: [MAX_C]abi.Hix2SpecVerifyDecision = undefined;
    var outcomes: [MAX_C]RaggedKvRollbackOutcome = undefined;

    var rng: u64 = 0xBADC_0FFE_EE11_2233;

    // Negative layout checks.
    const alias_slots = [_]RaggedKvSlotState{
        .{ .slot_id = 0, .kv_base_idx = 0, .kv_capacity = 32, .pos_before = 4, .draft_len = 2 },
        .{ .slot_id = 1, .kv_base_idx = 31, .kv_capacity = 32, .pos_before = 4, .draft_len = 2 },
    };
    try std.testing.expectError(error.KvSlotAlias, validateRaggedKvLayout(&alias_slots, 128));

    const bad_ckpt = [_]RaggedKvSlotState{
        .{ .slot_id = 0, .kv_base_idx = 0, .kv_capacity = 32, .pos_before = 4, .draft_len = 2, .checkpoint_pos = 5 },
    };
    try std.testing.expectError(error.CheckpointAheadOfPosition, validateRaggedKvLayout(&bad_ckpt, 128));

    // Property fuzz over c = 2..16 concurrent slots.
    for (2..MAX_C + 1) |c| {
        @memset(&kv_pool, SENTINEL);
        for (0..c) |i| {
            slots[i] = .{
                .slot_id = @intCast(i),
                .kv_base_idx = i * SLOT_CAP,
                .kv_capacity = SLOT_CAP,
                .pos_before = 0,
                .draft_len = 0,
                .checkpoint_pos = 0,
            };
            @memset(&seq_hist[i], SENTINEL);
            next_anchor[i] = @intCast(100 + i);
        }

        for (0..40) |round| {
            // Prepare heterogeneous draft lengths and write tentative KV tokens.
            for (0..c) |i| {
                const remain = SLOT_CAP - slots[i].pos_before;
                if (remain <= MAX_DRAFT_SIM + 2) {
                    _ = try rollbackSlotToCheckpoint(&slots[i], &kv_pool, SENTINEL);
                    for (slots[i].pos_before..SLOT_CAP) |k| seq_hist[i][k] = SENTINEL;
                }
                const draft_len: u32 = @intCast(nextXorshift64(&rng) % (MAX_DRAFT_SIM + 1));
                slots[i].draft_len = draft_len;

                const pick = nextXorshift64(&rng) % 3;
                const n_acc: u32 = if (draft_len == 0)
                    0
                else switch (pick) {
                    0 => 0,
                    1 => @intCast(nextXorshift64(&rng) % draft_len),
                    else => draft_len,
                };

                // Write anchor at pos_before and drafts at pos_before + 1..pos_before + draft_len.
                const base = slots[i].kv_base_idx + slots[i].pos_before;
                kv_pool[base] = next_anchor[i];
                seq_hist[i][slots[i].pos_before] = next_anchor[i];

                for (0..draft_len) |j| {
                    const tok: u32 = @intCast(1000 + round * 100 + i * 10 + j);
                    kv_pool[base + 1 + j] = tok;
                    if (j < n_acc) {
                        seq_hist[i][slots[i].pos_before + 1 + j] = tok;
                    }
                }
                const bonus_or_fix: u32 = @intCast(5000 + round * 100 + i);
                decisions[i] = makeOkDecision(n_acc, bonus_or_fix, @intCast((round + i) % 4), draft_len);
                next_anchor[i] = bonus_or_fix;
            }

            try applyRaggedKvTailRollback(slots[0..c], decisions[0..c], &kv_pool, SENTINEL, outcomes[0..c]);

            // Occasionally save a checkpoint or roll a random slot back to its checkpoint.
            if (round % 7 == 3) {
                for (0..c) |i| {
                    if (i % 2 == 0) slots[i].checkpoint_pos = slots[i].pos_before;
                }
            }
            if (round % 11 == 5) {
                const victim = @as(usize, @intCast(nextXorshift64(&rng) % c));
                const saved = slots[victim].checkpoint_pos;
                const before = slots[victim].pos_before;
                const cleared = try rollbackSlotToCheckpoint(&slots[victim], &kv_pool, SENTINEL);
                try std.testing.expectEqual(before - saved, cleared);
                for (saved..SLOT_CAP) |k| seq_hist[victim][k] = SENTINEL;
                next_anchor[victim] = @intCast(9000 + round * 10 + victim);
            }

            // Assert exact token-by-token equivalence to sequential decode & scrubbed tails.
            for (0..c) |i| {
                const s = slots[i];
                const out = outcomes[i];
                try std.testing.expectEqual(decisions[i].commit_bank_idx, out.commit_bank_idx);
                try std.testing.expectEqual(out.kv_tail_rollback, @as(u32, @intCast(out.reclaimed_from_peak)));
                const live_kv = kv_pool[s.kv_base_idx .. s.kv_base_idx + s.pos_before];
                try std.testing.expectEqualSlices(u32, seq_hist[i][0..s.pos_before], live_kv);
                for (kv_pool[s.kv_base_idx + s.pos_before .. s.kv_base_idx + s.kv_capacity]) |v| {
                    try std.testing.expectEqual(SENTINEL, v);
                }
            }
        }
    }
}

test "rollback_core branching tree KV-tail rollback scrubs all proposal_count sibling nodes" {
    const SENTINEL: u32 = 0xDEAD_BEEF;
    var kv_pool: [32]u32 = @splat(SENTINEL);
    var outcomes: [1]RaggedKvRollbackOutcome = undefined;

    // Tree slot: pos_before = 4, max depth (draft_len) = 2, total proposals = 4 (m_tokens = 5).
    // Accepted prefix + anchor occupies [4, 7); sibling proposals occupy [7, 9).
    var slots = [_]RaggedKvSlotState{
        .{
            .slot_id = 3,
            .kv_base_idx = 0,
            .kv_capacity = 16,
            .pos_before = 4,
            .draft_len = 2,
            .checkpoint_pos = 2,
            .proposal_count = 4,
        },
    };
    for (0..4) |i| kv_pool[i] = @intCast(10 + i);
    for (4..9) |i| kv_pool[i] = @intCast(100 + i);

    var tree_dec = makeOkDecision(2, 999, 5, 2);
    tree_dec.flags |= abi.HIX2_SPEC_DEC_TREE_MODE;
    try applyRaggedKvTailRollback(&slots, &[_]abi.Hix2SpecVerifyDecision{tree_dec}, &kv_pool, SENTINEL, &outcomes);

    try std.testing.expectEqual(@as(u32, 4), outcomes[0].proposal_count);
    try std.testing.expectEqual(@as(usize, 7), outcomes[0].pos_after);
    try std.testing.expectEqual(@as(u32, 2), outcomes[0].kv_tail_rollback);
    try std.testing.expectEqual(@as(usize, 2), outcomes[0].reclaimed_from_peak);
    try std.testing.expectEqual(@as(u32, 0), slots[0].proposal_count);
    try std.testing.expectEqual(@as(u32, 0), slots[0].draft_len);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 100 + 4, 100 + 5, 100 + 6 }, kv_pool[4..7]);
    try std.testing.expectEqual(SENTINEL, kv_pool[7]);
    try std.testing.expectEqual(SENTINEL, kv_pool[8]);

    // All-reject tree decision scrubs all 4 proposal nodes.
    slots[0].pos_before = 4;
    slots[0].draft_len = 2;
    slots[0].proposal_count = 4;
    for (4..9) |i| kv_pool[i] = @intCast(200 + i);
    var rej_dec = makeOkDecision(0, 777, 1, 2);
    rej_dec.flags |= abi.HIX2_SPEC_DEC_TREE_MODE;
    try applyRaggedKvTailRollback(&slots, &[_]abi.Hix2SpecVerifyDecision{rej_dec}, &kv_pool, SENTINEL, &outcomes);
    try std.testing.expectEqual(@as(usize, 5), outcomes[0].pos_after);
    try std.testing.expectEqual(@as(u32, 4), outcomes[0].kv_tail_rollback);
    for (kv_pool[5..9]) |v| try std.testing.expectEqual(SENTINEL, v);

    // Reject linear (non-tree) decision when proposal_count != draft_len.
    const bad_lin_slot = RaggedKvSlotState{
        .slot_id = 3,
        .kv_base_idx = 0,
        .kv_capacity = 16,
        .pos_before = 4,
        .draft_len = 2,
        .proposal_count = 4,
    };
    const lin_dec = makeOkDecision(1, 55, 2, 2);
    try std.testing.expectError(error.ProposalCountMismatch, computeRaggedKvRollback(bad_lin_slot, lin_dec));

    // Reject tight kv_capacity smaller than pos_before + proposal_count + 1.
    const tight_slot = [_]RaggedKvSlotState{
        .{
            .slot_id = 3,
            .kv_base_idx = 0,
            .kv_capacity = 8, // needs 4 + 4 + 1 = 9
            .pos_before = 4,
            .draft_len = 2,
            .proposal_count = 4,
        },
    };
    try std.testing.expectError(error.KvCapacityExceeded, validateRaggedKvLayout(&tight_slot, 32));

    // Checkpoint rollback on an in-flight branching tree slot clears all proposal_count + 1 entries.
    var ckpt_slot = bad_lin_slot;
    ckpt_slot.checkpoint_pos = 2;
    for (2..9) |i| kv_pool[i] = @intCast(300 + i);
    const cleared = try rollbackSlotToCheckpoint(&ckpt_slot, &kv_pool, SENTINEL);
    try std.testing.expectEqual(@as(usize, 7), cleared); // [2, 9)
    try std.testing.expectEqual(@as(usize, 2), ckpt_slot.pos_before);
    try std.testing.expectEqual(@as(u32, 0), ckpt_slot.proposal_count);
    for (kv_pool[2..9]) |v| try std.testing.expectEqual(SENTINEL, v);
}
