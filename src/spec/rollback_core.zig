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
        var ranges: [MAX_ENTRIES * 2]VaRange = undefined;
        var n_ranges: usize = 0;

        for (self.slice()) |e| {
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
            if (live_r.overlaps(bank_r)) {
                if (!(allow_same and e.live_va == e.bank_base_va)) {
                    return error.LiveBankAlias;
                }
            }

            // Cross-entry non-aliasing check against previously added live and bank ranges.
            for (ranges[0..n_ranges]) |prev| {
                if (live_r.overlaps(prev) or bank_r.overlaps(prev)) {
                    return error.CrossEntryAlias;
                }
            }
            ranges[n_ranges] = live_r;
            n_ranges += 1;
            if (!live_r.overlaps(bank_r)) {
                ranges[n_ranges] = bank_r;
                n_ranges += 1;
            } else if (num_banks > 1) {
                // When ALLOW_SAME aliases bank 0 to live_va, banks 1..num_banks-1
                // must still be tracked against subsequent entries.
                ranges[n_ranges] = .{ .start = e.bank_base_va + e.bank_stride, .end = bank_end };
                n_ranges += 1;
            }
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
