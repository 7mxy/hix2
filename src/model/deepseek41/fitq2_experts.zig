//! Native FITQ2 layer sources for the packed expert pager. Each EP rank owns
//! intact experts and stages their original fused gate/up and down records.

const std = @import("std");
const util = @import("util");
const abi = @import("abi");
const model_config = @import("../../loader/model_config.zig");
const fitq = @import("../../loader/fitq_loader_common.zig");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const fitq2_projection = @import("fitq2_projection.zig");
const pager_mod = @import("../../mem/expert_pager.zig");
const weights = @import("weights.zig");

pub const StaticPlacement = struct {
    vram_slots: u32,
    vram_bytes: usize,
    ram_bytes: usize,
};

pub const CompactPlacement = struct {
    placement: StaticPlacement,
    prefix: [][]const usize,
    expert_sizes: []usize,

    pub fn deinit(self: CompactPlacement, allocator: std.mem.Allocator) void {
        allocator.free(self.prefix);
        allocator.free(self.expert_sizes);
    }

    /// Shared compact-residency math for both the loader and footprint estimator.
    /// `prefix_totals[e]` is the sum of expert `e`'s slab bytes across all layers in placement order.
    pub fn fromTotals(
        prefix_totals: []const usize,
        max_slots_bytes: usize,
        baseline: StaticPlacement,
    ) !?StaticPlacement {
        const count = prefix_totals.len;
        if (count == 0 or baseline.vram_slots >= count) return null;
        var used_bytes = max_slots_bytes;
        var prefix_len: usize = 0;
        while (prefix_len + 1 < count) : (prefix_len += 1) {
            const next_bytes = try std.math.add(usize, used_bytes, prefix_totals[prefix_len]);
            if (next_bytes > baseline.vram_bytes) break;
            used_bytes = next_bytes;
        }
        const slots = prefix_len + 1;
        if (slots <= baseline.vram_slots) return null;
        const ram_bytes = try std.math.mul(usize, count - slots, max_slots_bytes);
        return .{ .vram_slots = @intCast(slots), .vram_bytes = used_bytes, .ram_bytes = ram_bytes };
    }

    pub fn withinStaticBudget(
        allocator: std.mem.Allocator,
        plans: []const LayerPlan,
        page_sizes: []const usize,
        baseline: StaticPlacement,
    ) !?CompactPlacement {
        if (plans.len == 0 or plans.len != page_sizes.len) return error.InvalidFitq2ExpertPlacement;
        const count = plans[0].experts.len;
        if (baseline.vram_slots >= count) return null;
        const sizes = try allocator.alloc(usize, try std.math.mul(usize, plans.len, count));
        defer allocator.free(sizes);
        const totals = try allocator.alloc(usize, count);
        defer allocator.free(totals);
        @memset(totals, 0);
        var max_slots_bytes: usize = 0;
        for (plans, page_sizes, 0..) |plan, stride, li| {
            if (plan.experts.len != count) return error.InvalidFitq2ExpertPlacement;
            max_slots_bytes = try std.math.add(usize, max_slots_bytes, stride);
            for (plan.experts, sizes[li * count ..][0..count], totals) |expert, *size, *total| {
                size.* = try pager_mod.computeFitqExpertSlabBytes(expert.layout());
                if (size.* > stride) return error.InvalidFitq2ExpertPlacement;
                total.* = try std.math.add(usize, total.*, size.*);
            }
        }

        // Keep one regular slot per layer and pack the leading experts together.
        // The fixed budget already covers that regular slot on every layer.
        const placement = (try fromTotals(totals, max_slots_bytes, baseline)) orelse return null;
        const prefix_len: usize = placement.vram_slots - 1;
        const packed_sizes = try allocator.alloc(usize, try std.math.mul(usize, plans.len, prefix_len));
        errdefer allocator.free(packed_sizes);
        const prefix = try allocator.alloc([]const usize, plans.len);
        for (prefix, 0..) |*layer, li| {
            const row = packed_sizes[li * prefix_len ..][0..prefix_len];
            @memcpy(row, sizes[li * count ..][0..prefix_len]);
            layer.* = row;
        }
        return .{
            .placement = placement,
            .prefix = prefix,
            .expert_sizes = packed_sizes,
        };
    }
};

pub fn compactResidencyEnabled() bool {
    return util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_compact_residency) orelse "1");
}

pub const legacy_wide_loan_hot_experts: u32 = 8;

pub const COPYLESS_RESIDENTS_MIN_AVAIL_BYTES: u64 = 256 * 1024 * 1024 * 1024;
pub const COPYLESS_RESIDENTS_RESERVE_BYTES: u64 = 96 * 1024 * 1024 * 1024;

/// Strictly gate pinned host shadows of resident experts (`copyless-residents`)
/// on effective Linux `MemAvailable` + cgroup headroom. Auto-OFF on `<= 256 GiB`
/// or RAM-constrained hosts so OS + NVMe Engram page cache keep ample reserve.
pub fn canAutoEnableCopylessResidents(
    mem_avail_bytes: ?u64,
    resident_bytes_all_ranks: u64,
    cold_bytes_all_ranks: u64,
    reserve_bytes: u64,
) bool {
    const avail = mem_avail_bytes orelse return false;
    if (avail <= COPYLESS_RESIDENTS_MIN_AVAIL_BYTES) return false;
    const eff_reserve = @max(reserve_bytes, COPYLESS_RESIDENTS_RESERVE_BYTES);
    const needed = resident_bytes_all_ranks +| cold_bytes_all_ranks +| eff_reserve;
    return avail >= needed;
}

test "canAutoEnableCopylessResidents stays off on <=256 GiB or tight RAM hosts" {
    const gib: u64 = 1024 * 1024 * 1024;
    // Unknown availability -> off
    try std.testing.expect(!canAutoEnableCopylessResidents(null, 80 * gib, 80 * gib, 64 * gib));
    // 256 GiB host (or below) -> always off even if model is small
    try std.testing.expect(!canAutoEnableCopylessResidents(256 * gib, 60 * gib, 40 * gib, 64 * gib));
    try std.testing.expect(!canAutoEnableCopylessResidents(128 * gib, 20 * gib, 20 * gib, 32 * gib));
    // 441 GiB available (par1-cs25) with ~105 GiB resident + ~85 GiB cold + 96 GiB reserve = 286 GiB -> ok
    try std.testing.expect(canAutoEnableCopylessResidents(441 * gib, 105 * gib, 85 * gib, 64 * gib));
    // 320 GiB available with 140 GiB resident + 110 GiB cold + 96 GiB reserve = 346 GiB -> off
    try std.testing.expect(!canAutoEnableCopylessResidents(320 * gib, 140 * gib, 110 * gib, 64 * gib));
    // Saturation safety on huge inputs
    try std.testing.expect(!canAutoEnableCopylessResidents(441 * gib, std.math.maxInt(u64), 1, 0));
}

pub fn hotLoanSlots() u32 {
    const env = util.env;
    return if (env.parseBoolTrue(env.getSlice(env.Names.ds41_fitq2_wide_loan) orelse "1")) legacy_wide_loan_hot_experts else 2;
}

/// Dynamically expands `hot_slots` from `base_hot` (8) up to `HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS` (24)
/// strictly inside the available dual-bank decode budget `2 * loan_slots - stage_slots`
/// so larger prefill banks cache up to 960 hot experts/rank without overflowing LoanCache.
pub fn effectiveHotLoanSlots(loan_slots: usize, layers: usize, stage_slots: usize, base_hot: u32) u32 {
    if (layers == 0 or base_hot == 0) return 0;
    const total_slots = loan_slots *| 2;
    if (total_slots <= stage_slots) return 0;
    const max_fit: usize = (total_slots - stage_slots) / layers;
    if (max_fit < base_hot) return 0;
    if (base_hot < legacy_wide_loan_hot_experts) return base_hot;
    const capped: usize = @min(max_fit, abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS);
    return @intCast(capped);
}

test "effectiveHotLoanSlots expands 8..24 strictly within dual-bank budget" {
    try std.testing.expectEqual(@as(u32, 8), effectiveHotLoanSlots(168, 40, 16, 8));
    try std.testing.expectEqual(@as(u32, 12), effectiveHotLoanSlots(248, 40, 16, 8));
    try std.testing.expectEqual(@as(u32, 16), effectiveHotLoanSlots(328, 40, 16, 8));
    try std.testing.expectEqual(@as(u32, 24), effectiveHotLoanSlots(500, 40, 16, 8));
    try std.testing.expectEqual(@as(u32, 2), effectiveHotLoanSlots(168, 40, 16, 2));
    try std.testing.expectEqual(@as(u32, 0), effectiveHotLoanSlots(100, 40, 16, 8));
}

pub fn prefillBankSlots(cold: usize, layers: usize) usize {
    if (cold == 0 or !hotLoanEnabled() or !decodeStageEnabled() or hotLoanSlots() == 2) return cold;
    return slotsForLoan(cold, layers);
}

fn slotsForLoan(cold: usize, layers: usize) usize {
    // The two prefill banks form one contiguous scratch region during decode.
    // Preserve the existing 8-slot wide-loan budget until Phase C2 opts into wider banks.
    const slots = DecodeStage.default_single_slots + layers * legacy_wide_loan_hot_experts;
    return @max(cold, (slots + 1) / 2);
}

test "wide FITQ2 loan reserves space across both banks" {
    try std.testing.expectEqual(@as(usize, 168), slotsForLoan(60, 40));
    try std.testing.expectEqual(@as(usize, 200), slotsForLoan(200, 40));
    try std.testing.expectEqual(@as(usize, 0), prefillBankSlots(0, 40));
}

/// Packed multi-layer transient loan layout for TP=4 FITQ2 decode (`hot = 12/16/20/24`).
/// Preserves the `wide_loan=1` adaptive LoanCache budget and guarantees
/// `stage_slots + sum(hot_slots) <= 2 * slots` so `c=4` never wipes LoanCache.
pub const PackedLoan = struct {
    pub fn untouched(item: PackedLoan, bank_stride: usize, experts: usize) bool {
        if (experts != 192 or item.slots <= experts or item.slots >= 488 or
            item.stride == 0 or item.stride > bank_stride or item.offset >= item.stride or
            bank_stride > std.math.maxInt(u32) or item.base < DecodeStage.default_single_slots) return false;
        const start = @as(u64, item.offset) + @as(u64, item.base) * item.stride;
        if (!validWidth(item.hot)) return false;
        const end = start + @as(u64, item.hot) * item.stride;
        const bank = item.slots * bank_stride;
        const used = experts * bank_stride;
        return (start >= used and end <= bank) or
            (start >= bank + used and end <= 2 * bank);
    }

    slots: usize,
    stride: u32,
    offset: u32,
    base: u32,
    hot: u32 = 24,

    pub fn validWidth(n: usize) bool {
        return n == 12 or n == 16 or n == 20 or n == 24;
    }

    pub fn chooseHot(n: u32, raw: ?[]const u8) !u32 {
        if (n != 24) return n;
        const text = raw orelse return n;
        const hot = std.fmt.parseInt(u32, text, 10) catch return error.InvalidFitq2ExpertPlacement;
        if (!validWidth(hot)) return error.InvalidFitq2ExpertPlacement;
        return hot;
    }

    pub fn plan(world: u32, shards: u32, fixed: bool, pages: []const usize, cold: usize, stage: usize, hot: usize, out: []PackedLoan) !?usize {
        if (world != 4 or shards != 2 or !fixed or pages.len != 40 or !validWidth(hot) or stage != DecodeStage.default_single_slots) return null;
        if (pages.len != out.len) return error.InvalidFitq2ExpertPlacement;
        const largest = std.mem.max(usize, pages);
        if (largest > std.math.maxInt(u32)) return error.InvalidFitq2ExpertPlacement;
        var cursor = try std.math.mul(usize, stage + 1, largest);
        for (pages, out) |stride, *item| {
            if (stride == 0 or stride % 256 != 0 or cursor / stride > std.math.maxInt(u32) - hot)
                return error.InvalidFitq2ExpertPlacement;
            item.* = .{
                .stride = @intCast(stride),
                .hot = @intCast(hot),
                .offset = @intCast(cursor % stride),
                .base = @intCast(cursor / stride),
                .slots = 0,
            };
            cursor = try std.math.add(usize, cursor, try std.math.mul(usize, hot, stride));
        }
        const slots = @max(cold, try std.math.divCeil(usize, cursor, 2 * largest));
        if (slots >= (stage + hot * pages.len) / 2) return null;
        for (out) |*item| item.slots = slots;
        return slots;
    }
};

test "deepseek41 FITQ2 TP4 packed bank never overlaps transient writes or preceding layers" {
    var pages: [40]usize = undefined;
    var layout: [40]PackedLoan = undefined;
    for ([_]usize{ 8634112, 6911744, 7770880 }) |largest| {
        for (0..40) |first| {
            for (&pages, 0..) |*p, i| p.* = if (i == first or i == 19) largest else 256 * (9700 + (i * 237 + first) % 8900);
            const slots = (try PackedLoan.plan(4, 2, true, &pages, 192, 16, 24, &layout)).?;
            var cursor = 17 * largest;
            for (layout, pages) |item, stride| {
                try std.testing.expectEqual(slots, item.slots);
                try std.testing.expect(item.offset % 256 == 0 and item.offset + 16 * stride <= 17 * largest);
                try std.testing.expectEqual(cursor, item.offset + item.base * stride);
                cursor += 24 * stride;
            }
            try std.testing.expect(2 * slots * largest >= cursor and slots >= 192 and slots < 488);
            // #612 invariant: adaptive LoanCache keeps stage_slots fixed at default_single_slots.
            try std.testing.expectEqual(DecodeStage.default_single_slots, DecodeStage.selectStageSlotsWithReserved(48, slots, 40 * 24));
        }
    }
    for ([_]u32{ 1, 2, 8 }) |world| try std.testing.expect(try PackedLoan.plan(world, 2, true, &pages, 192, 16, 24, &layout) == null);
    try std.testing.expect(try PackedLoan.plan(4, 4, true, &pages, 192, 16, 24, &layout) == null);
    try std.testing.expect(try PackedLoan.plan(4, 2, false, &pages, 192, 16, 24, &layout) == null);
    try std.testing.expect(try PackedLoan.plan(4, 2, true, &pages, 192, 16, 11, &layout) == null);
    pages[0] = 0;
    try std.testing.expectError(error.InvalidFitq2ExpertPlacement, PackedLoan.plan(4, 2, true, &pages, 192, 16, 24, &layout));
}

test "DecodeStage.selectStageSlots preserves adaptive LoanCache while expanding free headroom" {
    const t = std.testing;
    // No LoanCache: c=1/2 stays at 16, c=4/DSpark expands up to max_slots (32) across both idle banks.
    try t.expectEqual(@as(u32, 16), DecodeStage.selectStageSlots(8, 44));
    try t.expectEqual(@as(u32, 16), DecodeStage.selectStageSlots(16, 44));
    try t.expectEqual(@as(u32, 12), DecodeStage.selectStageSlots(8, 12));
    try t.expectEqual(@as(u32, DecodeStage.max_slots), DecodeStage.selectStageSlots(32, 44));
    try t.expectEqual(@as(u32, DecodeStage.max_slots), DecodeStage.selectStageSlots(48, 36));
    try t.expectEqual(@as(u32, DecodeStage.max_slots), DecodeStage.selectStageSlots(48, 24));
    try t.expectEqual(@as(u32, DecodeStage.max_slots), DecodeStage.selectStageSlots(128, 50));

    // With adaptive LoanCache active (reserved > 0), keep stage_slots fixed at default_single_slots
    // so slot_base never shifts between single-token and multi-token batches without invalidating tags.
    try t.expectEqual(@as(u32, 16), DecodeStage.selectStageSlotsWithReserved(32, 168, 320));
    try t.expectEqual(@as(u32, 16), DecodeStage.selectStageSlotsWithReserved(48, 168, 320));
    try t.expectEqual(@as(u32, 16), DecodeStage.selectStageSlotsWithReserved(32, 54, 80));
    try t.expectEqual(@as(u32, 16), DecodeStage.selectStageSlotsWithReserved(8, 54, 80));
    // Tiny loan bank with LoanCache active still respects loan_slots cap.
    try t.expectEqual(@as(u32, 12), DecodeStage.selectStageSlotsWithReserved(32, 12, 80));
}

pub fn stagedTableBytes(expert_count: u32) usize {
    return 2 * @as(usize, expert_count) * @sizeOf(abi.Hix2FitqDesc) + 2 * 64;
}

pub fn staticPlacement(page_bytes: []const usize, expert_count: u32, config: ?pager_mod.MoeOffloadConfig) !StaticPlacement {
    if (expert_count == 0 or page_bytes.len == 0) return error.InvalidFitq2ExpertPlacement;
    var page_bytes_sum: usize = 0;
    for (page_bytes) |bytes| {
        if (bytes == 0) return error.InvalidFitq2ExpertPlacement;
        page_bytes_sum = try std.math.add(usize, page_bytes_sum, bytes);
    }
    return staticPlacementForLayerBytes(page_bytes.len, page_bytes_sum, expert_count, config);
}

pub fn staticPlacementForLayerBytes(layer_count: usize, page_bytes_sum: usize, expert_count: u32, config: ?pager_mod.MoeOffloadConfig) !StaticPlacement {
    if (layer_count == 0 or page_bytes_sum == 0 or expert_count == 0) return error.InvalidFitq2ExpertPlacement;
    const cfg: pager_mod.MoeOffloadConfig = config orelse .{ .vram_slots_per_layer = expert_count };
    const mib = 1024 * 1024;
    var slots: usize = expert_count;
    if (cfg.vram_slots_per_layer > 0) slots = @min(slots, cfg.vram_slots_per_layer);
    if (cfg.vram_slots_total > 0) slots = @min(slots, cfg.vram_slots_total / layer_count);
    if (cfg.vram_budget_mb > 0) slots = @min(slots, try std.math.mul(usize, cfg.vram_budget_mb, mib) / page_bytes_sum);
    if (slots == 0) return error.InsufficientFitq2ExpertVram;

    const ram_slots = expert_count - slots;
    const ram_bytes = try std.math.mul(usize, ram_slots, page_bytes_sum);
    if (cfg.ram_slots_per_layer > 0 and ram_slots > cfg.ram_slots_per_layer) return error.InsufficientFitq2ExpertRam;
    if (cfg.ram_budget_mb > 0 and ram_bytes > try std.math.mul(usize, cfg.ram_budget_mb, mib)) return error.InsufficientFitq2ExpertRam;
    return .{
        .vram_slots = @intCast(slots),
        .vram_bytes = try std.math.mul(usize, slots, page_bytes_sum),
        .ram_bytes = ram_bytes,
    };
}

test "DeepSeek FITQ2 static expert placement accounts for unequal layer sizes and both tiers" {
    const mib = 1024 * 1024;
    const pages = [_]usize{ 2 * mib, 3 * mib };
    const defaults = try staticPlacement(&pages, 96, null);
    try std.testing.expectEqual(@as(u32, 96), defaults.vram_slots);
    try std.testing.expectEqual(@as(usize, 480 * mib), defaults.vram_bytes);
    try std.testing.expectEqual(@as(usize, 0), defaults.ram_bytes);

    const constrained = try staticPlacement(&pages, 96, .{ .vram_slots_total = 63, .vram_budget_mb = 100 });
    try std.testing.expectEqual(@as(u32, 20), constrained.vram_slots);
    try std.testing.expectEqual(@as(usize, 380 * mib), constrained.ram_bytes);
    try std.testing.expectError(error.InsufficientFitq2ExpertRam, staticPlacement(&pages, 96, .{ .vram_budget_mb = 100, .ram_budget_mb = 379 }));
    try std.testing.expectError(error.InsufficientFitq2ExpertVram, staticPlacement(&pages, 96, .{ .vram_budget_mb = 4 }));
}

pub fn initStaticPager(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    q_copy: hal.QueueHandle,
    mem_kind: hal.MemKind,
    expert_count: u32,
    vram_slots: u32,
    page_bytes: []const usize,
    packed_prefix: ?[]const []const usize,
) !*pager_mod.MoeExpertPager {
    if (vram_slots == 0 or vram_slots > expert_count) return error.InvalidFitq2ExpertPlacement;
    const pager = try allocator.create(pager_mod.MoeExpertPager);
    errdefer allocator.destroy(pager);
    pager.* = try pager_mod.MoeExpertPager.initStaged(allocator, device, q_copy, page_bytes.len, expert_count, page_bytes, .{
        .dev_idx = dev_idx,
        .vram_kind = mem_kind,
        .vram_slots_per_layer = if (packed_prefix != null) 1 else vram_slots,
        .ram_slots_per_layer = expert_count - vram_slots,
        .min_slots_per_layer = 1,
        .shared_vram_slab = false,
        .non_inclusive = true,
        .fixed_resident_prefix_bytes = packed_prefix,
    });
    return pager;
}

pub const Bank = struct {
    gate_up_descs_va: u64,
    down_descs_va: u64,
    stage_gate_up_descs_va: u64 = 0,
    stage_down_descs_va: u64 = 0,
    cold_pages_va: u64 = 0,
    gate_up_sign_va: u64,
    gate_up_rot_in: u32,
    gate_up_codes: u32,
    down_codes: u32,
    n_experts_local: u32,
    ep_rank: u32,
    ep_world: u32,
    host_experts: u32,
    loan_cache_layer: u32 = 0,
    loan_hot_ids: [abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS]u32 = @splat(abi.HIX2_MOE_SKIP_EID),

    pub fn staged(self: Bank) Bank {
        var bank = self;
        bank.gate_up_descs_va = self.stage_gate_up_descs_va;
        bank.down_descs_va = self.stage_down_descs_va;
        return bank;
    }
};

fn useGroupedPrefill(value: ?[]const u8, world: usize, all_gfx1030: bool) bool {
    const mode = value orelse "auto";
    if (std.mem.eql(u8, mode, "auto")) return all_gfx1030 and (world == 2 or world == 4);
    return std.mem.eql(u8, mode, "1");
}

pub fn groupedPrefillEnabled(world: usize, all_gfx1030: bool) bool {
    const env = util.env;
    return useGroupedPrefill(env.getSlice(env.Names.ds41_fitq2_grouped_prefill), world, all_gfx1030);
}

test "DeepSeek FITQ2 grouped prefill auto requires homogeneous gfx1030 TP2 or TP4" {
    for ([_]usize{ 1, 2, 4, 8 }) |world| {
        const expected = world == 2 or world == 4;
        try std.testing.expectEqual(expected, useGroupedPrefill(null, world, true));
        try std.testing.expectEqual(expected, useGroupedPrefill("auto", world, true));
        try std.testing.expect(!useGroupedPrefill(null, world, false));
        try std.testing.expect(!useGroupedPrefill("0", world, true));
        try std.testing.expect(!useGroupedPrefill("invalid", world, true));
        try std.testing.expect(useGroupedPrefill("1", world, false));
    }
}

pub fn decodeStageEnabled() bool {
    const env = util.env;
    return env.parseBoolTrue(env.getSlice(env.Names.ds41_fitq2_decode_stage) orelse "1");
}

pub fn hotLoanEnabled() bool {
    const env = util.env;
    return env.parseBoolTrue(env.getSlice(env.Names.ds41_fitq2_hot_loan) orelse "1");
}

pub fn groupedVerifyEnabled() bool {
    const env = util.env;
    return env.parseBoolTrue(env.getSlice(env.Names.ds41_fitq2_grouped_verify) orelse "1");
}

pub fn overlapStageEnabled() bool {
    return util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_overlap_stage) orelse "1");
}

pub fn decodeStageTableBytes(experts: usize) usize {
    return experts * @sizeOf(abi.Hix2Ds41Fitq2DecodePage) + 64;
}

pub const DecodeStage = struct {
    pub const default_single_slots = 16;
    pub const max_slots = abi.HIX2_DS41_FITQ2_STAGE_MAX_SLOTS;
    pub const copy_list_words: usize = abi.HIX2_DS41_FITQ2_STAGE_PROFILE_WORDS;
    pub const max_pairs = abi.HIX2_DS41_FITQ2_STAGE_MAX_PAIRS;
    comptime {
        std.debug.assert(abi.HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX >= 1 + abi.HIX2_DS41_FITQ2_STAGE_MAX_SLOTS + abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS);
        std.debug.assert(copy_list_words > abi.HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX);
        std.debug.assert(copy_list_words >= 1 + max_slots + abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS);
    }
    const opts: hal.DispatchOpts = .{ .flush_doorbell = false };
    const LoanCache = struct {
        prepare_kernel: hal.KernelDesc,
        copy_kernel: hal.KernelDesc,
        tags_va: u64,
        tag_stride: usize,
        layers: usize,
    };

    prepare_kernel: hal.KernelDesc,
    copy_kernel: hal.KernelDesc,
    gate_up_descs_va: u64,
    down_descs_va: u64,
    copy_list_va: u64,
    loan_cache: ?LoanCache = null,

    /// Per-layer u64 stride in the loan tag/history buffer: 24 tag slots
    /// followed by one frequency-history entry per local expert.
    pub fn tagStride(experts: usize) usize {
        return abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS + experts;
    }

    pub fn scratchBytes(experts: usize, layers: usize) usize {
        const cache_bytes = if (hotLoanEnabled()) layers * tagStride(experts) * @sizeOf(u64) + 64 else 0;
        return 2 * experts * @sizeOf(abi.Hix2FitqDesc) +
            copy_list_words * @sizeOf(u32) + 3 * 64 + cache_bytes;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
        arena: *arena_mod.VramArena,
        experts: usize,
        layers: usize,
    ) !DecodeStage {
        const module = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_fitq2_decode_stage.hsaco");
        const cache: ?LoanCache = if (hotLoanEnabled()) cache: {
            const stride = tagStride(experts);
            const tags = try allocator.alloc(u64, layers * stride);
            defer allocator.free(tags);
            @memset(tags, 0);
            break :cache .{
                .prepare_kernel = try device.getKernel(module, "hix2_ds41_fitq2_decode_loan_prepare"),
                .copy_kernel = try device.getKernel(module, "hix2_ds41_fitq2_decode_loan_copy"),
                .tags_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(tags), 64)).va,
                .tag_stride = stride,
                .layers = layers,
            };
        } else null;
        return .{
            .prepare_kernel = try device.getKernel(module, "hix2_ds41_fitq2_decode_stage_prepare"),
            .copy_kernel = try device.getKernel(module, "hix2_ds41_fitq2_decode_stage_copy"),
            .gate_up_descs_va = (try arena.alloc(experts * @sizeOf(abi.Hix2FitqDesc), 64)).va,
            .down_descs_va = (try arena.alloc(experts * @sizeOf(abi.Hix2FitqDesc), 64)).va,
            .copy_list_va = (try arena.alloc(copy_list_words * @sizeOf(u32), 64)).va,
            .loan_cache = cache,
        };
    }

    /// Number of transient staging slots to use for a decode/verify batch.
    /// Small single-token batches keep the 16-slot budget so any adaptive loan
    /// cache remains intact; multi-token batches (`c=4`, DSpark verify, `m=3..16`)
    /// borrow up to `max_slots` (64) across both idle prefill banks without
    /// overflowing `reserved` adaptive LoanCache slots.
    pub fn selectStageSlots(pairs: u32, loan_slots: usize) u32 {
        return selectStageSlotsWithReserved(pairs, loan_slots, 0);
    }

    pub fn selectStageSlotsWithReserved(pairs: u32, loan_slots: usize, reserved_slots: usize) u32 {
        // When an adaptive LoanCache is active, keep the transient staging prefix fixed so
        // slot_base never shifts between single-token and multi-token batches without bumping generation.
        if (reserved_slots > 0 or pairs <= default_single_slots) return @intCast(@min(default_single_slots, loan_slots));
        return @intCast(@min(max_slots, loan_slots *| 2));
    }

    pub fn wouldClobberLoanCache(self: DecodeStage, pairs: u32, loan_slots: usize, layer: u32) bool {
        const cache = self.loan_cache orelse return false;
        if (layer >= cache.layers) return false;
        const base_hot = hotLoanSlots();
        const eff_hot = effectiveHotLoanSlots(loan_slots, cache.layers, default_single_slots, base_hot);
        const reserved = cache.layers *| (if (eff_hot > 0) eff_hot else base_hot);
        const stage_slots = selectStageSlotsWithReserved(pairs, loan_slots, reserved);
        return stage_slots +| reserved > loan_slots *| 2 and stage_slots > default_single_slots;
    }

    pub fn submit(
        self: DecodeStage,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        bank: Bank,
        loan: pager_mod.MoeExpertPager.PrefillBankLoan,
        eids_va: u64,
        pairs: u32,
    ) !Bank {
        if (bank.cold_pages_va == 0 or pairs > max_pairs) return bank;
        const base_hot = hotLoanSlots();
        const eff_hot = if (self.loan_cache) |cache|
            if (bank.loan_cache_layer < cache.layers)
                effectiveHotLoanSlots(loan.slots, cache.layers, default_single_slots, base_hot)
            else
                0
        else
            0;
        const n_hot: u32 = if (eff_hot > 0) eff_hot else base_hot;
        const reserved = if (self.loan_cache) |cache|
            if (bank.loan_cache_layer < cache.layers) cache.layers *| n_hot else 0
        else
            0;
        const args: abi.Hix2Ds41Fitq2DecodeStageArgs = .{
            .routes_va = eids_va,
            .pages_va = bank.cold_pages_va,
            .source_w13_va = bank.gate_up_descs_va,
            .source_w2_va = bank.down_descs_va,
            .staged_w13_va = self.gate_up_descs_va,
            .staged_w2_va = self.down_descs_va,
            .scratch_va = loan.va,
            .copy_list_va = self.copy_list_va,
            .experts = bank.n_experts_local,
            .pairs = pairs,
            .stage_slots = selectStageSlotsWithReserved(pairs, loan.slots, reserved),
            .slot_bytes = @intCast(loan.slot_bytes),
        };
        const use_cache = if (self.loan_cache) |cache|
            eff_hot > 0 and bank.loan_cache_layer < cache.layers and
                bank.n_experts_local <= cache.tag_stride - abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS and
                args.stage_slots + cache.layers * n_hot <= 2 * loan.slots
        else
            false;
        if (use_cache) {
            const cache = self.loan_cache.?;
            const tag_offset: u64 = @as(u64, bank.loan_cache_layer) * cache.tag_stride;
            const slot_offset: u64 = @as(u64, bank.loan_cache_layer) * n_hot;
            const cache_args: abi.Hix2Ds41Fitq2DecodeLoanArgs = .{
                .stage = args,
                .tags_va = cache.tags_va + tag_offset * @sizeOf(u64),
                .generation = loan.generation,
                .hot_ids = bank.loan_hot_ids,
                .slot_base = args.stage_slots + @as(u32, @intCast(slot_offset)),
                .hot_slots = n_hot,
            };
            try device.submitKernelEx(q, cache.prepare_kernel, .{ 1, 1, 1 }, .{ max_pairs, 1, 1 }, 0, std.mem.asBytes(&cache_args), null, opts);
            try device.submitKernelEx(q, cache.copy_kernel, .{ args.stage_slots + n_hot, 16, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cache_args), null, opts);
        } else {
            try device.submitKernelEx(q, self.prepare_kernel, .{ 1, 1, 1 }, .{ max_pairs, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
            try device.submitKernelEx(q, self.copy_kernel, .{ args.stage_slots, 16, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
        }
        var result = bank;
        result.gate_up_descs_va = self.gate_up_descs_va;
        result.down_descs_va = self.down_descs_va;
        return result;
    }
};

pub const DecodeStageOverlap = struct {
    const Fences = struct { routes_ready: hal.Signal, weights_ready: hal.Signal };

    queue: hal.QueueHandle,
    fences: []Fences,

    pub fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_idx: u32, layers: usize) !DecodeStageOverlap {
        const queue = try device.createQueue(dev_idx, .normal);
        errdefer device.destroyQueue(queue);
        const fences = try allocator.alloc(Fences, layers);
        errdefer allocator.free(fences);
        var initialized: usize = 0;
        errdefer for (fences[0..initialized]) |pair| {
            device.freeSignal(dev_idx, pair.weights_ready);
            device.freeSignal(dev_idx, pair.routes_ready);
        };
        for (fences) |*pair| {
            const routes_ready = try device.allocSignal(dev_idx);
            errdefer device.freeSignal(dev_idx, routes_ready);
            pair.* = .{ .routes_ready = routes_ready, .weights_ready = try device.allocSignal(dev_idx) };
            initialized += 1;
        }
        return .{ .queue = queue, .fences = fences };
    }

    pub fn deinit(self: DecodeStageOverlap, allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_idx: u32) void {
        device.destroyQueue(self.queue);
        for (self.fences) |pair| {
            device.freeSignal(dev_idx, pair.weights_ready);
            device.freeSignal(dev_idx, pair.routes_ready);
        }
        allocator.free(self.fences);
    }

    pub fn begin(
        self: DecodeStageOverlap,
        device: hal.DeviceHAL,
        compute_q: hal.QueueHandle,
        layer: usize,
        stage: DecodeStage,
        bank: Bank,
        loan: pager_mod.MoeExpertPager.PrefillBankLoan,
        routes_va: u64,
        pairs: u32,
    ) !Bank {
        // Per-layer signals avoid rearming a dependency while the previous layer
        // still owns its packets. The forward finishes before entering the next turn.
        const fences = &self.fences[layer];
        try device.submitBarrier(compute_q, &.{}, &fences.routes_ready);
        try device.submitBarrierEx(self.queue, &.{fences.routes_ready}, null, .{ .acquire = .system, .flush_doorbell = false });
        const staged = try stage.submit(device, self.queue, bank, loan, routes_va, pairs);
        try device.submitBarrier(self.queue, &.{}, &fences.weights_ready);
        return staged;
    }

    pub fn depend(self: DecodeStageOverlap, device: hal.DeviceHAL, compute_q: hal.QueueHandle, layer: usize) !void {
        try device.submitBarrierEx(compute_q, &.{self.fences[layer].weights_ready}, null, .{ .acquire = .system, .flush_doorbell = false });
    }
};

pub fn loadGroupedSortKernel(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    hsaco_dir: []const u8,
) !hal.KernelDesc {
    const module = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_moe.hsaco");
    return try device.getKernel(module, "hix2_qwen4_moe_sort_tiles_1cta");
}

pub const GroupedTiles = struct {
    sorted_ids_va: u64,
    cta_info_va: u64,
    num_ctas_va: u64,
    rows: u32 = 16,

    pub fn selectRows(
        pairs: u32,
        expert_count: u32,
        is_rdna2: bool,
        all_v4: bool,
        has_v4_bm32_bn64: bool,
        has_bm64: bool,
    ) u32 {
        if (expert_count == 0 or pairs <= expert_count * 2) return 16;
        if (is_rdna2 and has_v4_bm32_bn64 and all_v4 and pairs <= expert_count * 32) return 32;
        if (has_bm64 and pairs > expert_count * 12) return 64;
        return 16;
    }

    pub fn allCodesV4(codes: u32) bool {
        return codes != 0 and (codes & ~(fitq.FITQ2_V4_LO_CODE_MASK | fitq.FITQ2_V4_HI_CODE_MASK)) == 0;
    }

    pub fn allCodesHaveBm64(kernels: *const fitq.Fitq2Kernels, codes: u32) bool {
        var pending = codes;
        if (pending == 0) return false;
        while (pending != 0) {
            const code = @ctz(pending);
            pending &= pending - 1;
            const ck = kernels.forCode(code);
            if (!ck.has_bm64_bn128 and ck.gemm_a8_bm64.symbol_ptr == 0) return false;
        }
        return true;
    }

    pub fn sort(
        self: GroupedTiles,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernel: hal.KernelDesc,
        eids_va: u64,
        tokens: u32,
        top_k: u32,
        expert_count: u32,
    ) !void {
        const args: abi.Hix2MoeSortTilesArgs = .{
            .router_ids_va = eids_va,
            .sorted_ids_va = self.sorted_ids_va,
            .cta_info_va = self.cta_info_va,
            .num_ctas_va = self.num_ctas_va,
            .m_tokens = tokens,
            .top_k = top_k,
            .expert_mod = expert_count,
            .tile_bm = self.rows,
        };
        try device.submitKernelEx(q, kernel, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }
};

pub const VerifyGroups = struct {
    groups_va: u64,
    num_uniq_va: u64,
    tokens: u32,

    pub fn sort(
        self: VerifyGroups,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernel: hal.KernelDesc,
        eids_va: u64,
        top_k: u32,
        expert_count: u32,
    ) !void {
        std.debug.assert(self.tokens >= 2 and self.tokens <= 8 and self.tokens * top_k <= 128);
        const args: abi.Hix2Qwen4MoeGroupSmallMArgs = .{
            .router_ids_va = eids_va,
            .groups_va = self.groups_va,
            .num_uniq_va = self.num_uniq_va,
            .pairs = self.tokens * top_k,
            .top_k = top_k,
            .expert_mod = expert_count,
            // Match the GEMV's four- or six-row accumulation block.
            .pad = if (self.tokens <= 4) 1 else 2,
        };
        try device.submitKernelEx(q, kernel, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }
};

pub const Dispatch = union(enum) {
    routed,
    grouped_prefill: GroupedTiles,
    grouped_verify: VerifyGroups,
};

pub const Forward = struct {
    kernels: fitq.Fitq2Kernels,
    input: fitq2_projection.Scratch,
    intermediate: fitq2_projection.Scratch,
    gate_up: arena_mod.VramSlice,

    pub fn scratchBytes(tokens: usize, top_k: u32, hidden: u32, inter: u32) usize {
        const pairs = tokens * top_k;
        return tokens * (hidden + 8 * ((@as(usize, hidden) + 127) / 128)) +
            pairs * (5 * @as(usize, inter) + 8 * ((@as(usize, inter) + 127) / 128)) + 7 * 128;
    }

    pub fn init(arena: *arena_mod.VramArena, kernels: fitq.Fitq2Kernels, tokens: u32, top_k: u32, hidden: u32, inter: u32) !Forward {
        if (kernels.clamped_swiglu_quant_a8_blk128 == null) return error.MissingFitq2ClampedSwiglu;
        const pairs = tokens * top_k;
        return .{
            .kernels = kernels,
            .input = try fitq2_projection.Scratch.alloc(arena, tokens, hidden),
            .intermediate = try fitq2_projection.Scratch.alloc(arena, pairs, inter),
            .gate_up = try arena.alloc(@as(usize, pairs) * 2 * inter * @sizeOf(f16), 128),
        };
    }

    pub fn submit(
        self: *const Forward,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        bank: Bank,
        norm_va: u64,
        eids_va: u64,
        output_va: u64,
        tokens: u32,
        top_k: u32,
        hidden: u32,
        inter: u32,
        limit: f32,
        dispatch: Dispatch,
    ) !void {
        const pairs = tokens * top_k;
        const opts: hal.DispatchOpts = .{ .flush_doorbell = false };
        const quant: abi.Hix2FitqQuantA8Blk128Args = .{
            .x_va = norm_va,
            .sign_in_va = bank.gate_up_sign_va,
            .out_i8_va = self.input.activation.va,
            .out_sc_va = self.input.scales.va,
            .out_sum_va = self.input.sums.va,
            .n_rows = tokens,
            .k_cols = hidden,
            .rot_in = bank.gate_up_rot_in,
            .x_stride = hidden,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        try device.submitKernelEx(q, self.kernels.quant_a8_blk128, .{ tokens, 1, 1 }, .{ 256, 1, 1 }, fitq.quantDynLdsBytes(bank.gate_up_rot_in), std.mem.asBytes(&quant), null, opts);
        try self.submitMixedMatmul(device, q, bank.gate_up_codes, hidden, tokens, .{
            .x_i8_va = self.input.activation.va,
            .x_sc_va = self.input.scales.va,
            .x_sum_va = self.input.sums.va,
            .desc_va = bank.gate_up_descs_va,
            .router_ids_va = eids_va,
            .out_va = self.gate_up.va,
            .m_tokens = pairs,
            .out_stride = 2 * inter,
            .expert_mod = bank.n_experts_local,
            .x_src_div = top_k,
            .out_f32 = 0,
            .use_slc = 0,
        }, dispatch, opts);

        const swiglu: abi.Hix2FitqClampedSwigluQuantA8Args = .{
            .swiglu = .{
                .gate_up_va = self.gate_up.va,
                .w13_descs_va = bank.gate_up_descs_va,
                .w2_descs_va = bank.down_descs_va,
                .sorted_ids_va = eids_va,
                .out_i8_va = self.intermediate.activation.va,
                .out_sc_va = self.intermediate.scales.va,
                .out_sum_va = self.intermediate.sums.va,
                .n_pairs = pairs,
                .k_cols = inter,
                .expert_mod = bank.n_experts_local,
                .gate_up_stride = 2 * inter,
            },
            .limit = limit,
            ._pad = 0,
        };
        try device.submitKernelEx(q, self.kernels.clamped_swiglu_quant_a8_blk128.?, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swiglu), null, opts);
        try self.submitMixedMatmul(device, q, bank.down_codes, inter, tokens, .{
            .x_i8_va = self.intermediate.activation.va,
            .x_sc_va = self.intermediate.scales.va,
            .x_sum_va = self.intermediate.sums.va,
            .desc_va = bank.down_descs_va,
            .router_ids_va = eids_va,
            .out_va = output_va,
            .m_tokens = pairs,
            .out_stride = hidden,
            .expert_mod = bank.n_experts_local,
            .x_src_div = 1,
            .out_f32 = 0,
            .use_slc = 0,
        }, dispatch, opts);
        const unrot: abi.Hix2FitqUnrotOutArgs = .{
            .y_va = output_va,
            .out_signs_va = 0,
            .descs_va = bank.down_descs_va,
            .eids_va = eids_va,
            .n_rows = pairs,
            .n_cols = hidden,
            .rot_out = 1,
            .out_stride = hidden,
            .expert_mod = bank.n_experts_local,
            .is_f32 = 0,
        };
        try device.submitKernelEx(q, self.kernels.unrot_out, .{ (hidden + 511) / 512, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&unrot), null, opts);
    }

    fn submitMixedMatmul(
        self: *const Forward,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        codes: u32,
        k_cols: u32,
        tokens: u32,
        args: abi.Hix2FitqGemvA8Args,
        dispatch: Dispatch,
        opts: hal.DispatchOpts,
    ) !void {
        if (dispatch == .routed) {
            return self.submitMixedMatmulRouted(device, q, codes, k_cols, tokens, args, opts);
        }
        var pending = codes;
        var first_dispatch = true;
        for ([_]struct { mask: u32, kernels: fitq.Fitq2CodeKernels, bm32: ?hal.KernelDesc }{
            .{ .mask = fitq.FITQ2_V4_LO_CODE_MASK, .kernels = self.kernels.v4_lo, .bm32 = self.kernels.v4_lo_bm32_bn64 },
            .{ .mask = fitq.FITQ2_V4_HI_CODE_MASK, .kernels = self.kernels.v4_hi, .bm32 = self.kernels.v4_hi_bm32_bn64 },
        }) |group| {
            if (self.kernels.has_v4_split and @popCount(pending & group.mask) > 1) {
                var k_opts = opts;
                if (!first_dispatch) k_opts.barrier = false;
                try submitMatmul(device, q, group.kernels, group.bm32, args, dispatch, k_opts);
                first_dispatch = false;
                pending &= ~group.mask;
            }
        }
        while (pending != 0) {
            const code = @ctz(pending);
            pending &= pending - 1;
            const bm32: ?hal.KernelDesc = if ((fitq.FITQ2_V4_LO_CODE_MASK & (@as(u32, 1) << @intCast(code))) != 0)
                self.kernels.v4_lo_bm32_bn64
            else if ((fitq.FITQ2_V4_HI_CODE_MASK & (@as(u32, 1) << @intCast(code))) != 0)
                self.kernels.v4_hi_bm32_bn64
            else
                null;
            var k_opts = opts;
            if (!first_dispatch) k_opts.barrier = false;
            try submitMatmul(device, q, self.kernels.forCode(code), bm32, args, dispatch, k_opts);
            first_dispatch = false;
        }
    }

    fn submitMixedMatmulRouted(
        self: *const Forward,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        codes: u32,
        k_cols: u32,
        tokens: u32,
        args: abi.Hix2FitqGemvA8Args,
        opts: hal.DispatchOpts,
    ) !void {
        const small_m = (tokens <= 4);
        var pending = codes;
        var first_dispatch = true;
        for ([_]struct { mask: u32, kernels: fitq.Fitq2CodeKernels }{
            .{ .mask = fitq.FITQ2_V4_LO_CODE_MASK, .kernels = self.kernels.v4_lo },
            .{ .mask = fitq.FITQ2_V4_HI_CODE_MASK, .kernels = self.kernels.v4_hi },
        }) |group| {
            // Preserve non-small-M routed prefill launches (e.g. TP8 where grouped prefill is off).
            if (!small_m and group.mask == fitq.FITQ2_V4_HI_CODE_MASK) break;
            if (self.kernels.has_v4_split and @popCount(pending & group.mask) > 1) {
                var k_opts = opts;
                if (small_m and !first_dispatch) k_opts.barrier = false;
                try submitRoutedGemv(device, q, group.kernels, k_cols, small_m, args, k_opts);
                first_dispatch = false;
                pending &= ~group.mask;
            }
        }
        while (pending != 0) {
            const code = @ctz(pending);
            pending &= pending - 1;
            var k_opts = opts;
            if (small_m and !first_dispatch) k_opts.barrier = false;
            try submitRoutedGemv(device, q, self.kernels.forCode(code), k_cols, small_m, args, k_opts);
            first_dispatch = false;
        }
    }

    fn submitRoutedGemv(
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernels: fitq.Fitq2CodeKernels,
        k_cols: u32,
        small_m: bool,
        args: abi.Hix2FitqGemvA8Args,
        opts: hal.DispatchOpts,
    ) !void {
        const use_sk4 = (small_m and k_cols >= 512 and kernels.gemv_a8_cta_sk4.symbol_ptr != 0);
        try device.submitKernelEx(
            q,
            if (use_sk4) kernels.gemv_a8_cta_sk4 else kernels.gemv_a8,
            .{ (args.out_stride + 63) / 64, args.m_tokens, 1 },
            .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            opts,
        );
    }

    fn submitMatmul(
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernels: fitq.Fitq2CodeKernels,
        v4_bm32_bn64: ?hal.KernelDesc,
        args: abi.Hix2FitqGemvA8Args,
        dispatch: Dispatch,
        opts: hal.DispatchOpts,
    ) !void {
        if (dispatch == .grouped_verify) {
            const groups = dispatch.grouped_verify;
            const gemv: abi.Hix2FitqGemvA8GroupedArgs = .{
                .x_i8_va = args.x_i8_va,
                .x_sc_va = args.x_sc_va,
                .x_sum_va = args.x_sum_va,
                .desc_va = args.desc_va,
                .groups_va = groups.groups_va,
                .num_uniq_va = groups.num_uniq_va,
                .out_va = args.out_va,
                .out_stride = args.out_stride,
                .out_f32 = args.out_f32,
                .use_slc = args.use_slc,
                .x_is_pid = @intFromBool(args.x_src_div == 1),
            };
            const kernel = kernels.selectGroupedKernel(true, false, groups.tokens);
            try device.submitKernelEx(q, kernel, .{ (args.out_stride + 63) / 64, args.m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv), null, opts);
        } else if (dispatch == .grouped_prefill) {
            const tiles = dispatch.grouped_prefill;
            const gemm: abi.Hix2FitqGemmA8Args = .{
                .x_i8_va = args.x_i8_va,
                .x_sc_va = args.x_sc_va,
                .x_sum_va = args.x_sum_va,
                .sorted_ids_va = tiles.sorted_ids_va,
                .cta_info_va = tiles.cta_info_va,
                .num_ctas_va = tiles.num_ctas_va,
                .descs_va = args.desc_va,
                .out_va = args.out_va,
                .pairs = args.m_tokens,
                .x_src_div = args.x_src_div,
                .out_stride = args.out_stride,
                .expert_mod = args.expert_mod,
                .out_f32 = args.out_f32,
                .split_k = 0,
            };
            // Per-expert tail CTAs add at most BM-1 padded rows per nonempty expert.
            const padding = @as(u64, tiles.rows - 1) * @min(args.m_tokens, args.expert_mod);
            const max_ctas: u32 = @intCast((args.m_tokens + padding) / tiles.rows);
            if (tiles.rows == 64 and kernels.has_bm64_bn128) {
                try device.submitKernelEx(q, kernels.gemm_a8_bm64_bn128, .{ max_ctas, (args.out_stride + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gemm), null, opts);
            } else if (tiles.rows == 64) {
                try device.submitKernelEx(q, kernels.gemm_a8_bm64, .{ max_ctas, (args.out_stride + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gemm), null, opts);
            } else if (tiles.rows == 32 and v4_bm32_bn64 != null) {
                try device.submitKernelEx(q, v4_bm32_bn64.?, .{ max_ctas, (args.out_stride + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gemm), null, opts);
            } else {
                try device.submitKernelEx(q, kernels.gemm_a8_bm16, .{ max_ctas, (args.out_stride + 127) / 128, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gemm), null, opts);
            }
        } else {
            try device.submitKernelEx(q, kernels.gemv_a8, .{ (args.out_stride + 63) / 64, args.m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
        }
    }
};

const Expert = struct {
    local_id: u32,
    gate_up: fitq.ResolvedMatrixPlan,
    down: fitq.ResolvedMatrixPlan,

    pub fn layout(self: *const Expert) pager_mod.FitqExpertLayout {
        return .{ .w13 = self.gate_up.toPagerLayout(0, 0, false), .w2 = self.down.toPagerLayout(0, 0, false) };
    }
};

pub const LayerPlan = struct {
    allocator: std.mem.Allocator,
    source: fitq.Fitq2Source,
    experts: []Expert,
    ep_rank: u32,
    ep_world: u32,

    pub fn resolve(
        allocator: std.mem.Allocator,
        src: fitq.Fitq2Source,
        mc: *const model_config.ModelConfig,
        tp: weights.TpShardPlan,
        layer: u32,
    ) !LayerPlan {
        return resolveWithPerm(allocator, src, mc, tp, layer, null);
    }

    pub fn resolveWithPerm(
        allocator: std.mem.Allocator,
        src: fitq.Fitq2Source,
        mc: *const model_config.ModelConfig,
        tp: weights.TpShardPlan,
        layer: u32,
        expert_perm: ?[]const u32,
    ) !LayerPlan {
        const half = tp.tp_world == 4 and tp.moe_tp_world == 2 and tp.moe_ep_world == 2 and tp.moe_tp_rank < 2 and
            tp.moe_inter_local % 128 == 0 and tp.moe_inter_local * 2 == mc.intermediate_size and
            tp.moe_inter_start == tp.moe_tp_rank * tp.moe_inter_local;
        if ((!half and tp.moe_tp_world != 1) or tp.moe_ep_world == 0 or tp.moe_ep_rank >= tp.moe_ep_world or
            tp.n_experts_local == 0 or tp.n_experts_local * tp.moe_ep_world != mc.n_routed_experts)
        {
            return error.UnsupportedFitq2ExpertPlacement;
        }
        if (expert_perm) |p| {
            if (p.len != mc.n_routed_experts) return error.InvalidFitq2ExpertOrder;
        }
        const experts = try allocator.alloc(Expert, tp.n_experts_local);
        errdefer allocator.free(experts);
        for (experts, 0..) |*expert, local_id| {
            const striped_id: u32 = @intCast(local_id * tp.moe_ep_world + tp.moe_ep_rank);
            const global_id: u32 = if (expert_perm) |p| p[striped_id] else striped_id;
            const records = try weights.fitq2ExpertRecords(&src, mc, layer, global_id);
            expert.* = .{
                .local_id = @intCast(local_id),
                .gate_up = try fitq.ResolvedMatrixPlan.resolve(
                    records.gate_up,
                    if (half) .{ .split_half_row_shard = .{ .half_rows = mc.intermediate_size, .part_off = tp.moe_inter_start, .part_len = tp.moe_inter_local } } else .full,
                    fitq.v2_codec_opts,
                ),
                .down = try fitq.ResolvedMatrixPlan.resolve(
                    records.down,
                    if (half) .{ .k_shard = .{ .k_lo = tp.moe_inter_start, .k_slice = tp.moe_inter_local } } else .full,
                    fitq.v2_codec_opts,
                ),
            };
            if (expert.gate_up.needs_reencode_plain8 or expert.down.needs_reencode_plain8 or
                (expert.down.rot_in != 1 and expert.down.rot_in != 128) or
                mc.intermediate_size % @max(expert.gate_up.rot_out, 1) != 0)
            {
                return error.UnsupportedFitqExpertRotation;
            }
        }
        return .{
            .allocator = allocator,
            .source = src,
            .experts = experts,
            .ep_rank = tp.moe_ep_rank,
            .ep_world = tp.moe_ep_world,
        };
    }

    pub fn deinit(self: *LayerPlan) void {
        self.allocator.free(self.experts);
        self.* = undefined;
    }

    pub fn stageByHeat(self: *LayerPlan, global_order: []const u32) !void {
        var local_order: [512]u32 = undefined;
        if (self.experts.len > local_order.len) return error.InvalidFitq2ExpertOrder;
        const ids = local_order[0..self.experts.len];
        try selectLocalExpertOrder(global_order, self.ep_rank, self.ep_world, ids);

        var offsets: [512]usize = undefined;
        for (self.experts, 0..) |expert, index| offsets[expert.local_id] = index;
        const reordered = try self.allocator.alloc(Expert, self.experts.len);
        defer self.allocator.free(reordered);
        for (reordered, ids) |*expert, id| expert.* = self.experts[offsets[id]];
        @memcpy(self.experts, reordered);
    }

    pub fn pageBytes(self: *const LayerPlan) !usize {
        var largest: usize = 0;
        for (self.experts) |*expert| {
            largest = @max(largest, try pager_mod.computeFitqExpertSlabBytes(expert.layout()));
        }
        return largest;
    }

    pub fn bankBytes(self: *const LayerPlan) usize {
        return 2 * self.experts.len * @sizeOf(abi.Hix2FitqDesc) + self.experts[0].gate_up.signInLen() + 3 * 64;
    }

    pub fn stage(self: *const LayerPlan, pager: *pager_mod.MoeExpertPager, layer_idx: usize) !void {
        try self.stageWithSign(pager, layer_idx, 0);
    }

    /// Resolve every descriptor to a stable VRAM or GPU-visible RAM address.
    /// The owning loader keeps the pager alive without promoting or evicting pages.
    pub fn uploadStaticBank(
        self: *const LayerPlan,
        device: hal.DeviceHAL,
        arena: *arena_mod.VramArena,
        pager: *pager_mod.MoeExpertPager,
        layer_idx: usize,
    ) !Bank {
        const first = &self.experts[0].gate_up;
        const first_sign = try self.signIn(first);
        var gate_up_codes: u32 = 0;
        var down_codes: u32 = 0;
        for (self.experts) |*expert| {
            if (expert.gate_up.rot_in != first.rot_in or !std.mem.eql(u8, first_sign, try self.signIn(&expert.gate_up))) {
                return error.NonUniformFitq2GateUpRotation;
            }
            gate_up_codes |= @as(u32, 1) << @intCast(expert.gate_up.code_id);
            down_codes |= @as(u32, 1) << @intCast(expert.down.code_id);
        }
        const input_sign_va: u64 = if (first_sign.len > 0) (try arena.allocUpload(device, first_sign, 64)).va else 0;
        try self.stageWithSign(pager, layer_idx, input_sign_va);
        const gate_up_descs = try self.allocator.alloc(abi.Hix2FitqDesc, self.experts.len);
        defer self.allocator.free(gate_up_descs);
        const down_descs = try self.allocator.alloc(abi.Hix2FitqDesc, self.experts.len);
        defer self.allocator.free(down_descs);
        const loan = if (decodeStageEnabled()) pager.idlePrefillBank() else null;
        const cold_pages: []abi.Hix2Ds41Fitq2DecodePage = if (loan != null) try self.allocator.alloc(abi.Hix2Ds41Fitq2DecodePage, self.experts.len) else &.{};
        defer if (cold_pages.len != 0) self.allocator.free(cold_pages);
        if (cold_pages.len != 0) @memset(cold_pages, .{ .va = 0, .bytes = 0, .pad = 0 });
        var host_experts: u32 = 0;
        var hot_ids: [abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS]u32 = @splat(abi.HIX2_MOE_SKIP_EID);
        for (self.experts, 0..) |expert, page_idx| {
            const page_id: u32 = @intCast(page_idx);
            const address = pager.getExpertActiveSlotVa(layer_idx, page_id) orelse host: {
                if (host_experts < hot_ids.len) hot_ids[host_experts] = expert.local_id;
                host_experts += 1;
                const va = pager.getExpertRamSlabGpuVa(layer_idx, page_id);
                if (loan) |bank_loan| {
                    const len = pager.getExpertMeta(layer_idx, page_id).slabBytes(bank_loan.slot_bytes);
                    const bytes = std.mem.alignForward(usize, len, 16);
                    if (va % 16 != 0 or bytes > bank_loan.slot_bytes) return error.InvalidFitq2ExpertPlacement;
                    cold_pages[expert.local_id] = .{ .va = va, .bytes = @intCast(bytes), .pad = 0 };
                }
                break :host va;
            };
            if (address == 0) return error.MissingFitq2ExpertGpuAddress;
            const meta = pager.getExpertMeta(layer_idx, page_id);
            // Keep descriptor indices in the router's EP order even when placement is reordered.
            gate_up_descs[expert.local_id] = meta.makeDescFitqW13(address);
            down_descs[expert.local_id] = meta.makeDescFitqW2(address);
        }
        const gate_up = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_up_descs), 64);
        const down = try arena.allocUpload(device, std.mem.sliceAsBytes(down_descs), 64);
        const cold_pages_va = if (cold_pages.len != 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(cold_pages), 64)).va else 0;
        var stage_gate_up_va: u64 = 0;
        var stage_down_va: u64 = 0;
        if (pager.canUsePrefillDualStage()) {
            const stage_gate_up = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_up_descs), 64);
            const stage_down = try arena.allocUpload(device, std.mem.sliceAsBytes(down_descs), 64);
            const ids = try self.allocator.alloc(u32, self.experts.len);
            defer self.allocator.free(ids);
            for (self.experts, ids) |expert, *id| id.* = expert.local_id;
            try pager.attachPrefillDescIds(layer_idx, ids);
            pager.attachLayerDescTables(layer_idx, arena.buf, stage_gate_up.offset, arena.buf, stage_down.offset);
            stage_gate_up_va = stage_gate_up.va;
            stage_down_va = stage_down.va;
        }
        return .{
            .gate_up_descs_va = gate_up.va,
            .down_descs_va = down.va,
            .stage_gate_up_descs_va = stage_gate_up_va,
            .stage_down_descs_va = stage_down_va,
            .cold_pages_va = cold_pages_va,
            .gate_up_sign_va = input_sign_va,
            .gate_up_rot_in = first.rot_in,
            .gate_up_codes = gate_up_codes,
            .down_codes = down_codes,
            .n_experts_local = @intCast(self.experts.len),
            .ep_rank = self.ep_rank,
            .ep_world = self.ep_world,
            .host_experts = host_experts,
            .loan_cache_layer = @intCast(layer_idx),
            .loan_hot_ids = hot_ids,
        };
    }

    fn signIn(self: *const LayerPlan, p: *const fitq.ResolvedMatrixPlan) ![]const u8 {
        if (p.rot_in <= 1) return &.{};
        const name = p.sign_in_name orelse return error.MissingFitqSignIn;
        const sign = try self.source.lookupMeta(name);
        if (sign.kind != .signs) return error.InvalidFitqSignIn;
        const len = p.signInLen();
        if (p.k_lo > 0 or p.k_out != p.k_full) {
            if ((p.k_lo & 7) != 0) return error.InvalidFitqSignIn;
            const off: usize = p.k_lo / 8;
            if (off + len > sign.signs_bits_bytes.len) return error.InvalidFitqSignIn;
            return sign.signs_bits_bytes[off..][0..len];
        }
        if (sign.signs_bits_bytes.len != len) return error.InvalidFitqSignIn;
        return sign.signs_bits_bytes;
    }

    fn stageWithSign(self: *const LayerPlan, pager: *pager_mod.MoeExpertPager, layer_idx: usize, gate_up_sign_va: u64) !void {
        if (self.source.c_opt == null) return error.MissingFitq2Payload;
        const layouts = try self.allocator.alloc(pager_mod.FitqExpertLayout, self.experts.len);
        defer self.allocator.free(layouts);
        for (self.experts, layouts) |*expert, *layout| {
            layout.* = expert.layout();
            if (gate_up_sign_va != 0) layout.w13 = expert.gate_up.toPagerLayout(gate_up_sign_va, 0, true);
        }
        try pager.stageLayerFitq(layer_idx, .{ .experts = layouts, .copy_ctx = self, .copy_fn = copySlice });
    }

    fn copySlice(
        ptr: *const anyopaque,
        local_id: usize,
        gate_up: bool,
        qdata: []u8,
        scales: []u8,
        sign_in: []u8,
        sign_out: []u8,
    ) anyerror!void {
        const self: *const LayerPlan = @ptrCast(@alignCast(ptr));
        const expert = &self.experts[local_id];
        const plan = if (gate_up) &expert.gate_up else &expert.down;
        if (sign_in.len > 0) {
            const sign = try self.signIn(plan);
            if (sign.len != sign_in.len) return error.InvalidFitqSignIn;
            @memcpy(sign_in, sign);
        }
        try plan.copyQdataBytes(qdata);
        try plan.fillEffScaleBytes(scales);
        try plan.copyOutSignsBytes(self.allocator, sign_out);
    }
};

fn selectLocalExpertOrder(global: []const u32, rank: u32, world: u32, out: []u32) !void {
    if (world == 0 or rank >= world or global.len > 512 or global.len != out.len * world) return error.InvalidFitq2ExpertOrder;
    var seen: std.StaticBitSet(512) = .empty;
    var n: usize = 0;
    for (global) |global_id| {
        if (global_id >= global.len or seen.isSet(global_id)) return error.InvalidFitq2ExpertOrder;
        seen.set(global_id);
        if (global_id % world == rank) {
            out[n] = global_id / world;
            n += 1;
        }
    }
}

test "FITQ2 expert heat order keeps striped EP routing IDs" {
    const order = [_]u32{ 7, 4, 1, 2, 3, 0, 6, 5 };
    var out: [2]u32 = undefined;
    try selectLocalExpertOrder(&order, 0, 4, &out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, &out);
    try selectLocalExpertOrder(&order, 2, 4, &out);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, &out);
    try std.testing.expectError(error.InvalidFitq2ExpertOrder, selectLocalExpertOrder(&.{ 7, 4, 1, 2, 3, 0, 6, 4 }, 0, 4, &out));
}

test "FITQ2 TP8 heat order maps all 384 experts and fits both loan banks" {
    const t = std.testing;
    var order: [384]u32 = undefined;
    for (&order, 0..) |*id, i| id.* = @intCast((i * 73 + 7) % order.len);
    var seen: std.StaticBitSet(384) = .empty;
    var local: [48]u32 = undefined;
    for (0..8) |r| {
        const rank: u32 = @intCast(r);
        try selectLocalExpertOrder(&order, rank, 8, &local);
        var cursor: usize = 0;
        for (order) |global| {
            if (global % 8 != rank) continue;
            try t.expect(cursor < local.len and local[cursor] < 48);
            try t.expectEqual(global, 8 * local[cursor] + rank);
            try t.expect(!seen.isSet(global));
            seen.set(global);
            cursor += 1;
        }
        try t.expectEqual(local.len, cursor);
    }
    try t.expectEqual(order.len, seen.count());
    try t.expectError(error.InvalidFitq2ExpertOrder, selectLocalExpertOrder(&order, 8, 8, &local));
    try t.expectError(error.InvalidFitq2ExpertOrder, selectLocalExpertOrder(&order, 7, 8, local[0..47]));
    try t.expectEqual(@as(usize, 168), slotsForLoan(local.len, 40));
    try t.expectEqual(@as(usize, 0), prefillBankSlots(0, 40));
}

test "CompactPlacement.fromTotals increases resident slots within fixed budget" {
    const t = std.testing;
    // 2 layers * 4 experts, max stride = 100 each (200 total/slot across layers).
    // Baseline: 2 slots -> 400 bytes; 2 cold experts -> 400 ram bytes.
    const baseline: StaticPlacement = .{ .vram_slots = 2, .vram_bytes = 400, .ram_bytes = 400 };
    // Prefix totals: e0=80, e1=100, e2=150, e3=200.
    // Reserved regular slot = 200; e0 -> 280; e1 -> 380; e2 -> 530 (>400 stop) => 3 resident slots.
    const got = (try CompactPlacement.fromTotals(&.{ 80, 100, 150, 200 }, 200, baseline)).?;
    try t.expectEqual(@as(u32, 3), got.vram_slots);
    try t.expectEqual(@as(usize, 380), got.vram_bytes);
    try t.expectEqual(@as(usize, 200), got.ram_bytes);
    // Already fits everything -> null.
    try t.expectEqual(@as(?StaticPlacement, null), try CompactPlacement.fromTotals(&.{ 80, 100 }, 200, baseline));
}

test "DecodeStage.tagStride keeps per-layer tags and frequency history disjoint" {
    const t = std.testing;
    const experts: usize = 96;
    const layers: usize = 40;
    const stride = DecodeStage.tagStride(experts);
    try t.expectEqual(abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS + experts, stride);
    // Layer l owns [l*stride, l*stride + 24) for tags and [l*stride + 24, l*stride + 24 + experts) for history.
    for (0..layers - 1) |l| {
        const hist_end = l * stride + abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS + experts;
        const next_tags = (l + 1) * stride;
        try t.expect(hist_end <= next_tags);
    }
    const min_cache_bytes = layers * stride * @sizeOf(u64) + 64;
    try t.expect(DecodeStage.copy_list_words > abi.HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX);
    try t.expect(DecodeStage.copy_list_words >= 1 + DecodeStage.max_slots + abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS);
    const desc_and_list = 2 * experts * @sizeOf(abi.Hix2FitqDesc) +
        DecodeStage.copy_list_words * @sizeOf(u32) + 3 * 64;
    try t.expectEqual(desc_and_list + min_cache_bytes, DecodeStage.scratchBytes(experts, layers));
}

/// Parses `layers.{l}.ffn.experts.{e}.gate_up.n` activation counts from `fitq_stats.json`.
/// Returns null if the JSON is incomplete or malformed so model load never fails.
pub fn parseFitq2StatsCounts(
    allocator: std.mem.Allocator,
    json: []const u8,
    num_layers: usize,
    n_routed_experts: usize,
) !?[]u64 {
    if (num_layers == 0 or n_routed_experts == 0) return null;
    const total = try std.math.mul(usize, num_layers, n_routed_experts);
    const counts = try allocator.alloc(u64, total);
    errdefer allocator.free(counts);
    const seen = try allocator.alloc(bool, total);
    defer allocator.free(seen);
    @memset(counts, 0);
    @memset(seen, false);
    var seen_count: usize = 0;

    var scanner = std.json.Scanner.initCompleteInput(allocator, json);
    defer scanner.deinit();
    var depth: usize = 0;
    var in_stats = false;
    var stats_depth: usize = 0;
    var cur_layer: usize = 0;
    var cur_expert: usize = 0;
    var has_entry = false;
    var cur_entry_depth: usize = 0;
    var want_n = false;

    while (true) {
        const tok = scanner.next() catch {
            allocator.free(counts);
            return null;
        };
        switch (tok) {
            .end_of_document => break,
            .object_begin => depth += 1,
            .object_end => {
                if (in_stats and has_entry and depth == cur_entry_depth) {
                    has_entry = false;
                    want_n = false;
                }
                if (in_stats and depth == stats_depth) in_stats = false;
                if (depth > 0) depth -= 1;
            },
            .string, .allocated_string => |s| {
                if (!in_stats and depth == 1 and std.mem.eql(u8, s, "stats")) {
                    in_stats = true;
                    stats_depth = 2;
                } else if (in_stats and depth == stats_depth and !has_entry) {
                    const pfx = "layers.";
                    const sfx = ".gate_up";
                    const sep = ".ffn.experts.";
                    if (std.mem.startsWith(u8, s, pfx) and std.mem.endsWith(u8, s, sfx)) {
                        const mid = s[pfx.len .. s.len - sfx.len];
                        if (std.mem.indexOf(u8, mid, sep)) |pos| {
                            const li = std.fmt.parseInt(usize, mid[0..pos], 10) catch continue;
                            const ei = std.fmt.parseInt(usize, mid[pos + sep.len ..], 10) catch continue;
                            if (li < num_layers and ei < n_routed_experts) {
                                cur_layer = li;
                                cur_expert = ei;
                                has_entry = true;
                                cur_entry_depth = stats_depth + 1;
                            }
                        }
                    }
                } else if (in_stats and has_entry and depth == cur_entry_depth) {
                    want_n = std.mem.eql(u8, s, "n");
                } else {
                    want_n = false;
                }
            },
            .number, .allocated_number => |num_s| {
                if (want_n) {
                    want_n = false;
                    if (has_entry) {
                        const idx = cur_layer * n_routed_experts + cur_expert;
                        const val = std.fmt.parseInt(u64, num_s, 10) catch blk_f: {
                            const f = std.fmt.parseFloat(f64, num_s) catch {
                                allocator.free(counts);
                                return null;
                            };
                            if (!std.math.isFinite(f) or f < 0 or f >= 18446744073709551616.0) {
                                allocator.free(counts);
                                return null;
                            }
                            break :blk_f @as(u64, @intFromFloat(f));
                        };
                        if (!seen[idx]) {
                            seen[idx] = true;
                            seen_count += 1;
                        }
                        counts[idx] = val;
                    }
                }
            },
            else => {
                if (want_n) want_n = false;
            },
        }
    }
    if (seen_count != total) {
        allocator.free(counts);
        return null;
    }
    return counts;
}

/// 2D LPT EP expert dealing: balances total activation mass across all `ep_world`
/// ranks while keeping each rank's experts sorted descending by heat at striped
/// global IDs `local_id * ep_world + rank` (so `perm[new_global_id] = old_global_id`).
/// Permuting router gate rows by `perm` lets existing kernels route with zero overhead.
pub fn buildLptEpPerm(
    allocator: std.mem.Allocator,
    layer_counts: []const u64,
    ep_world: u32,
    layer: u32,
) ![]u32 {
    const ne = layer_counts.len;
    const perm = try allocator.alloc(u32, ne);
    errdefer allocator.free(perm);
    if (ep_world <= 1 or ne == 0 or (ne % ep_world) != 0) {
        for (0..ne) |i| perm[i] = @intCast(i);
        return perm;
    }
    const w: usize = ep_world;
    const n_per_rank: usize = ne / w;
    const order = try allocator.alloc(u32, ne);
    defer allocator.free(order);
    for (0..ne) |i| order[i] = @intCast(i);
    std.mem.sort(u32, order, layer_counts, struct {
        fn gt(ctx: []const u64, a: u32, b: u32) bool {
            if (ctx[a] != ctx[b]) return ctx[a] > ctx[b];
            return a < b;
        }
    }.gt);

    const rank_mass = try allocator.alloc(u128, w);
    defer allocator.free(rank_mass);
    const rank_fill = try allocator.alloc(usize, w);
    defer allocator.free(rank_fill);
    @memset(rank_mass, 0);
    @memset(rank_fill, 0);

    for (order) |old_geid| {
        var best_r: usize = 0;
        var found = false;
        for (0..w) |step| {
            const r = (step + layer) % w;
            if (rank_fill[r] >= n_per_rank) continue;
            if (!found or rank_mass[r] < rank_mass[best_r] or
                (rank_mass[r] == rank_mass[best_r] and rank_fill[r] < rank_fill[best_r]))
            {
                best_r = r;
                found = true;
            }
        }
        const local_id = rank_fill[best_r];
        perm[local_id * w + best_r] = old_geid;
        rank_fill[best_r] += 1;
        rank_mass[best_r] += layer_counts[old_geid];
    }
    return perm;
}

test "parseFitq2StatsCounts and buildLptEpPerm balance skewed EP ranks deterministically" {
    const t = std.testing;
    const json =
        \\{
        \\  "stats": {
        \\    "layers.0.ffn.experts.0.gate_up": {"n": 1000},
        \\    "layers.0.ffn.experts.1.gate_up": {"n": 50},
        \\    "layers.0.ffn.experts.2.gate_up": {"n": 900},
        \\    "layers.0.ffn.experts.3.gate_up": {"n": 40},
        \\    "layers.0.ffn.experts.4.gate_up": {"n": 800},
        \\    "layers.0.ffn.experts.5.gate_up": {"n": 30},
        \\    "layers.0.ffn.experts.6.gate_up": {"n": 700},
        \\    "layers.0.ffn.experts.7.gate_up": {"n": 20}
        \\  }
        \\}
    ;
    const counts = (try parseFitq2StatsCounts(t.allocator, json, 1, 8)).?;
    defer t.allocator.free(counts);
    const perm = try buildLptEpPerm(t.allocator, counts, 4, 0);
    defer t.allocator.free(perm);

    // Must be a bijection on 0..8 and put the 4 hottest experts (0,2,4,6) on 4 distinct ranks.
    var seen: std.StaticBitSet(8) = .empty;
    for (perm) |old_id| {
        try t.expect(old_id < 8 and !seen.isSet(old_id));
        seen.set(old_id);
    }
    for (0..4) |r| {
        // Every rank gets exactly one of {1000,900,800,700} at local_id=0 and one cold at local_id=1.
        const c0 = counts[perm[r]];
        const c1 = counts[perm[4 + r]];
        try t.expect(c0 >= 700);
        try t.expect(c1 <= 50);
    }
    try t.expect((try parseFitq2StatsCounts(t.allocator, json, 1, 9)) == null);
}

test "GroupedTiles.selectRows picks BM16/BM32/BM64 for DSv4.1 TP4 shapes" {
    const t = std.testing;
    // Small m (pairs <= 2 * ne_l) -> BM16
    try t.expectEqual(@as(u32, 16), GroupedTiles.selectRows(192, 96, true, false, true, true));
    // All-V4 medium batch (2 < pairs/ne_l <= 32) on RDNA2 -> BM32x64
    try t.expectEqual(@as(u32, 32), GroupedTiles.selectRows(1536, 96, true, true, true, true));
    // Mixed (fq0p75..fq1p5 + v4_lo) medium/large batch (pairs > 12 * ne_l) -> BM64
    try t.expectEqual(@as(u32, 64), GroupedTiles.selectRows(1536, 96, true, false, true, true));
    try t.expectEqual(@as(u32, 64), GroupedTiles.selectRows(12288, 96, true, false, true, true));
    try t.expectEqual(@as(u32, 64), GroupedTiles.selectRows(12288, 96, true, true, true, true));
    // Fallback to BM16 when BM64 kernels are not loaded
    try t.expectEqual(@as(u32, 16), GroupedTiles.selectRows(12288, 96, true, false, true, false));
}
