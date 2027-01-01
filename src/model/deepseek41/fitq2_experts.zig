//! Native FITQ2 expert pager. Optional TP4 slices split intermediate channels on rotation boundaries.

const std = @import("std");
const util = @import("util");
const abi = @import("abi");
const model_config = @import("../../loader/model_config.zig");
const fitq = @import("../../loader/fitq_loader_common.zig");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const numa_pool = @import("../../hal/numa_pool.zig");
const arena_mod = @import("../../mem/arena.zig");
const fitq2_projection = @import("fitq2_projection.zig");
const pager_mod = @import("../../mem/expert_pager.zig");
const cache_aware_router = @import("../../mem/cache_aware_router.zig");
const moe_prefetch_policy = @import("../../mem/moe_prefetch_policy.zig");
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

    // Prefix lengths exclude one VRAM slot per layer. The minimum residency
    // controls the worst-case prefill staging requirement.
    fn packCounts(allocator: std.mem.Allocator, count: usize, sizes: []const usize, strides: []const usize, budget: StaticPlacement, wanted: []const u32) !CompactPlacement {
        if (strides.len == 0 or wanted.len != strides.len or sizes.len != try std.math.mul(usize, count, strides.len)) return error.InvalidFitq2ExpertPlacement;
        var min_slots = count;
        var used: usize = 0;
        var host: usize = 0;
        var entries: usize = 0;
        for (wanted, strides, 0..) |keep, stride, li| {
            if (keep < 2 or keep >= count) return error.InvalidFitq2ExpertPlacement;
            min_slots = @min(min_slots, keep);
            entries += keep - 1;
            used = try std.math.add(usize, used, stride);
            for (sizes[li * count ..][0 .. keep - 1]) |b| used = try std.math.add(usize, used, b);
            host = try std.math.add(usize, host, try std.math.mul(usize, count - keep, stride));
        }
        if (used > budget.vram_bytes or host > budget.ram_bytes) return error.InvalidFitq2ExpertPlacement;
        const storage = try allocator.alloc(usize, entries);
        errdefer allocator.free(storage);
        const prefix = try allocator.alloc([]const usize, wanted.len);
        var pos: usize = 0;
        for (wanted, prefix, 0..) |keep, *layer, li| {
            const n = keep - 1;
            @memcpy(storage[pos..][0..n], sizes[li * count ..][0..n]);
            layer.* = storage[pos..][0..n];
            pos += n;
        }
        return .{ .placement = .{ .vram_slots = @intCast(min_slots), .vram_bytes = used, .ram_bytes = host }, .prefix = prefix, .expert_sizes = storage };
    }

    test "FITQ2 batch layer budgets bound fixed and host bytes independently" {
        const allocator = std.testing.allocator;
        const sizes = [_]usize{ 256, 256, 256, 512, 512, 512, 256, 512, 512, 512 };
        const strides = [_]usize{ 512, 512 };
        const wanted = [_]u32{ 4, 2 };
        const budget = StaticPlacement{ .vram_slots = 2, .vram_bytes = 2304, .ram_bytes = 2048 };
        const layout = try packCounts(allocator, 5, &sizes, &strides, budget, &wanted);
        defer layout.deinit(allocator);
        try std.testing.expectEqual(2, layout.placement.vram_slots);
        try std.testing.expectEqual(2304, layout.placement.vram_bytes);
        try std.testing.expectEqual(2048, layout.placement.ram_bytes);
        try std.testing.expectEqualSlices(usize, &.{ 256, 256, 256 }, layout.prefix[0]);
        try std.testing.expectEqualSlices(usize, &.{512}, layout.prefix[1]);
        for ([_][2]u32{ .{ 4, 3 }, .{ 3, 2 }, .{ 1, 4 }, .{ 5, 2 } }) |bad| {
            try std.testing.expectError(error.InvalidFitq2ExpertPlacement, packCounts(allocator, 5, &sizes, &strides, budget, &bad));
        }
    }

    pub fn withinStaticBudget(
        allocator: std.mem.Allocator,
        plans: []const LayerPlan,
        page_sizes: []const usize,
        baseline: StaticPlacement,
        wanted: ?[]const u32,
    ) !?CompactPlacement {
        return withinStaticBudgetAuto(allocator, plans, page_sizes, baseline, wanted, null, 2);
    }

    pub fn withinStaticBudgetAuto(
        allocator: std.mem.Allocator,
        plans: []const LayerPlan,
        page_sizes: []const usize,
        baseline: StaticPlacement,
        wanted: ?[]const u32,
        local_counts: ?[]const u64,
        min_slots_per_layer: u32,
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

        // Strict precedence: explicit layer_slots override > auto knapsack > uniform compact.
        if (wanted) |counts| return try packCounts(allocator, count, sizes, page_sizes, baseline, counts);
        if (local_counts) |lc| {
            if (try planAutoLayerSlots(allocator, lc, count, sizes, page_sizes, baseline, min_slots_per_layer)) |auto_counts| {
                defer allocator.free(auto_counts);
                return try packCounts(allocator, count, sizes, page_sizes, baseline, auto_counts);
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

    /// Deterministic greedy marginal-hit-per-byte knapsack solver computing optimal uneven
    /// per-layer resident slot counts `keep[l]` in `[min_keep .. n_local - 1]` strictly within
    /// `budget.vram_bytes` and `budget.ram_bytes`. Returns `null` to fall back to uniform when
    /// counts are empty, mismatched, flat (zero variance), or cannot fit inside the budget.
    pub fn planAutoLayerSlots(
        allocator: std.mem.Allocator,
        local_counts: []const u64,
        n_local: usize,
        sizes: []const usize,
        strides: []const usize,
        budget: StaticPlacement,
        min_slots_per_layer: u32,
    ) !?[]u32 {
        const num_layers = strides.len;
        if (num_layers == 0 or n_local <= 2 or budget.vram_slots >= n_local) return null;
        const expected = std.math.mul(usize, num_layers, n_local) catch return null;
        if (local_counts.len != expected or sizes.len != expected) return null;

        // Fall back to uniform when all expert counts are identical (including all zeros).
        const first_c = local_counts[0];
        var has_variance = false;
        for (local_counts[1..]) |c| {
            if (c != first_c) {
                has_variance = true;
                break;
            }
        }
        if (!has_variance) return null;

        const min_keep_raw = @max(@as(usize, min_slots_per_layer), 2);
        const min_keep = @min(@min(min_keep_raw, n_local - 1), @max(@as(usize, budget.vram_slots), 2));
        const keep = try allocator.alloc(u32, num_layers);
        errdefer allocator.free(keep);

        var used: usize = 0;
        var host: usize = 0;
        for (strides, keep, 0..) |stride, *k, li| {
            k.* = @intCast(min_keep);
            used = std.math.add(usize, used, stride) catch {
                allocator.free(keep);
                return null;
            };
            const row = sizes[li * n_local ..][0 .. min_keep - 1];
            for (row) |b| {
                used = std.math.add(usize, used, b) catch {
                    allocator.free(keep);
                    return null;
                };
            }
            const rem_host = std.math.mul(usize, n_local - min_keep, stride) catch {
                allocator.free(keep);
                return null;
            };
            host = std.math.add(usize, host, rem_host) catch {
                allocator.free(keep);
                return null;
            };
        }
        if (used > budget.vram_bytes) {
            allocator.free(keep);
            return null;
        }

        // Each iteration adds slot index `keep[l] - 1` on the layer with the highest
        // exact rational marginal gain `hits / byte_cost` (u128 cross-multiplication).
        while (true) {
            const avail = budget.vram_bytes - used;
            var best_l: ?usize = null;
            var best_gain: u64 = 0;
            var best_cost: usize = 0;
            for (0..num_layers) |li| {
                const k: usize = keep[li];
                if (k >= n_local - 1) continue;
                const slot = k - 1;
                const cost = sizes[li * n_local + slot];
                if (cost > avail) continue;
                const gain = local_counts[li * n_local + slot];
                const better = if (best_l == null)
                    true
                else if (cost == 0 and best_cost > 0)
                    true
                else if (best_cost == 0 and cost > 0)
                    false
                else if (best_cost == 0 and cost == 0)
                    (gain > best_gain)
                else blk: {
                    const lhs: u128 = @as(u128, gain) * @as(u128, best_cost);
                    const rhs: u128 = @as(u128, best_gain) * @as(u128, cost);
                    break :blk if (lhs != rhs) lhs > rhs else cost < best_cost;
                };
                if (better) {
                    best_l = li;
                    best_gain = gain;
                    best_cost = cost;
                }
            }
            const li = best_l orelse break;
            keep[li] += 1;
            used += best_cost;
            host -= strides[li];
        }

        if (used > budget.vram_bytes or host > budget.ram_bytes) {
            allocator.free(keep);
            return null;
        }
        return keep;
    }

    test "planAutoLayerSlots maximizes weighted decode hit rate inside budget and falls back on flat counts" {
        const allocator = std.testing.allocator;
        // 2 layers x 6 local experts. Layer 0 is heavily skewed hot; layer 1 is cold.
        const sizes = [_]usize{
            256, 256, 256, 256, 256, 256,
            256, 256, 256, 256, 256, 256,
        };
        const strides = [_]usize{ 256, 256 };
        const counts = [_]u64{
            1000, 900, 800, 700, 10, 1,
            100,  5,   4,   3,   2,  1,
        };
        // Uniform baseline: 3 slots/layer => used = 2*(256 + 2*256) = 1536, host = 2*(3*256) = 1536.
        const budget = StaticPlacement{ .vram_slots = 3, .vram_bytes = 1536, .ram_bytes = 1536 };
        const auto = (try planAutoLayerSlots(allocator, &counts, 6, &sizes, &strides, budget, 2)).?;
        defer allocator.free(auto);

        // Layer 0 gets strictly more slots than layer 1, all within [2..5] and exact budget.
        try std.testing.expect(auto[0] > auto[1]);
        try std.testing.expect(auto[0] <= 5 and auto[1] >= 2);
        const packed_auto = try packCounts(allocator, 6, &sizes, &strides, budget, auto);
        defer packed_auto.deinit(allocator);
        try std.testing.expect(packed_auto.placement.vram_bytes <= budget.vram_bytes);
        try std.testing.expect(packed_auto.placement.ram_bytes <= budget.ram_bytes);

        // Weighted hits strictly exceed uniform (3, 3).
        var uni_hits: u64 = 0;
        var auto_hits: u64 = 0;
        for (0..2) |li| {
            for (0..3) |s| uni_hits += counts[li * 6 + s];
            for (0..auto[li]) |s| auto_hits += counts[li * 6 + s];
        }
        try std.testing.expect(auto_hits > uni_hits);

        // Flat counts return null (uniform fallback).
        const flat: [12]u64 = @splat(42);
        try std.testing.expect((try planAutoLayerSlots(allocator, &flat, 6, &sizes, &strides, budget, 2)) == null);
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

pub fn rankCacheEnabled() bool {
    return util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_RANK_CACHE") orelse "0");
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

pub fn wideLoanEnabled() bool {
    return util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_WIDE_LOAN") orelse "1");
}

pub fn decodeStageSlots() usize {
    return if (rankCacheEnabled()) abi.HIX2_DS41_FITQ2_STAGE_MAX_SLOTS else 16;
}

pub fn hotLoanSlots(rank: usize) u32 {
    if (wideLoanEnabled()) {
        // Keep the existing wide-bank memory budget unless explicitly resized.
        const raw = util.env.getSlice("HIX2_DS41_FITQ2_FLEX_SLOTS") orelse return 8;
        const width = std.fmt.parseInt(u32, raw, 10) catch return 8;
        return switch (width) {
            12, 16, 20, abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS => width,
            else => 8,
        };
    }
    return if (rankCacheEnabled() and (rank == 1 or rank == 2)) 3 else 2;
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
    try std.testing.expectEqual(@as(usize, 0), prefillBankSlots(0, 40, 0));
}

pub fn prefillBankSlots(cold: usize, layers: usize, rank: usize) usize {
    if (cold == 0 or (!rankCacheEnabled() and !wideLoanEnabled()) or !hotLoanEnabled() or !decodeStageEnabled()) return cold;
    const decode_slots = decodeStageSlots() + layers * hotLoanSlots(rank);
    return @max(cold, (decode_slots + 1) / 2);
}

pub fn alternatePrefillSdmaLanes() bool {
    return util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_stage_two_lanes) orelse "0");
}

/// Packed multi-layer transient loan layout for TP=4 FITQ2 decode (`hot = 12/16/20/24`).
/// Preserves the `wide_loan=1` adaptive LoanCache budget and guarantees
/// `stage_slots + sum(hot_slots) <= 2 * slots` so `c=4` never wipes LoanCache.
pub const PackedLoan = struct {
    pub fn untouched(item: PackedLoan, bank_stride: usize, experts: usize) bool {
        if ((experts != 192 and experts != 384) or item.slots <= experts or item.slots >= 488 or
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
        if (world != 4 or (shards != 2 and shards != 4) or !fixed or pages.len != 40 or !validWidth(hot) or stage != DecodeStage.default_single_slots) return null;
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

/// Extra adaptive pages in the KV memory of contexts without a conversation.
/// Every context has the same layout, so one plan per rank covers them all.
pub const KvLoan = struct {
    pub const max_contexts = abi.HIX2_DS41_FITQ2_KV_LOAN_CONTEXTS;
    pub const max_pages = abi.HIX2_DS41_FITQ2_KV_LOAN_PER_CONTEXT;
    pub const max_slots = abi.HIX2_DS41_FITQ2_KV_LOAN_SLOTS;

    /// Pages of each layer in one context, and where they start.
    pub const Plan = struct {
        pages: [40]u8 = @splat(0),
        offsets: [40]u64 = @splat(0),
        used: u64 = 0,
        total: u32 = 0,

        /// One page count per layer. Never exceed the default footprint.
        pub fn custom(strides: *const [40]u32, limit: u64, digits: []const u8) ?Plan {
            if (digits.len != 40) return null;
            var out: Plan = .{};
            for (strides, digits, 0..) |stride, c, l| {
                if (stride == 0 or stride % 256 != 0 or c < '0' or c > '0' + max_pages) return null;
                const n = c - '0';
                out.pages[l] = n;
                out.offsets[l] = out.used;
                out.used += @as(u64, stride) * n;
                if (out.used > limit) return null;
                out.total += n;
            }
            return if (out.total == 0) null else out;
        }

        /// Give every layer one page per round until the space runs out.
        /// A layer that no longer fits is skipped, smaller ones can still fit.
        pub fn init(strides: *const [40]u32, bytes: u64) Plan {
            var out: Plan = .{};
            for (strides) |stride| if (stride == 0 or stride % 256 != 0) return .{};
            for (0..max_pages) |_| {
                for (strides, &out.pages) |stride, *n| {
                    if (stride > bytes - out.used) continue;
                    n.* += 1;
                    out.used += stride;
                    out.total += 1;
                }
            }
            var cursor: u64 = 0;
            for (strides, out.pages, &out.offsets) |stride, n, *offset| {
                offset.* = cursor;
                cursor += @as(u64, stride) * n;
            }
            std.debug.assert(cursor == out.used);
            return out;
        }

        /// Allocate up to `max_pages` per layer greedily by marginal cold-expert
        /// hit-per-byte (`cold_weights[layer][next_page] / strides[layer]`, exact u128
        /// cross-multiplication). Falls back to uniform round-robin `init` when all
        /// cold weights are zero. Strictly enforces `used <= bytes` and 256B alignment.
        pub fn initWeighted(
            strides: *const [40]u32,
            bytes: u64,
            cold_weights: *const [40][max_pages]u64,
        ) Plan {
            for (strides) |stride| if (stride == 0 or stride % 256 != 0) return .{};
            var any_nonzero = false;
            for (cold_weights) |row| {
                for (row) |w| {
                    if (w > 0) {
                        any_nonzero = true;
                        break;
                    }
                }
                if (any_nonzero) break;
            }
            if (!any_nonzero) return init(strides, bytes);

            var out: Plan = .{};
            while (true) {
                const avail = bytes - out.used;
                var best_l: ?usize = null;
                var best_gain: u64 = 0;
                var best_stride: u32 = 0;
                for (strides, 0..) |stride, li| {
                    const p = out.pages[li];
                    if (p >= max_pages or stride > avail) continue;
                    const gain = cold_weights[li][p];
                    const better = if (best_l == null)
                        true
                    else blk: {
                        const lhs: u128 = @as(u128, gain) * @as(u128, best_stride);
                        const rhs: u128 = @as(u128, best_gain) * @as(u128, stride);
                        break :blk if (lhs != rhs) lhs > rhs else stride < best_stride;
                    };
                    if (better) {
                        best_l = li;
                        best_gain = gain;
                        best_stride = stride;
                    }
                }
                const li = best_l orelse break;
                out.pages[li] += 1;
                out.used += best_stride;
                out.total += 1;
            }

            var cursor: u64 = 0;
            for (strides, out.pages, &out.offsets) |stride, n, *offset| {
                offset.* = cursor;
                cursor += @as(u64, stride) * n;
            }
            std.debug.assert(cursor == out.used and out.used <= bytes);
            return out;
        }
    };

    /// Contexts lent for the current turn. The generation only grows, so an
    /// expert copied before a context was reclaimed can never look valid.
    pub const Leases = struct {
        base: [max_contexts]u64 = @splat(0),
        generation: [max_contexts]u64 = @splat(0),

        pub fn any(self: *const Leases) bool {
            for (self.base) |va| if (va != 0) return true;
            return false;
        }

        pub fn isLent(self: *const Leases, context: usize) bool {
            return context < max_contexts and self.base[context] != 0;
        }

        /// Returns the lowest lease slot that is free across every rank in `leases`.
        pub fn findFree(leases: []const Leases) ?usize {
            if (leases.len == 0) return null;
            for (0..max_contexts) |slot| {
                var free = true;
                for (leases) |*ls| {
                    if (ls.base[slot] != 0) {
                        free = false;
                        break;
                    }
                }
                if (free) return slot;
            }
            return null;
        }

        pub fn lend(self: *Leases, context: usize, va: u64) void {
            std.debug.assert(va != 0 and self.base[context] == 0);
            self.generation[context] += 1;
            self.base[context] = va;
        }

        pub fn reclaim(self: *Leases, context: usize) void {
            self.base[context] = 0;
        }
    };

    /// Contexts to lend, 0 to 3. Zero keeps the feature off.
    pub fn parse(raw: ?[]const u8) usize {
        const n = std.fmt.parseInt(usize, raw orelse return 0, 10) catch return 0;
        return if (n < max_contexts) n else 0;
    }

    pub fn configured() usize {
        return parse(util.env.getSlice(util.env.Names.ds41_fitq2_kv_loan));
    }
};

test "KV loan per-rank plan bounds and offsets" {
    const strides: [40]u32 = @splat(512);
    const p = KvLoan.Plan.custom(&strides, 20480, "4020000240200002402000024020000240200002").?;
    try std.testing.expectEqual(@as(u64, 20480), p.used);
    try std.testing.expectEqual(@as(u64, 2048), p.offsets[2]);
    for ([_][]const u8{ "4", "0000000000000000000000000000000000000000", "5555555555555555555555555555555555555555", "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "2222222222222222222222222222222222222222" }) |bad| {
        try std.testing.expect(KvLoan.Plan.custom(&strides, 20480, bad) == null);
    }

    // Weighted allocation prioritizes hot cold-expert layers inside the exact budget.
    var cold_w: [40][KvLoan.max_pages]u64 = @splat(@splat(1));
    for (0..10) |li| cold_w[li] = .{ 1000, 900, 800, 700, 600, 500, 400, 300 };
    const wp = KvLoan.Plan.initWeighted(&strides, 20480, &cold_w);
    const up = KvLoan.Plan.init(&strides, 20480);
    try std.testing.expectEqual(@as(u64, 20480), wp.used);
    var w_hits: u64 = 0;
    var u_hits: u64 = 0;
    var cursor: u64 = 0;
    for (wp.pages, up.pages, wp.offsets, strides, cold_w) |wn, un, off, stride, row| {
        try std.testing.expect(wn <= KvLoan.max_pages and off % 256 == 0 and off == cursor);
        cursor += @as(u64, wn) * stride;
        for (0..wn) |k| w_hits += row[k];
        for (0..un) |k| u_hits += row[k];
    }
    try std.testing.expect(cursor == wp.used and w_hits > u_hits);
    try std.testing.expectEqual(@as(u8, 4), wp.pages[0]);
    var single_hot: [40][KvLoan.max_pages]u64 = @splat(@splat(1));
    single_hot[0] = .{ 1000, 900, 800, 700, 600, 500, 400, 300 };
    const sp = KvLoan.Plan.initWeighted(&strides, 20480, &single_hot);
    try std.testing.expectEqual(@as(u8, KvLoan.max_pages), sp.pages[0]);

    // All-zero weights fall back cleanly to uniform round-robin `init`.
    const zero_w: [40][KvLoan.max_pages]u64 = @splat(@splat(0));
    const zp = KvLoan.Plan.initWeighted(&strides, 20480, &zero_w);
    try std.testing.expectEqualSlices(u8, &up.pages, &zp.pages);
    try std.testing.expectEqual(up.used, zp.used);
}

test "deepseek41 FITQ2 KV loan pages stay inside one context and never overlap" {
    const t = std.testing;
    var strides: [40]u32 = undefined;
    for (&strides, 0..) |*s, i| s.* = @intCast(256 * (24000 + (i * 7919) % 9000));
    var sum: u64 = 0;
    for (strides) |s| sum += s;
    for ([_]u64{ 0, 255, strides[0], sum - 1, sum, 2 * sum + sum / 2, 4 * sum, 9 * sum }) |bytes| {
        const plan = KvLoan.Plan.init(&strides, bytes);
        var cursor: u64 = 0;
        var total: u32 = 0;
        for (plan.pages, plan.offsets, strides) |n, offset, stride| {
            try t.expect(n <= KvLoan.max_pages and offset % 256 == 0);
            try t.expectEqual(cursor, offset);
            cursor += @as(u64, n) * stride;
            total += n;
        }
        try t.expect(cursor <= bytes);
        try t.expectEqual(cursor, plan.used);
        try t.expectEqual(total, plan.total);
        if (bytes >= sum) for (plan.pages) |n| try t.expect(n >= 1);
        if (bytes >= @as(u64, KvLoan.max_pages) * sum) for (plan.pages) |n| try t.expectEqual(@as(u8, KvLoan.max_pages), n);
    }
    strides[3] = 100;
    try t.expectEqual(@as(u32, 0), KvLoan.Plan.init(&strides, sum).total);
}

test "deepseek41 FITQ2 KV loan never reuses a generation after reclaiming" {
    const t = std.testing;
    var leases: KvLoan.Leases = .{};
    try t.expect(!leases.any());
    try t.expect(!leases.isLent(2));
    try t.expectEqual(@as(?usize, 0), KvLoan.Leases.findFree(&.{leases}));
    leases.lend(2, 4096);
    const first = leases.generation[2];
    try t.expect(leases.any() and leases.isLent(2) and leases.base[0] == 0);
    leases.reclaim(2);
    try t.expect(!leases.any() and !leases.isLent(2));
    leases.lend(2, 4096);
    try t.expect(leases.generation[2] > first);
    // All ranks must agree a slot is free.
    var peer: KvLoan.Leases = .{};
    peer.lend(0, 8192);
    try t.expectEqual(@as(?usize, 1), KvLoan.Leases.findFree(&.{ leases, peer }));
    leases.lend(1, 12288);
    leases.lend(3, 16384);
    try t.expectEqual(@as(?usize, null), KvLoan.Leases.findFree(&.{ leases, peer }));
    leases.reclaim(3);
    try t.expectEqual(@as(?usize, 3), KvLoan.Leases.findFree(&.{ leases, peer }));
    try t.expectEqual(@as(usize, 0), KvLoan.parse(null));
    try t.expectEqual(@as(usize, 3), KvLoan.parse("3"));
    for ([_][]const u8{ "4", "-1", "on", "" }) |bad| try t.expectEqual(@as(usize, 0), KvLoan.parse(bad));
}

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
    for ([_]u32{ 1, 3, 8 }) |shards| try std.testing.expect(try PackedLoan.plan(4, shards, true, &pages, 384, 16, 24, &layout) == null);
    {
        // EXPERT_TP4=1 (shards=4, n_experts_local=384) packs cleanly inside 384 slots/bank
        // (reclaiming 488 -> 384 slots/bank) and leaves untouched() false since slots == experts.
        const tp4_largest: usize = 4_328_192;
        for (&pages, 0..) |*p, i| p.* = if (i == 0) tp4_largest else 256 * (4800 + (i * 197) % 4500);
        const slots4 = (try PackedLoan.plan(4, 4, true, &pages, 384, 16, 24, &layout)).?;
        try std.testing.expect(slots4 >= 384 and slots4 < 488);
        var cursor4 = 17 * tp4_largest;
        for (layout, pages) |item, stride| {
            try std.testing.expectEqual(slots4, item.slots);
            try std.testing.expect(item.offset % 256 == 0 and item.offset + 16 * stride <= 17 * tp4_largest);
            try std.testing.expectEqual(cursor4, item.offset + item.base * stride);
            if (slots4 == 384) try std.testing.expect(!item.untouched(tp4_largest, 384));
            cursor4 += 24 * stride;
        }
        try std.testing.expect(2 * slots4 * tp4_largest >= cursor4);
    }
    try std.testing.expect(try PackedLoan.plan(4, 2, false, &pages, 192, 16, 24, &layout) == null);
    try std.testing.expect(try PackedLoan.plan(4, 2, true, &pages, 192, 16, 11, &layout) == null);
    pages[0] = 0;
    try std.testing.expectError(error.InvalidFitq2ExpertPlacement, PackedLoan.plan(4, 2, true, &pages, 192, 16, 24, &layout));
}

test "DecodeStage.adaptiveLoanGeneration and isHitInMask match HIP tag layout" {
    const gen: u64 = 7;
    const tag_gen = DecodeStage.adaptiveLoanGeneration(gen);
    try std.testing.expectEqual(@as(u64, 1) << 63 | (gen << 17), tag_gen);
    try std.testing.expectEqual(@as(u64, 0), tag_gen & 0x1ffff);
    var mask: [8]u64 = @splat(0);
    const eid: usize = 137;
    mask[eid >> 6] |= @as(u64, 1) << @intCast(eid & 63);
    try std.testing.expect(DecodeStage.isHitInMask(&mask, 137));
    try std.testing.expect(!DecodeStage.isHitInMask(&mask, 138));
    try std.testing.expect(!DecodeStage.isHitInMask(&mask, 512));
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
    var uneven_ram_mb: usize = 0;
    if (packed_prefix) |prefix| {
        if (prefix.len != page_bytes.len) return error.InvalidFitq2ExpertPlacement;
        var uneven = false;
        var host: usize = 0;
        for (prefix, page_bytes) |sizes, stride| {
            if (sizes.len >= expert_count or sizes.len + 1 < vram_slots) return error.InvalidFitq2ExpertPlacement;
            uneven = uneven or sizes.len + 1 != vram_slots;
            host = try std.math.add(usize, host, try std.math.mul(usize, expert_count - sizes.len - 1, stride));
        }
        if (uneven) uneven_ram_mb = try std.math.divCeil(usize, host, 1024 * 1024);
    }
    const pager = try allocator.create(pager_mod.MoeExpertPager);
    errdefer allocator.destroy(pager);
    pager.* = try pager_mod.MoeExpertPager.initStaged(allocator, device, q_copy, page_bytes.len, expert_count, page_bytes, .{
        .dev_idx = dev_idx,
        .vram_kind = mem_kind,
        .vram_slots_per_layer = if (packed_prefix != null) 1 else vram_slots,
        .ram_slots_per_layer = if (uneven_ram_mb != 0) 0 else expert_count - vram_slots,
        .ram_budget_mb = uneven_ram_mb,
        .min_slots_per_layer = 1,
        .shared_vram_slab = false,
        .non_inclusive = true,
        .fixed_resident_prefix_bytes = packed_prefix,
    });
    return pager;
}

pub const Bank = struct {
    // Set only for the split TP4 path. Sort and quantization need the
    // filtered router IDs and immutable signs, not the staged descriptors.
    deferred_gate: bool = false,
    gate_ready: ?hal.Signal = null,
    down_ready: ?hal.Signal = null,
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
    packed_loan: ?PackedLoan = null,
    loan_hot_ids: [abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS]u32 = @splat(abi.HIX2_MOE_SKIP_EID),
    /// Optional host-side `local_id -> pager page_idx` table (populated only when `cpuTailEnabled()`).
    host_page_ids: []const u32 = &.{},
    /// Optional 4-byte-aligned host copy of uniform layer `w13.sign_in` bits (populated only when `cpuTailEnabled()`).
    gate_up_sign_host: []align(4) const u8 = &.{},

    pub fn staged(self: Bank) Bank {
        var bank = self;
        bank.gate_up_descs_va = self.stage_gate_up_descs_va;
        bank.down_descs_va = self.stage_down_descs_va;
        return bank;
    }

    pub fn deinitCpuTailHostMeta(self: *Bank, allocator: std.mem.Allocator) void {
        if (self.host_page_ids.len > 0) allocator.free(self.host_page_ids);
        if (self.gate_up_sign_host.len > 0) allocator.free(self.gate_up_sign_host);
        self.host_page_ids = &.{};
        self.gate_up_sign_host = &.{};
    }
};

/// Process-local CLI override for `--cpu-tail` / `--no-cpu-tail` (set before workers start).
pub var cpu_tail_override: ?bool = null;

/// Reuses existing `HIX2_CPU_TAIL` knob (zero new env vars). Opt-in default OFF.
pub fn cpuTailEnabled() bool {
    if (cpu_tail_override) |v| return v;
    return util.env.parseBoolTrue(util.env.getSlice("HIX2_CPU_TAIL") orelse "0");
}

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
    comptime {
        std.debug.assert(abi.HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX >= 1 + max_slots + abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS);
        std.debug.assert(abi.HIX2_DS41_FITQ2_STAGE_PROFILE_WORDS > abi.HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX);
    }
    pub const max_pairs = abi.HIX2_DS41_FITQ2_STAGE_MAX_PAIRS;
    comptime {
        std.debug.assert(abi.HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX >= 1 + abi.HIX2_DS41_FITQ2_STAGE_MAX_SLOTS + abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS);
        std.debug.assert(copy_list_words > abi.HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX);
        std.debug.assert(copy_list_words >= 1 + max_slots + abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS);
    }
    const opts: hal.DispatchOpts = .{ .flush_doorbell = false };
    const ProfileDispatch = struct { list_va: u64, copy_start: *hal.Signal };
    const LoanCache = struct {
        prepare_kernel: hal.KernelDesc,
        copy_kernel: hal.KernelDesc,
        pipelined_copy_kernel: ?hal.KernelDesc,
        gate_copy: ?hal.KernelDesc,
        down_copy: ?hal.KernelDesc,
        adaptive_prepare_kernel: ?hal.KernelDesc,
        frequency_kernel: ?hal.KernelDesc,
        tag_stride: usize,
        tags_va: u64,
        layers: usize,
        kv: ?KvKernels = null,
    };
    const KvKernels = struct {
        prepare: hal.KernelDesc,
        prepare24: hal.KernelDesc,
        copy: hal.KernelDesc,
        gate_copy: hal.KernelDesc,
        down_copy: hal.KernelDesc,
        zero: hal.KernelDesc,
        tags_va: u64,

        const tag_bytes = KvLoan.max_slots * @sizeOf(u64);
    };

    /// Layer view of the lent contexts for one submission (independent page cap per slot).
    pub const KvPages = struct { va: [KvLoan.max_contexts]u64, generation: [KvLoan.max_contexts]u64, pages: [KvLoan.max_contexts]u8 };

    pub fn canLendKv(self: DecodeStage) bool {
        const cache = self.loan_cache orelse return false;
        return cache.kv != null;
    }

    /// Clear a reclaimed context before a conversation can use it.
    pub fn zero(self: DecodeStage, device: hal.DeviceHAL, q: hal.QueueHandle, va: u64, bytes: u64) !void {
        const kv = self.loan_cache.?.kv.?;
        std.debug.assert(va % 256 == 0 and bytes % 16 == 0);
        const args: abi.Hix2Ds41ZeroArgs = .{ .dst_va = va, .vectors = bytes / 16 };
        try device.submitKernelEx(q, kv.zero, .{ 512, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    prepare_kernel: hal.KernelDesc,
    copy_kernel: hal.KernelDesc,
    gate_up_descs_va: u64,
    down_descs_va: u64,
    copy_list_va: u64,
    loan_cache: ?LoanCache = null,
    partition_kernel: ?hal.KernelDesc = null,
    group24_kernel: ?hal.KernelDesc = null,
    prepare24_kernel: ?hal.KernelDesc = null,

    pub fn partition(self: DecodeStage, device: hal.DeviceHAL, q: hal.QueueHandle, bank: Bank, routes_va: u64, resident_va: u64, cold_va: u64, pairs: u32) !void {
        if (pairs == 0 or pairs > max_pairs or bank.cold_pages_va == 0 or resident_va == cold_va or resident_va == routes_va or cold_va == routes_va) return error.InvalidFitq2ExpertPlacement;
        const split: abi.Hix2Ds41Fitq2PartitionArgs = .{
            .routes_va = routes_va,
            .pages_va = bank.cold_pages_va,
            .resident_va = resident_va,
            .cold_va = cold_va,
            .experts = bank.n_experts_local,
            .pairs = pairs,
        };
        try device.submitKernelEx(q, self.partition_kernel orelse return error.MissingFitq2Kernels, .{ 1, 1, 1 }, .{ max_pairs, 1, 1 }, 0, std.mem.asBytes(&split), null, opts);
    }

    fn stride() usize {
        // The request can opt into LFU only if the server reserved counters.
        const enabled = util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_FREQUENCY") orelse "0");
        return abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS + @as(usize, if (enabled) 512 else 0);
    }

    /// Per-layer u64 stride in the loan tag/history buffer: 24 tag slots
    /// followed by one frequency-history entry per local expert.
    pub fn tagStride(experts: usize) usize {
        return abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS + experts;
    }

    pub fn scratchBytes(experts: usize, layers: usize) usize {
        const kv_bytes = if (KvLoan.configured() != 0) layers * KvKernels.tag_bytes + 64 else 0;
        const cache_bytes = if (hotLoanEnabled()) layers * tagStride(experts) * @sizeOf(u64) + 64 + kv_bytes else 0;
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
            const tag_stride = tagStride(experts);
            const tags = try allocator.alloc(u64, layers * tag_stride);
            defer allocator.free(tags);
            @memset(tags, 0);
            break :cache .{
                .prepare_kernel = try device.getKernel(module, "hix2_ds41_fitq2_decode_loan_prepare"),
                .copy_kernel = try device.getKernel(module, "hix2_ds41_fitq2_decode_loan_copy"),
                .gate_copy = device.getKernel(module, "hix2_ds41_fitq2_decode_loan_copy_gate") catch null,
                .down_copy = device.getKernel(module, "hix2_ds41_fitq2_decode_loan_copy_down") catch null,
                .pipelined_copy_kernel = device.getKernel(module, "hix2_ds41_fitq2_decode_loan_copy_pipelined") catch null,
                .adaptive_prepare_kernel = device.getKernel(module, "hix2_ds41_fitq2_decode_adaptive_loan_prepare") catch null,
                .frequency_kernel = if (stride() > abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS) try device.getKernel(module, "hix2_ds41_fitq2_decode_frequency_prepare") else null,
                .tag_stride = tag_stride,
                .tags_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(tags), 64)).va,
                .layers = layers,
                .kv = if (KvLoan.configured() != 0 and device.gfxTarget(dev_idx) == hal.parseGfxTarget("gfx1030")) kv: {
                    const kv_tags = try allocator.alloc(u64, layers * KvLoan.max_slots);
                    defer allocator.free(kv_tags);
                    @memset(kv_tags, 0);
                    break :kv .{
                        .prepare = try device.getKernel(module, "hix2_ds41_fitq2_kv_loan_prepare"),
                        .prepare24 = try device.getKernel(module, "hix2_ds41_fitq2_kv_loan_prepare24"),
                        .copy = try device.getKernel(module, "hix2_ds41_fitq2_kv_loan_copy"),
                        .gate_copy = try device.getKernel(module, "hix2_ds41_fitq2_kv_loan_copy_gate"),
                        .down_copy = try device.getKernel(module, "hix2_ds41_fitq2_kv_loan_copy_down"),
                        .zero = try device.getKernel(module, "hix2_ds41_zero"),
                        .tags_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(kv_tags), 64)).va,
                    };
                } else null,
            };
        } else null;
        return .{
            .prepare_kernel = try device.getKernel(module, "hix2_ds41_fitq2_decode_stage_prepare"),
            .copy_kernel = try device.getKernel(module, "hix2_ds41_fitq2_decode_stage_copy"),
            .gate_up_descs_va = (try arena.alloc(experts * @sizeOf(abi.Hix2FitqDesc), 64)).va,
            .down_descs_va = (try arena.alloc(experts * @sizeOf(abi.Hix2FitqDesc), 64)).va,
            .copy_list_va = (try arena.alloc(copy_list_words * @sizeOf(u32), 64)).va,
            .loan_cache = cache,
            .group24_kernel = if (util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_JOINT24") orelse "0")) device.getKernel(module, "hix2_ds41_fitq2_group24") catch null else null,
            .prepare24_kernel = if (util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_JOINT24") orelse "0")) device.getKernel(module, "hix2_ds41_fitq2_prepare24") catch null else null,
            .partition_kernel = if (device.gfxTarget(dev_idx) == hal.parseGfxTarget("gfx1030")) device.getKernel(module, "hix2_ds41_fitq2_partition") catch null else null,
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
        const base_hot = hotLoanSlots(0);
        const eff_hot = effectiveHotLoanSlots(loan_slots, cache.layers, default_single_slots, base_hot);
        const reserved = cache.layers *| (if (eff_hot > 0) eff_hot else base_hot);
        const stage_slots = selectStageSlotsWithReserved(pairs, loan_slots, reserved);
        return stage_slots +| reserved > loan_slots *| 2 and stage_slots > default_single_slots;
    }

    /// Matches `adaptive_loan_generation` in `hix2_kir_fitq2_stage.h`.
    pub fn adaptiveLoanGeneration(generation: u64) u64 {
        const mask: u64 = (@as(u64, 1) << 46) - 1;
        return (@as(u64, 1) << 63) | ((generation & mask) << 17);
    }

    pub fn isHitInMask(mask: *const [8]u64, local_eid: u32) bool {
        if (local_eid >= 512) return false;
        return (mask[local_eid >> 6] & (@as(u64, 1) << @intCast(local_eid & 63))) != 0;
    }

    /// Reads active `LoanCache` (+ optional `KvLoan`) VRAM-resident expert tags for `layer`
    /// into a 512-bit bitmask (`out_mask`) so hybrid CPU offloading never steals HBM2 hits.
    pub fn readLoanCachedMask(
        self: DecodeStage,
        device: hal.DeviceHAL,
        arena_buf: hal.GpuBuf,
        layer: u32,
        expected_loan_gen: u64,
        kv_pages: ?KvPages,
        out_mask: *[8]u64,
    ) !void {
        out_mask.* = @splat(0);
        const cache = self.loan_cache orelse return;
        if (layer >= cache.layers) return;
        const base_va = arena_buf.va;
        const arena_end = base_va + arena_buf.size;

        const tag_off_bytes = @as(u64, layer) * cache.tag_stride * @sizeOf(u64);
        const main_va = cache.tags_va + tag_off_bytes;
        const main_count: usize = abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS;
        const main_bytes = main_count * @sizeOf(u64);
        if (main_va >= base_va and main_va + main_bytes <= arena_end) {
            var main_tags: [abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS]u64 = undefined;
            try device.copyD2H(std.mem.sliceAsBytes(&main_tags), arena_buf, @intCast(main_va - base_va));
            const want_gen = adaptiveLoanGeneration(expected_loan_gen);
            for (main_tags) |tag| {
                if ((tag & ~@as(u64, 0x1ffff)) == want_gen) {
                    const eid: usize = @intCast(tag & 511);
                    out_mask[eid >> 6] |= @as(u64, 1) << @intCast(eid & 63);
                }
            }
        }
        if (cache.kv) |kv| {
            if (kv_pages) |kp| {
                const kv_va = kv.tags_va + @as(u64, layer) * KvKernels.tag_bytes;
                if (kv_va >= base_va and kv_va + KvKernels.tag_bytes <= arena_end) {
                    var kv_tags: [KvLoan.max_slots]u64 = undefined;
                    try device.copyD2H(std.mem.sliceAsBytes(&kv_tags), arena_buf, @intCast(kv_va - base_va));
                    for (kv_tags, 0..) |tag, extra| {
                        const ctx_idx = extra / @as(usize, KvLoan.max_pages);
                        const page_idx = extra % @as(usize, KvLoan.max_pages);
                        if (ctx_idx >= KvLoan.max_contexts or kp.va[ctx_idx] == 0 or page_idx >= kp.pages[ctx_idx]) continue;
                        const want_gen = adaptiveLoanGeneration(kp.generation[ctx_idx]);
                        if ((tag & ~@as(u64, 0x1ffff)) == want_gen) {
                            const eid: usize = @intCast(tag & 511);
                            out_mask[eid >> 6] |= @as(u64, 1) << @intCast(eid & 63);
                        }
                    }
                }
            }
        }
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
        return self.submitWithOptions(device, q, bank, loan, eids_va, pairs, .{}, null, null);
    }

    pub fn submitWithOptions(
        self: DecodeStage,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        bank: Bank,
        loan: pager_mod.MoeExpertPager.PrefillBankLoan,
        eids_va: u64,
        pairs: u32,
        options: DecodeStageOverlap.Options,
        profile: ?ProfileDispatch,
        fences: ?*DecodeStageOverlap.Fences,
    ) !Bank {
        const wide = pairs > max_pairs;
        if (bank.cold_pages_va == 0 or (wide and (pairs > 144 or self.prepare24_kernel == null or !options.adaptive_loan or options.frequency))) return bank;
        const base_hot = hotLoanSlots(bank.ep_rank);
        const eff_hot = if (bank.packed_loan != null)
            base_hot
        else if (self.loan_cache) |cache|
            if (bank.loan_cache_layer < cache.layers)
                effectiveHotLoanSlots(loan.slots, cache.layers, default_single_slots, base_hot)
            else
                0
        else
            0;
        const reserved = if (self.loan_cache) |cache|
            if (bank.loan_cache_layer < cache.layers) cache.layers *| (if (eff_hot > 0) eff_hot else base_hot) else 0
        else
            0;
        var args: abi.Hix2Ds41Fitq2DecodeStageArgs = .{
            .routes_va = eids_va,
            .pages_va = bank.cold_pages_va,
            .source_w13_va = bank.gate_up_descs_va,
            .source_w2_va = bank.down_descs_va,
            .staged_w13_va = self.gate_up_descs_va,
            .staged_w2_va = self.down_descs_va,
            .scratch_va = loan.va,
            .copy_list_va = if (profile) |p| p.list_va else self.copy_list_va,
            .experts = bank.n_experts_local,
            .pairs = pairs,
            .stage_slots = if (util.env.fitq2_preset.active == .off) selectStageSlotsWithReserved(pairs, loan.slots, reserved) else @intCast(@min(decodeStageSlots(), loan.slots)),
            .slot_bytes = @intCast(loan.slot_bytes),
        };
        const n_hot: u32 = if (bank.packed_loan) |item| item.hot else if (eff_hot > 0) eff_hot else base_hot;
        if (bank.packed_loan) |item| {
            if (args.stage_slots != 16 or !PackedLoan.validWidth(n_hot) or item.slots != loan.slots or
                item.stride > loan.slot_bytes or item.base < args.stage_slots or
                @as(u64, item.offset) + (@as(u64, item.base) + n_hot) * item.stride > 2 * loan.slots * loan.slot_bytes)
                return error.InvalidFitq2ExpertPlacement;
            args.scratch_va += item.offset;
            args.slot_bytes = item.stride;
        }
        const use_cache = if (self.loan_cache) |cache|
            (bank.packed_loan != null or (eff_hot > 0 and bank.n_experts_local <= cache.tag_stride - abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS)) and
                bank.loan_cache_layer < cache.layers and
                (bank.packed_loan != null or args.stage_slots + cache.layers * n_hot <= 2 * loan.slots)
        else
            false;
        if (wide and !use_cache) return bank;
        var split = false;
        if (use_cache) {
            const cache = self.loan_cache.?;
            const tag_offset: u64 = @as(u64, bank.loan_cache_layer) * cache.tag_stride;
            const cache_args: abi.Hix2Ds41Fitq2DecodeLoanArgs = .{
                .stage = args,
                .tags_va = cache.tags_va + tag_offset * @sizeOf(u64),
                // Separate adaptive tag namespace for physical pages outside
                // all possible prefill writes. Changing modes forces misses.
                .generation = if (options.preserve_hot and options.adaptive_loan and !options.frequency and
                    bank.packed_loan != null and bank.packed_loan.?.untouched(loan.slot_bytes, bank.n_experts_local))
                    (@as(u64, 1) << 45)
                else
                    loan.generation,
                .hot_ids = bank.loan_hot_ids,
                .slot_base = if (bank.packed_loan) |item| item.base else args.stage_slots + bank.loan_cache_layer * n_hot,
                .hot_slots = n_hot,
                .control = @as(u32, options.min_uses) | (if (profile != null) @as(u32, abi.HIX2_DS41_FITQ2_STAGE_PROFILE_FLAG) else 0),
            };
            // limit workgroups parked on host reads during the shared FFN.
            // Each CTA strides by gridDim.y. Keep several independent vector
            // loads in flight per lane when the copy grid is small.
            const blocks: u32 = switch (options.copy_blocks) {
                1, 2, 4, 8 => options.copy_blocks,
                else => 16,
            };
            const copy_kernel = if (options.pipelined_copy or (!options.gate_first and blocks < 16))
                cache.pipelined_copy_kernel orelse return error.MissingFitq2Kernels
            else
                cache.copy_kernel;
            if (options.adaptive_loan and bank.n_experts_local > 512) return error.InvalidFitq2ExpertPlacement;
            if (options.frequency and !options.adaptive_loan) return error.InvalidFitq2ExpertPlacement;
            // Extra pages in idle KV contexts. Only the plain adaptive LRU path
            // knows them. Every other path keeps using the bank slots alone.
            const kv_pages: ?KvPages = if (cache.kv != null and bank.packed_loan != null and options.adaptive_loan and
                !options.frequency and !options.pipelined_copy and args.stage_slots == 16) options.kv_pages else null;
            if (kv_pages) |pages| {
                const kv = cache.kv.?;
                const kv_args: abi.Hix2Ds41Fitq2KvLoanArgs = .{
                    .loan = cache_args,
                    .kv_tags_va = kv.tags_va + @as(u64, bank.loan_cache_layer) * KvKernels.tag_bytes,
                    .kv_va = pages.va,
                    .kv_generation = pages.generation,
                    .kv_pages = pages.pages,
                    .pad0 = 0,
                };
                const slots = args.stage_slots + n_hot + KvLoan.max_slots;
                try device.submitKernelEx(q, if (wide) kv.prepare24 else kv.prepare, .{ 1, 1, 1 }, .{ if (wide) 160 else max_pairs, 1, 1 }, 0, std.mem.asBytes(&kv_args), null, opts);
                if (options.capture) |cap| try cap.record(bank.loan_cache_layer, true, options.preserve_hot);
                if (profile) |p| try device.submitBarrierEx(q, &.{}, p.copy_start, .{ .flush_doorbell = false });
                split = options.gate_first and fences != null;
                if (split) {
                    const gate_blocks: u32 = if (!options.verify_pipe) blocks else if (options.limit_gate) 4 else 16;
                    try device.submitKernelEx(q, kv.gate_copy, .{ slots, gate_blocks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kv_args), null, opts);
                    if (options.capture) |cap| try cap.record(bank.loan_cache_layer, true, options.preserve_hot);
                    try device.submitBarrierEx(q, &.{}, &fences.?.gate_ready, .{
                        .barrier = true,
                        .acquire = .system,
                        .release = .system,
                        .flush_doorbell = options.capture == null,
                        .preserve_signal_on_capture = options.capture != null,
                    });
                    try device.submitKernelEx(q, kv.down_copy, .{ slots, blocks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kv_args), null, opts);
                    if (options.capture) |cap| try cap.record(bank.loan_cache_layer, true, options.preserve_hot);
                } else {
                    try device.submitKernelEx(q, kv.copy, .{ slots, blocks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kv_args), null, opts);
                    if (options.capture) |cap| try cap.record(bank.loan_cache_layer, true, options.preserve_hot);
                }
                return self.stagedBank(bank, split, options.verify_pipe, fences);
            }
            const prepare_kernel = if (wide) self.prepare24_kernel.? else if (options.frequency and cache.frequency_kernel != null)
                cache.frequency_kernel.?
            else if (options.adaptive_loan)
                cache.adaptive_prepare_kernel orelse return error.MissingFitq2Kernels
            else
                cache.prepare_kernel;
            try device.submitKernelEx(q, prepare_kernel, .{ 1, 1, 1 }, .{ if (wide) 160 else max_pairs, 1, 1 }, 0, std.mem.asBytes(&cache_args), null, opts);
            if (options.capture) |cap| try cap.record(bank.loan_cache_layer, false, options.preserve_hot);
            if (profile) |p| try device.submitBarrierEx(q, &.{}, p.copy_start, .{ .flush_doorbell = false });
            split = options.gate_first and !options.pipelined_copy and fences != null;
            if (split) {
                const gate = cache.gate_copy orelse return error.MissingFitq2Kernels;
                const down = cache.down_copy orelse return error.MissingFitq2Kernels;
                // In the deferred TP4 path vary only gate parallelism, preserving
                // the slot map, data, down transfer width and both queue fences.
                const gate_blocks: u32 = if (!options.verify_pipe) blocks else if (options.limit_gate) 4 else 16;
                try device.submitKernelEx(q, gate, .{ args.stage_slots + n_hot, gate_blocks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cache_args), null, opts);
                if (options.capture) |cap| try cap.record(bank.loan_cache_layer, false, options.preserve_hot);
                try device.submitBarrierEx(q, &.{}, &fences.?.gate_ready, .{
                    .barrier = true,
                    .acquire = .system,
                    .release = .system,
                    .flush_doorbell = options.capture == null,
                    .preserve_signal_on_capture = options.capture != null,
                });
                try device.submitKernelEx(q, down, .{ args.stage_slots + n_hot, blocks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cache_args), null, opts);
                if (options.capture) |cap| try cap.record(bank.loan_cache_layer, false, options.preserve_hot);
            } else {
                try device.submitKernelEx(q, copy_kernel, .{ args.stage_slots + n_hot, blocks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cache_args), null, opts);
                if (options.capture) |cap| try cap.record(bank.loan_cache_layer, false, options.preserve_hot);
            }
        } else {
            try device.submitKernelEx(q, self.prepare_kernel, .{ 1, 1, 1 }, .{ max_pairs, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
            try device.submitKernelEx(q, self.copy_kernel, .{ args.stage_slots, 16, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
        }
        return self.stagedBank(bank, split, options.verify_pipe, fences);
    }

    fn stagedBank(self: DecodeStage, bank: Bank, split: bool, verify_pipe: bool, fences: ?*DecodeStageOverlap.Fences) Bank {
        var result = bank;
        if (split) {
            result.deferred_gate = verify_pipe;
            result.gate_ready = fences.?.gate_ready;
            result.down_ready = fences.?.weights_ready;
        }
        result.gate_up_descs_va = self.gate_up_descs_va;
        result.down_descs_va = self.down_descs_va;
        return result;
    }
};

pub fn verifyPipeEligible(world: usize, gfx1030: bool, rows: u32, gate: bool, profile: bool, masked: bool) bool {
    return gate and world == 4 and gfx1030 and rows >= 2 and rows <= 24 and !profile and !masked;
}

test "deepseek41 FITQ2 verifier pipeline keeps the TP8 and profiling fences" {
    for ([_]u32{ 2, 4, 6, 12, 20, 24 }) |rows| {
        try std.testing.expect(verifyPipeEligible(4, true, rows, true, false, false));
        try std.testing.expect(!verifyPipeEligible(8, true, rows, true, false, false));
        try std.testing.expect(!verifyPipeEligible(2, true, rows, true, false, false));
        try std.testing.expect(!verifyPipeEligible(4, false, rows, true, false, false));
        try std.testing.expect(!verifyPipeEligible(4, true, rows, false, false, false));
        try std.testing.expect(!verifyPipeEligible(4, true, rows, true, true, false));
        try std.testing.expect(!verifyPipeEligible(4, true, rows, true, false, true));
    }
    for ([_]u32{ 0, 1, 25, 4096 }) |rows| try std.testing.expect(!verifyPipeEligible(4, true, rows, true, false, false));
}

pub fn allowMaskedTransfers(world: usize, backend: hal.BackendKind, gfx1030: bool, enabled: bool) bool {
    return enabled and world == 4 and gfx1030 and backend == .kfd_aql;
}

test "deepseek41 FITQ2 alternate transfer queue eligibility" {
    try std.testing.expect(allowMaskedTransfers(4, .kfd_aql, true, true));
    try std.testing.expect(!allowMaskedTransfers(8, .kfd_aql, true, true));
    try std.testing.expect(!allowMaskedTransfers(4, .kfd_aql, false, true));
    try std.testing.expect(!allowMaskedTransfers(4, .kfd_aql, true, false));
    try std.testing.expect(!allowMaskedTransfers(4, .metal, true, true));
}

// Reserve no additional hardware queue for this policy. The dedicated
// queue only runs decode staging. All route and weight dependencies stay
// on the original queue pair, including split gate/down verification.
pub const DecodeCopyPolicy = enum {
    normal,
    alternate,
    single8,
    single24,

    pub fn choose(world: usize, backend: hal.BackendKind, gfx1030: bool, alternate: bool, cus: []const u8) !DecodeCopyPolicy {
        if (!allowMaskedTransfers(world, backend, gfx1030, true)) return .normal;
        if (std.mem.eql(u8, cus, "0")) return if (alternate) .alternate else .normal;
        if (alternate) return error.ConflictingDecodeCopyQueues;
        if (std.mem.eql(u8, cus, "8")) return .single8;
        if (std.mem.eql(u8, cus, "24")) return .single24;
        return error.InvalidDecodeCopyCUs;
    }

    fn mask(self: DecodeCopyPolicy) ?[]const u8 {
        return switch (self) {
            .normal, .alternate => null,
            .single8 => "0xff",
            .single24 => "0xffffff",
        };
    }
};

test "deepseek41 FITQ2 single decode transfer queue is explicit and keeps TP8 unmasked" {
    const P = DecodeCopyPolicy;
    for ([_]usize{ 1, 2, 8 }) |world| {
        for ([_][]const u8{ "0", "8", "24", "bad" }) |raw|
            try std.testing.expectEqual(P.normal, try P.choose(world, .kfd_aql, true, true, raw));
    }
    try std.testing.expectEqual(P.normal, try P.choose(4, .metal, true, false, "8"));
    try std.testing.expectEqual(P.normal, try P.choose(4, .kfd_aql, false, false, "24"));
    try std.testing.expectEqual(P.normal, try P.choose(4, .kfd_aql, true, false, "0"));
    try std.testing.expectEqual(P.alternate, try P.choose(4, .kfd_aql, true, true, "0"));
    try std.testing.expect(P.normal.mask() == null and P.alternate.mask() == null);
    try std.testing.expectError(error.ConflictingDecodeCopyQueues, P.choose(4, .kfd_aql, true, true, "8"));
    try std.testing.expectError(error.InvalidDecodeCopyCUs, P.choose(4, .kfd_aql, true, false, "16"));
    for ([_][]const u8{ "8", "24" }, [_]u8{ 8, 24 }) |raw, count| {
        const policy = try P.choose(4, .kfd_aql, true, false, raw);
        try std.testing.expectEqual(count, @as(u8, @popCount(try std.fmt.parseInt(u32, policy.mask().?, 0))));
    }
}

pub const StageGraphPatch = struct {
    ka_off: u32,
    layer: u8,
    has_kv_loan: bool,
    preserve_hot: bool,
};

pub const StageGraphCapture = struct {
    transfer_graph: *const aql_graph.AqlGraph,
    patches: *std.ArrayList(StageGraphPatch),

    pub fn record(self: StageGraphCapture, layer: u32, has_kv_loan: bool, preserve_hot: bool) !void {
        try self.patches.append(self.transfer_graph.allocator, .{
            .ka_off = self.transfer_graph.last_ka_off,
            .layer = @intCast(layer),
            .has_kv_loan = has_kv_loan,
            .preserve_hot = preserve_hot,
        });
    }
};

/// Patches dynamic loan-generation and optional idle-KV-loan page descriptors
/// inside a captured `fitq2_decode_stage` transfer-queue AQL graph kernarg slot.
pub fn patchStageGraphArgs(
    hp: [*]u8,
    p: StageGraphPatch,
    loan_generation: u64,
    kv_pages: ?DecodeStage.KvPages,
) void {
    const eff_gen: u64 = if (p.preserve_hot) (@as(u64, 1) << 45) else loan_generation;
    const rel_gen_off: u32 = if (p.has_kv_loan)
        @offsetOf(abi.Hix2Ds41Fitq2KvLoanArgs, "loan") + @offsetOf(abi.Hix2Ds41Fitq2DecodeLoanArgs, "generation")
    else
        @offsetOf(abi.Hix2Ds41Fitq2DecodeLoanArgs, "generation");
    const gen_off = p.ka_off + rel_gen_off;
    @memcpy(hp[gen_off..][0..@sizeOf(u64)], std.mem.asBytes(&eff_gen));
    if (p.has_kv_loan) {
        const va_off = p.ka_off + @offsetOf(abi.Hix2Ds41Fitq2KvLoanArgs, "kv_va");
        const kg_off = p.ka_off + @offsetOf(abi.Hix2Ds41Fitq2KvLoanArgs, "kv_generation");
        const pg_off = p.ka_off + @offsetOf(abi.Hix2Ds41Fitq2KvLoanArgs, "kv_pages");
        if (kv_pages) |kp| {
            @memcpy(hp[va_off..][0..@sizeOf(@TypeOf(kp.va))], std.mem.asBytes(&kp.va));
            @memcpy(hp[kg_off..][0..@sizeOf(@TypeOf(kp.generation))], std.mem.asBytes(&kp.generation));
            @memcpy(hp[pg_off..][0..@sizeOf(@TypeOf(kp.pages))], std.mem.asBytes(&kp.pages));
        } else {
            const zero_va: [KvLoan.max_contexts]u64 = @splat(0);
            const zero_gen: [KvLoan.max_contexts]u64 = @splat(0);
            const zero_pages: u32 = 0;
            @memcpy(hp[va_off..][0..@sizeOf(@TypeOf(zero_va))], std.mem.asBytes(&zero_va));
            @memcpy(hp[kg_off..][0..@sizeOf(@TypeOf(zero_gen))], std.mem.asBytes(&zero_gen));
            @memcpy(hp[pg_off..][0..@sizeOf(@TypeOf(zero_pages))], std.mem.asBytes(&zero_pages));
        }
    }
}

pub const DecodeStageOverlap = struct {
    pub const Options = struct {
        min_uses: u8 = 1,
        sample: bool = false,
        mask_copy: bool = false,
        copy_blocks: u8 = 16,
        pipelined_copy: bool = false,
        gate_first: bool = false,
        verify_pipe: bool = false,
        limit_gate: bool = false,
        adaptive_loan: bool = false,
        preserve_hot: bool = false,
        frequency: bool = false,
        kv_pages: ?DecodeStage.KvPages = null,
        capture: ?StageGraphCapture = null,
    };
    const Fences = struct { routes_ready: hal.Signal, gate_ready: hal.Signal, weights_ready: hal.Signal };
    const LayerProfile = struct {
        copy_start: hal.Signal,
        wait_start: hal.Signal,
        wait_end: hal.Signal,
        hot: u32 = 24,
        active: bool = false,
    };
    const List = [abi.HIX2_DS41_FITQ2_STAGE_PROFILE_WORDS]u32;
    const Profile = struct {
        layers: []LayerProfile,
        lists_gpu: hal.GpuBuf,
        lists_host: []List,
    };

    queue: hal.QueueHandle,
    masked_queue: ?hal.QueueHandle = null,
    fences: []Fences,
    profile: ?Profile = null,

    pub fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_idx: u32, layers: usize) !DecodeStageOverlap {
        return initForRunner(allocator, device, dev_idx, layers, .normal);
    }

    pub fn initForRunner(allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_idx: u32, layers: usize, policy: DecodeCopyPolicy) !DecodeStageOverlap {
        const extra = if (policy == .alternate and @import("builtin").os.tag == .linux) blk: {
            const kfd = @import("../../hal/kfd_aql.zig").KfdAql.fromNativeHal(device) orelse return error.Unsupported;
            const q = try kfd.createPrefillQueue(dev_idx, "0xff");
            std.debug.print("[fitq2-mask] dev={d} copy_cus=8\n", .{dev_idx});
            break :blk q;
        } else null;
        errdefer if (extra) |q| device.destroyQueue(q);
        const queue = if (policy.mask()) |mask| blk: {
            if (@import("builtin").os.tag != .linux) return error.Unsupported;
            const kfd = @import("../../hal/kfd_aql.zig").KfdAql.fromNativeHal(device) orelse return error.Unsupported;
            const q = try kfd.createPrefillQueue(dev_idx, mask);
            std.debug.print("[fitq2-copy-queue] dev={d} mask={s} queues=1\n", .{ dev_idx, mask });
            break :blk q;
        } else try device.createQueue(dev_idx, .normal);
        errdefer device.destroyQueue(queue);
        const fences = try allocator.alloc(Fences, layers);
        errdefer allocator.free(fences);
        var initialized: usize = 0;
        errdefer for (fences[0..initialized]) |pair| {
            device.freeSignal(dev_idx, pair.gate_ready);
            device.freeSignal(dev_idx, pair.weights_ready);
            device.freeSignal(dev_idx, pair.routes_ready);
        };
        for (fences) |*pair| {
            const routes_ready = try device.allocSignal(dev_idx);
            errdefer device.freeSignal(dev_idx, routes_ready);
            const gate_ready = try device.allocSignal(dev_idx);
            errdefer device.freeSignal(dev_idx, gate_ready);
            pair.* = .{ .routes_ready = routes_ready, .gate_ready = gate_ready, .weights_ready = try device.allocSignal(dev_idx) };
            initialized += 1;
        }
        const env = util.env;
        const profile = if (device.vtable.readSignalTs != null and
            env.parseBoolTrue(env.getSlice(env.Names.ds41_fitq2_transfer_profile) orelse "0"))
            try initProfile(allocator, device, dev_idx, layers)
        else
            null;
        // The copy queue is separate from the profiled compute queue.
        if (profile != null) device.setQueueProfiling(queue, true);
        if (profile != null) {
            if (extra) |q| device.setQueueProfiling(q, true);
        }
        return .{ .queue = queue, .masked_queue = extra, .fences = fences, .profile = profile };
    }

    fn initProfile(allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_idx: u32, layers: usize) !Profile {
        const lists_gpu = try device.allocMem(dev_idx, layers * @sizeOf(List), .device_cached);
        errdefer device.freeMem(lists_gpu);
        const lists_host = try allocator.alloc(List, layers);
        errdefer allocator.free(lists_host);
        @memset(lists_host, @splat(0));
        try device.copyH2D(lists_gpu, 0, std.mem.sliceAsBytes(lists_host));
        const records = try allocator.alloc(LayerProfile, layers);
        errdefer allocator.free(records);
        var initialized: usize = 0;
        errdefer for (records[0..initialized]) |record| freeProfileSignals(device, dev_idx, record);
        for (records) |*record| {
            const copy_start = try device.allocSignal(dev_idx);
            errdefer device.freeSignal(dev_idx, copy_start);
            const wait_start = try device.allocSignal(dev_idx);
            errdefer device.freeSignal(dev_idx, wait_start);
            record.* = .{ .copy_start = copy_start, .wait_start = wait_start, .wait_end = try device.allocSignal(dev_idx) };
            initialized += 1;
        }
        return .{ .layers = records, .lists_gpu = lists_gpu, .lists_host = lists_host };
    }

    fn freeProfileSignals(device: hal.DeviceHAL, dev_idx: u32, record: LayerProfile) void {
        device.freeSignal(dev_idx, record.wait_end);
        device.freeSignal(dev_idx, record.wait_start);
        device.freeSignal(dev_idx, record.copy_start);
    }

    pub fn deinit(self: DecodeStageOverlap, allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_idx: u32) void {
        device.destroyQueue(self.queue);
        if (self.masked_queue) |q| device.destroyQueue(q);
        if (self.profile) |profile| {
            for (profile.layers) |record| freeProfileSignals(device, dev_idx, record);
            allocator.free(profile.layers);
            device.freeMem(profile.lists_gpu);
            allocator.free(profile.lists_host);
        }
        for (self.fences) |pair| {
            device.freeSignal(dev_idx, pair.gate_ready);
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
        return self.beginWithOptions(device, compute_q, layer, stage, bank, loan, routes_va, pairs, .{});
    }

    pub fn beginWithOptions(
        self: DecodeStageOverlap,
        device: hal.DeviceHAL,
        compute_q: hal.QueueHandle,
        layer: usize,
        stage: DecodeStage,
        bank: Bank,
        loan: pager_mod.MoeExpertPager.PrefillBankLoan,
        routes_va: u64,
        pairs: u32,
        options: Options,
    ) !Bank {
        // Per-layer signals avoid rearming a dependency while the previous layer
        // still owns its packets. The forward finishes before entering the next turn.
        const transfer = if (options.mask_copy) self.masked_queue orelse self.queue else self.queue;
        const fences = &self.fences[layer];
        const capturing = options.capture != null;
        try device.submitBarrierEx(compute_q, &.{}, &fences.routes_ready, .{
            .barrier = true,
            .acquire = .system,
            .release = .system,
            .flush_doorbell = !capturing,
            .preserve_signal_on_capture = capturing,
        });
        try device.submitBarrierEx(transfer, &.{fences.routes_ready}, null, .{ .acquire = .system, .flush_doorbell = false });
        const dispatch_profile: ?DecodeStage.ProfileDispatch = if (self.profile) |profile| blk: {
            const record = &profile.layers[layer];
            record.hot = if (bank.packed_loan) |item| item.hot else hotLoanSlots(bank.ep_rank);
            // Same condition as the submission below. The extra admissions follow the bank's.
            if (options.kv_pages != null and bank.packed_loan != null and options.adaptive_loan and !options.frequency and
                !options.pipelined_copy and stage.canLendKv()) record.hot += KvLoan.max_slots;
            record.active = options.sample and (pairs <= DecodeStage.max_pairs or (stage.prepare24_kernel != null and options.adaptive_loan and !options.frequency)) and stage.loan_cache != null and
                (bank.packed_loan != null or stage.loan_cache.?.layers * hotLoanSlots(bank.ep_rank) + @min(decodeStageSlots(), loan.slots) <= 2 * loan.slots);
            break :blk if (record.active)
                .{ .list_va = profile.lists_gpu.va + layer * @sizeOf(List), .copy_start = &record.copy_start }
            else
                null;
        } else null;
        const staged = try stage.submitWithOptions(device, transfer, bank, loan, routes_va, pairs, options, dispatch_profile, fences);
        try device.submitBarrierEx(transfer, &.{}, &fences.weights_ready, .{
            .barrier = true,
            .acquire = .system,
            .release = .system,
            .flush_doorbell = !capturing,
            .preserve_signal_on_capture = capturing,
        });
        return staged;
    }

    pub fn depend(self: DecodeStageOverlap, device: hal.DeviceHAL, compute_q: hal.QueueHandle, layer: usize) !void {
        return self.dependGate(device, compute_q, layer, null);
    }

    pub fn dependGate(self: DecodeStageOverlap, device: hal.DeviceHAL, compute_q: hal.QueueHandle, layer: usize, gate_ready: ?hal.Signal) !void {
        const record = if (self.profile) |profile| if (profile.layers[layer].active) &profile.layers[layer] else null else null;
        if (record) |r| try device.submitBarrierEx(compute_q, &.{}, &r.wait_start, .{ .flush_doorbell = false });
        try device.submitBarrierEx(compute_q, &.{gate_ready orelse self.fences[layer].weights_ready}, null, .{ .acquire = .system, .flush_doorbell = false });
        if (record) |r| try device.submitBarrierEx(compute_q, &.{}, &r.wait_end, .{ .flush_doorbell = false });
    }

    pub fn report(self: DecodeStageOverlap, device: hal.DeviceHAL, rank: usize, rows: u32, position: u32, min_uses: u8, marks: []const hal.Signal, buckets: []const u8) !void {
        const profile = self.profile orelse return;
        try device.copyD2H(std.mem.sliceAsBytes(profile.lists_host), profile.lists_gpu, 0);
        const emit_ids = util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_MISS_IDS") orelse "0") and wideLoanEnabled() and !rankCacheEnabled() and hotLoanSlots(rank) == 24;
        var bytes: u64 = 0;
        var copy_ticks: u64 = 0;
        var wait_ticks: u64 = 0;
        var layers: usize = 0;
        var copy_samples: usize = 0;
        var wait_samples: usize = 0;
        var next: usize = 0;
        for (profile.layers, profile.lists_host, self.fences, 0..) |*record, list, *fences, li| {
            // Match the end of attention reduction, shared FFN, MoE and final
            // reduction. Advance even for inactive layers. Keep timestamps on
            // one device: the different GPU clocks need not have equal offsets.
            while (next < buckets.len and buckets[next] != 5) next += 1;
            const first = next;
            const complete = first + 4 <= marks.len and first + 4 <= buckets.len and
                std.mem.eql(u8, buckets[first..][0..4], &.{ 5, 6, 7, 8 });
            if (next < buckets.len) next += 1;
            if (!record.active) continue;
            record.active = false;
            layers += 1;
            bytes += list[abi.HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX];
            // First 16 entries are transient, then live admissions. Unused
            // admission slots carry the skip sentinel. Log only expert IDs.
            if (emit_ids and list[0] <= 16) {
                var ids: [40 + KvLoan.max_slots]u32 = undefined;
                const count = list[0];
                @memcpy(ids[0..count], list[1..][0..count]);
                var total: usize = count;
                for (list[17..][0..record.hot]) |id| {
                    if (id >= 512) continue;
                    ids[total] = id;
                    total += 1;
                }
                std.debug.print("[fitq2-misses] r={d} layer={d} transient={d} ids={any}\n", .{ rank, li, count, ids[0..total] });
            }
            const copy_start = device.readSignalTs(&record.copy_start).end_ts;
            const copy_end = device.readSignalTs(&fences.weights_ready).end_ts;
            if (copy_start != 0 and copy_end > copy_start) {
                copy_ticks += copy_end - copy_start;
                copy_samples += 1;
            }
            const wait_start = device.readSignalTs(&record.wait_start).end_ts;
            const wait_end = device.readSignalTs(&record.wait_end).end_ts;
            if (complete) {
                const end = struct {
                    fn at(d: hal.DeviceHAL, sig: *const hal.Signal) u64 {
                        return d.readSignalTs(sig).end_ts;
                    }
                }.at;
                std.debug.print("[FITQ2-PATH] r={d} pos={d} layer={d} bytes={d} attn_done={d} routes={d} copy_start={d} copy_end={d} shared={d} wait_start={d} wait_end={d} moe={d} done={d}\n", .{
                    rank,                           position,                          li,         list[abi.HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX],
                    end(device, &marks[first]),     end(device, &fences.routes_ready), copy_start, copy_end,
                    end(device, &marks[first + 1]), wait_start,                        wait_end,   end(device, &marks[first + 2]),
                    end(device, &marks[first + 3]),
                });
            }
            if (wait_start != 0 and wait_end > wait_start) {
                wait_ticks += wait_end - wait_start;
                wait_samples += 1;
            }
        }
        const ticks_per_ms: f64 = @floatFromInt(hal.GPU_TICK_HZ / 1000);
        std.debug.print("[FITQ2-XFER r={d} m={d} pos={d} min_uses={d}] layers={d} bytes={d} copy_samples={d} wait_samples={d} copy_ms={d:.3} wait_ms={d:.3}\n", .{
            rank,                                               rows,                                               position, min_uses, layers, bytes, copy_samples, wait_samples,
            @as(f64, @floatFromInt(copy_ticks)) / ticks_per_ms, @as(f64, @floatFromInt(wait_ticks)) / ticks_per_ms,
        });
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

    fn maxCtas(self: GroupedTiles, pairs: u32, experts: u32) u32 {
        const bm = self.rows;
        const padding = @as(u64, bm - 1) * @min(pairs, experts);
        return @intCast((pairs + padding) / bm);
    }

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

test "deepseek41 FITQ2 expert grid is opt-in for gfx1030 TP4 only" {
    for ([_]usize{ 1, 2, 4, 8 }) |world| {
        for (0..26) |rows| {
            const m: u32 = @intCast(rows);
            const expected: u32 = if (world == 4 and m >= 5 and m <= 24) 48 else 8;
            try std.testing.expectEqual(expected, VerifyGroups.gridHeight(true, world, true, m));
            try std.testing.expectEqual(@as(u32, 8), VerifyGroups.gridHeight(false, world, true, m));
            try std.testing.expectEqual(@as(u32, 8), VerifyGroups.gridHeight(true, world, false, m));
        }
    }
    for ([_]usize{ 8, 48 }) |height| {
        var owners: [144]u8 = @splat(0);
        for (0..height) |y| {
            var group = y;
            while (group < owners.len) : (group += height) owners[group] += 1;
        }
        for (owners) |count| try std.testing.expectEqual(@as(u8, 1), count);
    }
}

pub const VerifyGroups = struct {
    split4: bool = false,
    compact: bool = false,
    grid_y: u32 = 8,
    groups_va: u64,
    num_uniq_va: u64,
    tokens: u32,

    pub fn gridHeight(enabled: bool, world: usize, gfx1030: bool, tokens: u32) u32 {
        return if (enabled and world == 4 and gfx1030 and tokens >= 5 and tokens <= 24) 48 else 8;
    }

    pub fn sort(
        self: VerifyGroups,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        kernel: hal.KernelDesc,
        eids_va: u64,
        top_k: u32,
        expert_count: u32,
    ) !void {
        std.debug.assert(self.tokens >= 2 and self.tokens <= 24 and self.tokens * top_k <= 144);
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
        try device.submitKernelEx(q, kernel, .{ 1, 1, 1 }, .{ if (args.pairs > 128) 160 else 64, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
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
        const ql = self.kernels.selectQuantA8Blk128(tokens, hidden, bank.gate_up_rot_in);
        try device.submitKernelEx(q, ql.kd, ql.grid, ql.block, ql.lds, std.mem.asBytes(&quant), null, .{
            .barrier = !(bank.deferred_gate and dispatch == .grouped_verify),
            .flush_doorbell = false,
        });
        if (bank.deferred_gate) {
            // The next GEMV is ordered after both the sort and quantization.
            // Acquire the transfer queue before dereferencing any page.
            const signal = bank.gate_ready orelse return error.InvalidFitq2ExpertPlacement;
            try device.submitBarrierEx(q, &.{signal}, null, .{ .acquire = .system, .flush_doorbell = false });
        }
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

        // SwiGLU consumes the down matrix input signs, so acquire its copy here.
        if (bank.down_ready) |signal|
            try device.submitBarrierEx(q, &.{signal}, null, .{ .acquire = .system, .flush_doorbell = false });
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
            // The kernel walks group indices in steps of gridDim.y. Each
            // output pair has one owner for either grid height.
            if (groups.compact and groups.tokens <= 24 and args.out_stride % 32 == 0) {
                const compact_kernel = if (groups.split4) kernels.compact_sk4 else kernels.compact_groups;
                if (compact_kernel) |compact| {
                    try device.submitKernelEx(q, compact, .{ args.out_stride / 32, groups.grid_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gemv), null, opts);
                    return;
                }
            }
            const kernel = kernels.selectGroupedKernel(true, groups.split4, groups.tokens);
            const threads: u32 = if (groups.split4) 256 else 64;
            try device.submitKernelEx(q, kernel, .{ (args.out_stride + 63) / 64, args.m_tokens, 1 }, .{ threads, 1, 1 }, 0, std.mem.asBytes(&gemv), null, opts);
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
        const half = !tp.fitq2_fixed_slice and tp.tp_world == 4 and tp.moe_tp_world == 2 and tp.moe_ep_world == 2 and tp.moe_tp_rank < 2 and
            tp.moe_inter_local % 128 == 0 and tp.moe_inter_local * 2 == mc.intermediate_size and tp.moe_inter_start == tp.moe_tp_rank * tp.moe_inter_local;
        const four = tp.fitq2_fixed_slice and tp.tp_world == 4 and tp.moe_tp_world == 4 and tp.moe_ep_world == 1 and
            tp.moe_tp_rank == tp.tp_rank and tp.moe_tp_rank < 4 and mc.intermediate_size == 2304 and
            tp.moe_inter_local == weights.fitq2FixedSlice(tp.moe_tp_rank).count and
            tp.moe_inter_start == weights.fitq2FixedSlice(tp.moe_tp_rank).start;
        const asymmetric = tp.fitq2_fixed_slice and tp.tp_world == 4 and tp.tp_rank < 4 and
            tp.moe_ep_world == 2 and tp.moe_tp_world == 2 and tp.moe_ep_rank == tp.tp_rank / 2 and
            tp.moe_tp_rank == tp.tp_rank % 2 and mc.intermediate_size == 2304 and mc.n_routed_experts == 384 and
            tp.moe_inter_local == weights.fitq2PairSlice(tp.tp_rank).count and
            tp.moe_inter_start == weights.fitq2PairSlice(tp.tp_rank).start;
        const sliced = four or half or asymmetric;
        if ((!sliced and tp.moe_tp_world != 1) or tp.moe_ep_world == 0 or tp.moe_ep_rank >= tp.moe_ep_world or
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
                .gate_up = try fitq.ResolvedMatrixPlan.resolve(records.gate_up, if (sliced) .{ .split_half_row_shard = .{ .half_rows = mc.intermediate_size, .part_off = tp.moe_inter_start, .part_len = tp.moe_inter_local } } else .full, fitq.v2_codec_opts),
                .down = try fitq.ResolvedMatrixPlan.resolve(records.down, if (sliced) .{ .k_shard = .{ .k_lo = tp.moe_inter_start, .k_slice = tp.moe_inter_local } } else .full, fitq.v2_codec_opts),
            };
            if (expert.gate_up.needs_reencode_plain8 or expert.down.needs_reencode_plain8 or
                (expert.down.rot_in != 1 and expert.down.rot_in != 128) or
                (if (sliced) tp.moe_inter_local else mc.intermediate_size) % @max(expert.gate_up.rot_out, 1) != 0)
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
        // KFD maps `.host_gpu_cached` read-only on host (PROT_READ) so CPU tail can read immutable slabs
        // directly while GPU retains cached-host PCIe DMA bandwidth.
        if (util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_CACHED_HOST") orelse "0"))
            try pager.publishImmutableFitqRam(layer_idx);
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
        const want_cpu_meta = cpuTailEnabled();
        const host_page_ids: []u32 = if (want_cpu_meta) try self.allocator.alloc(u32, self.experts.len) else &.{};
        errdefer if (host_page_ids.len > 0) self.allocator.free(host_page_ids);
        if (host_page_ids.len > 0) @memset(host_page_ids, 0);
        const gate_up_sign_host: []align(4) u8 = if (want_cpu_meta and first_sign.len > 0) blk: {
            const buf = try self.allocator.alignedAlloc(u8, .@"4", first_sign.len);
            @memcpy(buf, first_sign);
            break :blk buf;
        } else &.{};
        errdefer if (gate_up_sign_host.len > 0) self.allocator.free(gate_up_sign_host);
        for (self.experts, 0..) |expert, page_idx| {
            const page_id: u32 = @intCast(page_idx);
            if (host_page_ids.len > 0) host_page_ids[expert.local_id] = page_id;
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
            if (cold_pages.len != 0 and cold_pages[expert.local_id].bytes != 0) {
                const offset = std.math.sub(u64, down_descs[expert.local_id].qdata_va, address) catch return error.InvalidFitq2ExpertPlacement;
                if (offset == 0 or offset % 64 != 0 or offset >= cold_pages[expert.local_id].bytes) return error.InvalidFitq2ExpertPlacement;
            }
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
            .host_page_ids = host_page_ids,
            .gate_up_sign_host = gate_up_sign_host,
        };
    }

    fn signIn(self: *const LayerPlan, p: *const fitq.ResolvedMatrixPlan) ![]const u8 {
        if (p.rot_in <= 1) return &.{};
        const name = p.sign_in_name orelse return error.MissingFitqSignIn;
        const sign = try self.source.lookupMeta(name);
        if (sign.kind != .signs or sign.signs_bits_bytes.len != ((@as(usize, p.k_full) + 31) / 32) * 4 or
            p.k_lo % 32 != 0 or p.k_lo + p.k_out > p.k_full) return error.InvalidFitqSignIn;
        return sign.signs_bits_bytes[p.k_lo / 8 ..][0..p.signInLen()];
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
    try t.expectEqual(@as(usize, 0), prefillBankSlots(0, 40, 0));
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
// Include physical signs, scales and packed tiles. This test works on CPU.
pub fn checkPairedParts(allocator: std.mem.Allocator, layer: *const LayerPlan, local: usize, lower: u32) !void {
    const t = std.testing;
    const expert = &layer.experts[local];
    const half: usize = expert.down.k_out;
    const k0: usize = lower;
    for ([_]*const fitq.ResolvedMatrixPlan{ &expert.gate_up, &expert.down }, 0..) |m, i| {
        try t.expect(m.input_major);
        const input = try layer.signIn(m);
        const all_signs = (try layer.source.lookupMeta(m.sign_in_name.?)).signs_bits_bytes;
        const sign_off: usize = if (i == 1) k0 / 8 else 0;
        try t.expectEqualSlices(u8, all_signs[sign_off..][0 .. m.k_out / 8], input);
        const raw = try allocator.alloc(u8, m.qdataLen());
        defer allocator.free(raw);
        try m.copyQdataBytes(raw);
        const signs = try allocator.alloc(u8, m.outSignsLen());
        defer allocator.free(signs);
        try m.copyOutSignsBytes(allocator, signs);
        const scales = try allocator.alloc(u8, m.effScaleLen());
        defer allocator.free(scales);
        try m.fillEffScaleBytes(scales);
        var full = m.*;
        full.row_ranges_len = 1;
        full.row_ranges_buf[0] = .{ .row_start = 0, .row_count = m.n_full };
        full.r_out = m.n_full;
        full.k_lo = 0;
        full.k_out = m.k_full;
        const fs = try allocator.alloc(u8, full.effScaleLen());
        defer allocator.free(fs);
        try full.fillEffScaleBytes(fs);
        const block = m.w_words * 4;
        if (i == 0) {
            for (0..2) |part| {
                const source_row = part * 2304 + k0;
                const dst_row = part * half;
                try t.expectEqualSlices(u8, m.out_signs_bytes[source_row / 8 ..][0 .. half / 8], signs[dst_row / 8 ..][0 .. half / 8]);
                try t.expectEqualSlices(u8, fs[source_row * 4 ..][0 .. half * 4], scales[dst_row * 4 ..][0 .. half * 4]);
                for (0..5120 / 16) |kt| {
                    const off = (kt * 4608 + source_row) / 16 * block;
                    const dest = (kt * 2 * half + dst_row) / 16 * block;
                    try t.expectEqualSlices(u8, m.qdata_src_bytes[off..][0 .. half / 16 * block], raw[dest..][0 .. half / 16 * block]);
                }
            }
        } else {
            try t.expectEqualSlices(u8, m.out_signs_bytes, signs);
            try t.expectEqualSlices(u8, fs, scales);
            const offset = (k0 / 16) * (5120 / 16) * block;
            try t.expectEqualSlices(u8, m.qdata_src_bytes[offset..][0..raw.len], raw);
        }
    }
}

test "deepseek41 FITQ2 sorted tile bounds and TP8 fallback" {
    const t = std.testing;
    for ([_]bool{ false, true }) |wide_tile| {
        const test_tiles: GroupedTiles = .{ .rows = if (wide_tile) 64 else 16, .sorted_ids_va = 0, .cta_info_va = 0, .num_ctas_va = 0 };
        for (0..194) |a| for (0..194) |b| {
            const m = test_tiles.rows;
            const required = (a + m - 1) / m + (b + m - 1) / m;
            try t.expect(test_tiles.maxCtas(@intCast(a + b), 2) >= required);
        };
    }
}

test "deepseek41 FITQ2 packed hot pages exclude both prefill regions and boundary overlaps" {
    var item = PackedLoan{ .slots = 429, .stride = 512, .offset = 0, .base = 0 };
    for (0..860) |i| {
        item.base = @intCast(i);
        const safe = (i >= 192 and i + 24 <= 429) or (i >= 621 and i + 24 <= 858);
        try std.testing.expectEqual(safe, item.untouched(512, 192));
        try std.testing.expect(!item.untouched(512, 96));
    }
    item.base = 405;
    item.offset = 256;
    try std.testing.expect(!item.untouched(512, 192));
    item.base = 621;
    try std.testing.expect(item.untouched(512, 192));
    try std.testing.expect(!item.untouched(256, 192));
    var item4 = PackedLoan{ .slots = 450, .stride = 512, .offset = 0, .base = 384 };
    try std.testing.expect(item4.untouched(512, 384));
    item4.base = 383;
    try std.testing.expect(!item4.untouched(512, 384));
    item4.base = 427;
    try std.testing.expect(!item4.untouched(512, 384));
    item4.base = 834;
    try std.testing.expect(item4.untouched(512, 384));
    item4.slots = 384;
    try std.testing.expect(!item4.untouched(512, 384));
}

test "deepseek41 FITQ2 packed widths isolate live slots and both prefill overwrite regions" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 24), try PackedLoan.chooseHot(24, null));
    try t.expectEqual(@as(u32, 16), try PackedLoan.chooseHot(16, "12"));
    try t.expectEqual(@as(u32, 12), try PackedLoan.chooseHot(24, "12"));
    for ([_][]const u8{ "0", "11", "13", "25", "xx" }) |bad|
        try t.expectError(error.InvalidFitq2ExpertPlacement, PackedLoan.chooseHot(24, bad));
    var pages: [40]usize = undefined;
    var layout: [40]PackedLoan = undefined;
    const max: usize = 8634112;
    for (&pages, 0..) |*p, i| p.* = max - 256 * (i % 7) * 1024;
    var previous: usize = 0;
    for ([_]usize{ 12, 16, 20, 24 }) |width| {
        for ([_]u32{ 1, 2, 8 }) |tp| try t.expect(try PackedLoan.plan(tp, 2, true, &pages, 192, 16, width, &layout) == null);
        const n = (try PackedLoan.plan(4, 2, true, &pages, 192, 16, width, &layout)).?;
        try t.expect(n > previous and n >= 192 and n < 488);
        previous = n;
        var cursor: usize = 17 * max;
        for (layout) |item| {
            try t.expectEqual(width, item.hot);
            try t.expectEqual(cursor, item.offset + @as(usize, item.base) * item.stride);
            try t.expect(item.offset + 16 * item.stride <= 17 * max);
            const end = cursor + width * item.stride;
            const hit = cursor < 192 * max or (cursor < (n + 192) * max and end > n * max);
            try t.expectEqual(!hit, item.untouched(max, 192));
            cursor = end;
        }
        try t.expect(cursor <= 2 * n * max);
    }
}

/// Host-side hysteresis and churn guard for FITQ2's GPU `LoanCache`.
/// Wraps `#525`'s `SelfTuningOffloadControllerType` (EWMA frequency,
/// `min_residency_steps`, `ColdHitTable` hysteresis, and `promote_margin`) to
/// dynamically raise `DecodeStageOverlap.Options.min_uses` when bursty `c=4`
/// or topic shifts try to thrash warm slots. Zero overhead when `has_cold` is
/// false (static-resident fast path).
pub const LoanCacheGuard = struct {
    pub const MAX_LAYERS: usize = 40;
    pub const MAX_EXPERTS: usize = 256;
    pub const MAX_DYNAMIC_SLOTS: usize = abi.HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS;
    pub const Controller = moe_prefetch_policy.SelfTuningOffloadControllerType(
        MAX_LAYERS,
        MAX_EXPERTS,
        MAX_DYNAMIC_SLOTS,
    );

    pub const Config = struct {
        num_layers: usize = MAX_LAYERS,
        experts_per_rank: usize,
        dynamic_slots_per_layer: usize = MAX_DYNAMIC_SLOTS,
        expert_page_bytes: u64 = 1,
        base_min_uses: u8 = 1,
        churn_boost_max: u8 = 4,
        min_residency_steps: u32 = 8,
        promote_margin: u32 = moe_prefetch_policy.EWMA_UNIT / 2,
        min_cold_hits: u8 = 2,
        ewma_decay_q16: u32 = moe_prefetch_policy.DEFAULT_EWMA_DECAY_Q16,
        max_hit_age_steps: u32 = 64,
        has_cold: bool = true,
    };

    ctrl: Controller = undefined,
    base_min_uses: u8 = 1,
    churn_boost_max: u8 = 4,
    enabled: bool = false,

    pub fn initInPlace(self: *LoanCacheGuard, cfg: Config) moe_prefetch_policy.OffloadBudgetError!void {
        self.base_min_uses = cfg.base_min_uses;
        self.churn_boost_max = cfg.churn_boost_max;
        if (!cfg.has_cold or cfg.dynamic_slots_per_layer == 0) {
            self.enabled = false;
            return;
        }
        const dyn_slots = @min(cfg.dynamic_slots_per_layer, MAX_DYNAMIC_SLOTS);
        const layer_bytes = std.math.mul(u64, @as(u64, dyn_slots), cfg.expert_page_bytes) catch return error.InvalidVramBudget;
        const dyn_bytes = std.math.mul(u64, @as(u64, cfg.num_layers), layer_bytes) catch return error.InvalidVramBudget;
        const budget: moe_prefetch_policy.RankExpertBudget = .{
            .tp_world = 4,
            .ep_world = 2,
            .num_layers = cfg.num_layers,
            .experts_per_rank = cfg.experts_per_rank,
            .expert_page_bytes = cfg.expert_page_bytes,
            .usable_vram_bytes = dyn_bytes,
            .fixed_non_expert_bytes = 0,
            .prefill_reserved_bytes = 0,
            .decode_reserved_bytes = 0,
            .reclaimable_prefill_bytes = 0,
            .decode_stage_reserve_bytes = 0,
            .static_slots_per_layer = 0,
            .static_vram_bytes = 0,
            .dynamic_slots_per_layer = dyn_slots,
            .dynamic_vram_bytes = dyn_bytes,
            .ram_experts_per_layer = cfg.experts_per_rank,
            .ram_pool_bytes = 0,
            .prefill_headroom_bytes = 0,
            .decode_headroom_bytes = 0,
            .fully_resident = false,
        };
        try self.ctrl.initInPlace(.{
            .ewma_decay_q16 = cfg.ewma_decay_q16,
            .min_cold_hits = cfg.min_cold_hits,
            .max_hit_age_steps = cfg.max_hit_age_steps,
            .min_residency_steps = cfg.min_residency_steps,
            .promote_margin = cfg.promote_margin,
        }, budget);
        self.ctrl.applyPhaseHandoff(.{
            .target_phase = .decode,
            .reason = .reclaim_prefill_for_decode,
            .target_dynamic_slots_per_layer = dyn_slots,
            .slots_to_evict_per_layer = 0,
            .slots_to_grant_per_layer = dyn_slots,
            .invalidate_dynamic_tags = false,
            .next_bank_generation = 0,
            .must_drain_before_switch = false,
            .prefill_scratch_reserved_bytes = 0,
            .dynamic_slots_bytes = dyn_bytes,
            .region_headroom_bytes = 0,
        });
        self.enabled = true;
    }

    pub fn init(allocator: std.mem.Allocator, cfg: Config) !*LoanCacheGuard {
        const self = try allocator.create(LoanCacheGuard);
        errdefer allocator.destroy(self);
        try self.initInPlace(cfg);
        return self;
    }

    pub fn deinit(self: *LoanCacheGuard, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }

    pub fn setStaticMask(self: *LoanCacheGuard, layer: usize, mask: []const u64) void {
        if (!self.enabled) return;
        self.ctrl.setStaticMask(layer, mask);
    }

    /// Evaluates one routed layer step and returns the effective GPU `min_uses`
    /// threshold (`>= base_min_uses`). Returns `base_min_uses` immediately on
    /// static-resident configurations (`enabled == false`).
    pub fn observeAndGate(
        self: *LoanCacheGuard,
        layer: usize,
        step_id: u32,
        routed_eids: []const u32,
        base_min_uses: u8,
    ) u8 {
        if (!self.enabled or routed_eids.len == 0) return base_min_uses;
        const before = self.ctrl.telemetry;
        var decisions: [MAX_DYNAMIC_SLOTS]moe_prefetch_policy.PromotionDecision = undefined;
        _ = self.ctrl.evaluateDecodeStep(
            layer,
            step_id,
            routed_eids,
            .{ .max_promotions = self.ctrl.active_dynamic_slots },
            &decisions,
        );
        const after = self.ctrl.telemetry;
        const promoted = (after.fills_free -| before.fills_free) +| (after.promotions_evict -| before.promotions_evict);
        if (promoted > 0) return base_min_uses;
        const blocked_res = after.blocked_min_residency -| before.blocked_min_residency;
        if (blocked_res > 0) {
            return @max(base_min_uses, @min(@as(u8, 255), base_min_uses +| @min(self.churn_boost_max, 2)));
        }
        const blocked_hyst = after.blocked_hysteresis -| before.blocked_hysteresis;
        const blocked_margin = after.blocked_margin -| before.blocked_margin;
        if (blocked_hyst > 0 or blocked_margin > 0) {
            return @max(base_min_uses, @min(@as(u8, 255), base_min_uses +| @min(self.churn_boost_max, 1)));
        }
        return base_min_uses;
    }

    pub fn snapshotTelemetry(self: *const LoanCacheGuard) moe_prefetch_policy.SelfTuneTelemetry {
        return self.ctrl.telemetry;
    }
};

test "LoanCacheGuard fast-path noop when static resident and hysteresis gating when offloaded" {
    const t = std.testing;
    const alloc = t.allocator;

    // Static-resident fast path: zero work, returns base_min_uses untouched.
    const static_guard = try LoanCacheGuard.init(alloc, .{
        .num_layers = 2,
        .experts_per_rank = 16,
        .dynamic_slots_per_layer = 2,
        .base_min_uses = 2,
        .has_cold = false,
    });
    defer static_guard.deinit(alloc);
    try t.expect(!static_guard.enabled);
    try t.expectEqual(@as(u8, 2), static_guard.observeAndGate(0, 1, &.{ 0, 1, 2 }, 2));

    // Offloaded guard: fills free slots at base_min_uses, then raises min_uses
    // when cold one-off misses hit min_residency_steps and hysteresis.
    const guard = try LoanCacheGuard.init(alloc, .{
        .num_layers = 2,
        .experts_per_rank = 16,
        .dynamic_slots_per_layer = 2,
        .expert_page_bytes = 4096,
        .base_min_uses = 1,
        .min_residency_steps = 4,
        .min_cold_hits = 2,
        .has_cold = true,
    });
    defer guard.deinit(alloc);
    try t.expect(guard.enabled);
    guard.setStaticMask(0, &.{0b1}); // expert 0 static

    // Step 1: fill both free slots with cold experts 1 and 2 -> stays at base_min_uses.
    try t.expectEqual(@as(u8, 1), guard.observeAndGate(0, 1, &.{ 0, 1, 2 }, 1));
    // Step 2: one-off cold miss expert 3 while slots age 1 < min_residency_steps(4) -> boost by +2.
    try t.expectEqual(@as(u8, 3), guard.observeAndGate(0, 2, &.{3}, 1));
    // Step 6: slots now past min_residency_steps(4); first miss on expert 4 blocked by hysteresis -> +1.
    try t.expectEqual(@as(u8, 2), guard.observeAndGate(0, 6, &.{4}, 1));
    // Repeated hits on resident experts only -> base_min_uses.
    try t.expectEqual(@as(u8, 1), guard.observeAndGate(0, 7, &.{ 0, 1, 2 }, 1));
    const tel = guard.snapshotTelemetry();
    try t.expect(tel.hits_static >= 2);
    try t.expect(tel.fills_free == 2);
    try t.expect(tel.blocked_min_residency >= 1);
    try t.expect(tel.blocked_hysteresis >= 1);
}

/// NUMA-local, hugepage-preferring host-RAM slab for cold FITQ2 staging and
/// CPU-side expert buffers, backed by `#525`'s `src/hal/numa_pool.zig`
/// (`MAP_HUGETLB` 2 MiB + `mbind` per PCIe root port + exact-range `mlock`,
/// with graceful THP / 4 KiB / interleave / non-Linux fallback).
///
/// Note: KFD-registered cold expert DMA slabs in `src/mem/vpage.zig` keep
/// `dev.allocMem(..., .host_pinned)` because SDMA and GPU kernels require
/// KFD-mapped GPU VAs; replacing those directly with unregistered `mmap`
/// slabs would break DMA visibility.
pub const ColdHostSlab = struct {
    slab: numa_pool.NumaSlab,
    preferred_numa_node: ?u16,
    try_hugetlb: bool,
    try_mlock: bool,

    pub fn allocForRank(
        allocator: std.mem.Allocator,
        preferred_numa_node: ?u16,
        bytes: usize,
        try_hugetlb: bool,
        try_mlock: bool,
    ) numa_pool.Error!ColdHostSlab {
        const slab = try numa_pool.allocWithOpts(
            allocator,
            preferred_numa_node,
            true,
            bytes,
            .{
                .try_hugetlb = try_hugetlb,
                .try_mlock = try_mlock,
            },
        );
        return .{
            .slab = slab,
            .preferred_numa_node = preferred_numa_node,
            .try_hugetlb = try_hugetlb,
            .try_mlock = try_mlock,
        };
    }

    pub fn slice(self: *ColdHostSlab) []align(numa_pool.PAGE_4K_BYTES) u8 {
        return self.slab.slice();
    }

    pub fn constSlice(self: *const ColdHostSlab) []align(numa_pool.PAGE_4K_BYTES) const u8 {
        return self.slab.constSlice();
    }

    pub fn isHugepageBacked(self: *const ColdHostSlab) bool {
        return self.slab.isHugepageBacked();
    }

    pub fn deinit(self: *ColdHostSlab) void {
        self.slab.deinit();
    }
};

test "ColdHostSlab allocates via numa_pool with graceful fallback and clean deinit" {
    const t = std.testing;
    try t.expectError(error.InvalidSize, ColdHostSlab.allocForRank(t.allocator, 0, 0, true, true));

    var s = try ColdHostSlab.allocForRank(t.allocator, 0, 8192, true, true);
    defer s.deinit();
    try t.expectEqual(@as(usize, 8192), s.constSlice().len);
    try t.expectEqual(@as(?u16, 0), s.preferred_numa_node);
    try t.expect(s.try_hugetlb and s.try_mlock);
    const buf = s.slice();
    buf[0] = 0x5A;
    buf[8191] = 0xA5;
    try t.expectEqual(@as(u8, 0x5A), s.constSlice()[0]);
    try t.expectEqual(@as(u8, 0xA5), s.constSlice()[8191]);

    // Idempotent teardown.
    s.deinit();
    try t.expectEqual(@as(usize, 0), s.slab.mapped_len);
}

/// Shared KV occupancy threshold (`85%`) from `#525`'s `cache_aware_router`
/// above which dynamic FITQ2 expert promotions freeze to keep `ev_delta == 0`.
pub const KV_FREEZE_OCCUPANCY_PCT: u64 = @intCast(cache_aware_router.CACHELESS_KV_PCT_THRESHOLD);

/// Returns true when dynamic FITQ2 LoanCache / KvLoan promotion should freeze
/// due to any KFD eviction delta (`kfd_evicted_ms_delta != 0`) or KV occupancy
/// reaching `>= 85%` of `usable_vram_bytes` (exact `u128` comparison via
/// `cache_aware_router.shouldEnableCachelessMode`).
pub inline fn shouldFreezeDynamicPromotion(
    kv_used_bytes: u64,
    usable_vram_bytes: u64,
    kfd_evicted_ms_delta: u64,
) bool {
    if (kfd_evicted_ms_delta != 0) return true;
    return cache_aware_router.shouldEnableCachelessMode(kv_used_bytes, usable_vram_bytes);
}

/// Applies the KV-pressure / eviction-delta promotion freeze to
/// `DecodeStageOverlap.Options`. Returns `opts` unchanged when healthy; when
/// frozen, clears `adaptive_loan`, `frequency`, and `kv_pages` (keeping the
/// `frequency => adaptive_loan` invariant intact) and raises `min_uses` to
/// `maxInt(u8)` so no dynamic slot churn occurs under reclaim pressure.
pub inline fn gateDecodeStageOptions(
    opts: DecodeStageOverlap.Options,
    kv_used_bytes: u64,
    usable_vram_bytes: u64,
    kfd_evicted_ms_delta: u64,
) DecodeStageOverlap.Options {
    if (!shouldFreezeDynamicPromotion(kv_used_bytes, usable_vram_bytes, kfd_evicted_ms_delta)) {
        return opts;
    }
    var gated = opts;
    gated.adaptive_loan = false;
    gated.frequency = false;
    gated.kv_pages = null;
    gated.min_uses = std.math.maxInt(u8);
    return gated;
}

test "shouldFreezeDynamicPromotion and gateDecodeStageOptions protect ev_delta == 0" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 85), KV_FREEZE_OCCUPANCY_PCT);
    try t.expect(!shouldFreezeDynamicPromotion(84, 100, 0));
    try t.expect(shouldFreezeDynamicPromotion(85, 100, 0));
    try t.expect(shouldFreezeDynamicPromotion(100, 100, 0));
    try t.expect(shouldFreezeDynamicPromotion(0, 0, 0));
    try t.expect(shouldFreezeDynamicPromotion(10, 100, 1));
    // Large u64 boundary without overflow.
    const big = std.math.maxInt(u64) / 2;
    try t.expect(!shouldFreezeDynamicPromotion(big - (big / 5), big, 0));
    try t.expect(shouldFreezeDynamicPromotion(big, big, 0));

    const dummy_kv: DecodeStage.KvPages = .{
        .va = @splat(0x1000),
        .generation = @splat(1),
        .pages = @splat(4),
    };
    const base_opts: DecodeStageOverlap.Options = .{
        .min_uses = 2,
        .copy_blocks = 8,
        .mask_copy = true,
        .gate_first = true,
        .adaptive_loan = true,
        .frequency = true,
        .kv_pages = dummy_kv,
    };

    // Healthy: exact identity.
    const ok_opts = gateDecodeStageOptions(base_opts, 84, 100, 0);
    try t.expectEqual(base_opts.min_uses, ok_opts.min_uses);
    try t.expect(ok_opts.adaptive_loan and ok_opts.frequency and ok_opts.kv_pages != null);

    // KV pressure >= 85%: freeze cleanly while keeping unrelated flags and invariants.
    const kv_frozen = gateDecodeStageOptions(base_opts, 85, 100, 0);
    try t.expect(!kv_frozen.adaptive_loan);
    try t.expect(!kv_frozen.frequency);
    try t.expect(kv_frozen.kv_pages == null);
    try t.expectEqual(@as(u8, std.math.maxInt(u8)), kv_frozen.min_uses);
    try t.expectEqual(@as(u8, 8), kv_frozen.copy_blocks);
    try t.expect(kv_frozen.mask_copy and kv_frozen.gate_first);

    // Any non-zero eviction delta freezes immediately even at low KV occupancy.
    const ev_frozen = gateDecodeStageOptions(base_opts, 10, 100, 3);
    try t.expect(!ev_frozen.adaptive_loan);
    try t.expect(!ev_frozen.frequency);
    try t.expect(ev_frozen.kv_pages == null);
    try t.expectEqual(@as(u8, std.math.maxInt(u8)), ev_frozen.min_uses);
}
