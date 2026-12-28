//! Shared VRAM Budget Arbiter, Dual-Lane Pinned Staging Ring & SDMA Arbitration.
//!
//! Coordinates VRAM headroom across `KirKvO1` (Tier-0 KV, Tier-1 landmarks, recall scratch)
//! and `MoeExpertPager` from a single source of truth while strictly preserving the
//! hard `kfd_safety_reserve_bytes` watermark (`kfd_evicted_ms_delta == 0`).
//!
//! Also partitions the pinned host-RAM staging ring between:
//!   - `hal.SdmaLane.bulk`     (cold KV demand fetch & paging — 25% / floor 16 MiB reserved)
//!   - `hal.SdmaLane.prefetch` (background MoE expert prefetch — `yield_on_gate = true`)
//! with deterministic priority + bounded anti-starvation fairness.
//!
//! Status: standalone, unit-tested primitive landing ahead of the follow-up serving
//! integration PR (which wires `KvPager.initEx`, `MoeExpertPager`, and `hal.SdmaLane`
//! callers across all models under full GPU qualification). Keeping this PR standalone
//! preserves default-off behavior with zero serving-path risk.
const std = @import("std");
const hal = @import("../hal/hal.zig");

/// Minimum pinned staging ring capacity reserved for `SdmaLane.bulk` (KV demand fetches).
pub const MIN_KV_STAGING_RESERVE_BYTES: u64 = 16 * 1024 * 1024;

/// Default fraction of the staging ring reserved for KV (25%).
pub const KV_STAGING_RESERVE_DIVISOR: u64 = 4;

/// Default consecutive bulk dispatches allowed before granting one waiting prefetch slot.
pub const DEFAULT_MAX_CONSECUTIVE_BULK: u32 = 8;

pub const BudgetClass = enum(u8) {
    weights,
    kv_tier0,
    kv_landmark,
    kv_scratch,
    staging_vram,
    expert_pager,
    workspace,
};

pub const VramLedger = struct {
    weights: u64 = 0,
    kv_tier0: u64 = 0,
    kv_landmark: u64 = 0,
    kv_scratch: u64 = 0,
    staging_vram: u64 = 0,
    expert_pager: u64 = 0,
    workspace: u64 = 0,

    pub fn checkedTotal(self: VramLedger) ?u64 {
        const s0 = std.math.add(u64, self.weights, self.kv_tier0) catch return null;
        const s1 = std.math.add(u64, s0, self.kv_landmark) catch return null;
        const s2 = std.math.add(u64, s1, self.kv_scratch) catch return null;
        const s3 = std.math.add(u64, s2, self.staging_vram) catch return null;
        const s4 = std.math.add(u64, s3, self.expert_pager) catch return null;
        return std.math.add(u64, s4, self.workspace) catch null;
    }

    pub fn total(self: VramLedger) u64 {
        return self.weights +|
            self.kv_tier0 +|
            self.kv_landmark +|
            self.kv_scratch +|
            self.staging_vram +|
            self.expert_pager +|
            self.workspace;
    }

    pub fn kvTotal(self: VramLedger) u64 {
        return self.kv_tier0 +| self.kv_landmark +| self.kv_scratch;
    }

    fn slotPtr(self: *VramLedger, class: BudgetClass) *u64 {
        return switch (class) {
            .weights => &self.weights,
            .kv_tier0 => &self.kv_tier0,
            .kv_landmark => &self.kv_landmark,
            .kv_scratch => &self.kv_scratch,
            .staging_vram => &self.staging_vram,
            .expert_pager => &self.expert_pager,
            .workspace => &self.workspace,
        };
    }

    fn slotVal(self: VramLedger, class: BudgetClass) u64 {
        return switch (class) {
            .weights => self.weights,
            .kv_tier0 => self.kv_tier0,
            .kv_landmark => self.kv_landmark,
            .kv_scratch => self.kv_scratch,
            .staging_vram => self.staging_vram,
            .expert_pager => self.expert_pager,
            .workspace => self.workspace,
        };
    }
};

/// Single-source VRAM budget arbiter enforcing a hard `kfd_safety_reserve_bytes` watermark.
pub const VramBudgetArbiter = struct {
    total_vram_bytes: u64,
    kfd_safety_reserve_bytes: u64,
    ledger: VramLedger = .{},
    peak_allocated_bytes: u64 = 0,
    rejected_grants: u64 = 0,
    reclaimed_from_experts_bytes: u64 = 0,

    pub fn init(total_vram_bytes: u64, kfd_safety_reserve_bytes: u64) !VramBudgetArbiter {
        if (total_vram_bytes == 0 or kfd_safety_reserve_bytes >= total_vram_bytes) {
            return error.InvalidVramBudget;
        }
        return .{
            .total_vram_bytes = total_vram_bytes,
            .kfd_safety_reserve_bytes = kfd_safety_reserve_bytes,
        };
    }

    /// Maximum bytes allocatable without entering the KFD safety reserve.
    pub fn usableBytes(self: *const VramBudgetArbiter) u64 {
        return self.total_vram_bytes -| self.kfd_safety_reserve_bytes;
    }

    pub fn totalAllocated(self: *const VramBudgetArbiter) u64 {
        return self.ledger.total();
    }

    pub fn freeBytes(self: *const VramBudgetArbiter) u64 {
        return self.usableBytes() -| self.totalAllocated();
    }

    pub fn invariantHolds(self: *const VramBudgetArbiter) bool {
        const total_checked = self.ledger.checkedTotal() orelse return false;
        return total_checked <= self.usableBytes() and
            self.total_vram_bytes -| total_checked >= self.kfd_safety_reserve_bytes;
    }

    /// Attempts to grant `bytes` to `class`. Fails closed without mutating the ledger
    /// if the allocation would breach `kfd_safety_reserve_bytes`.
    pub fn grant(self: *VramBudgetArbiter, class: BudgetClass, bytes: u64) !void {
        if (bytes == 0) return;
        const cur_total = self.ledger.checkedTotal() orelse {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        };
        const next_total = std.math.add(u64, cur_total, bytes) catch {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        };
        if (next_total > self.usableBytes()) {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        }
        const slot = self.ledger.slotPtr(class);
        slot.* = std.math.add(u64, slot.*, bytes) catch {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        };
        if (next_total > self.peak_allocated_bytes) self.peak_allocated_bytes = next_total;
        std.debug.assert(self.invariantHolds());
    }

    /// Releases `bytes` from `class` (fails closed on underflow).
    pub fn releaseChecked(self: *VramBudgetArbiter, class: BudgetClass, bytes: u64) !void {
        const slot = self.ledger.slotPtr(class);
        if (bytes > slot.*) return error.InvalidReleaseAmount;
        slot.* -= bytes;
        std.debug.assert(self.invariantHolds());
    }

    pub fn release(self: *VramBudgetArbiter, class: BudgetClass, bytes: u64) void {
        const slot = self.ledger.slotPtr(class);
        slot.* -|= bytes;
    }

    /// Grants `bytes` to `class`, reclaiming only the deficit from `expert_pager`
    /// down to `min_expert_floor_bytes`. Fails closed if the invariant still cannot hold.
    /// Returns the exact bytes reclaimed from `expert_pager`.
    pub fn grantWithReclaim(
        self: *VramBudgetArbiter,
        class: BudgetClass,
        bytes: u64,
        min_expert_floor_bytes: u64,
    ) !u64 {
        if (bytes == 0) return 0;
        const free = self.freeBytes();
        if (free >= bytes) {
            try self.grant(class, bytes);
            return 0;
        }
        if (class == .expert_pager) {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        }
        const deficit = bytes - free;
        const reclaimable = self.ledger.expert_pager -| min_expert_floor_bytes;
        if (reclaimable < deficit) {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        }
        // Validate checked arithmetic before mutating expert_pager so failures stay atomic.
        const cur_total = self.ledger.checkedTotal() orelse {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        };
        const after_reclaim = cur_total - deficit;
        const next_total = std.math.add(u64, after_reclaim, bytes) catch {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        };
        if (next_total > self.usableBytes()) {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        }
        const slot = self.ledger.slotPtr(class);
        const next_slot = std.math.add(u64, slot.*, bytes) catch {
            self.rejected_grants += 1;
            return error.VramWatermarkExceeded;
        };
        self.ledger.expert_pager -= deficit;
        self.reclaimed_from_experts_bytes +|= deficit;
        slot.* = next_slot;
        if (next_total > self.peak_allocated_bytes) self.peak_allocated_bytes = next_total;
        std.debug.assert(self.invariantHolds());
        return deficit;
    }

    /// Computes how many bytes saved by `KirKvO1` relative to `full_kv_baseline_bytes`
    /// can safely flow into `MoeExpertPager` without breaching `kfd_safety_reserve_bytes`.
    pub fn expertExpansionFromKvSavings(self: *const VramBudgetArbiter, full_kv_baseline_bytes: u64) u64 {
        const kv_now = self.ledger.kvTotal();
        const saved = full_kv_baseline_bytes -| kv_now;
        return @min(saved, self.freeBytes());
    }

    pub fn classBytes(self: *const VramBudgetArbiter, class: BudgetClass) u64 {
        return self.ledger.slotVal(class);
    }
};

/// Dual-lane pinned staging ring reserving `max(capacity / 4, 16 MiB)` for
/// `SdmaLane.bulk` (KV demand fetch & paging) while capping background
/// `SdmaLane.prefetch` (MoE expert prefetch) so it can never starve KV fetches.
pub const SharedStagingRing = struct {
    capacity_bytes: u64,
    kv_reserved_bytes: u64,
    prefetch_cap_bytes: u64,
    in_flight_bulk_bytes: u64 = 0,
    in_flight_prefetch_bytes: u64 = 0,
    bulk_rejected: u64 = 0,
    prefetch_rejected: u64 = 0,

    pub fn computeKvReserve(capacity_bytes: u64, floor_bytes: u64) u64 {
        return @min(capacity_bytes, @max(capacity_bytes / KV_STAGING_RESERVE_DIVISOR, floor_bytes));
    }

    pub fn init(capacity_bytes: u64) !SharedStagingRing {
        if (capacity_bytes < MIN_KV_STAGING_RESERVE_BYTES) return error.StagingRingTooSmall;
        return initWithFloor(capacity_bytes, MIN_KV_STAGING_RESERVE_BYTES);
    }

    pub fn initWithFloor(capacity_bytes: u64, kv_floor_bytes: u64) !SharedStagingRing {
        if (capacity_bytes == 0 or kv_floor_bytes > capacity_bytes) {
            return error.StagingRingTooSmall;
        }
        const kv_res = computeKvReserve(capacity_bytes, kv_floor_bytes);
        return .{
            .capacity_bytes = capacity_bytes,
            .kv_reserved_bytes = kv_res,
            .prefetch_cap_bytes = capacity_bytes - kv_res,
        };
    }

    pub fn inFlightTotal(self: *const SharedStagingRing) u64 {
        return self.in_flight_bulk_bytes +| self.in_flight_prefetch_bytes;
    }

    pub fn invariantHolds(self: *const SharedStagingRing) bool {
        return self.in_flight_prefetch_bytes <= self.prefetch_cap_bytes and
            self.inFlightTotal() <= self.capacity_bytes;
    }

    pub fn tryAcquire(self: *SharedStagingRing, lane: hal.SdmaLane, bytes: u64) bool {
        if (bytes == 0) return true;
        const total_after = std.math.add(u64, self.inFlightTotal(), bytes) catch {
            switch (lane) {
                .bulk => self.bulk_rejected += 1,
                .prefetch => self.prefetch_rejected += 1,
            }
            return false;
        };
        if (total_after > self.capacity_bytes) {
            switch (lane) {
                .bulk => self.bulk_rejected += 1,
                .prefetch => self.prefetch_rejected += 1,
            }
            return false;
        }
        switch (lane) {
            .bulk => {
                self.in_flight_bulk_bytes += bytes;
            },
            .prefetch => {
                const pref_after = std.math.add(u64, self.in_flight_prefetch_bytes, bytes) catch {
                    self.prefetch_rejected += 1;
                    return false;
                };
                if (pref_after > self.prefetch_cap_bytes) {
                    self.prefetch_rejected += 1;
                    return false;
                }
                self.in_flight_prefetch_bytes = pref_after;
            },
        }
        std.debug.assert(self.invariantHolds());
        return true;
    }

    pub fn releaseChecked(self: *SharedStagingRing, lane: hal.SdmaLane, bytes: u64) !void {
        switch (lane) {
            .bulk => {
                if (bytes > self.in_flight_bulk_bytes) return error.InvalidReleaseAmount;
                self.in_flight_bulk_bytes -= bytes;
            },
            .prefetch => {
                if (bytes > self.in_flight_prefetch_bytes) return error.InvalidReleaseAmount;
                self.in_flight_prefetch_bytes -= bytes;
            },
        }
        std.debug.assert(self.invariantHolds());
    }

    pub fn availableForLane(self: *const SharedStagingRing, lane: hal.SdmaLane) u64 {
        const ring_free = self.capacity_bytes -| self.inFlightTotal();
        return switch (lane) {
            .bulk => ring_free,
            .prefetch => @min(ring_free, self.prefetch_cap_bytes -| self.in_flight_prefetch_bytes),
        };
    }
};

/// Priority + anti-starvation arbitration contract between `hal.SdmaLane.bulk`
/// (cold KV demand fetches) and `hal.SdmaLane.prefetch` (expert weight prefetch).
pub const SdmaPriorityArbiter = struct {
    max_consecutive_bulk: u32 = DEFAULT_MAX_CONSECUTIVE_BULK,
    consecutive_bulk: u32 = 0,
    pending_bulk: u32 = 0,
    pending_prefetch: u32 = 0,
    dispatched_bulk: u64 = 0,
    dispatched_prefetch: u64 = 0,
    anti_starvation_grants: u64 = 0,

    pub fn defaultCopyOpts(lane: hal.SdmaLane) hal.SdmaCopyOpts {
        return switch (lane) {
            .bulk => .{ .lane = .bulk, .yield_on_gate = false },
            .prefetch => .{ .lane = .prefetch, .yield_on_gate = true },
        };
    }

    pub fn enqueue(self: *SdmaPriorityArbiter, lane: hal.SdmaLane) void {
        switch (lane) {
            .bulk => self.pending_bulk +|= 1,
            .prefetch => self.pending_prefetch +|= 1,
        }
    }

    pub fn nextDispatch(self: *SdmaPriorityArbiter) ?hal.SdmaCopyOpts {
        if (self.pending_bulk == 0 and self.pending_prefetch == 0) return null;
        const max_bulk: u32 = @max(self.max_consecutive_bulk, 1);

        // Anti-starvation: after `max_bulk` consecutive bulk grants, yield once to a waiting prefetch.
        if (self.pending_prefetch > 0 and
            self.pending_bulk > 0 and
            self.consecutive_bulk >= max_bulk)
        {
            self.pending_prefetch -= 1;
            self.consecutive_bulk = 0;
            self.dispatched_prefetch += 1;
            self.anti_starvation_grants += 1;
            return defaultCopyOpts(.prefetch);
        }

        // Strict priority: KV demand fetches (`bulk`) preempt background `prefetch`.
        if (self.pending_bulk > 0) {
            self.pending_bulk -= 1;
            self.consecutive_bulk +|= 1;
            self.dispatched_bulk += 1;
            return defaultCopyOpts(.bulk);
        }

        self.pending_prefetch -= 1;
        self.consecutive_bulk = 0;
        self.dispatched_prefetch += 1;
        return defaultCopyOpts(.prefetch);
    }
};

// ===========================================================================
// Unit tests
// ===========================================================================

test "VramBudgetArbiter enforces hard kfd_safety_reserve_bytes watermark and reclaims cleanly" {
    const GiB: u64 = 1024 * 1024 * 1024;
    const MiB: u64 = 1024 * 1024;
    // 32 GiB V620 with 1 GiB hard KFD safety reserve.
    var arb = try VramBudgetArbiter.init(32 * GiB, 1 * GiB);
    try std.testing.expectEqual(31 * GiB, arb.usableBytes());
    try std.testing.expect(arb.invariantHolds());

    // Invalid configs fail closed.
    try std.testing.expectError(error.InvalidVramBudget, VramBudgetArbiter.init(0, 0));
    try std.testing.expectError(error.InvalidVramBudget, VramBudgetArbiter.init(16 * GiB, 16 * GiB));

    // Fill weights + KirKvO1 Tier-0 + landmarks + recall scratch.
    try arb.grant(.weights, 22 * GiB);
    try arb.grant(.kv_tier0, 50 * MiB);
    try arb.grant(.kv_landmark, 20 * MiB);
    try arb.grant(.kv_scratch, 12 * MiB);

    // Full 262K INT8 Qwen4 KV baseline (~2.812 GiB) -> savings flow to MoeExpertPager.
    const full_kv_baseline: u64 = 2880 * MiB;
    const savings = arb.expertExpansionFromKvSavings(full_kv_baseline);
    try std.testing.expectEqual(full_kv_baseline - 82 * MiB, savings);
    try arb.grant(.expert_pager, arb.freeBytes());
    try std.testing.expectEqual(@as(u64, 0), arb.freeBytes());
    try std.testing.expect(arb.invariantHolds());

    // Any further allocation fails closed without mutating the ledger.
    const before_total = arb.totalAllocated();
    try std.testing.expectError(error.VramWatermarkExceeded, arb.grant(.kv_scratch, 1));
    try std.testing.expectEqual(before_total, arb.totalAllocated());
    try std.testing.expectEqual(@as(u64, 1), arb.rejected_grants);
    try std.testing.expect(arb.invariantHolds());

    // Reclaim from expert_pager for urgent KV scratch growth while keeping expert floor.
    const floor: u64 = 4 * GiB;
    const reclaimed = try arb.grantWithReclaim(.kv_scratch, 64 * MiB, floor);
    try std.testing.expectEqual(@as(u64, 64 * MiB), reclaimed);
    try std.testing.expectEqual(arb.usableBytes(), arb.totalAllocated());
    try std.testing.expect(arb.classBytes(.expert_pager) >= floor);
    try std.testing.expect(arb.invariantHolds());

    // Refuses to reclaim below the expert floor.
    const too_much = arb.classBytes(.expert_pager) - floor + 1;
    try std.testing.expectError(error.VramWatermarkExceeded, arb.grantWithReclaim(.kv_landmark, too_much, floor));
    try std.testing.expect(arb.invariantHolds());

    // Checked release catches underflow.
    try std.testing.expectError(error.InvalidReleaseAmount, arb.releaseChecked(.kv_tier0, 51 * MiB));
    try arb.releaseChecked(.kv_tier0, 50 * MiB);
    try std.testing.expectEqual(@as(u64, 50 * MiB), arb.freeBytes());
}

test "SharedStagingRing enforces 25% / 16 MiB floor KV reservation" {
    const MiB: u64 = 1024 * 1024;
    // Rings below 16 MiB fail closed.
    try std.testing.expectError(error.StagingRingTooSmall, SharedStagingRing.init(8 * MiB));

    // 32 MiB ring: 25% = 8 MiB < 16 MiB floor => KV reserve must be clamped up to 16 MiB.
    const small_ring = try SharedStagingRing.init(32 * MiB);
    try std.testing.expectEqual(16 * MiB, small_ring.kv_reserved_bytes);
    try std.testing.expectEqual(16 * MiB, small_ring.prefetch_cap_bytes);

    // 128 MiB ring: 25% = 32 MiB > 16 MiB floor => KV reserve = 32 MiB, prefetch cap = 96 MiB.
    var ring = try SharedStagingRing.init(128 * MiB);
    try std.testing.expectEqual(32 * MiB, ring.kv_reserved_bytes);
    try std.testing.expectEqual(96 * MiB, ring.prefetch_cap_bytes);

    // Saturate prefetch completely; KV bulk lane still has its full 32 MiB guaranteed!
    try std.testing.expect(ring.tryAcquire(.prefetch, 96 * MiB));
    try std.testing.expect(!ring.tryAcquire(.prefetch, 1));
    try std.testing.expectEqual(@as(u64, 0), ring.availableForLane(.prefetch));
    try std.testing.expectEqual(32 * MiB, ring.availableForLane(.bulk));
    try std.testing.expect(ring.tryAcquire(.bulk, 32 * MiB));
    try std.testing.expect(!ring.tryAcquire(.bulk, 1));
    try std.testing.expect(ring.invariantHolds());

    // Releasing prefetch frees space for either lane; bulk can borrow idle ring capacity.
    try ring.releaseChecked(.prefetch, 96 * MiB);
    try ring.releaseChecked(.bulk, 32 * MiB);
    try std.testing.expect(ring.tryAcquire(.bulk, 128 * MiB));
    try std.testing.expect(!ring.tryAcquire(.prefetch, 1));
    try std.testing.expect(ring.invariantHolds());
    try std.testing.expectError(error.InvalidReleaseAmount, ring.releaseChecked(.prefetch, 1));
}

test "SdmaPriorityArbiter prioritizes bulk KV fetches without starving prefetch" {
    var q = SdmaPriorityArbiter{ .max_consecutive_bulk = 4 };
    try std.testing.expect(q.nextDispatch() == null);

    // Continuous flood of bulk KV fetches + waiting expert prefetch requests.
    for (0..10) |_| q.enqueue(.bulk);
    for (0..3) |_| q.enqueue(.prefetch);

    // First 4 must be bulk (yield_on_gate = false); 5th must be prefetch (yield_on_gate = true).
    for (0..4) |_| {
        const opts = q.nextDispatch().?;
        try std.testing.expectEqual(hal.SdmaLane.bulk, opts.lane);
        try std.testing.expect(!opts.yield_on_gate);
    }
    const g1 = q.nextDispatch().?;
    try std.testing.expectEqual(hal.SdmaLane.prefetch, g1.lane);
    try std.testing.expect(g1.yield_on_gate);

    // Next 4 bulk, then 2nd anti-starvation prefetch grant.
    for (0..4) |_| try std.testing.expectEqual(hal.SdmaLane.bulk, q.nextDispatch().?.lane);
    try std.testing.expectEqual(hal.SdmaLane.prefetch, q.nextDispatch().?.lane);

    // Remaining 2 bulk, then final prefetch, then empty.
    for (0..2) |_| try std.testing.expectEqual(hal.SdmaLane.bulk, q.nextDispatch().?.lane);
    try std.testing.expectEqual(hal.SdmaLane.prefetch, q.nextDispatch().?.lane);
    try std.testing.expect(q.nextDispatch() == null);

    try std.testing.expectEqual(@as(u64, 10), q.dispatched_bulk);
    try std.testing.expectEqual(@as(u64, 3), q.dispatched_prefetch);
    try std.testing.expectEqual(@as(u64, 2), q.anti_starvation_grants);

    // Overflowing tryAcquire increments the lane rejection counter instead of silently returning false.
    var ring = try SharedStagingRing.init(32 * 1024 * 1024);
    try std.testing.expect(!ring.tryAcquire(.bulk, std.math.maxInt(u64)));
    try std.testing.expectEqual(@as(u64, 1), ring.bulk_rejected);
    try std.testing.expect(!ring.tryAcquire(.prefetch, std.math.maxInt(u64)));
    try std.testing.expectEqual(@as(u64, 1), ring.prefetch_rejected);

    // max_consecutive_bulk == 0 clamps cleanly to 1 so waiting prefetch still never starves.
    var q0 = SdmaPriorityArbiter{ .max_consecutive_bulk = 0 };
    q0.enqueue(.bulk);
    q0.enqueue(.bulk);
    q0.enqueue(.prefetch);
    try std.testing.expectEqual(hal.SdmaLane.bulk, q0.nextDispatch().?.lane);
    try std.testing.expectEqual(hal.SdmaLane.prefetch, q0.nextDispatch().?.lane);
    try std.testing.expectEqual(hal.SdmaLane.bulk, q0.nextDispatch().?.lane);
    try std.testing.expectEqual(@as(u64, 1), q0.anti_starvation_grants);
}

test "VramBudgetArbiter rejects overflow/underflow atomically and SharedStagingRing handles edge floors" {
    const GiB: u64 = 1024 * 1024 * 1024;
    const MiB: u64 = 1024 * 1024;
    var arb = try VramBudgetArbiter.init(32 * GiB, 2 * GiB);
    try arb.grant(.weights, 20 * GiB);
    try arb.grant(.expert_pager, 8 * GiB);

    // Zero-byte ops are strict no-ops.
    try arb.grant(.kv_scratch, 0);
    try std.testing.expectEqual(@as(u64, 0), try arb.grantWithReclaim(.kv_scratch, 0, 1 * GiB));
    try arb.releaseChecked(.kv_scratch, 0);
    try std.testing.expectEqual(28 * GiB, arb.totalAllocated());

    // Overflowing grant and grantWithReclaim leave ledger & reclaim counter unchanged.
    try std.testing.expectError(error.VramWatermarkExceeded, arb.grant(.kv_tier0, std.math.maxInt(u64)));
    try std.testing.expectError(error.VramWatermarkExceeded, arb.grantWithReclaim(.kv_tier0, std.math.maxInt(u64), 0));
    try std.testing.expectEqual(28 * GiB, arb.totalAllocated());
    try std.testing.expectEqual(@as(u64, 8 * GiB), arb.classBytes(.expert_pager));
    try std.testing.expectEqual(@as(u64, 0), arb.reclaimed_from_experts_bytes);
    try std.testing.expect(arb.invariantHolds());

    // Reclaim rejected when expert_pager is already below min_expert_floor_bytes.
    try std.testing.expectError(error.VramWatermarkExceeded, arb.grantWithReclaim(.kv_scratch, 3 * GiB, 10 * GiB));
    try std.testing.expectEqual(@as(u64, 8 * GiB), arb.classBytes(.expert_pager));
    try std.testing.expect(arb.invariantHolds());

    // VramLedger.checkedTotal detects overflow even if fields were corrupted past maxInt(u64).
    var bad_arb = try VramBudgetArbiter.init(32 * GiB, 1 * GiB);
    bad_arb.ledger.weights = std.math.maxInt(u64);
    bad_arb.ledger.kv_tier0 = 1;
    try std.testing.expect(bad_arb.ledger.checkedTotal() == null);
    try std.testing.expect(!bad_arb.invariantHolds());
    try std.testing.expectError(error.VramWatermarkExceeded, bad_arb.grant(.workspace, 1));
    try std.testing.expectError(error.VramWatermarkExceeded, bad_arb.grantWithReclaim(.workspace, 1, 0));

    // SharedStagingRing.initWithFloor edge cases.
    try std.testing.expectError(error.StagingRingTooSmall, SharedStagingRing.initWithFloor(0, 0));
    try std.testing.expectError(error.StagingRingTooSmall, SharedStagingRing.initWithFloor(8 * MiB, 9 * MiB));
    const exact = try SharedStagingRing.initWithFloor(8 * MiB, 8 * MiB);
    try std.testing.expectEqual(8 * MiB, exact.kv_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 0), exact.prefetch_cap_bytes);
    const zero_floor = try SharedStagingRing.initWithFloor(64 * MiB, 0);
    try std.testing.expectEqual(16 * MiB, zero_floor.kv_reserved_bytes);
    try std.testing.expectEqual(48 * MiB, zero_floor.prefetch_cap_bytes);

    // Double-release on bulk and prefetch fails closed.
    var ring = try SharedStagingRing.init(64 * MiB);
    try std.testing.expect(ring.tryAcquire(.prefetch, 16 * MiB));
    try ring.releaseChecked(.prefetch, 16 * MiB);
    try std.testing.expectError(error.InvalidReleaseAmount, ring.releaseChecked(.prefetch, 1));
    try std.testing.expect(ring.tryAcquire(.bulk, 16 * MiB));
    try ring.releaseChecked(.bulk, 16 * MiB);
    try std.testing.expectError(error.InvalidReleaseAmount, ring.releaseChecked(.bulk, 1));
}
