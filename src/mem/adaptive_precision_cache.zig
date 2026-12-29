//! Pure, zero-allocation adaptive precision and progressive bit-plane cache
//! primitives for MoE expert offloading (Wave F2).
//!
//! Papers implemented:
//! - PagedMoE (arXiv:2611.03173): prefix-compatible bit-plane pages across
//!   SSD -> RAM -> VRAM so higher-precision fetches reuse resident base planes.
//! - RRQ (arXiv:2608.04048): single-checkpoint base (`u2`/`fq2`) + stacked
//!   residual refinement planes (`+1..+4` bits, total `2..6` bpw).
//! - SliceMoE (arXiv:2512.12990): dynamic bit-sliced caching (DBSC) under
//!   miss-rate constraints with phase-aware warmup.
//! - BitNest (arXiv:2610.02800): zero-copy draft-alias view over resident base
//!   bit-planes so speculative drafting needs no separate draft VRAM copy.
//! - MoE-APEX (ASPLOS 2026) & HOBBIT (arXiv:2411.01433): runtime precision
//!   downgrade of low-importance cold-miss experts from normalized router gate
//!   weight, miss-rate target, and layer sensitivity.
//! - RapidMoE (arXiv:2610.01265) & REAP (arXiv:2510.13999): unified multi-level
//!   importance arbitration (`gate_weight * act_norm_ewma`) across base and
//!   residual planes normalized by byte footprint.
//!
//! Status: standalone, unit-tested policy primitive (zero changes to
//! `src/mem/expert_pager.zig`, `src/mem/moe_prefetch_policy.zig`, `build.zig`,
//! or `src/main.zig`; zero new `HIX2_*` env vars).
const std = @import("std");

/// Number of stackable residual refinement planes on top of the base plane.
/// Base (`2` bits) + up to `4` residual planes (`+1` bit each) => `2..6` bpw.
pub const MAX_RESIDUAL_PLANES: usize = 4;

/// Total logical planes per expert slot (1 base + `MAX_RESIDUAL_PLANES` residuals).
pub const MAX_PLANES: usize = 1 + MAX_RESIDUAL_PLANES;

/// Base plane quantization encoding.
pub const BasePlaneFormat = enum(u8) {
    u2 = 0,
    fq2 = 1,

    pub inline fn baseBits(self: BasePlaneFormat) u8 {
        return switch (self) {
            .u2, .fq2 => 2,
        };
    }
};

/// Prefix-contiguous bit-plane depth.
/// A slot at depth `d` holds planes `[0, d)` contiguously (prefix compatibility).
pub const PlaneDepth = enum(u8) {
    none = 0,
    base = 1,
    base_r1 = 2,
    base_r2 = 3,
    base_r3 = 4,
    base_r4 = 5,

    pub inline fn planeCount(self: PlaneDepth) usize {
        return @backingInt(self);
    }

    pub inline fn totalBits(self: PlaneDepth, base_format: BasePlaneFormat) u8 {
        return switch (self) {
            .none => 0,
            .base => base_format.baseBits(),
            .base_r1 => base_format.baseBits() + 1,
            .base_r2 => base_format.baseBits() + 2,
            .base_r3 => base_format.baseBits() + 3,
            .base_r4 => base_format.baseBits() + 4,
        };
    }

    pub inline fn fromPlaneCount(count: usize) PlaneDepth {
        return switch (@min(count, MAX_PLANES)) {
            0 => .none,
            1 => .base,
            2 => .base_r1,
            3 => .base_r2,
            4 => .base_r3,
            else => .base_r4,
        };
    }

    pub inline fn isAtLeast(self: PlaneDepth, other: PlaneDepth) bool {
        return @backingInt(self) >= @backingInt(other);
    }

    pub inline fn stepDown(self: PlaneDepth) PlaneDepth {
        const v = @backingInt(self);
        if (v == 0) return .none;
        return @fromBackingInt(@intCast(v - 1));
    }

    pub inline fn stepUp(self: PlaneDepth) PlaneDepth {
        const v = @backingInt(self);
        if (v >= MAX_PLANES) return .base_r4;
        return @fromBackingInt(@intCast(v + 1));
    }

    pub inline fn min(a: PlaneDepth, b: PlaneDepth) PlaneDepth {
        return if (@backingInt(a) <= @backingInt(b)) a else b;
    }

    pub inline fn max(a: PlaneDepth, b: PlaneDepth) PlaneDepth {
        return if (@backingInt(a) >= @backingInt(b)) a else b;
    }
};

/// Backing residency tier for an individual bit-plane page.
pub const PlaneTier = enum(u8) {
    none = 0,
    ssd = 1,
    ram = 2,
    vram = 3,

    pub inline fn rank(self: PlaneTier) u8 {
        return @backingInt(self);
    }
};

/// Byte layout for a prefix-compatible base + residual expert payload.
pub const PlaneLayout = struct {
    base_bytes: u32,
    residual_bytes: [MAX_RESIDUAL_PLANES]u32,

    pub fn initUniform(base_bytes: u32, residual_plane_bytes: u32) PlaneLayout {
        return .{
            .base_bytes = base_bytes,
            .residual_bytes = @splat(residual_plane_bytes),
        };
    }

    pub fn planeBytes(self: PlaneLayout, plane_idx: usize) u32 {
        if (plane_idx == 0) return self.base_bytes;
        if (plane_idx <= MAX_RESIDUAL_PLANES) return self.residual_bytes[plane_idx - 1];
        return 0;
    }

    /// Cumulative bytes for prefix `[0, depth)`.
    pub fn prefixBytes(self: PlaneLayout, depth: PlaneDepth) u64 {
        var total: u64 = 0;
        const count = depth.planeCount();
        for (0..count) |i| {
            total +|= self.planeBytes(i);
        }
        return total;
    }

    /// Delta bytes needed to upgrade a slot from `from_depth` to `to_depth`.
    /// Returns 0 when `to_depth <= from_depth` (prefix reuse).
    pub fn incrementalBytes(self: PlaneLayout, from_depth: PlaneDepth, to_depth: PlaneDepth) u64 {
        const start = from_depth.planeCount();
        const end = to_depth.planeCount();
        if (end <= start) return 0;
        var delta: u64 = 0;
        for (start..end) |i| {
            delta +|= self.planeBytes(i);
        }
        return delta;
    }

    pub fn fullBytes(self: PlaneLayout) u64 {
        return self.prefixBytes(.base_r4);
    }

    /// Verifies strict prefix compatibility between two depths.
    pub fn isPrefixCompatible(self: PlaneLayout, low: PlaneDepth, high: PlaneDepth) bool {
        if (@backingInt(low) > @backingInt(high)) return false;
        return self.prefixBytes(low) + self.incrementalBytes(low, high) == self.prefixBytes(high);
    }
};

/// Zero-copy BitNest draft-alias view over resident base/prefix planes.
pub const DraftAliasView = struct {
    layer_id: u16,
    expert_id: u16,
    base_format: BasePlaneFormat,
    base_offset: u64,
    alias_bytes: u64,
    alias_depth: PlaneDepth,
    alias_bits: u8,
};

/// Result of promoting a `BitPlaneSlot` to a deeper prefix depth.
pub const UpgradeDelta = struct {
    from_depth: PlaneDepth,
    to_depth: PlaneDepth,
    /// Bytes newly fetched for the residual/base delta.
    fetch_bytes: u64,
    /// Already-resident prefix bytes reused without re-transfer (PagedMoE).
    reused_prefix_bytes: u64,
    /// Lowest backing tier consulted among the newly promoted planes.
    source_tier: PlaneTier,
    /// True if all requested planes were already resident (or capped by budget).
    capped_by_budget: bool,
    capped_by_backing: bool,
};

/// Descriptor for one MoE expert managed as prefix-compatible bit-planes.
pub const BitPlaneSlot = struct {
    layer_id: u16,
    expert_id: u16,
    base_format: BasePlaneFormat = .fq2,
    base_pinned: bool = true,
    layout: PlaneLayout,

    /// Prefix-contiguous depths per tier (`vram <= ram <= ssd` when populated).
    vram_depth: PlaneDepth = .none,
    ram_depth: PlaneDepth = .none,
    ssd_depth: PlaneDepth = .base_r4,
    plane_tier: [MAX_PLANES]PlaneTier = @splat(.none),

    /// Base byte offset of plane 0 within the backing pool / arena.
    base_offset: u64 = 0,

    /// Access & REAP salience statistics (zero-alloc online EWMA).
    last_access_step: u64 = 0,
    access_count: u32 = 0,
    cold_miss_count: u32 = 0,
    gate_weight_ewma: f32 = 0.0,
    act_norm_ewma: f32 = 1.0,
    draft_alias_active: bool = false,
    /// Highest prefix depth currently pinned by active BitNest draft aliases.
    draft_alias_depth: PlaneDepth = .none,
    /// Reference count of active BitNest draft-alias views on this slot.
    draft_alias_refs: u32 = 0,

    pub const Error = error{
        InvalidLayout,
        InvalidBackingDepth,
        BasePlanePinned,
    };

    pub fn init(
        layer_id: u16,
        expert_id: u16,
        base_format: BasePlaneFormat,
        layout: PlaneLayout,
        ssd_depth: PlaneDepth,
        ram_depth: PlaneDepth,
        vram_depth: PlaneDepth,
        base_pinned: bool,
        base_offset: u64,
    ) Error!BitPlaneSlot {
        if (layout.base_bytes == 0) return error.InvalidLayout;
        if (@backingInt(vram_depth) > @backingInt(ram_depth) or
            @backingInt(ram_depth) > @backingInt(ssd_depth))
        {
            return error.InvalidBackingDepth;
        }
        var slot: BitPlaneSlot = .{
            .layer_id = layer_id,
            .expert_id = expert_id,
            .base_format = base_format,
            .base_pinned = base_pinned,
            .layout = layout,
            .vram_depth = vram_depth,
            .ram_depth = ram_depth,
            .ssd_depth = ssd_depth,
            .base_offset = base_offset,
        };
        slot.syncPlaneTiers();
        return slot;
    }

    /// Recomputes per-plane residency tier from prefix depths.
    pub fn syncPlaneTiers(self: *BitPlaneSlot) void {
        const v = self.vram_depth.planeCount();
        const r = self.ram_depth.planeCount();
        const s = self.ssd_depth.planeCount();
        for (0..MAX_PLANES) |i| {
            if (i < v) {
                self.plane_tier[i] = .vram;
            } else if (i < r) {
                self.plane_tier[i] = .ram;
            } else if (i < s) {
                self.plane_tier[i] = .ssd;
            } else {
                self.plane_tier[i] = .none;
            }
        }
    }

    /// Verifies strict prefix monotonicity across planes and tiers:
    /// `plane_tier[0] >= plane_tier[1] >= ... >= plane_tier[MAX_PLANES - 1]`,
    /// and matches `vram_depth`, `ram_depth`, `ssd_depth`.
    pub fn validatePrefixInvariant(self: *const BitPlaneSlot) bool {
        if (@backingInt(self.vram_depth) > @backingInt(self.ram_depth)) return false;
        if (@backingInt(self.ram_depth) > @backingInt(self.ssd_depth)) return false;
        var prev_rank: u8 = PlaneTier.vram.rank();
        var v_count: usize = 0;
        var r_count: usize = 0;
        var s_count: usize = 0;
        for (self.plane_tier) |t| {
            const tr = t.rank();
            if (tr > prev_rank) return false;
            prev_rank = tr;
            if (t == .vram) {
                v_count += 1;
                r_count += 1;
                s_count += 1;
            } else if (t == .ram) {
                r_count += 1;
                s_count += 1;
            } else if (t == .ssd) {
                s_count += 1;
            }
        }
        return v_count == self.vram_depth.planeCount() and
            r_count == self.ram_depth.planeCount() and
            s_count == self.ssd_depth.planeCount();
    }

    pub inline fn vramResidentBytes(self: *const BitPlaneSlot) u64 {
        return self.layout.prefixBytes(self.vram_depth);
    }

    pub inline fn ramResidentBytes(self: *const BitPlaneSlot) u64 {
        return self.layout.prefixBytes(self.ram_depth);
    }

    pub inline fn residentBits(self: *const BitPlaneSlot) u8 {
        return self.vram_depth.totalBits(self.base_format);
    }

    /// Returns the lowest VRAM depth that must remain resident due to
    /// `base_pinned` and any active BitNest draft-alias views.
    pub inline fn minResidentFloor(self: *const BitPlaneSlot) PlaneDepth {
        var floor: PlaneDepth = if (self.base_pinned and self.vram_depth.isAtLeast(.base)) .base else .none;
        if (self.draft_alias_active) {
            floor = PlaneDepth.max(floor, PlaneDepth.min(self.draft_alias_depth, self.vram_depth));
        }
        return floor;
    }

    /// Zero-copy BitNest draft-alias view reading only the prefix planes
    /// already resident in VRAM (no extra VRAM allocation required).
    /// Pins the aliased prefix depth until `releaseDraftAlias()` is called.
    pub fn draftAliasView(self: *BitPlaneSlot, requested_draft_depth: PlaneDepth) ?DraftAliasView {
        if (self.vram_depth == .none or requested_draft_depth == .none) return null;
        const alias_depth = PlaneDepth.min(requested_draft_depth, self.vram_depth);
        self.draft_alias_active = true;
        self.draft_alias_depth = PlaneDepth.max(self.draft_alias_depth, alias_depth);
        self.draft_alias_refs +|= 1;
        return .{
            .layer_id = self.layer_id,
            .expert_id = self.expert_id,
            .base_format = self.base_format,
            .base_offset = self.base_offset,
            .alias_bytes = self.layout.prefixBytes(alias_depth),
            .alias_depth = alias_depth,
            .alias_bits = alias_depth.totalBits(self.base_format),
        };
    }

    /// Releases one active BitNest draft-alias reference on this slot.
    /// Clears the alias pin once the last reference is released.
    pub fn releaseDraftAlias(self: *BitPlaneSlot) void {
        if (self.draft_alias_refs > 0) {
            self.draft_alias_refs -= 1;
        }
        if (self.draft_alias_refs == 0) {
            self.draft_alias_active = false;
            self.draft_alias_depth = .none;
        }
    }

    /// Records a token routing access and updates gate weight / activation norm EWMAs.
    pub fn recordAccess(
        self: *BitPlaneSlot,
        step_id: u64,
        gate_weight: f32,
        act_norm: f32,
        alpha: f32,
        was_vram_miss: bool,
    ) void {
        const a = clamp01(alpha);
        const gw = @max(@as(f32, 0.0), sanitizeFinite(gate_weight, 0.0));
        const an = @max(@as(f32, 0.0), sanitizeFinite(act_norm, 0.0));
        if (self.access_count == 0) {
            self.gate_weight_ewma = gw;
            self.act_norm_ewma = an;
        } else {
            self.gate_weight_ewma = self.gate_weight_ewma * (1.0 - a) + gw * a;
            self.act_norm_ewma = self.act_norm_ewma * (1.0 - a) + an * a;
        }
        self.last_access_step = step_id;
        self.access_count +|= 1;
        if (was_vram_miss) self.cold_miss_count +|= 1;
    }

    /// Promotes this slot upward from `vram_depth` toward `target_depth` without
    /// re-fetching already resident prefix planes, strictly bounded by
    /// `vram_free_bytes` and `ssd_depth`.
    pub fn promoteToDepth(
        self: *BitPlaneSlot,
        target_depth: PlaneDepth,
        vram_free_bytes: u64,
    ) UpgradeDelta {
        const from = self.vram_depth;
        const reused = self.layout.prefixBytes(from);
        if (@backingInt(target_depth) <= @backingInt(from)) {
            return .{
                .from_depth = from,
                .to_depth = from,
                .fetch_bytes = 0,
                .reused_prefix_bytes = reused,
                .source_tier = if (from == .none) .none else .vram,
                .capped_by_budget = false,
                .capped_by_backing = false,
            };
        }

        const backing_cap = self.ssd_depth;
        const capped_by_backing = @backingInt(target_depth) > @backingInt(backing_cap);
        const wanted = PlaneDepth.min(target_depth, backing_cap);

        var reached = from;
        var spent: u64 = 0;
        var source_tier: PlaneTier = .ram;
        var capped_by_budget = false;

        var idx = from.planeCount();
        const end = wanted.planeCount();
        while (idx < end) : (idx += 1) {
            const pbytes: u64 = self.layout.planeBytes(idx);
            if (spent +| pbytes > vram_free_bytes) {
                capped_by_budget = true;
                break;
            }
            if (self.plane_tier[idx] == .ssd) {
                source_tier = .ssd;
            }
            spent +|= pbytes;
            reached = PlaneDepth.fromPlaneCount(idx + 1);
        }

        if (reached != from) {
            self.vram_depth = reached;
            if (@backingInt(self.ram_depth) < @backingInt(reached)) {
                self.ram_depth = reached;
            }
            self.syncPlaneTiers();
        } else if (spent == 0) {
            source_tier = .none;
        }

        return .{
            .from_depth = from,
            .to_depth = reached,
            .fetch_bytes = spent,
            .reused_prefix_bytes = reused,
            .source_tier = source_tier,
            .capped_by_budget = capped_by_budget,
            .capped_by_backing = capped_by_backing,
        };
    }

    /// Evicts VRAM planes down to `target_depth` (strictly preserving prefix
    /// compatibility). Refuses to drop below `minResidentFloor()` (`base_pinned`
    /// and any active BitNest draft-alias depth). Returns VRAM bytes freed.
    pub fn evictToDepth(self: *BitPlaneSlot, target_depth: PlaneDepth) u64 {
        const floor = self.minResidentFloor();
        const clamped = PlaneDepth.max(target_depth, floor);
        if (@backingInt(clamped) >= @backingInt(self.vram_depth)) return 0;
        const freed = self.layout.incrementalBytes(clamped, self.vram_depth);
        self.vram_depth = clamped;
        if (self.vram_depth == .none) {
            self.draft_alias_active = false;
            self.draft_alias_depth = .none;
            self.draft_alias_refs = 0;
        }
        self.syncPlaneTiers();
        return freed;
    }

    /// Evicts one highest resident refinement plane from VRAM (respecting
    /// `base_pinned` and active BitNest draft-alias depth). Returns bytes
    /// freed, or 0 if nothing could be shed.
    pub fn shedTopPlane(self: *BitPlaneSlot) u64 {
        if (self.vram_depth == .none) return 0;
        return self.evictToDepth(self.vram_depth.stepDown());
    }
};

// ---------------------------------------------------------------------------
// PrecisionDowngradePolicy (MoE-APEX / HOBBIT)
// ---------------------------------------------------------------------------

pub const DowngradeReason = enum(u8) {
    none_full_precision,
    low_gate_weight,
    miss_rate_pressure,
    budget_cap,
    draft_alias,
    low_layer_sensitivity,
    draft_no_resident,
};

pub const PrecisionDowngradeConfig = struct {
    /// Target cache miss rate (0..1); overshooting pushes cold misses to lower bits.
    target_miss_rate: f32 = 0.15,
    /// Minimum depth allowed for cold-miss execution (usually `.base` = 2-bit).
    min_depth: PlaneDepth = .base,
    /// Maximum depth allowed when unconstrained.
    max_depth: PlaneDepth = .base_r4,
    /// Draft-step depth cap for BitNest alias reads.
    draft_depth: PlaneDepth = .base,
    /// Importance score thresholds (`gate_weight_norm * layer_sensitivity`).
    tier_r4_threshold: f32 = 0.80,
    tier_r3_threshold: f32 = 0.62,
    tier_r2_threshold: f32 = 0.42,
    tier_r1_threshold: f32 = 0.22,
    /// Penalty multiplier applied per unit miss-rate overshoot above target.
    miss_pressure_gain: f32 = 1.50,
    /// Minimum layer sensitivity applied to interior layers in the default U-curve.
    interior_sensitivity: f32 = 0.85,
    /// Peak sensitivity for boundary (shallow/deep) layers in the default U-curve.
    boundary_sensitivity: f32 = 1.25,
};

pub const PrecisionDecisionInput = struct {
    /// Normalized router gate weight in `[0, 1]`.
    gate_weight_norm: f32,
    /// Layer sensitivity factor (typically `0.5..1.5`; use `layerSensitivity`).
    layer_sensitivity: f32 = 1.0,
    /// Current observed miss rate in `[0, 1]`.
    observed_miss_rate: f32 = 0.0,
    /// True when the expert missed VRAM and must be fetched on the critical path.
    is_cache_miss: bool = true,
    /// True when running speculative draft (uses BitNest base alias).
    is_draft_step: bool = false,
    /// Controller ceiling from `MissRateBudgetController`.
    budget_max_depth: PlaneDepth = .base_r4,
    /// Already-resident prefix depth (reused without re-transfer).
    resident_depth: PlaneDepth = .none,
    /// Format & layout metadata for byte-savings accounting.
    base_format: BasePlaneFormat = .fq2,
    layout: PlaneLayout,
};

pub const PrecisionDecision = struct {
    depth: PlaneDepth,
    bits: u8,
    bytes_to_fetch: u64,
    full_fetch_bytes: u64,
    bytes_saved: u64,
    downgraded: bool,
    reason: DowngradeReason,
};

pub const PrecisionDowngradeTelemetry = struct {
    decisions_total: u64 = 0,
    downgrades_total: u64 = 0,
    full_precision_total: u64 = 0,
    draft_alias_total: u64 = 0,
    bytes_fetched_total: u64 = 0,
    bytes_saved_total: u64 = 0,

    pub fn byteSavingsRatio(self: PrecisionDowngradeTelemetry) f64 {
        const baseline = self.bytes_fetched_total +| self.bytes_saved_total;
        if (baseline == 0) return 0.0;
        return @as(f64, @floatFromInt(self.bytes_saved_total)) / @as(f64, @floatFromInt(baseline));
    }
};

/// Selects cold-copy bit-plane depth from normalized router gate weight,
/// miss-rate target, and layer sensitivity (MoE-APEX / HOBBIT).
pub const PrecisionDowngradePolicy = struct {
    cfg: PrecisionDowngradeConfig = .{},
    telemetry: PrecisionDowngradeTelemetry = .{},

    pub fn init(cfg: PrecisionDowngradeConfig) PrecisionDowngradePolicy {
        var norm = cfg;
        norm.target_miss_rate = clamp01(cfg.target_miss_rate);
        if (@backingInt(norm.min_depth) > @backingInt(norm.max_depth)) {
            norm.min_depth = norm.max_depth;
        }
        return .{ .cfg = norm };
    }

    /// Default U-shaped layer sensitivity curve (shallow and final MoE layers
    /// carry higher quantization error amplification).
    pub fn layerSensitivity(self: *const PrecisionDowngradePolicy, layer_id: usize, num_layers: usize) f32 {
        if (num_layers <= 2) return self.cfg.boundary_sensitivity;
        const pos = @as(f32, @floatFromInt(@min(layer_id, num_layers - 1))) /
            @as(f32, @floatFromInt(num_layers - 1));
        const dist_from_mid = @abs(pos - 0.5) * 2.0; // 0 at center, 1 at ends
        return self.cfg.interior_sensitivity +
            (self.cfg.boundary_sensitivity - self.cfg.interior_sensitivity) * (dist_from_mid * dist_from_mid);
    }

    pub fn decide(self: *PrecisionDowngradePolicy, input: PrecisionDecisionInput) PrecisionDecision {
        const min_d = PlaneDepth.max(.base, self.cfg.min_depth);
        const cap_d = PlaneDepth.min(self.cfg.max_depth, input.budget_max_depth);
        const effective_cap = PlaneDepth.max(min_d, cap_d);
        const full_bytes = input.layout.incrementalBytes(input.resident_depth, self.cfg.max_depth);

        var chosen: PlaneDepth = effective_cap;
        var reason: DowngradeReason = .none_full_precision;

        if (input.is_draft_step) {
            if (input.resident_depth == .none) {
                // Nothing resident in VRAM to alias: avoid fetching or claiming a draft hit.
                chosen = .none;
                reason = .draft_no_resident;
            } else {
                // Strictly cap BitNest draft alias to the resident prefix (zero fetch).
                chosen = PlaneDepth.min(self.cfg.draft_depth, PlaneDepth.min(effective_cap, input.resident_depth));
                chosen = PlaneDepth.max(chosen, .base);
                reason = .draft_alias;
                self.telemetry.draft_alias_total +|= 1;
            }
        } else if (!input.is_cache_miss) {
            // Resident hit: keep at least what is already resident up to budget cap.
            chosen = PlaneDepth.min(PlaneDepth.max(input.resident_depth, min_d), effective_cap);
            reason = if (@backingInt(chosen) < @backingInt(self.cfg.max_depth)) .budget_cap else .none_full_precision;
        } else {
            const gw = clamp01(input.gate_weight_norm);
            const sens = @max(@as(f32, 0.0), sanitizeFinite(input.layer_sensitivity, 1.0));
            const miss_rate = clamp01(input.observed_miss_rate);
            const overshoot = @max(@as(f32, 0.0), miss_rate - self.cfg.target_miss_rate);
            const pressure_penalty = overshoot * self.cfg.miss_pressure_gain;
            const raw_score = gw * sens;
            const adj_score = raw_score - pressure_penalty;

            const scored_depth: PlaneDepth = if (adj_score >= self.cfg.tier_r4_threshold)
                .base_r4
            else if (adj_score >= self.cfg.tier_r3_threshold)
                .base_r3
            else if (adj_score >= self.cfg.tier_r2_threshold)
                .base_r2
            else if (adj_score >= self.cfg.tier_r1_threshold)
                .base_r1
            else
                .base;

            chosen = PlaneDepth.max(min_d, PlaneDepth.min(scored_depth, effective_cap));

            if (@backingInt(chosen) < @backingInt(self.cfg.max_depth)) {
                if (@backingInt(input.budget_max_depth) < @backingInt(scored_depth)) {
                    reason = .budget_cap;
                } else if (pressure_penalty > 0.0 and raw_score >= self.cfg.tier_r4_threshold) {
                    reason = .miss_rate_pressure;
                } else if (pressure_penalty > 0.0 and adj_score < raw_score - 0.10) {
                    reason = .miss_rate_pressure;
                } else if (sens < 0.90 and gw >= self.cfg.tier_r2_threshold) {
                    reason = .low_layer_sensitivity;
                } else {
                    reason = .low_gate_weight;
                }
            }
        }

        const bytes_to_fetch = input.layout.incrementalBytes(input.resident_depth, chosen);
        const bytes_saved = full_bytes -| bytes_to_fetch;
        const downgraded = @backingInt(chosen) < @backingInt(self.cfg.max_depth);

        self.telemetry.decisions_total +|= 1;
        if (downgraded) {
            self.telemetry.downgrades_total +|= 1;
        } else {
            self.telemetry.full_precision_total +|= 1;
        }
        self.telemetry.bytes_fetched_total +|= bytes_to_fetch;
        self.telemetry.bytes_saved_total +|= bytes_saved;

        return .{
            .depth = chosen,
            .bits = chosen.totalBits(input.base_format),
            .bytes_to_fetch = bytes_to_fetch,
            .full_fetch_bytes = full_bytes,
            .bytes_saved = bytes_saved,
            .downgraded = downgraded,
            .reason = reason,
        };
    }

    pub fn snapshotTelemetry(self: *const PrecisionDowngradePolicy) PrecisionDowngradeTelemetry {
        return self.telemetry;
    }

    pub fn resetTelemetry(self: *PrecisionDowngradePolicy) void {
        self.telemetry = .{};
    }
};

// ---------------------------------------------------------------------------
// UnifiedImportanceArbitrator (RapidMoE + REAP)
// ---------------------------------------------------------------------------

pub const PlaneKind = enum(u8) {
    base = 0,
    residual = 1,
};

pub const ArbitratorConfig = struct {
    /// Steps until recency factor halves (`1 / (1 + age / half_life)`).
    recency_half_life_steps: f64 = 32.0,
    /// Marginal value multipliers for planes `[base, r1, r2, r3, r4]`.
    /// Diminishing returns guarantee `r4` is shed before `r1` and `base`.
    plane_marginal_weights: [MAX_PLANES]f64 = .{ 1.00, 0.42, 0.24, 0.14, 0.08 },
    /// Small epsilon preventing division by zero when computing utility per byte.
    min_reap_floor: f64 = 1e-6,
    /// Extra multiplier protecting base planes with active BitNest draft aliases.
    draft_alias_bonus: f64 = 1.50,
};

pub const PlaneArbitrationResult = struct {
    slot_index: usize,
    plane_index: usize,
    kind: PlaneKind,
    plane_bytes: u64,
    reap_importance: f64,
    utility_per_byte: f64,
    evictable: bool,
};

pub const PromotionCandidate = struct {
    slot_index: usize,
    target_depth: PlaneDepth,
    delta_bytes: u64,
    utility_per_byte: f64,
};

pub const ArbitratorTelemetry = struct {
    evictions_selected: u64 = 0,
    promotions_selected: u64 = 0,
    pinned_skips: u64 = 0,
    bytes_reclaimed_total: u64 = 0,
    bytes_promoted_total: u64 = 0,
};

/// Unifies REAP (`gate_weight * act_norm_ewma`) importance with RapidMoE
/// multi-level plane arbitration across pinned base and residual planes.
pub const UnifiedImportanceArbitrator = struct {
    cfg: ArbitratorConfig = .{},
    telemetry: ArbitratorTelemetry = .{},

    pub fn init(cfg: ArbitratorConfig) UnifiedImportanceArbitrator {
        var norm = cfg;
        if (norm.recency_half_life_steps <= 0.0 or !std.math.isFinite(norm.recency_half_life_steps)) {
            norm.recency_half_life_steps = 32.0;
        }
        return .{ .cfg = norm };
    }

    /// REAP online importance: `gate_weight_ewma * act_norm_ewma`.
    pub inline fn reapImportance(gate_weight_ewma: f32, act_norm_ewma: f32) f64 {
        const gw: f64 = @max(@as(f64, 0.0), @as(f64, sanitizeFinite(gate_weight_ewma, 0.0)));
        const an: f64 = @max(@as(f64, 0.0), @as(f64, sanitizeFinite(act_norm_ewma, 0.0)));
        return gw * an;
    }

    /// Scores one plane (`plane_idx = 0` for base, `1..4` for residual refinement)
    /// of `slot` at `now_step`. Higher `utility_per_byte` means keep/promote first.
    pub fn scorePlane(
        self: *const UnifiedImportanceArbitrator,
        slot: *const BitPlaneSlot,
        plane_idx: usize,
        layer_sensitivity: f32,
        now_step: u64,
    ) f64 {
        if (plane_idx >= MAX_PLANES) return 0.0;
        const pbytes: u64 = slot.layout.planeBytes(plane_idx);
        if (pbytes == 0) return 0.0;

        const reap = @max(self.cfg.min_reap_floor, reapImportance(slot.gate_weight_ewma, slot.act_norm_ewma));
        const sens: f64 = @max(@as(f64, 0.05), @as(f64, sanitizeFinite(layer_sensitivity, 1.0)));
        const age: f64 = @floatFromInt(now_step -| slot.last_access_step);
        const recency: f64 = 1.0 / (1.0 + age / self.cfg.recency_half_life_steps);
        const marginal = self.cfg.plane_marginal_weights[plane_idx];
        const alias_mult: f64 = if (plane_idx == 0 and slot.draft_alias_active) self.cfg.draft_alias_bonus else 1.0;

        // Normalize to KiB so float magnitude stays well-conditioned.
        const kib = @as(f64, @floatFromInt(pbytes)) / 1024.0;
        return (reap * sens * recency * marginal * alias_mult) / @max(1e-6, kib);
    }

    /// Selects the lowest-utility evictable top plane across `slots`.
    /// Respects prefix integrity (only the highest currently resident VRAM plane
    /// of a slot is eligible for eviction) and `base_pinned`.
    /// Deterministic tie-breaking: lower utility/byte, higher plane_idx,
    /// older last_access_step, higher layer_id, higher expert_id.
    pub fn selectEvictionVictim(
        self: *UnifiedImportanceArbitrator,
        slots: []const BitPlaneSlot,
        layer_sensitivities: []const f32,
        now_step: u64,
    ) ?PlaneArbitrationResult {
        var best: ?PlaneArbitrationResult = null;
        var best_slot: ?*const BitPlaneSlot = null;

        for (slots, 0..) |*slot, idx| {
            if (slot.vram_depth == .none) continue;
            if (@backingInt(slot.vram_depth) <= @backingInt(slot.minResidentFloor())) {
                self.telemetry.pinned_skips +|= 1;
                continue;
            }
            const top_plane = slot.vram_depth.planeCount() - 1;
            const sens: f32 = if (slot.layer_id < layer_sensitivities.len)
                layer_sensitivities[slot.layer_id]
            else
                1.0;
            const util = self.scorePlane(slot, top_plane, sens, now_step);
            const pbytes: u64 = slot.layout.planeBytes(top_plane);
            const cand: PlaneArbitrationResult = .{
                .slot_index = idx,
                .plane_index = top_plane,
                .kind = if (top_plane == 0) .base else .residual,
                .plane_bytes = pbytes,
                .reap_importance = reapImportance(slot.gate_weight_ewma, slot.act_norm_ewma),
                .utility_per_byte = util,
                .evictable = true,
            };

            if (best == null) {
                best = cand;
                best_slot = slot;
                continue;
            }

            const cur = best.?;
            const cur_slot = best_slot.?;
            const is_worse = if (cand.utility_per_byte != cur.utility_per_byte)
                cand.utility_per_byte < cur.utility_per_byte
            else if (cand.plane_index != cur.plane_index)
                cand.plane_index > cur.plane_index
            else if (slot.last_access_step != cur_slot.last_access_step)
                slot.last_access_step < cur_slot.last_access_step
            else if (slot.layer_id != cur_slot.layer_id)
                slot.layer_id > cur_slot.layer_id
            else
                slot.expert_id > cur_slot.expert_id;

            if (is_worse) {
                best = cand;
                best_slot = slot;
            }
        }

        if (best) |chosen| {
            self.telemetry.evictions_selected +|= 1;
            self.telemetry.bytes_reclaimed_total +|= chosen.plane_bytes;
        }
        return best;
    }

    /// Selects the highest-utility single-plane promotion across `slots` that
    /// fits within `free_vram_bytes` and `max_depth`.
    pub fn selectPromotionCandidate(
        self: *UnifiedImportanceArbitrator,
        slots: []const BitPlaneSlot,
        layer_sensitivities: []const f32,
        max_depth: PlaneDepth,
        free_vram_bytes: u64,
        now_step: u64,
    ) ?PromotionCandidate {
        var best: ?PromotionCandidate = null;
        var best_slot: ?*const BitPlaneSlot = null;

        for (slots, 0..) |*slot, idx| {
            const cap = PlaneDepth.min(max_depth, slot.ssd_depth);
            if (@backingInt(slot.vram_depth) >= @backingInt(cap)) continue;
            const next_plane_idx = slot.vram_depth.planeCount();
            const delta: u64 = slot.layout.planeBytes(next_plane_idx);
            if (delta == 0 or delta > free_vram_bytes) continue;

            const sens: f32 = if (slot.layer_id < layer_sensitivities.len)
                layer_sensitivities[slot.layer_id]
            else
                1.0;
            const util = self.scorePlane(slot, next_plane_idx, sens, now_step);
            const cand: PromotionCandidate = .{
                .slot_index = idx,
                .target_depth = PlaneDepth.fromPlaneCount(next_plane_idx + 1),
                .delta_bytes = delta,
                .utility_per_byte = util,
            };

            if (best == null) {
                best = cand;
                best_slot = slot;
                continue;
            }

            const cur = best.?;
            const cur_slot = best_slot.?;
            const is_better = if (cand.utility_per_byte != cur.utility_per_byte)
                cand.utility_per_byte > cur.utility_per_byte
            else if (cand.target_depth != cur.target_depth)
                @backingInt(cand.target_depth) < @backingInt(cur.target_depth)
            else if (slot.layer_id != cur_slot.layer_id)
                slot.layer_id < cur_slot.layer_id
            else
                slot.expert_id < cur_slot.expert_id;

            if (is_better) {
                best = cand;
                best_slot = slot;
            }
        }

        if (best) |chosen| {
            self.telemetry.promotions_selected +|= 1;
            self.telemetry.bytes_promoted_total +|= chosen.delta_bytes;
        }
        return best;
    }

    pub fn snapshotTelemetry(self: *const UnifiedImportanceArbitrator) ArbitratorTelemetry {
        return self.telemetry;
    }
};

// ---------------------------------------------------------------------------
// MissRateBudgetController (SliceMoE DBSC + kfd_evicted_ms_delta == 0 guard)
// ---------------------------------------------------------------------------

pub const PhaseMode = enum(u8) {
    warmup = 0,
    prefill = 1,
    decode = 2,
};

pub const MissRateBudgetConfig = struct {
    /// Total VRAM budget assigned to the MoE expert cache pool.
    total_vram_bytes: u64,
    /// Hard safety reserve held back to guarantee `kfd_evicted_ms_delta == 0`.
    safety_reserve_bytes: u64,
    /// Target miss rate in `[0, 1]` (SliceMoE constraint).
    target_miss_rate: f32 = 0.15,
    /// Hysteresis deadband around `target_miss_rate` to avoid depth thrashing.
    miss_rate_hysteresis: f32 = 0.03,
    /// Minimum steps between automatic depth changes (except emergency shed).
    cooldown_steps: u64 = 4,
    /// EWMA smoothing factor for observed miss rate updates.
    miss_ewma_alpha: f32 = 0.25,
    /// Initial/floor depth (usually `.base` = 2-bit).
    min_depth: PlaneDepth = .base,
    /// Maximum allowable depth (usually `.base_r4` = 6-bit).
    max_depth: PlaneDepth = .base_r4,
    /// Steps spent in warmup before aggressive expansion is allowed.
    warmup_steps: u64 = 8,
    /// Depth cap enforced during `prefill` phase to protect decode residency.
    prefill_max_depth: PlaneDepth = .base_r2,
};

pub const BudgetDirective = struct {
    max_depth: PlaneDepth,
    usable_vram_bytes: u64,
    used_vram_bytes: u64,
    free_vram_bytes: u64,
    shed_required_bytes: u64,
    observed_miss_rate: f32,
    phase: PhaseMode,
    zero_eviction_ok: bool,
    emergency_shed: bool,
};

pub const BudgetTelemetry = struct {
    accesses_total: u64 = 0,
    hits_total: u64 = 0,
    misses_total: u64 = 0,
    depth_downgrades: u64 = 0,
    depth_upgrades: u64 = 0,
    emergency_sheds: u64 = 0,
    reservations_denied: u64 = 0,
    max_used_vram_bytes: u64 = 0,
    last_kfd_evicted_ms_delta: u64 = 0,
};

/// Enforces hard VRAM budget ceilings (`kfd_evicted_ms_delta == 0`) and adapts
/// resident bit-plane depth (`base` .. `base_r4`) to hold the miss-rate target.
pub const MissRateBudgetController = struct {
    cfg: MissRateBudgetConfig,
    usable_vram_bytes: u64,
    used_vram_bytes: u64 = 0,
    current_max_depth: PlaneDepth,
    phase: PhaseMode = .warmup,
    observed_miss_rate: f32 = 0.0,
    last_adjust_step: u64 = 0,
    has_adjusted: bool = false,
    telemetry: BudgetTelemetry = .{},

    pub const Error = error{
        ReserveExceedsTotalVram,
        InvalidDepthBounds,
    };

    pub fn init(cfg: MissRateBudgetConfig) Error!MissRateBudgetController {
        if (cfg.safety_reserve_bytes > cfg.total_vram_bytes) {
            return error.ReserveExceedsTotalVram;
        }
        if (@backingInt(cfg.min_depth) > @backingInt(cfg.max_depth)) {
            return error.InvalidDepthBounds;
        }
        var norm = cfg;
        norm.target_miss_rate = clamp01(cfg.target_miss_rate);
        norm.miss_rate_hysteresis = clamp01(cfg.miss_rate_hysteresis);
        norm.miss_ewma_alpha = clamp01(cfg.miss_ewma_alpha);

        return .{
            .cfg = norm,
            .usable_vram_bytes = cfg.total_vram_bytes - cfg.safety_reserve_bytes,
            .current_max_depth = norm.min_depth,
            .phase = if (cfg.warmup_steps > 0) .warmup else .decode,
        };
    }

    pub inline fn freeVramBytes(self: *const MissRateBudgetController) u64 {
        return self.usable_vram_bytes -| self.used_vram_bytes;
    }

    pub inline fn overBudgetBytes(self: *const MissRateBudgetController) u64 {
        return self.used_vram_bytes -| self.usable_vram_bytes;
    }

    pub fn setPhase(self: *MissRateBudgetController, phase: PhaseMode) void {
        self.phase = phase;
        if (phase == .prefill and @backingInt(self.current_max_depth) > @backingInt(self.cfg.prefill_max_depth)) {
            self.current_max_depth = PlaneDepth.max(self.cfg.min_depth, self.cfg.prefill_max_depth);
        }
    }

    /// Strict admission gate: never permits `used_vram_bytes` to exceed `usable_vram_bytes`.
    pub fn tryReserveVram(self: *MissRateBudgetController, bytes: u64) bool {
        if (bytes > self.freeVramBytes()) {
            self.telemetry.reservations_denied +|= 1;
            return false;
        }
        self.used_vram_bytes += bytes;
        if (self.used_vram_bytes > self.telemetry.max_used_vram_bytes) {
            self.telemetry.max_used_vram_bytes = self.used_vram_bytes;
        }
        return true;
    }

    pub fn releaseVram(self: *MissRateBudgetController, bytes: u64) void {
        self.used_vram_bytes -|= bytes;
    }

    /// Updates sliding miss-rate EWMA on each expert lookup.
    pub fn recordAccess(self: *MissRateBudgetController, hit: bool) void {
        const sample: f32 = if (hit) 0.0 else 1.0;
        if (self.telemetry.accesses_total == 0) {
            self.observed_miss_rate = sample;
        } else {
            const a = self.cfg.miss_ewma_alpha;
            self.observed_miss_rate = self.observed_miss_rate * (1.0 - a) + sample * a;
        }
        self.telemetry.accesses_total +|= 1;
        if (hit) {
            self.telemetry.hits_total +|= 1;
        } else {
            self.telemetry.misses_total +|= 1;
        }
    }

    /// Adjusts `current_max_depth` and verifies `kfd_evicted_ms_delta == 0`.
    /// Any nonzero `kfd_evicted_ms_delta` triggers an immediate emergency clamp
    /// down to `min_depth` bypassing cooldown.
    pub fn updateBudget(
        self: *MissRateBudgetController,
        step_id: u64,
        kfd_evicted_ms_delta: u64,
    ) BudgetDirective {
        self.telemetry.last_kfd_evicted_ms_delta = kfd_evicted_ms_delta;
        const zero_eviction_ok = kfd_evicted_ms_delta == 0;
        var emergency_shed = false;

        if (!zero_eviction_ok) {
            emergency_shed = true;
            self.telemetry.emergency_sheds +|= 1;
            if (@backingInt(self.current_max_depth) > @backingInt(self.cfg.min_depth)) {
                self.current_max_depth = self.cfg.min_depth;
                self.telemetry.depth_downgrades +|= 1;
            }
            self.last_adjust_step = step_id;
            self.has_adjusted = true;
        } else {
            if (self.phase == .warmup and step_id >= self.cfg.warmup_steps) {
                self.phase = .decode;
            }

            const cooldown_ready = !self.has_adjusted or (step_id -| self.last_adjust_step >= self.cfg.cooldown_steps);
            const phase_cap = if (self.phase == .prefill)
                PlaneDepth.min(self.cfg.max_depth, self.cfg.prefill_max_depth)
            else if (self.phase == .warmup)
                PlaneDepth.min(self.cfg.max_depth, PlaneDepth.max(self.cfg.min_depth, .base_r1))
            else
                self.cfg.max_depth;

            if (cooldown_ready) {
                const hi = @min(@as(f32, 1.0), self.cfg.target_miss_rate + self.cfg.miss_rate_hysteresis);
                const lo = @max(@as(f32, 0.0), self.cfg.target_miss_rate - self.cfg.miss_rate_hysteresis);
                const prev = self.current_max_depth;

                if (self.observed_miss_rate > hi or self.overBudgetBytes() > 0) {
                    const next = PlaneDepth.max(self.cfg.min_depth, prev.stepDown());
                    if (next != prev) {
                        self.current_max_depth = next;
                        self.telemetry.depth_downgrades +|= 1;
                        self.last_adjust_step = step_id;
                        self.has_adjusted = true;
                    }
                } else if (self.observed_miss_rate <= lo and self.telemetry.accesses_total > 0 and self.freeVramBytes() > 0) {
                    const next = PlaneDepth.min(phase_cap, prev.stepUp());
                    if (next != prev) {
                        self.current_max_depth = next;
                        self.telemetry.depth_upgrades +|= 1;
                        self.last_adjust_step = step_id;
                        self.has_adjusted = true;
                    }
                }
            }

            if (@backingInt(self.current_max_depth) > @backingInt(phase_cap)) {
                self.current_max_depth = PlaneDepth.max(self.cfg.min_depth, phase_cap);
            }
        }

        // Under emergency eviction pressure, shed all residual planes down to usable - 25% slack if needed.
        const shed_required: u64 = if (emergency_shed)
            @max(self.overBudgetBytes(), self.used_vram_bytes / 4)
        else
            self.overBudgetBytes();

        return .{
            .max_depth = self.current_max_depth,
            .usable_vram_bytes = self.usable_vram_bytes,
            .used_vram_bytes = self.used_vram_bytes,
            .free_vram_bytes = self.freeVramBytes(),
            .shed_required_bytes = shed_required,
            .observed_miss_rate = self.observed_miss_rate,
            .phase = self.phase,
            .zero_eviction_ok = zero_eviction_ok,
            .emergency_shed = emergency_shed,
        };
    }

    /// Rebalances a slice of `BitPlaneSlot`s by shedding lowest-utility top planes
    /// via `arbitrator` until `shed_required_bytes` is reclaimed (or no evictable
    /// planes remain). Returns total bytes reclaimed.
    pub fn rebalanceShed(
        self: *MissRateBudgetController,
        arbitrator: *UnifiedImportanceArbitrator,
        slots: []BitPlaneSlot,
        layer_sensitivities: []const f32,
        target_shed_bytes: u64,
        now_step: u64,
    ) u64 {
        var reclaimed: u64 = 0;
        while (reclaimed < target_shed_bytes) {
            const victim = arbitrator.selectEvictionVictim(slots, layer_sensitivities, now_step) orelse break;
            const freed = slots[victim.slot_index].shedTopPlane();
            if (freed == 0) break;
            self.releaseVram(freed);
            reclaimed +|= freed;
        }
        return reclaimed;
    }

    pub fn snapshotTelemetry(self: *const MissRateBudgetController) BudgetTelemetry {
        return self.telemetry;
    }
};

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

inline fn sanitizeFinite(v: f32, fallback: f32) f32 {
    return if (std.math.isFinite(v)) v else fallback;
}

inline fn clamp01(v: f32) f32 {
    const f = sanitizeFinite(v, 0.0);
    if (f < 0.0) return 0.0;
    if (f > 1.0) return 1.0;
    return f;
}

// ---------------------------------------------------------------------------
// Inline tests
// ---------------------------------------------------------------------------

test "BitPlaneSlot preserves prefix compatibility, reuses base, and exposes BitNest draft alias" {
    const layout = PlaneLayout.initUniform(1024, 512);
    try std.testing.expect(layout.isPrefixCompatible(.base, .base_r4));
    try std.testing.expectEqual(@as(u64, 1024), layout.prefixBytes(.base));
    try std.testing.expectEqual(@as(u64, 3072), layout.fullBytes());
    try std.testing.expectEqual(@as(u64, 1024), layout.incrementalBytes(.base, .base_r2));

    var slot = try BitPlaneSlot.init(3, 17, .fq2, layout, .base_r4, .base_r1, .base, true, 4096);
    try std.testing.expect(slot.validatePrefixInvariant());
    try std.testing.expectEqual(@as(u8, 2), slot.residentBits());
    try std.testing.expectEqual(@as(u64, 1024), slot.vramResidentBytes());

    // Promote base -> base_r2: r1 comes from RAM, r2 comes from SSD; base (1024B) reused.
    const up = slot.promoteToDepth(.base_r2, 1024);
    try std.testing.expect(slot.validatePrefixInvariant());
    try std.testing.expectEqual(PlaneDepth.base, up.from_depth);
    try std.testing.expectEqual(PlaneDepth.base_r2, up.to_depth);
    try std.testing.expectEqual(@as(u64, 1024), up.fetch_bytes);
    try std.testing.expectEqual(@as(u64, 1024), up.reused_prefix_bytes);
    try std.testing.expectEqual(PlaneTier.ssd, up.source_tier);
    try std.testing.expect(!up.capped_by_budget);
    try std.testing.expectEqual(@as(u8, 4), slot.residentBits());

    // Promoting beyond available budget caps cleanly without breaking prefix invariant.
    const up2 = slot.promoteToDepth(.base_r4, 512);
    try std.testing.expect(slot.validatePrefixInvariant());
    try std.testing.expectEqual(PlaneDepth.base_r3, up2.to_depth);
    try std.testing.expect(up2.capped_by_budget);
    try std.testing.expectEqual(@as(u64, 512), up2.fetch_bytes);

    // BitNest draft alias reuses resident prefix with zero extra VRAM allocation.
    const alias = slot.draftAliasView(.base_r1).?;
    try std.testing.expectEqual(@as(u64, 4096), alias.base_offset);
    try std.testing.expectEqual(@as(u64, 1536), alias.alias_bytes);
    try std.testing.expectEqual(@as(u8, 3), alias.alias_bits);
    try std.testing.expect(slot.draft_alias_active);
    try std.testing.expectEqual(PlaneDepth.base_r1, slot.draft_alias_depth);
    try std.testing.expectEqual(@as(u32, 1), slot.draft_alias_refs);

    // Active alias pins `.base_r1`: eviction reclaims only r3+r2 (1024B) and stops at `.base_r1`.
    const freed_above_alias = slot.evictToDepth(.none);
    try std.testing.expect(slot.validatePrefixInvariant());
    try std.testing.expectEqual(PlaneDepth.base_r1, slot.vram_depth);
    try std.testing.expectEqual(@as(u64, 1024), freed_above_alias);
    try std.testing.expectEqual(@as(u64, 0), slot.shedTopPlane());

    // Arbitrator also skips a slot pinned solely by an active draft alias deeper than `.base`.
    var arb = UnifiedImportanceArbitrator.init(.{});
    try std.testing.expect(arb.selectEvictionVictim(&.{slot}, &.{1.0}, 10) == null);
    try std.testing.expectEqual(@as(u64, 1), arb.snapshotTelemetry().pinned_skips);

    // Multiple alias holders keep the pin until all references are released.
    _ = slot.draftAliasView(.base).?;
    try std.testing.expectEqual(@as(u32, 2), slot.draft_alias_refs);
    slot.releaseDraftAlias();
    try std.testing.expect(slot.draft_alias_active);
    try std.testing.expectEqual(@as(u64, 0), slot.shedTopPlane());
    slot.releaseDraftAlias();
    try std.testing.expect(!slot.draft_alias_active);
    try std.testing.expectEqual(PlaneDepth.none, slot.draft_alias_depth);

    // After releasing the alias, r1 (512B) can be shed; pinned base prevents eviction below `.base`.
    const freed_r1 = slot.evictToDepth(.none);
    try std.testing.expect(slot.validatePrefixInvariant());
    try std.testing.expectEqual(PlaneDepth.base, slot.vram_depth);
    try std.testing.expectEqual(@as(u64, 512), freed_r1);
    try std.testing.expectEqual(@as(u64, 0), slot.shedTopPlane());

    // Unpinning allows full eviction.
    slot.base_pinned = false;
    try std.testing.expectEqual(@as(u64, 1024), slot.shedTopPlane());
    try std.testing.expectEqual(PlaneDepth.none, slot.vram_depth);
    try std.testing.expect(!slot.draft_alias_active);
    try std.testing.expect(slot.draftAliasView(.base) == null);
    try std.testing.expect(slot.validatePrefixInvariant());
}

test "BitPlaneSlot rejects invalid layout and backing order" {
    const zero_base = PlaneLayout.initUniform(0, 512);
    try std.testing.expectError(
        error.InvalidLayout,
        BitPlaneSlot.init(0, 0, .u2, zero_base, .base_r4, .base_r2, .base, true, 0),
    );
    const valid = PlaneLayout.initUniform(512, 256);
    try std.testing.expectError(
        error.InvalidBackingDepth,
        BitPlaneSlot.init(0, 0, .u2, valid, .base_r2, .base_r3, .base, true, 0),
    );
    try std.testing.expectError(
        error.InvalidBackingDepth,
        BitPlaneSlot.init(0, 0, .u2, valid, .base_r4, .base, .base_r2, true, 0),
    );
}

test "PrecisionDowngradePolicy adapts bitwidth to gate weight, miss pressure, sensitivity, and draft alias" {
    const layout = PlaneLayout.initUniform(2048, 1024);
    var policy = PrecisionDowngradePolicy.init(.{
        .target_miss_rate = 0.15,
        .min_depth = .base,
        .max_depth = .base_r4,
        .draft_depth = .base,
    });

    // U-shaped sensitivity curve favors boundary layers over center layer.
    try std.testing.expect(policy.layerSensitivity(0, 32) > policy.layerSensitivity(16, 32));
    try std.testing.expect(policy.layerSensitivity(31, 32) > policy.layerSensitivity(16, 32));

    // High gate weight + boundary sensitivity + healthy miss rate => full precision.
    const d_full = policy.decide(.{
        .gate_weight_norm = 0.90,
        .layer_sensitivity = 1.15,
        .observed_miss_rate = 0.10,
        .layout = layout,
    });
    try std.testing.expectEqual(PlaneDepth.base_r4, d_full.depth);
    try std.testing.expect(!d_full.downgraded);
    try std.testing.expectEqual(@as(u64, 0), d_full.bytes_saved);

    // Low gate weight cold miss downgrades aggressively to base (saves 4096 B).
    const d_low = policy.decide(.{
        .gate_weight_norm = 0.10,
        .layer_sensitivity = 0.90,
        .observed_miss_rate = 0.10,
        .layout = layout,
    });
    try std.testing.expectEqual(PlaneDepth.base, d_low.depth);
    try std.testing.expect(d_low.downgraded);
    try std.testing.expectEqual(DowngradeReason.low_gate_weight, d_low.reason);
    try std.testing.expectEqual(@as(u64, 4096), d_low.bytes_saved);

    // High miss-rate overshoot pushes a high-gate cold miss down to lower bitwidth.
    const d_press = policy.decide(.{
        .gate_weight_norm = 0.85,
        .layer_sensitivity = 1.0,
        .observed_miss_rate = 0.55,
        .layout = layout,
    });
    try std.testing.expect(@backingInt(d_press.depth) < @backingInt(PlaneDepth.base_r4));
    try std.testing.expectEqual(DowngradeReason.miss_rate_pressure, d_press.reason);

    // Speculative draft uses BitNest base alias strictly within resident prefix (zero fetch).
    const d_draft = policy.decide(.{
        .gate_weight_norm = 0.99,
        .is_draft_step = true,
        .resident_depth = .base,
        .layout = layout,
    });
    try std.testing.expectEqual(PlaneDepth.base, d_draft.depth);
    try std.testing.expectEqual(@as(u64, 0), d_draft.bytes_to_fetch);
    try std.testing.expectEqual(DowngradeReason.draft_alias, d_draft.reason);

    const t = policy.snapshotTelemetry();
    try std.testing.expectEqual(@as(u64, 4), t.decisions_total);
    try std.testing.expectEqual(@as(u64, 3), t.downgrades_total);
    try std.testing.expectEqual(@as(u64, 1), t.draft_alias_total);
    try std.testing.expect(t.byteSavingsRatio() > 0.4);

    // Draft alias capped to resident prefix even when draft_depth is deeper (resident=.base < draft=.base_r1),
    // and no-resident case avoids fetching or claiming a draft_alias hit.
    var deeper_draft_policy = PrecisionDowngradePolicy.init(.{
        .target_miss_rate = 0.15,
        .min_depth = .base,
        .max_depth = .base_r4,
        .draft_depth = .base_r1,
    });
    const d_capped = deeper_draft_policy.decide(.{
        .gate_weight_norm = 0.99,
        .is_draft_step = true,
        .resident_depth = .base,
        .layout = layout,
    });
    try std.testing.expectEqual(PlaneDepth.base, d_capped.depth);
    try std.testing.expectEqual(@as(u64, 0), d_capped.bytes_to_fetch);
    try std.testing.expectEqual(DowngradeReason.draft_alias, d_capped.reason);
    try std.testing.expectEqual(@as(u64, 1), deeper_draft_policy.snapshotTelemetry().draft_alias_total);

    const d_none = deeper_draft_policy.decide(.{
        .gate_weight_norm = 0.99,
        .is_draft_step = true,
        .resident_depth = .none,
        .layout = layout,
    });
    try std.testing.expectEqual(PlaneDepth.none, d_none.depth);
    try std.testing.expectEqual(@as(u8, 0), d_none.bits);
    try std.testing.expectEqual(@as(u64, 0), d_none.bytes_to_fetch);
    try std.testing.expectEqual(DowngradeReason.draft_no_resident, d_none.reason);
    try std.testing.expectEqual(@as(u64, 1), deeper_draft_policy.snapshotTelemetry().draft_alias_total);
}

test "UnifiedImportanceArbitrator prioritizes REAP salience and sheds high residuals before pinned bases" {
    const layout = PlaneLayout.initUniform(4096, 2048);
    var slots: [3]BitPlaneSlot = .{
        // Slot 0: hot expert with high gate * act_norm at base_r3.
        try BitPlaneSlot.init(0, 1, .fq2, layout, .base_r4, .base_r3, .base_r3, true, 0),
        // Slot 1: cold expert with low gate * act_norm at base_r3.
        try BitPlaneSlot.init(1, 2, .fq2, layout, .base_r4, .base_r3, .base_r3, true, 16384),
        // Slot 2: pinned base-only expert (must NEVER be evicted).
        try BitPlaneSlot.init(2, 3, .fq2, layout, .base_r4, .base, .base, true, 32768),
    };
    slots[0].recordAccess(100, 0.85, 3.0, 0.5, false);
    slots[1].recordAccess(10, 0.05, 0.5, 0.5, true);
    slots[2].recordAccess(1, 0.01, 0.1, 0.5, true);

    const sens: [3]f32 = .{ 1.1, 0.9, 0.8 };
    var arb = UnifiedImportanceArbitrator.init(.{});

    // Cold slot 1's top residual plane (index 3, r3) is evicted first; pinned slot 2 is skipped.
    const victim = arb.selectEvictionVictim(&slots, &sens, 100).?;
    try std.testing.expectEqual(@as(usize, 1), victim.slot_index);
    try std.testing.expectEqual(@as(usize, 3), victim.plane_index);
    try std.testing.expectEqual(PlaneKind.residual, victim.kind);
    try std.testing.expect(arb.snapshotTelemetry().pinned_skips >= 1);

    // Promotion picks hot slot 0's next plane (base_r4) when budget allows.
    const promo = arb.selectPromotionCandidate(&slots, &sens, .base_r4, 2048, 100).?;
    try std.testing.expectEqual(@as(usize, 0), promo.slot_index);
    try std.testing.expectEqual(PlaneDepth.base_r4, promo.target_depth);
    try std.testing.expectEqual(@as(u64, 2048), promo.delta_bytes);

    // Budget smaller than residual plane yields no promotion candidate.
    try std.testing.expect(arb.selectPromotionCandidate(&slots, &sens, .base_r4, 512, 100) == null);

    // Deterministic tie-breaking: two identical cold slots pick higher plane/layer/expert deterministically.
    var tie_slots: [2]BitPlaneSlot = .{
        try BitPlaneSlot.init(0, 5, .u2, layout, .base_r4, .base_r1, .base_r1, true, 0),
        try BitPlaneSlot.init(0, 9, .u2, layout, .base_r4, .base_r1, .base_r1, true, 8192),
    };
    tie_slots[0].recordAccess(50, 0.2, 1.0, 1.0, false);
    tie_slots[1].recordAccess(50, 0.2, 1.0, 1.0, false);
    const tie_v = arb.selectEvictionVictim(&tie_slots, &.{1.0}, 50).?;
    try std.testing.expectEqual(@as(usize, 1), tie_v.slot_index);
}

test "MissRateBudgetController enforces VRAM cap, zero kfd eviction, and rebalances residuals" {
    try std.testing.expectError(error.ReserveExceedsTotalVram, MissRateBudgetController.init(.{
        .total_vram_bytes = 1000,
        .safety_reserve_bytes = 1001,
    }));

    var ctrl = try MissRateBudgetController.init(.{
        .total_vram_bytes = 20_000,
        .safety_reserve_bytes = 4_000,
        .target_miss_rate = 0.20,
        .miss_rate_hysteresis = 0.05,
        .cooldown_steps = 2,
        .miss_ewma_alpha = 0.5,
        .warmup_steps = 2,
        .min_depth = .base,
        .max_depth = .base_r4,
    });
    try std.testing.expectEqual(@as(u64, 16_000), ctrl.usable_vram_bytes);

    // Never overcommits beyond usable bytes (total - safety_reserve).
    try std.testing.expect(ctrl.tryReserveVram(12_000));
    try std.testing.expect(!ctrl.tryReserveVram(5_000));
    try std.testing.expectEqual(@as(u64, 12_000), ctrl.used_vram_bytes);
    try std.testing.expectEqual(@as(u64, 1), ctrl.snapshotTelemetry().reservations_denied);

    // Low miss rate after warmup allows depth upgrade.
    ctrl.recordAccess(true);
    ctrl.recordAccess(true);
    const d1 = ctrl.updateBudget(4, 0);
    try std.testing.expect(d1.zero_eviction_ok);
    try std.testing.expectEqual(PhaseMode.decode, d1.phase);
    try std.testing.expectEqual(PlaneDepth.base_r1, d1.max_depth);

    // Cooldown prevents instant jump on step 5.
    const d_cool = ctrl.updateBudget(5, 0);
    try std.testing.expectEqual(PlaneDepth.base_r1, d_cool.max_depth);

    // Nonzero kfd_evicted_ms_delta triggers emergency clamp immediately bypassing cooldown.
    const d_em = ctrl.updateBudget(5, 7);
    try std.testing.expect(!d_em.zero_eviction_ok);
    try std.testing.expect(d_em.emergency_shed);
    try std.testing.expectEqual(PlaneDepth.base, d_em.max_depth);
    try std.testing.expect(d_em.shed_required_bytes > 0);

    // Rebalance sheds residuals while keeping pinned bases and updating used VRAM.
    const layout = PlaneLayout.initUniform(4000, 2000);
    var slots: [2]BitPlaneSlot = .{
        try BitPlaneSlot.init(0, 0, .fq2, layout, .base_r4, .base_r2, .base_r2, true, 0),
        try BitPlaneSlot.init(0, 1, .fq2, layout, .base_r4, .base_r1, .base_r1, true, 8000),
    };
    slots[0].recordAccess(10, 0.9, 2.0, 1.0, false);
    slots[1].recordAccess(2, 0.1, 0.5, 1.0, true);
    var arb = UnifiedImportanceArbitrator.init(.{});
    const freed = ctrl.rebalanceShed(&arb, &slots, &.{1.0}, 4000, 10);
    try std.testing.expectEqual(@as(u64, 4000), freed);
    try std.testing.expectEqual(@as(u64, 8000), ctrl.used_vram_bytes);
    try std.testing.expect(slots[0].validatePrefixInvariant());
    try std.testing.expect(slots[1].validatePrefixInvariant());
    try std.testing.expect(slots[0].vram_depth.isAtLeast(.base));
    try std.testing.expect(slots[1].vram_depth.isAtLeast(.base));
}
