//! Pure, zero-allocation MoE expert prefetch policy primitives.
//!
//! Commit 1 (`M2` ProMoE):
//!   Inter-layer sliding-window router prefetch predictor (`ProMoEPredictorType`).
//!   Predicts top-`K` next-layer (`l+1`) experts from recent layer-`l` routing
//!   frequency, recency, and sliding-window cross-layer co-routing affinity.
//!   Designed for `< 5 us` decode-path latency with fixed bounded memory,
//!   deterministic tie-breaking, cold-start fallback, and hit/waste telemetry.
//!
//! Commit 2 (`M3` SP-MoE):
//!   Speculative draft-expert lookahead admission filter (`SpMoeSpecFilterType`)
//!   backed by per-(layer, expert) `ColdHitTableType` hysteresis. Emits
//!   prefetch hints for non-resident candidates while blocking one-off
//!   speculative misses from evicting hot resident experts until
//!   `cold_hits >= min_cold_hits`, with cutoff-layer awareness and per-call
//!   duplicate deduplication.
//!
//! Status: standalone, unit-tested policy primitive (zero changes to
//! `src/mem/expert_pager.zig` and zero new env vars).
const std = @import("std");

pub const DEFAULT_MAX_LAYERS: usize = 96;
pub const DEFAULT_MAX_EXPERTS: usize = 256;
pub const DEFAULT_MAX_WINDOW: usize = 16;
pub const DEFAULT_MAX_OBS_PER_STEP: usize = 8;

/// Returns `true` when bit `eid` is set in a packed `u64` expert bitset.
/// Out-of-range indices (including empty slices) safely return `false`.
pub inline fn isBitSet(mask: []const u64, eid: usize) bool {
    const word_idx = eid >> 6;
    if (word_idx >= mask.len) return false;
    const bit: u6 = @truncate(eid);
    return ((mask[word_idx] >> bit) & 1) != 0;
}

inline fn setBit(mask: []u64, eid: usize) void {
    const word_idx = eid >> 6;
    if (word_idx >= mask.len) return;
    const bit: u6 = @truncate(eid);
    mask[word_idx] |= (@as(u64, 1) << bit);
}

pub const ProMoEConfig = struct {
    /// Number of MoE layers managed by this predictor (<= `max_layers`).
    num_layers: usize,
    /// Number of routed experts per layer (<= `max_experts`).
    num_experts: usize,
    /// Effective sliding-window depth in steps (clamped to `1..max_window`).
    window_len: usize = DEFAULT_MAX_WINDOW,
    /// Minimum observed transitions before emitting predictions (cold-start guard).
    min_history_steps: u32 = 2,
    /// Maximum experts predicted per `predictNextLayer` call.
    max_predictions: usize = 4,
    /// Weight per occurrence of `dst_eid` inside the sliding window.
    freq_weight: u32 = 4,
    /// Weight per shared active expert between current `src_experts` and a
    /// historical layer-`l` observation that routed to `dst_eid` at layer `l+1`.
    cond_weight: u32 = 8,
    /// Bonus score for experts observed within the last `recency_horizon` steps.
    recency_weight: u32 = 2,
    /// Step horizon for the recency bonus (0 disables recency bonus).
    recency_horizon: u32 = 4,
    /// Minimum score required to emit a candidate expert.
    min_score: u32 = 1,
};

pub const ProMoETelemetry = struct {
    observations_recorded: u64 = 0,
    predictions_issued: u64 = 0,
    cold_start_skips: u64 = 0,
    prefetches_emitted: u64 = 0,
    prefetch_hits: u64 = 0,
    prefetch_wasted: u64 = 0,

    pub fn hitRate(self: ProMoETelemetry) f64 {
        const denom = self.prefetch_hits +| self.prefetch_wasted;
        if (denom == 0) return 0.0;
        return @as(f64, @floatFromInt(self.prefetch_hits)) / @as(f64, @floatFromInt(denom));
    }

    pub fn wasteRate(self: ProMoETelemetry) f64 {
        const denom = self.prefetch_hits +| self.prefetch_wasted;
        if (denom == 0) return 0.0;
        return @as(f64, @floatFromInt(self.prefetch_wasted)) / @as(f64, @floatFromInt(denom));
    }
};

/// Generic fixed-capacity, zero-alloc ProMoE inter-layer router prefetch predictor.
pub fn ProMoEPredictorType(
    comptime max_layers: usize,
    comptime max_experts: usize,
    comptime max_window: usize,
    comptime max_obs_per_step: usize,
) type {
    comptime {
        if (max_layers < 2) @compileError("ProMoEPredictorType requires max_layers >= 2");
        if (max_experts == 0 or max_experts > std.math.maxInt(u16)) {
            @compileError("ProMoEPredictorType requires 1 <= max_experts <= 65535");
        }
        if (max_window == 0 or max_window > std.math.maxInt(u16)) {
            @compileError("ProMoEPredictorType requires 1 <= max_window <= 65535");
        }
        if (max_obs_per_step == 0 or max_obs_per_step > std.math.maxInt(u8)) {
            @compileError("ProMoEPredictorType requires 1 <= max_obs_per_step <= 255");
        }
    }

    const mask_words = (max_experts + 63) / 64;

    return struct {
        const Self = @This();

        pub const MAX_LAYERS = max_layers;
        pub const MAX_EXPERTS = max_experts;
        pub const MAX_WINDOW = max_window;
        pub const MAX_OBS_PER_STEP = max_obs_per_step;

        const LayerState = struct {
            counts: [max_experts]u16 = @splat(0),
            last_seen: [max_experts]u32 = @splat(0),
            src_ring: [max_window][max_obs_per_step]u16 = @splat(@splat(0)),
            src_len: [max_window]u8 = @splat(0),
            dst_ring: [max_window][max_obs_per_step]u16 = @splat(@splat(0)),
            dst_len: [max_window]u8 = @splat(0),
            ring_head: u16 = 0,
            ring_filled: u16 = 0,
            obs_steps: u32 = 0,
            step_clock: u32 = 0,

            last_pred: [max_obs_per_step]u16 = @splat(0),
            last_pred_len: u8 = 0,
            last_pred_valid: bool = false,

            pending_src: [max_obs_per_step]u16 = @splat(0),
            pending_src_len: u8 = 0,
            pending_src_valid: bool = false,
        };

        cfg: ProMoEConfig,
        /// Indexed by source layer `l`; predicts `l+1`.
        layers: [max_layers]LayerState = undefined,
        telemetry: ProMoETelemetry = .{},

        pub const Error = error{
            InvalidLayerCount,
            InvalidExpertCount,
        };

        pub fn initInPlace(self: *Self, cfg: ProMoEConfig) Error!void {
            if (cfg.num_layers < 2 or cfg.num_layers > max_layers) return error.InvalidLayerCount;
            if (cfg.num_experts == 0 or cfg.num_experts > max_experts) return error.InvalidExpertCount;
            var normalized = cfg;
            normalized.window_len = @max(@as(usize, 1), @min(cfg.window_len, max_window));
            self.cfg = normalized;
            self.reset();
        }

        pub fn reset(self: *Self) void {
            const active_transitions = self.cfg.num_layers - 1;
            for (0..active_transitions) |l| {
                self.layers[l] = .{};
            }
            self.telemetry = .{};
        }

        pub fn resetTelemetry(self: *Self) void {
            self.telemetry = .{};
        }

        pub fn snapshotTelemetry(self: *const Self) ProMoETelemetry {
            return self.telemetry;
        }

        fn dedupExperts(
            self: *const Self,
            experts: []const u32,
            out: *[max_obs_per_step]u16,
        ) u8 {
            var seen: [mask_words]u64 = @splat(0);
            var n: u8 = 0;
            for (experts) |eid_u32| {
                if (n >= max_obs_per_step) break;
                const eid: usize = @intCast(eid_u32);
                if (eid >= self.cfg.num_experts) continue;
                if (isBitSet(&seen, eid)) continue;
                setBit(&seen, eid);
                out[n] = @intCast(eid);
                n += 1;
            }
            return n;
        }

        /// Record an explicit `(layer_l -> layer_{l+1})` routing transition.
        /// If a prediction was previously issued for `src_layer`, scores hits vs
        /// wasted prefetches against `dst_experts` before updating history.
        pub fn observeTransition(
            self: *Self,
            src_layer: usize,
            src_experts: []const u32,
            dst_experts: []const u32,
        ) void {
            if (src_layer + 1 >= self.cfg.num_layers) return;

            var src_buf: [max_obs_per_step]u16 = undefined;
            var dst_buf: [max_obs_per_step]u16 = undefined;
            const src_n = self.dedupExperts(src_experts, &src_buf);
            const dst_n = self.dedupExperts(dst_experts, &dst_buf);
            if (dst_n == 0) return;

            self.commitTransition(src_layer, src_buf[0..src_n], dst_buf[0..dst_n]);
        }

        /// Sequential layer-by-layer helper: remembers `layer`'s routing as the
        /// trigger for `layer -> layer+1` and, when `layer > 0`, completes the
        /// pending `(layer-1) -> layer` transition.
        pub fn observeLayerStep(self: *Self, layer: usize, experts: []const u32) void {
            if (layer >= self.cfg.num_layers) return;

            var buf: [max_obs_per_step]u16 = undefined;
            const n = self.dedupExperts(experts, &buf);
            if (n == 0) return;

            if (layer > 0) {
                const prev = &self.layers[layer - 1];
                if (prev.pending_src_valid) {
                    const p_n: usize = prev.pending_src_len;
                    prev.pending_src_valid = false;
                    self.commitTransition(layer - 1, prev.pending_src[0..p_n], buf[0..n]);
                }
            }

            if (layer + 1 < self.cfg.num_layers) {
                const cur = &self.layers[layer];
                @memcpy(cur.pending_src[0..n], buf[0..n]);
                cur.pending_src_len = n;
                cur.pending_src_valid = true;
            }
        }

        fn commitTransition(
            self: *Self,
            src_layer: usize,
            src_ids: []const u16,
            dst_ids: []const u16,
        ) void {
            const st = &self.layers[src_layer];

            // Score pending prediction if one was emitted for this transition.
            if (st.last_pred_valid) {
                var actual_mask: [mask_words]u64 = @splat(0);
                for (dst_ids) |d| setBit(&actual_mask, d);
                for (st.last_pred[0..st.last_pred_len]) |p| {
                    if (isBitSet(&actual_mask, p)) {
                        self.telemetry.prefetch_hits +|= 1;
                    } else {
                        self.telemetry.prefetch_wasted +|= 1;
                    }
                }
                st.last_pred_valid = false;
                st.last_pred_len = 0;
            }

            const w_len: u16 = @intCast(self.cfg.window_len);
            const slot: usize = st.ring_head;

            // Evict oldest slot's dst counts when ring wraps.
            if (st.ring_filled >= w_len) {
                const old_n: usize = st.dst_len[slot];
                for (st.dst_ring[slot][0..old_n]) |old_e| {
                    if (st.counts[old_e] > 0) st.counts[old_e] -= 1;
                }
            } else {
                st.ring_filled += 1;
            }

            // Write new transition into ring slot.
            const src_copy = src_ids.len;
            @memcpy(st.src_ring[slot][0..src_copy], src_ids);
            st.src_len[slot] = @intCast(src_copy);

            const dst_copy = dst_ids.len;
            @memcpy(st.dst_ring[slot][0..dst_copy], dst_ids);
            st.dst_len[slot] = @intCast(dst_copy);

            // Advance clock (saturate away from 0, reserving 0 for "never seen").
            st.step_clock = if (st.step_clock == std.math.maxInt(u32)) 1 else st.step_clock + 1;
            const now_step = st.step_clock;
            for (dst_ids) |d| {
                st.counts[d] +|= 1;
                st.last_seen[d] = now_step;
            }

            st.ring_head = (st.ring_head + 1) % w_len;
            st.obs_steps +|= 1;
            self.telemetry.observations_recorded +|= 1;
        }

        /// Deterministic tie-breaking: higher score, then more recent `last_seen`,
        /// then lower `expert_id`.
        fn isBetterCandidate(
            cand_score: u32,
            cand_seen: u32,
            cand_eid: u16,
            cur_score: u32,
            cur_seen: u32,
            cur_eid: u16,
        ) bool {
            if (cand_score != cur_score) return cand_score > cur_score;
            if (cand_seen != cur_seen) return cand_seen > cur_seen;
            return cand_eid < cur_eid;
        }

        /// Predict top-`K` next-layer (`src_layer + 1`) experts from current
        /// `src_layer` routing and recent sliding-window history.
        ///
        /// If `resident_mask` is non-empty, experts whose bit is set are skipped
        /// (already resident in VRAM). Returns the number of IDs written to `out`.
        pub fn predictNextLayer(
            self: *Self,
            src_layer: usize,
            src_experts: []const u32,
            resident_mask: []const u64,
            out: []u32,
        ) usize {
            if (src_layer + 1 >= self.cfg.num_layers or out.len == 0 or self.cfg.max_predictions == 0) {
                return 0;
            }

            const st = &self.layers[src_layer];
            if (st.obs_steps < self.cfg.min_history_steps) {
                self.telemetry.cold_start_skips +|= 1;
                return 0;
            }

            const k_limit = @min(out.len, @min(self.cfg.max_predictions, max_obs_per_step));
            var src_mask: [mask_words]u64 = @splat(0);
            for (src_experts) |eid_u32| {
                const eid: usize = @intCast(eid_u32);
                if (eid < self.cfg.num_experts) setBit(&src_mask, eid);
            }

            // Conditional overlap score accumulated from the sliding window.
            var cond_bonus: [max_experts]u32 = @splat(0);
            if (self.cfg.cond_weight > 0 and src_experts.len > 0) {
                const filled: usize = st.ring_filled;
                for (0..filled) |slot| {
                    var overlap: u32 = 0;
                    const s_len: usize = st.src_len[slot];
                    for (st.src_ring[slot][0..s_len]) |hist_s| {
                        if (isBitSet(&src_mask, hist_s)) overlap +|= 1;
                    }
                    if (overlap == 0) continue;
                    const boost = overlap *| self.cfg.cond_weight;
                    const d_len: usize = st.dst_len[slot];
                    for (st.dst_ring[slot][0..d_len]) |hist_d| {
                        cond_bonus[hist_d] +|= boost;
                    }
                }
            }

            // Fixed-capacity sorted top-K selection.
            var best_score: [max_obs_per_step]u32 = @splat(0);
            var best_seen: [max_obs_per_step]u32 = @splat(0);
            var best_eid: [max_obs_per_step]u16 = @splat(0);
            var best_len: usize = 0;

            const n_exp = self.cfg.num_experts;
            for (0..n_exp) |eid| {
                const c: u32 = st.counts[eid];
                if (c == 0) continue;
                if (resident_mask.len > 0 and isBitSet(resident_mask, eid)) continue;

                var score = c *| self.cfg.freq_weight;
                score +|= cond_bonus[eid];

                const seen = st.last_seen[eid];
                if (self.cfg.recency_weight > 0 and self.cfg.recency_horizon > 0 and seen > 0) {
                    const age = if (st.step_clock >= seen)
                        st.step_clock - seen
                    else
                        (std.math.maxInt(u32) - seen) + st.step_clock;
                    if (age < self.cfg.recency_horizon) {
                        score +|= self.cfg.recency_weight;
                    }
                }

                if (score < self.cfg.min_score) continue;

                const eid_u16: u16 = @intCast(eid);
                var insert_pos: usize = best_len;
                while (insert_pos > 0) {
                    const prev = insert_pos - 1;
                    if (!isBetterCandidate(
                        score,
                        seen,
                        eid_u16,
                        best_score[prev],
                        best_seen[prev],
                        best_eid[prev],
                    )) break;
                    insert_pos = prev;
                }
                if (insert_pos >= k_limit) continue;

                const new_len = @min(best_len + 1, k_limit);
                var j = new_len - 1;
                while (j > insert_pos) : (j -= 1) {
                    best_score[j] = best_score[j - 1];
                    best_seen[j] = best_seen[j - 1];
                    best_eid[j] = best_eid[j - 1];
                }
                best_score[insert_pos] = score;
                best_seen[insert_pos] = seen;
                best_eid[insert_pos] = eid_u16;
                best_len = new_len;
            }

            if (best_len == 0) return 0;

            for (0..best_len) |i| {
                out[i] = best_eid[i];
                st.last_pred[i] = best_eid[i];
            }
            st.last_pred_len = @intCast(best_len);
            st.last_pred_valid = true;

            self.telemetry.predictions_issued +|= 1;
            self.telemetry.prefetches_emitted +|= best_len;
            return best_len;
        }
    };
}

pub const ProMoEPredictor = ProMoEPredictorType(
    DEFAULT_MAX_LAYERS,
    DEFAULT_MAX_EXPERTS,
    DEFAULT_MAX_WINDOW,
    DEFAULT_MAX_OBS_PER_STEP,
);

// ---------------------------------------------------------------------------
// M3 — SP-MoE speculative draft-expert lookahead filter + ColdHitTable
// ---------------------------------------------------------------------------

pub const ColdHitOutcome = enum(u8) {
    ignored,
    cold_pending,
    promoted,
};

pub const ColdHitConfig = struct {
    num_layers: usize,
    num_experts: usize,
    /// Minimum cold misses required before promoting a non-resident expert.
    min_cold_hits: u8 = 2,
    /// Expire prior cold hits if `step_id - last_step > max_hit_age_steps`.
    /// Set to `0` to disable age-based expiration.
    max_hit_age_steps: u32 = 64,
    /// Reset cold-hit counter back to 0 when promoted so later evictions must
    /// re-earn admission.
    decay_on_promote: bool = true,
};

/// Zero-alloc per-(layer, expert) cold-hit hysteresis table.
pub fn ColdHitTableType(comptime max_layers: usize, comptime max_experts: usize) type {
    comptime {
        if (max_layers == 0) @compileError("ColdHitTableType requires max_layers >= 1");
        if (max_experts == 0) @compileError("ColdHitTableType requires max_experts >= 1");
    }

    return struct {
        const Self = @This();

        pub const MAX_LAYERS = max_layers;
        pub const MAX_EXPERTS = max_experts;

        pub const Error = error{
            InvalidLayerCount,
            InvalidExpertCount,
        };

        cfg: ColdHitConfig,
        hits: [max_layers][max_experts]u8 = undefined,
        last_step: [max_layers][max_experts]u32 = undefined,
        has_seen: [max_layers][max_experts]bool = undefined,

        pub fn initInPlace(self: *Self, cfg: ColdHitConfig) Error!void {
            if (cfg.num_layers == 0 or cfg.num_layers > max_layers) return error.InvalidLayerCount;
            if (cfg.num_experts == 0 or cfg.num_experts > max_experts) return error.InvalidExpertCount;
            self.cfg = cfg;
            self.resetAll();
        }

        pub fn resetAll(self: *Self) void {
            for (0..self.cfg.num_layers) |l| {
                self.resetLayer(l);
            }
        }

        pub fn resetLayer(self: *Self, layer: usize) void {
            if (layer >= self.cfg.num_layers) return;
            @memset(self.hits[layer][0..self.cfg.num_experts], 0);
            @memset(self.last_step[layer][0..self.cfg.num_experts], 0);
            @memset(self.has_seen[layer][0..self.cfg.num_experts], false);
        }

        pub fn resetExpert(self: *Self, layer: usize, eid: usize) void {
            if (layer >= self.cfg.num_layers or eid >= self.cfg.num_experts) return;
            self.hits[layer][eid] = 0;
            self.last_step[layer][eid] = 0;
            self.has_seen[layer][eid] = false;
        }

        pub fn getCount(self: *const Self, layer: usize, eid: usize) u8 {
            if (layer >= self.cfg.num_layers or eid >= self.cfg.num_experts) return 0;
            return self.hits[layer][eid];
        }

        /// Record a cold miss for `(layer, eid)` at deterministic step `step_id`.
        /// Returns `.promoted` once `cold_hits >= min_cold_hits` within `max_hit_age_steps`.
        pub fn recordColdHit(self: *Self, layer: usize, eid: usize, step_id: u32) ColdHitOutcome {
            if (layer >= self.cfg.num_layers or eid >= self.cfg.num_experts) return .ignored;

            const threshold: u8 = @max(@as(u8, 1), self.cfg.min_cold_hits);
            var count = self.hits[layer][eid];

            if (self.cfg.max_hit_age_steps > 0 and self.has_seen[layer][eid]) {
                const prev = self.last_step[layer][eid];
                const age = if (step_id >= prev) step_id - prev else 0;
                if (age > self.cfg.max_hit_age_steps) {
                    count = 0;
                }
            }

            count +|= 1;
            self.last_step[layer][eid] = step_id;
            self.has_seen[layer][eid] = true;

            if (count >= threshold) {
                if (self.cfg.decay_on_promote) {
                    self.hits[layer][eid] = 0;
                    self.has_seen[layer][eid] = false;
                } else {
                    self.hits[layer][eid] = count;
                }
                return .promoted;
            }

            self.hits[layer][eid] = count;
            return .cold_pending;
        }
    };
}

pub const ColdHitTable = ColdHitTableType(DEFAULT_MAX_LAYERS, DEFAULT_MAX_EXPERTS);

pub const SpMoeFilterConfig = struct {
    num_layers: usize,
    num_experts: usize,
    /// Layers with `layer >= cutoff_layer` skip speculative prefetch
    /// (late / low-acceptance draft layers).
    cutoff_layer: usize,
    /// Minimum cold hits required before a speculative miss may evict a hot
    /// resident expert.
    min_cold_hits: u8 = 2,
    /// Expire stale cold hits after this many steps (0 disables expiration).
    max_hit_age_steps: u32 = 64,
    /// Reset cold-hit counter on promotion.
    decay_on_promote: bool = true,
    /// Cap prefetch hints emitted per `filterCandidates` call.
    max_admitted_per_call: usize = 8,
    /// When `true` and no free VRAM slot exists, gate speculative misses
    /// behind `ColdHitTable` hysteresis to protect hot resident experts.
    protect_hot_resident: bool = true,
};

pub const SpMoeFilterResult = struct {
    admitted_count: usize = 0,
    skipped_cutoff: bool = false,
    skipped_resident: usize = 0,
    skipped_duplicate: usize = 0,
    blocked_cold_hysteresis: usize = 0,
    skipped_budget: usize = 0,
};

pub const SpMoeTelemetry = struct {
    calls: u64 = 0,
    cutoff_skips: u64 = 0,
    candidates_seen: u64 = 0,
    candidates_resident: u64 = 0,
    candidates_duplicate: u64 = 0,
    candidates_blocked_hysteresis: u64 = 0,
    candidates_admitted: u64 = 0,
    candidates_budget_dropped: u64 = 0,
    hot_evictions_prevented: u64 = 0,
};

/// Zero-alloc SP-MoE speculative draft-expert lookahead admission filter.
pub fn SpMoeSpecFilterType(comptime max_layers: usize, comptime max_experts: usize) type {
    comptime {
        if (max_layers == 0) @compileError("SpMoeSpecFilterType requires max_layers >= 1");
        if (max_experts == 0) @compileError("SpMoeSpecFilterType requires max_experts >= 1");
    }

    const mask_words = (max_experts + 63) / 64;

    return struct {
        const Self = @This();
        pub const Table = ColdHitTableType(max_layers, max_experts);

        cfg: SpMoeFilterConfig,
        cold_hits: Table = undefined,
        telemetry: SpMoeTelemetry = .{},

        pub const Error = Table.Error;

        pub fn initInPlace(self: *Self, cfg: SpMoeFilterConfig) Error!void {
            try self.cold_hits.initInPlace(.{
                .num_layers = cfg.num_layers,
                .num_experts = cfg.num_experts,
                .min_cold_hits = cfg.min_cold_hits,
                .max_hit_age_steps = cfg.max_hit_age_steps,
                .decay_on_promote = cfg.decay_on_promote,
            });
            self.cfg = cfg;
            if (self.cfg.cutoff_layer > cfg.num_layers) {
                self.cfg.cutoff_layer = cfg.num_layers;
            }
            self.telemetry = .{};
        }

        pub fn setCutoffLayer(self: *Self, cutoff_layer: usize) void {
            self.cfg.cutoff_layer = @min(cutoff_layer, self.cfg.num_layers);
        }

        pub fn shouldSkipLayer(self: *const Self, layer: usize) bool {
            return layer >= self.cfg.cutoff_layer or layer >= self.cfg.num_layers;
        }

        pub fn reset(self: *Self) void {
            self.cold_hits.resetAll();
            self.telemetry = .{};
        }

        pub fn snapshotTelemetry(self: *const Self) SpMoeTelemetry {
            return self.telemetry;
        }

        /// Filter speculative draft-token expert candidates for `layer`.
        ///
        /// - Deduplicates `draft_experts` within the batch using a stack bitset.
        /// - Skips layers at or beyond `cutoff_layer`.
        /// - Skips experts already set in `resident_mask`.
        /// - When `has_free_slot == false` and `protect_hot_resident == true`,
        ///   blocks one-off misses until `ColdHitTable` reaches `min_cold_hits`.
        /// - Writes admitted expert IDs into `out_hints` and returns accounting.
        pub fn filterCandidates(
            self: *Self,
            layer: usize,
            step_id: u32,
            draft_experts: []const u32,
            resident_mask: []const u64,
            has_free_slot: bool,
            out_hints: []u32,
        ) SpMoeFilterResult {
            self.telemetry.calls +|= 1;

            if (self.shouldSkipLayer(layer)) {
                self.telemetry.cutoff_skips +|= 1;
                return .{ .skipped_cutoff = true };
            }

            var seen_mask: [mask_words]u64 = @splat(0);
            var res = SpMoeFilterResult{};
            const emit_cap = @min(out_hints.len, self.cfg.max_admitted_per_call);

            for (draft_experts) |eid_u32| {
                const eid: usize = @intCast(eid_u32);
                if (eid >= self.cfg.num_experts) continue;

                self.telemetry.candidates_seen +|= 1;

                if (isBitSet(&seen_mask, eid)) {
                    res.skipped_duplicate += 1;
                    self.telemetry.candidates_duplicate +|= 1;
                    continue;
                }
                setBit(&seen_mask, eid);

                if (resident_mask.len > 0 and isBitSet(resident_mask, eid)) {
                    res.skipped_resident += 1;
                    self.telemetry.candidates_resident +|= 1;
                    continue;
                }

                if (res.admitted_count >= emit_cap) {
                    res.skipped_budget += 1;
                    self.telemetry.candidates_budget_dropped +|= 1;
                    continue;
                }

                if (!has_free_slot and self.cfg.protect_hot_resident) {
                    switch (self.cold_hits.recordColdHit(layer, eid, step_id)) {
                        .cold_pending => {
                            res.blocked_cold_hysteresis += 1;
                            self.telemetry.candidates_blocked_hysteresis +|= 1;
                            self.telemetry.hot_evictions_prevented +|= 1;
                            continue;
                        },
                        .promoted => {},
                        .ignored => continue,
                    }
                }

                out_hints[res.admitted_count] = eid_u32;
                res.admitted_count += 1;
                self.telemetry.candidates_admitted +|= 1;
            }

            return res;
        }
    };
}

pub const SpMoeSpecFilter = SpMoeSpecFilterType(DEFAULT_MAX_LAYERS, DEFAULT_MAX_EXPERTS);

// ---------------------------------------------------------------------------
// Tests — M2 ProMoE
// ---------------------------------------------------------------------------

test "ProMoEPredictor cold start returns empty until min_history_steps" {
    const Pred = ProMoEPredictorType(4, 16, 8, 4);
    var pred: Pred = undefined;
    try pred.initInPlace(.{
        .num_layers = 4,
        .num_experts = 16,
        .window_len = 8,
        .min_history_steps = 3,
        .max_predictions = 2,
    });

    var out: [4]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 0), pred.predictNextLayer(0, &.{1}, &.{}, &out));
    pred.observeTransition(0, &.{1}, &.{ 5, 6 });
    try std.testing.expectEqual(@as(usize, 0), pred.predictNextLayer(0, &.{1}, &.{}, &out));
    pred.observeTransition(0, &.{1}, &.{ 5, 6 });
    try std.testing.expectEqual(@as(usize, 0), pred.predictNextLayer(0, &.{1}, &.{}, &out));

    // Third observation unlocks prediction.
    pred.observeTransition(0, &.{1}, &.{ 5, 6 });
    const n = pred.predictNextLayer(0, &.{1}, &.{}, &out);
    try std.testing.expectEqual(@as(usize, 2), n);
    try std.testing.expectEqual(@as(u32, 5), out[0]);
    try std.testing.expectEqual(@as(u32, 6), out[1]);

    const t = pred.snapshotTelemetry();
    try std.testing.expectEqual(@as(u64, 3), t.cold_start_skips);
    try std.testing.expectEqual(@as(u64, 1), t.predictions_issued);
    try std.testing.expectEqual(@as(u64, 2), t.prefetches_emitted);
}

test "ProMoEPredictor predicts conditional next-layer experts and skips resident mask" {
    const Pred = ProMoEPredictorType(4, 64, 8, 4);
    var pred: Pred = undefined;
    try pred.initInPlace(.{
        .num_layers = 4,
        .num_experts = 64,
        .window_len = 8,
        .min_history_steps = 2,
        .max_predictions = 2,
        .freq_weight = 2,
        .cond_weight = 8,
        .recency_weight = 0,
    });

    // Pattern A: layer 0 {1, 2} -> layer 1 {10, 11}
    // Pattern B: layer 0 {3, 4} -> layer 1 {20, 21}
    for (0..3) |_| {
        pred.observeTransition(0, &.{ 1, 2 }, &.{ 10, 11 });
        pred.observeTransition(0, &.{ 3, 4 }, &.{ 20, 21 });
    }

    var out: [4]u32 = undefined;
    // Trigger A predicts {10, 11}.
    try std.testing.expectEqual(@as(usize, 2), pred.predictNextLayer(0, &.{ 1, 2 }, &.{}, &out));
    try std.testing.expectEqual(@as(u32, 10), out[0]);
    try std.testing.expectEqual(@as(u32, 11), out[1]);

    // Score outcome: actual {10, 22} -> 1 hit, 1 wasted.
    pred.observeTransition(0, &.{ 1, 2 }, &.{ 10, 22 });

    // Trigger B predicts {20, 21}.
    try std.testing.expectEqual(@as(usize, 2), pred.predictNextLayer(0, &.{ 3, 4 }, &.{}, &out));
    try std.testing.expectEqual(@as(u32, 20), out[0]);
    try std.testing.expectEqual(@as(u32, 21), out[1]);

    // Resident mask marks expert 20 as already in VRAM -> skipped cleanly.
    const resident = [_]u64{@as(u64, 1) << 20};
    try std.testing.expectEqual(@as(usize, 2), pred.predictNextLayer(0, &.{ 3, 4 }, &resident, &out));
    try std.testing.expectEqual(@as(u32, 21), out[0]);
    try std.testing.expect(out[1] != 20);

    const t = pred.snapshotTelemetry();
    try std.testing.expectEqual(@as(u64, 1), t.prefetch_hits);
    try std.testing.expectEqual(@as(u64, 1), t.prefetch_wasted);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), t.hitRate(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), t.wasteRate(), 1e-9);
}

test "ProMoEPredictor adapts cleanly to phase shifts within sliding window" {
    const Pred = ProMoEPredictorType(3, 32, 4, 4);
    var pred: Pred = undefined;
    try pred.initInPlace(.{
        .num_layers = 3,
        .num_experts = 32,
        .window_len = 4,
        .min_history_steps = 2,
        .max_predictions = 2,
        .freq_weight = 4,
        .cond_weight = 4,
        .recency_weight = 2,
        .recency_horizon = 2,
    });

    // Old phase fills window with {2, 3}.
    for (0..4) |_| {
        pred.observeTransition(0, &.{0}, &.{ 2, 3 });
    }
    var out: [4]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 2), pred.predictNextLayer(0, &.{0}, &.{}, &out));
    try std.testing.expectEqual(@as(u32, 2), out[0]);
    try std.testing.expectEqual(@as(u32, 3), out[1]);

    // Phase shift: next 4 steps route to {12, 13}; old entries age out completely.
    for (0..4) |_| {
        pred.observeTransition(0, &.{0}, &.{ 12, 13 });
    }
    try std.testing.expectEqual(@as(usize, 2), pred.predictNextLayer(0, &.{0}, &.{}, &out));
    try std.testing.expectEqual(@as(u32, 12), out[0]);
    try std.testing.expectEqual(@as(u32, 13), out[1]);

    // Old experts should have zero count once evicted from the 4-step window.
    try std.testing.expectEqual(@as(u16, 0), pred.layers[0].counts[2]);
    try std.testing.expectEqual(@as(u16, 0), pred.layers[0].counts[3]);
    try std.testing.expectEqual(@as(u16, 4), pred.layers[0].counts[12]);
    try std.testing.expectEqual(@as(u16, 4), pred.layers[0].counts[13]);
}

test "ProMoEPredictor deterministic tie-breaking, dedup, and sequential layer steps" {
    const Pred = ProMoEPredictorType(3, 16, 8, 4);
    var pred: Pred = undefined;
    try pred.initInPlace(.{
        .num_layers = 3,
        .num_experts = 16,
        .window_len = 8,
        .min_history_steps = 1,
        .max_predictions = 3,
        .freq_weight = 4,
        .cond_weight = 0,
        .recency_weight = 0,
    });

    // Duplicate IDs within a single step must not inflate counts.
    pred.observeLayerStep(0, &.{ 1, 1 });
    pred.observeLayerStep(1, &.{ 9, 4, 9, 9 });
    pred.observeLayerStep(2, &.{ 7, 7 });

    try std.testing.expectEqual(@as(u16, 1), pred.layers[0].counts[4]);
    try std.testing.expectEqual(@as(u16, 1), pred.layers[0].counts[9]);

    // Tie on score and last_seen -> lower expert_id wins deterministically.
    var out: [3]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 2), pred.predictNextLayer(0, &.{1}, &.{}, &out));
    try std.testing.expectEqual(@as(u32, 4), out[0]);
    try std.testing.expectEqual(@as(u32, 9), out[1]);

    // Last layer has no next layer -> returns 0 safely.
    try std.testing.expectEqual(@as(usize, 0), pred.predictNextLayer(2, &.{7}, &.{}, &out));
}

test "ProMoEPredictor default shape validates bounds and ignores out-of-range ids" {
    var pred: ProMoEPredictor = undefined;
    try std.testing.expectError(error.InvalidLayerCount, pred.initInPlace(.{
        .num_layers = 1,
        .num_experts = 64,
    }));
    try std.testing.expectError(error.InvalidExpertCount, pred.initInPlace(.{
        .num_layers = 8,
        .num_experts = DEFAULT_MAX_EXPERTS + 1,
    }));
    try pred.initInPlace(.{
        .num_layers = 8,
        .num_experts = 64,
        .min_history_steps = 1,
        .max_predictions = 2,
    });
    pred.observeTransition(0, &.{ 999, 2 }, &.{ 500, 7 });
    pred.observeTransition(99, &.{1}, &.{2});
    var out: [2]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 1), pred.predictNextLayer(0, &.{2}, &.{}, &out));
    try std.testing.expectEqual(@as(u32, 7), out[0]);
}

// ---------------------------------------------------------------------------
// Tests — M3 SP-MoE
// ---------------------------------------------------------------------------

test "SpMoeSpecFilter blocks one-off misses from evicting hot experts until min_cold_hits" {
    const Filter = SpMoeSpecFilterType(8, 64);
    var filter: Filter = undefined;
    try filter.initInPlace(.{
        .num_layers = 8,
        .num_experts = 64,
        .cutoff_layer = 6,
        .min_cold_hits = 3,
        .max_hit_age_steps = 10,
        .decay_on_promote = true,
        .max_admitted_per_call = 4,
        .protect_hot_resident = true,
    });

    const resident = [_]u64{(@as(u64, 1) << 1) | (@as(u64, 1) << 2)};
    var out: [4]u32 = undefined;

    // Step 1: expert 10 is cold miss #1 (blocked), experts 1, 2 are already resident.
    const r1 = filter.filterCandidates(2, 1, &.{ 1, 10, 2 }, &resident, false, &out);
    try std.testing.expect(!r1.skipped_cutoff);
    try std.testing.expectEqual(@as(usize, 0), r1.admitted_count);
    try std.testing.expectEqual(@as(usize, 2), r1.skipped_resident);
    try std.testing.expectEqual(@as(usize, 1), r1.blocked_cold_hysteresis);
    try std.testing.expectEqual(@as(u8, 1), filter.cold_hits.getCount(2, 10));

    // Step 2: expert 10 is cold miss #2 (still blocked).
    const r2 = filter.filterCandidates(2, 2, &.{10}, &resident, false, &out);
    try std.testing.expectEqual(@as(usize, 0), r2.admitted_count);
    try std.testing.expectEqual(@as(usize, 1), r2.blocked_cold_hysteresis);
    try std.testing.expectEqual(@as(u8, 2), filter.cold_hits.getCount(2, 10));

    // Step 3: expert 10 reaches min_cold_hits (3) -> promoted and counter reset.
    const r3 = filter.filterCandidates(2, 3, &.{10}, &resident, false, &out);
    try std.testing.expectEqual(@as(usize, 1), r3.admitted_count);
    try std.testing.expectEqual(@as(u32, 10), out[0]);
    try std.testing.expectEqual(@as(usize, 0), r3.blocked_cold_hysteresis);
    try std.testing.expectEqual(@as(u8, 0), filter.cold_hits.getCount(2, 10));

    // Step 4: after promotion decay, another one-off miss for 10 is blocked again.
    const r4 = filter.filterCandidates(2, 4, &.{10}, &resident, false, &out);
    try std.testing.expectEqual(@as(usize, 0), r4.admitted_count);
    try std.testing.expectEqual(@as(usize, 1), r4.blocked_cold_hysteresis);

    const t = filter.snapshotTelemetry();
    try std.testing.expectEqual(@as(u64, 3), t.hot_evictions_prevented);
    try std.testing.expectEqual(@as(u64, 1), t.candidates_admitted);
}

test "SpMoeSpecFilter deduplicates candidates and skips cutoff layers" {
    const Filter = SpMoeSpecFilterType(8, 64);
    var filter: Filter = undefined;
    try filter.initInPlace(.{
        .num_layers = 8,
        .num_experts = 64,
        .cutoff_layer = 5,
        .min_cold_hits = 2,
        .max_admitted_per_call = 4,
    });

    var out: [4]u32 = undefined;

    // Duplicate candidates [7, 7, 7] in one call must count as ONE cold hit only.
    const r1 = filter.filterCandidates(1, 10, &.{ 7, 7, 7 }, &.{}, false, &out);
    try std.testing.expectEqual(@as(usize, 0), r1.admitted_count);
    try std.testing.expectEqual(@as(usize, 2), r1.skipped_duplicate);
    try std.testing.expectEqual(@as(usize, 1), r1.blocked_cold_hysteresis);
    try std.testing.expectEqual(@as(u8, 1), filter.cold_hits.getCount(1, 7));

    // Cutoff layer (>= 5) skips speculative prefetch completely.
    const rc = filter.filterCandidates(5, 11, &.{ 7, 8, 9 }, &.{}, true, &out);
    try std.testing.expect(rc.skipped_cutoff);
    try std.testing.expectEqual(@as(usize, 0), rc.admitted_count);
    // Cold hit table untouched for skipped layer.
    try std.testing.expectEqual(@as(u8, 0), filter.cold_hits.getCount(5, 7));

    // Dynamic cutoff adjustment unlocks layer 5.
    filter.setCutoffLayer(7);
    const rf = filter.filterCandidates(5, 12, &.{ 7, 8, 7 }, &.{}, true, &out);
    try std.testing.expect(!rf.skipped_cutoff);
    try std.testing.expectEqual(@as(usize, 2), rf.admitted_count);
    try std.testing.expectEqual(@as(u32, 7), out[0]);
    try std.testing.expectEqual(@as(u32, 8), out[1]);
    try std.testing.expectEqual(@as(usize, 1), rf.skipped_duplicate);

    const t = filter.snapshotTelemetry();
    try std.testing.expectEqual(@as(u64, 1), t.cutoff_skips);
    try std.testing.expectEqual(@as(u64, 3), t.candidates_duplicate);
}

test "SpMoeSpecFilter expires stale cold hits and enforces budget cap" {
    const Filter = SpMoeSpecFilterType(4, 32);
    var filter: Filter = undefined;
    try filter.initInPlace(.{
        .num_layers = 4,
        .num_experts = 32,
        .cutoff_layer = 4,
        .min_cold_hits = 2,
        .max_hit_age_steps = 5,
        .max_admitted_per_call = 2,
    });

    var out: [4]u32 = undefined;

    // Cold hit at step 1, then step 20 (age 19 > 5) expires old hit so it stays pending.
    try std.testing.expectEqual(@as(usize, 0), filter.filterCandidates(0, 1, &.{15}, &.{}, false, &out).admitted_count);
    try std.testing.expectEqual(@as(usize, 0), filter.filterCandidates(0, 20, &.{15}, &.{}, false, &out).admitted_count);
    try std.testing.expectEqual(@as(u8, 1), filter.cold_hits.getCount(0, 15));

    // Fresh follow-up at step 23 (age 3 <= 5) promotes.
    const rp = filter.filterCandidates(0, 23, &.{15}, &.{}, false, &out);
    try std.testing.expectEqual(@as(usize, 1), rp.admitted_count);
    try std.testing.expectEqual(@as(u32, 15), out[0]);

    // Budget cap limits emitted hints to max_admitted_per_call (2) even with free slots.
    const rb = filter.filterCandidates(0, 24, &.{ 1, 2, 3, 4 }, &.{}, true, &out);
    try std.testing.expectEqual(@as(usize, 2), rb.admitted_count);
    try std.testing.expectEqual(@as(u32, 1), out[0]);
    try std.testing.expectEqual(@as(u32, 2), out[1]);
    try std.testing.expectEqual(@as(usize, 2), rb.skipped_budget);
}

test "SpMoeSpecFilter default shape validates config bounds" {
    var filter: SpMoeSpecFilter = undefined;
    try std.testing.expectError(error.InvalidLayerCount, filter.initInPlace(.{
        .num_layers = 0,
        .num_experts = 64,
        .cutoff_layer = 0,
    }));
    try std.testing.expectError(error.InvalidExpertCount, filter.initInPlace(.{
        .num_layers = 4,
        .num_experts = DEFAULT_MAX_EXPERTS + 1,
        .cutoff_layer = 4,
    }));
    try filter.initInPlace(.{
        .num_layers = 16,
        .num_experts = 128,
        .cutoff_layer = 99, // clamped to num_layers
        .min_cold_hits = 1,
    });
    try std.testing.expectEqual(@as(usize, 16), filter.cfg.cutoff_layer);
    try std.testing.expect(filter.shouldSkipLayer(16));
    try std.testing.expect(!filter.shouldSkipLayer(15));
}
