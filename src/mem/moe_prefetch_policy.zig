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
//! Commit 3 (`SelfTuningOffloadController`):
//!   Zero-env-var self-tuning MoE offload controller generalizing adaptive
//!   prefill-VRAM reuse across `TP=1/2/4/8` and all MoE families (`DSv4.1`,
//!   `Qwen4`, `Mistral-5`, `Muse-Glimmer-1.5`):
//!     - `computeRankExpertBudget`: automatic per-rank static/dynamic sizing
//!       with KV, globals, dense weights, prefill/decode scratch, and hard KFD
//!       safety reserve.
//!     - `planPhaseHandoff`: prefill <-> decode VRAM phase handoff reclaiming
//!       idle prefill scratch for dynamic hot-expert slots and cleanly yielding
//!       with generation-tag invalidation before the next prefill chunk.
//!     - `planRamPoolLocality`: NUMA / PCIe switch-locality placement hints for
//!       large host-RAM expert pools (e.g. `~190 GiB` on dual-socket `TP=2`).
//!     - `SelfTuningOffloadControllerType`: online per-layer EWMA frequency +
//!       recency decay + `ColdHitTable` hysteresis, `min_residency_steps`,
//!       `promote_margin`, and PCIe byte-budget pacing compatible with
//!       `src/sched/pcie_pacer.zig`.
//!
//! Status: standalone, unit-tested policy primitive (zero changes to
//! `src/mem/expert_pager.zig` and zero new env vars).
const std = @import("std");
const adaptive_precision_cache = @import("adaptive_precision_cache.zig");
const cache_aware_router = @import("cache_aware_router.zig");
const hybrid_deque = @import("../cpu/hybrid_deque.zig");
const numa_pool = @import("../hal/numa_pool.zig");

pub const DEFAULT_MAX_LAYERS: usize = 96;
pub const DEFAULT_MAX_EXPERTS: usize = 256;
pub const DEFAULT_MAX_WINDOW: usize = 16;
pub const DEFAULT_MAX_OBS_PER_STEP: usize = 8;
pub const DEFAULT_MAX_DYNAMIC_SLOTS: usize = 16;
pub const DEFAULT_MAX_TOPOLOGY_RANKS: usize = 64;

/// Fixed-point unit for EWMA expert hotness scores (1 hit = `1024`).
pub const EWMA_UNIT: u32 = 1024;
/// Default per-step EWMA decay factor in Q16 (`15/16 = 0.9375`).
pub const DEFAULT_EWMA_DECAY_Q16: u32 = (15 * 65536) / 16;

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

inline fn clearBit(mask: []u64, eid: usize) void {
    const word_idx = eid >> 6;
    if (word_idx >= mask.len) return;
    const bit: u6 = @truncate(eid);
    mask[word_idx] &= ~(@as(u64, 1) << bit);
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
// Self-Tuning MoE Offload Controller (generalizes adaptive prefill-VRAM reuse
// across TP=1/2/4/8 and DSv4.1 / Qwen4 / Mistral-5 / Muse-Glimmer-1.5)
// ---------------------------------------------------------------------------

pub const OffloadBudgetError = error{
    UnsupportedTpWorld,
    InvalidEpWorld,
    InvalidLayerCount,
    InvalidExpertCount,
    InvalidPageBytes,
    InvalidVramBudget,
    VramBudgetOverflow,
    InsufficientVramForMinExperts,
    InsufficientHostRam,
    InvalidDecayConfig,
};

pub inline fn isValidTpWorld(tp_world: u32) bool {
    return tp_world == 1 or tp_world == 2 or tp_world == 4 or tp_world == 8;
}

/// Resolves effective EP world size (`0` => `tp_world` if experts divide evenly, else `1`).
pub fn resolveEpWorld(total_experts: usize, tp_world: u32, ep_world: u32) OffloadBudgetError!u32 {
    if (!isValidTpWorld(tp_world)) return error.UnsupportedTpWorld;
    if (total_experts == 0) return error.InvalidExpertCount;
    if (ep_world == 0) {
        return if (total_experts % tp_world == 0) tp_world else 1;
    }
    if (ep_world > tp_world or (tp_world % ep_world) != 0 or (total_experts % ep_world) != 0) {
        return error.InvalidEpWorld;
    }
    return ep_world;
}

/// Returns number of routed experts owned by one rank under `(tp_world, ep_world)`.
pub fn expertsPerRank(total_experts: usize, tp_world: u32, ep_world: u32) OffloadBudgetError!usize {
    const resolved_ep = try resolveEpWorld(total_experts, tp_world, ep_world);
    const per_rank = total_experts / resolved_ep;
    if (per_rank == 0) return error.InvalidExpertCount;
    return per_rank;
}

pub const RankBudgetInput = struct {
    /// Total physical VRAM on this rank (bytes).
    total_vram_bytes: u64,
    /// Hard KFD safety reserve watermark (`kfd_evicted_ms_delta == 0`).
    kfd_safety_reserve_bytes: u64,
    /// Tensor-parallel world size (`1 | 2 | 4 | 8`).
    tp_world: u32,
    /// Expert-parallel world size (`0` => auto: `tp_world` if divisible, else `1`).
    ep_world: u32 = 0,
    /// Number of MoE layers held on this rank (PP-local when PP > 1).
    num_layers: usize,
    /// Total routed experts per layer globally.
    total_experts: usize,
    /// Optional explicit per-rank expert count (`0` => derived from `tp_world`/`ep_world`).
    experts_per_rank_override: usize = 0,
    /// Uniform page size in bytes for one routed expert on one layer (`> 0`).
    expert_page_bytes: u64,
    /// Bytes reserved for KV cache (Tier-0 + landmarks + recall scratch).
    kv_cache_bytes: u64 = 0,
    /// Bytes reserved for globals (embeds, norms, lm_head, Engram, MTP, descriptors).
    globals_bytes: u64 = 0,
    /// Bytes reserved for dense (non-routed-expert) weights on this rank.
    dense_weights_bytes: u64 = 0,
    /// Peak scratch/staging VRAM needed during prefill chunking (bytes).
    prefill_scratch_bytes: u64 = 0,
    /// Active scratch VRAM needed during decode / speculative verification (bytes).
    decode_scratch_bytes: u64 = 0,
    /// Minimum permanently resident static expert slots per layer.
    min_static_slots_per_layer: usize = 1,
    /// Unpinned miss-staging slots kept inside reclaimed scratch during decode.
    decode_stage_reserve_slots: usize = 16,
    /// Optional cap on host-RAM bytes available for offloaded experts (`0` => unbounded).
    host_ram_limit_bytes: u64 = 0,
    /// Optional cap on dynamic hot-expert slots per layer (`0` => uncapped).
    max_dynamic_slots_per_layer: usize = 0,
};

pub const RankExpertBudget = struct {
    tp_world: u32,
    ep_world: u32,
    num_layers: usize,
    experts_per_rank: usize,
    expert_page_bytes: u64,
    usable_vram_bytes: u64,
    fixed_non_expert_bytes: u64,
    prefill_reserved_bytes: u64,
    decode_reserved_bytes: u64,
    reclaimable_prefill_bytes: u64,
    decode_stage_reserve_bytes: u64,
    static_slots_per_layer: usize,
    static_vram_bytes: u64,
    dynamic_slots_per_layer: usize,
    dynamic_vram_bytes: u64,
    ram_experts_per_layer: usize,
    ram_pool_bytes: u64,
    prefill_headroom_bytes: u64,
    decode_headroom_bytes: u64,
    fully_resident: bool,

    /// Hard invariant: both prefill and decode totals fit within `usable_vram_bytes`.
    pub fn kfdSafe(self: RankExpertBudget) bool {
        const pf_used = std.math.add(u64, self.prefill_reserved_bytes, self.static_vram_bytes) catch return false;
        const dyn_plus_stage = std.math.add(u64, self.dynamic_vram_bytes, self.decode_stage_reserve_bytes) catch return false;
        const dec_fixed = std.math.add(u64, self.decode_reserved_bytes, self.static_vram_bytes) catch return false;
        const dec_used = std.math.add(u64, dec_fixed, dyn_plus_stage) catch return false;
        return pf_used <= self.usable_vram_bytes and dec_used <= self.usable_vram_bytes;
    }

    pub fn effectiveDecodeSlotsPerLayer(self: RankExpertBudget) usize {
        return @min(self.experts_per_rank, self.static_slots_per_layer + self.dynamic_slots_per_layer);
    }

    pub fn offloadPct(self: RankExpertBudget) u8 {
        if (self.experts_per_rank == 0) return 0;
        const pct = (self.ram_experts_per_layer * 100 + self.experts_per_rank / 2) / self.experts_per_rank;
        return @intCast(@min(pct, 100));
    }

    /// Bytes required per dynamic slot across all layers on this rank.
    pub fn bytesPerDynamicSlotAllLayers(self: RankExpertBudget) u64 {
        return std.math.mul(u64, @intCast(self.num_layers), self.expert_page_bytes) catch 0;
    }

    /// Total capacity of the VRAM region shared between prefill scratch and decode dynamic cache.
    pub fn dynamicRegionCapacityBytes(self: RankExpertBudget) u64 {
        const non_dyn = std.math.add(u64, self.fixed_non_expert_bytes, self.static_vram_bytes) catch return 0;
        return self.usable_vram_bytes -| non_dyn;
    }
};

/// Automatically sizes static VRAM expert slots, reclaimable decode dynamic slots,
/// and offloaded host-RAM pool bytes for a single rank across `TP=1/2/4/8`.
/// Zero manual offload-percentage flags required; never breaches KFD reserve.
pub fn computeRankExpertBudget(input: RankBudgetInput) OffloadBudgetError!RankExpertBudget {
    if (!isValidTpWorld(input.tp_world)) return error.UnsupportedTpWorld;
    if (input.num_layers == 0) return error.InvalidLayerCount;
    if (input.total_experts == 0) return error.InvalidExpertCount;
    if (input.expert_page_bytes == 0) return error.InvalidPageBytes;
    if (input.total_vram_bytes == 0 or input.kfd_safety_reserve_bytes >= input.total_vram_bytes) {
        return error.InvalidVramBudget;
    }

    const resolved_ep = try resolveEpWorld(input.total_experts, input.tp_world, input.ep_world);
    const rank_experts: usize = if (input.experts_per_rank_override > 0)
        input.experts_per_rank_override
    else
        input.total_experts / resolved_ep;
    if (rank_experts == 0) return error.InvalidExpertCount;

    const usable_vram = input.total_vram_bytes - input.kfd_safety_reserve_bytes;
    const fixed_non_expert = std.math.add(
        u64,
        std.math.add(u64, input.kv_cache_bytes, input.globals_bytes) catch return error.VramBudgetOverflow,
        input.dense_weights_bytes,
    ) catch return error.VramBudgetOverflow;

    const prefill_reserved = std.math.add(u64, fixed_non_expert, input.prefill_scratch_bytes) catch return error.VramBudgetOverflow;
    const decode_reserved = std.math.add(u64, fixed_non_expert, input.decode_scratch_bytes) catch return error.VramBudgetOverflow;

    // Worst-case non-expert floor must fit under usable VRAM in both phases.
    const peak_reserved = @max(prefill_reserved, decode_reserved);
    if (peak_reserved > usable_vram) return error.InsufficientVramForMinExperts;

    const layer_slot_bytes = std.math.mul(u64, @intCast(input.num_layers), input.expert_page_bytes) catch return error.VramBudgetOverflow;
    const static_budget = usable_vram - peak_reserved;
    const fit_slots_u64 = static_budget / layer_slot_bytes;
    const static_slots: usize = @intCast(@min(fit_slots_u64, @as(u64, rank_experts)));

    const min_required = @min(input.min_static_slots_per_layer, rank_experts);
    if (static_slots < min_required) return error.InsufficientVramForMinExperts;

    const static_vram = std.math.mul(u64, @intCast(static_slots), layer_slot_bytes) catch return error.VramBudgetOverflow;
    const prefill_headroom = usable_vram - (prefill_reserved + static_vram);

    const ram_experts = rank_experts - static_slots;
    const ram_pool_bytes = std.math.mul(u64, @intCast(ram_experts), layer_slot_bytes) catch return error.VramBudgetOverflow;
    if (input.host_ram_limit_bytes > 0 and ram_pool_bytes > input.host_ram_limit_bytes) {
        return error.InsufficientHostRam;
    }

    const fully_resident = (ram_experts == 0);
    const reclaimable_prefill = input.prefill_scratch_bytes -| input.decode_scratch_bytes;

    var decode_stage_reserve_bytes: u64 = 0;
    var dynamic_slots: usize = 0;
    var dynamic_vram: u64 = 0;
    var decode_headroom: u64 = usable_vram - (decode_reserved + static_vram);

    if (!fully_resident) {
        const available_for_decode = usable_vram - (decode_reserved + static_vram);
        const wanted_stage_slots = @min(input.decode_stage_reserve_slots, ram_experts);
        const wanted_stage_bytes = std.math.mul(u64, @intCast(wanted_stage_slots), input.expert_page_bytes) catch return error.VramBudgetOverflow;
        decode_stage_reserve_bytes = @min(available_for_decode, wanted_stage_bytes);

        const dyn_budget = available_for_decode - decode_stage_reserve_bytes;
        var cand_dyn: usize = @intCast(@min(dyn_budget / layer_slot_bytes, @as(u64, ram_experts)));
        if (input.max_dynamic_slots_per_layer > 0) {
            cand_dyn = @min(cand_dyn, input.max_dynamic_slots_per_layer);
        }
        dynamic_slots = cand_dyn;
        dynamic_vram = std.math.mul(u64, @intCast(dynamic_slots), layer_slot_bytes) catch return error.VramBudgetOverflow;
        decode_headroom = dyn_budget - dynamic_vram;
    }

    const result = RankExpertBudget{
        .tp_world = input.tp_world,
        .ep_world = resolved_ep,
        .num_layers = input.num_layers,
        .experts_per_rank = rank_experts,
        .expert_page_bytes = input.expert_page_bytes,
        .usable_vram_bytes = usable_vram,
        .fixed_non_expert_bytes = fixed_non_expert,
        .prefill_reserved_bytes = prefill_reserved,
        .decode_reserved_bytes = decode_reserved,
        .reclaimable_prefill_bytes = reclaimable_prefill,
        .decode_stage_reserve_bytes = decode_stage_reserve_bytes,
        .static_slots_per_layer = static_slots,
        .static_vram_bytes = static_vram,
        .dynamic_slots_per_layer = dynamic_slots,
        .dynamic_vram_bytes = dynamic_vram,
        .ram_experts_per_layer = ram_experts,
        .ram_pool_bytes = ram_pool_bytes,
        .prefill_headroom_bytes = prefill_headroom,
        .decode_headroom_bytes = decode_headroom,
        .fully_resident = fully_resident,
    };
    std.debug.assert(result.kfdSafe());
    return result;
}

// ---------------------------------------------------------------------------
// Prefill-vs-Decode VRAM Phase Handoff Policy
// ---------------------------------------------------------------------------

pub const OffloadPhase = enum(u8) {
    prefill,
    decode,
};

pub const PhaseHandoffReason = enum(u8) {
    steady_state,
    reclaim_prefill_for_decode,
    yield_dynamic_for_prefill,
    mixed_chunk_clamp,
    fully_resident_noop,
    insufficient_scratch,
};

pub const PhaseHandoffInput = struct {
    current_phase: OffloadPhase,
    /// True when the upcoming batch carries prefill prompt tokens.
    has_prefill_tokens: bool,
    /// Pending prefill token count (0 on pure decode).
    prefill_tokens: u32 = 0,
    /// Active decode / speculative verify rows.
    decode_tokens: u32 = 0,
    /// True when in-flight prefill staging queues/signals are drained.
    prefill_banks_idle: bool = true,
    /// True when in-flight decode/copy work touching dynamic slots is drained.
    decode_slots_idle: bool = true,
    /// Current bank generation tag (bumped whenever dynamic slots are invalidated).
    bank_generation: u64 = 1,
    /// Upper bound on dynamic slots per layer from `RankExpertBudget`.
    max_dynamic_slots_per_layer: usize,
    /// Dynamic slots per layer currently held by decode.
    active_dynamic_slots_per_layer: usize,
    /// Required prefill scratch bytes when `has_prefill_tokens == true`.
    required_prefill_scratch_bytes: u64 = 0,
    /// Required decode scratch bytes when running decode or mixed batches.
    decode_scratch_bytes: u64 = 0,
    /// Total KFD-safe capacity shared between prefill scratch and dynamic cache.
    dynamic_region_capacity_bytes: u64 = 0,
    /// Bytes consumed by one dynamic slot across all layers on this rank.
    bytes_per_dynamic_slot_all_layers: u64 = 0,
    /// Miss-staging reserve kept unpinned inside the dynamic region during decode.
    decode_stage_reserve_bytes: u64 = 0,
};

pub const PhaseHandoffPlan = struct {
    target_phase: OffloadPhase,
    reason: PhaseHandoffReason,
    target_dynamic_slots_per_layer: usize,
    slots_to_evict_per_layer: usize,
    slots_to_grant_per_layer: usize,
    invalidate_dynamic_tags: bool,
    next_bank_generation: u64,
    must_drain_before_switch: bool,
    prefill_scratch_reserved_bytes: u64,
    decode_scratch_reserved_bytes: u64 = 0,
    decode_stage_reserved_bytes: u64 = 0,
    dynamic_slots_bytes: u64,
    region_headroom_bytes: u64,

    pub fn totalReservedBytes(self: PhaseHandoffPlan) ?u64 {
        const s0 = std.math.add(u64, self.prefill_scratch_reserved_bytes, self.decode_scratch_reserved_bytes) catch return null;
        const s1 = std.math.add(u64, s0, self.decode_stage_reserved_bytes) catch return null;
        return std.math.add(u64, s1, self.dynamic_slots_bytes) catch return null;
    }

    pub fn withinCapacity(self: PhaseHandoffPlan, capacity_bytes: u64) bool {
        const total = self.totalReservedBytes() orelse return false;
        return total <= capacity_bytes;
    }
};

inline fn nextBankGeneration(gen: u64) u64 {
    const bumped = gen +% 1;
    return if (bumped == 0) 1 else bumped;
}

/// Computes a KFD-safe phase handoff between prefill scratch and decode dynamic
/// expert cache slots. Guarantees `plan.withinCapacity(input.dynamic_region_capacity_bytes)`.
pub fn planPhaseHandoff(input: PhaseHandoffInput) PhaseHandoffPlan {
    const cap = input.dynamic_region_capacity_bytes;
    const slot_bytes = input.bytes_per_dynamic_slot_all_layers;
    const cur_active = input.active_dynamic_slots_per_layer;
    const cur_gen = if (input.bank_generation == 0) @as(u64, 1) else input.bank_generation;
    const wants_prefill = input.has_prefill_tokens or input.prefill_tokens > 0;
    const no_dynamic = (input.max_dynamic_slots_per_layer == 0 or slot_bytes == 0);

    if (wants_prefill) {
        const is_mixed = input.decode_tokens > 0;
        const prefill_reserved = @min(cap, input.required_prefill_scratch_bytes);
        if (input.required_prefill_scratch_bytes > cap) {
            // Signal chunk split without ever breaching KFD reserve.
            return .{
                .target_phase = .prefill,
                .reason = .insufficient_scratch,
                .target_dynamic_slots_per_layer = 0,
                .slots_to_evict_per_layer = cur_active,
                .slots_to_grant_per_layer = 0,
                .invalidate_dynamic_tags = cur_active > 0,
                .next_bank_generation = if (cur_active > 0) nextBankGeneration(cur_gen) else cur_gen,
                .must_drain_before_switch = (cur_active > 0) and !input.decode_slots_idle,
                .prefill_scratch_reserved_bytes = prefill_reserved,
                .decode_scratch_reserved_bytes = 0,
                .decode_stage_reserved_bytes = 0,
                .dynamic_slots_bytes = 0,
                .region_headroom_bytes = 0,
            };
        }

        const leftover = cap - input.required_prefill_scratch_bytes;
        var target_dyn: usize = 0;
        var decode_reserved: u64 = 0;
        var stage_reserved: u64 = 0;
        var reason: PhaseHandoffReason = if (no_dynamic and cur_active == 0 and input.decode_stage_reserve_bytes == 0)
            .fully_resident_noop
        else if (cur_active > 0 or input.current_phase == .decode)
            .yield_dynamic_for_prefill
        else
            .steady_state;

        // Pure prefill always reclaims the full dynamic pool (matches #444 safety rule).
        // Mixed prefill+decode must reserve prefill scratch, decode scratch, AND the
        // decode miss-staging reserve even when zero dynamic cache slots are configured.
        if (is_mixed) {
            const mixed_floor_opt = std.math.add(u64, input.decode_scratch_bytes, input.decode_stage_reserve_bytes) catch null;
            if (mixed_floor_opt == null or mixed_floor_opt.? > leftover) {
                decode_reserved = @min(leftover, input.decode_scratch_bytes);
                stage_reserved = @min(leftover - decode_reserved, input.decode_stage_reserve_bytes);
                return .{
                    .target_phase = .prefill,
                    .reason = .insufficient_scratch,
                    .target_dynamic_slots_per_layer = 0,
                    .slots_to_evict_per_layer = cur_active,
                    .slots_to_grant_per_layer = 0,
                    .invalidate_dynamic_tags = cur_active > 0,
                    .next_bank_generation = if (cur_active > 0) nextBankGeneration(cur_gen) else cur_gen,
                    .must_drain_before_switch = (cur_active > 0) and !input.decode_slots_idle,
                    .prefill_scratch_reserved_bytes = input.required_prefill_scratch_bytes,
                    .decode_scratch_reserved_bytes = decode_reserved,
                    .decode_stage_reserved_bytes = stage_reserved,
                    .dynamic_slots_bytes = 0,
                    .region_headroom_bytes = leftover - decode_reserved - stage_reserved,
                };
            }
            decode_reserved = input.decode_scratch_bytes;
            stage_reserved = input.decode_stage_reserve_bytes;
            const avail_mixed = leftover - mixed_floor_opt.?;
            if (!no_dynamic) {
                target_dyn = @intCast(@min(avail_mixed / slot_bytes, @as(u64, input.max_dynamic_slots_per_layer)));
                if (target_dyn != cur_active or input.current_phase == .decode) {
                    reason = .mixed_chunk_clamp;
                }
            }
        }

        const dyn_avail = leftover - decode_reserved - stage_reserved;
        const dyn_bytes = if (no_dynamic) 0 else (std.math.mul(u64, @intCast(target_dyn), slot_bytes) catch 0);
        const clamped_dyn = if (!no_dynamic and dyn_bytes <= dyn_avail) target_dyn else 0;
        const final_dyn_bytes = if (no_dynamic) 0 else (std.math.mul(u64, @intCast(clamped_dyn), slot_bytes) catch 0);
        const evict = cur_active -| clamped_dyn;
        const grant = clamped_dyn -| cur_active;
        const invalidate = evict > 0;
        return .{
            .target_phase = .prefill,
            .reason = reason,
            .target_dynamic_slots_per_layer = clamped_dyn,
            .slots_to_evict_per_layer = evict,
            .slots_to_grant_per_layer = grant,
            .invalidate_dynamic_tags = invalidate,
            .next_bank_generation = if (invalidate) nextBankGeneration(cur_gen) else cur_gen,
            .must_drain_before_switch = (evict > 0) and !input.decode_slots_idle,
            .prefill_scratch_reserved_bytes = input.required_prefill_scratch_bytes,
            .decode_scratch_reserved_bytes = decode_reserved,
            .decode_stage_reserved_bytes = stage_reserved,
            .dynamic_slots_bytes = final_dyn_bytes,
            .region_headroom_bytes = dyn_avail - final_dyn_bytes,
        };
    }

    // Pure decode: always hold prefill phase while prefill banks are busy, even when
    // dynamic slot capacity is zero (prefill and decode scratch still share `cap`).
    if (input.current_phase == .prefill and !input.prefill_banks_idle) {
        const held_scratch = @min(cap, input.required_prefill_scratch_bytes);
        return .{
            .target_phase = .prefill,
            .reason = .reclaim_prefill_for_decode,
            .target_dynamic_slots_per_layer = 0,
            .slots_to_evict_per_layer = cur_active,
            .slots_to_grant_per_layer = 0,
            .invalidate_dynamic_tags = cur_active > 0,
            .next_bank_generation = if (cur_active > 0) nextBankGeneration(cur_gen) else cur_gen,
            .must_drain_before_switch = true,
            .prefill_scratch_reserved_bytes = held_scratch,
            .decode_scratch_reserved_bytes = 0,
            .decode_stage_reserved_bytes = 0,
            .dynamic_slots_bytes = 0,
            .region_headroom_bytes = cap - held_scratch,
        };
    }

    // Validate required decode scratch + staging reserve before truncating so callers
    // never mistake an infeasible plan for `steady_state` or `fully_resident_noop`.
    const reserved_decode = @min(cap, input.decode_scratch_bytes);
    const rem_after_decode = cap - reserved_decode;
    const reserved_stage = @min(rem_after_decode, input.decode_stage_reserve_bytes);
    const decode_floor_opt = std.math.add(u64, input.decode_scratch_bytes, input.decode_stage_reserve_bytes) catch null;
    if (decode_floor_opt == null or decode_floor_opt.? > cap) {
        return .{
            .target_phase = .decode,
            .reason = .insufficient_scratch,
            .target_dynamic_slots_per_layer = 0,
            .slots_to_evict_per_layer = cur_active,
            .slots_to_grant_per_layer = 0,
            .invalidate_dynamic_tags = cur_active > 0,
            .next_bank_generation = if (cur_active > 0) nextBankGeneration(cur_gen) else cur_gen,
            .must_drain_before_switch = (cur_active > 0) and !input.decode_slots_idle,
            .prefill_scratch_reserved_bytes = 0,
            .decode_scratch_reserved_bytes = reserved_decode,
            .decode_stage_reserved_bytes = reserved_stage,
            .dynamic_slots_bytes = 0,
            .region_headroom_bytes = rem_after_decode - reserved_stage,
        };
    }

    const avail_dyn = rem_after_decode - reserved_stage;
    const target_dyn: usize = if (no_dynamic)
        0
    else
        @intCast(@min(avail_dyn / slot_bytes, @as(u64, input.max_dynamic_slots_per_layer)));
    const dyn_bytes = if (no_dynamic) 0 else (std.math.mul(u64, @intCast(target_dyn), slot_bytes) catch 0);
    const evict = cur_active -| target_dyn;
    const grant = target_dyn -| cur_active;
    const invalidate = evict > 0;
    const reason: PhaseHandoffReason = if (no_dynamic and cur_active == 0 and input.decode_stage_reserve_bytes == 0)
        .fully_resident_noop
    else if (input.current_phase == .prefill or grant > 0)
        .reclaim_prefill_for_decode
    else if (evict > 0)
        .yield_dynamic_for_prefill
    else
        .steady_state;

    return .{
        .target_phase = .decode,
        .reason = reason,
        .target_dynamic_slots_per_layer = target_dyn,
        .slots_to_evict_per_layer = evict,
        .slots_to_grant_per_layer = grant,
        .invalidate_dynamic_tags = invalidate,
        .next_bank_generation = if (invalidate) nextBankGeneration(cur_gen) else cur_gen,
        .must_drain_before_switch = (evict > 0) and !input.decode_slots_idle,
        .prefill_scratch_reserved_bytes = 0,
        .decode_scratch_reserved_bytes = reserved_decode,
        .decode_stage_reserved_bytes = reserved_stage,
        .dynamic_slots_bytes = dyn_bytes,
        .region_headroom_bytes = avail_dyn - dyn_bytes,
    };
}

// ---------------------------------------------------------------------------
// NUMA / PCIe Switch-Locality Placement Hints for Host-RAM Expert Pools
// ---------------------------------------------------------------------------

pub const RamPoolAffinityMode = enum(u8) {
    /// Pin the rank's host-RAM expert pool to the GPU's exact local NUMA node.
    node_local,
    /// Interleave / OS default when NUMA metadata is missing or a node lacks capacity.
    interleaved_fallback,
    /// Single-socket / UMA host: no cross-socket UPI/xGMI penalty.
    uma_or_single_socket,
};

pub const RankTopoInput = struct {
    tp_rank: u32,
    numa_node: i32 = -1,
    pcie_switch_id: u64 = 0,
    pcie_root_port_id: u64 = 0,
    ram_pool_bytes: u64,
    /// Optional known free RAM on this rank's local NUMA node (`0` => unknown / unbounded).
    local_node_free_bytes: u64 = 0,
};

pub const SwitchDomainTag = enum(u2) {
    switch_id,
    root_port,
    peer_rank,
};

pub const SwitchDomainKey = struct {
    tag: SwitchDomainTag,
    id: u64,

    pub fn fromRank(r: RankTopoInput) SwitchDomainKey {
        if (r.pcie_switch_id != 0) return .{ .tag = .switch_id, .id = r.pcie_switch_id };
        if (r.pcie_root_port_id != 0) return .{ .tag = .root_port, .id = r.pcie_root_port_id };
        return .{ .tag = .peer_rank, .id = r.tp_rank };
    }

    pub fn eql(a: SwitchDomainKey, b: SwitchDomainKey) bool {
        return a.tag == b.tag and a.id == b.id;
    }
};

pub const RamPoolPlacementHint = struct {
    tp_rank: u32,
    preferred_numa_node: i32,
    /// Domain namespace (`switch_id`, `root_port`, or `peer_rank`) preserving
    /// separation when numeric IDs collide across topology levels.
    switch_domain_tag: SwitchDomainTag,
    switch_domain_id: u64,
    ranks_sharing_numa_node: u32,
    ranks_sharing_switch: u32,
    avoids_cross_socket: bool,
    affinity_mode: RamPoolAffinityMode,
    switch_bw_share_pct: u8,

    pub fn switchDomainKey(self: RamPoolPlacementHint) SwitchDomainKey {
        return .{ .tag = self.switch_domain_tag, .id = self.switch_domain_id };
    }
};

pub const LocalityPlanError = error{
    OutputBufferTooSmall,
    TooManyRanks,
};

/// Computes zero-allocation NUMA and PCIe-switch locality hints for offloaded
/// host-RAM expert pools (e.g. `~190 GiB` split across dual-socket `TP=2` ranks).
/// Avoids cross-socket UPI bottlenecks when NUMA metadata and capacity allow.
pub fn planRamPoolLocality(
    ranks: []const RankTopoInput,
    out_hints: []RamPoolPlacementHint,
) LocalityPlanError!usize {
    if (out_hints.len < ranks.len) return error.OutputBufferTooSmall;
    if (ranks.len > DEFAULT_MAX_TOPOLOGY_RANKS) return error.TooManyRanks;
    if (ranks.len == 0) return 0;

    // Count distinct valid NUMA nodes and track greedy per-node capacity commitments.
    var seen_nodes: [DEFAULT_MAX_TOPOLOGY_RANKS]i32 = undefined;
    var node_committed: [DEFAULT_MAX_TOPOLOGY_RANKS]u64 = @splat(0);
    var node_count: usize = 0;

    for (ranks) |r| {
        if (r.numa_node < 0) continue;
        var found = false;
        for (seen_nodes[0..node_count]) |nn| {
            if (nn == r.numa_node) {
                found = true;
                break;
            }
        }
        if (!found) {
            seen_nodes[node_count] = r.numa_node;
            node_count += 1;
        }
    }

    for (ranks, 0..) |r, i| {
        const sw_key = SwitchDomainKey.fromRank(r);
        var share_sw: u32 = 0;
        var share_numa: u32 = 0;
        for (ranks) |other| {
            if (SwitchDomainKey.fromRank(other).eql(sw_key)) share_sw += 1;
            if (r.numa_node >= 0 and other.numa_node == r.numa_node) share_numa += 1;
        }
        if (share_sw == 0) share_sw = 1;
        const bw_pct: u8 = @intCast(@max(@as(u32, 1), 100 / share_sw));

        var mode: RamPoolAffinityMode = .interleaved_fallback;
        var preferred_node: i32 = -1;
        var avoids_cross_socket = false;

        if (r.numa_node >= 0) {
            var n_idx: usize = 0;
            while (n_idx < node_count) : (n_idx += 1) {
                if (seen_nodes[n_idx] == r.numa_node) break;
            }
            const next_commit = std.math.add(u64, node_committed[n_idx], r.ram_pool_bytes) catch std.math.maxInt(u64);
            const fits_node = (r.local_node_free_bytes == 0) or (next_commit <= r.local_node_free_bytes);
            if (fits_node) {
                node_committed[n_idx] = next_commit;
                preferred_node = r.numa_node;
                avoids_cross_socket = true;
                mode = if (node_count <= 1) .uma_or_single_socket else .node_local;
            } else {
                mode = .interleaved_fallback;
                preferred_node = -1;
                avoids_cross_socket = false;
            }
        }

        out_hints[i] = .{
            .tp_rank = r.tp_rank,
            .preferred_numa_node = preferred_node,
            .switch_domain_tag = sw_key.tag,
            .switch_domain_id = sw_key.id,
            .ranks_sharing_numa_node = share_numa,
            .ranks_sharing_switch = share_sw,
            .avoids_cross_socket = avoids_cross_socket,
            .affinity_mode = mode,
            .switch_bw_share_pct = bw_pct,
        };
    }

    return ranks.len;
}

// ---------------------------------------------------------------------------
// Online Self-Tuning Offload Controller
// ---------------------------------------------------------------------------

pub const PromotionAction = enum(u8) {
    fill_free,
    evict_and_promote,
};

pub const PromotionDecision = struct {
    action: PromotionAction,
    slot_idx: u16,
    expert_id: u32,
    evicted_expert_id: u32 = std.math.maxInt(u32),
    h2d_bytes: u64,
    candidate_score: u32,
    victim_score: u32 = 0,
};

/// Per-step PCIe byte-budget and concurrency pacing compatible with `sched/pcie_pacer.zig`.
pub const StepPacing = struct {
    /// Maximum dynamic slot promotions allowed for this layer call.
    max_promotions: usize = DEFAULT_MAX_DYNAMIC_SLOTS,
    /// Optional remaining H2D byte budget from `PciePacer` (`null` = uncapped, `0` = throttled/wait).
    max_h2d_bytes: ?u64 = null,
};

pub const SelfTuneConfig = struct {
    /// Per-step EWMA decay factor in Q16 (`1..65536`, default `15/16 = 61440`).
    ewma_decay_q16: u32 = DEFAULT_EWMA_DECAY_Q16,
    /// Recency bonus added to effective score when hit within `recency_horizon_steps`.
    recency_bonus: u32 = EWMA_UNIT / 2,
    /// Step horizon for the recency bonus (`0` disables recency bonus).
    recency_horizon_steps: u32 = 8,
    /// Minimum cold misses required before evicting an occupied dynamic slot.
    min_cold_hits: u8 = 2,
    /// Expire stale cold hits older than this many steps (`0` disables expiration).
    max_hit_age_steps: u32 = 64,
    /// Minimum steps a newly loaded dynamic slot must stay resident before eviction.
    min_residency_steps: u32 = 8,
    /// Minimum EWMA score advantage over victim required to evict an occupied slot.
    promote_margin: u32 = EWMA_UNIT / 2,
};

pub const SelfTuneTelemetry = struct {
    decode_calls: u64 = 0,
    hits_static: u64 = 0,
    hits_dynamic: u64 = 0,
    misses_cold: u64 = 0,
    fills_free: u64 = 0,
    promotions_evict: u64 = 0,
    blocked_hysteresis: u64 = 0,
    blocked_min_residency: u64 = 0,
    blocked_margin: u64 = 0,
    blocked_pcie_budget: u64 = 0,
    blocked_no_victim: u64 = 0,
    blocked_prefill_phase: u64 = 0,
    h2d_bytes_planned: u64 = 0,
    phase_switches: u64 = 0,
    phase_invalidations: u64 = 0,

    pub fn hitRate(self: SelfTuneTelemetry) f64 {
        const hits = self.hits_static +| self.hits_dynamic;
        const total = hits +| self.misses_cold;
        if (total == 0) return 0.0;
        return @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total));
    }

    pub fn dynamicHitRateAmongCold(self: SelfTuneTelemetry) f64 {
        const total = self.hits_dynamic +| self.misses_cold;
        if (total == 0) return 0.0;
        return @as(f64, @floatFromInt(self.hits_dynamic)) / @as(f64, @floatFromInt(total));
    }
};

/// Overflow-proof Q16 binary exponentiation decay: `score * (decay_q16 / 65536)^steps`.
fn applyDecayQ16(score: u32, steps: u32, decay_q16: u32) u32 {
    if (score == 0 or steps == 0) return score;
    if (decay_q16 == 0) return 0;
    if (decay_q16 >= 65536) return score;
    var mult: u64 = 65536;
    var base: u64 = decay_q16;
    var e: u32 = steps;
    while (e > 0) : (e >>= 1) {
        if ((e & 1) != 0) mult = (mult * base) >> 16;
        if (e > 1) base = (base * base) >> 16;
        if (mult == 0) return 0;
    }
    return @intCast((@as(u64, score) * mult) >> 16);
}

/// Zero-allocation, zero-env-var self-tuning MoE offload controller.
/// Tracks per-layer EWMA frequency + recency decay, `ColdHitTable` hysteresis,
/// thrash protection, PCIe byte pacing, and prefill/decode phase handoffs.
pub fn SelfTuningOffloadControllerType(
    comptime max_layers: usize,
    comptime max_experts: usize,
    comptime max_dynamic_slots: usize,
) type {
    comptime {
        if (max_layers == 0) @compileError("SelfTuningOffloadControllerType requires max_layers >= 1");
        if (max_experts == 0 or max_experts > std.math.maxInt(u16)) {
            @compileError("SelfTuningOffloadControllerType requires 1 <= max_experts <= 65535");
        }
        if (max_dynamic_slots == 0 or max_dynamic_slots > std.math.maxInt(u16)) {
            @compileError("SelfTuningOffloadControllerType requires 1 <= max_dynamic_slots <= 65535");
        }
    }

    const mask_words = (max_experts + 63) / 64;

    return struct {
        const Self = @This();
        pub const MAX_LAYERS = max_layers;
        pub const MAX_EXPERTS = max_experts;
        pub const MAX_DYNAMIC_SLOTS = max_dynamic_slots;
        pub const Table = ColdHitTableType(max_layers, max_experts);

        cfg: SelfTuneConfig,
        budget: RankExpertBudget,
        phase: OffloadPhase = .prefill,
        mixed_dynamic_granted: bool = false,
        bank_generation: u64 = 1,
        active_dynamic_slots: usize = 0,
        max_dynamic_slots_eff: usize = 0,

        ewma_score: [max_layers][max_experts]u32 = undefined,
        last_hit_step: [max_layers][max_experts]u32 = undefined,
        static_mask: [max_layers][mask_words]u64 = undefined,
        dynamic_mask: [max_layers][mask_words]u64 = undefined,
        slot_eid: [max_layers][max_dynamic_slots]u16 = undefined,
        slot_valid: [max_layers][max_dynamic_slots]bool = undefined,
        slot_loaded_step: [max_layers][max_dynamic_slots]u32 = undefined,

        cold_hits: Table = undefined,
        telemetry: SelfTuneTelemetry = .{},

        pub fn initInPlace(self: *Self, cfg: SelfTuneConfig, budget: RankExpertBudget) OffloadBudgetError!void {
            if (budget.num_layers == 0 or budget.num_layers > max_layers) return error.InvalidLayerCount;
            if (budget.experts_per_rank == 0 or budget.experts_per_rank > max_experts) return error.InvalidExpertCount;
            if (budget.expert_page_bytes == 0) return error.InvalidPageBytes;
            if (cfg.ewma_decay_q16 == 0 or cfg.ewma_decay_q16 > 65536) return error.InvalidDecayConfig;
            if (!budget.kfdSafe()) return error.InvalidVramBudget;

            self.cfg = cfg;
            self.budget = budget;
            self.max_dynamic_slots_eff = @min(budget.dynamic_slots_per_layer, max_dynamic_slots);
            self.cold_hits.initInPlace(.{
                .num_layers = budget.num_layers,
                .num_experts = budget.experts_per_rank,
                .min_cold_hits = @max(@as(u8, 1), cfg.min_cold_hits),
                .max_hit_age_steps = cfg.max_hit_age_steps,
                .decay_on_promote = true,
            }) catch |err| return switch (err) {
                error.InvalidLayerCount => error.InvalidLayerCount,
                error.InvalidExpertCount => error.InvalidExpertCount,
            };
            self.reset();
        }

        pub fn reset(self: *Self) void {
            self.phase = .prefill;
            self.mixed_dynamic_granted = false;
            self.bank_generation = 1;
            self.active_dynamic_slots = 0;
            for (0..self.budget.num_layers) |l| {
                @memset(self.ewma_score[l][0..self.budget.experts_per_rank], 0);
                @memset(self.last_hit_step[l][0..self.budget.experts_per_rank], 0);
                @memset(&self.static_mask[l], 0);
                @memset(&self.dynamic_mask[l], 0);
                @memset(&self.slot_eid[l], 0);
                @memset(&self.slot_valid[l], false);
                @memset(&self.slot_loaded_step[l], 0);
            }
            self.cold_hits.resetAll();
            self.telemetry = .{};
        }

        pub fn resetTelemetry(self: *Self) void {
            self.telemetry = .{};
        }

        pub fn snapshotTelemetry(self: *const Self) SelfTuneTelemetry {
            return self.telemetry;
        }

        /// Assigns or clears static permanent VRAM residency for `(layer, eid)`.
        /// Removes `eid` from any dynamic slot to keep static/dynamic sets disjoint.
        pub fn setStaticExpert(self: *Self, layer: usize, eid: usize, is_static: bool) void {
            if (layer >= self.budget.num_layers or eid >= self.budget.experts_per_rank) return;
            if (is_static) {
                setBit(&self.static_mask[layer], eid);
                if (isBitSet(&self.dynamic_mask[layer], eid)) {
                    clearBit(&self.dynamic_mask[layer], eid);
                    for (0..max_dynamic_slots) |s| {
                        if (self.slot_valid[layer][s] and self.slot_eid[layer][s] == eid) {
                            self.slot_valid[layer][s] = false;
                            self.slot_eid[layer][s] = 0;
                            self.slot_loaded_step[layer][s] = 0;
                        }
                    }
                }
                self.cold_hits.resetExpert(layer, eid);
            } else {
                clearBit(&self.static_mask[layer], eid);
            }
        }

        /// Sets all static experts for `layer` from a packed `u64` bitset.
        pub fn setStaticMask(self: *Self, layer: usize, mask: []const u64) void {
            if (layer >= self.budget.num_layers) return;
            for (0..self.budget.experts_per_rank) |eid| {
                self.setStaticExpert(layer, eid, isBitSet(mask, eid));
            }
        }

        pub inline fn isStatic(self: *const Self, layer: usize, eid: usize) bool {
            if (layer >= self.budget.num_layers or eid >= self.budget.experts_per_rank) return false;
            return isBitSet(&self.static_mask[layer], eid);
        }

        pub inline fn isDynamic(self: *const Self, layer: usize, eid: usize) bool {
            if (layer >= self.budget.num_layers or eid >= self.budget.experts_per_rank) return false;
            return isBitSet(&self.dynamic_mask[layer], eid);
        }

        pub inline fn isResident(self: *const Self, layer: usize, eid: usize) bool {
            return self.isStatic(layer, eid) or self.isDynamic(layer, eid);
        }

        pub fn dynamicSlotCount(self: *const Self, layer: usize) usize {
            if (layer >= self.budget.num_layers) return 0;
            var n: usize = 0;
            for (0..self.active_dynamic_slots) |s| {
                if (self.slot_valid[layer][s]) n += 1;
            }
            return n;
        }

        /// Decayed EWMA frequency plus optional recency bonus at `step_id`.
        pub fn effectiveHotness(self: *const Self, layer: usize, eid: usize, step_id: u32) u32 {
            if (layer >= self.budget.num_layers or eid >= self.budget.experts_per_rank) return 0;
            const raw = self.ewma_score[layer][eid];
            if (raw == 0) return 0;
            const prev = self.last_hit_step[layer][eid];
            const dt = if (step_id >= prev) step_id - prev else 0;
            const decayed = applyDecayQ16(raw, dt, self.cfg.ewma_decay_q16);
            if (self.cfg.recency_horizon_steps > 0 and dt < self.cfg.recency_horizon_steps) {
                return decayed +| self.cfg.recency_bonus;
            }
            return decayed;
        }

        fn recordRoutingHit(self: *Self, layer: usize, eid: usize, step_id: u32) void {
            const prev_score = self.ewma_score[layer][eid];
            const decayed = if (prev_score == 0)
                0
            else blk: {
                const prev_step = self.last_hit_step[layer][eid];
                const dt = if (step_id >= prev_step) step_id - prev_step else 0;
                break :blk applyDecayQ16(prev_score, dt, self.cfg.ewma_decay_q16);
            };
            self.ewma_score[layer][eid] = decayed +| EWMA_UNIT;
            self.last_hit_step[layer][eid] = step_id;
        }

        /// Helper invoking `planPhaseHandoff` against this controller's live state and budget.
        pub fn planPhaseHandoffFromState(
            self: *const Self,
            has_prefill_tokens: bool,
            prefill_tokens: u32,
            decode_tokens: u32,
            prefill_banks_idle: bool,
            decode_slots_idle: bool,
        ) PhaseHandoffPlan {
            const prefill_scratch = self.budget.prefill_reserved_bytes -| self.budget.fixed_non_expert_bytes;
            const decode_scratch = self.budget.decode_reserved_bytes -| self.budget.fixed_non_expert_bytes;
            return planPhaseHandoff(.{
                .current_phase = self.phase,
                .has_prefill_tokens = has_prefill_tokens,
                .prefill_tokens = prefill_tokens,
                .decode_tokens = decode_tokens,
                .prefill_banks_idle = prefill_banks_idle,
                .decode_slots_idle = decode_slots_idle,
                .bank_generation = self.bank_generation,
                .max_dynamic_slots_per_layer = self.max_dynamic_slots_eff,
                .active_dynamic_slots_per_layer = self.active_dynamic_slots,
                .required_prefill_scratch_bytes = prefill_scratch,
                .decode_scratch_bytes = decode_scratch,
                .dynamic_region_capacity_bytes = self.budget.dynamicRegionCapacityBytes(),
                .bytes_per_dynamic_slot_all_layers = self.budget.bytesPerDynamicSlotAllLayers(),
                .decode_stage_reserve_bytes = self.budget.decode_stage_reserve_bytes,
            });
        }

        fn invalidateAllDynamicSlots(self: *Self) void {
            for (0..self.budget.num_layers) |l| {
                @memset(&self.dynamic_mask[l], 0);
                @memset(&self.slot_eid[l], 0);
                @memset(&self.slot_valid[l], false);
                @memset(&self.slot_loaded_step[l], 0);
            }
            self.cold_hits.resetAll();
        }

        /// Applies a `PhaseHandoffPlan`. Preserves static masks and EWMA heat
        /// across prefill/decode transitions so decode resumes warm after prefill.
        pub fn applyPhaseHandoff(self: *Self, plan: PhaseHandoffPlan) void {
            const prev_phase = self.phase;
            const prev_active = self.active_dynamic_slots;
            const next_active = @min(plan.target_dynamic_slots_per_layer, self.max_dynamic_slots_eff);

            self.phase = plan.target_phase;
            self.active_dynamic_slots = next_active;
            self.mixed_dynamic_granted = (plan.target_phase == .prefill and next_active > 0);
            if (prev_phase != plan.target_phase) {
                self.telemetry.phase_switches +|= 1;
            }

            if (plan.invalidate_dynamic_tags) {
                self.invalidateAllDynamicSlots();
                self.bank_generation = if (plan.next_bank_generation == 0)
                    nextBankGeneration(self.bank_generation)
                else
                    plan.next_bank_generation;
                self.telemetry.phase_invalidations +|= 1;
            } else if (next_active < prev_active) {
                for (0..self.budget.num_layers) |l| {
                    for (next_active..prev_active) |s| {
                        if (self.slot_valid[l][s]) {
                            clearBit(&self.dynamic_mask[l], self.slot_eid[l][s]);
                            self.slot_valid[l][s] = false;
                            self.slot_eid[l][s] = 0;
                            self.slot_loaded_step[l][s] = 0;
                        }
                    }
                }
            }
        }

        /// Evaluates one decode (or mixed-phase) routing batch for `layer`.
        /// - Updates EWMA hotness and recency for every unique routed expert.
        /// - Protects active hits in this step from eviction.
        /// - Fills free dynamic slots immediately; gates eviction behind
        ///   `min_residency_steps`, `ColdHitTable` hysteresis, `promote_margin`,
        ///   and PCIe byte-budget pacing.
        /// - Returns the number of `PromotionDecision` entries written to `out_decisions`.
        pub fn evaluateDecodeStep(
            self: *Self,
            layer: usize,
            step_id: u32,
            routed_experts: []const u32,
            pacing: StepPacing,
            out_decisions: []PromotionDecision,
        ) usize {
            if (layer >= self.budget.num_layers) return 0;
            self.telemetry.decode_calls +|= 1;

            var seen_mask: [mask_words]u64 = @splat(0);
            var active_slot: [max_dynamic_slots]bool = @splat(false);
            var misses_buf: [max_experts]u16 = undefined;
            var misses_len: usize = 0;

            // Pass 1: deduplicate, update EWMA heat, classify hits vs misses, and
            // pin dynamic slots hit in the current step so they cannot be evicted.
            for (routed_experts) |eid_u32| {
                const eid: usize = @intCast(eid_u32);
                if (eid >= self.budget.experts_per_rank) continue;
                if (isBitSet(&seen_mask, eid)) continue;
                setBit(&seen_mask, eid);

                self.recordRoutingHit(layer, eid, step_id);

                if (isBitSet(&self.static_mask[layer], eid)) {
                    self.telemetry.hits_static +|= 1;
                    continue;
                }
                if (isBitSet(&self.dynamic_mask[layer], eid)) {
                    self.telemetry.hits_dynamic +|= 1;
                    for (0..self.active_dynamic_slots) |s| {
                        if (self.slot_valid[layer][s] and self.slot_eid[layer][s] == eid) {
                            active_slot[s] = true;
                            break;
                        }
                    }
                    continue;
                }

                self.telemetry.misses_cold +|= 1;
                misses_buf[misses_len] = @intCast(eid);
                misses_len += 1;
            }

            if (misses_len == 0) return 0;
            const can_promote = (self.active_dynamic_slots > 0) and
                (self.phase == .decode or self.mixed_dynamic_granted);
            if (!can_promote) {
                self.telemetry.blocked_prefill_phase +|= misses_len;
                return 0;
            }

            const emit_cap = @min(out_decisions.len, pacing.max_promotions);
            var emitted: usize = 0;
            var bytes_used: u64 = 0;
            const page_bytes = self.budget.expert_page_bytes;

            // Pass 2: admit misses into free slots or evict coldest eligible victim.
            for (misses_buf[0..misses_len]) |eid_u16| {
                const eid: usize = eid_u16;
                if (emitted >= emit_cap) break;

                if (pacing.max_h2d_bytes) |cap_bytes| {
                    const next_bytes = std.math.add(u64, bytes_used, page_bytes) catch {
                        self.telemetry.blocked_pcie_budget +|= 1;
                        continue;
                    };
                    if (next_bytes > cap_bytes) {
                        self.telemetry.blocked_pcie_budget +|= 1;
                        continue;
                    }
                }

                // Prefer any unoccupied dynamic slot (zero eviction cost).
                var free_slot: ?usize = null;
                for (0..self.active_dynamic_slots) |s| {
                    if (!self.slot_valid[layer][s]) {
                        free_slot = s;
                        break;
                    }
                }

                const cand_score = self.effectiveHotness(layer, eid, step_id);

                if (free_slot) |s| {
                    self.slot_valid[layer][s] = true;
                    self.slot_eid[layer][s] = eid_u16;
                    self.slot_loaded_step[layer][s] = step_id;
                    active_slot[s] = true;
                    setBit(&self.dynamic_mask[layer], eid);
                    self.cold_hits.resetExpert(layer, eid);

                    out_decisions[emitted] = .{
                        .action = .fill_free,
                        .slot_idx = @intCast(s),
                        .expert_id = eid_u16,
                        .h2d_bytes = page_bytes,
                        .candidate_score = cand_score,
                    };
                    emitted += 1;
                    bytes_used +|= page_bytes;
                    self.telemetry.fills_free +|= 1;
                    self.telemetry.h2d_bytes_planned +|= page_bytes;
                    continue;
                }

                // Find coldest eligible victim (skipping active-step hits and slots still
                // inside `min_residency_steps`).
                var victim_slot: ?usize = null;
                var victim_score: u32 = std.math.maxInt(u32);
                var victim_last_step: u32 = std.math.maxInt(u32);
                var saw_min_residency_block = false;

                for (0..self.active_dynamic_slots) |s| {
                    if (!self.slot_valid[layer][s] or active_slot[s]) continue;
                    const loaded = self.slot_loaded_step[layer][s];
                    const age = if (step_id >= loaded) step_id - loaded else 0;
                    if (age < self.cfg.min_residency_steps) {
                        saw_min_residency_block = true;
                        continue;
                    }
                    const v_eid: usize = self.slot_eid[layer][s];
                    const v_score = self.effectiveHotness(layer, v_eid, step_id);
                    const v_last = self.last_hit_step[layer][v_eid];
                    const better = (victim_slot == null) or
                        (v_score < victim_score) or
                        (v_score == victim_score and v_last < victim_last_step);
                    if (better) {
                        victim_slot = s;
                        victim_score = v_score;
                        victim_last_step = v_last;
                    }
                }

                const v_slot = victim_slot orelse {
                    if (saw_min_residency_block) {
                        self.telemetry.blocked_min_residency +|= 1;
                    } else {
                        self.telemetry.blocked_no_victim +|= 1;
                    }
                    continue;
                };

                // Gate eviction behind `ColdHitTable` hysteresis so one-off misses never thrash.
                switch (self.cold_hits.recordColdHit(layer, eid, step_id)) {
                    .cold_pending => {
                        self.telemetry.blocked_hysteresis +|= 1;
                        continue;
                    },
                    .promoted => {},
                    .ignored => continue,
                }

                // Require strict hotness advantage over victim before paying H2D eviction cost.
                if (cand_score < victim_score +| self.cfg.promote_margin) {
                    self.telemetry.blocked_margin +|= 1;
                    continue;
                }

                const evicted_eid: u16 = self.slot_eid[layer][v_slot];
                clearBit(&self.dynamic_mask[layer], evicted_eid);
                self.slot_eid[layer][v_slot] = eid_u16;
                self.slot_loaded_step[layer][v_slot] = step_id;
                active_slot[v_slot] = true;
                setBit(&self.dynamic_mask[layer], eid);

                out_decisions[emitted] = .{
                    .action = .evict_and_promote,
                    .slot_idx = @intCast(v_slot),
                    .expert_id = eid_u16,
                    .evicted_expert_id = evicted_eid,
                    .h2d_bytes = page_bytes,
                    .candidate_score = cand_score,
                    .victim_score = victim_score,
                };
                emitted += 1;
                bytes_used +|= page_bytes;
                self.telemetry.promotions_evict +|= 1;
                self.telemetry.h2d_bytes_planned +|= page_bytes;
            }

            return emitted;
        }
    };
}

pub const SelfTuningOffloadController = SelfTuningOffloadControllerType(
    DEFAULT_MAX_LAYERS,
    DEFAULT_MAX_EXPERTS,
    DEFAULT_MAX_DYNAMIC_SLOTS,
);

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

// ---------------------------------------------------------------------------
// Tests — SelfTuningOffloadController
// ---------------------------------------------------------------------------

test "computeRankExpertBudget auto-sizes TP=1/2/4/8 across MoE models without KFD overrun" {
    const GiB: u64 = 1024 * 1024 * 1024;
    const MiB: u64 = 1024 * 1024;

    // DSv4.1 TP=2 (EP=2, 192 experts/rank, 40 layers, 12 MiB/expert page -> 480 MiB/slot)
    // 32 GiB V620 w/ 2 GiB KFD reserve -> 37 static + 9 dynamic slots.
    const ds_tp2 = try computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 2,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
        .kv_cache_bytes = 3 * GiB,
        .globals_bytes = 1536 * MiB,
        .dense_weights_bytes = 3 * GiB,
        .prefill_scratch_bytes = 5120 * MiB,
        .decode_scratch_bytes = 512 * MiB,
        .decode_stage_reserve_slots = 16,
    });
    try std.testing.expectEqual(@as(u32, 2), ds_tp2.ep_world);
    try std.testing.expectEqual(@as(usize, 192), ds_tp2.experts_per_rank);
    try std.testing.expectEqual(@as(usize, 37), ds_tp2.static_slots_per_layer);
    try std.testing.expectEqual(@as(usize, 9), ds_tp2.dynamic_slots_per_layer);
    try std.testing.expectEqual(@as(usize, 155), ds_tp2.ram_experts_per_layer);
    try std.testing.expectEqual(@as(usize, 46), ds_tp2.effectiveDecodeSlotsPerLayer());
    try std.testing.expect(!ds_tp2.fully_resident);
    try std.testing.expect(ds_tp2.kfdSafe());

    // TP=1 pure single-GPU (all 384 experts owned by rank 0).
    const ds_tp1 = try computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 1,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
        .kv_cache_bytes = 3 * GiB,
        .globals_bytes = 1536 * MiB,
        .dense_weights_bytes = 3 * GiB,
        .prefill_scratch_bytes = 5120 * MiB,
        .decode_scratch_bytes = 512 * MiB,
    });
    try std.testing.expectEqual(@as(u32, 1), ds_tp1.ep_world);
    try std.testing.expectEqual(@as(usize, 384), ds_tp1.experts_per_rank);
    try std.testing.expectEqual(@as(usize, 37), ds_tp1.static_slots_per_layer);
    try std.testing.expect(ds_tp1.kfdSafe());

    // TP=4 (EP=4, 96 experts/rank) & TP=8 (EP=8, 48 experts/rank, fully resident).
    const ds_tp4 = try computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 4,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
        .kv_cache_bytes = 3 * GiB,
        .globals_bytes = 1536 * MiB,
        .dense_weights_bytes = 3 * GiB,
        .prefill_scratch_bytes = 5120 * MiB,
        .decode_scratch_bytes = 512 * MiB,
    });
    try std.testing.expectEqual(@as(usize, 96), ds_tp4.experts_per_rank);
    try std.testing.expect(ds_tp4.kfdSafe());

    const ds_tp8 = try computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 8,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 8 * MiB,
        .kv_cache_bytes = 3 * GiB,
        .globals_bytes = 1 * GiB,
        .dense_weights_bytes = 2 * GiB,
        .prefill_scratch_bytes = 2 * GiB,
        .decode_scratch_bytes = 256 * MiB,
    });
    try std.testing.expectEqual(@as(usize, 48), ds_tp8.experts_per_rank);
    try std.testing.expect(ds_tp8.fully_resident);
    try std.testing.expectEqual(@as(usize, 0), ds_tp8.dynamic_slots_per_layer);
    try std.testing.expectEqual(@as(u64, 0), ds_tp8.ram_pool_bytes);
    try std.testing.expectEqual(@as(u8, 0), ds_tp8.offloadPct());
    try std.testing.expect(ds_tp8.kfdSafe());

    // Non-divisible total_experts (e.g. 129 experts @ TP=2) auto-falls back to EP=1 replication.
    const mistral_fallback = try computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 2,
        .num_layers = 32,
        .total_experts = 129,
        .expert_page_bytes = 4 * MiB,
        .kv_cache_bytes = 4 * GiB,
        .dense_weights_bytes = 4 * GiB,
        .prefill_scratch_bytes = 2 * GiB,
    });
    try std.testing.expectEqual(@as(u32, 1), mistral_fallback.ep_world);
    try std.testing.expectEqual(@as(usize, 129), mistral_fallback.experts_per_rank);
    try std.testing.expect(mistral_fallback.kfdSafe());

    // Qwen4 / Muse-Glimmer-1.5 style hybrid TP=4, EP=2.
    const qwen_hybrid = try computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 4,
        .ep_world = 2,
        .num_layers = 48,
        .total_experts = 128,
        .expert_page_bytes = 4 * MiB,
        .kv_cache_bytes = 3 * GiB,
        .globals_bytes = 1 * GiB,
        .dense_weights_bytes = 2 * GiB,
        .prefill_scratch_bytes = 4 * GiB,
        .decode_scratch_bytes = 256 * MiB,
    });
    try std.testing.expectEqual(@as(u32, 2), qwen_hybrid.ep_world);
    try std.testing.expectEqual(@as(usize, 64), qwen_hybrid.experts_per_rank);
    try std.testing.expect(qwen_hybrid.kfdSafe());

    // Edge cases fail closed.
    try std.testing.expectError(error.UnsupportedTpWorld, computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 3,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
    }));
    try std.testing.expectError(error.InvalidEpWorld, computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 4,
        .ep_world = 3,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
    }));
    try std.testing.expectError(error.InvalidVramBudget, computeRankExpertBudget(.{
        .total_vram_bytes = 16 * GiB,
        .kfd_safety_reserve_bytes = 16 * GiB,
        .tp_world = 2,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
    }));
    try std.testing.expectError(error.InsufficientHostRam, computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 2,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
        .kv_cache_bytes = 3 * GiB,
        .globals_bytes = 1536 * MiB,
        .dense_weights_bytes = 3 * GiB,
        .prefill_scratch_bytes = 5120 * MiB,
        .host_ram_limit_bytes = 10 * GiB,
    }));
    try std.testing.expectError(error.InsufficientVramForMinExperts, computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 2,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
        .kv_cache_bytes = 25 * GiB,
        .dense_weights_bytes = 5 * GiB,
        .min_static_slots_per_layer = 1,
    }));
    try std.testing.expectError(error.VramBudgetOverflow, computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 2,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
        .kv_cache_bytes = std.math.maxInt(u64),
        .globals_bytes = 1,
    }));
}

test "planPhaseHandoff cleanly reclaims prefill scratch and yields on next prefill chunk" {
    const MiB: u64 = 1024 * 1024;
    const slot_bytes = 480 * MiB;
    const cap = 5280 * MiB; // 5120 prefill scratch + 160 headroom

    // 1. Cannot switch to decode while prefill banks are still busy.
    const wait_plan = planPhaseHandoff(.{
        .current_phase = .prefill,
        .has_prefill_tokens = false,
        .prefill_banks_idle = false,
        .bank_generation = 1,
        .max_dynamic_slots_per_layer = 9,
        .active_dynamic_slots_per_layer = 0,
        .required_prefill_scratch_bytes = 5120 * MiB,
        .decode_scratch_bytes = 512 * MiB,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
        .decode_stage_reserve_bytes = 192 * MiB,
    });
    try std.testing.expectEqual(OffloadPhase.prefill, wait_plan.target_phase);
    try std.testing.expect(wait_plan.must_drain_before_switch);
    try std.testing.expectEqual(@as(usize, 0), wait_plan.target_dynamic_slots_per_layer);
    try std.testing.expect(wait_plan.withinCapacity(cap));

    // 2. Idle prefill banks transition cleanly into 9 dynamic decode slots.
    const dec_plan = planPhaseHandoff(.{
        .current_phase = .prefill,
        .has_prefill_tokens = false,
        .prefill_banks_idle = true,
        .bank_generation = 1,
        .max_dynamic_slots_per_layer = 9,
        .active_dynamic_slots_per_layer = 0,
        .required_prefill_scratch_bytes = 5120 * MiB,
        .decode_scratch_bytes = 512 * MiB,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
        .decode_stage_reserve_bytes = 192 * MiB,
    });
    try std.testing.expectEqual(OffloadPhase.decode, dec_plan.target_phase);
    try std.testing.expectEqual(PhaseHandoffReason.reclaim_prefill_for_decode, dec_plan.reason);
    try std.testing.expectEqual(@as(usize, 9), dec_plan.target_dynamic_slots_per_layer);
    try std.testing.expectEqual(@as(usize, 9), dec_plan.slots_to_grant_per_layer);
    try std.testing.expect(!dec_plan.invalidate_dynamic_tags);
    try std.testing.expect(dec_plan.withinCapacity(cap));

    // 3. Incoming pure 262K prefill chunk yields all 9 slots, bumps generation, and waits for drain.
    const pf_plan = planPhaseHandoff(.{
        .current_phase = .decode,
        .has_prefill_tokens = true,
        .prefill_tokens = 2048,
        .decode_tokens = 0,
        .decode_slots_idle = false,
        .bank_generation = dec_plan.next_bank_generation,
        .max_dynamic_slots_per_layer = 9,
        .active_dynamic_slots_per_layer = 9,
        .required_prefill_scratch_bytes = 5120 * MiB,
        .decode_scratch_bytes = 512 * MiB,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
        .decode_stage_reserve_bytes = 192 * MiB,
    });
    try std.testing.expectEqual(OffloadPhase.prefill, pf_plan.target_phase);
    try std.testing.expectEqual(PhaseHandoffReason.yield_dynamic_for_prefill, pf_plan.reason);
    try std.testing.expectEqual(@as(usize, 0), pf_plan.target_dynamic_slots_per_layer);
    try std.testing.expectEqual(@as(usize, 9), pf_plan.slots_to_evict_per_layer);
    try std.testing.expect(pf_plan.invalidate_dynamic_tags);
    try std.testing.expect(pf_plan.must_drain_before_switch);
    try std.testing.expectEqual(@as(u64, 2), pf_plan.next_bank_generation);
    try std.testing.expect(pf_plan.withinCapacity(cap));

    // 4. Mixed prefill+decode with smaller chunk subtracts prefill scratch, decode scratch,
    //    AND decode miss-staging reserve before sizing retained dynamic expert slots.
    const mixed_plan = planPhaseHandoff(.{
        .current_phase = .decode,
        .has_prefill_tokens = true,
        .prefill_tokens = 512,
        .decode_tokens = 4,
        .decode_slots_idle = true,
        .bank_generation = 2,
        .max_dynamic_slots_per_layer = 9,
        .active_dynamic_slots_per_layer = 9,
        .required_prefill_scratch_bytes = 3072 * MiB,
        .decode_scratch_bytes = 512 * MiB,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
        .decode_stage_reserve_bytes = 192 * MiB,
    });
    try std.testing.expectEqual(PhaseHandoffReason.mixed_chunk_clamp, mixed_plan.reason);
    // (5280 - 3072 - 512 - 192) / 480 = 1504 / 480 = 3 slots (1440 MiB).
    // Full footprint: 3072 + 512 + 192 + 1440 = 5216 MiB <= 5280 MiB (64 MiB headroom).
    try std.testing.expectEqual(@as(usize, 3), mixed_plan.target_dynamic_slots_per_layer);
    try std.testing.expectEqual(@as(usize, 6), mixed_plan.slots_to_evict_per_layer);
    try std.testing.expectEqual(@as(u64, 3072 * MiB), mixed_plan.prefill_scratch_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 512 * MiB), mixed_plan.decode_scratch_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 192 * MiB), mixed_plan.decode_stage_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 5216 * MiB), mixed_plan.totalReservedBytes().?);
    try std.testing.expectEqual(@as(u64, 64 * MiB), mixed_plan.region_headroom_bytes);
    try std.testing.expect(mixed_plan.invalidate_dynamic_tags);
    try std.testing.expect(mixed_plan.withinCapacity(cap));

    // 4b. Exact boundary: prefill + decode + stage = 3840 MiB -> 1440 MiB = exact 3 slots.
    const mixed_exact = planPhaseHandoff(.{
        .current_phase = .decode,
        .has_prefill_tokens = true,
        .prefill_tokens = 512,
        .decode_tokens = 4,
        .decode_slots_idle = true,
        .bank_generation = 3,
        .max_dynamic_slots_per_layer = 9,
        .active_dynamic_slots_per_layer = 3,
        .required_prefill_scratch_bytes = 3136 * MiB,
        .decode_scratch_bytes = 512 * MiB,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
        .decode_stage_reserve_bytes = 192 * MiB,
    });
    try std.testing.expectEqual(@as(usize, 3), mixed_exact.target_dynamic_slots_per_layer);
    try std.testing.expectEqual(@as(u64, cap), mixed_exact.totalReservedBytes().?);
    try std.testing.expectEqual(@as(u64, 0), mixed_exact.region_headroom_bytes);
    try std.testing.expect(mixed_exact.withinCapacity(cap));

    // 4c. 1 byte over exact boundary drops to 2 slots without breaching capacity.
    const mixed_over1 = planPhaseHandoff(.{
        .current_phase = .decode,
        .has_prefill_tokens = true,
        .prefill_tokens = 512,
        .decode_tokens = 4,
        .decode_slots_idle = true,
        .bank_generation = 3,
        .max_dynamic_slots_per_layer = 9,
        .active_dynamic_slots_per_layer = 3,
        .required_prefill_scratch_bytes = 3136 * MiB + 1,
        .decode_scratch_bytes = 512 * MiB,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
        .decode_stage_reserve_bytes = 192 * MiB,
    });
    try std.testing.expectEqual(@as(usize, 2), mixed_over1.target_dynamic_slots_per_layer);
    try std.testing.expectEqual(@as(u64, 480 * MiB - 1), mixed_over1.region_headroom_bytes);
    try std.testing.expect(mixed_over1.withinCapacity(cap));

    // 4d. Mixed prefill + decode + stage exceeding 5280 MiB reports insufficient_scratch.
    const mixed_over_cap = planPhaseHandoff(.{
        .current_phase = .decode,
        .has_prefill_tokens = true,
        .prefill_tokens = 2048,
        .decode_tokens = 4,
        .decode_slots_idle = true,
        .bank_generation = 3,
        .max_dynamic_slots_per_layer = 9,
        .active_dynamic_slots_per_layer = 3,
        .required_prefill_scratch_bytes = 4800 * MiB,
        .decode_scratch_bytes = 512 * MiB,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
        .decode_stage_reserve_bytes = 192 * MiB,
    });
    try std.testing.expectEqual(PhaseHandoffReason.insufficient_scratch, mixed_over_cap.reason);
    try std.testing.expectEqual(@as(usize, 0), mixed_over_cap.target_dynamic_slots_per_layer);
    try std.testing.expect(mixed_over_cap.invalidate_dynamic_tags);
    try std.testing.expect(mixed_over_cap.withinCapacity(cap));

    // 4e. withinCapacity() rejects footprints that exceed capacity once decode scratch/stage are included.
    try std.testing.expect(!(PhaseHandoffPlan{
        .target_phase = .prefill,
        .reason = .mixed_chunk_clamp,
        .target_dynamic_slots_per_layer = 4,
        .slots_to_evict_per_layer = 5,
        .slots_to_grant_per_layer = 0,
        .invalidate_dynamic_tags = true,
        .next_bank_generation = 3,
        .must_drain_before_switch = false,
        .prefill_scratch_reserved_bytes = 3072 * MiB,
        .decode_scratch_reserved_bytes = 512 * MiB,
        .decode_stage_reserved_bytes = 192 * MiB,
        .dynamic_slots_bytes = 4 * slot_bytes, // 5696 MiB > 5280 MiB
        .region_headroom_bytes = 0,
    }).withinCapacity(cap));

    // 5. Oversized prefill request signals insufficient_scratch without overrunning capacity.
    const over_plan = planPhaseHandoff(.{
        .current_phase = .decode,
        .has_prefill_tokens = true,
        .prefill_tokens = 8192,
        .bank_generation = std.math.maxInt(u64),
        .max_dynamic_slots_per_layer = 9,
        .active_dynamic_slots_per_layer = 9,
        .required_prefill_scratch_bytes = cap + 1024,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
    });
    try std.testing.expectEqual(PhaseHandoffReason.insufficient_scratch, over_plan.reason);
    try std.testing.expectEqual(@as(u64, 1), over_plan.next_bank_generation); // wraps past 0
    try std.testing.expect(over_plan.withinCapacity(cap));

    // 6. Fully resident model returns fully_resident_noop without loaning prefill scratch.
    const full_res = planPhaseHandoff(.{
        .current_phase = .prefill,
        .has_prefill_tokens = false,
        .prefill_banks_idle = true,
        .bank_generation = 1,
        .max_dynamic_slots_per_layer = 0,
        .active_dynamic_slots_per_layer = 0,
        .required_prefill_scratch_bytes = 2048 * MiB,
        .decode_scratch_bytes = 256 * MiB,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
    });
    try std.testing.expectEqual(PhaseHandoffReason.fully_resident_noop, full_res.reason);
    try std.testing.expectEqual(@as(usize, 0), full_res.target_dynamic_slots_per_layer);
    try std.testing.expect(full_res.withinCapacity(cap));

    // 7. Zero dynamic slots with busy prefill banks still blocks switch until drained.
    const zero_dyn_busy = planPhaseHandoff(.{
        .current_phase = .prefill,
        .has_prefill_tokens = false,
        .prefill_banks_idle = false,
        .bank_generation = 1,
        .max_dynamic_slots_per_layer = 0,
        .active_dynamic_slots_per_layer = 0,
        .required_prefill_scratch_bytes = 2048 * MiB,
        .decode_scratch_bytes = 256 * MiB,
        .dynamic_region_capacity_bytes = cap,
        .bytes_per_dynamic_slot_all_layers = slot_bytes,
    });
    try std.testing.expectEqual(OffloadPhase.prefill, zero_dyn_busy.target_phase);
    try std.testing.expect(zero_dyn_busy.must_drain_before_switch);
    try std.testing.expect(zero_dyn_busy.withinCapacity(cap));

    // 8. Zero dynamic slots does NOT imply full residency: mixed batch keeps staging reserve
    //    and reports insufficient_scratch when prefill + decode + stage exceed capacity.
    const zero_dyn_mixed_over = planPhaseHandoff(.{
        .current_phase = .prefill,
        .has_prefill_tokens = true,
        .prefill_tokens = 256,
        .decode_tokens = 1,
        .prefill_banks_idle = true,
        .bank_generation = 1,
        .max_dynamic_slots_per_layer = 0,
        .active_dynamic_slots_per_layer = 0,
        .required_prefill_scratch_bytes = 8 * MiB,
        .decode_scratch_bytes = 0,
        .decode_stage_reserve_bytes = 8 * MiB,
        .dynamic_region_capacity_bytes = 8 * MiB,
        .bytes_per_dynamic_slot_all_layers = 8 * MiB,
    });
    try std.testing.expectEqual(PhaseHandoffReason.insufficient_scratch, zero_dyn_mixed_over.reason);
    try std.testing.expectEqual(@as(u64, 8 * MiB), zero_dyn_mixed_over.prefill_scratch_reserved_bytes);
    try std.testing.expect(zero_dyn_mixed_over.withinCapacity(8 * MiB));

    // Zero dynamic slots with sufficient room reserves staging explicitly (not fully_resident_noop).
    const zero_dyn_mixed_fit = planPhaseHandoff(.{
        .current_phase = .prefill,
        .has_prefill_tokens = true,
        .prefill_tokens = 256,
        .decode_tokens = 1,
        .prefill_banks_idle = true,
        .bank_generation = 1,
        .max_dynamic_slots_per_layer = 0,
        .active_dynamic_slots_per_layer = 0,
        .required_prefill_scratch_bytes = 8 * MiB,
        .decode_scratch_bytes = 2 * MiB,
        .decode_stage_reserve_bytes = 6 * MiB,
        .dynamic_region_capacity_bytes = 16 * MiB,
        .bytes_per_dynamic_slot_all_layers = 8 * MiB,
    });
    try std.testing.expectEqual(PhaseHandoffReason.steady_state, zero_dyn_mixed_fit.reason);
    try std.testing.expectEqual(@as(u64, 2 * MiB), zero_dyn_mixed_fit.decode_scratch_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 6 * MiB), zero_dyn_mixed_fit.decode_stage_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 16 * MiB), zero_dyn_mixed_fit.totalReservedBytes().?);
    try std.testing.expect(zero_dyn_mixed_fit.withinCapacity(16 * MiB));

    // 9. Pure decode reports insufficient_scratch before truncating decode scratch or staging
    //    (both dynamic and zero-dynamic branches).
    const dec_over_scratch = planPhaseHandoff(.{
        .current_phase = .decode,
        .has_prefill_tokens = false,
        .prefill_banks_idle = true,
        .bank_generation = 1,
        .max_dynamic_slots_per_layer = 2,
        .active_dynamic_slots_per_layer = 0,
        .decode_scratch_bytes = 12 * MiB,
        .decode_stage_reserve_bytes = 2 * MiB,
        .dynamic_region_capacity_bytes = 8 * MiB,
        .bytes_per_dynamic_slot_all_layers = 4 * MiB,
    });
    try std.testing.expectEqual(PhaseHandoffReason.insufficient_scratch, dec_over_scratch.reason);
    try std.testing.expect(dec_over_scratch.withinCapacity(8 * MiB));

    const dec_over_stage_zero_dyn = planPhaseHandoff(.{
        .current_phase = .decode,
        .has_prefill_tokens = false,
        .prefill_banks_idle = true,
        .bank_generation = 1,
        .max_dynamic_slots_per_layer = 0,
        .active_dynamic_slots_per_layer = 0,
        .decode_scratch_bytes = 6 * MiB,
        .decode_stage_reserve_bytes = 4 * MiB,
        .dynamic_region_capacity_bytes = 8 * MiB,
        .bytes_per_dynamic_slot_all_layers = 4 * MiB,
    });
    try std.testing.expectEqual(PhaseHandoffReason.insufficient_scratch, dec_over_stage_zero_dyn.reason);
    try std.testing.expect(dec_over_stage_zero_dyn.withinCapacity(8 * MiB));
}

test "planRamPoolLocality maps dual-socket par1-cs25 ~190 GiB TP=2 pools locally and handles overflow" {
    const GiB: u64 = 1024 * 1024 * 1024;
    var hints: [4]RamPoolPlacementHint = undefined;

    // Dual-socket par1-cs25 TP=2: rank 0 on PEX switch A / NUMA 0, rank 1 on PEX switch B / NUMA 1.
    const dual_tp2 = [_]RankTopoInput{
        .{ .tp_rank = 0, .numa_node = 0, .pcie_switch_id = 0xA000, .ram_pool_bytes = 95 * GiB, .local_node_free_bytes = 240 * GiB },
        .{ .tp_rank = 1, .numa_node = 1, .pcie_switch_id = 0xB000, .ram_pool_bytes = 95 * GiB, .local_node_free_bytes = 240 * GiB },
    };
    try std.testing.expectEqual(@as(usize, 2), try planRamPoolLocality(&dual_tp2, &hints));
    try std.testing.expectEqual(RamPoolAffinityMode.node_local, hints[0].affinity_mode);
    try std.testing.expectEqual(@as(i32, 0), hints[0].preferred_numa_node);
    try std.testing.expect(hints[0].avoids_cross_socket);
    try std.testing.expectEqual(@as(u32, 1), hints[0].ranks_sharing_switch);
    try std.testing.expectEqual(@as(u8, 100), hints[0].switch_bw_share_pct);
    try std.testing.expectEqual(RamPoolAffinityMode.node_local, hints[1].affinity_mode);
    try std.testing.expectEqual(@as(i32, 1), hints[1].preferred_numa_node);
    try std.testing.expect(hints[1].avoids_cross_socket);

    // Same switch TP=4 shares switch bandwidth; node overcommit falls back cleanly for rank 1.
    const overcommit_tp2 = [_]RankTopoInput{
        .{ .tp_rank = 0, .numa_node = 0, .pcie_switch_id = 0xA000, .ram_pool_bytes = 95 * GiB, .local_node_free_bytes = 120 * GiB },
        .{ .tp_rank = 1, .numa_node = 0, .pcie_switch_id = 0xA000, .ram_pool_bytes = 95 * GiB, .local_node_free_bytes = 120 * GiB },
        .{ .tp_rank = 2, .numa_node = -1, .pcie_root_port_id = 0xA000, .ram_pool_bytes = 48 * GiB },
    };
    try std.testing.expectEqual(@as(usize, 3), try planRamPoolLocality(&overcommit_tp2, &hints));
    // First rank fits locally on node 0; second overflows 120 GiB -> interleaved fallback.
    try std.testing.expectEqual(RamPoolAffinityMode.uma_or_single_socket, hints[0].affinity_mode);
    try std.testing.expectEqual(@as(i32, 0), hints[0].preferred_numa_node);
    try std.testing.expectEqual(RamPoolAffinityMode.interleaved_fallback, hints[1].affinity_mode);
    try std.testing.expect(!hints[1].avoids_cross_socket);
    // ranks 0 & 1 share switch_id=0xA000; rank 2 uses root_port_id=0xA000 (distinct namespace!).
    try std.testing.expectEqual(@as(u32, 2), hints[0].ranks_sharing_switch);
    try std.testing.expectEqual(@as(u8, 50), hints[0].switch_bw_share_pct);
    try std.testing.expectEqual(@as(u32, 1), hints[2].ranks_sharing_switch);
    try std.testing.expectEqual(SwitchDomainTag.switch_id, hints[0].switch_domain_tag);
    try std.testing.expectEqual(SwitchDomainTag.root_port, hints[2].switch_domain_tag);
    try std.testing.expectEqual(@as(u64, 0xA000), hints[0].switch_domain_id);
    try std.testing.expectEqual(@as(u64, 0xA000), hints[2].switch_domain_id);
    try std.testing.expect(!hints[0].switchDomainKey().eql(hints[2].switchDomainKey()));
    try std.testing.expect(hints[0].switchDomainKey().eql(hints[1].switchDomainKey()));
    try std.testing.expectEqual(RamPoolAffinityMode.interleaved_fallback, hints[2].affinity_mode);

    try std.testing.expectError(error.OutputBufferTooSmall, planRamPoolLocality(&dual_tp2, hints[0..1]));
}

test "SelfTuningOffloadController DSv4.1 TP=2 192-expert Zipf phase-shift simulation" {
    const GiB: u64 = 1024 * 1024 * 1024;
    const MiB: u64 = 1024 * 1024;

    // Exact 40-layer DSv4.1 TP=2 geometry (192 experts/rank, 37 static + 9 dynamic slots
    // on 32 GiB V620 with 2 GiB hard KFD reserve).
    const SimCtrl = SelfTuningOffloadControllerType(40, 192, 16);
    const budget = try computeRankExpertBudget(.{
        .total_vram_bytes = 32 * GiB,
        .kfd_safety_reserve_bytes = 2 * GiB,
        .tp_world = 2,
        .num_layers = 40,
        .total_experts = 384,
        .expert_page_bytes = 12 * MiB,
        .kv_cache_bytes = 3 * GiB,
        .globals_bytes = 1536 * MiB,
        .dense_weights_bytes = 3 * GiB,
        .prefill_scratch_bytes = 5120 * MiB,
        .decode_scratch_bytes = 512 * MiB,
        .decode_stage_reserve_slots = 16,
    });
    try std.testing.expectEqual(@as(usize, 37), budget.static_slots_per_layer);
    try std.testing.expectEqual(@as(usize, 9), budget.dynamic_slots_per_layer);
    try std.testing.expect(budget.kfdSafe());

    const ctrl = try std.testing.allocator.create(SimCtrl);
    defer std.testing.allocator.destroy(ctrl);
    try ctrl.initInPlace(.{
        .ewma_decay_q16 = DEFAULT_EWMA_DECAY_Q16,
        .recency_bonus = EWMA_UNIT / 2,
        .recency_horizon_steps = 8,
        .min_cold_hits = 2,
        .max_hit_age_steps = 32,
        .min_residency_steps = 8,
        .promote_margin = EWMA_UNIT / 2,
    }, budget);

    // Experts 0..36 are permanently resident (static).
    for (0..40) |l| {
        for (0..37) |e| ctrl.setStaticExpert(l, e, true);
    }

    var decisions: [16]PromotionDecision = undefined;

    // Phase 1: 262K prefill (no dynamic slots granted; EWMA still warms up).
    try std.testing.expectEqual(OffloadPhase.prefill, ctrl.phase);
    const prefill_blocked = ctrl.evaluateDecodeStep(0, 1, &.{ 0, 1, 37, 38, 39 }, .{}, &decisions);
    try std.testing.expectEqual(@as(usize, 0), prefill_blocked);
    try std.testing.expectEqual(@as(u64, 3), ctrl.snapshotTelemetry().blocked_prefill_phase);

    // Phase 2: Transition to 512-token decode (reclaim prefill scratch -> 9 dynamic slots).
    const to_decode = ctrl.planPhaseHandoffFromState(false, 0, 1, true, true);
    try std.testing.expectEqual(OffloadPhase.decode, to_decode.target_phase);
    try std.testing.expectEqual(@as(usize, 9), to_decode.target_dynamic_slots_per_layer);
    try std.testing.expect(to_decode.withinCapacity(budget.dynamicRegionCapacityBytes()));
    ctrl.applyPhaseHandoff(to_decode);

    // Skewed Zipf-like workload:
    //   - Hot cold-tier experts: 40..48 (9 experts, routed constantly)
    //   - Rotating one-off noise experts: 100..191 (never repeat within hysteresis window)
    var step: u32 = 2;
    while (step < 514) : (step += 1) {
        // Every step routes 2 static + 4 hot cold-tier + 2 one-off noise experts.
        const h0: u32 = 40 + (step % 9);
        const h1: u32 = 40 + ((step + 1) % 9);
        const h2: u32 = 40 + ((step + 2) % 9);
        const h3: u32 = 40 + ((step + 3) % 9);
        const noise: u32 = 100 + (step % 92);
        const routed = [_]u32{ 0, 5, h0, h1, h2, h3, noise, noise }; // includes dup

        // Pacing budget: max 2 promotions and 24 MiB H2D per step (2 * 12 MiB pages).
        const n = ctrl.evaluateDecodeStep(0, step, &routed, .{
            .max_promotions = 2,
            .max_h2d_bytes = 24 * MiB,
        }, &decisions);
        try std.testing.expect(n <= 2);
        for (decisions[0..n]) |d| {
            try std.testing.expectEqual(@as(u64, 12 * MiB), d.h2d_bytes);
        }
        // Static and dynamic masks remain strictly disjoint; zero KFD budget overrun.
        for (0..37) |e| try std.testing.expect(!ctrl.isDynamic(0, e));
        const live_dyn_bytes = @as(u64, ctrl.dynamicSlotCount(0)) * budget.bytesPerDynamicSlotAllLayers();
        try std.testing.expect(
            budget.decode_reserved_bytes + budget.static_vram_bytes +
                budget.decode_stage_reserve_bytes + live_dyn_bytes <= budget.usable_vram_bytes,
        );
    }

    const t_dec = ctrl.snapshotTelemetry();
    // All 9 free slots filled cleanly; at most the transient startup noise tenant(s)
    // get replaced by the real hot working set 40..48, with zero ongoing thrashing.
    try std.testing.expectEqual(@as(usize, 9), ctrl.dynamicSlotCount(0));
    try std.testing.expectEqual(@as(u64, 9), t_dec.fills_free);
    try std.testing.expect(t_dec.promotions_evict <= 2);
    for (40..49) |e| try std.testing.expect(ctrl.isDynamic(0, e));
    try std.testing.expect(t_dec.blocked_hysteresis > 400);
    // Nearly all hot cold-tier requests hit in dynamic VRAM after warmup.
    try std.testing.expect(t_dec.dynamicHitRateAmongCold() > 0.75);

    // Phase 3: New 262K prefill chunk reclaims dynamic slots and bumps generation,
    // while retaining static residency AND learned EWMA heat!
    const hot_before = ctrl.effectiveHotness(0, 40, step);
    const to_prefill = ctrl.planPhaseHandoffFromState(true, 2048, 0, true, true);
    try std.testing.expectEqual(OffloadPhase.prefill, to_prefill.target_phase);
    try std.testing.expectEqual(@as(usize, 0), to_prefill.target_dynamic_slots_per_layer);
    try std.testing.expect(to_prefill.invalidate_dynamic_tags);
    try std.testing.expect(to_prefill.withinCapacity(budget.dynamicRegionCapacityBytes()));
    ctrl.applyPhaseHandoff(to_prefill);

    try std.testing.expectEqual(@as(usize, 0), ctrl.dynamicSlotCount(0));
    try std.testing.expect(ctrl.isStatic(0, 0));
    try std.testing.expectEqual(hot_before, ctrl.effectiveHotness(0, 40, step));
    try std.testing.expectEqual(@as(u64, 1), ctrl.snapshotTelemetry().phase_invalidations);

    // Phase 4: Back to decode with zero-budget PCIe wait blocks promotions cleanly.
    const to_decode2 = ctrl.planPhaseHandoffFromState(false, 0, 1, true, true);
    ctrl.applyPhaseHandoff(to_decode2);
    const throttled = ctrl.evaluateDecodeStep(0, step + 1, &.{ 40, 41 }, .{ .max_h2d_bytes = 0 }, &decisions);
    try std.testing.expectEqual(@as(usize, 0), throttled);
    try std.testing.expect(ctrl.snapshotTelemetry().blocked_pcie_budget >= 2);
}

test "SelfTuningOffloadController enforces active-step pinning, min_residency_steps, and promote_margin" {
    const MiB: u64 = 1024 * 1024;
    const Ctrl = SelfTuningOffloadControllerType(2, 64, 4);
    const budget = RankExpertBudget{
        .tp_world = 2,
        .ep_world = 2,
        .num_layers = 2,
        .experts_per_rank = 64,
        .expert_page_bytes = 4 * MiB,
        .usable_vram_bytes = 1024 * MiB,
        .fixed_non_expert_bytes = 128 * MiB,
        .prefill_reserved_bytes = 384 * MiB,
        .decode_reserved_bytes = 192 * MiB,
        .reclaimable_prefill_bytes = 192 * MiB,
        .decode_stage_reserve_bytes = 16 * MiB,
        .static_slots_per_layer = 2,
        .static_vram_bytes = 16 * MiB,
        .dynamic_slots_per_layer = 2,
        .dynamic_vram_bytes = 16 * MiB,
        .ram_experts_per_layer = 62,
        .ram_pool_bytes = 496 * MiB,
        .prefill_headroom_bytes = 624 * MiB,
        .decode_headroom_bytes = 784 * MiB,
        .fully_resident = false,
    };
    try std.testing.expect(budget.kfdSafe());

    var ctrl: Ctrl = undefined;
    try ctrl.initInPlace(.{
        .min_cold_hits = 2,
        .min_residency_steps = 5,
        .promote_margin = EWMA_UNIT,
    }, budget);
    ctrl.applyPhaseHandoff(ctrl.planPhaseHandoffFromState(false, 0, 1, true, true));

    var out: [4]PromotionDecision = undefined;

    // Fill the 2 dynamic slots at step 1 with experts 10 and 11.
    try std.testing.expectEqual(@as(usize, 2), ctrl.evaluateDecodeStep(0, 1, &.{ 10, 11 }, .{}, &out));
    try std.testing.expect(ctrl.isDynamic(0, 10));
    try std.testing.expect(ctrl.isDynamic(0, 11));

    // Step 2: both slots blocked by min_residency_steps (age 1 < 5).
    try std.testing.expectEqual(@as(usize, 0), ctrl.evaluateDecodeStep(0, 2, &.{20}, .{}, &out));
    try std.testing.expectEqual(@as(u64, 1), ctrl.snapshotTelemetry().blocked_min_residency);

    // Step 10: expert 10 is active in this step (pinned); expert 11 is stale victim.
    // Cold expert 20 miss #1 -> blocked by ColdHitTable hysteresis.
    try std.testing.expectEqual(@as(usize, 0), ctrl.evaluateDecodeStep(0, 10, &.{ 10, 20 }, .{}, &out));
    try std.testing.expectEqual(@as(u64, 1), ctrl.snapshotTelemetry().blocked_hysteresis);

    // Step 11: expert 20 miss #2 reaches min_cold_hits and exceeds stale 11 by >= promote_margin.
    const ev = ctrl.evaluateDecodeStep(0, 11, &.{ 10, 20 }, .{}, &out);
    try std.testing.expectEqual(@as(usize, 1), ev);
    try std.testing.expectEqual(PromotionAction.evict_and_promote, out[0].action);
    try std.testing.expectEqual(@as(u32, 20), out[0].expert_id);
    try std.testing.expectEqual(@as(u32, 11), out[0].evicted_expert_id);
    try std.testing.expect(ctrl.isDynamic(0, 10));
    try std.testing.expect(ctrl.isDynamic(0, 20));
    try std.testing.expect(!ctrl.isDynamic(0, 11));

    // Confirm promote_margin blocks replacement when victim is still hotter.
    var margin_ctrl: Ctrl = undefined;
    try margin_ctrl.initInPlace(.{
        .min_cold_hits = 1,
        .min_residency_steps = 1,
        .promote_margin = EWMA_UNIT * 4,
    }, budget);
    margin_ctrl.applyPhaseHandoff(margin_ctrl.planPhaseHandoffFromState(false, 0, 1, true, true));
    try std.testing.expectEqual(@as(usize, 2), margin_ctrl.evaluateDecodeStep(0, 1, &.{ 10, 11 }, .{}, &out));
    try std.testing.expectEqual(@as(usize, 0), margin_ctrl.evaluateDecodeStep(0, 2, &.{ 10, 11 }, .{}, &out));
    // Step 4: expert 20 passes hysteresis (min_cold_hits=1), but cannot beat victim by 4*EWMA_UNIT.
    try std.testing.expectEqual(@as(usize, 0), margin_ctrl.evaluateDecodeStep(0, 4, &.{ 10, 20 }, .{}, &out));
    try std.testing.expectEqual(@as(u64, 1), margin_ctrl.snapshotTelemetry().blocked_margin);
    try std.testing.expect(margin_ctrl.isDynamic(0, 11));
    try std.testing.expect(!margin_ctrl.isDynamic(0, 20));

    // Confirm mixed-batch handoff allows promotions into its safely granted dynamic slots,
    // while pure prefill remains blocked.
    var mixed_ctrl: Ctrl = undefined;
    try mixed_ctrl.initInPlace(.{
        .min_cold_hits = 1,
        .min_residency_steps = 1,
    }, budget);
    const mixed_handoff = mixed_ctrl.planPhaseHandoffFromState(true, 512, 1, true, true);
    try std.testing.expectEqual(OffloadPhase.prefill, mixed_handoff.target_phase);
    try std.testing.expect(mixed_handoff.target_dynamic_slots_per_layer > 0);
    mixed_ctrl.applyPhaseHandoff(mixed_handoff);
    try std.testing.expectEqual(@as(usize, 1), mixed_ctrl.evaluateDecodeStep(0, 1, &.{12}, .{}, &out));
    try std.testing.expect(mixed_ctrl.isDynamic(0, 12));

    const pure_pf = mixed_ctrl.planPhaseHandoffFromState(true, 512, 0, true, true);
    mixed_ctrl.applyPhaseHandoff(pure_pf);
    try std.testing.expectEqual(@as(usize, 0), mixed_ctrl.evaluateDecodeStep(0, 2, &.{13}, .{}, &out));
    try std.testing.expectEqual(@as(u64, 1), mixed_ctrl.snapshotTelemetry().blocked_prefill_phase);

    // Confirm applyDecayQ16 boundary stability.
    try std.testing.expectEqual(@as(u32, 0), applyDecayQ16(1024, 1000, DEFAULT_EWMA_DECAY_Q16));
    try std.testing.expectEqual(@as(u32, 1024), applyDecayQ16(1024, 0, DEFAULT_EWMA_DECAY_Q16));
    try std.testing.expectEqual(@as(u32, 1024), applyDecayQ16(1024, 50, 65536));
}

// ---------------------------------------------------------------------------
// Wave F-INT: Unified Offload Coordinator (#510 + F1 + F2 + F3 + F4 signals)
// ---------------------------------------------------------------------------

/// Shared numeric tags matching `src/sched/pcie_pacer.zig` and
/// `src/mem/vram_arbiter.zig` `WorkloadPhase` verbatim.
pub const TRANSPORT_PHASE_DECODE_KV_URGENT: u8 = 0;
pub const TRANSPORT_PHASE_DECODE_MOE_URGENT: u8 = 1;
pub const TRANSPORT_PHASE_PREFILL_BALANCED: u8 = 2;

/// Maps `#510`'s `OffloadPhase` to Wave F2's `adaptive_precision_cache.PhaseMode`.
pub inline fn phaseModeFromOffload(phase: OffloadPhase) adaptive_precision_cache.PhaseMode {
    return switch (phase) {
        .prefill => .prefill,
        .decode => .decode,
    };
}

/// Resolves the unified Wave F3 `WorkloadPhase` numeric tag (`0/1/2`) from
/// offload phase, Wave F4 KV pressure (`cacheless`), and MoE cold-miss urgency.
pub inline fn resolveTransportPhaseTag(
    phase: OffloadPhase,
    kv_cacheless_active: bool,
    moe_miss_urgent: bool,
) u8 {
    if (phase == .prefill) return TRANSPORT_PHASE_PREFILL_BALANCED;
    if (kv_cacheless_active) return TRANSPORT_PHASE_DECODE_KV_URGENT;
    if (moe_miss_urgent) return TRANSPORT_PHASE_DECODE_MOE_URGENT;
    return TRANSPORT_PHASE_PREFILL_BALANCED;
}

/// Computes the effective `numa_pool.AllocOpts` for a `#510` `RamPoolPlacementHint`.
/// When `preferred_numa_node` is unset and `affinity_mode == .interleaved_fallback`
/// with a zero `interleave_nodemask`, populates an all-nodes mask so `numa_pool`
/// plans `.interleave_all` rather than silently downgrading to `.none`.
pub fn resolveRamPoolAllocOpts(hint: RamPoolPlacementHint, opts: numa_pool.AllocOpts) numa_pool.AllocOpts {
    var eff_opts = opts;
    const has_preferred = hint.preferred_numa_node >= 0 and hint.preferred_numa_node < numa_pool.MAX_NUMA_NODES;
    if (!has_preferred and hint.affinity_mode == .interleaved_fallback and eff_opts.interleave_nodemask == 0) {
        eff_opts.interleave_nodemask = if (eff_opts.max_nodes >= 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(@max(eff_opts.max_nodes, 1))) - 1;
    }
    return eff_opts;
}

/// Allocates a host-RAM expert slab honoring a `#510` `RamPoolPlacementHint`
/// via Wave F3's `numa_pool` allocator (gracefully falling back to portable
/// page-aligned memory on non-NUMA / macOS hosts).
pub fn allocRamPoolForHint(
    allocator: std.mem.Allocator,
    hint: RamPoolPlacementHint,
    bytes: usize,
    opts: numa_pool.AllocOpts,
) numa_pool.Error!numa_pool.NumaSlab {
    const preferred_node: ?u16 = if (hint.preferred_numa_node >= 0 and hint.preferred_numa_node < numa_pool.MAX_NUMA_NODES)
        @intCast(hint.preferred_numa_node)
    else
        null;
    const fallback_interleave = (hint.affinity_mode == .interleaved_fallback) or (preferred_node != null);
    const eff_opts = resolveRamPoolAllocOpts(hint, opts);
    return numa_pool.allocWithOpts(allocator, preferred_node, fallback_interleave, bytes, eff_opts);
}

pub const WaveFStepInput = struct {
    layer: usize,
    step_id: u32,
    routed_experts: []const u32,
    /// Optional normalized router gate weights aligned with `routed_experts`.
    gate_weights_norm: []const f32 = &.{},
    /// Bit-plane payload layout for Wave F2 adaptive precision accounting.
    layout: adaptive_precision_cache.PlaneLayout = adaptive_precision_cache.PlaneLayout.initUniform(1, 1),
    /// Per-step PCIe promotion pacing compatible with `sched/pcie_pacer.zig`.
    pacing: StepPacing = .{},
    /// True during speculative draft verification (uses BitNest base alias).
    is_draft_step: bool = false,
    /// Optional Wave F4 KV cache residency telemetry (`usable_vram_bytes == 0` disables check).
    kv_used_bytes: u64 = 0,
    usable_vram_bytes: u64 = 0,
    /// KFD eviction delta guard (`!= 0` forces immediate depth clamp and promotion pause).
    kfd_evicted_ms_delta: u64 = 0,
    /// Optional per-route host-RAM residency flags aligned with `routed_experts`.
    /// When `null`, misses are conservatively treated as NOT host-resident so
    /// disk-backed experts are never routed to CPU workers without a host copy.
    host_resident_mask: ?[]const bool = null,
    /// Optional per-route CPU cold-eval eligibility flags aligned with `routed_experts`.
    /// When `null`, defaults to `host_resident_mask` (false if unattested).
    cpu_eligible_mask: ?[]const bool = null,
    /// When true, queues non-resident cold experts onto `cold_deque` for CPU/GPU stealing.
    enqueue_cold_deque: bool = true,
};

pub const WaveFColdDispatch = struct {
    expert_id: u32,
    precision: adaptive_precision_cache.PrecisionDecision,
    enqueued_in_deque: bool = false,
};

pub const WaveFStepSummary = struct {
    offload_phase: OffloadPhase = .decode,
    transport_phase_tag: u8 = TRANSPORT_PHASE_PREFILL_BALANCED,
    cacheless_kv_mode: bool = false,
    budget_max_depth: adaptive_precision_cache.PlaneDepth = .base_r4,
    emergency_shed: bool = false,
    promotions_planned: usize = 0,
    cold_dispatches: usize = 0,
    resident_hits: usize = 0,
    bytes_saved: u64 = 0,
};

/// Zero-allocation, zero-env-var coordinator binding `#510`
/// (`SelfTuningOffloadController`), Wave F1 (`HybridExpertDeque`), Wave F2
/// (`PrecisionDowngradePolicy`, `MissRateBudgetController`, `BevyRunaheadScheduler`),
/// and Wave F3/F4 phase & KV pressure signals.
pub fn WaveFOffloadCoordinatorType(
    comptime max_layers: usize,
    comptime max_experts: usize,
    comptime max_dynamic_slots: usize,
    comptime max_requests: usize,
) type {
    const mask_words = (max_experts + 63) / 64;

    return struct {
        const Self = @This();
        pub const Controller = SelfTuningOffloadControllerType(max_layers, max_experts, max_dynamic_slots);
        pub const Runahead = cache_aware_router.BevyRunaheadSchedulerType(max_requests);

        ctrl: Controller = undefined,
        precision: adaptive_precision_cache.PrecisionDowngradePolicy = .{},
        budget_ctrl: adaptive_precision_cache.MissRateBudgetController = undefined,
        runahead: Runahead = Runahead.init(1),
        cold_deque: hybrid_deque.DefaultHybridDeque = hybrid_deque.DefaultHybridDeque.init(true),
        current_transport_phase_tag: u8 = TRANSPORT_PHASE_PREFILL_BALANCED,
        cacheless_kv_active: bool = false,

        pub fn initInPlace(
            self: *Self,
            tune_cfg: SelfTuneConfig,
            budget: RankExpertBudget,
            precision_cfg: adaptive_precision_cache.PrecisionDowngradeConfig,
            miss_cfg: adaptive_precision_cache.MissRateBudgetConfig,
        ) (OffloadBudgetError || adaptive_precision_cache.MissRateBudgetController.Error)!void {
            if (@backingInt(precision_cfg.min_depth) > @backingInt(miss_cfg.min_depth)) {
                return error.InvalidDepthBounds;
            }
            try self.ctrl.initInPlace(tune_cfg, budget);
            self.precision = adaptive_precision_cache.PrecisionDowngradePolicy.init(precision_cfg);
            self.budget_ctrl = try adaptive_precision_cache.MissRateBudgetController.init(miss_cfg);
            self.runahead = Runahead.init(1);
            self.cold_deque = hybrid_deque.DefaultHybridDeque.init(true);
            self.budget_ctrl.setPhase(phaseModeFromOffload(self.ctrl.phase));
            self.current_transport_phase_tag = TRANSPORT_PHASE_PREFILL_BALANCED;
            self.cacheless_kv_active = false;
        }

        pub fn drainColdDeque(self: *Self) bool {
            return self.cold_deque.resetIfIdle();
        }

        /// Coordinates prefill <-> decode <-> mixed handoff across `#510`, Wave F2
        /// budget phase, Wave F1 deque cleanup, and Wave F3 transport phase tag.
        /// Defers committing when `plan.must_drain_before_switch` is true so callers
        /// can drain in-flight decode slots and retry without losing the requirement.
        pub fn handoffPhase(
            self: *Self,
            has_prefill_tokens: bool,
            prefill_tokens: u32,
            decode_tokens: u32,
            prefill_banks_idle: bool,
            decode_slots_idle: bool,
            kv_used_bytes: u64,
            usable_vram_bytes: u64,
        ) PhaseHandoffPlan {
            var plan = self.ctrl.planPhaseHandoffFromState(
                has_prefill_tokens,
                prefill_tokens,
                decode_tokens,
                prefill_banks_idle,
                decode_slots_idle,
            );
            const phase_or_gen_changed = (plan.target_phase != self.ctrl.phase) or
                plan.invalidate_dynamic_tags or
                (plan.next_bank_generation != self.ctrl.bank_generation);
            if (plan.must_drain_before_switch) {
                return plan;
            }
            if (phase_or_gen_changed and !self.drainColdDeque()) {
                plan.must_drain_before_switch = true;
                return plan;
            }
            self.ctrl.applyPhaseHandoff(plan);
            self.budget_ctrl.setPhase(phaseModeFromOffload(plan.target_phase));
            self.cacheless_kv_active = (usable_vram_bytes > 0) and
                cache_aware_router.shouldEnableCachelessMode(kv_used_bytes, usable_vram_bytes);
            self.current_transport_phase_tag = resolveTransportPhaseTag(
                plan.target_phase,
                self.cacheless_kv_active,
                false,
            );
            return plan;
        }

        /// Evaluates one routed layer step with zero heap allocation.
        pub fn evaluateStep(
            self: *Self,
            input: WaveFStepInput,
            out_promotions: []PromotionDecision,
            out_cold: []WaveFColdDispatch,
        ) WaveFStepSummary {
            if (input.layer >= self.ctrl.budget.num_layers) {
                return .{
                    .offload_phase = self.ctrl.phase,
                    .transport_phase_tag = self.current_transport_phase_tag,
                    .cacheless_kv_mode = self.cacheless_kv_active,
                    .budget_max_depth = self.budget_ctrl.current_max_depth,
                };
            }

            const directive = self.budget_ctrl.updateBudget(input.step_id, input.kfd_evicted_ms_delta);
            const cacheless = (input.usable_vram_bytes > 0) and
                cache_aware_router.shouldEnableCachelessMode(input.kv_used_bytes, input.usable_vram_bytes);
            self.cacheless_kv_active = cacheless;

            // Under KV cacheless pressure or KFD eviction recovery, freeze dynamic promotions
            // and clamp the effective precision-depth ceiling to `min_depth`.
            var eff_pacing = input.pacing;
            const clamp_depth = cacheless or directive.emergency_shed;
            if (clamp_depth) {
                eff_pacing.max_promotions = 0;
            }
            const eff_max_depth: adaptive_precision_cache.PlaneDepth = if (clamp_depth)
                self.budget_ctrl.cfg.min_depth
            else
                directive.max_depth;

            // Snapshot VRAM residency BEFORE promotions so promoted misses still record
            // as critical-path misses in `budget_ctrl` and `resident_hits`.
            var pre_resident_mask: [mask_words]u64 = @splat(0);
            for (input.routed_experts) |eid_u32| {
                const eid: usize = @intCast(eid_u32);
                if (eid >= self.ctrl.budget.experts_per_rank) continue;
                if (self.ctrl.isResident(input.layer, eid)) {
                    setBit(&pre_resident_mask, eid);
                }
            }

            const promoted_n = self.ctrl.evaluateDecodeStep(
                input.layer,
                input.step_id,
                input.routed_experts,
                eff_pacing,
                out_promotions,
            );

            // Preserve emergency/cacheless ceilings even if `precision.cfg.min_depth` was
            // mutated higher than `eff_max_depth` after initialization.
            var clamped_policy: adaptive_precision_cache.PrecisionDowngradePolicy = self.precision;
            if (clamp_depth and @backingInt(clamped_policy.cfg.min_depth) > @backingInt(eff_max_depth)) {
                clamped_policy.cfg.min_depth = eff_max_depth;
            }
            const sens = self.precision.layerSensitivity(input.layer, self.ctrl.budget.num_layers);
            var seen_mask: [mask_words]u64 = @splat(0);
            var deque_buf: [hybrid_deque.DefaultHybridDeque.capacity]hybrid_deque.ExpertWorkItem = undefined;
            var deque_n: usize = 0;
            var cold_n: usize = 0;
            var observed_cold_misses: usize = 0;
            var hits_n: usize = 0;
            var bytes_saved: u64 = 0;

            for (input.routed_experts, 0..) |eid_u32, idx| {
                const eid: usize = @intCast(eid_u32);
                if (eid >= self.ctrl.budget.experts_per_rank) continue;
                if (isBitSet(&seen_mask, eid)) continue;
                setBit(&seen_mask, eid);

                const was_resident = isBitSet(&pre_resident_mask, eid);
                self.budget_ctrl.recordAccess(was_resident);
                if (was_resident) {
                    hits_n += 1;
                    continue;
                }

                const promoted_now = self.ctrl.isResident(input.layer, eid);
                if (promoted_now) {
                    // Already promoted with a full page in this step; skip reduced-depth
                    // cold dispatch and `bytes_saved` accounting.
                    continue;
                }
                observed_cold_misses += 1;

                const gw: f32 = if (idx < input.gate_weights_norm.len) input.gate_weights_norm[idx] else 1.0;
                const decision = clamped_policy.decide(.{
                    .gate_weight_norm = gw,
                    .layer_sensitivity = sens,
                    .observed_miss_rate = self.budget_ctrl.observed_miss_rate,
                    .is_cache_miss = true,
                    .is_draft_step = input.is_draft_step,
                    .budget_max_depth = eff_max_depth,
                    .resident_depth = .none,
                    .layout = input.layout,
                });
                self.precision.telemetry = clamped_policy.telemetry;
                bytes_saved +|= decision.bytes_saved;

                const host_res: bool = if (input.host_resident_mask) |hm|
                    (if (idx < hm.len) hm[idx] else false)
                else
                    false;
                const cpu_elig: bool = if (input.cpu_eligible_mask) |cm|
                    (if (idx < cm.len) cm[idx] else false)
                else
                    host_res;

                var enqueued = false;
                if (input.enqueue_cold_deque and deque_n < deque_buf.len) {
                    deque_buf[deque_n] = .{
                        .pair_idx = @intCast(idx),
                        .orig_pid = @intCast(idx),
                        .eid = eid_u32,
                        .gate_weight = gw,
                        .vram_resident = false,
                        .host_resident = host_res,
                        .cpu_eligible = cpu_elig,
                    };
                    deque_n += 1;
                    enqueued = true;
                }

                if (cold_n < out_cold.len) {
                    out_cold[cold_n] = .{
                        .expert_id = eid_u32,
                        .precision = decision,
                        .enqueued_in_deque = enqueued,
                    };
                    cold_n += 1;
                }
            }

            if (input.enqueue_cold_deque) {
                const published = if (deque_n > 0)
                    self.cold_deque.submitBatchIfIdle(deque_buf[0..deque_n]) catch false
                else blk: {
                    _ = self.cold_deque.resetIfIdle();
                    break :blk false;
                };
                if (!published) {
                    for (out_cold[0..cold_n]) |*cd| cd.enqueued_in_deque = false;
                }
            }

            self.current_transport_phase_tag = resolveTransportPhaseTag(
                self.ctrl.phase,
                cacheless,
                observed_cold_misses > 0,
            );

            return .{
                .offload_phase = self.ctrl.phase,
                .transport_phase_tag = self.current_transport_phase_tag,
                .cacheless_kv_mode = cacheless,
                .budget_max_depth = eff_max_depth,
                .emergency_shed = directive.emergency_shed,
                .promotions_planned = promoted_n,
                .cold_dispatches = cold_n,
                .resident_hits = hits_n,
                .bytes_saved = bytes_saved,
            };
        }
    };
}

pub const WaveFOffloadCoordinator = WaveFOffloadCoordinatorType(
    DEFAULT_MAX_LAYERS,
    DEFAULT_MAX_EXPERTS,
    DEFAULT_MAX_DYNAMIC_SLOTS,
    16,
);

// ---------------------------------------------------------------------------
// Tests — Wave F-INT Coordinator
// ---------------------------------------------------------------------------

test "WaveFOffloadCoordinator cooperates across prefill -> decode -> mixed -> cacheless KV" {
    const Coord = WaveFOffloadCoordinatorType(4, 32, 4, 4);
    const MiB: u64 = 1024 * 1024;
    const budget = RankExpertBudget{
        .tp_world = 1,
        .ep_world = 1,
        .num_layers = 4,
        .experts_per_rank = 32,
        .expert_page_bytes = 1 * MiB,
        .usable_vram_bytes = 256 * MiB,
        .fixed_non_expert_bytes = 8 * MiB,
        .prefill_reserved_bytes = 24 * MiB,
        .decode_reserved_bytes = 12 * MiB,
        .reclaimable_prefill_bytes = 12 * MiB,
        .decode_stage_reserve_bytes = 4 * MiB,
        .static_slots_per_layer = 4,
        .static_vram_bytes = 16 * MiB,
        .dynamic_slots_per_layer = 4,
        .dynamic_vram_bytes = 16 * MiB,
        .ram_experts_per_layer = 28,
        .ram_pool_bytes = 112 * MiB,
        .prefill_headroom_bytes = 216 * MiB,
        .decode_headroom_bytes = 208 * MiB,
        .fully_resident = false,
    };
    try std.testing.expect(budget.kfdSafe());
    try std.testing.expect(budget.dynamic_slots_per_layer > 0);

    var coord: Coord = undefined;
    try coord.initInPlace(
        .{ .min_cold_hits = 1, .min_residency_steps = 1 },
        budget,
        .{},
        .{
            .total_vram_bytes = 256 * MiB,
            .safety_reserve_bytes = 16 * MiB,
        },
    );
    coord.ctrl.setStaticExpert(0, 0, true);
    coord.ctrl.setStaticExpert(0, 1, true);

    var promos: [8]PromotionDecision = undefined;
    var colds: [8]WaveFColdDispatch = undefined;
    const layout = adaptive_precision_cache.PlaneLayout.initUniform(4096, 1024);

    // 1. Pure prefill -> balanced transport phase, dynamic promotions blocked.
    const pf_plan = coord.handoffPhase(true, 1024, 0, true, true, 16 * 1024 * 1024, 240 * 1024 * 1024);
    try std.testing.expectEqual(OffloadPhase.prefill, pf_plan.target_phase);
    try std.testing.expectEqual(TRANSPORT_PHASE_PREFILL_BALANCED, coord.current_transport_phase_tag);

    const pf_sum = coord.evaluateStep(.{
        .layer = 0,
        .step_id = 1,
        .routed_experts = &.{ 0, 5 },
        .gate_weights_norm = &.{ 0.8, 0.2 },
        .layout = layout,
    }, &promos, &colds);
    try std.testing.expectEqual(@as(usize, 0), pf_sum.promotions_planned);
    try std.testing.expectEqual(@as(usize, 1), pf_sum.resident_hits);
    try std.testing.expectEqual(@as(usize, 1), pf_sum.cold_dispatches);
    try std.testing.expectEqual(@as(usize, 1), coord.cold_deque.count());
    // Without host_resident_mask, unattested miss must NOT be claimable by CPU tail.
    try std.testing.expect(coord.cold_deque.tryClaimTail() == null);

    // Steady-phase handoff preserves active cold_deque entries.
    const steady_pf = coord.handoffPhase(true, 1024, 0, true, true, 16 * 1024 * 1024, 240 * 1024 * 1024);
    try std.testing.expectEqual(OffloadPhase.prefill, steady_pf.target_phase);
    try std.testing.expectEqual(@as(usize, 1), coord.cold_deque.count());

    // Claimed in-flight slot must prevent evaluateStep from resetting/overwriting cold_deque.
    const claimed = coord.cold_deque.tryClaimHead().?;
    try std.testing.expect(coord.cold_deque.hasInFlight());
    _ = coord.evaluateStep(.{
        .layer = 0,
        .step_id = 1,
        .routed_experts = &.{ 0, 9 },
        .layout = layout,
    }, &promos, &colds);
    try std.testing.expect(!colds[0].enqueued_in_deque);
    try std.testing.expectEqual(@as(usize, 1), coord.cold_deque.count());
    try std.testing.expectEqual(@as(u32, 5), coord.cold_deque.items[claimed.slot_idx].eid);
    // Phase transition must defer while cold_deque has an in-flight claimed slot.
    const blocked_dec = coord.handoffPhase(false, 0, 1, true, true, 16 * 1024 * 1024, 240 * 1024 * 1024);
    try std.testing.expect(blocked_dec.must_drain_before_switch);
    try std.testing.expectEqual(OffloadPhase.prefill, coord.ctrl.phase);
    try std.testing.expectEqual(@as(usize, 1), coord.cold_deque.count());
    try std.testing.expect(coord.cold_deque.tryComplete(claimed.slot_idx, .gpu));
    try std.testing.expect(!coord.cold_deque.hasInFlight());

    // 2. Decode handoff -> reclaims prefill scratch, promotes cold expert 6.
    // Promoted miss still counts as a critical-path miss in `resident_hits` / `budget_ctrl`.
    const dec_plan = coord.handoffPhase(false, 0, 1, true, true, 16 * 1024 * 1024, 240 * 1024 * 1024);
    try std.testing.expectEqual(OffloadPhase.decode, dec_plan.target_phase);
    try std.testing.expectEqual(@as(usize, 0), coord.cold_deque.count());

    const dec_sum = coord.evaluateStep(.{
        .layer = 0,
        .step_id = 2,
        .routed_experts = &.{ 0, 6 },
        .gate_weights_norm = &.{ 0.7, 0.3 },
        .host_resident_mask = &.{ true, true },
        .layout = layout,
    }, &promos, &colds);
    try std.testing.expectEqual(@as(usize, 1), dec_sum.promotions_planned);
    try std.testing.expect(coord.ctrl.isDynamic(0, 6));
    try std.testing.expectEqual(@as(usize, 1), dec_sum.resident_hits);
    try std.testing.expectEqual(@as(usize, 0), dec_sum.cold_dispatches);
    try std.testing.expectEqual(@as(u64, 0), dec_sum.bytes_saved);
    try std.testing.expectEqual(@as(usize, 0), coord.cold_deque.count());

    // 2b. Busy-decode pure-prefill handoff defers commit until decode_slots_idle == true.
    const busy_pf = coord.handoffPhase(true, 512, 0, true, false, 16 * 1024 * 1024, 240 * 1024 * 1024);
    try std.testing.expect(busy_pf.must_drain_before_switch);
    try std.testing.expectEqual(OffloadPhase.decode, coord.ctrl.phase);
    try std.testing.expect(coord.ctrl.isDynamic(0, 6));
    const busy_pf_retry = coord.handoffPhase(true, 512, 0, true, false, 16 * 1024 * 1024, 240 * 1024 * 1024);
    try std.testing.expect(busy_pf_retry.must_drain_before_switch);

    // 3. Mixed prefill+decode -> retains safe subset of dynamic slots.
    const mix_plan = coord.handoffPhase(true, 256, 1, true, true, 16 * 1024 * 1024, 240 * 1024 * 1024);
    try std.testing.expectEqual(OffloadPhase.prefill, mix_plan.target_phase);
    try std.testing.expect(mix_plan.target_dynamic_slots_per_layer > 0);

    // 4. Decode under >=85% KV pressure -> cacheless mode freezes promotions,
    // clamps precision depth ceiling, sets KV urgent even when `out_cold` is empty.
    _ = coord.handoffPhase(false, 0, 1, true, true, 210 * 1024 * 1024, 240 * 1024 * 1024);
    coord.budget_ctrl.current_max_depth = .base_r4;
    const kv_sum = coord.evaluateStep(.{
        .layer = 0,
        .step_id = 4,
        .routed_experts = &.{ 0, 7 },
        .gate_weights_norm = &.{ 0.6, 0.4 },
        .layout = layout,
        .kv_used_bytes = 210 * 1024 * 1024,
        .usable_vram_bytes = 240 * 1024 * 1024,
    }, &promos, &colds);
    try std.testing.expect(kv_sum.cacheless_kv_mode);
    try std.testing.expectEqual(@as(usize, 0), kv_sum.promotions_planned);
    try std.testing.expect(!coord.ctrl.isDynamic(0, 7));
    try std.testing.expectEqual(coord.budget_ctrl.cfg.min_depth, kv_sum.budget_max_depth);
    try std.testing.expectEqual(coord.budget_ctrl.cfg.min_depth, colds[0].precision.depth);
    try std.testing.expectEqual(TRANSPORT_PHASE_DECODE_KV_URGENT, kv_sum.transport_phase_tag);

    // 4b. Truncated `out_cold` still derives decode_moe_urgent from observed cold misses.
    var empty_cold: [0]WaveFColdDispatch = .{};
    const trunc_sum = coord.evaluateStep(.{
        .layer = 0,
        .step_id = 4,
        .routed_experts = &.{ 0, 7 },
        .pacing = .{ .max_promotions = 0 },
        .layout = layout,
        .kv_used_bytes = 16 * 1024 * 1024,
        .usable_vram_bytes = 240 * 1024 * 1024,
    }, &promos, &empty_cold);
    try std.testing.expectEqual(@as(usize, 0), trunc_sum.cold_dispatches);
    try std.testing.expectEqual(TRANSPORT_PHASE_DECODE_MOE_URGENT, trunc_sum.transport_phase_tag);

    // 5. KFD eviction guard triggers immediate emergency shed (even if precision min_depth mutated higher).
    coord.precision.cfg.min_depth = .base_r2;
    const shed_sum = coord.evaluateStep(.{
        .layer = 0,
        .step_id = 5,
        .routed_experts = &.{ 0, 8 },
        .layout = layout,
        .kfd_evicted_ms_delta = 3,
    }, &promos, &colds);
    try std.testing.expect(shed_sum.emergency_shed);
    try std.testing.expectEqual(@as(usize, 0), shed_sum.promotions_planned);
    try std.testing.expectEqual(coord.budget_ctrl.cfg.min_depth, shed_sum.budget_max_depth);
    try std.testing.expectEqual(coord.budget_ctrl.cfg.min_depth, colds[0].precision.depth);

    // Incompatible init precision min_depth > miss min_depth is rejected.
    var bad_coord: Coord = undefined;
    try std.testing.expectError(error.InvalidDepthBounds, bad_coord.initInPlace(
        .{},
        budget,
        .{ .min_depth = .base_r2 },
        .{
            .total_vram_bytes = 256 * MiB,
            .safety_reserve_bytes = 16 * MiB,
            .min_depth = .base,
        },
    ));
}

test "allocRamPoolForHint degrades gracefully on non-NUMA / macOS hosts" {
    var hints: [2]RamPoolPlacementHint = undefined;
    const n = try planRamPoolLocality(&.{
        .{ .tp_rank = 0, .numa_node = 0, .pcie_switch_id = 1, .ram_pool_bytes = 4096 },
        .{ .tp_rank = 1, .numa_node = -1, .pcie_switch_id = 2, .ram_pool_bytes = 4096 },
    }, &hints);
    try std.testing.expectEqual(@as(usize, 2), n);

    var slab0 = try allocRamPoolForHint(std.testing.allocator, hints[0], 4096, .{ .try_hugetlb = false });
    defer slab0.deinit();
    try std.testing.expectEqual(@as(usize, 4096), slab0.slice().len);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(slab0.ptr) % numa_pool.PAGE_4K_BYTES);

    // Interleaved fallback with no preferred node must resolve to `.interleave_all` even when nodemask was 0.
    try std.testing.expectEqual(RamPoolAffinityMode.interleaved_fallback, hints[1].affinity_mode);
    const eff_il = resolveRamPoolAllocOpts(hints[1], .{ .try_hugetlb = false });
    const il_plan = try numa_pool.planAllocation(null, true, 8192, eff_il);
    try std.testing.expectEqual(numa_pool.BindPolicy.interleave_all, il_plan.desired_policy);
    try std.testing.expect(eff_il.interleave_nodemask != 0);

    var slab1 = try allocRamPoolForHint(std.testing.allocator, hints[1], 8192, .{ .try_hugetlb = false });
    defer slab1.deinit();
    try std.testing.expectEqual(@as(usize, 8192), slab1.slice().len);
}
