//! Pure, zero-allocation cache-aware routing and MoE prefetch scheduling
//! primitives (Wave F2).
//!
//! Papers implemented:
//! - PSR (arXiv:2610.34721): deterministic Prefetch-Steered Routing conditioned
//!   solely on the logical cache schedule (zero timing nondeterminism).
//! - CommitMoE (AAAI 2026, DOI:10.1609/aaai.v40i27.39454): router-certainty
//!   Commit Gate (entropy/margin) with Output Weight Adjustment (OWA) for
//!   opt-in fallback-free predicted execution.
//! - CECAR (arXiv:2611.20119): reuse-distance and routing-margin-bounded
//!   expert substitution preventing cold-cache thrashing.
//! - Bevy (Nov 2026) & Klotski (ASPLOS 2025, arXiv:2502.06888): concurrent
//!   request runahead interleaving with lowest-layer-first + SRTF fetch order.
//! - SeqMoE (arXiv:2609.12978): Job Sequencing with Deadlines prefetch queue
//!   and probabilistic Belady eviction scoring.
//! - Specter / MoE-SpeQ (arXiv:2511.14102), LayerScope (arXiv:2509.23638),
//!   and Fate (arXiv:2502.12224): multi-step draft lookahead with
//!   shallow-layer-biased cache budgets.
//! - MoE-Gen (arXiv:2503.09716): module-based expert batch coalescing tracker.
//! - OD-MoE (arXiv:2512.03927): cacheless-mode predicate when KV fills >= 85%
//!   of usable VRAM.
//!
//! Status: standalone, unit-tested primitive composable with #510 (zero edits
//! to `src/mem/moe_prefetch_policy.zig`, `src/mem/expert_pager.zig`,
//! `build.zig`, or `src/main.zig`; zero new `HIX2_*` env vars).
const std = @import("std");

pub const MAX_TOP_K: usize = 16;
pub const CACHELESS_KV_PCT_THRESHOLD: u128 = 85;

/// Returns `true` when bit `eid` is set in a packed `u64` expert bitset.
pub inline fn isBitSet(mask: []const u64, eid: usize) bool {
    const word_idx = eid >> 6;
    if (word_idx >= mask.len) return false;
    const bit: u6 = @truncate(eid);
    return ((mask[word_idx] >> bit) & 1) != 0;
}

// ---------------------------------------------------------------------------
// 1. DeterministicPsrRouter (PSR, arXiv:2610.34721)
// ---------------------------------------------------------------------------

pub const PsrConfig = struct {
    /// Experts selected per token (clamped to `1..MAX_TOP_K`).
    top_k: usize = 8,
    /// Maximum cold experts that may be steered to logically cached experts.
    max_steered_swaps: usize = 2,
    /// Logical bonus added to experts in `logical_cache_mask` when competing
    /// against cold experts inside `max_logit_gap`.
    logical_bonus: f32 = 0.25,
    /// Hard upper bound on `(cold_logit - cached_logit)` for steering.
    max_logit_gap: f32 = 0.50,
};

pub const PsrResult = struct {
    count: usize,
    swaps_applied: usize,
    /// Deterministic FNV-1a digest over `(layer_id, step_id, logical_mask, out_experts)`.
    schedule_hash: u64,
};

/// Deterministic cache-aware router conditioned strictly on a logical cache
/// schedule bitset (never wall-clock timing or DMA completion races).
pub const DeterministicPsrRouter = struct {
    cfg: PsrConfig = .{},
    selections_total: u64 = 0,
    swaps_total: u64 = 0,

    pub fn init(cfg: PsrConfig) DeterministicPsrRouter {
        var norm = cfg;
        norm.top_k = @max(@as(usize, 1), @min(cfg.top_k, MAX_TOP_K));
        norm.logical_bonus = @max(@as(f32, 0.0), sanitizeFinite(cfg.logical_bonus, 0.0));
        norm.max_logit_gap = @max(@as(f32, 0.0), sanitizeFinite(cfg.max_logit_gap, 0.0));
        return .{ .cfg = norm };
    }

    pub fn select(
        self: *DeterministicPsrRouter,
        layer_id: u16,
        step_id: u64,
        logits: []const f32,
        logical_cache_mask: []const u64,
        out_experts: []u16,
        out_weights: []f32,
    ) PsrResult {
        const k = @min(logits.len, @min(self.cfg.top_k, @min(out_experts.len, out_weights.len)));
        if (k == 0) {
            return .{
                .count = 0,
                .swaps_applied = 0,
                .schedule_hash = hashSelection(layer_id, step_id, logical_cache_mask, &.{}),
            };
        }

        // First pick exact unsteered top-K deterministically (raw_logit desc, eid asc).
        var base_eids: [MAX_TOP_K]u16 = @splat(0);
        var base_logits: [MAX_TOP_K]f32 = @splat(-std.math.inf(f32));
        var base_len: usize = 0;

        for (logits, 0..) |raw_l, idx| {
            const l = sanitizeFinite(raw_l, -1e30);
            const eid: u16 = @intCast(idx);
            var pos = base_len;
            while (pos > 0) {
                const prev = pos - 1;
                if (!betterLogit(l, eid, base_logits[prev], base_eids[prev])) break;
                pos = prev;
            }
            if (pos >= k) continue;
            const new_len = @min(base_len + 1, k);
            var j = new_len - 1;
            while (j > pos) : (j -= 1) {
                base_logits[j] = base_logits[j - 1];
                base_eids[j] = base_eids[j - 1];
            }
            base_logits[pos] = l;
            base_eids[pos] = eid;
            base_len = new_len;
        }

        var selected_eids: [MAX_TOP_K]u16 = base_eids;
        var selected_logits: [MAX_TOP_K]f32 = base_logits;
        var swaps: usize = 0;

        // Swap lowest-logit cold selected experts for highest-logit cached
        // unselected experts within `max_logit_gap` when boosted score wins.
        if (self.cfg.max_steered_swaps > 0 and self.cfg.logical_bonus > 0.0 and logical_cache_mask.len > 0) {
            while (swaps < self.cfg.max_steered_swaps) {
                // Find weakest cold expert currently selected.
                var weak_pos: ?usize = null;
                var i = base_len;
                while (i > 0) {
                    i -= 1;
                    if (!isBitSet(logical_cache_mask, selected_eids[i])) {
                        weak_pos = i;
                        break;
                    }
                }
                const wp = weak_pos orelse break;
                const cold_logit = selected_logits[wp];

                // Find strongest logically cached expert NOT already selected.
                var best_cached_eid: ?u16 = null;
                var best_cached_logit: f32 = -std.math.inf(f32);
                for (logits, 0..) |raw_l, idx| {
                    if (!isBitSet(logical_cache_mask, idx)) continue;
                    const eid: u16 = @intCast(idx);
                    var already = false;
                    for (selected_eids[0..base_len]) |se| {
                        if (se == eid) {
                            already = true;
                            break;
                        }
                    }
                    if (already) continue;
                    const l = sanitizeFinite(raw_l, -1e30);
                    const gap = cold_logit - l;
                    if (gap > self.cfg.max_logit_gap) continue;
                    if (l + self.cfg.logical_bonus < cold_logit) continue;
                    if (best_cached_eid == null or betterLogit(l, eid, best_cached_logit, best_cached_eid.?)) {
                        best_cached_eid = eid;
                        best_cached_logit = l;
                    }
                }
                const ce = best_cached_eid orelse break;
                selected_eids[wp] = ce;
                selected_logits[wp] = best_cached_logit;
                swaps += 1;

                // Keep selected array canonically sorted for deterministic output.
                sortSelected(&selected_eids, &selected_logits, base_len);
            }
        }

        // Renormalize softmax weights over the selected experts.
        var max_l: f32 = selected_logits[0];
        for (selected_logits[1..base_len]) |l| {
            if (l > max_l) max_l = l;
        }
        var sum_exp: f64 = 0.0;
        var exps: [MAX_TOP_K]f64 = @splat(0.0);
        for (selected_logits[0..base_len], 0..) |l, idx| {
            const e = @exp(@as(f64, l - max_l));
            exps[idx] = e;
            sum_exp += e;
        }
        const inv_sum: f64 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
        for (0..base_len) |idx| {
            out_experts[idx] = selected_eids[idx];
            out_weights[idx] = @floatCast(exps[idx] * inv_sum);
        }

        self.selections_total +|= 1;
        self.swaps_total +|= swaps;

        return .{
            .count = base_len,
            .swaps_applied = swaps,
            .schedule_hash = hashSelection(layer_id, step_id, logical_cache_mask, out_experts[0..base_len]),
        };
    }
};

fn betterLogit(a_l: f32, a_e: u16, b_l: f32, b_e: u16) bool {
    if (a_l != b_l) return a_l > b_l;
    return a_e < b_e;
}

fn sortSelected(eids: *[MAX_TOP_K]u16, logits: *[MAX_TOP_K]f32, len: usize) void {
    var i: usize = 1;
    while (i < len) : (i += 1) {
        const key_e = eids[i];
        const key_l = logits[i];
        var j = i;
        while (j > 0 and betterLogit(key_l, key_e, logits[j - 1], eids[j - 1])) : (j -= 1) {
            eids[j] = eids[j - 1];
            logits[j] = logits[j - 1];
        }
        eids[j] = key_e;
        logits[j] = key_l;
    }
}

fn hashSelection(layer_id: u16, step_id: u64, mask: []const u64, experts: []const u16) u64 {
    var h: u64 = 0xcbf29ce484222325;
    const prime: u64 = 0x100000001b3;
    h ^= layer_id;
    h *%= prime;
    h ^= step_id;
    h *%= prime;
    for (mask) |word| {
        h ^= word;
        h *%= prime;
    }
    for (experts) |eid| {
        h ^= eid;
        h *%= prime;
    }
    return h;
}

// ---------------------------------------------------------------------------
// 2. CommitGate (CommitMoE, AAAI 2026, DOI:10.1609/aaai.v40i27.39454)
// ---------------------------------------------------------------------------

pub const CommitMode = enum(u8) {
    fallback_exact = 0,
    commit_predicted = 1,
};

pub const CommitGateConfig = struct {
    /// Opt-in flag; when false, always takes exact fallback.
    enabled: bool = false,
    /// Normalized Shannon entropy threshold in `[0, 1]` above which router
    /// certainty is considered low enough to commit predicted experts.
    entropy_threshold: f32 = 0.72,
    /// Top-1 vs top-2 probability margin below which router certainty is low.
    margin_threshold: f32 = 0.12,
    /// Lower/upper bounds for Output Weight Adjustment (OWA) scale factor.
    owa_floor_scale: f32 = 0.85,
    owa_ceil_scale: f32 = 1.35,
};

pub const CommitDecision = struct {
    mode: CommitMode,
    normalized_entropy: f32,
    top1_top2_margin: f32,
    low_certainty: bool,
    owa_scale: f32,
    overlap_count: usize,
};

/// CommitMoE router-certainty gate with Output Weight Adjustment (OWA).
pub const CommitGate = struct {
    cfg: CommitGateConfig = .{},
    evaluations_total: u64 = 0,
    commits_total: u64 = 0,
    fallbacks_total: u64 = 0,

    pub fn init(cfg: CommitGateConfig) CommitGate {
        var norm = cfg;
        norm.entropy_threshold = clamp01(cfg.entropy_threshold);
        norm.margin_threshold = clamp01(cfg.margin_threshold);
        if (norm.owa_floor_scale > norm.owa_ceil_scale) {
            norm.owa_floor_scale = norm.owa_ceil_scale;
        }
        return .{ .cfg = norm };
    }

    /// Returns normalized Shannon entropy in `[0, 1]` over a probability slice.
    pub fn normalizedEntropy(probs: []const f32) f32 {
        if (probs.len <= 1) return 0.0;
        var sum: f64 = 0.0;
        for (probs) |p| {
            const v = @max(@as(f64, 0.0), @as(f64, sanitizeFinite(p, 0.0)));
            sum += v;
        }
        if (sum <= 0.0) return 0.0;

        var h: f64 = 0.0;
        for (probs) |p| {
            const v = @max(@as(f64, 0.0), @as(f64, sanitizeFinite(p, 0.0))) / sum;
            if (v > 0.0) {
                h -= v * @log(v);
            }
        }
        const max_h = @log(@as(f64, @floatFromInt(probs.len)));
        if (max_h <= 0.0) return 0.0;
        return clamp01(@floatCast(h / max_h));
    }

    /// Returns `(top1_prob - top2_prob)` normalized to `[0, 1]`.
    pub fn top1Top2Margin(probs: []const f32) f32 {
        if (probs.len == 0) return 0.0;
        var sum: f64 = 0.0;
        var top1: f64 = 0.0;
        var top2: f64 = 0.0;
        for (probs) |p| {
            const v = @max(@as(f64, 0.0), @as(f64, sanitizeFinite(p, 0.0)));
            sum += v;
            if (v >= top1) {
                top2 = top1;
                top1 = v;
            } else if (v > top2) {
                top2 = v;
            }
        }
        if (sum <= 0.0) return 0.0;
        return clamp01(@floatCast((top1 - top2) / sum));
    }

    /// Evaluates whether to commit `predicted_experts` without fallback.
    /// Writes OWA-adjusted weights matching `predicted_experts` into `out_owa_weights`.
    pub fn evaluate(
        self: *CommitGate,
        router_probs: []const f32,
        predicted_experts: []const u16,
        actual_top_experts: []const u16,
        out_owa_weights: []f32,
    ) CommitDecision {
        self.evaluations_total +|= 1;
        const ent = normalizedEntropy(router_probs);
        const margin = top1Top2Margin(router_probs);
        const low_cert = (ent >= self.cfg.entropy_threshold) or (margin <= self.cfg.margin_threshold);

        var overlap: usize = 0;
        for (predicted_experts) |pe| {
            for (actual_top_experts) |ae| {
                if (pe == ae) {
                    overlap += 1;
                    break;
                }
            }
        }

        const use_commit = self.cfg.enabled and low_cert and predicted_experts.len > 0;
        var owa_scale: f32 = 1.0;

        if (use_commit) {
            self.commits_total +|= 1;
            // Compute captured mass of predicted experts and scale smoothly via OWA.
            var total_mass: f64 = 0.0;
            for (router_probs) |p| {
                total_mass += @max(@as(f64, 0.0), @as(f64, sanitizeFinite(p, 0.0)));
            }
            var captured_mass: f64 = 0.0;
            for (predicted_experts) |pe| {
                if (pe < router_probs.len) {
                    captured_mass += @max(@as(f64, 0.0), @as(f64, sanitizeFinite(router_probs[pe], 0.0)));
                }
            }
            const raw_scale: f64 = if (total_mass > 0.0 and captured_mass > 0.0)
                @sqrt(total_mass / captured_mass)
            else
                self.cfg.owa_floor_scale;
            owa_scale = @floatCast(@max(
                @as(f64, self.cfg.owa_floor_scale),
                @min(@as(f64, self.cfg.owa_ceil_scale), raw_scale),
            ));

            const n = @min(predicted_experts.len, out_owa_weights.len);
            var pred_sum: f64 = 0.0;
            for (0..n) |i| {
                const pe = predicted_experts[i];
                const p: f64 = if (pe < router_probs.len)
                    @max(@as(f64, 0.0), @as(f64, sanitizeFinite(router_probs[pe], 0.0)))
                else
                    0.0;
                pred_sum += p;
            }
            const norm_denom: f64 = if (pred_sum > 0.0) pred_sum else @floatFromInt(@max(@as(usize, 1), n));
            for (0..n) |i| {
                const pe = predicted_experts[i];
                const p: f64 = if (pred_sum > 0.0 and pe < router_probs.len)
                    @max(@as(f64, 0.0), @as(f64, sanitizeFinite(router_probs[pe], 0.0)))
                else
                    1.0;
                out_owa_weights[i] = @floatCast((p / norm_denom) * owa_scale);
            }
        } else {
            self.fallbacks_total +|= 1;
            const n = @min(actual_top_experts.len, out_owa_weights.len);
            var sum_a: f64 = 0.0;
            for (0..n) |i| {
                const ae = actual_top_experts[i];
                if (ae < router_probs.len) {
                    sum_a += @max(@as(f64, 0.0), @as(f64, sanitizeFinite(router_probs[ae], 0.0)));
                }
            }
            const denom: f64 = if (sum_a > 0.0) sum_a else @floatFromInt(@max(@as(usize, 1), n));
            for (0..n) |i| {
                const ae = actual_top_experts[i];
                const p: f64 = if (sum_a > 0.0 and ae < router_probs.len)
                    @max(@as(f64, 0.0), @as(f64, sanitizeFinite(router_probs[ae], 0.0)))
                else
                    1.0;
                out_owa_weights[i] = @floatCast(p / denom);
            }
        }

        return .{
            .mode = if (use_commit) .commit_predicted else .fallback_exact,
            .normalized_entropy = ent,
            .top1_top2_margin = margin,
            .low_certainty = low_cert,
            .owa_scale = owa_scale,
            .overlap_count = overlap,
        };
    }
};

// ---------------------------------------------------------------------------
// 3. CecarReuseGuard (CECAR, arXiv:2611.20119)
// ---------------------------------------------------------------------------

pub const CecarReason = enum(u8) {
    already_resident,
    no_resident_candidate,
    margin_exceeded,
    short_reuse_keep_requested,
    substituted_cached,
};

pub const CecarConfig = struct {
    /// Maximum tolerated `(requested_logit - candidate_logit)` gap for swap.
    max_routing_margin: f32 = 0.35,
    /// Minimum predicted reuse distance (in steps) before substituting a cold
    /// expert to avoid polluting VRAM with a one-off miss.
    min_cold_reuse_distance: u32 = 16,
};

pub const CecarInput = struct {
    requested_expert: u16,
    requested_logit: f32,
    requested_reuse_dist: u32,
    requested_resident: bool,
    candidate_expert: u16,
    candidate_logit: f32,
    candidate_resident: bool,
};

pub const CecarDecision = struct {
    chosen_expert: u16,
    substituted: bool,
    logit_gap: f32,
    reason: CecarReason,
};

/// Pairs reuse-distance prediction with margin-bounded resident substitution.
pub const CecarReuseGuard = struct {
    cfg: CecarConfig = .{},
    evaluations_total: u64 = 0,
    substitutions_total: u64 = 0,
    rejected_margin_total: u64 = 0,
    rejected_short_reuse_total: u64 = 0,

    pub fn init(cfg: CecarConfig) CecarReuseGuard {
        var norm = cfg;
        norm.max_routing_margin = @max(@as(f32, 0.0), sanitizeFinite(cfg.max_routing_margin, 0.0));
        return .{ .cfg = norm };
    }

    pub fn evaluate(self: *CecarReuseGuard, input: CecarInput) CecarDecision {
        self.evaluations_total +|= 1;
        if (input.requested_resident) {
            return .{
                .chosen_expert = input.requested_expert,
                .substituted = false,
                .logit_gap = 0.0,
                .reason = .already_resident,
            };
        }
        if (!input.candidate_resident) {
            return .{
                .chosen_expert = input.requested_expert,
                .substituted = false,
                .logit_gap = 0.0,
                .reason = .no_resident_candidate,
            };
        }
        if (input.requested_reuse_dist < self.cfg.min_cold_reuse_distance) {
            self.rejected_short_reuse_total +|= 1;
            return .{
                .chosen_expert = input.requested_expert,
                .substituted = false,
                .logit_gap = sanitizeFinite(input.requested_logit, 0.0) - sanitizeFinite(input.candidate_logit, 0.0),
                .reason = .short_reuse_keep_requested,
            };
        }
        const gap = sanitizeFinite(input.requested_logit, 0.0) - sanitizeFinite(input.candidate_logit, 0.0);
        if (gap > self.cfg.max_routing_margin) {
            self.rejected_margin_total +|= 1;
            return .{
                .chosen_expert = input.requested_expert,
                .substituted = false,
                .logit_gap = gap,
                .reason = .margin_exceeded,
            };
        }
        self.substitutions_total +|= 1;
        return .{
            .chosen_expert = input.candidate_expert,
            .substituted = true,
            .logit_gap = gap,
            .reason = .substituted_cached,
        };
    }

    /// Scans `resident_mask` for the closest-logit resident expert to replace
    /// `requested_expert` if reuse distance and margin bounds permit.
    pub fn findBestSubstitute(
        self: *CecarReuseGuard,
        requested_expert: u16,
        requested_reuse_dist: u32,
        logits: []const f32,
        resident_mask: []const u64,
        exclude_experts: []const u16,
    ) CecarDecision {
        if (requested_expert >= logits.len) {
            return .{
                .chosen_expert = requested_expert,
                .substituted = false,
                .logit_gap = 0.0,
                .reason = .no_resident_candidate,
            };
        }
        const req_res = isBitSet(resident_mask, requested_expert);
        const req_logit = sanitizeFinite(logits[requested_expert], -1e30);
        if (req_res) {
            return self.evaluate(.{
                .requested_expert = requested_expert,
                .requested_logit = req_logit,
                .requested_reuse_dist = requested_reuse_dist,
                .requested_resident = true,
                .candidate_expert = requested_expert,
                .candidate_logit = req_logit,
                .candidate_resident = true,
            });
        }

        var best_cand: ?u16 = null;
        var best_logit: f32 = -std.math.inf(f32);
        for (logits, 0..) |raw_l, idx| {
            if (!isBitSet(resident_mask, idx)) continue;
            const eid: u16 = @intCast(idx);
            if (eid == requested_expert) continue;
            var excluded = false;
            for (exclude_experts) |ex| {
                if (ex == eid) {
                    excluded = true;
                    break;
                }
            }
            if (excluded) continue;
            const l = sanitizeFinite(raw_l, -1e30);
            if (best_cand == null or betterLogit(l, eid, best_logit, best_cand.?)) {
                best_cand = eid;
                best_logit = l;
            }
        }
        const cand = best_cand orelse return self.evaluate(.{
            .requested_expert = requested_expert,
            .requested_logit = req_logit,
            .requested_reuse_dist = requested_reuse_dist,
            .requested_resident = false,
            .candidate_expert = requested_expert,
            .candidate_logit = 0.0,
            .candidate_resident = false,
        });
        return self.evaluate(.{
            .requested_expert = requested_expert,
            .requested_logit = req_logit,
            .requested_reuse_dist = requested_reuse_dist,
            .requested_resident = false,
            .candidate_expert = cand,
            .candidate_logit = best_logit,
            .candidate_resident = true,
        });
    }
};

// ---------------------------------------------------------------------------
// 4. BevyRunaheadScheduler (Bevy Nov'26 + Klotski ASPLOS'25)
// ---------------------------------------------------------------------------

pub const ScheduleActionKind = enum(u8) {
    runahead_compute = 0,
    fetch_miss_srtf = 1,
};

pub const ScheduleAction = struct {
    kind: ScheduleActionKind,
    req_id: u32,
    layer_id: u16,
    expert_id: ?u16,
    remaining_tokens: u32,
};

pub const BevyTelemetry = struct {
    runahead_steps: u64 = 0,
    fetch_dispatches: u64 = 0,
    klotski_overlaps: u64 = 0,
    requests_completed: u64 = 0,
};

/// Zero-alloc concurrent request interleaver: advances cache-ready requests
/// (runahead) to expose exact upcoming misses, and schedules pending fetches
/// lowest-layer-first with SRTF (`remaining_tokens` ascending) tie-breaking.
pub fn BevyRunaheadSchedulerType(comptime max_requests: usize) type {
    comptime {
        if (max_requests == 0) @compileError("BevyRunaheadSchedulerType requires max_requests >= 1");
    }

    return struct {
        const Self = @This();

        const Slot = struct {
            active: bool = false,
            req_id: u32 = 0,
            current_layer: u16 = 0,
            num_layers: u16 = 0,
            remaining_tokens: u32 = 0,
            cache_ready: bool = true,
            pending_miss_expert: ?u16 = null,
            fetch_in_flight: bool = false,
            runahead_depth: u8 = 0,
        };

        slots: [max_requests]Slot = @splat(.{}),
        max_runahead_depth: u8 = 4,
        telemetry: BevyTelemetry = .{},

        pub fn init(max_runahead_depth: u8) Self {
            return .{ .max_runahead_depth = @max(@as(u8, 1), max_runahead_depth) };
        }

        pub fn registerRequest(self: *Self, req_id: u32, num_layers: u16, remaining_tokens: u32) bool {
            for (&self.slots) |*s| {
                if (!s.active) {
                    s.* = .{
                        .active = true,
                        .req_id = req_id,
                        .current_layer = 0,
                        .num_layers = num_layers,
                        .remaining_tokens = remaining_tokens,
                        .cache_ready = true,
                        .pending_miss_expert = null,
                        .fetch_in_flight = false,
                        .runahead_depth = 0,
                    };
                    return true;
                }
            }
            return false;
        }

        pub fn completeRequest(self: *Self, req_id: u32) bool {
            for (&self.slots) |*s| {
                if (s.active and s.req_id == req_id) {
                    s.active = false;
                    self.telemetry.requests_completed +|= 1;
                    return true;
                }
            }
            return false;
        }

        pub fn recordLayerOutcome(
            self: *Self,
            req_id: u32,
            layer_hit: bool,
            miss_expert: ?u16,
            remaining_tokens: u32,
        ) bool {
            for (&self.slots) |*s| {
                if (s.active and s.req_id == req_id) {
                    s.remaining_tokens = remaining_tokens;
                    if (layer_hit) {
                        s.current_layer +|= 1;
                        s.cache_ready = s.current_layer < s.num_layers;
                        s.pending_miss_expert = null;
                        s.fetch_in_flight = false;
                        s.runahead_depth +|= 1;
                        if (s.current_layer >= s.num_layers) {
                            s.active = false;
                            self.telemetry.requests_completed +|= 1;
                        }
                    } else {
                        s.cache_ready = false;
                        s.pending_miss_expert = miss_expert;
                        s.fetch_in_flight = false;
                    }
                    return true;
                }
            }
            return false;
        }

        pub fn markFetchReady(self: *Self, req_id: u32) bool {
            for (&self.slots) |*s| {
                if (s.active and s.req_id == req_id) {
                    s.cache_ready = true;
                    s.pending_miss_expert = null;
                    s.fetch_in_flight = false;
                    s.runahead_depth = 0;
                    return true;
                }
            }
            return false;
        }

        /// Picks the next action:
        /// 1. Prefer cache-ready request below `max_runahead_depth` (lowest layer, SRTF).
        /// 2. Otherwise dispatch fetch for a stalled request (lowest layer, SRTF).
        /// 3. Otherwise advance a cache-ready request that reached `max_runahead_depth`
        ///    (resetting its runahead window) so all-hit requests always make progress.
        pub fn nextAction(self: *Self) ?ScheduleAction {
            var any_stalled = false;
            var best_ready: ?*const Slot = null;
            var best_fetch: ?*Slot = null;
            var best_ready_capped: ?*Slot = null;

            for (&self.slots) |*s| {
                if (!s.active) continue;
                if (s.cache_ready and s.runahead_depth < self.max_runahead_depth) {
                    if (best_ready == null or isHigherPriority(s, best_ready.?)) {
                        best_ready = s;
                    }
                } else if (!s.cache_ready) {
                    any_stalled = true;
                    if (!s.fetch_in_flight and (best_fetch == null or isHigherPriority(s, best_fetch.?))) {
                        best_fetch = s;
                    }
                } else {
                    if (best_ready_capped == null or isHigherPriority(s, best_ready_capped.?)) {
                        best_ready_capped = s;
                    }
                }
            }

            if (best_ready) |r| {
                self.telemetry.runahead_steps +|= 1;
                if (any_stalled) self.telemetry.klotski_overlaps +|= 1;
                return .{
                    .kind = .runahead_compute,
                    .req_id = r.req_id,
                    .layer_id = r.current_layer,
                    .expert_id = null,
                    .remaining_tokens = r.remaining_tokens,
                };
            }

            if (best_fetch) |f| {
                f.fetch_in_flight = true;
                self.telemetry.fetch_dispatches +|= 1;
                return .{
                    .kind = .fetch_miss_srtf,
                    .req_id = f.req_id,
                    .layer_id = f.current_layer,
                    .expert_id = f.pending_miss_expert,
                    .remaining_tokens = f.remaining_tokens,
                };
            }

            if (best_ready_capped) |r| {
                r.runahead_depth = 0;
                self.telemetry.runahead_steps +|= 1;
                return .{
                    .kind = .runahead_compute,
                    .req_id = r.req_id,
                    .layer_id = r.current_layer,
                    .expert_id = null,
                    .remaining_tokens = r.remaining_tokens,
                };
            }

            return null;
        }

        fn isHigherPriority(a: *const Slot, b: *const Slot) bool {
            // Lowest-layer-first, then SRTF (fewer remaining tokens), then req_id.
            if (a.current_layer != b.current_layer) return a.current_layer < b.current_layer;
            if (a.remaining_tokens != b.remaining_tokens) return a.remaining_tokens < b.remaining_tokens;
            return a.req_id < b.req_id;
        }

        pub fn snapshotTelemetry(self: *const Self) BevyTelemetry {
            return self.telemetry;
        }
    };
}

// ---------------------------------------------------------------------------
// 5. DeadlinePrefetchQueue (SeqMoE, arXiv:2609.12978)
// ---------------------------------------------------------------------------

pub const PrefetchJob = struct {
    job_id: u32,
    layer_id: u16,
    expert_id: u16,
    priority_value: u32,
    /// 1-indexed deadline slot before demand (0 is ignored/already expired).
    deadline_slot: u16,
    /// Predicted activation probability in `[0, 1]`.
    predicted_prob: f32 = 1.0,

    pub inline fn expectedValue(self: PrefetchJob) f64 {
        return @as(f64, @floatFromInt(self.priority_value)) * @as(f64, clamp01(self.predicted_prob));
    }
};

pub const DeadlineScheduleResult = struct {
    scheduled_count: usize,
    dropped_deadline_count: usize,
    total_expected_value: f64,
};

pub const BeladyEntry = struct {
    expert_id: u16,
    layer_id: u16,
    reuse_prob_in_horizon: f32,
    expected_reuse_dist: u32,
    miss_cost_bytes: u64,
};

/// SeqMoE Job Sequencing with Deadlines prefetch queue + probabilistic Belady
/// eviction scorer (strictly zero heap allocation).
pub fn DeadlinePrefetchQueueType(comptime max_jobs: usize) type {
    comptime {
        if (max_jobs == 0) @compileError("DeadlinePrefetchQueueType requires max_jobs >= 1");
    }

    return struct {
        const Self = @This();

        jobs: [max_jobs]PrefetchJob = undefined,
        len: usize = 0,
        scheduled_total: u64 = 0,
        dropped_total: u64 = 0,

        pub fn init() Self {
            return .{};
        }

        pub fn clear(self: *Self) void {
            self.len = 0;
        }

        pub fn enqueue(self: *Self, job: PrefetchJob) bool {
            if (self.len >= max_jobs) return false;
            self.jobs[self.len] = job;
            self.len += 1;
            return true;
        }

        /// Classic greedy Job Sequencing with Deadlines: sorts jobs by descending
        /// expected value and places each job into the latest free slot
        /// `s <= min(job.deadline_slot, out_slots.len)`.
        pub fn scheduleDeadlines(self: *Self, out_slots: []?PrefetchJob) DeadlineScheduleResult {
            for (out_slots) |*s| s.* = null;
            if (self.len == 0 or out_slots.len == 0) {
                const dropped = self.len;
                self.dropped_total +|= dropped;
                self.len = 0;
                return .{
                    .scheduled_count = 0,
                    .dropped_deadline_count = dropped,
                    .total_expected_value = 0.0,
                };
            }

            // Build sorted order indices via insertion sort (zero alloc, deterministic).
            var order: [max_jobs]usize = undefined;
            for (0..self.len) |i| order[i] = i;
            var i: usize = 1;
            while (i < self.len) : (i += 1) {
                const key = order[i];
                var j = i;
                while (j > 0 and jobHigherPriority(self.jobs[key], self.jobs[order[j - 1]])) : (j -= 1) {
                    order[j] = order[j - 1];
                }
                order[j] = key;
            }

            var scheduled: usize = 0;
            var dropped: usize = 0;
            var total_val: f64 = 0.0;

            for (order[0..self.len]) |idx| {
                const job = self.jobs[idx];
                if (job.deadline_slot == 0) {
                    dropped += 1;
                    continue;
                }
                const max_slot = @min(@as(usize, job.deadline_slot), out_slots.len);
                var placed = false;
                var s = max_slot;
                while (s > 0) {
                    s -= 1;
                    if (out_slots[s] == null) {
                        out_slots[s] = job;
                        scheduled += 1;
                        total_val += job.expectedValue();
                        placed = true;
                        break;
                    }
                }
                if (!placed) dropped += 1;
            }

            self.scheduled_total +|= scheduled;
            self.dropped_total +|= dropped;
            self.len = 0;

            return .{
                .scheduled_count = scheduled,
                .dropped_deadline_count = dropped,
                .total_expected_value = total_val,
            };
        }

        fn jobHigherPriority(a: PrefetchJob, b: PrefetchJob) bool {
            const va = a.expectedValue();
            const vb = b.expectedValue();
            if (va != vb) return va > vb;
            if (a.deadline_slot != b.deadline_slot) return a.deadline_slot < b.deadline_slot;
            if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id;
            if (a.expert_id != b.expert_id) return a.expert_id < b.expert_id;
            return a.job_id < b.job_id;
        }
    };
}

/// Probabilistic Belady retention score (higher = keep, lower = evict first).
pub fn probabilisticBeladyScore(entry: BeladyEntry) f64 {
    const p: f64 = @as(f64, clamp01(entry.reuse_prob_in_horizon));
    if (p == 0.0) return 0.0;
    const dist: f64 = @floatFromInt(@max(@as(u32, 1), entry.expected_reuse_dist));
    const cost_kib: f64 = @max(1.0, @as(f64, @floatFromInt(entry.miss_cost_bytes)) / 1024.0);
    return (p / dist) * (1.0 + @log2(cost_kib));
}

/// Returns index of the lowest-retention-score entry for eviction.
/// Deterministic tie-break: farther reuse distance, higher layer_id, higher expert_id.
pub fn selectProbabilisticBeladyVictim(entries: []const BeladyEntry) ?usize {
    if (entries.len == 0) return null;
    var best_idx: usize = 0;
    var best_score = probabilisticBeladyScore(entries[0]);
    for (entries[1..], 1..) |e, idx| {
        const sc = probabilisticBeladyScore(e);
        const cur = entries[best_idx];
        const worse = if (sc != best_score)
            sc < best_score
        else if (e.expected_reuse_dist != cur.expected_reuse_dist)
            e.expected_reuse_dist > cur.expected_reuse_dist
        else if (e.layer_id != cur.layer_id)
            e.layer_id > cur.layer_id
        else
            e.expert_id > cur.expert_id;
        if (worse) {
            best_idx = idx;
            best_score = sc;
        }
    }
    return best_idx;
}

// ---------------------------------------------------------------------------
// 6. MultiStepDraftLookahead (Specter / LayerScope / Fate + MoE-Gen + OD-MoE)
// ---------------------------------------------------------------------------

/// OD-MoE cacheless-mode predicate: returns true when KV cache fills `>= 85%`
/// of usable VRAM (exact integer comparison via `u128`).
pub inline fn shouldEnableCachelessMode(kv_used_bytes: u64, usable_vram_bytes: u64) bool {
    if (usable_vram_bytes == 0) return true;
    return @as(u128, kv_used_bytes) * 100 >= @as(u128, usable_vram_bytes) * CACHELESS_KV_PCT_THRESHOLD;
}

/// MoE-Gen module-based batch coalescing counter (amortizes one weight load
/// across multiple accumulated tokens per expert).
pub fn ExpertBatchCoalescerType(comptime max_experts: usize) type {
    comptime {
        if (max_experts == 0) @compileError("ExpertBatchCoalescerType requires max_experts >= 1");
    }

    return struct {
        const Self = @This();

        pending_tokens: [max_experts]u32 = @splat(0),
        tokens_coalesced_total: u64 = 0,
        weight_loads_issued: u64 = 0,

        pub fn init() Self {
            return .{};
        }

        pub fn accumulate(self: *Self, expert_id: usize, token_count: u32) void {
            if (expert_id >= max_experts) return;
            self.pending_tokens[expert_id] +|= token_count;
        }

        pub fn readyToFlush(self: *const Self, expert_id: usize, min_batch_tokens: u32) bool {
            if (expert_id >= max_experts) return false;
            return self.pending_tokens[expert_id] >= min_batch_tokens;
        }

        pub fn flushExpert(self: *Self, expert_id: usize) u32 {
            if (expert_id >= max_experts) return 0;
            const n = self.pending_tokens[expert_id];
            if (n == 0) return 0;
            self.pending_tokens[expert_id] = 0;
            self.tokens_coalesced_total +|= n;
            self.weight_loads_issued +|= 1;
            return n;
        }

        pub fn amortizationRatio(self: *const Self) f64 {
            if (self.weight_loads_issued == 0) return 0.0;
            return @as(f64, @floatFromInt(self.tokens_coalesced_total)) /
                @as(f64, @floatFromInt(self.weight_loads_issued));
        }
    };
}

pub const LookaheadConfig = struct {
    num_layers: usize,
    /// Shallow-layer weight multiplier (`> 1.0` favors shallow layers per Fate).
    shallow_bias: f32 = 1.6,
    /// Maximum multi-step draft lookahead depth (Specter / LayerScope).
    max_lookahead_layers: u8 = 4,
    /// Minimum batch tokens per expert to trigger MoE-Gen coalesced flush.
    min_batch_coalesce_tokens: u32 = 4,
};

pub const LookaheadPlan = struct {
    effective_lookahead_layers: u8,
    cacheless_mode: bool,
    layer_slot_budget: usize,
    should_coalesce_batch: bool,
};

/// Coordinates Specter/LayerScope multi-step draft lookahead, Fate
/// shallow-layer-biased slot allocation, MoE-Gen batch coalescing, and
/// OD-MoE cacheless-mode fallback.
pub const MultiStepDraftLookahead = struct {
    cfg: LookaheadConfig,

    pub fn init(cfg: LookaheadConfig) MultiStepDraftLookahead {
        var norm = cfg;
        norm.num_layers = @max(@as(usize, 1), cfg.num_layers);
        norm.shallow_bias = @max(@as(f32, 1.0), sanitizeFinite(cfg.shallow_bias, 1.0));
        norm.max_lookahead_layers = @max(@as(u8, 1), cfg.max_lookahead_layers);
        norm.min_batch_coalesce_tokens = @max(@as(u32, 1), cfg.min_batch_coalesce_tokens);
        return .{ .cfg = norm };
    }

    /// Computes raw linear weight for `layer_id` under Fate shallow bias.
    pub fn layerWeight(self: *const MultiStepDraftLookahead, layer_id: usize) f64 {
        if (self.cfg.num_layers <= 1) return 1.0;
        const clamped = @min(layer_id, self.cfg.num_layers - 1);
        const frac = @as(f64, @floatFromInt(clamped)) / @as(f64, @floatFromInt(self.cfg.num_layers - 1));
        return @as(f64, self.cfg.shallow_bias) * (1.0 - frac) + 1.0 * frac;
    }

    /// Allocates `total_slots` exactly across `out_budgets` favoring shallow layers.
    pub fn allocateAllLayerBudgets(
        self: *const MultiStepDraftLookahead,
        total_slots: usize,
        out_budgets: []usize,
    ) void {
        const n = @min(out_budgets.len, self.cfg.num_layers);
        for (out_budgets) |*b| b.* = 0;
        if (n == 0 or total_slots == 0) return;

        var weight_sum: f64 = 0.0;
        for (0..n) |l| weight_sum += self.layerWeight(l);

        var assigned: usize = 0;
        for (0..n) |l| {
            const exact = (@as(f64, @floatFromInt(total_slots)) * self.layerWeight(l)) / weight_sum;
            const floored: usize = @intFromFloat(@floor(exact));
            out_budgets[l] = floored;
            assigned += floored;
        }
        // Assign remainder starting from shallowest layer (Fate bias).
        var rem = total_slots - assigned;
        var l: usize = 0;
        while (rem > 0) : (rem -= 1) {
            out_budgets[l % n] += 1;
            l += 1;
        }
    }

    /// Returns the exact Fate-biased slot share for `layer_id` matching
    /// `allocateAllLayerBudgets(total_slots, ...)` so shares sum strictly to `total_slots`.
    pub fn layerSlotBudget(
        self: *const MultiStepDraftLookahead,
        total_slots: usize,
        layer_id: usize,
    ) usize {
        const n = self.cfg.num_layers;
        if (n == 0 or total_slots == 0 or layer_id >= n) return 0;

        var weight_sum: f64 = 0.0;
        for (0..n) |l| weight_sum += self.layerWeight(l);

        var assigned: usize = 0;
        var target_floor: usize = 0;
        const total_f: f64 = @floatFromInt(total_slots);
        for (0..n) |l| {
            const floored: usize = @intFromFloat(@floor((total_f * self.layerWeight(l)) / weight_sum));
            assigned += floored;
            if (l == layer_id) target_floor = floored;
        }
        const rem = total_slots - assigned;
        const extra: usize = (rem / n) + @intFromBool(layer_id < (rem % n));
        return target_floor + extra;
    }

    /// Returns a lookahead plan for one `(layer_id, draft_steps, kv_used, usable_vram, batch_tokens)`.
    pub fn plan(
        self: *const MultiStepDraftLookahead,
        layer_id: usize,
        draft_steps: u8,
        total_cache_slots: usize,
        kv_used_bytes: u64,
        usable_vram_bytes: u64,
        batch_tokens: u32,
    ) LookaheadPlan {
        const cacheless = shouldEnableCachelessMode(kv_used_bytes, usable_vram_bytes);
        const remaining_layers = self.cfg.num_layers -| (layer_id + 1);
        const depth_cap: u8 = @intCast(@min(remaining_layers, self.cfg.max_lookahead_layers));
        const wanted: u8 = @max(@as(u8, 1), draft_steps);
        const eff_lookahead: u8 = if (depth_cap == 0) 0 else @min(wanted, depth_cap);

        const slot_budget: usize = if (cacheless) 0 else self.layerSlotBudget(total_cache_slots, layer_id);

        return .{
            .effective_lookahead_layers = eff_lookahead,
            .cacheless_mode = cacheless,
            .layer_slot_budget = slot_budget,
            .should_coalesce_batch = batch_tokens >= self.cfg.min_batch_coalesce_tokens,
        };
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

test "DeterministicPsrRouter is bit-exact deterministic and steers close cold experts to cached" {
    var r1 = DeterministicPsrRouter.init(.{
        .top_k = 2,
        .max_steered_swaps = 1,
        .logical_bonus = 0.40,
        .max_logit_gap = 0.35,
    });
    var r2 = DeterministicPsrRouter.init(r1.cfg);

    // Expert 0 (cold, 2.0), expert 1 (cold, 1.8), expert 2 (cached, 1.55 => gap 0.25 <= 0.35).
    const logits: [4]f32 = .{ 2.0, 1.8, 1.55, 0.1 };
    const cache_mask: [1]u64 = .{@as(u64, 1) << 2};

    var e1: [2]u16 = undefined;
    var w1: [2]f32 = undefined;
    var e2: [2]u16 = undefined;
    var w2: [2]f32 = undefined;

    const res1 = r1.select(3, 42, &logits, &cache_mask, &e1, &w1);
    const res2 = r2.select(3, 42, &logits, &cache_mask, &e2, &w2);

    try std.testing.expectEqual(@as(usize, 2), res1.count);
    try std.testing.expectEqual(@as(usize, 1), res1.swaps_applied);
    try std.testing.expectEqual(res1.schedule_hash, res2.schedule_hash);
    try std.testing.expectEqualSlices(u16, &e1, &e2);
    try std.testing.expectEqualSlices(f32, &w1, &w2);
    try std.testing.expectEqual(@as(u16, 0), e1[0]);
    try std.testing.expectEqual(@as(u16, 2), e1[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), w1[0] + w1[1], 1e-5);
}

test "CommitGate triggers fallback-free commit only when enabled and certainty is low" {
    var gate = CommitGate.init(.{
        .enabled = true,
        .entropy_threshold = 0.80,
        .margin_threshold = 0.10,
        .owa_floor_scale = 0.90,
        .owa_ceil_scale = 1.30,
    });
    var owa: [2]f32 = undefined;

    // Flat distribution => high entropy, tiny margin => commits predicted + applies OWA.
    const flat_probs: [4]f32 = .{ 0.27, 0.25, 0.24, 0.24 };
    const d_commit = gate.evaluate(&flat_probs, &.{ 1, 2 }, &.{ 0, 1 }, &owa);
    try std.testing.expectEqual(CommitMode.commit_predicted, d_commit.mode);
    try std.testing.expect(d_commit.low_certainty);
    try std.testing.expectEqual(@as(usize, 1), d_commit.overlap_count);
    try std.testing.expect(d_commit.owa_scale >= 0.90 and d_commit.owa_scale <= 1.30);
    try std.testing.expectApproxEqAbs(d_commit.owa_scale, owa[0] + owa[1], 1e-5);

    // Peaked distribution => high certainty => exact fallback.
    const peaked_probs: [4]f32 = .{ 0.85, 0.10, 0.03, 0.02 };
    const d_fb = gate.evaluate(&peaked_probs, &.{ 1, 2 }, &.{ 0, 1 }, &owa);
    try std.testing.expectEqual(CommitMode.fallback_exact, d_fb.mode);
    try std.testing.expect(!d_fb.low_certainty);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), owa[0] + owa[1], 1e-5);

    // Disabled gate never commits even under flat distribution.
    var disabled = CommitGate.init(.{ .enabled = false });
    try std.testing.expectEqual(CommitMode.fallback_exact, disabled.evaluate(&flat_probs, &.{ 1, 2 }, &.{ 0, 1 }, &owa).mode);
}

test "CecarReuseGuard blocks short-reuse and wide-margin substitutions" {
    var guard = CecarReuseGuard.init(.{
        .max_routing_margin = 0.30,
        .min_cold_reuse_distance = 16,
    });
    const logits: [4]f32 = .{ 2.0, 1.78, 1.1, 0.5 };
    const resident: [1]u64 = .{(@as(u64, 1) << 1) | (@as(u64, 1) << 2)};

    // Cold expert 0 with far reuse distance (40 >= 16) swaps to resident expert 1 (gap 0.22 <= 0.30).
    const ok = guard.findBestSubstitute(0, 40, &logits, &resident, &.{});
    try std.testing.expect(ok.substituted);
    try std.testing.expectEqual(@as(u16, 1), ok.chosen_expert);
    try std.testing.expectEqual(CecarReason.substituted_cached, ok.reason);

    // Short reuse distance keeps cold expert 0.
    const short_r = guard.findBestSubstitute(0, 4, &logits, &resident, &.{});
    try std.testing.expect(!short_r.substituted);
    try std.testing.expectEqual(CecarReason.short_reuse_keep_requested, short_r.reason);

    // Excluding expert 1 leaves expert 2 (gap 0.90 > 0.30) => rejected for margin.
    const wide = guard.findBestSubstitute(0, 40, &logits, &resident, &.{1});
    try std.testing.expect(!wide.substituted);
    try std.testing.expectEqual(CecarReason.margin_exceeded, wide.reason);
}

test "BevyRunaheadScheduler interleaves ready requests and orders fetches lowest-layer-first then SRTF" {
    const Sched = BevyRunaheadSchedulerType(4);
    var sched = Sched.init(3);

    try std.testing.expect(sched.registerRequest(10, 8, 100));
    try std.testing.expect(sched.registerRequest(20, 8, 20));
    try std.testing.expect(sched.registerRequest(30, 8, 50));

    // Stall req 10 at layer 0.
    try std.testing.expect(sched.recordLayerOutcome(10, false, 7, 100));
    // Next action overlaps runahead for req 20 (layer 0, shorter remaining_tokens=20 < 50).
    const a1 = sched.nextAction().?;
    try std.testing.expectEqual(ScheduleActionKind.runahead_compute, a1.kind);
    try std.testing.expectEqual(@as(u32, 20), a1.req_id);
    try std.testing.expectEqual(@as(u64, 1), sched.snapshotTelemetry().klotski_overlaps);

    // Advance req 20 to layer 1, then stall both req 20 and req 30.
    try std.testing.expect(sched.recordLayerOutcome(20, true, null, 20));
    try std.testing.expect(sched.recordLayerOutcome(20, false, 9, 20));
    try std.testing.expect(sched.recordLayerOutcome(30, false, 5, 50));

    // All stalled: lowest-layer-first picks layer 0 (req 30 beats req 10 on SRTF: 50 < 100).
    const a2 = sched.nextAction().?;
    try std.testing.expectEqual(ScheduleActionKind.fetch_miss_srtf, a2.kind);
    try std.testing.expectEqual(@as(u32, 30), a2.req_id);
    try std.testing.expectEqual(@as(u16, 0), a2.layer_id);
    try std.testing.expectEqual(@as(?u16, 5), a2.expert_id);
    try std.testing.expectEqual(@as(u64, 1), sched.snapshotTelemetry().fetch_dispatches);

    // Calling nextAction() while req 30 is in flight does not re-dispatch it; dispatches req 10 next, then req 20.
    const a3 = sched.nextAction().?;
    try std.testing.expectEqual(ScheduleActionKind.fetch_miss_srtf, a3.kind);
    try std.testing.expectEqual(@as(u32, 10), a3.req_id);
    try std.testing.expectEqual(@as(u64, 2), sched.snapshotTelemetry().fetch_dispatches);

    const a4 = sched.nextAction().?;
    try std.testing.expectEqual(ScheduleActionKind.fetch_miss_srtf, a4.kind);
    try std.testing.expectEqual(@as(u32, 20), a4.req_id);
    try std.testing.expectEqual(@as(u64, 3), sched.snapshotTelemetry().fetch_dispatches);

    // With all misses already in flight, nextAction() returns null and does not bump fetch_dispatches.
    try std.testing.expect(sched.nextAction() == null);
    try std.testing.expect(sched.nextAction() == null);
    try std.testing.expectEqual(@as(u64, 3), sched.snapshotTelemetry().fetch_dispatches);

    // Once req 30's fetch finishes, it becomes runnable again while req 10 and req 20 remain in flight.
    try std.testing.expect(sched.markFetchReady(30));
    const a5 = sched.nextAction().?;
    try std.testing.expectEqual(ScheduleActionKind.runahead_compute, a5.kind);
    try std.testing.expectEqual(@as(u32, 30), a5.req_id);
    try std.testing.expectEqual(@as(u64, 3), sched.snapshotTelemetry().fetch_dispatches);
    try std.testing.expectEqual(@as(u64, 2), sched.snapshotTelemetry().klotski_overlaps);
}

test "BevyRunaheadScheduler progresses all-hit request past max_runahead_depth to completion" {
    const Sched = BevyRunaheadSchedulerType(2);
    var sched = Sched.init(2);

    // Single request with num_layers (8) > max_runahead_depth (2) and 100% cache hits.
    try std.testing.expect(sched.registerRequest(42, 8, 16));
    var executed: u16 = 0;
    while (executed < 8) : (executed += 1) {
        const act = sched.nextAction() orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(ScheduleActionKind.runahead_compute, act.kind);
        try std.testing.expectEqual(@as(u32, 42), act.req_id);
        try std.testing.expectEqual(executed, act.layer_id);
        try std.testing.expect(sched.recordLayerOutcome(42, true, null, 16));
    }
    try std.testing.expect(sched.nextAction() == null);
    try std.testing.expectEqual(@as(u64, 1), sched.snapshotTelemetry().requests_completed);

    // With a stalled request present, runahead still yields to fetch_miss_srtf once capped,
    // and resumes to completion after the stalled request completes.
    try std.testing.expect(sched.registerRequest(1, 2, 10));
    try std.testing.expect(sched.registerRequest(2, 5, 10));
    try std.testing.expect(sched.recordLayerOutcome(1, false, 3, 10));

    // Request 2 gets 2 speculative steps before hitting max_runahead_depth.
    for (0..2) |layer| {
        const act = sched.nextAction().?;
        try std.testing.expectEqual(ScheduleActionKind.runahead_compute, act.kind);
        try std.testing.expectEqual(@as(u32, 2), act.req_id);
        try std.testing.expectEqual(@as(u16, @intCast(layer)), act.layer_id);
        try std.testing.expect(sched.recordLayerOutcome(2, true, null, 10));
    }

    // Now capped while req 1 is stalled: fetch_miss_srtf takes priority.
    const fetch = sched.nextAction().?;
    try std.testing.expectEqual(ScheduleActionKind.fetch_miss_srtf, fetch.kind);
    try std.testing.expectEqual(@as(u32, 1), fetch.req_id);

    // Complete req 1; req 2 must finish layers 2..4 without stalling.
    try std.testing.expect(sched.completeRequest(1));
    for (2..5) |layer| {
        const act = sched.nextAction() orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(ScheduleActionKind.runahead_compute, act.kind);
        try std.testing.expectEqual(@as(u32, 2), act.req_id);
        try std.testing.expectEqual(@as(u16, @intCast(layer)), act.layer_id);
        try std.testing.expect(sched.recordLayerOutcome(2, true, null, 10));
    }
    try std.testing.expect(sched.nextAction() == null);
    try std.testing.expectEqual(@as(u64, 3), sched.snapshotTelemetry().requests_completed);
}

test "DeadlinePrefetchQueue maximizes deadline-feasible value and probabilistic Belady ranks evictions" {
    const Q = DeadlinePrefetchQueueType(8);
    var q = Q.init();
    try std.testing.expect(q.enqueue(.{ .job_id = 1, .layer_id = 0, .expert_id = 1, .priority_value = 100, .deadline_slot = 2, .predicted_prob = 0.9 }));
    try std.testing.expect(q.enqueue(.{ .job_id = 2, .layer_id = 0, .expert_id = 2, .priority_value = 60, .deadline_slot = 1, .predicted_prob = 0.8 }));
    try std.testing.expect(q.enqueue(.{ .job_id = 3, .layer_id = 1, .expert_id = 3, .priority_value = 20, .deadline_slot = 1, .predicted_prob = 0.5 }));
    try std.testing.expect(q.enqueue(.{ .job_id = 4, .layer_id = 1, .expert_id = 4, .priority_value = 80, .deadline_slot = 0, .predicted_prob = 1.0 }));

    var slots: [2]?PrefetchJob = undefined;
    const res = q.scheduleDeadlines(&slots);
    // Job 1 takes slot 2 (index 1); job 2 takes slot 1 (index 0); job 3 and expired job 4 drop.
    try std.testing.expectEqual(@as(usize, 2), res.scheduled_count);
    try std.testing.expectEqual(@as(usize, 2), res.dropped_deadline_count);
    try std.testing.expectEqual(@as(u32, 2), slots[0].?.job_id);
    try std.testing.expectEqual(@as(u32, 1), slots[1].?.job_id);
    try std.testing.expectApproxEqAbs(@as(f64, 138.0), res.total_expected_value, 1e-4);

    const belady_entries: [3]BeladyEntry = .{
        .{ .expert_id = 1, .layer_id = 0, .reuse_prob_in_horizon = 0.9, .expected_reuse_dist = 2, .miss_cost_bytes = 65536 },
        .{ .expert_id = 2, .layer_id = 1, .reuse_prob_in_horizon = 0.05, .expected_reuse_dist = 100, .miss_cost_bytes = 4096 },
        .{ .expert_id = 3, .layer_id = 2, .reuse_prob_in_horizon = 0.6, .expected_reuse_dist = 8, .miss_cost_bytes = 32768 },
    };
    try std.testing.expectEqual(@as(?usize, 1), selectProbabilisticBeladyVictim(&belady_entries));
}

test "MultiStepDraftLookahead enforces Fate shallow bias, MoE-Gen coalescing, and OD-MoE 85% cacheless gate" {
    const la = MultiStepDraftLookahead.init(.{
        .num_layers = 4,
        .shallow_bias = 2.0,
        .max_lookahead_layers = 3,
        .min_batch_coalesce_tokens = 4,
    });

    var budgets: [4]usize = undefined;
    la.allocateAllLayerBudgets(100, &budgets);
    try std.testing.expectEqual(@as(usize, 100), budgets[0] + budgets[1] + budgets[2] + budgets[3]);
    try std.testing.expect(budgets[0] > budgets[3]);
    try std.testing.expect(budgets[0] >= budgets[1] and budgets[1] >= budgets[2] and budgets[2] >= budgets[3]);

    // OD-MoE exact 85% boundary.
    try std.testing.expect(!shouldEnableCachelessMode(84, 100));
    try std.testing.expect(shouldEnableCachelessMode(85, 100));
    try std.testing.expect(shouldEnableCachelessMode(0, 0));

    const p_normal = la.plan(0, 2, 100, 50, 100, 4);
    try std.testing.expect(!p_normal.cacheless_mode);
    try std.testing.expectEqual(@as(u8, 2), p_normal.effective_lookahead_layers);
    try std.testing.expect(p_normal.should_coalesce_batch);
    try std.testing.expect(p_normal.layer_slot_budget > 0);

    const p_cacheless = la.plan(2, 4, 100, 85, 100, 1);
    try std.testing.expect(p_cacheless.cacheless_mode);
    try std.testing.expectEqual(@as(u8, 1), p_cacheless.effective_lookahead_layers);
    try std.testing.expectEqual(@as(usize, 0), p_cacheless.layer_slot_budget);
    try std.testing.expect(!p_cacheless.should_coalesce_batch);

    // Per-layer plan() slot budgets match allocateAllLayerBudgets and sum strictly to total_slots.
    const default_la = MultiStepDraftLookahead.init(.{ .num_layers = 4 });
    for ([_]usize{ 1, 3, 100 }) |total_slots| {
        var expected: [4]usize = undefined;
        default_la.allocateAllLayerBudgets(total_slots, &expected);
        var plan_sum: usize = 0;
        for (0..4) |layer| {
            const p = default_la.plan(layer, 2, total_slots, 0, 100, 1);
            try std.testing.expectEqual(expected[layer], p.layer_slot_budget);
            plan_sum += p.layer_slot_budget;
        }
        try std.testing.expectEqual(total_slots, plan_sum);
    }

    // MoE-Gen coalescer amortization ratio.
    const Coal = ExpertBatchCoalescerType(8);
    var coal = Coal.init();
    coal.accumulate(3, 2);
    try std.testing.expect(!coal.readyToFlush(3, 4));
    coal.accumulate(3, 4);
    try std.testing.expect(coal.readyToFlush(3, 4));
    try std.testing.expectEqual(@as(u32, 6), coal.flushExpert(3));
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), coal.amortizationRatio(), 1e-6);
}
