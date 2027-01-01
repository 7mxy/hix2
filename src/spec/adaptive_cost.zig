//! Cost-model-driven content-adaptive speculative draft-depth solver (`Wave B2`, `P0 #2`).
//!
//! Backports `StepCostModel` + `AdaptiveSpecTokens` (`opengfx1030/vllm-rdna` PR #269 /
//! `105e640641` + `3cb185a90d`) into a single shared, zero-allocation Zig primitive
//! reusable across `DeepSeek-V4.1`, `Qwen4`, `Mistral-5`, and `Inkling-2`.
//!
//! Design properties:
//! - **Pure lossless output:** chooses only how many draft tokens `k` to verify; target
//!   verification preserves the exact target distribution.
//! - **Unbiased conditional acceptance:** tracks decayed `(first_a / first_n)` separately
//!   from pooled later positions `(rest_a / rest_n)` (zero Jensen's-inequality downward bias).
//! - **`min_draft` floor (e.g. `2`):** keeps drafting active on low-acceptance stretches
//!   when graph-captured verification tables skip unused `k=0/1` shapes.
//! - **Zero heap allocation in the hot decode loop:** inline fixed-capacity request table.

const std = @import("std");

/// Milliseconds of one decode step across the full batch.
/// Only relative ratios matter for optimal `k` selection.
pub const StepCostModel = struct {
    /// Target forward wall time for `r = 1 .. forward_ms.len` verified rows total.
    forward_ms: []const f64,
    /// Marginal target forward cost per row beyond `forward_ms.len`.
    forward_row_ms: f64,
    /// Fixed per-step overhead (logits, sampling, inter-step gap).
    base_ms: f64,
    /// Fixed cost paid once when `k > 0` (draft step launch).
    draft_ms: f64,
    /// Marginal cost per drafted token `k`.
    draft_token_ms: f64,
    /// Extra draft cost per request beyond the first.
    draft_request_ms: f64 = 0.0,
    /// Exposed host overhead on a drafting step.
    host_ms: f64 = 0.0,

    pub fn forward(self: *const StepCostModel, rows: u32) f64 {
        std.debug.assert(self.forward_ms.len > 0);
        const r: usize = @max(@as(usize, 1), @as(usize, rows));
        if (r <= self.forward_ms.len) return self.forward_ms[r - 1];
        const extra: f64 = @floatFromInt(r - self.forward_ms.len);
        return self.forward_ms[self.forward_ms.len - 1] + extra * self.forward_row_ms;
    }

    pub fn stepMs(self: *const StepCostModel, num_reqs: u32, k: u32) f64 {
        const n = @max(@as(u32, 1), num_reqs);
        var cost = self.forward(n * (1 + k)) + self.base_ms;
        if (k > 0) {
            cost += self.draft_ms +
                @as(f64, @floatFromInt(k)) * self.draft_token_ms +
                @as(f64, @floatFromInt(n - 1)) * self.draft_request_ms +
                self.host_ms;
        }
        return @max(cost, 1.0e-6);
    }

    /// Construct a linear fallback model when no per-(arch, tp, model) table is calibrated yet.
    pub fn initLinear(
        single_fwd: *const [1]f64,
        forward_row_ms: f64,
        base_ms: f64,
        draft_ms: f64,
        draft_token_ms: f64,
    ) StepCostModel {
        return .{
            .forward_ms = single_fwd[0..],
            .forward_row_ms = forward_row_ms,
            .base_ms = base_ms,
            .draft_ms = draft_ms,
            .draft_token_ms = draft_token_ms,
        };
    }
};

/// 4x Radeon PRO V620 (`gfx1030`, `TP=4/EP=4`) MTP=4 reference curve
/// fitted across 23 observed `(c=1..8, K=2..4)` decode step medians (RMSE 0.65 ms).
pub const v620_tp4_mtp_forward_ms = [_]f64{
    9.95,  11.77, 13.64, 15.60, 17.50, 19.45, 21.40, 23.38,
    25.36, 27.34, 29.32, 31.30, 33.28, 35.26, 37.24, 39.22,
};

pub const v620_tp4_mtp_cost: StepCostModel = .{
    .forward_ms = &v620_tp4_mtp_forward_ms,
    .forward_row_ms = 1.98,
    .base_ms = 1.10,
    .draft_ms = 1.85,
    .draft_token_ms = 1.45,
    .draft_request_ms = 0.25,
    .host_ms = 0.15,
};

/// Decayed conditional acceptance counts separating position 0 (`first_*`)
/// from pooled later positions (`rest_*`).
pub const Counts = struct {
    first_n: f64 = 0.0,
    first_a: f64 = 0.0,
    rest_n: f64 = 0.0,
    rest_a: f64 = 0.0,
    steps: u32 = 0,

    pub fn decay(self: *Counts, factor: f64) void {
        self.first_n *= factor;
        self.first_a *= factor;
        self.rest_n *= factor;
        self.rest_a *= factor;
    }

    pub fn add(self: *Counts, num_draft_tokens: u32, num_accepted: u32) void {
        self.steps +%= 1;
        self.first_n += 1.0;
        if (num_accepted >= 1) self.first_a += 1.0;
        const reached = @min(num_accepted + 1, num_draft_tokens);
        if (reached > 1) {
            self.rest_n += @floatFromInt(reached - 1);
        }
        if (num_accepted > 1) {
            self.rest_a += @floatFromInt(num_accepted - 1);
        }
    }
};

pub const AcceptanceEstimate = struct {
    first: f64,
    rest: f64,
};

/// Expected committed tokens for one verified step given `(p1, p_rest)` and draft count `k`:
/// `E[tokens] = 1 + p1 + p1 * p_rest + ... + p1 * p_rest^(k - 1)`.
pub fn expectedTokens(first: f64, rest: f64, k: u32) f64 {
    const p1 = if (std.math.isFinite(first)) std.math.clamp(first, 0.0, 1.0) else 0.0;
    const pr = if (std.math.isFinite(rest)) std.math.clamp(rest, 0.0, 1.0) else 0.0;
    var tokens: f64 = 1.0;
    var survive: f64 = 1.0;
    for (0..k) |i| {
        survive *= if (i == 0) p1 else pr;
        tokens += survive;
    }
    return tokens;
}

pub const SelectConfig = struct {
    stop_margin: f64 = 0.08,
    k_tolerance: f64 = 0.01,
    min_tokens: u32 = 0,
};

/// Select optimal `k` in `[min_tokens..cap]` maximizing `sum_i E[tokens_i(k)] / step_ms(n, k)`.
pub fn selectBestKFromEstimates(
    cost: *const StepCostModel,
    num_reqs: u32,
    cap: u32,
    estimates: []const AcceptanceEstimate,
    may_stop: bool,
    cfg: SelectConfig,
) u32 {
    if (num_reqs == 0 or cap == 0 or estimates.len == 0) return 0;
    const floor = @min(cfg.min_tokens, cap);
    const min_active = @max(floor, 1);

    var rate0: f64 = 0.0;
    const n_est: f64 = @floatFromInt(estimates.len);
    rate0 = n_est / cost.stepMs(num_reqs, 0);

    var best_k: u32 = min_active;
    var best_rate: f64 = -1.0;
    var rates_buf: [16]f64 = @splat(0.0);
    const bounded_cap = @min(cap, 15);

    var k: u32 = min_active;
    while (k <= bounded_cap) : (k += 1) {
        var exp_toks: f64 = 0.0;
        for (estimates) |e| {
            exp_toks += expectedTokens(e.first, e.rest, k);
        }
        const rate = exp_toks / cost.stepMs(num_reqs, k);
        rates_buf[k] = rate;
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }

    if (floor == 0 and may_stop and best_rate < rate0 * (1.0 - cfg.stop_margin)) {
        return 0;
    }

    // Prefer the smallest `k` within `k_tolerance` of the flat optimum.
    const thresh = best_rate * (1.0 - cfg.k_tolerance);
    k = min_active;
    while (k < best_k) : (k += 1) {
        if (rates_buf[k] >= thresh) return k;
    }
    return best_k;
}

/// Fixed-capacity, allocation-free per-request + engine-wide adaptive draft depth controller.
pub fn AdaptiveSpecTokens(comptime max_reqs: usize) type {
    return struct {
        const Self = @This();

        const Entry = struct {
            used: bool = false,
            req_id: u64 = 0,
            counts: Counts = .{},
        };

        cost: *const StepCostModel,
        decay: f64 = 0.90,
        prior_accept: f64 = 0.60,
        prior_weight: f64 = 6.0,
        engine_decay: f64 = 0.995,
        engine_weight: f64 = 20.0,
        stop_margin: f64 = 0.08,
        probe_interval: u32 = 32,
        min_steps: u32 = 4,
        k_tolerance: f64 = 0.01,
        min_tokens: u32 = 0,
        entries: [max_reqs]Entry = @splat(.{}),
        engine: Counts = .{},
        idle_steps: u32 = 0,

        fn findSlot(self: *const Self, req_id: u64) ?usize {
            for (&self.entries, 0..) |*e, i| {
                if (e.used and e.req_id == req_id) return i;
            }
            return null;
        }

        fn ensureSlot(self: *Self, req_id: u64) usize {
            if (self.findSlot(req_id)) |idx| return idx;
            for (&self.entries, 0..) |*e, i| {
                if (!e.used) {
                    e.* = .{ .used = true, .req_id = req_id, .counts = .{} };
                    return i;
                }
            }
            // Evict least-recently-used-like slot with fewest steps if saturated.
            var victim: usize = 0;
            var min_st: u32 = self.entries[0].counts.steps;
            for (self.entries[1..], 1..) |e, i| {
                if (e.counts.steps < min_st) {
                    min_st = e.counts.steps;
                    victim = i;
                }
            }
            self.entries[victim] = .{ .used = true, .req_id = req_id, .counts = .{} };
            return victim;
        }

        pub fn forget(self: *Self, req_id: u64) void {
            if (self.findSlot(req_id)) |idx| {
                self.entries[idx] = .{};
            }
        }

        pub fn observe(self: *Self, req_id: u64, num_draft_tokens: u32, num_accepted: u32) void {
            if (num_draft_tokens == 0) return;
            const idx = self.ensureSlot(req_id);
            self.entries[idx].counts.decay(self.decay);
            self.entries[idx].counts.add(num_draft_tokens, @min(num_accepted, num_draft_tokens));
            self.engine.decay(self.engine_decay);
            self.engine.add(num_draft_tokens, @min(num_accepted, num_draft_tokens));
        }

        pub fn engineAcceptance(self: *const Self) AcceptanceEstimate {
            const w = self.engine_weight;
            return .{
                .first = (self.engine.first_a + w * self.prior_accept) / (self.engine.first_n + w),
                .rest = (self.engine.rest_a + w * self.prior_accept) / (self.engine.rest_n + w),
            };
        }

        pub fn acceptance(self: *const Self, req_id: u64) AcceptanceEstimate {
            const c: Counts = if (self.findSlot(req_id)) |idx| self.entries[idx].counts else .{};
            const eng = self.engineAcceptance();
            const w = self.prior_weight;
            const first = (c.first_a + w * eng.first) / (c.first_n + w);
            const rest = (c.rest_a + w * (eng.rest + first) * 0.5) / (c.rest_n + w);
            return .{ .first = first, .rest = rest };
        }

        pub fn choose(self: *Self, req_ids: []const u64, cap: u32) u32 {
            if (req_ids.len == 0 or cap == 0) return 0;
            const n = @min(req_ids.len, max_reqs);
            var est_buf: [max_reqs]AcceptanceEstimate = undefined;
            var may_stop = true;
            for (req_ids[0..n], 0..) |rid, i| {
                est_buf[i] = self.acceptance(rid);
                const idx_opt = self.findSlot(rid);
                if (idx_opt == null or self.entries[idx_opt.?].counts.steps < self.min_steps) {
                    may_stop = false;
                }
            }
            var best_k = selectBestKFromEstimates(
                self.cost,
                @intCast(n),
                cap,
                est_buf[0..n],
                may_stop,
                .{
                    .stop_margin = self.stop_margin,
                    .k_tolerance = self.k_tolerance,
                    .min_tokens = self.min_tokens,
                },
            );
            if (best_k == 0) {
                self.idle_steps +%= 1;
                if (self.probe_interval > 0 and self.idle_steps >= self.probe_interval) {
                    best_k = 1;
                }
            }
            if (best_k > 0) self.idle_steps = 0;
            return best_k;
        }
    };
}

test "StepCostModel and expectedTokens match closed-form math" {
    try std.testing.expectApproxEqAbs(@as(f64, 9.95), v620_tp4_mtp_cost.forward(1), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 39.22 + 4.0 * 1.98), v620_tp4_mtp_cost.forward(20), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 + 0.8 + 0.8 * 0.5 + 0.8 * 0.25), expectedTokens(0.8, 0.5, 3), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), expectedTokens(0.9, 0.9, 0), 1e-9);
    // k=0 pays no draft overhead.
    try std.testing.expect(v620_tp4_mtp_cost.stepMs(1, 0) < v620_tp4_mtp_cost.stepMs(1, 1));
}

test "AdaptiveSpecTokens adapts depth up for high acceptance and respects min_tokens floor" {
    var ctrl = AdaptiveSpecTokens(16){
        .cost = &v620_tp4_mtp_cost,
        .min_tokens = 2,
    };
    const rids = [_]u64{101};
    // High-acceptance structured decode climbs to cap=4.
    for (0..12) |_| ctrl.observe(101, 4, 4);
    try std.testing.expectEqual(@as(u32, 4), ctrl.choose(&rids, 4));

    // Low-acceptance request drops to min_tokens floor (2), never below when cap >= 2.
    const low_rids = [_]u64{202};
    for (0..16) |_| ctrl.observe(202, 4, 0);
    try std.testing.expectEqual(@as(u32, 2), ctrl.choose(&low_rids, 4));
    // Floor clamps to cap when cap < min_tokens.
    try std.testing.expectEqual(@as(u32, 1), ctrl.choose(&low_rids, 1));

    // With min_tokens=0, sustained zero acceptance stops drafting and probes periodically.
    var stop_ctrl = AdaptiveSpecTokens(16){
        .cost = &v620_tp4_mtp_cost,
        .min_tokens = 0,
        .probe_interval = 4,
        .min_steps = 2,
    };
    for (0..16) |_| stop_ctrl.observe(303, 4, 0);
    const stop_rids = [_]u64{303};
    try std.testing.expectEqual(@as(u32, 0), stop_ctrl.choose(&stop_rids, 4));
    try std.testing.expectEqual(@as(u32, 0), stop_ctrl.choose(&stop_rids, 4));
    try std.testing.expectEqual(@as(u32, 0), stop_ctrl.choose(&stop_rids, 4));
    try std.testing.expectEqual(@as(u32, 1), stop_ctrl.choose(&stop_rids, 4));
    stop_ctrl.forget(303);
    try std.testing.expect(stop_ctrl.findSlot(303) == null);
}

/// Zero-allocation, zero-hardcoded-constant online EWMA cost estimator for
/// cold-expert-aware speculative continuation capping.
///
/// Learns `base_step_ms`, marginal `row_ms`, per-miss DMA cost `miss_ms`, and
/// `miss_per_row` purely from probed step telemetry. Remains neutral (returns
/// `max_k`) until calibrated with at least `min_observations` valid steps and
/// positive latency slope.
pub const ColdCostEstimator = struct {
    ewma_alpha: f64 = 0.20,
    min_observations: u32 = 2,
    base_step_ms: f64 = 0.0,
    row_ms: f64 = 0.0,
    miss_ms: f64 = 0.0,
    miss_per_row: f64 = 0.0,
    prev_rows: u32 = 0,
    prev_step_ms: f64 = 0.0,
    has_slope: bool = false,
    observations: u32 = 0,

    pub fn isCalibrated(self: *const ColdCostEstimator) bool {
        return self.observations >= self.min_observations and
            self.has_slope and
            std.math.isFinite(self.base_step_ms) and
            std.math.isFinite(self.row_ms) and
            (self.base_step_ms > 0.0 or self.row_ms > 0.0);
    }

    pub fn observeStep(
        self: *ColdCostEstimator,
        rows: u32,
        step_ms: f64,
        cold_misses: u32,
        h2d_ms: f64,
    ) void {
        if (rows == 0 or !std.math.isFinite(step_ms) or step_ms <= 0.0) return;
        const a = std.math.clamp(self.ewma_alpha, 0.01, 1.0);
        const r_f: f64 = @floatFromInt(rows);

        if (self.prev_rows > 0 and self.prev_rows != rows and self.prev_step_ms > 0.0) {
            const dr: f64 = @floatFromInt(@as(i64, rows) - @as(i64, self.prev_rows));
            const raw_slope = (step_ms - self.prev_step_ms) / dr;
            if (std.math.isFinite(raw_slope) and raw_slope >= 0.0) {
                const max_slope = step_ms / r_f;
                const slope = @min(raw_slope, max_slope);
                const raw_base = @max(0.0, step_ms - slope * r_f);
                if (!self.has_slope) {
                    self.row_ms = slope;
                    self.base_step_ms = raw_base;
                    self.has_slope = true;
                } else {
                    self.row_ms = (1.0 - a) * self.row_ms + a * slope;
                    self.base_step_ms = (1.0 - a) * self.base_step_ms + a * raw_base;
                }
            }
        }
        self.prev_rows = rows;
        self.prev_step_ms = step_ms;

        const mpr = @as(f64, @floatFromInt(cold_misses)) / r_f;
        if (self.observations == 0) {
            self.miss_per_row = mpr;
        } else {
            self.miss_per_row = (1.0 - a) * self.miss_per_row + a * mpr;
        }

        if (cold_misses > 0 and std.math.isFinite(h2d_ms) and h2d_ms > 0.0) {
            const per_miss = h2d_ms / @as(f64, @floatFromInt(cold_misses));
            if (self.miss_ms <= 0.0) {
                self.miss_ms = per_miss;
            } else {
                self.miss_ms = (1.0 - a) * self.miss_ms + a * per_miss;
            }
        }

        self.observations +|= 1;
    }

    /// Expected step wall time (ms) for `k` drafted tokens (`r = 1 + k` verified rows).
    /// When `cold_pool_n > 0` and cold-miss DMA has been observed, models distinct
    /// cold expert misses with occupancy concavity `N * (1 - (1 - p)^r)`.
    /// Returns `null` while uncalibrated.
    pub fn expectedStepMs(self: *const ColdCostEstimator, k: u32, cold_pool_n: u32) ?f64 {
        if (!self.isCalibrated()) return null;
        const r: f64 = @floatFromInt(@as(u64, k) + 1);
        const total = if (cold_pool_n > 0 and self.miss_ms > 0.0 and self.miss_per_row > 0.0) blk: {
            const pool_f: f64 = @floatFromInt(cold_pool_n);
            const p_cold = std.math.clamp(self.miss_per_row / pool_f, 0.0, 1.0);
            const e_cold = pool_f * (1.0 - std.math.pow(f64, 1.0 - p_cold, r));
            const compute_row_ms = @max(0.0, self.row_ms - self.miss_per_row * self.miss_ms);
            break :blk self.base_step_ms + r * compute_row_ms + e_cold * self.miss_ms;
        } else self.base_step_ms + r * self.row_ms;
        return @max(total, 1.0e-6);
    }
};

pub const ColdCapConfig = struct {
    min_k: u32 = 1,
    max_k: u32 = 7,
    /// Number of cold experts in the offloaded pool per rank/layer (`0` = linear miss cost).
    cold_pool_n: u32 = 0,
    /// Weight assigned to empirical acceptance prior when shrinking shortlist `q_j`.
    /// `0.0` trusts `q_j` directly; positive values shrink toward `(emp_first, emp_rest)`.
    prior_weight: f64 = 0.0,
    /// Prefer the smallest `k` within this relative tolerance of the optimum rate.
    k_tolerance: f64 = 0.005,
};

/// Beta-conjugate posterior mean combining a quantized shortlist confidence `raw_q16`
/// (`0..65535`) with an online empirical acceptance probability `emp`.
/// Invalid sentinel values (`> 65535`) return `0.0`.
pub fn calibratedAcceptProb(raw_q16: u32, emp: f64, prior_weight: f64) f64 {
    if (raw_q16 > 65535) return 0.0;
    const q: f64 = @as(f64, @floatFromInt(raw_q16)) / 65535.0;
    const pw = if (std.math.isFinite(prior_weight) and prior_weight > 0.0) prior_weight else 0.0;
    if (pw == 0.0) return q;
    const p = if (std.math.isFinite(emp)) std.math.clamp(emp, 0.0, 1.0) else q;
    return std.math.clamp((pw * p + q) / (pw + 1.0), 0.0, 1.0);
}

/// Select the lossless speculative continuation cap `k*` in `[min_k..max_k]`
/// maximizing `E[committed_tokens(k)] / E[step_ms(k)]` using online probed step
/// costs and per-position Bayesian-calibrated acceptance probabilities.
///
/// Only ever chooses how many draft tokens to verify; the target model still
/// validates every emitted token identically.
pub fn selectColdCostCap(
    est: *const ColdCostEstimator,
    probs_q16: []const u32,
    emp_first: f64,
    emp_rest: f64,
    cfg: ColdCapConfig,
) u32 {
    const hi_bound = @min(cfg.max_k, @as(u32, @intCast(probs_q16.len + 1)));
    const lo = @min(cfg.min_k, hi_bound);
    if (lo == 0 and hi_bound == 0) return 0;
    if (hi_bound <= lo) return lo;
    if (!est.isCalibrated()) return hi_bound;

    // Position 0 (first draft token) is always included when lo >= 1.
    var exp_toks: f64 = 1.0;
    var survive: f64 = 1.0;
    var best_k: u32 = lo;
    var best_rate: f64 = -1.0;
    var rates_buf: [16]f64 = @splat(0.0);
    const bounded_hi = @min(hi_bound, 15);

    var k: u32 = 1;
    while (k <= bounded_hi) : (k += 1) {
        const p_step: f64 = if (k == 1)
            if (std.math.isFinite(emp_first)) std.math.clamp(emp_first, 0.0, 1.0) else 1.0
        else
            calibratedAcceptProb(probs_q16[k - 2], emp_rest, cfg.prior_weight);
        survive *= p_step;
        exp_toks += survive;
        if (k < lo) continue;
        const step_ms = est.expectedStepMs(k, cfg.cold_pool_n) orelse return hi_bound;
        const rate = exp_toks / step_ms;
        rates_buf[k] = rate;
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }

    const tol = if (std.math.isFinite(cfg.k_tolerance) and cfg.k_tolerance >= 0.0) cfg.k_tolerance else 0.0;
    const thresh = best_rate * (1.0 - tol);
    var cand: u32 = lo;
    while (cand < best_k) : (cand += 1) {
        if (rates_buf[cand] >= thresh) return cand;
    }
    return best_k;
}

test "ColdCostEstimator stays neutral until calibrated and ignores invalid samples" {
    var est: ColdCostEstimator = .{};
    const probs = [_]u32{ 10000, 10000, 10000, 10000, 10000, 10000 };
    try std.testing.expect(!est.isCalibrated());
    try std.testing.expect(est.expectedStepMs(4, 0) == null);
    // Uncalibrated estimator returns max_k without assuming any hardware curve.
    try std.testing.expectEqual(@as(u32, 7), selectColdCostCap(&est, &probs, 0.5, 0.5, .{ .min_k = 1, .max_k = 7 }));

    // Invalid inputs never poison calibration.
    est.observeStep(0, 10.0, 0, 0.0);
    est.observeStep(4, std.math.nan(f64), 2, 1.0);
    est.observeStep(4, -5.0, 2, 1.0);
    try std.testing.expect(!est.isCalibrated());

    // Two distinct valid row counts calibrate base + marginal row slope.
    est.observeStep(2, 12.0, 2, 4.0);
    est.observeStep(6, 20.0, 6, 12.0);
    try std.testing.expect(est.isCalibrated());
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), est.base_step_ms, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), est.row_ms, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), est.miss_ms, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), est.miss_per_row, 1e-6);
}

test "selectColdCostCap shortens weak speculative tails under high cold DMA and respects min_k" {
    // High per-row cold DMA cost: base=2ms, marginal=6ms/row (all DMA).
    var cold_est: ColdCostEstimator = .{ .ewma_alpha = 1.0 };
    cold_est.observeStep(1, 8.0, 1, 6.0);
    cold_est.observeStep(5, 32.0, 5, 30.0);

    // High confidence first 2 corrected drafts, sharp drop at slot 3.
    const probs = [_]u32{ 62000, 60000, 6000, 50000, 50000, 50000 };
    const cold_cap = selectColdCostCap(&cold_est, &probs, 0.90, 0.80, .{ .min_k = 1, .max_k = 7 });
    try std.testing.expect(cold_cap <= 3);
    try std.testing.expect(cold_cap >= 1);

    // Low marginal cost (warm cache): base=10ms, marginal=0.2ms/row keeps deeper drafts.
    var warm_est: ColdCostEstimator = .{ .ewma_alpha = 1.0 };
    warm_est.observeStep(1, 10.2, 0, 0.0);
    warm_est.observeStep(5, 11.0, 0, 0.0);
    const strong = [_]u32{ 62000, 60000, 58000, 55000, 52000, 50000 };
    const warm_cap = selectColdCostCap(&warm_est, &strong, 0.95, 0.85, .{ .min_k = 1, .max_k = 7 });
    try std.testing.expect(warm_cap > cold_cap);
    try std.testing.expectEqual(@as(u32, 7), warm_cap);

    // Invalid sentinel probability (> 65535) forces zero acceptance at that slot.
    try std.testing.expectEqual(@as(f64, 0.0), calibratedAcceptProb(65536, 0.9, 4.0));
    const sentinel = [_]u32{ 65535, 65536, 65535, 65535, 65535, 65535 };
    try std.testing.expectEqual(@as(u32, 2), selectColdCostCap(&warm_est, &sentinel, 0.95, 0.95, .{ .min_k = 1, .max_k = 7 }));

    // Occupancy concavity gives strictly lower expected step time than linear cold cost at large k.
    const lin_ms = cold_est.expectedStepMs(6, 0).?;
    const occ_ms = cold_est.expectedStepMs(6, 16).?;
    try std.testing.expect(occ_ms < lin_ms);
    try std.testing.expect(occ_ms >= cold_est.expectedStepMs(0, 16).?);
}
