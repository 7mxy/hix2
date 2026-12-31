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
