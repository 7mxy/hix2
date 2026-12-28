const std = @import("std");
const abi = @import("abi");
const spec = @import("spec.zig");

pub const StepDepthDecision = struct {
    active_k: u32,
    is_probe: bool,
    in_bypass: bool,
};

pub const VerifyBudgetStepDecision = struct {
    depth: StepDepthDecision,
    expert_budget: u32,
    is_relaxed_budget: bool,
};

/// Training-free AdaEDL acceptance lower bound: `1 - H / ln(V)`, clamped to `[0, 1]`.
/// Returns `0.0` defensively for degenerate `vocab_size <= 1` or non-finite entropy.
pub fn adaEdlAcceptLowerBound(entropy: f64, vocab_size: usize) f64 {
    if (vocab_size <= 1) return 0.0;
    if (!std.math.isFinite(entropy)) return 0.0;
    const ln_v = @log(@as(f64, @floatFromInt(vocab_size)));
    if (ln_v <= 0.0 or !std.math.isFinite(ln_v)) return 0.0;
    const h = std.math.clamp(entropy, 0.0, ln_v);
    return std.math.clamp(1.0 - (h / ln_v), 0.0, 1.0);
}

/// Pure, zero-alloc AdaEDL early draft-stop predicate.
/// Stops drafting when entropy is non-finite, exceeds an optional calibrated
/// `max_entropy_threshold`, or drives the lower bound `1 - H / ln(V)` below `min_accept_bound`.
pub fn shouldStopDraftByEntropy(
    entropy: f64,
    vocab_size: usize,
    min_accept_bound: f64,
    max_entropy_threshold: ?f64,
) bool {
    if (!std.math.isFinite(entropy)) return true;
    if (max_entropy_threshold) |thr| {
        if (std.math.isNan(thr)) return true;
        if (entropy >= thr) return true;
    }
    if (std.math.isNan(min_accept_bound)) return true;
    return adaEdlAcceptLowerBound(entropy, vocab_size) < min_accept_bound;
}

/// Graph-friendly adaptive speculative depth controller built atop `spec.AdaptiveSpecSchedule`.
/// Adds block-mask capacity clamping (`<= HIX2_SPEC_MAX_BLOCK_M - 1`), upward hysteresis
/// (to avoid thrashing captured AQL graph `active_k` shapes on noisy tokens), and direct
/// ingestion of the 16-byte GPU `Hix2SpecVerifyDecision`.
pub const DepthController = struct {
    sched: spec.AdaptiveSpecSchedule,
    block_mask_cap_k: u32 = abi.HIX2_SPEC_MAX_BLOCK_M - 1,
    last_active_k: u32 = 0,
    steps_since_change: u32 = 0,
    min_hold_steps: u32 = 4,

    pub fn init(
        max_draft: u32,
        block_mask_cap_m: u32,
        initial_ema: f64,
        cooldown_interval: u32,
        probe_backoff_max: u5,
        min_hold_steps: u32,
    ) DepthController {
        const cap_k: u32 = if (block_mask_cap_m > 1)
            @min(block_mask_cap_m - 1, abi.HIX2_SPEC_MAX_BLOCK_M - 1)
        else
            0;
        const eff_max = @min(max_draft, cap_k);
        return .{
            .sched = .{
                .max_draft = eff_max,
                .ema_accept = initial_ema,
                .initial_ema = initial_ema,
                .cooldown_interval = cooldown_interval,
                .probe_k = 1,
                .probe_backoff_max = probe_backoff_max,
            },
            .block_mask_cap_k = cap_k,
            .last_active_k = 0,
            .steps_since_change = min_hold_steps,
            .min_hold_steps = min_hold_steps,
        };
    }

    pub fn selectStepDepth(self: *DepthController, batch_size: u32) StepDepthDecision {
        const raw_k = @min(self.sched.stepSelectK(batch_size), self.block_mask_cap_k);
        const is_probe = self.sched.depth0_bypass and raw_k > 0;

        // Always allow immediate drop (0 or lower K) and immediate probes so low-accept
        // bursts shed wasted draft work immediately; gate upward ramps by min_hold_steps.
        var chosen = raw_k;
        if (!is_probe and raw_k > self.last_active_k and self.last_active_k > 0 and
            self.steps_since_change < self.min_hold_steps)
        {
            chosen = self.last_active_k;
            self.steps_since_change +|= 1;
        } else if (chosen != self.last_active_k) {
            self.last_active_k = chosen;
            self.steps_since_change = 0;
        } else {
            self.steps_since_change +|= 1;
        }

        return .{
            .active_k = chosen,
            .is_probe = is_probe,
            .in_bypass = self.sched.depth0_bypass,
        };
    }

    /// AdaEDL-aware step depth selection: immediately drops to `active_k = 0` when
    /// `shouldStopDraftByEntropy` triggers, while preserving `min_hold_steps`
    /// hysteresis on upward `active_k` transitions.
    pub fn selectStepDepthWithEntropy(
        self: *DepthController,
        batch_size: u32,
        draft_entropy: f64,
        vocab_size: usize,
        min_accept_bound: f64,
        max_entropy_threshold: ?f64,
    ) StepDepthDecision {
        if (shouldStopDraftByEntropy(draft_entropy, vocab_size, min_accept_bound, max_entropy_threshold)) {
            if (self.last_active_k != 0) {
                self.last_active_k = 0;
                self.steps_since_change = 0;
            } else {
                self.steps_since_change +|= 1;
            }
            return .{
                .active_k = 0,
                .is_probe = false,
                .in_bypass = self.sched.depth0_bypass,
            };
        }
        return self.selectStepDepth(batch_size);
    }

    /// Pure MoE-Spec integration helper pairing `DepthController`'s step depth
    /// (preserving `min_hold_steps` hysteresis on upward `active_k` transitions)
    /// with a per-layer unique-expert verification capacity budget `B <= n_experts`.
    ///
    /// - When speculation is inactive (`active_k == 0`) or `relaxed_budget == null`,
    ///   returns lossless `n_experts`.
    /// - When `relaxed_budget` is provided while speculating, clamps to `min(b, n_experts)`
    ///   without disturbing `min_hold_steps` or `last_active_k`.
    pub fn selectStepDepthWithExpertBudget(
        self: *DepthController,
        batch_size: u32,
        n_experts: u32,
        relaxed_budget: ?u32,
    ) VerifyBudgetStepDecision {
        const depth = self.selectStepDepth(batch_size);
        if (n_experts == 0 or depth.active_k == 0 or relaxed_budget == null) {
            return .{
                .depth = depth,
                .expert_budget = n_experts,
                .is_relaxed_budget = false,
            };
        }
        const b = @min(relaxed_budget.?, n_experts);
        return .{
            .depth = depth,
            .expert_budget = b,
            .is_relaxed_budget = b < n_experts,
        };
    }

    pub fn observeDecision(self: *DepthController, dec: abi.Hix2SpecVerifyDecision, drafted_k: u32) void {
        if ((dec.flags & abi.HIX2_SPEC_DEC_OK) == 0) return;
        const capped_acc = @min(dec.n_accepted, drafted_k);
        self.sched.observe(capped_acc, drafted_k);
    }

    pub fn resetForRequest(self: *DepthController, prior: ?*const spec.SpecPriorTracker) void {
        if (prior) |p| {
            self.sched.seedFromPrior(p);
        } else {
            self.sched.resetForRequest();
        }
        self.last_active_k = 0;
        self.steps_since_change = self.min_hold_steps;
    }

    pub fn retireIntoPrior(self: *const DepthController, prior: *spec.SpecPriorTracker) void {
        self.sched.observeRetire(prior);
    }
};

test "depth_controller enforces mask cap, hysteresis, bypass backoff, and GPU decision ingestion" {
    var ctrl = DepthController.init(16, 8, 0.72, 4, 2, 3);
    try std.testing.expectEqual(@as(u32, 7), ctrl.sched.max_draft); // min(16, 8-1)

    const d0 = ctrl.selectStepDepth(1);
    try std.testing.expectEqual(@as(u32, 5), d0.active_k);
    try std.testing.expect(!d0.is_probe);

    // Concurrency >= 4 disables speculation cleanly.
    const db4 = ctrl.selectStepDepth(4);
    try std.testing.expectEqual(@as(u32, 0), db4.active_k);

    // Collapse via invalid GPU decision must be ignored.
    const bad_dec = abi.Hix2SpecVerifyDecision{
        .n_accepted = 0,
        .bonus_or_fix_tok = 0,
        .commit_bank_idx = 0,
        .flags = abi.HIX2_SPEC_DEC_INVALID_INPUT,
    };
    ctrl.observeDecision(bad_dec, 5);
    try std.testing.expectEqual(@as(f64, 0.72), ctrl.sched.ema_accept);

    // Collapse via valid zero-accept decisions triggers immediate depth-0 bypass + backoff.
    const zero_dec = abi.Hix2SpecVerifyDecision{
        .n_accepted = 0,
        .bonus_or_fix_tok = 7,
        .commit_bank_idx = 0,
        .flags = abi.HIX2_SPEC_DEC_OK,
    };
    for (0..25) |_| ctrl.observeDecision(zero_dec, 5);
    try std.testing.expectEqual(@as(u32, 0), ctrl.selectStepDepth(1).active_k);
    try std.testing.expect(ctrl.sched.depth0_bypass);
    try std.testing.expectEqual(@as(u32, 0), ctrl.selectStepDepth(1).active_k);
    try std.testing.expectEqual(@as(u32, 0), ctrl.selectStepDepth(1).active_k);
    const probe = ctrl.selectStepDepth(1);
    try std.testing.expectEqual(@as(u32, 1), probe.active_k);
    try std.testing.expect(probe.is_probe);

    // Failed probe backs off cooldown interval from 4 -> 8.
    ctrl.observeDecision(zero_dec, 1);
    try std.testing.expectEqual(@as(u32, 8), ctrl.sched.effectiveProbeInterval());

    // Hysteresis prevents immediate jump above last_active_k after a single hold step.
    ctrl.resetForRequest(null);
    ctrl.sched.ema_accept = 0.60; // selects K=4
    try std.testing.expectEqual(@as(u32, 4), ctrl.selectStepDepth(1).active_k);
    ctrl.sched.ema_accept = 0.90; // raw selects K=7, held at 4 until min_hold_steps elapsed
    try std.testing.expectEqual(@as(u32, 4), ctrl.selectStepDepth(1).active_k);
    try std.testing.expectEqual(@as(u32, 4), ctrl.selectStepDepth(1).active_k);
    try std.testing.expectEqual(@as(u32, 4), ctrl.selectStepDepth(1).active_k);
    try std.testing.expectEqual(@as(u32, 7), ctrl.selectStepDepth(1).active_k);
}

test "depth_controller AdaEDL entropy lower bound edge cases, monotonicity, and min_hold_steps >= 4" {
    const V: usize = 32_000;
    const ln_v = @log(@as(f64, @floatFromInt(V)));

    // Edge cases: degenerate vocab_size <= 1 and non-finite entropy.
    try std.testing.expectEqual(@as(f64, 0.0), adaEdlAcceptLowerBound(0.0, 0));
    try std.testing.expectEqual(@as(f64, 0.0), adaEdlAcceptLowerBound(0.0, 1));
    try std.testing.expectEqual(@as(f64, 0.0), adaEdlAcceptLowerBound(std.math.nan(f64), V));
    try std.testing.expectEqual(@as(f64, 0.0), adaEdlAcceptLowerBound(std.math.inf(f64), V));
    try std.testing.expectEqual(@as(f64, 0.0), adaEdlAcceptLowerBound(-std.math.inf(f64), V));

    // Clamping: negative entropy -> 1.0, entropy >= ln(V) -> 0.0.
    try std.testing.expectEqual(@as(f64, 1.0), adaEdlAcceptLowerBound(-1e-6, V));
    try std.testing.expectEqual(@as(f64, 1.0), adaEdlAcceptLowerBound(0.0, V));
    try std.testing.expectEqual(@as(f64, 0.0), adaEdlAcceptLowerBound(ln_v, V));
    try std.testing.expectEqual(@as(f64, 0.0), adaEdlAcceptLowerBound(ln_v * 2.5, V));
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), adaEdlAcceptLowerBound(0.5 * ln_v, V), 1e-12);

    // Monotonicity across [0, ln(V)].
    var prev = adaEdlAcceptLowerBound(0.0, V);
    for (1..101) |step| {
        const h = ln_v * (@as(f64, @floatFromInt(step)) / 100.0);
        const cur = adaEdlAcceptLowerBound(h, V);
        try std.testing.expect(cur <= prev);
        try std.testing.expect(cur >= 0.0 and cur <= 1.0);
        prev = cur;
    }

    // Stop predicate behavior & calibrated entropy threshold.
    try std.testing.expect(!shouldStopDraftByEntropy(0.0, V, 0.5, null));
    try std.testing.expect(!shouldStopDraftByEntropy(0.5 * ln_v, V, 0.5, null));
    try std.testing.expect(shouldStopDraftByEntropy(0.5 * ln_v + 1e-6, V, 0.5, null));
    try std.testing.expect(shouldStopDraftByEntropy(ln_v, V, 0.5, null));
    try std.testing.expect(shouldStopDraftByEntropy(std.math.nan(f64), V, 0.0, null));
    try std.testing.expect(shouldStopDraftByEntropy(std.math.inf(f64), V, 0.0, null));
    try std.testing.expect(shouldStopDraftByEntropy(-std.math.inf(f64), V, 0.0, null));
    try std.testing.expect(shouldStopDraftByEntropy(0.0, 1, 0.1, null));
    try std.testing.expect(shouldStopDraftByEntropy(0.9, V, 0.0, 0.8));
    try std.testing.expect(!shouldStopDraftByEntropy(0.7, V, 0.0, 0.8));
    try std.testing.expect(shouldStopDraftByEntropy(0.5, V, 0.0, std.math.nan(f64)));

    // Default min_hold_steps is >= 4 and gates upward active_k ramps for 4 steps.
    var ctrl = DepthController.init(16, 8, 0.60, 4, 2, 4);
    try std.testing.expect(ctrl.min_hold_steps >= 4);
    try std.testing.expectEqual(@as(u32, 4), ctrl.selectStepDepthWithEntropy(1, 0.5, V, 0.5, null).active_k);
    ctrl.sched.ema_accept = 0.90; // raw wants K=7
    for (0..4) |_| {
        try std.testing.expectEqual(@as(u32, 4), ctrl.selectStepDepthWithEntropy(1, 0.5, V, 0.5, null).active_k);
    }
    try std.testing.expectEqual(@as(u32, 7), ctrl.selectStepDepthWithEntropy(1, 0.5, V, 0.5, null).active_k);

    // High entropy drops immediately to 0 without waiting for hysteresis.
    const stop_dec = ctrl.selectStepDepthWithEntropy(1, ln_v, V, 0.5, null);
    try std.testing.expectEqual(@as(u32, 0), stop_dec.active_k);
    try std.testing.expect(!stop_dec.is_probe);
}

test "depth_controller selectStepDepthWithExpertBudget preserves min_hold_steps stability" {
    var ctrl = DepthController.init(16, 8, 0.60, 4, 2, 4);

    // Speculating at K=4 with relaxed expert budget 32/256.
    const d0 = ctrl.selectStepDepthWithExpertBudget(1, 256, 32);
    try std.testing.expectEqual(@as(u32, 4), d0.depth.active_k);
    try std.testing.expectEqual(@as(u32, 32), d0.expert_budget);
    try std.testing.expect(d0.is_relaxed_budget);

    // Upward jump to K=7 is held for min_hold_steps=4 even when expert budget changes.
    ctrl.sched.ema_accept = 0.90;
    const d1 = ctrl.selectStepDepthWithExpertBudget(1, 256, 64);
    try std.testing.expectEqual(@as(u32, 4), d1.depth.active_k);
    try std.testing.expectEqual(@as(u32, 64), d1.expert_budget);
    try std.testing.expect(d1.is_relaxed_budget);
    const d2 = ctrl.selectStepDepthWithExpertBudget(1, 256, null);
    try std.testing.expectEqual(@as(u32, 4), d2.depth.active_k);
    try std.testing.expectEqual(@as(u32, 256), d2.expert_budget);
    try std.testing.expect(!d2.is_relaxed_budget);
    const d3 = ctrl.selectStepDepthWithExpertBudget(1, 256, 512);
    try std.testing.expectEqual(@as(u32, 4), d3.depth.active_k);
    try std.testing.expectEqual(@as(u32, 256), d3.expert_budget);
    try std.testing.expect(!d3.is_relaxed_budget);
    const d4 = ctrl.selectStepDepthWithExpertBudget(1, 256, 0);
    try std.testing.expectEqual(@as(u32, 4), d4.depth.active_k);
    try std.testing.expectEqual(@as(u32, 0), d4.expert_budget);
    try std.testing.expect(d4.is_relaxed_budget);

    // After 4 hold steps, K=7 unlocks cleanly.
    const d5 = ctrl.selectStepDepthWithExpertBudget(1, 256, 48);
    try std.testing.expectEqual(@as(u32, 7), d5.depth.active_k);
    try std.testing.expectEqual(@as(u32, 48), d5.expert_budget);
    try std.testing.expect(d5.is_relaxed_budget);

    // High concurrency (batch_size >= 4) disables speculation and restores lossless budget.
    const db = ctrl.selectStepDepthWithExpertBudget(4, 256, 32);
    try std.testing.expectEqual(@as(u32, 0), db.depth.active_k);
    try std.testing.expectEqual(@as(u32, 256), db.expert_budget);
    try std.testing.expect(!db.is_relaxed_budget);
}
