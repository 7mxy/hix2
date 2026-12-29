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

/// Minimum upward/non-emergency hold window enforced by `SmartSpecController`
/// to keep captured `AqlGraph` shapes stable across noisy acceptance traces.
pub const MIN_SMARTSPEC_HOLD_STEPS: u32 = 4;

pub const SmartSpecConfig = struct {
    max_draft: u32 = 7,
    block_mask_cap_m: u32 = abi.HIX2_SPEC_MAX_BLOCK_M,
    is_sparse_moe: bool = false,
    initial_ema_accept: f64 = 0.72,
    accept_decay: f64 = 0.85,
    min_accept_ema: f64 = 0.35,
    /// Initial per-step draft-to-verify cost ratio (`draft_ms / verify_ms`).
    initial_draft_cost_ratio: f64 = 0.08,
    cost_decay: f64 = 0.85,
    /// Marginal per-token verify overhead fraction (scaled by `batch_size`).
    verify_overhead_per_tok: f64 = 0.06,
    /// Minimum expected speedup over `k = 0` baseline required to speculate.
    min_speedup: f64 = 1.05,
    /// Relative goodput gain required to step up to a larger `active_k`.
    upward_margin: f64 = 0.03,
    /// Relative goodput gain required for non-emergency step-down between `k > 0`.
    downward_margin: f64 = 0.03,
    /// Hysteresis hold window (clamped to `>= MIN_SMARTSPEC_HOLD_STEPS`).
    min_hold_steps: u32 = MIN_SMARTSPEC_HOLD_STEPS,
    /// Optional per-step latency SLO ceiling in milliseconds.
    slo_itl_budget_ms: ?f64 = null,
    /// Initial baseline verify step latency in milliseconds (used when `slo_itl_budget_ms` is set).
    initial_verify_ms: f64 = 0.0,
    /// When true, models single-pass parallel drafting (DFlash2/DSpine) with constant draft cost for `k >= 1`.
    parallel_draft: bool = false,
    /// Optional tighter MoESD / runtime capacity cap applied atop the batch ceiling.
    moesd_cap_override: ?u32 = null,
    /// Optional probe interval after collapsing to `0` at small batch (`0` disables probes for strict stability).
    probe_interval: u32 = 0,
};

pub const SmartSpecDecision = struct {
    active_k: u32,
    optimal_k: u32,
    cap_k: u32,
    expected_goodput: f64,
    baseline_goodput: f64,
    held_by_hysteresis: bool,
    is_probe: bool,
};

/// Closed-loop goodput-optimal speculative depth controller (SmartSpec / TurboSpec,
/// arXiv:2406.14066). Balances EWMA acceptance rate, EWMA draft-vs-verify cost ratio,
/// batch-size/MoESD ceilings, optional ITL SLO budget, and `min_hold_steps >= 4`
/// hysteresis with zero allocations and strict determinism.
pub const SmartSpecController = struct {
    cfg: SmartSpecConfig,
    max_k: u32,
    min_hold_steps: u32,
    ema_accept: f64,
    ema_draft_cost_ratio: f64,
    ema_verify_ms: f64,
    last_active_k: u32 = 0,
    steps_since_change: u32,
    cooldown_steps: u32 = 0,
    has_decided: bool = false,
    verify_steps: u32 = 0,

    pub fn init(cfg: SmartSpecConfig) SmartSpecController {
        const mask_cap_k: u32 = if (cfg.block_mask_cap_m > 1)
            @min(cfg.block_mask_cap_m - 1, abi.HIX2_SPEC_MAX_BLOCK_M - 1)
        else
            0;
        const max_k = @min(cfg.max_draft, mask_cap_k);
        const hold = @max(MIN_SMARTSPEC_HOLD_STEPS, cfg.min_hold_steps);
        const init_acc = sanitizeUnit(cfg.initial_ema_accept, 0.0);
        const init_ratio = sanitizeNonNeg(cfg.initial_draft_cost_ratio, 0.08, 16.0);
        const init_vms = sanitizeNonNeg(cfg.initial_verify_ms, 0.0, 1.0e6);
        return .{
            .cfg = cfg,
            .max_k = max_k,
            .min_hold_steps = hold,
            .ema_accept = init_acc,
            .ema_draft_cost_ratio = init_ratio,
            .ema_verify_ms = init_vms,
            .steps_since_change = hold,
        };
    }

    /// Maximum legal draft depth respecting `max_draft`, `block_mask_cap_m`,
    /// dense vs sparse-MoE (`MoESD`) batch-size ceilings, and `moesd_cap_override`.
    pub fn maxAllowedK(self: *const SmartSpecController, batch_size: u32) u32 {
        if (batch_size == 0 or self.max_k == 0) return 0;
        const batch_cap: u32 = if (self.cfg.is_sparse_moe) blk: {
            if (batch_size <= 1) break :blk self.max_k;
            if (batch_size == 2) break :blk 3;
            if (batch_size == 3) break :blk 2;
            if (batch_size <= 7) break :blk 2;
            break :blk 0;
        } else blk: {
            if (batch_size <= 1) break :blk self.max_k;
            if (batch_size == 2) break :blk 3;
            if (batch_size == 3) break :blk 2;
            break :blk 0;
        };
        var cap = @min(self.max_k, batch_cap);
        if (self.cfg.moesd_cap_override) |ov| cap = @min(cap, ov);
        return cap;
    }

    /// Normalized relative step cost (baseline `k = 0` verify step = `1.0`).
    pub fn relativeStepCost(self: *const SmartSpecController, k: u32, batch_size: u32) f64 {
        if (k == 0) return 1.0;
        const k_f: f64 = @floatFromInt(k);
        const bs_f: f64 = @floatFromInt(@max(@as(u32, 1), batch_size));
        const ratio = sanitizeNonNeg(self.ema_draft_cost_ratio, 16.0, 16.0);
        const v_ovh = sanitizeNonNeg(self.cfg.verify_overhead_per_tok, 16.0, 16.0);
        const draft_cost = if (self.cfg.parallel_draft) ratio else ratio * k_f;
        const verify_cost = 1.0 + v_ovh * k_f * bs_f;
        return verify_cost + draft_cost;
    }

    /// Expected committed tokens per verify step under geometric acceptance rate `alpha`.
    pub fn expectedTokens(k: u32, alpha_in: f64) f64 {
        const alpha = sanitizeUnit(alpha_in, 0.0);
        var acc: f64 = 1.0;
        var p: f64 = 1.0;
        for (0..k) |_| {
            p *= alpha;
            acc += p;
        }
        return acc;
    }

    /// Goodput (expected tokens per normalized step time) for draft depth `k`.
    pub fn goodputForK(self: *const SmartSpecController, k: u32, batch_size: u32) f64 {
        if (k == 0) return 1.0;
        const cost = self.relativeStepCost(k, batch_size);
        if (!std.math.isFinite(cost) or cost <= 0.0) return 0.0;
        return expectedTokens(k, self.ema_accept) / cost;
    }

    fn withinSlo(self: *const SmartSpecController, k: u32, batch_size: u32) bool {
        if (k == 0) return true;
        const budget = self.cfg.slo_itl_budget_ms orelse return true;
        if (!std.math.isFinite(budget) or budget <= 0.0) return false;
        if (self.ema_verify_ms <= 0.0 or !std.math.isFinite(self.ema_verify_ms)) return false;
        return self.ema_verify_ms * self.relativeStepCost(k, batch_size) <= budget;
    }

    /// Computes the unconstrained (pre-hysteresis) goodput-optimal `active_k` within `cap_k`.
    pub fn selectOptimalK(self: *const SmartSpecController, batch_size: u32) struct {
        optimal_k: u32,
        cap_k: u32,
        best_goodput: f64,
    } {
        const cap_k = self.maxAllowedK(batch_size);
        if (cap_k == 0 or !std.math.isFinite(self.ema_accept) or self.ema_accept < self.cfg.min_accept_ema) {
            return .{ .optimal_k = 0, .cap_k = cap_k, .best_goodput = 1.0 };
        }
        const min_spd = if (std.math.isFinite(self.cfg.min_speedup) and self.cfg.min_speedup > 1.0)
            self.cfg.min_speedup
        else
            1.0;

        var best_k: u32 = 0;
        var best_g: f64 = 1.0;
        var k: u32 = 1;
        while (k <= cap_k) : (k += 1) {
            if (!self.withinSlo(k, batch_size)) continue;
            const g = self.goodputForK(k, batch_size);
            if (g >= min_spd and g > best_g) {
                best_g = g;
                best_k = k;
            }
        }
        return .{ .optimal_k = best_k, .cap_k = cap_k, .best_goodput = best_g };
    }

    /// Selects the next step's `active_k` with `min_hold_steps >= 4` hysteresis,
    /// upward/downward goodput switch margins, and immediate safety shedding.
    pub fn selectStepDepth(self: *SmartSpecController, batch_size: u32) SmartSpecDecision {
        const opt = self.selectOptimalK(batch_size);
        const cap_k = opt.cap_k;
        const optimal_k = opt.optimal_k;

        // First decision initializes without artificial hysteresis delay.
        if (!self.has_decided) {
            self.has_decided = true;
            self.last_active_k = optimal_k;
            self.steps_since_change = 0;
            self.cooldown_steps = 0;
            return .{
                .active_k = optimal_k,
                .optimal_k = optimal_k,
                .cap_k = cap_k,
                .expected_goodput = opt.best_goodput,
                .baseline_goodput = 1.0,
                .held_by_hysteresis = false,
                .is_probe = false,
            };
        }

        // Optional probe when sitting at 0 due to low acceptance (disabled when probe_interval == 0).
        const bypass_cap: u32 = if (self.cfg.is_sparse_moe) 7 else 2;
        if (optimal_k == 0 and cap_k > 0 and batch_size <= bypass_cap and self.cfg.probe_interval > 0 and
            self.withinSlo(1, batch_size))
        {
            self.cooldown_steps +|= 1;
            if (self.cooldown_steps >= @max(self.min_hold_steps, self.cfg.probe_interval)) {
                self.cooldown_steps = 0;
                self.last_active_k = 1;
                self.steps_since_change = 0;
                return .{
                    .active_k = 1,
                    .optimal_k = 0,
                    .cap_k = cap_k,
                    .expected_goodput = self.goodputForK(1, batch_size),
                    .baseline_goodput = 1.0,
                    .held_by_hysteresis = false,
                    .is_probe = true,
                };
            }
        } else if (optimal_k > 0) {
            self.cooldown_steps = 0;
        }

        const min_spd = if (std.math.isFinite(self.cfg.min_speedup) and self.cfg.min_speedup > 1.0)
            self.cfg.min_speedup
        else
            1.0;
        const up_margin = sanitizeNonNeg(self.cfg.upward_margin, 0.0, 1.0);
        const down_margin = sanitizeNonNeg(self.cfg.downward_margin, 0.0, 1.0);

        var chosen = optimal_k;
        var held = false;

        if (self.last_active_k > cap_k or optimal_k == 0 or !self.withinSlo(self.last_active_k, batch_size)) {
            // Immediate hard clamp / safety drop to zero / SLO protection.
            chosen = optimal_k;
        } else if (optimal_k > self.last_active_k) {
            const cur_g = self.goodputForK(self.last_active_k, batch_size);
            const unprofitable = self.last_active_k > 0 and cur_g < min_spd;
            if (self.steps_since_change < self.min_hold_steps or
                opt.best_goodput < cur_g * (1.0 + up_margin))
            {
                if (unprofitable) {
                    // Shed unprofitable depth to 0 immediately without bypassing upward hold timing.
                    chosen = 0;
                } else {
                    chosen = self.last_active_k;
                    held = true;
                }
            }
        } else if (optimal_k < self.last_active_k) {
            const cur_g = self.goodputForK(self.last_active_k, batch_size);
            const unprofitable = cur_g < min_spd;
            if (!unprofitable and
                (self.steps_since_change < self.min_hold_steps or
                    opt.best_goodput < cur_g * (1.0 + down_margin)))
            {
                chosen = self.last_active_k;
                held = true;
            }
        }

        if (chosen != self.last_active_k) {
            self.last_active_k = chosen;
            self.steps_since_change = 0;
        } else {
            self.steps_since_change +|= 1;
        }

        return .{
            .active_k = chosen,
            .optimal_k = optimal_k,
            .cap_k = cap_k,
            .expected_goodput = self.goodputForK(chosen, batch_size),
            .baseline_goodput = 1.0,
            .held_by_hysteresis = held,
            .is_probe = false,
        };
    }

    pub fn observeAccept(self: *SmartSpecController, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const capped = @min(accepted, drafted);
        const rate = @as(f64, @floatFromInt(capped)) / @as(f64, @floatFromInt(drafted));
        const d = sanitizeUnit(self.cfg.accept_decay, 0.85);
        self.ema_accept = std.math.clamp(d * self.ema_accept + (1.0 - d) * rate, 0.0, 1.0);
        self.verify_steps +|= 1;
    }

    pub fn observeDecision(self: *SmartSpecController, dec: abi.Hix2SpecVerifyDecision, drafted_k: u32) void {
        if ((dec.flags & abi.HIX2_SPEC_DEC_OK) == 0) return;
        self.observeAccept(dec.n_accepted, drafted_k);
    }

    pub fn observeStepCosts(self: *SmartSpecController, draft_ms: f64, verify_ms: f64) void {
        if (!std.math.isFinite(draft_ms) or !std.math.isFinite(verify_ms)) return;
        if (draft_ms < 0.0 or verify_ms <= 0.0) return;
        const ratio = std.math.clamp(draft_ms / verify_ms, 0.0, 16.0);
        const d = sanitizeUnit(self.cfg.cost_decay, 0.85);
        self.ema_draft_cost_ratio = std.math.clamp(d * self.ema_draft_cost_ratio + (1.0 - d) * ratio, 0.0, 16.0);
        if (self.ema_verify_ms <= 0.0) {
            self.ema_verify_ms = std.math.clamp(verify_ms, 0.0, 1.0e6);
        } else {
            self.ema_verify_ms = std.math.clamp(d * self.ema_verify_ms + (1.0 - d) * verify_ms, 0.0, 1.0e6);
        }
    }

    pub fn observe(
        self: *SmartSpecController,
        accepted: u32,
        drafted: u32,
        draft_ms: f64,
        verify_ms: f64,
    ) void {
        self.observeAccept(accepted, drafted);
        self.observeStepCosts(draft_ms, verify_ms);
    }

    pub fn resetForRequest(self: *SmartSpecController, prior_accept: ?f64) void {
        const init_acc = prior_accept orelse self.cfg.initial_ema_accept;
        self.ema_accept = sanitizeUnit(init_acc, 0.0);
        self.ema_draft_cost_ratio = sanitizeNonNeg(self.cfg.initial_draft_cost_ratio, 0.08, 16.0);
        self.ema_verify_ms = sanitizeNonNeg(self.cfg.initial_verify_ms, 0.0, 1.0e6);
        self.last_active_k = 0;
        self.steps_since_change = self.min_hold_steps;
        self.cooldown_steps = 0;
        self.has_decided = false;
        self.verify_steps = 0;
    }
};

fn sanitizeUnit(v: f64, fallback: f64) f64 {
    if (!std.math.isFinite(v)) return std.math.clamp(fallback, 0.0, 1.0);
    return std.math.clamp(v, 0.0, 1.0);
}

fn sanitizeNonNeg(v: f64, fallback: f64, max_val: f64) f64 {
    if (!std.math.isFinite(v)) return std.math.clamp(fallback, 0.0, max_val);
    return std.math.clamp(v, 0.0, max_val);
}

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

test "SmartSpecController enforces min_hold_steps >= 4, goodput step-up/step-down, and cost sensitivity" {
    // Passing min_hold_steps < 4 must clamp to MIN_SMARTSPEC_HOLD_STEPS (4).
    var ctrl = SmartSpecController.init(.{
        .max_draft = 7,
        .block_mask_cap_m = 8,
        .initial_ema_accept = 0.55,
        .initial_draft_cost_ratio = 0.05,
        .verify_overhead_per_tok = 0.04,
        .min_hold_steps = 1,
        .upward_margin = 0.03,
        .downward_margin = 0.03,
    });
    try std.testing.expectEqual(MIN_SMARTSPEC_HOLD_STEPS, ctrl.min_hold_steps);

    // Initial decision adopts optimal k immediately (moderate acceptance).
    const d0 = ctrl.selectStepDepth(1);
    try std.testing.expect(d0.active_k >= 2 and d0.active_k <= 4);
    try std.testing.expect(!d0.held_by_hysteresis);
    try std.testing.expect(d0.expected_goodput >= 1.05);

    // High accept + cheap draft wants to step up, held for exactly 4 steps.
    ctrl.ema_accept = 0.92;
    ctrl.ema_draft_cost_ratio = 0.02;
    const want_up = ctrl.selectOptimalK(1).optimal_k;
    try std.testing.expect(want_up > d0.active_k);
    try std.testing.expectEqual(@as(u32, 7), want_up);
    for (0..4) |_| {
        const dh = ctrl.selectStepDepth(1);
        try std.testing.expectEqual(d0.active_k, dh.active_k);
        try std.testing.expect(dh.held_by_hysteresis);
    }
    const dup = ctrl.selectStepDepth(1);
    try std.testing.expectEqual(@as(u32, 7), dup.active_k);
    try std.testing.expect(!dup.held_by_hysteresis);

    // Expensive draft cost ratio pushes goodput below baseline -> immediate step-down to 0.
    ctrl.ema_draft_cost_ratio = 2.50;
    const d_exp = ctrl.selectStepDepth(1);
    try std.testing.expectEqual(@as(u32, 0), d_exp.active_k);
    try std.testing.expect(!d_exp.held_by_hysteresis);

    // Low acceptance also drops cleanly to 0; parallel_draft models single-pass cost.
    var pctrl = SmartSpecController.init(.{
        .max_draft = 7,
        .initial_ema_accept = 0.85,
        .initial_draft_cost_ratio = 0.25,
        .verify_overhead_per_tok = 0.04,
        .parallel_draft = true,
    });
    const dp_high = pctrl.selectStepDepth(1);
    try std.testing.expect(dp_high.active_k >= 5);
    pctrl.ema_accept = 0.15;
    try std.testing.expectEqual(@as(u32, 0), pctrl.selectStepDepth(1).active_k);

    // Expensive verify overhead reduces optimal k vs cheap verify overhead.
    const cheap_v = SmartSpecController.init(.{
        .max_draft = 7,
        .initial_ema_accept = 0.80,
        .initial_draft_cost_ratio = 0.04,
        .verify_overhead_per_tok = 0.04,
    });
    const exp_v = SmartSpecController.init(.{
        .max_draft = 7,
        .initial_ema_accept = 0.80,
        .initial_draft_cost_ratio = 0.04,
        .verify_overhead_per_tok = 0.45,
    });
    try std.testing.expect(exp_v.selectOptimalK(1).optimal_k < cheap_v.selectOptimalK(1).optimal_k);
}

test "SmartSpecController respects MoESD cap, batch ceilings, max_k, block_mask_cap, and SLO budget" {
    var moe = SmartSpecController.init(.{
        .max_draft = 12,
        .block_mask_cap_m = 6, // cap_k = 5
        .is_sparse_moe = true,
        .initial_ema_accept = 0.92,
        .initial_draft_cost_ratio = 0.02,
        .verify_overhead_per_tok = 0.04,
    });
    try std.testing.expectEqual(@as(u32, 5), moe.max_k);
    try std.testing.expectEqual(@as(u32, 5), moe.maxAllowedK(1));
    try std.testing.expectEqual(@as(u32, 3), moe.maxAllowedK(2));
    try std.testing.expectEqual(@as(u32, 2), moe.maxAllowedK(3));
    for (4..8) |bs| {
        const cap = moe.maxAllowedK(@intCast(bs));
        try std.testing.expectEqual(@as(u32, 2), cap);
        const dec = moe.selectStepDepth(@intCast(bs));
        try std.testing.expect(dec.active_k <= 2);
    }
    // Explicit moesd_cap_override tightens cap and clamps down immediately (2 -> 1).
    moe.cfg.moesd_cap_override = 1;
    try std.testing.expectEqual(@as(u32, 1), moe.maxAllowedK(1));
    try std.testing.expectEqual(@as(u32, 1), moe.selectStepDepth(1).active_k);
    // c >= 8 and c == 0 immediately clamp to 0 even with very high acceptance.
    try std.testing.expectEqual(@as(u32, 0), moe.selectStepDepth(8).active_k);
    try std.testing.expectEqual(@as(u32, 0), moe.selectStepDepth(16).active_k);
    try std.testing.expectEqual(@as(u32, 0), moe.selectStepDepth(0).active_k);

    // Dense model disables speculation at batch_size >= 4.
    var dense = SmartSpecController.init(.{
        .max_draft = 7,
        .is_sparse_moe = false,
        .initial_ema_accept = 0.95,
        .initial_draft_cost_ratio = 0.01,
        .verify_overhead_per_tok = 0.02,
    });
    try std.testing.expect(dense.selectStepDepth(1).active_k >= 5);
    try std.testing.expectEqual(@as(u32, 0), dense.selectStepDepth(4).active_k);

    // SLO ITL budget limits active_k when baseline verify latency leaves limited headroom.
    var slo = SmartSpecController.init(.{
        .max_draft = 7,
        .initial_ema_accept = 0.95,
        .initial_draft_cost_ratio = 0.10,
        .verify_overhead_per_tok = 0.10,
        .initial_verify_ms = 10.0,
        .slo_itl_budget_ms = 14.5, // k=2 costs 1.40x (14.0ms <= 14.5), k=3 costs 1.60x (16.0ms > 14.5)
    });
    const d_slo = slo.selectStepDepth(1);
    try std.testing.expectEqual(@as(u32, 2), d_slo.active_k);
    // Tightening SLO below k=1 cost forces immediate drop to 0.
    slo.observeStepCosts(1.0, 20.0);
    for (0..10) |_| slo.observeStepCosts(2.0, 20.0);
    try std.testing.expectEqual(@as(u32, 0), slo.selectStepDepth(1).active_k);
}

test "SmartSpecController avoids oscillation on noisy traces and is strictly deterministic" {
    const cfg = SmartSpecConfig{
        .max_draft = 7,
        .initial_ema_accept = 0.62,
        .accept_decay = 0.85,
        .initial_draft_cost_ratio = 0.08,
        .cost_decay = 0.85,
        .verify_overhead_per_tok = 0.06,
        .min_hold_steps = 4,
        .upward_margin = 0.04,
        .downward_margin = 0.04,
    };
    var c1 = SmartSpecController.init(cfg);
    var c2 = SmartSpecController.init(cfg);

    // Deterministic alternating noisy acceptance trace hovering near a threshold.
    const noisy_accepts = [_]u32{ 3, 2, 4, 2, 3, 1, 4, 2, 3, 2, 4, 1, 3, 2, 4, 2, 3, 2, 4, 2, 3, 1, 4, 2 };
    var prev_k: u32 = c1.selectStepDepth(1).active_k;
    _ = c2.selectStepDepth(1);
    var transitions: u32 = 0;
    var min_gap: u32 = std.math.maxInt(u32);
    var steps_in_state: u32 = 1;

    for (noisy_accepts, 0..) |acc, i| {
        const dms: f64 = if (i % 2 == 0) 0.7 else 0.9;
        const vms: f64 = 10.0;
        c1.observe(acc, 5, dms, vms);
        c2.observe(acc, 5, dms, vms);
        const r1 = c1.selectStepDepth(1);
        const r2 = c2.selectStepDepth(1);
        try std.testing.expectEqualDeep(r1, r2);
        if (r1.active_k != prev_k) {
            transitions += 1;
            if (r1.active_k > 0 and prev_k > 0) {
                min_gap = @min(min_gap, steps_in_state);
            }
            prev_k = r1.active_k;
            steps_in_state = 1;
        } else {
            steps_in_state += 1;
        }
    }
    try std.testing.expect(transitions <= 2);
    if (min_gap != std.math.maxInt(u32)) {
        try std.testing.expect(min_gap >= MIN_SMARTSPEC_HOLD_STEPS);
    }

    // Non-finite and invalid GPU verify decisions must be ignored cleanly.
    const snap_acc = c1.ema_accept;
    const snap_ratio = c1.ema_draft_cost_ratio;
    c1.observeStepCosts(std.math.nan(f64), 10.0);
    c1.observeStepCosts(1.0, 0.0);
    c1.observeStepCosts(-1.0, 10.0);
    c1.observeDecision(.{
        .n_accepted = 0,
        .bonus_or_fix_tok = 0,
        .commit_bank_idx = 0,
        .flags = abi.HIX2_SPEC_DEC_INVALID_INPUT,
    }, 5);
    try std.testing.expectEqual(snap_acc, c1.ema_accept);
    try std.testing.expectEqual(snap_ratio, c1.ema_draft_cost_ratio);
}

test "SmartSpecController blocks over-SLO probes and sheds unprofitable depth during upward hold" {
    // Depth 1 costs 1.14x (11.4 ms > 11.0 ms budget) so probes must stay blocked.
    var slo_probe = SmartSpecController.init(.{
        .max_draft = 7,
        .initial_ema_accept = 0.72,
        .initial_draft_cost_ratio = 0.08,
        .verify_overhead_per_tok = 0.06,
        .initial_verify_ms = 10.0,
        .slo_itl_budget_ms = 11.0,
        .probe_interval = 4,
    });
    for (0..10) |_| {
        const dec = slo_probe.selectStepDepth(1);
        try std.testing.expectEqual(@as(u32, 0), dec.active_k);
        try std.testing.expect(!dec.is_probe);
    }

    // Parallel drafter starts capped at k=1; when draft cost spikes so k=1 is unprofitable
    // (< min_speedup) while k=7 is profitable, shed to 0 immediately instead of holding k=1,
    // and still honor min_hold_steps before ramping up.
    var up_hold = SmartSpecController.init(.{
        .max_draft = 7,
        .initial_ema_accept = 0.90,
        .initial_draft_cost_ratio = 0.05,
        .cost_decay = 0.0,
        .verify_overhead_per_tok = 0.06,
        .parallel_draft = true,
        .moesd_cap_override = 1,
    });
    try std.testing.expectEqual(@as(u32, 1), up_hold.selectStepDepth(1).active_k);
    up_hold.observeStepCosts(0.85, 1.0); // k=1 goodput = 1.9 / 1.91 < 1.05; k=7 still profitable
    up_hold.cfg.moesd_cap_override = null;
    const shed = up_hold.selectStepDepth(1);
    try std.testing.expectEqual(@as(u32, 0), shed.active_k);
    try std.testing.expect(!shed.held_by_hysteresis);
    try std.testing.expect(shed.optimal_k > 1);
    // Upward ramp to optimal_k remains held for min_hold_steps.
    for (0..MIN_SMARTSPEC_HOLD_STEPS) |_| {
        const dh = up_hold.selectStepDepth(1);
        try std.testing.expectEqual(@as(u32, 0), dh.active_k);
        try std.testing.expect(dh.held_by_hysteresis);
    }
    try std.testing.expectEqual(shed.optimal_k, up_hold.selectStepDepth(1).active_k);
}

test "SmartSpecController fails closed while SLO baseline verify latency is unknown" {
    var ctrl = SmartSpecController.init(.{
        .max_draft = 7,
        .initial_ema_accept = 0.90,
        .initial_draft_cost_ratio = 0.05,
        .verify_overhead_per_tok = 0.05,
        .slo_itl_budget_ms = 20.0,
        .probe_interval = 4,
    });
    // Unknown baseline (initial_verify_ms = 0.0) keeps speculation and probes at 0.
    for (0..6) |_| {
        const dec = ctrl.selectStepDepth(1);
        try std.testing.expectEqual(@as(u32, 0), dec.active_k);
        try std.testing.expect(!dec.is_probe);
    }

    // Latency telemetry unlocks speculation within budget.
    ctrl.observeStepCosts(0.5, 10.0);
    try std.testing.expect(ctrl.selectOptimalK(1).optimal_k > 0);
    try std.testing.expect(ctrl.selectStepDepth(1).active_k > 0);

    // resetForRequest restores the unknown baseline and fails closed again.
    ctrl.resetForRequest(null);
    const after_reset = ctrl.selectStepDepth(1);
    try std.testing.expectEqual(@as(u32, 0), after_reset.active_k);
    try std.testing.expect(!after_reset.is_probe);
}
