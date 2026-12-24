const std = @import("std");
const abi = @import("abi");
const spec = @import("spec.zig");

pub const StepDepthDecision = struct {
    active_k: u32,
    is_probe: bool,
    in_bypass: bool,
};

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
