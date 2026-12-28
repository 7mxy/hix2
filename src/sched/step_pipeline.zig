const std = @import("std");

/// Maximum active batch candidates tracked per pipelined step.
pub const MAX_PIPELINE_CANDS: usize = 256;
/// Maximum slot index supported by static pipeline pin masks.
pub const MAX_PIPELINE_SLOTS: usize = 256;
/// Maximum tensor-parallel world size tracked for megakernel step sequences.
pub const MAX_PIPELINE_RANKS: usize = 8;

pub const PipelineMode = enum {
    none,
    batch_graph,
    batch_eager,
    megakernel,
};

pub const StepSamplingMeta = struct {
    max_tokens: u32 = 256,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    seed: u64 = 0,
    generated_count: u32 = 0,
};

pub const StepCandidateMeta = struct {
    slot_idx: usize,
    req_id: u64,
    pos_start: u32,
    len: u32,
    is_decode: bool,
    is_last: bool,
    do_sample: bool,
    tok_off: u32 = 0,
    sampling: StepSamplingMeta = .{},
};

/// Snapshot of a GPU step currently in flight on double-buffered I/O resources.
pub const InflightStep = struct {
    mode: PipelineMode = .none,
    io_slot: u8 = 0,
    ple_async_active: bool = false,
    n_cands: usize = 0,
    n_sample: u32 = 0,
    any_stochastic: bool = false,
    all_logits_staged: bool = false,
    n_decode: usize = 0,
    strict_bg_dec: usize = 0,
    pf_toks_this_step: usize = 0,
    had_inflight_prefill: bool = false,
    need_mtp_sync: bool = false,
    need_df2_prefill_sync: bool = false,
    graph_replayed: bool = false,
    m_tot: u32 = 0,
    t0_ns: u64 = 0,
    ts_submit_ns: i128 = 0,
    sliced_m1: bool = false,
    mega_seqs: [MAX_PIPELINE_RANKS]u64 = @splat(0),
    cands: [MAX_PIPELINE_CANDS]StepCandidateMeta = undefined,
    sample_idx: [MAX_PIPELINE_CANDS]u32 = undefined,

    pub fn candsSlice(self: *const InflightStep) []const StepCandidateMeta {
        return self.cands[0..self.n_cands];
    }

    pub fn sampleIdxSlice(self: *const InflightStep) []const u32 {
        return self.sample_idx[0..self.n_sample];
    }
};

/// Host-GPU decode/prefill step pipeline coordinator.
///
/// Tracks the active double-buffered `io_slot` (`0` / `1`), pins slots participating
/// in an in-flight GPU step so KV blocks and recurrent states cannot be freed or
/// reused prematurely, and records deferred cancellations until the GPU signal
/// retires cleanly.
pub const StepPipelineState = struct {
    enabled: bool = true,
    next_io_slot: u8 = 0,
    inflight: ?InflightStep = null,
    slot_inflight: [MAX_PIPELINE_SLOTS]bool = @splat(false),
    slot_inflight_req: [MAX_PIPELINE_SLOTS]u64 = @splat(0),
    pending_cancel: [MAX_PIPELINE_SLOTS]u64 = @splat(0),
    total_pipelined_steps: u64 = 0,
    total_overlapped_launches: u64 = 0,
    total_deferred_cancels: u64 = 0,

    pub fn init(enabled: bool) StepPipelineState {
        return .{ .enabled = enabled };
    }

    pub fn hasInflight(self: *const StepPipelineState) bool {
        return self.inflight != null;
    }

    /// Returns true when the current step is eligible for host-GPU pipelined
    /// submission: only pure decode steps (`n_decode > 0 and pf_toks_this_step == 0`)
    /// are pipelined so prefill chunks keep double-buffered `chunk_sigs` and
    /// prefill-final steps flush TTFT immediately.
    pub fn shouldPipelineBatch(self: *const StepPipelineState, n_decode: usize, pf_toks_this_step: usize) bool {
        return self.enabled and n_decode > 0 and pf_toks_this_step == 0;
    }

    pub fn isSlotInflight(self: *const StepPipelineState, slot_idx: usize, req_id: u64) bool {
        if (slot_idx >= MAX_PIPELINE_SLOTS) return false;
        return self.slot_inflight[slot_idx] and self.slot_inflight_req[slot_idx] == req_id;
    }

    pub fn isSlotPinned(self: *const StepPipelineState, slot_idx: usize) bool {
        if (slot_idx >= MAX_PIPELINE_SLOTS) return false;
        return self.slot_inflight[slot_idx] or self.pending_cancel[slot_idx] != 0;
    }

    /// Defers slot retirement/KV free if `(slot_idx, req_id)` is currently in flight
    /// on the GPU. Returns `true` when deferred; caller must free immediately only
    /// when this returns `false`.
    pub fn requestDeferredCancel(self: *StepPipelineState, slot_idx: usize, req_id: u64) bool {
        if (!self.isSlotInflight(slot_idx, req_id)) return false;
        if (self.pending_cancel[slot_idx] != req_id) {
            self.pending_cancel[slot_idx] = req_id;
            self.total_deferred_cancels += 1;
        }
        return true;
    }

    pub fn takePendingCancel(self: *StepPipelineState, slot_idx: usize, req_id: u64) bool {
        if (slot_idx >= MAX_PIPELINE_SLOTS) return false;
        if (self.pending_cancel[slot_idx] == req_id and req_id != 0) {
            self.pending_cancel[slot_idx] = 0;
            return true;
        }
        return false;
    }

    pub fn acquireIoSlot(self: *StepPipelineState) u8 {
        const slot = self.next_io_slot;
        self.next_io_slot ^= 1;
        return slot;
    }

    pub fn beginInflight(self: *StepPipelineState, step_meta: InflightStep) void {
        std.debug.assert(self.inflight == null);
        std.debug.assert(step_meta.n_cands <= MAX_PIPELINE_CANDS);
        std.debug.assert(step_meta.n_sample <= step_meta.n_cands);
        self.inflight = step_meta;
        for (step_meta.cands[0..step_meta.n_cands]) |c| {
            if (c.slot_idx < MAX_PIPELINE_SLOTS) {
                self.slot_inflight[c.slot_idx] = true;
                self.slot_inflight_req[c.slot_idx] = c.req_id;
            }
        }
        self.total_pipelined_steps += 1;
    }

    pub fn finishInflight(self: *StepPipelineState) ?InflightStep {
        const inf = self.inflight orelse return null;
        for (inf.cands[0..inf.n_cands]) |c| {
            if (c.slot_idx < MAX_PIPELINE_SLOTS) {
                self.slot_inflight[c.slot_idx] = false;
                self.slot_inflight_req[c.slot_idx] = 0;
            }
        }
        self.inflight = null;
        return inf;
    }

    pub fn clearOnError(self: *StepPipelineState) void {
        _ = self.finishInflight();
        @memset(&self.slot_inflight, false);
        @memset(&self.slot_inflight_req, 0);
        @memset(&self.pending_cancel, 0);
    }

    /// Returns true when a disjoint prefill-only GPU step can be enqueued into the
    /// alternate double-buffered `io_slot` before retiring the current in-flight step.
    /// Decode-bearing batches wait for prior decode retirement first so concurrent
    /// decode slots stay grouped in one batch and obey mixed-ITL budgets.
    pub fn canOverlapDisjointBatch(
        self: *const StepPipelineState,
        cands: []const StepCandidateMeta,
        tp_world: u32,
        next_needs_scratch_after_wait: bool,
    ) bool {
        if (!self.enabled or tp_world != 1 or next_needs_scratch_after_wait or cands.len == 0) return false;
        const inf = self.inflight orelse return false;
        if (inf.mode == .megakernel or inf.n_decode > 0) return false;
        if (inf.need_mtp_sync or inf.need_df2_prefill_sync or inf.any_stochastic) return false;
        for (cands) |c| {
            if (c.is_decode) return false;
            if (c.slot_idx >= MAX_PIPELINE_SLOTS) return false;
            if (self.slot_inflight[c.slot_idx] or self.pending_cancel[c.slot_idx] != 0) return false;
        }
        return true;
    }

    /// Computes the dynamic CU-mask split for the given live step counts and GPU CU count.
    pub fn classifyCuMaskRegime(
        total_cus: u32,
        n_dec: usize,
        n_prefill: usize,
        config: CuMaskRegimeConfig,
    ) CuMaskSplit {
        return computeCuMaskSplit(total_cus, n_dec, n_prefill, config);
    }
};

// ---------------------------------------------------------------------------
// Dynamic Bullet-style SET_CU_MASK regime controller (S1)
// ---------------------------------------------------------------------------

pub const CuMaskRegime = enum(u8) {
    idle,
    pure_decode,
    pure_prefill,
    mixed,
};

pub const CuMaskSplit = struct {
    regime: CuMaskRegime,
    total_cus: u32,
    decode_cus: u32,
    prefill_cus: u32,

    /// True when the split partitions all CUs into two strictly complementary,
    /// non-zero disjoint sets (`decode_cus + prefill_cus == total_cus`).
    pub fn isComplementary(self: CuMaskSplit) bool {
        return self.regime == .mixed and
            self.total_cus >= 2 and
            self.decode_cus >= 1 and
            self.prefill_cus >= 1 and
            self.decode_cus < self.total_cus and
            self.decode_cus + self.prefill_cus == self.total_cus;
    }
};

pub const CuMaskRegimeConfig = struct {
    /// Minimum live GPU CU count before enabling mixed-mode CU partitioning.
    /// Smaller GPUs keep full unmasked CUs on both queues so neither stalls.
    min_partition_cus: u32 = 16,
    /// Baseline decode CU share in mixed mode (percent) at `n_dec == 1`.
    base_decode_pct: u32 = 25,
    /// Extra decode CU share per additional concurrent decode request (percent).
    per_extra_decode_pct: u32 = 6,
    /// Maximum decode CU share in mixed mode (percent), leaving `>= 100 - max` for prefill.
    max_decode_pct: u32 = 75,
    /// Minimum CU delta required to reprogram an already-active mixed split
    /// (prevents ioctl thrashing on +/-1 CU jitter when not hitting clamp bounds).
    hysteresis_cus: u32 = 2,
};

pub const CuMaskRegimeUpdate = struct {
    split: CuMaskSplit,
    regime_changed: bool,
    decode_changed: bool,
    prefill_changed: bool,

    pub fn anyMaskChanged(self: CuMaskRegimeUpdate) bool {
        return self.decode_changed or self.prefill_changed;
    }
};

fn mixedDecodeBounds(total_cus: u32, cfg: CuMaskRegimeConfig) struct { min_dec: u32, max_dec: u32 } {
    const base_pct = std.math.clamp(cfg.base_decode_pct, 1, 99);
    const max_pct = std.math.clamp(cfg.max_decode_pct, base_pct, 99);
    const max_allowed = total_cus - 1;
    const min_dec = std.math.clamp(@max(@as(u32, 1), (total_cus * base_pct) / 100), 1, max_allowed);
    const max_dec = std.math.clamp(@max(min_dec, (total_cus * max_pct) / 100), min_dec, max_allowed);
    return .{ .min_dec = min_dec, .max_dec = max_dec };
}

/// Computes the target dynamic CU split from live `(total_cus, n_dec, n_prefill)`
/// with zero hardcoded GPU CU counts:
///   - `pure_decode`  (`n_dec > 0, n_prefill == 0`): 100% CUs to decode queue
///   - `pure_prefill` (`n_dec == 0, n_prefill > 0`): 100% CUs to prefill queue
///   - `idle`         (`n_dec == 0, n_prefill == 0`): unmasked full CUs
///   - `mixed`        (`n_dec > 0, n_prefill > 0`): complementary split scaled with `n_dec`
pub fn computeCuMaskSplit(
    total_cus: u32,
    n_dec: usize,
    n_prefill: usize,
    config: CuMaskRegimeConfig,
) CuMaskSplit {
    if (total_cus == 0) {
        return .{ .regime = .idle, .total_cus = 0, .decode_cus = 0, .prefill_cus = 0 };
    }
    if (n_dec == 0 and n_prefill == 0) {
        return .{ .regime = .idle, .total_cus = total_cus, .decode_cus = total_cus, .prefill_cus = total_cus };
    }
    if (n_prefill == 0) {
        return .{ .regime = .pure_decode, .total_cus = total_cus, .decode_cus = total_cus, .prefill_cus = total_cus };
    }
    if (n_dec == 0) {
        return .{ .regime = .pure_prefill, .total_cus = total_cus, .decode_cus = total_cus, .prefill_cus = total_cus };
    }
    const min_part = @max(@as(u32, 2), config.min_partition_cus);
    if (total_cus < min_part) {
        return .{ .regime = .mixed, .total_cus = total_cus, .decode_cus = total_cus, .prefill_cus = total_cus };
    }

    const base_pct = std.math.clamp(config.base_decode_pct, 1, 99);
    const max_pct = std.math.clamp(config.max_decode_pct, base_pct, 99);
    const extra_reqs: u64 = @intCast(n_dec - 1);
    const extra_pct_u64 = extra_reqs *| @as(u64, config.per_extra_decode_pct);
    const raw_pct: u32 = @intCast(@min(@as(u64, max_pct), @as(u64, base_pct) +| extra_pct_u64));

    const bounds = mixedDecodeBounds(total_cus, config);
    const dec_cus = std.math.clamp((total_cus * raw_pct) / 100, bounds.min_dec, bounds.max_dec);
    return .{
        .regime = .mixed,
        .total_cus = total_cus,
        .decode_cus = dec_cus,
        .prefill_cus = total_cus - dec_cus,
    };
}

/// Stateful per-device hysteresis controller for dynamic `AMDKFD_IOC_SET_CU_MASK`
/// transitions. Avoids issuing ioctls when the target bitmask has not meaningfully changed.
pub const CuMaskRegimeController = struct {
    config: CuMaskRegimeConfig = .{},
    current: ?CuMaskSplit = null,
    transitions: u64 = 0,
    suppressed_updates: u64 = 0,

    pub fn init(config: CuMaskRegimeConfig) CuMaskRegimeController {
        return .{ .config = config };
    }

    pub fn reset(self: *CuMaskRegimeController) void {
        self.current = null;
        self.transitions = 0;
        self.suppressed_updates = 0;
    }

    pub fn update(
        self: *CuMaskRegimeController,
        total_cus: u32,
        n_dec: usize,
        n_prefill: usize,
    ) CuMaskRegimeUpdate {
        const target = computeCuMaskSplit(total_cus, n_dec, n_prefill, self.config);
        const prev = self.current orelse {
            self.current = target;
            self.transitions += 1;
            return .{
                .split = target,
                .regime_changed = true,
                .decode_changed = target.total_cus > 0,
                .prefill_changed = target.total_cus > 0,
            };
        };

        if (prev.total_cus != target.total_cus) {
            self.current = target;
            self.transitions += 1;
            return .{
                .split = target,
                .regime_changed = (prev.regime != target.regime),
                .decode_changed = true,
                .prefill_changed = true,
            };
        }

        // Exact no-op.
        if (prev.regime == target.regime and
            prev.decode_cus == target.decode_cus and
            prev.prefill_cus == target.prefill_cus)
        {
            self.suppressed_updates += 1;
            return .{
                .split = prev,
                .regime_changed = false,
                .decode_changed = false,
                .prefill_changed = false,
            };
        }

        // Hysteresis damping inside mixed mode (unless reaching min/max clamp bound).
        if (prev.regime == .mixed and target.regime == .mixed and prev.isComplementary() and target.isComplementary()) {
            const bounds = mixedDecodeBounds(total_cus, self.config);
            const delta: u32 = if (target.decode_cus >= prev.decode_cus)
                target.decode_cus - prev.decode_cus
            else
                prev.decode_cus - target.decode_cus;
            const at_bound = (target.decode_cus == bounds.min_dec or target.decode_cus == bounds.max_dec);
            if (!at_bound and delta < self.config.hysteresis_cus) {
                self.suppressed_updates += 1;
                return .{
                    .split = prev,
                    .regime_changed = false,
                    .decode_changed = false,
                    .prefill_changed = false,
                };
            }
        }

        const prev_comp = prev.isComplementary();
        const next_comp = target.isComplementary();
        const dec_changed = (prev.decode_cus != target.decode_cus) or (prev_comp != next_comp);
        const pf_changed = (prev.prefill_cus != target.prefill_cus) or (prev_comp != next_comp);
        const reg_changed = (prev.regime != target.regime);
        self.current = target;
        if (dec_changed or pf_changed) {
            self.transitions += 1;
        } else {
            self.suppressed_updates += 1;
        }
        return .{
            .split = target,
            .regime_changed = reg_changed,
            .decode_changed = dec_changed,
            .prefill_changed = pf_changed,
        };
    }
};

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

test "StepPipelineState double-buffered io_slot alternation and slot pinning" {
    var ps = StepPipelineState.init(true);
    try std.testing.expect(!ps.hasInflight());
    try std.testing.expectEqual(@as(u8, 0), ps.acquireIoSlot());
    try std.testing.expectEqual(@as(u8, 1), ps.acquireIoSlot());
    try std.testing.expectEqual(@as(u8, 0), ps.acquireIoSlot());

    var inf = InflightStep{
        .mode = .batch_graph,
        .io_slot = 0,
        .n_cands = 2,
        .n_sample = 2,
        .n_decode = 2,
        .m_tot = 2,
    };
    inf.cands[0] = .{ .slot_idx = 0, .req_id = 101, .pos_start = 10, .len = 1, .is_decode = true, .is_last = false, .do_sample = true };
    inf.cands[1] = .{ .slot_idx = 3, .req_id = 104, .pos_start = 22, .len = 1, .is_decode = true, .is_last = false, .do_sample = true };
    inf.sample_idx[0] = 0;
    inf.sample_idx[1] = 1;

    ps.beginInflight(inf);
    try std.testing.expect(ps.hasInflight());
    try std.testing.expect(ps.isSlotInflight(0, 101));
    try std.testing.expect(ps.isSlotInflight(3, 104));
    try std.testing.expect(!ps.isSlotInflight(0, 999));
    try std.testing.expect(ps.isSlotPinned(0));
    try std.testing.expect(!ps.isSlotPinned(1));

    const retired = ps.finishInflight().?;
    try std.testing.expectEqual(@as(u8, 0), retired.io_slot);
    try std.testing.expect(!ps.hasInflight());
    try std.testing.expect(!ps.isSlotPinned(0));
    try std.testing.expect(!ps.isSlotPinned(3));
    try std.testing.expectEqual(@as(u64, 1), ps.total_pipelined_steps);
}

test "StepPipelineState defers cancellation until in-flight GPU step retires" {
    var ps = StepPipelineState.init(true);
    var inf = InflightStep{
        .mode = .megakernel,
        .io_slot = 1,
        .n_cands = 1,
        .n_sample = 1,
        .n_decode = 1,
        .m_tot = 1,
        .mega_seqs = .{ 42, 0, 0, 0, 0, 0, 0, 0 },
    };
    inf.cands[0] = .{ .slot_idx = 2, .req_id = 77, .pos_start = 5, .len = 1, .is_decode = true, .is_last = false, .do_sample = true };
    inf.sample_idx[0] = 0;
    ps.beginInflight(inf);

    // Non-inflight request is not deferred.
    try std.testing.expect(!ps.requestDeferredCancel(1, 88));
    // Inflight request is deferred and stays pinned until finishInflight().
    try std.testing.expect(ps.requestDeferredCancel(2, 77));
    try std.testing.expect(ps.requestDeferredCancel(2, 77));
    try std.testing.expectEqual(@as(u64, 1), ps.total_deferred_cancels);
    try std.testing.expect(ps.isSlotPinned(2));

    const retired = ps.finishInflight().?;
    try std.testing.expectEqual(@as(u64, 42), retired.mega_seqs[0]);
    // Slot remains pinned until pending cancel is consumed during retirement cleanup.
    try std.testing.expect(ps.isSlotPinned(2));
    try std.testing.expect(ps.takePendingCancel(2, 77));
    try std.testing.expect(!ps.takePendingCancel(2, 77));
    try std.testing.expect(!ps.isSlotPinned(2));

    // Error reset clears all pinning & pending cancel state cleanly.
    ps.beginInflight(inf);
    _ = ps.requestDeferredCancel(2, 77);
    ps.clearOnError();
    try std.testing.expect(!ps.hasInflight());
    try std.testing.expect(!ps.isSlotPinned(2));
}

test "StepPipelineState disjoint overlap gate guards decode batches, TP>1, and scratch sync" {
    var ps = StepPipelineState.init(true);
    var pf_inf = InflightStep{
        .mode = .batch_eager,
        .io_slot = 0,
        .n_cands = 1,
        .n_sample = 0,
        .n_decode = 0,
        .pf_toks_this_step = 512,
    };
    pf_inf.cands[0] = .{ .slot_idx = 0, .req_id = 1, .pos_start = 0, .len = 512, .is_decode = false, .is_last = false, .do_sample = false };
    ps.beginInflight(pf_inf);

    const disjoint_pf = [_]StepCandidateMeta{.{ .slot_idx = 1, .req_id = 2, .pos_start = 0, .len = 256, .is_decode = false, .is_last = false, .do_sample = false }};
    const same_slot_pf = [_]StepCandidateMeta{.{ .slot_idx = 0, .req_id = 1, .pos_start = 512, .len = 256, .is_decode = false, .is_last = false, .do_sample = false }};
    const disjoint_dec = [_]StepCandidateMeta{.{ .slot_idx = 1, .req_id = 2, .pos_start = 10, .len = 1, .is_decode = true, .is_last = false, .do_sample = true }};

    try std.testing.expect(ps.canOverlapDisjointBatch(&disjoint_pf, 1, false));
    try std.testing.expect(!ps.canOverlapDisjointBatch(&same_slot_pf, 1, false));
    try std.testing.expect(!ps.canOverlapDisjointBatch(&disjoint_dec, 1, false));
    try std.testing.expect(!ps.canOverlapDisjointBatch(&disjoint_pf, 4, false));
    try std.testing.expect(!ps.canOverlapDisjointBatch(&disjoint_pf, 1, true));
}

test "StepPipelineState host-GPU overlap simulation matches synchronous token output" {
    // Deterministic toy token recurrence x_{t+1} = (x_t * 7 + 13) % 97 across two requests,
    // verifying exact-token parity between pipelined double-buffered execution and sync execution,
    // including mid-flight request cancellation and slot reuse.
    const nextTok = struct {
        fn eval(prev: u32) u32 {
            return (prev * 7 + 13) % 97;
        }
    }.eval;

    const RunResult = struct {
        out0: [8]u32,
        out1_len: usize,
        out2: [6]u32,
    };

    const runSim = struct {
        fn exec(pipeline_on: bool) !RunResult {
            var ps = StepPipelineState.init(pipeline_on);
            var out_bufs: [2][4]u32 = @splat(@splat(0));

            const Slot = struct {
                in_use: bool = false,
                req_id: u64 = 0,
                last_tok: u32 = 0,
                emitted: usize = 0,
                target_len: usize = 0,
            };
            var slots: [2]Slot = .{ .{}, .{} };
            slots[0] = .{ .in_use = true, .req_id = 1, .last_tok = 5, .emitted = 0, .target_len = 8 };
            slots[1] = .{ .in_use = true, .req_id = 2, .last_tok = 19, .emitted = 0, .target_len = 8 };

            var out0: [8]u32 = @splat(0);
            var out1_len: usize = 0;
            var out2: [6]u32 = @splat(0);
            var req3_queued = true;
            var step_idx: usize = 0;

            while (slots[0].in_use or slots[1].in_use or ps.hasInflight()) : (step_idx += 1) {
                if (ps.hasInflight()) {
                    const ret = ps.finishInflight().?;
                    for (ret.cands[0..ret.n_cands], 0..) |c, bi| {
                        const s = &slots[c.slot_idx];
                        if (ps.takePendingCancel(c.slot_idx, c.req_id)) {
                            s.* = .{};
                            continue;
                        }
                        const tok = out_bufs[ret.io_slot][bi];
                        if (c.req_id == 1) out0[s.emitted] = tok;
                        if (c.req_id == 2) out1_len += 1;
                        if (c.req_id == 3) out2[s.emitted] = tok;
                        s.last_tok = tok;
                        s.emitted += 1;
                        if (s.emitted >= s.target_len) {
                            s.* = .{};
                        }
                    }
                }

                // Admit req 3 into freed slot 1 once req 2 was cancelled and retired.
                if (req3_queued and !slots[1].in_use and !ps.isSlotPinned(1)) {
                    slots[1] = .{ .in_use = true, .req_id = 3, .last_tok = 41, .emitted = 0, .target_len = 6 };
                    req3_queued = false;
                }

                var inf = InflightStep{
                    .mode = .batch_graph,
                    .io_slot = if (ps.enabled) ps.acquireIoSlot() else 0,
                };
                for (&slots, 0..) |*s, si| {
                    if (!s.in_use or ps.isSlotPinned(si)) continue;
                    const bi = inf.n_cands;
                    inf.cands[bi] = .{
                        .slot_idx = si,
                        .req_id = s.req_id,
                        .pos_start = @intCast(s.emitted),
                        .len = 1,
                        .is_decode = true,
                        .is_last = false,
                        .do_sample = true,
                    };
                    inf.sample_idx[bi] = @intCast(bi);
                    out_bufs[inf.io_slot][bi] = nextTok(s.last_tok);
                    inf.n_cands += 1;
                    inf.n_sample += 1;
                    inf.n_decode += 1;
                }

                if (inf.n_cands == 0) break;

                if (ps.enabled) {
                    ps.beginInflight(inf);
                    // Cancel req 2 while its 3rd decode step is in flight on GPU.
                    if (slots[1].in_use and slots[1].req_id == 2 and slots[1].emitted == 2) {
                        std.debug.assert(ps.requestDeferredCancel(1, 2));
                        std.debug.assert(ps.isSlotPinned(1));
                    }
                } else {
                    for (inf.cands[0..inf.n_cands], 0..) |c, bi| {
                        const s = &slots[c.slot_idx];
                        const tok = out_bufs[inf.io_slot][bi];
                        if (c.req_id == 1) out0[s.emitted] = tok;
                        if (c.req_id == 2) out1_len += 1;
                        if (c.req_id == 3) out2[s.emitted] = tok;
                        s.last_tok = tok;
                        s.emitted += 1;
                        if (s.emitted >= s.target_len) s.* = .{};
                    }
                    if (slots[1].in_use and slots[1].req_id == 2 and slots[1].emitted == 3) {
                        slots[1] = .{};
                    }
                }
            }

            return .{ .out0 = out0, .out1_len = out1_len, .out2 = out2 };
        }
    }.exec;

    const sync_res = try runSim(false);
    const pipe_res = try runSim(true);
    try std.testing.expectEqualSlices(u32, &sync_res.out0, &pipe_res.out0);
    try std.testing.expectEqualSlices(u32, &sync_res.out2, &pipe_res.out2);
    // Sync cancels after emitting 3rd step; pipelined defers cancellation during 3rd step so it suppresses the post-cancel token.
    try std.testing.expectEqual(@as(usize, 2), pipe_res.out1_len);
}

test "StepPipelineState.shouldPipelineBatch gates pure decode only" {
    const on = StepPipelineState.init(true);
    try std.testing.expect(on.shouldPipelineBatch(1, 0));
    try std.testing.expect(on.shouldPipelineBatch(4, 0));
    try std.testing.expect(!on.shouldPipelineBatch(0, 256));
    try std.testing.expect(!on.shouldPipelineBatch(1, 64));
    try std.testing.expect(!on.shouldPipelineBatch(0, 0));

    const off = StepPipelineState.init(false);
    try std.testing.expect(!off.shouldPipelineBatch(1, 0));
    try std.testing.expect(!off.shouldPipelineBatch(4, 0));
}

test "computeCuMaskSplit handles pure decode, pure prefill, idle, and mixed c=1..16 across 36/72/96 CUs" {
    const cfg: CuMaskRegimeConfig = .{};

    // Pure decode / pure prefill / idle get 100% CUs on every GPU size.
    for ([_]u32{ 12, 36, 72, 96 }) |total_cus| {
        const pd = computeCuMaskSplit(total_cus, 4, 0, cfg);
        try std.testing.expectEqual(CuMaskRegime.pure_decode, pd.regime);
        try std.testing.expectEqual(total_cus, pd.decode_cus);
        try std.testing.expectEqual(total_cus, pd.prefill_cus);
        try std.testing.expect(!pd.isComplementary());

        const pp = computeCuMaskSplit(total_cus, 0, 512, cfg);
        try std.testing.expectEqual(CuMaskRegime.pure_prefill, pp.regime);
        try std.testing.expectEqual(total_cus, pp.decode_cus);
        try std.testing.expectEqual(total_cus, pp.prefill_cus);
        try std.testing.expect(!pp.isComplementary());

        const idle = computeCuMaskSplit(total_cus, 0, 0, cfg);
        try std.testing.expectEqual(CuMaskRegime.idle, idle.regime);
        try std.testing.expectEqual(total_cus, idle.decode_cus);
        try std.testing.expectEqual(total_cus, idle.prefill_cus);
    }

    // Small GPU (< min_partition_cus) stays unmasked in mixed mode.
    const small = computeCuMaskSplit(12, 2, 256, cfg);
    try std.testing.expectEqual(CuMaskRegime.mixed, small.regime);
    try std.testing.expectEqual(@as(u32, 12), small.decode_cus);
    try std.testing.expectEqual(@as(u32, 12), small.prefill_cus);
    try std.testing.expect(!small.isComplementary());

    // Zero CU defensive guard.
    const zero = computeCuMaskSplit(0, 1, 1, cfg);
    try std.testing.expectEqual(CuMaskRegime.idle, zero.regime);
    try std.testing.expectEqual(@as(u32, 0), zero.decode_cus);

    // Mixed c=1..16 across gfx1011 (36), gfx1030 (72), gfx1100 (96).
    for ([_]u32{ 36, 72, 96 }) |total_cus| {
        var prev_dec: u32 = 0;
        for (1..17) |n_dec| {
            const s = computeCuMaskSplit(total_cus, n_dec, 512, cfg);
            try std.testing.expectEqual(CuMaskRegime.mixed, s.regime);
            try std.testing.expect(s.isComplementary());
            try std.testing.expectEqual(total_cus, s.decode_cus + s.prefill_cus);
            try std.testing.expect(s.decode_cus >= 1 and s.prefill_cus >= 1);
            try std.testing.expect(s.decode_cus >= prev_dec); // monotonic with c
            try std.testing.expect(s.decode_cus <= (total_cus * cfg.max_decode_pct) / 100);
            prev_dec = s.decode_cus;
        }
    }

    // Exact spot checks: at c=1 mixed matches 25%/75%; scales up smoothly by c=16.
    try std.testing.expectEqual(@as(u32, 9), computeCuMaskSplit(36, 1, 128, cfg).decode_cus);
    try std.testing.expectEqual(@as(u32, 27), computeCuMaskSplit(36, 16, 128, cfg).decode_cus);
    try std.testing.expectEqual(@as(u32, 18), computeCuMaskSplit(72, 1, 128, cfg).decode_cus);
    try std.testing.expectEqual(@as(u32, 30), computeCuMaskSplit(72, 4, 128, cfg).decode_cus);
    try std.testing.expectEqual(@as(u32, 48), computeCuMaskSplit(72, 8, 128, cfg).decode_cus);
    try std.testing.expectEqual(@as(u32, 54), computeCuMaskSplit(72, 16, 128, cfg).decode_cus);
    try std.testing.expectEqual(@as(u32, 24), computeCuMaskSplit(96, 1, 128, cfg).decode_cus);
    try std.testing.expectEqual(@as(u32, 72), computeCuMaskSplit(96, 16, 128, cfg).decode_cus);
}

test "CuMaskRegimeController hysteresis suppresses redundant updates and tracks transitions" {
    var ctrl = CuMaskRegimeController.init(.{
        .hysteresis_cus = 5,
    });

    // Initial pure decode commits once.
    const r0 = ctrl.update(72, 1, 0);
    try std.testing.expect(r0.regime_changed and r0.anyMaskChanged());
    try std.testing.expectEqual(@as(u64, 1), ctrl.transitions);

    // Repeating pure decode is a strict no-op.
    const r1 = ctrl.update(72, 4, 0);
    try std.testing.expect(!r1.regime_changed and !r1.anyMaskChanged());
    try std.testing.expectEqual(@as(u64, 1), ctrl.suppressed_updates);

    // pure_decode -> pure_prefill: regime changes, but both masks stay full (zero ioctls).
    const r2 = ctrl.update(72, 0, 512);
    try std.testing.expect(r2.regime_changed);
    try std.testing.expect(!r2.anyMaskChanged());
    try std.testing.expectEqual(@as(u64, 1), ctrl.transitions);
    try std.testing.expectEqual(@as(u64, 2), ctrl.suppressed_updates);

    // Enter mixed c=1 (18/54) -> commits immediately.
    const r3 = ctrl.update(72, 1, 512);
    try std.testing.expect(r3.regime_changed and r3.decode_changed and r3.prefill_changed);
    try std.testing.expectEqual(@as(u32, 18), r3.split.decode_cus);
    try std.testing.expectEqual(@as(u32, 54), r3.split.prefill_cus);

    // Mixed c=2 wants 22/50 (delta=4 < hysteresis=5) -> suppressed, stays 18/54!
    const r4 = ctrl.update(72, 2, 512);
    try std.testing.expect(!r4.anyMaskChanged());
    try std.testing.expectEqual(@as(u32, 18), r4.split.decode_cus);
    try std.testing.expectEqual(@as(u64, 3), ctrl.suppressed_updates);

    // Mixed c=4 wants 30/42 (delta=12 >= 5) -> commits immediately!
    const r5 = ctrl.update(72, 4, 512);
    try std.testing.expect(r5.decode_changed and r5.prefill_changed);
    try std.testing.expect(!r5.regime_changed);
    try std.testing.expectEqual(@as(u32, 30), r5.split.decode_cus);
    try std.testing.expectEqual(@as(u32, 42), r5.split.prefill_cus);

    // Mixed c=10 hits max clamp bound (54/18) -> commits even if hysteresis were large.
    var ctrl_bound = CuMaskRegimeController.init(.{ .hysteresis_cus = 100 });
    _ = ctrl_bound.update(72, 8, 512); // 48/24
    const rb = ctrl_bound.update(72, 10, 512); // 54/18 = max_dec
    try std.testing.expect(rb.anyMaskChanged());
    try std.testing.expectEqual(@as(u32, 54), rb.split.decode_cus);

    // Changing total_cus forces a clean recompute.
    const r6 = ctrl.update(96, 4, 512);
    try std.testing.expect(r6.decode_changed and r6.prefill_changed);
    try std.testing.expectEqual(@as(u32, 41), r6.split.decode_cus);
    try std.testing.expectEqual(@as(u32, 55), r6.split.prefill_cus);
}
