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

pub const QueueRole = enum {
    /// Single shared compute queue (legacy default across all engines).
    unified,
    /// Latency-critical decode queue (eligible for realtime priority and CU partitioning).
    decode,
    /// Throughput-oriented prefill queue (eligible for background/complement CU partitioning).
    prefill,
};

/// Converts a structurally matching role enum (e.g. `hal.QueueRole`) into `QueueRole`.
pub inline fn queueRoleFrom(role: anytype) QueueRole {
    return switch (role) {
        .unified => .unified,
        .decode => .decode,
        .prefill => .prefill,
    };
}

/// Converts `QueueRole` into a structurally matching target role enum (e.g. `hal.QueueRole`).
pub inline fn queueRoleInto(comptime TargetRole: type, role: QueueRole) TargetRole {
    return switch (role) {
        .unified => .unified,
        .decode => .decode,
        .prefill => .prefill,
    };
}

/// Shared safety guard mirroring `hal.arch_policy.canUseInterCtaBarrier`.
pub inline fn canUseInterCtaBarrier(cu_mask_restricted: bool) bool {
    return !cu_mask_restricted;
}

/// Per-rank dual-queue barrier and concurrency eligibility snapshot.
pub const DualQueueBarrierPolicy = struct {
    cu_mask_restricted: bool = false,
    split_mode: bool = false,
    scratch_disjoint: bool = false,

    pub inline fn canUseInterCtaBarrier(self: DualQueueBarrierPolicy) bool {
        return !self.cu_mask_restricted;
    }

    pub inline fn canUseVerifyMega(self: DualQueueBarrierPolicy) bool {
        return !self.cu_mask_restricted;
    }

    pub inline fn canUseStreamKBarrier(self: DualQueueBarrierPolicy) bool {
        return !self.cu_mask_restricted;
    }

    pub inline fn canOverlapConcurrentQueues(self: DualQueueBarrierPolicy) bool {
        return self.split_mode and self.scratch_disjoint;
    }
};

/// Live step dispatch decision produced by `DualQueueEngineAdapter`.
pub const DualQueueDispatchDecision = struct {
    active_role: QueueRole = .unified,
    prefill_role: ?QueueRole = null,
    regime: CuMaskRegime = .idle,
    split: CuMaskSplit = .{ .regime = .idle, .total_cus = 0, .decode_cus = 0, .prefill_cus = 0 },
    cu_mask_restricted: bool = false,
    allow_verify_mega: bool = true,
    allow_stream_k_barrier: bool = true,
    allow_mpk_step_epilogue: bool = true,
    concurrent_queues_active: bool = false,
};

/// Engine-side adapter bridging merged `#491` `hal.DualQueueSet` /
/// `hal.DualQueueScratchGuard` / `canUseInterCtaBarrier` with `StepPipelineState`.
///
/// Uses zero-overhead duck-typing so `step_pipeline.zig` remains a standalone
/// module (no `../hal/hal.zig` import outside the test module root).
pub const DualQueueEngineAdapter = struct {
    split_mode: bool = false,
    active_role: QueueRole = .unified,
    cu_mask_restricted: bool = false,
    rank_cu_mask_restricted: [MAX_PIPELINE_RANKS]bool = @splat(false),
    scratch_disjoint: [MAX_PIPELINE_RANKS]bool = @splat(false),
    rank_count: usize = 1,
    regime_ctrl: CuMaskRegimeController = .{},
    last_update: ?CuMaskRegimeUpdate = null,
    total_role_switches: u64 = 0,
    total_barrier_suppressions: u64 = 0,

    pub fn initUnified(rank_count: usize) DualQueueEngineAdapter {
        std.debug.assert(rank_count <= MAX_PIPELINE_RANKS);
        return .{
            .split_mode = false,
            .active_role = .unified,
            .rank_count = rank_count,
        };
    }

    pub fn initFromConfig(
        split_mode: bool,
        rank_count: usize,
        config: CuMaskRegimeConfig,
    ) DualQueueEngineAdapter {
        std.debug.assert(rank_count <= MAX_PIPELINE_RANKS);
        return .{
            .split_mode = split_mode,
            .active_role = if (split_mode) .decode else .unified,
            .rank_count = rank_count,
            .regime_ctrl = CuMaskRegimeController.init(config),
        };
    }

    /// Synchronizes split mode, per-rank CU-mask restrictions, and scratch
    /// disjointness from a `hal.DualQueueSet`.
    pub fn syncFromDualQueueSet(self: *DualQueueEngineAdapter, dual_q: anytype) void {
        const n = @min(dual_q.rank_count, MAX_PIPELINE_RANKS);
        self.split_mode = dual_q.split_mode;
        self.rank_count = n;
        var any_restricted = false;
        for (0..MAX_PIPELINE_RANKS) |r| {
            if (r < n) {
                const restricted = dual_q.cu_mask_restricted[r];
                self.rank_cu_mask_restricted[r] = restricted;
                self.scratch_disjoint[r] = dual_q.scratch[r].isDisjoint();
                if (restricted) any_restricted = true;
            } else {
                self.rank_cu_mask_restricted[r] = false;
                self.scratch_disjoint[r] = false;
            }
        }
        self.cu_mask_restricted = any_restricted;
        if (!self.split_mode) {
            self.setActiveRole(.unified);
        } else if (self.active_role == .unified) {
            self.setActiveRole(.decode);
        }
    }

    fn setActiveRole(self: *DualQueueEngineAdapter, next_role: QueueRole) void {
        if (self.active_role != next_role) {
            self.active_role = next_role;
            self.total_role_switches += 1;
        }
    }

    pub fn isCuMaskRestricted(self: *const DualQueueEngineAdapter) bool {
        return self.cu_mask_restricted;
    }

    pub fn canUseInterCtaBarrierForAll(self: *const DualQueueEngineAdapter) bool {
        return canUseInterCtaBarrier(self.cu_mask_restricted);
    }

    pub fn canUseInterCtaBarrierForRank(self: *const DualQueueEngineAdapter, rank: usize) bool {
        if (rank >= self.rank_count or rank >= MAX_PIPELINE_RANKS) return false;
        return canUseInterCtaBarrier(self.rank_cu_mask_restricted[rank]);
    }

    pub fn canUseVerifyMega(self: *const DualQueueEngineAdapter) bool {
        return canUseInterCtaBarrier(self.cu_mask_restricted);
    }

    pub fn canUseStreamKBarrier(self: *const DualQueueEngineAdapter) bool {
        return canUseInterCtaBarrier(self.cu_mask_restricted);
    }

    pub fn canOverlapRank(self: *const DualQueueEngineAdapter, rank: usize) bool {
        if (!self.split_mode or rank >= self.rank_count or rank >= MAX_PIPELINE_RANKS) return false;
        return self.scratch_disjoint[rank];
    }

    pub fn allRanksScratchDisjoint(self: *const DualQueueEngineAdapter) bool {
        if (!self.split_mode or self.rank_count == 0) return false;
        for (0..self.rank_count) |r| {
            if (!self.scratch_disjoint[r]) return false;
        }
        return true;
    }

    pub fn barrierPolicyForRank(self: *const DualQueueEngineAdapter, rank: usize) DualQueueBarrierPolicy {
        if (rank >= self.rank_count or rank >= MAX_PIPELINE_RANKS) {
            return .{ .cu_mask_restricted = true, .split_mode = false, .scratch_disjoint = false };
        }
        return .{
            .cu_mask_restricted = self.rank_cu_mask_restricted[rank],
            .split_mode = self.split_mode,
            .scratch_disjoint = self.scratch_disjoint[rank],
        };
    }

    fn buildDecision(
        self: *DualQueueEngineAdapter,
        split: CuMaskSplit,
        effective_restricted: bool,
        max_resident_ctas: u32,
        requested_ctas: u32,
        n_decode: usize,
        n_prefill: usize,
    ) DualQueueDispatchDecision {
        const all_disjoint = self.allRanksScratchDisjoint();
        const next_role: QueueRole = if (!self.split_mode)
            .unified
        else if (n_decode > 0)
            .decode
        else if (n_prefill > 0)
            .prefill
        else
            .decode;
        self.setActiveRole(next_role);

        const concurrent = self.split_mode and all_disjoint and n_decode > 0 and n_prefill > 0;
        const prefill_role: ?QueueRole = if (concurrent) .prefill else null;
        const barrier_ok = canUseInterCtaBarrier(effective_restricted);
        const mpk_ok = barrier_ok and
            StepPipelineState.canUseMpkStepEpilogue(
                split,
                split.decode_cus,
                split.total_cus,
                max_resident_ctas,
                requested_ctas,
            );
        if (!barrier_ok) {
            self.total_barrier_suppressions += 1;
        }
        return .{
            .active_role = next_role,
            .prefill_role = prefill_role,
            .regime = split.regime,
            .split = split,
            .cu_mask_restricted = effective_restricted,
            .allow_verify_mega = barrier_ok,
            .allow_stream_k_barrier = barrier_ok,
            .allow_mpk_step_epilogue = mpk_ok,
            .concurrent_queues_active = concurrent,
        };
    }

    /// Computes the live queue-role and barrier-safety decision for the next step.
    /// In unified mode (`split_mode == false`), barriers are suppressed only if an
    /// external CU-mask restriction is reported. In split mode, complementary CU
    /// partitions also suppress cooperative inter-CTA barriers (`verify_mega`,
    /// Stream-K barrier epilogue, and MPK step epilogue).
    pub fn resolveStepDispatch(
        self: *DualQueueEngineAdapter,
        total_cus: u32,
        n_decode: usize,
        n_prefill: usize,
        max_resident_ctas: u32,
        requested_ctas: u32,
    ) DualQueueDispatchDecision {
        const upd = self.regime_ctrl.update(total_cus, n_decode, n_prefill);
        self.last_update = upd;
        const effective_restricted = self.cu_mask_restricted or (self.split_mode and upd.split.isComplementary());
        return self.buildDecision(upd.split, effective_restricted, max_resident_ctas, requested_ctas, n_decode, n_prefill);
    }

    /// Applies the live dynamic `SET_CU_MASK` regime on `dev`/`dual_q` for `rank`,
    /// refreshes actual hardware restriction state (even if the ioctl errors), and
    /// returns the authoritative dispatch decision for the step.
    pub fn applyLiveStep(
        self: *DualQueueEngineAdapter,
        dev: anytype,
        dual_q: anytype,
        rank: usize,
        total_cus: u32,
        n_decode: usize,
        n_prefill: usize,
        max_resident_ctas: u32,
        requested_ctas: u32,
    ) !DualQueueDispatchDecision {
        std.debug.assert(rank < dual_q.rank_count);
        self.syncFromDualQueueSet(dual_q);
        if (self.split_mode) {
            const dev_idx: u32 = @intCast(rank);
            const dq = dual_q.decode_q[rank];
            const pq = dual_q.prefill_q[rank];
            const apply_res = dev.applyDynamicCuMaskRegime(dev_idx, dq, pq, n_decode, n_prefill);
            dual_q.refreshCuMaskState(dev, rank);
            self.syncFromDualQueueSet(dual_q);
            _ = try apply_res;
        }
        const upd = self.regime_ctrl.update(total_cus, n_decode, n_prefill);
        self.last_update = upd;
        return self.buildDecision(upd.split, self.cu_mask_restricted, max_resident_ctas, requested_ctas, n_decode, n_prefill);
    }

    /// Returns the queue handle from `dual_q` matching the current `active_role`.
    pub fn queueForActiveRole(self: *const DualQueueEngineAdapter, dual_q: anytype, rank: usize) @TypeOf(dual_q.decode_q[0]) {
        return switch (self.active_role) {
            .prefill => dual_q.prefill_q[rank],
            .unified, .decode => dual_q.decode_q[rank],
        };
    }

    pub fn resetRegimeHistory(self: *DualQueueEngineAdapter) void {
        self.regime_ctrl.reset();
        self.last_update = null;
    }
};

/// Snapshot of a GPU step currently in flight on double-buffered I/O resources.
pub const InflightStep = struct {
    mode: PipelineMode = .none,
    io_slot: u8 = 0,
    queue_role: QueueRole = .unified,
    cu_mask_restricted: bool = false,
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
    dual_queue: DualQueueEngineAdapter = .{},

    pub fn init(enabled: bool) StepPipelineState {
        return .{ .enabled = enabled };
    }

    pub fn syncDualQueue(self: *StepPipelineState, dual_q: anytype) void {
        self.dual_queue.syncFromDualQueueSet(dual_q);
    }

    pub fn activeQueueRole(self: *const StepPipelineState) QueueRole {
        return self.dual_queue.active_role;
    }

    pub fn isCuMaskRestricted(self: *const StepPipelineState) bool {
        return self.dual_queue.isCuMaskRestricted();
    }

    pub fn canUseVerifyMega(self: *const StepPipelineState) bool {
        return self.dual_queue.canUseVerifyMega();
    }

    pub fn canUseStreamKBarrier(self: *const StepPipelineState) bool {
        return self.dual_queue.canUseStreamKBarrier();
    }

    pub fn canUseDualQueueOverlap(self: *const StepPipelineState, rank: usize) bool {
        return self.dual_queue.canOverlapRank(rank);
    }

    pub fn planStepQueueDispatch(
        self: *StepPipelineState,
        total_cus: u32,
        n_decode: usize,
        n_prefill: usize,
        max_resident_ctas: u32,
        requested_ctas: u32,
    ) DualQueueDispatchDecision {
        return self.dual_queue.resolveStepDispatch(total_cus, n_decode, n_prefill, max_resident_ctas, requested_ctas);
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
        if (self.dual_queue.split_mode and !self.dual_queue.canOverlapRank(0)) return false;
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

    /// Plans a 2-stage NanoFlow intra-step nano-batch split for the live step.
    pub fn planNanoBatchStep(input: NanoBatchInput, config: NanoBatchConfig) NanoBatchPlan {
        return planNanoBatches(input, config);
    }

    /// Returns true only when the active CU-mask regime is unmasked (full CU
    /// residency) and all requested persistent CTAs fit resident on the GPU.
    /// Prevents device-side MPK step-epilogue deadlocks under `SET_CU_MASK`.
    pub fn canUseMpkStepEpilogue(
        split: CuMaskSplit,
        active_cus: u32,
        full_cus: u32,
        max_resident_ctas: u32,
        requested_ctas: u32,
    ) bool {
        return split.regime != .mixed and
            full_cus > 0 and
            active_cus >= full_cus and
            requested_ctas > 0 and
            requested_ctas <= max_resident_ctas;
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
// NanoFlow 2-stage intra-step nano-batching planner (S3 P1)
// ---------------------------------------------------------------------------

pub const NanoBatchBypassReason = enum(u8) {
    none,
    invalid_inputs,
    batch_too_small,
    insufficient_cus,
    scratch_budget_exceeded,
    no_overlap_gain,
};

pub const NanoBatchConfig = struct {
    /// Minimum active request batch size before splitting into `NB0` / `NB1`.
    min_split_batch: u32 = 8,
    /// Minimum live active CU count before enabling 2-stage nano-batching.
    min_split_cus: u32 = 16,
    /// Minimum CUs reserved for each nano-batch stage when split.
    min_cus_per_stage: u32 = 4,
    /// Target CU share (percent) for the memory-bound `NB0` stage
    /// (attention / `SDMA1` / P2P); the complement executes `NB1` GEMMs.
    nb0_mem_cu_pct: u32 = 35,
    /// Bypass splitting when timing hints are supplied and 2-stage overlap does
    /// not strictly beat serial execution under the active GPU power cap.
    require_overlap_gain: bool = true,
};

/// Optional per-nano-batch stage durations and power draw for NanoFlow overlap accounting.
pub const NanoBatchStageCosts = struct {
    /// Compute-bound `NB1` GEMM duration (`FITQ 2.0` / `HI2 v7`) in microseconds.
    nb1_gemm_us: u64 = 0,
    /// Memory-bound `NB0` attention duration in microseconds.
    nb0_attn_us: u64 = 0,
    /// Asynchronous `SDMA1` offload/prefetch duration overlapped with `NB1` in microseconds.
    nb0_sdma1_us: u64 = 0,
    /// Inter-GPU P2P / collective transfer duration overlapped with `NB1` in microseconds.
    nb0_p2p_us: u64 = 0,
    /// Launch/barrier overhead added by 2-stage splitting in microseconds.
    split_overhead_us: u64 = 0,
    /// Active GPU power cap in watts (`0` = unconstrained / unspecified).
    power_cap_w: u32 = 0,
    /// Estimated draw of the compute-bound `NB1` GEMM stage in watts.
    gemm_power_w: u32 = 0,
    /// Estimated draw of the memory-bound `NB0` attention / `SDMA1` / P2P stage in watts.
    mem_power_w: u32 = 0,

    pub fn hasTimings(self: NanoBatchStageCosts) bool {
        return self.nb1_gemm_us > 0 or
            self.nb0_attn_us > 0 or
            self.nb0_sdma1_us > 0 or
            self.nb0_p2p_us > 0;
    }

    pub fn nb0MemTotalUs(self: NanoBatchStageCosts) u64 {
        return (self.nb0_attn_us +| self.nb0_sdma1_us) +| self.nb0_p2p_us;
    }
};

pub const NanoBatchOverlapBudget = struct {
    /// Unoverlapped serial time (`nb0_mem_us + nb1_gemm_us`).
    serial_us: u64 = 0,
    /// Total memory-bound `NB0` work (`nb0_attn_us + nb0_sdma1_us + nb0_p2p_us`).
    nb0_mem_us: u64 = 0,
    /// Compute-bound `NB1` GEMM duration.
    nb1_gemm_us: u64 = 0,
    /// Raw overlap window `min(nb0_mem_us, nb1_gemm_us)` prior to power-cap throttling.
    raw_overlap_us: u64 = 0,
    /// Effective overlap window after scaling for `power_cap_w` contention.
    throttled_overlap_us: u64 = 0,
    /// Non-overlapped tail `max(nb0_mem_us, nb1_gemm_us) - raw_overlap_us`.
    tail_us: u64 = 0,
    /// 2-stage launch/barrier overhead.
    split_overhead_us: u64 = 0,
    /// Estimated 2-stage wall time (`throttled_overlap_us + tail_us + split_overhead_us`).
    overlapped_us: u64 = 0,
    /// Latency saved vs serial execution (`serial_us - overlapped_us`, saturating at 0).
    hidden_us: u64 = 0,
    /// Combined instantaneous draw during overlap (`gemm_power_w + mem_power_w`).
    combined_power_w: u32 = 0,
    /// Active power cap copied from stage costs (`0` = unconstrained).
    power_cap_w: u32 = 0,
    /// True when `power_cap_w > 0` and `combined_power_w > power_cap_w` during overlap.
    power_throttled: bool = false,
    /// Throttle multiplier in basis points (`10_000` = 1.00x).
    throttle_bps: u32 = 10_000,
    /// Overlap savings in basis points (`hidden_us * 10_000 / serial_us`).
    overlap_efficiency_bps: u32 = 0,

    pub fn hasGain(self: NanoBatchOverlapBudget) bool {
        return self.overlapped_us < self.serial_us and self.hidden_us > 0;
    }
};

pub const NanoBatchInput = struct {
    /// Active decode requests in this step.
    n_decode: u32,
    /// Active prefill requests in this step (`0` if caller tracks prefill only by tokens).
    n_prefill_reqs: u32 = 0,
    /// Total prefill tokens in this step.
    prefill_toks: u32 = 0,
    /// Total GPU CUs reported by hardware caps (never hardcoded per arch).
    total_cus: u32,
    /// Currently active CUs under any live `SET_CU_MASK` partition (`<= total_cus`).
    active_cus: u32,
    /// Available scratch memory for double-buffered nano-batches (bytes).
    scratch_budget_bytes: u64 = 0,
    /// Per-request scratch footprint (bytes).
    scratch_per_req_bytes: u64 = 0,
    /// Per-prefill-token scratch footprint (bytes).
    scratch_per_prefill_tok_bytes: u64 = 0,
    /// Fixed per-stage scratch overhead (bytes).
    fixed_scratch_per_stage_bytes: u64 = 0,
    /// Optional overlap timing and power-cap inputs.
    stage_costs: NanoBatchStageCosts = .{},
};

/// Partition of an active step batch into balanced `NB0` / `NB1` nano-batches.
///
/// When `split == true`, `NB0` carries memory-bound attention / `SDMA1` / P2P
/// while `NB1` carries compute-bound `FITQ 2.0` / `HI2 v7` GEMMs.
pub const NanoBatchSplit = struct {
    split: bool,
    total_reqs: u32,
    nb0_reqs: u32,
    nb1_reqs: u32,
    nb0_decode_reqs: u32,
    nb1_decode_reqs: u32,
    nb0_prefill_toks: u32,
    nb1_prefill_toks: u32,
    active_cus: u32,
    nb0_cus: u32,
    nb1_cus: u32,

    pub fn isValid(self: NanoBatchSplit) bool {
        const req_sum = std.math.add(u32, self.nb0_reqs, self.nb1_reqs) catch return false;
        if (req_sum != self.total_reqs) return false;

        const dec_sum = std.math.add(u32, self.nb0_decode_reqs, self.nb1_decode_reqs) catch return false;
        if (dec_sum > self.total_reqs) return false;
        if (self.nb0_decode_reqs > self.nb0_reqs or self.nb1_decode_reqs > self.nb1_reqs) return false;

        const cu_sum = std.math.add(u32, self.nb0_cus, self.nb1_cus) catch return false;
        if (cu_sum > self.active_cus) return false;

        if (!self.split) {
            return self.nb1_reqs == 0 and
                self.nb1_decode_reqs == 0 and
                self.nb1_prefill_toks == 0 and
                self.nb1_cus == 0 and
                self.nb0_cus == self.active_cus;
        }
        const has_req_split = self.nb0_reqs >= 1 and self.nb1_reqs >= 1;
        const has_tok_only_split = self.total_reqs == 0 and
            self.nb0_prefill_toks >= 1 and
            self.nb1_prefill_toks >= 1;
        return (has_req_split or has_tok_only_split) and
            self.nb0_cus >= 1 and
            self.nb1_cus >= 1 and
            cu_sum == self.active_cus;
    }

    pub fn hasValidCuPartition(self: NanoBatchSplit) bool {
        if (!self.split) return self.nb0_cus == self.active_cus and self.nb1_cus == 0;
        const cu_sum = std.math.add(u32, self.nb0_cus, self.nb1_cus) catch return false;
        return self.nb0_cus >= 1 and self.nb1_cus >= 1 and cu_sum == self.active_cus;
    }
};

pub const NanoBatchPlan = struct {
    split: NanoBatchSplit,
    bypass_reason: NanoBatchBypassReason,
    required_scratch_bytes: u64,
    scratch_budget_bytes: u64,
    overlap: NanoBatchOverlapBudget,

    pub fn isSplit(self: NanoBatchPlan) bool {
        return self.split.split;
    }
};

fn makeNanoBatchBypass(
    total_reqs: u32,
    n_decode: u32,
    prefill_toks: u32,
    active_cus: u32,
    reason: NanoBatchBypassReason,
    required_scratch_bytes: u64,
    scratch_budget_bytes: u64,
    overlap: NanoBatchOverlapBudget,
) NanoBatchPlan {
    return .{
        .split = .{
            .split = false,
            .total_reqs = total_reqs,
            .nb0_reqs = total_reqs,
            .nb1_reqs = 0,
            .nb0_decode_reqs = n_decode,
            .nb1_decode_reqs = 0,
            .nb0_prefill_toks = prefill_toks,
            .nb1_prefill_toks = 0,
            .active_cus = active_cus,
            .nb0_cus = active_cus,
            .nb1_cus = 0,
        },
        .bypass_reason = reason,
        .required_scratch_bytes = required_scratch_bytes,
        .scratch_budget_bytes = scratch_budget_bytes,
        .overlap = overlap,
    };
}

fn computeStageScratchBytes(
    fixed_bytes: u64,
    n_reqs: u32,
    per_req_bytes: u64,
    prefill_toks: u32,
    per_tok_bytes: u64,
) ?u64 {
    const req_bytes = std.math.mul(u64, @as(u64, n_reqs), per_req_bytes) catch return null;
    const tok_bytes = std.math.mul(u64, @as(u64, prefill_toks), per_tok_bytes) catch return null;
    const with_reqs = std.math.add(u64, fixed_bytes, req_bytes) catch return null;
    return std.math.add(u64, with_reqs, tok_bytes) catch return null;
}

/// Computes deterministic, overflow-safe 2-stage NanoFlow overlap budget accounting
/// for `NB1` compute-bound GEMMs (`FITQ 2.0` / `HI2 v7`) overlapped against `NB0`
/// memory-bound attention, `SDMA1`, and P2P transfers under the GPU power cap.
pub fn computeNanoBatchOverlapBudget(costs: NanoBatchStageCosts) NanoBatchOverlapBudget {
    const nb0_mem_us = costs.nb0MemTotalUs();
    const nb1_gemm_us = costs.nb1_gemm_us;
    const serial_us = nb0_mem_us +| nb1_gemm_us;
    const raw_overlap_us = @min(nb0_mem_us, nb1_gemm_us);
    const tail_us = @max(nb0_mem_us, nb1_gemm_us) - raw_overlap_us;
    const combined_power_u64: u64 = @as(u64, costs.gemm_power_w) + @as(u64, costs.mem_power_w);
    const combined_power_w: u32 = @intCast(@min(combined_power_u64, @as(u64, std.math.maxInt(u32))));

    var power_throttled = false;
    var throttle_bps: u32 = 10_000;
    var throttled_overlap_us = raw_overlap_us;

    if (costs.power_cap_w > 0 and combined_power_u64 > costs.power_cap_w and raw_overlap_us > 0) {
        power_throttled = true;
        const cap_u128: u128 = costs.power_cap_w;
        const comb_u128: u128 = combined_power_u64;
        const bps_u128 = (comb_u128 * 10_000 + cap_u128 - 1) / cap_u128;
        throttle_bps = @intCast(@min(bps_u128, @as(u128, std.math.maxInt(u32))));
        const scaled_u128 = (@as(u128, raw_overlap_us) * comb_u128 + cap_u128 - 1) / cap_u128;
        throttled_overlap_us = @intCast(@min(scaled_u128, @as(u128, std.math.maxInt(u64))));
    }

    const overlapped_us = (throttled_overlap_us +| tail_us) +| costs.split_overhead_us;
    const hidden_us = if (overlapped_us < serial_us) serial_us - overlapped_us else 0;
    const efficiency_bps: u32 = if (serial_us > 0 and hidden_us > 0) blk: {
        const eff_u128 = (@as(u128, hidden_us) * 10_000) / @as(u128, serial_us);
        break :blk @intCast(@min(eff_u128, @as(u128, 10_000)));
    } else 0;

    return .{
        .serial_us = serial_us,
        .nb0_mem_us = nb0_mem_us,
        .nb1_gemm_us = nb1_gemm_us,
        .raw_overlap_us = raw_overlap_us,
        .throttled_overlap_us = throttled_overlap_us,
        .tail_us = tail_us,
        .split_overhead_us = costs.split_overhead_us,
        .overlapped_us = overlapped_us,
        .hidden_us = hidden_us,
        .combined_power_w = combined_power_w,
        .power_cap_w = costs.power_cap_w,
        .power_throttled = power_throttled,
        .throttle_bps = throttle_bps,
        .overlap_efficiency_bps = efficiency_bps,
    };
}

/// Deterministic, zero-alloc 2-stage NanoFlow intra-step nano-batching planner.
///
/// Splits active batches (`total_reqs >= min_split_batch`, default `8`; or
/// `prefill_toks >= min_split_batch` for token-only pure prefill with `total_reqs == 0`)
/// into balanced `NB0` / `NB1` micro-batches (odd counts biased to `NB0`, e.g. `9 -> 5/4`) with
/// complementary non-zero CU shares (`nb0_cus + nb1_cus == active_cus`). Cleanly
/// bypasses when batch size is too small, active CU mask is too narrow, double-buffered
/// scratch budget cannot fit both ping-pong buffers, inputs are invalid/overflow, or
/// power-capped timing estimates show no overlap gain.
pub fn planNanoBatches(input: NanoBatchInput, config: NanoBatchConfig) NanoBatchPlan {
    const overlap = computeNanoBatchOverlapBudget(input.stage_costs);
    const safe_active_cus = @min(input.active_cus, input.total_cus);

    const total_reqs = std.math.add(u32, input.n_decode, input.n_prefill_reqs) catch {
        return makeNanoBatchBypass(0, 0, 0, safe_active_cus, .invalid_inputs, 0, input.scratch_budget_bytes, overlap);
    };
    const token_only_pure_prefill = (total_reqs == 0 and input.prefill_toks > 0);
    if ((total_reqs == 0 and input.prefill_toks == 0) or input.total_cus == 0 or input.active_cus == 0 or input.active_cus > input.total_cus) {
        return makeNanoBatchBypass(total_reqs, input.n_decode, input.prefill_toks, safe_active_cus, .invalid_inputs, 0, input.scratch_budget_bytes, overlap);
    }

    const min_batch = @max(@as(u32, 2), config.min_split_batch);
    const effective_batch = if (token_only_pure_prefill) input.prefill_toks else total_reqs;
    if (effective_batch < min_batch) {
        return makeNanoBatchBypass(total_reqs, input.n_decode, input.prefill_toks, input.active_cus, .batch_too_small, 0, input.scratch_budget_bytes, overlap);
    }

    const min_per_stage = @max(@as(u32, 1), config.min_cus_per_stage);
    const min_cus_required: u64 = @max(@as(u64, 2), @max(@as(u64, config.min_split_cus), @as(u64, min_per_stage) * 2));
    if (@as(u64, input.active_cus) < min_cus_required) {
        return makeNanoBatchBypass(total_reqs, input.n_decode, input.prefill_toks, input.active_cus, .insufficient_cus, 0, input.scratch_budget_bytes, overlap);
    }

    // Balance decode and prefill requests across NB0 / NB1 (odd total goes to NB0: e.g., 9 -> 5/4).
    const nb1_dec = input.n_decode / 2;
    const nb0_dec = input.n_decode - nb1_dec;
    const nb0_pf_reqs, const nb1_pf_reqs = if (nb0_dec > nb1_dec)
        .{ input.n_prefill_reqs / 2, input.n_prefill_reqs - (input.n_prefill_reqs / 2) }
    else
        .{ input.n_prefill_reqs - (input.n_prefill_reqs / 2), input.n_prefill_reqs / 2 };

    const nb0_reqs = nb0_dec + nb0_pf_reqs;
    const nb1_reqs = nb1_dec + nb1_pf_reqs;

    // Distribute prefill tokens proportionally to prefill requests (or evenly if tracked by tokens only).
    var nb0_pf_toks: u32 = 0;
    var nb1_pf_toks: u32 = 0;
    if (input.prefill_toks > 0) {
        if (input.n_prefill_reqs == 0) {
            nb1_pf_toks = input.prefill_toks / 2;
            nb0_pf_toks = input.prefill_toks - nb1_pf_toks;
        } else {
            const toks_u64: u64 = input.prefill_toks;
            const pf_u64: u64 = input.n_prefill_reqs;
            const nb0_toks_u64 = (toks_u64 * @as(u64, nb0_pf_reqs) + (pf_u64 / 2)) / pf_u64;
            nb0_pf_toks = @intCast(@min(toks_u64, nb0_toks_u64));
            nb1_pf_toks = input.prefill_toks - nb0_pf_toks;
        }
    }

    // Ping-pong double-buffer scratch must hold the larger nano-batch on either slot.
    const nb0_scratch = computeStageScratchBytes(
        input.fixed_scratch_per_stage_bytes,
        nb0_reqs,
        input.scratch_per_req_bytes,
        nb0_pf_toks,
        input.scratch_per_prefill_tok_bytes,
    ) orelse {
        return makeNanoBatchBypass(total_reqs, input.n_decode, input.prefill_toks, input.active_cus, .scratch_budget_exceeded, std.math.maxInt(u64), input.scratch_budget_bytes, overlap);
    };
    const nb1_scratch = computeStageScratchBytes(
        input.fixed_scratch_per_stage_bytes,
        nb1_reqs,
        input.scratch_per_req_bytes,
        nb1_pf_toks,
        input.scratch_per_prefill_tok_bytes,
    ) orelse {
        return makeNanoBatchBypass(total_reqs, input.n_decode, input.prefill_toks, input.active_cus, .scratch_budget_exceeded, std.math.maxInt(u64), input.scratch_budget_bytes, overlap);
    };
    const required_double_buf = std.math.mul(u64, @max(nb0_scratch, nb1_scratch), 2) catch {
        return makeNanoBatchBypass(total_reqs, input.n_decode, input.prefill_toks, input.active_cus, .scratch_budget_exceeded, std.math.maxInt(u64), input.scratch_budget_bytes, overlap);
    };
    if (required_double_buf > 0 and required_double_buf > input.scratch_budget_bytes) {
        return makeNanoBatchBypass(total_reqs, input.n_decode, input.prefill_toks, input.active_cus, .scratch_budget_exceeded, required_double_buf, input.scratch_budget_bytes, overlap);
    }

    if (config.require_overlap_gain and input.stage_costs.hasTimings() and !overlap.hasGain()) {
        return makeNanoBatchBypass(total_reqs, input.n_decode, input.prefill_toks, input.active_cus, .no_overlap_gain, required_double_buf, input.scratch_budget_bytes, overlap);
    }

    const mem_pct = std.math.clamp(config.nb0_mem_cu_pct, 1, 99);
    const raw_nb0_cus: u32 = @intCast((@as(u64, input.active_cus) * @as(u64, mem_pct)) / 100);
    const nb0_cus = std.math.clamp(raw_nb0_cus, min_per_stage, input.active_cus - min_per_stage);
    const nb1_cus = input.active_cus - nb0_cus;

    return .{
        .split = .{
            .split = true,
            .total_reqs = total_reqs,
            .nb0_reqs = nb0_reqs,
            .nb1_reqs = nb1_reqs,
            .nb0_decode_reqs = nb0_dec,
            .nb1_decode_reqs = nb1_dec,
            .nb0_prefill_toks = nb0_pf_toks,
            .nb1_prefill_toks = nb1_pf_toks,
            .active_cus = input.active_cus,
            .nb0_cus = nb0_cus,
            .nb1_cus = nb1_cus,
        },
        .bypass_reason = .none,
        .required_scratch_bytes = required_double_buf,
        .scratch_budget_bytes = input.scratch_budget_bytes,
        .overlap = overlap,
    };
}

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

test "planNanoBatches bypasses small batches and splits c=8,9,12,16,32 cleanly" {
    const cfg: NanoBatchConfig = .{};

    // Bypass for c < 8.
    for ([_]u32{ 1, 4, 7 }) |c| {
        const plan = planNanoBatches(.{
            .n_decode = c,
            .total_cus = 72,
            .active_cus = 72,
        }, cfg);
        try std.testing.expect(!plan.isSplit());
        try std.testing.expectEqual(NanoBatchBypassReason.batch_too_small, plan.bypass_reason);
        try std.testing.expect(plan.split.isValid());
        try std.testing.expect(plan.split.hasValidCuPartition());
        try std.testing.expectEqual(c, plan.split.nb0_reqs);
        try std.testing.expectEqual(@as(u32, 0), plan.split.nb1_reqs);
        try std.testing.expectEqual(@as(u32, 72), plan.split.nb0_cus);
        try std.testing.expectEqual(@as(u32, 0), plan.split.nb1_cus);
    }

    // Balanced 2-stage splits for c = 8, 9, 12, 16, 32.
    const cases = [_]struct { c: u32, nb0: u32, nb1: u32 }{
        .{ .c = 8, .nb0 = 4, .nb1 = 4 },
        .{ .c = 9, .nb0 = 5, .nb1 = 4 },
        .{ .c = 12, .nb0 = 6, .nb1 = 6 },
        .{ .c = 16, .nb0 = 8, .nb1 = 8 },
        .{ .c = 32, .nb0 = 16, .nb1 = 16 },
    };
    for (cases) |tc| {
        const plan = StepPipelineState.planNanoBatchStep(.{
            .n_decode = tc.c,
            .total_cus = 72,
            .active_cus = 72,
        }, cfg);
        try std.testing.expect(plan.isSplit());
        try std.testing.expectEqual(NanoBatchBypassReason.none, plan.bypass_reason);
        try std.testing.expect(plan.split.isValid());
        try std.testing.expect(plan.split.hasValidCuPartition());
        try std.testing.expectEqual(tc.nb0, plan.split.nb0_reqs);
        try std.testing.expectEqual(tc.nb1, plan.split.nb1_reqs);
        try std.testing.expectEqual(tc.nb0, plan.split.nb0_decode_reqs);
        try std.testing.expectEqual(tc.nb1, plan.split.nb1_decode_reqs);
        try std.testing.expectEqual(@as(u32, 72), plan.split.nb0_cus + plan.split.nb1_cus);
        try std.testing.expect(plan.split.nb0_cus >= cfg.min_cus_per_stage);
        try std.testing.expect(plan.split.nb1_cus >= cfg.min_cus_per_stage);
    }

    // Odd mixed decode+prefill balances totals (e.g. 5 dec + 5 pf -> 5/5; 5 dec + 4 pf -> 5/4).
    const mixed_even = planNanoBatches(.{
        .n_decode = 5,
        .n_prefill_reqs = 5,
        .prefill_toks = 1000,
        .total_cus = 72,
        .active_cus = 72,
    }, cfg);
    try std.testing.expect(mixed_even.isSplit());
    try std.testing.expect(mixed_even.split.isValid());
    try std.testing.expectEqual(@as(u32, 5), mixed_even.split.nb0_reqs);
    try std.testing.expectEqual(@as(u32, 5), mixed_even.split.nb1_reqs);
    try std.testing.expectEqual(@as(u32, 3), mixed_even.split.nb0_decode_reqs);
    try std.testing.expectEqual(@as(u32, 2), mixed_even.split.nb1_decode_reqs);
    try std.testing.expectEqual(@as(u32, 1000), mixed_even.split.nb0_prefill_toks + mixed_even.split.nb1_prefill_toks);
    try std.testing.expectEqual(@as(u32, 400), mixed_even.split.nb0_prefill_toks);
    try std.testing.expectEqual(@as(u32, 600), mixed_even.split.nb1_prefill_toks);

    const mixed_odd = planNanoBatches(.{
        .n_decode = 5,
        .n_prefill_reqs = 4,
        .prefill_toks = 800,
        .total_cus = 72,
        .active_cus = 72,
    }, cfg);
    try std.testing.expect(mixed_odd.isSplit());
    try std.testing.expect(mixed_odd.split.isValid());
    try std.testing.expectEqual(@as(u32, 5), mixed_odd.split.nb0_reqs);
    try std.testing.expectEqual(@as(u32, 4), mixed_odd.split.nb1_reqs);
    try std.testing.expectEqual(@as(u32, 400), mixed_odd.split.nb0_prefill_toks);
    try std.testing.expectEqual(@as(u32, 400), mixed_odd.split.nb1_prefill_toks);

    // Token-only prefill (n_prefill_reqs == 0, prefill_toks > 0) splits tokens evenly.
    const tok_only_pf = planNanoBatches(.{
        .n_decode = 8,
        .prefill_toks = 513,
        .total_cus = 72,
        .active_cus = 72,
    }, cfg);
    try std.testing.expect(tok_only_pf.isSplit());
    try std.testing.expectEqual(@as(u32, 257), tok_only_pf.split.nb0_prefill_toks);
    try std.testing.expectEqual(@as(u32, 256), tok_only_pf.split.nb1_prefill_toks);

    // Token-only pure prefill (n_decode == 0, n_prefill_reqs == 0, prefill_toks > 0).
    const pure_tok_pf = planNanoBatches(.{
        .n_decode = 0,
        .n_prefill_reqs = 0,
        .prefill_toks = 513,
        .total_cus = 72,
        .active_cus = 72,
    }, cfg);
    try std.testing.expect(pure_tok_pf.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.none, pure_tok_pf.bypass_reason);
    try std.testing.expect(pure_tok_pf.split.isValid());
    try std.testing.expect(pure_tok_pf.split.hasValidCuPartition());
    try std.testing.expectEqual(@as(u32, 0), pure_tok_pf.split.total_reqs);
    try std.testing.expectEqual(@as(u32, 257), pure_tok_pf.split.nb0_prefill_toks);
    try std.testing.expectEqual(@as(u32, 256), pure_tok_pf.split.nb1_prefill_toks);

    // Token-only pure prefill respects min_batch floor (>= 2) and scratch gating.
    const pure_tok_min2 = planNanoBatches(.{
        .n_decode = 0,
        .prefill_toks = 2,
        .total_cus = 72,
        .active_cus = 72,
    }, .{ .min_split_batch = 2 });
    try std.testing.expect(pure_tok_min2.isSplit());
    try std.testing.expect(pure_tok_min2.split.isValid());
    try std.testing.expectEqual(@as(u32, 1), pure_tok_min2.split.nb0_prefill_toks);
    try std.testing.expectEqual(@as(u32, 1), pure_tok_min2.split.nb1_prefill_toks);

    const pure_tok_too_small = planNanoBatches(.{
        .n_decode = 0,
        .prefill_toks = 7,
        .total_cus = 72,
        .active_cus = 72,
    }, cfg);
    try std.testing.expect(!pure_tok_too_small.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.batch_too_small, pure_tok_too_small.bypass_reason);
    try std.testing.expect(pure_tok_too_small.split.isValid());

    const pure_tok_single = planNanoBatches(.{
        .n_decode = 0,
        .prefill_toks = 1,
        .total_cus = 72,
        .active_cus = 72,
    }, .{ .min_split_batch = 1 });
    try std.testing.expect(!pure_tok_single.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.batch_too_small, pure_tok_single.bypass_reason);
    try std.testing.expect(pure_tok_single.split.isValid());
}

test "planNanoBatches respects active CU masks across 18,24,36,48,72,96 and bypasses tiny masks" {
    const cfg: NanoBatchConfig = .{};

    // Tiny / restricted CU masks bypass cleanly without splitting.
    for ([_]u32{ 1, 4, 8, 12, 15 }) |active_cus| {
        const plan = planNanoBatches(.{
            .n_decode = 12,
            .total_cus = 72,
            .active_cus = active_cus,
        }, cfg);
        try std.testing.expect(!plan.isSplit());
        try std.testing.expectEqual(NanoBatchBypassReason.insufficient_cus, plan.bypass_reason);
        try std.testing.expect(plan.split.isValid());
        try std.testing.expectEqual(active_cus, plan.split.nb0_cus);
        try std.testing.expectEqual(@as(u32, 0), plan.split.nb1_cus);
    }

    // Active CU counts across device caps and masked partitions.
    for ([_]u32{ 18, 24, 36, 48, 72, 96 }) |active_cus| {
        const plan = planNanoBatches(.{
            .n_decode = 16,
            .total_cus = 96,
            .active_cus = active_cus,
        }, cfg);
        try std.testing.expect(plan.isSplit());
        try std.testing.expect(plan.split.isValid());
        try std.testing.expect(plan.split.hasValidCuPartition());
        try std.testing.expectEqual(active_cus, plan.split.nb0_cus + plan.split.nb1_cus);
        try std.testing.expect(plan.split.nb0_cus >= cfg.min_cus_per_stage);
        try std.testing.expect(plan.split.nb1_cus >= cfg.min_cus_per_stage);
        // Compute-bound NB1 GEMM stage receives at least as many CUs as memory-bound NB0.
        try std.testing.expect(plan.split.nb1_cus >= plan.split.nb0_cus);
    }

    // Custom min_cus_per_stage forces bypass when active_cus < 2 * min_cus_per_stage.
    const narrow = planNanoBatches(.{
        .n_decode = 12,
        .total_cus = 72,
        .active_cus = 18,
    }, .{ .min_split_cus = 16, .min_cus_per_stage = 10 });
    try std.testing.expect(!narrow.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.insufficient_cus, narrow.bypass_reason);
}

test "planNanoBatches gates double-buffered scratch budget including odd ping-pong slot sizing" {
    const cfg: NanoBatchConfig = .{};

    // c = 9 -> 5/4; ping-pong double buffer must hold 2 * 5 = 10 req slots + 2 * fixed.
    const per_req: u64 = 1024;
    const fixed: u64 = 512;
    const required_odd: u64 = 2 * (fixed + 5 * per_req); // 11264 bytes

    const fits_exact = planNanoBatches(.{
        .n_decode = 9,
        .total_cus = 72,
        .active_cus = 72,
        .scratch_budget_bytes = required_odd,
        .scratch_per_req_bytes = per_req,
        .fixed_scratch_per_stage_bytes = fixed,
    }, cfg);
    try std.testing.expect(fits_exact.isSplit());
    try std.testing.expectEqual(required_odd, fits_exact.required_scratch_bytes);

    const too_tight = planNanoBatches(.{
        .n_decode = 9,
        .total_cus = 72,
        .active_cus = 72,
        .scratch_budget_bytes = required_odd - 1,
        .scratch_per_req_bytes = per_req,
        .fixed_scratch_per_stage_bytes = fixed,
    }, cfg);
    try std.testing.expect(!too_tight.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.scratch_budget_exceeded, too_tight.bypass_reason);
    try std.testing.expectEqual(required_odd, too_tight.required_scratch_bytes);
    try std.testing.expect(too_tight.split.isValid());

    // Zero budget with non-zero demand bypasses cleanly.
    const zero_budget = planNanoBatches(.{
        .n_decode = 12,
        .total_cus = 72,
        .active_cus = 72,
        .scratch_budget_bytes = 0,
        .scratch_per_req_bytes = 4096,
    }, cfg);
    try std.testing.expect(!zero_budget.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.scratch_budget_exceeded, zero_budget.bypass_reason);

    // Prefill-token scratch overflow bypasses cleanly without integer panic.
    const overflow_scratch = planNanoBatches(.{
        .n_decode = 8,
        .n_prefill_reqs = 2,
        .prefill_toks = 1024,
        .total_cus = 72,
        .active_cus = 72,
        .scratch_budget_bytes = std.math.maxInt(u64),
        .scratch_per_prefill_tok_bytes = std.math.maxInt(u64) / 8,
    }, cfg);
    try std.testing.expect(!overflow_scratch.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.scratch_budget_exceeded, overflow_scratch.bypass_reason);
    try std.testing.expectEqual(std.math.maxInt(u64), overflow_scratch.required_scratch_bytes);
}

test "computeNanoBatchOverlapBudget accounts for NB1 GEMM vs NB0 attn/SDMA1/P2P under power cap" {
    // Within 175 W power cap: full overlap without throttling.
    const within_cap = computeNanoBatchOverlapBudget(.{
        .nb1_gemm_us = 400,
        .nb0_attn_us = 250,
        .nb0_sdma1_us = 80,
        .nb0_p2p_us = 50,
        .split_overhead_us = 20,
        .power_cap_w = 175,
        .gemm_power_w = 110,
        .mem_power_w = 60,
    });
    try std.testing.expectEqual(@as(u64, 380), within_cap.nb0_mem_us);
    try std.testing.expectEqual(@as(u64, 400), within_cap.nb1_gemm_us);
    try std.testing.expectEqual(@as(u64, 780), within_cap.serial_us);
    try std.testing.expectEqual(@as(u64, 380), within_cap.raw_overlap_us);
    try std.testing.expectEqual(@as(u64, 380), within_cap.throttled_overlap_us);
    try std.testing.expectEqual(@as(u64, 20), within_cap.tail_us);
    try std.testing.expectEqual(@as(u64, 420), within_cap.overlapped_us);
    try std.testing.expectEqual(@as(u64, 360), within_cap.hidden_us);
    try std.testing.expectEqual(@as(u32, 170), within_cap.combined_power_w);
    try std.testing.expect(!within_cap.power_throttled);
    try std.testing.expectEqual(@as(u32, 10_000), within_cap.throttle_bps);
    try std.testing.expectEqual(@as(u32, 4615), within_cap.overlap_efficiency_bps);
    try std.testing.expect(within_cap.hasGain());

    // Exceeding 175 W stretches the overlap window proportionally.
    const capped = computeNanoBatchOverlapBudget(.{
        .nb1_gemm_us = 400,
        .nb0_attn_us = 250,
        .nb0_sdma1_us = 80,
        .nb0_p2p_us = 50,
        .split_overhead_us = 20,
        .power_cap_w = 175,
        .gemm_power_w = 150,
        .mem_power_w = 70,
    });
    try std.testing.expect(capped.power_throttled);
    try std.testing.expectEqual(@as(u32, 220), capped.combined_power_w);
    try std.testing.expectEqual(@as(u32, 12_572), capped.throttle_bps);
    try std.testing.expectEqual(@as(u64, 478), capped.throttled_overlap_us);
    try std.testing.expectEqual(@as(u64, 518), capped.overlapped_us);
    try std.testing.expectEqual(@as(u64, 262), capped.hidden_us);
    try std.testing.expect(capped.hasGain());
    try std.testing.expect(capped.overlapped_us > within_cap.overlapped_us);

    // Severe power contention eliminates gain and causes planNanoBatches to bypass.
    const no_gain_plan = planNanoBatches(.{
        .n_decode = 8,
        .n_prefill_reqs = 4,
        .prefill_toks = 512,
        .total_cus = 72,
        .active_cus = 72,
        .stage_costs = .{
            .nb1_gemm_us = 400,
            .nb0_attn_us = 250,
            .nb0_sdma1_us = 80,
            .nb0_p2p_us = 50,
            .split_overhead_us = 20,
            .power_cap_w = 175,
            .gemm_power_w = 200,
            .mem_power_w = 200,
        },
    }, .{});
    try std.testing.expect(!no_gain_plan.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.no_overlap_gain, no_gain_plan.bypass_reason);
    try std.testing.expect(no_gain_plan.overlap.power_throttled);
    try std.testing.expect(!no_gain_plan.overlap.hasGain());

    // Pure compute (zero memory/SDMA/P2P) has zero overlap gain and bypasses cleanly.
    const pure_compute = planNanoBatches(.{
        .n_decode = 12,
        .total_cus = 72,
        .active_cus = 72,
        .stage_costs = .{ .nb1_gemm_us = 500 },
    }, .{});
    try std.testing.expect(!pure_compute.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.no_overlap_gain, pure_compute.bypass_reason);
}

test "planNanoBatches and overlap budget guard zero inputs and integer overflow" {
    const cfg: NanoBatchConfig = .{};

    const zero_reqs = planNanoBatches(.{
        .n_decode = 0,
        .n_prefill_reqs = 0,
        .total_cus = 72,
        .active_cus = 72,
    }, cfg);
    try std.testing.expect(!zero_reqs.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.invalid_inputs, zero_reqs.bypass_reason);
    try std.testing.expect(zero_reqs.split.isValid());

    const zero_total_cus = planNanoBatches(.{
        .n_decode = 12,
        .total_cus = 0,
        .active_cus = 0,
    }, cfg);
    try std.testing.expect(!zero_total_cus.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.invalid_inputs, zero_total_cus.bypass_reason);
    try std.testing.expect(zero_total_cus.split.isValid());

    const active_gt_total = planNanoBatches(.{
        .n_decode = 12,
        .total_cus = 36,
        .active_cus = 72,
    }, cfg);
    try std.testing.expect(!active_gt_total.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.invalid_inputs, active_gt_total.bypass_reason);
    try std.testing.expect(active_gt_total.split.isValid());
    try std.testing.expectEqual(@as(u32, 36), active_gt_total.split.active_cus);

    const req_overflow = planNanoBatches(.{
        .n_decode = std.math.maxInt(u32),
        .n_prefill_reqs = 1,
        .total_cus = 72,
        .active_cus = 72,
    }, cfg);
    try std.testing.expect(!req_overflow.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.invalid_inputs, req_overflow.bypass_reason);
    try std.testing.expect(req_overflow.split.isValid());

    const huge_cus = planNanoBatches(.{
        .n_decode = 16,
        .total_cus = std.math.maxInt(u32),
        .active_cus = std.math.maxInt(u32),
    }, cfg);
    try std.testing.expect(huge_cus.isSplit());
    try std.testing.expect(huge_cus.split.isValid());
    try std.testing.expect(huge_cus.split.hasValidCuPartition());

    const huge_toks = planNanoBatches(.{
        .n_decode = 4,
        .n_prefill_reqs = 4,
        .prefill_toks = std.math.maxInt(u32),
        .total_cus = 72,
        .active_cus = 72,
    }, cfg);
    try std.testing.expect(huge_toks.isSplit());
    try std.testing.expect(huge_toks.split.isValid());
    try std.testing.expectEqual(std.math.maxInt(u32), huge_toks.split.nb0_prefill_toks + huge_toks.split.nb1_prefill_toks);

    const huge_overlap = computeNanoBatchOverlapBudget(.{
        .nb1_gemm_us = std.math.maxInt(u64),
        .nb0_attn_us = std.math.maxInt(u64),
        .nb0_sdma1_us = 100,
        .nb0_p2p_us = 100,
        .split_overhead_us = 50,
        .power_cap_w = 1,
        .gemm_power_w = std.math.maxInt(u32),
        .mem_power_w = std.math.maxInt(u32),
    });
    try std.testing.expect(huge_overlap.power_throttled);
    try std.testing.expectEqual(std.math.maxInt(u64), huge_overlap.throttled_overlap_us);
    try std.testing.expectEqual(std.math.maxInt(u64), huge_overlap.overlapped_us);
    try std.testing.expectEqual(@as(u64, 0), huge_overlap.hidden_us);

    // CodeRabbit minor regression checks:
    // 1. hasValidCuPartition requires exact equality (nb0_cus + nb1_cus == active_cus).
    const unassigned_cus = NanoBatchSplit{
        .split = true,
        .total_reqs = 8,
        .nb0_reqs = 4,
        .nb1_reqs = 4,
        .nb0_decode_reqs = 4,
        .nb1_decode_reqs = 4,
        .nb0_prefill_toks = 0,
        .nb1_prefill_toks = 0,
        .active_cus = 72,
        .nb0_cus = 10,
        .nb1_cus = 10,
    };
    try std.testing.expect(!unassigned_cus.isValid());
    try std.testing.expect(!unassigned_cus.hasValidCuPartition());

    // 2. Untruncated u64 combined power sum drives throttling and throttle guard.
    const untruncated_pow = computeNanoBatchOverlapBudget(.{
        .nb1_gemm_us = 1_000_000_000,
        .nb0_attn_us = 200,
        .power_cap_w = 3_000_000_000,
        .gemm_power_w = std.math.maxInt(u32),
        .mem_power_w = std.math.maxInt(u32),
    });
    try std.testing.expect(untruncated_pow.power_throttled);
    try std.testing.expectEqual(@as(u64, 573), untruncated_pow.throttled_overlap_us);
    try std.testing.expect(!untruncated_pow.hasGain());
    const guard_at_u32_max = computeNanoBatchOverlapBudget(.{
        .nb1_gemm_us = 1_000,
        .nb0_attn_us = 500,
        .power_cap_w = std.math.maxInt(u32),
        .gemm_power_w = std.math.maxInt(u32),
        .mem_power_w = std.math.maxInt(u32),
    });
    try std.testing.expect(guard_at_u32_max.power_throttled);

    // 3. Impossible min_cus_per_stage (> active_cus / 2) bypasses instead of saturating.
    const impossible_min = planNanoBatches(.{
        .n_decode = 8,
        .total_cus = std.math.maxInt(u32),
        .active_cus = std.math.maxInt(u32),
    }, .{ .min_cus_per_stage = (@as(u32, 1) << 31) });
    try std.testing.expect(!impossible_min.isSplit());
    try std.testing.expectEqual(NanoBatchBypassReason.insufficient_cus, impossible_min.bypass_reason);
    try std.testing.expect(impossible_min.split.isValid());
}

test "StepPipelineState.canUseMpkStepEpilogue gates mixed CU-mask partitions" {
    const pure_dec = StepPipelineState.classifyCuMaskRegime(72, 2, 0, .{});
    try std.testing.expect(StepPipelineState.canUseMpkStepEpilogue(pure_dec, 72, 72, 144, 72));
    try std.testing.expect(!StepPipelineState.canUseMpkStepEpilogue(pure_dec, 36, 72, 144, 72));
    try std.testing.expect(!StepPipelineState.canUseMpkStepEpilogue(pure_dec, 72, 72, 144, 145));

    const mixed = StepPipelineState.classifyCuMaskRegime(72, 2, 1, .{});
    try std.testing.expectEqual(CuMaskRegime.mixed, mixed.regime);
    try std.testing.expect(!StepPipelineState.canUseMpkStepEpilogue(mixed, 72, 72, 144, 72));
}

test "DualQueueEngineAdapter bridges DualQueueSet, scratch guard, and CU-mask barrier gates" {
    const MockQ = struct { dev_idx: u32, idx: u32 };
    const MockScratch = struct {
        disjoint: bool = false,
        pub fn isDisjoint(self: @This()) bool {
            return self.disjoint;
        }
    };
    const MockDualQ = struct {
        decode_q: [MAX_PIPELINE_RANKS]MockQ = undefined,
        prefill_q: [MAX_PIPELINE_RANKS]MockQ = undefined,
        scratch: [MAX_PIPELINE_RANKS]MockScratch = @splat(.{}),
        cu_mask_restricted: [MAX_PIPELINE_RANKS]bool = @splat(false),
        rank_count: usize = 1,
        split_mode: bool = false,

        pub fn refreshCuMaskState(self: *@This(), dev: anytype, rank: usize) void {
            self.cu_mask_restricted[rank] = dev.isQueueCuMaskRestricted(self.decode_q[rank]) or
                dev.isQueueCuMaskRestricted(self.prefill_q[rank]);
        }
    };
    const MockDev = struct {
        restricted_mask: [MAX_PIPELINE_RANKS]bool = @splat(false),
        fail_apply: bool = false,
        apply_calls: u32 = 0,

        pub fn applyDynamicCuMaskRegime(
            self: *@This(),
            dev_idx: u32,
            _: MockQ,
            _: MockQ,
            n_dec: usize,
            n_prefill: usize,
        ) !bool {
            self.apply_calls += 1;
            if (self.fail_apply) {
                self.restricted_mask[dev_idx] = true;
                return error.IoctlFailed;
            }
            self.restricted_mask[dev_idx] = (n_dec > 0 and n_prefill > 0);
            return true;
        }

        pub fn isQueueCuMaskRestricted(self: *const @This(), q: MockQ) bool {
            return self.restricted_mask[q.dev_idx];
        }
    };

    // 1. Unified mode keeps legacy role and allows barriers even with mixed counts.
    var ps = StepPipelineState.init(true);
    var uq = MockDualQ{ .rank_count = 1, .split_mode = false };
    uq.decode_q[0] = .{ .dev_idx = 0, .idx = 0 };
    uq.prefill_q[0] = .{ .dev_idx = 0, .idx = 0 };
    ps.syncDualQueue(&uq);
    try std.testing.expectEqual(QueueRole.unified, ps.activeQueueRole());
    try std.testing.expect(ps.canUseVerifyMega());
    try std.testing.expect(ps.canUseStreamKBarrier());

    const u_dec = ps.planStepQueueDispatch(72, 2, 128, 144, 72);
    try std.testing.expectEqual(QueueRole.unified, u_dec.active_role);
    try std.testing.expect(u_dec.prefill_role == null);
    try std.testing.expect(!u_dec.cu_mask_restricted);
    try std.testing.expect(u_dec.allow_verify_mega);
    try std.testing.expect(u_dec.allow_stream_k_barrier);
    try std.testing.expect(!u_dec.concurrent_queues_active);

    // Explicit external restriction disables all inter-CTA barriers even in unified mode.
    uq.cu_mask_restricted[0] = true;
    ps.syncDualQueue(&uq);
    try std.testing.expect(ps.isCuMaskRestricted());
    try std.testing.expect(!ps.canUseVerifyMega());
    try std.testing.expect(!ps.canUseStreamKBarrier());
    const u_restr = ps.planStepQueueDispatch(72, 2, 0, 144, 72);
    try std.testing.expect(!u_restr.allow_verify_mega);
    try std.testing.expect(!u_restr.allow_stream_k_barrier);
    try std.testing.expect(!u_restr.allow_mpk_step_epilogue);

    // 2. Split mode with non-disjoint scratch prevents concurrent overlap.
    var split_ps = StepPipelineState.init(true);
    var sq = MockDualQ{ .rank_count = 1, .split_mode = true };
    sq.decode_q[0] = .{ .dev_idx = 0, .idx = 1 };
    sq.prefill_q[0] = .{ .dev_idx = 0, .idx = 2 };
    sq.scratch[0] = .{ .disjoint = false };
    split_ps.syncDualQueue(&sq);
    try std.testing.expect(!split_ps.canUseDualQueueOverlap(0));

    var pf_inf = InflightStep{
        .mode = .batch_eager,
        .queue_role = .prefill,
        .n_cands = 1,
    };
    pf_inf.cands[0] = .{ .slot_idx = 0, .req_id = 1, .pos_start = 0, .len = 64, .is_decode = false, .is_last = false, .do_sample = false };
    split_ps.beginInflight(pf_inf);
    const other_pf = [_]StepCandidateMeta{.{ .slot_idx = 1, .req_id = 2, .pos_start = 0, .len = 64, .is_decode = false, .is_last = false, .do_sample = false }};
    try std.testing.expect(!split_ps.canOverlapDisjointBatch(&other_pf, 1, false));
    _ = split_ps.finishInflight();

    const nd_mixed = split_ps.planStepQueueDispatch(72, 2, 128, 144, 72);
    try std.testing.expectEqual(QueueRole.decode, nd_mixed.active_role);
    try std.testing.expect(nd_mixed.prefill_role == null);
    try std.testing.expect(!nd_mixed.concurrent_queues_active);
    try std.testing.expect(nd_mixed.cu_mask_restricted);
    try std.testing.expect(!nd_mixed.allow_verify_mega);
    try std.testing.expect(!nd_mixed.allow_stream_k_barrier);
    try std.testing.expect(!nd_mixed.allow_mpk_step_epilogue);

    // 3. Split mode with disjoint scratch + live applyLiveStep transitions.
    sq.scratch[0] = .{ .disjoint = true };
    var dev = MockDev{};
    const d_pure_dec = try split_ps.dual_queue.applyLiveStep(&dev, &sq, 0, 72, 2, 0, 144, 72);
    try std.testing.expectEqual(QueueRole.decode, d_pure_dec.active_role);
    try std.testing.expect(!d_pure_dec.cu_mask_restricted);
    try std.testing.expect(d_pure_dec.allow_verify_mega);
    try std.testing.expect(d_pure_dec.allow_stream_k_barrier);
    try std.testing.expect(d_pure_dec.allow_mpk_step_epilogue);
    try std.testing.expectEqual(@as(u32, 1), split_ps.dual_queue.queueForActiveRole(&sq, 0).idx);

    const d_pure_pf = try split_ps.dual_queue.applyLiveStep(&dev, &sq, 0, 72, 0, 512, 144, 72);
    try std.testing.expectEqual(QueueRole.prefill, d_pure_pf.active_role);
    try std.testing.expect(!d_pure_pf.cu_mask_restricted);
    try std.testing.expectEqual(@as(u32, 2), split_ps.dual_queue.queueForActiveRole(&sq, 0).idx);

    const d_mixed = try split_ps.dual_queue.applyLiveStep(&dev, &sq, 0, 72, 2, 512, 144, 72);
    try std.testing.expectEqual(QueueRole.decode, d_mixed.active_role);
    try std.testing.expectEqual(@as(?QueueRole, .prefill), d_mixed.prefill_role);
    try std.testing.expect(d_mixed.concurrent_queues_active);
    try std.testing.expect(d_mixed.cu_mask_restricted);
    try std.testing.expect(!d_mixed.allow_verify_mega);
    try std.testing.expect(!d_mixed.allow_stream_k_barrier);
    try std.testing.expect(!d_mixed.allow_mpk_step_epilogue);
    try std.testing.expect(split_ps.canUseDualQueueOverlap(0));

    // Error during applyLiveStep refreshes actual hardware restriction conservatively.
    dev.fail_apply = true;
    try std.testing.expectError(error.IoctlFailed, split_ps.dual_queue.applyLiveStep(&dev, &sq, 0, 72, 2, 0, 144, 72));
    try std.testing.expect(split_ps.isCuMaskRestricted());
    try std.testing.expect(!split_ps.canUseVerifyMega());
    try std.testing.expect(!split_ps.canUseStreamKBarrier());

    // 4. Multi-rank TP=2: single restricted rank gates global barrier safety.
    var tp2_q = MockDualQ{ .rank_count = 2, .split_mode = true };
    tp2_q.decode_q[0] = .{ .dev_idx = 0, .idx = 1 };
    tp2_q.prefill_q[0] = .{ .dev_idx = 0, .idx = 2 };
    tp2_q.decode_q[1] = .{ .dev_idx = 1, .idx = 3 };
    tp2_q.prefill_q[1] = .{ .dev_idx = 1, .idx = 4 };
    tp2_q.scratch[0] = .{ .disjoint = true };
    tp2_q.scratch[1] = .{ .disjoint = true };
    tp2_q.cu_mask_restricted[0] = false;
    tp2_q.cu_mask_restricted[1] = true;
    split_ps.syncDualQueue(&tp2_q);
    try std.testing.expect(split_ps.dual_queue.canUseInterCtaBarrierForRank(0));
    try std.testing.expect(!split_ps.dual_queue.canUseInterCtaBarrierForRank(1));
    try std.testing.expect(!split_ps.dual_queue.canUseInterCtaBarrierForRank(2));
    try std.testing.expect(split_ps.isCuMaskRestricted());
    try std.testing.expect(!split_ps.canUseVerifyMega());
    try std.testing.expect(split_ps.dual_queue.allRanksScratchDisjoint());

    // Role conversion helper round-trip check.
    const ForeignRole = enum { unified, decode, prefill };
    inline for (.{ QueueRole.unified, QueueRole.decode, QueueRole.prefill }) |r| {
        try std.testing.expectEqual(r, queueRoleFrom(queueRoleInto(ForeignRole, r)));
    }
    try std.testing.expect(split_ps.dual_queue.total_role_switches > 0);
    try std.testing.expect(split_ps.dual_queue.total_barrier_suppressions > 0);
}

// ---------------------------------------------------------------------------
// 2-Piece TP Prefill Collective/Compute Overlap (#305)
// Clean reimplementation inspired by vllm-rdna PR #251 and radiance PR #73 (Apache-2.0).
// Splits long TP prefill chunks (e.g. 2x1024 tokens) across two row pieces and
// runs piece 0's TP collective on a dedicated AQL comm queue concurrently with
// piece 1's compute on the primary queue, joined solely by AQL barrier packets
// (zero host waits between pieces; preserves per-row reduction order).
// ---------------------------------------------------------------------------

pub const TpPrefillOverlapConfig = struct {
    enabled: bool = false,
    min_tokens: u32 = 2048,
    piece_tokens: u32 = 1024,
};

pub const TpPrefillOverlapBypass = enum(u8) {
    disabled,
    not_tp,
    has_decode,
    below_threshold,
    no_comm_lane,
    invalid_inputs,
};

pub const TpPrefillPiece = struct {
    row_start: u32,
    row_count: u32,
};

pub const TpPrefillOverlapPlan = struct {
    overlap: bool,
    bypass_reason: ?TpPrefillOverlapBypass,
    pieces: [2]TpPrefillPiece,
    tp_world: u32,
    has_comm_queue: bool,
};

/// Decides whether to split a TP prefill step into 2 balanced row pieces (`2x1024` default)
/// so piece 0's collective overlaps piece 1's compute on a second AQL queue.
/// Never activates during decode, on TP=1, below `cfg.min_tokens`, or without a second queue.
pub fn planTpPrefillTwoPieceOverlap(
    tp_world: u32,
    n_decode: usize,
    prefill_tokens: u32,
    has_comm_queue: bool,
    cfg: TpPrefillOverlapConfig,
) TpPrefillOverlapPlan {
    const single: [2]TpPrefillPiece = .{
        .{ .row_start = 0, .row_count = prefill_tokens },
        .{ .row_start = prefill_tokens, .row_count = 0 },
    };
    if (!cfg.enabled) {
        return .{ .overlap = false, .bypass_reason = .disabled, .pieces = single, .tp_world = tp_world, .has_comm_queue = has_comm_queue };
    }
    if (tp_world < 2 or tp_world > MAX_PIPELINE_RANKS) {
        return .{ .overlap = false, .bypass_reason = if (tp_world < 2) .not_tp else .invalid_inputs, .pieces = single, .tp_world = tp_world, .has_comm_queue = has_comm_queue };
    }
    if (n_decode > 0) {
        return .{ .overlap = false, .bypass_reason = .has_decode, .pieces = single, .tp_world = tp_world, .has_comm_queue = has_comm_queue };
    }
    if (prefill_tokens < @max(@as(u32, 2), cfg.min_tokens)) {
        return .{ .overlap = false, .bypass_reason = .below_threshold, .pieces = single, .tp_world = tp_world, .has_comm_queue = has_comm_queue };
    }
    if (!has_comm_queue) {
        return .{ .overlap = false, .bypass_reason = .no_comm_lane, .pieces = single, .tp_world = tp_world, .has_comm_queue = false };
    }
    // Balanced 2-piece split; exact 1024+1024 for 2048 tokens with piece_tokens=1024.
    const half = prefill_tokens / 2;
    const p0_len: u32 = if (cfg.piece_tokens > 0 and prefill_tokens == cfg.piece_tokens * 2)
        cfg.piece_tokens
    else
        prefill_tokens - half;
    const p1_len: u32 = prefill_tokens - p0_len;
    return .{
        .overlap = true,
        .bypass_reason = null,
        .pieces = .{
            .{ .row_start = 0, .row_count = p0_len },
            .{ .row_start = p0_len, .row_count = p1_len },
        },
        .tp_world = tp_world,
        .has_comm_queue = true,
    };
}

/// Executes a planned 2-piece TP prefill overlap across `compute_qs` and `comm_qs`
/// using caller-owned signals and AQL barrier packets (zero host waits between pieces,
/// and no premature signal free while async GPU work is still in flight):
///   1. `compute_qs`: piece 0 compute -> signal `p0_compute_done[r]`
///   2. `comm_qs`: wait `p0_compute_done[r]` -> piece 0 collective -> signal `p0_comm_done[r]`
///   3. `compute_qs`: (concurrent with step 2!) piece 1 compute
///   4. `compute_qs`: wait `p0_comm_done[r]` -> piece 1 collective
///
/// Caller owns `p0_compute_done[0..tp_world]` and `p0_comm_done[0..tp_world]` and must
/// free/reuse them only after both queues have retired the step.
/// Fails closed with `error.SameQueueDeadlockRisk` if any rank aliases compute and comm queue.
pub fn submitTwoPieceTpPrefillOverlap(
    comptime QueueT: type,
    comptime SigT: type,
    device: anytype,
    plan: TpPrefillOverlapPlan,
    compute_qs: []const QueueT,
    comm_qs: []const QueueT,
    p0_compute_done: []SigT,
    p0_comm_done: []SigT,
    ctx: anytype,
    submit_compute: *const fn (ctx_arg: @TypeOf(ctx), piece_idx: u1, piece: TpPrefillPiece) anyerror!void,
    submit_collective: *const fn (ctx_arg: @TypeOf(ctx), piece_idx: u1, piece: TpPrefillPiece, queues: []const QueueT) anyerror!void,
) !void {
    if (!plan.overlap) return error.InvalidPlan;
    const w: usize = plan.tp_world;
    if (w < 2 or w > MAX_PIPELINE_RANKS or compute_qs.len != w or comm_qs.len != w or
        p0_compute_done.len < w or p0_comm_done.len < w)
    {
        return error.InvalidArgs;
    }
    for (0..w) |r| {
        if (compute_qs[r].idx == comm_qs[r].idx) return error.SameQueueDeadlockRisk;
    }

    // 1. Piece 0 compute on compute_qs, then publish p0_compute_done[r].
    try submit_compute(ctx, 0, plan.pieces[0]);
    for (0..w) |r| {
        try device.submitBarrier(compute_qs[r], &.{}, &p0_compute_done[r]);
    }

    // 2. Comm lane waits on p0_compute_done[r] and runs piece 0 collective.
    for (0..w) |r| {
        try device.submitBarrier(comm_qs[r], &.{p0_compute_done[r]}, null);
    }
    try submit_collective(ctx, 0, plan.pieces[0], comm_qs);
    for (0..w) |r| {
        try device.submitBarrier(comm_qs[r], &.{}, &p0_comm_done[r]);
    }

    // 3. Piece 1 compute runs concurrently on compute_qs before joining p0_comm_done[r].
    try submit_compute(ctx, 1, plan.pieces[1]);
    for (0..w) |r| {
        try device.submitBarrier(compute_qs[r], &.{p0_comm_done[r]}, null);
    }

    // 4. Piece 1 collective executes strictly after piece 0 collective completed.
    try submit_collective(ctx, 1, plan.pieces[1], compute_qs);
}

test "TpPrefillTwoPieceOverlap plans 2x1024 split, bypasses unsafe regimes, and chains AQL barriers with zero host waits" {
    const t = std.testing;
    const cfg = TpPrefillOverlapConfig{ .enabled = true, .min_tokens = 2048, .piece_tokens = 1024 };

    // 1. Exact 2x1024 split at TP=2/4/8
    for ([_]u32{ 2, 4, 8 }) |w| {
        const p = planTpPrefillTwoPieceOverlap(w, 0, 2048, true, cfg);
        try t.expect(p.overlap);
        try t.expectEqual(@as(?TpPrefillOverlapBypass, null), p.bypass_reason);
        try t.expectEqual(@as(u32, 0), p.pieces[0].row_start);
        try t.expectEqual(@as(u32, 1024), p.pieces[0].row_count);
        try t.expectEqual(@as(u32, 1024), p.pieces[1].row_start);
        try t.expectEqual(@as(u32, 1024), p.pieces[1].row_count);
    }
    // 2. Odd larger count balances cleanly
    const p_odd = planTpPrefillTwoPieceOverlap(4, 0, 3001, true, cfg);
    try t.expect(p_odd.overlap);
    try t.expectEqual(@as(u32, 1501), p_odd.pieces[0].row_count);
    try t.expectEqual(@as(u32, 1500), p_odd.pieces[1].row_count);
    try t.expectEqual(@as(u32, 1501), p_odd.pieces[1].row_start);

    // 3. Safe bypasses: disabled, TP=1, decode present, <2048 tokens, missing comm queue
    try t.expectEqual(TpPrefillOverlapBypass.disabled, planTpPrefillTwoPieceOverlap(4, 0, 2048, true, .{}).bypass_reason.?);
    try t.expectEqual(TpPrefillOverlapBypass.not_tp, planTpPrefillTwoPieceOverlap(1, 0, 2048, true, cfg).bypass_reason.?);
    try t.expectEqual(TpPrefillOverlapBypass.has_decode, planTpPrefillTwoPieceOverlap(4, 1, 2048, true, cfg).bypass_reason.?);
    try t.expectEqual(TpPrefillOverlapBypass.below_threshold, planTpPrefillTwoPieceOverlap(4, 0, 1024, true, cfg).bypass_reason.?);
    try t.expectEqual(TpPrefillOverlapBypass.no_comm_lane, planTpPrefillTwoPieceOverlap(4, 0, 2048, false, cfg).bypass_reason.?);

    // 4. Mock HAL verifies exact AQL barrier happens-before order, zero host waits, and caller-owned signal lifetime.
    const MockQ = struct { dev_idx: u32, idx: u32 };
    const MockSig = struct { id: u32 };
    const MockDev = struct {
        barriers: usize = 0,
        host_waits: usize = 0,
        events: [64]u8 = undefined,
        n_events: usize = 0,

        pub fn submitBarrier(self: *@This(), _: MockQ, deps: []const MockSig, sig: ?*MockSig) !void {
            self.barriers += 1;
            if (self.n_events < self.events.len) {
                self.events[self.n_events] = if (sig != null) 'S' else if (deps.len > 0) 'W' else 'B';
                self.n_events += 1;
            }
        }
    };
    const RecCtx = struct {
        dev: *MockDev,
        compute_qs: []const MockQ,
        comm_qs: []const MockQ,
        fail_at_p1_compute: bool = false,
        fn onCompute(c: *@This(), piece_idx: u1, _: TpPrefillPiece) !void {
            if (piece_idx == 1 and c.fail_at_p1_compute) return error.OutOfMemory;
            c.dev.events[c.dev.n_events] = if (piece_idx == 0) '0' else '1';
            c.dev.n_events += 1;
        }
        fn onCollective(c: *@This(), piece_idx: u1, _: TpPrefillPiece, qs: []const MockQ) !void {
            if (piece_idx == 0) {
                try std.testing.expectEqual(c.comm_qs.ptr, qs.ptr);
            } else {
                try std.testing.expectEqual(c.compute_qs.ptr, qs.ptr);
            }
            c.dev.events[c.dev.n_events] = if (piece_idx == 0) 'a' else 'b';
            c.dev.n_events += 1;
        }
    };

    const plan4 = planTpPrefillTwoPieceOverlap(4, 0, 2048, true, cfg);
    const comp_qs = [_]MockQ{
        .{ .dev_idx = 0, .idx = 10 }, .{ .dev_idx = 1, .idx = 11 },
        .{ .dev_idx = 2, .idx = 12 }, .{ .dev_idx = 3, .idx = 13 },
    };
    const comm_qs = [_]MockQ{
        .{ .dev_idx = 0, .idx = 20 }, .{ .dev_idx = 1, .idx = 21 },
        .{ .dev_idx = 2, .idx = 22 }, .{ .dev_idx = 3, .idx = 23 },
    };
    var p0_c = [_]MockSig{ .{ .id = 1 }, .{ .id = 2 }, .{ .id = 3 }, .{ .id = 4 } };
    var p0_m = [_]MockSig{ .{ .id = 5 }, .{ .id = 6 }, .{ .id = 7 }, .{ .id = 8 } };
    var dev = MockDev{};
    var rctx = RecCtx{ .dev = &dev, .compute_qs = &comp_qs, .comm_qs = &comm_qs };
    try submitTwoPieceTpPrefillOverlap(MockQ, MockSig, &dev, plan4, &comp_qs, &comm_qs, &p0_c, &p0_m, &rctx, RecCtx.onCompute, RecCtx.onCollective);
    try t.expectEqual(@as(usize, 0), dev.host_waits);
    try t.expectEqual(@as(usize, 16), dev.barriers);
    // Exact DAG order for TP=4: p0_compute ('0'), 4 signals ('S'), 4 comm waits ('W'),
    // p0_collective ('a'), 4 comm signals ('S'), p1_compute ('1'), 4 compute waits ('W'), p1_collective ('b').
    try t.expectEqualStrings("0SSSSWWWWaSSSS1WWWWb", dev.events[0..dev.n_events]);

    // 5. Same queue on any rank fails closed against deadlock.
    const bad_comm = [_]MockQ{
        .{ .dev_idx = 0, .idx = 10 }, .{ .dev_idx = 1, .idx = 21 },
        .{ .dev_idx = 2, .idx = 22 }, .{ .dev_idx = 3, .idx = 23 },
    };
    try t.expectError(error.SameQueueDeadlockRisk, submitTwoPieceTpPrefillOverlap(MockQ, MockSig, &dev, plan4, &comp_qs, &bad_comm, &p0_c, &p0_m, &rctx, RecCtx.onCompute, RecCtx.onCollective));

    // 6. Mid-step error propagates cleanly without touching caller-owned signals.
    dev = .{};
    rctx = .{ .dev = &dev, .compute_qs = &comp_qs, .comm_qs = &comm_qs, .fail_at_p1_compute = true };
    try t.expectError(error.OutOfMemory, submitTwoPieceTpPrefillOverlap(MockQ, MockSig, &dev, plan4, &comp_qs, &comm_qs, &p0_c, &p0_m, &rctx, RecCtx.onCompute, RecCtx.onCollective));
}
