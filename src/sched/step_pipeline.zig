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
