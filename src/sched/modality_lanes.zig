//! Disaggregated 4-lane modality scheduler with real-time audio EDF deadlines
//! and bounded anti-starvation guarantees (Cornserve A1 + StreamWise A2).
//!
//! Isolates lightweight streaming audio/codec ticks from cold text prefill and
//! VCN vision jobs so long-context prefill (64K–262K+) never glitches live audio.
//! Pure, zero-allocation, fixed-capacity, and deterministic.
const std = @import("std");
const hal = @import("../hal/hal.zig");

/// Maximum concurrent streaming audio sessions tracked without allocation.
pub const MAX_AUDIO_STREAMS: usize = 32;

/// Number of scheduling modality lanes.
pub const NUM_LANES: usize = 4;

/// Default PCM sample rate for streaming speech codecs (24 kHz).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 24_000;

/// Default PCM frame size for streaming speech codecs (1920 samples = 80 ms @ 24 kHz).
pub const DEFAULT_FRAME_SAMPLES: u32 = 1_920;

/// Default audio frame duration budget in microseconds (80 ms).
pub const DEFAULT_FRAME_BUDGET_US: u64 = 80_000;

/// Default urgent slack threshold below which audio is immediately promoted (25 ms).
pub const DEFAULT_URGENT_SLACK_US: u64 = 25_000;

/// Microseconds per second.
const US_PER_SEC: u128 = 1_000_000;

/// Disaggregated execution lanes.
pub const ModalityLane = enum(u2) {
    realtime_audio = 0,
    decode_text = 1,
    prefill_chunk = 2,
    vision_vcn = 3,
};

/// Errors returned on invalid configuration, bad stream IDs, duplicates, capacity
/// overflow, or `u64` timestamp overflow. No panics / `unreachable` on bad input.
pub const SchedulerError = error{
    InvalidSampleRate,
    InvalidFrameSize,
    InvalidBound,
    TimestampOverflow,
    DuplicateStreamId,
    StreamCapacityExceeded,
    StreamNotFound,
    InvalidStreamId,
    ZeroFrames,
    CounterOverflow,
};

/// Real-time audio frame deadline configuration.
pub const AudioFrameDeadline = struct {
    sample_rate_hz: u32 = DEFAULT_SAMPLE_RATE_HZ,
    frame_samples: u32 = DEFAULT_FRAME_SAMPLES,
    urgent_slack_us: u64 = DEFAULT_URGENT_SLACK_US,

    /// Validates sample rate and frame size.
    pub fn validate(self: AudioFrameDeadline) SchedulerError!void {
        if (self.sample_rate_hz == 0) return error.InvalidSampleRate;
        if (self.frame_samples == 0) return error.InvalidFrameSize;
        _ = try self.frameBudgetUs();
    }

    /// Computes frame duration budget in microseconds using `u128` arithmetic
    /// to avoid intermediate overflow: `floor(frame_samples * 1_000_000 / sample_rate_hz)`.
    pub fn frameBudgetUs(self: AudioFrameDeadline) SchedulerError!u64 {
        if (self.sample_rate_hz == 0) return error.InvalidSampleRate;
        if (self.frame_samples == 0) return error.InvalidFrameSize;
        const num: u128 = @as(u128, self.frame_samples) * US_PER_SEC;
        const budget: u128 = num / @as(u128, self.sample_rate_hz);
        if (budget == 0) return error.InvalidFrameSize;
        return std.math.cast(u64, budget) orelse error.TimestampOverflow;
    }

    /// Returns `frame_start_us + frameBudgetUs()`, or `error.TimestampOverflow`.
    pub fn nextDeadlineUs(self: AudioFrameDeadline, frame_start_us: u64) SchedulerError!u64 {
        const budget = try self.frameBudgetUs();
        return std.math.add(u64, frame_start_us, budget) catch return error.TimestampOverflow;
    }

    /// Signed slack in microseconds (`deadline_us - now_us`). Negative values
    /// indicate an overdue frame. Uses `i128` so no pair of `u64` timestamps can overflow.
    pub fn slackUs(deadline_us: u64, now_us: u64) i128 {
        return @as(i128, deadline_us) - @as(i128, now_us);
    }

    /// Remaining non-negative slack before deadline (`0` when due or overdue).
    pub fn remainingSlackUs(deadline_us: u64, now_us: u64) u64 {
        return deadline_us -| now_us;
    }

    /// How many microseconds past deadline (`0` when not yet overdue).
    pub fn overdueUs(deadline_us: u64, now_us: u64) u64 {
        return now_us -| deadline_us;
    }

    /// True strictly after the deadline has passed (`now_us > deadline_us`).
    /// At `now_us == deadline_us`, slack is `0` (critically urgent, not yet missed).
    pub fn isMissed(deadline_us: u64, now_us: u64) bool {
        return now_us > deadline_us;
    }

    /// True when the frame is due, overdue, or has slack strictly less than `urgent_slack_us`.
    pub fn isUrgent(self: AudioFrameDeadline, deadline_us: u64, now_us: u64) bool {
        if (now_us >= deadline_us) return true;
        return (deadline_us - now_us) < self.urgent_slack_us;
    }
};

/// State for a single active streaming audio session.
pub const AudioStreamState = struct {
    stream_id: u64,
    next_deadline_us: u64,
    enqueued_us: u64,
    frames_pending: u32 = 1,
    frame_seq: u64 = 0,
    deadline_cfg: AudioFrameDeadline = .{},
};

/// Snapshot of pending work across the non-audio modality lanes.
pub const LaneQueueState = struct {
    decode_text_pending: u32 = 0,
    prefill_chunk_pending: u32 = 0,
    vision_vcn_pending: u32 = 0,
    decode_oldest_enqueued_us: ?u64 = null,
    prefill_oldest_enqueued_us: ?u64 = null,
    vision_oldest_enqueued_us: ?u64 = null,

    pub fn pendingCount(self: LaneQueueState, lane: ModalityLane) u32 {
        return switch (lane) {
            .realtime_audio => 0,
            .decode_text => self.decode_text_pending,
            .prefill_chunk => self.prefill_chunk_pending,
            .vision_vcn => self.vision_vcn_pending,
        };
    }

    pub fn oldestEnqueuedUs(self: LaneQueueState, lane: ModalityLane) ?u64 {
        return switch (lane) {
            .realtime_audio => null,
            .decode_text => self.decode_oldest_enqueued_us,
            .prefill_chunk => self.prefill_oldest_enqueued_us,
            .vision_vcn => self.vision_oldest_enqueued_us,
        };
    }

    pub fn hasNonAudioPending(self: LaneQueueState) bool {
        return self.decode_text_pending > 0 or
            self.prefill_chunk_pending > 0 or
            self.vision_vcn_pending > 0;
    }
};

/// Scheduler policy and anti-starvation bounds.
pub const SchedulerConfig = struct {
    default_audio_deadline: AudioFrameDeadline = .{},
    /// Maximum consecutive `realtime_audio` grants while non-audio lanes wait.
    max_consecutive_audio: u32 = 4,
    /// Maximum consecutive `decode_text` grants while other lanes wait.
    max_consecutive_decode: u32 = 4,
    /// Maximum consecutive `prefill_chunk` grants while other lanes wait.
    max_consecutive_prefill: u32 = 2,
    /// Maximum consecutive `vision_vcn` grants while other lanes wait.
    max_consecutive_vision: u32 = 2,
    /// Wall-clock wait threshold after which `decode_text` triggers anti-starvation
    /// (`null` disables wall-clock aging; tick bound still applies).
    decode_max_wait_us: ?u64 = 250_000,
    /// Wall-clock wait threshold after which `vision_vcn` triggers anti-starvation
    /// (`null` disables wall-clock aging; tick bound still applies).
    vision_max_wait_us: ?u64 = 500_000,

    pub fn validate(self: SchedulerConfig) SchedulerError!void {
        try self.default_audio_deadline.validate();
        if (self.max_consecutive_audio == 0 or
            self.max_consecutive_decode == 0 or
            self.max_consecutive_prefill == 0 or
            self.max_consecutive_vision == 0)
        {
            return error.InvalidBound;
        }
    }

    pub fn maxConsecutiveFor(self: SchedulerConfig, lane: ModalityLane) u32 {
        return switch (lane) {
            .realtime_audio => self.max_consecutive_audio,
            .decode_text => self.max_consecutive_decode,
            .prefill_chunk => self.max_consecutive_prefill,
            .vision_vcn => self.max_consecutive_vision,
        };
    }
};

/// Per-lane and scheduler-wide telemetry counters.
pub const LaneTelemetry = struct {
    dispatches: [NUM_LANES]u64 = @splat(0),
    urgent_promotions: u64 = 0,
    deadline_misses: u64 = 0,
    anti_starvation_overrides: u64 = 0,
    max_wait_us: [NUM_LANES]u64 = @splat(0),
    max_wait_ticks: [NUM_LANES]u64 = @splat(0),

    pub fn dispatchesFor(self: *const LaneTelemetry, lane: ModalityLane) u64 {
        return self.dispatches[@backingInt(lane)];
    }

    pub fn maxWaitUsFor(self: *const LaneTelemetry, lane: ModalityLane) u64 {
        return self.max_wait_us[@backingInt(lane)];
    }

    pub fn maxWaitTicksFor(self: *const LaneTelemetry, lane: ModalityLane) u64 {
        return self.max_wait_ticks[@backingInt(lane)];
    }

    pub fn totalDispatches(self: *const LaneTelemetry) u64 {
        var total: u64 = 0;
        for (self.dispatches) |d| total +|= d;
        return total;
    }
};

/// Reason code recorded with each scheduling decision.
pub const DecisionReason = enum {
    idle,
    urgent_audio_edf,
    normal_audio_edf,
    decode_text_priority,
    vision_vcn_progress,
    prefill_chunk_fill,
    anti_starvation_decode,
    anti_starvation_vision,
    anti_starvation_prefill,
    anti_starvation_audio,
};

/// Result of a single scheduler decision.
pub const LaneDecision = struct {
    lane: ?ModalityLane = null,
    audio_stream_id: ?u64 = null,
    audio_deadline_us: ?u64 = null,
    audio_slack_us: ?i128 = null,
    audio_urgent: bool = false,
    audio_missed: bool = false,
    /// True whenever ANY pending audio stream is urgent at `now_us`, even when
    /// an anti-starvation override grants `decode_text` or `vision_vcn`.
    urgent_audio_pressure: bool = false,
    urgent_audio_stream_id: ?u64 = null,
    anti_starvation_override: bool = false,
    reason: DecisionReason = .idle,
};

/// Zero-allocation, deterministic 4-lane modality scheduler.
pub const ModalityLanePlanner = struct {
    config: SchedulerConfig = .{},
    audio_streams: [MAX_AUDIO_STREAMS]AudioStreamState = undefined,
    audio_count: usize = 0,
    consecutive_grants: [NUM_LANES]u32 = @splat(0),
    consecutive_non_audio_urgent: u32 = 0,
    wait_ticks: [NUM_LANES]u64 = @splat(0),
    telemetry: LaneTelemetry = .{},

    pub fn initDefault() ModalityLanePlanner {
        return .{};
    }

    pub fn init(config: SchedulerConfig) SchedulerError!ModalityLanePlanner {
        try config.validate();
        return .{ .config = config };
    }

    pub fn reset(self: *ModalityLanePlanner) void {
        self.audio_count = 0;
        self.consecutive_grants = @splat(0);
        self.consecutive_non_audio_urgent = 0;
        self.wait_ticks = @splat(0);
        self.telemetry = .{};
    }

    pub fn pendingAudioCount(self: *const ModalityLanePlanner) usize {
        return self.audio_count;
    }

    fn findStreamIndex(self: *const ModalityLanePlanner, stream_id: u64) ?usize {
        for (self.audio_streams[0..self.audio_count], 0..) |s, idx| {
            if (s.stream_id == stream_id) return idx;
        }
        return null;
    }

    /// Registers a new active streaming audio session with `frames_pending` queued frames.
    /// `stream_id` must be non-zero and unique among currently active streams.
    pub fn registerAudioStream(
        self: *ModalityLanePlanner,
        stream_id: u64,
        frame_start_us: u64,
        frames_pending: u32,
        deadline_cfg_opt: ?AudioFrameDeadline,
    ) SchedulerError!void {
        if (stream_id == 0) return error.InvalidStreamId;
        if (frames_pending == 0) return error.ZeroFrames;
        if (self.findStreamIndex(stream_id) != null) return error.DuplicateStreamId;
        if (self.audio_count >= MAX_AUDIO_STREAMS) return error.StreamCapacityExceeded;

        const cfg = deadline_cfg_opt orelse self.config.default_audio_deadline;
        const deadline_us = try cfg.nextDeadlineUs(frame_start_us);

        self.audio_streams[self.audio_count] = .{
            .stream_id = stream_id,
            .next_deadline_us = deadline_us,
            .enqueued_us = frame_start_us,
            .frames_pending = frames_pending,
            .frame_seq = 0,
            .deadline_cfg = cfg,
        };
        self.audio_count += 1;
    }

    /// Enqueues a frame for `stream_id`, registering it if not already present.
    /// If already present, increments `frames_pending` (checking overflow) and keeps
    /// the earlier of the existing or newly computed deadline.
    pub fn enqueueAudioFrame(
        self: *ModalityLanePlanner,
        stream_id: u64,
        frame_start_us: u64,
        deadline_cfg_opt: ?AudioFrameDeadline,
    ) SchedulerError!void {
        if (stream_id == 0) return error.InvalidStreamId;
        if (self.findStreamIndex(stream_id)) |idx| {
            const cfg = deadline_cfg_opt orelse self.audio_streams[idx].deadline_cfg;
            const new_deadline = try cfg.nextDeadlineUs(frame_start_us);
            const next_pending = std.math.add(u32, self.audio_streams[idx].frames_pending, 1) catch
                return error.CounterOverflow;
            self.audio_streams[idx].frames_pending = next_pending;
            if (new_deadline < self.audio_streams[idx].next_deadline_us) {
                self.audio_streams[idx].next_deadline_us = new_deadline;
                self.audio_streams[idx].deadline_cfg = cfg;
            }
            if (frame_start_us < self.audio_streams[idx].enqueued_us) {
                self.audio_streams[idx].enqueued_us = frame_start_us;
            }
            return;
        }
        try self.registerAudioStream(stream_id, frame_start_us, 1, deadline_cfg_opt);
    }

    /// Removes an active streaming audio session by ID.
    pub fn removeAudioStream(self: *ModalityLanePlanner, stream_id: u64) SchedulerError!void {
        const idx = self.findStreamIndex(stream_id) orelse return error.StreamNotFound;
        self.removeStreamAt(idx);
    }

    fn removeStreamAt(self: *ModalityLanePlanner, idx: usize) void {
        const last = self.audio_count - 1;
        if (idx != last) {
            self.audio_streams[idx] = self.audio_streams[last];
        }
        self.audio_count = last;
    }

    /// Updates an existing audio stream's next frame deadline from `new_frame_start_us`.
    pub fn advanceAudioStream(
        self: *ModalityLanePlanner,
        stream_id: u64,
        new_frame_start_us: u64,
    ) SchedulerError!void {
        const idx = self.findStreamIndex(stream_id) orelse return error.StreamNotFound;
        const new_deadline = try self.audio_streams[idx].deadline_cfg.nextDeadlineUs(new_frame_start_us);
        self.audio_streams[idx].next_deadline_us = new_deadline;
        self.audio_streams[idx].enqueued_us = new_frame_start_us;
    }

    /// Finds the index of the earliest-deadline audio stream with deterministic
    /// tie-breaking by smallest `stream_id`.
    fn findEarliestAudioIndex(self: *const ModalityLanePlanner) ?usize {
        if (self.audio_count == 0) return null;
        var best_idx: usize = 0;
        var best = self.audio_streams[0];
        for (self.audio_streams[1..self.audio_count], 1..) |cand, idx| {
            if (cand.next_deadline_us < best.next_deadline_us or
                (cand.next_deadline_us == best.next_deadline_us and cand.stream_id < best.stream_id))
            {
                best = cand;
                best_idx = idx;
            }
        }
        return best_idx;
    }

    /// Returns a copy of the earliest-deadline audio stream (EDF, tie-broken by `stream_id`).
    pub fn findEarliestAudioStream(self: *const ModalityLanePlanner) ?AudioStreamState {
        const idx = self.findEarliestAudioIndex() orelse return null;
        return self.audio_streams[idx];
    }

    fn oldestAudioEnqueuedUs(self: *const ModalityLanePlanner) ?u64 {
        if (self.audio_count == 0) return null;
        var oldest = self.audio_streams[0].enqueued_us;
        for (self.audio_streams[1..self.audio_count]) |s| {
            if (s.enqueued_us < oldest) oldest = s.enqueued_us;
        }
        return oldest;
    }

    /// Returns true if any active audio stream is urgent at `now_us`.
    pub fn hasUrgentAudio(self: *const ModalityLanePlanner, now_us: u64) bool {
        for (self.audio_streams[0..self.audio_count]) |s| {
            if (s.deadline_cfg.isUrgent(s.next_deadline_us, now_us)) return true;
        }
        return false;
    }

    /// Counts active audio streams whose deadlines have already passed at `now_us`.
    pub fn countMissedAudio(self: *const ModalityLanePlanner, now_us: u64) usize {
        var missed: usize = 0;
        for (self.audio_streams[0..self.audio_count]) |s| {
            if (AudioFrameDeadline.isMissed(s.next_deadline_us, now_us)) missed += 1;
        }
        return missed;
    }

    fn findMostUrgentAudioIndex(self: *const ModalityLanePlanner, now_us: u64) ?usize {
        var best_idx: ?usize = null;
        var best: AudioStreamState = undefined;
        for (self.audio_streams[0..self.audio_count], 0..) |cand, idx| {
            if (!cand.deadline_cfg.isUrgent(cand.next_deadline_us, now_us)) continue;
            if (best_idx == null or
                cand.next_deadline_us < best.next_deadline_us or
                (cand.next_deadline_us == best.next_deadline_us and cand.stream_id < best.stream_id))
            {
                best = cand;
                best_idx = idx;
            }
        }
        return best_idx;
    }

    fn lanePending(self: *const ModalityLanePlanner, queues: LaneQueueState, lane: ModalityLane) bool {
        return switch (lane) {
            .realtime_audio => self.audio_count > 0,
            else => queues.pendingCount(lane) > 0,
        };
    }

    /// Tie-break order when selecting among equally waited lanes for anti-starvation.
    fn pickLongestWaiting(
        self: *const ModalityLanePlanner,
        queues: LaneQueueState,
        candidates: []const ModalityLane,
    ) ?ModalityLane {
        var best: ?ModalityLane = null;
        var best_ticks: u64 = 0;
        for (candidates) |lane| {
            if (!self.lanePending(queues, lane)) continue;
            const ticks = self.wait_ticks[@backingInt(lane)];
            if (best == null or ticks > best_ticks) {
                best = lane;
                best_ticks = ticks;
            }
        }
        return best;
    }

    fn isWaitAged(self: *const ModalityLanePlanner, queues: LaneQueueState, lane: ModalityLane, now_us: u64) bool {
        const threshold_opt: ?u64 = switch (lane) {
            .decode_text => self.config.decode_max_wait_us,
            .vision_vcn => self.config.vision_max_wait_us,
            else => null,
        };
        const threshold = threshold_opt orelse return false;
        const oldest = queues.oldestEnqueuedUs(lane) orelse return false;
        if (queues.pendingCount(lane) == 0) return false;
        return (now_us -| oldest) >= threshold;
    }

    fn lastActiveLane(self: *const ModalityLanePlanner) ?ModalityLane {
        const lanes = [_]ModalityLane{ .realtime_audio, .decode_text, .prefill_chunk, .vision_vcn };
        for (lanes) |lane| {
            if (self.consecutive_grants[@backingInt(lane)] > 0) return lane;
        }
        return null;
    }

    fn makeAudioDecision(
        self: *const ModalityLanePlanner,
        stream_idx: usize,
        now_us: u64,
        urgent_pressure: bool,
        urgent_stream_id: ?u64,
        anti_starvation: bool,
        reason: DecisionReason,
    ) LaneDecision {
        const s = self.audio_streams[stream_idx];
        return .{
            .lane = .realtime_audio,
            .audio_stream_id = s.stream_id,
            .audio_deadline_us = s.next_deadline_us,
            .audio_slack_us = AudioFrameDeadline.slackUs(s.next_deadline_us, now_us),
            .audio_urgent = s.deadline_cfg.isUrgent(s.next_deadline_us, now_us),
            .audio_missed = AudioFrameDeadline.isMissed(s.next_deadline_us, now_us),
            .urgent_audio_pressure = urgent_pressure,
            .urgent_audio_stream_id = urgent_stream_id,
            .anti_starvation_override = anti_starvation,
            .reason = reason,
        };
    }

    fn antiStarvationReason(lane: ModalityLane) DecisionReason {
        return switch (lane) {
            .realtime_audio => .anti_starvation_audio,
            .decode_text => .anti_starvation_decode,
            .prefill_chunk => .anti_starvation_prefill,
            .vision_vcn => .anti_starvation_vision,
        };
    }

    /// Computes the next scheduling decision without mutating state or telemetry.
    pub fn peekDecision(self: *const ModalityLanePlanner, now_us: u64, queues: LaneQueueState) LaneDecision {
        const edf_idx = self.findEarliestAudioIndex();
        const urgent_idx = self.findMostUrgentAudioIndex(now_us);
        const urgent_pressure = urgent_idx != null;
        const urgent_stream_id: ?u64 = if (urgent_idx) |ui| self.audio_streams[ui].stream_id else null;

        if (edf_idx == null and !queues.hasNonAudioPending()) {
            return .{};
        }

        // 1. Anti-starvation checks for wall-clock aged interactive/VCN lanes.
        //    Preserves `urgent_audio_pressure` transparently if audio is urgent.
        //    Bound TOTAL consecutive non-audio grants during urgent audio (not just
        //    per-lane streaks) so two persistently aged lanes cannot ping-pong and
        //    starve urgent audio indefinitely.
        const active_lane = self.lastActiveLane();
        const urgent_non_audio_bound = @max(self.config.max_consecutive_decode, self.config.max_consecutive_vision);
        const urgent_override_exhausted = urgent_pressure and self.consecutive_non_audio_urgent >= urgent_non_audio_bound;
        const decode_can_age = !urgent_override_exhausted and self.isWaitAged(queues, .decode_text, now_us) and
            !(active_lane == .decode_text and self.consecutive_grants[@backingInt(ModalityLane.decode_text)] >= self.config.max_consecutive_decode);
        const vision_can_age = !urgent_override_exhausted and self.isWaitAged(queues, .vision_vcn, now_us) and
            !(active_lane == .vision_vcn and self.consecutive_grants[@backingInt(ModalityLane.vision_vcn)] >= self.config.max_consecutive_vision);
        if (decode_can_age or vision_can_age) {
            const aged_lane: ModalityLane = if (decode_can_age and vision_can_age) blk: {
                const dw_ticks = self.wait_ticks[@backingInt(ModalityLane.decode_text)];
                const vw_ticks = self.wait_ticks[@backingInt(ModalityLane.vision_vcn)];
                if (dw_ticks != vw_ticks) {
                    break :blk if (vw_ticks > dw_ticks) .vision_vcn else .decode_text;
                }
                const dw = now_us -| (queues.decode_oldest_enqueued_us orelse now_us);
                const vw = now_us -| (queues.vision_oldest_enqueued_us orelse now_us);
                break :blk if (vw > dw) .vision_vcn else .decode_text;
            } else if (decode_can_age) .decode_text else .vision_vcn;

            // Allow aged-lane override even when no audio stream is pending when
            // `vision_vcn` would otherwise wait behind higher-priority `decode_text`.
            // Avoid spurious `anti_starvation_override` flags when no competing lane exists.
            const overrides_competing = urgent_pressure or edf_idx != null or
                (aged_lane == .vision_vcn and queues.decode_text_pending > 0);
            if (overrides_competing) {
                return .{
                    .lane = aged_lane,
                    .urgent_audio_pressure = urgent_pressure,
                    .urgent_audio_stream_id = urgent_stream_id,
                    .anti_starvation_override = true,
                    .reason = antiStarvationReason(aged_lane),
                };
            }
        }

        // 2. Bounded consecutive-grant anti-starvation.
        if (active_lane) |active| {
            const li = @backingInt(active);
            if (self.consecutive_grants[li] >= self.config.maxConsecutiveFor(active)) {
                const pick_opt: ?ModalityLane = switch (active) {
                    // Never yield to cold prefill from audio while audio is urgent;
                    // still guarantee forward progress for decode_text and vision_vcn.
                    .realtime_audio => if (urgent_pressure)
                        self.pickLongestWaiting(queues, &.{ .decode_text, .vision_vcn })
                    else
                        self.pickLongestWaiting(queues, &.{ .decode_text, .vision_vcn, .prefill_chunk }),
                    .decode_text => if (urgent_pressure)
                        .realtime_audio
                    else
                        self.pickLongestWaiting(queues, &.{ .realtime_audio, .vision_vcn, .prefill_chunk }),
                    .prefill_chunk => if (urgent_pressure)
                        .realtime_audio
                    else
                        self.pickLongestWaiting(queues, &.{ .decode_text, .realtime_audio, .vision_vcn }),
                    .vision_vcn => if (urgent_pressure)
                        .realtime_audio
                    else
                        self.pickLongestWaiting(queues, &.{ .decode_text, .realtime_audio, .prefill_chunk }),
                };

                if (pick_opt) |pick| {
                    if (pick == .realtime_audio) {
                        const target_idx = urgent_idx orelse edf_idx.?;
                        const r: DecisionReason = if (urgent_pressure) .urgent_audio_edf else .anti_starvation_audio;
                        return self.makeAudioDecision(target_idx, now_us, urgent_pressure, urgent_stream_id, !urgent_pressure, r);
                    }
                    return .{
                        .lane = pick,
                        .urgent_audio_pressure = urgent_pressure,
                        .urgent_audio_stream_id = urgent_stream_id,
                        .anti_starvation_override = true,
                        .reason = antiStarvationReason(pick),
                    };
                }
            }
        }

        // 3. Immediate EDF deadline promotion for urgent audio streams.
        if (urgent_idx) |ui| {
            return self.makeAudioDecision(ui, now_us, true, urgent_stream_id, false, .urgent_audio_edf);
        }

        // 4. Normal disaggregated priority order (no urgent audio, no override):
        //    decode_text -> non-urgent realtime_audio (EDF) -> vision_vcn -> prefill_chunk
        if (queues.decode_text_pending > 0) {
            return .{ .lane = .decode_text, .reason = .decode_text_priority };
        }
        if (edf_idx) |ei| {
            return self.makeAudioDecision(ei, now_us, false, null, false, .normal_audio_edf);
        }
        if (queues.vision_vcn_pending > 0) {
            return .{ .lane = .vision_vcn, .reason = .vision_vcn_progress };
        }
        return .{ .lane = .prefill_chunk, .reason = .prefill_chunk_fill };
    }

    /// Selects the next lane, updates telemetry and anti-starvation state, and advances
    /// (or retires when `frames_pending` reaches 0) the dispatched audio stream.
    ///
    /// For non-audio lanes, the caller owns popping/decrementing its corresponding queue.
    pub fn dispatchNext(self: *ModalityLanePlanner, now_us: u64, queues: LaneQueueState) LaneDecision {
        // Snapshot wait-time telemetry across all pending lanes at `now_us`.
        if (self.oldestAudioEnqueuedUs()) |audio_oldest| {
            const w = now_us -| audio_oldest;
            const ai = @backingInt(ModalityLane.realtime_audio);
            self.telemetry.max_wait_us[ai] = @max(self.telemetry.max_wait_us[ai], w);
        }
        const non_audio_lanes = [_]ModalityLane{ .decode_text, .prefill_chunk, .vision_vcn };
        for (non_audio_lanes) |lane| {
            if (queues.pendingCount(lane) == 0) continue;
            if (queues.oldestEnqueuedUs(lane)) |oldest| {
                const w = now_us -| oldest;
                const li = @backingInt(lane);
                self.telemetry.max_wait_us[li] = @max(self.telemetry.max_wait_us[li], w);
            }
        }

        const decision = self.peekDecision(now_us, queues);
        const chosen = decision.lane orelse {
            self.consecutive_grants = @splat(0);
            self.consecutive_non_audio_urgent = 0;
            self.wait_ticks = @splat(0);
            return decision;
        };

        const ci = @backingInt(chosen);
        self.telemetry.dispatches[ci] +|= 1;
        if (decision.reason == .urgent_audio_edf) {
            self.telemetry.urgent_promotions +|= 1;
        }
        if (decision.anti_starvation_override) {
            self.telemetry.anti_starvation_overrides +|= 1;
        }
        if (chosen == .realtime_audio and decision.audio_missed) {
            self.telemetry.deadline_misses +|= 1;
        }

        // Update total consecutive non-audio grants while audio is urgent.
        if (!decision.urgent_audio_pressure or chosen == .realtime_audio) {
            self.consecutive_non_audio_urgent = 0;
        } else {
            self.consecutive_non_audio_urgent +|= 1;
        }

        // Update consecutive-grant streak.
        for (0..NUM_LANES) |i| {
            if (i == ci) {
                self.consecutive_grants[i] +|= 1;
            } else {
                self.consecutive_grants[i] = 0;
            }
        }

        // Update wait-tick counters and high-water marks.
        const all_lanes = [_]ModalityLane{ .realtime_audio, .decode_text, .prefill_chunk, .vision_vcn };
        for (all_lanes) |lane| {
            const li = @backingInt(lane);
            if (!self.lanePending(queues, lane)) {
                self.wait_ticks[li] = 0;
            } else if (li == ci) {
                self.telemetry.max_wait_ticks[li] = @max(self.telemetry.max_wait_ticks[li], self.wait_ticks[li]);
                self.wait_ticks[li] = 0;
            } else {
                self.wait_ticks[li] +|= 1;
                self.telemetry.max_wait_ticks[li] = @max(self.telemetry.max_wait_ticks[li], self.wait_ticks[li]);
            }
        }

        // Advance or retire the dispatched audio stream.
        if (chosen == .realtime_audio) {
            if (decision.audio_stream_id) |sid| {
                if (self.findStreamIndex(sid)) |idx| {
                    var s = &self.audio_streams[idx];
                    s.frames_pending -= 1;
                    s.frame_seq +|= 1;
                    if (s.frames_pending == 0) {
                        self.removeStreamAt(idx);
                    } else {
                        const budget = s.deadline_cfg.frameBudgetUs() catch DEFAULT_FRAME_BUDGET_US;
                        s.next_deadline_us = s.next_deadline_us +| budget;
                        s.enqueued_us = now_us;
                    }
                }
            }
        }

        return decision;
    }
};

// ---------------------------------------------------------------------------
// Omni-Flow (A3 P2): Zero-copy GpuBuf.va cross-role DAG scheduler
// ---------------------------------------------------------------------------

/// Maximum nodes tracked inline in an `OmniDagPlan` (zero heap allocation).
pub const MAX_OMNI_DAG_NODES: usize = 32;

/// Maximum upstream dependencies per `OmniDagNode`.
pub const MAX_OMNI_DAG_DEPS: usize = 8;

/// Cross-role execution stages in an Omni-Flow multimodal DAG.
pub const OmniRole = enum(u2) {
    vcn = 0,
    lfm3 = 1,
    dit = 2,

    pub fn defaultLane(self: OmniRole) ModalityLane {
        return switch (self) {
            .vcn => .vision_vcn,
            .lfm3 => .decode_text,
            .dit => .prefill_chunk,
        };
    }
};

pub const OmniDagError = error{
    InvalidNodeId,
    DuplicateNodeId,
    NodeCapacityExceeded,
    DependencyCapacityExceeded,
    MissingDependency,
    SelfDependency,
    CycleDetected,
    NullBufferVa,
    ZeroBufferSize,
    BufferVaOverflow,
    ZeroCopyVaMismatch,
    CrossDeviceMismatch,
    BufferSizeMismatch,
    PlanNotBuilt,
    OutputBufferTooSmall,
};

/// Single stage node inside an Omni-Flow cross-role DAG (`VCN` / `LFM3` / `DiT`).
pub const OmniDagNode = struct {
    node_id: u32,
    role: OmniRole,
    lane: ModalityLane,
    input_buf: ?hal.GpuBuf = null,
    output_buf: hal.GpuBuf,
    deps: [MAX_OMNI_DAG_DEPS]u32 = @splat(0),
    dep_count: u8 = 0,

    pub fn init(
        node_id: u32,
        role: OmniRole,
        input_buf: ?hal.GpuBuf,
        output_buf: hal.GpuBuf,
        dep_ids: []const u32,
    ) OmniDagError!OmniDagNode {
        if (node_id == 0) return error.InvalidNodeId;
        if (dep_ids.len > MAX_OMNI_DAG_DEPS) return error.DependencyCapacityExceeded;
        try validateGpuBuf(output_buf);
        if (input_buf) |inb| try validateGpuBuf(inb);
        var deps: [MAX_OMNI_DAG_DEPS]u32 = @splat(0);
        for (dep_ids, 0..) |did, i| {
            if (did == 0) return error.InvalidNodeId;
            if (did == node_id) return error.SelfDependency;
            deps[i] = did;
        }
        return .{
            .node_id = node_id,
            .role = role,
            .lane = role.defaultLane(),
            .input_buf = input_buf,
            .output_buf = output_buf,
            .deps = deps,
            .dep_count = @intCast(dep_ids.len),
        };
    }
};

fn validateGpuBuf(buf: hal.GpuBuf) OmniDagError!void {
    if (buf.va == 0) return error.NullBufferVa;
    if (buf.size == 0) return error.ZeroBufferSize;
    _ = std.math.add(u64, buf.va, buf.size) catch return error.BufferVaOverflow;
}

/// Validates a zero-copy `GpuBuf.va` handoff from `producer_out` to `consumer_in`:
/// exact base VA match, same device index, and consumer span within producer buffer.
pub fn validateZeroCopyHandoff(producer_out: hal.GpuBuf, consumer_in: hal.GpuBuf) OmniDagError!void {
    try validateGpuBuf(producer_out);
    try validateGpuBuf(consumer_in);
    if (consumer_in.dev_idx != producer_out.dev_idx) return error.CrossDeviceMismatch;
    if (consumer_in.va != producer_out.va) return error.ZeroCopyVaMismatch;
    if (consumer_in.size > producer_out.size) return error.BufferSizeMismatch;
}

/// Fixed-capacity, zero-allocation topological planner for cross-role Omni-Flow
/// (`VCN` + `LFM3` + `DiT`) DAGs with cycle rejection and zero-copy `GpuBuf.va`
/// handoff verification.
pub const OmniDagPlan = struct {
    nodes: [MAX_OMNI_DAG_NODES]OmniDagNode = undefined,
    node_count: usize = 0,
    topo_order: [MAX_OMNI_DAG_NODES]u8 = @splat(0),
    topo_len: usize = 0,
    zero_copy_handoffs: u32 = 0,
    validated: bool = false,

    pub fn initEmpty() OmniDagPlan {
        return .{};
    }

    pub fn reset(self: *OmniDagPlan) void {
        self.node_count = 0;
        self.topo_order = @splat(0);
        self.topo_len = 0;
        self.zero_copy_handoffs = 0;
        self.validated = false;
    }

    fn findNodeIndex(self: *const OmniDagPlan, node_id: u32) ?usize {
        for (self.nodes[0..self.node_count], 0..) |n, i| {
            if (n.node_id == node_id) return i;
        }
        return null;
    }

    pub fn addNode(self: *OmniDagPlan, node: OmniDagNode) OmniDagError!void {
        if (node.node_id == 0) return error.InvalidNodeId;
        if (node.dep_count > MAX_OMNI_DAG_DEPS) return error.DependencyCapacityExceeded;
        if (self.node_count >= MAX_OMNI_DAG_NODES) return error.NodeCapacityExceeded;
        if (self.findNodeIndex(node.node_id) != null) return error.DuplicateNodeId;
        try validateGpuBuf(node.output_buf);
        if (node.input_buf) |inb| try validateGpuBuf(inb);
        for (node.deps[0..node.dep_count]) |did| {
            if (did == 0) return error.InvalidNodeId;
            if (did == node.node_id) return error.SelfDependency;
        }

        self.nodes[self.node_count] = node;
        self.node_count += 1;
        self.validated = false;
        self.topo_len = 0;
        self.zero_copy_handoffs = 0;
    }

    /// Validates dependencies, zero-copy `GpuBuf.va` handoffs, and acyclicity,
    /// computing deterministic topological order (tie-broken by smallest `node_id`).
    pub fn build(self: *OmniDagPlan) OmniDagError!void {
        self.validated = false;
        self.topo_len = 0;
        self.zero_copy_handoffs = 0;
        if (self.node_count == 0) {
            self.validated = true;
            return;
        }

        var indegree: [MAX_OMNI_DAG_NODES]u8 = @splat(0);
        var unique_dep_counts: [MAX_OMNI_DAG_NODES]u8 = @splat(0);
        var dep_indices: [MAX_OMNI_DAG_NODES][MAX_OMNI_DAG_DEPS]u8 = undefined;
        var handoffs: u32 = 0;

        // Pass 1: resolve dependency indices, deduplicate edges, and validate zero-copy handoffs.
        for (self.nodes[0..self.node_count], 0..) |node, i| {
            var matched_input_parent = false;
            var unique_deps: u8 = 0;
            for (node.deps[0..node.dep_count]) |did| {
                if (did == node.node_id) return error.SelfDependency;
                const pidx = self.findNodeIndex(did) orelse return error.MissingDependency;
                const parent = self.nodes[pidx];
                if (node.dep_count == 1) {
                    if (node.input_buf) |inb| {
                        try validateZeroCopyHandoff(parent.output_buf, inb);
                        matched_input_parent = true;
                    }
                } else if (node.input_buf) |inb| {
                    if (inb.va == parent.output_buf.va) {
                        try validateZeroCopyHandoff(parent.output_buf, inb);
                        matched_input_parent = true;
                    }
                }
                var dup = false;
                for (dep_indices[i][0..unique_deps]) |prev_p| {
                    if (prev_p == pidx) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    dep_indices[i][unique_deps] = @intCast(pidx);
                    unique_deps += 1;
                }
            }
            if (node.dep_count > 0 and node.input_buf != null) {
                if (!matched_input_parent) {
                    // Distinguish cross-device mismatch from VA mismatch when possible.
                    if (node.dep_count == 1) {
                        const parent = self.nodes[dep_indices[i][0]];
                        try validateZeroCopyHandoff(parent.output_buf, node.input_buf.?);
                    }
                    return error.ZeroCopyVaMismatch;
                }
                handoffs += 1;
            }
            unique_dep_counts[i] = unique_deps;
            indegree[i] = unique_deps;
        }

        // Pass 2: Kahn's topological sort with deterministic smallest-node_id selection.
        var emitted: [MAX_OMNI_DAG_NODES]bool = @splat(false);
        var order_tmp: [MAX_OMNI_DAG_NODES]u8 = @splat(0);
        var emitted_count: usize = 0;

        while (emitted_count < self.node_count) {
            var best_idx: ?usize = null;
            var best_id: u32 = std.math.maxInt(u32);
            for (self.nodes[0..self.node_count], 0..) |node, i| {
                if (emitted[i] or indegree[i] != 0) continue;
                if (best_idx == null or node.node_id < best_id) {
                    best_idx = i;
                    best_id = node.node_id;
                }
            }
            const pick = best_idx orelse return error.CycleDetected;
            emitted[pick] = true;
            order_tmp[emitted_count] = @intCast(pick);
            emitted_count += 1;

            // Decrement indegree of every node depending on `pick`.
            for (0..self.node_count) |j| {
                if (emitted[j]) continue;
                for (dep_indices[j][0..unique_dep_counts[j]]) |pidx| {
                    if (pidx == pick and indegree[j] > 0) {
                        indegree[j] -= 1;
                        break;
                    }
                }
            }
        }

        self.topo_order = order_tmp;
        self.topo_len = emitted_count;
        self.zero_copy_handoffs = handoffs;
        self.validated = true;
    }

    pub fn orderedNodeIndices(self: *const OmniDagPlan) OmniDagError![]const u8 {
        if (!self.validated) return error.PlanNotBuilt;
        return self.topo_order[0..self.topo_len];
    }

    pub fn orderedNodeIds(self: *const OmniDagPlan, out: []u32) OmniDagError![]const u32 {
        if (!self.validated) return error.PlanNotBuilt;
        if (out.len < self.topo_len) return error.OutputBufferTooSmall;
        for (self.topo_order[0..self.topo_len], 0..) |nidx, i| {
            out[i] = self.nodes[nidx].node_id;
        }
        return out[0..self.topo_len];
    }
};

// ---------------------------------------------------------------------------
// Deterministic unit & multi-stream simulation tests
// ---------------------------------------------------------------------------

test "AudioFrameDeadline defaults to 24kHz/1920 samples = 80ms and checks overflow" {
    const cfg = AudioFrameDeadline{};
    try std.testing.expectEqual(@as(u64, 80_000), try cfg.frameBudgetUs());
    try std.testing.expectEqual(@as(u64, 25_000), cfg.urgent_slack_us);
    try std.testing.expectEqual(@as(u64, 180_000), try cfg.nextDeadlineUs(100_000));

    // Urgent slack boundary: strictly < 25ms is urgent; == 25ms is not yet urgent.
    try std.testing.expect(!cfg.isUrgent(80_000, 55_000)); // slack = 25_000
    try std.testing.expect(cfg.isUrgent(80_000, 55_001)); // slack = 24_999
    try std.testing.expect(cfg.isUrgent(80_000, 80_000)); // slack = 0 (urgent, not yet missed)
    try std.testing.expect(!AudioFrameDeadline.isMissed(80_000, 80_000));
    try std.testing.expect(AudioFrameDeadline.isMissed(80_000, 80_001));
    try std.testing.expectEqual(@as(i128, -5_000), AudioFrameDeadline.slackUs(80_000, 85_000));
    try std.testing.expectEqual(@as(u64, 5_000), AudioFrameDeadline.overdueUs(80_000, 85_000));
    try std.testing.expectEqual(@as(u64, 0), AudioFrameDeadline.remainingSlackUs(80_000, 85_000));

    // Extreme u64 boundaries without overflow.
    const max_u64 = std.math.maxInt(u64);
    try std.testing.expectEqual(@as(i128, max_u64), AudioFrameDeadline.slackUs(max_u64, 0));
    try std.testing.expectEqual(-@as(i128, max_u64), AudioFrameDeadline.slackUs(0, max_u64));
    try std.testing.expectError(error.TimestampOverflow, cfg.nextDeadlineUs(max_u64 - 10_000));

    // Invalid configs return explicit errors (no panics).
    try std.testing.expectError(error.InvalidSampleRate, (AudioFrameDeadline{ .sample_rate_hz = 0 }).frameBudgetUs());
    try std.testing.expectError(error.InvalidFrameSize, (AudioFrameDeadline{ .frame_samples = 0 }).frameBudgetUs());
    try std.testing.expectError(error.InvalidFrameSize, (AudioFrameDeadline{ .sample_rate_hz = 2_000_000, .frame_samples = 1 }).frameBudgetUs());
}

test "single-stream 24kHz audio concurrent with cold 64K-262K prefill has 0 deadline misses" {
    const prefill_tiers = [_]u32{ 64, 128, 200, 262 }; // in K tokens (chunked @ 1K tokens/chunk)
    const audio_tick_us: u64 = 2_000; // 2 ms codec/talker tick
    const prefill_chunk_us: u64 = 12_000; // 12 ms cold prefill chunk (< 25 ms urgent slack)
    const total_frames: u32 = 250; // 20 seconds of real-time streaming speech

    for (prefill_tiers) |tier_k| {
        var planner = ModalityLanePlanner.initDefault();
        var now_us: u64 = 0;
        var next_audio_arrival_us: u64 = 0;
        var frames_generated: u32 = 0;
        var prefill_remaining: u32 = tier_k;
        var prefill_enqueued_us: u64 = 0;

        while (frames_generated < total_frames or planner.pendingAudioCount() > 0) {
            if (frames_generated < total_frames and now_us >= next_audio_arrival_us) {
                try planner.enqueueAudioFrame(1, next_audio_arrival_us, null);
                frames_generated += 1;
                next_audio_arrival_us += DEFAULT_FRAME_BUDGET_US;
            }
            if (prefill_remaining == 0) {
                // Keep cold prefill continuously arriving back-to-back.
                prefill_remaining = tier_k;
                prefill_enqueued_us = now_us;
            }

            const d = planner.dispatchNext(now_us, .{
                .prefill_chunk_pending = prefill_remaining,
                .prefill_oldest_enqueued_us = prefill_enqueued_us,
            });
            if (d.lane) |lane| {
                switch (lane) {
                    .realtime_audio => now_us += audio_tick_us,
                    .prefill_chunk => {
                        prefill_remaining -= 1;
                        now_us += prefill_chunk_us;
                    },
                    else => unreachable,
                }
            } else {
                now_us += 1_000;
            }
        }

        try std.testing.expectEqual(@as(u64, 0), planner.telemetry.deadline_misses);
        try std.testing.expectEqual(@as(u64, total_frames), planner.telemetry.dispatchesFor(.realtime_audio));
        try std.testing.expect(planner.telemetry.dispatchesFor(.prefill_chunk) > 0);
    }
}

test "concurrent c=4, c=8, c=16 audio streams + mixed decode_text + vision_vcn" {
    const stream_counts = [_]usize{ 4, 8, 16 };
    const audio_tick_us: u64 = 2_000;
    const decode_tick_us: u64 = 2_000;
    const vision_tick_us: u64 = 2_000;
    const prefill_tick_us: u64 = 5_000;
    const frames_per_stream: u32 = 20;

    for (stream_counts) |c| {
        var planner = ModalityLanePlanner.initDefault();
        var next_arrival: [MAX_AUDIO_STREAMS]u64 = @splat(0);
        var produced: [MAX_AUDIO_STREAMS]u32 = @splat(0);

        // Stagger initial frame starts evenly within the 80ms frame budget.
        for (0..c) |i| {
            next_arrival[i] = (@as(u64, i) * DEFAULT_FRAME_BUDGET_US) / c;
        }

        var now_us: u64 = 0;
        var decode_pending: u32 = 40;
        var decode_oldest: u64 = 0;
        var vision_pending: u32 = 16;
        var vision_oldest: u64 = 0;
        var prefill_pending: u32 = 32;
        var prefill_oldest: u64 = 0;

        while (true) {
            var any_to_produce = false;
            for (0..c) |i| {
                if (produced[i] < frames_per_stream) {
                    any_to_produce = true;
                    if (now_us >= next_arrival[i]) {
                        try planner.enqueueAudioFrame(@as(u64, i) + 1, next_arrival[i], null);
                        produced[i] += 1;
                        next_arrival[i] += DEFAULT_FRAME_BUDGET_US;
                    }
                }
            }
            if (!any_to_produce and planner.pendingAudioCount() == 0 and
                decode_pending == 0 and vision_pending == 0 and prefill_pending == 0)
            {
                break;
            }

            const d = planner.dispatchNext(now_us, .{
                .decode_text_pending = decode_pending,
                .vision_vcn_pending = vision_pending,
                .prefill_chunk_pending = prefill_pending,
                .decode_oldest_enqueued_us = if (decode_pending > 0) decode_oldest else null,
                .vision_oldest_enqueued_us = if (vision_pending > 0) vision_oldest else null,
                .prefill_oldest_enqueued_us = if (prefill_pending > 0) prefill_oldest else null,
            });
            if (d.lane) |lane| {
                switch (lane) {
                    .realtime_audio => now_us += audio_tick_us,
                    .decode_text => {
                        decode_pending -= 1;
                        decode_oldest = now_us;
                        now_us += decode_tick_us;
                    },
                    .vision_vcn => {
                        vision_pending -= 1;
                        vision_oldest = now_us;
                        now_us += vision_tick_us;
                    },
                    .prefill_chunk => {
                        prefill_pending -= 1;
                        prefill_oldest = now_us;
                        now_us += prefill_tick_us;
                    },
                }
            } else {
                now_us += 1_000;
            }
        }

        try std.testing.expectEqual(@as(u64, 0), planner.telemetry.deadline_misses);
        try std.testing.expectEqual(@as(u64, c * frames_per_stream), planner.telemetry.dispatchesFor(.realtime_audio));
        try std.testing.expectEqual(@as(u64, 40), planner.telemetry.dispatchesFor(.decode_text));
        try std.testing.expectEqual(@as(u64, 16), planner.telemetry.dispatchesFor(.vision_vcn));
        try std.testing.expectEqual(@as(u64, 32), planner.telemetry.dispatchesFor(.prefill_chunk));
    }
}

test "EDF ordering and deterministic tie-breaking by stream_id" {
    var planner = ModalityLanePlanner.initDefault();
    // Register equal-deadline streams out of ID order plus a later deadline stream.
    try planner.registerAudioStream(42, 0, 1, null); // deadline 80_000
    try planner.registerAudioStream(7, 0, 1, null); // deadline 80_000 (wins tie)
    try planner.registerAudioStream(19, 0, 1, null); // deadline 80_000
    try planner.registerAudioStream(1, 10_000, 1, null); // deadline 90_000 (later)

    // At now = 60_000 all 80_000 streams are urgent (< 25ms slack).
    const order = [_]u64{ 7, 19, 42, 1 };
    for (order) |expected_id| {
        const d = planner.dispatchNext(60_000, .{ .prefill_chunk_pending = 10 });
        try std.testing.expectEqual(ModalityLane.realtime_audio, d.lane.?);
        try std.testing.expectEqual(expected_id, d.audio_stream_id.?);
    }
    try std.testing.expectEqual(@as(usize, 0), planner.pendingAudioCount());
    try std.testing.expectEqual(@as(u64, 3), planner.telemetry.urgent_promotions);
}

test "anti-starvation guarantees forward progress for decode_text and vision_vcn under saturated urgent audio" {
    var planner = try ModalityLanePlanner.init(.{
        .max_consecutive_audio = 4,
        .decode_max_wait_us = null,
        .vision_max_wait_us = null,
    });
    // Load 16 urgent audio streams with deadline 100_000 (all urgent at now = 80_000).
    for (0..16) |i| {
        try planner.registerAudioStream(@as(u64, i) + 1, 20_000, 1, null);
    }

    var seen_audio: usize = 0;
    var seen_decode: usize = 0;
    var seen_vision: usize = 0;
    var seen_pressure_on_override: usize = 0;
    var seen_prefill: usize = 0;

    for (0..12) |_| {
        const d = planner.dispatchNext(80_000, .{
            .decode_text_pending = 5,
            .vision_vcn_pending = 5,
            .prefill_chunk_pending = 5,
        });
        switch (d.lane.?) {
            .realtime_audio => seen_audio += 1,
            .decode_text => {
                seen_decode += 1;
                try std.testing.expect(d.anti_starvation_override);
                if (d.urgent_audio_pressure) {
                    seen_pressure_on_override += 1;
                    try std.testing.expect(d.urgent_audio_stream_id != null);
                }
            },
            .vision_vcn => {
                seen_vision += 1;
                try std.testing.expect(d.anti_starvation_override);
                if (d.urgent_audio_pressure) {
                    seen_pressure_on_override += 1;
                    try std.testing.expect(d.urgent_audio_stream_id != null);
                }
            },
            .prefill_chunk => seen_prefill += 1,
        }
    }

    // In 12 ticks: 4 audio, 1 decode, 4 audio, 1 vision, 2 audio (no prefill while urgent audio exists!).
    try std.testing.expectEqual(@as(usize, 10), seen_audio);
    try std.testing.expectEqual(@as(usize, 1), seen_decode);
    try std.testing.expectEqual(@as(usize, 1), seen_vision);
    try std.testing.expectEqual(@as(usize, 0), seen_prefill);
    try std.testing.expectEqual(@as(usize, 2), seen_pressure_on_override);
    try std.testing.expectEqual(@as(u64, 2), planner.telemetry.anti_starvation_overrides);
    try std.testing.expect(planner.telemetry.maxWaitTicksFor(.decode_text) <= 9);
    try std.testing.expect(planner.telemetry.maxWaitTicksFor(.vision_vcn) <= 9);
}

test "wall-clock wait aging promotes decode_text and flags urgent audio pressure" {
    var planner = try ModalityLanePlanner.init(.{
        .decode_max_wait_us = 100_000,
        .vision_max_wait_us = 200_000,
    });
    try planner.registerAudioStream(1, 0, 1, null); // deadline 80_000; overdue at now = 150_000

    const d = planner.peekDecision(150_000, .{
        .decode_text_pending = 2,
        .decode_oldest_enqueued_us = 40_000, // waited 110_000 >= 100_000
    });
    try std.testing.expectEqual(ModalityLane.decode_text, d.lane.?);
    try std.testing.expect(d.anti_starvation_override);
    try std.testing.expect(d.urgent_audio_pressure);
    try std.testing.expectEqual(@as(?u64, 1), d.urgent_audio_stream_id);
    try std.testing.expectEqual(DecisionReason.anti_starvation_decode, d.reason);

    // Even with a stale aged decode backlog, once decode hits max_consecutive_decode,
    // urgent audio still gets promoted so aging cannot invert into audio starvation.
    var planner2 = try ModalityLanePlanner.init(.{
        .max_consecutive_decode = 2,
        .decode_max_wait_us = 100_000,
    });
    try planner2.registerAudioStream(1, 0, 1, null); // overdue at 150_000
    const q = LaneQueueState{
        .decode_text_pending = 10,
        .decode_oldest_enqueued_us = 0, // persistently aged backlog
    };
    try std.testing.expectEqual(ModalityLane.decode_text, planner2.dispatchNext(150_000, q).lane.?);
    try std.testing.expectEqual(ModalityLane.decode_text, planner2.dispatchNext(150_000, q).lane.?);
    const audio_reclaim = planner2.dispatchNext(150_000, q);
    try std.testing.expectEqual(ModalityLane.realtime_audio, audio_reclaim.lane.?);
    try std.testing.expectEqual(DecisionReason.urgent_audio_edf, audio_reclaim.reason);
}

test "both decode_text and vision_vcn simultaneously aged cannot ping-pong and starve urgent audio" {
    var planner = try ModalityLanePlanner.init(.{
        .max_consecutive_decode = 2,
        .max_consecutive_vision = 2,
        .decode_max_wait_us = 100_000,
        .vision_max_wait_us = 100_000,
    });
    try planner.registerAudioStream(1, 0, 8, null); // all 8 frames overdue at 1_000_000

    const both_aged = LaneQueueState{
        .decode_text_pending = 20,
        .vision_vcn_pending = 20,
        .decode_oldest_enqueued_us = 0,
        .vision_oldest_enqueued_us = 0,
    };

    var seen_audio: usize = 0;
    var seen_decode: usize = 0;
    var seen_vision: usize = 0;
    var non_audio_run: usize = 0;
    var max_non_audio_run: usize = 0;

    for (0..12) |_| {
        const d = planner.dispatchNext(1_000_000, both_aged);
        switch (d.lane.?) {
            .realtime_audio => {
                seen_audio += 1;
                non_audio_run = 0;
            },
            .decode_text => {
                seen_decode += 1;
                non_audio_run += 1;
                try std.testing.expect(d.anti_starvation_override);
                try std.testing.expect(d.urgent_audio_pressure);
            },
            .vision_vcn => {
                seen_vision += 1;
                non_audio_run += 1;
                try std.testing.expect(d.anti_starvation_override);
                try std.testing.expect(d.urgent_audio_pressure);
            },
            .prefill_chunk => unreachable,
        }
        max_non_audio_run = @max(max_non_audio_run, non_audio_run);
    }

    // With bound = max(2, 2) = 2, every 3rd tick MUST serve urgent audio:
    // 12 ticks -> 4 audio, 4 decode, 4 vision; max non-audio streak == 2.
    try std.testing.expectEqual(@as(usize, 4), seen_audio);
    try std.testing.expectEqual(@as(usize, 4), seen_decode);
    try std.testing.expectEqual(@as(usize, 4), seen_vision);
    try std.testing.expect(max_non_audio_run <= 2);
}

test "aged vision_vcn overrides decode_text even with zero pending audio streams" {
    var planner = try ModalityLanePlanner.init(.{
        .max_consecutive_decode = 8,
        .max_consecutive_vision = 2,
        .decode_max_wait_us = 100_000,
        .vision_max_wait_us = 200_000,
    });
    // Zero audio streams registered.
    try std.testing.expectEqual(@as(usize, 0), planner.pendingAudioCount());

    // First grant decode_text once (far below max_consecutive_decode = 8).
    const q_fresh = LaneQueueState{
        .decode_text_pending = 10,
        .vision_vcn_pending = 2,
        .decode_oldest_enqueued_us = 190_000,
        .vision_oldest_enqueued_us = 150_000, // waited 50_000 < 200_000
    };
    const d0 = planner.dispatchNext(200_000, q_fresh);
    try std.testing.expectEqual(ModalityLane.decode_text, d0.lane.?);
    try std.testing.expect(!d0.anti_starvation_override);

    // Now vision_vcn has waited 250_000 >= vision_max_wait_us (200_000) while decode keeps arriving.
    const q_vision_aged = LaneQueueState{
        .decode_text_pending = 10,
        .vision_vcn_pending = 2,
        .decode_oldest_enqueued_us = 240_000,
        .vision_oldest_enqueued_us = 0,
    };
    const d1 = planner.dispatchNext(250_000, q_vision_aged);
    try std.testing.expectEqual(ModalityLane.vision_vcn, d1.lane.?);
    try std.testing.expect(d1.anti_starvation_override);
    try std.testing.expect(!d1.urgent_audio_pressure);
    try std.testing.expectEqual(DecisionReason.anti_starvation_vision, d1.reason);

    // Lone aged vision_vcn (no audio, no decode) does not report a spurious override.
    const d2 = planner.dispatchNext(250_000, .{
        .vision_vcn_pending = 1,
        .vision_oldest_enqueued_us = 0,
    });
    try std.testing.expectEqual(ModalityLane.vision_vcn, d2.lane.?);
    try std.testing.expect(!d2.anti_starvation_override);
    try std.testing.expectEqual(DecisionReason.vision_vcn_progress, d2.reason);
}

test "edge cases: empty queues, zero-slack/overdue frames, duplicates, capacity, u64 overflow" {
    var planner = ModalityLanePlanner.initDefault();

    // Empty queues yield idle decision.
    const idle = planner.dispatchNext(0, .{});
    try std.testing.expectEqual(@as(?ModalityLane, null), idle.lane);
    try std.testing.expectEqual(DecisionReason.idle, idle.reason);

    // Invalid config bounds.
    try std.testing.expectError(error.InvalidBound, ModalityLanePlanner.init(.{ .max_consecutive_audio = 0 }));
    try std.testing.expectError(error.InvalidBound, ModalityLanePlanner.init(.{ .max_consecutive_decode = 0 }));
    try std.testing.expectError(error.InvalidBound, ModalityLanePlanner.init(.{ .max_consecutive_prefill = 0 }));
    try std.testing.expectError(error.InvalidBound, ModalityLanePlanner.init(.{ .max_consecutive_vision = 0 }));

    // Invalid stream IDs & zero frames.
    try std.testing.expectError(error.InvalidStreamId, planner.registerAudioStream(0, 0, 1, null));
    try std.testing.expectError(error.ZeroFrames, planner.registerAudioStream(1, 0, 0, null));
    try std.testing.expectError(error.StreamNotFound, planner.removeAudioStream(999));
    try std.testing.expectError(error.StreamNotFound, planner.advanceAudioStream(999, 0));

    // u64 timestamp overflow guard.
    try std.testing.expectError(
        error.TimestampOverflow,
        planner.registerAudioStream(1, std.math.maxInt(u64) - 10, 1, null),
    );

    // Fill to MAX_AUDIO_STREAMS and reject duplicate and capacity overflow.
    for (0..MAX_AUDIO_STREAMS) |i| {
        try planner.registerAudioStream(@as(u64, i) + 1, 0, 1, null);
    }
    try std.testing.expectError(error.DuplicateStreamId, planner.registerAudioStream(1, 0, 1, null));
    try std.testing.expectError(error.StreamCapacityExceeded, planner.registerAudioStream(MAX_AUDIO_STREAMS + 1, 0, 1, null));

    // Remove one and verify overdue frame accounting + zero-slack promotion.
    try planner.removeAudioStream(MAX_AUDIO_STREAMS);
    try planner.registerAudioStream(100, 0, 1, null); // deadline = 80_000
    try std.testing.expectEqual(@as(usize, 0), planner.countMissedAudio(80_000));
    try std.testing.expectEqual(@as(usize, MAX_AUDIO_STREAMS), planner.countMissedAudio(80_001));

    const overdue = planner.dispatchNext(95_000, .{});
    try std.testing.expectEqual(ModalityLane.realtime_audio, overdue.lane.?);
    try std.testing.expect(overdue.audio_urgent);
    try std.testing.expect(overdue.audio_missed);
    try std.testing.expectEqual(@as(i128, -15_000), overdue.audio_slack_us.?);
    try std.testing.expectEqual(@as(u64, 1), planner.telemetry.deadline_misses);
    try std.testing.expectEqual(@as(u64, 95_000), planner.telemetry.maxWaitUsFor(.realtime_audio));

    // Enqueueing to an existing stream preserves earlier deadline and rejects u64 overflow.
    planner.reset();
    try planner.enqueueAudioFrame(5, 50_000, null); // deadline 130_000
    try planner.enqueueAudioFrame(5, 10_000, null); // deadline 90_000 (earlier)
    const earliest = planner.findEarliestAudioStream().?;
    try std.testing.expectEqual(@as(u64, 90_000), earliest.next_deadline_us);
    try std.testing.expectEqual(@as(u32, 2), earliest.frames_pending);
    try std.testing.expectError(
        error.TimestampOverflow,
        planner.advanceAudioStream(5, std.math.maxInt(u64)),
    );

    // Zero-slack (now == deadline) is urgent and not yet marked missed.
    planner.reset();
    try planner.registerAudioStream(9, 0, 1, null); // deadline 80_000
    const zero_slack = planner.dispatchNext(80_000, .{ .prefill_chunk_pending = 1 });
    try std.testing.expectEqual(ModalityLane.realtime_audio, zero_slack.lane.?);
    try std.testing.expect(zero_slack.audio_urgent);
    try std.testing.expect(!zero_slack.audio_missed);
    try std.testing.expectEqual(@as(i128, 0), zero_slack.audio_slack_us.?);
    try std.testing.expectEqual(@as(u64, 0), planner.telemetry.deadline_misses);
}

test "multi-stream audio: decode_text anti-starvation also yields to vision_vcn and prefill when audio is not urgent" {
    var planner = try ModalityLanePlanner.init(.{
        .max_consecutive_decode = 3,
        .decode_max_wait_us = null,
        .vision_max_wait_us = null,
    });
    // Non-urgent audio stream (deadline 80_000, now 10_000 -> slack 70ms >= 25ms).
    try planner.registerAudioStream(1, 0, 1, null);

    var saw_vision = false;
    var saw_prefill = false;
    var saw_audio = false;
    var saw_decode: usize = 0;

    for (0..12) |_| {
        const d = planner.dispatchNext(10_000, .{
            .decode_text_pending = 10,
            .vision_vcn_pending = 10,
            .prefill_chunk_pending = 10,
        });
        switch (d.lane.?) {
            .decode_text => saw_decode += 1,
            .realtime_audio => saw_audio = true,
            .vision_vcn => saw_vision = true,
            .prefill_chunk => saw_prefill = true,
        }
    }
    try std.testing.expect(saw_decode >= 6);
    try std.testing.expect(saw_audio);
    try std.testing.expect(saw_vision);
    try std.testing.expect(saw_prefill);
}

fn makeTestGpuBuf(va: u64, size: u64, dev_idx: u32) hal.GpuBuf {
    return .{
        .va = va,
        .size = size,
        .handle = va,
        .host_ptr = null,
        .kind = .device_cached,
        .dev_idx = dev_idx,
    };
}

test "OmniDagPlan builds zero-copy VCN -> LFM3 -> DiT DAG and diamond tie-breaking" {
    const vcn_out = makeTestGpuBuf(0x10_0000, 4096, 0);
    const lfm_out = makeTestGpuBuf(0x20_0000, 8192, 0);
    const dit_out = makeTestGpuBuf(0x30_0000, 16384, 0);

    // Linear cross-role pipeline inserted out of order.
    var plan = OmniDagPlan.initEmpty();
    try plan.addNode(try OmniDagNode.init(30, .dit, lfm_out, dit_out, &.{20}));
    try plan.addNode(try OmniDagNode.init(20, .lfm3, vcn_out, lfm_out, &.{10}));
    try plan.addNode(try OmniDagNode.init(10, .vcn, null, vcn_out, &.{}));
    try plan.build();

    var ids: [MAX_OMNI_DAG_NODES]u32 = undefined;
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, try plan.orderedNodeIds(&ids));
    try std.testing.expectEqual(@as(u32, 2), plan.zero_copy_handoffs);
    try std.testing.expectEqual(ModalityLane.vision_vcn, plan.nodes[(try plan.orderedNodeIndices())[0]].lane);
    try std.testing.expectEqual(ModalityLane.decode_text, plan.nodes[(try plan.orderedNodeIndices())[1]].lane);
    try std.testing.expectEqual(ModalityLane.prefill_chunk, plan.nodes[(try plan.orderedNodeIndices())[2]].lane);

    // Diamond fan-out/fan-in: VCN(1) -> {LFM3(5), LFM3(2)} -> DiT(9), deterministic tie-break [1, 2, 5, 9].
    const lfm_b_out = makeTestGpuBuf(0x24_0000, 4096, 0);
    plan.reset();
    try plan.addNode(try OmniDagNode.init(1, .vcn, null, vcn_out, &.{}));
    try plan.addNode(try OmniDagNode.init(5, .lfm3, vcn_out, lfm_out, &.{1}));
    try plan.addNode(try OmniDagNode.init(2, .lfm3, vcn_out, lfm_b_out, &.{1}));
    try plan.addNode(try OmniDagNode.init(9, .dit, lfm_out, dit_out, &.{ 2, 5 }));
    try plan.build();

    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 5, 9 }, try plan.orderedNodeIds(&ids));
    try std.testing.expectEqual(@as(u32, 3), plan.zero_copy_handoffs);
}

test "OmniDagPlan rejects cycles, missing deps, invalid buffers, and zero-copy VA mismatches" {
    const b0 = makeTestGpuBuf(0x10_0000, 4096, 0);
    const b1 = makeTestGpuBuf(0x20_0000, 4096, 0);
    const b2 = makeTestGpuBuf(0x30_0000, 4096, 0);

    // 2-node cycle.
    var plan = OmniDagPlan.initEmpty();
    try plan.addNode(try OmniDagNode.init(1, .vcn, b1, b0, &.{2}));
    try plan.addNode(try OmniDagNode.init(2, .lfm3, b0, b1, &.{1}));
    try std.testing.expectError(error.CycleDetected, plan.build());
    try std.testing.expectError(error.PlanNotBuilt, plan.orderedNodeIndices());

    // 3-node cycle across VCN -> LFM3 -> DiT -> VCN.
    plan.reset();
    try plan.addNode(try OmniDagNode.init(1, .vcn, b2, b0, &.{3}));
    try plan.addNode(try OmniDagNode.init(2, .lfm3, b0, b1, &.{1}));
    try plan.addNode(try OmniDagNode.init(3, .dit, b1, b2, &.{2}));
    try std.testing.expectError(error.CycleDetected, plan.build());

    // Self-dependency & missing dependency.
    try std.testing.expectError(error.SelfDependency, OmniDagNode.init(7, .vcn, null, b0, &.{7}));
    plan.reset();
    try plan.addNode(try OmniDagNode.init(1, .lfm3, b0, b1, &.{99}));
    try std.testing.expectError(error.MissingDependency, plan.build());

    // Zero-copy VA mismatch, cross-device mismatch, oversized consumer span.
    plan.reset();
    try plan.addNode(try OmniDagNode.init(1, .vcn, null, b0, &.{}));
    try plan.addNode(try OmniDagNode.init(2, .lfm3, b2, b1, &.{1})); // b2.va != b0.va
    try std.testing.expectError(error.ZeroCopyVaMismatch, plan.build());

    plan.reset();
    try plan.addNode(try OmniDagNode.init(1, .vcn, null, b0, &.{}));
    try plan.addNode(try OmniDagNode.init(2, .lfm3, makeTestGpuBuf(b0.va, 4096, 1), b1, &.{1}));
    try std.testing.expectError(error.CrossDeviceMismatch, plan.build());

    plan.reset();
    try plan.addNode(try OmniDagNode.init(1, .vcn, null, b0, &.{}));
    try plan.addNode(try OmniDagNode.init(2, .lfm3, makeTestGpuBuf(b0.va, 8192, 0), b1, &.{1}));
    try std.testing.expectError(error.BufferSizeMismatch, plan.build());

    // Null VA, zero size, VA overflow, duplicate ID.
    try std.testing.expectError(error.NullBufferVa, OmniDagNode.init(1, .vcn, null, makeTestGpuBuf(0, 4096, 0), &.{}));
    try std.testing.expectError(error.ZeroBufferSize, OmniDagNode.init(1, .vcn, null, makeTestGpuBuf(0x1000, 0, 0), &.{}));
    try std.testing.expectError(
        error.BufferVaOverflow,
        OmniDagNode.init(1, .vcn, null, makeTestGpuBuf(std.math.maxInt(u64) - 10, 4096, 0), &.{}),
    );
    plan.reset();
    try plan.addNode(try OmniDagNode.init(1, .vcn, null, b0, &.{}));
    try std.testing.expectError(error.DuplicateNodeId, plan.addNode(try OmniDagNode.init(1, .dit, null, b1, &.{})));
}
