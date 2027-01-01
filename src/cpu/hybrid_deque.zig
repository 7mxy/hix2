// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Contention-adaptive dual-ended MoE expert queue (*Apto*), dynamic intra-layer
//! CPU/GPU splitter (*HybriMoE*), and TP Early Reduction planner (*Early Reduction*).
//!
//! Zero-allocation on all hot paths; pure Zig (`std`-only) with atomic CAS slot
//! ownership and cancellable tail racing so neither GPU nor CPU ever stalls on a
//! static split ratio or double-accumulates a raced expert.
//!
//! References:
//!   - Apto (arXiv:2611.01859): shared deque + cancellable tail racing
//!   - HybriMoE (arXiv:2504.05897): dynamic intra-layer CPU-GPU split threshold
//!   - Early Reduction (arXiv:2612.28329): split TP all-reduce behind CPU tail
//!   - Fiddler (arXiv:2402.07033): CPU-beats-PCIe threshold intuition

const std = @import("std");

/// Which execution engine claims or completes a deque slot.
pub const ExecutorSide = enum(u8) {
    gpu = 0,
    cpu = 1,
};

/// Atomic state machine for one slot inside `HybridExpertDeque`.
/// Transitions:
///   unclaimed     -> claimed_gpu | claimed_cpu | cancelled
///   claimed_gpu   -> racing_both | completed_gpu | cancelled
///   claimed_cpu   -> racing_both | completed_cpu | cancelled
///   racing_both   -> completed_gpu | completed_cpu | cancelled
/// Terminal states: completed_gpu, completed_cpu, cancelled.
pub const ClaimState = enum(u8) {
    unclaimed = 0,
    claimed_gpu = 1,
    claimed_cpu = 2,
    racing_both = 3,
    completed_gpu = 4,
    completed_cpu = 5,
    cancelled = 6,

    pub fn isTerminal(self: ClaimState) bool {
        return switch (self) {
            .completed_gpu, .completed_cpu, .cancelled => true,
            else => false,
        };
    }

    pub fn isCompleted(self: ClaimState) bool {
        return self == .completed_gpu or self == .completed_cpu;
    }
};

/// Metadata describing one routed MoE expert (or batched token-group) work item.
pub const ExpertWorkItem = struct {
    pair_idx: u32,
    orig_pid: u32,
    eid: u32,
    token_idx: u32 = 0,
    /// Number of routed tokens coalesced into this expert invocation (`>= 1`).
    m_count: u16 = 1,
    /// Normalized router gating weight used to rank hot/high-impact experts near `head`.
    gate_weight: f32 = 1.0,
    vram_resident: bool = false,
    host_resident: bool = true,
    /// False for host-resident layouts unsupported by CPU cold evaluation (e.g. rot_out=128).
    cpu_eligible: bool = true,
    /// Optional caller-computed tie-breaker (higher => closer to GPU `head`).
    priority_bias: f32 = 0.0,

    /// Computes ordering score: higher values are placed at `head` (GPU),
    /// lower values at `tail` (CPU).
    pub fn gpuPriorityScore(self: ExpertWorkItem) f64 {
        var score: f64 = 0.0;
        // VRAM-resident experts strongly prefer GPU head.
        if (self.vram_resident) score += 1000.0;
        // Unpaged or CPU-unsupported items must stay on GPU side.
        if (!self.host_resident or !self.cpu_eligible) score += 2000.0;
        // Batched experts amortize weight loads better on GPU.
        score += @as(f64, @floatFromInt(self.m_count)) * 10.0;
        // Higher router gate weight favors lower-latency GPU execution.
        const gw: f64 = if (std.math.isFinite(self.gate_weight)) @max(0.0, self.gate_weight) else 0.0;
        score += gw;
        const pb: f64 = if (std.math.isFinite(self.priority_bias)) self.priority_bias else 0.0;
        score += pb;
        return score;
    }
};

/// Result returned from `tryClaimHead` / `tryClaimTail`.
pub const ClaimResult = struct {
    slot_idx: usize,
    item: ExpertWorkItem,
    side: ExecutorSide,
    /// True if this claim entered a cancellable tail race against the opposite executor.
    is_race: bool,
};

/// Snapshot telemetry for one deque generation.
pub const DequeStats = struct {
    total_items: usize,
    claimed_gpu: u64,
    claimed_cpu: u64,
    race_entries: u64,
    completed_gpu: u64,
    completed_cpu: u64,
    race_wins_gpu: u64,
    race_wins_cpu: u64,
    loser_cancellations: u64,
    explicit_cancellations: u64,
    unclaimed_remaining: usize,
};

/// Dynamic intra-layer CPU/GPU split controller inspired by *HybriMoE*.
/// Tracks exponential moving averages of GPU vs CPU per-expert service times
/// and contention-driven race losses to pick the optimal CPU share with zero profiling.
pub const HybriMoEDynamicSplitter = struct {
    gpu_ns_per_expert: f64 = 35_000.0,
    cpu_ns_per_expert: f64 = 120_000.0,
    /// Effective contention multiplier on CPU (`>= 1.0`). Rises when CPU loses races
    /// or latency spikes (e.g. shared workstation workloads).
    cpu_contention_factor: f64 = 1.0,
    /// EMA smoothing factor in `(0, 1]`.
    ema_alpha: f64 = 0.25,
    /// Maximum per-expert token batch size `M` eligible for CPU cold execution.
    max_cpu_m: u16 = 4,
    /// Hard upper bound on `max_cpu_m` even when GPU is heavily saturated.
    hard_max_cpu_m: u16 = 16,
    last_cpu_fraction: f64 = 0.25,
    observations: u64 = 0,

    pub fn initDefault() HybriMoEDynamicSplitter {
        return .{};
    }

    /// Updates service-time EMAs after a completed MoE layer.
    pub fn observe(
        self: *HybriMoEDynamicSplitter,
        gpu_ns: u64,
        gpu_count: usize,
        cpu_ns: u64,
        cpu_count: usize,
        cpu_race_losses: u64,
    ) void {
        const a = std.math.clamp(self.ema_alpha, 0.01, 1.0);
        if (gpu_count > 0 and gpu_ns > 0) {
            const per_gpu = @as(f64, @floatFromInt(gpu_ns)) / @as(f64, @floatFromInt(gpu_count));
            if (self.observations == 0) {
                self.gpu_ns_per_expert = per_gpu;
            } else {
                self.gpu_ns_per_expert = (1.0 - a) * self.gpu_ns_per_expert + a * per_gpu;
            }
        }
        if (cpu_count > 0 and cpu_ns > 0) {
            const per_cpu = @as(f64, @floatFromInt(cpu_ns)) / @as(f64, @floatFromInt(cpu_count));
            if (self.observations == 0) {
                self.cpu_ns_per_expert = per_cpu;
            } else {
                self.cpu_ns_per_expert = (1.0 - a) * self.cpu_ns_per_expert + a * per_cpu;
            }
        }

        // Adapt contention factor from tail-race outcomes.
        if (cpu_race_losses > 0) {
            const penalty = @min(1.5, 0.15 * @as(f64, @floatFromInt(cpu_race_losses)));
            self.cpu_contention_factor = @min(8.0, self.cpu_contention_factor + penalty);
        } else if (cpu_count > 0) {
            // Gently relax back toward 1.0 when CPU finishes cleanly without losing races.
            self.cpu_contention_factor = @max(1.0, self.cpu_contention_factor * 0.92);
        }

        // Equate GPU time (1 - f) * t_gpu == f * (t_cpu * contention)
        // => f = t_gpu / (t_gpu + t_cpu * contention)
        const eff_cpu = @max(1.0, self.cpu_ns_per_expert * self.cpu_contention_factor);
        const eff_gpu = @max(1.0, self.gpu_ns_per_expert);
        self.last_cpu_fraction = std.math.clamp(eff_gpu / (eff_gpu + eff_cpu), 0.0, 0.75);

        // Adjust max eligible CPU batch size from relative speed ratio.
        const speed_ratio = eff_gpu / eff_cpu;
        if (speed_ratio >= 0.75) {
            self.max_cpu_m = @min(self.hard_max_cpu_m, @max(@as(u16, 4), self.max_cpu_m +| 1));
        } else if (speed_ratio < 0.25) {
            self.max_cpu_m = @max(@as(u16, 1), self.max_cpu_m -| 1);
        }

        self.observations += 1;
    }

    /// Recommends how many cold (host-resident) experts CPU should target in the current layer.
    pub fn recommendCpuCount(self: *const HybriMoEDynamicSplitter, cold_host_count: usize) usize {
        if (cold_host_count == 0) return 0;
        const target = @round(@as(f64, @floatFromInt(cold_host_count)) * self.last_cpu_fraction);
        const as_usize: usize = @intFromFloat(std.math.clamp(target, 0.0, @as(f64, @floatFromInt(cold_host_count))));
        // Under low contention allow at least 1 cold expert to probe CPU latency.
        if (as_usize == 0 and self.cpu_contention_factor < 4.0) return 1;
        return as_usize;
    }

    /// Predicate: should a specific cold expert with batch size `m_count` be eligible for CPU tail?
    pub fn cpuEligible(self: *const HybriMoEDynamicSplitter, item: ExpertWorkItem) bool {
        if (item.vram_resident or !item.host_resident) return false;
        return item.m_count <= self.max_cpu_m;
    }

    /// Optimal CPU share of cold-expert bytes using the calibrated contention model:
    ///   `f_cpu = link / (link + k * R)`
    /// where `link` is PCIe H2D link service time per expert (`1 / link_bw_gbps`),
    /// `R` is standalone CPU cold-expert service time per expert (`1 / cpu_bw_gbps`),
    /// and `k >= 1.0` is the measured concurrent DRAM/DMA contention factor.
    pub fn cpuShareFromLinkRatio(link_bw_gbps: f64, cpu_bw_gbps: f64, contention_k: f64) f64 {
        if (!std.math.isFinite(link_bw_gbps) or !std.math.isFinite(cpu_bw_gbps) or !std.math.isFinite(contention_k)) return 0.0;
        if (link_bw_gbps <= 0.0 or cpu_bw_gbps <= 0.0) return 0.0;
        const k = @max(1.0, contention_k);
        const link_t = 1.0 / link_bw_gbps;
        const cpu_t = 1.0 / cpu_bw_gbps;
        return std.math.clamp(link_t / (link_t + k * cpu_t), 0.0, 1.0);
    }

    /// Calibrates `contention_k` from measured standalone CPU BW vs concurrent CPU BW
    /// observed while PCIe H2D DMA runs simultaneously. Returns `k >= 1.0` (or `inf`
    /// when concurrent CPU throughput collapses to zero).
    pub fn calibrateContentionK(standalone_cpu_bw_gbps: f64, concurrent_cpu_bw_gbps: f64) f64 {
        if (!std.math.isFinite(standalone_cpu_bw_gbps) or standalone_cpu_bw_gbps <= 0.0) return std.math.inf(f64);
        if (!std.math.isFinite(concurrent_cpu_bw_gbps) or concurrent_cpu_bw_gbps <= 0.0) return std.math.inf(f64);
        return @max(1.0, standalone_cpu_bw_gbps / concurrent_cpu_bw_gbps);
    }

    /// Updates splitter EMAs and contention factor directly from measured link/CPU GB/s.
    /// `expert_bytes` converts GB/s (`bytes/ns`) into `ns/expert`.
    pub fn calibrateFromBandwidth(
        self: *HybriMoEDynamicSplitter,
        expert_bytes: f64,
        link_bw_gbps: f64,
        cpu_bw_gbps: f64,
        contention_k: f64,
    ) void {
        if (!std.math.isFinite(expert_bytes) or expert_bytes <= 0.0) return;
        const share = cpuShareFromLinkRatio(link_bw_gbps, cpu_bw_gbps, contention_k);
        self.last_cpu_fraction = share;
        if (std.math.isFinite(link_bw_gbps) and link_bw_gbps > 0.0) {
            self.gpu_ns_per_expert = expert_bytes / link_bw_gbps;
        }
        if (std.math.isFinite(cpu_bw_gbps) and cpu_bw_gbps > 0.0) {
            self.cpu_ns_per_expert = expert_bytes / cpu_bw_gbps;
        }
        if (std.math.isFinite(contention_k) and contention_k >= 1.0) {
            self.cpu_contention_factor = @min(8.0, contention_k);
        } else if (!std.math.isFinite(contention_k)) {
            self.cpu_contention_factor = 8.0;
        }
    }

    /// Recommends how many cold experts to assign to CPU under `link / (link + k * R)`.
    /// Returns `0` when aggregate concurrent BW does not beat pure PCIe H2D.
    pub fn recommendColdSplitForBw(
        cold_host_count: usize,
        link_bw_gbps: f64,
        cpu_bw_gbps: f64,
        contention_k: f64,
        concurrent_agg_bw_gbps: f64,
    ) usize {
        if (cold_host_count == 0) return 0;
        if (!std.math.isFinite(concurrent_agg_bw_gbps) or !std.math.isFinite(link_bw_gbps)) return 0;
        if (concurrent_agg_bw_gbps <= link_bw_gbps) return 0;
        const share = cpuShareFromLinkRatio(link_bw_gbps, cpu_bw_gbps, contention_k);
        if (share <= 0.0) return 0;
        const target = @round(@as(f64, @floatFromInt(cold_host_count)) * share);
        return @intFromFloat(std.math.clamp(target, 0.0, @as(f64, @floatFromInt(cold_host_count))));
    }

    /// Hardware-agnostic auto-disable guard: returns true when host lacks sufficient
    /// physical cores (`< 4`) or fast SIMD (`.scalar`) and the caller did not set an
    /// explicit thread override.
    pub fn shouldAutoDisable(avail_physical_cores: usize, is_scalar_isa: bool, explicit_threads: bool) bool {
        if (explicit_threads) return false;
        return avail_physical_cores < 4 or is_scalar_isa;
    }

    /// Closed-loop online EMA update using real overlapped GPU-vs-CPU layer wall times.
    /// Shifts `last_cpu_fraction` smoothly toward equilibrium (`t_gpu_cold == t_cpu_cold`)
    /// with zero host-specific constants. When `cpu_finished_after_gpu` is true (GPU wait
    /// after CPU was negligible), applies a bounded downward step without fabricating GPU time.
    pub fn observeOverlapBalance(
        self: *HybriMoEDynamicSplitter,
        cpu_ns: u64,
        cpu_count: usize,
        gpu_total_ns: u64,
        gpu_count: usize,
        cpu_finished_after_gpu: bool,
    ) void {
        if (cpu_count == 0 or cpu_ns == 0) return;
        const a = std.math.clamp(self.ema_alpha, 0.01, 1.0);
        const per_cpu = @as(f64, @floatFromInt(cpu_ns)) / @as(f64, @floatFromInt(cpu_count));
        if (self.observations == 0) {
            self.cpu_ns_per_expert = per_cpu;
        } else {
            self.cpu_ns_per_expert = (1.0 - a) * self.cpu_ns_per_expert + a * per_cpu;
        }
        if (gpu_count > 0 and gpu_total_ns > 0 and !cpu_finished_after_gpu) {
            const per_gpu = @as(f64, @floatFromInt(gpu_total_ns)) / @as(f64, @floatFromInt(gpu_count));
            if (self.observations == 0) {
                self.gpu_ns_per_expert = per_gpu;
            } else {
                self.gpu_ns_per_expert = (1.0 - a) * self.gpu_ns_per_expert + a * per_gpu;
            }
            const eff_gpu = @max(1.0, self.gpu_ns_per_expert);
            const eff_cpu = @max(1.0, self.cpu_ns_per_expert * self.cpu_contention_factor);
            self.last_cpu_fraction = std.math.clamp(eff_gpu / (eff_gpu + eff_cpu), 0.0, 0.85);
        } else if (cpu_finished_after_gpu) {
            // CPU was the straggler: step CPU share down smoothly until GPU wait reappears.
            self.last_cpu_fraction = std.math.clamp(self.last_cpu_fraction * (1.0 - a * 0.5), 0.0, 0.85);
        }
        self.observations += 1;
    }

    /// Returns true when repeated closed-loop observations show CPU contributes negligible value
    /// (`f_cpu < 0.05` after warmup), signaling clean auto-disable back to GPU-only.
    pub fn shouldAutoDisableFromObservations(self: *const HybriMoEDynamicSplitter, min_obs: u64) bool {
        return self.observations >= min_obs and self.last_cpu_fraction < 0.05;
    }

    /// Neutral cold-start splitter (`f_cpu = 0.25`, zero host-specific constants) that ramps up
    /// or auto-disables cleanly from hardware-observed GPU-vs-CPU overlap timing.
    pub fn initNeutral() HybriMoEDynamicSplitter {
        return .{
            .gpu_ns_per_expert = 100_000.0,
            .cpu_ns_per_expert = 100_000.0,
            .cpu_contention_factor = 1.0,
            .ema_alpha = 0.25,
            .last_cpu_fraction = 0.25,
            .observations = 0,
        };
    }

    /// Recommends CPU expert count directly from the current closed-loop `last_cpu_fraction`.
    pub fn recommendClosedLoopCpuCount(self: *const HybriMoEDynamicSplitter, cold_host_count: usize) usize {
        if (cold_host_count == 0 or self.last_cpu_fraction <= 0.0) return 0;
        const target = @round(@as(f64, @floatFromInt(cold_host_count)) * self.last_cpu_fraction);
        return @intFromFloat(std.math.clamp(target, 0.0, @as(f64, @floatFromInt(cold_host_count))));
    }
};

/// Contention-adaptive dual-ended queue (`HybridExpertDeque`).
///
/// GPU pops hot/high-weight/batched experts from `head` (`0 -> len`).
/// CPU pops cold/low-weight/small-`M` experts from `tail` (`len -> 0`).
/// When `head` and `tail` meet, cancellable tail racing allows the faster side
/// to claim the contested slot atomically; whoever calls `tryComplete` first wins,
/// and the loser observes `shouldCancel() == true` and drops its partial cleanly.
pub fn HybridExpertDeque(comptime CAP: usize) type {
    comptime {
        if (CAP == 0) @compileError("HybridExpertDeque capacity must be > 0");
    }

    return struct {
        const Self = @This();
        pub const capacity: usize = CAP;

        const PUBLISH_BIT: usize = @as(usize, 1) << (@bitSizeOf(usize) - 1);
        const SIDE_GPU_BIT: u8 = 1 << 0;
        const SIDE_CPU_BIT: u8 = 1 << 1;

        items: [CAP]ExpertWorkItem = undefined,
        states: [CAP]std.atomic.Value(u8) = initStates(),
        /// Per-slot active participant bitmask (`SIDE_GPU_BIT | SIDE_CPU_BIT`).
        /// Each claiming side sets its bit and clears it only in `tryComplete()`,
        /// keeping tail-race losers attached after the winner transitions `states[i]`.
        active_mask: [CAP]std.atomic.Value(u8) = @splat(std.atomic.Value(u8).init(0)),
        len: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        head: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        tail_rem: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        /// Exclusive bit (`PUBLISH_BIT`) serializes `submitBatchIfIdle`/`resetIfIdle`
        /// against worker critical sections in `tryClaimHead`/`tryClaimTail`/`tryComplete`/`cancel`.
        op_lock: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        allow_tail_race: bool = true,
        splitter: HybriMoEDynamicSplitter = HybriMoEDynamicSplitter.initDefault(),

        // Lock-free telemetry counters.
        stat_claimed_gpu: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_claimed_cpu: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_race_entries: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_completed_gpu: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_completed_cpu: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_race_wins_gpu: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_race_wins_cpu: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_loser_cancels: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_explicit_cancels: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

        fn initStates() [CAP]std.atomic.Value(u8) {
            var arr: [CAP]std.atomic.Value(u8) = undefined;
            for (&arr) |*s| s.* = std.atomic.Value(u8).init(@backingInt(ClaimState.unclaimed));
            return arr;
        }

        pub fn init(allow_tail_race: bool) Self {
            return .{ .allow_tail_race = allow_tail_race };
        }

        /// Clears deque state for the next layer (zero allocations).
        /// Caller must ensure no worker threads are concurrently claiming/completing.
        pub fn reset(self: *Self) void {
            const n = self.len.load(.acquire);
            for (0..n) |i| {
                self.states[i].store(@backingInt(ClaimState.unclaimed), .release);
                self.active_mask[i].store(0, .release);
            }
            self.len.store(0, .release);
            self.head.store(0, .release);
            self.tail_rem.store(0, .release);
            self.stat_claimed_gpu.store(0, .monotonic);
            self.stat_claimed_cpu.store(0, .monotonic);
            self.stat_race_entries.store(0, .monotonic);
            self.stat_completed_gpu.store(0, .monotonic);
            self.stat_completed_cpu.store(0, .monotonic);
            self.stat_race_wins_gpu.store(0, .monotonic);
            self.stat_race_wins_cpu.store(0, .monotonic);
            self.stat_loser_cancels.store(0, .monotonic);
            self.stat_explicit_cancels.store(0, .monotonic);
        }

        /// Loads and priority-sorts a batch (hot/high-weight/batched at `head`,
        /// cold/low-weight/small-`M` at `tail`). Deterministic zero-alloc insertion sort.
        /// Caller must call when idle (single producer).
        pub fn submitBatch(self: *Self, batch: []const ExpertWorkItem) error{QueueFull}!void {
            if (batch.len > CAP) return error.QueueFull;
            self.reset();
            for (batch, 0..) |item, i| {
                self.items[i] = item;
                self.states[i].store(@backingInt(ClaimState.unclaimed), .release);
                self.active_mask[i].store(0, .release);
            }
            // Stable insertion sort descending by `gpuPriorityScore()`.
            var i: usize = 1;
            while (i < batch.len) : (i += 1) {
                const key = self.items[i];
                const key_score = key.gpuPriorityScore();
                var j: usize = i;
                while (j > 0 and self.items[j - 1].gpuPriorityScore() < key_score) : (j -= 1) {
                    self.items[j] = self.items[j - 1];
                }
                self.items[j] = key;
            }
            self.head.store(0, .release);
            self.tail_rem.store(batch.len, .release);
            self.len.store(batch.len, .release);
        }

        inline fn enterOp(self: *Self) void {
            while (true) {
                const cur = self.op_lock.load(.acquire);
                if ((cur & PUBLISH_BIT) != 0) {
                    std.atomic.spinLoopHint();
                    continue;
                }
                if (self.op_lock.cmpxchgWeak(cur, cur + 1, .acq_rel, .acquire) == null) return;
            }
        }

        inline fn exitOp(self: *Self) void {
            _ = self.op_lock.fetchSub(1, .release);
        }

        inline fn tryBeginPublish(self: *Self) bool {
            return self.op_lock.cmpxchgStrong(0, PUBLISH_BIT, .acq_rel, .acquire) == null;
        }

        inline fn endPublish(self: *Self) void {
            self.op_lock.store(0, .release);
        }

        /// Atomically resets the deque only when no worker operation is active
        /// and no slots remain claimed/racing. Returns `true` if reset occurred.
        pub fn resetIfIdle(self: *Self) bool {
            if (!self.tryBeginPublish()) return false;
            defer self.endPublish();
            if (self.hasInFlight()) return false;
            self.reset();
            return true;
        }

        /// Atomically publishes `batch` only when no worker operation is active
        /// and no slots remain claimed/racing. Returns `true` if published.
        pub fn submitBatchIfIdle(self: *Self, batch: []const ExpertWorkItem) error{QueueFull}!bool {
            if (batch.len > CAP) return error.QueueFull;
            if (!self.tryBeginPublish()) return false;
            defer self.endPublish();
            if (self.hasInFlight()) return false;
            try self.submitBatch(batch);
            return true;
        }

        pub fn count(self: *const Self) usize {
            return self.len.load(.acquire);
        }

        /// Returns `true` when any slot is currently claimed, racing, or still
        /// has an active participant (e.g. a losing tail-race worker not yet drained).
        pub fn hasInFlight(self: *const Self) bool {
            const n = self.len.load(.acquire);
            for (0..n) |i| {
                const st: ClaimState = @fromBackingInt(@intCast(self.states[i].load(.acquire)));
                if (st == .claimed_gpu or st == .claimed_cpu or st == .racing_both) return true;
                if (self.active_mask[i].load(.acquire) != 0) return true;
            }
            return false;
        }

        pub fn getState(self: *const Self, slot_idx: usize) ClaimState {
            return @fromBackingInt(@intCast(self.states[slot_idx].load(.acquire)));
        }

        /// GPU claims the highest-priority remaining expert from `head`.
        /// If unclaimed work is exhausted and `allow_tail_race` is enabled, GPU may
        /// race an in-flight CPU slot (scanning backward from the tail frontier).
        pub fn tryClaimHead(self: *Self) ?ClaimResult {
            self.enterOp();
            defer self.exitOp();
            const n = self.len.load(.acquire);
            if (n == 0) return null;

            // Phase 1: fast atomic unclaimed claim from head -> tail.
            while (true) {
                const idx = self.head.load(.acquire);
                if (idx >= n) break;
                const old_raw = self.states[idx].load(.acquire);
                const old: ClaimState = @fromBackingInt(@intCast(old_raw));
                if (old == .unclaimed) {
                    if (self.states[idx].cmpxchgStrong(
                        @backingInt(ClaimState.unclaimed),
                        @backingInt(ClaimState.claimed_gpu),
                        .acq_rel,
                        .acquire,
                    ) == null) {
                        _ = self.active_mask[idx].fetchOr(SIDE_GPU_BIT, .acq_rel);
                        _ = self.head.cmpxchgWeak(idx, idx + 1, .release, .monotonic);
                        _ = self.stat_claimed_gpu.fetchAdd(1, .monotonic);
                        return .{
                            .slot_idx = idx,
                            .item = self.items[idx],
                            .side = .gpu,
                            .is_race = false,
                        };
                    }
                    continue;
                }
                // Advance past already-claimed/completed slots.
                _ = self.head.cmpxchgWeak(idx, idx + 1, .release, .monotonic);
            }

            // Phase 2: optional cancellable tail race on an active CPU-claimed slot.
            if (!self.allow_tail_race) return null;
            var scan: usize = n;
            while (scan > 0) {
                scan -= 1;
                const st: ClaimState = @fromBackingInt(@intCast(self.states[scan].load(.acquire)));
                if (st == .claimed_cpu) {
                    if (self.states[scan].cmpxchgStrong(
                        @backingInt(ClaimState.claimed_cpu),
                        @backingInt(ClaimState.racing_both),
                        .acq_rel,
                        .acquire,
                    ) == null) {
                        _ = self.active_mask[scan].fetchOr(SIDE_GPU_BIT, .acq_rel);
                        _ = self.stat_claimed_gpu.fetchAdd(1, .monotonic);
                        _ = self.stat_race_entries.fetchAdd(1, .monotonic);
                        return .{
                            .slot_idx = scan,
                            .item = self.items[scan],
                            .side = .gpu,
                            .is_race = true,
                        };
                    }
                }
            }
            return null;
        }

        /// CPU claims the coldest/smallest-`M` remaining host-resident expert from `tail`.
        /// Respects `self.splitter.cpuEligible(item)` for unclaimed slots so VRAM-resident
        /// or unpaged experts are never pulled onto CPU.
        pub fn tryClaimTail(self: *Self) ?ClaimResult {
            self.enterOp();
            defer self.exitOp();
            const n = self.len.load(.acquire);
            if (n == 0) return null;

            // Phase 1: walk backward from tail claiming CPU-eligible unclaimed slots.
            while (true) {
                const rem = self.tail_rem.load(.acquire);
                if (rem == 0) break;
                const idx = rem - 1;
                const item = self.items[idx];
                const st: ClaimState = @fromBackingInt(@intCast(self.states[idx].load(.acquire)));
                if (st == .unclaimed) {
                    if (item.vram_resident or !item.host_resident) {
                        // Frontier reached VRAM/unpaged experts; stop claiming from tail.
                        return null;
                    }
                    if (!item.cpu_eligible or !self.splitter.cpuEligible(item)) {
                        // Item is CPU-ineligible (layout or batch threshold); skip outward.
                        _ = self.tail_rem.cmpxchgWeak(rem, idx, .release, .monotonic);
                        continue;
                    }
                    if (self.states[idx].cmpxchgStrong(
                        @backingInt(ClaimState.unclaimed),
                        @backingInt(ClaimState.claimed_cpu),
                        .acq_rel,
                        .acquire,
                    ) == null) {
                        _ = self.active_mask[idx].fetchOr(SIDE_CPU_BIT, .acq_rel);
                        _ = self.tail_rem.cmpxchgWeak(rem, idx, .release, .monotonic);
                        _ = self.stat_claimed_cpu.fetchAdd(1, .monotonic);
                        return .{
                            .slot_idx = idx,
                            .item = item,
                            .side = .cpu,
                            .is_race = false,
                        };
                    }
                    continue;
                }
                _ = self.tail_rem.cmpxchgWeak(rem, idx, .release, .monotonic);
            }

            // Phase 2: optional cancellable tail race on a host-resident GPU-claimed cold expert.
            if (!self.allow_tail_race) return null;
            var scan: usize = n;
            while (scan > 0) {
                scan -= 1;
                const item = self.items[scan];
                if (item.vram_resident or !item.host_resident or !item.cpu_eligible) continue;
                if (!self.splitter.cpuEligible(item)) continue;
                const st: ClaimState = @fromBackingInt(@intCast(self.states[scan].load(.acquire)));
                if (st == .claimed_gpu) {
                    if (self.states[scan].cmpxchgStrong(
                        @backingInt(ClaimState.claimed_gpu),
                        @backingInt(ClaimState.racing_both),
                        .acq_rel,
                        .acquire,
                    ) == null) {
                        _ = self.active_mask[scan].fetchOr(SIDE_CPU_BIT, .acq_rel);
                        _ = self.stat_claimed_cpu.fetchAdd(1, .monotonic);
                        _ = self.stat_race_entries.fetchAdd(1, .monotonic);
                        return .{
                            .slot_idx = scan,
                            .item = item,
                            .side = .cpu,
                            .is_race = true,
                        };
                    }
                }
            }
            return null;
        }

        /// Polls whether `my_side` should abort work on `slot_idx` (because the opposite
        /// executor already won the race or the slot was explicitly cancelled).
        pub fn shouldCancel(self: *const Self, slot_idx: usize, my_side: ExecutorSide) bool {
            const st: ClaimState = @fromBackingInt(@intCast(self.states[slot_idx].load(.acquire)));
            return switch (st) {
                .cancelled => true,
                .completed_gpu => my_side != .gpu,
                .completed_cpu => my_side != .cpu,
                else => false,
            };
        }

        /// Atomically marks `slot_idx` completed by `side`.
        /// Returns `true` iff `side` won ownership and MUST commit the expert's output.
        /// Returns `false` if the opposite executor already won the race (or slot cancelled),
        /// in which case caller MUST discard its computed result cleanly.
        pub fn tryComplete(self: *Self, slot_idx: usize, side: ExecutorSide) bool {
            self.enterOp();
            defer self.exitOp();
            const side_bit: u8 = if (side == .gpu) SIDE_GPU_BIT else SIDE_CPU_BIT;
            defer _ = self.active_mask[slot_idx].fetchAnd(~side_bit, .release);
            const expected_own: ClaimState = if (side == .gpu) .claimed_gpu else .claimed_cpu;
            const win_state: ClaimState = if (side == .gpu) .completed_gpu else .completed_cpu;

            while (true) {
                const cur_raw = self.states[slot_idx].load(.acquire);
                const cur: ClaimState = @fromBackingInt(@intCast(cur_raw));
                if (cur == expected_own or cur == .racing_both) {
                    if (self.states[slot_idx].cmpxchgStrong(
                        cur_raw,
                        @backingInt(win_state),
                        .acq_rel,
                        .acquire,
                    ) == null) {
                        if (side == .gpu) {
                            _ = self.stat_completed_gpu.fetchAdd(1, .monotonic);
                            if (cur == .racing_both) _ = self.stat_race_wins_gpu.fetchAdd(1, .monotonic);
                        } else {
                            _ = self.stat_completed_cpu.fetchAdd(1, .monotonic);
                            if (cur == .racing_both) _ = self.stat_race_wins_cpu.fetchAdd(1, .monotonic);
                        }
                        return true;
                    }
                    continue;
                }
                if (cur.isTerminal()) {
                    _ = self.stat_loser_cancels.fetchAdd(1, .monotonic);
                }
                return false;
            }
        }

        /// Explicitly cancels an unclaimed or in-flight slot (e.g. watchdog timeout).
        /// Returns `true` if transitioned to `.cancelled`.
        pub fn cancel(self: *Self, slot_idx: usize) bool {
            self.enterOp();
            defer self.exitOp();
            while (true) {
                const cur_raw = self.states[slot_idx].load(.acquire);
                const cur: ClaimState = @fromBackingInt(@intCast(cur_raw));
                if (cur.isTerminal()) return false;
                if (self.states[slot_idx].cmpxchgStrong(
                    cur_raw,
                    @backingInt(ClaimState.cancelled),
                    .acq_rel,
                    .acquire,
                ) == null) {
                    _ = self.stat_explicit_cancels.fetchAdd(1, .monotonic);
                    return true;
                }
            }
        }

        pub fn stats(self: *const Self) DequeStats {
            const n = self.len.load(.acquire);
            var rem: usize = 0;
            for (0..n) |i| {
                const st: ClaimState = @fromBackingInt(@intCast(self.states[i].load(.acquire)));
                if (st == .unclaimed) rem += 1;
            }
            return .{
                .total_items = n,
                .claimed_gpu = self.stat_claimed_gpu.load(.monotonic),
                .claimed_cpu = self.stat_claimed_cpu.load(.monotonic),
                .race_entries = self.stat_race_entries.load(.monotonic),
                .completed_gpu = self.stat_completed_gpu.load(.monotonic),
                .completed_cpu = self.stat_completed_cpu.load(.monotonic),
                .race_wins_gpu = self.stat_race_wins_gpu.load(.monotonic),
                .race_wins_cpu = self.stat_race_wins_cpu.load(.monotonic),
                .loser_cancellations = self.stat_loser_cancels.load(.monotonic),
                .explicit_cancellations = self.stat_explicit_cancels.load(.monotonic),
                .unclaimed_remaining = rem,
            };
        }
    };
}

/// Default 256-slot deque matching `CpuTailSubmission` inline capacity.
pub const DefaultHybridDeque = HybridExpertDeque(256);

/// One phase descriptor inside `TpEarlyReducePlan` (*Early Reduction*, arXiv:2612.28329).
pub const ReducePhaseDesc = struct {
    active: bool,
    pairs: usize,
    bytes_per_rank: usize,
    est_ns: u64,
};

/// Descriptor splitting a `TP=2`/`TP=4`/`TP=8` MoE `all_reduce` into:
///   1. `reduce_gpu_partials`: overlapped on GPU interconnect while CPU executes cold tail.
///   2. `reduce_cpu_tail_merge`: smaller final merge once CPU tail completes.
pub const TpEarlyReducePlan = struct {
    tp_world: u32,
    reduce_gpu_partials: ReducePhaseDesc,
    reduce_cpu_tail_merge: ReducePhaseDesc,
    monolithic_bytes_per_rank: usize,
    monolithic_est_ns: u64,
    cpu_tail_est_ns: u64,
    /// Estimated latency hidden by overlapping phase 1 with CPU cold execution.
    hidden_ns: u64,
    /// Net critical-path savings relative to monolithic post-CPU all-reduce.
    saved_ns: u64,
    barriers_total: u32,
    can_overlap: bool,

    pub fn plan(
        tp_world: u32,
        gpu_pairs: usize,
        cpu_pairs: usize,
        hidden_elems: usize,
        elem_bytes: usize,
        link_bw_gbps: f64,
        barrier_latency_ns: u64,
        cpu_tail_est_ns: u64,
    ) TpEarlyReducePlan {
        const eff_world: u32 = @max(@as(u32, 1), tp_world);
        const total_pairs = gpu_pairs + cpu_pairs;
        const row_bytes = hidden_elems * elem_bytes;

        const mono_bytes = total_pairs * row_bytes;
        const p1_bytes = gpu_pairs * row_bytes;
        const p2_bytes = cpu_pairs * row_bytes;

        if (eff_world <= 1) {
            return .{
                .tp_world = eff_world,
                .reduce_gpu_partials = .{ .active = false, .pairs = gpu_pairs, .bytes_per_rank = 0, .est_ns = 0 },
                .reduce_cpu_tail_merge = .{ .active = false, .pairs = cpu_pairs, .bytes_per_rank = 0, .est_ns = 0 },
                .monolithic_bytes_per_rank = 0,
                .monolithic_est_ns = 0,
                .cpu_tail_est_ns = cpu_tail_est_ns,
                .hidden_ns = 0,
                .saved_ns = 0,
                .barriers_total = 0,
                .can_overlap = false,
            };
        }

        // Ring all-reduce traffic factor: 2 * (W - 1) / W bytes transferred per byte of buffer.
        const ring_factor: f64 = 2.0 * @as(f64, @floatFromInt(eff_world - 1)) / @as(f64, @floatFromInt(eff_world));
        const bw_bytes_per_ns: f64 = @max(0.001, link_bw_gbps); // 1 GB/s == 1 byte/ns

        const calcNs = struct {
            fn f(bytes: usize, rf: f64, bw: f64, lat: u64) u64 {
                if (bytes == 0) return 0;
                const xfer: u64 = @intFromFloat(@ceil(@as(f64, @floatFromInt(bytes)) * rf / bw));
                return xfer + lat;
            }
        }.f;

        const mono_ns = calcNs(mono_bytes, ring_factor, bw_bytes_per_ns, barrier_latency_ns);
        const p1_ns = calcNs(p1_bytes, ring_factor, bw_bytes_per_ns, barrier_latency_ns);
        const p2_ns = calcNs(p2_bytes, ring_factor, bw_bytes_per_ns, barrier_latency_ns);

        const can_overlap = (gpu_pairs > 0) and (cpu_pairs > 0) and (cpu_tail_est_ns > 0);
        const hidden_ns: u64 = if (can_overlap) @min(p1_ns, cpu_tail_est_ns) else 0;

        // Critical path:
        //   monolithic: cpu_tail_est_ns + mono_ns
        //   split:      max(cpu_tail_est_ns, p1_ns) + p2_ns
        const mono_crit = cpu_tail_est_ns + mono_ns;
        const split_crit = if (can_overlap) @max(cpu_tail_est_ns, p1_ns) + p2_ns else mono_crit;
        const saved_ns: u64 = if (split_crit < mono_crit) mono_crit - split_crit else 0;

        const barriers: u32 = @as(u32, if (p1_bytes > 0) 1 else 0) + @as(u32, if (p2_bytes > 0) 1 else 0);

        return .{
            .tp_world = eff_world,
            .reduce_gpu_partials = .{
                .active = p1_bytes > 0,
                .pairs = gpu_pairs,
                .bytes_per_rank = p1_bytes,
                .est_ns = p1_ns,
            },
            .reduce_cpu_tail_merge = .{
                .active = p2_bytes > 0,
                .pairs = cpu_pairs,
                .bytes_per_rank = p2_bytes,
                .est_ns = p2_ns,
            },
            .monolithic_bytes_per_rank = mono_bytes,
            .monolithic_est_ns = mono_ns,
            .cpu_tail_est_ns = cpu_tail_est_ns,
            .hidden_ns = hidden_ns,
            .saved_ns = saved_ns,
            .barriers_total = barriers,
            .can_overlap = can_overlap,
        };
    }

    /// Reference two-phase numerical merge (`reduce_gpu_partials` + `reduce_cpu_tail_merge`)
    /// preserving exact rank-by-rank FP32 accumulation order (`sum_r (gpu[r] + cpu[r])`)
    /// so non-associative IEEE-754 rounding matches deterministic monolithic TP all-reduce.
    pub fn executeEarlyReduceMergeF32(
        gpu_partials_per_rank: []const []const f32,
        cpu_tails_per_rank: []const []const f32,
        out_f32: []f32,
    ) void {
        std.debug.assert(gpu_partials_per_rank.len == cpu_tails_per_rank.len);
        @memset(out_f32, 0.0);
        for (gpu_partials_per_rank, cpu_tails_per_rank) |g_buf, c_buf| {
            std.debug.assert(g_buf.len == out_f32.len and c_buf.len == out_f32.len);
            for (g_buf, c_buf, out_f32) |gv, cv, *dst| {
                dst.* += gv + cv;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Inline Unit Tests
// ---------------------------------------------------------------------------

test "HybridExpertDeque priority ordering: hot/batched at head, cold/small-M at tail" {
    var dq = HybridExpertDeque(16).init(false);
    const items = [_]ExpertWorkItem{
        .{ .pair_idx = 0, .orig_pid = 0, .eid = 10, .m_count = 1, .gate_weight = 0.1, .vram_resident = false, .host_resident = true },
        .{ .pair_idx = 1, .orig_pid = 1, .eid = 20, .m_count = 8, .gate_weight = 0.9, .vram_resident = true, .host_resident = true },
        .{ .pair_idx = 2, .orig_pid = 2, .eid = 30, .m_count = 2, .gate_weight = 0.3, .vram_resident = false, .host_resident = true },
        .{ .pair_idx = 3, .orig_pid = 3, .eid = 40, .m_count = 4, .gate_weight = 0.5, .vram_resident = true, .host_resident = true },
    };
    try dq.submitBatch(&items);
    try std.testing.expectEqual(@as(usize, 4), dq.count());

    // GPU pops highest-priority VRAM-resident batched experts first from head.
    const g0 = dq.tryClaimHead().?;
    try std.testing.expectEqual(@as(u32, 20), g0.item.eid);
    try std.testing.expect(!g0.is_race);
    try std.testing.expect(dq.tryComplete(g0.slot_idx, .gpu));

    // CPU pops coldest small-M host-resident expert from tail.
    const c0 = dq.tryClaimTail().?;
    try std.testing.expectEqual(@as(u32, 10), c0.item.eid);
    try std.testing.expect(!c0.is_race);
    try std.testing.expect(dq.tryComplete(c0.slot_idx, .cpu));

    const c1 = dq.tryClaimTail().?;
    try std.testing.expectEqual(@as(u32, 30), c1.item.eid);
    try std.testing.expect(dq.tryComplete(c1.slot_idx, .cpu));

    // CPU stops cleanly before touching VRAM-resident eid 40.
    try std.testing.expect(dq.tryClaimTail() == null);

    const g1 = dq.tryClaimHead().?;
    try std.testing.expectEqual(@as(u32, 40), g1.item.eid);
    try std.testing.expect(dq.tryComplete(g1.slot_idx, .gpu));

    try std.testing.expect(dq.tryClaimHead() == null);
    const st = dq.stats();
    try std.testing.expectEqual(@as(u64, 2), st.completed_gpu);
    try std.testing.expectEqual(@as(u64, 2), st.completed_cpu);
    try std.testing.expectEqual(@as(usize, 0), st.unclaimed_remaining);
}

test "HybridExpertDeque cancellable tail racing: GPU wins / CPU wins / loser cancels cleanly" {
    var dq = HybridExpertDeque(8).init(true);
    const items = [_]ExpertWorkItem{
        .{ .pair_idx = 0, .orig_pid = 0, .eid = 1, .m_count = 1, .gate_weight = 0.2, .vram_resident = false, .host_resident = true },
        .{ .pair_idx = 1, .orig_pid = 1, .eid = 2, .m_count = 1, .gate_weight = 0.1, .vram_resident = false, .host_resident = true },
    };
    try dq.submitBatch(&items);

    // Case 1: CPU claims slot 1 (eid 2); GPU races and wins; CPU observes cancellation.
    const c_claim = dq.tryClaimTail().?;
    try std.testing.expectEqual(@as(u32, 2), c_claim.item.eid);
    try std.testing.expect(!c_claim.is_race);

    const g_claim0 = dq.tryClaimHead().?;
    try std.testing.expectEqual(@as(u32, 1), g_claim0.item.eid);
    try std.testing.expect(dq.tryComplete(g_claim0.slot_idx, .gpu));

    // Head exhausted; GPU tail-races slot 1 (eid 2).
    const g_race = dq.tryClaimHead().?;
    try std.testing.expectEqual(c_claim.slot_idx, g_race.slot_idx);
    try std.testing.expect(g_race.is_race);
    try std.testing.expectEqual(ClaimState.racing_both, dq.getState(c_claim.slot_idx));

    try std.testing.expect(!dq.shouldCancel(c_claim.slot_idx, .cpu));
    try std.testing.expect(dq.tryComplete(g_race.slot_idx, .gpu));
    try std.testing.expect(dq.shouldCancel(c_claim.slot_idx, .cpu));
    try std.testing.expect(!dq.tryComplete(c_claim.slot_idx, .cpu));

    const st = dq.stats();
    try std.testing.expectEqual(@as(u64, 1), st.race_entries);
    try std.testing.expectEqual(@as(u64, 1), st.race_wins_gpu);
    try std.testing.expectEqual(@as(u64, 0), st.race_wins_cpu);
    try std.testing.expectEqual(@as(u64, 1), st.loser_cancellations);

    // Case 2: CPU wins race on a fresh batch.
    try dq.submitBatch(&items);
    const g0 = dq.tryClaimHead().?;
    const c_race = dq.tryClaimTail().?;
    const c_win_race = dq.tryClaimTail().?; // races g0 (eid 1)
    try std.testing.expect(c_win_race.is_race);
    try std.testing.expect(dq.tryComplete(c_win_race.slot_idx, .cpu));
    try std.testing.expect(dq.shouldCancel(g0.slot_idx, .gpu));
    try std.testing.expect(!dq.tryComplete(g0.slot_idx, .gpu));
    try std.testing.expect(dq.tryComplete(c_race.slot_idx, .cpu));

    const st2 = dq.stats();
    try std.testing.expectEqual(@as(u64, 1), st2.race_wins_cpu);
    try std.testing.expectEqual(@as(u64, 2), st2.completed_cpu);
    try std.testing.expectEqual(@as(u64, 0), st2.completed_gpu);
}

test "HybridExpertDeque multi-threaded concurrent claim/complete has zero double-completions" {
    const N = 128;
    var dq = HybridExpertDeque(N).init(true);
    var items: [N]ExpertWorkItem = undefined;
    for (&items, 0..) |*it, i| {
        it.* = .{
            .pair_idx = @intCast(i),
            .orig_pid = @intCast(i),
            .eid = @intCast(i),
            .m_count = @intCast((i % 4) + 1),
            .gate_weight = @as(f32, @floatFromInt((i * 17) % 100)) * 0.01,
            .vram_resident = (i % 5) == 0,
            .host_resident = true,
        };
    }
    try dq.submitBatch(&items);

    var win_counts: [N]std.atomic.Value(u32) = undefined;
    for (&win_counts) |*w| w.* = std.atomic.Value(u32).init(0);

    const WorkerCtx = struct {
        dq: *HybridExpertDeque(N),
        wins: *[N]std.atomic.Value(u32),
        side: ExecutorSide,
        fn run(ctx: @This()) void {
            while (true) {
                const claim = switch (ctx.side) {
                    .gpu => ctx.dq.tryClaimHead(),
                    .cpu => ctx.dq.tryClaimTail(),
                } orelse break;
                // Simulate tiny variable work to encourage interleaving/racing.
                if ((claim.slot_idx & 3) == 0) std.atomic.spinLoopHint();
                if (!ctx.dq.shouldCancel(claim.slot_idx, ctx.side)) {
                    if (ctx.dq.tryComplete(claim.slot_idx, ctx.side)) {
                        _ = ctx.wins[claim.item.pair_idx].fetchAdd(1, .monotonic);
                    }
                }
            }
        }
    };

    const t_gpu = try std.Thread.spawn(.{}, WorkerCtx.run, .{WorkerCtx{ .dq = &dq, .wins = &win_counts, .side = .gpu }});
    const t_cpu = try std.Thread.spawn(.{}, WorkerCtx.run, .{WorkerCtx{ .dq = &dq, .wins = &win_counts, .side = .cpu }});
    t_gpu.join();
    t_cpu.join();

    // Every single expert must be committed by EXACTLY ONE winner.
    for (&win_counts) |*w| {
        try std.testing.expectEqual(@as(u32, 1), w.load(.acquire));
    }
    const st = dq.stats();
    try std.testing.expectEqual(@as(u64, N), st.completed_gpu + st.completed_cpu);
    try std.testing.expectEqual(@as(usize, 0), st.unclaimed_remaining);
}

test "HybriMoEDynamicSplitter adapts to CPU contention and GPU saturation" {
    var sp = HybriMoEDynamicSplitter.initDefault();
    const initial_frac = sp.last_cpu_fraction;

    // Simulate healthy fast CPU matching GPU speed => higher CPU share & batch threshold.
    for (0..8) |_| {
        sp.observe(50_000, 10, 50_000, 10, 0);
    }
    try std.testing.expect(sp.last_cpu_fraction > initial_frac);
    try std.testing.expect(sp.recommendCpuCount(20) >= 8);
    try std.testing.expect(sp.max_cpu_m >= 4);

    // Simulate heavy CPU contention (race losses + slow CPU) => shrinks CPU share & max_cpu_m.
    const pre_contention_frac = sp.last_cpu_fraction;
    for (0..8) |_| {
        sp.observe(20_000, 10, 300_000, 4, 3);
    }
    try std.testing.expect(sp.last_cpu_fraction < pre_contention_frac);
    try std.testing.expect(sp.cpu_contention_factor > 2.0);
    try std.testing.expect(sp.max_cpu_m <= 4);
}

test "TpEarlyReducePlan handles TP=1/2/4/8, zero-CPU fast path, and exact merge invariance" {
    // TP=1 disables all-reduce completely.
    const p_tp1 = TpEarlyReducePlan.plan(1, 16, 4, 4096, 2, 24.0, 2_000, 120_000);
    try std.testing.expect(!p_tp1.can_overlap);
    try std.testing.expectEqual(@as(u32, 0), p_tp1.barriers_total);
    try std.testing.expectEqual(@as(u64, 0), p_tp1.monolithic_est_ns);

    // TP=2 overlaps GPU partial reduction behind CPU cold experts.
    const p_tp2 = TpEarlyReducePlan.plan(2, 24, 8, 4096, 2, 24.0, 2_000, 50_000);
    try std.testing.expect(p_tp2.can_overlap);
    try std.testing.expectEqual(@as(u32, 2), p_tp2.barriers_total);
    try std.testing.expect(p_tp2.hidden_ns > 0);
    try std.testing.expect(p_tp2.reduce_gpu_partials.bytes_per_rank == 24 * 4096 * 2);
    try std.testing.expect(p_tp2.reduce_cpu_tail_merge.bytes_per_rank == 8 * 4096 * 2);
    try std.testing.expect(p_tp2.saved_ns > 0);

    // TP=4 zero CPU pairs => single barrier, no split overlap.
    const p_tp4_nocpu = TpEarlyReducePlan.plan(4, 32, 0, 4096, 2, 24.0, 2_000, 0);
    try std.testing.expect(!p_tp4_nocpu.can_overlap);
    try std.testing.expectEqual(@as(u32, 1), p_tp4_nocpu.barriers_total);
    try std.testing.expect(!p_tp4_nocpu.reduce_cpu_tail_merge.active);

    // Numerical merge invariance: two-phase early reduce == monolithic sum across TP=2 ranks.
    const gpu_r0 = [_]f32{ 1.5, -2.0, 3.25, 0.5 };
    const gpu_r1 = [_]f32{ -0.5, 4.0, 1.75, -1.5 };
    const cpu_r0 = [_]f32{ 0.25, 0.5, -1.0, 2.0 };
    const cpu_r1 = [_]f32{ 0.75, -1.5, 2.0, 3.0 };
    const gpu_ranks = [_][]const f32{ &gpu_r0, &gpu_r1 };
    const cpu_ranks = [_][]const f32{ &cpu_r0, &cpu_r1 };
    var early_out: [4]f32 = undefined;
    TpEarlyReducePlan.executeEarlyReduceMergeF32(&gpu_ranks, &cpu_ranks, &early_out);

    for (0..4) |i| {
        const mono = (gpu_r0[i] + cpu_r0[i]) + (gpu_r1[i] + cpu_r1[i]);
        try std.testing.expectEqual(mono, early_out[i]);
    }

    // FP32 non-associativity regression: rank-by-rank merge must match deterministic monolithic
    // TP rank order `(g0 + c0) + (g1 + c1)` even when phase-wise `(g0 + g1) + (c0 + c1)` differs.
    const na_g0 = [_]f32{1.0e16};
    const na_g1 = [_]f32{-1.0e16};
    const na_c0 = [_]f32{1.0};
    const na_c1 = [_]f32{2.0};
    const na_g = [_][]const f32{ &na_g0, &na_g1 };
    const na_c = [_][]const f32{ &na_c0, &na_c1 };
    var na_out: [1]f32 = undefined;
    TpEarlyReducePlan.executeEarlyReduceMergeF32(&na_g, &na_c, &na_out);
    const mono_rank_order: f32 = (na_g0[0] + na_c0[0]) + (na_g1[0] + na_c1[0]);
    const wrong_phase_order: f32 = (na_g0[0] + na_g1[0]) + (na_c0[0] + na_c1[0]);
    try std.testing.expect(mono_rank_order != wrong_phase_order);
    try std.testing.expectEqual(mono_rank_order, na_out[0]);
}

test "HybridExpertDeque submitBatchIfIdle and resetIfIdle serialize with worker ops" {
    var dq = HybridExpertDeque(8).init(true);
    const batch1 = [_]ExpertWorkItem{.{ .pair_idx = 0, .orig_pid = 0, .eid = 11, .host_resident = true }};
    const batch2 = [_]ExpertWorkItem{.{ .pair_idx = 0, .orig_pid = 0, .eid = 22, .host_resident = true }};
    try std.testing.expect(try dq.submitBatchIfIdle(&batch1));
    try std.testing.expectEqual(@as(usize, 1), dq.count());

    // Simulate an active worker critical section (before claiming any slot): publish/reset must fail.
    dq.enterOp();
    try std.testing.expect(!(try dq.submitBatchIfIdle(&batch2)));
    try std.testing.expect(!dq.resetIfIdle());
    try std.testing.expectEqual(@as(u32, 11), dq.items[0].eid);
    dq.exitOp();

    // Claimed in-flight slot also blocks publish/reset until completion.
    const claim = dq.tryClaimHead().?;
    try std.testing.expect(!(try dq.submitBatchIfIdle(&batch2)));
    try std.testing.expect(!dq.resetIfIdle());
    try std.testing.expect(dq.tryComplete(claim.slot_idx, .gpu));

    // Once idle, publish and reset succeed atomically.
    try std.testing.expect(try dq.submitBatchIfIdle(&batch2));
    try std.testing.expectEqual(@as(u32, 22), dq.items[0].eid);
    try std.testing.expect(dq.resetIfIdle());
    try std.testing.expectEqual(@as(usize, 0), dq.count());

    // Tail-race loser keeps slot attached until the loser also calls tryComplete().
    try std.testing.expect(try dq.submitBatchIfIdle(&batch1));
    const cpu_claim = dq.tryClaimTail().?;
    const gpu_race = dq.tryClaimHead().?;
    try std.testing.expect(gpu_race.is_race);
    try std.testing.expectEqual(cpu_claim.slot_idx, gpu_race.slot_idx);
    // Winner completes, but loser is still attached -> publish/reset must remain blocked.
    try std.testing.expect(dq.tryComplete(cpu_claim.slot_idx, .cpu));
    try std.testing.expect(dq.hasInFlight());
    try std.testing.expect(!(try dq.submitBatchIfIdle(&batch2)));
    try std.testing.expect(!dq.resetIfIdle());
    // Loser exits via tryComplete() (returns false) -> slot is now fully idle.
    try std.testing.expect(!dq.tryComplete(gpu_race.slot_idx, .gpu));
    try std.testing.expect(!dq.hasInFlight());
    try std.testing.expect(try dq.submitBatchIfIdle(&batch2));
}

test "HybriMoEDynamicSplitter link/(link+k*R) auto-split calibration" {
    const S = HybriMoEDynamicSplitter;

    // With link=25 GB/s, cpu=100 GB/s, k=1.0: share = (1/25) / (1/25 + 1/100) = 0.80.
    try std.testing.expectApproxEqAbs(@as(f64, 0.80), S.cpuShareFromLinkRatio(25.0, 100.0, 1.0), 1e-9);
    // With contention k=4.0: share = (1/25) / (1/25 + 4/100) = 0.50.
    try std.testing.expectApproxEqAbs(@as(f64, 0.50), S.cpuShareFromLinkRatio(25.0, 100.0, 4.0), 1e-9);
    // Contention factor k clamps to >= 1.0 and tracks standalone/concurrent ratio.
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), S.calibrateContentionK(100.0, 120.0), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.25), S.calibrateContentionK(100.0, 80.0), 1e-9);
    try std.testing.expect(std.math.isInf(S.calibrateContentionK(100.0, 0.0)));

    // Guards against zero/negative/non-finite inputs cleanly disable CPU share.
    try std.testing.expectEqual(@as(f64, 0.0), S.cpuShareFromLinkRatio(0.0, 100.0, 1.0));
    try std.testing.expectEqual(@as(f64, 0.0), S.cpuShareFromLinkRatio(25.0, 0.0, 1.0));
    try std.testing.expectEqual(@as(f64, 0.0), S.cpuShareFromLinkRatio(std.math.nan(f64), 100.0, 1.0));
    try std.testing.expectEqual(@as(f64, 0.0), S.cpuShareFromLinkRatio(25.0, 100.0, std.math.inf(f64)));

    // Recommend returns 0 when concurrent aggregate BW does not beat pure PCIe H2D.
    try std.testing.expectEqual(@as(usize, 0), S.recommendColdSplitForBw(20, 25.0, 100.0, 1.0, 24.0));
    try std.testing.expectEqual(@as(usize, 0), S.recommendColdSplitForBw(20, 25.0, 100.0, 1.0, 25.0));
    // And splits proportionally when concurrent aggregate BW beats pure PCIe H2D.
    try std.testing.expectEqual(@as(usize, 10), S.recommendColdSplitForBw(20, 25.0, 100.0, 4.0, 45.0));

    var sp = S.initDefault();
    sp.calibrateFromBandwidth(5_750_000.0, 25.0, 100.0, 2.0);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 3.0), sp.last_cpu_fraction, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), sp.cpu_contention_factor, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 230_000.0), sp.gpu_ns_per_expert, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 57_500.0), sp.cpu_ns_per_expert, 1e-6);
}

test "HybriMoEDynamicSplitter closed-loop overlap convergence and auto-disable guards" {
    const S = HybriMoEDynamicSplitter;

    // Hardware auto-disable guard: too few cores or scalar ISA without explicit override.
    try std.testing.expect(S.shouldAutoDisable(1, false, false));
    try std.testing.expect(S.shouldAutoDisable(2, false, false));
    try std.testing.expect(S.shouldAutoDisable(16, true, false));
    try std.testing.expect(!S.shouldAutoDisable(16, false, false));
    try std.testing.expect(!S.shouldAutoDisable(2, true, true));

    // Fast CPU / slow PCIe (400 us/exp GPU vs 150 us/exp CPU -> converges near 400/550 = 0.727).
    var fast_cpu = S.initNeutral();
    for (0..30) |_| {
        fast_cpu.observeOverlapBalance(150_000 * 10, 10, 400_000 * 10, 10, false);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 400.0 / 550.0), fast_cpu.last_cpu_fraction, 0.01);
    try std.testing.expect(!fast_cpu.shouldAutoDisableFromObservations(12));

    // Slow CPU / fast PCIe (50 us/exp GPU vs 500 us/exp CPU -> converges near 50/550 = 0.091).
    var slow_cpu = S.initNeutral();
    for (0..30) |_| {
        slow_cpu.observeOverlapBalance(500_000 * 10, 10, 50_000 * 10, 10, false);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 50.0 / 550.0), slow_cpu.last_cpu_fraction, 0.01);

    // Very slow CPU / fast PCIe (50 us/exp GPU vs 2000 us/exp CPU -> auto-disables < 0.05).
    var tiny_cpu = S.initNeutral();
    for (0..30) |_| {
        tiny_cpu.observeOverlapBalance(2_000_000 * 10, 10, 50_000 * 10, 10, false);
    }
    try std.testing.expect(tiny_cpu.shouldAutoDisableFromObservations(12));

    // CPU straggler (finished after GPU) smoothly reduces share from 0.25 downward.
    var strag = S.initNeutral();
    for (0..10) |_| {
        strag.observeOverlapBalance(800_000 * 10, 10, 0, 10, true);
    }
    try std.testing.expect(strag.last_cpu_fraction < 0.15);
    try std.testing.expect(strag.recommendClosedLoopCpuCount(20) <= 3);
}
