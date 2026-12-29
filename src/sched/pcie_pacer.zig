//! Per-`pcie_switch_id` shared-uplink token-bucket pacer for concurrent H2D/D2H transfers.
//!
//! When multiple peer GPUs sit behind the same upstream PCIe switch bridge
//! (e.g., 4+4 Gen4 x16 switches), synchronous H2D/D2H bursts under high
//! concurrency (`c=4..16+`) contend on the shared uplink. This module groups
//! peers strictly by topology-derived identifiers (`pcie_switch_id`, falling
//! back to `pcie_root_port_id`, then per-peer isolation) — with zero hardcoded
//! bus IDs or GPU architecture names.
//!
//! Scheduling policy per switch:
//!   - Phase-aware urgent lane (`WorkloadPhase`):
//!       * `.decode_kv_urgent`  -> `.bulk` (`SDMA0` KV demand fetch) preempts `.prefetch`
//!       * `.decode_moe_urgent` -> `.prefetch` (`SDMA1` MoE prefetch) preempts `.bulk`
//!         (preserves legacy `pcie_pacer` default when callers omit phase)
//!       * `.prefill_balanced`  -> fair alternating arbitration between `.bulk` and `.prefetch`
//!     Matches `src/mem/vram_arbiter.zig`'s `WorkloadPhase` contract byte-for-byte
//!     so coordinated callers never suffer `.bulk` vs `.prefetch` priority inversion.
//!   - Anti-starvation: once `max_consecutive_urgent` urgent grants have been
//!     issued while the peer lane is waiting, the next grant is reserved for
//!     the peer lane, resetting the streak counter.
//!   - AdaOffload per-socket uplink BW weight scaling (`socket_id`, `uplink_weight_q8`).
//!   - DMA-Latte optional micro-batch coalescing window (`coalesce_window_ns`).
//!   - Overflow-safe integer byte/ns math with fractional remainder retention
//!     and borrow-and-repay deficit accounting for oversized single transfers.
//!
//! Status: standalone, zero-alloc, unit-tested primitive (zero changes to
//! `src/sched/p2p_tp.zig` and zero new env vars).
const std = @import("std");
const tp_policy = @import("tp_policy.zig");

pub const NS_PER_SEC: u64 = 1_000_000_000;
pub const DEFAULT_MAX_SWITCHES: usize = 16;
pub const DEFAULT_MAX_PEERS: usize = 64;
pub const DEFAULT_MAX_CONSECUTIVE_URGENT: u32 = 4;
pub const DEFAULT_UTILIZATION_PCT: u8 = 90;
pub const DEFAULT_BURST_MS: u64 = 2;
/// Fixed-point unit for AdaOffload per-socket uplink bandwidth weights (`256 == 1.0x`).
pub const SOCKET_WEIGHT_Q8_UNIT: u16 = 256;
pub const SOCKET_WEIGHT_Q8_MIN: u16 = 1;
pub const SOCKET_WEIGHT_Q8_MAX: u16 = 1024;

/// Shared workload phase matching `src/mem/vram_arbiter.zig:WorkloadPhase` exactly.
/// Coordinated callers pass the same `WorkloadPhase` to both `PciePacer` and
/// `SdmaPriorityArbiter` to eliminate `.bulk` vs `.prefetch` priority inversion.
pub const WorkloadPhase = enum(u8) {
    /// Decode KV demand-fetch urgent: `.bulk` (SDMA0 KV) preempts `.prefetch` (SDMA1 MoE).
    decode_kv_urgent = 0,
    /// Decode MoE expert-miss urgent: `.prefetch` (SDMA1 MoE) preempts `.bulk` (SDMA0 KV).
    decode_moe_urgent = 1,
    /// Prefill balanced: fair alternating grants between `.bulk` and `.prefetch`.
    prefill_balanced = 2,

    /// Returns the urgent lane for this phase, or `null` when balanced/alternating.
    pub fn urgentLane(self: WorkloadPhase) ?SdmaLane {
        return switch (self) {
            .decode_kv_urgent => .bulk,
            .decode_moe_urgent => .prefetch,
            .prefill_balanced => null,
        };
    }

    /// Returns `true` when both modules share an identical numeric phase tag.
    pub fn agreesWithTag(self: WorkloadPhase, other_tag: u8) bool {
        return @backingInt(self) == other_tag;
    }
};

/// Scales an uplink byte/sec rate by an AdaOffload Q8 weight (`256 == 1.0x`),
/// clamping weight to `[1, 1024]` and saturating overflow cleanly.
pub fn scaleRateByWeightQ8(base_rate_bytes_per_sec: u64, weight_q8: u16) u64 {
    if (base_rate_bytes_per_sec == 0) return 0;
    const w: u128 = std.math.clamp(weight_q8, SOCKET_WEIGHT_Q8_MIN, SOCKET_WEIGHT_Q8_MAX);
    const scaled: u128 = (@as(u128, base_rate_bytes_per_sec) * w) / SOCKET_WEIGHT_Q8_UNIT;
    return if (scaled > std.math.maxInt(u64)) std.math.maxInt(u64) else @intCast(scaled);
}

/// Matches `hal.SdmaLane` (`bulk = 0`, `prefetch = 1`) while keeping this
/// module standalone-testable without cross-directory imports.
pub const SdmaLane = enum(u32) {
    /// Engine 0: bulk KV streaming, host<->VRAM staging & paging.
    bulk = 0,
    /// Engine 1: MoE expert weight prefetch / staging (urgent lane).
    prefetch = 1,
};

pub const Direction = enum(u1) {
    h2d = 0,
    d2h = 1,
};

pub const DuplexMode = enum(u8) {
    /// Combined H2D + D2H shared uplink bucket per switch (conservative default
    /// for upstream switch port contention).
    shared,
    /// Independent H2D and D2H buckets per switch (models full-duplex PCIe lanes).
    per_direction,
};

pub const BucketKey = union(enum) {
    switch_id: u64,
    root_port: u64,
    peer_index: u32,

    pub fn eql(a: BucketKey, b: BucketKey) bool {
        return switch (a) {
            .switch_id => |va| switch (b) {
                .switch_id => |vb| va == vb,
                else => false,
            },
            .root_port => |va| switch (b) {
                .root_port => |vb| va == vb,
                else => false,
            },
            .peer_index => |va| switch (b) {
                .peer_index => |vb| va == vb,
                else => false,
            },
        };
    }
};

pub const PeerTopoDesc = struct {
    peer_id: u32,
    pcie_switch_id: u64 = 0,
    pcie_root_port_id: u64 = 0,
    /// Weakest uplink payload bandwidth along the path to the root port (GB/s, decimal 10^9 B/s).
    /// When `<= 0` or non-finite, the pacer falls back to `config.default_rate_bytes_per_sec`.
    link_bw_gbs: f64 = 0.0,
    /// CPU socket / NUMA root ID used for AdaOffload per-socket uplink BW scaling.
    socket_id: u16 = 0,
    /// Optional per-socket uplink weight in Q8 (`256 == 1.0x`).
    uplink_weight_q8: u16 = SOCKET_WEIGHT_Q8_UNIT,

    pub fn fromLinkInfo(peer_id: u32, info: tp_policy.PcieLinkInfo) PeerTopoDesc {
        return .{
            .peer_id = peer_id,
            .pcie_switch_id = info.pcie_switch_id,
            .pcie_root_port_id = info.pcie_root_port_id,
            .link_bw_gbs = info.bw_gbs,
        };
    }
};

/// Derive the bucket identity for a peer strictly from probed topology IDs.
/// - Peers sharing a non-zero `pcie_switch_id` share one uplink bucket.
/// - Direct root-port peers (`pcie_switch_id == 0`) group by `pcie_root_port_id` if non-zero.
/// - Unknown topology peers (`0, 0`) receive isolated per-peer buckets.
pub fn deriveBucketKey(peer: PeerTopoDesc) BucketKey {
    if (peer.pcie_switch_id != 0) return .{ .switch_id = peer.pcie_switch_id };
    if (peer.pcie_root_port_id != 0) return .{ .root_port = peer.pcie_root_port_id };
    return .{ .peer_index = peer.peer_id };
}

/// Convert decimal GB/s link bandwidth into integer bytes/sec scaled by
/// `utilization_pct` (1..100). Returns `0` for invalid/non-positive inputs.
pub fn deriveRateBytesPerSec(bw_gbs: f64, utilization_pct: u8) u64 {
    if (!std.math.isFinite(bw_gbs) or bw_gbs <= 0.0 or utilization_pct == 0) return 0;
    const clamped_pct: f64 = @floatFromInt(@min(utilization_pct, @as(u8, 100)));
    const raw = bw_gbs * 1_000_000_000.0 * (clamped_pct / 100.0);
    if (!std.math.isFinite(raw) or raw <= 0.0) return 0;
    const max_f: f64 = @floatFromInt(std.math.maxInt(u64));
    if (raw >= max_f) return std.math.maxInt(u64);
    return @intFromFloat(raw);
}

/// Derive burst capacity from `rate_bytes_per_sec` and `burst_ms`, clamped to `min_burst_bytes`.
pub fn deriveBurstBytes(rate_bytes_per_sec: u64, burst_ms: u64, min_burst_bytes: u64) u64 {
    if (rate_bytes_per_sec == 0) return min_burst_bytes;
    const prod = @as(u128, rate_bytes_per_sec) * @as(u128, burst_ms);
    const scaled = prod / 1000;
    const capped: u64 = if (scaled > std.math.maxInt(u64)) std.math.maxInt(u64) else @intCast(scaled);
    return @max(capped, min_burst_bytes);
}

fn ceilDivU128(num: u128, den: u128) u128 {
    if (num == 0) return 0;
    return ((num - 1) / den) + 1;
}

/// Overflow-safe token bucket operating in integer bytes and nanoseconds.
pub const TokenBucket = struct {
    /// Bytes/sec refill rate (`0` disables pacing — always grants immediately).
    rate_bytes_per_sec: u64 = 0,
    /// Maximum accumulated burst capacity in bytes.
    burst_bytes: u64 = 0,
    /// Currently available tokens in bytes (`<= burst_bytes`).
    tokens_bytes: u64 = 0,
    /// Borrowed debt from an oversized transfer (`nbytes > burst_bytes`).
    deficit_bytes: u64 = 0,
    /// Sub-byte fractional numerator carried across refills (`< NS_PER_SEC`).
    rem_byte_ns: u128 = 0,
    /// Timestamp of last refill in nanoseconds (monotonic).
    last_refill_ns: u64 = 0,
    initialized: bool = false,

    pub fn initFull(rate_bytes_per_sec: u64, burst_bytes: u64, now_ns: u64) TokenBucket {
        return .{
            .rate_bytes_per_sec = rate_bytes_per_sec,
            .burst_bytes = burst_bytes,
            .tokens_bytes = burst_bytes,
            .deficit_bytes = 0,
            .rem_byte_ns = 0,
            .last_refill_ns = now_ns,
            .initialized = true,
        };
    }

    pub fn refill(self: *TokenBucket, now_ns: u64) void {
        if (!self.initialized) {
            self.last_refill_ns = now_ns;
            self.tokens_bytes = self.burst_bytes;
            self.initialized = true;
            return;
        }
        if (self.rate_bytes_per_sec == 0) {
            self.last_refill_ns = now_ns;
            return;
        }
        if (now_ns <= self.last_refill_ns) return;

        const elapsed_ns = now_ns - self.last_refill_ns;
        self.last_refill_ns = now_ns;

        if (self.deficit_bytes == 0 and self.tokens_bytes >= self.burst_bytes) {
            self.rem_byte_ns = 0;
            return;
        }

        const ns_u128: u128 = NS_PER_SEC;
        const inc_prod: u128 = @as(u128, elapsed_ns) * @as(u128, self.rate_bytes_per_sec);
        const total_num: u128 = std.math.add(u128, self.rem_byte_ns, inc_prod) catch {
            // Extreme elapsed * rate product completely pays deficit and fills bucket.
            self.deficit_bytes = 0;
            self.tokens_bytes = self.burst_bytes;
            self.rem_byte_ns = 0;
            return;
        };

        const earned_u128 = total_num / ns_u128;
        self.rem_byte_ns = total_num % ns_u128;

        var earned: u64 = if (earned_u128 > std.math.maxInt(u64))
            std.math.maxInt(u64)
        else
            @intCast(earned_u128);

        if (self.deficit_bytes > 0) {
            const pay = @min(self.deficit_bytes, earned);
            self.deficit_bytes -= pay;
            earned -= pay;
        }

        if (earned > 0) {
            self.tokens_bytes = @min(self.burst_bytes, self.tokens_bytes +| earned);
        }

        if (self.deficit_bytes == 0 and self.tokens_bytes >= self.burst_bytes) {
            self.rem_byte_ns = 0;
        }
    }

    /// Returns `0` if a transfer of `nbytes` can be granted immediately after refill.
    /// Otherwise returns the exact minimum wait time in nanoseconds (clamped to `u64` max).
    pub fn checkWaitNs(self: *const TokenBucket, nbytes: u64) u64 {
        if (self.rate_bytes_per_sec == 0 or nbytes == 0) return 0;
        const effective_need = if (self.burst_bytes > 0) @min(nbytes, self.burst_bytes) else nbytes;
        const token_shortfall: u64 = if (effective_need > self.tokens_bytes)
            effective_need - self.tokens_bytes
        else
            0;
        const missing: u128 = @as(u128, self.deficit_bytes) + @as(u128, token_shortfall);
        if (missing == 0) return 0;

        const ns_u128: u128 = NS_PER_SEC;
        const missing_num: u128 = std.math.mul(u128, missing, ns_u128) catch return std.math.maxInt(u64);
        const rem_needed = missing_num -| self.rem_byte_ns;
        const wait_u128 = ceilDivU128(rem_needed, self.rate_bytes_per_sec);
        return if (wait_u128 > std.math.maxInt(u64)) std.math.maxInt(u64) else @intCast(wait_u128);
    }

    /// Consume tokens for a granted transfer of `nbytes`. Caller must have
    /// verified `checkWaitNs(nbytes) == 0` after `refill`.
    pub fn consume(self: *TokenBucket, nbytes: u64) void {
        if (self.rate_bytes_per_sec == 0 or nbytes == 0) return;
        if (nbytes <= self.tokens_bytes) {
            self.tokens_bytes -= nbytes;
            return;
        }
        // Oversized single transfer (`nbytes > burst_bytes`): drain available tokens
        // and carry the remainder as deficit debt so subsequent transfers pace cleanly.
        const debt = nbytes - self.tokens_bytes;
        self.tokens_bytes = 0;
        self.deficit_bytes +|= debt;
    }
};

pub const WaitReason = enum(u8) {
    insufficient_tokens,
    deferred_to_urgent,
    deferred_to_bulk_fairness,
    coalescing_window,
};

pub const AcquireDecision = union(enum) {
    granted: struct {
        switch_idx: usize,
        lane: SdmaLane,
        direction: Direction,
        charged_bytes: u64,
        remaining_tokens: u64,
    },
    wait: struct {
        switch_idx: usize,
        reason: WaitReason,
        wait_ns: u64,
    },
};

pub const PendingRequest = struct {
    peer_id: u32,
    lane: SdmaLane,
    direction: Direction,
    nbytes: u64,
};

pub const SwitchStats = struct {
    grants_urgent: u64 = 0,
    grants_bulk: u64 = 0,
    grants_h2d: u64 = 0,
    grants_d2h: u64 = 0,
    bytes_urgent: u64 = 0,
    bytes_bulk: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_d2h: u64 = 0,
    waits_tokens: u64 = 0,
    waits_urgent_prio: u64 = 0,
    waits_coalesce: u64 = 0,
    bulk_fairness_grants: u64 = 0,
    coalesced_flushes: u64 = 0,
};

pub const PciePacerConfig = struct {
    /// Utilization factor applied to probed PCIe payload bandwidth (1..100).
    utilization_pct: u8 = DEFAULT_UTILIZATION_PCT,
    /// Burst window in milliseconds used to size each switch bucket when `burst_bytes_override == 0`.
    burst_ms: u64 = DEFAULT_BURST_MS,
    /// Minimum burst capacity per switch bucket (bytes).
    min_burst_bytes: u64 = 256 * 1024,
    /// Optional explicit burst capacity override (`0` = derive from rate and `burst_ms`).
    burst_bytes_override: u64 = 0,
    /// Fallback rate in bytes/sec when a peer reports no usable `link_bw_gbs` (`0` = unpaced).
    default_rate_bytes_per_sec: u64 = 0,
    /// Maximum consecutive urgent grants allowed while the peer lane is waiting
    /// before granting one peer transfer (bounded anti-starvation).
    max_consecutive_urgent: u32 = DEFAULT_MAX_CONSECUTIVE_URGENT,
    /// Shared combined H2D+D2H bucket per switch vs independent H2D/D2H buckets.
    duplex_mode: DuplexMode = .shared,
    /// Initial monotonic timestamp in nanoseconds.
    initial_now_ns: u64 = 0,
    /// Shared workload phase contract matching `vram_arbiter.WorkloadPhase`.
    /// Defaults to `.decode_moe_urgent` to preserve legacy `pcie_pacer` behavior.
    workload_phase: WorkloadPhase = .decode_moe_urgent,
    /// Optional DMA-Latte micro-batch coalescing window in nanoseconds (`0` = disabled).
    coalesce_window_ns: u64 = 0,
    /// Minimum accumulated bytes to flush the coalescing window early (`0` = wait window only).
    coalesce_min_bytes: u64 = 0,
};

/// Generic zero-alloc per-switch PCIe uplink token-bucket pacer.
pub fn PciePacerType(comptime max_switches: usize, comptime max_peers: usize) type {
    comptime {
        if (max_switches == 0) @compileError("PciePacerType requires max_switches >= 1");
        if (max_peers == 0) @compileError("PciePacerType requires max_peers >= 1");
    }

    return struct {
        const Self = @This();

        pub const MAX_SWITCHES = max_switches;
        pub const MAX_PEERS = max_peers;

        pub const Error = error{
            TooManySwitches,
            TooManyPeers,
            UnknownPeer,
        };

        const CoalesceSeenKey = struct {
            peer_id: u32 = 0,
            lane: SdmaLane = .bulk,
            direction: Direction = .h2d,
            nbytes: u64 = 0,
            request_id: u64 = 0,

            fn eql(a: @This(), b: @This()) bool {
                return a.peer_id == b.peer_id and
                    a.lane == b.lane and
                    a.direction == b.direction and
                    a.nbytes == b.nbytes and
                    a.request_id == b.request_id;
            }
        };
        const MAX_COALESCE_TRACKED: usize = 32;
        const MAX_COALESCE_READY: usize = MAX_COALESCE_TRACKED * 2;
        const READY_COALESCE_TTL_MULT: u64 = 4;

        const ReadyCoalesceEntry = struct {
            key: CoalesceSeenKey = .{},
            promoted_at_ns: u64 = 0,
        };

        const SwitchEntry = struct {
            key: BucketKey = .{ .switch_id = 0 },
            buckets: [2]TokenBucket = .{ .{}, .{} },
            base_rate_bytes_per_sec: u64 = 0,
            socket_id: u16 = 0,
            socket_weight_q8: u16 = SOCKET_WEIGHT_Q8_UNIT,
            peer_count: u32 = 0,
            consecutive_urgent: u32 = 0,
            last_balanced_lane: SdmaLane = .prefetch,
            coalesce_start_ns: ?u64 = null,
            coalesce_accum_bytes: u64 = 0,
            coalesce_seen: [MAX_COALESCE_TRACKED]CoalesceSeenKey = @splat(.{}),
            coalesce_seen_len: usize = 0,
            /// Keys promoted from a completed coalescing window so every queued
            /// request releases together instead of re-entering a new window.
            coalesce_ready: [MAX_COALESCE_READY]ReadyCoalesceEntry = @splat(.{}),
            coalesce_ready_len: usize = 0,
            stats: SwitchStats = .{},
        };

        const PeerMapping = struct {
            peer_id: u32 = 0,
            switch_idx: usize = 0,
        };

        cfg: PciePacerConfig = .{},
        switches: [max_switches]SwitchEntry = @splat(.{}),
        switch_count: usize = 0,
        peers: [max_peers]PeerMapping = @splat(.{}),
        peer_count: usize = 0,

        pub fn init(cfg: PciePacerConfig, topo_peers: []const PeerTopoDesc) Error!Self {
            var self = Self{ .cfg = cfg };
            for (topo_peers) |p| {
                try self.registerPeer(p);
            }
            return self;
        }

        pub fn registerPeer(self: *Self, peer: PeerTopoDesc) Error!void {
            // Update existing peer mapping if already present.
            const key = deriveBucketKey(peer);
            const peer_rate = self.resolveRate(peer.link_bw_gbs);

            var sw_idx_opt: ?usize = null;
            for (0..self.switch_count) |si| {
                if (self.switches[si].key.eql(key)) {
                    sw_idx_opt = si;
                    break;
                }
            }

            const sw_idx = sw_idx_opt orelse blk: {
                if (self.switch_count >= max_switches) return error.TooManySwitches;
                const idx = self.switch_count;
                const eff_rate = scaleRateByWeightQ8(peer_rate, peer.uplink_weight_q8);
                const burst = self.resolveBurst(eff_rate);
                self.switches[idx] = .{
                    .key = key,
                    .buckets = .{
                        TokenBucket.initFull(eff_rate, burst, self.cfg.initial_now_ns),
                        TokenBucket.initFull(eff_rate, burst, self.cfg.initial_now_ns),
                    },
                    .base_rate_bytes_per_sec = peer_rate,
                    .socket_id = peer.socket_id,
                    .socket_weight_q8 = std.math.clamp(peer.uplink_weight_q8, SOCKET_WEIGHT_Q8_MIN, SOCKET_WEIGHT_Q8_MAX),
                    .peer_count = 0,
                };
                self.switch_count += 1;
                break :blk idx;
            };

            // Conservative bottleneck: if peers sharing a switch report differing link rates,
            // clamp to the slowest non-zero upstream link rate.
            if (sw_idx_opt != null and peer_rate > 0) {
                const sw = &self.switches[sw_idx];
                if (sw.base_rate_bytes_per_sec == 0 or peer_rate < sw.base_rate_bytes_per_sec) {
                    sw.base_rate_bytes_per_sec = peer_rate;
                    const eff_rate = scaleRateByWeightQ8(peer_rate, sw.socket_weight_q8);
                    const new_burst = self.resolveBurst(eff_rate);
                    for (&sw.buckets) |*b| {
                        b.rate_bytes_per_sec = eff_rate;
                        b.burst_bytes = new_burst;
                        b.tokens_bytes = @min(b.tokens_bytes, new_burst);
                    }
                }
            }

            for (0..self.peer_count) |pi| {
                if (self.peers[pi].peer_id == peer.peer_id) {
                    self.peers[pi].switch_idx = sw_idx;
                    return;
                }
            }
            if (self.peer_count >= max_peers) return error.TooManyPeers;
            self.peers[self.peer_count] = .{
                .peer_id = peer.peer_id,
                .switch_idx = sw_idx,
            };
            self.peer_count += 1;
            self.switches[sw_idx].peer_count += 1;
        }

        fn resolveRate(self: *const Self, link_bw_gbs: f64) u64 {
            const derived = deriveRateBytesPerSec(link_bw_gbs, self.cfg.utilization_pct);
            return if (derived > 0) derived else self.cfg.default_rate_bytes_per_sec;
        }

        fn resolveBurst(self: *const Self, rate_bytes_per_sec: u64) u64 {
            if (self.cfg.burst_bytes_override > 0) return self.cfg.burst_bytes_override;
            return deriveBurstBytes(rate_bytes_per_sec, self.cfg.burst_ms, self.cfg.min_burst_bytes);
        }

        fn dirSlot(self: *const Self, direction: Direction) usize {
            return if (self.cfg.duplex_mode == .per_direction) @backingInt(direction) else 0;
        }

        pub fn findSwitchForPeer(self: *const Self, peer_id: u32) ?usize {
            for (0..self.peer_count) |pi| {
                if (self.peers[pi].peer_id == peer_id) return self.peers[pi].switch_idx;
            }
            return null;
        }

        pub fn switchCount(self: *const Self) usize {
            return self.switch_count;
        }

        pub fn snapshotSwitchStats(self: *const Self, switch_idx: usize) ?SwitchStats {
            if (switch_idx >= self.switch_count) return null;
            return self.switches[switch_idx].stats;
        }

        pub fn snapshotBucket(self: *const Self, switch_idx: usize, direction: Direction) ?TokenBucket {
            if (switch_idx >= self.switch_count) return null;
            return self.switches[switch_idx].buckets[self.dirSlot(direction)];
        }

        pub fn workloadPhase(self: *const Self) WorkloadPhase {
            return self.cfg.workload_phase;
        }

        /// Switches the active `WorkloadPhase` and clears per-switch priority streaks
        /// so stale counters never bias arbitration in the new phase.
        pub fn setWorkloadPhase(self: *Self, phase: WorkloadPhase) void {
            if (self.cfg.workload_phase == phase) return;
            self.cfg.workload_phase = phase;
            for (0..self.switch_count) |si| {
                self.switches[si].consecutive_urgent = 0;
            }
        }

        /// AdaOffload per-socket uplink bandwidth scaling: applies `weight_q8`
        /// (`256 == 1.0x`) to every switch attached to `socket_id`. Returns the
        /// number of switches updated. Prefer `setSocketWeightAt` when a live
        /// monotonic timestamp is available so elapsed idle time accrues at the old rate.
        pub fn setSocketWeight(self: *Self, socket_id: u16, weight_q8: u16) usize {
            return self.setSocketWeightInternal(socket_id, weight_q8, null);
        }

        /// Timestamped AdaOffload socket weight update: refills each matching
        /// bucket at its previous rate up to `now_ns` before installing the new
        /// scaled rate, preventing retroactive rate changes over elapsed time.
        pub fn setSocketWeightAt(self: *Self, socket_id: u16, weight_q8: u16, now_ns: u64) usize {
            return self.setSocketWeightInternal(socket_id, weight_q8, now_ns);
        }

        fn setSocketWeightInternal(self: *Self, socket_id: u16, weight_q8: u16, now_ns_opt: ?u64) usize {
            const clamped = std.math.clamp(weight_q8, SOCKET_WEIGHT_Q8_MIN, SOCKET_WEIGHT_Q8_MAX);
            var updated: usize = 0;
            for (0..self.switch_count) |si| {
                const sw = &self.switches[si];
                if (sw.socket_id != socket_id) continue;
                sw.socket_weight_q8 = clamped;
                const eff_rate = scaleRateByWeightQ8(sw.base_rate_bytes_per_sec, clamped);
                const new_burst = self.resolveBurst(eff_rate);
                for (&sw.buckets) |*b| {
                    if (now_ns_opt) |now_ns| b.refill(now_ns);
                    b.rate_bytes_per_sec = eff_rate;
                    b.burst_bytes = new_burst;
                    b.tokens_bytes = @min(b.tokens_bytes, new_burst);
                }
                updated += 1;
            }
            return updated;
        }

        pub fn effectiveRateForSwitch(self: *const Self, switch_idx: usize) ?u64 {
            if (switch_idx >= self.switch_count) return null;
            return self.switches[switch_idx].buckets[0].rate_bytes_per_sec;
        }

        fn isUrgent(self: *const Self, lane: SdmaLane) bool {
            const u = self.cfg.workload_phase.urgentLane() orelse return lane == .prefetch;
            return lane == u;
        }

        fn findReadyCoalesceKey(sw: *const SwitchEntry, key: CoalesceSeenKey) ?usize {
            for (sw.coalesce_ready[0..sw.coalesce_ready_len], 0..) |entry, i| {
                if (entry.key.eql(key)) return i;
            }
            return null;
        }

        fn addReadyCoalesceKey(sw: *SwitchEntry, key: CoalesceSeenKey, promoted_at_ns: u64) void {
            if (findReadyCoalesceKey(sw, key)) |idx| {
                sw.coalesce_ready[idx].promoted_at_ns = promoted_at_ns;
                return;
            }
            if (sw.coalesce_ready_len < MAX_COALESCE_READY) {
                sw.coalesce_ready[sw.coalesce_ready_len] = .{
                    .key = key,
                    .promoted_at_ns = promoted_at_ns,
                };
                sw.coalesce_ready_len += 1;
            }
        }

        fn consumeReadyCoalesceKey(sw: *SwitchEntry, key: CoalesceSeenKey) void {
            const idx = findReadyCoalesceKey(sw, key) orelse return;
            sw.coalesce_ready_len -= 1;
            if (idx < sw.coalesce_ready_len) {
                sw.coalesce_ready[idx] = sw.coalesce_ready[sw.coalesce_ready_len];
            }
        }

        fn pruneExpiredReadyKeys(sw: *SwitchEntry, now_ns: u64, ttl_ns: u64) void {
            if (ttl_ns == 0) return;
            var i: usize = 0;
            while (i < sw.coalesce_ready_len) {
                const entry = sw.coalesce_ready[i];
                if (now_ns >= entry.promoted_at_ns and (now_ns - entry.promoted_at_ns) >= ttl_ns) {
                    sw.coalesce_ready_len -= 1;
                    if (i < sw.coalesce_ready_len) {
                        sw.coalesce_ready[i] = sw.coalesce_ready[sw.coalesce_ready_len];
                    }
                } else {
                    i += 1;
                }
            }
        }

        fn removeSeenCoalesceKey(sw: *SwitchEntry, key: CoalesceSeenKey) void {
            var i: usize = 0;
            while (i < sw.coalesce_seen_len) : (i += 1) {
                if (sw.coalesce_seen[i].eql(key)) {
                    sw.coalesce_seen_len -= 1;
                    if (i < sw.coalesce_seen_len) {
                        sw.coalesce_seen[i] = sw.coalesce_seen[sw.coalesce_seen_len];
                    }
                    if (sw.coalesce_seen_len == 0) {
                        sw.coalesce_start_ns = null;
                        sw.coalesce_accum_bytes = 0;
                    } else {
                        sw.coalesce_accum_bytes -|= key.nbytes;
                    }
                    return;
                }
            }
        }

        /// Cooperatively removes an abandoned/cancelled transfer from both the
        /// promoted ready set and the active collecting coalescing window.
        pub fn cancelCoalescedTransfer(
            self: *Self,
            peer_id: u32,
            lane: SdmaLane,
            direction: Direction,
            nbytes: u64,
        ) void {
            self.cancelCoalescedTransferWithId(peer_id, lane, direction, nbytes, 0);
        }

        /// Same as `cancelCoalescedTransfer` for callers using explicit `request_id`.
        pub fn cancelCoalescedTransferWithId(
            self: *Self,
            peer_id: u32,
            lane: SdmaLane,
            direction: Direction,
            nbytes: u64,
            request_id: u64,
        ) void {
            const sw_idx = self.findSwitchForPeer(peer_id) orelse return;
            const sw = &self.switches[sw_idx];
            const key = CoalesceSeenKey{
                .peer_id = peer_id,
                .lane = lane,
                .direction = direction,
                .nbytes = nbytes,
                .request_id = request_id,
            };
            consumeReadyCoalesceKey(sw, key);
            removeSeenCoalesceKey(sw, key);
        }

        fn readyNeededForSeen(sw: *const SwitchEntry) usize {
            var need: usize = 0;
            for (sw.coalesce_seen[0..sw.coalesce_seen_len]) |queued_key| {
                if (findReadyCoalesceKey(sw, queued_key) == null) need += 1;
            }
            return need;
        }

        /// Atomically promotes all collecting `coalesce_seen` keys into `coalesce_ready`.
        /// Returns `false` (applying backpressure without dropping any keys) when
        /// `coalesce_ready` lacks capacity for the batch. Empty windows clear state
        /// without incrementing `coalesced_flushes`.
        fn tryFlushCoalesceWindow(sw: *SwitchEntry, now_ns: u64) bool {
            if (sw.coalesce_seen_len == 0) {
                sw.coalesce_start_ns = null;
                sw.coalesce_accum_bytes = 0;
                return true;
            }
            const need = readyNeededForSeen(sw);
            if (sw.coalesce_ready_len + need > MAX_COALESCE_READY) return false;
            for (sw.coalesce_seen[0..sw.coalesce_seen_len]) |queued_key| {
                addReadyCoalesceKey(sw, queued_key, now_ns);
            }
            sw.coalesce_start_ns = null;
            sw.coalesce_accum_bytes = 0;
            sw.coalesce_seen_len = 0;
            sw.stats.coalesced_flushes +|= 1;
            return true;
        }

        fn seenCoalesceKey(sw: *const SwitchEntry, key: CoalesceSeenKey) bool {
            for (sw.coalesce_seen[0..sw.coalesce_seen_len]) |existing| {
                if (existing.eql(key)) return true;
            }
            return false;
        }

        fn trackCoalesceKey(sw: *SwitchEntry, key: CoalesceSeenKey) bool {
            if (seenCoalesceKey(sw, key)) return false;
            if (sw.coalesce_seen_len < MAX_COALESCE_TRACKED) {
                sw.coalesce_seen[sw.coalesce_seen_len] = key;
                sw.coalesce_seen_len += 1;
                return true;
            }
            // Table is full: do not count untracked keys so polling retries cannot inflate accumulated bytes.
            return false;
        }

        fn checkCoalesceWindow(self: *const Self, sw: *SwitchEntry, req_key: CoalesceSeenKey, now_ns: u64) u64 {
            if (self.cfg.coalesce_window_ns == 0) return 0;
            const ready_ttl_ns = self.cfg.coalesce_window_ns *| READY_COALESCE_TTL_MULT;
            pruneExpiredReadyKeys(sw, now_ns, ready_ttl_ns);
            // Requests promoted from a completed window bypass re-coalescing until granted or expired.
            if (findReadyCoalesceKey(sw, req_key) != null) return 0;
            const min_bytes = self.cfg.coalesce_min_bytes;
            if (min_bytes > 0 and req_key.nbytes >= min_bytes) {
                if (tryFlushCoalesceWindow(sw, now_ns)) return 0;
                const el: u64 = if (sw.coalesce_start_ns) |st| (if (now_ns > st) now_ns - st else 0) else 0;
                return @max(@as(u64, 1), self.cfg.coalesce_window_ns -| el);
            }
            const t0 = sw.coalesce_start_ns orelse {
                sw.coalesce_start_ns = now_ns;
                sw.coalesce_seen_len = 0;
                _ = trackCoalesceKey(sw, req_key);
                sw.coalesce_accum_bytes = req_key.nbytes;
                return self.cfg.coalesce_window_ns;
            };
            const is_new = trackCoalesceKey(sw, req_key);
            if (is_new) {
                sw.coalesce_accum_bytes +|= req_key.nbytes;
            }
            const elapsed: u64 = if (now_ns > t0) now_ns - t0 else 0;
            const hit_bytes = min_bytes > 0 and sw.coalesce_accum_bytes >= min_bytes;
            if (hit_bytes or elapsed >= self.cfg.coalesce_window_ns) {
                if (tryFlushCoalesceWindow(sw, now_ns)) return 0;
                // Ready set is full: keep both ready and collecting sets intact until drained or TTL expires.
                return @max(@as(u64, 1), self.cfg.coalesce_window_ns -| elapsed);
            }
            return self.cfg.coalesce_window_ns - elapsed;
        }

        fn recordGrant(self: *const Self, sw: *SwitchEntry, lane: SdmaLane, direction: Direction, nbytes: u64, fairness_grant: bool) void {
            if (self.isUrgent(lane)) {
                sw.stats.grants_urgent +|= 1;
                sw.stats.bytes_urgent +|= nbytes;
            } else {
                sw.stats.grants_bulk +|= 1;
                sw.stats.bytes_bulk +|= nbytes;
                if (fairness_grant) sw.stats.bulk_fairness_grants +|= 1;
            }
            switch (direction) {
                .h2d => {
                    sw.stats.grants_h2d +|= 1;
                    sw.stats.bytes_h2d +|= nbytes;
                },
                .d2h => {
                    sw.stats.grants_d2h +|= 1;
                    sw.stats.bytes_d2h +|= nbytes;
                },
            }
        }

        /// Attempt to acquire uplink budget for one transfer on `peer_id`'s switch.
        ///
        /// Pass `other_lane_waiting = true` when the opposite lane also has a
        /// transfer queued on the same switch so phase priority + anti-starvation apply:
        ///   - In `.decode_moe_urgent` / `.decode_kv_urgent`, the phase's urgent lane
        ///     takes precedence while `consecutive_urgent < max_consecutive_urgent`.
        ///   - In `.prefill_balanced`, `.bulk` and `.prefetch` strictly alternate when
        ///     both are waiting.
        pub fn tryAcquire(
            self: *Self,
            peer_id: u32,
            lane: SdmaLane,
            direction: Direction,
            nbytes: u64,
            now_ns: u64,
            other_lane_waiting: bool,
        ) Error!AcquireDecision {
            return self.tryAcquireWithId(peer_id, lane, direction, nbytes, now_ns, other_lane_waiting, 0);
        }

        /// Identical to `tryAcquire` but accepts an explicit `request_id` so two
        /// distinct equal-sized transfers from the same peer count separately in
        /// the coalescing window while retries of the same ID count only once.
        pub fn tryAcquireWithId(
            self: *Self,
            peer_id: u32,
            lane: SdmaLane,
            direction: Direction,
            nbytes: u64,
            now_ns: u64,
            other_lane_waiting: bool,
            request_id: u64,
        ) Error!AcquireDecision {
            const sw_idx = self.findSwitchForPeer(peer_id) orelse return error.UnknownPeer;
            const sw = &self.switches[sw_idx];
            const b_idx = self.dirSlot(direction);
            const bucket = &sw.buckets[b_idx];

            bucket.refill(now_ns);

            const balanced = self.cfg.workload_phase == .prefill_balanced;
            const urgent = self.isUrgent(lane);
            const max_u = self.cfg.max_consecutive_urgent;

            if (balanced) {
                if (other_lane_waiting and sw.last_balanced_lane == lane) {
                    return .{ .wait = .{
                        .switch_idx = sw_idx,
                        .reason = if (lane == .bulk) .deferred_to_urgent else .deferred_to_bulk_fairness,
                        .wait_ns = 0,
                    } };
                }
            } else {
                if (!urgent and other_lane_waiting and sw.consecutive_urgent < max_u) {
                    sw.stats.waits_urgent_prio +|= 1;
                    return .{ .wait = .{
                        .switch_idx = sw_idx,
                        .reason = .deferred_to_urgent,
                        .wait_ns = 0,
                    } };
                }

                if (urgent and other_lane_waiting and max_u > 0 and sw.consecutive_urgent >= max_u) {
                    return .{ .wait = .{
                        .switch_idx = sw_idx,
                        .reason = .deferred_to_bulk_fairness,
                        .wait_ns = 0,
                    } };
                }
            }

            var coal_key_opt: ?CoalesceSeenKey = null;
            if (urgent and self.cfg.coalesce_window_ns > 0) {
                const req_key = CoalesceSeenKey{
                    .peer_id = peer_id,
                    .lane = lane,
                    .direction = direction,
                    .nbytes = nbytes,
                    .request_id = request_id,
                };
                coal_key_opt = req_key;
                const coal_wait = self.checkCoalesceWindow(sw, req_key, now_ns);
                if (coal_wait > 0) {
                    sw.stats.waits_coalesce +|= 1;
                    return .{ .wait = .{
                        .switch_idx = sw_idx,
                        .reason = .coalescing_window,
                        .wait_ns = coal_wait,
                    } };
                }
            }

            const wait_ns = bucket.checkWaitNs(nbytes);
            if (wait_ns > 0) {
                sw.stats.waits_tokens +|= 1;
                return .{ .wait = .{
                    .switch_idx = sw_idx,
                    .reason = .insufficient_tokens,
                    .wait_ns = wait_ns,
                } };
            }

            if (coal_key_opt) |ck| {
                consumeReadyCoalesceKey(sw, ck);
            }
            bucket.consume(nbytes);

            var fairness_grant = false;
            if (balanced) {
                sw.last_balanced_lane = lane;
                sw.consecutive_urgent = 0;
            } else if (urgent) {
                if (other_lane_waiting) {
                    sw.consecutive_urgent +|= 1;
                } else {
                    sw.consecutive_urgent = 0;
                }
            } else {
                fairness_grant = sw.consecutive_urgent >= max_u and max_u > 0;
                sw.consecutive_urgent = 0;
            }

            self.recordGrant(sw, lane, direction, nbytes, fairness_grant);

            return .{ .granted = .{
                .switch_idx = sw_idx,
                .lane = lane,
                .direction = direction,
                .charged_bytes = nbytes,
                .remaining_tokens = bucket.tokens_bytes,
            } };
        }

        /// Select and grant the next eligible request on `switch_idx` from a batch
        /// of pending requests. Honors `cfg.workload_phase` strictly, prevents
        /// head-of-line inversion, enforces bounded anti-starvation, and never
        /// touches other switches.
        pub fn pickNextGrant(
            self: *Self,
            switch_idx: usize,
            requests: []const PendingRequest,
            now_ns: u64,
        ) ?usize {
            if (switch_idx >= self.switch_count or requests.len == 0) return null;
            const sw = &self.switches[switch_idx];

            // Refill relevant buckets once.
            sw.buckets[0].refill(now_ns);
            if (self.cfg.duplex_mode == .per_direction) {
                sw.buckets[1].refill(now_ns);
            }

            if (self.cfg.workload_phase == .prefill_balanced) {
                var first_bulk_ready: ?usize = null;
                var first_pref_ready: ?usize = null;
                for (requests, 0..) |req, idx| {
                    const req_sw = self.findSwitchForPeer(req.peer_id) orelse continue;
                    if (req_sw != switch_idx) continue;
                    const bucket = &sw.buckets[self.dirSlot(req.direction)];
                    const token_ready = bucket.checkWaitNs(req.nbytes) == 0;
                    var coal_ready = true;
                    if (self.isUrgent(req.lane) and self.cfg.coalesce_window_ns > 0) {
                        const req_key = CoalesceSeenKey{
                            .peer_id = req.peer_id,
                            .lane = req.lane,
                            .direction = req.direction,
                            .nbytes = req.nbytes,
                            .request_id = @as(u64, idx) + 1,
                        };
                        if (self.checkCoalesceWindow(sw, req_key, now_ns) > 0) {
                            coal_ready = false;
                            sw.stats.waits_coalesce +|= 1;
                        }
                    }
                    if (!token_ready or !coal_ready) continue;
                    if (req.lane == .bulk) {
                        if (first_bulk_ready == null) first_bulk_ready = idx;
                    } else {
                        if (first_pref_ready == null) first_pref_ready = idx;
                    }
                }
                const prefer_bulk = sw.last_balanced_lane == .prefetch;
                const chosen = if (prefer_bulk)
                    first_bulk_ready orelse first_pref_ready
                else
                    first_pref_ready orelse first_bulk_ready;
                const ci = chosen orelse {
                    sw.stats.waits_tokens +|= 1;
                    return null;
                };
                const req = requests[ci];
                if (self.isUrgent(req.lane) and self.cfg.coalesce_window_ns > 0) {
                    consumeReadyCoalesceKey(sw, .{
                        .peer_id = req.peer_id,
                        .lane = req.lane,
                        .direction = req.direction,
                        .nbytes = req.nbytes,
                        .request_id = @as(u64, ci) + 1,
                    });
                }
                sw.buckets[self.dirSlot(req.direction)].consume(req.nbytes);
                sw.last_balanced_lane = req.lane;
                sw.consecutive_urgent = 0;
                self.recordGrant(sw, req.lane, req.direction, req.nbytes, false);
                return ci;
            }

            var first_urgent_any: ?usize = null;
            var first_urgent_ready: ?usize = null;
            var first_bulk_ready: ?usize = null;
            var any_bulk_waiting = false;

            for (requests, 0..) |req, idx| {
                const req_sw = self.findSwitchForPeer(req.peer_id) orelse continue;
                if (req_sw != switch_idx) continue;

                const bucket = &sw.buckets[self.dirSlot(req.direction)];
                const ready = bucket.checkWaitNs(req.nbytes) == 0;

                if (self.isUrgent(req.lane)) {
                    if (first_urgent_any == null) first_urgent_any = idx;
                    var coal_ready = true;
                    if (self.cfg.coalesce_window_ns > 0) {
                        const req_key = CoalesceSeenKey{
                            .peer_id = req.peer_id,
                            .lane = req.lane,
                            .direction = req.direction,
                            .nbytes = req.nbytes,
                            .request_id = @as(u64, idx) + 1,
                        };
                        if (self.checkCoalesceWindow(sw, req_key, now_ns) > 0) {
                            coal_ready = false;
                            sw.stats.waits_coalesce +|= 1;
                        }
                    }
                    if (ready and coal_ready and first_urgent_ready == null) first_urgent_ready = idx;
                } else {
                    any_bulk_waiting = true;
                    if (ready and first_bulk_ready == null) first_bulk_ready = idx;
                }
            }

            const has_urgent = first_urgent_any != null;
            const max_u = self.cfg.max_consecutive_urgent;
            const force_bulk = has_urgent and any_bulk_waiting and max_u > 0 and sw.consecutive_urgent >= max_u;

            var chosen_opt: ?usize = null;
            var fairness_grant = false;

            if (force_bulk) {
                if (first_bulk_ready) |bi| {
                    chosen_opt = bi;
                    fairness_grant = true;
                } else if (first_urgent_ready) |ui| {
                    _ = ui;
                    sw.stats.waits_tokens +|= 1;
                    return null;
                }
            } else if (first_urgent_ready) |ui| {
                chosen_opt = ui;
            } else if (has_urgent) {
                if (any_bulk_waiting) sw.stats.waits_urgent_prio +|= 1;
                return null;
            } else if (first_bulk_ready) |bi| {
                chosen_opt = bi;
            }

            const chosen = chosen_opt orelse {
                if (has_urgent or any_bulk_waiting) sw.stats.waits_tokens +|= 1;
                return null;
            };

            const req = requests[chosen];
            if (self.isUrgent(req.lane) and self.cfg.coalesce_window_ns > 0) {
                consumeReadyCoalesceKey(sw, .{
                    .peer_id = req.peer_id,
                    .lane = req.lane,
                    .direction = req.direction,
                    .nbytes = req.nbytes,
                    .request_id = @as(u64, chosen) + 1,
                });
            }
            const bucket = &sw.buckets[self.dirSlot(req.direction)];
            bucket.consume(req.nbytes);

            if (self.isUrgent(req.lane)) {
                if (any_bulk_waiting) {
                    sw.consecutive_urgent +|= 1;
                } else {
                    sw.consecutive_urgent = 0;
                }
            } else {
                sw.consecutive_urgent = 0;
            }

            self.recordGrant(sw, req.lane, req.direction, req.nbytes, fairness_grant);
            return chosen;
        }
    };
}

pub const PciePacer = PciePacerType(DEFAULT_MAX_SWITCHES, DEFAULT_MAX_PEERS);

// ---------------------------------------------------------------------------
// Tests — S4 per-pcie_switch_id token-bucket pacer
// ---------------------------------------------------------------------------

test "PciePacer shares bucket among 4 peers on same switch and isolates second switch" {
    const sw_a: u64 = 0xA001;
    const sw_b: u64 = 0xB002;
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = sw_a, .link_bw_gbs = 20.0 },
        .{ .peer_id = 1, .pcie_switch_id = sw_a, .link_bw_gbs = 20.0 },
        .{ .peer_id = 2, .pcie_switch_id = sw_a, .link_bw_gbs = 20.0 },
        .{ .peer_id = 3, .pcie_switch_id = sw_a, .link_bw_gbs = 20.0 },
        .{ .peer_id = 4, .pcie_switch_id = sw_b, .link_bw_gbs = 20.0 },
        .{ .peer_id = 5, .pcie_switch_id = sw_b, .link_bw_gbs = 20.0 },
        .{ .peer_id = 6, .pcie_switch_id = sw_b, .link_bw_gbs = 20.0 },
        .{ .peer_id = 7, .pcie_switch_id = sw_b, .link_bw_gbs = 20.0 },
    };

    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 1024 * 1024, // 1 MiB burst per switch
        .initial_now_ns = 1000,
    }, &peers);

    try std.testing.expectEqual(@as(usize, 2), pacer.switchCount());
    const idx_a = pacer.findSwitchForPeer(0).?;
    const idx_b = pacer.findSwitchForPeer(4).?;
    try std.testing.expect(idx_a != idx_b);
    for (1..4) |pid| try std.testing.expectEqual(idx_a, pacer.findSwitchForPeer(@intCast(pid)).?);
    for (5..8) |pid| try std.testing.expectEqual(idx_b, pacer.findSwitchForPeer(@intCast(pid)).?);

    // Peers 0..3 drain switch A's 1 MiB burst in four 256 KiB grants.
    for (0..4) |pid| {
        const d = try pacer.tryAcquire(@intCast(pid), .prefetch, .h2d, 256 * 1024, 1000, false);
        try std.testing.expect(d == .granted);
    }

    // Next request on switch A must wait for token refill.
    const blocked = try pacer.tryAcquire(2, .prefetch, .h2d, 256 * 1024, 1000, false);
    try std.testing.expect(blocked == .wait);
    try std.testing.expectEqual(WaitReason.insufficient_tokens, blocked.wait.reason);
    try std.testing.expect(blocked.wait.wait_ns > 0);

    // Advancing clock by the exact returned wait_ns guarantees an immediate grant.
    const exact_grant = try pacer.tryAcquire(2, .prefetch, .h2d, 256 * 1024, 1000 + blocked.wait.wait_ns, false);
    try std.testing.expect(exact_grant == .granted);

    // Switch B remained completely unthrottled throughout switch A's saturation.
    const sw_b_grant = try pacer.tryAcquire(7, .bulk, .d2h, 512 * 1024, 1000, false);
    try std.testing.expect(sw_b_grant == .granted);
    try std.testing.expectEqual(@as(u64, 512 * 1024), sw_b_grant.granted.remaining_tokens);
}

test "PciePacer isolates direct-attached peers with switch_id == 0" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0, .pcie_root_port_id = 0x1111, .link_bw_gbs = 10.0 },
        .{ .peer_id = 1, .pcie_switch_id = 0, .pcie_root_port_id = 0x2222, .link_bw_gbs = 10.0 },
        .{ .peer_id = 2, .pcie_switch_id = 0, .pcie_root_port_id = 0, .link_bw_gbs = 10.0 },
        .{ .peer_id = 3, .pcie_switch_id = 0, .pcie_root_port_id = 0, .link_bw_gbs = 10.0 },
    };
    var pacer = try PciePacer.init(.{
        .burst_bytes_override = 64 * 1024,
        .initial_now_ns = 0,
    }, &peers);

    try std.testing.expectEqual(@as(usize, 4), pacer.switchCount());
    // All four peers map to distinct buckets.
    for (0..4) |i| {
        for ((i + 1)..4) |j| {
            try std.testing.expect(pacer.findSwitchForPeer(@intCast(i)).? != pacer.findSwitchForPeer(@intCast(j)).?);
        }
    }
}

test "PciePacer prioritizes urgent prefetch over bulk and bounds bulk starvation" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xC001, .link_bw_gbs = 20.0 },
        .{ .peer_id = 1, .pcie_switch_id = 0xC001, .link_bw_gbs = 20.0 },
    };
    var pacer = try PciePacer.init(.{
        .max_consecutive_urgent = 3,
        .burst_bytes_override = 1024 * 1024,
        .initial_now_ns = 0,
    }, &peers);

    // Direct API: bulk yields while urgent is waiting and streak < 3.
    const d_bulk_defer = try pacer.tryAcquire(1, .bulk, .h2d, 4096, 0, true);
    try std.testing.expect(d_bulk_defer == .wait);
    try std.testing.expectEqual(WaitReason.deferred_to_urgent, d_bulk_defer.wait.reason);

    // Three urgent grants succeed while bulk is waiting.
    for (0..3) |_| {
        const d_u = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, 0, true);
        try std.testing.expect(d_u == .granted);
    }

    // Fourth urgent attempt must yield to bulk fairness.
    const d_u_defer = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, 0, true);
    try std.testing.expect(d_u_defer == .wait);
    try std.testing.expectEqual(WaitReason.deferred_to_bulk_fairness, d_u_defer.wait.reason);

    // Bulk grant succeeds and resets the streak so urgent resumes precedence.
    const d_b = try pacer.tryAcquire(1, .bulk, .h2d, 4096, 0, true);
    try std.testing.expect(d_b == .granted);

    const d_u_next = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, 0, true);
    try std.testing.expect(d_u_next == .granted);

    const st = pacer.snapshotSwitchStats(0).?;
    try std.testing.expectEqual(@as(u64, 4), st.grants_urgent);
    try std.testing.expectEqual(@as(u64, 1), st.grants_bulk);
    try std.testing.expectEqual(@as(u64, 1), st.bulk_fairness_grants);
    try std.testing.expectEqual(@as(u64, 1), st.waits_urgent_prio);
}

test "PciePacer pickNextGrant prevents head-of-line inversion and honors anti-starvation" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xD001, .link_bw_gbs = 10.0 },
        .{ .peer_id = 1, .pcie_switch_id = 0xD001, .link_bw_gbs = 10.0 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .max_consecutive_urgent = 2,
        .burst_bytes_override = 16 * 1024,
        .initial_now_ns = 0,
    }, &peers);

    // Drain 12 KiB so only 4 KiB remains.
    try std.testing.expect((try pacer.tryAcquire(0, .prefetch, .h2d, 12 * 1024, 0, false)) == .granted);

    // Urgent needs 8 KiB (not ready); bulk needs 2 KiB (fits).
    // Small bulk must NOT steal tokens ahead of waiting urgent request.
    const batch_hol = [_]PendingRequest{
        .{ .peer_id = 1, .lane = .bulk, .direction = .h2d, .nbytes = 2 * 1024 },
        .{ .peer_id = 0, .lane = .prefetch, .direction = .h2d, .nbytes = 8 * 1024 },
    };
    try std.testing.expectEqual(@as(?usize, null), pacer.pickNextGrant(0, &batch_hol, 0));

    // Advance time so bucket refills completely; urgent wins twice, then bulk wins once.
    const batch = [_]PendingRequest{
        .{ .peer_id = 1, .lane = .bulk, .direction = .d2h, .nbytes = 4 * 1024 },
        .{ .peer_id = 0, .lane = .prefetch, .direction = .h2d, .nbytes = 4 * 1024 },
    };
    const t_full: u64 = 10_000_000; // 10 ms at 10 GB/s refills bucket to 16 KiB
    try std.testing.expectEqual(@as(?usize, 1), pacer.pickNextGrant(0, &batch, t_full));
    try std.testing.expectEqual(@as(?usize, 1), pacer.pickNextGrant(0, &batch, t_full));
    try std.testing.expectEqual(@as(?usize, 0), pacer.pickNextGrant(0, &batch, t_full));
}

test "TokenBucket handles fractional refill, monotonic clock, oversized requests, and overflow" {
    // 100 bytes/sec -> 1 byte per 10 ms. Calling every 5 ms must accumulate without truncation loss.
    var tb = TokenBucket.initFull(100, 10, 0);
    tb.consume(10);
    try std.testing.expectEqual(@as(u64, 0), tb.tokens_bytes);

    tb.refill(5_000_000);
    try std.testing.expectEqual(@as(u64, 0), tb.tokens_bytes);
    tb.refill(10_000_000);
    try std.testing.expectEqual(@as(u64, 1), tb.tokens_bytes);

    // Backwards timestamp must not corrupt or underflow tokens.
    tb.refill(2_000_000);
    try std.testing.expectEqual(@as(u64, 1), tb.tokens_bytes);

    // Refill to full, then submit an oversized transfer (25 > burst 10) -> deficit 15.
    tb.refill(200_000_000);
    try std.testing.expectEqual(@as(u64, 10), tb.tokens_bytes);
    try std.testing.expectEqual(@as(u64, 0), tb.checkWaitNs(25));
    tb.consume(25);
    try std.testing.expectEqual(@as(u64, 0), tb.tokens_bytes);
    try std.testing.expectEqual(@as(u64, 15), tb.deficit_bytes);
    // Must wait 150 ms to repay deficit + 10 ms for next 1-byte transfer = 160 ms.
    try std.testing.expectEqual(@as(u64, 160_000_000), tb.checkWaitNs(1));

    // Extreme elapsed * rate overflow must cleanly saturate to full burst without panic.
    var tb_big = TokenBucket.initFull(std.math.maxInt(u64), 4096, 0);
    tb_big.consume(4096);
    tb_big.refill(std.math.maxInt(u64));
    try std.testing.expectEqual(@as(u64, 4096), tb_big.tokens_bytes);
    try std.testing.expectEqual(@as(u64, 0), tb_big.deficit_bytes);

    // deriveRateBytesPerSec integrates cleanly with tp_policy.linkBandwidthGbs.
    const gen4_x16 = tp_policy.linkBandwidthGbs(16.0, 16);
    const rate_90 = deriveRateBytesPerSec(gen4_x16, 90);
    try std.testing.expect(rate_90 > 20_000_000_000 and rate_90 < 35_000_000_000);
    try std.testing.expectEqual(@as(u64, 0), deriveRateBytesPerSec(0.0, 90));
    try std.testing.expectEqual(@as(u64, 0), deriveRateBytesPerSec(std.math.nan(f64), 90));
}

test "PciePacer per_direction duplex mode paces H2D and D2H independently" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xE001, .link_bw_gbs = 10.0 },
    };
    var pacer = try PciePacer.init(.{
        .duplex_mode = .per_direction,
        .burst_bytes_override = 64 * 1024,
        .initial_now_ns = 0,
    }, &peers);

    // Drain H2D completely.
    try std.testing.expect((try pacer.tryAcquire(0, .prefetch, .h2d, 64 * 1024, 0, false)) == .granted);
    try std.testing.expect((try pacer.tryAcquire(0, .prefetch, .h2d, 1024, 0, false)) == .wait);

    // D2H bucket remains full and unaffected.
    const d2h = try pacer.tryAcquire(0, .bulk, .d2h, 64 * 1024, 0, false);
    try std.testing.expect(d2h == .granted);

    const st = pacer.snapshotSwitchStats(0).?;
    try std.testing.expectEqual(@as(u64, 64 * 1024), st.bytes_h2d);
    try std.testing.expectEqual(@as(u64, 64 * 1024), st.bytes_d2h);
}

test "PciePacer WorkloadPhase resolves bulk vs prefetch priority inversion and balances prefill" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xF001, .link_bw_gbs = 20.0 },
        .{ .peer_id = 1, .pcie_switch_id = 0xF001, .link_bw_gbs = 20.0 },
    };
    const batch = [_]PendingRequest{
        .{ .peer_id = 0, .lane = .prefetch, .direction = .h2d, .nbytes = 4096 },
        .{ .peer_id = 1, .lane = .bulk, .direction = .d2h, .nbytes = 4096 },
    };

    // decode_kv_urgent: .bulk wins (matching vram_arbiter default!).
    var pacer = try PciePacer.init(.{
        .workload_phase = .decode_kv_urgent,
        .max_consecutive_urgent = 2,
        .burst_bytes_override = 1024 * 1024,
        .initial_now_ns = 0,
    }, &peers);
    try std.testing.expectEqual(@as(?SdmaLane, .bulk), pacer.workloadPhase().urgentLane());
    try std.testing.expectEqual(@as(?usize, 1), pacer.pickNextGrant(0, &batch, 0));
    try std.testing.expectEqual(@as(?usize, 1), pacer.pickNextGrant(0, &batch, 0));
    try std.testing.expectEqual(@as(?usize, 0), pacer.pickNextGrant(0, &batch, 0));

    // decode_moe_urgent: .prefetch wins.
    pacer.setWorkloadPhase(.decode_moe_urgent);
    try std.testing.expectEqual(@as(?SdmaLane, .prefetch), pacer.workloadPhase().urgentLane());
    try std.testing.expectEqual(@as(?usize, 0), pacer.pickNextGrant(0, &batch, 0));

    // prefill_balanced: strictly alternates .bulk and .prefetch.
    pacer.setWorkloadPhase(.prefill_balanced);
    try std.testing.expect(pacer.workloadPhase().urgentLane() == null);
    try std.testing.expectEqual(@as(?usize, 1), pacer.pickNextGrant(0, &batch, 0));
    try std.testing.expectEqual(@as(?usize, 0), pacer.pickNextGrant(0, &batch, 0));
    try std.testing.expectEqual(@as(?usize, 1), pacer.pickNextGrant(0, &batch, 0));
    try std.testing.expectEqual(@as(?usize, 0), pacer.pickNextGrant(0, &batch, 0));
}

test "PciePacer AdaOffload socket weight scaling and DMA-Latte coalescing window" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xAA01, .link_bw_gbs = 20.0, .socket_id = 0 },
        .{ .peer_id = 1, .pcie_switch_id = 0xBB02, .link_bw_gbs = 20.0, .socket_id = 1 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 1024 * 1024,
        .coalesce_window_ns = 50_000,
        .coalesce_min_bytes = 16 * 1024,
        .initial_now_ns = 0,
    }, &peers);

    const base_r0 = pacer.effectiveRateForSwitch(0).?;
    const base_r1 = pacer.effectiveRateForSwitch(1).?;
    try std.testing.expectEqual(base_r0, base_r1);
    try std.testing.expectEqual(@as(usize, 1), pacer.setSocketWeight(0, 128)); // 0.5x on socket 0
    try std.testing.expectEqual(base_r0 / 2, pacer.effectiveRateForSwitch(0).?);
    try std.testing.expectEqual(base_r1, pacer.effectiveRateForSwitch(1).?);

    // Small urgent transfer waits for DMA-Latte coalescing window until distinct bytes or time threshold hits.
    const w1 = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, 10_000, false);
    try std.testing.expect(w1 == .wait);
    try std.testing.expectEqual(WaitReason.coalescing_window, w1.wait.reason);
    try std.testing.expectEqual(@as(u64, 50_000), w1.wait.wait_ns);

    // Retrying the exact same queued transfer 4 times MUST NOT double-count bytes or open the window early.
    for ([_]u64{ 15_000, 20_000, 25_000, 30_000 }) |ts| {
        const wr = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, ts, false);
        try std.testing.expect(wr == .wait);
        try std.testing.expectEqual(WaitReason.coalescing_window, wr.wait.reason);
        try std.testing.expectEqual(@as(u64, 60_000 - ts), wr.wait.wait_ns);
    }

    // A second distinct 4 KiB transfer (request_id=2) brings total to 8 KiB (< 16 KiB) -> still waiting.
    const w2 = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 4096, 32_000, false, 2);
    try std.testing.expect(w2 == .wait);
    try std.testing.expectEqual(WaitReason.coalescing_window, w2.wait.reason);

    // A distinct 8 KiB transfer brings total to 16 KiB -> flushes immediately.
    const g1 = try pacer.tryAcquire(0, .prefetch, .h2d, 8192, 35_000, false);
    try std.testing.expect(g1 == .granted);
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // Previously waited keys in that completed batch MUST all release together without opening a new window.
    const gw1 = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, 36_000, false);
    try std.testing.expect(gw1 == .granted);
    const gw2 = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 4096, 36_000, false, 2);
    try std.testing.expect(gw2 == .granted);
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // A brand-new unrelated key after the batch drains starts a fresh coalescing window.
    const w_next = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 4096, 37_000, false, 3);
    try std.testing.expect(w_next == .wait);
    try std.testing.expectEqual(WaitReason.coalescing_window, w_next.wait.reason);
}

test "PciePacer honors time-only coalescing window when coalesce_min_bytes == 0" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xCC03, .link_bw_gbs = 20.0 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 1024 * 1024,
        .coalesce_window_ns = 25_000,
        .coalesce_min_bytes = 0,
        .initial_now_ns = 0,
    }, &peers);

    const w0 = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, 10_000, false);
    try std.testing.expect(w0 == .wait);
    try std.testing.expectEqual(WaitReason.coalescing_window, w0.wait.reason);
    try std.testing.expectEqual(@as(u64, 25_000), w0.wait.wait_ns);

    // Still inside 25 us window -> stays queued even for larger transfers (no byte threshold).
    const w1 = try pacer.tryAcquire(0, .prefetch, .h2d, 64 * 1024, 25_000, false);
    try std.testing.expect(w1 == .wait);
    try std.testing.expectEqual(WaitReason.coalescing_window, w1.wait.reason);
    try std.testing.expectEqual(@as(u64, 10_000), w1.wait.wait_ns);

    // Window expires at t = 35_000 -> grants immediately.
    const g0 = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, 35_000, false);
    try std.testing.expect(g0 == .granted);
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
}

test "PciePacer stops counting untracked retries after 32-key coalescing table fills" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xDD04, .link_bw_gbs = 20.0 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 1024 * 1024,
        .coalesce_window_ns = 100_000,
        .coalesce_min_bytes = 64 * 1024,
        .initial_now_ns = 0,
    }, &peers);

    // Fill all 32 tracked key slots with distinct 1 KiB transfers (32 KiB < 64 KiB threshold).
    for (1..33) |rid| {
        const w = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 1000, false, @intCast(rid));
        try std.testing.expect(w == .wait);
        try std.testing.expectEqual(WaitReason.coalescing_window, w.wait.reason);
    }

    // Repeated retries of an unseen 33rd 1 KiB request must NOT inflate accumulated bytes or flush early.
    for (0..40) |i| {
        const ts: u64 = 2000 + @as(u64, i) * 1000;
        const wr = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, ts, false, 999);
        try std.testing.expect(wr == .wait);
        try std.testing.expectEqual(WaitReason.coalescing_window, wr.wait.reason);
    }
    try std.testing.expectEqual(@as(u64, 0), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // Advancing past the window timeout still flushes cleanly.
    const g = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 101_000, false, 999);
    try std.testing.expect(g == .granted);
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // All 32 waited keys from the completed window release together without starting a new window.
    for (1..33) |rid| {
        const gr = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 101_500, false, @intCast(rid));
        try std.testing.expect(gr == .granted);
    }
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
}

test "PciePacer releases entire waited batch together when time-only window opens and preserves ready keys on token wait" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xEE05, .link_bw_gbs = 20.0 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 8192,
        .coalesce_window_ns = 20_000,
        .coalesce_min_bytes = 0,
        .initial_now_ns = 0,
    }, &peers);

    // Queue 3 distinct 4 KiB requests inside the time-only window.
    for ([_]u64{ 10, 11, 12 }) |rid| {
        const w = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 4096, 1000, false, rid);
        try std.testing.expect(w == .wait);
        try std.testing.expectEqual(WaitReason.coalescing_window, w.wait.reason);
    }

    // Timeout opens window on rid=10 (consumes 4K of 8K burst); rid=11 consumes remaining 4K.
    try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 4096, 21_000, false, 10)) == .granted);
    try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 4096, 21_000, false, 11)) == .granted);

    // rid=12 hits insufficient_tokens (NOT coalescing_window!) and remains ready for retry after refill.
    const wt = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 4096, 21_000, false, 12);
    try std.testing.expect(wt == .wait);
    try std.testing.expectEqual(WaitReason.insufficient_tokens, wt.wait.reason);

    try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 4096, 21_000 + wt.wait.wait_ns, false, 12)) == .granted);
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
}

test "PciePacer backpressures third 32-key window without dropping any of 64 undrained ready keys" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xFF06, .link_bw_gbs = 20.0 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 1024 * 1024,
        .coalesce_window_ns = 10_000,
        .coalesce_min_bytes = 32 * 1024,
        .initial_now_ns = 0,
    }, &peers);

    // Window 1: 32 distinct 1 KiB keys -> flush #1 leaves 32 ready keys undrained.
    for (1..32) |rid| {
        const w = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 1000, false, @intCast(rid));
        try std.testing.expect(w == .wait and w.wait.reason == .coalescing_window);
    }
    try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 1000, false, 32)) == .granted);
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // Window 2: 32 more distinct 1 KiB keys -> flush #2 leaves 31+31 = 62 ready keys undrained.
    // On window 3's trigger, readyNeededForSeen = 32 and 62 + 32 > 64 => backpressure without dropping keys.
    for (101..132) |rid| {
        const w = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 2000, false, @intCast(rid));
        try std.testing.expect(w == .wait and w.wait.reason == .coalescing_window);
    }
    try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 2000, false, 132)) == .granted);
    try std.testing.expectEqual(@as(u64, 2), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // Window 3: 32 more distinct 1 KiB keys (201..232) hit the 32 KiB threshold while 62 ready keys are undrained.
    for (201..232) |rid| {
        const w = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 3000, false, @intCast(rid));
        try std.testing.expect(w == .wait and w.wait.reason == .coalescing_window);
    }
    const bp = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 3000, false, 232);
    try std.testing.expect(bp == .wait and bp.wait.reason == .coalescing_window);
    try std.testing.expect(bp.wait.wait_ns > 0);
    // Flush count did NOT advance because ready table lacked room.
    try std.testing.expectEqual(@as(u64, 2), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // All 62 undrained ready keys from windows 1 and 2 MUST still release immediately!
    for (1..32) |rid| {
        try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 4000, false, @intCast(rid))) == .granted);
    }
    for (101..132) |rid| {
        try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 4000, false, @intCast(rid))) == .granted);
    }
    try std.testing.expectEqual(@as(u64, 2), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // Now ready table is empty: retrying window 3's trigger flushes all 32 keys cleanly.
    try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 5000, false, 232)) == .granted);
    try std.testing.expectEqual(@as(u64, 3), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
    for (201..232) |rid| {
        try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 5500, false, @intCast(rid))) == .granted);
    }
    try std.testing.expectEqual(@as(u64, 3), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
}

test "PciePacer expires 64 abandoned promoted keys and supports cancelCoalescedTransfer" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xAB07, .link_bw_gbs = 20.0 },
    };
    const win_ns: u64 = 10_000;
    const ttl_ns: u64 = win_ns * 4;
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 1024 * 1024,
        .coalesce_window_ns = win_ns,
        .coalesce_min_bytes = 64 * 1024,
        .initial_now_ns = 0,
    }, &peers);

    // Fill all 64 ready slots via two 32-key batches flushed by oversized triggers (and abandon them).
    for (1..33) |rid| {
        const w = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 1000, false, @intCast(rid));
        try std.testing.expect(w == .wait and w.wait.reason == .coalescing_window);
    }
    try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 64 * 1024, 1000, false, 900)) == .granted);

    for (101..133) |rid| {
        const w = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 2000, false, @intCast(rid));
        try std.testing.expect(w == .wait and w.wait.reason == .coalescing_window);
    }
    try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 64 * 1024, 2000, false, 901)) == .granted);
    try std.testing.expectEqual(@as(u64, 2), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
    try std.testing.expectEqual(@as(usize, 64), pacer.switches[0].coalesce_ready_len);

    // Window 3 (32 keys) is backpressured while all 64 abandoned keys are still unexpired.
    for (201..233) |rid| {
        const w = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, 3000, false, @intCast(rid));
        try std.testing.expect(w == .wait and w.wait.reason == .coalescing_window);
    }
    const blocked = try pacer.tryAcquireWithId(0, .prefetch, .h2d, 64 * 1024, 3000, false, 902);
    try std.testing.expect(blocked == .wait and blocked.wait.reason == .coalescing_window);
    try std.testing.expectEqual(@as(u64, 2), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // Advancing past ready_ttl_ns (4 * win_ns) expires abandoned keys so Window 3 flushes cleanly.
    const t_expire: u64 = 2000 + ttl_ns;
    try std.testing.expect((try pacer.tryAcquireWithId(0, .prefetch, .h2d, 1024, t_expire, false, 232)) == .granted);
    try std.testing.expectEqual(@as(u64, 3), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
    try std.testing.expectEqual(@as(usize, 31), pacer.switches[0].coalesce_ready_len);

    // Explicit cooperative cancel immediately frees a ready slot and resets an emptied collecting window.
    pacer.cancelCoalescedTransferWithId(0, .prefetch, .h2d, 1024, 201);
    try std.testing.expectEqual(@as(usize, 30), pacer.switches[0].coalesce_ready_len);

    const wc = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, t_expire + 100, false);
    try std.testing.expect(wc == .wait and wc.wait.reason == .coalescing_window);
    try std.testing.expectEqual(@as(usize, 1), pacer.switches[0].coalesce_seen_len);
    pacer.cancelCoalescedTransfer(0, .prefetch, .h2d, 4096);
    try std.testing.expectEqual(@as(usize, 0), pacer.switches[0].coalesce_seen_len);
    try std.testing.expect(pacer.switches[0].coalesce_start_ns == null);
    try std.testing.expectEqual(@as(u64, 0), pacer.switches[0].coalesce_accum_bytes);
}

test "PciePacer does not count empty window oversized request as a coalesced flush" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xAC08, .link_bw_gbs = 20.0 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 1024 * 1024,
        .coalesce_window_ns = 20_000,
        .coalesce_min_bytes = 16 * 1024,
        .initial_now_ns = 0,
    }, &peers);

    // Standalone request >= coalesce_min_bytes with no collecting window must NOT increment coalesced_flushes.
    try std.testing.expect((try pacer.tryAcquire(0, .prefetch, .h2d, 32 * 1024, 1000, false)) == .granted);
    try std.testing.expectEqual(@as(u64, 0), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // Enqueue a small request so the collecting window is non-empty, then send an oversized request -> flush #1.
    const w = try pacer.tryAcquire(0, .prefetch, .h2d, 4096, 2000, false);
    try std.testing.expect(w == .wait and w.wait.reason == .coalescing_window);
    try std.testing.expect((try pacer.tryAcquire(0, .prefetch, .h2d, 32 * 1024, 2500, false)) == .granted);
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // The waited 4 KiB request releases immediately from coalesce_ready.
    try std.testing.expect((try pacer.tryAcquire(0, .prefetch, .h2d, 4096, 2600, false)) == .granted);
    // Another standalone oversized request on an empty window still leaves coalesced_flushes at 1.
    try std.testing.expect((try pacer.tryAcquire(0, .prefetch, .h2d, 32 * 1024, 3000, false)) == .granted);
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
}

test "PciePacer setSocketWeightAt refills elapsed time at old rate before switching rates" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xAD09, .link_bw_gbs = 0.0, .socket_id = 0 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .default_rate_bytes_per_sec = 1000,
        .burst_bytes_override = 1000,
        .initial_now_ns = 0,
    }, &peers);

    // Drain full 1000 B burst at t = 0.
    try std.testing.expect((try pacer.tryAcquire(0, .prefetch, .h2d, 1000, 0, false)) == .granted);
    try std.testing.expectEqual(@as(u64, 0), pacer.snapshotBucket(0, .h2d).?.tokens_bytes);

    // At t = 500 ms, halve socket 0 weight (1000 B/s -> 500 B/s).
    // Elapsed 500 ms must accrue 500 B at the OLD rate, NOT 250 B at the new rate.
    try std.testing.expectEqual(@as(usize, 1), pacer.setSocketWeightAt(0, 128, 500_000_000));
    try std.testing.expectEqual(@as(u64, 500), pacer.snapshotBucket(0, .h2d).?.tokens_bytes);
    try std.testing.expectEqual(@as(u64, 500), pacer.effectiveRateForSwitch(0).?);

    // Next 500 ms (to t = 1000 ms) must accrue +250 B at the NEW 500 B/s rate => 750 B total.
    var b = pacer.snapshotBucket(0, .h2d).?;
    b.refill(1_000_000_000);
    try std.testing.expectEqual(@as(u64, 750), b.tokens_bytes);
}

test "PciePacer pickNextGrant enforces DMA-Latte coalescing wait and flush" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xAE0A, .link_bw_gbs = 20.0 },
        .{ .peer_id = 1, .pcie_switch_id = 0xAE0A, .link_bw_gbs = 20.0 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 1024 * 1024,
        .coalesce_window_ns = 20_000,
        .coalesce_min_bytes = 8192,
        .initial_now_ns = 0,
    }, &peers);

    const single = [_]PendingRequest{
        .{ .peer_id = 0, .lane = .prefetch, .direction = .h2d, .nbytes = 4096 },
    };
    // Single 4 KiB urgent request must wait inside the coalescing window (no double-counting on retry).
    try std.testing.expectEqual(@as(?usize, null), pacer.pickNextGrant(0, &single, 1000));
    try std.testing.expectEqual(@as(?usize, null), pacer.pickNextGrant(0, &single, 5000));
    try std.testing.expectEqual(@as(u64, 0), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
    try std.testing.expectEqual(@as(u64, 2), pacer.snapshotSwitchStats(0).?.waits_coalesce);

    // Adding a second distinct 4 KiB peer request reaches 8 KiB, flushing both and granting index 1.
    const pair = [_]PendingRequest{
        .{ .peer_id = 0, .lane = .prefetch, .direction = .h2d, .nbytes = 4096 },
        .{ .peer_id = 1, .lane = .prefetch, .direction = .h2d, .nbytes = 4096 },
    };
    try std.testing.expectEqual(@as(?usize, 1), pacer.pickNextGrant(0, &pair, 6000));
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // Previously waited peer 0 request releases immediately from coalesce_ready without a new flush.
    try std.testing.expectEqual(@as(?usize, 0), pacer.pickNextGrant(0, &single, 6500));
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
}

test "PciePacer pickNextGrant coalesces identical duplicate urgent candidates distinctly" {
    const peers = [_]PeerTopoDesc{
        .{ .peer_id = 0, .pcie_switch_id = 0xAF0B, .link_bw_gbs = 20.0 },
    };
    var pacer = try PciePacer.init(.{
        .utilization_pct = 100,
        .burst_bytes_override = 1024 * 1024,
        .coalesce_window_ns = 20_000,
        .coalesce_min_bytes = 8192,
        .initial_now_ns = 0,
    }, &peers);

    const dups = [_]PendingRequest{
        .{ .peer_id = 0, .lane = .prefetch, .direction = .h2d, .nbytes = 4096 },
        .{ .peer_id = 0, .lane = .prefetch, .direction = .h2d, .nbytes = 4096 },
    };
    // Both distinct 4 KiB candidates count toward the 8 KiB threshold -> flushes once and grants idx 1.
    try std.testing.expectEqual(@as(?usize, 1), pacer.pickNextGrant(0, &dups, 1000));
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);

    // Remaining duplicate releases immediately from coalesce_ready without starting a new window.
    try std.testing.expectEqual(@as(?usize, 0), pacer.pickNextGrant(0, dups[0..1], 1500));
    try std.testing.expectEqual(@as(u64, 1), pacer.snapshotSwitchStats(0).?.coalesced_flushes);
}
