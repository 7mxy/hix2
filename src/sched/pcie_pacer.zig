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
//!   - Urgent lane: `hal.SdmaLane.prefetch` (`SDMA1`) takes precedence over
//!     `hal.SdmaLane.bulk` (`SDMA0`), including blocking small bulk transfers
//!     from sneaking ahead of waiting urgent requests.
//!   - Anti-starvation: once `max_consecutive_urgent` urgent grants have been
//!     issued while bulk traffic is waiting, the next grant is reserved for
//!     `.bulk`, resetting the streak counter.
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
    bulk_fairness_grants: u64 = 0,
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
    /// Maximum consecutive urgent (`.prefetch`) grants allowed while `.bulk` is waiting
    /// before granting one `.bulk` transfer (bounded anti-starvation).
    max_consecutive_urgent: u32 = DEFAULT_MAX_CONSECUTIVE_URGENT,
    /// Shared combined H2D+D2H bucket per switch vs independent H2D/D2H buckets.
    duplex_mode: DuplexMode = .shared,
    /// Initial monotonic timestamp in nanoseconds.
    initial_now_ns: u64 = 0,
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

        const SwitchEntry = struct {
            key: BucketKey = .{ .switch_id = 0 },
            buckets: [2]TokenBucket = .{ .{}, .{} },
            peer_count: u32 = 0,
            consecutive_urgent: u32 = 0,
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
                const burst = self.resolveBurst(peer_rate);
                self.switches[idx] = .{
                    .key = key,
                    .buckets = .{
                        TokenBucket.initFull(peer_rate, burst, self.cfg.initial_now_ns),
                        TokenBucket.initFull(peer_rate, burst, self.cfg.initial_now_ns),
                    },
                    .peer_count = 0,
                };
                self.switch_count += 1;
                break :blk idx;
            };

            // Conservative bottleneck: if peers sharing a switch report differing link rates,
            // clamp to the slowest non-zero upstream link rate.
            if (sw_idx_opt != null and peer_rate > 0) {
                for (&self.switches[sw_idx].buckets) |*b| {
                    if (b.rate_bytes_per_sec == 0 or peer_rate < b.rate_bytes_per_sec) {
                        b.rate_bytes_per_sec = peer_rate;
                        const new_burst = self.resolveBurst(peer_rate);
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

        fn isUrgent(lane: SdmaLane) bool {
            return lane == .prefetch;
        }

        fn recordGrant(sw: *SwitchEntry, lane: SdmaLane, direction: Direction, nbytes: u64, fairness_grant: bool) void {
            if (isUrgent(lane)) {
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
        /// Pass `peer_lane_waiting = true` when the opposite lane also has a
        /// transfer queued on the same switch so priority + anti-starvation apply:
        ///   - `.prefetch` (urgent) takes precedence while
        ///     `consecutive_urgent < max_consecutive_urgent`.
        ///   - `.bulk` is guaranteed a grant once
        ///     `consecutive_urgent >= max_consecutive_urgent`.
        pub fn tryAcquire(
            self: *Self,
            peer_id: u32,
            lane: SdmaLane,
            direction: Direction,
            nbytes: u64,
            now_ns: u64,
            other_lane_waiting: bool,
        ) Error!AcquireDecision {
            const sw_idx = self.findSwitchForPeer(peer_id) orelse return error.UnknownPeer;
            const sw = &self.switches[sw_idx];
            const b_idx = self.dirSlot(direction);
            const bucket = &sw.buckets[b_idx];

            bucket.refill(now_ns);

            const urgent = isUrgent(lane);
            const max_u = self.cfg.max_consecutive_urgent;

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

            const wait_ns = bucket.checkWaitNs(nbytes);
            if (wait_ns > 0) {
                sw.stats.waits_tokens +|= 1;
                return .{ .wait = .{
                    .switch_idx = sw_idx,
                    .reason = .insufficient_tokens,
                    .wait_ns = wait_ns,
                } };
            }

            bucket.consume(nbytes);

            var fairness_grant = false;
            if (urgent) {
                if (other_lane_waiting) {
                    sw.consecutive_urgent +|= 1;
                } else {
                    sw.consecutive_urgent = 0;
                }
            } else {
                fairness_grant = sw.consecutive_urgent >= max_u and max_u > 0;
                sw.consecutive_urgent = 0;
            }

            recordGrant(sw, lane, direction, nbytes, fairness_grant);

            return .{ .granted = .{
                .switch_idx = sw_idx,
                .lane = lane,
                .direction = direction,
                .charged_bytes = nbytes,
                .remaining_tokens = bucket.tokens_bytes,
            } };
        }

        /// Select and grant the next eligible request on `switch_idx` from a batch
        /// of pending requests. Preserves strict urgent (`.prefetch`) priority
        /// without head-of-line inversion, enforces bounded `.bulk` anti-starvation,
        /// and never touches other switches.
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

            var first_urgent_any: ?usize = null;
            var first_urgent_ready: ?usize = null;
            var first_bulk_ready: ?usize = null;
            var any_bulk_waiting = false;

            for (requests, 0..) |req, idx| {
                const req_sw = self.findSwitchForPeer(req.peer_id) orelse continue;
                if (req_sw != switch_idx) continue;

                const bucket = &sw.buckets[self.dirSlot(req.direction)];
                const ready = bucket.checkWaitNs(req.nbytes) == 0;

                if (isUrgent(req.lane)) {
                    if (first_urgent_any == null) first_urgent_any = idx;
                    if (ready and first_urgent_ready == null) first_urgent_ready = idx;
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
                    // Wait for bulk if bulk is still token-starved; do not emit another urgent
                    // ahead of the anti-starvation turn.
                    _ = ui;
                    sw.stats.waits_tokens +|= 1;
                    return null;
                }
            } else if (first_urgent_ready) |ui| {
                chosen_opt = ui;
            } else if (has_urgent) {
                // Head-of-line guard: do not let a small bulk transfer drain tokens
                // while an urgent transfer on the same switch is waiting for refill.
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
            const bucket = &sw.buckets[self.dirSlot(req.direction)];
            bucket.consume(req.nbytes);

            if (isUrgent(req.lane)) {
                if (any_bulk_waiting) {
                    sw.consecutive_urgent +|= 1;
                } else {
                    sw.consecutive_urgent = 0;
                }
            } else {
                sw.consecutive_urgent = 0;
            }

            recordGrant(sw, req.lane, req.direction, req.nbytes, fairness_grant);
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
