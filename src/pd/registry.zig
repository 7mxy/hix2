const std = @import("std");
const protocol = @import("protocol.zig");

/// Role assigned to a cluster worker node.
pub const WorkerRole = enum {
    both,
    prefill,
    decode,
};

/// Static capability descriptor advertised by a worker.
pub const WorkerCapabilities = struct {
    max_seq_len: u64,
    supports_vision: bool = false,
    supports_audio: bool = false,
    kv_dtype: u16,
    tp_size: u16,
    quant_kind: u16,
    model_fingerprint: [16]u8,
    steer_salt: [16]u8 = @splat(0),

    pub fn matchesRequest(self: WorkerCapabilities, req: PdRouteRequest) bool {
        if (!std.mem.eql(u8, &self.model_fingerprint, &req.model_fingerprint)) return false;
        if (self.quant_kind != req.quant_kind) return false;
        if (self.kv_dtype != req.kv_dtype) return false;
        if (self.tp_size != req.tp_size) return false;
        if (!std.mem.eql(u8, &self.steer_salt, &req.steer_salt)) return false;
        const total_tokens = std.math.add(u64, req.prompt_tokens, req.max_output_tokens) catch return false;
        if (self.max_seq_len < total_tokens) return false;
        if (req.requires_vision and !self.supports_vision) return false;
        if (req.requires_audio and !self.supports_audio) return false;
        return true;
    }
};

/// Dynamic load/health snapshot reported by a worker.
pub const WorkerHealth = struct {
    healthy: bool = true,
    active_seqs: u32 = 0,
    queued_prefill_tokens: u64 = 0,
    free_kv_bytes: u64 = 0,
    ewma_itl_p95_ms: f32 = 0.0,
};

/// Registered worker entry.
pub const WorkerEntry = struct {
    id: u32,
    role: WorkerRole,
    capabilities: WorkerCapabilities,
    health: WorkerHealth = .{},
};

/// Policy thresholds controlling selective PD disaggregation.
pub const PdRoutePolicy = struct {
    /// Minimum cold prompt length (tokens) eligible for cross-box PD prefill offload.
    pd_threshold_tokens: u64 = 32_768,
    /// Load ceiling above which a dedicated prefill worker is considered overloaded.
    max_prefill_queue_tokens: u64 = 262_144,
    /// Optional soft decode ITL p95 ceiling in ms (0 = disabled).
    max_decode_itl_p95_ms: f32 = 0.0,
};

/// Routing inputs for a single incoming request.
pub const PdRouteRequest = struct {
    prompt_tokens: u64,
    /// Optional completion budget added to `prompt_tokens` when checking worker `max_seq_len`.
    max_output_tokens: u64 = 0,
    estimated_kv_bytes: u64 = 0,
    requires_vision: bool = false,
    requires_audio: bool = false,
    prompt_cache_key_hash: ?u64 = null,
    prefix_hash: ?u64 = null,
    model_fingerprint: [16]u8,
    quant_kind: u16,
    kv_dtype: u16,
    tp_size: u16,
    steer_salt: [16]u8 = @splat(0),
};

pub const LocalReason = enum {
    unified_pool,
    warm_cache_key_affinity,
    warm_prefix_affinity,
    below_pd_threshold,
    no_healthy_prefill_worker,
    prefill_overloaded,
    vision_local_only,
    audio_local_only,
};

pub const DisaggregatedReason = enum {
    cold_prompt_above_threshold,
};

pub const PdRouteDecision = union(enum) {
    local: struct {
        worker_id: u32,
        reason: LocalReason,
    },
    disaggregated: struct {
        prefill_worker_id: u32,
        decode_worker_id: u32,
        reason: DisaggregatedReason,
    },
};

pub const RouteError = error{
    NoCompatibleWorker,
};

/// Deterministic cache-aware + selective PD threshold router policy engine.
///
/// Design invariants:
/// - When no dedicated `prefill` workers are registered, runs in unified pool mode (`local`).
/// - Warm follow-up hits (`prompt_cache_key_hash` or `prefix_hash`) stay pinned on the
///   owning healthy compatible decode/`both` worker with zero cross-box KV transfer.
/// - Cold prompts `>= policy.pd_threshold_tokens` route `disaggregated` across compatible
///   dedicated `prefill` + `decode` workers matching model fingerprint, quant kind,
///   KV dtype, TP size, steer salt, sequence length, and vision capability.
/// - Missing, unhealthy, incompatible, or overloaded prefill workers gracefully fall back
///   to `local` execution on the best compatible decode/`both` worker.
pub const WorkerRegistry = struct {
    allocator: std.mem.Allocator,
    policy: PdRoutePolicy,
    workers: std.ArrayList(WorkerEntry) = .empty,
    cache_key_owners: std.AutoHashMap(u64, u32),
    prefix_owners: std.AutoHashMap(u64, u32),

    pub fn init(allocator: std.mem.Allocator, policy: PdRoutePolicy) WorkerRegistry {
        return .{
            .allocator = allocator,
            .policy = policy,
            .cache_key_owners = std.AutoHashMap(u64, u32).init(allocator),
            .prefix_owners = std.AutoHashMap(u64, u32).init(allocator),
        };
    }

    pub fn deinit(self: *WorkerRegistry) void {
        self.prefix_owners.deinit();
        self.cache_key_owners.deinit();
        self.workers.deinit(self.allocator);
    }

    pub fn upsertWorker(self: *WorkerRegistry, entry: WorkerEntry) !void {
        for (self.workers.items) |*w| {
            if (w.id == entry.id) {
                w.* = entry;
                return;
            }
        }
        try self.workers.append(self.allocator, entry);
    }

    pub fn updateHealth(self: *WorkerRegistry, worker_id: u32, health: WorkerHealth) bool {
        for (self.workers.items) |*w| {
            if (w.id == worker_id) {
                w.health = health;
                return true;
            }
        }
        return false;
    }

    pub fn recordCacheKeyOwner(self: *WorkerRegistry, key_hash: u64, worker_id: u32) !void {
        try self.cache_key_owners.put(key_hash, worker_id);
    }

    pub fn recordPrefixOwner(self: *WorkerRegistry, prefix_hash: u64, worker_id: u32) !void {
        try self.prefix_owners.put(prefix_hash, worker_id);
    }

    fn findWorker(self: *const WorkerRegistry, worker_id: u32) ?WorkerEntry {
        for (self.workers.items) |w| {
            if (w.id == worker_id) return w;
        }
        return null;
    }

    fn isDecodeEligible(w: WorkerEntry, req: PdRouteRequest) bool {
        if (w.role != .decode and w.role != .both) return false;
        if (!w.health.healthy) return false;
        if (!w.capabilities.matchesRequest(req)) return false;
        if (w.health.free_kv_bytes < req.estimated_kv_bytes) return false;
        return true;
    }

    fn isPrefillEligible(w: WorkerEntry, req: PdRouteRequest) bool {
        if (w.role != .prefill) return false;
        if (!w.health.healthy) return false;
        if (!w.capabilities.matchesRequest(req)) return false;
        if (w.health.free_kv_bytes < req.estimated_kv_bytes) return false;
        return true;
    }

    fn hasDedicatedPrefillWorkers(self: *const WorkerRegistry) bool {
        for (self.workers.items) |w| {
            if (w.role == .prefill) return true;
        }
        return false;
    }

    fn withinItlBudget(self: *const WorkerRegistry, h: WorkerHealth) bool {
        if (!(self.policy.max_decode_itl_p95_ms > 0.0)) return true;
        return h.ewma_itl_p95_ms <= self.policy.max_decode_itl_p95_ms;
    }

    fn betterDecode(self: *const WorkerRegistry, cand: WorkerEntry, best: WorkerEntry, prefer_dedicated: bool) bool {
        if (prefer_dedicated) {
            const c_ded = (cand.role == .decode);
            const b_ded = (best.role == .decode);
            if (c_ded != b_ded) return c_ded;
        }
        const c_ok = self.withinItlBudget(cand.health);
        const b_ok = self.withinItlBudget(best.health);
        if (c_ok != b_ok) return c_ok;
        if (cand.health.queued_prefill_tokens != best.health.queued_prefill_tokens) {
            return cand.health.queued_prefill_tokens < best.health.queued_prefill_tokens;
        }
        if (cand.health.active_seqs != best.health.active_seqs) {
            return cand.health.active_seqs < best.health.active_seqs;
        }
        if (cand.health.ewma_itl_p95_ms != best.health.ewma_itl_p95_ms) {
            return cand.health.ewma_itl_p95_ms < best.health.ewma_itl_p95_ms;
        }
        if (cand.health.free_kv_bytes != best.health.free_kv_bytes) {
            return cand.health.free_kv_bytes > best.health.free_kv_bytes;
        }
        return cand.id < best.id;
    }

    fn betterPrefill(cand: WorkerEntry, best: WorkerEntry) bool {
        if (cand.health.queued_prefill_tokens != best.health.queued_prefill_tokens) {
            return cand.health.queued_prefill_tokens < best.health.queued_prefill_tokens;
        }
        if (cand.health.active_seqs != best.health.active_seqs) {
            return cand.health.active_seqs < best.health.active_seqs;
        }
        if (cand.health.free_kv_bytes != best.health.free_kv_bytes) {
            return cand.health.free_kv_bytes > best.health.free_kv_bytes;
        }
        return cand.id < best.id;
    }

    fn pickBestDecode(self: *const WorkerRegistry, req: PdRouteRequest, prefer_dedicated: bool) RouteError!u32 {
        var best: ?WorkerEntry = null;
        for (self.workers.items) |w| {
            if (!isDecodeEligible(w, req)) continue;
            if (best == null or self.betterDecode(w, best.?, prefer_dedicated)) {
                best = w;
            }
        }
        return if (best) |b| b.id else error.NoCompatibleWorker;
    }

    /// Deterministically selects either local execution or disaggregated prefill+decode.
    pub fn route(self: *const WorkerRegistry, req: PdRouteRequest) RouteError!PdRouteDecision {
        // 1. Warm follow-up affinity keeps turns/tool-appends on the owning decode worker.
        if (req.prompt_cache_key_hash) |kh| {
            if (self.cache_key_owners.get(kh)) |owner_id| {
                if (self.findWorker(owner_id)) |owner| {
                    if (isDecodeEligible(owner, req)) {
                        return .{ .local = .{ .worker_id = owner_id, .reason = .warm_cache_key_affinity } };
                    }
                }
            }
        }
        if (req.prefix_hash) |ph| {
            if (self.prefix_owners.get(ph)) |owner_id| {
                if (self.findWorker(owner_id)) |owner| {
                    if (isDecodeEligible(owner, req)) {
                        return .{ .local = .{ .worker_id = owner_id, .reason = .warm_prefix_affinity } };
                    }
                }
            }
        }

        // 2. Unified pool mode when no dedicated prefill workers are registered.
        if (!self.hasDedicatedPrefillWorkers()) {
            const wid = try self.pickBestDecode(req, false);
            return .{ .local = .{ .worker_id = wid, .reason = .unified_pool } };
        }

        // 3. Cold prompts below PD threshold run locally.
        if (req.prompt_tokens < self.policy.pd_threshold_tokens) {
            const wid = try self.pickBestDecode(req, true);
            return .{ .local = .{ .worker_id = wid, .reason = .below_pd_threshold } };
        }

        // 4. Select a compatible healthy prefill worker under the queue load ceiling.
        var saw_healthy_prefill = false;
        var best_prefill: ?WorkerEntry = null;
        for (self.workers.items) |w| {
            if (!isPrefillEligible(w, req)) continue;
            saw_healthy_prefill = true;
            if (w.health.queued_prefill_tokens > self.policy.max_prefill_queue_tokens) continue;
            if (best_prefill == null or betterPrefill(w, best_prefill.?)) {
                best_prefill = w;
            }
        }

        if (best_prefill) |pf| {
            const dec_id = try self.pickBestDecode(req, true);
            return .{ .disaggregated = .{
                .prefill_worker_id = pf.id,
                .decode_worker_id = dec_id,
                .reason = .cold_prompt_above_threshold,
            } };
        }

        // 5. Graceful fallback to local execution when prefill is absent, unhealthy,
        //    vision-incompatible, or overloaded.
        const dec_id = try self.pickBestDecode(req, true);
        const reason: LocalReason = if (!saw_healthy_prefill)
            if (req.requires_vision)
                .vision_local_only
            else if (req.requires_audio)
                .audio_local_only
            else
                .no_healthy_prefill_worker
        else
            .prefill_overloaded;
        return .{ .local = .{ .worker_id = dec_id, .reason = reason } };
    }
};

// ===========================================================================
// Tests
// ===========================================================================

fn baseCaps(supports_vision: bool) WorkerCapabilities {
    return .{
        .max_seq_len = 262_144,
        .supports_vision = supports_vision,
        .kv_dtype = @backingInt(protocol.KvDtype.int8_per32),
        .tp_size = 2,
        .quant_kind = @backingInt(protocol.QuantKind.hi2_v7_0),
        .model_fingerprint = @splat(0x77),
    };
}

fn baseReq(prompt_tokens: u64) PdRouteRequest {
    return .{
        .prompt_tokens = prompt_tokens,
        .estimated_kv_bytes = 1024 * 1024 * 1024,
        .model_fingerprint = @splat(0x77),
        .quant_kind = @backingInt(protocol.QuantKind.hi2_v7_0),
        .kv_dtype = @backingInt(protocol.KvDtype.int8_per32),
        .tp_size = 2,
    };
}

test "WorkerRegistry unified pool mode routes locally when no prefill workers exist" {
    var reg = WorkerRegistry.init(std.testing.allocator, .{ .pd_threshold_tokens = 32_768 });
    defer reg.deinit();

    try reg.upsertWorker(.{
        .id = 1,
        .role = .both,
        .capabilities = baseCaps(true),
        .health = .{ .active_seqs = 3, .queued_prefill_tokens = 4096, .free_kv_bytes = 20 * 1024 * 1024 * 1024, .ewma_itl_p95_ms = 24.0 },
    });
    try reg.upsertWorker(.{
        .id = 2,
        .role = .both,
        .capabilities = baseCaps(true),
        .health = .{ .active_seqs = 1, .queued_prefill_tokens = 0, .free_kv_bytes = 35 * 1024 * 1024 * 1024, .ewma_itl_p95_ms = 18.0 },
    });

    const d = try reg.route(baseReq(128_000));
    try std.testing.expectEqual(@as(u32, 2), d.local.worker_id);
    try std.testing.expectEqual(LocalReason.unified_pool, d.local.reason);
}

test "WorkerRegistry warm follow-up affinity keeps turns on owning decode worker" {
    var reg = WorkerRegistry.init(std.testing.allocator, .{ .pd_threshold_tokens = 32_768 });
    defer reg.deinit();

    try reg.upsertWorker(.{
        .id = 10,
        .role = .prefill,
        .capabilities = baseCaps(false),
        .health = .{ .free_kv_bytes = 8 * 1024 * 1024 * 1024 },
    });
    try reg.upsertWorker(.{
        .id = 20,
        .role = .decode,
        .capabilities = baseCaps(true),
        .health = .{ .active_seqs = 4, .queued_prefill_tokens = 1024, .free_kv_bytes = 30 * 1024 * 1024 * 1024 },
    });
    try reg.upsertWorker(.{
        .id = 21,
        .role = .decode,
        .capabilities = baseCaps(true),
        .health = .{ .active_seqs = 0, .queued_prefill_tokens = 0, .free_kv_bytes = 38 * 1024 * 1024 * 1024 },
    });

    try reg.recordCacheKeyOwner(0xabc, 20);
    try reg.recordPrefixOwner(0xdef, 20);

    // Even above PD threshold, cache_key owner keeps the follow-up local.
    var req_ck = baseReq(131_072);
    req_ck.prompt_cache_key_hash = 0xabc;
    const d1 = try reg.route(req_ck);
    try std.testing.expectEqual(@as(u32, 20), d1.local.worker_id);
    try std.testing.expectEqual(LocalReason.warm_cache_key_affinity, d1.local.reason);

    // Prefix hash hit also stays local on owning decode worker.
    var req_pf = baseReq(65_536);
    req_pf.prefix_hash = 0xdef;
    const d2 = try reg.route(req_pf);
    try std.testing.expectEqual(@as(u32, 20), d2.local.worker_id);
    try std.testing.expectEqual(LocalReason.warm_prefix_affinity, d2.local.reason);

    // If owning worker becomes unhealthy, affinity is skipped and cold PD runs.
    try std.testing.expect(reg.updateHealth(20, .{ .healthy = false, .free_kv_bytes = 0 }));
    const d3 = try reg.route(req_ck);
    try std.testing.expectEqual(@as(u32, 10), d3.disaggregated.prefill_worker_id);
    try std.testing.expectEqual(@as(u32, 21), d3.disaggregated.decode_worker_id);
}

test "WorkerRegistry routes cold prompts >= threshold disaggregated and matches capabilities" {
    var reg = WorkerRegistry.init(std.testing.allocator, .{ .pd_threshold_tokens = 32_768 });
    defer reg.deinit();

    // Incompatible quant kind prefill worker (should be skipped).
    var wrong_quant = baseCaps(false);
    wrong_quant.quant_kind = @backingInt(protocol.QuantKind.hi2_v5_0);
    try reg.upsertWorker(.{ .id = 1, .role = .prefill, .capabilities = wrong_quant });

    // Compatible prefill worker (BC-160, no vision).
    try reg.upsertWorker(.{
        .id = 2,
        .role = .prefill,
        .capabilities = baseCaps(false),
        .health = .{ .queued_prefill_tokens = 2048, .free_kv_bytes = 8 * 1024 * 1024 * 1024 },
    });
    // Compatible decode worker (V620, vision enabled).
    try reg.upsertWorker(.{
        .id = 3,
        .role = .decode,
        .capabilities = baseCaps(true),
        .health = .{ .free_kv_bytes = 39 * 1024 * 1024 * 1024, .ewma_itl_p95_ms = 16.0 },
    });

    // Below threshold stays local on decode worker.
    const d_small = try reg.route(baseReq(8_192));
    try std.testing.expectEqual(@as(u32, 3), d_small.local.worker_id);
    try std.testing.expectEqual(LocalReason.below_pd_threshold, d_small.local.reason);

    // At/above threshold routes disaggregated to compatible prefill worker 2 -> decode worker 3.
    const d_big = try reg.route(baseReq(32_768));
    try std.testing.expectEqual(@as(u32, 2), d_big.disaggregated.prefill_worker_id);
    try std.testing.expectEqual(@as(u32, 3), d_big.disaggregated.decode_worker_id);
    try std.testing.expectEqual(DisaggregatedReason.cold_prompt_above_threshold, d_big.disaggregated.reason);

    // Vision request skips non-vision prefill worker 2 and runs locally on vision decode worker 3.
    var req_vis = baseReq(65_536);
    req_vis.requires_vision = true;
    const d_vis = try reg.route(req_vis);
    try std.testing.expectEqual(@as(u32, 3), d_vis.local.worker_id);
    try std.testing.expectEqual(LocalReason.vision_local_only, d_vis.local.reason);

    // Mismatched steer_salt fails with NoCompatibleWorker.
    var req_salt = baseReq(65_536);
    req_salt.steer_salt[0] = 1;
    try std.testing.expectError(error.NoCompatibleWorker, reg.route(req_salt));
}

test "WorkerRegistry gracefully falls back to local when prefill is unhealthy or overloaded" {
    var reg = WorkerRegistry.init(std.testing.allocator, .{
        .pd_threshold_tokens = 32_768,
        .max_prefill_queue_tokens = 100_000,
    });
    defer reg.deinit();

    try reg.upsertWorker(.{
        .id = 1,
        .role = .prefill,
        .capabilities = baseCaps(false),
        .health = .{ .healthy = false, .queued_prefill_tokens = 0 },
    });
    try reg.upsertWorker(.{
        .id = 2,
        .role = .decode,
        .capabilities = baseCaps(true),
        .health = .{ .free_kv_bytes = 30 * 1024 * 1024 * 1024 },
    });

    // Unhealthy prefill -> local fallback.
    const d_unhealthy = try reg.route(baseReq(65_536));
    try std.testing.expectEqual(@as(u32, 2), d_unhealthy.local.worker_id);
    try std.testing.expectEqual(LocalReason.no_healthy_prefill_worker, d_unhealthy.local.reason);

    // Healthy but overloaded prefill -> local fallback.
    try std.testing.expect(reg.updateHealth(1, .{ .healthy = true, .queued_prefill_tokens = 150_000, .free_kv_bytes = 8 * 1024 * 1024 * 1024 }));
    const d_overloaded = try reg.route(baseReq(65_536));
    try std.testing.expectEqual(@as(u32, 2), d_overloaded.local.worker_id);
    try std.testing.expectEqual(LocalReason.prefill_overloaded, d_overloaded.local.reason);

    // Healthy with insufficient free KV bytes -> local fallback.
    try std.testing.expect(reg.updateHealth(1, .{ .healthy = true, .queued_prefill_tokens = 50_000, .free_kv_bytes = 512 }));
    const d_low_kv = try reg.route(baseReq(65_536));
    try std.testing.expectEqual(@as(u32, 2), d_low_kv.local.worker_id);
    try std.testing.expectEqual(LocalReason.no_healthy_prefill_worker, d_low_kv.local.reason);

    // Load drops back under ceiling with sufficient KV -> disaggregated resumes.
    try std.testing.expect(reg.updateHealth(1, .{ .healthy = true, .queued_prefill_tokens = 50_000, .free_kv_bytes = 8 * 1024 * 1024 * 1024 }));
    const d_ok = try reg.route(baseReq(65_536));
    try std.testing.expectEqual(@as(u32, 1), d_ok.disaggregated.prefill_worker_id);
    try std.testing.expectEqual(@as(u32, 2), d_ok.disaggregated.decode_worker_id);
}

test "WorkerRegistry respects max_seq_len and ITL p95 budget when choosing decode worker" {
    var reg = WorkerRegistry.init(std.testing.allocator, .{
        .pd_threshold_tokens = 32_768,
        .max_decode_itl_p95_ms = 30.0,
    });
    defer reg.deinit();

    var short_caps = baseCaps(true);
    short_caps.max_seq_len = 65_536;
    try reg.upsertWorker(.{
        .id = 1,
        .role = .prefill,
        .capabilities = baseCaps(false),
        .health = .{ .free_kv_bytes = 8 * 1024 * 1024 * 1024 },
    });
    try reg.upsertWorker(.{
        .id = 2,
        .role = .decode,
        .capabilities = short_caps,
        .health = .{ .free_kv_bytes = 39 * 1024 * 1024 * 1024, .ewma_itl_p95_ms = 10.0 },
    });
    try reg.upsertWorker(.{
        .id = 3,
        .role = .decode,
        .capabilities = baseCaps(true),
        .health = .{ .free_kv_bytes = 39 * 1024 * 1024 * 1024, .ewma_itl_p95_ms = 45.0 },
    });
    try reg.upsertWorker(.{
        .id = 4,
        .role = .decode,
        .capabilities = baseCaps(true),
        .health = .{ .free_kv_bytes = 39 * 1024 * 1024 * 1024, .ewma_itl_p95_ms = 22.0 },
    });

    // 128K skips worker 2 (max_seq_len=64K) and prefers worker 4 (within ITL budget) over worker 3.
    const d = try reg.route(baseReq(131_072));
    try std.testing.expectEqual(@as(u32, 1), d.disaggregated.prefill_worker_id);
    try std.testing.expectEqual(@as(u32, 4), d.disaggregated.decode_worker_id);

    // 60K prompt + 8K completion budget exceeds worker 2's 64K max_seq_len -> skips worker 2.
    var req_budget = baseReq(60_000);
    req_budget.max_output_tokens = 8_192;
    const d_budget = try reg.route(req_budget);
    try std.testing.expectEqual(@as(u32, 1), d_budget.disaggregated.prefill_worker_id);
    try std.testing.expectEqual(@as(u32, 4), d_budget.disaggregated.decode_worker_id);

    // Overflowing prompt_tokens + max_output_tokens fails closed with NoCompatibleWorker.
    var req_overflow = baseReq(std.math.maxInt(u64));
    req_overflow.max_output_tokens = 1;
    try std.testing.expectError(error.NoCompatibleWorker, reg.route(req_overflow));
}

test "registry gates audio requests on supports_audio capability" {
    const alloc = std.testing.allocator;
    var reg = WorkerRegistry.init(alloc, .{ .pd_threshold_tokens = 32_768 });
    defer reg.deinit();

    var no_audio = baseCaps(true);
    no_audio.supports_audio = false;
    var yes_audio = baseCaps(true);
    yes_audio.supports_audio = true;

    try reg.upsertWorker(.{ .id = 1, .role = .prefill, .capabilities = no_audio, .health = .{ .free_kv_bytes = 50_000_000_000 } });
    try reg.upsertWorker(.{ .id = 2, .role = .decode, .capabilities = no_audio, .health = .{ .free_kv_bytes = 50_000_000_000 } });
    try reg.upsertWorker(.{ .id = 3, .role = .decode, .capabilities = yes_audio, .health = .{ .free_kv_bytes = 20_000_000_000 } });

    var req = baseReq(65_536);
    req.requires_audio = true;
    const d = try reg.route(req);
    try std.testing.expectEqual(@as(u32, 3), d.local.worker_id);
    try std.testing.expectEqual(LocalReason.audio_local_only, d.local.reason);

    // When no healthy worker supports audio, fail closed with NoCompatibleWorker.
    try reg.upsertWorker(.{ .id = 3, .role = .decode, .capabilities = no_audio, .health = .{ .free_kv_bytes = 20_000_000_000 } });
    try std.testing.expectError(error.NoCompatibleWorker, reg.route(req));
}
