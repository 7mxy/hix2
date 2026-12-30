//! Hy4.1-Flash-INT4 + DFly2.1 continuous-batching `EngineBackend` (`TP=4`/`EP=4`).
//!
//! Coordinates:
//!   - Rank-0 disk-backed Engram async gather (`engram_disk.zig` + `engram_prefetch.zig`)
//!     submitted BEFORE layer 0, then P2P broadcast (`12 KiB/tok` across 4 layers) to ranks 1..3.
//!   - Hybrid Sparse (12 layers, top-2048 over `r=4` compressed IndexPool) + SWA-512 ring (30 layers)
//!     MLA latent KV cache (FP16 or INT8 modes; `DFly2.1` adds `0` extra KV).
//!   - `DFly2.1` 8-token verify (7 spec tokens) with clean `--speculator none` bypass.
//!   - Full PR C telemetry (`engram_hits`, `engram_misses`, `engram_bytes_read`,
//!     `engram_stall_ms`, `dfly_proposed`, `dfly_accepted`, `kfd_evicted_ms_delta`).

const std = @import("std");
const util = @import("util");
const model_config = @import("../../loader/model_config.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const spec = @import("../../spec/spec.zig");
const backend_mod = @import("../backend.zig");
const hy_cfg = @import("config.zig");
const hy_weights = @import("weights.zig");
const hy_engram = @import("engram_disk.zig");
const hy_dfly = @import("dfly21.zig");
const hy_runner = @import("runner.zig");

pub const ENGRAM_BYTES_PER_TOK_TOTAL: usize = 4 * 2 * 8 * 96 * 2; // 12,288 B (12 KiB/tok)

pub const EngineConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 2048,
    max_active_seqs: usize = 4,
    /// Optional per-rank KV VRAM budget in bytes (0 = caller-managed / unbounded).
    kv_budget_bytes: u64 = 0,
    tp_world: u32 = 4,
    ep_world: u32 = 4,
    kv_i8: bool = false,
    speculator_mode: spec.SpeculatorMode = .auto,
    engram_cache_rows_per_layer: usize = 65_536, // ~12 MiB/layer userspace LRU default
    served_model_name: []const u8 = "hy41-flash",
    steer_file: ?[]const u8 = null,
    steer_alpha: ?f32 = null,
    steer_layers: ?[]const u8 = null,
    steer_allow_hook_mismatch: bool = false,
    steer_vram_bytes: usize = 0,
};

/// Result of VRAM + runner-capability gating for Hy4.1 continuous-batching slots.
pub const KvBudgetDecision = struct {
    admitted_slots: usize,
    kv_bytes_per_seq: u64,
    available_kv_bytes: u64,
    runner_kv_slots: usize,
    capped_by_runner: bool,
    capped_by_vram: bool,
};

/// Compute the safe `max_active_seqs` admission cap from per-rank usable VRAM,
/// exact model weight/scratch/slack estimates, and `runner_kv_slots`.
/// When `runner_kv_slots == 1` (current flat KV buffer in `runner.zig`), clamps
/// safely to 1 to prevent memory aliasing while still reporting `available_kv_bytes`.
pub fn computeMaxActiveSeqsForVram(
    model_cfg: *const hy_cfg.Hy41Config,
    tp_world: u32,
    usable_vram_bytes: u64,
    max_seq_len: u32,
    max_chunk: u32,
    kv_i8: bool,
    dfly_enabled: bool,
    requested_max_active_seqs: usize,
    runner_kv_slots: usize,
) !KvBudgetDecision {
    const req_cap: usize = @max(@as(usize, 1), requested_max_active_seqs);
    const runner_cap: usize = @max(@as(usize, 1), runner_kv_slots);
    const kv_elem: u64 = if (kv_i8) 1 else 2;
    const idx_elem: u64 = if (kv_i8) 1 else 2;
    const scale_per_row: u64 = if (kv_i8) 2 else 0;
    const sparse_n: u64 = model_cfg.sparseLayerCount();
    const swa_n: u64 = if (model_cfg.num_hidden_layers > sparse_n) model_cfg.num_hidden_layers - sparse_n else 0;
    const scale_bytes = (sparse_n * @as(u64, max_seq_len) + swa_n * @as(u64, model_cfg.sliding_window)) * scale_per_row;
    const kv_per_seq: u64 = @as(u64, max_seq_len) * model_cfg.kvBytesPerToken(kv_elem, idx_elem) +
        model_cfg.swaRingBytes(kv_elem) +
        scale_bytes;

    if (usable_vram_bytes == 0) {
        return .{
            .admitted_slots = @min(req_cap, runner_cap),
            .kv_bytes_per_seq = kv_per_seq,
            .available_kv_bytes = 0,
            .runner_kv_slots = runner_cap,
            .capped_by_runner = req_cap > runner_cap,
            .capped_by_vram = false,
        };
    }

    const plan = try hy_weights.TpEpShardPlan.init(model_cfg, tp_world, 0, tp_world, 0);
    const base_budget = hy_weights.estimateRankVramBudget(
        model_cfg,
        &plan,
        usable_vram_bytes,
        max_seq_len,
        1,
        kv_elem,
        idx_elem,
        dfly_enabled,
    );
    const scratch_need: u64 = @intCast(hy_runner.Hy41Runtime.estimateScratchBytes(model_cfg, tp_world, max_seq_len, max_chunk));
    const reserve: u64 = @max(
        hy_runner.Hy41Runtime.BASE_HEADROOM_RESERVE_BYTES,
        scratch_need + hy_runner.Hy41Runtime.KV_ARENA_SLACK_BYTES + hy_runner.Hy41Runtime.WEIGHT_ARENA_SLACK_BYTES,
    );
    const resident_no_kv = base_budget.total_resident_bytes;
    const overhead = resident_no_kv +| reserve;
    const available_kv: u64 = usable_vram_bytes -| overhead;
    const vram_slots: usize = if (kv_per_seq > 0) @intCast(available_kv / kv_per_seq) else 1;
    const vram_fit: usize = @max(@as(usize, 1), vram_slots);
    const admitted: usize = @min(@min(req_cap, vram_fit), runner_cap);

    return .{
        .admitted_slots = admitted,
        .kv_bytes_per_seq = kv_per_seq,
        .available_kv_bytes = available_kv,
        .runner_kv_slots = runner_cap,
        .capped_by_vram = (vram_slots < req_cap) and (vram_slots <= runner_cap),
        .capped_by_runner = (runner_cap < req_cap) and (runner_cap < vram_fit),
    };
}

pub const Hy41Telemetry = struct {
    prefill_tokens: u64 = 0,
    prefill_tokens_saved: u64 = 0,
    decode_tokens: u64 = 0,
    radix_hits: u64 = 0,
    radix_evictions: u64 = 0,
    requests_completed: u64 = 0,
    requests_cancelled: u64 = 0,
    preemptions: u64 = 0,
    engram_hits: u64 = 0,
    engram_misses: u64 = 0,
    engram_bytes_read: u64 = 0,
    engram_stall_ns: u64 = 0,
    engram_bcast_bytes: u64 = 0,
    kfd_evicted_ms_delta: u64 = 0,
    graph_hits: u64 = 0,
    graph_misses: u64 = 0,
    dfly: hy_dfly.Dfly21Telemetry = .{},

    pub fn engramHitRate(self: Hy41Telemetry) f64 {
        const tot = self.engram_hits + self.engram_misses;
        if (tot == 0) return 0.0;
        return @as(f64, @floatFromInt(self.engram_hits)) / @as(f64, @floatFromInt(tot));
    }

    pub fn engramStallMs(self: Hy41Telemetry) f64 {
        return @as(f64, @floatFromInt(self.engram_stall_ns)) / 1_000_000.0;
    }

    pub fn formatJson(self: Hy41Telemetry, allocator: std.mem.Allocator) ![]u8 {
        return std.fmt.allocPrint(
            allocator,
            "{{\"prefill_tokens\":{d},\"prefill_tokens_saved\":{d},\"decode_tokens\":{d}," ++
                "\"radix_hits\":{d},\"radix_evictions\":{d}," ++
                "\"requests_completed\":{d},\"requests_cancelled\":{d}," ++
                "\"engram_hits\":{d},\"engram_misses\":{d}," ++
                "\"engram_hit_rate\":{d:.4},\"engram_bytes_read\":{d},\"engram_stall_ms\":{d:.3}," ++
                "\"engram_bcast_bytes\":{d},\"dfly_verify_steps\":{d},\"dfly_proposed\":{d}," ++
                "\"dfly_accepted\":{d},\"dfly_accept_rate\":{d:.4},\"kfd_evicted_ms_delta\":{d}," ++
                "\"graph_hits\":{d},\"graph_misses\":{d}}}",
            .{
                self.prefill_tokens,
                self.prefill_tokens_saved,
                self.decode_tokens,
                self.radix_hits,
                self.radix_evictions,
                self.requests_completed,
                self.requests_cancelled,
                self.engram_hits,
                self.engram_misses,
                self.engramHitRate(),
                self.engram_bytes_read,
                self.engramStallMs(),
                self.engram_bcast_bytes,
                self.dfly.verify_steps,
                self.dfly.proposed_tokens,
                self.dfly.accepted_tokens,
                self.dfly.acceptRate(),
                self.kfd_evicted_ms_delta,
                self.graph_hits,
                self.graph_misses,
            },
        );
    }
};

/// Wire header for rank-0 disk-Engram -> ranks 1..3 P2P broadcast (`12 KiB/tok` payload follows).
/// Always serialized in explicit little-endian wire order (24 bytes).
pub const EngramBroadcastHeader = extern struct {
    pub const MAGIC: u32 = 0x4859_454E; // "HYEN"
    pub const WIRE_BYTES: usize = 24;

    magic: u32 = MAGIC,
    num_tokens: u32,
    num_layers: u32,
    cols_per_layer: u32,
    row_bytes: u32,
    pad0: u32 = 0,

    pub fn layerBytes(self: EngramBroadcastHeader) !usize {
        const a = try std.math.mul(usize, self.num_tokens, self.cols_per_layer);
        return std.math.mul(usize, a, self.row_bytes);
    }

    pub fn payloadBytes(self: EngramBroadcastHeader) !usize {
        const lb = try self.layerBytes();
        return std.math.mul(usize, lb, self.num_layers);
    }

    pub fn writeTo(self: EngramBroadcastHeader, dst: []u8) !void {
        if (dst.len < WIRE_BYTES) return error.BroadcastHeaderBufferTooSmall;
        std.mem.writeInt(u32, dst[0..4], self.magic, .little);
        std.mem.writeInt(u32, dst[4..8], self.num_tokens, .little);
        std.mem.writeInt(u32, dst[8..12], self.num_layers, .little);
        std.mem.writeInt(u32, dst[12..16], self.cols_per_layer, .little);
        std.mem.writeInt(u32, dst[16..20], self.row_bytes, .little);
        std.mem.writeInt(u32, dst[20..24], self.pad0, .little);
    }

    pub fn readFrom(src: []const u8) !EngramBroadcastHeader {
        if (src.len < WIRE_BYTES) return error.TruncatedBroadcastFrame;
        return .{
            .magic = std.mem.readInt(u32, src[0..4], .little),
            .num_tokens = std.mem.readInt(u32, src[4..8], .little),
            .num_layers = std.mem.readInt(u32, src[8..12], .little),
            .cols_per_layer = std.mem.readInt(u32, src[12..16], .little),
            .row_bytes = std.mem.readInt(u32, src[16..20], .little),
            .pad0 = std.mem.readInt(u32, src[20..24], .little),
        };
    }
};

/// Pack gathered BF16 Engram rows across all 4 layers into one contiguous P2P broadcast frame.
pub fn packEngramBroadcastFrame(
    allocator: std.mem.Allocator,
    num_tokens: u32,
    num_layers: u32,
    cols_per_layer: u32,
    row_bytes: u32,
    per_layer_rows: []const []const u8,
) ![]u8 {
    if (per_layer_rows.len != num_layers) return error.LayerCountMismatch;
    const hdr = EngramBroadcastHeader{
        .num_tokens = num_tokens,
        .num_layers = num_layers,
        .cols_per_layer = cols_per_layer,
        .row_bytes = row_bytes,
    };
    const layer_bytes = try hdr.layerBytes();
    const payload_bytes = try std.math.mul(usize, layer_bytes, num_layers);
    const total_bytes = try std.math.add(usize, EngramBroadcastHeader.WIRE_BYTES, payload_bytes);
    const out = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(out);
    try hdr.writeTo(out[0..EngramBroadcastHeader.WIRE_BYTES]);
    var off: usize = EngramBroadcastHeader.WIRE_BYTES;
    for (per_layer_rows) |rows| {
        if (rows.len != layer_bytes) return error.LayerPayloadSizeMismatch;
        @memcpy(out[off .. off + layer_bytes], rows);
        off += layer_bytes;
    }
    return out;
}

/// Unpack a rank-0 Engram broadcast frame and return header + slice for `layer_slot`.
pub fn unpackEngramLayerSlice(frame: []const u8, layer_slot: usize) !struct { hdr: EngramBroadcastHeader, rows: []const u8 } {
    const hdr = try EngramBroadcastHeader.readFrom(frame);
    if (hdr.magic != EngramBroadcastHeader.MAGIC) return error.BadBroadcastMagic;
    if (layer_slot >= hdr.num_layers) return error.InvalidLayerSlot;
    const layer_bytes = try hdr.layerBytes();
    const payload_bytes = try std.math.mul(usize, layer_bytes, hdr.num_layers);
    const expected = try std.math.add(usize, EngramBroadcastHeader.WIRE_BYTES, payload_bytes);
    if (frame.len < expected) return error.TruncatedBroadcastFrame;
    if (frame.len != expected) return error.BroadcastFrameTrailingBytes;
    const layer_off = try std.math.mul(usize, layer_slot, layer_bytes);
    const start = try std.math.add(usize, EngramBroadcastHeader.WIRE_BYTES, layer_off);
    const end = try std.math.add(usize, start, layer_bytes);
    return .{ .hdr = hdr, .rows = frame[start..end] };
}

/// Bounded longest-common-prefix cache tracker for Hy4.1's resident KV sequence.
/// Tracks committed token positions (`history[0..processed]`) up to `max_cached_tokens`.
/// Because `Hy41Runtime` uses a flat SWA-512 ring + `idx_tail`, live GPU reuse passes
/// `require_full_match = true` (exact continuation only); divergent prefixes invalidate
/// the cached entry on overwrite.
pub const PrefixCache = struct {
    tokens: std.ArrayList(u32) = .empty,
    steer_salt: u128 = 0,
    max_cached_tokens: usize,

    pub fn init(max_cached_tokens: usize) PrefixCache {
        return .{ .max_cached_tokens = max_cached_tokens };
    }

    pub fn deinit(self: *PrefixCache, allocator: std.mem.Allocator) void {
        self.tokens.deinit(allocator);
    }

    pub fn cachedLen(self: *const PrefixCache) usize {
        return self.tokens.items.len;
    }

    /// Return the reusable prefix token count, always leaving at least 1 trailing
    /// prompt token (`prompt.len -| 1`) so fresh logits are computed.
    pub fn matchPrefix(self: *const PrefixCache, prompt: []const u32, require_full_match: bool) usize {
        return self.matchPrefixSalted(prompt, require_full_match, 0);
    }

    pub fn matchPrefixSalted(self: *const PrefixCache, prompt: []const u32, require_full_match: bool, steer_salt: u128) usize {
        if (prompt.len <= 1 or self.tokens.items.len == 0 or self.steer_salt != steer_salt) return 0;
        const max_match = @min(self.tokens.items.len, prompt.len - 1);
        if (require_full_match) {
            if (self.tokens.items.len > max_match) return 0;
            if (std.mem.eql(u32, self.tokens.items, prompt[0..self.tokens.items.len])) {
                return self.tokens.items.len;
            }
            return 0;
        }
        var lcp: usize = 0;
        while (lcp < max_match and self.tokens.items[lcp] == prompt[lcp]) : (lcp += 1) {}
        return lcp;
    }

    pub fn record(self: *PrefixCache, allocator: std.mem.Allocator, committed: []const u32) !void {
        return self.recordSalted(allocator, committed, 0);
    }

    pub fn recordSalted(self: *PrefixCache, allocator: std.mem.Allocator, committed: []const u32, steer_salt: u128) !void {
        const keep = @min(committed.len, self.max_cached_tokens);
        self.tokens.clearRetainingCapacity();
        self.steer_salt = steer_salt;
        if (keep == 0) return;
        try self.tokens.appendSlice(allocator, committed[0..keep]);
    }

    pub fn invalidate(self: *PrefixCache) bool {
        self.steer_salt = 0;
        if (self.tokens.items.len == 0) return false;
        self.tokens.clearRetainingCapacity();
        return true;
    }
};

pub const PendingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    history: std.ArrayList(u32) = .empty,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    cached_prompt_tokens: usize = 0,
    prefix_checked: bool = false,
    has_kv_state: bool = false,
    slot_id: ?usize = null,
    generated: usize = 0,
    processed: usize = 0,
    /// When non-zero, a preempted GPU request must re-prefill `history[0..reprefill_len]`
    /// (`prompt_tokens ++ already_emitted`) before emitting `generated + 1` (zero duplicates).
    reprefill_len: usize = 0,
    last_accepted_slot: u32 = 0,
    cancelled: bool = false,
};

pub const Hy41Engine = struct {
    /// `src/model/hy41/runner.zig` allocates one flat `kv_va[li]`, `idx_k[li]`,
    /// `idx_recent[li]`, `idx_tail[li]`, and `logits_f32` buffer per rank with no
    /// per-slot/block-table offset. Live GPU execution is therefore clamped to 1
    /// active KV sequence until `runner.zig` kernels gain slot-indexed KV.
    pub const RUNNER_KV_SLOTS: usize = 1;

    allocator: std.mem.Allocator,
    cfg: EngineConfig,
    model_cfg: hy_cfg.Hy41Config,
    plan: hy_weights.TpEpShardPlan,
    dfly: hy_dfly.Dfly21State,
    runtime: ?*hy_runner.Hy41Runtime = null,
    owns_runtime: bool = false,
    telemetry: Hy41Telemetry = .{},
    prefix_cache: PrefixCache,
    slot_table: []?u64,
    rr_cursor: usize = 0,
    next_req_id: u64 = 1,
    queue: std.ArrayList(PendingReq) = .empty,
    ready_deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    host_logits: []f32 = &.{},
    step_hook: ?*const fn (ctx: *Hy41Engine, req: *PendingReq) anyerror!u32 = null,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: EngineConfig,
        model_cfg: hy_cfg.Hy41Config,
        tp_rank: u32,
        ep_rank: u32,
    ) !*Hy41Engine {
        try model_cfg.validate();
        const plan = try hy_weights.TpEpShardPlan.init(&model_cfg, cfg.tp_world, tp_rank, cfg.ep_world, ep_rank);
        const dfly_on = (cfg.speculator_mode != .none);
        const slot_cap: usize = @max(@as(usize, 1), cfg.max_active_seqs);
        const slot_table = try allocator.alloc(?u64, slot_cap);
        @memset(slot_table, null);
        errdefer allocator.free(slot_table);
        const self = try allocator.create(Hy41Engine);
        self.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .model_cfg = model_cfg,
            .plan = plan,
            .dfly = hy_dfly.Dfly21State.init(model_cfg.dfly, dfly_on),
            .prefix_cache = PrefixCache.init(cfg.max_seq_len),
            .slot_table = slot_table,
        };
        return self;
    }

    pub fn deinit(self: *Hy41Engine) void {
        if (self.owns_runtime) {
            if (self.runtime) |rt| rt.deinit();
        }
        for (self.queue.items) |*r| {
            r.history.deinit(self.allocator);
            self.allocator.free(r.prompt_tokens);
        }
        self.queue.deinit(self.allocator);
        self.ready_deltas.deinit(self.allocator);
        self.prefix_cache.deinit(self.allocator);
        self.allocator.free(self.slot_table);
        if (self.host_logits.len > 0) self.allocator.free(self.host_logits);
        self.allocator.destroy(self);
    }

    pub fn asBackend(self: *Hy41Engine) backend_mod.EngineBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    pub fn kvBytesPerSeq(self: *const Hy41Engine) u64 {
        const kv_elem: u64 = if (self.cfg.kv_i8) 1 else 2;
        const idx_elem: u64 = if (self.cfg.kv_i8) 1 else 2;
        const scale_per_row: u64 = if (self.cfg.kv_i8) 2 else 0;
        const sparse_n: u64 = self.model_cfg.sparseLayerCount();
        const swa_n: u64 = if (self.model_cfg.num_hidden_layers > sparse_n) self.model_cfg.num_hidden_layers - sparse_n else 0;
        const scale_bytes = (sparse_n * @as(u64, self.cfg.max_seq_len) + swa_n * @as(u64, self.model_cfg.sliding_window)) * scale_per_row;
        return @as(u64, self.cfg.max_seq_len) * self.model_cfg.kvBytesPerToken(kv_elem, idx_elem) +
            self.model_cfg.swaRingBytes(kv_elem) +
            scale_bytes;
    }

    pub fn snapshotTelemetry(self: *const Hy41Engine) Hy41Telemetry {
        var t = self.telemetry;
        if (self.runtime) |rt| {
            t.engram_hits = rt.stats.engram_hits;
            t.engram_misses = rt.stats.engram_misses;
            t.engram_bytes_read = rt.stats.engram_bytes_read;
            t.engram_stall_ns = rt.stats.engram_stall_ns;
            t.engram_bcast_bytes = rt.stats.engram_bcast_bytes;
            t.kfd_evicted_ms_delta = rt.stats.kfd_evicted_ms_delta;
            t.graph_hits = rt.stats.graph_hits;
            t.graph_misses = rt.stats.graph_misses;
        }
        t.dfly = self.dfly.telemetry;
        return t;
    }

    /// Effective max generated tokens bounded by both `requested` and `max_seq_len`
    /// so decode never calls `forwardGreedyAll` past position `max_seq_len - 1`.
    pub fn effectiveMaxTokens(self: *const Hy41Engine, prompt_len: usize, requested: u32) usize {
        const req_max: usize = if (requested > 0) requested else 1;
        const ctx_cap: usize = self.cfg.max_seq_len;
        if (prompt_len >= ctx_cap) return 1;
        return @min(req_max, (ctx_cap - prompt_len) + 1);
    }

    /// Validate sampling parameters accepted by Hy4.1.
    /// Rejects only malformed floats; greedy (`temperature <= 0` or `top_k == 1`)
    /// and non-greedy (`temperature > 0`, `top_p`, `top_k`) are both supported.
    pub fn validateSampling(sampling: api.SamplingParams) !void {
        if (std.math.isNan(sampling.temperature) or sampling.temperature < 0.0) {
            return error.InvalidSamplingTemperature;
        }
        if (std.math.isNan(sampling.top_p) or sampling.top_p < 0.0 or sampling.top_p > 1.0) {
            return error.InvalidSamplingTopP;
        }
    }

    /// Sample one token from full-vocab FP32 logits using the repo-standard
    /// deterministic/seeded sampler (`util.sampling`). Keeps the exact greedy
    /// argmax fast path when `temperature <= 0.0` or `top_k == 1`.
    pub fn sampleLogitsForReq(logits: []const f32, sampling: api.SamplingParams, step_idx: u64) u32 {
        if (logits.len == 0) return 0;
        if (util.sampling.isGreedy(sampling)) {
            return util.sampling.argmaxRawLogits(logits).idx;
        }
        const rand_u: f64 = util.sampling.randU01FromSeed(sampling.seed, step_idx);
        return util.sampling.sampleFromLogits(logits, sampling, 0.0, rand_u);
    }

    /// Gather TP-sharded `logits_f32` row `row` across all ranks into `self.host_logits`
    /// without modifying `runner.zig`. Only called on non-greedy requests.
    pub fn gatherLogitsFromRuntime(self: *Hy41Engine, rt: *hy_runner.Hy41Runtime, row: usize) ![]const f32 {
        const vocab_size: usize = self.model_cfg.vocab_size;
        if (self.host_logits.len != vocab_size) {
            const buf = try self.allocator.alloc(f32, vocab_size);
            if (self.host_logits.len > 0) self.allocator.free(self.host_logits);
            self.host_logits = buf;
        }
        @memset(self.host_logits, -std.math.inf(f32));
        for (rt.ranks) |*rc| {
            const lv_start: usize = rc.weights.plan.local_vocab_start;
            const lv_count: usize = rc.weights.plan.local_vocab_count;
            if (lv_start + lv_count > vocab_size) return error.VocabShardOutOfBounds;
            const row_byte_off = try std.math.mul(usize, row, lv_count * @sizeOf(f32));
            const src_off = try std.math.add(usize, rc.logits_f32.offset, row_byte_off);
            const dst_bytes = std.mem.sliceAsBytes(self.host_logits[lv_start .. lv_start + lv_count]);
            try rt.device.copyD2H(dst_bytes, rc.scratch_arena.buf, src_off);
        }
        return self.host_logits;
    }

    pub fn effectiveActiveCap(self: *const Hy41Engine) usize {
        const runner_cap: usize = if (self.runtime != null and self.step_hook == null)
            RUNNER_KV_SLOTS
        else
            @max(@as(usize, 1), self.cfg.max_active_seqs);
        return @min(self.slot_table.len, runner_cap);
    }

    pub fn activeSlotCount(self: *const Hy41Engine) usize {
        const cap = self.effectiveActiveCap();
        var count: usize = 0;
        for (self.slot_table[0..cap]) |entry| {
            if (entry != null) count += 1;
        }
        return count;
    }

    pub fn admittedKvBytes(self: *const Hy41Engine) u64 {
        return @as(u64, self.activeSlotCount()) *| self.kvBytesPerSeq();
    }

    fn findQueueIdxByReqId(self: *const Hy41Engine, req_id: u64) ?usize {
        for (self.queue.items, 0..) |r, idx| {
            if (r.req_id == req_id) return idx;
        }
        return null;
    }

    fn admitWaiting(self: *Hy41Engine) void {
        const cap = self.effectiveActiveCap();
        const per_seq = self.kvBytesPerSeq();
        for (self.queue.items) |*req| {
            if (req.slot_id != null or req.cancelled) continue;
            const active = self.activeSlotCount();
            if (active >= cap) break;
            if (self.cfg.kv_budget_bytes > 0) {
                const next_bytes = (@as(u64, active) + 1) *| per_seq;
                if (next_bytes > self.cfg.kv_budget_bytes) {
                    if (active > 0) break;
                    // Guarantee forward progress for at least 1 slot by evicting idle prefix cache.
                    self.invalidatePrefixCache();
                }
            }
            for (0..cap) |s| {
                if (self.slot_table[s] == null) {
                    self.slot_table[s] = req.req_id;
                    req.slot_id = s;
                    break;
                }
            }
        }
    }

    fn selectNextActiveQueueIdx(self: *Hy41Engine) ?usize {
        const cap = self.effectiveActiveCap();
        if (cap == 0) return null;
        for (0..cap) |offset| {
            const s = (self.rr_cursor + offset) % cap;
            if (self.slot_table[s]) |rid| {
                if (self.findQueueIdxByReqId(rid)) |qi| {
                    self.rr_cursor = (s + 1) % cap;
                    return qi;
                }
                self.slot_table[s] = null;
            }
        }
        return null;
    }

    /// Preemptively evict an occupied slot and hand it to the next waiting request.
    /// Moves the evicted request to the back of the FIFO queue, never resets `generated`
    /// (preserving exact `max_tokens` bounds and preventing duplicate emitted tokens),
    /// and schedules lossless re-prefill of `prompt ++ emitted` when GPU history exists.
    pub fn evictSlot(self: *Hy41Engine, slot_idx: usize) bool {
        if (slot_idx >= self.slot_table.len) return false;
        const rid = self.slot_table[slot_idx] orelse return false;
        self.slot_table[slot_idx] = null;
        if (self.findQueueIdxByReqId(rid)) |qi| {
            var req = self.queue.orderedRemove(qi);
            const had_kv = req.has_kv_state;
            req.slot_id = null;
            req.has_kv_state = false;
            req.prefix_checked = false;
            req.cached_prompt_tokens = 0;
            req.processed = 0;
            req.last_accepted_slot = 0;
            if (req.generated > 0 and req.history.items.len >= req.prompt_tokens.len + req.generated) {
                // Keep exact `prompt ++ already_emitted` so resume re-prefills without re-emitting.
                req.reprefill_len = req.prompt_tokens.len + req.generated;
            } else if (req.generated == 0) {
                req.reprefill_len = 0;
                req.history.clearRetainingCapacity();
            } else {
                // Non-runtime/hook path: `generated` is already preserved without KV replay.
                req.reprefill_len = 0;
            }
            // Capacity is guaranteed >= len + 1 immediately after orderedRemove.
            self.queue.appendAssumeCapacity(req);
            if (had_kv and self.effectiveActiveCap() == 1) {
                self.invalidatePrefixCache();
            }
            self.telemetry.preemptions += 1;
            self.admitWaiting();
        }
        return true;
    }

    fn vtEnqueue(
        ptr: *anyopaque,
        prompt_tokens: []const u32,
        _: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) anyerror!u64 {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        if (prompt_tokens.len == 0 or prompt_tokens.len > self.cfg.max_seq_len) {
            return error.PromptExceedsMaxSeqLen;
        }
        try validateSampling(sampling);
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        const id = self.next_req_id;
        self.next_req_id += 1;
        try self.queue.append(self.allocator, .{
            .req_id = id,
            .prompt_tokens = copy,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        self.admitWaiting();
        return id;
    }

    fn effectiveSteerCacheSalt(self: *const Hy41Engine, req_alpha: ?f32) u128 {
        const rt = self.runtime orelse return 0;
        const st = if (rt.steer) |*s| s else return 0;
        return st.cacheSalt(req_alpha, null);
    }

    fn invalidatePrefixCache(self: *Hy41Engine) void {
        if (self.prefix_cache.invalidate()) {
            self.telemetry.radix_evictions += 1;
        }
    }

    fn preparePrefixForReq(self: *Hy41Engine, req: *PendingReq) !void {
        if (req.prefix_checked) return;
        if (req.reprefill_len > 0) {
            if (self.activeSlotCount() <= 1) self.invalidatePrefixCache();
            req.cached_prompt_tokens = 0;
            req.prefix_checked = true;
            req.has_kv_state = true;
            return;
        }
        const require_full = (self.runtime != null and self.step_hook == null);
        const steer_salt = self.effectiveSteerCacheSalt(req.sampling.steer_alpha);
        const cached = self.prefix_cache.matchPrefixSalted(req.prompt_tokens, require_full, steer_salt);
        if (cached < self.prefix_cache.cachedLen() and self.activeSlotCount() <= 1) {
            self.invalidatePrefixCache();
        }
        req.cached_prompt_tokens = cached;
        req.prefix_checked = true;
        if (cached > 0) {
            try req.history.appendSlice(self.allocator, req.prompt_tokens[0..cached]);
            req.processed = cached;
            self.telemetry.radix_hits += 1;
            self.telemetry.prefill_tokens_saved += cached;
        }
        req.has_kv_state = true;
    }

    fn removePendingAt(self: *Hy41Engine, idx: usize) void {
        var req = self.queue.orderedRemove(idx);
        if (req.slot_id) |sid| {
            if (sid < self.slot_table.len and self.slot_table[sid] == req.req_id) {
                self.slot_table[sid] = null;
            }
        }
        req.history.deinit(self.allocator);
        self.allocator.free(req.prompt_tokens);
    }

    fn dropPendingDeltasForReq(self: *Hy41Engine, req_id: u64) void {
        var w: usize = 0;
        for (self.ready_deltas.items) |d| {
            if (d.req_id != req_id) {
                self.ready_deltas.items[w] = d;
                w += 1;
            }
        }
        self.ready_deltas.shrinkRetainingCapacity(w);
    }

    fn cancelPendingAt(self: *Hy41Engine, idx: usize) void {
        const req_id = self.queue.items[idx].req_id;
        const had_kv = self.queue.items[idx].has_kv_state;
        self.removePendingAt(idx);
        self.dropPendingDeltasForReq(req_id);
        if (had_kv) {
            self.invalidatePrefixCache();
        }
        self.telemetry.requests_cancelled += 1;
        self.admitWaiting();
    }

    fn vtCancel(ptr: *anyopaque, req_id: u64) bool {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        for (self.queue.items, 0..) |r, idx| {
            if (r.req_id == req_id) {
                self.cancelPendingAt(idx);
                return true;
            }
        }
        return false;
    }

    fn vtStep(ptr: *anyopaque) anyerror!bool {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        self.admitWaiting();
        const q_idx = self.selectNextActiveQueueIdx() orelse return false;
        var req = &self.queue.items[q_idx];
        if (req.cancelled) {
            self.cancelPendingAt(q_idx);
            return self.queue.items.len > 0;
        }
        const was_prefill = (req.generated == 0);
        if (was_prefill or (req.reprefill_len > 0 and !req.prefix_checked)) {
            try self.preparePrefixForReq(req);
        }
        const is_greedy = util.sampling.isGreedy(req.sampling);
        const max_toks = self.effectiveMaxTokens(req.prompt_tokens.len, req.sampling.max_tokens);
        const req_steer_salt = self.effectiveSteerCacheSalt(req.sampling.steer_alpha);
        if (self.step_hook == null and self.runtime != null) {
            const rt = self.runtime.?;
            if (!was_prefill and req.reprefill_len == 0 and is_greedy and self.dfly.enabled and rt.hasDfly21() and req.generated + 1 < max_toks and req.processed < self.cfg.max_seq_len and rt.max_batch >= hy_dfly.MAX_BLOCK_SIZE) {
                const last_in = req.history.items[req.history.items.len - 1];
                const anchor_pos: u32 = @intCast(req.processed);
                var draft_buf: [hy_dfly.MAX_SPEC_TOKENS]u32 = @splat(0);
                const max_verify_draft = @min(hy_dfly.MAX_SPEC_TOKENS, (self.cfg.max_seq_len - req.processed) -| 1);
                const n_draft = if (max_verify_draft > 0) try rt.draftDfly21(last_in, anchor_pos, req.last_accepted_slot, &self.dfly, draft_buf[0..max_verify_draft]) else 0;
                if (n_draft > 0) {
                    var verify_in: [hy_dfly.MAX_BLOCK_SIZE]u32 = @splat(0);
                    verify_in[0] = last_in;
                    @memcpy(verify_in[1 .. 1 + n_draft], draft_buf[0..n_draft]);
                    var target_argmax: [hy_dfly.MAX_BLOCK_SIZE]u32 = @splat(0);
                    try rt.forwardGreedyAllSteered(
                        verify_in[0 .. n_draft + 1],
                        req.history.items[0 .. req.history.items.len - 1],
                        anchor_pos,
                        target_argmax[0 .. n_draft + 1],
                        true,
                        false,
                        req.sampling.steer_alpha,
                    );
                    const outcome = try self.dfly.verifyGreedy(anchor_pos, draft_buf[0..n_draft], target_argmax[0 .. n_draft + 1]);
                    try rt.commitSpecTail(anchor_pos, outcome.emit_count);
                    req.last_accepted_slot = outcome.accepted_count;
                    var done = false;
                    for (0..outcome.emit_count) |ei| {
                        const tok = outcome.emit_tokens[ei];
                        const next_generated = req.generated + 1;
                        const hit_eos = (req.eos_token_id != null and tok == req.eos_token_id.?) or tok == self.model_cfg.eos_token_id;
                        done = hit_eos or next_generated >= max_toks;
                        try self.ready_deltas.append(self.allocator, .{
                            .req_id = req.req_id,
                            .token_id = tok,
                            .finished = done,
                            .finish_reason = if (hit_eos) "stop" else if (done) "length" else "",
                            .prompt_tokens = req.prompt_tokens.len,
                            .completion_tokens = next_generated,
                            .cached_prompt_tokens = req.cached_prompt_tokens,
                        });
                        try req.history.append(self.allocator, tok);
                        req.generated = next_generated;
                        req.processed += 1;
                        self.telemetry.decode_tokens += 1;
                        if (done) break;
                    }
                    try self.prefix_cache.recordSalted(self.allocator, req.history.items[0..@min(req.processed, req.history.items.len)], req_steer_salt);
                    if (done) {
                        self.telemetry.requests_completed += 1;
                        self.removePendingAt(q_idx);
                        self.admitWaiting();
                    }
                    return true;
                }
            }
        }
        const tok: u32 = if (self.step_hook) |hook| blk: {
            const t = try hook(self, req);
            if (req.cancelled) {
                self.cancelPendingAt(q_idx);
                return self.queue.items.len > 0;
            }
            break :blk t;
        } else if (self.runtime) |rt| blk: {
            if (req.reprefill_len > 0) {
                // Re-prefill `prompt ++ already_emitted` chunk-by-chunk without duplicating history or deltas.
                const pos = req.processed;
                const remaining = req.reprefill_len - pos;
                const chunk_len = @min(remaining, @as(usize, rt.max_batch));
                const chunk = req.history.items[pos .. pos + chunk_len];
                const is_last_chunk = (pos + chunk_len == req.reprefill_len);
                var last_tok: [1]u32 = .{0};
                try rt.forwardGreedyAllSteered(chunk, req.history.items[0..pos], @intCast(pos), &last_tok, is_last_chunk, true, req.sampling.steer_alpha);
                req.processed = pos + chunk_len;
                self.telemetry.prefill_tokens += chunk_len;
                try self.prefix_cache.recordSalted(self.allocator, req.history.items[0..req.processed], req_steer_salt);
                if (!is_last_chunk) {
                    return true;
                }
                req.reprefill_len = 0;
                req.last_accepted_slot = rt.last_target_row;
                if (is_greedy) break :blk last_tok[0];
                const full_logits = try self.gatherLogitsFromRuntime(rt, 0);
                break :blk sampleLogitsForReq(full_logits, req.sampling, req.generated);
            } else if (req.generated == 0) {
                // Incremental single-chunk prefill so vtCancel can preempt between chunks.
                const pos = req.processed;
                const remaining = req.prompt_tokens.len - pos;
                const chunk_len = @min(remaining, @as(usize, rt.max_batch));
                const chunk = req.prompt_tokens[pos .. pos + chunk_len];
                const is_last_chunk = (pos + chunk_len == req.prompt_tokens.len);
                var last_tok: [1]u32 = .{0};
                try rt.forwardGreedyAllSteered(chunk, req.history.items, @intCast(pos), &last_tok, is_last_chunk, true, req.sampling.steer_alpha);
                try req.history.appendSlice(self.allocator, chunk);
                req.processed = pos + chunk_len;
                self.telemetry.prefill_tokens += chunk_len;
                try self.prefix_cache.recordSalted(self.allocator, req.history.items[0..req.processed], req_steer_salt);
                if (!is_last_chunk) {
                    return true;
                }
                req.last_accepted_slot = rt.last_target_row;
                if (is_greedy) break :blk last_tok[0];
                const full_logits = try self.gatherLogitsFromRuntime(rt, 0);
                break :blk sampleLogitsForReq(full_logits, req.sampling, req.generated);
            } else {
                const last_in = req.history.items[req.history.items.len - 1];
                var next_tok: [1]u32 = .{0};
                try rt.forwardGreedyAllSteered(&.{last_in}, req.history.items[0 .. req.history.items.len - 1], @intCast(req.processed), &next_tok, true, true, req.sampling.steer_alpha);
                req.processed += 1;
                req.last_accepted_slot = 0;
                if (is_greedy) break :blk next_tok[0];
                const full_logits = try self.gatherLogitsFromRuntime(rt, 0);
                break :blk sampleLogitsForReq(full_logits, req.sampling, req.generated);
            }
        } else return error.GpuBackendNotAttached;
        const next_generated = req.generated + 1;
        const hit_eos = (req.eos_token_id != null and tok == req.eos_token_id.?) or tok == self.model_cfg.eos_token_id;
        const done = hit_eos or next_generated >= max_toks;
        try self.ready_deltas.append(self.allocator, .{
            .req_id = req.req_id,
            .token_id = tok,
            .finished = done,
            .finish_reason = if (hit_eos) "stop" else if (done) "length" else "",
            .prompt_tokens = req.prompt_tokens.len,
            .completion_tokens = next_generated,
            .cached_prompt_tokens = req.cached_prompt_tokens,
        });
        if (self.runtime != null and self.step_hook == null) {
            try req.history.append(self.allocator, tok);
            try self.prefix_cache.recordSalted(self.allocator, req.history.items[0..@min(req.processed, req.history.items.len)], req_steer_salt);
        } else if (was_prefill) {
            self.telemetry.prefill_tokens += req.prompt_tokens.len - req.cached_prompt_tokens;
        }
        if (!self.dfly.enabled) self.dfly.recordDisabledStep();
        req.generated = next_generated;
        self.telemetry.decode_tokens += 1;
        if (done) {
            if (self.step_hook != null) {
                try self.prefix_cache.recordSalted(self.allocator, req.prompt_tokens, req_steer_salt);
            }
            self.telemetry.requests_completed += 1;
            self.removePendingAt(q_idx);
            self.admitWaiting();
        }
        return true;
    }

    fn vtTakeDeltas(ptr: *anyopaque, allocator: std.mem.Allocator) anyerror![]backend_mod.TokenDelta {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        const out = try allocator.alloc(backend_mod.TokenDelta, self.ready_deltas.items.len);
        @memcpy(out, self.ready_deltas.items);
        self.ready_deltas.clearRetainingCapacity();
        return out;
    }

    fn vtHasActiveWork(ptr: *const anyopaque) bool {
        const self: *const Hy41Engine = @ptrCast(@alignCast(ptr));
        return self.queue.items.len > 0 or self.ready_deltas.items.len > 0;
    }

    fn vtSnapshotMetrics(ptr: *const anyopaque) api.EngineMetricsSnapshot {
        const self: *const Hy41Engine = @ptrCast(@alignCast(ptr));
        const eff_active_cap = self.effectiveActiveCap();
        const active = self.activeSlotCount();
        return .{
            .active_requests = active,
            .waiting_requests = self.queue.items.len -| active,
            .max_active_seqs = eff_active_cap,
            .tp_world = self.plan.tp_world,
            .kv_blocks_free = eff_active_cap -| active,
            .kv_blocks_total = eff_active_cap,
            .total_radix_hits = self.telemetry.radix_hits,
            .total_radix_evictions = self.telemetry.radix_evictions,
            .total_prefill_tokens_saved = self.telemetry.prefill_tokens_saved,
            .total_prefill_tokens_computed = self.telemetry.prefill_tokens,
            .total_decode_steps = self.telemetry.decode_tokens,
            .total_spec_steps = self.dfly.telemetry.verify_steps,
            .total_spec_proposed = self.dfly.telemetry.proposed_tokens,
            .total_spec_accepted = self.dfly.telemetry.accepted_tokens,
            .total_preemptions = self.telemetry.preemptions,
            .total_requests_completed = self.telemetry.requests_completed,
            .total_requests_cancelled = self.telemetry.requests_cancelled,
        };
    }

    fn vtModelInfo(ptr: *const anyopaque) backend_mod.ModelInfo {
        const self: *const Hy41Engine = @ptrCast(@alignCast(ptr));
        return .{
            .arch = .hy41,
            .quant_format = .mxfp4,
            .chat_template = .chatml,
            .vocab_size = self.model_cfg.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .eos_token_ids = .{ self.model_cfg.eos_token_id, 0, 0, 0 },
            .eos_token_count = 1,
            .image_token_id = self.model_cfg.image_token_id,
            .supports_vision = false,
            .is_real_weights = (self.runtime != null),
            .moe_topk_active = self.model_cfg.num_experts_per_tok,
            .moe_topk_trained = self.model_cfg.num_experts_per_tok,
        };
    }

    fn vtClearRadixCache(ptr: *anyopaque) void {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        self.invalidatePrefixCache();
    }

    fn vtFormatProfileJson(ptr: *const anyopaque, allocator: std.mem.Allocator) anyerror!?[]u8 {
        const self: *const Hy41Engine = @ptrCast(@alignCast(ptr));
        return try self.snapshotTelemetry().formatJson(allocator);
    }

    const vtable = backend_mod.EngineBackend.VTable{
        .enqueue = vtEnqueue,
        .cancelRequest = vtCancel,
        .step = vtStep,
        .takeDeltas = vtTakeDeltas,
        .hasActiveWork = vtHasActiveWork,
        .snapshotMetrics = vtSnapshotMetrics,
        .modelInfo = vtModelInfo,
        .clearRadixCache = vtClearRadixCache,
        .formatProfileJson = vtFormatProfileJson,
    };
};

// Re-export Engram helper so PR C uses one import.
pub const EngramDiskTable = hy_engram.DiskEngramTable;

test "Hy41Engine non-greedy sampling: greedy fast path, deterministic seed, top_k and top_p filtering" {
    const allocator = std.testing.allocator;
    const cfg = hy_cfg.Hy41Config.initDefault();
    const eng = try Hy41Engine.init(allocator, .{ .speculator_mode = .none }, cfg, 0, 0);
    defer eng.deinit();

    // Non-greedy requests are accepted at enqueue (no UnsupportedNonGreedySampling).
    const be = eng.asBackend();
    const id_ng = try be.enqueue(&.{ 1, 2, 3 }, &.{}, .{
        .max_tokens = 4,
        .temperature = 0.8,
        .top_p = 0.9,
        .top_k = 4,
        .seed = 0xCAFE_BABE,
    }, null);
    try std.testing.expect(id_ng > 0);

    // Invalid floats are still rejected cleanly.
    try std.testing.expectError(error.InvalidSamplingTemperature, be.enqueue(&.{1}, &.{}, .{ .temperature = -0.1 }, null));
    try std.testing.expectError(error.InvalidSamplingTemperature, be.enqueue(&.{1}, &.{}, .{ .temperature = std.math.nan(f32) }, null));
    try std.testing.expectError(error.InvalidSamplingTopP, be.enqueue(&.{1}, &.{}, .{ .top_p = 1.5 }, null));
    try std.testing.expectError(error.InvalidSamplingTopP, be.enqueue(&.{1}, &.{}, .{ .top_p = -0.2 }, null));

    const logits = [_]f32{ -10.0, 5.0, 4.9, 4.8, -5.0, 0.0, -8.0, 1.0 };
    // Greedy fast path: temperature <= 0 or top_k == 1 always picks exact argmax (index 1).
    try std.testing.expectEqual(@as(u32, 1), Hy41Engine.sampleLogitsForReq(&logits, .{ .temperature = 0.0, .top_k = 4, .top_p = 0.5 }, 0));
    try std.testing.expectEqual(@as(u32, 1), Hy41Engine.sampleLogitsForReq(&logits, .{ .temperature = 1.2, .top_k = 1, .top_p = 0.5 }, 3));

    // Seeded sampling is strictly deterministic for identical (seed, step_idx).
    const sp = api.SamplingParams{ .temperature = 1.0, .top_p = 0.95, .top_k = 3, .seed = 12345 };
    var saw_non_argmax = false;
    for (0..32) |step| {
        const a = Hy41Engine.sampleLogitsForReq(&logits, sp, step);
        const b = Hy41Engine.sampleLogitsForReq(&logits, sp, step);
        try std.testing.expectEqual(a, b);
        // top_k=3 on this array admits only indices {1, 2, 3}.
        try std.testing.expect(a == 1 or a == 2 or a == 3);
        if (a != 1) saw_non_argmax = true;
    }
    try std.testing.expect(saw_non_argmax);

    // Tight nucleus top_p=0.5 on peaked logits keeps mass strictly within top candidates.
    const peaked = [_]f32{ 0.0, 10.0, 9.5, 0.0, -2.0, -2.0 };
    const sp_p = api.SamplingParams{ .temperature = 0.7, .top_p = 0.5, .top_k = 0, .seed = 777 };
    for (0..16) |step| {
        const tok = Hy41Engine.sampleLogitsForReq(&peaked, sp_p, step);
        try std.testing.expectEqual(@as(u32, 1), tok);
    }
}

test "Hy41Engine preemptive vtCancel cleans queued, active, and mid-step requests immediately" {
    const allocator = std.testing.allocator;
    const cfg = hy_cfg.Hy41Config.initDefault();
    const eng = try Hy41Engine.init(allocator, .{ .max_seq_len = 64, .max_active_seqs = 1, .speculator_mode = .none }, cfg, 0, 0);
    defer eng.deinit();

    const Hook = struct {
        fn next(_: *Hy41Engine, req: *PendingReq) anyerror!u32 {
            // Simulate async cancel arriving mid-step on request 3.
            if (req.req_id == 3 and req.generated == 1) req.cancelled = true;
            return 42;
        }
    };
    eng.step_hook = Hook.next;

    const be = eng.asBackend();
    const r1 = try be.enqueue(&.{ 1, 2, 3, 4 }, &.{}, .{ .max_tokens = 4 }, null);
    const r2 = try be.enqueue(&.{ 1, 2, 5, 6 }, &.{}, .{ .max_tokens = 4 }, null);
    const r3 = try be.enqueue(&.{ 7, 8, 9, 10 }, &.{}, .{ .max_tokens = 4 }, null);

    // Cancel queued request (index 1) immediately — must shrink queue before it ever reaches index 0.
    try std.testing.expect(be.cancelRequest(r2));
    try std.testing.expect(!be.cancelRequest(r2));
    try std.testing.expectEqual(@as(usize, 2), eng.queue.items.len);
    try std.testing.expectEqual(@as(u64, 1), be.snapshotMetrics().total_requests_cancelled);

    // Step active r1 once (emits delta), then cancel r1 immediately — must purge unsent delta & invalidate KV.
    try std.testing.expect(try be.step());
    try std.testing.expectEqual(@as(usize, 1), eng.ready_deltas.items.len);
    try std.testing.expect(be.cancelRequest(r1));
    try std.testing.expectEqual(@as(usize, 0), eng.ready_deltas.items.len);
    try std.testing.expectEqual(@as(usize, 1), eng.queue.items.len);
    try std.testing.expectEqual(@as(u64, 2), be.snapshotMetrics().total_requests_cancelled);

    // Seed prefix cache, then run r3: step 0 emits token, step 1 triggers mid-step cancel & invalidates cache.
    try eng.prefix_cache.record(allocator, &.{ 7, 8 });
    try std.testing.expect(try be.step());
    const d3 = try be.takeDeltas(allocator);
    defer allocator.free(d3);
    try std.testing.expectEqual(@as(usize, 1), d3.len);
    try std.testing.expectEqual(r3, d3[0].req_id);
    try std.testing.expectEqual(@as(usize, 2), d3[0].cached_prompt_tokens);

    try std.testing.expect(!(try be.step()));
    try std.testing.expectEqual(@as(usize, 0), eng.queue.items.len);
    try std.testing.expectEqual(@as(usize, 0), eng.prefix_cache.cachedLen());
    try std.testing.expectEqual(@as(u64, 3), be.snapshotMetrics().total_requests_cancelled);
    try std.testing.expect(be.snapshotMetrics().total_radix_evictions >= 1);
}

test "Hy41Engine prefix cache LCP matching, full-match SWA safety, and overwrite invalidation" {
    const allocator = std.testing.allocator;
    const cfg = hy_cfg.Hy41Config.initDefault();
    const eng = try Hy41Engine.init(allocator, .{ .max_seq_len = 16, .speculator_mode = .none }, cfg, 0, 0);
    defer eng.deinit();

    // Unit-check PrefixCache bounds and require_full_match contract.
    var pc = PrefixCache.init(5);
    defer pc.deinit(allocator);
    try pc.record(allocator, &.{ 10, 20, 30, 40, 50, 60 });
    try std.testing.expectEqual(@as(usize, 5), pc.cachedLen());
    try std.testing.expectEqual(@as(usize, 3), pc.matchPrefix(&.{ 10, 20, 30, 99 }, false));
    try std.testing.expectEqual(@as(usize, 4), pc.matchPrefix(&.{ 10, 20, 30, 40, 50 }, false)); // leaves 1 trailing token
    try std.testing.expectEqual(@as(usize, 0), pc.matchPrefix(&.{ 10, 20, 30, 99 }, true));
    try std.testing.expectEqual(@as(usize, 5), pc.matchPrefix(&.{ 10, 20, 30, 40, 50, 77 }, true));

    // Engine round-trip with step_hook: turn 1 populates cache, turn 2 hits LCP, turn 3 diverges & evicts.
    const Hook = struct {
        fn next(_: *Hy41Engine, _: *PendingReq) anyerror!u32 {
            return 120_025; // immediate EOS
        }
    };
    eng.step_hook = Hook.next;
    const be = eng.asBackend();

    _ = try be.enqueue(&.{ 1, 2, 3, 4 }, &.{}, .{ .max_tokens = 2 }, null);
    try std.testing.expect(try be.step());
    const d1 = try be.takeDeltas(allocator);
    defer allocator.free(d1);
    try std.testing.expectEqual(@as(usize, 0), d1[0].cached_prompt_tokens);

    _ = try be.enqueue(&.{ 1, 2, 3, 4, 5, 6 }, &.{}, .{ .max_tokens = 2 }, null);
    try std.testing.expect(try be.step());
    const d2 = try be.takeDeltas(allocator);
    defer allocator.free(d2);
    try std.testing.expectEqual(@as(usize, 4), d2[0].cached_prompt_tokens);
    try std.testing.expectEqual(@as(u64, 1), be.snapshotMetrics().total_radix_hits);
    try std.testing.expectEqual(@as(u64, 4), be.snapshotMetrics().total_prefill_tokens_saved);
    try std.testing.expectEqual(@as(u64, 6), be.snapshotMetrics().total_prefill_tokens_computed); // 4 + (6 - 4)

    _ = try be.enqueue(&.{ 9, 8, 7 }, &.{}, .{ .max_tokens = 2 }, null);
    try std.testing.expect(try be.step());
    const d3 = try be.takeDeltas(allocator);
    defer allocator.free(d3);
    try std.testing.expectEqual(@as(usize, 0), d3[0].cached_prompt_tokens);
    try std.testing.expectEqual(@as(u64, 1), be.snapshotMetrics().total_radix_evictions);

    be.clearRadixCache();
    try std.testing.expectEqual(@as(usize, 0), eng.prefix_cache.cachedLen());
    try std.testing.expectEqual(@as(u64, 2), be.snapshotMetrics().total_radix_evictions);
}

test "Hy41Engine multi-slot continuous-batching admission, round-robin, eviction, and VRAM gating" {
    const allocator = std.testing.allocator;
    const cfg = hy_cfg.Hy41Config.initDefault();

    // VRAM gating: TP=4 INT8 KV @ 262K on 32 GiB V620 fits >= 4 slots when runner supports it,
    // clamps cleanly to 1 when runner_kv_slots == RUNNER_KV_SLOTS, and clamps under tight VRAM.
    const vram_32g: u64 = 32 * 1024 * 1024 * 1024;
    const d_multi = try computeMaxActiveSeqsForVram(&cfg, 4, vram_32g, 262_144, 256, true, true, 4, 4);
    try std.testing.expect(d_multi.admitted_slots >= 4);
    try std.testing.expect(!d_multi.capped_by_runner);
    try std.testing.expect(!d_multi.capped_by_vram);

    const d_single_runner = try computeMaxActiveSeqsForVram(&cfg, 4, vram_32g, 262_144, 256, true, true, 4, Hy41Engine.RUNNER_KV_SLOTS);
    try std.testing.expectEqual(@as(usize, 1), d_single_runner.admitted_slots);
    try std.testing.expect(d_single_runner.capped_by_runner);
    try std.testing.expect(!d_single_runner.capped_by_vram);

    const d_tight = try computeMaxActiveSeqsForVram(&cfg, 4, 24 * 1024 * 1024 * 1024, 262_144, 256, true, true, 4, 4);
    try std.testing.expect(d_tight.admitted_slots < 4);
    try std.testing.expect(d_tight.capped_by_vram);

    // Multi-slot round-robin scheduler (max_active_seqs = 4) with 6 queued requests.
    const eng = try Hy41Engine.init(allocator, .{
        .max_seq_len = 64,
        .max_active_seqs = 4,
        .speculator_mode = .none,
    }, cfg, 0, 0);
    defer eng.deinit();

    const Hook = struct {
        fn next(_: *Hy41Engine, req: *PendingReq) anyerror!u32 {
            return @intCast(100 + req.req_id);
        }
    };
    eng.step_hook = Hook.next;
    const be = eng.asBackend();

    var ids: [6]u64 = undefined;
    for (0..6) |i| {
        ids[i] = try be.enqueue(&.{ 1, 2, 3 }, &.{}, .{ .max_tokens = 2 }, null);
    }

    const snap0 = be.snapshotMetrics();
    try std.testing.expectEqual(@as(usize, 4), snap0.active_requests);
    try std.testing.expectEqual(@as(usize, 2), snap0.waiting_requests);
    try std.testing.expectEqual(@as(usize, 4), snap0.max_active_seqs);
    try std.testing.expectEqual(@as(usize, 0), snap0.kv_blocks_free);

    // First 4 steps must interleave strictly across admitted slots 0..3 (round-robin).
    for (0..4) |_| {
        try std.testing.expect(try be.step());
    }
    const round1 = try be.takeDeltas(allocator);
    defer allocator.free(round1);
    try std.testing.expectEqual(@as(usize, 4), round1.len);
    for (0..4) |i| {
        try std.testing.expectEqual(ids[i], round1[i].req_id);
        try std.testing.expect(!round1[i].finished);
    }

    // Evict slot 1 back to waiting queue: preemption counter increments, slot 1 immediately
    // hands off to waiting req 5 (ids[4]) while evicted req 2 (ids[1]) moves behind req 6 (ids[5]).
    try std.testing.expect(eng.evictSlot(1));
    try std.testing.expectEqual(@as(u64, 1), be.snapshotMetrics().total_preemptions);
    try std.testing.expectEqual(@as(usize, 4), eng.activeSlotCount());
    try std.testing.expectEqual(ids[4], eng.slot_table[1].?);

    // Drain remaining work; every single request must emit exact max_tokens (2) with no duplicates.
    var emitted_counts: [6]usize = @splat(0);
    for (round1) |d| emitted_counts[@intCast(d.req_id - 1)] += 1;
    while (try be.step()) {
        const ds = try be.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| emitted_counts[@intCast(d.req_id - 1)] += 1;
    }
    try std.testing.expectEqual(@as(u64, 6), be.snapshotMetrics().total_requests_completed);
    try std.testing.expectEqual(@as(usize, 0), eng.activeSlotCount());
    for (emitted_counts) |cnt| {
        try std.testing.expectEqual(@as(usize, 2), cnt);
    }
}

test "Hy41Engine evictSlot hands freed slot to waiter and never duplicates emitted tokens or exceeds max_tokens" {
    const allocator = std.testing.allocator;
    const cfg = hy_cfg.Hy41Config.initDefault();
    const eng = try Hy41Engine.init(allocator, .{
        .max_seq_len = 64,
        .max_active_seqs = 1,
        .speculator_mode = .none,
    }, cfg, 0, 0);
    defer eng.deinit();

    const Hook = struct {
        fn next(_: *Hy41Engine, req: *PendingReq) anyerror!u32 {
            // Distinct token per (req_id, generated) position to catch any replay/duplicate.
            return @intCast(req.req_id * 100 + req.generated);
        }
    };
    eng.step_hook = Hook.next;
    const be = eng.asBackend();

    const r1 = try be.enqueue(&.{ 1, 2, 3 }, &.{}, .{ .max_tokens = 3 }, null);
    const r2 = try be.enqueue(&.{ 4, 5, 6 }, &.{}, .{ .max_tokens = 2 }, null);
    try std.testing.expectEqual(r1, eng.slot_table[0].?);

    // Stream 1 token from r1 before preemption (token 100, completion_tokens=1).
    try std.testing.expect(try be.step());
    var r1_toks: std.ArrayList(u32) = .empty;
    defer r1_toks.deinit(allocator);
    var r2_toks: std.ArrayList(u32) = .empty;
    defer r2_toks.deinit(allocator);
    {
        const ds = try be.takeDeltas(allocator);
        defer allocator.free(ds);
        try std.testing.expectEqual(@as(usize, 1), ds.len);
        try std.testing.expectEqual(r1, ds[0].req_id);
        try std.testing.expectEqual(@as(u32, 100), ds[0].token_id);
        try r1_toks.append(allocator, ds[0].token_id);
    }

    // Evict r1 while r2 is waiting: slot 0 must immediately go to r2, and r1 moves behind r2.
    try std.testing.expect(eng.evictSlot(0));
    try std.testing.expectEqual(r2, eng.slot_table[0].?);
    try std.testing.expectEqual(@as(u64, 1), be.snapshotMetrics().total_preemptions);

    // Next step MUST run waiter r2 (not re-admit r1).
    try std.testing.expect(try be.step());
    {
        const ds = try be.takeDeltas(allocator);
        defer allocator.free(ds);
        try std.testing.expectEqual(@as(usize, 1), ds.len);
        try std.testing.expectEqual(r2, ds[0].req_id);
        try r2_toks.append(allocator, ds[0].token_id);
    }

    // Drain remaining steps: r2 finishes cleanly, then r1 resumes from generated=1 -> emits 101, 102 only.
    while (try be.step()) {
        const ds = try be.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == r1) try r1_toks.append(allocator, d.token_id);
            if (d.req_id == r2) try r2_toks.append(allocator, d.token_id);
        }
    }

    try std.testing.expectEqualSlices(u32, &.{ 100, 101, 102 }, r1_toks.items);
    try std.testing.expectEqualSlices(u32, &.{ 200, 201 }, r2_toks.items);
    try std.testing.expectEqual(@as(u64, 2), be.snapshotMetrics().total_requests_completed);
}

test "Hy41Engine PrefixCache isolates hits by steer_salt" {
    const allocator = std.testing.allocator;
    var pc = PrefixCache.init(64);
    defer pc.deinit(allocator);

    const p = [_]u32{ 10, 20, 30, 40, 50 };
    try pc.recordSalted(allocator, p[0..4], 0xAAA);
    try std.testing.expectEqual(@as(usize, 4), pc.matchPrefixSalted(&p, true, 0xAAA));
    try std.testing.expectEqual(@as(usize, 0), pc.matchPrefixSalted(&p, true, 0xBBB));
    try std.testing.expectEqual(@as(usize, 0), pc.matchPrefixSalted(&p, false, 0));
    try std.testing.expect(pc.invalidate());
    try std.testing.expectEqual(@as(u128, 0), pc.steer_salt);
}
