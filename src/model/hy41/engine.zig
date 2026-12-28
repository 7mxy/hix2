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
    tp_world: u32 = 4,
    ep_world: u32 = 4,
    kv_i8: bool = false,
    speculator_mode: spec.SpeculatorMode = .auto,
    engram_cache_rows_per_layer: usize = 65_536, // ~12 MiB/layer userspace LRU default
    served_model_name: []const u8 = "hy41-flash",
};

pub const Hy41Telemetry = struct {
    prefill_tokens: u64 = 0,
    decode_tokens: u64 = 0,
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
            "{{\"prefill_tokens\":{d},\"decode_tokens\":{d},\"engram_hits\":{d},\"engram_misses\":{d}," ++
                "\"engram_hit_rate\":{d:.4},\"engram_bytes_read\":{d},\"engram_stall_ms\":{d:.3}," ++
                "\"engram_bcast_bytes\":{d},\"dfly_verify_steps\":{d},\"dfly_proposed\":{d}," ++
                "\"dfly_accepted\":{d},\"dfly_accept_rate\":{d:.4},\"kfd_evicted_ms_delta\":{d}," ++
                "\"graph_hits\":{d},\"graph_misses\":{d}}}",
            .{
                self.prefill_tokens,
                self.decode_tokens,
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

pub const PendingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    history: std.ArrayList(u32) = .empty,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    generated: usize = 0,
    processed: usize = 0,
    last_accepted_slot: u32 = 0,
    cancelled: bool = false,
};

pub const Hy41Engine = struct {
    allocator: std.mem.Allocator,
    cfg: EngineConfig,
    model_cfg: hy_cfg.Hy41Config,
    plan: hy_weights.TpEpShardPlan,
    dfly: hy_dfly.Dfly21State,
    runtime: ?*hy_runner.Hy41Runtime = null,
    owns_runtime: bool = false,
    telemetry: Hy41Telemetry = .{},
    next_req_id: u64 = 1,
    queue: std.ArrayList(PendingReq) = .empty,
    ready_deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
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
        const self = try allocator.create(Hy41Engine);
        self.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .model_cfg = model_cfg,
            .plan = plan,
            .dfly = hy_dfly.Dfly21State.init(model_cfg.dfly, dfly_on),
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
        if (self.runtime != null and self.step_hook == null) {
            if (sampling.temperature > 0.0 or sampling.top_p < 1.0 or sampling.top_k > 0) {
                return error.UnsupportedNonGreedySampling;
            }
        }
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
        return id;
    }

    fn vtCancel(ptr: *anyopaque, req_id: u64) bool {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        for (self.queue.items) |*r| {
            if (r.req_id == req_id and !r.cancelled) {
                r.cancelled = true;
                return true;
            }
        }
        return false;
    }

    fn vtStep(ptr: *anyopaque) anyerror!bool {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        if (self.queue.items.len == 0) return false;
        var req = &self.queue.items[0];
        if (req.cancelled) {
            req.history.deinit(self.allocator);
            self.allocator.free(req.prompt_tokens);
            _ = self.queue.orderedRemove(0);
            return self.queue.items.len > 0;
        }
        const was_prefill = (req.generated == 0);
        const max_toks = self.effectiveMaxTokens(req.prompt_tokens.len, req.sampling.max_tokens);
        if (self.step_hook == null and self.runtime != null) {
            const rt = self.runtime.?;
            if (!was_prefill and self.dfly.enabled and rt.hasDfly21() and req.generated + 1 < max_toks and req.processed < self.cfg.max_seq_len and rt.max_batch >= hy_dfly.MAX_BLOCK_SIZE) {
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
                    try rt.forwardGreedyAll(
                        verify_in[0 .. n_draft + 1],
                        req.history.items[0 .. req.history.items.len - 1],
                        anchor_pos,
                        target_argmax[0 .. n_draft + 1],
                        true,
                        false,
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
                        });
                        try req.history.append(self.allocator, tok);
                        req.generated = next_generated;
                        req.processed += 1;
                        self.telemetry.decode_tokens += 1;
                        if (done) break;
                    }
                    if (done) {
                        req.history.deinit(self.allocator);
                        self.allocator.free(req.prompt_tokens);
                        _ = self.queue.orderedRemove(0);
                    }
                    return true;
                }
            }
        }
        const tok: u32 = if (self.step_hook) |hook| blk: {
            break :blk try hook(self, req);
        } else if (self.runtime) |rt| blk: {
            if (req.generated == 0) {
                var pos: usize = 0;
                var last_tok: [1]u32 = .{0};
                while (pos < req.prompt_tokens.len) {
                    const chunk_len = @min(req.prompt_tokens.len - pos, @as(usize, rt.max_batch));
                    const chunk = req.prompt_tokens[pos .. pos + chunk_len];
                    try rt.forwardGreedyAll(chunk, req.history.items, @intCast(pos), &last_tok, pos + chunk_len == req.prompt_tokens.len, true);
                    try req.history.appendSlice(self.allocator, chunk);
                    pos += chunk_len;
                }
                req.processed = req.prompt_tokens.len;
                req.last_accepted_slot = rt.last_target_row;
                break :blk last_tok[0];
            } else {
                const last_in = req.history.items[req.history.items.len - 1];
                var next_tok: [1]u32 = .{0};
                try rt.forwardGreedyAll(&.{last_in}, req.history.items[0 .. req.history.items.len - 1], @intCast(req.processed), &next_tok, true, true);
                req.processed += 1;
                req.last_accepted_slot = 0;
                break :blk next_tok[0];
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
        });
        if (self.runtime != null and self.step_hook == null) {
            try req.history.append(self.allocator, tok);
        }
        if (was_prefill) self.telemetry.prefill_tokens += req.prompt_tokens.len;
        if (!self.dfly.enabled) self.dfly.recordDisabledStep();
        req.generated = next_generated;
        self.telemetry.decode_tokens += 1;
        if (done) {
            req.history.deinit(self.allocator);
            self.allocator.free(req.prompt_tokens);
            _ = self.queue.orderedRemove(0);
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
        const eff_active_cap: usize = if (self.runtime != null and self.step_hook == null) 1 else self.cfg.max_active_seqs;
        return .{
            .active_requests = @min(self.queue.items.len, eff_active_cap),
            .waiting_requests = if (self.queue.items.len > eff_active_cap) self.queue.items.len - eff_active_cap else 0,
            .max_active_seqs = eff_active_cap,
            .tp_world = self.plan.tp_world,
            .total_prefill_tokens_computed = self.telemetry.prefill_tokens,
            .total_decode_steps = self.telemetry.decode_tokens,
            .total_spec_steps = self.dfly.telemetry.verify_steps,
            .total_spec_proposed = self.dfly.telemetry.proposed_tokens,
            .total_spec_accepted = self.dfly.telemetry.accepted_tokens,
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

    fn vtClearRadixCache(_: *anyopaque) void {}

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
