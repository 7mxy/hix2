//! DeepSeek-V4.1-Flash continuous-batching `EngineBackend` for Metal / ROCm.
//!
//! Uses resident per-layer `VramArena` weights (`DeepSeek41Weights`), a shared
//! scratch `Runner`, and per-slot `KvState` (SWA-128 window + compressed
//! `main_kv`/`index_k` cache). Supports greedy on-GPU argmax and host
//! temperature/top-k/top-p sampling, plus exact continuation prefix reuse.

const std = @import("std");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const model_config = @import("../../loader/model_config.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const ds41_weights = @import("weights.zig");
const ds41_runner = @import("runner.zig");

pub const max_batch_slots: usize = 8;

pub const EngineConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 2048,
    max_active_seqs: usize = 4,
    prefill_nax_min_m: u32 = 16,
    nax_row_chunk: u32 = 5120,
    allow_no_engram: bool = false,
    served_model_name: []const u8 = "deepseek41",
};

const WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

const Slot = struct {
    slot_idx: usize,
    kv: ds41_runner.KvState,
    in_use: bool = false,
    req_id: u64 = 0,
    history: std.ArrayList(u32) = .empty,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    orig_prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: usize = 0,
    cached_prompt_tokens: usize = 0,
    pending_first_tok: ?u32 = null,
    prng_state: u64 = 0x517cc1b727220a95,
    last_used: u64 = 0,
};

pub const DeepSeek41Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: EngineConfig,
    w: ds41_weights.DeepSeek41Weights,
    rn: ds41_runner.Runner,
    logits_host: []f32,

    slots: []Slot,
    waiting: std.ArrayList(WaitingReq) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    tick: u64 = 1,
    pf_cursor: usize = 0,
    rr_cursor: usize = 0,
    last_step_was_prefill: bool = false,
    eos: backend_mod.EosSet = .{},

    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        model_dir: []const u8,
        mc_in: model_config.ModelConfig,
        cfg: EngineConfig,
        out_log: anytype,
    ) !*DeepSeek41Engine {
        const eng = try allocator.create(DeepSeek41Engine);
        errdefer allocator.destroy(eng);

        var mc = mc_in;
        if (mc.arch != .deepseek41) return error.UnsupportedModelArchitecture;
        ds41_runner.validateRunnerConfig(&mc, cfg.allow_no_engram) catch |err| {
            if (err == error.UnsupportedEngramLayers) {
                try out_log.print("Error: deepseek41 checkpoint sets engram_layer_mask=0x{x} (Engram layers unsupported in base Metal PR); pass --allow-no-engram to run body-only\n", .{mc.engram_layer_mask});
            } else if (err == error.UnsupportedQuantMethod) {
                try out_log.print("Error: deepseek41 Metal runtime supports HI2 v6.x checkpoints only (got quant={s})\n", .{@tagName(mc.quant_format)});
            } else {
                try out_log.print("Error: deepseek41 checkpoint geometry unsupported ({s})\n", .{@errorName(err)});
            }
            return err;
        };

        var w = try ds41_weights.loadFromDir(allocator, io, device, mem_kind, model_dir, mc, out_log);
        errdefer w.deinit();

        const rcfg = ds41_runner.RunnerConfig{
            .max_seq_len = cfg.max_seq_len,
            .max_chunk = cfg.max_chunk,
            .prefill_nax_min_m = cfg.prefill_nax_min_m,
            .nax_row_chunk = cfg.nax_row_chunk,
            .allow_no_engram = cfg.allow_no_engram,
        };
        var rn = try ds41_runner.Runner.init(allocator, io, device, q, sig, hsaco_dir, mem_kind, &w, rcfg);
        errdefer rn.deinit();

        const logits_host = try allocator.alloc(f32, w.mc.vocab_size);
        errdefer allocator.free(logits_host);

        const n_slots = @max(@as(usize, 1), @min(cfg.max_active_seqs, max_batch_slots));
        const slots = try allocator.alloc(Slot, n_slots);
        errdefer allocator.free(slots);
        var slots_inited: usize = 0;
        errdefer {
            for (slots[0..slots_inited]) |*sl| {
                sl.history.deinit(allocator);
                sl.kv.deinit(device);
            }
        }
        for (slots, 0..) |*sl, i| {
            sl.* = .{
                .slot_idx = i,
                .kv = try ds41_runner.KvState.init(device, mem_kind, &w.mc, rcfg),
            };
            slots_inited += 1;
        }

        eng.* = .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .w = w,
            .rn = rn,
            .logits_host = logits_host,
            .slots = slots,
        };
        // Point runner weights pointer at eng.w (pinned on heap).
        eng.rn.w = &eng.w;
        if (mc.eosTokenSlice().len > 0) eng.eos.set(mc.eosTokenSlice());
        return eng;
    }

    pub fn deinit(self: *DeepSeek41Engine) void {
        for (self.waiting.items) |wr| self.allocator.free(wr.prompt_tokens);
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| {
            sl.history.deinit(self.allocator);
            sl.kv.deinit(self.device);
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.logits_host);
        self.rn.deinit();
        self.w.deinit();
        self.allocator.destroy(self);
    }

    pub fn setEosTokens(self: *DeepSeek41Engine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn backend(self: *DeepSeek41Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(DeepSeek41Engine, self);
    }

    pub fn enqueue(
        self: *DeepSeek41Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (images.len > 0) return error.UnsupportedMultimodal;
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.PromptTooLong;
        const rid = self.next_req_id;
        self.next_req_id += 1;
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        try self.waiting.append(self.allocator, .{
            .req_id = rid,
            .prompt_tokens = copy,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        return rid;
    }

    pub fn cancelRequest(self: *DeepSeek41Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, i| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(i);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                sl.in_use = false;
                sl.pending_first_tok = null;
                sl.processed_pos = 0; // Invalidate prefix cache when cancelled mid-flight
                sl.history.clearRetainingCapacity();
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    fn commonPrefix(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        var i: usize = 0;
        while (i < n and a[i] == b[i]) i += 1;
        return i;
    }

    fn admitWaiting(self: *DeepSeek41Engine) !void {
        while (self.waiting.items.len > 0) {
            const wr0 = self.waiting.items[0];
            // Exact-continuation prefix hit: an idle slot whose `processed_pos` tokens
            // match `wr0.prompt_tokens[0..processed_pos]` exactly (leaving at least 1
            // uncached prompt token so forwardStep computes the next logits).
            var hit_slot: ?*Slot = null;
            var hit_len: usize = 0;
            for (self.slots) |*sl| {
                if (sl.in_use or sl.processed_pos == 0) continue;
                if (sl.processed_pos < wr0.prompt_tokens.len and sl.processed_pos <= sl.history.items.len) {
                    const cp = commonPrefix(sl.history.items[0..sl.processed_pos], wr0.prompt_tokens);
                    if (cp == sl.processed_pos and cp > hit_len) {
                        hit_slot = sl;
                        hit_len = cp;
                    }
                }
            }

            var tgt: ?*Slot = hit_slot;
            if (tgt == null) {
                var best_lru: u64 = std.math.maxInt(u64);
                for (self.slots) |*sl| {
                    if (sl.in_use) continue;
                    const key: u64 = if (sl.processed_pos == 0) 0 else sl.last_used;
                    if (key < best_lru) {
                        best_lru = key;
                        tgt = sl;
                    }
                }
            }
            const sl = tgt orelse break;
            const wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);

            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.orig_prompt_len = wr.prompt_tokens.len;
            sl.generated_count = 0;
            sl.pending_first_tok = null;
            sl.prng_state = if (wr.sampling.seed != 0) blk: {
                const mixed = util.common.splitmix64Mix(wr.sampling.seed);
                break :blk if (mixed == wr.sampling.seed) (mixed ^ 0x9E3779B97F4A7C15) else mixed;
            } else (0x517cc1b727220a95 ^ wr.req_id);
            self.tick += 1;
            sl.last_used = self.tick;

            if (hit_slot == sl and hit_len > 0) {
                sl.cached_prompt_tokens = hit_len;
                self.total_radix_hits += 1;
                self.total_prefill_tokens_saved += hit_len;
            } else {
                sl.processed_pos = 0;
                sl.cached_prompt_tokens = 0;
            }
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
        }
    }

    fn pickNextToken(self: *DeepSeek41Engine, sl: *Slot, greedy_tok: u32) !u32 {
        if (sl.sampling.temperature <= 0.0) return greedy_tok;
        try self.rn.readLastLogits(self.logits_host);
        const u: f32 = @floatCast(util.sampling.nextPrngU01(&sl.prng_state, sl.sampling.seed));
        return util.sampling.sampleFromLogits(self.logits_host, sl.sampling, 0.0, u);
    }

    fn finishSlot(self: *DeepSeek41Engine, sl: *Slot, tok: ?u32, reason: []const u8) !void {
        sl.in_use = false;
        self.tick += 1;
        sl.last_used = self.tick;
        self.total_requests_completed += 1;
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok orelse 0,
            .emit_text = (tok != null),
            .finished = true,
            .finish_reason = reason,
            .prompt_tokens = sl.orig_prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
    }

    fn stepDecodeTurn(self: *DeepSeek41Engine) !bool {
        const n = self.slots.len;
        for (0..n) |off| {
            const idx = (self.rr_cursor + off) % n;
            const sl = &self.slots[idx];
            if (!sl.in_use) continue;
            if (sl.processed_pos < sl.orig_prompt_len) continue;
            if (sl.processed_pos >= sl.history.items.len) continue;

            const in_tok = sl.history.items[sl.processed_pos .. sl.processed_pos + 1];
            const greedy = try self.rn.forwardStep(&sl.kv, in_tok, @intCast(sl.processed_pos));
            sl.processed_pos += 1;
            self.total_decode_steps += 1;

            const tok = try self.pickNextToken(sl, greedy);
            sl.generated_count += 1;
            self.rr_cursor = (idx + 1) % n;

            const is_eos = self.eos.contains(sl.eos_token_id, tok);
            const max_hit = (sl.sampling.max_tokens > 0 and sl.generated_count >= sl.sampling.max_tokens) or
                (sl.processed_pos + 1 >= self.cfg.max_seq_len);
            if (is_eos or max_hit) {
                try self.finishSlot(sl, tok, if (is_eos) "stop" else "length");
            } else {
                try sl.history.append(self.allocator, tok);
                try self.deltas.append(self.allocator, .{
                    .req_id = sl.req_id,
                    .token_id = tok,
                    .emit_text = true,
                    .finished = false,
                    .finish_reason = "",
                    .prompt_tokens = sl.orig_prompt_len,
                    .completion_tokens = sl.generated_count,
                    .cached_prompt_tokens = sl.cached_prompt_tokens,
                });
            }
            return true;
        }
        return false;
    }

    fn stepPrefillTurn(self: *DeepSeek41Engine) !bool {
        const n = self.slots.len;
        for (0..n) |off| {
            const idx = (self.pf_cursor + off) % n;
            const sl = &self.slots[idx];
            if (!sl.in_use or sl.processed_pos >= sl.orig_prompt_len) continue;
            const rem = sl.orig_prompt_len - sl.processed_pos;
            const chunk = @min(rem, self.cfg.max_chunk);
            const toks = sl.history.items[sl.processed_pos .. sl.processed_pos + chunk];
            const greedy = try self.rn.forwardStep(&sl.kv, toks, @intCast(sl.processed_pos));
            sl.processed_pos += chunk;
            self.total_prefill_tokens_computed += chunk;
            self.pf_cursor = (idx + 1) % n;

            if (sl.processed_pos == sl.orig_prompt_len) {
                if (sl.sampling.max_tokens == 0) {
                    sl.generated_count = 0;
                    try self.finishSlot(sl, null, "length");
                } else {
                    const tok = try self.pickNextToken(sl, greedy);
                    sl.generated_count = 1;
                    const is_eos = self.eos.contains(sl.eos_token_id, tok);
                    const max_hit = (sl.generated_count >= sl.sampling.max_tokens) or
                        (sl.processed_pos + 1 >= self.cfg.max_seq_len);
                    if (is_eos or max_hit) {
                        try self.finishSlot(sl, tok, if (is_eos) "stop" else "length");
                    } else {
                        try sl.history.append(self.allocator, tok);
                        try self.deltas.append(self.allocator, .{
                            .req_id = sl.req_id,
                            .token_id = tok,
                            .emit_text = true,
                            .finished = false,
                            .finish_reason = "",
                            .prompt_tokens = sl.orig_prompt_len,
                            .completion_tokens = sl.generated_count,
                            .cached_prompt_tokens = sl.cached_prompt_tokens,
                        });
                    }
                }
            }
            return true;
        }
        return false;
    }

    pub fn step(self: *DeepSeek41Engine) !bool {
        try self.admitWaiting();

        // Alternate prefill and decode turns when both exist so queued short requests
        // cannot starve active decode slots or other prefill slots.
        if (self.last_step_was_prefill) {
            if (try self.stepDecodeTurn()) {
                self.last_step_was_prefill = false;
                return true;
            }
            if (try self.stepPrefillTurn()) {
                self.last_step_was_prefill = true;
                return true;
            }
        } else {
            if (try self.stepPrefillTurn()) {
                self.last_step_was_prefill = true;
                return true;
            }
            if (try self.stepDecodeTurn()) {
                self.last_step_was_prefill = false;
                return true;
            }
        }

        return false;
    }

    pub fn takeDeltas(self: *DeepSeek41Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const out = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return out;
    }

    pub fn hasActiveWork(self: *const DeepSeek41Engine) bool {
        if (self.waiting.items.len > 0) return true;
        for (self.slots) |sl| {
            if (sl.in_use) return true;
        }
        return false;
    }

    pub fn snapshotMetrics(self: *const DeepSeek41Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) active += 1;
        }
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = 1,
            .total_radix_hits = self.total_radix_hits,
            .total_prefill_tokens_saved = self.total_prefill_tokens_saved,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
        };
    }

    pub fn modelInfo(self: *const DeepSeek41Engine) backend_mod.ModelInfo {
        return .{
            .arch = .deepseek41,
            .quant_format = self.w.mc.quant_format,
            .chat_template = .deepseek41,
            .vocab_size = self.w.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .moe_topk_active = self.w.mc.num_experts_per_tok,
            .moe_topk_trained = self.w.mc.num_experts_per_tok,
        };
    }

    pub fn clearRadixCache(self: *DeepSeek41Engine) void {
        for (self.slots) |*sl| {
            if (!sl.in_use) {
                sl.processed_pos = 0;
                sl.history.clearRetainingCapacity();
            }
        }
    }
};

test "deepseek41 finishSlot emits zero-token completion when tok is null" {
    const allocator = std.testing.allocator;
    var eng: DeepSeek41Engine = undefined;
    eng.allocator = allocator;
    eng.tick = 1;
    eng.total_requests_completed = 0;
    eng.deltas = .empty;
    defer eng.deltas.deinit(allocator);

    var sl = Slot{
        .slot_idx = 0,
        .kv = undefined,
        .in_use = true,
        .req_id = 7,
        .orig_prompt_len = 5,
        .generated_count = 0,
        .cached_prompt_tokens = 2,
    };
    try eng.finishSlot(&sl, null, "length");
    try std.testing.expect(!sl.in_use);
    try std.testing.expectEqual(@as(usize, 1), eng.deltas.items.len);
    try std.testing.expect(!eng.deltas.items[0].emit_text);
    try std.testing.expect(eng.deltas.items[0].finished);
    try std.testing.expectEqual(@as(u32, 0), eng.deltas.items[0].token_id);
    try std.testing.expectEqual(@as(usize, 0), eng.deltas.items[0].completion_tokens);
    try std.testing.expectEqualStrings("length", eng.deltas.items[0].finish_reason);
}
