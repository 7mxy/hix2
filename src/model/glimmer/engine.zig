//! Continuous-batching `EngineBackend` for Muse-Glimmer-1.5 (`30B`):
//! - Native `fractional_q4` (WMMA ON/OFF), `FITQ 1.0`, and `GGUF`/`GGML` unified runner
//! - Hybrid 39x SWA-2048 + 13x Global NoPE paged KV cache
//! - Block-granular Radix prefix caching across the 13 global layers with `SteerCacheSalt`
//! - AQL-graph batched decode (`c=1..8`) with strict zero-eager enforcement
//! - Optional native `DFlash-2` (`block_size=16`, `max_draft=15`) speculative decoding
//! - Mandatory GLP v1-v4 steering runtime compatibility

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const prof_mod = @import("../../sched/prof.zig");
const types = @import("types.zig");
const runner_mod = @import("runner.zig");
const dflash2_mod = @import("dflash2.zig");

const WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

const Slot = struct {
    slot_idx: usize,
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
    steer_cache_salt: u128 = 0,
    prng_state: u64 = 0x517cc1b727220a95,
};

pub const GlimmerEngine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: types.EngineConfig,
    rn: runner_mod.Runner,
    df2: ?dflash2_mod.GlimmerDFlash2Runtime = null,
    radix: ?RadixMod.RadixTree = null,
    has_swa: bool = false,

    slots: []Slot,
    waiting: std.ArrayList(WaitingReq) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos: backend_mod.EosSet = .{},
    prefer_prefill: bool = true,

    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    total_radix_hits: u64 = 0,
    total_radix_evictions: u64 = 0,
    prof: ?*prof_mod.ProfSession = null,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        spec_path: []const u8,
        cfg: types.EngineConfig,
        kv_global_blocks: u32,
    ) !*GlimmerEngine {
        const eng = try allocator.create(GlimmerEngine);
        errdefer allocator.destroy(eng);

        var rn = try runner_mod.Runner.init(
            allocator,
            io,
            device,
            dev_idx,
            q,
            sig,
            hsaco_dir,
            mem_kind,
            spec_path,
            cfg,
            kv_global_blocks,
        );
        errdefer rn.deinit();

        var df2: ?dflash2_mod.GlimmerDFlash2Runtime = if (cfg.dflash2_model_spec) |df_spec|
            try dflash2_mod.GlimmerDFlash2Runtime.init(
                allocator,
                io,
                &rn,
                df_spec,
                cfg.max_active_seqs,
                cfg.max_seq_len,
                mem_kind,
            )
        else
            null;
        errdefer if (df2) |*d| d.deinit();

        // Track only the global full-attention layers in RadixTree (SWA-2048 layers recompute cleanly on tail).
        var global_buf: [RadixMod.MAX_TRACKED_LAYERS]usize = undefined;
        var n_global: usize = 0;
        for (rn.w.layers, 0..) |lw, li| {
            if (!lw.is_sliding and n_global < global_buf.len) {
                global_buf[n_global] = li;
                n_global += 1;
            }
        }
        const has_swa = n_global < rn.w.layers.len;
        var radix: ?RadixMod.RadixTree = if (n_global > 0 and !has_swa)
            RadixMod.RadixTree.initWithLayers(allocator, global_buf[0..n_global])
        else
            null;
        errdefer if (radix) |*r| r.deinit();

        const slots = try allocator.alloc(Slot, cfg.max_active_seqs);
        errdefer allocator.free(slots);
        for (slots, 0..) |*sl, idx| {
            sl.* = .{ .slot_idx = idx };
        }

        eng.* = .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .rn = rn,
            .df2 = df2,
            .radix = radix,
            .has_swa = has_swa,
            .slots = slots,
        };
        if (eng.rn.w.mc.eos_token_id) |eid| eng.eos.set(&.{eid});
        for (eng.rn.w.mc.eos_token_ids[0..eng.rn.w.mc.eos_token_count]) |eid| {
            var tmp: [8]u32 = undefined;
            const cur = eng.eos.count;
            @memcpy(tmp[0..cur], eng.eos.ids[0..cur]);
            tmp[cur] = eid;
            eng.eos.set(tmp[0 .. cur + 1]);
        }

        const prof_mode = prof_mod.parseProfModeEnv();
        if (prof_mode != .off) {
            if (prof_mod.ProfSession.init(allocator, device, eng.rn.q, prof_mode)) |p| {
                eng.prof = p;
            } else |_| {}
        }
        return eng;
    }

    pub fn deinit(self: *GlimmerEngine) void {
        if (self.prof) |p| p.deinit(true);
        for (self.waiting.items) |wr| self.allocator.free(wr.prompt_tokens);
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| sl.history.deinit(self.allocator);
        self.allocator.free(self.slots);
        if (self.radix) |*rt| rt.deinit();
        if (self.df2) |*d| d.deinit();
        self.rn.deinit();
        self.allocator.destroy(self);
    }

    pub fn backend(self: *GlimmerEngine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(GlimmerEngine, self);
    }

    fn effectiveSteerCacheSalt(self: *const GlimmerEngine, req_alpha: ?f32) u128 {
        const sr = if (self.rn.steer) |*s| s else return 0;
        return sr.cacheSalt(req_alpha, null);
    }

    fn firstGlobalLayer(self: *const GlimmerEngine) ?usize {
        for (self.rn.w.layers, 0..) |lw, li| {
            if (!lw.is_sliding) return li;
        }
        return null;
    }

    fn freeGlobalBlocksCount(self: *const GlimmerEngine) usize {
        if (self.firstGlobalLayer()) |gl| {
            return self.rn.kv_pager.freeBlocksRemaining(gl);
        }
        return self.rn.kv_pager.freeBlocksRemaining(0);
    }

    fn evictRadixLru(self: *GlimmerEngine, target_blocks: usize) usize {
        if (target_blocks == 0) return 0;
        const rt = if (self.radix) |*r| r else return 0;
        const freed = rt.evictLru(&self.rn.kv_pager, target_blocks);
        self.total_radix_evictions += freed;
        return freed;
    }

    fn commitPrefixAndReleaseSlot(self: *GlimmerEngine, sl: *Slot) void {
        if (!self.has_swa) {
            if (self.radix) |*rt| {
                const cached_len = @min(sl.processed_pos, sl.history.items.len);
                if (cached_len >= RadixMod.BLOCK_SIZE) {
                    _ = rt.insertFromSeqSalted(&self.rn.kv_pager, sl.slot_idx, sl.history.items[0..cached_len], null, sl.steer_cache_salt) catch {};
                }
            }
        }
        self.rn.kv_pager.freeSequence(sl.slot_idx);
        if (self.df2) |*d| d.kv_p.freeSequence(sl.slot_idx);
        sl.in_use = false;
        sl.pending_first_tok = null;
    }

    fn emitToken(self: *GlimmerEngine, sl: *Slot, tok: u32) !void {
        try sl.history.append(self.allocator, tok);
        sl.generated_count += 1;
        const stop_eos = self.eos.contains(sl.eos_token_id, tok);
        const hit_len = (sl.generated_count >= sl.sampling.max_tokens) or (sl.history.items.len >= self.cfg.max_seq_len);
        const finished = stop_eos or hit_len;
        const reason: []const u8 = if (stop_eos) "stop" else if (hit_len) "length" else "";

        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .emit_text = !stop_eos,
            .finished = finished,
            .finish_reason = reason,
            .prompt_tokens = sl.orig_prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
        if (finished) {
            self.commitPrefixAndReleaseSlot(sl);
            self.total_requests_completed += 1;
        }
    }

    pub fn enqueue(
        self: *GlimmerEngine,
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

    pub fn cancelRequest(self: *GlimmerEngine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, idx| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(idx);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                self.rn.kv_pager.freeSequence(sl.slot_idx);
                if (self.df2) |*d| d.kv_p.freeSequence(sl.slot_idx);
                sl.in_use = false;
                sl.pending_first_tok = null;
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    fn admitWaiting(self: *GlimmerEngine) !void {
        while (self.waiting.items.len > 0) {
            var free_slot: ?*Slot = null;
            for (self.slots) |*sl| {
                if (!sl.in_use) {
                    free_slot = sl;
                    break;
                }
            }
            const sl = free_slot orelse break;
            const wr = &self.waiting.items[0];
            const salt = self.effectiveSteerCacheSalt(wr.sampling.steer_alpha);

            var kept_prefix: usize = 0;
            if (!self.has_swa) {
                if (self.radix) |*rt| {
                    const mr = rt.matchPrefixSalted(wr.prompt_tokens[0 .. wr.prompt_tokens.len -| 1], salt);
                    kept_prefix = (mr.matched_tokens / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
                    if (kept_prefix > 0) {
                        const bound = try rt.bindPrefixToSeqSalted(&self.rn.kv_pager, sl.slot_idx, wr.prompt_tokens[0..kept_prefix], salt);
                        kept_prefix = bound.matched_tokens;
                        if (kept_prefix > 0) self.total_radix_hits += 1;
                    }
                }
            }

            const uncached_toks = wr.prompt_tokens.len - kept_prefix;
            const remaining_ctx = self.cfg.max_seq_len -| wr.prompt_tokens.len;
            const gen_headroom: usize = @min(remaining_ctx, @min(wr.sampling.max_tokens, 64) + 16);
            const need_blks = std.math.divCeil(usize, uncached_toks + gen_headroom, types.KV_BLOCK_SIZE) catch 1;
            var reserved_blks: usize = 0;
            for (self.slots) |*act| {
                if (!act.in_use) continue;
                const s_rem = @min(act.sampling.max_tokens -| act.generated_count, 64) + 16;
                const s_target = @min(self.cfg.max_seq_len, @max(act.history.items.len, act.orig_prompt_len) + s_rem);
                const s_need = std.math.divCeil(usize, s_target, types.KV_BLOCK_SIZE) catch 1;
                const s_have = std.math.divCeil(usize, act.processed_pos, types.KV_BLOCK_SIZE) catch 0;
                reserved_blks += (s_need -| s_have);
            }
            const total_need = need_blks + reserved_blks;
            const free_blks = self.freeGlobalBlocksCount();
            if (free_blks < total_need) {
                const freed = self.evictRadixLru(total_need - free_blks);
                if (free_blks + freed < total_need) {
                    if (kept_prefix > 0) self.rn.kv_pager.freeSequence(sl.slot_idx);
                    break;
                }
            }

            const taken = self.waiting.orderedRemove(0);
            defer self.allocator.free(taken.prompt_tokens);

            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, taken.prompt_tokens);
            sl.in_use = true;
            sl.req_id = taken.req_id;
            sl.sampling = taken.sampling;
            sl.eos_token_id = taken.eos_token_id;
            sl.orig_prompt_len = taken.prompt_tokens.len;
            sl.processed_pos = kept_prefix;
            sl.generated_count = 0;
            sl.cached_prompt_tokens = kept_prefix;
            sl.pending_first_tok = null;
            sl.steer_cache_salt = salt;
            sl.prng_state = if (taken.sampling.seed != 0)
                taken.sampling.seed
            else
                @as(u64, taken.req_id) *% 0x9e3779b97f4a7c15;
            if (self.df2) |*d| d.slots[sl.slot_idx] = .{ .synced_pos = 0, .last_req_id = taken.req_id };
        }
    }

    fn runPrefillChunk(self: *GlimmerEngine, sl: *Slot, chunk_cap: u32) !void {
        const start = sl.processed_pos;
        const rem = sl.orig_prompt_len - start;
        const chunk: usize = @min(rem, chunk_cap);
        if (chunk == 0) return;

        const is_last = (start + chunk == sl.orig_prompt_len);
        const need_df_aux: bool = if (self.df2) |*d|
            (start + chunk > sl.orig_prompt_len -| d.cfg.sliding_window)
        else
            false;

        var pred_buf: [1]u32 = .{0};
        try self.rn.forwardSingleSeq(
            sl.slot_idx,
            sl.history.items[start .. start + chunk],
            @intCast(start),
            is_last,
            false,
            false,
            sl.sampling.steer_alpha,
            if (need_df_aux) self.df2.?.auxStageVas() else null,
            if (need_df_aux) self.df2.?.cfg.target_layer_ids[0..self.df2.?.cfg.num_target_layers] else &.{},
            if (is_last) &pred_buf else null,
        );
        if (need_df_aux) {
            try self.df2.?.precomputeContextKv(&self.rn, sl.slot_idx, @intCast(start), chunk);
        }

        sl.processed_pos = start + chunk;
        self.total_prefill_tokens_computed += chunk;

        if (is_last) {
            const first_tok: u32 = if (sl.sampling.temperature <= 0.0)
                pred_buf[0]
            else blk_s: {
                const u = util.sampling.nextPrngU01(&sl.prng_state, @intCast(sl.generated_count));
                break :blk_s try self.rn.sampleRow(0, sl.sampling.temperature, sl.sampling.top_p, sl.sampling.top_k, @floatCast(u));
            };
            try self.emitToken(sl, first_tok);
        }
    }

    fn runDecodeBatch(self: *GlimmerEngine, dec_slots: []*Slot) !void {
        const n = dec_slots.len;
        if (n == 0) return;

        // When DFlash-2 is attached and c=1 decode is running, execute speculative block verification.
        if (n == 1) {
            if (self.df2) |*df| {
                const sl = dec_slots[0];
                const rem_ctx = self.cfg.max_seq_len -| sl.history.items.len;
                const df_synced_ok = sl.history.items.len <= df.slots[sl.slot_idx].synced_pos + 1;
                if (df_synced_ok and rem_ctx >= df.cfg.block_size) {
                    const anchor_tok = sl.history.items[sl.history.items.len - 1];
                    const pos_start: u32 = @intCast(sl.history.items.len - 1);
                    var emitted: [dflash2_mod.MAX_GLIMMER_DFLASH2_VERIFY]u32 = undefined;
                    const count = try df.verifyAndCommit(
                        &self.rn,
                        sl.slot_idx,
                        anchor_tok,
                        pos_start,
                        sl.sampling,
                        &sl.prng_state,
                        sl.sampling.steer_alpha,
                        &emitted,
                    );
                    sl.processed_pos += count;
                    self.total_decode_steps += 1;
                    self.total_spec_steps += 1;
                    for (emitted[0..count]) |tok| {
                        try self.emitToken(sl, tok);
                        if (!sl.in_use) break;
                    }
                    return;
                }
            }
        }

        var seq_idx_buf: [types.max_batch_slots]usize = undefined;
        var tok_buf: [types.max_batch_slots]u32 = undefined;
        var pos_buf: [types.max_batch_slots]u32 = undefined;
        var alpha_buf: [types.max_batch_slots]f32 = undefined;
        var out_buf: [types.max_batch_slots]u32 = undefined;
        const def_alpha: f32 = if (self.rn.steer) |*sr| sr.default_alpha else 0.0;

        for (dec_slots, 0..) |sl, i| {
            seq_idx_buf[i] = sl.slot_idx;
            tok_buf[i] = sl.history.items[sl.history.items.len - 1];
            pos_buf[i] = @intCast(sl.history.items.len - 1);
            alpha_buf[i] = sl.sampling.steer_alpha orelse def_alpha;
        }

        if (n == 1) {
            try self.rn.forwardSingleSeq(
                seq_idx_buf[0],
                tok_buf[0..1],
                pos_buf[0],
                true,
                true,
                true,
                dec_slots[0].sampling.steer_alpha,
                null,
                &.{},
                out_buf[0..1],
            );
        } else {
            try self.rn.forwardBatchedDecode(
                seq_idx_buf[0..n],
                tok_buf[0..n],
                pos_buf[0..n],
                alpha_buf[0..n],
                out_buf[0..n],
            );
        }
        self.total_decode_steps += n;

        for (dec_slots, 0..) |sl, i| {
            const next_tok: u32 = if (sl.sampling.temperature <= 0.0)
                out_buf[i]
            else blk_s: {
                const u = util.sampling.nextPrngU01(&sl.prng_state, @intCast(sl.generated_count));
                break :blk_s try self.rn.sampleRow(i, sl.sampling.temperature, sl.sampling.top_p, sl.sampling.top_k, @floatCast(u));
            };
            sl.processed_pos += 1;
            try self.emitToken(sl, next_tok);
        }
    }

    pub fn step(self: *GlimmerEngine) !bool {
        try self.admitWaiting();

        var pf_slot: ?*Slot = null;
        var dec_buf: [types.max_batch_slots]*Slot = undefined;
        var n_dec: usize = 0;

        for (self.slots) |*sl| {
            if (!sl.in_use) continue;
            if (sl.processed_pos < sl.orig_prompt_len) {
                if (pf_slot == null) pf_slot = sl;
            } else if (n_dec < dec_buf.len) {
                dec_buf[n_dec] = sl;
                n_dec += 1;
            }
        }

        if (n_dec > 0 and (!self.prefer_prefill or pf_slot == null)) {
            const need_dec: usize = n_dec * 2 + 2;
            const free_blks = self.freeGlobalBlocksCount();
            if (free_blks < need_dec) _ = self.evictRadixLru(need_dec - free_blks);
            try self.runDecodeBatch(dec_buf[0..n_dec]);
            self.prefer_prefill = (pf_slot != null);
        } else if (pf_slot) |pf| {
            const chunk_len: usize = @min(pf.orig_prompt_len - pf.processed_pos, self.cfg.max_chunk);
            const need_pf: usize = (std.math.divCeil(usize, chunk_len, types.KV_BLOCK_SIZE) catch 1) + 2;
            const free_blks = self.freeGlobalBlocksCount();
            if (free_blks < need_pf) _ = self.evictRadixLru(need_pf - free_blks);
            try self.runPrefillChunk(pf, self.cfg.max_chunk);
            self.prefer_prefill = false;
        }
        return self.hasActiveWork();
    }

    pub fn takeDeltas(self: *GlimmerEngine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const out = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return out;
    }

    pub fn hasActiveWork(self: *const GlimmerEngine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| if (sl.in_use) return true;
        return false;
    }

    pub fn snapshotMetrics(self: *const GlimmerEngine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| active += @intFromBool(sl.in_use);
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = 1,
            .kv_blocks_total = self.rn.kv_pager.blocks_per_layer,
            .kv_blocks_free = self.freeGlobalBlocksCount(),
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_spec_steps = self.total_spec_steps,
            .total_spec_proposed = if (self.df2) |*d| d.total_drafts_proposed else 0,
            .total_spec_accepted = if (self.df2) |*d| d.total_drafts_accepted else 0,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
            .total_radix_hits = self.total_radix_hits,
            .total_radix_evictions = self.total_radix_evictions,
        };
    }

    pub fn modelInfo(self: *const GlimmerEngine) backend_mod.ModelInfo {
        return .{
            .arch = .muse_glimmer,
            .quant_format = self.rn.w.mc.quant_format,
            .chat_template = .muse_glimmer,
            .vocab_size = self.rn.w.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .supports_vision = false,
        };
    }

    pub fn setEosTokens(self: *GlimmerEngine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn clearRadixCache(self: *GlimmerEngine) void {
        if (self.radix) |*rt| {
            const freed = rt.clearAll(&self.rn.kv_pager);
            self.total_radix_evictions += freed;
        }
    }

    pub fn formatProfileJson(self: *const GlimmerEngine, allocator: std.mem.Allocator) !?[]u8 {
        const p = self.prof orelse return null;
        return try p.formatJsonAlloc(allocator);
    }

    pub fn profSessionOpaque(self: *const GlimmerEngine) ?*anyopaque {
        return if (self.prof) |p| @ptrCast(p) else null;
    }
};
