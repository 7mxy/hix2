//! Continuous-batching `EngineBackend` for Muse-Glimmer-1.5 (`30B`):
//! - Native `fractional_q4` (WMMA ON/OFF), `HI2BLOB7`, `FITQ 1.0`/`2.0`, and `GGUF`/`GGML` unified runner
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
const TwoPassPlanner = @import("../../sched/two_pass_planner.zig");
const types = @import("types.zig");
const runner_mod = @import("runner.zig");
const dflash2_mod = @import("dflash2.zig");
const solospec_mod = @import("solospec.zig");
const spec = @import("../../spec/spec.zig");

const GlimmerStepPlanner = TwoPassPlanner.Planner(types.max_batch_slots, types.KV_BLOCK_SIZE);

const WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    orig_prompt_len: usize,
    prior_generated: usize = 0,
    prng_state: ?u64 = null,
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
    prefill_len: usize = 0,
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
    solospec: ?solospec_mod.GlimmerSoloSpecRuntime = null,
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

        var solospec_rt: ?solospec_mod.GlimmerSoloSpecRuntime = if (cfg.solospec_adapter_spec) |ss_dir|
            try solospec_mod.GlimmerSoloSpecRuntime.init(
                allocator,
                io,
                &rn,
                ss_dir,
                cfg.solospec_mask_token_id,
                cfg.solospec_block_mode,
                cfg.max_active_seqs,
                mem_kind,
            )
        else
            null;
        errdefer if (solospec_rt) |*ss| ss.deinit(device);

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
            .solospec = solospec_rt,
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
        if (self.solospec) |*ss| ss.deinit(self.device);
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
        if (self.solospec) |*ss| ss.resetSlot(sl.slot_idx);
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
            .orig_prompt_len = prompt_tokens.len,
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
                if (self.solospec) |*ss| ss.resetSlot(sl.slot_idx);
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

            const prefill_target: usize = if (wr.prior_generated > 0) wr.prompt_tokens.len - 1 else wr.prompt_tokens.len;
            const match_len: usize = if (wr.prior_generated > 0) prefill_target else prefill_target -| 1;

            var kept_prefix: usize = 0;
            if (!self.has_swa) {
                if (self.radix) |*rt| {
                    const mr = rt.matchPrefixSalted(wr.prompt_tokens[0..match_len], salt);
                    kept_prefix = (mr.matched_tokens / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
                    kept_prefix = @min(kept_prefix, prefill_target);
                    if (kept_prefix > 0) {
                        const bound = try rt.bindPrefixToSeqSalted(&self.rn.kv_pager, sl.slot_idx, wr.prompt_tokens[0..kept_prefix], salt);
                        kept_prefix = @min(bound.matched_tokens, prefill_target);
                        if (kept_prefix > 0) self.total_radix_hits += 1;
                    }
                }
            }

            const uncached_toks = wr.prompt_tokens.len - kept_prefix;
            const remaining_ctx = self.cfg.max_seq_len -| wr.prompt_tokens.len;
            const rem_max_toks = wr.sampling.max_tokens -| wr.prior_generated;
            const gen_headroom: usize = @min(remaining_ctx, @min(rem_max_toks, 64) + 16);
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
            sl.orig_prompt_len = taken.orig_prompt_len;
            sl.prefill_len = prefill_target;
            sl.processed_pos = kept_prefix;
            sl.generated_count = taken.prior_generated;
            sl.cached_prompt_tokens = @min(kept_prefix, taken.orig_prompt_len);
            sl.pending_first_tok = null;
            sl.steer_cache_salt = salt;
            sl.prng_state = taken.prng_state orelse if (taken.sampling.seed != 0)
                taken.sampling.seed
            else
                @as(u64, taken.req_id) *% 0x9e3779b97f4a7c15;
            if (self.df2) |*d| d.slots[sl.slot_idx] = .{ .synced_pos = 0, .last_req_id = taken.req_id };
            if (self.solospec) |*ss| {
                ss.resetSlot(sl.slot_idx);
                ss.slots[sl.slot_idx].last_req_id = taken.req_id;
            }
        }
    }

    fn runPrefillChunk(self: *GlimmerEngine, sl: *Slot, chunk_cap: u32) !void {
        const start = sl.processed_pos;
        const rem = sl.prefill_len - start;
        const chunk: usize = @min(rem, chunk_cap);
        if (chunk == 0) return;

        const is_last = (start + chunk == sl.prefill_len);
        const emit_first_tok = is_last and (sl.generated_count == 0);
        const need_df_aux: bool = if (self.df2) |*d|
            (start + chunk > sl.prefill_len -| d.cfg.sliding_window)
        else
            false;

        var pred_buf: [1]u32 = .{0};
        try self.rn.forwardSingleSeq(
            sl.slot_idx,
            sl.history.items[start .. start + chunk],
            @intCast(start),
            emit_first_tok,
            false,
            false,
            sl.sampling.steer_alpha,
            if (need_df_aux) self.df2.?.auxStageVas() else null,
            if (need_df_aux) self.df2.?.cfg.target_layer_ids[0..self.df2.?.cfg.num_target_layers] else &.{},
            if (emit_first_tok) &pred_buf else null,
        );
        if (need_df_aux) {
            try self.df2.?.precomputeContextKv(&self.rn, sl.slot_idx, @intCast(start), chunk);
        }

        sl.processed_pos = start + chunk;
        self.total_prefill_tokens_computed += chunk;

        if (emit_first_tok) {
            const first_tok: u32 = if (sl.sampling.temperature <= 0.0)
                pred_buf[0]
            else blk_s: {
                const u = util.sampling.nextPrngU01(&sl.prng_state, @intCast(sl.generated_count));
                break :blk_s try self.rn.sampleRow(0, sl.sampling.temperature, sl.sampling.top_p, sl.sampling.top_k, @floatCast(u));
            };
            try self.emitToken(sl, first_tok);
        }
    }

    fn slotOwnedBlocks(self: *const GlimmerEngine, gl_opt: ?usize, sl: *const Slot) usize {
        if (!sl.in_use) return 0;
        if (gl_opt) |gl| return self.rn.kv_pager.high_water[gl][sl.slot_idx];
        return std.math.divCeil(usize, sl.processed_pos, types.KV_BLOCK_SIZE) catch 0;
    }

    fn dflashBlockLookahead(self: *const GlimmerEngine, sl: *const Slot) ?u32 {
        const df = &(self.df2 orelse return null);
        const rem_ctx = self.cfg.max_seq_len -| sl.history.items.len;
        const df_synced_ok = sl.history.items.len <= df.slots[sl.slot_idx].synced_pos + 1;
        if (df_synced_ok and rem_ctx >= df.cfg.block_size) return df.cfg.block_size;
        return null;
    }

    fn solospecBlockLookahead(self: *const GlimmerEngine, sl: *const Slot) ?u32 {
        const ss = &(self.solospec orelse return null);
        const rem_ctx = self.cfg.max_seq_len -| sl.history.items.len;
        const max_span: usize = ss.verify_width + ss.draft_len;
        if (rem_ctx >= 2) return @intCast(@min(max_span, rem_ctx));
        return null;
    }

    pub fn selectDecodeLookahead(
        dflash_lookahead: ?u32,
        solospec_lookahead: ?u32,
        ready_dec_count: usize,
        active_slot_count: usize,
        waiting_len: usize,
    ) u32 {
        if (ready_dec_count != 1) return 1;
        if (dflash_lookahead) |dl| return dl;
        if (spec.solospec_core.shouldRunSoloSpecStep(ready_dec_count, ready_dec_count, 0, active_slot_count, waiting_len)) {
            if (solospec_lookahead) |sl| return sl;
        }
        return 1;
    }

    pub fn ensureDFlashBlocks(
        owned_blocks: usize,
        max_seq_len: u32,
        seq_pos: u32,
        block_size: u32,
        kv_pool: anytype,
    ) bool {
        const need_b = GlimmerStepPlanner.extraBlocksForLen(owned_blocks, max_seq_len, seq_pos + block_size);
        var free_b = kv_pool.freeBlocksCount();
        if (need_b > free_b) {
            _ = kv_pool.evictRadixLru(need_b - free_b);
            free_b = kv_pool.freeBlocksCount();
        }
        return need_b <= free_b;
    }

    fn runDecodeBatch(self: *GlimmerEngine, dec_slots: []*Slot, allow_dflash: bool, allow_solospec: bool) !void {
        const n = dec_slots.len;
        if (n == 0) return;

        // One-Pass SoloSpec runs strictly when c=1 with zero concurrent/waiting work.
        if (n == 1 and allow_solospec) {
            if (self.solospec) |*ss| {
                const sl = dec_slots[0];
                const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
                const rem_seq: usize = self.cfg.max_seq_len -| sl.history.items.len;
                const max_room: usize = @min(rem_toks, rem_seq);
                if (max_room >= 1 and sl.processed_pos + 2 < self.cfg.max_seq_len) {
                    const anchor_tok = sl.history.items[sl.history.items.len - 1];
                    const pos_start: u32 = @intCast(sl.history.items.len - 1);
                    var emitted: [spec.solospec_core.MAX_ONEPASS_BATCH]u32 = undefined;
                    const count = try ss.runOnePassStep(
                        &self.rn,
                        sl.slot_idx,
                        sl.req_id,
                        anchor_tok,
                        pos_start,
                        sl.sampling,
                        &sl.prng_state,
                        sl.sampling.steer_alpha,
                        max_room,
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

        // When DFlash-2 is attached, c=1 decode is running, and enough KV blocks are available,
        // execute speculative block verification.
        if (n == 1 and allow_dflash) {
            if (self.df2) |*df| {
                const sl = dec_slots[0];
                if (self.dflashBlockLookahead(sl) != null) {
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

    pub fn canRequeueVictim(
        history_len: usize,
        max_seq_len: u32,
        generated_count: usize,
        max_tokens: usize,
        pool_blocks: usize,
    ) bool {
        if (generated_count >= max_tokens or history_len >= max_seq_len) return false;
        const re_need_len: usize = @min(@as(usize, max_seq_len), history_len + 1);
        const re_need_blks = std.math.divCeil(usize, re_need_len, types.KV_BLOCK_SIZE) catch return false;
        return re_need_blks <= pool_blocks;
    }

    pub fn step(self: *GlimmerEngine) !bool {
        try self.admitWaiting();

        const n_slots = @min(self.slots.len, types.max_batch_slots);
        var ready_dec_count: usize = 0;
        var active_slot_count: usize = 0;
        for (self.slots[0..n_slots]) |*sl| {
            if (!sl.in_use) continue;
            active_slot_count += 1;
            if (sl.processed_pos >= sl.prefill_len) ready_dec_count += 1;
        }

        const gl_opt = self.firstGlobalLayer();
        var slot_views: [types.max_batch_slots]TwoPassPlanner.StepSlotView = undefined;
        for (self.slots[0..n_slots], 0..) |*sl, idx| {
            const is_pf = sl.in_use and (sl.processed_pos < sl.prefill_len);
            const dec_lookahead: u32 = if (sl.in_use and !is_pf)
                selectDecodeLookahead(
                    self.dflashBlockLookahead(sl),
                    self.solospecBlockLookahead(sl),
                    ready_dec_count,
                    active_slot_count,
                    self.waiting.items.len,
                )
            else
                1;
            const owned_blocks = self.slotOwnedBlocks(gl_opt, sl);
            const seq_pos: u32 = if (sl.in_use)
                @intCast(if (!is_pf) (sl.history.items.len -| 1) else sl.processed_pos)
            else
                0;
            slot_views[idx] = .{
                .in_use = sl.in_use,
                .req_id = sl.req_id,
                .is_prefill = is_pf,
                .prompt_len = sl.prefill_len,
                .processed_pos = sl.processed_pos,
                .seq_pos = seq_pos,
                .owned_blocks = owned_blocks,
                .dec_lookahead = dec_lookahead,
            };
        }

        const EngineKvPool = struct {
            eng: *GlimmerEngine,
            pub fn freeBlocksCount(p: @This()) u32 {
                return @intCast(p.eng.freeGlobalBlocksCount());
            }
            pub fn evictRadixLru(p: @This(), target_blocks: usize) usize {
                return p.eng.evictRadixLru(target_blocks);
            }
        };
        const plan = GlimmerStepPlanner.planTwoPassStep(
            slot_views[0..n_slots],
            self.cfg.max_seq_len,
            self.cfg.max_chunk,
            self.prefer_prefill,
            EngineKvPool{ .eng = self },
        );

        var dec_buf: [types.max_batch_slots]*Slot = undefined;
        const n_dec = plan.n_dec;
        for (plan.dec_indices[0..n_dec], 0..) |idx, i| {
            dec_buf[i] = &self.slots[idx];
        }
        const pf_slot: ?*Slot = if (plan.pf_index) |pi| &self.slots[pi] else null;

        if (n_dec == 0 and pf_slot == null) {
            if (!plan.any_in_use) return false;
            if (plan.newest_active_index) |ni| {
                const victim = &self.slots[ni];
                if (canRequeueVictim(
                    victim.history.items.len,
                    self.cfg.max_seq_len,
                    victim.generated_count,
                    victim.sampling.max_tokens,
                    self.rn.kv_pager.blocks_per_layer,
                )) {
                    const copy = try self.allocator.dupe(u32, victim.history.items);
                    errdefer self.allocator.free(copy);
                    try self.waiting.insert(self.allocator, 0, .{
                        .req_id = victim.req_id,
                        .prompt_tokens = copy,
                        .orig_prompt_len = victim.orig_prompt_len,
                        .prior_generated = victim.generated_count,
                        .prng_state = victim.prng_state,
                        .sampling = victim.sampling,
                        .eos_token_id = victim.eos_token_id,
                    });
                    self.rn.kv_pager.freeSequence(victim.slot_idx);
                    if (self.df2) |*d| d.kv_p.freeSequence(victim.slot_idx);
                    if (self.solospec) |*ss| ss.resetSlot(victim.slot_idx);
                    victim.in_use = false;
                    victim.pending_first_tok = null;
                } else {
                    try self.deltas.append(self.allocator, .{
                        .req_id = victim.req_id,
                        .token_id = 0,
                        .emit_text = false,
                        .finished = true,
                        .finish_reason = "length",
                        .prompt_tokens = victim.orig_prompt_len,
                        .completion_tokens = victim.generated_count,
                        .cached_prompt_tokens = victim.cached_prompt_tokens,
                    });
                    self.commitPrefixAndReleaseSlot(victim);
                    self.total_requests_completed += 1;
                }
            }
            return self.hasActiveWork();
        }

        if (n_dec > 0 and (!self.prefer_prefill or pf_slot == null)) {
            const allow_solospec = spec.solospec_core.shouldRunSoloSpecStep(
                n_dec,
                ready_dec_count,
                0,
                active_slot_count,
                self.waiting.items.len,
            );
            const allow_dflash = if (n_dec == 1 and ready_dec_count > 1) blk_df: {
                const sl = dec_buf[0];
                const bs = self.dflashBlockLookahead(sl) orelse break :blk_df false;
                const owned = self.slotOwnedBlocks(gl_opt, sl);
                const seq_pos: u32 = @intCast(sl.history.items.len -| 1);
                break :blk_df ensureDFlashBlocks(owned, self.cfg.max_seq_len, seq_pos, bs, EngineKvPool{ .eng = self });
            } else true;
            try self.runDecodeBatch(dec_buf[0..n_dec], allow_dflash, allow_solospec);
            self.prefer_prefill = (pf_slot != null);
        } else if (pf_slot) |pf| {
            const pf_rem: u32 = @intCast(pf.prefill_len -| pf.processed_pos);
            const pf_owned = self.slotOwnedBlocks(gl_opt, pf);
            const avail_cap = GlimmerStepPlanner.prefillAvailChunkCap(
                pf_rem,
                self.cfg.max_chunk,
                n_dec,
                @intCast(self.freeGlobalBlocksCount()),
                plan.reserved_dec_blocks,
                pf_owned,
                @intCast(pf.processed_pos),
            );
            try self.runPrefillChunk(pf, @max(@as(u32, 1), avail_cap));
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
            .total_spec_proposed = if (self.solospec) |*ss| ss.stats.proposed else if (self.df2) |*d| d.total_drafts_proposed else 0,
            .total_spec_accepted = if (self.solospec) |*ss| ss.stats.accepted else if (self.df2) |*d| d.total_drafts_accepted else 0,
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

test "glimmer two-pass planner reserves DFlash-2 decode blocks before prefill" {
    const MockPool = struct {
        free_blocks: u32,
        evictable_blocks: u32,

        pub fn freeBlocksCount(self: *const @This()) u32 {
            return self.free_blocks;
        }

        pub fn evictRadixLru(self: *@This(), target_blocks: usize) usize {
            const take: u32 = @intCast(@min(target_blocks, @as(usize, self.evictable_blocks)));
            self.evictable_blocks -= take;
            self.free_blocks += take;
            return take;
        }
    };
    const bs = types.KV_BLOCK_SIZE;
    var pool = MockPool{ .free_blocks = 1, .evictable_blocks = 0 };
    const slots = [_]TwoPassPlanner.StepSlotView{
        .{ .in_use = true, .req_id = 1, .is_prefill = true, .prompt_len = bs * 4, .processed_pos = bs, .seq_pos = bs, .owned_blocks = 1, .dec_lookahead = 1 },
        .{ .in_use = true, .req_id = 2, .is_prefill = false, .prompt_len = 16, .processed_pos = 16, .seq_pos = bs - 2, .owned_blocks = 1, .dec_lookahead = 16 },
    };
    const plan = GlimmerStepPlanner.planTwoPassStep(&slots, 131_072, 512, true, &pool);
    try std.testing.expectEqual(@as(usize, 1), plan.n_dec);
    try std.testing.expectEqual(@as(u32, 1), plan.reserved_dec_blocks);
    try std.testing.expectEqual(@as(?usize, null), plan.pf_index);

    // Multi-ready pressure that leaves n_dec=1 with 1-token reservation must deny DFlash
    // when extra block_size KV blocks cannot be evicted, or allow it once Radix eviction succeeds.
    var tight_pool = MockPool{ .free_blocks = 0, .evictable_blocks = 0 };
    try std.testing.expect(!GlimmerEngine.ensureDFlashBlocks(1, 131_072, bs - 1, 16, &tight_pool));
    var evict_pool = MockPool{ .free_blocks = 0, .evictable_blocks = 1 };
    try std.testing.expect(GlimmerEngine.ensureDFlashBlocks(1, 131_072, bs - 1, 16, &evict_pool));

    // Unfinished decode victims remain requeueable when KV pool can hold them and limits aren't hit.
    try std.testing.expect(GlimmerEngine.canRequeueVictim(120, 131_072, 20, 512, 16));
    try std.testing.expect(!GlimmerEngine.canRequeueVictim(120, 131_072, 512, 512, 16));
    try std.testing.expect(!GlimmerEngine.canRequeueVictim(120, 131_072, 20, 512, 3));

    // SoloSpec lookahead is reserved ONLY when SoloSpec is eligible to run (single active slot, no waiters).
    try std.testing.expectEqual(@as(u32, 8), GlimmerEngine.selectDecodeLookahead(null, 8, 1, 1, 0));
    try std.testing.expectEqual(@as(u32, 1), GlimmerEngine.selectDecodeLookahead(null, 8, 1, 1, 1));
    try std.testing.expectEqual(@as(u32, 1), GlimmerEngine.selectDecodeLookahead(null, 8, 1, 2, 0));
    try std.testing.expectEqual(@as(u32, 1), GlimmerEngine.selectDecodeLookahead(null, 8, 2, 2, 0));
    try std.testing.expectEqual(@as(u32, 16), GlimmerEngine.selectDecodeLookahead(16, 8, 1, 2, 1));
}
