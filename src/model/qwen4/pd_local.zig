const std = @import("std");
const abi = @import("abi");
const util = @import("util").common;
const hal = @import("../../hal/hal.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const backend_mod = @import("../backend.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const pp_coord = @import("../../sched/pp_coord.zig");
const local_sdma = @import("../../pd/local_sdma.zig");
const qwen4_engine = @import("engine.zig");
const forward = @import("forward.zig");
const types = @import("types.zig");

const PrefillJob = struct {
    req_id: u64,
    prompt: []u32,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    enqueued_ns: u64,
};

const HandoffReady = struct {
    req_id: u64,
    prompt: []u32,
    processed_pos: usize,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    enqueued_ns: u64,
};

const HandoffInflight = struct {
    req_id: u64,
    dst_slot: usize,
    prompt: []u32,
    processed_pos: usize,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    enqueued_ns: u64,
    nbytes_total: u64,
    submit_ns: i128,
    cancelled: bool = false,
};

/// Single-instance in-engine SDMA PCIe PD coordinator for `Qwen4` (`2 x TP` split).
///
/// One `hix2 serve` process owns a single shared `KfdAql` context and partitions its
/// GPUs into a Prefill group `[0..tp)` and a Decode group `[tp..2*tp)`. Cold text
/// prompts at or above `threshold_tokens` run `0 .. prompt_len - 2` on Prefill
/// (skipping MTP weights and `lm_head` execution), copy finished KV/GDN/conv/QSA state directly
/// into Decode's peer-mapped `state_arena` over parallel hardware SDMA P2P writes,
/// and let Decode execute the final prompt token `prompt[prompt_len - 1]` natively
/// for exact greedy parity and zero hidden/logits transfer.
pub const Qwen4PdLocalCoordinator = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    raw_device: hal.DeviceHAL,
    tp_world: u32,
    threshold_tokens: u64,

    prefill_dev: pp_coord.StageDeviceView,
    decode_dev: pp_coord.StageDeviceView,
    prefill_q: hal.QueueHandle,
    decode_q: hal.QueueHandle,
    prefill_sig: hal.Signal,
    decode_sig: hal.Signal,

    prefill_eng: *qwen4_engine.Qwen4Engine,
    decode_eng: *qwen4_engine.Qwen4Engine,

    pairs: [abi.HIX2_TP_MAX_WORLD]local_sdma.PeerArenaPair = undefined,
    pairs_inited: u32 = 0,

    eos: backend_mod.EosSet = .{},
    next_req_id: u64 = 1,

    prefill_thread: ?std.Thread = null,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    stopping: bool = false,
    prefill_queue: std.ArrayList(PrefillJob) = .empty,
    active_prefill_req_id: u64 = 0,
    active_prefill_cancel: std.atomic.Value(bool) = .init(false),
    handoff_ready: ?HandoffReady = null,
    handoff_inflight: ?HandoffInflight = null,
    released_prefill_req_id: u64 = 0,
    failed_deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,

    // Runtime counters (HTTP loop thread except `total_pd_routed_*`).
    total_pd_routed_prefill: u64 = 0,
    total_pd_routed_decode_local: u64 = 0,
    total_pd_handoffs: u64 = 0,
    total_pd_handoff_bytes: u64 = 0,
    total_pd_handoff_ns: u64 = 0,
    last_handoff_bytes: u64 = 0,
    last_handoff_ns: u64 = 0,

    pub const InitOpts = struct {
        tp_world: u32,
        threshold_tokens: u64 = local_sdma.DEFAULT_PD_LOCAL_THRESHOLD_TOKENS,
        prefill_cfg: types.Qwen4EngineConfig,
        decode_cfg: types.Qwen4EngineConfig,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        topo: hal.TopologyInfo,
        gpu_ids: []const u32,
    };

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        raw_device: hal.DeviceHAL,
        opts: InitOpts,
    ) !*Qwen4PdLocalCoordinator {
        try local_sdma.validateTopology(opts.tp_world, opts.gpu_ids.len, 1);
        if (opts.topo.num_gpus < opts.tp_world * 2) return error.PdLocalGpuCountMismatch;
        if (opts.prefill_cfg.kv_resident_tokens > 0) {
            return error.PdLocalRequiresResidentPrefillKv;
        }
        if (opts.prefill_cfg.kv_mode != opts.decode_cfg.kv_mode) {
            return error.PdLocalKvModeMismatch;
        }

        const self = try allocator.create(Qwen4PdLocalCoordinator);
        errdefer allocator.destroy(self);

        const tp_w = opts.tp_world;
        self.* = .{
            .allocator = allocator,
            .io = io,
            .raw_device = raw_device,
            .tp_world = tp_w,
            .threshold_tokens = opts.threshold_tokens,
            .prefill_dev = try pp_coord.StageDeviceView.init(raw_device, 0, tp_w),
            .decode_dev = try pp_coord.StageDeviceView.init(raw_device, tp_w, tp_w),
            .prefill_q = undefined,
            .decode_q = undefined,
            .prefill_sig = undefined,
            .decode_sig = undefined,
            .prefill_eng = undefined,
            .decode_eng = undefined,
        };

        const p_hal = self.prefill_dev.asHal();
        self.prefill_q = try p_hal.createQueue(0, .normal);
        errdefer p_hal.destroyQueue(self.prefill_q);
        self.prefill_sig = try p_hal.allocSignal(0);
        errdefer p_hal.freeSignal(0, self.prefill_sig);

        const d_hal = self.decode_dev.asHal();
        self.decode_q = try d_hal.createQueue(0, .normal);
        errdefer d_hal.destroyQueue(self.decode_q);
        self.decode_sig = try d_hal.allocSignal(0);
        errdefer d_hal.freeSignal(0, self.decode_sig);

        const pf_topo = try pp_coord.subTopology(opts.topo, 0, tp_w);
        const dec_topo = try pp_coord.subTopology(opts.topo, tp_w, tp_w);

        self.prefill_eng = try qwen4_engine.Qwen4Engine.initFromPackTp(
            allocator,
            io,
            p_hal,
            self.prefill_q,
            &self.prefill_sig,
            opts.hsaco_dir,
            opts.mem_kind,
            opts.pack_path,
            opts.prefill_cfg,
            tp_w,
            pf_topo,
            opts.gpu_ids[0..tp_w],
            null,
        );
        errdefer self.prefill_eng.deinit();

        // Borrow `prefill_eng`'s immutable PLE RAM tables on `decode_eng` so we avoid
        // duplicating ~20 GiB of host RAM and re-reading `ple_static` during boot.
        // Safe because `deinit()` tears down `decode_eng` before `prefill_eng`.
        var shared_ple_slice: ?[]types.PleShardBacking = null;
        defer if (shared_ple_slice) |sp| allocator.free(sp);
        var decode_cfg = opts.decode_cfg;
        if (self.prefill_eng.w.ple_storage == .ram and self.prefill_eng.w.num_ple_layers > 0) {
            const sp = try allocator.alloc(types.PleShardBacking, self.prefill_eng.w.num_ple_layers);
            var pi: usize = 0;
            for (self.prefill_eng.w.layers) |*lw| {
                if (lw.ple) |*p| {
                    sp[pi] = p.ngram_backing;
                    pi += 1;
                }
            }
            std.debug.assert(pi == sp.len);
            shared_ple_slice = sp;
            decode_cfg.shared_ple = sp;
            decode_cfg.ple_storage = .ram;
        }

        self.decode_eng = try qwen4_engine.Qwen4Engine.initFromPackTp(
            allocator,
            io,
            d_hal,
            self.decode_q,
            &self.decode_sig,
            opts.hsaco_dir,
            opts.mem_kind,
            opts.pack_path,
            decode_cfg,
            tp_w,
            dec_topo,
            opts.gpu_ids[tp_w .. tp_w * 2],
            null,
        );
        errdefer self.decode_eng.deinit();

        if (self.prefill_eng.kv_pager == null or self.decode_eng.kv_pager == null) {
            return error.PdLocalRequiresResidentKv;
        }

        // Establish persistent peer mappings once: prefill rank r -> decode rank r.
        // Map `dst_buf.dev_idx` back to the parent HAL's global device index before
        // calling `enablePeerAccess(dst_phys_dev, src_phys_dev, dst_buf)`.
        errdefer {
            for (0..self.pairs_inited) |pi| {
                self.pairs[pi].deinit(self.raw_device);
            }
            self.pairs_inited = 0;
        }
        for (0..tp_w) |r| {
            const src_phys: u32 = self.prefill_dev.dev_base + @as(u32, @intCast(r));
            const dst_phys: u32 = self.decode_dev.dev_base + @as(u32, @intCast(r));
            var dst_buf = self.decode_eng.rankAt(r).state_arena.buf;
            dst_buf.dev_idx = dst_phys;
            self.pairs[r] = try local_sdma.PeerArenaPair.init(raw_device, src_phys, dst_phys, dst_buf);
            self.pairs_inited = @intCast(r + 1);
            if (self.decode_eng.rankAt(r).qsa_kvstream.*) |*dqs| {
                if (dqs.host_mirror_buf) |hm_raw| {
                    var hm = hm_raw;
                    hm.dev_idx = dst_phys;
                    _ = try raw_device.enablePeerAccess(dst_phys, src_phys, hm);
                }
            }
        }

        self.prefill_thread = try std.Thread.spawn(.{}, prefillWorkerMain, .{self});
        return self;
    }

    pub fn deinit(self: *Qwen4PdLocalCoordinator) void {
        self.mu.lockUncancelable(self.io);
        self.stopping = true;
        self.active_prefill_cancel.store(true, .release);
        self.cv.broadcast(self.io);
        self.mu.unlock(self.io);

        if (self.prefill_thread) |th| {
            th.join();
            self.prefill_thread = null;
        }

        // Drain any in-flight SDMA transfer before tearing down arenas.
        if (self.handoff_inflight) |*inf| {
            while (!self.allPairsDone()) {
                std.atomic.spinLoopHint();
            }
            self.allocator.free(inf.prompt);
            self.handoff_inflight = null;
        }
        if (self.handoff_ready) |*rd| {
            self.allocator.free(rd.prompt);
            self.handoff_ready = null;
        }
        for (self.prefill_queue.items) |*job| {
            self.allocator.free(job.prompt);
        }
        self.prefill_queue.deinit(self.allocator);
        self.failed_deltas.deinit(self.allocator);

        for (0..self.pairs_inited) |pi| {
            self.pairs[pi].deinit(self.raw_device);
        }
        self.pairs_inited = 0;

        self.decode_eng.deinit();
        self.prefill_eng.deinit();

        const d_hal = self.decode_dev.asHal();
        d_hal.freeSignal(0, self.decode_sig);
        d_hal.destroyQueue(self.decode_q);

        const p_hal = self.prefill_dev.asHal();
        p_hal.freeSignal(0, self.prefill_sig);
        p_hal.destroyQueue(self.prefill_q);

        const alloc = self.allocator;
        alloc.destroy(self);
    }

    pub fn setEosTokens(self: *Qwen4PdLocalCoordinator, ids: []const u32) void {
        self.eos.set(ids);
        self.prefill_eng.setEosTokens(ids);
        self.decode_eng.setEosTokens(ids);
    }

    pub fn modelInfo(self: *const Qwen4PdLocalCoordinator) backend_mod.ModelInfo {
        return self.decode_eng.modelInfo();
    }

    pub fn backend(self: *Qwen4PdLocalCoordinator) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(@This(), self);
    }

    fn allocReqId(self: *Qwen4PdLocalCoordinator) u64 {
        const id = self.next_req_id;
        self.next_req_id += 1;
        return id;
    }

    fn allPairsDone(self: *const Qwen4PdLocalCoordinator) bool {
        for (0..self.tp_world) |r| {
            if (!self.pairs[r].isDone()) return false;
        }
        return true;
    }

    fn warmPrefixTokensOnDecode(
        self: *const Qwen4PdLocalCoordinator,
        prompt_tokens: []const u32,
        steer_alpha: ?f32,
    ) usize {
        if (prompt_tokens.len <= 1) return 0;
        const rt = if (self.decode_eng.radix) |*r| r else return 0;
        const salt = self.decode_eng.effectiveSteerCacheSalt(steer_alpha);
        const probe = rt.matchPrefixSalted(prompt_tokens[0 .. prompt_tokens.len - 1], salt);
        return probe.snapshot_tokens;
    }

    pub fn enqueue(
        self: *Qwen4PdLocalCoordinator,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.decode_eng.cfg.max_seq_len) {
            return error.InvalidPromptLength;
        }
        // Zero-hidden/logits handoff needs at least 2 tokens so Decode executes the last token.
        const can_pd = (prompt_tokens.len >= 2 and !sampling.logprobs);
        const warm_prefix = if (can_pd) self.warmPrefixTokensOnDecode(prompt_tokens, sampling.steer_alpha) else 0;
        const route = if (can_pd)
            local_sdma.decideRoute(prompt_tokens.len, self.threshold_tokens, warm_prefix, images.len > 0)
        else
            local_sdma.RouteTarget.decode_local;

        const rid = self.allocReqId();
        if (route == .decode_local) {
            self.decode_eng.next_req_id = rid;
            const got = try self.decode_eng.enqueue(prompt_tokens, images, sampling, eos_token_id);
            self.total_pd_routed_decode_local += 1;
            return got;
        }

        const prompt_copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(prompt_copy);
        const enq_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs()));

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        try self.prefill_queue.append(self.allocator, .{
            .req_id = rid,
            .prompt = prompt_copy,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
            .enqueued_ns = enq_ns,
        });
        self.total_pd_routed_prefill += 1;
        self.cv.signal(self.io);
        return rid;
    }

    pub fn cancelRequest(self: *Qwen4PdLocalCoordinator, req_id: u64) bool {
        // Intercept cancellations for in-flight SDMA handoffs before falling through
        // to `decode_eng.cancelRequest`, which would free `dst_slot` while hardware
        // SDMA is still writing to it over PCIe BAR.
        if (self.handoff_inflight) |*inf| {
            if (inf.req_id == req_id) {
                inf.cancelled = true;
                return true;
            }
        }
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (self.prefill_queue.items, 0..) |job, i| {
                if (job.req_id == req_id) {
                    const rm = self.prefill_queue.orderedRemove(i);
                    self.allocator.free(rm.prompt);
                    return true;
                }
            }
            if (self.active_prefill_req_id == req_id) {
                self.active_prefill_cancel.store(true, .release);
                return true;
            }
            if (self.handoff_ready) |rd| {
                if (rd.req_id == req_id) {
                    self.allocator.free(rd.prompt);
                    self.handoff_ready = null;
                    self.released_prefill_req_id = req_id;
                    self.cv.broadcast(self.io);
                    return true;
                }
            }
        }
        return self.decode_eng.cancelRequest(req_id);
    }

    fn pollHandoffDone(self: *Qwen4PdLocalCoordinator) !bool {
        if (self.handoff_inflight) |*inf| {
            if (self.allPairsDone()) {
                const done_ns = util.nowNs() - inf.submit_ns;
                const done_ns_u64: u64 = @intCast(@max(@as(i128, 0), done_ns));
                try self.finalizeHandoff(inf, done_ns_u64);
                self.handoff_inflight = null;
                return true;
            }
        }
        return false;
    }

    pub fn step(self: *Qwen4PdLocalCoordinator) !bool {
        var did_work = false;

        // 1. Poll any in-flight hardware SDMA P2P transfer (non-blocking ~10 ns).
        if (try self.pollHandoffDone()) {
            did_work = true;
        }

        // 2. If SDMA lane is idle and Prefill has a ready slot, reserve a Decode slot
        //    and submit parallel SDMA writes across all TP ranks (non-blocking).
        if (self.handoff_inflight == null) {
            var ready_opt: ?HandoffReady = null;
            {
                self.mu.lockUncancelable(self.io);
                if (self.handoff_ready != null) {
                    ready_opt = self.handoff_ready;
                    self.handoff_ready = null;
                }
                self.mu.unlock(self.io);
            }
            if (ready_opt) |rd| {
                if (try self.tryStartHandoff(rd)) {
                    did_work = true;
                } else {
                    // Decode has no free slot or free KV blocks right now; keep ready for next step.
                    self.mu.lockUncancelable(self.io);
                    self.handoff_ready = rd;
                    self.mu.unlock(self.io);
                }
            }
        }

        // 3. Advance Decode independently — zero stall from in-flight Prefill or SDMA.
        if (try self.decode_eng.step()) {
            did_work = true;
        }

        // 4. Reap SDMA transfers that completed during `decode_eng.step()` immediately
        //    so Prefill is released without waiting for another HTTP/decode cycle.
        if (try self.pollHandoffDone()) {
            did_work = true;
        }
        return did_work;
    }

    fn findFreeDecodeSlot(self: *Qwen4PdLocalCoordinator) ?usize {
        for (self.decode_eng.slots) |*sl| {
            if (!sl.in_use and !self.decode_eng.step_pipeline.isSlotPinned(sl.slot_idx)) {
                return sl.slot_idx;
            }
        }
        return null;
    }

    fn buildRankTransferSegs(
        self: *Qwen4PdLocalCoordinator,
        rank: usize,
        dst_slot_idx: usize,
        processed_pos: usize,
        segs: *std.ArrayList(hal.SdmaCopySeg),
    ) !u64 {
        const src_rk = self.prefill_eng.rankAt(rank);
        const dst_rk = self.decode_eng.rankAt(rank);
        const src_sl = &src_rk.slots[0];
        const dst_sl = &dst_rk.slots[dst_slot_idx];
        const src_kp = &(src_rk.kv_pager.*.?);
        const dst_kp = &(dst_rk.kv_pager.*.?);
        const dst_qs_opt = &(dst_rk.qsa_kvstream.*);
        var total_bytes: u64 = 0;

        // 1. Active paged KV blocks across all QSA layers (directly into Decode's
        //    host mirror when `qsa_kvstream` is enabled on Decode, else VRAM KV pool).
        const n_blks_needed = (processed_pos + KvPagerMod.BLOCK_SIZE - 1) / KvPagerMod.BLOCK_SIZE;
        const blk_bytes: u64 = @intCast(src_kp.block_bytes);
        std.debug.assert(src_kp.num_layers == dst_kp.num_layers);
        std.debug.assert(src_kp.block_bytes == dst_kp.block_bytes);
        if (dst_qs_opt.*) |*dqs| {
            std.debug.assert(dqs.cfg.num_qsa_layers == src_kp.num_layers);
            std.debug.assert(dqs.cfg.block_bytes == src_kp.block_bytes);
        }
        for (0..src_kp.num_layers) |l| {
            const max_l_src = src_kp.maxLogicalBlocksForLayer(l);
            const max_l_dst = dst_kp.maxLogicalBlocksForLayer(l);
            const n_blks = @min(n_blks_needed, @min(max_l_src, max_l_dst));
            const src_row = src_kp.host_tables[l][0..max_l_src];
            const dst_row = dst_kp.host_tables[l][dst_slot_idx * max_l_dst ..][0..max_l_dst];
            const dst_base_l: u64 = if (dst_qs_opt.*) |*dqs|
                dqs.hostLayerVa(l)
            else
                dst_kp.kv_pool_slices[l].va;
            for (0..n_blks) |lb| {
                const ps = src_row[lb];
                const pd = dst_row[lb];
                if (ps == KvPagerMod.TAP_NONE or pd == KvPagerMod.TAP_NONE) return error.PdLocalUnmappedKvBlock;
                const src_va = src_kp.kv_pool_slices[l].va + @as(u64, ps) * blk_bytes;
                const dst_va = dst_base_l + @as(u64, pd) * blk_bytes;
                try local_sdma.appendSeg(segs, self.allocator, dst_va, src_va, blk_bytes);
                total_bytes += blk_bytes;
            }
        }

        // 2. Fixed-size recurrent/conv/indexer ring states.
        inline for (.{
            .{ src_sl.ple_conv_state, dst_sl.ple_conv_state },
            .{ src_sl.gdn_conv_state, dst_sl.gdn_conv_state },
            .{ src_sl.gdn_rec_state, dst_sl.gdn_rec_state },
            .{ src_sl.qsa_idx_k_ring, dst_sl.qsa_idx_k_ring },
            .{ src_sl.qsa_rkv_side_slot, dst_sl.qsa_rkv_side_slot },
        }) |pair| {
            const s_arr = pair[0];
            const d_arr = pair[1];
            std.debug.assert(s_arr.len == d_arr.len);
            for (s_arr, d_arr) |ss, ds| {
                if (ss.size == 0) continue;
                std.debug.assert(ss.size == ds.size);
                try local_sdma.appendSeg(segs, self.allocator, ds.va, ss.va, @intCast(ss.size));
                total_bytes += @intCast(ss.size);
            }
        }

        // 3. Active compressed indexer rows (`qsa_idx_k_comp`).
        const mc = &self.prefill_eng.w.mc;
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
        const row_bytes: usize = @as(usize, @intCast(mc.indexer_head_dim)) * 2;
        const n_comp_rows: usize = (processed_pos + i_comp - 1) / i_comp;
        const comp_active_bytes: usize = n_comp_rows * row_bytes;
        for (src_sl.qsa_idx_k_comp, dst_sl.qsa_idx_k_comp) |ss, ds| {
            const copy_b = @min(comp_active_bytes, @min(ss.size, ds.size));
            if (copy_b == 0) continue;
            try local_sdma.appendSeg(segs, self.allocator, ds.va, ss.va, @intCast(copy_b));
            total_bytes += @intCast(copy_b);
        }

        local_sdma.sortAndCoalesceSegs(segs);
        return total_bytes;
    }

    fn tryStartHandoff(self: *Qwen4PdLocalCoordinator, rd: HandoffReady) !bool {
        const dst_slot_idx = self.findFreeDecodeSlot() orelse return false;
        const need_blks = (rd.processed_pos + KvPagerMod.BLOCK_SIZE - 1) / KvPagerMod.BLOCK_SIZE + 1;
        if (self.decode_eng.kv_pager) |*dkp| {
            var free_now = dkp.freeBlocksRemaining(0);
            if (free_now < need_blks) {
                _ = self.decode_eng.evictRadixLru(need_blks - free_now);
                free_now = dkp.freeBlocksRemaining(0);
            }
            if (free_now < need_blks) return false;
        }

        try self.decode_eng.ensureRangeAllRanks(dst_slot_idx, 0, rd.processed_pos);
        errdefer self.decode_eng.freeSequenceAllRanks(dst_slot_idx);

        // Pin `dst_slot_idx` against `decode_eng` reuse until SDMA finishes.
        self.decode_eng.slots[dst_slot_idx].in_use = true;
        self.decode_eng.slots[dst_slot_idx].req_id = rd.req_id;
        self.decode_eng.slots[dst_slot_idx].pending_cancel = true;
        self.decode_eng.slots[dst_slot_idx].processed_pos = 0;
        self.decode_eng.slots[dst_slot_idx].prompt_len = rd.prompt.len;
        errdefer {
            self.decode_eng.slots[dst_slot_idx].in_use = false;
            self.decode_eng.slots[dst_slot_idx].pending_cancel = false;
        }

        var segs: std.ArrayList(hal.SdmaCopySeg) = .empty;
        defer segs.deinit(self.allocator);

        var submitted_ranks: usize = 0;
        // LIFO errdefer: drain any already-submitted SDMA writes before freeing `dst_slot_idx`.
        errdefer {
            for (0..submitted_ranks) |ri| {
                while (!self.pairs[ri].isDone()) {
                    std.atomic.spinLoopHint();
                }
            }
        }

        var total_bytes: u64 = 0;
        const submit_ns = util.nowNs();
        for (0..self.tp_world) |r| {
            segs.clearRetainingCapacity();
            const rank_bytes = try self.buildRankTransferSegs(r, dst_slot_idx, rd.processed_pos, &segs);
            total_bytes += rank_bytes;
            try self.pairs[r].submitTransfer(self.raw_device, segs.items, &.{});
            submitted_ranks = r + 1;
        }

        self.handoff_inflight = .{
            .req_id = rd.req_id,
            .dst_slot = dst_slot_idx,
            .prompt = rd.prompt,
            .processed_pos = rd.processed_pos,
            .sampling = rd.sampling,
            .eos_token_id = rd.eos_token_id,
            .enqueued_ns = rd.enqueued_ns,
            .nbytes_total = total_bytes,
            .submit_ns = submit_ns,
        };
        return true;
    }

    fn finalizeHandoff(self: *Qwen4PdLocalCoordinator, inf: *HandoffInflight, handoff_ns: u64) !void {
        defer {
            self.allocator.free(inf.prompt);
            self.mu.lockUncancelable(self.io);
            self.released_prefill_req_id = inf.req_id;
            self.cv.broadcast(self.io);
            self.mu.unlock(self.io);
        }

        if (inf.cancelled) {
            const sl = &self.decode_eng.slots[inf.dst_slot];
            self.decode_eng.deltas.append(self.decode_eng.allocator, .{
                .req_id = inf.req_id,
                .token_id = 0,
                .finished = true,
                .finish_reason = "cancelled",
                .prompt_tokens = inf.prompt.len,
                .completion_tokens = 0,
                .cached_prompt_tokens = 0,
            }) catch {};
            self.decode_eng.freeSequenceAllRanks(inf.dst_slot);
            sl.in_use = false;
            sl.pending_cancel = false;
            sl.req_id = 0;
            sl.processed_pos = 0;
            sl.prompt_len = 0;
            self.decode_eng.total_requests_cancelled += 1;
            return;
        }

        // Upload the newly allocated Decode block tables and invalidate any stale
        // `qsa_kvstream` ring entries before activating the slot.
        for (0..self.tp_world) |r| {
            const rk = self.decode_eng.rankAt(r);
            if (rk.qsa_kvstream.*) |*dqs| {
                dqs.clearInRingPrefill();
                dqs.ring_dirty = true;
            }
            if (rk.kv_pager.*) |*kp| {
                try kp.syncTablesToDevice(self.decode_eng.device, rk.state_arena);
            }
        }

        self.decode_eng.stopMegaWorker();
        self.decode_eng.stopVerifyMegaWorker();

        const sl = &self.decode_eng.slots[inf.dst_slot];
        sl.freeVisionHostState(self.decode_eng.allocator);
        sl.history.clearRetainingCapacity();
        try sl.history.appendSlice(self.decode_eng.allocator, inf.prompt);
        sl.in_use = true;
        sl.is_spotlight = false;
        sl.pending_cancel = false;
        sl.req_id = inf.req_id;
        sl.arrival_seq = self.decode_eng.next_arrival_seq;
        self.decode_eng.next_arrival_seq += 1;
        sl.enqueued_ns = inf.enqueued_ns;
        sl.sampling = inf.sampling;
        sl.eos_token_id = inf.eos_token_id;
        sl.prompt_len = inf.prompt.len;
        sl.processed_pos = inf.processed_pos;
        sl.generated_count = 0;
        sl.cached_prefix_len = 0;
        sl.cached_prompt_tokens = 0;

        self.total_pd_handoffs += 1;
        self.total_pd_handoff_bytes += inf.nbytes_total;
        self.total_pd_handoff_ns += handoff_ns;
        self.last_handoff_bytes = inf.nbytes_total;
        self.last_handoff_ns = handoff_ns;

        const ms = @as(f64, @floatFromInt(handoff_ns)) / 1.0e6;
        const gbps = if (handoff_ns > 0)
            (@as(f64, @floatFromInt(inf.nbytes_total)) / @as(f64, @floatFromInt(handoff_ns)))
        else
            0.0;
        std.log.info(
            "[hix2-pd-local] handoff req={d} tok={d} dst_slot={d} bytes={d} ms={d:.3} gbps={d:.2}",
            .{ inf.req_id, inf.processed_pos, inf.dst_slot, inf.nbytes_total, ms, gbps },
        );
    }

    fn prefillWorkerMain(self: *Qwen4PdLocalCoordinator) void {
        while (true) {
            var job: PrefillJob = undefined;
            {
                self.mu.lockUncancelable(self.io);
                while (self.prefill_queue.items.len == 0 and !self.stopping) {
                    self.cv.waitUncancelable(self.io, &self.mu);
                }
                if (self.stopping) {
                    self.mu.unlock(self.io);
                    return;
                }
                job = self.prefill_queue.orderedRemove(0);
                self.active_prefill_req_id = job.req_id;
                self.active_prefill_cancel.store(false, .release);
                self.mu.unlock(self.io);
            }

            const ok = self.runOnePrefillJob(job) catch |err| blk: {
                std.log.err("[hix2-pd-local] prefill req={d} failed: {s}", .{ job.req_id, @errorName(err) });
                self.mu.lockUncancelable(self.io);
                self.failed_deltas.append(self.allocator, .{
                    .req_id = job.req_id,
                    .token_id = 0,
                    .finished = true,
                    .finish_reason = "error",
                    .prompt_tokens = job.prompt.len,
                    .completion_tokens = 0,
                }) catch {};
                self.active_prefill_req_id = 0;
                self.mu.unlock(self.io);
                self.allocator.free(job.prompt);
                self.prefill_eng.freeSequenceAllRanks(0);
                self.prefill_eng.slots[0].in_use = false;
                break :blk false;
            };
            if (!ok) continue;

            // Publish ready handoff and wait until Decode confirms SDMA completion
            // before releasing Prefill slot 0 and starting the next prompt.
            self.mu.lockUncancelable(self.io);
            while (self.handoff_ready != null and !self.stopping) {
                self.cv.waitUncancelable(self.io, &self.mu);
            }
            if (self.stopping) {
                self.mu.unlock(self.io);
                self.allocator.free(job.prompt);
                return;
            }
            self.released_prefill_req_id = 0;
            self.handoff_ready = .{
                .req_id = job.req_id,
                .prompt = job.prompt,
                .processed_pos = job.prompt.len - 1,
                .sampling = job.sampling,
                .eos_token_id = job.eos_token_id,
                .enqueued_ns = job.enqueued_ns,
            };
            while (self.released_prefill_req_id != job.req_id and !self.stopping) {
                self.cv.waitUncancelable(self.io, &self.mu);
            }
            self.active_prefill_req_id = 0;
            self.mu.unlock(self.io);

            self.prefill_eng.freeSequenceAllRanks(0);
            self.prefill_eng.slots[0].in_use = false;
        }
    }

    fn runOnePrefillJob(self: *Qwen4PdLocalCoordinator, job: PrefillJob) !bool {
        const target_len = job.prompt.len - 1;
        const sl = &self.prefill_eng.slots[0];
        try self.prefill_eng.zeroSlotState(sl);
        sl.history.clearRetainingCapacity();
        if (self.prefill_eng.w.num_ple_layers > 0) {
            try sl.history.appendSlice(self.prefill_eng.allocator, job.prompt[0..target_len]);
        }
        sl.in_use = true;
        sl.req_id = job.req_id;
        sl.prompt_len = target_len;
        sl.processed_pos = 0;
        sl.generated_count = 0;
        sl.sampling = .{};

        const chunk_cap: usize = @intCast(@max(@as(u32, 1), self.prefill_eng.cfg.max_chunk));
        var dummy_out: [1]u32 = .{0};
        var pos: usize = 0;
        while (pos < target_len) {
            if (self.stopping or self.active_prefill_cancel.load(.acquire)) {
                try self.prefill_eng.drainInflightPrefill();
                self.prefill_eng.freeSequenceAllRanks(0);
                sl.in_use = false;
                self.mu.lockUncancelable(self.io);
                self.active_prefill_req_id = 0;
                self.mu.unlock(self.io);
                self.allocator.free(job.prompt);
                return false;
            }
            const chunk_len = @min(chunk_cap, target_len - pos);
            try self.prefill_eng.ensureRangeAllRanks(0, pos, chunk_len);
            const item = [_]types.BatchSeqItem{.{
                .sl = sl,
                .tokens = job.prompt[pos .. pos + chunk_len],
                .pos_start = @intCast(pos),
                .do_sample = false,
                .is_decode = false,
                .sampling = .{},
            }};
            try forward.forwardBatch(self.prefill_eng, &item, &dummy_out);
            pos += chunk_len;
            sl.processed_pos = pos;
        }
        try self.prefill_eng.drainInflightPrefill();
        return true;
    }

    pub fn takeDeltas(self: *Qwen4PdLocalCoordinator, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const dec_deltas = try self.decode_eng.takeDeltas(allocator);
        self.mu.lockUncancelable(self.io);
        const n_fail = self.failed_deltas.items.len;
        if (n_fail == 0) {
            self.mu.unlock(self.io);
            return dec_deltas;
        }
        const merged = allocator.alloc(backend_mod.TokenDelta, dec_deltas.len + n_fail) catch |err| {
            self.mu.unlock(self.io);
            allocator.free(dec_deltas);
            return err;
        };
        @memcpy(merged[0..dec_deltas.len], dec_deltas);
        @memcpy(merged[dec_deltas.len..], self.failed_deltas.items);
        self.failed_deltas.clearRetainingCapacity();
        self.mu.unlock(self.io);
        allocator.free(dec_deltas);
        return merged;
    }

    pub fn hasActiveWork(self: *const Qwen4PdLocalCoordinator) bool {
        if (self.decode_eng.hasActiveWork()) return true;
        if (self.handoff_inflight != null) return true;
        const self_mut: *Qwen4PdLocalCoordinator = @constCast(self);
        self_mut.mu.lockUncancelable(self_mut.io);
        defer self_mut.mu.unlock(self_mut.io);
        return self.prefill_queue.items.len > 0 or
            self.active_prefill_req_id != 0 or
            self.handoff_ready != null or
            self.failed_deltas.items.len > 0;
    }

    pub fn snapshotMetrics(self: *const Qwen4PdLocalCoordinator) api.EngineMetricsSnapshot {
        var m = self.decode_eng.snapshotMetrics();
        const self_mut: *Qwen4PdLocalCoordinator = @constCast(self);
        self_mut.mu.lockUncancelable(self_mut.io);
        const pf_wait = self.prefill_queue.items.len;
        const pf_act: usize = if (self.active_prefill_req_id != 0 or self.handoff_ready != null) 1 else 0;
        self_mut.mu.unlock(self_mut.io);
        m.waiting_requests += pf_wait;
        m.active_requests += pf_act + @as(usize, if (self.handoff_inflight != null) 1 else 0);
        return m;
    }

    pub fn clearRadixCache(self: *Qwen4PdLocalCoordinator) void {
        self.decode_eng.clearRadixCache();
    }
};
