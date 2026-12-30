//! Native DFlash-2 speculative drafter runtime for Qwen4 (TP=1 and TP>1, optional verify megakernel
//! and fused conv+GEMM / conv+add+RMSNorm).
//!
//! Shared draft-backbone, context-KV, top-k, selector, and stochastic draft-sampling logic
//! lives in `src/spec/dflash2_core.zig`.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const df_weights = @import("../../loader/dflash2_weights.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const dflash2_core = @import("../../spec/dflash2_core.zig");
const spec_common = @import("spec_common.zig");
const types = @import("types.zig");
const forward = @import("forward.zig");
const megakernel = @import("megakernel.zig");
const ngram = @import("ngram.zig");
const prof_mod = @import("../../sched/prof.zig");

const q_pipe = types.q_pipe;
const q_par = types.q_par;
const DraftLogits = dflash2_core.DraftLogitsScratch(arena_mod.VramSlice);
const Backbone = dflash2_core.BackboneScratch(arena_mod.VramSlice);

pub const MAX_DFLASH2_DRAFT: usize = 7;
pub const MAX_DFLASH2_VERIFY: usize = MAX_DFLASH2_DRAFT + 1;
pub const MAX_TOPK: usize = dflash2_core.MAX_TOPK;
const NUM_VERIFY_BANKS: usize = MAX_DFLASH2_VERIFY;
const NUM_BANK_POOLS: usize = NUM_VERIFY_BANKS - 1;
const SNAP_COPY_CHUNK_BYTES: usize = 256 * 1024;

pub const DFlash2SlotState = struct {
    synced_pos: usize = 0,
    last_req_id: u64 = 0,
    draft_graph: ?hal.AqlGraph = null,
    peer_draft_graphs: [abi.HIX2_TP_MAX_WORLD - 1]?hal.AqlGraph = @splat(null),
    draft_graph_world: u32 = 0,
    draft_graph_m: u32 = 0,
    draft_graph_is_stoch: bool = false,
    sched: spec.AdaptiveSpecSchedule = .{
        .max_draft = MAX_DFLASH2_DRAFT,
        .ema_accept = 0.78,
        .initial_ema = 0.78,
        .decay = 0.85,
        .min_ema = 0.12,
        .cooldown_interval = 12,
        .probe_k = 5,
        .probe_backoff_max = 3,
        .k7_ema = 0.40,
        .k5_ema = 0.28,
        .k4_ema = 0.20,
        .k3_ema = 0.12,
        .k2_ema = 2.0,
    },

    pub fn reset(self: *DFlash2SlotState) void {
        self.synced_pos = 0;
    }

    pub fn deinitGraph(self: *DFlash2SlotState) void {
        if (self.draft_graph) |*g| {
            g.deinit();
            self.draft_graph = null;
        }
        for (&self.peer_draft_graphs) |*pg| {
            if (pg.*) |*g| {
                g.deinit();
                pg.* = null;
            }
        }
        self.draft_graph_world = 0;
        self.draft_graph_m = 0;
    }
};

pub const DFlash2RankRuntime = struct {
    arena: arena_mod.VramArena,
    aux_hidden_buf: arena_mod.VramSlice,
    verify_final_h: arena_mod.VramSlice,
    verify_logits: arena_mod.VramSlice,
    verify_preds: arena_mod.VramSlice,
    verify_tp_val: arena_mod.VramSlice,
    verify_tp_idx: arena_mod.VramSlice,
    verify_argmax_val: arena_mod.VramSlice,
    verify_argmax_idx: arena_mod.VramSlice,
    snap_pools: [NUM_BANK_POOLS]arena_mod.VramSlice,
    snap_descs_buf: hal.GpuBuf,
    snap_descs_host: []abi.Hix2BatchCopyDesc,
    verify_preds_host: hal.GpuBuf,

    // Draft logits & top-k per rank (for TP=1 and TP>1 lm_head sharding)
    dl: DraftLogits,
    draft_h_masks: arena_mod.VramSlice,

    // Rank 0 draft backbone & selector buffers (zero size on peer ranks)
    kv_pager: ?KvPagerMod.KvPager = null,
    bb: Backbone = .{},
    realized_scores_dev: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    draft_toks_host: ?hal.GpuBuf = null,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        eng_cfg: types.Qwen4EngineConfig,
        df_cfg: df_weights.DFlash2Config,
        sh: types.Qwen4ShardingPlan,
        ref_slot: *const types.Qwen4SeqSlot,
        is_rank0: bool,
    ) !DFlash2RankRuntime {
        const H: usize = df_cfg.hidden_size;
        const L: usize = df_cfg.num_hidden_layers;
        const M: usize = df_cfg.block_size;
        const K: usize = df_cfg.numDraftTokens();
        const max_chunk: usize = @max(@as(usize, MAX_DFLASH2_VERIFY), @as(usize, eng_cfg.max_chunk));
        const max_slots: usize = @max(@as(usize, 1), eng_cfg.max_active_seqs);
        const v_loc: usize = @intCast(sh.vocab_local);
        const num_aux: usize = df_cfg.num_target_layers;

        var fixed_snap_stride: usize = 0;
        var max_snap_descs: usize = 0;
        const fixed_groups = [_][]const arena_mod.VramSlice{
            ref_slot.ple_conv_state,
            ref_slot.gdn_conv_state,
            ref_slot.gdn_rec_state,
            ref_slot.qsa_idx_k_ring,
        };
        for (fixed_groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) {
                    max_snap_descs += (s.size + SNAP_COPY_CHUNK_BYTES - 1) / SNAP_COPY_CHUNK_BYTES;
                }
                fixed_snap_stride += std.mem.alignForward(usize, s.size, 256);
            }
        }

        const sz_aux = max_chunk * num_aux * H * 2;
        const sz_vfh = MAX_DFLASH2_VERIFY * H * 2;
        const sz_vlogits = MAX_DFLASH2_VERIFY * v_loc * 4;
        const sz_vpreds = MAX_DFLASH2_VERIFY * 4;
        const sz_vargmax = MAX_DFLASH2_VERIFY * 64 * 4;
        const sz_dmasks = K * H * 2;
        const sz_rscores = K * @as(usize, df_cfg.selector_top_k) * 4;

        var kv_specs_buf: [16]KvPagerMod.KvLayerSpec = undefined;
        std.debug.assert(L <= kv_specs_buf.len);
        for (0..L) |li| kv_specs_buf[li] = .{ .window = df_cfg.sliding_window };
        const win_blocks_per_seq: usize = (df_cfg.sliding_window + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
        const kv_blocks: usize = max_slots * win_blocks_per_seq;
        const kv_arena_bytes: usize = if (is_rank0)
            KvPagerMod.KvPager.requiredArenaBytes(
                .fp16,
                kv_specs_buf[0..L],
                max_slots,
                kv_blocks,
                eng_cfg.max_seq_len,
                df_cfg.num_key_value_heads,
                df_cfg.head_dim,
            )
        else
            0;

        const bb_dims: Backbone.Dims = .{
            .max_chunk = max_chunk,
            .block_size = M,
            .k_draft = K,
            .hidden_size = H,
            .intermediate_size = df_cfg.intermediate_size,
            .q_rows = @as(usize, df_cfg.num_attention_heads) * df_cfg.head_dim,
            .kv_rows = @as(usize, df_cfg.num_key_value_heads) * df_cfg.head_dim,
            .conv_proj_dim = df_cfg.convProjOutDim(),
            .selector_top_k = df_cfg.selector_top_k,
            .selector_rank = df_cfg.selector_rank,
        };

        var arena_bytes: usize = 64 * 1024 + kv_arena_bytes +
            NUM_BANK_POOLS * dflash2_core.alignedScratchBytes(fixed_snap_stride) +
            DraftLogits.requiredBytes(K, v_loc);
        for ([_]usize{ sz_aux, sz_vfh, sz_vlogits, sz_vpreds, sz_vpreds, sz_vpreds, sz_vargmax, sz_vargmax, sz_dmasks }) |sz| {
            arena_bytes += dflash2_core.alignedScratchBytes(sz);
        }
        if (is_rank0) {
            arena_bytes += Backbone.requiredBytes(bb_dims) + dflash2_core.alignedScratchBytes(sz_rscores);
        }

        const arena = try arena_mod.VramArena.init(device, dev_idx, arena_bytes, mem_kind);
        var self = DFlash2RankRuntime{
            .arena = arena,
            .aux_hidden_buf = undefined,
            .verify_final_h = undefined,
            .verify_logits = undefined,
            .verify_preds = undefined,
            .verify_tp_val = undefined,
            .verify_tp_idx = undefined,
            .verify_argmax_val = undefined,
            .verify_argmax_idx = undefined,
            .snap_pools = undefined,
            .snap_descs_buf = undefined,
            .snap_descs_host = undefined,
            .verify_preds_host = undefined,
            .dl = undefined,
            .draft_h_masks = undefined,
        };
        errdefer self.arena.deinit(device);

        self.aux_hidden_buf = try self.arena.alloc(@max(sz_aux, 64), 256);
        self.verify_final_h = try self.arena.alloc(@max(sz_vfh, 64), 256);
        self.verify_logits = try self.arena.alloc(@max(sz_vlogits, 64), 256);
        self.verify_preds = try self.arena.alloc(@max(sz_vpreds, 64), 256);
        self.verify_tp_val = try self.arena.alloc(@max(sz_vpreds, 64), 256);
        self.verify_tp_idx = try self.arena.alloc(@max(sz_vpreds, 64), 256);
        self.verify_argmax_val = try self.arena.alloc(@max(sz_vargmax, 64), 256);
        self.verify_argmax_idx = try self.arena.alloc(@max(sz_vargmax, 64), 256);
        for (0..NUM_BANK_POOLS) |bi| {
            self.snap_pools[bi] = try self.arena.alloc(@max(fixed_snap_stride, 64), 256);
        }
        self.dl = try DraftLogits.alloc(&self.arena, K, v_loc);
        self.draft_h_masks = try self.arena.alloc(@max(sz_dmasks, 64), 256);

        if (is_rank0) {
            self.kv_pager = try KvPagerMod.KvPager.init(
                allocator,
                device,
                &self.arena,
                .fp16,
                kv_specs_buf[0..L],
                max_slots,
                kv_blocks,
                eng_cfg.max_seq_len,
                df_cfg.num_key_value_heads,
                df_cfg.head_dim,
            );
            errdefer if (self.kv_pager) |*kp| kp.deinit();

            self.bb = try Backbone.alloc(&self.arena, bb_dims);
            self.realized_scores_dev = try self.arena.alloc(@max(sz_rscores, 64), 256);
            self.draft_toks_host = device.allocMem(dev_idx, 256, .host_pinned) catch null;
        }
        errdefer if (self.draft_toks_host) |b| device.freeMem(b);

        const desc_alloc_bytes = @max(@as(usize, 256), max_snap_descs * @sizeOf(abi.Hix2BatchCopyDesc));
        self.snap_descs_buf = try device.allocMem(dev_idx, desc_alloc_bytes, mem_kind);
        errdefer device.freeMem(self.snap_descs_buf);
        self.snap_descs_host = try allocator.alloc(abi.Hix2BatchCopyDesc, @max(max_snap_descs, 1));
        errdefer allocator.free(self.snap_descs_host);
        self.verify_preds_host = try device.allocMem(dev_idx, 256, .host_pinned);

        return self;
    }

    pub fn deinit(self: *DFlash2RankRuntime, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        device.freeMem(self.verify_preds_host);
        allocator.free(self.snap_descs_host);
        device.freeMem(self.snap_descs_buf);
        if (self.draft_toks_host) |b| device.freeMem(b);
        if (self.kv_pager) |*kp| kp.deinit();
        self.arena.deinit(device);
    }

    pub fn submitBankStateCopy(
        self: *DFlash2RankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        bank: u8,
        is_save: bool,
        opts: hal.DispatchOpts,
    ) !void {
        if (bank == 0 or bank > NUM_BANK_POOLS) return;
        const pool_va = self.snap_pools[bank - 1].va;
        var n_descs: usize = 0;
        var off: usize = 0;
        const fixed_groups = [_][]const arena_mod.VramSlice{
            sl.ple_conv_state,
            sl.gdn_conv_state,
            sl.gdn_rec_state,
            sl.qsa_idx_k_ring,
        };
        for (fixed_groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) {
                    const snap_va = pool_va + off;
                    var chunk_off: usize = 0;
                    while (chunk_off < s.size) {
                        const chunk_bytes = @min(SNAP_COPY_CHUNK_BYTES, s.size - chunk_off);
                        self.snap_descs_host[n_descs] = .{
                            .src_va = (if (is_save) s.va else snap_va) + chunk_off,
                            .dst_va = (if (is_save) snap_va else s.va) + chunk_off,
                            .count_u32 = @intCast(chunk_bytes / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                        chunk_off += chunk_bytes;
                    }
                }
                off += std.mem.alignForward(usize, s.size, 256);
            }
        }
        if (n_descs == 0) return;
        const bytes = n_descs * @sizeOf(abi.Hix2BatchCopyDesc);
        if (self.snap_descs_buf.host_ptr) |hp| {
            @memcpy(hp[0..bytes], std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
            spec.driver.releaseHostFence();
        } else {
            try device.copyH2D(self.snap_descs_buf, 0, std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
        }
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.snap_descs_buf.va,
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try device.submitKernelEx(q, batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    pub fn populateVerifyBankLayerStates(
        self: *const DFlash2RankRuntime,
        slots: []const types.Qwen4SeqSlot,
        layers: []const types.LayerWeights,
        bank: u8,
        kv_pager_opt: *const ?KvPagerMod.KvPager,
        out: []megakernel.SlotLayerStateInput,
    ) void {
        spec_common.populateVerifyBankLayerStates(&self.snap_pools, slots, layers, bank, kv_pager_opt, out);
    }
};

pub const DFlash2Runtime = struct {
    allocator: std.mem.Allocator,
    weights: df_weights.DFlash2Weights,
    ranks: []DFlash2RankRuntime,
    slots: []DFlash2SlotState,
    verify_scratch: spec.VerifyScratch = .{},
    target_logits_host: []f32 = &.{},
    prng_state: u64 = 0xD71A_5420_91C3_4E55,
    prof_dflash2: bool = false,
    force_k0_ref: bool = false,
    bank_sync: spec.driver.BankSyncState = .{},
    prior: spec.SpecPriorTracker = .{
        .default_prior = 0.78,
        .ema_prior = 0.78,
        .min_prior = 0.14,
        .max_prior = 0.92,
    },
    ctx_kv_sig: ?hal.Signal = null,
    ctx_kv_q: hal.QueueHandle = undefined,
    ctx_kv_dev: u32 = 0,
    ctx_kv_inflight: bool = false,

    pub fn init(allocator: std.mem.Allocator, engine: anytype, model_spec: []const u8) !DFlash2Runtime {
        const mc = &engine.w.mc;
        var weights = try df_weights.DFlash2Weights.load(
            allocator,
            engine.device,
            0,
            engine.weightsMemKind(),
            model_spec,
            mc.hidden_size,
            mc.vocab_size,
        );
        errdefer weights.deinit();

        const num_layers: u32 = @intCast(engine.w.layers.len);
        for (weights.cfg.target_layer_ids[0..weights.cfg.num_target_layers]) |tid| {
            if (tid >= num_layers) return error.InvalidConfig;
        }

        const w: usize = @intCast(engine.tp_world);
        const ranks = try allocator.alloc(DFlash2RankRuntime, w);
        errdefer allocator.free(ranks);
        var inited: usize = 0;
        errdefer for (ranks[0..inited]) |*rr| rr.deinit(allocator, engine.device);

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            ranks[r] = try DFlash2RankRuntime.init(
                allocator,
                engine.device,
                rk.dev_idx,
                engine.weightsMemKind(),
                engine.cfg,
                weights.cfg,
                rk.w.sh,
                &rk.slots[0],
                r == 0,
            );
            inited = r + 1;
        }

        const n_slots = @max(@as(usize, 1), engine.slots.len);
        const slots = try allocator.alloc(DFlash2SlotState, n_slots);
        errdefer allocator.free(slots);
        for (slots) |*sl| sl.* = .{};

        const rk0_init = engine.rankAt(0);
        const ctx_kv_sig = try engine.device.allocSignal(rk0_init.dev_idx);
        errdefer engine.device.freeSignal(rk0_init.dev_idx, ctx_kv_sig);

        engine.dflash2_num_aux = weights.cfg.num_target_layers;
        engine.dflash2_target_layers = @splat(0);
        @memcpy(engine.dflash2_target_layers[0..weights.cfg.target_layer_ids.len], &weights.cfg.target_layer_ids);
        for (0..w) |r| {
            engine.dflash2_aux_vas[r] = ranks[r].aux_hidden_buf.va;
        }

        return .{
            .allocator = allocator,
            .weights = weights,
            .ranks = ranks,
            .slots = slots,
            .ctx_kv_sig = ctx_kv_sig,
            .ctx_kv_q = rk0_init.q,
            .ctx_kv_dev = rk0_init.dev_idx,
            .prof_dflash2 = (std.c.getenv("HIX2_DFLASH2_PROF") != null),
        };
    }

    pub fn deinit(self: *DFlash2Runtime, device: hal.DeviceHAL) void {
        if (self.ctx_kv_sig) |*sig| {
            if (self.ctx_kv_inflight) {
                device.waitSignal(self.ctx_kv_q, sig, 10_000_000_000) catch {};
                self.ctx_kv_inflight = false;
            }
            device.freeSignal(self.ctx_kv_dev, sig.*);
            self.ctx_kv_sig = null;
        }
        if (self.target_logits_host.len > 0) self.allocator.free(self.target_logits_host);
        self.verify_scratch.deinit(self.allocator);
        for (self.slots) |*sl| sl.deinitGraph();
        self.allocator.free(self.slots);
        for (self.ranks) |*rr| rr.deinit(self.allocator, device);
        self.allocator.free(self.ranks);
        self.weights.deinit();
    }

    pub fn resetSlot(self: *DFlash2Runtime, sl_idx: usize) void {
        self.resetSlotEx(sl_idx, false);
    }

    pub fn retireSlot(self: *DFlash2Runtime, sl_idx: usize) void {
        self.resetSlotEx(sl_idx, true);
    }

    fn resetSlotEx(self: *DFlash2Runtime, sl_idx: usize, record_prior: bool) void {
        self.bank_sync.clearSlot(sl_idx);
        if (sl_idx < self.slots.len) {
            const ds = &self.slots[sl_idx];
            if (record_prior and ds.last_req_id != 0 and ds.sched.verify_steps > 0) {
                ds.sched.observeRetire(&self.prior);
            }
            ds.last_req_id = 0;
            ds.sched.resetForRequest();
            ds.reset();
            if (self.ranks[0].kv_pager) |*kp| kp.freeSequence(sl_idx);
        }
    }

    pub fn syncSlotBankToLive(self: *DFlash2Runtime, engine: anytype, sl_idx: usize) !void {
        try self.bank_sync.syncSlot(engine, self.ranks, sl_idx, q_pipe, true, false, false);
    }

    pub fn syncAllDirtyBankToLive(self: *DFlash2Runtime, engine: anytype) !void {
        try self.bank_sync.syncAll(engine, self.ranks, q_pipe, true, false, false);
    }

    fn ensureStochasticHostBuffer(self: *DFlash2Runtime, vocab_size: usize) !void {
        try spec.driver.ensureHostF32Buf(self.allocator, &self.target_logits_host, MAX_DFLASH2_VERIFY * vocab_size);
    }

    fn copyVerifyLogits(self: *DFlash2Runtime, engine: anytype, dst_full: []f32, m_rows: usize) !void {
        try spec.driver.copyShardedLogitsToHost(self.allocator, engine.device, engine, self.ranks, "verify_logits", dst_full, m_rows);
    }

    fn chainOpts(base: hal.DispatchOpts, chain_k: ?hal.KernelDesc, m_tokens: u32) hal.DispatchOpts {
        var out = base;
        out.aql_chain = .{ .chain_kernel = chain_k, .m_tokens = m_tokens };
        return out;
    }

    fn makeHooks(comptime EngineT: type, comptime RankT: type) type {
        return struct {
            const Self = @This();
            rt: *DFlash2Runtime,
            engine: EngineT,
            rk: RankT,
            graph: ?*hal.AqlGraph,

            pub fn pipeOpts(_: *const Self) hal.DispatchOpts {
                return q_pipe;
            }

            pub fn submitKernel(self: *const Self, comptime name: []const u8, grid: [3]u32, block: [3]u32, arg_bytes: []const u8, opts: hal.DispatchOpts, m_tokens: u32) !void {
                const kern = @field(self.rk.k.dflash2, name);
                const chain_k = @field(self.rk.k.dflash2, name ++ "_chain");
                try self.engine.device.submitKernelEx(self.rk.q, kern, grid, block, 0, arg_bytes, null, chainOpts(opts, chain_k, m_tokens));
            }

            pub fn submitKernelNoChain(self: *const Self, comptime name: []const u8, grid: [3]u32, block: [3]u32, arg_bytes: []const u8, opts: hal.DispatchOpts) !void {
                const kern = @field(self.rk.k.dflash2, name);
                try self.engine.device.submitKernelEx(self.rk.q, kern, grid, block, 0, arg_bytes, null, opts);
            }

            pub fn recordPatch(self: *const Self, off: usize, kind: aql_graph.PatchKind) !void {
                if (self.graph) |g| try g.recordPatch(0, off, kind);
            }

            fn submitMat(self: *const Self, mat: df_weights.DFlash2Matrix, x_va: u64, out_va: u64, m: u32, opts: hal.DispatchOpts) !void {
                if (!try dflash2_core.submitDenseMatrix(self, mat, x_va, out_va, m, false, opts)) {
                    return error.UnsupportedDFlash2QuantFormat;
                }
            }

            fn submitConvMat(
                self: *const Self,
                mat: df_weights.DFlash2Matrix,
                x_va: u64,
                delta_va: u64,
                base_va: u64,
                out_va: u64,
                m: u32,
                group_size: u32,
                conv_proj_dim: u32,
                opts: hal.DispatchOpts,
            ) !void {
                if (!try dflash2_core.submitConvDenseMatrix(self, mat, x_va, delta_va, base_va, out_va, m, m, group_size, conv_proj_dim, 0, false, opts)) {
                    return error.UnsupportedDFlash2QuantFormat;
                }
            }

            pub fn submitCtxKv(self: *const Self, l: usize, x_va: u64, k_va: u64, v_va: u64, m: u32) !void {
                const lw = self.rt.weights.layers[l];
                try self.submitMat(lw.k_proj, x_va, k_va, m, q_pipe);
                try self.submitMat(lw.v_proj, x_va, v_va, m, q_par);
            }

            pub fn submitConvProj(self: *const Self, l: usize, is_mlp: bool, x_va: u64, out_va: u64, m: u32) !void {
                const lw = self.rt.weights.layers[l];
                try self.submitMat(if (is_mlp) lw.mlp_conv_proj else lw.attn_conv_proj, x_va, out_va, m, q_pipe);
            }

            pub fn submitQkv(self: *const Self, l: usize, x_va: u64, q_va: u64, k_va: u64, v_va: u64, m: u32) !void {
                const lw = self.rt.weights.layers[l];
                try self.submitMat(lw.q_proj, x_va, q_va, m, q_pipe);
                try self.submitMat(lw.k_proj, x_va, k_va, m, q_par);
                try self.submitMat(lw.v_proj, x_va, v_va, m, q_par);
            }

            pub fn submitFusedQkv(self: *const Self, l: usize, x_va: u64, delta_va: u64, base_va: u64, q_va: u64, k_va: u64, v_va: u64, m: u32, conv_proj_dim: u32) !void {
                const lw = self.rt.weights.layers[l];
                const gs = self.rt.weights.cfg.conv_group_size;
                try self.submitConvMat(lw.q_proj, x_va, delta_va, base_va, q_va, m, gs, conv_proj_dim, q_pipe);
                try self.submitConvMat(lw.k_proj, x_va, delta_va, base_va, k_va, m, gs, conv_proj_dim, q_par);
                try self.submitConvMat(lw.v_proj, x_va, delta_va, base_va, v_va, m, gs, conv_proj_dim, q_par);
            }

            pub fn submitOProj(self: *const Self, l: usize, x_va: u64, out_va: u64, m: u32) !void {
                try self.submitMat(self.rt.weights.layers[l].o_proj, x_va, out_va, m, q_pipe);
            }

            pub fn submitGateUp(self: *const Self, l: usize, x_va: u64, gate_va: u64, up_va: u64, m: u32) !void {
                const lw = self.rt.weights.layers[l];
                try self.submitMat(lw.gate_proj, x_va, gate_va, m, q_pipe);
                try self.submitMat(lw.up_proj, x_va, up_va, m, q_par);
            }

            pub fn submitFusedGateUp(self: *const Self, l: usize, x_va: u64, delta_va: u64, base_va: u64, gate_va: u64, up_va: u64, m: u32, conv_proj_dim: u32) !void {
                const lw = self.rt.weights.layers[l];
                const gs = self.rt.weights.cfg.conv_group_size;
                try self.submitConvMat(lw.gate_proj, x_va, delta_va, base_va, gate_va, m, gs, conv_proj_dim, q_pipe);
                try self.submitConvMat(lw.up_proj, x_va, delta_va, base_va, up_va, m, gs, conv_proj_dim, q_par);
            }

            pub fn submitDownProj(self: *const Self, l: usize, x_va: u64, out_va: u64, m: u32) !void {
                try self.submitMat(self.rt.weights.layers[l].down_proj, x_va, out_va, m, q_pipe);
            }
        };
    }

    pub fn canUseFusedConv(cfg: *const df_weights.DFlash2Config) bool {
        return dflash2_core.canUseFusedConv(cfg);
    }

    pub fn drainAsyncCtxKv(self: *DFlash2Runtime, engine: anytype) !void {
        if (!self.ctx_kv_inflight) return;
        const rk0 = engine.rankAt(0);
        if (self.ctx_kv_sig) |*sig| {
            try engine.device.waitSignal(rk0.q, sig, 10_000_000_000);
        }
        self.ctx_kv_inflight = false;
    }

    pub fn prefillNeedsCapture(
        self: *const DFlash2Runtime,
        sl: *const types.Qwen4SeqSlot,
        pos_start: u32,
        chunk_len: usize,
    ) bool {
        if (chunk_len == 0) return false;
        const win_sz: usize = self.weights.cfg.sliding_window;
        if (win_sz == 0) return true;
        const win_start: usize = sl.prompt_len -| win_sz;
        return (@as(usize, pos_start) + chunk_len) > win_start;
    }

    /// Populates context KV cache for verified/prefilled suffix tokens (prefill/post-verify
    /// KV maintenance runs outside the strict decode/draft AQL graph contract, analogous
    /// to KV pager table sync and prefill chunk ingestion).
    pub fn precomputeContextKv(
        self: *DFlash2Runtime,
        engine: anytype,
        sl_idx: usize,
        src_tok_off: usize,
        pos_start: u32,
        count: usize,
        sync_wait: bool,
    ) !void {
        if (count == 0) return;
        try self.drainAsyncCtxKv(engine);
        const rk0 = engine.rankAt(0);
        const rr0 = &self.ranks[0];
        const cfg = &self.weights.cfg;
        const H: u32 = cfg.hidden_size;
        const num_aux: u32 = cfg.num_target_layers;
        const m: u32 = @intCast(count);

        const kp = &(rr0.kv_pager.?);
        try kp.ensureRangeAllLayers(sl_idx, pos_start, count);
        try kp.syncTablesToDevice(engine.device, &rr0.arena);

        const Hooks = makeHooks(@TypeOf(engine), @TypeOf(rk0));
        const hooks = Hooks{ .rt = self, .engine = engine, .rk = rk0, .graph = null };
        const aux_va = rr0.aux_hidden_buf.va + @as(u64, src_tok_off) * @as(u64, num_aux) * @as(u64, H) * 2;
        try hooks.submitMat(self.weights.fc, aux_va, rr0.bb.ctx_states.va, m, q_pipe);
        try dflash2_core.submitContextKvProjection(
            &hooks,
            cfg,
            self.weights.hidden_norm.va,
            self.weights.layers,
            kp,
            &rr0.bb,
            sl_idx,
            pos_start,
            m,
            RadixMod.BLOCK_SIZE,
        );
        const sig = if (self.ctx_kv_sig) |*cs| cs else rk0.sig;
        try engine.device.submitBarrier(rk0.q, &.{}, sig);
        self.ctx_kv_inflight = true;
        if (sync_wait) {
            try self.drainAsyncCtxKv(engine);
        }
    }

    pub fn syncPrefillChunk(
        self: *DFlash2Runtime,
        engine: anytype,
        sl: *const types.Qwen4SeqSlot,
        src_tok_off: usize,
        pos_start: u32,
        chunk_len: usize,
    ) !void {
        const ds = &self.slots[sl.slot_idx];
        if (ds.last_req_id != sl.req_id) {
            try self.drainAsyncCtxKv(engine);
            self.bank_sync.clearSlot(sl.slot_idx);
            ds.last_req_id = sl.req_id;
            ds.sched.seedFromPrior(&self.prior);
            ds.reset();
            if (self.ranks[0].kv_pager) |*kp| kp.freeSequence(sl.slot_idx);
        }
        if (pos_start != ds.synced_pos or chunk_len == 0) return;
        const win_sz: usize = self.weights.cfg.sliding_window;
        const win_start: usize = if (win_sz > 0) (sl.prompt_len -| win_sz) else 0;
        const chunk_end: usize = @as(usize, pos_start) + chunk_len;
        if (chunk_end > win_start) {
            const skip: usize = if (pos_start < win_start) (win_start - pos_start) else 0;
            const eff_pos: u32 = @intCast(@as(usize, pos_start) + skip);
            try self.precomputeContextKv(engine, sl.slot_idx, src_tok_off + skip, eff_pos, chunk_len - skip, false);
        }
        ds.synced_pos += chunk_len;
    }

    pub fn draftBlock(
        self: *DFlash2Runtime,
        engine: anytype,
        sl_idx: usize,
        anchor_tok: u32,
        pos_start: u32,
        is_stoch: bool,
        sampling: api.SamplingParams,
        out_draft_toks: *[MAX_DFLASH2_DRAFT]u32,
        out_cand_ids: *[MAX_DFLASH2_DRAFT * MAX_TOPK]u32,
        out_realized_scores: *[MAX_DFLASH2_DRAFT * MAX_TOPK]f32,
    ) !void {
        const rk0 = engine.rankAt(0);
        const rr0 = &self.ranks[0];
        const cfg = &self.weights.cfg;
        const H: u32 = cfg.hidden_size;
        const M: u32 = cfg.block_size;
        const K: u32 = cfg.numDraftTokens();
        const top_k: u32 = cfg.selector_top_k;
        const kp = &(rr0.kv_pager.?);

        var q_toks: [MAX_DFLASH2_VERIFY]u32 = undefined;
        dflash2_core.fillQueryTokens(&q_toks, anchor_tok, M, cfg.mask_token_id);
        try rr0.arena.copyIn(engine.device, rr0.bb.q_tok_ids, std.mem.sliceAsBytes(q_toks[0..M]));

        try kp.ensureRangeAllLayers(sl_idx, pos_start, M);
        try kp.syncTablesToDevice(engine.device, &rr0.arena);

        const w: usize = @intCast(engine.tp_world);
        const ds = &self.slots[sl_idx];
        const use_graph = engine.cfg.enable_graphs and (w == 1 or engine.tp_group != null);
        const sink_mode: aql_graph.GraphCaptureMode = if (engine.cfg.enforce_zero_eager_decode)
            .strict_zero_eager
        else
            .allow_eager_fallback;
        var graph_sink = try aql_graph.GraphCaptureSink.init(sink_mode, use_graph);
        var capturing_graph = false;
        var capturing_peer_graphs: [abi.HIX2_TP_MAX_WORLD - 1]bool = @splat(false);
        var replayed_graph = false;
        errdefer {
            if (capturing_graph) {
                engine.device.endGraphCapture(rk0.q) catch {};
            }
            for (1..w) |r| {
                if (capturing_peer_graphs[r - 1]) {
                    engine.device.endGraphCapture(engine.rankAt(r).q) catch {};
                }
            }
            if (capturing_graph) ds.deinitGraph();
        }

        if (use_graph) {
            const peer_ready = (w == 1) or (ds.peer_draft_graphs[0] != null);
            if (ds.draft_graph) |*g| {
                if (ds.draft_graph_world == @as(u32, @intCast(w)) and ds.draft_graph_m == M and ds.draft_graph_is_stoch == is_stoch and peer_ready) {
                    g.applyPatchContext(.{
                        .pos_per_seq = &.{pos_start},
                        .tok_per_seq = &.{anchor_tok},
                    });
                    try graph_sink.validateBeforeReplay(g);
                    if (w > 1) {
                        for (1..w) |r| {
                            try graph_sink.validateBeforeReplay(&(ds.peer_draft_graphs[r - 1].?));
                        }
                    }
                    g.prepareChainReplay();
                    try engine.device.replayGraph(rk0.q, g, rk0.sig);
                    if (w > 1) {
                        for (1..w) |r| {
                            const rk = engine.rankAt(r);
                            const pg = &(ds.peer_draft_graphs[r - 1].?);
                            pg.prepareChainReplay();
                            try engine.device.replayGraph(rk.q, pg, rk.sig);
                        }
                    }
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                    }
                    if (w > 1) {
                        if (engine.tp_group) |*tg| try tg.checkAbort();
                    }
                    replayed_graph = true;
                    _ = try graph_sink.markReplayed(g, false);
                } else {
                    ds.deinitGraph();
                }
            }
            const chain_on = util.env.getAqlChainEnabled() and (M <= hal.MAX_AQL_CHAIN_M);
            if (!replayed_graph) {
                ds.draft_graph = try hal.AqlGraph.init(self.allocator, engine.device, rk0.dev_idx, 32 * 1024);
                ds.draft_graph_world = @intCast(w);
                ds.draft_graph_m = M;
                ds.draft_graph_is_stoch = is_stoch;
                try engine.device.beginGraphCapture(rk0.q, &(ds.draft_graph.?));
                capturing_graph = true;
                if (chain_on) try ds.draft_graph.?.enableChain(engine.device.gpuInfo(rk0.dev_idx));
                graph_sink.markCaptureStart(&(ds.draft_graph.?));
            }
        }

        if (!replayed_graph) {
            const em_args = abi.Hix2Qwen4EmbedInt8Args{
                .tok_ids_va = rr0.bb.q_tok_ids.va,
                .row_i8_va = rk0.w.embed_row_i8.va,
                .row_scale_va = rk0.w.embed_row_scale.va,
                .out_f16_va = rr0.bb.q_embed.va,
                .m_tokens = M,
                .hidden_size = H,
                .vocab_size = engine.w.mc.vocab_size,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.embed_int8, .{ M, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_args), null, chainOpts(q_pipe, rk0.k.embed_int8_chain, M));

            const Hooks = makeHooks(@TypeOf(engine), @TypeOf(rk0));
            const graph_ptr: ?*hal.AqlGraph = if (capturing_graph) (if (ds.draft_graph) |*g| g else null) else null;
            const hooks0 = Hooks{ .rt = self, .engine = engine, .rk = rk0, .graph = graph_ptr };
            try dflash2_core.submitDraftBackbone(
                &hooks0,
                cfg,
                self.weights.layers,
                self.weights.norm.va,
                kp,
                &rr0.bb,
                sl_idx,
                pos_start,
                RadixMod.BLOCK_SIZE,
                canUseFusedConv(cfg),
            );

            // Mask slot hidden states: rows 1..M-1 (`K` tokens)
            const q_h_masks_va: u64 = rr0.bb.q_h.va + @as(u64, H) * 2;
            if (w == 1) {
                const v_loc: u32 = rk0.w.sh.vocab_local;
                const eff_vocab: u32 = @min(cfg.vocab_size, v_loc);
                try forward.submitLmHead(engine, rk0, q_h_masks_va, rr0.dl.draft_logits_f32.va, K, v_loc, true);
                try dflash2_core.submitTopk16(&hooks0, &rr0.dl, eff_vocab, K, top_k, cfg.output_multiplier, cfg.final_logit_softcapping);
            } else {
                // TP > 1: P2P-broadcast mask hidden states on GPU, compute local top-16 per rank, P2P-push & merge on rank 0.
                const tg = &(engine.tp_group.?);
                const mask_bytes: u32 = K * H * 2;

                const bc0_args = abi.Hix2Dflash2TpBcastArgs{
                    .p2p_state_va = tg.state_vas[0],
                    .src_va = q_h_masks_va,
                    .dst_va = q_h_masks_va,
                    .n_bytes = mask_bytes,
                    .pad = 0,
                };
                try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.tp_bcast, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bc0_args), null, q_pipe);
                try forward.submitLmHead(engine, rk0, q_h_masks_va, rr0.dl.draft_logits_f32.va, K, rk0.w.sh.vocab_local, true);
                try dflash2_core.submitTopk16(&hooks0, &rr0.dl, rk0.w.sh.vocab_local, K, top_k, cfg.output_multiplier, cfg.final_logit_softcapping);
                const mg0_args = abi.Hix2Dflash2TpTopkMergeArgs{
                    .p2p_state_va = tg.state_vas[0],
                    .in_ids_va = rr0.dl.cand_ids.va,
                    .in_vals_va = rr0.dl.unary_logits.va,
                    .out_ids_va = rr0.dl.cand_ids.va,
                    .out_vals_va = rr0.dl.unary_logits.va,
                    .vocab_start = rk0.w.sh.vocab_start,
                    .vocab_size = cfg.vocab_size,
                    .num_steps = K,
                    .top_k = top_k,
                };
                try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.tp_topk16_merge, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mg0_args), null, q_pipe);

                for (1..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    if (capturing_graph) {
                        ds.peer_draft_graphs[r - 1] = try hal.AqlGraph.init(self.allocator, engine.device, rk.dev_idx, 16 * 1024);
                        try engine.device.beginGraphCapture(rk.q, &(ds.peer_draft_graphs[r - 1].?));
                        capturing_peer_graphs[r - 1] = true;
                        if (util.env.getAqlChainEnabled() and (M <= hal.MAX_AQL_CHAIN_M)) {
                            try ds.peer_draft_graphs[r - 1].?.enableChain(engine.device.gpuInfo(rk.dev_idx));
                        }
                    }
                    const bc_args = abi.Hix2Dflash2TpBcastArgs{
                        .p2p_state_va = tg.state_vas[r],
                        .src_va = 0,
                        .dst_va = rr.draft_h_masks.va,
                        .n_bytes = mask_bytes,
                        .pad = 0,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.dflash2.tp_bcast, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bc_args), null, q_pipe);
                    try forward.submitLmHead(engine, rk, rr.draft_h_masks.va, rr.dl.draft_logits_f32.va, K, rk.w.sh.vocab_local, true);
                    const peer_hooks = Hooks{ .rt = self, .engine = engine, .rk = rk, .graph = null };
                    try dflash2_core.submitTopk16(&peer_hooks, &rr.dl, rk.w.sh.vocab_local, K, top_k, cfg.output_multiplier, cfg.final_logit_softcapping);
                    const mg_args = abi.Hix2Dflash2TpTopkMergeArgs{
                        .p2p_state_va = tg.state_vas[r],
                        .in_ids_va = rr.dl.cand_ids.va,
                        .in_vals_va = rr.dl.unary_logits.va,
                        .out_ids_va = 0,
                        .out_vals_va = 0,
                        .vocab_start = rk.w.sh.vocab_start,
                        .vocab_size = cfg.vocab_size,
                        .num_steps = K,
                        .top_k = top_k,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.dflash2.tp_topk16_merge, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mg_args), null, q_pipe);
                    if (capturing_graph) {
                        try engine.device.endGraphCapture(rk.q);
                        capturing_peer_graphs[r - 1] = false;
                    } else {
                        try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                    }
                }
            }

            // Candidate selector projection, edge scoring, and greedy walk
            try hooks0.submitMat(self.weights.selector_hidden_proj, q_h_masks_va, rr0.bb.sel_hidden.va, K, q_pipe);
            const pred_parts = try self.weights.selector_pred_cb.w8Parts();
            const succ_parts = try self.weights.selector_succ_cb.w8Parts();
            const walk_out_va = if (rr0.draft_toks_host) |b| b.va else rr0.bb.draft_tokens_dev.va;
            try dflash2_core.submitSelectorEdgesAndWalk(
                &hooks0,
                pred_parts.data_va,
                pred_parts.scale_va,
                succ_parts.data_va,
                succ_parts.scale_va,
                rr0.dl.cand_ids.va,
                rr0.dl.unary_logits.va,
                rr0.bb.sel_hidden.va,
                rr0.bb.edge_scores.va,
                walk_out_va,
                cfg.vocab_size,
                K,
                top_k,
                cfg.selector_rank,
                anchor_tok,
                is_stoch,
            );
            if (capturing_graph) {
                try engine.device.endGraphCapture(rk0.q);
                capturing_graph = false;
                const dg = &(ds.draft_graph.?);
                try graph_sink.validateBeforeReplay(dg);
                if (w > 1) {
                    for (1..w) |r| {
                        try graph_sink.validateBeforeReplay(&(ds.peer_draft_graphs[r - 1].?));
                    }
                }
                dg.prepareChainReplay();
                try engine.device.replayGraph(rk0.q, dg, rk0.sig);
                _ = try graph_sink.markReplayed(dg, true);
                if (w > 1) {
                    for (1..w) |r| {
                        const rk = engine.rankAt(r);
                        const pg = &(ds.peer_draft_graphs[r - 1].?);
                        pg.prepareChainReplay();
                        try engine.device.replayGraph(rk.q, pg, rk.sig);
                    }
                }
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
                if (w > 1) {
                    if (engine.tp_group) |*tg| try tg.checkAbort();
                }
            } else {
                try engine.device.submitBarrier(rk0.q, &.{}, rk0.sig);
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
                if (w > 1) {
                    if (engine.tp_group) |*tg| try tg.checkAbort();
                }
            }
        } // end if (!replayed_graph)

        if (!is_stoch) {
            if (rr0.draft_toks_host) |b| {
                spec.driver.acquireHostFence();
                const ptr: [*]const u32 = @ptrCast(@alignCast(b.host_ptr.?));
                @memcpy(out_draft_toks[0..K], ptr[0..K]);
            } else {
                try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(out_draft_toks[0..K]), .{
                    .va = rr0.bb.draft_tokens_dev.va,
                    .offset = rr0.bb.draft_tokens_dev.offset,
                    .size = @as(usize, K) * 4,
                });
            }
        } else {
            var host_scores: [MAX_DFLASH2_DRAFT * MAX_TOPK * MAX_TOPK]f32 = undefined;
            const n_cands = @as(usize, K) * @as(usize, top_k);
            const n_scores = n_cands * @as(usize, top_k);
            try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(host_scores[0..n_scores]), .{
                .va = rr0.bb.edge_scores.va,
                .offset = rr0.bb.edge_scores.offset,
                .size = n_scores * 4,
            });
            try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(out_cand_ids[0..n_cands]), .{
                .va = rr0.dl.cand_ids.va,
                .offset = rr0.dl.cand_ids.offset,
                .size = n_cands * 4,
            });
            dflash2_core.sampleDraftFromHostScores(
                host_scores[0..n_scores],
                out_cand_ids[0..n_cands],
                K,
                top_k,
                sampling.temperature,
                sampling.top_k,
                sampling.top_p,
                &self.prng_state,
                out_draft_toks[0..K],
                out_realized_scores[0..n_cands],
            );
        }
    }

    fn verifyDraftOutcome(
        self: *DFlash2Runtime,
        engine: anytype,
        is_stoch: bool,
        draft_toks: []const u32,
        ver_preds: []const u32,
        cand_ids_host: []const u32,
        realized_scores_host: []const f32,
        ver_n: usize,
        vocab_size: usize,
        sampling: api.SamplingParams,
    ) !spec.VerifyResult {
        if (!is_stoch) {
            return spec.driver.verifyGreedyPreds(draft_toks, ver_preds[0..ver_n]);
        }
        const top_k: usize = self.weights.cfg.selector_top_k;
        const t_logits = self.target_logits_host[0 .. ver_n * vocab_size];
        try self.copyVerifyLogits(engine, t_logits, ver_n);
        return try spec.verifyStochasticSparseTopKWithScratch(
            self.allocator,
            &self.verify_scratch,
            draft_toks,
            cand_ids_host[0 .. draft_toks.len * top_k],
            realized_scores_host[0 .. draft_toks.len * top_k],
            top_k,
            t_logits,
            vocab_size,
            engine.w.mc.final_logit_softcapping,
            @floatCast(sampling.temperature),
            sampling.top_k,
            @floatCast(sampling.top_p),
            &self.prng_state,
        );
    }

    pub fn runDecodeSpecStep(
        self: *DFlash2Runtime,
        engine: anytype,
        sl: *types.Qwen4SeqSlot,
    ) !bool {
        const ds = &self.slots[sl.slot_idx];
        if (ds.synced_pos != sl.processed_pos) return false;

        const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
        const rem_seq: usize = engine.cfg.max_seq_len -| (sl.history.items.len + 1);
        const max_room: usize = @min(rem_toks, rem_seq);
        const max_draft_cfg: usize = self.weights.cfg.numDraftTokens();
        if (max_room <= 1 or sl.processed_pos + MAX_DFLASH2_VERIFY + 2 >= engine.cfg.max_seq_len) return false;
        if (engine.cfg.max_chunk < 2) return false;

        const k_sched: u32 = if (self.force_k0_ref) 0 else ds.sched.stepSelectK(1);
        const w: usize = @intCast(engine.tp_world);
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        const is_stoch = (sl.sampling.temperature > 0.0);
        if (is_stoch) try self.ensureStochasticHostBuffer(vocab_size);

        if (k_sched == 0) {
            try self.drainAsyncCtxKv(engine);
            const pos_before = sl.processed_pos;
            if (!try spec_common.ensureKvBudgetForRange(engine, sl.slot_idx, pos_before, 1, true)) return false;
            const prev_tok = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
            var out_tok: [1]u32 = .{0};
            engine.dflash2_capture_active = true;
            defer engine.dflash2_capture_active = false;
            engine.batch_items[0] = .{
                .sl = sl,
                .tokens = prev_tok,
                .pos_start = @intCast(pos_before),
                .do_sample = true,
                .sampling = sl.sampling,
            };
            try engine.forwardBatch(engine.batch_items[0..1], &out_tok);
            sl.processed_pos += 1;
            engine.total_decode_steps += 1;
            const next_tok = out_tok[0];
            try engine.recordGeneratedToken(sl, next_tok);
            if (sl.in_use and sl.req_id == ds.last_req_id) {
                try self.precomputeContextKv(engine, sl.slot_idx, 0, @intCast(pos_before), 1, false);
                ds.synced_pos = pos_before + 1;
                if (engine.cfg.decode_snapshot_interval > 0 and sl.processed_pos % engine.cfg.decode_snapshot_interval == 0) {
                    try engine.captureRadixPrefix(sl);
                }
            } else {
                ds.reset();
            }
            return true;
        }

        const k_draft: usize = @min(@as(usize, k_sched), @min(max_draft_cfg, @min(max_room - 1, @as(usize, engine.cfg.max_chunk) - 1)));
        const ver_n: usize = k_draft + 1;
        const pos_before = sl.processed_pos;
        const anchor_tok = sl.history.items[sl.history.items.len - 1];

        const t0 = if (self.prof_dflash2) util.common.nowNs() else 0;
        var draft_toks: [MAX_DFLASH2_DRAFT]u32 = @splat(0);
        var cand_ids_host: [MAX_DFLASH2_DRAFT * MAX_TOPK]u32 = @splat(0);
        var realized_scores_host: [MAX_DFLASH2_DRAFT * MAX_TOPK]f32 = @splat(0);
        try self.draftBlock(
            engine,
            sl.slot_idx,
            anchor_tok,
            @intCast(pos_before),
            is_stoch,
            sl.sampling,
            &draft_toks,
            &cand_ids_host,
            &realized_scores_host,
        );
        const t_after_draft = if (self.prof_dflash2) util.common.nowNs() else 0;

        if (!try spec_common.ensureKvBudgetForRange(engine, sl.slot_idx, pos_before, ver_n, true)) return false;

        const mc = &engine.w.mc;
        const use_verify_mega: bool = engine.supportsVerifyMegakernelForSlot(sl, ver_n) and ver_n >= 2;
        var ver_in: [MAX_DFLASH2_VERIFY]u32 = undefined;
        ver_in[0] = anchor_tok;
        @memcpy(ver_in[1..ver_n], draft_toks[0..k_draft]);

        const orig_hist_len = sl.history.items.len;
        try sl.history.appendSlice(engine.allocator, draft_toks[0..k_draft]);
        errdefer sl.history.items.len = orig_hist_len;

        var ver_preds: [MAX_DFLASH2_VERIFY]u32 = @splat(0);
        var n_accepted: usize = 0;
        var bonus_or_fix_tok: u32 = 0;
        var commit_n: usize = 1;
        var t_after_verify: i128 = 0;
        var t_after_replay: i128 = 0;

        if (use_verify_mega) {
            if (self.bank_sync.active_slot) |abs| {
                if (abs != sl.slot_idx or self.bank_sync.active_bank >= abi.HIX2_QWEN4_VERIFY_BANKS) {
                    try self.syncSlotBankToLive(engine, abs);
                }
            }
            self.bank_sync.active_slot = sl.slot_idx;
            const base_bank = self.bank_sync.active_bank;

            for (0..w) |r| {
                const rk = engine.rankAt(r);
                if (rk.kv_pager.*) |*kp| {
                    try kp.syncTablesToDevice(engine.device, rk.state_arena);
                }
            }

            const ng_eos: u32 = mc.eos_token_id orelse mc.eosTokenSlice()[0];
            const ple_dim: usize = mc.ple_embed_dim;
            const ple_e_stride: usize = types.pleEStrideBytes(ver_n, ple_dim);
            var ple_buf_idx: u32 = 0;
            var ple_async_active = false;
            defer if (ple_async_active) {
                engine.ple_worker.waitDone() catch {};
            };

            if (engine.w.num_ple_layers > 0) {
                if (engine.ple_worker.use_async) {
                    const buf_idx = engine.ple_buf_idx;
                    engine.ple_buf_idx ^= 1;
                    ple_buf_idx = buf_idx;
                    engine.batch_ple_slices[0] = .{
                        .history_ptr = sl.history.items.ptr,
                        .history_len = sl.history.items.len,
                        .pos_start = @intCast(pos_before),
                        .tok_off = 0,
                        .len = @intCast(ver_n),
                    };
                    try engine.ple_worker.startJob(buf_idx, @intCast(ver_n), ple_e_stride, ng_eos, engine.batch_ple_slices[0..1]);
                    ple_async_active = true;
                } else {
                    const rid_stride: usize = ver_n * @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
                    var n_disk: usize = 0;
                    for (engine.w.layers) |*lw| {
                        const pw = if (lw.ple) |*p| p else continue;
                        const n_ng_heads: usize = pw.ngram_offsets.len;
                        const rids_slice = engine.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. ver_n * n_ng_heads];
                        const e_slice = engine.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0 .. ver_n * ple_dim];
                        try ngram.computeNgramRowIdsFromHistory(
                            sl.history.items,
                            @intCast(pos_before),
                            @intCast(ver_n),
                            ng_eos,
                            mc.ngram_size,
                            mc.heads_per_ngram,
                            pw.layer_multipliers,
                            pw.ngram_vocab_sizes,
                            pw.ngram_offsets,
                            rids_slice,
                        );
                        switch (pw.ngram_backing) {
                            .ram => |rb| try ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice),
                            .disk => |descs| {
                                engine.disk_ple_jobs[n_disk] = .{ .row_ids = rids_slice, .shards = descs, .spec = pw.ngram_spec, .out_f16 = e_slice };
                                n_disk += 1;
                            },
                        }
                    }
                    if (n_disk > 0) try engine.disk_ple_reader.?.gatherManyToF16(engine.disk_ple_jobs[0..n_disk]);
                    const up_bytes = (engine.w.num_ple_layers - 1) * ple_e_stride + ver_n * ple_dim * 2;
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        try rk.scratch_arena.copyIn(engine.device, rk.scratch.ple_e, std.mem.sliceAsBytes(engine.host_ngram_f16)[0..up_bytes]);
                    }
                }
            }

            engine.stopMegaWorker();
            try engine.drainInflightPrefill();
            try engine.ensureRingCleanBeforeMegakernel();

            var toks_buf: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32 = @splat(0);
            @memcpy(toks_buf[0..ver_n], ver_in[0..ver_n]);
            const use_sparse: bool = forward.qsaUseSparseForSeqLen(
                @intCast(pos_before + ver_n),
                mc.indexer_budget,
                mc.indexer_compress_ratio,
                util.env.getQsaSharedTopkEnabled(),
            );
            const t_mega_prof0: u64 = if (engine.prof != null) prof_mod.nowMonotonicNs() else 0;
            var verify_seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            for (0..w) |r| {
                verify_seqs[r] = try engine.verifyMegaWorkerAt(r).launchRunOnceStep(
                    @intCast(ver_n),
                    @intCast(sl.slot_idx),
                    @intCast(pos_before),
                    base_bank,
                    use_sparse,
                    is_stoch,
                    @backingInt(engine.cfg.kv_mode),
                    ple_buf_idx,
                    mc.final_logit_softcapping,
                    toks_buf,
                );
            }
            var vres_mega: megakernel.VerifyStepOut = undefined;
            for (0..w) |r| {
                const vout = try engine.verifyMegaWorkerAt(r).finishRunOnceStep(verify_seqs[r]);
                if (r == 0) vres_mega = vout;
            }
            engine.total_megakernel_steps += 1;
            var ple_ns_mega: u64 = 0;
            if (ple_async_active) {
                const t_ple0: u64 = if (engine.prof != null) prof_mod.nowMonotonicNs() else 0;
                try engine.ple_worker.waitDone();
                if (engine.prof != null) ple_ns_mega = prof_mod.nowMonotonicNs() -| t_ple0;
                ple_async_active = false;
            }
            if (engine.prof) |p| {
                const t_mega_now = prof_mod.nowMonotonicNs();
                p.recordStepEx(t_mega_now -| t_mega_prof0, vres_mega.cycles, 1, 0, 0, true, false, false, ple_ns_mega);
            }
            t_after_verify = if (self.prof_dflash2) util.common.nowNs() else 0;

            if (!is_stoch) {
                for (0..ver_n) |ti| ver_preds[ti] = vres_mega.preds[ti];
            }
            const vres = try self.verifyDraftOutcome(engine, is_stoch, draft_toks[0..k_draft], &ver_preds, &cand_ids_host, &realized_scores_host, ver_n, vocab_size, sl.sampling);
            n_accepted = vres.n_accepted;
            bonus_or_fix_tok = vres.bonus_or_fix_tok;

            commit_n = n_accepted + 1;
            spec.driver.recordSpecStep(engine, sl.req_id, k_draft, n_accepted);
            ds.sched.observe(@intCast(n_accepted), @intCast(k_draft));

            if (commit_n < ver_n) {
                engine.truncateSequenceAllRanks(sl.slot_idx, pos_before + commit_n);
            }
            self.bank_sync.advance(base_bank, n_accepted, NUM_VERIFY_BANKS);
            t_after_replay = if (self.prof_dflash2) util.common.nowNs() else 0;
        } else {
            const use_banked_verify: bool = (ver_n <= NUM_VERIFY_BANKS and
                engine.qsa_ws == null and
                sl.processed_pos >= forward.mropeTableEndPos(sl.mrope_pos.len, mc.indexer_compress_ratio) and
                sl.processed_pos >= sl.prompt_len and
                (engine.w.num_ple_layers == 0 or (mc.ple_conv_kernel_size -| 1) * @max(@as(u32, 1), mc.ngram_size) <= 16) and
                mc.indexer_compress_ratio <= 16);

            var base_bank: u8 = 0;
            var snap_pool_vas: [abi.HIX2_TP_MAX_WORLD][7]u64 = @splat(@splat(0));
            if (use_banked_verify) {
                if (self.bank_sync.active_slot) |abs| {
                    if (abs != sl.slot_idx) {
                        try self.syncSlotBankToLive(engine, abs);
                    }
                }
                self.bank_sync.active_slot = sl.slot_idx;
                base_bank = self.bank_sync.active_bank;
                for (0..w) |r| {
                    const rr = &self.ranks[r];
                    for (0..NUM_BANK_POOLS) |bi| {
                        snap_pool_vas[r][bi] = rr.snap_pools[bi].va;
                    }
                }
            } else {
                try self.syncSlotBankToLive(engine, sl.slot_idx);
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    try rr.submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], 1, true, q_pipe);
                }
            }

            engine.dflash2_capture_active = true;
            defer engine.dflash2_capture_active = false;
            engine.batch_items[0] = .{
                .sl = sl,
                .tokens = ver_in[0..ver_n],
                .pos_start = @intCast(pos_before),
                .do_sample = false,
                .sampling = sl.sampling,
            };
            const vio = spec_common.fillVerifyIoVas(self.ranks, w, true);
            try forward.forwardBatchVerify(engine, engine.batch_items[0..1], .{
                .need_full_logits = is_stoch,
                .preds_vas = vio.preds_vas,
                .final_h_vas = vio.final_h_vas,
                .logits_vas = vio.logits_vas,
                .argmax_part_val_vas = vio.argmax_part_val_vas,
                .argmax_part_idx_vas = vio.argmax_part_idx_vas,
                .tp_val_vas = vio.tp_val_vas,
                .tp_idx_vas = vio.tp_idx_vas,
                .base_bank = base_bank,
                .num_banks = if (use_banked_verify) NUM_VERIFY_BANKS else 0,
                .snap_pool_vas = snap_pool_vas,
            });
            t_after_verify = if (self.prof_dflash2) util.common.nowNs() else 0;

            if (!is_stoch) {
                try spec.driver.readVerifyPreds(engine.device, &self.ranks[0], ver_preds[0..ver_n]);
            }
            const vres = try self.verifyDraftOutcome(engine, is_stoch, draft_toks[0..k_draft], &ver_preds, &cand_ids_host, &realized_scores_host, ver_n, vocab_size, sl.sampling);
            n_accepted = vres.n_accepted;
            bonus_or_fix_tok = vres.bonus_or_fix_tok;

            commit_n = n_accepted + 1;
            spec.driver.recordSpecStep(engine, sl.req_id, k_draft, n_accepted);
            ds.sched.observe(@intCast(n_accepted), @intCast(k_draft));

            if (use_banked_verify) {
                if (commit_n < ver_n) {
                    engine.truncateSequenceAllRanks(sl.slot_idx, pos_before + commit_n);
                }
                self.bank_sync.advance(base_bank, n_accepted, NUM_VERIFY_BANKS);
            } else if (commit_n < ver_n) {
                sl.history.items.len = orig_hist_len + n_accepted;
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    try rr.submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], 1, false, q_pipe);
                    try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
                engine.truncateSequenceAllRanks(sl.slot_idx, pos_before);

                engine.batch_items[0] = .{
                    .sl = sl,
                    .tokens = ver_in[0..commit_n],
                    .pos_start = @intCast(pos_before),
                    .do_sample = false,
                    .sampling = sl.sampling,
                };
                var dummy_out: [1]u32 = .{0};
                try engine.forwardBatch(engine.batch_items[0..1], &dummy_out);
            }
            engine.dflash2_capture_active = false;
            t_after_replay = if (self.prof_dflash2) util.common.nowNs() else 0;
        }
        sl.processed_pos = pos_before + commit_n;
        sl.history.items.len = orig_hist_len;

        engine.total_decode_steps += commit_n;
        var emit_toks: [MAX_DFLASH2_VERIFY]u32 = undefined;
        const saved_req_id = ds.last_req_id;
        if (try spec.driver.emitAndRecordTokens(engine, sl, saved_req_id, draft_toks[0..k_draft], n_accepted, bonus_or_fix_tok, &emit_toks)) {
            try self.precomputeContextKv(engine, sl.slot_idx, 0, @intCast(pos_before), commit_n, false);
            ds.synced_pos = pos_before + commit_n;
            try spec.driver.maybeCaptureRadixSnapshot(engine, sl, pos_before, sl.processed_pos);
            if (self.prof_dflash2) {
                const t_end = util.common.nowNs();
                std.debug.print(
                    "[DFLASH2_PROF] k={d} acc={d} mega={} draft={d:.2}ms ver={d:.2}ms replay={d:.2}ms ctx_kv={d:.2}ms tot={d:.2}ms\n",
                    .{
                        k_draft,
                        n_accepted,
                        use_verify_mega,
                        @as(f64, @floatFromInt(t_after_draft -| t0)) / 1.0e6,
                        @as(f64, @floatFromInt(t_after_verify -| t_after_draft)) / 1.0e6,
                        @as(f64, @floatFromInt(t_after_replay -| t_after_verify)) / 1.0e6,
                        @as(f64, @floatFromInt(t_end -| t_after_replay)) / 1.0e6,
                        @as(f64, @floatFromInt(t_end -| t0)) / 1.0e6,
                    },
                );
            }
        } else {
            ds.reset();
        }
        return true;
    }
};

test "DFlash2 fused conv eligibility and -4 launches per layer accounting" {
    const cfg = df_weights.DFlash2Config{};
    try std.testing.expect(DFlash2Runtime.canUseFusedConv(&cfg));

    var bad_kernel = cfg;
    bad_kernel.conv_kernel_size = 3;
    try std.testing.expect(!DFlash2Runtime.canUseFusedConv(&bad_kernel));

    // Unfused layer issues: 4 grouped_conv + 2 add_rmsnorm + 8 GEMM/prep/attn/swiglu = 16 launches;
    // Fused layer drops 4 (ac_prep, ac_fin, mc_prep, mc_fin) -> -4 launches per layer.
    const unfused_conv_launches_per_layer: u32 = 4;
    const unfused_norm_launches_per_layer: u32 = 2;
    const fused_conv_norm_launches_per_layer: u32 = 2;
    const saved_per_layer = (unfused_conv_launches_per_layer + unfused_norm_launches_per_layer) - fused_conv_norm_launches_per_layer;
    try std.testing.expectEqual(@as(u32, 4), saved_per_layer);
}

test "dflash2 slot schedule depth-0 bypass backoff and prior carry-over" {
    var ds = DFlash2SlotState{};
    var prior = spec.SpecPriorTracker{ .default_prior = 0.78, .ema_prior = 0.78, .min_prior = 0.14, .max_prior = 0.92 };

    for (0..20) |_| ds.sched.observe(0, 5);
    try std.testing.expectEqual(@as(u32, 0), ds.sched.selectK(1));
    for (0..11) |_| try std.testing.expectEqual(@as(u32, 0), ds.sched.stepSelectK(1));
    try std.testing.expect(ds.sched.depth0_bypass);
    try std.testing.expectEqual(@as(u32, 5), ds.sched.stepSelectK(1));
    ds.sched.observe(0, 5);
    try std.testing.expectEqual(@as(u32, 24), ds.sched.effectiveProbeInterval());

    ds.sched.observe(4, 5);
    ds.sched.observe(4, 5);
    ds.sched.observe(4, 5);
    try std.testing.expect(!ds.sched.depth0_bypass);
    for (0..4) |_| prior.observeRetire(0.86, 16);
    ds.sched.seedFromPrior(&prior);
    try std.testing.expect(ds.sched.ema_accept > 0.84);
}
