//! Forward pass, AQL decode graph capture/replay, KvPager execution,
//! GLP v1-v4 hook dispatch, and logits/sampling runner for Muse-Glimmer-1.5.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const p2p_pp = @import("../../hal/p2p_pp.zig");
const pp_plan = @import("../../sched/pp_plan.zig");
const tp_group_mod = @import("../../sched/p2p_tp.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const kv_o1_mod = @import("../../mem/kv_o1.zig");
const model_config = @import("../../loader/model_config.zig");
const fitq2 = @import("../../loader/fitq2.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const fitq2_twopass = @import("../fitq2_twopass.zig");
const ggml_quant = @import("../../loader/ggml_quant.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const dense_gemm = @import("../dense_gemm.zig");
const prefill_heuristics = @import("../prefill_heuristics.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const cfgm = @import("config.zig");
const types = @import("types.zig");
const weights_mod = @import("weights.zig");

const Arena = arena_mod.VramArena;

const MAX_ATTN_SPLITS: u32 = types.max_attn_splits;
pub const MAX_LOGIT_ROWS: u32 = 16;
pub const MAX_DFLASH2_AUX: usize = 8;

pub const OnePassOpts = struct {
    verify_len: u32,
    draft_len: u32,
    total_m: u32,
    intra_mask_va: u64,
    rope_pos_va: u64,
    attn_partial_va: u64,
    logits_va: u64,
    argmax_part_val_va: u64,
    argmax_part_idx_va: u64,
    argmax_out_val_va: u64,
    out_tok_va: u64,
    carry_part_vals_va: u64,
    carry_part_ids_va: u64,
    carry_out_ids_va: u64,
    carry_out_wts_va: u64,
    draft_ids_va: u64,
    mask_token_id: u32,
    want_draft_argmax: bool,
};

const GlimmerGraphKey = struct {
    m_tokens: u32,
    seq_idx: usize, // used only when !is_batched so per-layer blockTableVaForSeq(li, seq_idx) matches
    is_batched: bool,
    is_onepass: bool = false,
    verify_len: u32 = 0,
    draft_len: u32 = 0,
    want_draft_argmax: bool = false,
    wmma_enabled: bool,
    kv_mode: types.KvCacheMode,
    kv_o1_mode: u2 = 0,
    kvo1_tier0_pos: bool = false,
    steer_enabled: bool,
    want_logits: bool,
    sample_all_rows: bool,
    capture_aux: bool,
    attn_splits: u32,
};

const GlimmerGraphCache = aql_graph.AqlGraphCache(GlimmerGraphKey, 8, 768 * 1024);

const TpGraphEntry = struct {
    key: GlimmerGraphKey,
    graphs: [abi.HIX2_TP_MAX_WORLD]aql_graph.AqlGraph,
    n_ranks: u32,
    last_used: u64 = 0,
};

const MAX_TP_GRAPHS: usize = 8;

/// Holds peer runners (ranks `1..tp_world-1`), shared `TpGroup`, and lockstep AQL graphs.
/// Attached exclusively to rank 0's `Runner` when `tp_world > 1`.
pub const TpBundle = struct {
    allocator: std.mem.Allocator,
    tp_world: u32,
    tp_group: tp_group_mod.TpGroup,
    peers: [abi.HIX2_TP_MAX_WORLD]Runner = undefined,
    queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
    graphs: std.ArrayList(TpGraphEntry) = .empty,
    graph_clock: u64 = 0,

    fn deinit(self: *TpBundle, device: hal.DeviceHAL, rank0: *Runner) void {
        _ = rank0;
        for (self.graphs.items) |*ge| {
            for (0..ge.n_ranks) |ri| ge.graphs[ri].deinit();
        }
        self.graphs.deinit(self.allocator);
        self.tp_group.deinit();
        for (1..self.tp_world) |ri| {
            self.peers[ri].deinit();
            device.freeSignal(self.peers[ri].dev_idx, self.sigs[ri]);
            device.destroyQueue(self.queues[ri]);
        }
        self.allocator.destroy(self);
    }
};

pub const Scratch = struct {
    tok_ids: arena_mod.VramSlice,
    h_resid: arena_mod.VramSlice,
    h_norm: arena_mod.VramSlice,
    q_buf: arena_mod.VramSlice,
    q_prep: arena_mod.VramSlice,
    attn_gate: arena_mod.VramSlice,
    attn_out: arena_mod.VramSlice,
    k_buf: arena_mod.VramSlice,
    v_buf: arena_mod.VramSlice,
    mlp_gu: arena_mod.VramSlice,
    mlp_gate: arena_mod.VramSlice,
    mlp_up: arena_mod.VramSlice,
    mlp_hid: arena_mod.VramSlice,
    ffn_out: arena_mod.VramSlice,
    act_i8: arena_mod.VramSlice,
    act_sc: arena_mod.VramSlice,
    act_sum: arena_mod.VramSlice,
    hi2v7_x_clean: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    dense_partial: arena_mod.VramSlice,
    attn_partial: arena_mod.VramSlice,
    batch_bt: arena_mod.VramSlice,
    batch_side: arena_mod.VramSlice,
    batch_pos: arena_mod.VramSlice,
    logits: arena_mod.VramSlice,
    argmax_part_val: arena_mod.VramSlice,
    argmax_part_idx: arena_mod.VramSlice,
    argmax_tp_val: arena_mod.VramSlice,
    argmax_tp_idx: arena_mod.VramSlice,
    out_tok: arena_mod.VramSlice,

    pub fn alloc(arena: *Arena, mc: *const model_config.ModelConfig, max_m: u32) !Scratch {
        return allocWithOpts(arena, mc, max_m, false);
    }

    pub fn allocWithOpts(arena: *Arena, mc: *const model_config.ModelConfig, max_m: u32, alloc_hi2v7_clean: bool) !Scratch {
        const m: usize = @max(@as(usize, 16), max_m);
        const H: usize = mc.hidden_size;
        const I: usize = mc.intermediate_size;
        const Q: usize = @as(usize, mc.num_attention_heads) * mc.head_dim;
        const KV: usize = @as(usize, mc.num_key_value_heads) * mc.head_dim;
        const V: usize = mc.vocab_size;
        const max_k: usize = @max(H, @max(I, Q));
        const sc_elems: usize = @max(@as(usize, 1), max_k / 32);

        const mlp_gu = try arena.alloc(m * 2 * I * 2, 256);
        return .{
            .tok_ids = try arena.alloc(m * 4, 256),
            .h_resid = try arena.alloc(m * H * 2, 256),
            .h_norm = try arena.alloc(m * H * 2, 256),
            .q_buf = try arena.alloc(m * Q * 2, 256),
            .q_prep = try arena.alloc(m * Q * 2, 256),
            .attn_gate = try arena.alloc(m * Q * 2, 256),
            .attn_out = try arena.alloc(m * Q * 2, 256),
            .k_buf = try arena.alloc(m * KV * 2, 256),
            .v_buf = try arena.alloc(m * KV * 2, 256),
            .mlp_gu = mlp_gu,
            .mlp_gate = .{ .va = mlp_gu.va, .offset = mlp_gu.offset, .size = m * I * 2 },
            .mlp_up = .{ .va = mlp_gu.va + m * I * 2, .offset = mlp_gu.offset + m * I * 2, .size = m * I * 2 },
            .mlp_hid = try arena.alloc(m * I * 2, 256),
            .ffn_out = try arena.alloc(m * H * 2, 256),
            .act_i8 = try arena.alloc(m * max_k, 256),
            .act_sc = try arena.alloc(m * sc_elems * 4, 256),
            .act_sum = try arena.alloc(m * sc_elems * 4, 256),
            .hi2v7_x_clean = if (alloc_hi2v7_clean) try arena.alloc(m * max_k * 2, 256) else .{ .va = 0, .offset = 0, .size = 0 },
            .dense_partial = try arena.alloc(16 * 1024 * 1024, 256),
            .attn_partial = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * mc.num_attention_heads * MAX_ATTN_SPLITS * (mc.head_dim + 2) * 4, 256),
            .batch_bt = try arena.alloc(@as(usize, mc.num_hidden_layers) * types.max_batch_slots * 8, 256),
            .batch_side = try arena.alloc(@as(usize, mc.num_hidden_layers) * types.max_batch_slots * 8, 256),
            .batch_pos = try arena.alloc(types.max_batch_slots * 4, 256),
            .logits = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * V * 4, 256),
            .argmax_part_val = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 64 * 4, 256),
            .argmax_part_idx = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 64 * 4, 256),
            .argmax_tp_val = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 4, 256),
            .argmax_tp_idx = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 4, 256),
            .out_tok = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * 4, 256),
        };
    }
};

pub const SpotlightLayerArgs = struct {
    layer_idx: usize,
    seq_idx: usize,
    q_prep_va: u64,
    q_m: u32,
    q_pos_start: u32,
};

pub const SpotlightHook = struct {
    ctx: *anyopaque,
    onLayer: *const fn (ctx: *anyopaque, q: hal.QueueHandle, args: SpotlightLayerArgs) anyerror!void,
};

pub const Runner = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []u8,
    mem_kind: hal.MemKind,

    w: weights_mod.Weights,
    k: types.Kernels,
    wmma_enabled: bool,
    kv_mode: types.KvCacheMode,
    max_chunk: u32,
    max_seq_len: u32,
    enforce_zero_eager_decode: bool = true,

    arena_w: Arena,
    arena_kv: Arena,
    arena_scratch: Arena,
    kv_pager: kv_pager.KvPager,
    rkv_side_slices: []arena_mod.VramSlice = &.{},
    scratch: Scratch,
    graph_cache: GlimmerGraphCache = .{},

    host_embed_stage: []u16,
    kv_o1: ?kv_o1_mod.KvO1Runtime = null,
    vram_arbiter: ?kv_o1_mod.vram_arbiter.VramBudgetArbiter = null,
    steer: ?types.GlimmerSteerRuntime = null,
    steer_sum_f32: ?arena_mod.VramSlice = null,
    arena_steer: ?Arena = null,

    last_decode_mode: ?aql_graph.DecodeDispatchMode = null,
    spotlight: ?SpotlightHook = null,

    pp_stage: ?pp_plan.StageSlice = null,
    pp_in: ?*p2p_pp.StageChannel = null,
    pp_out: ?*p2p_pp.StageChannel = null,
    pp_seq: u32 = 1,
    tp: ?*TpBundle = null,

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
        ecfg: types.EngineConfig,
        kv_global_blocks: u32,
    ) !Runner {
        const info = try weights_mod.readVramInfoForTpStage(allocator, io, spec_path, ecfg.tp_world, ecfg.tp_rank, ecfg.stage);
        const tp_plan = try types.GlimmerTpPlan.init(&info.mc, ecfg.tp_world, ecfg.tp_rank);
        const local_mc = tp_plan.localModelConfig(&info.mc);
        const is_metal = (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET);
        const wmma_enabled = if (is_metal) blk_m: {
            if (ecfg.wmma_mode == .on) return error.UnsupportedWmmaTarget;
            break :blk_m false;
        } else try cfgm.resolveWmmaEnabled(device.gfxTarget(dev_idx), ecfg.wmma_mode);

        const eff_host_embed = ecfg.host_embed orelse info.host_embed_recommended;
        const est_w = if (eff_host_embed) info.weights_host_embed_bytes else info.weights_dev_embed_bytes;
        const w_budget: usize = @intCast(std.mem.alignForward(u64, @max(est_w, 256 * 1024 * 1024) + 32 * 1024 * 1024, 4096));

        // Precompute scratch, KV, and KirKvO1 budgets and enforce the hard KFD safety
        // watermark via VramBudgetArbiter BEFORE allocating any GPU arenas.
        const pre_hi2v7_clean = if (info.mc.quant_format.isHi2V7()) types.hi2v7CleanScratchBytes(&local_mc, ecfg.max_chunk) else 0;
        const pre_scratch_bytes = types.estimateScratchVramBytes(&local_mc, ecfg.max_chunk) + pre_hi2v7_clean;
        var specs_buf: [128]kv_pager.KvLayerSpec = undefined;
        const specs = types.buildKvLayerSpecsForStage(&local_mc, ecfg.stage, &specs_buf);
        const is_kvo1_tier0 = types.isKvO1Tier0Active(ecfg.kv_o1);
        const kv_est = types.estimateKvBytesWithO1ForStage(&local_mc, ecfg.stage, ecfg.kv_mode, ecfg.max_seq_len, ecfg.max_active_seqs, ecfg.kv_o1, ecfg.max_chunk);
        const eff_global_blocks: u32 = if (is_kvo1_tier0)
            kv_est.global_blocks
        else
            @max(kv_est.global_blocks, kv_global_blocks);
        const eff_swa_blocks: u32 = resolvePagerPoolBlocks(specs, ecfg.max_active_seqs, 0);
        const pool_sizes = kv_pager.KvPager.KvPoolSizes{
            .global_blocks = eff_global_blocks,
            .swa_blocks = if (eff_swa_blocks > 0) eff_swa_blocks else eff_global_blocks,
        };
        const pager_max_seq_len: usize = if (is_kvo1_tier0)
            @as(usize, kv_est.per_seq_global_blocks) * types.KV_BLOCK_SIZE
        else
            ecfg.max_seq_len;
        const eff_kv_bytes = kv_pager.KvPager.requiredArenaBytesWithPoolSizes(
            ecfg.kv_mode,
            specs,
            ecfg.max_active_seqs,
            pool_sizes,
            pager_max_seq_len,
            local_mc.num_key_value_heads,
            local_mc.head_dim,
        ) + blk_side: {
            var sb: usize = 0;
            if (kv_pager.isHi2Kv(ecfg.kv_mode)) {
                for (specs) |sp| {
                    sb += ecfg.max_active_seqs * local_mc.num_key_value_heads * types.rkvSideSlotBytesPerKvHead(sp.window, local_mc.head_dim) + 256;
                }
            }
            break :blk_side sb;
        } + 8 * 1024 * 1024;
        var n_global_pre: usize = 0;
        for (specs) |sp| {
            if (sp.window == 0) n_global_pre += 1;
        }
        const pre_kv_o1_bytes: u64 = if (ecfg.kv_o1) |ko_opts|
            if (ko_opts.mode != .off and n_global_pre > 0)
                try kv_o1_mod.estimateDeviceBytes(
                    ko_opts.withMinDeltaTokens(ecfg.max_chunk),
                    n_global_pre,
                    local_mc.num_key_value_heads,
                    local_mc.head_dim,
                    local_mc.head_dim,
                    ecfg.max_active_seqs,
                )
            else
                0
        else
            0;
        const pre_aux_bytes = estimateAuxiliaryVramBytes(&local_mc, ecfg);
        const vram_arbiter_opt: ?kv_o1_mod.vram_arbiter.VramBudgetArbiter = if (ecfg.vram_budget_bytes > 0)
            try validateGlimmerVramBudget(
                ecfg.vram_budget_bytes,
                ecfg.kfd_safety_reserve_bytes,
                w_budget,
                eff_kv_bytes,
                pre_kv_o1_bytes,
                pre_scratch_bytes,
                pre_aux_bytes,
            )
        else
            null;

        var transferred_to_rn = false;
        var arena_w = try Arena.init(device, dev_idx, w_budget, mem_kind);
        errdefer if (!transferred_to_rn) arena_w.deinit(device);

        var w = try weights_mod.Weights.loadFromSpecForTpStage(allocator, io, device, &arena_w, spec_path, ecfg.host_embed, ecfg.tp_world, ecfg.tp_rank, ecfg.stage);
        errdefer if (!transferred_to_rn) w.deinit();
        if (is_metal and (w.has_fq4 or w.has_fitq or w.has_ggml)) {
            return error.UnsupportedFormatOnMetal;
        }

        const need_hi2v7_clean = weightsHasHi2V7Outliers(&w);
        const scratch_bytes = types.estimateScratchVramBytes(&local_mc, ecfg.max_chunk) +
            (if (need_hi2v7_clean) types.hi2v7CleanScratchBytes(&local_mc, ecfg.max_chunk) else 0);
        var arena_scratch = try Arena.init(device, dev_idx, @intCast(scratch_bytes), mem_kind);
        errdefer if (!transferred_to_rn) arena_scratch.deinit(device);

        const scratch = try Scratch.allocWithOpts(&arena_scratch, &local_mc, ecfg.max_chunk, need_hi2v7_clean);
        var arena_kv = try Arena.init(device, dev_idx, @intCast(eff_kv_bytes), mem_kind);
        errdefer if (!transferred_to_rn) arena_kv.deinit(device);

        var pager = try kv_pager.KvPager.initWithPoolSizes(
            allocator,
            device,
            &arena_kv,
            ecfg.kv_mode,
            specs,
            ecfg.max_active_seqs,
            pool_sizes,
            pager_max_seq_len,
            local_mc.num_key_value_heads,
            local_mc.head_dim,
            true,
        );
        errdefer if (!transferred_to_rn) pager.deinit();

        const k = try types.loadKernelsFull(
            allocator,
            io,
            device,
            dev_idx,
            hsaco_dir,
            w.has_fitq,
            w.has_fitq2,
            w.has_hi2v7,
            w.has_ggml,
            false,
            ecfg.solospec_adapter_spec != null,
            ecfg.steer_file != null,
        );
        if (is_kvo1_tier0 and k.qk_prep_onepass == null) {
            return error.MissingGlimmerOnePassQkPrepKernel;
        }
        if (kv_pager.isHi2Kv(ecfg.kv_mode)) {
            if (is_kvo1_tier0 or (ecfg.kv_o1 != null and ecfg.kv_o1.?.mode != .off)) {
                return error.UnsupportedHi2KvWithKvO1;
            }
            const gqa_chk = local_mc.num_attention_heads / @max(@as(u32, 1), local_mc.num_key_value_heads);
            if (local_mc.head_dim != 128 or (local_mc.num_attention_heads % local_mc.num_key_value_heads) != 0 or gqa_chk > 16) {
                return error.UnsupportedHi2KvGeometry;
            }
            if (k.rkv_qk_prep == null or k.rkv_attn_split[types.rkvModeIdx(ecfg.kv_mode)] == null) {
                return error.MissingHi2KvKernels;
            }
        }
        var rkv_side_slices: []arena_mod.VramSlice = &.{};
        if (kv_pager.isHi2Kv(ecfg.kv_mode)) {
            rkv_side_slices = try allocator.alloc(arena_mod.VramSlice, specs.len);
            errdefer if (!transferred_to_rn) allocator.free(rkv_side_slices);
            for (specs, 0..) |sp, li| {
                const sb = ecfg.max_active_seqs * local_mc.num_key_value_heads * types.rkvSideSlotBytesPerKvHead(sp.window, local_mc.head_dim);
                rkv_side_slices[li] = try arena_kv.alloc(sb, 256);
                try arena_kv.zeroSlice(allocator, device, rkv_side_slices[li]);
            }
        }

        const host_embed_stage = try allocator.alloc(u16, @as(usize, ecfg.max_chunk) * w.mc.hidden_size);
        errdefer if (!transferred_to_rn) allocator.free(host_embed_stage);

        const hsaco_dup = try allocator.dupe(u8, hsaco_dir);
        errdefer if (!transferred_to_rn) allocator.free(hsaco_dup);

        var rn = Runner{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .q = q,
            .sig = sig,
            .hsaco_dir = hsaco_dup,
            .mem_kind = mem_kind,
            .w = w,
            .k = k,
            .wmma_enabled = wmma_enabled,
            .kv_mode = ecfg.kv_mode,
            .max_chunk = ecfg.max_chunk,
            .max_seq_len = ecfg.max_seq_len,
            .enforce_zero_eager_decode = ecfg.enforce_zero_eager_decode,
            .arena_w = arena_w,
            .arena_kv = arena_kv,
            .arena_scratch = arena_scratch,
            .kv_pager = pager,
            .rkv_side_slices = rkv_side_slices,
            .scratch = scratch,
            .host_embed_stage = host_embed_stage,
            .vram_arbiter = vram_arbiter_opt,
            .pp_stage = ecfg.stage,
        };
        transferred_to_rn = true;
        errdefer rn.deinit();

        if (ecfg.steer_file) |sf| {
            try rn.attachSteer(io, sf, ecfg.steer_alpha, ecfg.steer_layers, ecfg.steer_allow_hook_mismatch);
        }
        if (ecfg.kv_o1) |ko_opts| {
            if (ko_opts.mode != .off) {
                var global_layers: std.ArrayList(usize) = .empty;
                defer global_layers.deinit(allocator);
                for (rn.w.layers, 0..) |lw, li| {
                    if (!lw.is_sliding) try global_layers.append(allocator, li);
                }
                if (global_layers.items.len > 0) {
                    rn.kv_o1 = try kv_o1_mod.KvO1Runtime.init(
                        allocator,
                        io,
                        device,
                        dev_idx,
                        hsaco_dir,
                        mem_kind,
                        rn.w.layers.len,
                        global_layers.items,
                        local_mc.num_key_value_heads,
                        local_mc.head_dim,
                        local_mc.head_dim,
                        ecfg.max_active_seqs,
                        ko_opts.withMinDeltaTokens(ecfg.max_chunk),
                    );
                }
            }
        }
        return rn;
    }

    /// Initializes peer runners (`1..tp_world-1`) and shared `TpGroup` attached to rank 0 (`self`).
    pub fn initTpPeers(
        self: *Runner,
        io: std.Io,
        topo: hal.TopologyInfo,
        dev_indices: []const u32,
        spec_path: []const u8,
        ecfg_base: types.EngineConfig,
        kv_global_blocks: u32,
    ) !void {
        const tp_w: u32 = @intCast(dev_indices.len);
        if (tp_w <= 1) return;
        if (tp_w > abi.HIX2_TP_MAX_WORLD) return error.InvalidTpWorld;
        if (dev_indices[0] != self.dev_idx) return error.InvalidArgs;

        const bundle = try self.allocator.create(TpBundle);
        errdefer self.allocator.destroy(bundle);
        bundle.* = .{
            .allocator = self.allocator,
            .tp_world = tp_w,
            .tp_group = undefined,
        };
        bundle.queues[0] = self.q;
        bundle.sigs[0] = self.sig.*;

        var inited_peers: usize = 1;
        errdefer {
            for (1..inited_peers) |ri| {
                bundle.peers[ri].deinit();
                self.device.freeSignal(bundle.peers[ri].dev_idx, bundle.sigs[ri]);
                self.device.destroyQueue(bundle.queues[ri]);
            }
        }
        for (1..tp_w) |ri| {
            const dev_i = dev_indices[ri];
            const pq = try self.device.createQueue(dev_i, .normal);
            errdefer self.device.destroyQueue(pq);
            const psig = try self.device.allocSignal(dev_i);
            errdefer self.device.freeSignal(dev_i, psig);
            bundle.queues[ri] = pq;
            bundle.sigs[ri] = psig;
            var ecfg_r = ecfg_base;
            ecfg_r.tp_world = tp_w;
            ecfg_r.tp_rank = @intCast(ri);
            bundle.peers[ri] = try Runner.init(
                self.allocator,
                io,
                self.device,
                dev_i,
                pq,
                &bundle.sigs[ri],
                self.hsaco_dir,
                self.mem_kind,
                spec_path,
                ecfg_r,
                kv_global_blocks,
            );
            inited_peers += 1;
        }
        // Refresh sig pointers after peers are placed in bundle storage.
        for (1..tp_w) |ri| bundle.peers[ri].sig = &bundle.sigs[ri];

        const tp_bytes = @max(@as(usize, 4 * 1024 * 1024), @as(usize, self.max_chunk) * self.w.mc.hidden_size * 4);
        bundle.tp_group = try tp_group_mod.TpGroup.initWithOpts(
            self.allocator,
            io,
            self.device,
            self.hsaco_dir,
            topo,
            self.mem_kind,
            dev_indices,
            tp_bytes,
            .{
                .autotune = .{
                    .prefill_elems = @as(usize, self.max_chunk) * self.w.mc.hidden_size,
                    .decode_elems = self.w.mc.hidden_size,
                },
            },
        );
        self.tp = bundle;
    }

    pub fn tpWorld(self: *const Runner) u32 {
        return if (self.tp) |b| b.tp_world else 1;
    }

    pub fn rankPtr(self: *Runner, ri: usize) *Runner {
        return if (ri == 0) self else &self.tp.?.peers[ri];
    }

    pub fn freeSequenceAll(self: *Runner, seq_idx: usize) void {
        self.kv_pager.freeSequence(seq_idx);
        if (self.tp) |b| {
            for (1..b.tp_world) |ri| b.peers[ri].kv_pager.freeSequence(seq_idx);
        }
    }

    pub fn resetRkvSideSlotAll(self: *Runner, seq_idx: usize) !void {
        try self.resetRkvSideSlot(seq_idx);
        if (self.tp) |b| {
            for (1..b.tp_world) |ri| try b.peers[ri].resetRkvSideSlot(seq_idx);
        }
    }

    pub fn setPpChannelsAll(self: *Runner, pp_ins: []const ?*p2p_pp.StageChannel, pp_outs: []const ?*p2p_pp.StageChannel) void {
        self.pp_in = if (pp_ins.len > 0) pp_ins[0] else null;
        self.pp_out = if (pp_outs.len > 0) pp_outs[0] else null;
        if (self.tp) |b| {
            for (1..b.tp_world) |ri| {
                b.peers[ri].pp_in = if (ri < pp_ins.len) pp_ins[ri] else null;
                b.peers[ri].pp_out = if (ri < pp_outs.len) pp_outs[ri] else null;
            }
        }
    }

    pub fn setPpSeqAll(self: *Runner, pp_seq: u32) void {
        self.pp_seq = pp_seq;
        if (self.tp) |b| {
            for (1..b.tp_world) |ri| b.peers[ri].pp_seq = pp_seq;
        }
    }

    pub fn deinit(self: *Runner) void {
        if (self.tp) |b| {
            self.tp = null;
            b.deinit(self.device, self);
        }
        self.graph_cache.deinit();
        if (self.kv_o1) |*ko| ko.deinit();
        if (self.steer) |*sr| sr.deinit();
        if (self.arena_steer) |*as| as.deinit(self.device);
        self.allocator.free(self.host_embed_stage);
        self.allocator.free(self.hsaco_dir);
        if (self.rkv_side_slices.len > 0) self.allocator.free(self.rkv_side_slices);
        self.kv_pager.deinit();
        self.arena_kv.deinit(self.device);
        self.arena_scratch.deinit(self.device);
        self.w.deinit();
        self.arena_w.deinit(self.device);
    }

    pub fn attachSteer(
        self: *Runner,
        io: std.Io,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
    ) !void {
        if (self.k.glp == null) {
            self.k.glp = try glp_runtime.GlpKernels.load(self.device, self.allocator, io, self.dev_idx, self.hsaco_dir);
        }
        const sum_bytes = std.mem.alignForward(usize, @as(usize, self.max_chunk) * self.w.mc.hidden_size * 4 + 4096, 4096);
        var a_steer = try Arena.init(self.device, self.dev_idx, sum_bytes, self.mem_kind);
        errdefer a_steer.deinit(self.device);
        const sum_sl = try a_steer.alloc(@as(usize, self.max_chunk) * self.w.mc.hidden_size * 4, 256);

        const sr = try types.GlimmerSteerRuntime.init(
            self.allocator,
            io,
            self.device,
            &self.w.mc,
            steer_file,
            steer_alpha,
            steer_layers,
            steer_allow_hook_mismatch,
            self.dev_idx,
            self.k.glp.?,
            self.mem_kind,
            self.max_chunk,
            self.pp_stage,
        );
        self.steer = sr;
        self.arena_steer = a_steer;
        self.steer_sum_f32 = sum_sl;
    }

    fn submitKernel(
        self: *Runner,
        kern: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        args: anytype,
        opts: hal.DispatchOpts,
    ) !void {
        try self.device.submitKernelEx(self.q, kern, grid, block, 0, std.mem.asBytes(args), null, opts);
    }

    pub fn gatherHostEmbeddings(self: *Runner, toks: []const u32, m_tokens: u32) !void {
        const H: usize = self.w.mc.hidden_size;
        const n_tok: usize = @intCast(m_tokens);
        switch (self.w.embed) {
            .host_fq4 => |hf| {
                const n_grp: usize = H / hf.group_size;
                const row_pk_bytes: usize = H / 2;
                for (0..n_tok) |t| {
                    const tok = toks[t];
                    if (tok >= hf.vocab) return error.TokenOutOfRange;
                    const dst = self.host_embed_stage[t * H ..][0..H];
                    const pk_row = hf.packed_u8[@as(usize, tok) * row_pk_bytes ..][0..row_pk_bytes];
                    const sc_row = hf.scale_f16[@as(usize, tok) * n_grp ..][0..n_grp];
                    const off_row = hf.offset_f16[@as(usize, tok) * n_grp ..][0..n_grp];
                    for (0..n_grp) |g| {
                        const sc_h: f16 = @bitCast(sc_row[g]);
                        const off_h: f16 = @bitCast(off_row[g]);
                        const sc_f: f32 = @floatCast(sc_h);
                        const off_f: f32 = @floatCast(off_h);
                        const c0 = g * hf.group_size;
                        var j: usize = 0;
                        while (j < hf.group_size) : (j += 2) {
                            const b = pk_row[(c0 + j) / 2];
                            const q0: f32 = @floatFromInt(b & 0x0F);
                            const q1: f32 = @floatFromInt((b >> 4) & 0x0F);
                            dst[c0 + j] = @bitCast(@as(f16, @floatCast((q0 + off_f) * sc_f)));
                            dst[c0 + j + 1] = @bitCast(@as(f16, @floatCast((q1 + off_f) * sc_f)));
                        }
                    }
                }
            },
            .host_bf16 => |hb| {
                for (0..n_tok) |t| {
                    const tok = toks[t];
                    if (tok >= hb.vocab) return error.TokenOutOfRange;
                    const src = hb.data[@as(usize, tok) * H ..][0..H];
                    const dst = self.host_embed_stage[t * H ..][0..H];
                    for (0..H) |c| dst[c] = util.common.bf16BitsToF16Bits(src[c]);
                }
            },
            .host_f16 => |hf16| {
                for (0..n_tok) |t| {
                    const tok = toks[t];
                    if (tok >= hf16.vocab) return error.TokenOutOfRange;
                    @memcpy(self.host_embed_stage[t * H ..][0..H], hf16.data[@as(usize, tok) * H ..][0..H]);
                }
            },
            .host_int8row => |hi8| {
                for (0..n_tok) |t| {
                    const tok = toks[t];
                    if (tok >= hi8.vocab) return error.TokenOutOfRange;
                    const s = hi8.scales[tok];
                    const src = hi8.q[@as(usize, tok) * H ..][0..H];
                    const dst = self.host_embed_stage[t * H ..][0..H];
                    for (0..H) |c| {
                        dst[c] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(src[c])) * s)));
                    }
                }
            },
            .host_ggml => |hg| {
                const row_bytes = try hg.kind.rowRawBytes(hg.hidden);
                const tmp_f32 = try self.allocator.alloc(f32, H);
                defer self.allocator.free(tmp_f32);
                for (0..n_tok) |t| {
                    const tok = toks[t];
                    if (tok >= hg.vocab) return error.TokenOutOfRange;
                    try ggml_quant.dequantRow(hg.kind, hg.raw[@as(usize, tok) * row_bytes ..][0..row_bytes], tmp_f32);
                    const dst = self.host_embed_stage[t * H ..][0..H];
                    for (0..H) |c| dst[c] = @bitCast(@as(f16, @floatCast(tmp_f32[c])));
                }
            },
            .none, .fq4, .f16 => return,
        }
        try self.device.copyH2D(
            self.arena_scratch.buf,
            self.scratch.h_resid.offset,
            std.mem.sliceAsBytes(self.host_embed_stage[0 .. n_tok * H]),
        );
    }

    fn launchEmbedOnDevice(self: *Runner, m_tokens: u32) !void {
        const H = self.w.mc.hidden_size;
        switch (self.w.embed) {
            .fq4 => |d| {
                if (self.k.is_metal) return error.UnsupportedFormatOnMetal;
                const ea = abi.Hix2Fq4EmbedLookupArgs{
                    .packed_va = d.packed_va,
                    .scale_va = d.scale_va,
                    .offset_va = d.offset_va,
                    .ids_va = self.scratch.tok_ids.va,
                    .out_va = self.scratch.h_resid.va,
                    .vocab_size = d.n_rows,
                    .hidden_size = d.k_cols,
                    .m_tokens = m_tokens,
                    .group_size = d.group_size,
                    .scale_out = 1.0,
                    .pad = 0,
                };
                try self.submitKernel(self.k.fq4_embed_lookup, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &ea, .{ .barrier = true });
            },
            .f16 => |emb_va| {
                const ga = abi.Hix2GlimmerEmbedGatherArgs{
                    .emb_va = emb_va,
                    .ids_va = self.scratch.tok_ids.va,
                    .out_va = self.scratch.h_resid.va,
                    .vocab_size = self.w.mc.vocab_size,
                    .hidden = H,
                    .m_tokens = m_tokens,
                    .pad = 0,
                };
                try self.submitKernel(self.k.embed_gather_f16, .{ m_tokens, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ga, .{ .barrier = true });
            },
            else => {},
        }
    }

    pub const ActQuantBufs = struct {
        i8_va: u64,
        sc_va: u64,
        sum_va: u64,
    };

    fn defaultActBufs(self: *const Runner) ActQuantBufs {
        return .{
            .i8_va = self.scratch.act_i8.va,
            .sc_va = self.scratch.act_sc.va,
            .sum_va = self.scratch.act_sum.va,
        };
    }

    pub fn launchQuantForMatWithBufs(self: *Runner, mat: types.Mat, x_va: u64, m_tokens: u32, bufs: ActQuantBufs) !void {
        switch (mat) {
            .fq4 => |d| {
                if (self.k.is_metal) return error.UnsupportedFormatOnMetal;
                const qa = abi.Hix2Fq4QuantA8Args{
                    .x_va = x_va,
                    .out_i8_va = bufs.i8_va,
                    .out_sc_va = bufs.sc_va,
                    .out_gsum_va = bufs.sum_va,
                    .n_rows = m_tokens,
                    .k_cols = d.k_cols,
                    .x_stride = 0,
                    .group_size = d.group_size,
                };
                try self.submitKernel(self.k.fq4_quant_a8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &qa, .{ .barrier = true });
            },
            .fitq => |fm| {
                if (fm.isFitq2()) {
                    if (!self.k.fitq2.loaded) return error.MissingKernelModule;
                    const qa = abi.Hix2FitqQuantA8Blk128Args{
                        .x_va = x_va,
                        .sign_in_va = fm.desc.sign_in_va,
                        .out_i8_va = bufs.i8_va,
                        .out_sc_va = bufs.sc_va,
                        .out_sum_va = bufs.sum_va,
                        .n_rows = m_tokens,
                        .k_cols = fm.desc.k_cols,
                        .rot_in = fm.desc.rot_in,
                        .x_stride = 0,
                        .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
                        ._pad = 0,
                    };
                    const lds_bytes: u32 = if (self.k.is_metal) 0 else fitq_loader_common.quantDynLdsBytes(fm.desc.rot_in);
                    try self.device.submitKernelEx(self.q, self.k.fitq2.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, lds_bytes, std.mem.asBytes(&qa), null, .{ .barrier = true });
                } else {
                    if (self.k.is_metal) return error.UnsupportedFormatOnMetal;
                    const qa = abi.Hix2FitqQuantA8Args{
                        .x_va = x_va,
                        .sign_in_va = fm.desc.sign_in_va,
                        .out_i8_va = bufs.i8_va,
                        .out_sc_va = bufs.sc_va,
                        .out_sum_va = bufs.sum_va,
                        .n_rows = m_tokens,
                        .k_cols = fm.desc.k_cols,
                        .rot_in = fm.desc.rot_in,
                        .x_stride = 0,
                    };
                    try self.submitKernel(self.k.fitq.quant_a8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &qa, .{ .barrier = true });
                }
            },
            .hi2v7 => |v7| {
                const kv7 = self.k.hi2_v7 orelse return error.MissingHi2V7Kernels;
                try hi2_v7_loader.launchStripAndFwhtQuantI8WithColOffAndStride(
                    self.device,
                    self.q,
                    kv7,
                    v7,
                    x_va,
                    self.scratch.hi2v7_x_clean.va,
                    bufs.i8_va,
                    bufs.sc_va,
                    m_tokens,
                    v7.cols,
                    v7.cols,
                    false,
                    .{ .barrier = true },
                );
            },
            .ggml => |gm| {
                if (self.k.is_metal) return error.UnsupportedFormatOnMetal;
                const qa = abi.Hix2GgmlQuantA8Args{
                    .x_va = x_va,
                    .out_i8_va = bufs.i8_va,
                    .out_sc_va = bufs.sc_va,
                    .out_sum_va = bufs.sum_va,
                    .n_rows = m_tokens,
                    .k_cols = gm.desc.k_cols,
                    .swiglu_mode = 0,
                    .x_stride = 0,
                };
                const qx: u32 = (gm.desc.k_cols / 4 + 255) / 256;
                try self.submitKernel(self.k.ggml.quant_a8, .{ qx, m_tokens, 1 }, .{ 256, 1, 1 }, &qa, .{ .barrier = true });
            },
            .f16 => {},
        }
    }

    pub fn launchQuantForMat(self: *Runner, mat: types.Mat, x_va: u64, m_tokens: u32) !void {
        return self.launchQuantForMatWithBufs(mat, x_va, m_tokens, self.defaultActBufs());
    }

    pub fn launchMatPreQuanted(
        self: *Runner,
        mat: types.Mat,
        x_f16_va: u64,
        out_va: u64,
        m_tokens: u32,
        out_f32: bool,
        opts: hal.DispatchOpts,
    ) !void {
        return self.launchMatPreQuantedWithBufs(mat, x_f16_va, out_va, m_tokens, out_f32, self.defaultActBufs(), opts);
    }

    pub fn launchMatPreQuantedWithBufs(
        self: *Runner,
        mat: types.Mat,
        x_f16_va: u64,
        out_va: u64,
        m_tokens: u32,
        out_f32: bool,
        bufs: ActQuantBufs,
        opts: hal.DispatchOpts,
    ) !void {
        return self.launchMatPreQuantedEx(mat, x_f16_va, out_va, m_tokens, out_f32, bufs, 0, false, opts);
    }

    pub fn launchMatPreQuantedEx(
        self: *Runner,
        mat: types.Mat,
        x_f16_va: u64,
        out_va: u64,
        m_tokens: u32,
        out_f32: bool,
        bufs: ActQuantBufs,
        out_stride_override: u32,
        skip_unrot: bool,
        opts: hal.DispatchOpts,
    ) !void {
        const arch = arch_spec.specForGfxTarget(self.device.gfxTarget(self.dev_idx));
        switch (mat) {
            .fq4 => |d| {
                if (self.k.is_metal) return error.UnsupportedFormatOnMetal;
                const fq4_bpw_x16: u32 = 64 + 512 / @max(@as(u32, 32), d.group_size);
                const is_k32 = (d.layout == abi.HIX2_FQ4_LAYOUT_KTILE32 and (d.n_rows & 31) == 0 and (d.k_cols & 255) == 0);
                if (m_tokens <= 8) {
                    const ga = abi.Hix2Fq4GemvA8Args{
                        .packed_va = d.packed_va,
                        .scale_va = d.scale_va,
                        .offset_va = d.offset_va,
                        .x_i8_va = bufs.i8_va,
                        .x_sc_va = bufs.sc_va,
                        .x_gsum_va = bufs.sum_va,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .n_rows = d.n_rows,
                        .k_cols = d.k_cols,
                        .out_stride = d.n_rows,
                        .group_size = d.group_size,
                        .out_f32 = @intFromBool(out_f32),
                        .use_slc = if (arch_spec.useSlcForMatrix(arch, m_tokens, 8, d.n_rows, d.k_cols, fq4_bpw_x16, m_tokens > 1)) 1 else 0,
                        .out_mult = 1.0,
                        .layout = d.layout,
                        .split_k = 1,
                    };
                    if (is_k32) {
                        try self.submitKernel(self.k.fq4_gemv_a8_k32, .{ d.n_rows / 32, 1, 1 }, .{ 256, 1, 1 }, &ga, opts);
                    } else {
                        const use_sk4 = (m_tokens <= 4 and d.n_rows <= 32768 and (d.n_rows & 1) == 0);
                        if (use_sk4) {
                            try self.submitKernel(self.k.fq4_gemv_a8_cta_sk4, .{ (d.n_rows + 1) / 2, 1, 1 }, .{ 256, 1, 1 }, &ga, opts);
                        } else {
                            try self.submitKernel(self.k.fq4_gemv_a8, .{ (d.n_rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &ga, opts);
                        }
                    }
                } else {
                    const ma = abi.Hix2Fq4GemmA8Args{
                        .packed_va = d.packed_va,
                        .scale_va = d.scale_va,
                        .offset_va = d.offset_va,
                        .x_i8_va = bufs.i8_va,
                        .x_sc_va = bufs.sc_va,
                        .x_gsum_va = bufs.sum_va,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .n_rows = d.n_rows,
                        .k_cols = d.k_cols,
                        .out_stride = d.n_rows,
                        .group_size = d.group_size,
                        .out_f32 = @intFromBool(out_f32),
                        // Stream SLC only on coalesced ktile32 M<=16 verify when exceeding LLC threshold (e.g. lm_head); uncoalesced GEMM requires use_slc=0.
                        .use_slc = if (is_k32 and m_tokens <= 16 and arch_spec.useSlcForMatrix(arch, m_tokens, 16, d.n_rows, d.k_cols, fq4_bpw_x16, true)) 1 else 0,
                        .out_mult = 1.0,
                        .layout = d.layout,
                        .split_k = 1,
                    };
                    if (is_k32) {
                        if (m_tokens <= 16) {
                            const kern = if (self.wmma_enabled) self.k.fq4_gemm_a8_wmma_m16_k32 else self.k.fq4_gemm_a8_nowmma_m16_k32;
                            try self.submitKernel(kern, .{ d.n_rows / 32, 1, 1 }, .{ 256, 1, 1 }, &ma, opts);
                        } else if (self.wmma_enabled) {
                            if (m_tokens >= 256 and d.n_rows >= 4096 and (m_tokens >= 768 or d.k_cols <= 6656)) {
                                const tm = (m_tokens + 127) / 128;
                                const tn = (d.n_rows + 127) / 128;
                                try self.submitKernel(self.k.fq4_gemm_a8_wmma_128x128_k32, .{ tm * tn, 1, 1 }, .{ 256, 1, 1 }, &ma, opts);
                            } else {
                                const tm = (m_tokens + 63) / 64;
                                const tn = (d.n_rows + 127) / 128;
                                try self.submitKernel(self.k.fq4_gemm_a8_wmma_k32, .{ tm * tn, 1, 1 }, .{ 256, 1, 1 }, &ma, opts);
                            }
                        } else {
                            try self.submitKernel(self.k.fq4_gemm_a8_nowmma_k32, .{ (m_tokens + 63) / 64, (d.n_rows + 63) / 64, 1 }, .{ 256, 1, 1 }, &ma, opts);
                        }
                    } else {
                        const kern = if (self.wmma_enabled) self.k.fq4_gemm_a8_wmma else self.k.fq4_gemm_a8_nowmma;
                        try self.submitKernel(kern, .{ (m_tokens + 63) / 64, (d.n_rows + 63) / 64, 1 }, .{ 256, 1, 1 }, &ma, opts);
                    }
                }
            },
            .fitq => |fm| {
                const fd = fm.desc;
                const is_v2 = fm.isFitq2();
                if (self.k.is_metal and !is_v2) return error.UnsupportedFormatOnMetal;
                if (if (is_v2) !self.k.fitq2.loaded else !self.k.fitq.loaded) return error.MissingKernelModule;
                const unrot_k = if (is_v2) self.k.fitq2.unrot_out else self.k.fitq.unrot_out;
                const g_r = (fd.r_total + 63) / 64;
                const out_stride: u32 = if (out_stride_override != 0) out_stride_override else fd.r_total;
                const cu_count = prefill_heuristics.cuCount(self.device, self.dev_idx);
                var fused_unrot = false;
                if (is_v2) {
                    const fk = self.k.fitq2.forCode(fd.code);
                    const use_v2_multi = m_tokens > 1 and m_tokens <= 8 and fk.has_m4_m8 and (g_r >= cu_count * 4);
                    if (m_tokens <= 4 or use_v2_multi) {
                        const use_sk4 = !use_v2_multi and (fd.r_total <= 32768 and (fd.r_total % 64) == 0);
                        const bpw_x16 = fitqBpwX16(true, fd.code);
                        const eff_tile_bm: u32 = if (use_v2_multi and m_tokens > 4) 8 else 4;
                        const use_slc: u32 = if (self.k.is_metal or arch.l3_infinity_cache_mb == 0)
                            0
                        else if (arch_spec.useSlcForMatrix(arch, m_tokens, eff_tile_bm, fd.r_total, fd.k_cols, bpw_x16, m_tokens > 1))
                            1
                        else
                            0;
                        const dv = abi.Hix2FitqGemvA8Args{
                            .x_i8_va = bufs.i8_va,
                            .x_sc_va = bufs.sc_va,
                            .x_sum_va = bufs.sum_va,
                            .desc_va = fm.desc_va,
                            .router_ids_va = 0,
                            .out_va = out_va,
                            .m_tokens = m_tokens,
                            .out_stride = out_stride,
                            .expert_mod = 1,
                            .x_src_div = 1,
                            .out_f32 = @intFromBool(out_f32),
                            .use_slc = use_slc,
                        };
                        const dv_kern = if (use_v2_multi)
                            (if (m_tokens <= 4) fk.gemv_a8_m4 else fk.gemv_a8_m8)
                        else if (use_sk4)
                            fk.gemv_a8_cta_sk4
                        else
                            fk.gemv_a8;
                        const dv_gy: u32 = if (use_v2_multi) 1 else m_tokens;
                        try self.submitKernel(
                            dv_kern,
                            .{ g_r, dv_gy, 1 },
                            .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                            &dv,
                            opts,
                        );
                    } else {
                        const is_bm16 = (m_tokens <= 16);
                        const is_bm64 = (m_tokens > 32);
                        const gl_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(self.q.dev_idx));
                        var did_twopass = false;
                        if (self.k.fitq2.has_metal_nax_twopass and m_tokens >= fitq2_twopass.METAL_NAX_MIN_M) {
                            if (self.k.fitq2.forCodeDecodeToI8(fd.code)) |dec_kern| {
                                if (fitq2_twopass.planMetalTwoPass(.{
                                    .min_m = fitq2_twopass.METAL_NAX_MIN_M,
                                    .min_code = abi.HIX2_FITQ_CODE_FQ0P5,
                                    .m_tokens = m_tokens,
                                    .r_total = fd.r_total,
                                    .k_total = fd.k_cols,
                                    .out_stride = out_stride,
                                    .code = fd.code,
                                    .rot_out = fd.rot_out,
                                    .apply_unrot = !skip_unrot and fd.rot_out > 1,
                                    .unit_bits = fd.pad[0],
                                    .eff_scale_va = fd.eff_scale_va,
                                    .out_signs_va = fd.out_signs_va,
                                    .scratch_bytes = self.scratch.dense_partial.size,
                                })) |tp| {
                                    const slot_va = self.scratch.dense_partial.va;
                                    const dec_opts: hal.DispatchOpts = .{ .barrier = opts.barrier, .release = null, .flush_doorbell = false, .suppress_doorbell = opts.suppress_doorbell };
                                    const last_opts: hal.DispatchOpts = .{ .barrier = true, .release = opts.release, .flush_doorbell = opts.flush_doorbell, .suppress_doorbell = opts.suppress_doorbell };
                                    const da = abi.Hix2Fitq2DecodeToI8Args{
                                        .desc_va = fm.desc_va,
                                        .out_i8_va = slot_va,
                                        .r0 = 0,
                                        .ns = tp.r_total,
                                        .n_kt = tp.n_kt,
                                        ._pad = 0,
                                    };
                                    try self.submitKernel(dec_kern, .{ fitq2_twopass.metalDecodeGridX(tp.n_kt), fitq2_twopass.metalDecodeGridY(tp.r_total), 1 }, .{ 128, 1, 1 }, &da, dec_opts);
                                    const use_bm64 = fitq2_twopass.metalUseBm64(m_tokens);
                                    const use_bm64_nounrot = use_bm64 and self.k.fitq2.pf_nax_i8_bm64_bn128_nounrot != null;
                                    const p2_k = if (use_bm64_nounrot)
                                        self.k.fitq2.pf_nax_i8_bm64_bn128_nounrot.?
                                    else if (use_bm64)
                                        self.k.fitq2.pf_nax_i8_bm64_bn128
                                    else if (tp.fuse_unrot)
                                        self.k.fitq2.pf_nax_i8_bm32_bn128_unrot
                                    else
                                        self.k.fitq2.pf_nax_i8_bm32_bn128;
                                    const p2_nt: u32 = if (use_bm64) 256 else 128;
                                    const fuse_p2_unrot = if (use_bm64_nounrot) false else tp.fuse_unrot;
                                    const mm2 = abi.Hix2FitqGemmA8Args{
                                        .x_i8_va = bufs.i8_va,
                                        .x_sc_va = bufs.sc_va,
                                        .x_sum_va = bufs.sum_va,
                                        .sorted_ids_va = slot_va,
                                        .cta_info_va = 0,
                                        .num_ctas_va = 0,
                                        .descs_va = fm.desc_va,
                                        .out_va = out_va,
                                        .pairs = m_tokens,
                                        .x_src_div = 1,
                                        .out_stride = out_stride,
                                        .expert_mod = 1,
                                        .out_f32 = @intFromBool(out_f32),
                                        .split_k = if (fuse_p2_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
                                    };
                                    try self.submitKernel(p2_k, .{ fitq2_twopass.metalGemmGridX(m_tokens), fitq2_twopass.metalGemmGridY(tp.r_total), 1 }, .{ p2_nt, 1, 1 }, &mm2, last_opts);
                                    fused_unrot = fuse_p2_unrot;
                                    did_twopass = true;
                                }
                            }
                        }
                        if (!did_twopass and is_bm64 and self.k.fitq2.has_twopass) {
                            if (self.k.fitq2.forCodeDecodeToI8(fd.code)) |dec_kern| {
                                if (fitq2_twopass.planTwoPass(.{
                                    .min_m = fitq2_twopass.DEFAULT_MIN_M,
                                    .min_code = fitq2_twopass.minCodeForArch(gl_spec.has_wmma_i8),
                                    .m_tokens = m_tokens,
                                    .r_total = fd.r_total,
                                    .k_total = fd.k_cols,
                                    .out_stride = out_stride,
                                    .code = fd.code,
                                    .rot_out = fd.rot_out,
                                    .apply_unrot = !skip_unrot and fd.rot_out > 1,
                                    .unit_bits = fd.pad[0],
                                    .eff_scale_va = fd.eff_scale_va,
                                    .out_signs_va = fd.out_signs_va,
                                    .scratch_bytes = self.scratch.dense_partial.size,
                                })) |tp| {
                                    const slot_va = self.scratch.dense_partial.va;
                                    var r0: u32 = 0;
                                    while (r0 < tp.r_total) : (r0 += tp.n_chunk) {
                                        const is_last = (r0 + tp.n_chunk >= tp.r_total);
                                        const ns = fitq2_twopass.chunkRowCount(tp, r0);
                                        const sk = tp.split_k;
                                        const fuse_u = tp.canFuseUnrot();
                                        const step_bar: hal.DispatchOpts = .{ .barrier = true, .release = null, .flush_doorbell = false, .suppress_doorbell = opts.suppress_doorbell };
                                        const last_opts: hal.DispatchOpts = if (is_last) .{ .barrier = true, .release = opts.release, .flush_doorbell = opts.flush_doorbell, .suppress_doorbell = opts.suppress_doorbell } else step_bar;
                                        const da = abi.Hix2Fitq2DecodeToI8Args{
                                            .desc_va = fm.desc_va,
                                            .out_i8_va = slot_va,
                                            .r0 = r0,
                                            .ns = ns,
                                            .n_kt = tp.n_kt,
                                            ._pad = 0,
                                        };
                                        try self.submitKernel(dec_kern, .{ fitq2_twopass.decodeGridX(ns, tp.n_kt), 1, 1 }, .{ 256, 1, 1 }, &da, if (r0 == 0) .{ .barrier = opts.barrier, .release = null, .flush_doorbell = false, .suppress_doorbell = opts.suppress_doorbell } else step_bar);
                                        const mm2 = abi.Hix2Fitq2I8GemmA8Args{
                                            .x_i8_va = bufs.i8_va,
                                            .x_sc_va = bufs.sc_va,
                                            .x_sum_va = bufs.sum_va,
                                            .w_i8_va = slot_va,
                                            .eff_scale_va = fitq2_twopass.effScaleVa(fd.eff_scale_va, r0),
                                            .out_signs_va = if (fuse_u) fitq2_twopass.outSignsVa(fd.out_signs_va, r0) else 0,
                                            .out_va = if (sk > 1) slot_va + tp.partial_off_bytes else fitq2_twopass.outVaOffset(out_va, r0, out_f32),
                                            .M = m_tokens,
                                            .ns = ns,
                                            .K = tp.k_total,
                                            .out_stride = if (sk > 1) ns else out_stride,
                                            .shift_c = tp.shift_c,
                                            .unit = tp.unit,
                                            .flags = (if (out_f32) abi.HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32 else 0) |
                                                (if (fuse_u) abi.HIX2_FITQ2_I8_GEMM_FLAG_UNROT else 0),
                                            .split_k = sk,
                                        };
                                        const p2_k = if (sk > 1) self.k.fitq2.i8_gemm_a8_bm64_bn128_splitk else self.k.fitq2.i8_gemm_a8_bm64_bn128;
                                        try self.submitKernel(p2_k, .{ fitq2_twopass.gemmGridX(m_tokens), fitq2_twopass.gemmGridY(ns), sk }, .{ 256, 1, 1 }, &mm2, if (sk > 1) step_bar else last_opts);
                                        if (sk > 1) {
                                            if (tp.fuse_unrot) {
                                                const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
                                                    .partial_va = slot_va + tp.partial_off_bytes,
                                                    .eff_scale_va = fitq2_twopass.effScaleVa(fd.eff_scale_va, r0),
                                                    .out_signs_va = fitq2_twopass.outSignsVa(fd.out_signs_va, r0),
                                                    .out_va = fitq2_twopass.outVaOffset(out_va, r0, out_f32),
                                                    .m_tokens = m_tokens,
                                                    .r_total = ns,
                                                    .out_stride = out_stride,
                                                    .split_k = sk,
                                                    .rot_out = fd.rot_out,
                                                    .out_f32 = @intFromBool(out_f32),
                                                };
                                                try self.submitKernel(self.k.fitq2.splitk_reduce_unrot, .{ (ns + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ur_args, last_opts);
                                            } else {
                                                const red_args = dense_gemm.makeV5SplitKReduceArgs(
                                                    slot_va + tp.partial_off_bytes,
                                                    fitq2_twopass.effScaleVa(fd.eff_scale_va, r0),
                                                    0,
                                                    fitq2_twopass.outVaOffset(out_va, r0, out_f32),
                                                    m_tokens,
                                                    ns,
                                                    out_stride,
                                                    sk,
                                                    out_f32,
                                                );
                                                try self.submitKernel(self.k.fitq2.splitk_reduce, .{ (ns + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, &red_args, last_opts);
                                            }
                                        }
                                    }
                                    fused_unrot = tp.fuse_unrot;
                                    did_twopass = true;
                                }
                            }
                        }
                        if (!did_twopass) {
                            const bn_fk = if (is_bm64) self.k.fitq2.forCodeBm64Bn128(fd.code) else fk;
                            const partial_cap: usize = @min(
                                hi2_v5.V5_SPLITK_MAX_ELEMS,
                                @as(usize, self.scratch.dense_partial.size) / @sizeOf(f32),
                            );
                            const plan = planFitq2DenseGemm(
                                fd,
                                m_tokens,
                                out_stride,
                                skip_unrot,
                                bn_fk.has_bm64_bn128,
                                cu_count,
                                partial_cap,
                            );
                            const sk = plan.split_k;
                            const mm = abi.Hix2FitqGemmA8Args{
                                .x_i8_va = bufs.i8_va,
                                .x_sc_va = bufs.sc_va,
                                .x_sum_va = bufs.sum_va,
                                .sorted_ids_va = 0,
                                .cta_info_va = 0,
                                .num_ctas_va = 0,
                                .descs_va = fm.desc_va,
                                .out_va = if (sk > 1) self.scratch.dense_partial.va else out_va,
                                .pairs = m_tokens,
                                .x_src_div = 1,
                                .out_stride = if (sk > 1) fd.r_total else out_stride,
                                .expert_mod = 1,
                                .out_f32 = if (sk > 1) 1 else @intFromBool(out_f32),
                                .split_k = if (sk > 1) sk else if (plan.fuse_bm64_bn128_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
                            };
                            const kern = if (is_bm16)
                                (if (sk > 1) fk.gemm_a8_bm16_splitk else fk.gemm_a8_bm16)
                            else if (plan.use_bn128)
                                (if (sk > 1) bn_fk.gemm_a8_bm64_bn128_splitk else bn_fk.gemm_a8_bm64_bn128)
                            else if (is_bm64)
                                (if (sk > 1) fk.gemm_a8_bm64_splitk else fk.gemm_a8_bm64)
                            else
                                (if (sk > 1) fk.gemm_a8_splitk else fk.gemm_a8);
                            var gemm_opts = opts;
                            if (sk > 1) {
                                // Serialize access to the shared dense_partial scratch buffer.
                                gemm_opts.barrier = true;
                                gemm_opts.release = null;
                                gemm_opts.flush_doorbell = false;
                            }
                            try self.submitKernel(
                                kern,
                                .{ plan.gx, plan.gy, if (sk > 1) sk else 1 },
                                .{ plan.nt, 1, 1 },
                                &mm,
                                gemm_opts,
                            );
                            switch (plan.reduceRoute()) {
                                .none => {
                                    fused_unrot = plan.fuse_bm64_bn128_unrot;
                                },
                                .splitk_reduce_unrot => {
                                    const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
                                        .partial_va = self.scratch.dense_partial.va,
                                        .eff_scale_va = fd.eff_scale_va,
                                        .out_signs_va = fd.out_signs_va,
                                        .out_va = out_va,
                                        .m_tokens = m_tokens,
                                        .r_total = fd.r_total,
                                        .out_stride = out_stride,
                                        .split_k = sk,
                                        .rot_out = fd.rot_out,
                                        .out_f32 = @intFromBool(out_f32),
                                    };
                                    const red_opts: hal.DispatchOpts = .{
                                        .barrier = true,
                                        .release = opts.release,
                                        .flush_doorbell = opts.flush_doorbell,
                                        .suppress_doorbell = opts.suppress_doorbell,
                                    };
                                    try self.submitKernel(
                                        self.k.fitq2.splitk_reduce_unrot,
                                        .{ (fd.r_total + 511) / 512, m_tokens, 1 },
                                        .{ 128, 1, 1 },
                                        &ur_args,
                                        red_opts,
                                    );
                                    fused_unrot = true;
                                },
                                .splitk_reduce => {
                                    const red_args = dense_gemm.makeV5SplitKReduceArgs(
                                        self.scratch.dense_partial.va,
                                        fd.eff_scale_va,
                                        0,
                                        out_va,
                                        m_tokens,
                                        fd.r_total,
                                        out_stride,
                                        sk,
                                        out_f32,
                                    );
                                    const red_opts: hal.DispatchOpts = .{
                                        .barrier = true,
                                        .release = opts.release,
                                        .flush_doorbell = opts.flush_doorbell,
                                        .suppress_doorbell = opts.suppress_doorbell,
                                    };
                                    try self.submitKernel(
                                        self.k.fitq2.splitk_reduce,
                                        .{ (fd.r_total + 255) / 256, m_tokens, 1 },
                                        .{ 256, 1, 1 },
                                        &red_args,
                                        red_opts,
                                    );
                                },
                            }
                        }
                    }
                } else {
                    const fk = self.k.fitq.forCode(fd.code);
                    if (m_tokens <= 4) {
                        const use_sk4 = (fd.r_total <= 32768 and (fd.r_total % 64) == 0);
                        const bpw_x16 = fitqBpwX16(false, fd.code);
                        const use_slc: u32 = if (arch_spec.useSlcForMatrix(arch, m_tokens, 4, fd.r_total, fd.k_cols, bpw_x16, m_tokens > 1))
                            1
                        else
                            0;
                        const dv = abi.Hix2FitqGemvA8Args{
                            .x_i8_va = bufs.i8_va,
                            .x_sc_va = bufs.sc_va,
                            .x_sum_va = bufs.sum_va,
                            .desc_va = fm.desc_va,
                            .router_ids_va = 0,
                            .out_va = out_va,
                            .m_tokens = m_tokens,
                            .out_stride = out_stride,
                            .expert_mod = 1,
                            .x_src_div = 1,
                            .out_f32 = @intFromBool(out_f32),
                            .use_slc = use_slc,
                        };
                        try self.submitKernel(
                            if (use_sk4) fk.gemv_a8_cta_sk4 else fk.gemv_a8,
                            .{ g_r, m_tokens, 1 },
                            .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                            &dv,
                            opts,
                        );
                    } else {
                        const mm = abi.Hix2FitqGemmA8Args{
                            .x_i8_va = bufs.i8_va,
                            .x_sc_va = bufs.sc_va,
                            .x_sum_va = bufs.sum_va,
                            .sorted_ids_va = 0,
                            .cta_info_va = 0,
                            .num_ctas_va = 0,
                            .descs_va = fm.desc_va,
                            .out_va = out_va,
                            .pairs = m_tokens,
                            .x_src_div = 1,
                            .out_stride = out_stride,
                            .expert_mod = 1,
                            .out_f32 = @intFromBool(out_f32),
                            .split_k = 0,
                        };
                        if (m_tokens <= 16) {
                            try self.submitKernel(fk.gemm_a8_bm16, .{ 1, (fd.r_total + 127) / 128, 1 }, .{ 128, 1, 1 }, &mm, opts);
                        } else if (m_tokens <= 32) {
                            try self.submitKernel(fk.gemm_a8, .{ (m_tokens + 31) / 32, g_r, 1 }, .{ 128, 1, 1 }, &mm, opts);
                        } else {
                            try self.submitKernel(fk.gemm_a8_bm64, .{ (m_tokens + 63) / 64, g_r, 1 }, .{ 256, 1, 1 }, &mm, opts);
                        }
                    }
                }
                if (!skip_unrot and !fused_unrot and fd.rot_out > 1) {
                    const ua = abi.Hix2FitqUnrotOutArgs{
                        .y_va = out_va,
                        .out_signs_va = fd.out_signs_va,
                        .descs_va = fm.desc_va,
                        .eids_va = 0,
                        .n_rows = m_tokens,
                        .n_cols = fd.r_total,
                        .rot_out = fd.rot_out,
                        .out_stride = out_stride,
                        .expert_mod = 1,
                        .is_f32 = @intFromBool(out_f32),
                    };
                    try self.submitKernel(unrot_k, .{ (fd.r_total + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ua, .{ .barrier = true });
                }
            },
            .hi2v7 => |v7| {
                const kv7 = self.k.hi2_v7 orelse return error.MissingHi2V7Kernels;
                const tile_bm: u32 = if (m_tokens < 4) 4 else 16;
                const use_slc = !self.k.is_metal and arch_spec.useSlcForMatrix(arch, m_tokens, tile_bm, v7.rows, v7.cols, 64, m_tokens > 1);
                try hi2_v7_loader.launchMatmulWithScratch(
                    self.device,
                    self.q,
                    kv7,
                    v7,
                    bufs.i8_va,
                    bufs.sc_va,
                    x_f16_va,
                    out_va,
                    self.scratch.dense_partial.va,
                    self.scratch.dense_partial.size,
                    m_tokens,
                    v7.rows,
                    v7.cols,
                    v7.cols,
                    out_f32,
                    false,
                    use_slc,
                    opts,
                );
            },
            .ggml => |gm| {
                if (self.k.is_metal) return error.UnsupportedFormatOnMetal;
                const gd = gm.desc;
                const kk = self.k.ggml.forKind(gd.kind);
                const g_r = (gd.r_total + 63) / 64;
                if (m_tokens <= 4) {
                    const use_sk4 = (gd.r_total <= 32768 and (gd.r_total % 64) == 0);
                    const dv = abi.Hix2GgmlGemvA8Args{
                        .x_i8_va = bufs.i8_va,
                        .x_sc_va = bufs.sc_va,
                        .x_sum_va = bufs.sum_va,
                        .desc_va = gm.desc_va,
                        .router_ids_va = 0,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .out_stride = gd.r_total,
                        .expert_mod = 1,
                        .x_src_div = 1,
                        .out_f32 = @intFromBool(out_f32),
                        .use_slc = if (arch_spec.useSlcForMatrix(arch, m_tokens, 4, gd.r_total, gd.k_cols, 72, m_tokens > 1)) 1 else 0,
                    };
                    try self.submitKernel(
                        if (use_sk4) kk.gemv_a8_cta_sk4 else kk.gemv_a8,
                        .{ g_r, m_tokens, 1 },
                        .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                        &dv,
                        opts,
                    );
                } else {
                    const mm = abi.Hix2GgmlGemmA8Args{
                        .x_i8_va = bufs.i8_va,
                        .x_sc_va = bufs.sc_va,
                        .x_sum_va = bufs.sum_va,
                        .sorted_ids_va = 0,
                        .cta_info_va = 0,
                        .num_ctas_va = 0,
                        .descs_va = gm.desc_va,
                        .out_va = out_va,
                        .pairs = m_tokens,
                        .x_src_div = 1,
                        .out_stride = gd.r_total,
                        .expert_mod = 1,
                        .out_f32 = @intFromBool(out_f32),
                        .split_k = 0,
                    };
                    if (m_tokens <= 16) {
                        try self.submitKernel(kk.gemm_a8_bm16, .{ 1, (gd.r_total + 127) / 128, 1 }, .{ 128, 1, 1 }, &mm, opts);
                    } else if (m_tokens <= 32) {
                        try self.submitKernel(kk.gemm_a8, .{ (m_tokens + 31) / 32, g_r, 1 }, .{ 128, 1, 1 }, &mm, opts);
                    } else {
                        try self.submitKernel(kk.gemm_a8_bm64, .{ (m_tokens + 63) / 64, g_r, 1 }, .{ 256, 1, 1 }, &mm, opts);
                    }
                }
            },
            .f16 => |fm| {
                if (m_tokens <= 8) {
                    try dense_gemm.submitGemv(
                        self.device,
                        self.q,
                        self.dev_idx,
                        .{ .dense_gemv = self.k.dense_gemv, .dense_gemv_m8 = self.k.dense_gemv_m8 },
                        x_f16_va,
                        fm.va,
                        out_va,
                        m_tokens,
                        fm.rows,
                        fm.cols,
                        out_f32,
                        opts,
                    );
                } else {
                    const seg = [_]abi.Hix2DenseGemmSeg{.{
                        .x_va = x_f16_va,
                        .w_va = fm.va,
                        .out_va = out_va,
                        .g_begin = 0,
                        .g_end = 0,
                        .n_rows = fm.rows,
                        .ldx = fm.cols,
                        .ldo = fm.rows,
                        .out_f32 = @intFromBool(out_f32),
                    }};
                    _ = try dense_gemm.submitExWithSplitK(
                        self.device,
                        self.q,
                        self.dev_idx,
                        self.k.dense_gemm,
                        m_tokens,
                        fm.cols,
                        &seg,
                        false,
                        .{ .va = self.scratch.dense_partial.va, .bytes = self.scratch.dense_partial.size },
                        null,
                        opts,
                    );
                }
            },
        }
    }

    pub fn launchMatMulWithBufs(
        self: *Runner,
        mat: types.Mat,
        x_va: u64,
        out_va: u64,
        m_tokens: u32,
        out_f32: bool,
        bufs: ActQuantBufs,
    ) !void {
        try self.launchQuantForMatWithBufs(mat, x_va, m_tokens, bufs);
        try self.launchMatPreQuantedWithBufs(mat, x_va, out_va, m_tokens, out_f32, bufs, .{ .barrier = true });
    }

    pub fn launchMatMul(
        self: *Runner,
        mat: types.Mat,
        x_va: u64,
        out_va: u64,
        m_tokens: u32,
        out_f32: bool,
    ) !void {
        return self.launchMatMulWithBufs(mat, x_va, out_va, m_tokens, out_f32, self.defaultActBufs());
    }

    pub const fitqBpwX16 = fitq_loader_common.fitqBpwX16;

    pub const Fitq2DenseReduceRoute = enum {
        none,
        splitk_reduce,
        splitk_reduce_unrot,
    };

    pub const Fitq2DenseGemmPlan = struct {
        bm: u32,
        bn: u32,
        gx: u32,
        gy: u32,
        nt: u32,
        split_k: u32,
        use_bn128: bool,
        fuse_splitk_unrot: bool,
        fuse_bm64_bn128_unrot: bool,
        partial_bytes: usize,

        pub fn reduceRoute(self: Fitq2DenseGemmPlan) Fitq2DenseReduceRoute {
            if (self.split_k <= 1) return .none;
            return if (self.fuse_splitk_unrot) .splitk_reduce_unrot else .splitk_reduce;
        }
    };

    pub fn canFuseFitq2Unrot(fd: abi.Hix2FitqDesc, out_stride: u32, skip_unrot: bool) bool {
        return !skip_unrot and fd.rot_out == 128 and (fd.r_total & 127) == 0 and (out_stride & 3) == 0;
    }

    /// Mirrors `qwen4/forward.zig`'s `chooseBlockedGemmSplitK` for FITQ 2.0 `blk_k = 128` dense GEMM.
    pub fn chooseFitq2DenseSplitK(
        bm: u32,
        bn: u32,
        m_tokens: u32,
        r_total: u32,
        k_cols: u32,
        cu_count: u32,
        max_partial_elems: usize,
    ) u32 {
        const n_kb: u32 = k_cols / 128;
        if (n_kb < 4 or k_cols < 512) return 1;
        const gx: u32 = (m_tokens + bm - 1) / bm;
        const g_r: u32 = (r_total + bn - 1) / bn;
        const ctas: u32 = gx * g_r;
        const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
        if (ctas == 0 or ctas >= eff_cu) return 1;
        const target_ctas: u32 = eff_cu * 2;
        var max_sk: u32 = 1;
        while (max_sk * 2 <= 8 and ctas * max_sk * 2 <= target_ctas) {
            max_sk *= 2;
        }
        var sk: u32 = max_sk;
        while (sk > 1) : (sk /= 2) {
            if (n_kb >= sk * 2 and @as(u64, sk) * @as(u64, m_tokens) * @as(u64, r_total) <= max_partial_elems) {
                return sk;
            }
        }
        return 1;
    }

    pub fn planFitq2DenseGemm(
        fd: abi.Hix2FitqDesc,
        m_tokens: u32,
        out_stride: u32,
        skip_unrot: bool,
        has_bm64_bn128: bool,
        cu_count: u32,
        max_partial_elems: usize,
    ) Fitq2DenseGemmPlan {
        const is_bm16 = (m_tokens <= 16);
        const is_bm64 = (m_tokens > 32);
        const use_bn128 = is_bm64 and has_bm64_bn128 and fd.r_total >= 128 and (fd.r_total & 127) == 0;
        const bm: u32 = if (is_bm16) 16 else if (is_bm64) 64 else 32;
        const bn: u32 = if (is_bm16 or use_bn128) 128 else 64;
        const gx: u32 = (m_tokens + bm - 1) / bm;
        const gy: u32 = if (is_bm16 or use_bn128) (fd.r_total + 127) / 128 else (fd.r_total + 63) / 64;
        const nt: u32 = if (is_bm64) 256 else 128;
        const sk = chooseFitq2DenseSplitK(bm, bn, m_tokens, fd.r_total, fd.k_cols, cu_count, max_partial_elems);
        const can_fuse = canFuseFitq2Unrot(fd, out_stride, skip_unrot);
        const fuse_splitk_unrot = (sk > 1) and can_fuse;
        const fuse_bm64_bn128_unrot = (sk == 1) and use_bn128 and can_fuse;
        const partial_bytes: usize = if (sk > 1)
            @as(usize, sk) * @as(usize, m_tokens) * @as(usize, fd.r_total) * @sizeOf(f32)
        else
            0;
        return .{
            .bm = bm,
            .bn = bn,
            .gx = gx,
            .gy = gy,
            .nt = nt,
            .split_k = sk,
            .use_bn128 = use_bn128,
            .fuse_splitk_unrot = fuse_splitk_unrot,
            .fuse_bm64_bn128_unrot = fuse_bm64_bn128_unrot,
            .partial_bytes = partial_bytes,
        };
    }

    pub fn fitq2SupportsBm64Bn128(code: u32) bool {
        if (code >= abi.HIX2_FITQ_CODE_FQ2P5 and code <= abi.HIX2_FITQ_CODE_V2_PLAIN8) return true;
        if (code < 32) {
            const bit = @as(u32, 1) << @intCast(code);
            return ((fitq_loader_common.FITQ2_V4_LO_CODE_MASK | fitq_loader_common.FITQ2_V4_HI_CODE_MASK) & bit) != 0;
        }
        return false;
    }

    pub fn canFuseGlimmerFitq2SwigluDual(gate: types.Mat, up: types.Mat, down: types.Mat, inter_size: u32) bool {
        return gate.isFitq2() and up.isFitq2() and down.isFitq2() and
            canShareActivationQuant(gate, up) and
            gate.fitq.desc.r_total == inter_size and
            up.fitq.desc.r_total == inter_size and
            down.fitq.desc.k_cols == inter_size and
            (inter_size & 127) == 0;
    }

    pub const MatDispatchRoute = enum {
        fq4_gemv_k32,
        fq4_gemv_sk4,
        fq4_gemv,
        fq4_gemm_m16,
        fq4_gemm,
        fitq1_gemv_sk4,
        fitq1_gemv,
        fitq1_gemm_bm16,
        fitq1_gemm_bm32,
        fitq1_gemm_bm64,
        fitq2_gemv_sk4,
        fitq2_gemv,
        fitq2_gemv_m4,
        fitq2_gemv_m8,
        fitq2_gemm_bm16,
        fitq2_gemm_bm32,
        fitq2_gemm_bm64,
        fitq2_gemm_bm64_bn128,
        hi2v7_gemv,
        hi2v7_gemm,
        ggml_gemv_sk4,
        ggml_gemv,
        ggml_gemm_bm16,
        ggml_gemm_bm32,
        ggml_gemm_bm64,
        f16_gemv,
        f16_gemm,
    };

    pub fn selectMatDispatchRoute(mat: types.Mat, m_tokens: u32) MatDispatchRoute {
        return selectMatDispatchRouteEx(mat, m_tokens, 0);
    }

    pub fn selectMatDispatchRouteEx(mat: types.Mat, m_tokens: u32, cu_count: u32) MatDispatchRoute {
        return switch (mat) {
            .fq4 => |d| blk: {
                const is_k32 = (d.layout == abi.HIX2_FQ4_LAYOUT_KTILE32 and (d.n_rows & 31) == 0 and (d.k_cols & 255) == 0);
                if (m_tokens <= 8) {
                    if (is_k32) break :blk .fq4_gemv_k32;
                    const use_sk4 = (m_tokens <= 4 and d.n_rows <= 32768 and (d.n_rows & 1) == 0);
                    break :blk if (use_sk4) .fq4_gemv_sk4 else .fq4_gemv;
                }
                break :blk if (is_k32 and m_tokens <= 16) .fq4_gemm_m16 else .fq4_gemm;
            },
            .fitq => |fm| blk: {
                const fd = fm.desc;
                const is_v2 = fm.isFitq2();
                const g_r = (fd.r_total + 63) / 64;
                if (is_v2 and cu_count > 0 and m_tokens > 1 and m_tokens <= 8 and g_r >= cu_count * 4) {
                    break :blk if (m_tokens <= 4) .fitq2_gemv_m4 else .fitq2_gemv_m8;
                }
                if (m_tokens <= 4) {
                    const use_sk4 = (fd.r_total <= 32768 and (fd.r_total % 64) == 0);
                    break :blk if (is_v2) (if (use_sk4) .fitq2_gemv_sk4 else .fitq2_gemv) else (if (use_sk4) .fitq1_gemv_sk4 else .fitq1_gemv);
                }
                if (m_tokens <= 16) break :blk if (is_v2) .fitq2_gemm_bm16 else .fitq1_gemm_bm16;
                if (m_tokens <= 32) break :blk if (is_v2) .fitq2_gemm_bm32 else .fitq1_gemm_bm32;
                if (is_v2 and fitq2SupportsBm64Bn128(fd.code) and fd.r_total >= 128 and (fd.r_total & 127) == 0) {
                    break :blk .fitq2_gemm_bm64_bn128;
                }
                break :blk if (is_v2) .fitq2_gemm_bm64 else .fitq1_gemm_bm64;
            },
            .hi2v7 => |v7| if (m_tokens < 4 or v7.uniform_cid == @import("../../quant/hi2_v7.zig").V7_DRAFT_U2_CODE_ID) .hi2v7_gemv else .hi2v7_gemm,
            .ggml => |gm| blk: {
                const gd = gm.desc;
                if (m_tokens <= 4) {
                    const use_sk4 = (gd.r_total <= 32768 and (gd.r_total % 64) == 0);
                    break :blk if (use_sk4) .ggml_gemv_sk4 else .ggml_gemv;
                }
                if (m_tokens <= 16) break :blk .ggml_gemm_bm16;
                if (m_tokens <= 32) break :blk .ggml_gemm_bm32;
                break :blk .ggml_gemm_bm64;
            },
            .f16 => if (m_tokens <= 8) .f16_gemv else .f16_gemm,
        };
    }

    fn weightsHasHi2V7Outliers(w: *const weights_mod.Weights) bool {
        if (!w.has_hi2v7) return false;
        if (w.lm_head == .hi2v7 and w.lm_head.hi2v7.k_out > 0) return true;
        for (w.layers) |lw| {
            inline for (.{ lw.q_proj, lw.k_proj, lw.v_proj, lw.gate_proj, lw.o_proj, lw.mlp_gate, lw.mlp_up, lw.mlp_down }) |m| {
                if (m == .hi2v7 and m.hi2v7.k_out > 0) return true;
            }
        }
        return false;
    }

    fn canFuseHi2V7Act(self: *const Runner, mat: types.Mat, max_cols: u32, allow_outliers: bool) bool {
        return self.canFuseHi2V7ActEx(mat, max_cols, allow_outliers, false);
    }

    fn canFuseHi2V7ActEx(self: *const Runner, mat: types.Mat, max_cols: u32, allow_outliers: bool, allow_col_off: bool) bool {
        if (self.k.is_metal or self.k.hi2_v7 == null) return false;
        if (mat != .hi2v7) return false;
        const v7 = mat.hi2v7;
        return v7.rot_in == 128 and (allow_col_off or v7.col_off == 0) and v7.inv_col_scale_va == 0 and
            (v7.cols & 127) == 0 and v7.cols <= max_cols and
            (allow_outliers or v7.k_out == 0);
    }

    pub fn canShareActivationQuant(a: types.Mat, b: types.Mat) bool {
        if (@as(std.meta.Tag(types.Mat), a) != @as(std.meta.Tag(types.Mat), b)) return false;
        return switch (a) {
            .fq4 => |da| da.k_cols == b.fq4.k_cols and da.group_size == b.fq4.group_size,
            .fitq => |fa| fa.isFitq2() == b.fitq.isFitq2() and fa.desc.k_cols == b.fitq.desc.k_cols and fa.desc.rot_in == b.fitq.desc.rot_in and fa.desc.sign_in_va == b.fitq.desc.sign_in_va,
            .hi2v7 => |va| hi2_v7_loader.canShareActQuant(va, b.hi2v7),
            .ggml => |ga| ga.desc.k_cols == b.ggml.desc.k_cols,
            .f16 => true,
        };
    }

    pub fn fq4K32Desc(mat: types.Mat) ?abi.Hix2Fq4Desc {
        return switch (mat) {
            .fq4 => |d| if (d.layout == abi.HIX2_FQ4_LAYOUT_KTILE32 and (d.n_rows & 31) == 0 and (d.k_cols & 255) == 0) d else null,
            else => null,
        };
    }

    pub fn launchFq4MultiPreQuanted(
        self: *Runner,
        descs: []const abi.Hix2Fq4Desc,
        out_vas: []const u64,
        m_tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        std.debug.assert(descs.len >= 2 and descs.len <= 4 and descs.len == out_vas.len);
        var args = abi.Hix2Fq4Multi4Args{
            .packed_va = .{ 0, 0, 0, 0 },
            .scale_va = .{ 0, 0, 0, 0 },
            .offset_va = .{ 0, 0, 0, 0 },
            .out_va = .{ 0, 0, 0, 0 },
            .t32_end = .{ 0, 0, 0, 0 },
            .x_i8_va = self.scratch.act_i8.va,
            .x_sc_va = self.scratch.act_sc.va,
            .x_gsum_va = self.scratch.act_sum.va,
            .m_tokens = m_tokens,
            .k_cols = descs[0].k_cols,
            .group_size = descs[0].group_size,
            .out_f32 = 0,
            .use_slc = 0,
            .out_mult = 1.0,
        };
        var cum_t32: u32 = 0;
        var sum_n_rows: u32 = 0;
        for (0..4) |i| {
            const idx = @min(i, descs.len - 1);
            args.packed_va[i] = descs[idx].packed_va;
            args.scale_va[i] = descs[idx].scale_va;
            args.offset_va[i] = descs[idx].offset_va;
            args.out_va[i] = out_vas[idx];
            if (i < descs.len) {
                cum_t32 += descs[i].n_rows / 32;
                sum_n_rows += descs[i].n_rows;
            }
            args.t32_end[i] = cum_t32;
        }
        if (m_tokens <= 16) {
            const arch = arch_spec.specForGfxTarget(self.device.gfxTarget(self.dev_idx));
            const fq4_bpw_x16: u32 = 64 + 512 / @max(@as(u32, 32), descs[0].group_size);
            const tile_bm: u32 = if (m_tokens <= 8) 8 else 16;
            args.use_slc = if (arch_spec.useSlcForMatrix(arch, m_tokens, tile_bm, sum_n_rows, descs[0].k_cols, fq4_bpw_x16, m_tokens > 1)) 1 else 0;
        }
        if (m_tokens <= 8) {
            try self.submitKernel(self.k.fq4_gemv_a8_multi4_k32, .{ cum_t32, 1, 1 }, .{ 256, 1, 1 }, &args, opts);
        } else if (m_tokens <= 16) {
            const kern = if (self.wmma_enabled) self.k.fq4_gemm_a8_wmma_m16_multi4_k32 else self.k.fq4_gemm_a8_nowmma_m16_multi4_k32;
            try self.submitKernel(kern, .{ cum_t32, 1, 1 }, .{ 256, 1, 1 }, &args, opts);
        } else if (self.wmma_enabled) {
            const tm = (m_tokens + 63) / 64;
            const tn = (cum_t32 + 3) / 4;
            try self.submitKernel(self.k.fq4_gemm_a8_wmma_multi4_k32, .{ tm * tn, 1, 1 }, .{ 256, 1, 1 }, &args, opts);
        } else {
            const tm = (m_tokens + 63) / 64;
            const tn = (cum_t32 + 1) / 2;
            try self.submitKernel(self.k.fq4_gemm_a8_nowmma_multi4_k32, .{ tm, tn, 1 }, .{ 256, 1, 1 }, &args, opts);
        }
    }

    fn submitSteerSite(
        self: *Runner,
        steer_ctx_opt: ?glp_runtime.GlpStepCtx,
        active_graph: ?*hal.AqlGraph,
        capturing: bool,
        site: glp.HookPoint,
        layer_idx: usize,
        m_tokens: u32,
        x_io_va: u64,
        dtype: glp_runtime.TensorDtype,
    ) !void {
        const ctx = steer_ctx_opt orelse return;
        const sr = if (self.steer) |*s| s else return;
        const global_layer: u32 = if (self.pp_stage) |ps| ps.layer_start + @as(u32, @intCast(layer_idx)) else @intCast(layer_idx);
        try sr.glp_rt.submitSite(
            self.q,
            active_graph,
            capturing,
            ctx,
            site,
            global_layer,
            m_tokens,
            x_io_va,
            dtype,
            true,
        );
    }

    pub const TiledAttnLayout = struct {
        bq: u32,
        threads: u32,
        use_bq8: bool,
    };

    pub fn selectTiledAttnLayout(wmma_enabled: bool, m_tokens: u32, head_group: u32) TiledAttnLayout {
        const hg = @max(@as(u32, 1), head_group);
        if (wmma_enabled and m_tokens > 8 and (128 % hg) == 0) {
            return .{ .bq = @max(@as(u32, 1), 128 / hg), .threads = 256, .use_bq8 = true };
        }
        return .{
            .bq = @max(@as(u32, 1), 64 / hg),
            .threads = if (wmma_enabled) 128 else 256,
            .use_bq8 = false,
        };
    }

    fn i8Sdot4PrefillEligible(
        kv_mode: types.KvCacheMode,
        wmma_enabled: bool,
        m_tokens: u32,
        head_group: u32,
        hd: u32,
        has_unsplit: bool,
        has_split: bool,
    ) bool {
        return kv_mode == .int8_per32 and
            !wmma_enabled and
            m_tokens >= 16 and
            hd == 128 and
            head_group > 0 and
            head_group <= 16 and
            (32 % head_group) == 0 and
            has_unsplit and
            has_split;
    }

    fn canUseI8Sdot4Prefill(self: *const Runner, m_tokens: u32, head_group: u32, hd: u32) bool {
        return i8Sdot4PrefillEligible(
            self.kv_mode,
            self.wmma_enabled,
            m_tokens,
            head_group,
            hd,
            self.k.attn_prefill_i8_sdot4 != null,
            self.k.attn_prefill_split_i8_sdot4 != null,
        );
    }

    fn computeGlimmerAttnSplits(self: *const Runner, m_tokens: u32, kv_len_hint: u32, is_batched: bool) u32 {
        const arch = arch_spec.specForGfxTarget(self.device.gfxTarget(self.dev_idx));
        const cu_count = prefill_heuristics.cuCount(self.device, self.dev_idx);
        const mc = &self.w.mc;
        const q_heads = self.w.tp.q_heads_loc;
        const kv_heads = self.w.tp.kv_heads_loc;
        const head_group: u32 = q_heads / @max(@as(u32, 1), kv_heads);
        const use_tiled_attn: bool = (!is_batched and m_tokens > 8 and (64 % head_group) == 0);
        const br: u32 = if (use_tiled_attn)
            (if (self.canUseI8Sdot4Prefill(m_tokens, head_group, mc.head_dim))
                @as(u32, 32) / head_group
            else
                selectTiledAttnLayout(self.wmma_enabled, m_tokens, head_group).bq)
        else
            1;
        const rec_bytes: u64 = @intCast((kv_pager.headRecordBytesK(self.kv_mode, mc.head_dim) + kv_pager.headRecordBytesV(self.kv_mode, mc.head_dim)) / 2);
        const kv_bytes_per_key: u64 = 2 * @as(u64, kv_heads) * rec_bytes;
        return prefill_heuristics.computeAttnSplitsForArch(
            arch,
            cu_count,
            m_tokens,
            br,
            kv_heads,
            kv_len_hint,
            types.KV_BLOCK_SIZE,
            4,
            MAX_ATTN_SPLITS,
            3,
            kv_bytes_per_key,
        );
    }

    fn syncQueue(self: *Runner) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
    }

    pub fn rkvSideSlotVaForSeq(self: *const Runner, layer_idx: usize, seq_idx: usize) u64 {
        if (layer_idx >= self.rkv_side_slices.len) return 0;
        const sl = self.rkv_side_slices[layer_idx];
        if (sl.size == 0) return 0;
        const kh_stride = types.rkvSideSlotBytesPerKvHead(self.w.layers[layer_idx].window_size, self.w.mc.head_dim);
        return sl.va + @as(u64, seq_idx * self.w.mc.num_key_value_heads * kh_stride);
    }

    pub fn resetRkvSideSlot(self: *Runner, seq_idx: usize) !void {
        if (self.rkv_side_slices.len == 0) return;
        for (self.rkv_side_slices, 0..) |sl, li| {
            if (sl.size == 0) continue;
            const per_seq = self.w.mc.num_key_value_heads * types.rkvSideSlotBytesPerKvHead(self.w.layers[li].window_size, self.w.mc.head_dim);
            if ((seq_idx + 1) * per_seq > sl.size) continue;
            const sub = arena_mod.VramSlice{
                .va = sl.va + @as(u64, seq_idx * per_seq),
                .offset = sl.offset + seq_idx * per_seq,
                .size = per_seq,
            };
            try self.arena_kv.zeroSlice(self.allocator, self.device, sub);
        }
    }

    fn ensureKvRangeForStep(
        self: *Runner,
        seq_idx: usize,
        actual_pos_start: u32,
        tier0_pos_start: u32,
        m_tokens: u32,
        use_tier0_pos: bool,
    ) !void {
        if (!use_tier0_pos) {
            try self.kv_pager.ensureRangeAllLayers(seq_idx, actual_pos_start, m_tokens);
            return;
        }
        const bs: usize = kv_pager.BLOCK_SIZE;
        for (0..self.kv_pager.num_layers) |l| {
            const base: usize = if (self.kv_pager.layer_specs[l].window > 0) actual_pos_start else tier0_pos_start;
            const end_pos = base + @as(usize, m_tokens);
            var pos = base;
            while (pos < end_pos) {
                _ = try self.kv_pager.ensureSlot(seq_idx, l, pos);
                pos = (pos / bs + 1) * bs;
            }
        }
    }

    /// Drains completed 16-token blocks above Tier-0 budget across all tracked global layers:
    ///   - Active slot: peek victim -> dispatch `hix2_kvo1_fw_delta_update_kv_block` (`.barrier = true`)
    ///     -> `syncQueue()` -> check `err_ratio`; on pass commit, compact `[sink | pinned | window]`,
    ///     and release physical block. On breach, escalate without committing the victim into Tier 1.
    ///   - Escalated slot (`.spill_to_pager`): because pure O(1) mode has no `max_seq_len` backing
    ///     pool, keep up to `tier0_reserve_blocks` with Tier 1 frozen, then drop oldest eligible
    ///     blocks without Tier-1 fusion so `ensureSlot` never hits `OutOfMemory`.
    fn drainKvO1OverflowBlocks(self: *Runner, seq_idx: usize, ko: *kv_o1_mod.KvO1Runtime) !void {
        const t0 = if (ko.slots[seq_idx].tier0) |*tr| tr else return;
        const kv_mode_u32: u32 = if (self.kv_mode == .int8_per32) kv_o1_mod.KV_MODE_INT8_PER32 else kv_o1_mod.KV_MODE_FP16;
        var evicted_any = false;
        while (ko.isSlotActive(seq_idx)) {
            const plan = t0.planEviction(ko.cfg.salience_pin_threshold) orelse break;
            for (0..self.w.layers.len) |li| {
                const ti = ko.trackedIndexForLayer(li) orelse continue;
                const max_l = self.kv_pager.maxLogicalBlocksForLayer(li);
                const phys_blk = self.kv_pager.host_tables[li][seq_idx * max_l + plan.victim_lb];
                if (phys_blk == kv_pager.TAP_NONE) return error.InvalidArgs;
                try ko.submitDeltaUpdateKvBlock(
                    self.q,
                    seq_idx,
                    ti,
                    self.kv_pager.kv_pool_slices[li].va,
                    phys_blk,
                    kv_pager.BLOCK_SIZE,
                    kv_pager.BLOCK_SIZE,
                    kv_mode_u32,
                    0,
                    .{ .barrier = true },
                );
            }
            try self.syncQueue();
            const esc = try ko.syncEvictionTelemetry(seq_idx, plan.victim_first_token_pos, kv_pager.BLOCK_SIZE, 0);
            if (esc.decision == .spill_to_pager) break;

            t0.commitEviction(plan);
            for (0..self.w.layers.len) |li| {
                if (ko.trackedIndexForLayer(li) == null) continue;
                _ = try self.kv_pager.evictLogicalBlockAndCompact(li, seq_idx, plan.victim_lb);
            }
            if (plan.salient_evicted) {
                ko.slots[seq_idx].guard.recordEvictedSalientBlock(plan.victim_first_token_pos, kv_pager.BLOCK_SIZE, ko.cfg);
                const post_esc = ko.slots[seq_idx].guard.evaluateEscalation(ko.cfg, plan.victim_first_token_pos);
                if (post_esc.decision == .spill_to_pager) {
                    ko.escalateSlot(seq_idx, plan.victim_first_token_pos);
                }
            }
            evicted_any = true;
        }
        const dropped = try ko.dropEscalatedOverflow(&self.kv_pager, seq_idx);
        if (evicted_any or dropped > 0) {
            try self.kv_pager.syncTablesToDevice(self.device, &self.arena_kv);
        }
    }

    const ForwardStepCtx = struct {
        seq_idx: usize,
        is_batched: bool,
        batch_pos_va: u64,
        pos_start: u32,
        tier0_pos_start: u32,
        use_tier0_pos: bool,
        m_tokens: u32,
        kv_len_hint: u32,
        want_logits: bool,
        sample_all_rows: bool,
        steer_ctx_opt: ?glp_runtime.GlpStepCtx,
        active_graph: ?*hal.AqlGraph,
        capturing: bool,
        capture_aux_vas: ?[]const u64,
        target_layers: []const u32,
        solospec_rt: ?*const @import("solospec.zig").GlimmerSoloSpecRuntime,
        onepass_opt: ?OnePassOpts,
        kvo1_mode: kv_o1_mod.KvO1Mode,
        kv_mode_u32: u32,
        is_hi2_kv: bool,
        head_group: u32,
        is_onepass_masked: bool,
        use_tiled_attn: bool,
        attn_splits: u32,
        aux_cursor: usize = 0,
        next_in_norm_fused: bool = false,
    };

    fn makeForwardStepCtx(
        self: *const Runner,
        seq_idx: usize,
        is_batched: bool,
        batch_pos_va: u64,
        pos_start: u32,
        tier0_pos_start: u32,
        use_tier0_pos: bool,
        m_tokens: u32,
        kv_len_hint: u32,
        want_logits: bool,
        sample_all_rows: bool,
        steer_ctx_opt: ?glp_runtime.GlpStepCtx,
        active_graph: ?*hal.AqlGraph,
        capturing: bool,
        capture_aux_vas: ?[]const u64,
        target_layers: []const u32,
        solospec_rt: ?*const @import("solospec.zig").GlimmerSoloSpecRuntime,
        onepass_opt: ?OnePassOpts,
        kvo1_mode: kv_o1_mod.KvO1Mode,
    ) !ForwardStepCtx {
        const is_hi2_kv: bool = kv_pager.isHi2Kv(self.kv_mode);
        const head_group: u32 = self.w.tp.q_heads_loc / self.w.tp.kv_heads_loc;
        const is_onepass_masked: bool = (onepass_opt != null and onepass_opt.?.draft_len > 0);
        if (is_hi2_kv and is_onepass_masked) return error.UnsupportedHi2KvOnePass;
        return .{
            .seq_idx = seq_idx,
            .is_batched = is_batched,
            .batch_pos_va = batch_pos_va,
            .pos_start = pos_start,
            .tier0_pos_start = tier0_pos_start,
            .use_tier0_pos = use_tier0_pos,
            .m_tokens = m_tokens,
            .kv_len_hint = kv_len_hint,
            .want_logits = want_logits,
            .sample_all_rows = sample_all_rows,
            .steer_ctx_opt = steer_ctx_opt,
            .active_graph = active_graph,
            .capturing = capturing,
            .capture_aux_vas = capture_aux_vas,
            .target_layers = target_layers,
            .solospec_rt = solospec_rt,
            .onepass_opt = onepass_opt,
            .kvo1_mode = kvo1_mode,
            .kv_mode_u32 = @backingInt(self.kv_mode),
            .is_hi2_kv = is_hi2_kv,
            .head_group = head_group,
            .is_onepass_masked = is_onepass_masked,
            .use_tiled_attn = (!is_hi2_kv and !is_batched and !is_onepass_masked and m_tokens > 8 and (64 % head_group) == 0),
            .attn_splits = if (is_onepass_masked)
                self.computeGlimmerAttnSplits(1, kv_len_hint, true)
            else
                self.computeGlimmerAttnSplits(m_tokens, kv_len_hint, is_batched),
        };
    }

    fn encodeForwardPrologue(self: *Runner, ctx: *const ForwardStepCtx) !void {
        const mc = &self.w.mc;
        const H = mc.hidden_size;
        const m_tokens = ctx.m_tokens;

        // Gather embeddings on GPU if .fq4 or .f16 (host embeds already copied into h_resid),
        // then apply MuseGlimmerTextNormedEmbedding's weightless RMSNorm in-place.
        // Non-embedding PP stages instead wait for the incoming [M, H] FP16 activation handoff.
        const is_pp_partial = (self.pp_stage != null and self.pp_stage.?.pp_world > 1);
        const pp_stage: pp_plan.StageSlice = self.pp_stage orelse pp_plan.StageSlice.fullModel(@intCast(self.w.layers.len));
        const pp_seq_cur: u32 = if (self.pp_seq == 0) 1 else self.pp_seq;
        const pp_act_bytes: u32 = @intCast(@as(usize, m_tokens) * @as(usize, H) * 2);
        if (is_pp_partial and !pp_stage.has_embed) {
            const ch_in = self.pp_in orelse return error.InvalidTpWorld;
            try ch_in.submitWaitRecvOn(self.device, self.q, pp_seq_cur, self.scratch.h_resid.va, pp_act_bytes, .{ .barrier = true, .flush_doorbell = false });
        } else {
            try self.launchEmbedOnDevice(m_tokens);
            const emb_rn = abi.Hix2GlimmerRmsNormArgs{
                .x_va = self.scratch.h_resid.va,
                .w_va = 0,
                .resid_va = 0,
                .out_va = self.scratch.h_resid.va,
                .m_tokens = m_tokens,
                .hidden = H,
                .eps = mc.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &emb_rn, .{ .barrier = true });
        }
    }

    fn encodeLayerAttn(self: *Runner, li: usize, ctx: *const ForwardStepCtx) !void {
        const mc = &self.w.mc;
        const H = mc.hidden_size;
        const Q_heads = self.w.tp.q_heads_loc;
        const KV_heads = self.w.tp.kv_heads_loc;
        const hd = mc.head_dim;
        const lw = &self.w.layers[li];
        const seq_idx = ctx.seq_idx;
        const is_batched = ctx.is_batched;
        const batch_pos_va = ctx.batch_pos_va;
        const pos_start = ctx.pos_start;
        const tier0_pos_start = ctx.tier0_pos_start;
        const use_tier0_pos = ctx.use_tier0_pos;
        const m_tokens = ctx.m_tokens;
        const active_graph = ctx.active_graph;
        const capturing = ctx.capturing;
        const solospec_rt = ctx.solospec_rt;
        const onepass_opt = ctx.onepass_opt;
        const kvo1_mode = ctx.kvo1_mode;
        const kv_mode_u32 = ctx.kv_mode_u32;
        const is_hi2_kv = ctx.is_hi2_kv;
        const head_group = ctx.head_group;
        const is_onepass_masked = ctx.is_onepass_masked;
        const use_tiled_attn = ctx.use_tiled_attn;
        const attn_splits = ctx.attn_splits;

        {
            const layer_has_qkv_lora: bool = if (solospec_rt) |ss|
                (onepass_opt != null and onepass_opt.?.draft_len > 0 and ss.layerHasQkvLora(li))
            else
                false;
            // 1) Pre-attention RMSNorm + 2) Q, K, V, Gate projections
            // Keep fused rmsnorm_quant_fq4 + launchFq4MultiPreQuanted exact on ALL rows (matching AR
            // f32->i8 rounding); when QKV LoRA is active, compute FP16 h_norm for draft rows only.
            const qkvg_all_fq4 = (lw.q_proj == .fq4 and lw.k_proj == .fq4 and lw.v_proj == .fq4 and lw.gate_proj == .fq4 and (H & 255) == 0);
            if (qkvg_all_fq4) {
                const rnq = abi.Hix2GlimmerRmsNormQuantArgs{
                    .x_va = self.scratch.h_resid.va,
                    .w_va = lw.input_norm_va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_gsum_va = self.scratch.act_sum.va,
                    .m_tokens = m_tokens,
                    .hidden = H,
                    .eps = mc.rms_norm_eps,
                    .pad = 0,
                };
                try self.submitKernel(self.k.rmsnorm_quant_fq4, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &rnq, .{ .barrier = true });
                if (fq4K32Desc(lw.q_proj) != null and fq4K32Desc(lw.k_proj) != null and
                    fq4K32Desc(lw.v_proj) != null and fq4K32Desc(lw.gate_proj) != null)
                {
                    try self.launchFq4MultiPreQuanted(
                        &.{
                            fq4K32Desc(lw.q_proj).?,
                            fq4K32Desc(lw.k_proj).?,
                            fq4K32Desc(lw.v_proj).?,
                            fq4K32Desc(lw.gate_proj).?,
                        },
                        &.{ self.scratch.q_buf.va, self.scratch.k_buf.va, self.scratch.v_buf.va, self.scratch.attn_gate.va },
                        m_tokens,
                        .{ .barrier = true },
                    );
                } else {
                    try self.launchMatPreQuanted(lw.q_proj, self.scratch.h_norm.va, self.scratch.q_buf.va, m_tokens, false, .{ .barrier = true });
                    try self.launchMatPreQuanted(lw.k_proj, self.scratch.h_norm.va, self.scratch.k_buf.va, m_tokens, false, .{ .barrier = false });
                    try self.launchMatPreQuanted(lw.v_proj, self.scratch.h_norm.va, self.scratch.v_buf.va, m_tokens, false, .{ .barrier = false });
                    try self.launchMatPreQuanted(lw.gate_proj, self.scratch.h_norm.va, self.scratch.attn_gate.va, m_tokens, false, .{ .barrier = false });
                }
                if (layer_has_qkv_lora) {
                    const op = onepass_opt.?;
                    const d_rn = abi.Hix2GlimmerRmsNormArgs{
                        .x_va = self.scratch.h_resid.va + @as(u64, op.verify_len) * H * 2,
                        .w_va = lw.input_norm_va,
                        .resid_va = 0,
                        .out_va = self.scratch.h_norm.va + @as(u64, op.verify_len) * H * 2,
                        .m_tokens = op.draft_len,
                        .hidden = H,
                        .eps = mc.rms_norm_eps,
                        .pad = 0,
                    };
                    // Overlap draft-only FP16 RMSNorm (reads h_resid, writes h_norm[V..]) with fq4_multi4.
                    try self.submitKernel(self.k.rmsnorm, .{ op.draft_len, 1, 1 }, .{ 256, 1, 1 }, &d_rn, .{ .barrier = false });
                }
            } else if (!layer_has_qkv_lora and self.k.rmsnorm_fwht_quant_i8 != null and
                self.canFuseHi2V7Act(lw.q_proj, 8192, false) and
                canShareActivationQuant(lw.q_proj, lw.k_proj) and
                canShareActivationQuant(lw.k_proj, lw.v_proj) and
                canShareActivationQuant(lw.v_proj, lw.gate_proj))
            {
                const rn_fwht = abi.Hix2GlimmerRmsNormQuantArgs{
                    .x_va = self.scratch.h_resid.va,
                    .w_va = lw.input_norm_va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_gsum_va = 0,
                    .m_tokens = m_tokens,
                    .hidden = H,
                    .eps = mc.rms_norm_eps,
                    .pad = lw.q_proj.hi2v7.col_seed,
                };
                if (!ctx.next_in_norm_fused) {
                    try self.submitKernel(self.k.rmsnorm_fwht_quant_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &rn_fwht, .{ .barrier = true });
                }
                try self.launchMatPreQuanted(lw.q_proj, self.scratch.h_norm.va, self.scratch.q_buf.va, m_tokens, false, .{ .barrier = true });
                const fused_kv = (m_tokens == 1 and lw.k_proj == .hi2v7 and lw.v_proj == .hi2v7) and
                    try hi2_v7_loader.tryLaunchDualPlain8M1(
                        self.device,
                        self.q,
                        self.k.hi2_v7.?,
                        lw.k_proj.hi2v7,
                        lw.v_proj.hi2v7,
                        self.scratch.act_i8.va,
                        self.scratch.act_sc.va,
                        self.scratch.h_norm.va,
                        self.scratch.k_buf.va,
                        self.scratch.v_buf.va,
                        false,
                        false,
                        .{ .barrier = false },
                    );
                if (!fused_kv) {
                    try self.launchMatPreQuanted(lw.k_proj, self.scratch.h_norm.va, self.scratch.k_buf.va, m_tokens, false, .{ .barrier = false });
                    try self.launchMatPreQuanted(lw.v_proj, self.scratch.h_norm.va, self.scratch.v_buf.va, m_tokens, false, .{ .barrier = false });
                }
                try self.launchMatPreQuanted(lw.gate_proj, self.scratch.h_norm.va, self.scratch.attn_gate.va, m_tokens, false, .{ .barrier = false });
            } else {
                const in_rn = abi.Hix2GlimmerRmsNormArgs{
                    .x_va = self.scratch.h_resid.va,
                    .w_va = lw.input_norm_va,
                    .resid_va = 0,
                    .out_va = self.scratch.h_norm.va,
                    .m_tokens = m_tokens,
                    .hidden = H,
                    .eps = mc.rms_norm_eps,
                    .pad = 0,
                };
                try self.submitKernel(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &in_rn, .{ .barrier = true });

                try self.launchMatMul(lw.q_proj, self.scratch.h_norm.va, self.scratch.q_buf.va, m_tokens, false);
                if (canShareActivationQuant(lw.q_proj, lw.k_proj)) {
                    try self.launchMatPreQuanted(lw.k_proj, self.scratch.h_norm.va, self.scratch.k_buf.va, m_tokens, false, .{ .barrier = false });
                } else {
                    try self.launchMatMul(lw.k_proj, self.scratch.h_norm.va, self.scratch.k_buf.va, m_tokens, false);
                }
                if (canShareActivationQuant(lw.k_proj, lw.v_proj)) {
                    try self.launchMatPreQuanted(lw.v_proj, self.scratch.h_norm.va, self.scratch.v_buf.va, m_tokens, false, .{ .barrier = false });
                } else {
                    try self.launchMatMul(lw.v_proj, self.scratch.h_norm.va, self.scratch.v_buf.va, m_tokens, false);
                }
                if (canShareActivationQuant(lw.v_proj, lw.gate_proj)) {
                    try self.launchMatPreQuanted(lw.gate_proj, self.scratch.h_norm.va, self.scratch.attn_gate.va, m_tokens, false, .{ .barrier = false });
                } else {
                    try self.launchMatMul(lw.gate_proj, self.scratch.h_norm.va, self.scratch.attn_gate.va, m_tokens, false);
                }
            }

            if (layer_has_qkv_lora) {
                const ss = solospec_rt.?;
                const op = onepass_opt.?;
                const lora_row_start = @import("solospec.zig").draftLoraRowStartForConfig(&ss.cfg);
                if (op.draft_len > lora_row_start) {
                    const q_dim = Q_heads * hd;
                    const kv_dim = KV_heads * hd;
                    try ss.submitQkvLora(
                        self,
                        li,
                        self.scratch.h_norm.va + @as(u64, op.verify_len) * H * 2,
                        H,
                        self.scratch.q_buf.va + @as(u64, op.verify_len) * q_dim * 2,
                        q_dim,
                        self.scratch.k_buf.va + @as(u64, op.verify_len) * kv_dim * 2,
                        self.scratch.v_buf.va + @as(u64, op.verify_len) * kv_dim * 2,
                        kv_dim,
                        op.draft_len,
                        lora_row_start,
                        op.draft_len,
                    );
                }
            }

            // 3) QK norm + q_scale + NeoX RoPE / NoPE + KV cache store
            const layer_use_tier0: bool = use_tier0_pos and !lw.is_sliding and !is_batched and onepass_opt == null;
            const layer_pos_start: u32 = if (layer_use_tier0) tier0_pos_start else pos_start;
            const layer_pos_patch: aql_graph.PatchKind = if (layer_use_tier0) .tok_len_u32 else .pos_u32;
            const q_scale: f32 = if (lw.q_norm_va != 0) 1.0 else mc.qk_scale_factor;
            const layer_bt_va: u64 = if (is_batched) 0 else self.kv_pager.blockTableVaForSeq(li, seq_idx);
            const layer_batch_bt_va: u64 = if (is_batched)
                self.scratch.batch_bt.va + @as(u64, li) * types.max_batch_slots * 8
            else
                0;
            const qkp = abi.Hix2GlimmerQkPrepArgs{
                .q_va = self.scratch.q_buf.va,
                .k_va = self.scratch.k_buf.va,
                .v_va = self.scratch.v_buf.va,
                .q_norm_w_va = lw.q_norm_va,
                .k_norm_w_va = lw.k_norm_va,
                .q_out_va = self.scratch.q_prep.va,
                .kv_pool_va = self.kv_pager.kv_pool_slices[li].va,
                .block_table_va = layer_bt_va,
                .batch_bt_va = layer_batch_bt_va,
                .batch_pos_va = batch_pos_va,
                .m_tokens = m_tokens,
                .pos_start = layer_pos_start,
                .num_q_heads = Q_heads,
                .num_kv_heads = KV_heads,
                .head_dim = hd,
                .window_size = lw.window_size,
                .block_size = types.KV_BLOCK_SIZE,
                .kv_mode = kv_mode_u32,
                .rope_theta = lw.rope_theta,
                .eps = mc.rms_norm_eps,
                .q_scale = q_scale,
                .kv_ring_slots = lw.kv_ring_slots,
            };
            const layer_batch_side_va: u64 = if (is_batched and is_hi2_kv)
                self.scratch.batch_side.va + @as(u64, li) * types.max_batch_slots * 8
            else
                0;
            const layer_side_va: u64 = if (is_hi2_kv and !is_batched)
                self.rkvSideSlotVaForSeq(li, seq_idx)
            else
                0;
            if (is_hi2_kv) {
                const qkp_rkv = abi.Hix2GlimmerQkPrepRkvArgs{
                    .base = qkp,
                    .side_slot_va = layer_side_va,
                    .batch_side_va = layer_batch_side_va,
                    .side_sink_rows = types.rkvSinkRows(lw.window_size),
                    .side_win_cap = types.RKV_WIN_CAP,
                    .rope_pos_va = if (is_onepass_masked) onepass_opt.?.rope_pos_va else 0,
                };
                const rprep = self.k.rkv_qk_prep orelse return error.MissingHi2KvKernels;
                try self.submitKernel(rprep, .{ m_tokens, Q_heads + KV_heads, 1 }, .{ 64, 1, 1 }, &qkp_rkv, .{ .barrier = true });
                if (capturing and !is_batched) {
                    if (active_graph) |g| {
                        try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerQkPrepRkvArgs, "base") + @offsetOf(abi.Hix2GlimmerQkPrepArgs, "pos_start"), layer_pos_patch);
                    }
                }
            } else if (is_onepass_masked or layer_use_tier0) {
                const rope_va: u64 = if (is_onepass_masked)
                    onepass_opt.?.rope_pos_va
                else
                    self.kv_o1.?.ropePosVa();
                const qkp_op = abi.Hix2GlimmerQkPrepOnePassArgs{
                    .base = qkp,
                    .rope_pos_va = rope_va,
                    .pad = 0,
                };
                try self.submitKernel(self.k.qk_prep_onepass orelse return error.MissingGlimmerOnePassQkPrepKernel, .{ m_tokens, Q_heads + KV_heads, 1 }, .{ 64, 1, 1 }, &qkp_op, .{ .barrier = true });
                if (capturing and !is_batched) {
                    if (active_graph) |g| {
                        try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerQkPrepOnePassArgs, "base") + @offsetOf(abi.Hix2GlimmerQkPrepArgs, "pos_start"), layer_pos_patch);
                    }
                }
            } else {
                try self.submitKernel(self.k.qk_prep, .{ m_tokens, Q_heads + KV_heads, 1 }, .{ 64, 1, 1 }, &qkp, .{ .barrier = true });
                if (capturing and !is_batched) {
                    if (active_graph) |g| {
                        try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerQkPrepArgs, "pos_start"), .pos_u32);
                    }
                }
            }

            if (self.spotlight) |sh| {
                if (!is_batched and !lw.is_sliding and !capturing and onepass_opt == null) {
                    try sh.onLayer(sh.ctx, self.q, .{
                        .layer_idx = li,
                        .seq_idx = seq_idx,
                        .q_prep_va = self.scratch.q_prep.va,
                        .q_m = m_tokens,
                        .q_pos_start = layer_pos_start,
                    });
                }
            }

            // 4) Attention + elementwise sigmoid(gate)
            const aa = abi.Hix2GlimmerAttnArgs{
                .q_va = self.scratch.q_prep.va,
                .kv_pool_va = self.kv_pager.kv_pool_slices[li].va,
                .gate_va = self.scratch.attn_gate.va,
                .out_va = self.scratch.attn_out.va,
                .block_table_va = layer_bt_va,
                .partial_va = if (onepass_opt) |op| op.attn_partial_va else self.scratch.attn_partial.va,
                .batch_bt_va = layer_batch_bt_va,
                .batch_pos_va = batch_pos_va,
                .page_size = types.KV_BLOCK_SIZE,
                .start_pos = layer_pos_start,
                .n_q = Q_heads,
                .n_kv = KV_heads,
                .head_dim = hd,
                .window = lw.window_size,
                .m_tokens = m_tokens,
                .n_splits = attn_splits,
                .kv_mode = kv_mode_u32,
                .kv_ring_slots = lw.kv_ring_slots,
            };
            if (is_hi2_kv) {
                const mode_idx = types.rkvModeIdx(self.kv_mode);
                // Glimmer prefill has no attn_res_va ring-streaming pool (kv_ring_slots is an in-VRAM modulus).
                const can_rkv_tiled = !is_batched and !is_onepass_masked and m_tokens > 8 and (64 % head_group) == 0 and head_group <= 16 and hd == 128;
                const rkv_pf_split = if (can_rkv_tiled and m_tokens <= MAX_LOGIT_ROWS and attn_splits > 1) self.k.rkv_attn_prefill_split[mode_idx] else null;
                const rkv_pf = if (can_rkv_tiled) self.k.rkv_attn_prefill[mode_idx] else null;
                if (rkv_pf_split != null or rkv_pf != null) {
                    const chunk_br: u32 = 32 / head_group;
                    const gx: u32 = (m_tokens + chunk_br - 1) / chunk_br;
                    // Tiled prefill reads rotated quantized KV rows directly (S4+W32 FP16 side-slot is decode-only).
                    const aa_rkv_pf = abi.Hix2GlimmerAttnRkvArgs{
                        .base = aa,
                        .side_slot_va = 0,
                        .batch_side_va = 0,
                        .side_sink_rows = 0,
                        .side_win_cap = 0,
                        .gqa_per_kv = head_group,
                        .q_ctas_per_kv = 1,
                    };
                    if (rkv_pf_split) |rpf_sp| {
                        try self.submitKernel(rpf_sp, .{ gx, KV_heads, attn_splits }, .{ 128, 1, 1 }, &aa_rkv_pf, .{ .barrier = true });
                        if (capturing) {
                            if (active_graph) |g| {
                                try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnRkvArgs, "base") + @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), layer_pos_patch);
                            }
                        }
                        try self.submitKernel(self.k.attn_combine, .{ m_tokens, Q_heads, 1 }, .{ 32, 1, 1 }, &aa, .{ .barrier = true });
                    } else {
                        try self.submitKernel(rkv_pf.?, .{ gx, KV_heads, 1 }, .{ 128, 1, 1 }, &aa_rkv_pf, .{ .barrier = true });
                        if (capturing) {
                            if (active_graph) |g| {
                                try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnRkvArgs, "base") + @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), layer_pos_patch);
                            }
                        }
                    }
                } else {
                    const q_ctas: u32 = (head_group + 7) / 8;
                    const aa_rkv = abi.Hix2GlimmerAttnRkvArgs{
                        .base = aa,
                        .side_slot_va = layer_side_va,
                        .batch_side_va = layer_batch_side_va,
                        .side_sink_rows = types.rkvSinkRows(lw.window_size),
                        .side_win_cap = types.RKV_WIN_CAP,
                        .gqa_per_kv = head_group,
                        .q_ctas_per_kv = q_ctas,
                    };
                    const rattn = self.k.rkv_attn_split[mode_idx] orelse return error.MissingHi2KvKernels;
                    try self.submitKernel(rattn, .{ attn_splits, KV_heads * q_ctas, m_tokens }, .{ 256, 1, 1 }, &aa_rkv, .{ .barrier = true });
                    if (capturing and !is_batched) {
                        if (active_graph) |g| {
                            try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnRkvArgs, "base") + @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), layer_pos_patch);
                        }
                    }
                    try self.submitKernel(self.k.attn_combine, .{ m_tokens, Q_heads, 1 }, .{ 32, 1, 1 }, &aa, .{ .barrier = true });
                }
            } else if (use_tiled_attn) {
                const G = Q_heads / KV_heads;
                if (self.canUseI8Sdot4Prefill(m_tokens, G, hd)) {
                    const chunk_br: u32 = 32 / G;
                    const gx: u32 = (m_tokens + chunk_br - 1) / chunk_br;
                    if (m_tokens <= MAX_LOGIT_ROWS and attn_splits > 1) {
                        const sp_k = self.k.attn_prefill_split_i8_sdot4 orelse return error.MissingGlimmerI8PrefillKernel;
                        try self.submitKernel(sp_k, .{ gx, KV_heads, attn_splits }, .{ 128, 1, 1 }, &aa, .{ .barrier = true });
                        if (capturing and !is_batched) {
                            if (active_graph) |g| {
                                try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), layer_pos_patch);
                            }
                        }
                        try self.submitKernel(self.k.attn_combine, .{ m_tokens, Q_heads, 1 }, .{ 32, 1, 1 }, &aa, .{ .barrier = true });
                    } else {
                        try self.submitKernel(self.k.attn_prefill_i8_sdot4.?, .{ gx, KV_heads, 1 }, .{ 128, 1, 1 }, &aa, .{ .barrier = true });
                        if (capturing and !is_batched) {
                            if (active_graph) |g| {
                                try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), layer_pos_patch);
                            }
                        }
                    }
                } else {
                    const attn_layout = selectTiledAttnLayout(self.wmma_enabled, m_tokens, G);
                    if (m_tokens <= MAX_LOGIT_ROWS and attn_splits > 1) {
                        const tiled_split_k = if (attn_layout.use_bq8)
                            (if (self.kv_mode == .int8_per32) self.k.attn_tiled_split_bq8_i8 else self.k.attn_tiled_split_bq8_f16)
                        else if (self.wmma_enabled)
                            (if (self.kv_mode == .int8_per32) self.k.attn_tiled_split_i8 else self.k.attn_tiled_split_f16)
                        else
                            (if (self.kv_mode == .int8_per32) self.k.attn_tiled_split_nowmma_i8 else self.k.attn_tiled_split_nowmma_f16);
                        try self.submitKernel(tiled_split_k, .{ (m_tokens + attn_layout.bq - 1) / attn_layout.bq, KV_heads, attn_splits }, .{ attn_layout.threads, 1, 1 }, &aa, .{ .barrier = true });
                        if (capturing and !is_batched) {
                            if (active_graph) |g| {
                                try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), layer_pos_patch);
                            }
                        }
                        try self.submitKernel(self.k.attn_combine, .{ m_tokens, Q_heads, 1 }, .{ 32, 1, 1 }, &aa, .{ .barrier = true });
                    } else {
                        const tiled_k = if (attn_layout.use_bq8)
                            (if (self.kv_mode == .int8_per32) self.k.attn_tiled_bq8_i8 else self.k.attn_tiled_bq8_f16)
                        else if (self.wmma_enabled)
                            (if (self.kv_mode == .int8_per32) self.k.attn_tiled_i8 else self.k.attn_tiled_f16)
                        else
                            (if (self.kv_mode == .int8_per32) self.k.attn_tiled_nowmma_i8 else self.k.attn_tiled_nowmma_f16);
                        try self.submitKernel(tiled_k, .{ (m_tokens + attn_layout.bq - 1) / attn_layout.bq, KV_heads, 1 }, .{ attn_layout.threads, 1, 1 }, &aa, .{ .barrier = true });
                        if (capturing and !is_batched) {
                            if (active_graph) |g| {
                                try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), layer_pos_patch);
                            }
                        }
                    }
                }
            } else if (is_onepass_masked) {
                const op = onepass_opt.?;
                const ma = abi.Hix2GlimmerAttnMaskedArgs{
                    .base = aa,
                    .intra_mask_va = op.intra_mask_va,
                    .rope_pos_va = op.rope_pos_va,
                };
                const split_k = if (self.kv_mode == .int8_per32)
                    self.k.attn_split_masked_i8 orelse return error.MissingGlimmerMaskedAttnKernel
                else
                    self.k.attn_split_masked_f16 orelse return error.MissingGlimmerMaskedAttnKernel;
                try self.submitKernel(split_k, .{ attn_splits, KV_heads, m_tokens }, .{ 256, 1, 1 }, &ma, .{ .barrier = true });
                if (capturing and !is_batched) {
                    if (active_graph) |g| {
                        try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnMaskedArgs, "base") + @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), .pos_u32);
                    }
                }
                try self.submitKernel(self.k.attn_combine, .{ m_tokens, Q_heads, 1 }, .{ 32, 1, 1 }, &aa, .{ .barrier = true });
            } else {
                const split_k = if (self.kv_mode == .int8_per32) self.k.attn_split_i8 else self.k.attn_split_f16;
                try self.submitKernel(split_k, .{ attn_splits, KV_heads, m_tokens }, .{ 256, 1, 1 }, &aa, .{ .barrier = true });
                if (capturing and !is_batched) {
                    if (active_graph) |g| {
                        try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), layer_pos_patch);
                    }
                }
                try self.submitKernel(self.k.attn_combine, .{ m_tokens, Q_heads, 1 }, .{ 32, 1, 1 }, &aa, .{ .barrier = true });
            }

            // 4b) Optional KirKvO1 Tier 1 query fusion:
            //   - `.active_fuse`: feed post-RoPE `q_prep` matching post-RoPE `K` stored in `kv_pool_va`.
            //     NO eager per-token delta update (deltas fire solely via `fw_delta_update_kv_block` on eviction).
            //   - `.shadow_observe`: unchanged Phase 2 eager per-token delta observation on `k_buf`/`v_buf`.
            if (kvo1_mode != .off and !is_batched and onepass_opt == null) {
                if (self.kv_o1) |*ko| {
                    if (ko.trackedIndexForLayer(li)) |ti| {
                        if (kvo1_mode == .active_fuse) {
                            if (m_tokens == 1 or ko.opts.fuse_during_prefill) {
                                try ko.submitQueryFuseRows(
                                    self.q,
                                    seq_idx,
                                    ti,
                                    self.scratch.q_prep.va,
                                    self.scratch.attn_out.va,
                                    self.scratch.attn_out.va,
                                    m_tokens,
                                    Q_heads,
                                    .{ .barrier = true },
                                );
                            }
                        } else {
                            try ko.submitDeltaUpdateLayer(
                                self.q,
                                seq_idx,
                                ti,
                                self.scratch.k_buf.va,
                                self.scratch.v_buf.va,
                                m_tokens,
                                .{ .barrier = true },
                            );
                        }
                    }
                }
            }

            // 5) O proj -> optional SoloSpec LoRA -> optional attn_out_pre_residual GLP -> fused post_attn_norm + residual + pre_ffn_norm
            try self.launchMatMul(lw.o_proj, self.scratch.attn_out.va, self.scratch.ffn_out.va, m_tokens, false);
            if (solospec_rt) |ss| {
                if (onepass_opt) |op| {
                    const lora_row_start = @import("solospec.zig").draftLoraRowStartForConfig(&ss.cfg);
                    if (op.draft_len > lora_row_start and ss.layerHasOLora(li)) {
                        const q_dim = Q_heads * hd;
                        _ = try ss.submitLoraForProj(
                            self,
                            li,
                            .o_proj,
                            self.scratch.attn_out.va + @as(u64, op.verify_len) * q_dim * 2,
                            q_dim,
                            self.scratch.ffn_out.va + @as(u64, op.verify_len) * H * 2,
                            H,
                            op.draft_len,
                            lora_row_start,
                            op.draft_len,
                        );
                    }
                }
            }
            try self.submitSteerSite(ctx.steer_ctx_opt, active_graph, capturing, .attn_out_pre_residual, li, m_tokens, self.scratch.ffn_out.va, .f16);
        }
    }

    fn encodeLayerMlp(self: *Runner, li: usize, ctx: *const ForwardStepCtx) !void {
        const mc = &self.w.mc;
        const H = mc.hidden_size;
        const I = self.w.tp.inter_loc;
        const lw = &self.w.layers[li];
        const m_tokens = ctx.m_tokens;
        const steer_ctx_opt = ctx.steer_ctx_opt;
        const active_graph = ctx.active_graph;
        const capturing = ctx.capturing;
        {

            const ffn_all_fq4 = (lw.mlp_gate == .fq4 and lw.mlp_up == .fq4 and (H & 255) == 0);
            const fuse_fitq2_dual = self.k.fitq2.loaded and canFuseGlimmerFitq2SwigluDual(lw.mlp_gate, lw.mlp_up, lw.mlp_down, I);
            if (ffn_all_fq4) {
                const paq = abi.Hix2GlimmerPostAddRmsNormQuantArgs{
                    .x_va = self.scratch.ffn_out.va,
                    .w_post_va = lw.post_attn_norm_va,
                    .resid_va = self.scratch.h_resid.va,
                    .w_next_va = lw.pre_ffn_norm_va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_gsum_va = self.scratch.act_sum.va,
                    .m_tokens = m_tokens,
                    .hidden = H,
                    .eps_post = mc.post_norm_eps,
                    .eps_next = mc.rms_norm_eps,
                };
                try self.submitKernel(self.k.post_add_rmsnorm_quant_fq4, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &paq, .{ .barrier = true });

                if (fq4K32Desc(lw.mlp_gate) != null and fq4K32Desc(lw.mlp_up) != null) {
                    try self.launchFq4MultiPreQuanted(
                        &.{ fq4K32Desc(lw.mlp_gate).?, fq4K32Desc(lw.mlp_up).? },
                        &.{ self.scratch.mlp_gate.va, self.scratch.mlp_up.va },
                        m_tokens,
                        .{ .barrier = true },
                    );
                } else {
                    try self.launchMatPreQuanted(lw.mlp_gate, self.scratch.h_norm.va, self.scratch.mlp_gate.va, m_tokens, false, .{ .barrier = true });
                    try self.launchMatPreQuanted(lw.mlp_up, self.scratch.h_norm.va, self.scratch.mlp_up.va, m_tokens, false, .{ .barrier = false });
                }
            } else if (self.k.post_add_rmsnorm_fwht_quant_i8 != null and
                !fuse_fitq2_dual and
                self.canFuseHi2V7Act(lw.mlp_gate, 8192, false) and
                canShareActivationQuant(lw.mlp_gate, lw.mlp_up))
            {
                const pa_fwht = abi.Hix2GlimmerPostAddRmsNormQuantArgs{
                    .x_va = self.scratch.ffn_out.va,
                    .w_post_va = lw.post_attn_norm_va,
                    .resid_va = self.scratch.h_resid.va,
                    .w_next_va = lw.pre_ffn_norm_va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_gsum_va = @as(u64, lw.mlp_gate.hi2v7.col_seed),
                    .m_tokens = m_tokens,
                    .hidden = H,
                    .eps_post = mc.post_norm_eps,
                    .eps_next = mc.rms_norm_eps,
                };
                try self.submitKernel(self.k.post_add_rmsnorm_fwht_quant_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &pa_fwht, .{ .barrier = true });
                try self.launchMatPreQuanted(lw.mlp_gate, self.scratch.h_norm.va, self.scratch.mlp_gate.va, m_tokens, false, .{ .barrier = true });
                try self.launchMatPreQuanted(lw.mlp_up, self.scratch.h_norm.va, self.scratch.mlp_up.va, m_tokens, false, .{ .barrier = false });
            } else {
                const pa_fused = abi.Hix2GlimmerPostAddRmsNormArgs{
                    .x_va = self.scratch.ffn_out.va,
                    .w_post_va = lw.post_attn_norm_va,
                    .resid_va = self.scratch.h_resid.va,
                    .w_next_va = lw.pre_ffn_norm_va,
                    .out_next_va = self.scratch.h_norm.va,
                    .m_tokens = m_tokens,
                    .hidden = H,
                    .eps_post = mc.post_norm_eps,
                    .eps_next = mc.rms_norm_eps,
                };
                try self.submitKernel(self.k.post_add_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &pa_fused, .{ .barrier = true });

                // 6) SwiGLU MLP: gate_proj & up_proj (shared activation quant) -> SwiGLU -> down_proj
                if (fuse_fitq2_dual) {
                    try self.launchQuantForMat(lw.mlp_gate, self.scratch.h_norm.va, m_tokens);
                    try self.launchMatPreQuantedEx(lw.mlp_gate, self.scratch.h_norm.va, self.scratch.mlp_gu.va, m_tokens, false, self.defaultActBufs(), 2 * I, true, .{ .barrier = true });
                    try self.launchMatPreQuantedEx(lw.mlp_up, self.scratch.h_norm.va, self.scratch.mlp_gu.va + @as(u64, I) * 2, m_tokens, false, self.defaultActBufs(), 2 * I, true, .{ .barrier = false });
                } else {
                    try self.launchMatMul(lw.mlp_gate, self.scratch.h_norm.va, self.scratch.mlp_gate.va, m_tokens, false);
                    if (canShareActivationQuant(lw.mlp_gate, lw.mlp_up)) {
                        try self.launchMatPreQuanted(lw.mlp_up, self.scratch.h_norm.va, self.scratch.mlp_up.va, m_tokens, false, .{ .barrier = false });
                    } else {
                        try self.launchMatMul(lw.mlp_up, self.scratch.h_norm.va, self.scratch.mlp_up.va, m_tokens, false);
                    }
                }
            }

            if (fuse_fitq2_dual) {
                const max_rot = @max(lw.mlp_down.fitq.desc.rot_in, @max(lw.mlp_gate.fitq.desc.rot_out, lw.mlp_up.fitq.desc.rot_out));
                const sw_lds: u32 = if (self.k.is_metal) 0 else fitq_loader_common.quantDynLdsBytes(max_rot);
                const dual_args = abi.Hix2FitqSwigluDualQuantA8Args{
                    .gate_up_va = self.scratch.mlp_gu.va,
                    .gate_desc_va = lw.mlp_gate.fitq.desc_va,
                    .up_desc_va = lw.mlp_up.fitq.desc_va,
                    .w2_desc_va = lw.mlp_down.fitq.desc_va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_sum_va = self.scratch.act_sum.va,
                    .n_pairs = m_tokens,
                    .k_cols = I,
                    .gate_up_stride = 2 * I,
                    ._pad = 0,
                };
                try self.device.submitKernelEx(self.q, self.k.fitq2.swiglu_quant_a8_blk128_dual, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, sw_lds, std.mem.asBytes(&dual_args), null, .{ .barrier = true });
                try self.launchMatPreQuanted(lw.mlp_down, self.scratch.mlp_hid.va, self.scratch.ffn_out.va, m_tokens, false, .{ .barrier = true });
            } else if (lw.mlp_down == .fq4 and (I & 255) == 0) {
                const sgq = abi.Hix2GlimmerSwigluQuantArgs{
                    .gate_va = self.scratch.mlp_gate.va,
                    .up_va = self.scratch.mlp_up.va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_gsum_va = self.scratch.act_sum.va,
                    .m_tokens = m_tokens,
                    .hidden = I,
                };
                try self.submitKernel(self.k.swiglu_quant_fq4, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &sgq, .{ .barrier = true });
                try self.launchMatPreQuanted(lw.mlp_down, self.scratch.mlp_hid.va, self.scratch.ffn_out.va, m_tokens, false, .{ .barrier = true });
            } else if (self.k.swiglu_strip_fwht_quant_i8 != null and
                self.canFuseHi2V7ActEx(lw.mlp_down, 20480, true, true) and
                lw.mlp_down.hi2v7.k_out <= 8 and
                (lw.mlp_down.hi2v7.k_out == 0 or (self.scratch.hi2v7_x_clean.va != 0 and lw.mlp_down.hi2v7.out_idx_va != 0)))
            {
                const down_v7 = lw.mlp_down.hi2v7;
                const sw_fwht = abi.Hix2GlimmerSwigluFwhtArgs{
                    .gate_va = self.scratch.mlp_gate.va,
                    .up_va = self.scratch.mlp_up.va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_raw_va = if (down_v7.k_out > 0) self.scratch.hi2v7_x_clean.va else 0,
                    .out_idx_va = down_v7.out_idx_va,
                    .m_tokens = m_tokens,
                    .hidden = I,
                    .k_out = down_v7.k_out,
                    .seed = down_v7.col_seed,
                    .col_off = down_v7.col_off,
                    .pad = 0,
                };
                try self.submitKernel(self.k.swiglu_strip_fwht_quant_i8.?, .{ m_tokens, 1, 1 }, .{ 1024, 1, 1 }, &sw_fwht, .{ .barrier = true });
                try self.launchMatPreQuanted(lw.mlp_down, self.scratch.hi2v7_x_clean.va, self.scratch.ffn_out.va, m_tokens, false, .{ .barrier = true });
            } else {
                const n_mlp: u64 = @as(u64, m_tokens) * I;
                const sg = abi.Hix2GlimmerSwigluArgs{
                    .gate_va = self.scratch.mlp_gate.va,
                    .up_va = self.scratch.mlp_up.va,
                    .out_va = self.scratch.mlp_hid.va,
                    .n = n_mlp,
                };
                try self.submitKernel(self.k.swiglu, .{ @intCast((n_mlp + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, &sg, .{ .barrier = true });
                try self.launchMatMul(lw.mlp_down, self.scratch.mlp_hid.va, self.scratch.ffn_out.va, m_tokens, false);
            }
            try self.submitSteerSite(steer_ctx_opt, active_graph, capturing, .ffn_out_pre_residual, li, m_tokens, self.scratch.ffn_out.va, .f16);
        }
    }

    fn canFuseNextLayerInNorm(self: *const Runner, li: usize, ctx: *const ForwardStepCtx) bool {
        if (li + 1 >= self.w.layers.len) return false;
        if (ctx.steer_ctx_opt != null or ctx.capture_aux_vas != null) return false;
        if (self.k.post_add_rmsnorm_fwht_quant_i8 == null) return false;
        const nlw = &self.w.layers[li + 1];
        const next_has_qkv_lora: bool = if (ctx.solospec_rt) |ss|
            (ctx.onepass_opt != null and ctx.onepass_opt.?.draft_len > 0 and ss.layerHasQkvLora(li + 1))
        else
            false;
        if (next_has_qkv_lora) return false;
        const next_qkvg_all_fq4 = (nlw.q_proj == .fq4 and nlw.k_proj == .fq4 and nlw.v_proj == .fq4 and nlw.gate_proj == .fq4 and (self.w.mc.hidden_size & 255) == 0);
        if (next_qkvg_all_fq4) return false;
        return self.canFuseHi2V7Act(nlw.q_proj, 8192, false) and
            canShareActivationQuant(nlw.q_proj, nlw.k_proj) and
            canShareActivationQuant(nlw.k_proj, nlw.v_proj) and
            canShareActivationQuant(nlw.v_proj, nlw.gate_proj);
    }

    fn encodeLayerPost(self: *Runner, li: usize, ctx: *ForwardStepCtx) !void {
        const mc = &self.w.mc;
        const H = mc.hidden_size;
        const lw = &self.w.layers[li];
        const m_tokens = ctx.m_tokens;
        const steer_ctx_opt = ctx.steer_ctx_opt;
        const active_graph = ctx.active_graph;
        const capturing = ctx.capturing;
        const capture_aux_vas = ctx.capture_aux_vas;
        const target_layers = ctx.target_layers;
        {
            if (self.canFuseNextLayerInNorm(li, ctx)) {
                const nlw = &self.w.layers[li + 1];
                const pa_fwht = abi.Hix2GlimmerPostAddRmsNormQuantArgs{
                    .x_va = self.scratch.ffn_out.va,
                    .w_post_va = lw.post_ffn_norm_va,
                    .resid_va = self.scratch.h_resid.va,
                    .w_next_va = nlw.input_norm_va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_gsum_va = @as(u64, nlw.q_proj.hi2v7.col_seed),
                    .m_tokens = m_tokens,
                    .hidden = H,
                    .eps_post = mc.post_norm_eps,
                    .eps_next = mc.rms_norm_eps,
                };
                try self.submitKernel(self.k.post_add_rmsnorm_fwht_quant_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &pa_fwht, .{ .barrier = true });
                ctx.next_in_norm_fused = true;
                return;
            }
            ctx.next_in_norm_fused = false;

            // 7) post_feedforward_layernorm + residual add -> h_resid updated in-place
            const pf_rn = abi.Hix2GlimmerRmsNormArgs{
                .x_va = self.scratch.ffn_out.va,
                .w_va = lw.post_ffn_norm_va,
                .resid_va = self.scratch.h_resid.va,
                .out_va = self.scratch.h_resid.va,
                .m_tokens = m_tokens,
                .hidden = H,
                .eps = mc.post_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &pf_rn, .{ .barrier = true });

            // 8) residual_stream_post_layer GLP hook (not fused with next layer norm!)
            try self.submitSteerSite(steer_ctx_opt, active_graph, capturing, .residual_stream_post_layer, li, m_tokens, self.scratch.h_resid.va, .f16);

            // 9) Optional DFlash-2 hidden state capture after target layers
            if (capture_aux_vas) |auxs| {
                while (ctx.aux_cursor < target_layers.len and ctx.aux_cursor < auxs.len and target_layers[ctx.aux_cursor] == @as(u32, @intCast(li))) {
                    const count_u32: u32 = @intCast((@as(usize, m_tokens) * H * 2) / 4);
                    const cp = abi.Hix2CopyBytesU32Args{
                        .src_va = self.scratch.h_resid.va,
                        .dst_va = auxs[ctx.aux_cursor],
                        .count_u32 = count_u32,
                        .pad = 0,
                    };
                    try self.submitKernel(self.k.copy_bytes_u32, .{ @min(@as(u32, 256), (count_u32 + 1023) / 1024), 1, 1 }, .{ 256, 1, 1 }, &cp, .{ .barrier = true });
                    ctx.aux_cursor += 1;
                }
            }
        }
    }

    fn encodeForwardHead(self: *Runner, ctx: *const ForwardStepCtx, is_tp: bool) !void {
        const mc = &self.w.mc;
        const H = mc.hidden_size;
        const V = self.w.tp.vocab_loc;
        const m_tokens = ctx.m_tokens;
        const sample_all_rows = ctx.sample_all_rows;
        const seq_idx = ctx.seq_idx;
        const is_batched = ctx.is_batched;
        const onepass_opt = ctx.onepass_opt;
        const kvo1_mode = ctx.kvo1_mode;
        if (ctx.want_logits) {
            const n_rows: u32 = if (sample_all_rows) m_tokens else 1;
            const src_row: u32 = if (sample_all_rows) 0 else (m_tokens - 1);
            const src_va = self.scratch.h_resid.va + @as(u64, src_row) * H * 2;
            const dst_logits_va: u64 = if (onepass_opt) |op| op.logits_va else self.scratch.logits.va;
            if (self.w.lm_head == .fq4 and (H & 255) == 0) {
                const fnq = abi.Hix2GlimmerRmsNormQuantArgs{
                    .x_va = src_va,
                    .w_va = self.w.final_norm_va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_gsum_va = self.scratch.act_sum.va,
                    .m_tokens = n_rows,
                    .hidden = H,
                    .eps = mc.rms_norm_eps,
                    .pad = 0,
                };
                try self.submitKernel(self.k.rmsnorm_quant_fq4, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, &fnq, .{ .barrier = true });
                try self.launchMatPreQuanted(self.w.lm_head, self.scratch.h_norm.va, dst_logits_va, n_rows, true, .{ .barrier = true });
            } else if (self.k.rmsnorm_fwht_quant_i8 != null and
                self.canFuseHi2V7Act(self.w.lm_head, 8192, false))
            {
                const fn_fwht = abi.Hix2GlimmerRmsNormQuantArgs{
                    .x_va = src_va,
                    .w_va = self.w.final_norm_va,
                    .out_i8_va = self.scratch.act_i8.va,
                    .out_sc_va = self.scratch.act_sc.va,
                    .out_gsum_va = 0,
                    .m_tokens = n_rows,
                    .hidden = H,
                    .eps = mc.rms_norm_eps,
                    .pad = self.w.lm_head.hi2v7.col_seed,
                };
                try self.submitKernel(self.k.rmsnorm_fwht_quant_i8.?, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, &fn_fwht, .{ .barrier = true });
                try self.launchMatPreQuanted(self.w.lm_head, self.scratch.h_norm.va, dst_logits_va, n_rows, true, .{ .barrier = true });
            } else {
                const fn_rn = abi.Hix2GlimmerRmsNormArgs{
                    .x_va = src_va,
                    .w_va = self.w.final_norm_va,
                    .resid_va = 0,
                    .out_va = self.scratch.h_norm.va,
                    .m_tokens = n_rows,
                    .hidden = H,
                    .eps = mc.rms_norm_eps,
                    .pad = 0,
                };
                try self.submitKernel(self.k.rmsnorm, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, &fn_rn, .{ .barrier = true });
                try self.launchMatMul(self.w.lm_head, self.scratch.h_norm.va, dst_logits_va, n_rows, true);
            }

            const n_logit_elems: u64 = @as(u64, n_rows) * V;
            const ls = abi.Hix2GlimmerLogitScaleSoftcapArgs{
                .logits_va = dst_logits_va,
                .n_elems = n_logit_elems,
                .output_multiplier = mc.output_multiplier,
                .softcap = mc.final_logit_softcapping,
            };
            const ls_gx: u32 = @intCast(@min(@as(u64, 4096), (n_logit_elems + 255) / 256));
            try self.submitKernel(self.k.logit_scale_softcap, .{ ls_gx, 1, 1 }, .{ 256, 1, 1 }, &ls, .{ .barrier = true });

            if (kvo1_mode != .off and !is_batched and onepass_opt == null) {
                if (self.kv_o1) |*ko| {
                    try ko.submitScoreSalience(self.q, seq_idx, dst_logits_va, n_rows, V, V, 0, 0, .{ .barrier = true });
                }
            }

            if (onepass_opt) |op| {
                // Exclude mask_token_id on both verify and draft rows via batched SoloSpec carry kernels.
                const v_cp = abi.Hix2SoloSpecCarryPartArgs{
                    .logits_va = dst_logits_va,
                    .part_vals_va = op.carry_part_vals_va,
                    .part_ids_va = op.carry_part_ids_va,
                    .m_tokens = op.verify_len,
                    .vocab_size = V,
                    .num_parts = abi.HIX2_SOLOSPEC_CARRY_PARTS,
                    .topk = 1,
                    .mask_token_id = op.mask_token_id,
                    .softcap = 0.0,
                };
                try self.submitKernel(self.k.solospec.carry_part, .{ abi.HIX2_SOLOSPEC_CARRY_PARTS, op.verify_len, 1 }, .{ 256, 1, 1 }, &v_cp, .{ .barrier = true });
                const v_cf = abi.Hix2SoloSpecCarryFinalArgs{
                    .part_vals_va = op.carry_part_vals_va,
                    .part_ids_va = op.carry_part_ids_va,
                    .out_argmax_va = op.out_tok_va,
                    .out_ids_va = 0,
                    .out_wts_va = 0,
                    .m_tokens = op.verify_len,
                    .num_parts = abi.HIX2_SOLOSPEC_CARRY_PARTS,
                    .topk = 1,
                    .pad = 0,
                };
                try self.submitKernel(self.k.solospec.carry_final, .{ op.verify_len, 1, 1 }, .{ 256, 1, 1 }, &v_cf, .{ .barrier = true });

                if (op.want_draft_argmax and op.draft_len > 0) {
                    const d_cp = abi.Hix2SoloSpecCarryPartArgs{
                        .logits_va = dst_logits_va + @as(u64, op.verify_len) * V * 4,
                        .part_vals_va = op.carry_part_vals_va,
                        .part_ids_va = op.carry_part_ids_va,
                        .m_tokens = op.draft_len,
                        .vocab_size = V,
                        .num_parts = abi.HIX2_SOLOSPEC_CARRY_PARTS,
                        .topk = 1,
                        .mask_token_id = op.mask_token_id,
                        .softcap = 0.0,
                    };
                    try self.submitKernel(self.k.solospec.carry_part, .{ abi.HIX2_SOLOSPEC_CARRY_PARTS, op.draft_len, 1 }, .{ 256, 1, 1 }, &d_cp, .{ .barrier = true });
                    const d_cf = abi.Hix2SoloSpecCarryFinalArgs{
                        .part_vals_va = op.carry_part_vals_va,
                        .part_ids_va = op.carry_part_ids_va,
                        .out_argmax_va = op.draft_ids_va,
                        .out_ids_va = 0,
                        .out_wts_va = 0,
                        .m_tokens = op.draft_len,
                        .num_parts = abi.HIX2_SOLOSPEC_CARRY_PARTS,
                        .topk = 1,
                        .pad = 0,
                    };
                    try self.submitKernel(self.k.solospec.carry_final, .{ op.draft_len, 1, 1 }, .{ 256, 1, 1 }, &d_cf, .{ .barrier = true });
                }
            } else {
                const n_parts: u32 = 64;
                for (0..n_rows) |si| {
                    const pa = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = dst_logits_va + @as(u64, si) * V * 4,
                        .part_val_va = self.scratch.argmax_part_val.va + @as(u64, si) * 64 * 4,
                        .part_idx_va = self.scratch.argmax_part_idx.va + @as(u64, si) * 64 * 4,
                        .vocab_size = V,
                        .softcap = 0.0,
                    };
                    try self.submitKernel(self.k.argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, &pa, .{ .barrier = true });
                    const fa = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = self.scratch.argmax_part_val.va + @as(u64, si) * 64 * 4,
                        .part_idx_va = self.scratch.argmax_part_idx.va + @as(u64, si) * 64 * 4,
                        .out_tok_va = if (is_tp) self.scratch.argmax_tp_idx.va + @as(u64, si) * 4 else self.scratch.out_tok.va + @as(u64, si) * 4,
                        .out_val_va = self.scratch.argmax_tp_val.va + @as(u64, si) * 4,
                        .num_parts = n_parts,
                        .pad = 0,
                    };
                    try self.submitKernel(self.k.argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &fa, .{ .barrier = true });
                }
            }
        }
    }

    fn encodeForwardBody(
        self: *Runner,
        seq_idx: usize,
        is_batched: bool,
        batch_pos_va: u64,
        pos_start: u32,
        tier0_pos_start: u32,
        use_tier0_pos: bool,
        m_tokens: u32,
        kv_len_hint: u32,
        want_logits: bool,
        sample_all_rows: bool,
        steer_ctx_opt: ?glp_runtime.GlpStepCtx,
        active_graph: ?*hal.AqlGraph,
        capturing: bool,
        capture_aux_vas: ?[]const u64,
        target_layers: []const u32,
        solospec_rt: ?*const @import("solospec.zig").GlimmerSoloSpecRuntime,
        onepass_opt: ?OnePassOpts,
        kvo1_mode: kv_o1_mod.KvO1Mode,
    ) !void {
        var ctx = try self.makeForwardStepCtx(
            seq_idx,
            is_batched,
            batch_pos_va,
            pos_start,
            tier0_pos_start,
            use_tier0_pos,
            m_tokens,
            kv_len_hint,
            want_logits,
            sample_all_rows,
            steer_ctx_opt,
            active_graph,
            capturing,
            capture_aux_vas,
            target_layers,
            solospec_rt,
            onepass_opt,
            kvo1_mode,
        );
        try self.encodeForwardPrologue(&ctx);
        for (0..self.w.layers.len) |li| {
            try self.encodeLayerAttn(li, &ctx);
            try self.encodeLayerMlp(li, &ctx);
            try self.encodeLayerPost(li, &ctx);
        }
        try self.encodeForwardHead(&ctx, false);
    }

    fn encodeForwardBodyTp(
        self: *Runner,
        b: *TpBundle,
        seq_idx: usize,
        is_batched: bool,
        pos_start: u32,
        m_tokens: u32,
        kv_len_hint: u32,
        want_logits: bool,
        sample_all_rows: bool,
        active_graphs: ?*[abi.HIX2_TP_MAX_WORLD]aql_graph.AqlGraph,
        capturing: bool,
    ) !void {
        const w = b.tp_world;
        const H = self.w.mc.hidden_size;
        var ctxs: [abi.HIX2_TP_MAX_WORLD]ForwardStepCtx = undefined;
        var ar_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        for (0..w) |ri| {
            const rk = self.rankPtr(ri);
            const g_ptr: ?*hal.AqlGraph = if (active_graphs) |ag| &ag[ri] else null;
            ctxs[ri] = try rk.makeForwardStepCtx(
                seq_idx,
                is_batched,
                if (is_batched) rk.scratch.batch_pos.va else 0,
                pos_start,
                pos_start,
                false,
                m_tokens,
                kv_len_hint,
                want_logits,
                sample_all_rows,
                null,
                g_ptr,
                capturing,
                null,
                &.{},
                null,
                null,
                .off,
            );
            ar_vas[ri] = rk.scratch.ffn_out.va;
            try rk.encodeForwardPrologue(&ctxs[ri]);
        }

        const n_ar_elems: usize = @as(usize, m_tokens) * H;
        for (0..self.w.layers.len) |li| {
            for (0..w) |ri| try self.rankPtr(ri).encodeLayerAttn(li, &ctxs[ri]);
            try b.tp_group.allReduceF16Async(ar_vas[0..w], ar_vas[0..w], n_ar_elems, b.queues[0..w]);
            for (0..w) |ri| try self.rankPtr(ri).encodeLayerMlp(li, &ctxs[ri]);
            try b.tp_group.allReduceF16Async(ar_vas[0..w], ar_vas[0..w], n_ar_elems, b.queues[0..w]);
            for (0..w) |ri| try self.rankPtr(ri).encodeLayerPost(li, &ctxs[ri]);
        }

        if (want_logits) {
            const n_rows: u32 = if (sample_all_rows) m_tokens else 1;
            var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            var v_offs: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
            for (0..w) |ri| {
                const rk = self.rankPtr(ri);
                try rk.encodeForwardHead(&ctxs[ri], true);
                val_vas[ri] = rk.scratch.argmax_tp_val.va;
                idx_vas[ri] = rk.scratch.argmax_tp_idx.va;
                out_vas[ri] = rk.scratch.out_tok.va;
                v_offs[ri] = rk.w.tp.vocab_start;
            }
            try b.tp_group.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_vas[0..w], v_offs[0..w], n_rows, b.queues[0..w], null);
        }
    }

    fn syncAllTpRanks(self: *Runner, b: *TpBundle) !void {
        const w = b.tp_world;
        for (0..w) |ri| {
            const rk = self.rankPtr(ri);
            try rk.syncQueue();
        }
    }

    fn acquireTpGraph(self: *Runner, b: *TpBundle, key: GlimmerGraphKey, is_hit: *bool) !*TpGraphEntry {
        for (b.graphs.items) |*ge| {
            if (std.meta.eql(ge.key, key)) {
                b.graph_clock += 1;
                ge.last_used = b.graph_clock;
                is_hit.* = true;
                return ge;
            }
        }
        if (b.graphs.items.len >= MAX_TP_GRAPHS) {
            try self.syncAllTpRanks(b);
            var victim_idx: usize = 0;
            var min_used: u64 = std.math.maxInt(u64);
            for (b.graphs.items, 0..) |ge, i| {
                if (ge.last_used < min_used) {
                    min_used = ge.last_used;
                    victim_idx = i;
                }
            }
            var victim = b.graphs.swapRemove(victim_idx);
            for (0..victim.n_ranks) |ri| victim.graphs[ri].deinit();
        }
        const w = b.tp_world;
        var entry = TpGraphEntry{
            .key = key,
            .graphs = undefined,
            .n_ranks = w,
            .last_used = 0,
        };
        var inited: usize = 0;
        errdefer {
            for (0..inited) |ri| entry.graphs[ri].deinit();
        }
        for (0..w) |ri| {
            const rk = self.rankPtr(ri);
            entry.graphs[ri] = try aql_graph.AqlGraph.init(self.allocator, self.device, rk.dev_idx, 768 * 1024);
            inited += 1;
        }
        b.graph_clock += 1;
        entry.last_used = b.graph_clock;
        try b.graphs.append(self.allocator, entry);
        is_hit.* = false;
        return &b.graphs.items[b.graphs.items.len - 1];
    }

    fn forwardSingleSeqTp(
        self: *Runner,
        b: *TpBundle,
        seq_idx: usize,
        toks: []const u32,
        pos_start: u32,
        want_logits: bool,
        sample_all_rows: bool,
        is_decode_step: bool,
        out_toks: ?[]u32,
    ) !void {
        const w = b.tp_world;
        const m_tokens: u32 = @intCast(toks.len);
        if (m_tokens == 0) return;

        const is_pp_partial = (self.pp_stage != null and self.pp_stage.?.pp_world > 1);
        const pp_stage: pp_plan.StageSlice = self.pp_stage orelse pp_plan.StageSlice.fullModel(@intCast(self.w.layers.len));
        const pp_seq_cur: u32 = if (self.pp_seq == 0) 1 else self.pp_seq;
        const pp_act_bytes: u32 = @intCast(@as(usize, m_tokens) * @as(usize, self.w.mc.hidden_size) * 2);
        defer if (is_pp_partial) {
            self.setPpSeqAll(if (pp_seq_cur == std.math.maxInt(u32)) 1 else pp_seq_cur + 1);
        };

        for (0..w) |ri| {
            const rk = self.rankPtr(ri);
            try rk.ensureKvRangeForStep(seq_idx, pos_start, pos_start, m_tokens, false);
            try rk.kv_pager.syncTablesToDevice(self.device, &rk.arena_kv);
            if (!is_pp_partial or pp_stage.has_embed) {
                if (rk.w.embed == .fq4 or rk.w.embed == .f16) {
                    try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.tok_ids.offset, std.mem.sliceAsBytes(toks));
                } else {
                    try rk.gatherHostEmbeddings(toks, m_tokens);
                }
            }
        }

        const eff_want_logits: bool = want_logits and (!is_pp_partial or pp_stage.has_head);
        const kv_len_hint: u32 = pos_start + m_tokens;
        const attn_splits: u32 = self.computeGlimmerAttnSplits(m_tokens, kv_len_hint, false);
        const can_graph = !is_pp_partial and is_decode_step and m_tokens <= MAX_LOGIT_ROWS;

        if (can_graph) {
            const key = GlimmerGraphKey{
                .m_tokens = m_tokens,
                .seq_idx = seq_idx,
                .is_batched = false,
                .wmma_enabled = self.wmma_enabled,
                .kv_mode = self.kv_mode,
                .steer_enabled = false,
                .want_logits = eff_want_logits,
                .sample_all_rows = sample_all_rows,
                .capture_aux = false,
                .attn_splits = attn_splits,
            };
            var is_hit = false;
            const ent = try self.acquireTpGraph(b, key, &is_hit);
            if (!is_hit) {
                var cap_n: usize = 0;
                errdefer {
                    for (0..cap_n) |ri| _ = self.device.endGraphCapture(self.rankPtr(ri).q) catch {};
                }
                for (0..w) |ri| {
                    try self.device.beginGraphCapture(self.rankPtr(ri).q, &ent.graphs[ri]);
                    cap_n += 1;
                }
                try self.encodeForwardBodyTp(b, seq_idx, false, pos_start, m_tokens, kv_len_hint, eff_want_logits, sample_all_rows, &ent.graphs, true);
                for (0..w) |ri| try self.device.endGraphCapture(self.rankPtr(ri).q);
            }
            const pos_arr = [_]u32{pos_start};
            for (0..w) |ri| {
                ent.graphs[ri].applyPatchContext(.{ .pos_per_seq = &pos_arr });
            }
            self.last_decode_mode = .aql_graph_replay;
            for (0..w) |ri| {
                const rk = self.rankPtr(ri);
                try self.device.replayGraph(rk.q, &ent.graphs[ri], rk.sig);
            }
            for (0..w) |ri| {
                const rk = self.rankPtr(ri);
                try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            if (out_toks) |ot| {
                const n_rows: usize = if (sample_all_rows) @as(usize, m_tokens) else 1;
                try self.device.copyD2H(std.mem.sliceAsBytes(ot[0..n_rows]), self.arena_scratch.buf, self.scratch.out_tok.offset);
            }
            return;
        }

        if (!is_decode_step) self.last_decode_mode = .eager_allowed;
        try self.encodeForwardBodyTp(b, seq_idx, false, pos_start, m_tokens, kv_len_hint, eff_want_logits, sample_all_rows, null, false);
        if (is_pp_partial and !pp_stage.has_head) {
            var any_host = false;
            for (0..w) |ri| {
                const rk = self.rankPtr(ri);
                const ch_out = rk.pp_out.?;
                if (ch_out.peer_mapped) {
                    try ch_out.submitPushActOn(self.device, rk.q, pp_seq_cur, rk.scratch.h_resid.va, pp_act_bytes, .{ .barrier = true, .flush_doorbell = false });
                } else {
                    any_host = true;
                }
            }
            try self.syncAllTpRanks(b);
            for (0..w) |ri| {
                const rk = self.rankPtr(ri);
                if (!pp_stage.has_embed) try rk.pp_in.?.checkWaitTimeout(pp_seq_cur);
                if (any_host and !rk.pp_out.?.peer_mapped) {
                    try rk.pp_out.?.copyViaHostStagingOn(self.device, pp_seq_cur, rk.arena_scratch.buf, rk.scratch.h_resid.offset, pp_act_bytes);
                }
            }
            return;
        }
        try self.syncAllTpRanks(b);
        if (is_pp_partial and !pp_stage.has_embed) {
            for (0..w) |ri| try self.rankPtr(ri).pp_in.?.checkWaitTimeout(pp_seq_cur);
        }
        if (out_toks) |ot| {
            const n_rows: usize = if (sample_all_rows) @as(usize, m_tokens) else 1;
            try self.device.copyD2H(std.mem.sliceAsBytes(ot[0..n_rows]), self.arena_scratch.buf, self.scratch.out_tok.offset);
        }
    }

    fn forwardBatchedDecodeTp(
        self: *Runner,
        b: *TpBundle,
        seq_indices: []const usize,
        toks: []const u32,
        pos_arr: []const u32,
        out_toks: []u32,
    ) !void {
        const w = b.tp_world;
        const m_tokens: u32 = @intCast(seq_indices.len);
        if (m_tokens == 0 or m_tokens > types.max_batch_slots) return error.InvalidBatchSize;
        const n_layers = self.w.layers.len;
        const bt_host = try self.allocator.alloc(u64, n_layers * types.max_batch_slots);
        defer self.allocator.free(bt_host);
        const side_host = if (kv_pager.isHi2Kv(self.kv_mode)) try self.allocator.alloc(u64, n_layers * types.max_batch_slots) else null;
        defer if (side_host) |sh| self.allocator.free(sh);

        var max_pos: u32 = 1;
        for (pos_arr) |p| if (p + 1 > max_pos) {
            max_pos = p + 1;
        };
        for (0..w) |ri| {
            const rk = self.rankPtr(ri);
            @memset(bt_host, 0);
            if (side_host) |sh| @memset(sh, 0);
            for (seq_indices, 0..) |si, i| {
                try rk.kv_pager.ensureRangeAllLayers(si, pos_arr[i], 1);
                for (0..n_layers) |li| {
                    bt_host[li * types.max_batch_slots + i] = rk.kv_pager.blockTableVaForSeq(li, si);
                    if (side_host) |sh| sh[li * types.max_batch_slots + i] = rk.rkvSideSlotVaForSeq(li, si);
                }
            }
            try rk.kv_pager.syncTablesToDevice(self.device, &rk.arena_kv);
            try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.batch_bt.offset, std.mem.sliceAsBytes(bt_host));
            if (side_host) |sh| try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.batch_side.offset, std.mem.sliceAsBytes(sh));
            try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.batch_pos.offset, std.mem.sliceAsBytes(pos_arr[0..m_tokens]));
            if (rk.w.embed == .fq4 or rk.w.embed == .f16) {
                try self.device.copyH2D(rk.arena_scratch.buf, rk.scratch.tok_ids.offset, std.mem.sliceAsBytes(toks[0..m_tokens]));
            } else {
                try rk.gatherHostEmbeddings(toks[0..m_tokens], m_tokens);
            }
        }

        const attn_splits: u32 = self.computeGlimmerAttnSplits(m_tokens, max_pos, true);
        const key = GlimmerGraphKey{
            .m_tokens = m_tokens,
            .seq_idx = 0,
            .is_batched = true,
            .wmma_enabled = self.wmma_enabled,
            .kv_mode = self.kv_mode,
            .steer_enabled = false,
            .want_logits = true,
            .sample_all_rows = true,
            .capture_aux = false,
            .attn_splits = attn_splits,
        };
        var is_hit = false;
        const ent = try self.acquireTpGraph(b, key, &is_hit);
        if (!is_hit) {
            var cap_n: usize = 0;
            errdefer {
                for (0..cap_n) |ri| _ = self.device.endGraphCapture(self.rankPtr(ri).q) catch {};
            }
            for (0..w) |ri| {
                try self.device.beginGraphCapture(self.rankPtr(ri).q, &ent.graphs[ri]);
                cap_n += 1;
            }
            try self.encodeForwardBodyTp(b, 0, true, 0, m_tokens, max_pos, true, true, &ent.graphs, true);
            for (0..w) |ri| try self.device.endGraphCapture(self.rankPtr(ri).q);
        }
        self.last_decode_mode = .aql_graph_replay;
        for (0..w) |ri| {
            const rk = self.rankPtr(ri);
            try self.device.replayGraph(rk.q, &ent.graphs[ri], rk.sig);
        }
        for (0..w) |ri| {
            const rk = self.rankPtr(ri);
            try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
        try self.device.copyD2H(std.mem.sliceAsBytes(out_toks[0..m_tokens]), self.arena_scratch.buf, self.scratch.out_tok.offset);
    }

    pub fn resolvePagerPoolBlocks(
        specs: []const kv_pager.KvLayerSpec,
        max_active_seqs: usize,
        global_blocks: u32,
    ) u32 {
        var min_swa_blocks: u64 = 0;
        const seqs: u64 = @max(max_active_seqs, 1);
        for (specs) |sp| {
            if (sp.window > 0) {
                const max_l = std.math.divCeil(u64, sp.window, types.KV_BLOCK_SIZE) catch 1;
                min_swa_blocks = @max(min_swa_blocks, seqs * max_l);
            }
        }
        return @max(global_blocks, @as(u32, @intCast(min_swa_blocks)));
    }

    /// Computes auxiliary Glimmer VRAM arenas allocated after `Runner.init`
    /// (`attachSteer` summary + model buffers, and optional `dflash2` drafter).
    pub fn estimateAuxiliaryVramBytes(
        mc: *const model_config.ModelConfig,
        ecfg: types.EngineConfig,
    ) u64 {
        const steer_sum_bytes: u64 = if (ecfg.steer_file != null)
            std.mem.alignForward(u64, @as(u64, ecfg.max_chunk) * mc.hidden_size * 4 + 4096, 4096)
        else
            0;
        const steer_rt_bytes: u64 = if (ecfg.steer_file == null)
            0
        else if (ecfg.steer_vram_bytes > 0)
            ecfg.steer_vram_bytes
        else
            glp_runtime.estimateMaxDeviceVramBytes(mc.num_hidden_layers, mc.hidden_size, 1);
        const df2_bytes: u64 = if (ecfg.dflash2_model_spec != null) ecfg.dflash2_vram_bytes else 0;
        return steer_sum_bytes +| steer_rt_bytes +| df2_bytes;
    }

    /// Validates Glimmer VRAM allocations (including auxiliary steer/DFlash2 arenas)
    /// against the hard KFD safety watermark via the shared `VramBudgetArbiter`.
    pub fn validateGlimmerVramBudget(
        total_vram_bytes: u64,
        kfd_safety_reserve_bytes: u64,
        weights_bytes: u64,
        kv_tier0_bytes: u64,
        kv_landmark_bytes: u64,
        kv_scratch_bytes: u64,
        aux_workspace_bytes: u64,
    ) !kv_o1_mod.vram_arbiter.VramBudgetArbiter {
        var arb = try kv_o1_mod.vram_arbiter.VramBudgetArbiter.init(total_vram_bytes, kfd_safety_reserve_bytes);
        try arb.grant(.weights, weights_bytes);
        try arb.grant(.kv_tier0, kv_tier0_bytes);
        try arb.grant(.kv_landmark, kv_landmark_bytes);
        try arb.grant(.kv_scratch, kv_scratch_bytes);
        try arb.grant(.workspace, aux_workspace_bytes);
        return arb;
    }

    pub fn shouldUseTier0Pos(configured_mode: kv_o1_mod.KvO1Mode) bool {
        return configured_mode == .active_fuse;
    }

    pub fn resolveKvO1ModeForStep(
        slot_mode: kv_o1_mod.KvO1Mode,
        allow_kvo1: bool,
        has_aux_capture: bool,
    ) kv_o1_mod.KvO1Mode {
        if (!allow_kvo1 or has_aux_capture) return .off;
        return slot_mode;
    }

    pub fn forwardSingleSeq(
        self: *Runner,
        seq_idx: usize,
        toks: []const u32,
        pos_start: u32,
        want_logits: bool,
        sample_all_rows: bool,
        is_decode_step: bool,
        steer_alpha: ?f32,
        capture_aux_vas: ?[]const u64,
        target_layers: []const u32,
        out_toks: ?[]u32,
    ) !void {
        return self.forwardSingleSeqEx(
            seq_idx,
            toks,
            pos_start,
            want_logits,
            sample_all_rows,
            is_decode_step,
            steer_alpha,
            capture_aux_vas,
            target_layers,
            out_toks,
            false,
        );
    }

    pub fn forwardSingleSeqEx(
        self: *Runner,
        seq_idx: usize,
        toks: []const u32,
        pos_start: u32,
        want_logits: bool,
        sample_all_rows: bool,
        is_decode_step: bool,
        steer_alpha: ?f32,
        capture_aux_vas: ?[]const u64,
        target_layers: []const u32,
        out_toks: ?[]u32,
        allow_kvo1: bool,
    ) !void {
        if (self.tp) |b| {
            return self.forwardSingleSeqTp(b, seq_idx, toks, pos_start, want_logits, sample_all_rows, is_decode_step, out_toks);
        }
        const m_tokens: u32 = @intCast(toks.len);
        if (m_tokens == 0) return;

        // In `.active_fuse` Tier-0 mode there is no `max_seq_len` backing pool, so EVERY step
        // (including escalated slots and any `capture_aux_vas` DFlash capture) MUST stay on
        // bounded compact addressing: `drainKvO1OverflowBlocks` keeps up to `tier0_reserve_blocks`
        // with Tier 1 frozen, then drops oldest eligible blocks without fusion.
        const use_tier0_pos: bool = shouldUseTier0Pos(if (self.kv_o1) |*ko| ko.opts.mode else .off);
        const tier0_pos_start: u32 = if (use_tier0_pos) self.kv_o1.?.activeLogicalTokens(seq_idx) else pos_start;
        try self.ensureKvRangeForStep(seq_idx, pos_start, tier0_pos_start, m_tokens, use_tier0_pos);
        try self.kv_pager.syncTablesToDevice(self.device, &self.arena_kv);

        if (use_tier0_pos) {
            try self.kv_o1.?.uploadRopePos(pos_start, m_tokens);
        }

        const is_pp_partial = (self.pp_stage != null and self.pp_stage.?.pp_world > 1);
        const pp_stage: pp_plan.StageSlice = self.pp_stage orelse pp_plan.StageSlice.fullModel(@intCast(self.w.layers.len));
        const pp_seq_cur: u32 = if (self.pp_seq == 0) 1 else self.pp_seq;
        const pp_act_bytes: u32 = @intCast(@as(usize, m_tokens) * @as(usize, self.w.mc.hidden_size) * 2);
        if (is_pp_partial) {
            if (!pp_stage.has_embed and self.pp_in == null) return error.InvalidTpWorld;
            if (!pp_stage.has_head and self.pp_out == null) return error.InvalidTpWorld;
        }
        defer if (is_pp_partial) {
            self.pp_seq = if (pp_seq_cur == std.math.maxInt(u32)) 1 else pp_seq_cur + 1;
        };

        if (!is_pp_partial or pp_stage.has_embed) {
            if (self.w.embed == .fq4 or self.w.embed == .f16) {
                try self.device.copyH2D(self.arena_scratch.buf, self.scratch.tok_ids.offset, std.mem.sliceAsBytes(toks));
            } else {
                try self.gatherHostEmbeddings(toks, m_tokens);
            }
        }

        const steer_ctx_opt: ?glp_runtime.GlpStepCtx = if (self.steer) |*sr| blk_st: {
            const eff_alpha = steer_alpha orelse sr.default_alpha;
            break :blk_st try sr.glp_rt.prepareStepUniform(m_tokens, eff_alpha, null);
        } else null;

        const slot_kvo1_mode: kv_o1_mod.KvO1Mode = if (self.kv_o1) |*ko| ko.effectiveModeForSlot(seq_idx) else .off;
        const eff_kvo1_mode = resolveKvO1ModeForStep(slot_kvo1_mode, allow_kvo1, capture_aux_vas != null);
        const eff_want_logits: bool = want_logits and (!is_pp_partial or pp_stage.has_head);
        const n_logit_rows: u32 = if (eff_want_logits) (if (sample_all_rows) m_tokens else 1) else 0;

        const kv_len_hint: u32 = if (use_tier0_pos)
            @max(tier0_pos_start + m_tokens, @min(pos_start + m_tokens, self.w.mc.sliding_window_size))
        else
            pos_start + m_tokens;
        const attn_splits: u32 = self.computeGlimmerAttnSplits(m_tokens, kv_len_hint, false);
        const can_graph = !is_pp_partial and is_decode_step and m_tokens <= MAX_LOGIT_ROWS;
        const mode: aql_graph.GraphCaptureMode = if (self.enforce_zero_eager_decode and !is_pp_partial) .strict_zero_eager else .allow_eager_fallback;

        if (is_decode_step) {
            var sink = try aql_graph.GraphCaptureSink.init(mode, can_graph);
            if (can_graph) {
                const key = GlimmerGraphKey{
                    .m_tokens = m_tokens,
                    .seq_idx = seq_idx,
                    .is_batched = false,
                    .wmma_enabled = self.wmma_enabled,
                    .kv_mode = self.kv_mode,
                    .kv_o1_mode = @backingInt(eff_kvo1_mode),
                    .kvo1_tier0_pos = use_tier0_pos,
                    .steer_enabled = steer_ctx_opt != null,
                    .want_logits = want_logits,
                    .sample_all_rows = sample_all_rows,
                    .capture_aux = capture_aux_vas != null,
                    .attn_splits = attn_splits,
                };
                var is_hit = false;
                const ent = try self.graph_cache.acquire(self.allocator, self.device, self.dev_idx, key, &is_hit);
                if (!is_hit) {
                    sink.markCaptureStart(&ent.graph);
                    try self.device.beginGraphCapture(self.q, &ent.graph);
                    errdefer _ = self.device.endGraphCapture(self.q) catch {};
                    try self.encodeForwardBody(
                        seq_idx,
                        false,
                        0,
                        pos_start,
                        tier0_pos_start,
                        use_tier0_pos,
                        m_tokens,
                        kv_len_hint,
                        want_logits,
                        sample_all_rows,
                        steer_ctx_opt,
                        &ent.graph,
                        true,
                        capture_aux_vas,
                        target_layers,
                        null,
                        null,
                        eff_kvo1_mode,
                    );
                    try self.device.endGraphCapture(self.q);
                }
                const pos_arr = [_]u32{pos_start};
                const tier0_pos_arr = [_]u32{tier0_pos_start};
                var pctx = aql_graph.PatchContext{
                    .pos_per_seq = &pos_arr,
                    .tok_len_per_seq = if (use_tier0_pos) &tier0_pos_arr else null,
                };
                if (steer_ctx_opt) |sc| {
                    pctx.glp_alphas_va = sc.alphas_va;
                    pctx.glp_masks_va = sc.masks_va;
                }
                ent.graph.applyPatchContext(pctx);
                _ = try sink.markReplayed(&ent.graph, !is_hit);
                self.last_decode_mode = .aql_graph_replay;
                try self.device.replayGraph(self.q, &ent.graph, self.sig);
                try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
                if (is_hit and eff_kvo1_mode != .off) {
                    if (self.kv_o1) |*ko| {
                        ko.recordGraphReplayEx(eff_kvo1_mode, m_tokens, want_logits, use_tier0_pos);
                    }
                }
                if (use_tier0_pos) {
                    if (self.kv_o1) |*ko| {
                        const sal_last: f32 = if (eff_kvo1_mode == .active_fuse)
                            try ko.syncSalienceOnly(seq_idx, n_logit_rows)
                        else
                            0.0;
                        if (ko.slots[seq_idx].tier0) |*t0| {
                            t0.advanceChunkWithPromptSalience(@as(u64, pos_start), toks, if (n_logit_rows > 0) sal_last else 0.0);
                        }
                        ko.slots[seq_idx].tokens_seen += m_tokens;
                        ko.total_tokens_observed += m_tokens;
                        try self.drainKvO1OverflowBlocks(seq_idx, ko);
                    }
                } else if (eff_kvo1_mode != .off) {
                    if (self.kv_o1) |*ko| {
                        _ = try ko.syncStepTelemetry(seq_idx, toks, m_tokens, n_logit_rows);
                    }
                }
                if (out_toks) |ot| {
                    const n_rows: usize = if (sample_all_rows) @as(usize, m_tokens) else 1;
                    try self.device.copyD2H(std.mem.sliceAsBytes(ot[0..n_rows]), self.arena_scratch.buf, self.scratch.out_tok.offset);
                }
                return;
            }
        }

        if (!is_decode_step) self.last_decode_mode = .eager_allowed;
        try self.encodeForwardBody(
            seq_idx,
            false,
            0,
            pos_start,
            tier0_pos_start,
            use_tier0_pos,
            m_tokens,
            kv_len_hint,
            eff_want_logits,
            sample_all_rows,
            steer_ctx_opt,
            null,
            false,
            capture_aux_vas,
            target_layers,
            null,
            null,
            eff_kvo1_mode,
        );
        if (is_pp_partial and !pp_stage.has_head) {
            const ch_out = self.pp_out.?;
            if (ch_out.peer_mapped) {
                try ch_out.submitPushActOn(self.device, self.q, pp_seq_cur, self.scratch.h_resid.va, pp_act_bytes, .{ .barrier = true, .flush_doorbell = false });
                try self.syncQueue();
                if (!pp_stage.has_embed) {
                    try self.pp_in.?.checkWaitTimeout(pp_seq_cur);
                }
            } else {
                try self.syncQueue();
                if (!pp_stage.has_embed) {
                    try self.pp_in.?.checkWaitTimeout(pp_seq_cur);
                }
                try ch_out.copyViaHostStagingOn(self.device, pp_seq_cur, self.arena_scratch.buf, self.scratch.h_resid.offset, pp_act_bytes);
            }
            return;
        }
        try self.syncQueue();
        if (is_pp_partial and !pp_stage.has_embed) {
            try self.pp_in.?.checkWaitTimeout(pp_seq_cur);
        }
        if (use_tier0_pos) {
            if (self.kv_o1) |*ko| {
                const sal_last: f32 = if (eff_kvo1_mode == .active_fuse)
                    try ko.syncSalienceOnly(seq_idx, n_logit_rows)
                else
                    0.0;
                if (ko.slots[seq_idx].tier0) |*t0| {
                    t0.advanceChunkWithPromptSalience(@as(u64, pos_start), toks, if (n_logit_rows > 0) sal_last else 0.0);
                }
                ko.slots[seq_idx].tokens_seen += m_tokens;
                ko.total_tokens_observed += m_tokens;
                try self.drainKvO1OverflowBlocks(seq_idx, ko);
            }
        } else if (eff_kvo1_mode != .off) {
            if (self.kv_o1) |*ko| {
                _ = try ko.syncStepTelemetry(seq_idx, toks, m_tokens, n_logit_rows);
            }
        }
        if (out_toks) |ot| {
            const n_rows: usize = if (sample_all_rows) @as(usize, m_tokens) else 1;
            try self.device.copyD2H(std.mem.sliceAsBytes(ot[0..n_rows]), self.arena_scratch.buf, self.scratch.out_tok.offset);
        }
    }

    pub fn forwardBatchedDecode(
        self: *Runner,
        seq_indices: []const usize,
        toks: []const u32,
        pos_arr: []const u32,
        per_tok_alphas: []const f32,
        out_toks: []u32,
    ) !void {
        if (self.tp) |b| {
            return self.forwardBatchedDecodeTp(b, seq_indices, toks, pos_arr, out_toks);
        }
        const m_tokens: u32 = @intCast(seq_indices.len);
        if (m_tokens == 0 or m_tokens > types.max_batch_slots) return error.InvalidBatchSize;

        const n_layers = self.w.layers.len;
        const bt_host = try self.allocator.alloc(u64, n_layers * types.max_batch_slots);
        defer self.allocator.free(bt_host);
        @memset(bt_host, 0);
        const side_host = if (kv_pager.isHi2Kv(self.kv_mode)) try self.allocator.alloc(u64, n_layers * types.max_batch_slots) else null;
        defer if (side_host) |sh| self.allocator.free(sh);
        if (side_host) |sh| @memset(sh, 0);

        var max_pos: u32 = 1;
        for (seq_indices, 0..) |si, i| {
            try self.kv_pager.ensureRangeAllLayers(si, pos_arr[i], 1);
            if (pos_arr[i] + 1 > max_pos) max_pos = pos_arr[i] + 1;
            for (0..n_layers) |li| {
                bt_host[li * types.max_batch_slots + i] = self.kv_pager.blockTableVaForSeq(li, si);
                if (side_host) |sh| sh[li * types.max_batch_slots + i] = self.rkvSideSlotVaForSeq(li, si);
            }
        }
        try self.kv_pager.syncTablesToDevice(self.device, &self.arena_kv);

        try self.device.copyH2D(self.arena_scratch.buf, self.scratch.batch_bt.offset, std.mem.sliceAsBytes(bt_host));
        if (side_host) |sh| {
            try self.device.copyH2D(self.arena_scratch.buf, self.scratch.batch_side.offset, std.mem.sliceAsBytes(sh));
        }
        try self.device.copyH2D(self.arena_scratch.buf, self.scratch.batch_pos.offset, std.mem.sliceAsBytes(pos_arr[0..m_tokens]));
        if (self.w.embed == .fq4 or self.w.embed == .f16) {
            try self.device.copyH2D(self.arena_scratch.buf, self.scratch.tok_ids.offset, std.mem.sliceAsBytes(toks[0..m_tokens]));
        } else {
            try self.gatherHostEmbeddings(toks[0..m_tokens], m_tokens);
        }

        const steer_ctx_opt: ?glp_runtime.GlpStepCtx = if (self.steer) |*sr|
            try sr.prepareStepSlices(per_tok_alphas[0..m_tokens], null)
        else
            null;

        const attn_splits: u32 = self.computeGlimmerAttnSplits(m_tokens, max_pos, true);
        const mode: aql_graph.GraphCaptureMode = if (self.enforce_zero_eager_decode) .strict_zero_eager else .allow_eager_fallback;
        var sink = try aql_graph.GraphCaptureSink.init(mode, true);
        const key = GlimmerGraphKey{
            .m_tokens = m_tokens,
            .seq_idx = 0,
            .is_batched = true,
            .wmma_enabled = self.wmma_enabled,
            .kv_mode = self.kv_mode,
            .steer_enabled = steer_ctx_opt != null,
            .want_logits = true,
            .sample_all_rows = true,
            .capture_aux = false,
            .attn_splits = attn_splits,
        };
        var is_hit = false;
        const ent = try self.graph_cache.acquire(self.allocator, self.device, self.dev_idx, key, &is_hit);
        if (!is_hit) {
            sink.markCaptureStart(&ent.graph);
            try self.device.beginGraphCapture(self.q, &ent.graph);
            errdefer _ = self.device.endGraphCapture(self.q) catch {};
            try self.encodeForwardBody(
                0,
                true,
                self.scratch.batch_pos.va,
                0,
                0,
                false,
                m_tokens,
                max_pos,
                true,
                true,
                steer_ctx_opt,
                &ent.graph,
                true,
                null,
                &.{},
                null,
                null,
                .off,
            );
            try self.device.endGraphCapture(self.q);
        }
        if (steer_ctx_opt) |sc| {
            ent.graph.applyPatchContext(.{
                .glp_alphas_va = sc.alphas_va,
                .glp_masks_va = sc.masks_va,
            });
        }
        _ = try sink.markReplayed(&ent.graph, !is_hit);
        self.last_decode_mode = .aql_graph_replay;
        try self.device.replayGraph(self.q, &ent.graph, self.sig);
        try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
        try self.device.copyD2H(std.mem.sliceAsBytes(out_toks[0..m_tokens]), self.arena_scratch.buf, self.scratch.out_tok.offset);
    }

    pub fn forwardOnePassSoloSpec(
        self: *Runner,
        seq_idx: usize,
        toks: []const u32,
        pos_start: u32,
        steer_alpha: ?f32,
        solospec_rt: *const @import("solospec.zig").GlimmerSoloSpecRuntime,
        op: OnePassOpts,
    ) !void {
        const m_tokens: u32 = @intCast(toks.len);
        if (m_tokens == 0 or m_tokens != op.total_m) return error.InvalidOnePassLayout;
        if (shouldUseTier0Pos(if (self.kv_o1) |*ko| ko.opts.mode else .off)) {
            return error.UnsupportedSpeculatorWithKvO1Tier0;
        }

        try self.kv_pager.ensureRangeAllLayers(seq_idx, pos_start, m_tokens);
        try self.kv_pager.syncTablesToDevice(self.device, &self.arena_kv);

        if (self.w.embed == .fq4 or self.w.embed == .f16) {
            try self.device.copyH2D(self.arena_scratch.buf, self.scratch.tok_ids.offset, std.mem.sliceAsBytes(toks));
        } else {
            try self.gatherHostEmbeddings(toks, m_tokens);
        }

        const steer_ctx_opt: ?glp_runtime.GlpStepCtx = if (self.steer) |*sr| blk_st: {
            const eff_alpha = steer_alpha orelse sr.default_alpha;
            break :blk_st try sr.glp_rt.prepareStepUniform(m_tokens, eff_alpha, null);
        } else null;

        const kv_len_hint: u32 = pos_start + m_tokens;
        const is_onepass_masked: bool = (op.draft_len > 0);
        const attn_splits: u32 = if (is_onepass_masked)
            self.computeGlimmerAttnSplits(1, kv_len_hint, true)
        else
            self.computeGlimmerAttnSplits(m_tokens, kv_len_hint, false);
        const mode: aql_graph.GraphCaptureMode = if (self.enforce_zero_eager_decode) .strict_zero_eager else .allow_eager_fallback;
        var sink = try aql_graph.GraphCaptureSink.init(mode, true);
        const key = GlimmerGraphKey{
            .m_tokens = m_tokens,
            .seq_idx = seq_idx,
            .is_batched = false,
            .is_onepass = true,
            .verify_len = op.verify_len,
            .draft_len = op.draft_len,
            .want_draft_argmax = op.want_draft_argmax,
            .wmma_enabled = self.wmma_enabled,
            .kv_mode = self.kv_mode,
            .steer_enabled = steer_ctx_opt != null,
            .want_logits = true,
            .sample_all_rows = true,
            .capture_aux = false,
            .attn_splits = attn_splits,
        };
        var is_hit = false;
        const ent = try self.graph_cache.acquire(self.allocator, self.device, self.dev_idx, key, &is_hit);
        if (!is_hit) {
            sink.markCaptureStart(&ent.graph);
            try self.device.beginGraphCapture(self.q, &ent.graph);
            errdefer _ = self.device.endGraphCapture(self.q) catch {};
            try self.encodeForwardBody(
                seq_idx,
                false,
                0,
                pos_start,
                pos_start,
                false,
                m_tokens,
                kv_len_hint,
                true,
                true,
                steer_ctx_opt,
                &ent.graph,
                true,
                null,
                &.{},
                solospec_rt,
                op,
                .off,
            );
            try self.device.endGraphCapture(self.q);
        }
        const pos_arr = [_]u32{pos_start};
        var pctx = aql_graph.PatchContext{ .pos_per_seq = &pos_arr };
        if (steer_ctx_opt) |sc| {
            pctx.glp_alphas_va = sc.alphas_va;
            pctx.glp_masks_va = sc.masks_va;
        }
        ent.graph.applyPatchContext(pctx);
        _ = try sink.markReplayed(&ent.graph, !is_hit);
        self.last_decode_mode = .aql_graph_replay;
        try self.device.replayGraph(self.q, &ent.graph, self.sig);
        try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
    }

    pub fn sampleRow(
        self: *Runner,
        row_idx: usize,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        rand_u01: f32,
    ) !u32 {
        if (temperature <= 0.0) {
            var out: u32 = 0;
            try self.device.copyD2H(std.mem.asBytes(&out), self.arena_scratch.buf, self.scratch.out_tok.offset + row_idx * 4);
            return out;
        }
        if (self.tp) |b| {
            const w = b.tp_world;
            const V = self.w.mc.vocab_size;
            const v_loc = self.w.tp.vocab_loc;
            const host_logits = try self.allocator.alloc(f32, V);
            defer self.allocator.free(host_logits);
            for (0..w) |ri| {
                const rk = self.rankPtr(ri);
                const off = rk.scratch.logits.offset + row_idx * v_loc * 4;
                const dst = host_logits[rk.w.tp.vocab_start..][0..v_loc];
                try self.device.copyD2H(std.mem.sliceAsBytes(dst), rk.arena_scratch.buf, off);
            }
            var max_v: f32 = -std.math.inf(f32);
            for (host_logits) |lv| if (lv > max_v) {
                max_v = lv;
            };
            const inv_t: f32 = 1.0 / temperature;
            var sum: f64 = 0.0;
            for (host_logits) |*lv| {
                const p = @exp((lv.* - max_v) * inv_t);
                lv.* = p;
                sum += p;
            }
            const target: f64 = @as(f64, rand_u01) * sum;
            var acc: f64 = 0.0;
            for (host_logits, 0..) |p, idx| {
                acc += p;
                if (acc >= target) return @intCast(idx);
            }
            return @intCast(V - 1);
        }
        const V = self.w.mc.vocab_size;
        const sa = abi.Hix2SampleLogitsArgs{
            .logits_va = self.scratch.logits.va + @as(u64, row_idx) * V * 4,
            .out_tok_va = self.scratch.out_tok.va + @as(u64, row_idx) * 4,
            .vocab_size = V,
            .top_k = top_k,
            .softcap = 0.0, // Already applied by hix2_glimmer_logit_scale_softcap_f32
            .temperature = temperature,
            .top_p = top_p,
            .rand_u01 = rand_u01,
        };
        try self.submitKernel(self.k.sample_logits, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &sa, .{ .barrier = true });
        try self.syncQueue();
        var out: u32 = 0;
        try self.device.copyD2H(std.mem.asBytes(&out), self.arena_scratch.buf, self.scratch.out_tok.offset + row_idx * 4);
        return out;
    }
};

test "selectTiledAttnLayout picks bq8 with 256 threads only when WMMA enabled and M > 8" {
    const l_bq8 = Runner.selectTiledAttnLayout(true, 16, 16);
    try std.testing.expect(l_bq8.use_bq8);
    try std.testing.expectEqual(@as(u32, 8), l_bq8.bq);
    try std.testing.expectEqual(@as(u32, 256), l_bq8.threads);

    const l_nowmma = Runner.selectTiledAttnLayout(false, 512, 16);
    try std.testing.expect(!l_nowmma.use_bq8);
    try std.testing.expectEqual(@as(u32, 4), l_nowmma.bq);
    try std.testing.expectEqual(@as(u32, 256), l_nowmma.threads);

    const l_small_m = Runner.selectTiledAttnLayout(true, 8, 16);
    try std.testing.expect(!l_small_m.use_bq8);
    try std.testing.expectEqual(@as(u32, 4), l_small_m.bq);
    try std.testing.expectEqual(@as(u32, 128), l_small_m.threads);
}

test "FITQ2 and HI2BLOB7 dispatch routing, BPW calculation, and activation quant isolation" {
    const hi2_v7 = @import("../../quant/hi2_v7.zig");
    try std.testing.expectEqual(@as(u32, 64), Runner.fitqBpwX16(false, abi.HIX2_FITQ_CODE_T4));
    try std.testing.expectEqual(@as(u32, 96), Runner.fitqBpwX16(true, abi.HIX2_FITQ_CODE_FQ6));
    try std.testing.expectEqual(@as(u32, 128), Runner.fitqBpwX16(true, abi.HIX2_FITQ_CODE_V2_PLAIN8));
    try std.testing.expectEqual(@as(u32, 8), Runner.fitqBpwX16(true, abi.HIX2_FITQ_CODE_FQ0P5));

    const m_fitq1: types.Mat = .{ .fitq = .{ .desc = .{
        .qdata_va = 1,
        .eff_scale_va = 2,
        .sign_in_va = 3,
        .out_signs_va = 0,
        .r_total = 4096,
        .k_cols = 6656,
        .code = abi.HIX2_FITQ_CODE_T4,
        .rot_in = 128,
        .rot_out = 1,
        .flags = 0,
        .pad = .{ 0, 0 },
    }, .desc_va = 4 } };
    const m_fitq2: types.Mat = .{ .fitq = .{ .desc = .{
        .qdata_va = 1,
        .eff_scale_va = 2,
        .sign_in_va = 3,
        .out_signs_va = 0,
        .r_total = 4096,
        .k_cols = 6656,
        .code = abi.HIX2_FITQ_CODE_FQ6,
        .rot_in = 128,
        .rot_out = 1,
        .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR,
        .pad = .{ @bitCast(fitq2.Code.fq6.spec().unit32()), 0 },
    }, .desc_va = 5 } };
    const m_v7_a: types.Mat = .{ .hi2v7 = .{
        .desc_va = 10,
        .codes_va = 11,
        .row_scale_va = 12,
        .rows = 4096,
        .cols = 6656,
        .n_words = 64,
        .flags = 0,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 0,
        .uniform_cid = hi2_v7.V7_W4NL_PERM_CODE_ID,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
    } };
    var m_v7_diff_ics = m_v7_a;
    m_v7_diff_ics.hi2v7.inv_col_scale_va = 99;
    var m_v7_out_a = m_v7_a;
    m_v7_out_a.hi2v7.k_out = 8;
    m_v7_out_a.hi2v7.out_idx_va = 200;
    var m_v7_out_b = m_v7_out_a;
    m_v7_out_b.hi2v7.out_idx_va = 300;
    var m_v7_draft = m_v7_a;
    m_v7_draft.hi2v7.uniform_cid = hi2_v7.V7_DRAFT_U2_CODE_ID;

    try std.testing.expect(!Runner.canShareActivationQuant(m_fitq1, m_fitq2));
    try std.testing.expect(Runner.canShareActivationQuant(m_fitq2, m_fitq2));
    try std.testing.expect(Runner.canShareActivationQuant(m_v7_a, m_v7_a));
    try std.testing.expect(!Runner.canShareActivationQuant(m_v7_a, m_v7_diff_ics));
    try std.testing.expect(!Runner.canShareActivationQuant(m_v7_a, m_v7_out_a));
    try std.testing.expect(!Runner.canShareActivationQuant(m_v7_out_a, m_v7_out_b));
    try std.testing.expect(Runner.canShareActivationQuant(m_v7_out_a, m_v7_out_a));
    try std.testing.expect(!Runner.canShareActivationQuant(m_v7_a, m_fitq2));

    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq1_gemv_sk4, Runner.selectMatDispatchRoute(m_fitq1, 1));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemv_sk4, Runner.selectMatDispatchRoute(m_fitq2, 1));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemv_m4, Runner.selectMatDispatchRouteEx(m_fitq2, 4, 16));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemv_m8, Runner.selectMatDispatchRouteEx(m_fitq2, 8, 16));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemv_sk4, Runner.selectMatDispatchRouteEx(m_fitq2, 4, 60));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemm_bm16, Runner.selectMatDispatchRoute(m_fitq2, 8));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemm_bm32, Runner.selectMatDispatchRoute(m_fitq2, 24));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemm_bm64_bn128, Runner.selectMatDispatchRoute(m_fitq2, 128));
    var m_fitq2_fq1 = m_fitq2;
    m_fitq2_fq1.fitq.desc.code = abi.HIX2_FITQ_CODE_FQ1;
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemm_bm64, Runner.selectMatDispatchRoute(m_fitq2_fq1, 128));
    try std.testing.expectEqual(Runner.MatDispatchRoute.hi2v7_gemv, Runner.selectMatDispatchRoute(m_v7_a, 1));
    try std.testing.expectEqual(Runner.MatDispatchRoute.hi2v7_gemm, Runner.selectMatDispatchRoute(m_v7_a, 4));
    try std.testing.expectEqual(Runner.MatDispatchRoute.hi2v7_gemv, Runner.selectMatDispatchRoute(m_v7_draft, 16));

    // Dual SwiGLU fusion eligibility and dynamic LDS sizing for rot_in > 1024.
    var m_down = m_fitq2;
    m_down.fitq.desc.k_cols = 4096;
    m_down.fitq.desc.rot_in = 2048;
    try std.testing.expect(Runner.canFuseGlimmerFitq2SwigluDual(m_fitq2, m_fitq2, m_down, 4096));
    try std.testing.expect(!Runner.canFuseGlimmerFitq2SwigluDual(m_fitq1, m_fitq2, m_down, 4096));
    try std.testing.expect(!Runner.canFuseGlimmerFitq2SwigluDual(m_fitq2, m_fitq2, m_down, 4032));
    try std.testing.expectEqual(@as(u32, 0), fitq_loader_common.quantDynLdsBytes(1024));
    try std.testing.expectEqual(@as(u32, 16384), fitq_loader_common.quantDynLdsBytes(m_down.fitq.desc.rot_in));
}

test "FITQ2 dense split_k selection, partial buffer sizing, and splitk_reduce_unrot gating" {
    const cap = hi2_v5.V5_SPLITK_MAX_ELEMS;

    // K too small (<512 / <4 K-blocks) stays non-split.
    try std.testing.expectEqual(@as(u32, 1), Runner.chooseFitq2DenseSplitK(16, 128, 16, 1024, 384, 72, cap));
    // Already saturates CU count (bm=16, bn=128, r=10240 -> 80 CTAs >= 72 CUs on V620).
    try std.testing.expectEqual(@as(u32, 1), Runner.chooseFitq2DenseSplitK(16, 128, 16, 10240, 5120, 72, cap));
    // Same shape on 96-CU RDNA3 (80 < 96) splits 2x (target 192 CTAs).
    try std.testing.expectEqual(@as(u32, 2), Runner.chooseFitq2DenseSplitK(16, 128, 16, 10240, 5120, 96, cap));
    // Small KV projection (r=1024, k=5120, m=16 -> 8 CTAs on 72 CUs) splits 8x.
    try std.testing.expectEqual(@as(u32, 8), Runner.chooseFitq2DenseSplitK(16, 128, 16, 1024, 5120, 72, cap));
    // Tight partial buffer caps split_k down until sk * m * r <= max_partial_elems.
    try std.testing.expectEqual(@as(u32, 2), Runner.chooseFitq2DenseSplitK(16, 128, 16, 1024, 5120, 72, 16 * 1024 * 3));
    try std.testing.expectEqual(@as(u32, 1), Runner.chooseFitq2DenseSplitK(16, 128, 16, 1024, 5120, 72, 16 * 1024));
    // n_kb >= sk * 2 caps split_k (k=1024 -> n_kb=8 -> max sk=4).
    try std.testing.expectEqual(@as(u32, 4), Runner.chooseFitq2DenseSplitK(16, 128, 16, 512, 1024, 72, cap));

    const mkDesc = struct {
        fn d(r: u32, k: u32, rot_out: u32) abi.Hix2FitqDesc {
            return .{
                .qdata_va = 1,
                .eff_scale_va = 2,
                .sign_in_va = 3,
                .out_signs_va = if (rot_out > 1) 4 else 0,
                .r_total = r,
                .k_cols = k,
                .code = abi.HIX2_FITQ_CODE_FQ6,
                .rot_in = 128,
                .rot_out = rot_out,
                .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR,
                .pad = .{ @bitCast(fitq2.Code.fq6.spec().unit32()), 0 },
            };
        }
    }.d;

    // 1) bm16 split_k with rot_out=128 and aligned stride -> fused splitk_reduce_unrot.
    const p_kv_unrot = Runner.planFitq2DenseGemm(mkDesc(1024, 5120, 128), 16, 1024, false, true, 72, cap);
    try std.testing.expectEqual(@as(u32, 16), p_kv_unrot.bm);
    try std.testing.expectEqual(@as(u32, 128), p_kv_unrot.bn);
    try std.testing.expectEqual(@as(u32, 1), p_kv_unrot.gx);
    try std.testing.expectEqual(@as(u32, 8), p_kv_unrot.gy);
    try std.testing.expectEqual(@as(u32, 128), p_kv_unrot.nt);
    try std.testing.expectEqual(@as(u32, 8), p_kv_unrot.split_k);
    try std.testing.expectEqual(@as(usize, 8 * 16 * 1024 * 4), p_kv_unrot.partial_bytes);
    try std.testing.expect(p_kv_unrot.fuse_splitk_unrot);
    try std.testing.expect(!p_kv_unrot.fuse_bm64_bn128_unrot);
    try std.testing.expectEqual(Runner.Fitq2DenseReduceRoute.splitk_reduce_unrot, p_kv_unrot.reduceRoute());

    // 2) Dual-SwiGLU path (skip_unrot=true) -> plain splitk_reduce (never unrotates!).
    const p_skip = Runner.planFitq2DenseGemm(mkDesc(1024, 5120, 128), 16, 2048, true, true, 72, cap);
    try std.testing.expectEqual(@as(u32, 8), p_skip.split_k);
    try std.testing.expect(!p_skip.fuse_splitk_unrot);
    try std.testing.expectEqual(Runner.Fitq2DenseReduceRoute.splitk_reduce, p_skip.reduceRoute());

    // 3) rot_out=1 or unaligned out_stride or unaligned r_total -> plain splitk_reduce.
    const p_norot = Runner.planFitq2DenseGemm(mkDesc(1024, 5120, 1), 16, 1024, false, true, 72, cap);
    try std.testing.expectEqual(Runner.Fitq2DenseReduceRoute.splitk_reduce, p_norot.reduceRoute());
    const p_unaligned_stride = Runner.planFitq2DenseGemm(mkDesc(1024, 5120, 128), 16, 1026, false, true, 72, cap);
    try std.testing.expectEqual(Runner.Fitq2DenseReduceRoute.splitk_reduce, p_unaligned_stride.reduceRoute());
    const p_unaligned_r = Runner.planFitq2DenseGemm(mkDesc(1088, 5120, 128), 16, 1088, false, true, 72, cap);
    try std.testing.expectEqual(Runner.Fitq2DenseReduceRoute.splitk_reduce, p_unaligned_r.reduceRoute());

    // 4) bm32 split_k (m=24, r=1024 -> 16 CTAs < 72 CUs, target 144 -> sk=8, bn=64).
    const p_bm32 = Runner.planFitq2DenseGemm(mkDesc(1024, 5120, 128), 24, 1024, false, true, 72, cap);
    try std.testing.expectEqual(@as(u32, 32), p_bm32.bm);
    try std.testing.expectEqual(@as(u32, 64), p_bm32.bn);
    try std.testing.expectEqual(@as(u32, 16), p_bm32.gy);
    try std.testing.expectEqual(@as(u32, 8), p_bm32.split_k);
    try std.testing.expectEqual(Runner.Fitq2DenseReduceRoute.splitk_reduce_unrot, p_bm32.reduceRoute());

    // 5) bm64_bn128 split_k (m=64, r=1024, k=5120 -> 8 CTAs < 72 CUs -> sk=8, nt=256).
    const p_bm64_sk = Runner.planFitq2DenseGemm(mkDesc(1024, 5120, 128), 64, 1024, false, true, 72, cap);
    try std.testing.expectEqual(@as(u32, 64), p_bm64_sk.bm);
    try std.testing.expectEqual(@as(u32, 128), p_bm64_sk.bn);
    try std.testing.expectEqual(@as(u32, 256), p_bm64_sk.nt);
    try std.testing.expect(p_bm64_sk.use_bn128);
    try std.testing.expectEqual(@as(u32, 8), p_bm64_sk.split_k);
    try std.testing.expect(p_bm64_sk.fuse_splitk_unrot);
    try std.testing.expect(!p_bm64_sk.fuse_bm64_bn128_unrot);
    try std.testing.expectEqual(Runner.Fitq2DenseReduceRoute.splitk_reduce_unrot, p_bm64_sk.reduceRoute());

    // 6) Large bm64_bn128 without split_k -> inline HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT fusion.
    const p_bm64_inline = Runner.planFitq2DenseGemm(mkDesc(10240, 5120, 128), 128, 10240, false, true, 72, cap);
    try std.testing.expectEqual(@as(u32, 1), p_bm64_inline.split_k);
    try std.testing.expectEqual(@as(usize, 0), p_bm64_inline.partial_bytes);
    try std.testing.expect(p_bm64_inline.fuse_bm64_bn128_unrot);
    try std.testing.expect(!p_bm64_inline.fuse_splitk_unrot);
    try std.testing.expectEqual(Runner.Fitq2DenseReduceRoute.none, p_bm64_inline.reduceRoute());

    // 7) Verify Glimmer's default dense_partial (16 MiB) accommodates V5_SPLITK_MAX_ELEMS * sizeof(f32).
    try std.testing.expect(hi2_v5.V5_SPLITK_MAX_ELEMS * @sizeOf(f32) <= 16 * 1024 * 1024);
}

test "Runner resolveKvO1ModeForStep gates off aux capture and disallowed speculative passes" {
    try std.testing.expectEqual(kv_o1_mod.KvO1Mode.off, Runner.resolveKvO1ModeForStep(.active_fuse, false, false));
    try std.testing.expectEqual(kv_o1_mod.KvO1Mode.off, Runner.resolveKvO1ModeForStep(.active_fuse, true, true));
    try std.testing.expectEqual(kv_o1_mod.KvO1Mode.off, Runner.resolveKvO1ModeForStep(.off, true, false));
    try std.testing.expectEqual(kv_o1_mod.KvO1Mode.shadow_observe, Runner.resolveKvO1ModeForStep(.shadow_observe, true, false));
    try std.testing.expectEqual(kv_o1_mod.KvO1Mode.active_fuse, Runner.resolveKvO1ModeForStep(.active_fuse, true, false));
}

test "glimmer KirKvO1 keeps compact Tier-0 positions for aux captures and floors pager pool to SWA ring" {
    // Regression for PRRT_kwDOWFp85c7JG9r4: active_fuse keeps compact Tier-0 addressing
    // regardless of whether capture_aux_vas is populated (e.g. DFlash verify after escalation).
    try std.testing.expect(Runner.shouldUseTier0Pos(.active_fuse));
    try std.testing.expect(!Runner.shouldUseTier0Pos(.shadow_observe));
    try std.testing.expect(!Runner.shouldUseTier0Pos(.off));
    try std.testing.expectEqual(kv_o1_mod.KvO1Mode.off, Runner.resolveKvO1ModeForStep(.active_fuse, true, true));

    // Split per-layer KvPager pool sizing eliminates the 3.2x global over-allocation:
    // --kv-o1-budget 256 with max_active_seqs=1 and chunk=512 keeps global_blocks compact (50)
    // while SWA-2048 (+512 margin) still gets its full 160 ring blocks/seq independently.
    const mc = model_config.defaultsForArch(.muse_glimmer);
    var specs_buf: [128]kv_pager.KvLayerSpec = undefined;
    const specs = types.buildKvLayerSpecs(&mc, &specs_buf);
    const ko_256 = kv_o1_mod.KvO1EngineOptions.fromBudget(.active_fuse, 256);
    const kv_est = types.estimateKvBytesWithO1(&mc, .int8_per32, 262_144, 1, ko_256, 512);
    try std.testing.expectEqual(@as(u32, 50), kv_est.per_seq_global_blocks);
    try std.testing.expectEqual(@as(u32, 50), kv_est.global_blocks);
    const br_256 = types.estimateVramBreakdown(&mc, 0, true, 0, .{
        .max_seq_len = 262_144,
        .max_chunk = 512,
        .max_active_seqs = 1,
        .kv_mode = .int8_per32,
        .kv_o1 = ko_256,
    });
    try std.testing.expectEqual(@as(u32, 50), br_256.kv_global_blocks);
    try std.testing.expectEqual(kv_est.global_bytes, br_256.kv_global_bytes);
    try std.testing.expectEqual(@as(u32, 160), Runner.resolvePagerPoolBlocks(specs, 1, 0));
    try std.testing.expectEqual(@as(u32, 320), Runner.resolvePagerPoolBlocks(specs, 2, 0));
    // Larger Tier-0 pools are not shrunk.
    try std.testing.expectEqual(@as(u32, 400), Runner.resolvePagerPoolBlocks(specs, 1, 400));

    // Shared VramBudgetArbiter enforces the hard KFD safety watermark for Glimmer.
    const arb_ok = try Runner.validateGlimmerVramBudget(
        32 * 1024 * 1024 * 1024,
        1024 * 1024 * 1024,
        24 * 1024 * 1024 * 1024,
        br_256.kv_global_bytes + br_256.kv_swa_bytes,
        4 * 1024 * 1024,
        br_256.scratch_bytes,
        0,
    );
    try std.testing.expect(arb_ok.invariantHolds());
    try std.testing.expectError(
        error.VramWatermarkExceeded,
        Runner.validateGlimmerVramBudget(
            16 * 1024 * 1024 * 1024,
            1024 * 1024 * 1024,
            15 * 1024 * 1024 * 1024,
            br_256.kv_global_bytes + br_256.kv_swa_bytes,
            4 * 1024 * 1024,
            br_256.scratch_bytes,
            0,
        ),
    );

    // Regression for PRRT_kwDOWFp85c7JOLYA: auxiliary DFlash2 + steer arenas are
    // granted into `.workspace` so startup fails closed near the KFD safety reserve.
    const df2_sz: u64 = 512 * 1024 * 1024;
    const aux_none = Runner.estimateAuxiliaryVramBytes(&mc, .{ .max_chunk = 512 });
    try std.testing.expectEqual(@as(u64, 0), aux_none);
    const aux_both = Runner.estimateAuxiliaryVramBytes(&mc, .{
        .max_chunk = 512,
        .steer_file = "steer.gguf",
        .dflash2_model_spec = "dflash2.hix2",
        .dflash2_vram_bytes = df2_sz,
    });
    const expected_sum = std.mem.alignForward(u64, @as(u64, 512) * mc.hidden_size * 4 + 4096, 4096);
    const expected_steer = glp_runtime.estimateMaxDeviceVramBytes(mc.num_hidden_layers, mc.hidden_size, 1);
    try std.testing.expectEqual(expected_sum + expected_steer + df2_sz, aux_both);
    const base_used = 24 * 1024 * 1024 * 1024 + br_256.kv_global_bytes + br_256.kv_swa_bytes + 4 * 1024 * 1024 + br_256.scratch_bytes;
    const reserve: u64 = 1024 * 1024 * 1024;
    // Fits without aux arenas, fails closed when aux arenas push past the reserve.
    _ = try Runner.validateGlimmerVramBudget(
        base_used + reserve + 1024,
        reserve,
        24 * 1024 * 1024 * 1024,
        br_256.kv_global_bytes + br_256.kv_swa_bytes,
        4 * 1024 * 1024,
        br_256.scratch_bytes,
        0,
    );
    try std.testing.expectError(
        error.VramWatermarkExceeded,
        Runner.validateGlimmerVramBudget(
            base_used + reserve + 1024,
            reserve,
            24 * 1024 * 1024 * 1024,
            br_256.kv_global_bytes + br_256.kv_swa_bytes,
            4 * 1024 * 1024,
            br_256.scratch_bytes,
            aux_both,
        ),
    );
    const arb_aux = try Runner.validateGlimmerVramBudget(
        base_used + reserve + aux_both,
        reserve,
        24 * 1024 * 1024 * 1024,
        br_256.kv_global_bytes + br_256.kv_swa_bytes,
        4 * 1024 * 1024,
        br_256.scratch_bytes,
        aux_both,
    );
    try std.testing.expectEqual(aux_both, arb_aux.classBytes(.workspace));
}

test "glimmer KirKvO1 multi-chunk prefill pins rare needle block over repeated filler" {
    const alloc = std.testing.allocator;
    const opts = kv_o1_mod.KvO1EngineOptions.fromBudget(.active_fuse, 256); // 16 blocks: sink=4, pinned=4, window=8
    var t0 = try kv_o1_mod.KvO1Tier0Tracker.init(alloc, opts.tier0BlockSplit(), 4);
    defer t0.deinit();

    const filler_period: u32 = 32;
    const total_chunks: usize = 12; // 12 * 64 = 768 tokens (48 blocks > 16 Tier-0 blocks)
    const chunk_len: usize = 64;
    const needle_chunk: usize = 5;
    const needle_pos: u64 = needle_chunk * chunk_len + 16; // middle block of chunk 5 (no logits)
    var chunk_buf: [chunk_len]u32 = undefined;

    for (0..total_chunks) |ci| {
        for (0..chunk_len) |ti| {
            const pos = ci * chunk_len + ti;
            if (ci == needle_chunk and ti >= 16 and ti < 32) {
                chunk_buf[ti] = @intCast(50_000 + ti); // rare unique needle tokens
            } else {
                chunk_buf[ti] = @intCast(100 + (pos % filler_period));
            }
        }
        // Only the final chunk receives logit salience (0.0 on all earlier chunks).
        const last_sal: f32 = if (ci + 1 == total_chunks) 0.5 else 0.0;
        t0.advanceChunkWithPromptSalience(@intCast(ci * chunk_len), &chunk_buf, last_sal);
        while (t0.planEviction(1.5)) |plan| {
            try std.testing.expect(!plan.salient_evicted);
            t0.commitEviction(plan);
        }
    }
    try std.testing.expect(t0.containsTokenPos(0));
    try std.testing.expect(t0.containsTokenPos(needle_pos));
    try std.testing.expect(t0.containsTokenPos(total_chunks * chunk_len - 1));
    try std.testing.expect(t0.verifyHeapInvariant());
}

fn metalTestDetF32(seed: u64, idx: usize, amp: f32) f32 {
    var x = seed ^ (@as(u64, idx) *% 0x9e3779b97f4a7c15);
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;
    const u: f32 = @floatFromInt(x & 0xFFFF);
    return ((u / 32767.5) - 1.0) * amp;
}

fn metalTestF32ToH(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn metalTestHToF64(b: u16) f64 {
    return @floatCast(@as(f16, @bitCast(b)));
}

fn metalTestLaunch(
    dev: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    kd: hal.KernelDesc,
    grid: [3]u32,
    block: [3]u32,
    args: anytype,
) !void {
    try dev.submitKernel(q, kd, grid, block, 0, std.mem.asBytes(&args), sig);
    try dev.waitSignal(q, sig, 10_000_000_000);
}

test "Metal GPU parity: Glimmer ops, HI2 v7 (cid 40/41/43), and FITQ 2.0" {
    const builtin = @import("builtin");
    const build_options = @import("build_options");
    if (comptime !(builtin.os.tag == .macos and build_options.build_metal)) return error.SkipZigTest;

    const io = std.testing.io;
    const metallib_dir = "zig-out/metallib";
    std.Io.Dir.cwd().access(io, metallib_dir ++ "/glimmer_ops.metallib", .{}) catch return error.SkipZigTest;

    const a = std.testing.allocator;
    const metal_hal = @import("../../hal/metal_hal.zig");
    const hi2_v7 = @import("../../quant/hi2_v7.zig");
    const mctx = try metal_hal.MetalHal.create(a);
    const dev = mctx.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    // Fail-closed guards for unsupported Metal modules
    try std.testing.expectError(
        error.UnsupportedFormatOnMetal,
        types.loadKernelsFull(a, io, dev, 0, metallib_dir, true, false, false, false, false, false, false),
    );
    try std.testing.expectError(
        error.UnsupportedFormatOnMetal,
        types.loadKernelsFull(a, io, dev, 0, metallib_dir, false, false, false, true, false, false, false),
    );
    // Load full Glimmer + FITQ 2.0 + HI2 v7 + DFlash-2 + SoloSpec Metal kernel suite
    const k = try types.loadKernelsFull(a, io, dev, 0, metallib_dir, false, true, true, false, true, true, false);
    try std.testing.expect(k.is_metal);
    try std.testing.expect(k.fitq2.loaded);
    try std.testing.expect(k.fitq2.has_v4_split);
    try std.testing.expect(k.hi2_v7 != null);
    try std.testing.expect(k.hi2_v7.?.is_metal);
    try std.testing.expect(k.dflash2.loaded);
    try std.testing.expect(k.solospec.loaded);
    try std.testing.expect(k.hi2_v7.?.unrot_out_128 != null);
    try std.testing.expect(k.hi2_v7.?.f32_to_f16 != null);
    try std.testing.expect(k.qk_prep_onepass != null);
    try std.testing.expect(k.attn_split_masked_f16 != null);
    try std.testing.expect(k.attn_split_masked_i8 != null);

    var arena = try Arena.init(dev, 0, 64 * 1024 * 1024, .device_cached);
    defer arena.deinit(dev);

    // --- 1. Glimmer RMSNorm & PostAdd+RMSNorm ---
    {
        const M: u32 = 4;
        const H: u32 = 256;
        const x_h = try a.alloc(u16, M * H);
        defer a.free(x_h);
        const r_h = try a.alloc(u16, M * H);
        defer a.free(r_h);
        const wp_h = try a.alloc(f32, H);
        defer a.free(wp_h);
        const wn_h = try a.alloc(f32, H);
        defer a.free(wn_h);
        for (0..M * H) |i| {
            x_h[i] = metalTestF32ToH(metalTestDetF32(0x111, i, 2.0));
            r_h[i] = metalTestF32ToH(metalTestDetF32(0x222, i, 1.5));
        }
        for (0..H) |i| {
            wp_h[i] = 1.0 + metalTestDetF32(0x333, i, 0.25);
            wn_h[i] = 1.0 + metalTestDetF32(0x444, i, 0.25);
        }
        const x_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(x_h), 256);
        const r_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(r_h), 256);
        const wp_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(wp_h), 256);
        const wn_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(wn_h), 256);
        const out_sl = try arena.alloc(M * H * 2, 256);

        try metalTestLaunch(dev, q, &sig, k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerRmsNormArgs{
            .x_va = x_sl.va,
            .w_va = wp_sl.va,
            .resid_va = 0,
            .out_va = out_sl.va,
            .m_tokens = M,
            .hidden = H,
            .eps = 1.0e-5,
            .pad = 0,
        });
        const got_rn = try a.alloc(u16, M * H);
        defer a.free(got_rn);
        try dev.copyD2H(std.mem.sliceAsBytes(got_rn), arena.buf, out_sl.offset);
        const ref_rn = try a.alloc(f64, M * H);
        defer a.free(ref_rn);
        for (0..M) |m| {
            var sq: f64 = 0.0;
            for (0..H) |d| {
                const v = metalTestHToF64(x_h[m * H + d]);
                sq += v * v;
            }
            const inv = 1.0 / @sqrt(sq / @as(f64, H) + 1.0e-5);
            for (0..H) |d| ref_rn[m * H + d] = metalTestHToF64(x_h[m * H + d]) * inv * @as(f64, wp_h[d]);
        }
        try std.testing.expect(!util.common.compareF16VsF64(got_rn, ref_rn).exceedsRel(3.0e-3));

        // PostAdd + RMSNorm
        try metalTestLaunch(dev, q, &sig, k.post_add_rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerPostAddRmsNormArgs{
            .x_va = x_sl.va,
            .w_post_va = wp_sl.va,
            .resid_va = r_sl.va,
            .w_next_va = wn_sl.va,
            .out_next_va = out_sl.va,
            .m_tokens = M,
            .hidden = H,
            .eps_post = 1.0e-8,
            .eps_next = 1.0e-5,
        });
        const got_rnew = try a.alloc(u16, M * H);
        defer a.free(got_rnew);
        try dev.copyD2H(std.mem.sliceAsBytes(got_rnew), arena.buf, r_sl.offset);
        try dev.copyD2H(std.mem.sliceAsBytes(got_rn), arena.buf, out_sl.offset);
        const ref_rnew = try a.alloc(f64, M * H);
        defer a.free(ref_rnew);
        for (0..M) |m| {
            var sq1: f64 = 0.0;
            for (0..H) |d| {
                const v = metalTestHToF64(x_h[m * H + d]);
                sq1 += v * v;
            }
            const inv1 = 1.0 / @sqrt(sq1 / @as(f64, H) + 1.0e-8);
            var sq2: f64 = 0.0;
            for (0..H) |d| {
                const y = metalTestHToF64(x_h[m * H + d]) * inv1 * @as(f64, wp_h[d]) + metalTestHToF64(r_h[m * H + d]);
                const yh: f64 = @floatCast(@as(f16, @floatCast(y)));
                ref_rnew[m * H + d] = yh;
                sq2 += yh * yh;
            }
            const inv2 = 1.0 / @sqrt(sq2 / @as(f64, H) + 1.0e-5);
            for (0..H) |d| ref_rn[m * H + d] = ref_rnew[m * H + d] * inv2 * @as(f64, wn_h[d]);
        }
        try std.testing.expect(!util.common.compareF16VsF64(got_rnew, ref_rnew).exceedsRel(3.0e-3));
        try std.testing.expect(!util.common.compareF16VsF64(got_rn, ref_rn).exceedsRel(3.0e-3));

        // SwiGLU + Embed Gather + Logit Scale/Softcap + PackAux
        const sg_out = try arena.alloc(M * H * 2, 256);
        try metalTestLaunch(dev, q, &sig, k.swiglu, .{ (M * H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerSwigluArgs{
            .gate_va = x_sl.va,
            .up_va = r_sl.va,
            .out_va = sg_out.va,
            .n = M * H,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(got_rn), arena.buf, sg_out.offset);
        for (0..M * H) |i| {
            const gv = metalTestHToF64(x_h[i]);
            const uv = metalTestHToF64(got_rnew[i]);
            ref_rn[i] = (gv / (1.0 + @exp(-gv))) * uv;
        }
        try std.testing.expect(!util.common.compareF16VsF64(got_rn, ref_rn).exceedsRel(3.0e-3));

        const ids = [_]u32{ 3, 0, 2, 1 };
        const ids_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&ids), 256);
        try metalTestLaunch(dev, q, &sig, k.embed_gather_f16, .{ M, H / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerEmbedGatherArgs{
            .emb_va = x_sl.va,
            .ids_va = ids_sl.va,
            .out_va = sg_out.va,
            .vocab_size = M,
            .hidden = H,
            .m_tokens = M,
            .pad = 0,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(got_rn), arena.buf, sg_out.offset);
        for (0..M) |m| {
            try std.testing.expectEqualSlices(u16, x_h[ids[m] * H ..][0..H], got_rn[m * H ..][0..H]);
        }

        const raw_l = try a.alloc(f32, 256);
        defer a.free(raw_l);
        const ref_l = try a.alloc(f64, 256);
        defer a.free(ref_l);
        const mult: f32 = 0.19611613513818404;
        const cap: f32 = 20.0;
        for (0..256) |i| {
            raw_l[i] = metalTestDetF32(0x888, i, 250.0);
            ref_l[i] = std.math.tanh(@as(f64, raw_l[i]) * @as(f64, mult) / @as(f64, cap)) * @as(f64, cap);
        }
        const l_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(raw_l), 256);
        try metalTestLaunch(dev, q, &sig, k.logit_scale_softcap, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerLogitScaleSoftcapArgs{
            .logits_va = l_sl.va,
            .n_elems = 256,
            .output_multiplier = mult,
            .softcap = cap,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(raw_l), arena.buf, l_sl.offset);
        try std.testing.expect(!util.common.compareF32VsF64(raw_l, ref_l).exceedsRel(1.0e-5));

        const aux_dst = try arena.alloc(M * 2 * H * 2, 256);
        var pack_args = abi.Hix2GlimmerPackAuxArgs{
            .src_vas = @splat(0),
            .dst_va = aux_dst.va,
            .count = M,
            .num_aux = 2,
            .hidden = H,
            .pad = 0,
        };
        pack_args.src_vas[0] = x_sl.va;
        pack_args.src_vas[1] = r_sl.va;
        try metalTestLaunch(dev, q, &sig, k.pack_aux_f16, .{ M, 2, 1 }, .{ 256, 1, 1 }, pack_args);
        const aux_got = try a.alloc(u16, M * 2 * H);
        defer a.free(aux_got);
        try dev.copyD2H(std.mem.sliceAsBytes(aux_got), arena.buf, aux_dst.offset);
        for (0..M) |m| {
            try std.testing.expectEqualSlices(u16, x_h[m * H ..][0..H], aux_got[(m * 2 + 0) * H ..][0..H]);
            try std.testing.expectEqualSlices(u16, got_rnew[m * H ..][0..H], aux_got[(m * 2 + 1) * H ..][0..H]);
        }

        // Fused RMSNorm+Quant, PostAdd+RMSNorm+Quant, SwiGLU+Quant smoke checks
        const qi8 = try arena.alloc(M * H, 256);
        const qsc = try arena.alloc(M * 4, 256);
        const qgs = try arena.alloc(M * (H / 256) * 4, 256);
        try metalTestLaunch(dev, q, &sig, k.rmsnorm_quant_fq4, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerRmsNormQuantArgs{
            .x_va = x_sl.va,
            .w_va = wp_sl.va,
            .out_i8_va = qi8.va,
            .out_sc_va = qsc.va,
            .out_gsum_va = qgs.va,
            .m_tokens = M,
            .hidden = H,
            .eps = 1.0e-5,
            .pad = 0,
        });
        var sc_got: [M]f32 = undefined;
        try dev.copyD2H(std.mem.sliceAsBytes(&sc_got), arena.buf, qsc.offset);
        for (sc_got) |s| try std.testing.expect(s > 0.0 and std.math.isFinite(s));

        try metalTestLaunch(dev, q, &sig, k.post_add_rmsnorm_quant_fq4, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerPostAddRmsNormQuantArgs{
            .x_va = x_sl.va,
            .w_post_va = wp_sl.va,
            .resid_va = sg_out.va,
            .w_next_va = wn_sl.va,
            .out_i8_va = qi8.va,
            .out_sc_va = qsc.va,
            .out_gsum_va = qgs.va,
            .m_tokens = M,
            .hidden = H,
            .eps_post = 1.0e-8,
            .eps_next = 1.0e-5,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(&sc_got), arena.buf, qsc.offset);
        for (sc_got) |s| try std.testing.expect(s > 0.0 and std.math.isFinite(s));

        try metalTestLaunch(dev, q, &sig, k.swiglu_quant_fq4, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2GlimmerSwigluQuantArgs{
            .gate_va = x_sl.va,
            .up_va = r_sl.va,
            .out_i8_va = qi8.va,
            .out_sc_va = qsc.va,
            .out_gsum_va = qgs.va,
            .m_tokens = M,
            .hidden = H,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(&sc_got), arena.buf, qsc.offset);
        for (sc_got) |s| try std.testing.expect(s > 0.0 and std.math.isFinite(s));
    }

    // --- 2. Glimmer QK-Prep (RoPE + q_scale + paged KV FP16 & INT8_PER32) + Split-K + Tiled Attention ---
    {
        const Q_H: u32 = 32;
        const KV_H: u32 = 2;
        const HD: u32 = 128;
        const G: u32 = Q_H / KV_H;
        const PAGE: u32 = 16;
        const M: u32 = 24;
        const n_blks: u32 = (M + PAGE - 1) / PAGE;
        const kv_recs: usize = KV_H * PAGE;

        const q_raw_h = try a.alloc(u16, M * Q_H * HD);
        defer a.free(q_raw_h);
        const k_raw_h = try a.alloc(u16, M * KV_H * HD);
        defer a.free(k_raw_h);
        const v_raw_h = try a.alloc(u16, M * KV_H * HD);
        defer a.free(v_raw_h);
        const gate_h = try a.alloc(u16, M * Q_H * HD);
        defer a.free(gate_h);
        const bt_h = try a.alloc(i32, n_blks);
        defer a.free(bt_h);
        for (0..n_blks) |bi| bt_h[bi] = @intCast(n_blks - 1 - bi); // reversed block table
        for (0..q_raw_h.len) |i| q_raw_h[i] = metalTestF32ToH(metalTestDetF32(0x501, i, 0.8));
        for (0..k_raw_h.len) |i| k_raw_h[i] = metalTestF32ToH(metalTestDetF32(0x502, i, 0.8));
        for (0..v_raw_h.len) |i| v_raw_h[i] = metalTestF32ToH(metalTestDetF32(0x503, i, 0.8));
        for (0..gate_h.len) |i| gate_h[i] = metalTestF32ToH(metalTestDetF32(0x504, i, 1.5));

        const q_in_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(q_raw_h), 256);
        const k_in_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(k_raw_h), 256);
        const v_in_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(v_raw_h), 256);
        const gate_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(gate_h), 256);
        const bt_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(bt_h), 256);
        const q_prep_sl = try arena.alloc(M * Q_H * HD * 2, 256);
        const kv_f16_sl = try arena.alloc(n_blks * 2 * kv_recs * HD * 2, 256);
        const kv_i8_sl = try arena.alloc(n_blks * 2 * kv_recs * 144, 256);
        const out_sl = try arena.alloc(M * Q_H * HD * 2, 256);
        const part_sl = try arena.alloc(4 * Q_H * M * (HD + 2) * 4, 256);

        // QK-prep into FP16 paged KV pool
        try metalTestLaunch(dev, q, &sig, k.qk_prep, .{ M, Q_H + KV_H, 1 }, .{ 64, 1, 1 }, abi.Hix2GlimmerQkPrepArgs{
            .q_va = q_in_sl.va,
            .k_va = k_in_sl.va,
            .v_va = v_in_sl.va,
            .q_norm_w_va = 0,
            .k_norm_w_va = 0,
            .q_out_va = q_prep_sl.va,
            .kv_pool_va = kv_f16_sl.va,
            .block_table_va = bt_sl.va,
            .batch_bt_va = 0,
            .batch_pos_va = 0,
            .m_tokens = M,
            .pos_start = 0,
            .num_q_heads = Q_H,
            .num_kv_heads = KV_H,
            .head_dim = HD,
            .window_size = 2048,
            .block_size = PAGE,
            .kv_mode = 0,
            .rope_theta = 500_000.0,
            .eps = 1.0e-5,
            .q_scale = 3.87,
            .kv_ring_slots = 0,
        });
        // QK-prep into INT8_PER32 paged KV pool
        try metalTestLaunch(dev, q, &sig, k.qk_prep, .{ M, Q_H + KV_H, 1 }, .{ 64, 1, 1 }, abi.Hix2GlimmerQkPrepArgs{
            .q_va = q_in_sl.va,
            .k_va = k_in_sl.va,
            .v_va = v_in_sl.va,
            .q_norm_w_va = 0,
            .k_norm_w_va = 0,
            .q_out_va = q_prep_sl.va,
            .kv_pool_va = kv_i8_sl.va,
            .block_table_va = bt_sl.va,
            .batch_bt_va = 0,
            .batch_pos_va = 0,
            .m_tokens = M,
            .pos_start = 0,
            .num_q_heads = Q_H,
            .num_kv_heads = KV_H,
            .head_dim = HD,
            .window_size = 2048,
            .block_size = PAGE,
            .kv_mode = 1,
            .rope_theta = 500_000.0,
            .eps = 1.0e-5,
            .q_scale = 3.87,
            .kv_ring_slots = 0,
        });

        const q_prep_h = try a.alloc(u16, M * Q_H * HD);
        defer a.free(q_prep_h);
        const kv_f16_h = try a.alloc(u16, n_blks * 2 * kv_recs * HD);
        defer a.free(kv_f16_h);
        const kv_i8_h = try a.alloc(u8, n_blks * 2 * kv_recs * 144);
        defer a.free(kv_i8_h);
        try dev.copyD2H(std.mem.sliceAsBytes(q_prep_h), arena.buf, q_prep_sl.offset);
        try dev.copyD2H(std.mem.sliceAsBytes(kv_f16_h), arena.buf, kv_f16_sl.offset);
        try dev.copyD2H(std.mem.sliceAsBytes(kv_i8_h), arena.buf, kv_i8_sl.offset);

        // Verify QK-prep NeoX RoPE & V store on token 1
        var ref_q1: [HD]f64 = undefined;
        {
            var sq: f64 = 0.0;
            for (0..HD) |d| {
                const v = metalTestHToF64(q_raw_h[Q_H * HD + d]);
                sq += v * v;
            }
            const inv = 1.0 / @sqrt(sq / @as(f64, HD) + 1.0e-5);
            for (0..64) |tid| {
                const r0 = metalTestHToF64(q_raw_h[Q_H * HD + tid]) * inv * 3.87;
                const r1 = metalTestHToF64(q_raw_h[Q_H * HD + tid + 64]) * inv * 3.87;
                const freq = std.math.pow(f64, 500_000.0, -2.0 * @as(f64, @floatFromInt(tid)) / 128.0);
                ref_q1[tid] = r0 * @cos(freq) - r1 * @sin(freq);
                ref_q1[tid + 64] = r1 * @cos(freq) + r0 * @sin(freq);
            }
        }
        try std.testing.expect(!util.common.compareF16VsF64(q_prep_h[Q_H * HD ..][0..HD], &ref_q1).exceedsRel(3.0e-3));

        // Build exact FP64 reference attention for FP16 KV pool
        const ref_attn = try a.alloc(f64, M * Q_H * HD);
        defer a.free(ref_attn);
        const scores = try a.alloc(f64, M);
        defer a.free(scores);
        const inv_sd = 1.0 / @sqrt(@as(f64, HD));
        for (0..M) |t| {
            for (0..Q_H) |h| {
                const kvh = h / G;
                var mx: f64 = -std.math.inf(f64);
                for (0..t + 1) |kp| {
                    const blk: usize = @intCast(bt_h[kp / PAGE]);
                    const sl = kp % PAGE;
                    var dot: f64 = 0.0;
                    for (0..HD) |d| dot += metalTestHToF64(q_prep_h[(t * Q_H + h) * HD + d]) * metalTestHToF64(kv_f16_h[(blk * 2 * kv_recs + kvh * PAGE + sl) * HD + d]);
                    scores[kp] = dot * inv_sd;
                    if (scores[kp] > mx) mx = scores[kp];
                }
                var ls: f64 = 0.0;
                for (0..t + 1) |kp| {
                    scores[kp] = @exp(scores[kp] - mx);
                    ls += scores[kp];
                }
                for (0..HD) |d| {
                    var acc: f64 = 0.0;
                    for (0..t + 1) |kp| {
                        const blk: usize = @intCast(bt_h[kp / PAGE]);
                        const sl = kp % PAGE;
                        acc += scores[kp] * metalTestHToF64(kv_f16_h[(blk * 2 * kv_recs + kv_recs + kvh * PAGE + sl) * HD + d]);
                    }
                    const sig_g = 1.0 / (1.0 + @exp(-metalTestHToF64(gate_h[(t * Q_H + h) * HD + d])));
                    ref_attn[(t * Q_H + h) * HD + d] = (acc / ls) * sig_g;
                }
            }
        }

        // Check FP16 split-K + combine, tiled, tiled_split, tiled_bq8
        const got_attn = try a.alloc(u16, M * Q_H * HD);
        defer a.free(got_attn);
        const attn_args = abi.Hix2GlimmerAttnArgs{
            .q_va = q_prep_sl.va,
            .kv_pool_va = kv_f16_sl.va,
            .gate_va = gate_sl.va,
            .out_va = out_sl.va,
            .block_table_va = bt_sl.va,
            .partial_va = part_sl.va,
            .batch_bt_va = 0,
            .batch_pos_va = 0,
            .page_size = PAGE,
            .start_pos = 0,
            .n_q = Q_H,
            .n_kv = KV_H,
            .head_dim = HD,
            .window = 2048,
            .m_tokens = M,
            .n_splits = 4,
            .kv_mode = 0,
            .kv_ring_slots = 0,
        };
        try metalTestLaunch(dev, q, &sig, k.attn_split_f16, .{ 4, KV_H, M }, .{ 256, 1, 1 }, attn_args);
        try metalTestLaunch(dev, q, &sig, k.attn_combine, .{ M, Q_H, 1 }, .{ 32, 1, 1 }, attn_args);
        try dev.copyD2H(std.mem.sliceAsBytes(got_attn), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF16VsF64(got_attn, ref_attn).exceedsRel(5.0e-3));

        const bq = 64 / G;
        try metalTestLaunch(dev, q, &sig, k.attn_tiled_nowmma_f16, .{ (M + bq - 1) / bq, KV_H, 1 }, .{ 256, 1, 1 }, attn_args);
        try dev.copyD2H(std.mem.sliceAsBytes(got_attn), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF16VsF64(got_attn, ref_attn).exceedsRel(5.0e-3));

        try metalTestLaunch(dev, q, &sig, k.attn_tiled_split_nowmma_f16, .{ (M + bq - 1) / bq, KV_H, 4 }, .{ 256, 1, 1 }, attn_args);
        try metalTestLaunch(dev, q, &sig, k.attn_combine, .{ M, Q_H, 1 }, .{ 32, 1, 1 }, attn_args);
        try dev.copyD2H(std.mem.sliceAsBytes(got_attn), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF16VsF64(got_attn, ref_attn).exceedsRel(5.0e-3));

        const bq8 = 128 / G;
        try metalTestLaunch(dev, q, &sig, k.attn_tiled_bq8_f16, .{ (M + bq8 - 1) / bq8, KV_H, 1 }, .{ 256, 1, 1 }, attn_args);
        try dev.copyD2H(std.mem.sliceAsBytes(got_attn), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF16VsF64(got_attn, ref_attn).exceedsRel(5.0e-3));

        // Masked one-pass attention with causal masks must match causal ref identically
        var masks_h: [24]u64 = undefined;
        for (0..M) |ti| masks_h[ti] = (@as(u64, 1) << @intCast(ti + 1)) - 1;
        const masks_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&masks_h), 256);
        try metalTestLaunch(dev, q, &sig, k.attn_split_masked_f16.?, .{ 4, KV_H, M }, .{ 256, 1, 1 }, abi.Hix2GlimmerAttnMaskedArgs{
            .base = attn_args,
            .intra_mask_va = masks_sl.va,
            .rope_pos_va = 0,
        });
        try metalTestLaunch(dev, q, &sig, k.attn_combine, .{ M, Q_H, 1 }, .{ 32, 1, 1 }, attn_args);
        try dev.copyD2H(std.mem.sliceAsBytes(got_attn), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF16VsF64(got_attn, ref_attn).exceedsRel(5.0e-3));

        // Check INT8_PER32 split-K & tiled attention against exact dequantized FP64 ref
        const kv_i8_deq = try a.alloc(f64, n_blks * 2 * kv_recs * HD);
        defer a.free(kv_i8_deq);
        @memset(kv_i8_deq, 0.0);
        for (0..n_blks * 2 * kv_recs) |ri| {
            for (0..4) |grp| {
                const meta = std.mem.readInt(u32, kv_i8_h[ri * 144 + 128 + grp * 4 ..][0..4], .little);
                const sc = metalTestHToF64(@intCast(meta & 0xFFFF));
                const zp = metalTestHToF64(@intCast(meta >> 16));
                for (0..32) |j| {
                    const qv: i8 = @bitCast(kv_i8_h[ri * 144 + grp * 32 + j]);
                    kv_i8_deq[ri * HD + grp * 32 + j] = @as(f64, @floatFromInt(qv)) * sc + zp;
                }
            }
        }
        for (0..M) |t| {
            for (0..Q_H) |h| {
                const kvh = h / G;
                var mx: f64 = -std.math.inf(f64);
                for (0..t + 1) |kp| {
                    const blk: usize = @intCast(bt_h[kp / PAGE]);
                    const sl = kp % PAGE;
                    var dot: f64 = 0.0;
                    for (0..HD) |d| dot += metalTestHToF64(q_prep_h[(t * Q_H + h) * HD + d]) * kv_i8_deq[(blk * 2 * kv_recs + kvh * PAGE + sl) * HD + d];
                    scores[kp] = dot * inv_sd;
                    if (scores[kp] > mx) mx = scores[kp];
                }
                var ls: f64 = 0.0;
                for (0..t + 1) |kp| {
                    scores[kp] = @exp(scores[kp] - mx);
                    ls += scores[kp];
                }
                for (0..HD) |d| {
                    var acc: f64 = 0.0;
                    for (0..t + 1) |kp| {
                        const blk: usize = @intCast(bt_h[kp / PAGE]);
                        const sl = kp % PAGE;
                        acc += scores[kp] * kv_i8_deq[(blk * 2 * kv_recs + kv_recs + kvh * PAGE + sl) * HD + d];
                    }
                    const sig_g = 1.0 / (1.0 + @exp(-metalTestHToF64(gate_h[(t * Q_H + h) * HD + d])));
                    ref_attn[(t * Q_H + h) * HD + d] = (acc / ls) * sig_g;
                }
            }
        }
        var i8_args = attn_args;
        i8_args.kv_pool_va = kv_i8_sl.va;
        i8_args.kv_mode = 1;
        try metalTestLaunch(dev, q, &sig, k.attn_split_i8, .{ 4, KV_H, M }, .{ 256, 1, 1 }, i8_args);
        try metalTestLaunch(dev, q, &sig, k.attn_combine, .{ M, Q_H, 1 }, .{ 32, 1, 1 }, i8_args);
        try dev.copyD2H(std.mem.sliceAsBytes(got_attn), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF16VsF64(got_attn, ref_attn).exceedsRel(5.0e-3));

        try metalTestLaunch(dev, q, &sig, k.attn_tiled_nowmma_i8, .{ (M + bq - 1) / bq, KV_H, 1 }, .{ 256, 1, 1 }, i8_args);
        try dev.copyD2H(std.mem.sliceAsBytes(got_attn), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF16VsF64(got_attn, ref_attn).exceedsRel(5.0e-3));

        try metalTestLaunch(dev, q, &sig, k.attn_tiled_split_nowmma_i8, .{ (M + bq - 1) / bq, KV_H, 4 }, .{ 256, 1, 1 }, i8_args);
        try metalTestLaunch(dev, q, &sig, k.attn_combine, .{ M, Q_H, 1 }, .{ 32, 1, 1 }, i8_args);
        try dev.copyD2H(std.mem.sliceAsBytes(got_attn), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF16VsF64(got_attn, ref_attn).exceedsRel(5.0e-3));
    }

    // --- 3. HI2 v7 (cid 40 w4nl_perm, cid 41 mxfp_e2m1_k2, cid 43 draft_u2) via hi2_v7_loader ---
    {
        const kv7 = k.hi2_v7.?;
        const M: u32 = 8;
        const R: u32 = 64;
        const K: u32 = 128;
        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const x_raw_f32 = try a.alloc(f32, M * K);
        defer a.free(x_raw_f32);
        for (0..M * K) |i| {
            x_h[i] = metalTestF32ToH(metalTestDetF32(0x701, i, 1.2));
            x_raw_f32[i] = @floatCast(@as(f16, @bitCast(x_h[i])));
        }
        const x_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(x_h), 256);
        const xi8_sl = try arena.alloc(M * K, 256);
        const xsc_sl = try arena.alloc(M * 4, 256);
        const out_sl = try arena.alloc(M * R * 4, 256);
        const scr_sl = try arena.alloc(M * R * 4, 256);

        try hi2_v7_loader.launchFwhtQuantI8(dev, q, kv7, x_sl.va, 0, xi8_sl.va, xsc_sl.va, M, K, 128, hi2_v7.SEED_COL, .{ .barrier = true });
        try dev.submitBarrier(q, &.{}, &sig);
        try dev.waitSignal(q, &sig, 10_000_000_000);
        const x_i8_h = try a.alloc(i8, M * K);
        defer a.free(x_i8_h);
        const x_sc_h = try a.alloc(f32, M);
        defer a.free(x_sc_h);
        try dev.copyD2H(std.mem.sliceAsBytes(x_i8_h), arena.buf, xi8_sl.offset);
        try dev.copyD2H(std.mem.sliceAsBytes(x_sc_h), arena.buf, xsc_sl.offset);

        const cids = [_]u8{
            hi2_v7.V7_W4NL_PERM_CODE_ID,
            hi2_v7.V7_MXFP_E2M1_K2_CODE_ID,
            hi2_v7.V7_DRAFT_U2_CODE_ID,
        };
        for (cids) |cid| {
            const spec = try hi2_v7.codeSpecV7(cid);
            const n_rt: usize = R / 16;
            const n_kt: usize = K / 16;
            const codes = try a.alloc(u32, n_rt * n_kt * spec.n_words);
            defer a.free(codes);
            var rng: u32 = 0x12345678 ^ @as(u32, cid);
            for (codes) |*w| {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                w.* = rng;
            }
            var rs: [R]f32 = undefined;
            var qm: [R]f32 = undefined;
            for (0..R) |r| {
                rs[r] = 0.02 + 0.001 * @as(f32, @floatFromInt(r));
                qm[r] = 0.9 + 0.01 * @as(f32, @floatFromInt(r % 13));
            }
            const exp_len: usize = if (cid == hi2_v7.V7_W4NL_PERM_CODE_ID) R * (K / 32) / 2 else 0;
            const exp_u4 = try a.alloc(u8, exp_len);
            defer a.free(exp_u4);
            for (exp_u4, 0..) |*e, i| e.* = @intCast((i & 3) | (((i + 1) & 3) << 4));
            const out_idx = [_]u16{ 1, 17, 63, 124 };
            var out_w: [R * 4]i8 = undefined;
            var out_sc: [R]u16 = undefined;
            for (0..R) |r| {
                out_sc[r] = metalTestF32ToH(0.05);
                for (0..4) |j| out_w[r * 4 + j] = @intCast(@as(i32, @intCast((r + j) % 7)) - 3);
            }
            var ds: [R]u16 = undefined;
            var dz: [R]u16 = undefined;
            for (0..R) |r| {
                ds[r] = metalTestF32ToH(0.125 + 0.005 * @as(f32, @floatFromInt(r % 9)));
                dz[r] = metalTestF32ToH(-0.2 + 0.01 * @as(f32, @floatFromInt(r % 7)));
            }
            const blob = try hi2_v7_loader.buildBlobBytes(a, .{
                .rows = R,
                .cols = K,
                .uniform_cid = cid,
                .is_soa = false,
                .blk_k = if (cid == hi2_v7.V7_W4NL_PERM_CODE_ID) 32 else 0,
                .codes = codes,
                .row_scale = &rs,
                .exp_u4 = exp_u4,
                .out_idx = if (cid == hi2_v7.V7_W4NL_PERM_CODE_ID) &out_idx else &.{},
                .out_w = if (cid == hi2_v7.V7_W4NL_PERM_CODE_ID) &out_w else &.{},
                .out_scale = if (cid == hi2_v7.V7_W4NL_PERM_CODE_ID) &out_sc else &.{},
            });
            defer a.free(blob);
            const mat = try hi2_v7_loader.uploadHi2V7Blob(dev, &arena, blob, .{
                .qad_scale_mult = &qm,
                .draft_scale = if (cid == hi2_v7.V7_DRAFT_U2_CODE_ID) &ds else null,
                .draft_zp = if (cid == hi2_v7.V7_DRAFT_U2_CODE_ID) &dz else null,
            }, R, K);

            const m_cases = [_]u32{ 1, 8 };
            for (m_cases) |mc| {
                try hi2_v7_loader.launchMatmulWithScratch(
                    dev,
                    q,
                    kv7,
                    mat,
                    xi8_sl.va,
                    xsc_sl.va,
                    x_sl.va,
                    out_sl.va,
                    scr_sl.va,
                    scr_sl.size,
                    mc,
                    R,
                    K,
                    K,
                    true,
                    false,
                    false,
                    .{ .barrier = true },
                );
                try dev.submitBarrier(q, &.{}, &sig);
                try dev.waitSignal(q, &sig, 10_000_000_000);
                const got = try a.alloc(f32, mc * R);
                defer a.free(got);
                const ref = try a.alloc(f32, mc * R);
                defer a.free(ref);
                try dev.copyD2H(std.mem.sliceAsBytes(got), arena.buf, out_sl.offset);
                try hi2_v7.refGemmI8(
                    cid,
                    false,
                    codes,
                    &rs,
                    &qm,
                    .{ .blk_k = if (cid == hi2_v7.V7_W4NL_PERM_CODE_ID) 32 else 0, .packed_u4 = exp_u4 },
                    if (cid == hi2_v7.V7_W4NL_PERM_CODE_ID) .{ .k_out = 4, .idx = &out_idx, .w = &out_w, .scale = &out_sc } else .{ .k_out = 0, .idx = &.{}, .w = &.{}, .scale = &.{} },
                    if (cid == hi2_v7.V7_DRAFT_U2_CODE_ID) &ds else null,
                    if (cid == hi2_v7.V7_DRAFT_U2_CODE_ID) &dz else null,
                    x_i8_h[0 .. mc * K],
                    x_sc_h[0..mc],
                    x_raw_f32[0 .. mc * K],
                    mc,
                    R,
                    K,
                    128,
                    null,
                    null,
                    if (cid == hi2_v7.V7_W4NL_PERM_CODE_ID) hi2_v7.DEFAULT_W4NL_LUT else null,
                    true,
                    a,
                    ref,
                );
                try std.testing.expect(!util.common.compareF32(got, ref).exceedsRel(2.0e-4));
            }
        }
    }

    // --- 4. FITQ 2.0 (`fitq2_metal.metallib`): quant_a8_blk128, plain8 GEMV/M4/BM16/BM64_BN128, swiglu dual ---
    {
        const M: u32 = 64;
        const R: u32 = 128;
        const K: u32 = 256;
        const k_blk: u32 = K / 128;
        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_u8 = try a.alloc(u8, R * K);
        defer a.free(w_u8);
        const w_sc = try a.alloc(f32, R);
        defer a.free(w_sc);
        for (0..M * K) |i| x_h[i] = metalTestF32ToH(metalTestDetF32(0x901, i, 1.0));
        for (0..R * K) |i| {
            const qi: i32 = @intCast(@as(i32, @intFromFloat(@mod(@as(f32, @floatFromInt(i * 7 + 3)), 201.0))) - 100);
            w_u8[i] = @as(u8, @bitCast(@as(i8, @intCast(qi)))) ^ 0x80;
        }
        for (0..R) |r| w_sc[r] = 0.01 + 0.0005 * @as(f32, @floatFromInt(r));
        var sign_words: [K / 32]u32 = @splat(0xA55A_3CC3);

        const x_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(x_h), 256);
        const w_sl = try arena.allocUpload(dev, w_u8, 256);
        const wsc_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(w_sc), 256);
        const sg_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&sign_words), 256);
        const xi8_sl = try arena.alloc(M * K, 256);
        const xsc_sl = try arena.alloc(M * k_blk * 4, 256);
        const xsum_sl = try arena.alloc(M * k_blk * 4, 256);
        const out_sl = try arena.alloc(M * R * 4, 256);

        const desc = abi.Hix2FitqDesc{
            .qdata_va = w_sl.va,
            .eff_scale_va = wsc_sl.va,
            .sign_in_va = sg_sl.va,
            .out_signs_va = 0,
            .r_total = R,
            .k_cols = K,
            .code = abi.HIX2_FITQ_CODE_V2_PLAIN8,
            .rot_in = 128,
            .rot_out = 1,
            .flags = abi.HIX2_FITQ_FLAG_V2,
            .pad = .{ 0, 0 },
        };
        const desc_sl = try arena.allocUpload(dev, std.mem.asBytes(&desc), 256);

        // Quantize activations with FWHT rot_in=128
        try metalTestLaunch(dev, q, &sig, k.fitq2.quant_a8_blk128, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_sl.va,
            .sign_in_va = sg_sl.va,
            .out_i8_va = xi8_sl.va,
            .out_sc_va = xsc_sl.va,
            .out_sum_va = xsum_sl.va,
            .n_rows = M,
            .k_cols = K,
            .rot_in = 128,
            .x_stride = 0,
            .blk_size = 128,
            ._pad = 0,
        });
        const xi8_h = try a.alloc(i8, M * K);
        defer a.free(xi8_h);
        const xsc_h = try a.alloc(f32, M * k_blk);
        defer a.free(xsc_h);
        try dev.copyD2H(std.mem.sliceAsBytes(xi8_h), arena.buf, xi8_sl.offset);
        try dev.copyD2H(std.mem.sliceAsBytes(xsc_h), arena.buf, xsc_sl.offset);

        const ref = try a.alloc(f32, M * R);
        defer a.free(ref);
        for (0..M) |m| {
            for (0..R) |r| {
                var acc: f32 = 0.0;
                for (0..k_blk) |b| {
                    var dot: i32 = 0;
                    for (0..128) |ci| {
                        const col = b * 128 + ci;
                        const wq: i32 = @as(i32, w_u8[r * K + col]) - 128;
                        dot += @as(i32, xi8_h[m * K + col]) * wq;
                    }
                    acc += @as(f32, @floatFromInt(dot)) * xsc_h[m * k_blk + b];
                }
                ref[m * R + r] = acc * w_sc[r];
            }
        }

        const fk = k.fitq2.forCode(abi.HIX2_FITQ_CODE_V2_PLAIN8);
        const got = try a.alloc(f32, M * R);
        defer a.free(got);

        // gemv_a8 (m=1), gemv_a8_cta_sk4 (m=1), gemv_a8_m4 (m=4)
        const dv1 = abi.Hix2FitqGemvA8Args{
            .x_i8_va = xi8_sl.va,
            .x_sc_va = xsc_sl.va,
            .x_sum_va = xsum_sl.va,
            .desc_va = desc_sl.va,
            .router_ids_va = 0,
            .out_va = out_sl.va,
            .m_tokens = 1,
            .out_stride = R,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = 1,
            .use_slc = 0,
        };
        try metalTestLaunch(dev, q, &sig, fk.gemv_a8, .{ R / 64, 1, 1 }, .{ 64, 1, 1 }, dv1);
        try dev.copyD2H(std.mem.sliceAsBytes(got[0..R]), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0..R], ref[0..R]).exceedsRel(1.0e-4));

        try metalTestLaunch(dev, q, &sig, fk.gemv_a8_cta_sk4, .{ R / 64, 1, 1 }, .{ 256, 1, 1 }, dv1);
        try dev.copyD2H(std.mem.sliceAsBytes(got[0..R]), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0..R], ref[0..R]).exceedsRel(1.0e-4));

        var dv4 = dv1;
        dv4.m_tokens = 4;
        try metalTestLaunch(dev, q, &sig, fk.gemv_a8_m4, .{ R / 64, 1, 1 }, .{ 64, 1, 1 }, dv4);
        try dev.copyD2H(std.mem.sliceAsBytes(got[0 .. 4 * R]), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0 .. 4 * R], ref[0 .. 4 * R]).exceedsRel(1.0e-4));

        // gemm_a8_bm16 (m=16) and gemm_a8_bm64_bn128 (m=64)
        const mm16 = abi.Hix2FitqGemmA8Args{
            .x_i8_va = xi8_sl.va,
            .x_sc_va = xsc_sl.va,
            .x_sum_va = xsum_sl.va,
            .sorted_ids_va = 0,
            .cta_info_va = 0,
            .num_ctas_va = 0,
            .descs_va = desc_sl.va,
            .out_va = out_sl.va,
            .pairs = 16,
            .x_src_div = 1,
            .out_stride = R,
            .expert_mod = 1,
            .out_f32 = 1,
            .split_k = 0,
        };
        try metalTestLaunch(dev, q, &sig, fk.gemm_a8_bm16, .{ 1, (R + 127) / 128, 1 }, .{ 128, 1, 1 }, mm16);
        try dev.copyD2H(std.mem.sliceAsBytes(got[0 .. 16 * R]), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0 .. 16 * R], ref[0 .. 16 * R]).exceedsRel(1.0e-4));

        var mm64 = mm16;
        mm64.pairs = M;
        try metalTestLaunch(dev, q, &sig, fk.gemm_a8_bm64_bn128, .{ M / 64, R / 128, 1 }, .{ 256, 1, 1 }, mm64);
        try dev.copyD2H(std.mem.sliceAsBytes(got), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got, ref).exceedsRel(1.0e-4));

        // gemm_a8_bm16_splitk / gemm_a8_bm64_bn128_splitk + splitk_reduce + splitk_reduce_unrot (sk=2)
        const part_sl = try arena.alloc(2 * M * R * 4, 256);
        var out_signs_w: [R / 32]u32 = @splat(0x5AA5_C33C);
        const osig_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&out_signs_w), 256);
        var ur_desc = desc;
        ur_desc.out_signs_va = osig_sl.va;
        ur_desc.rot_out = 128;
        const ur_desc_sl = try arena.allocUpload(dev, std.mem.asBytes(&ur_desc), 256);

        var mm16_sk = mm16;
        mm16_sk.out_va = part_sl.va;
        mm16_sk.split_k = 2;
        try metalTestLaunch(dev, q, &sig, fk.gemm_a8_bm16_splitk, .{ 1, (R + 127) / 128, 2 }, .{ 128, 1, 1 }, mm16_sk);
        try metalTestLaunch(dev, q, &sig, k.fitq2.splitk_reduce, .{ (R + 255) / 256, 16, 1 }, .{ 256, 1, 1 }, dense_gemm.makeV5SplitKReduceArgs(part_sl.va, wsc_sl.va, 0, out_sl.va, 16, R, R, 2, true));
        try dev.copyD2H(std.mem.sliceAsBytes(got[0 .. 16 * R]), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0 .. 16 * R], ref[0 .. 16 * R]).exceedsRel(1.0e-4));

        // Compare splitk_reduce_unrot against splitk_reduce + unrot_out on bm16 (m=16, rot_out=128)
        const ref_unrot_sl = try arena.alloc(M * R * 4, 256);
        const ref_unrot = try a.alloc(f32, M * R);
        defer a.free(ref_unrot);
        try metalTestLaunch(dev, q, &sig, k.fitq2.splitk_reduce, .{ (R + 255) / 256, 16, 1 }, .{ 256, 1, 1 }, dense_gemm.makeV5SplitKReduceArgs(part_sl.va, wsc_sl.va, 0, ref_unrot_sl.va, 16, R, R, 2, true));
        try metalTestLaunch(dev, q, &sig, k.fitq2.unrot_out, .{ (R + 511) / 512, 16, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqUnrotOutArgs{
            .y_va = ref_unrot_sl.va,
            .out_signs_va = osig_sl.va,
            .descs_va = ur_desc_sl.va,
            .eids_va = 0,
            .n_rows = 16,
            .n_cols = R,
            .rot_out = 128,
            .out_stride = R,
            .expert_mod = 1,
            .is_f32 = 1,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(ref_unrot[0 .. 16 * R]), arena.buf, ref_unrot_sl.offset);
        try metalTestLaunch(dev, q, &sig, k.fitq2.splitk_reduce_unrot, .{ (R + 511) / 512, 16, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqSplitKReduceUnrotArgs{
            .partial_va = part_sl.va,
            .eff_scale_va = wsc_sl.va,
            .out_signs_va = osig_sl.va,
            .out_va = out_sl.va,
            .m_tokens = 16,
            .r_total = R,
            .out_stride = R,
            .split_k = 2,
            .rot_out = 128,
            .out_f32 = 1,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(got[0 .. 16 * R]), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0 .. 16 * R], ref_unrot[0 .. 16 * R]).exceedsRel(1.0e-4));

        // Compare bm64_bn128_splitk + splitk_reduce_unrot vs inline HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT
        var mm64_inline = mm64;
        mm64_inline.descs_va = ur_desc_sl.va;
        mm64_inline.out_va = ref_unrot_sl.va;
        mm64_inline.split_k = abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT;
        try metalTestLaunch(dev, q, &sig, fk.gemm_a8_bm64_bn128, .{ M / 64, R / 128, 1 }, .{ 256, 1, 1 }, mm64_inline);
        try dev.copyD2H(std.mem.sliceAsBytes(ref_unrot), arena.buf, ref_unrot_sl.offset);
        var mm64_sk = mm64;
        mm64_sk.descs_va = ur_desc_sl.va;
        mm64_sk.out_va = part_sl.va;
        mm64_sk.split_k = 2;
        try metalTestLaunch(dev, q, &sig, fk.gemm_a8_bm64_bn128_splitk, .{ M / 64, R / 128, 2 }, .{ 256, 1, 1 }, mm64_sk);
        try metalTestLaunch(dev, q, &sig, k.fitq2.splitk_reduce_unrot, .{ (R + 511) / 512, M, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqSplitKReduceUnrotArgs{
            .partial_va = part_sl.va,
            .eff_scale_va = wsc_sl.va,
            .out_signs_va = osig_sl.va,
            .out_va = out_sl.va,
            .m_tokens = M,
            .r_total = R,
            .out_stride = R,
            .split_k = 2,
            .rot_out = 128,
            .out_f32 = 1,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(got), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got, ref_unrot).exceedsRel(1.0e-4));

        // swiglu_quant_a8_blk128_dual smoke (both rot_in=128 and rot_in=2048 w/ lds_bytes=0 on Metal)
        const gu_h = try a.alloc(u16, 4 * 2 * 2048);
        defer a.free(gu_h);
        for (gu_h, 0..) |*v, i| v.* = metalTestF32ToH(metalTestDetF32(0x999, i, 1.0));
        const gu_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(gu_h), 256);
        const d_i8 = try arena.alloc(4 * 2048, 256);
        const d_sc = try arena.alloc(4 * 16 * 4, 256);
        const d_sm = try arena.alloc(4 * 16 * 4, 256);
        var d2_desc = desc;
        d2_desc.k_cols = 2048;
        d2_desc.rot_in = 2048;
        d2_desc.sign_in_va = 0;
        const d2_sl = try arena.allocUpload(dev, std.mem.asBytes(&d2_desc), 256);
        try metalTestLaunch(dev, q, &sig, k.fitq2.swiglu_quant_a8_blk128_dual, .{ 4, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqSwigluDualQuantA8Args{
            .gate_up_va = gu_sl.va,
            .gate_desc_va = 0,
            .up_desc_va = 0,
            .w2_desc_va = d2_sl.va,
            .out_i8_va = d_i8.va,
            .out_sc_va = d_sc.va,
            .out_sum_va = d_sm.va,
            .n_pairs = 4,
            .k_cols = 2048,
            .gate_up_stride = 4096,
            ._pad = 0,
        });
        var d_sc_got: [4 * 16]f32 = undefined;
        try dev.copyD2H(std.mem.sliceAsBytes(&d_sc_got), arena.buf, d_sc.offset);
        for (d_sc_got) |s| try std.testing.expect(s > 0.0 and std.math.isFinite(s));
    }
}

test "glimmer i8 sdot4 prefill eligibility requires both unsplit and split symbols" {
    try std.testing.expect(Runner.i8Sdot4PrefillEligible(.int8_per32, false, 16, 8, 128, true, true));
    // Unsplit-only or split-only must fall back to tiled attention so split planning matches dispatch.
    try std.testing.expect(!Runner.i8Sdot4PrefillEligible(.int8_per32, false, 16, 8, 128, true, false));
    try std.testing.expect(!Runner.i8Sdot4PrefillEligible(.int8_per32, false, 16, 8, 128, false, true));
    try std.testing.expect(!Runner.i8Sdot4PrefillEligible(.fp16, false, 16, 8, 128, true, true));
    try std.testing.expect(!Runner.i8Sdot4PrefillEligible(.int8_per32, true, 16, 8, 128, true, true));
    try std.testing.expect(!Runner.i8Sdot4PrefillEligible(.int8_per32, false, 15, 8, 128, true, true));
}
