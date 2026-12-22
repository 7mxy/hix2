//! Native DFlash-2 (block_size=16, max_draft=15) speculative drafter runtime for Muse-Glimmer-1.5.
//! Supports `fractional_q4` (INT4-assistant), `FITQ-t2` (DFlash2-FITQ-t2), `GGUF` (`dflash-*.gguf`),
//! and FP16/W8 checkpoints with non-causal bidirectional attention (`is_causal = false`),
//! `target_layer_ids = [1, 13, 25, 37, 49]`, `mask_token_id = 201818`, and SWA-2048 drafter KV cache.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const df_weights = @import("../../loader/dflash2_weights.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const types = @import("types.zig");
const cfgm = @import("config.zig");
const runner_mod = @import("runner.zig");

const Arena = arena_mod.VramArena;

pub const MAX_GLIMMER_DFLASH2_DRAFT: usize = 15;
pub const MAX_GLIMMER_DFLASH2_VERIFY: usize = MAX_GLIMMER_DFLASH2_DRAFT + 1;
pub const MAX_TOPK: usize = 16;

const DraftGraphKey = struct {
    seq_idx: usize,
    m_tokens: u32,
    is_stoch: bool,
    wmma_enabled: bool,
    embed_kind: u8,
};

const DraftGraphCache = aql_graph.AqlGraphCache(DraftGraphKey, 4, 256 * 1024);

const LinearMat = union(enum) {
    mat: types.Mat,
    w8: struct {
        q_u8: arena_mod.VramSlice,
        row_scale: arena_mod.VramSlice,
        rows: u32,
        cols: u32,
    },
};

const LayerMats = struct {
    q_proj: LinearMat,
    k_proj: LinearMat,
    v_proj: LinearMat,
    o_proj: LinearMat,
    gate_proj: LinearMat,
    up_proj: LinearMat,
    down_proj: LinearMat,
    attn_conv_proj: df_weights.DFlash2Matrix,
    mlp_conv_proj: df_weights.DFlash2Matrix,
};

pub const SlotState = struct {
    synced_pos: usize = 0,
    last_req_id: u64 = 0,
};

pub const GlimmerDFlash2Runtime = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,

    weights: df_weights.DFlash2Weights,
    cfg: df_weights.DFlash2Config,
    fc_mat: LinearMat,
    layer_mats: []LayerMats,

    arena: Arena,
    kv_arena: Arena,
    kv_p: kv_pager.KvPager,
    slots: []SlotState,
    graph_cache: DraftGraphCache = .{},
    last_draft_mode: aql_graph.DecodeDispatchMode = .eager_allowed,

    // Scratch buffers inside `arena`
    aux_layer_stages: [runner_mod.MAX_DFLASH2_AUX]arena_mod.VramSlice,
    aux_hidden_buf: arena_mod.VramSlice,
    ctx_states: arena_mod.VramSlice,
    ctx_normed: arena_mod.VramSlice,
    ctx_k: arena_mod.VramSlice,
    ctx_v: arena_mod.VramSlice,
    q_tok_ids: arena_mod.VramSlice,
    q_embed: arena_mod.VramSlice,
    q_resid_f32: arena_mod.VramSlice,
    q_h: arena_mod.VramSlice,
    q_conv_delta: arena_mod.VramSlice,
    q_conv_in: arena_mod.VramSlice,
    q_conv_out_f32: arena_mod.VramSlice,
    q_q: arena_mod.VramSlice,
    q_k: arena_mod.VramSlice,
    q_v: arena_mod.VramSlice,
    q_q_prep: arena_mod.VramSlice,
    q_attn_out: arena_mod.VramSlice,
    q_gate: arena_mod.VramSlice,
    q_up: arena_mod.VramSlice,
    q_swiglu: arena_mod.VramSlice,
    q_proj_out: arena_mod.VramSlice,
    fc_act_i8: arena_mod.VramSlice,
    fc_act_sc: arena_mod.VramSlice,
    fc_act_sum: arena_mod.VramSlice,
    draft_logits_f32: arena_mod.VramSlice,
    topk_part_val: arena_mod.VramSlice,
    topk_part_idx: arena_mod.VramSlice,
    cand_ids: arena_mod.VramSlice,
    unary_logits: arena_mod.VramSlice,
    sel_hidden: arena_mod.VramSlice,
    edge_scores: arena_mod.VramSlice,
    draft_tokens_dev: arena_mod.VramSlice,

    prng_state: u64 = 0x9e3779b97f4a7c15,
    total_drafts_proposed: u64 = 0,
    total_drafts_accepted: u64 = 0,

    fn convertMat(device: hal.DeviceHAL, arena: *Arena, m: df_weights.DFlash2Matrix) !LinearMat {
        return switch (m.data) {
            .fq4 => |d| .{ .mat = .{ .fq4 = d } },
            .fitq => |fd| blk_fitq: {
                const sl = try arena.allocUpload(device, std.mem.asBytes(&fd), 64);
                break :blk_fitq .{ .mat = .{ .fitq = .{ .desc = fd, .desc_va = sl.va } } };
            },
            .ggml => |gd| blk_ggml: {
                const sl = try arena.allocUpload(device, std.mem.asBytes(&gd), 64);
                break :blk_ggml .{ .mat = .{ .ggml = .{ .desc = gd, .desc_va = sl.va } } };
            },
            .f16 => |sl| .{ .mat = .{ .f16 = .{ .va = sl.va, .rows = m.rows, .cols = m.cols } } },
            .w8 => |w8| .{ .w8 = .{ .q_u8 = w8.q_u8, .row_scale = w8.row_scale, .rows = m.rows, .cols = m.cols } },
        };
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        rn: *runner_mod.Runner,
        dflash2_spec: []const u8,
        max_active_seqs: usize,
        max_seq_len: u32,
        mem_kind: hal.MemKind,
    ) !GlimmerDFlash2Runtime {
        if (!rn.k.dflash2.loaded) {
            rn.k.dflash2 = try types.DFlash2Kernels.load(allocator, io, rn.device, rn.dev_idx, rn.hsaco_dir);
        }

        const target_mc = &rn.w.mc;
        var w = try df_weights.DFlash2Weights.load(
            allocator,
            rn.device,
            rn.dev_idx,
            mem_kind,
            dflash2_spec,
            target_mc.hidden_size,
            target_mc.vocab_size,
        );
        errdefer w.deinit();

        var cfg = w.cfg;
        if (cfg.final_logit_softcapping == 0.0) cfg.final_logit_softcapping = target_mc.final_logit_softcapping;
        if (cfg.output_multiplier == 1.0 and target_mc.output_multiplier != 1.0) cfg.output_multiplier = target_mc.output_multiplier;
        if (cfg.block_size == 0 or cfg.block_size > MAX_GLIMMER_DFLASH2_VERIFY) return error.UnsupportedDFlash2BlockSize;
        if (cfg.num_target_layers == 0 or cfg.num_target_layers > runner_mod.MAX_DFLASH2_AUX) return error.InvalidDFlash2TargetLayers;

        var has_fitq = (w.fc.data == .fitq);
        var has_ggml = (w.fc.data == .ggml);
        for (w.layers) |lw| {
            for ([_]df_weights.DFlash2Matrix{
                lw.q_proj,    lw.k_proj,           lw.v_proj,       lw.o_proj,
                lw.gate_proj, lw.up_proj,          lw.down_proj,    lw.attn_conv_proj,
                lw.mlp_conv_proj,
            }) |dm| {
                switch (dm.data) {
                    .fitq => has_fitq = true,
                    .ggml => has_ggml = true,
                    else => {},
                }
            }
        }
        if (has_fitq and !rn.k.fitq.loaded) {
            rn.k.fitq = try types.FitqKernels.load(allocator, io, rn.device, rn.dev_idx, rn.hsaco_dir);
        }
        if (has_ggml and !rn.k.ggml.loaded) {
            rn.k.ggml = try types.GgmlKernels.load(allocator, io, rn.device, rn.dev_idx, rn.hsaco_dir);
        }

        const H: usize = cfg.hidden_size;
        const I: usize = cfg.intermediate_size;
        const Q: usize = @as(usize, cfg.num_attention_heads) * cfg.head_dim;
        const KV: usize = @as(usize, cfg.num_key_value_heads) * cfg.head_dim;
        const TargetV: usize = rn.w.mc.vocab_size;
        const num_aux: usize = cfg.num_target_layers;
        const max_chunk: usize = @max(@as(usize, MAX_GLIMMER_DFLASH2_VERIFY), rn.max_chunk);
        const conv_proj_dim: usize = cfg.convProjOutDim();

        const scratch_bytes: usize =
            num_aux * max_chunk * H * 2 +
            max_chunk * num_aux * H * 2 +
            max_chunk * H * 4 +
            max_chunk * KV * 4 +
            MAX_GLIMMER_DFLASH2_VERIFY * (H * 14 + Q * 4 + KV * 4 + I * 6 + conv_proj_dim * 2 + 64) +
            max_chunk * num_aux * H + max_chunk * @max(@as(usize, 1), (num_aux * H) / 32) * 8 +
            MAX_GLIMMER_DFLASH2_DRAFT * TargetV * 4 +
            16 * 1024 * 1024;

        var arena = try Arena.init(rn.device, rn.dev_idx, scratch_bytes, mem_kind);
        errdefer arena.deinit(rn.device);

        const fc_mat = try convertMat(rn.device, &arena, w.fc);
        const layer_mats = try allocator.alloc(LayerMats, cfg.num_hidden_layers);
        errdefer allocator.free(layer_mats);
        for (w.layers, 0..) |lw, l| {
            layer_mats[l] = .{
                .q_proj = try convertMat(rn.device, &arena, lw.q_proj),
                .k_proj = try convertMat(rn.device, &arena, lw.k_proj),
                .v_proj = try convertMat(rn.device, &arena, lw.v_proj),
                .o_proj = try convertMat(rn.device, &arena, lw.o_proj),
                .gate_proj = try convertMat(rn.device, &arena, lw.gate_proj),
                .up_proj = try convertMat(rn.device, &arena, lw.up_proj),
                .down_proj = try convertMat(rn.device, &arena, lw.down_proj),
                .attn_conv_proj = lw.attn_conv_proj,
                .mlp_conv_proj = lw.mlp_conv_proj,
            };
        }

        var aux_layer_stages: [runner_mod.MAX_DFLASH2_AUX]arena_mod.VramSlice = undefined;
        for (0..runner_mod.MAX_DFLASH2_AUX) |ai| {
            aux_layer_stages[ai] = if (ai < num_aux)
                try arena.alloc(max_chunk * H * 2, 256)
            else
                .{ .va = 0, .offset = 0, .size = 0 };
        }
        const aux_hidden_buf = try arena.alloc(max_chunk * num_aux * H * 2, 256);
        const ctx_states = try arena.alloc(max_chunk * H * 2, 256);
        const ctx_normed = try arena.alloc(max_chunk * H * 2, 256);
        const ctx_k = try arena.alloc(max_chunk * KV * 2, 256);
        const ctx_v = try arena.alloc(max_chunk * KV * 2, 256);

        const M_max = MAX_GLIMMER_DFLASH2_VERIFY;
        const q_tok_ids = try arena.alloc(M_max * 4, 256);
        const q_embed = try arena.alloc(M_max * H * 2, 256);
        const q_resid_f32 = try arena.alloc(M_max * H * 4, 256);
        const q_h = try arena.alloc(M_max * H * 2, 256);
        const q_conv_delta = try arena.alloc(M_max * conv_proj_dim * 2, 256);
        const q_conv_in = try arena.alloc(M_max * H * 2, 256);
        const q_conv_out_f32 = try arena.alloc(M_max * H * 4, 256);
        const q_q = try arena.alloc(M_max * Q * 2, 256);
        const q_k = try arena.alloc(M_max * KV * 2, 256);
        const q_v = try arena.alloc(M_max * KV * 2, 256);
        const q_q_prep = try arena.alloc(M_max * Q * 2, 256);
        const q_attn_out = try arena.alloc(M_max * Q * 2, 256);
        const q_gate = try arena.alloc(M_max * I * 2, 256);
        const q_up = try arena.alloc(M_max * I * 2, 256);
        const q_swiglu = try arena.alloc(M_max * I * 2, 256);
        const q_proj_out = try arena.alloc(M_max * H * 2, 256);

        const fc_k: usize = num_aux * H;
        const fc_act_i8 = try arena.alloc(max_chunk * fc_k, 256);
        const fc_act_sc = try arena.alloc(max_chunk * @max(@as(usize, 1), fc_k / 32) * 4, 256);
        const fc_act_sum = try arena.alloc(max_chunk * @max(@as(usize, 1), fc_k / 32) * 4, 256);

        const K_max = MAX_GLIMMER_DFLASH2_DRAFT;
        const draft_logits_f32 = try arena.alloc(K_max * TargetV * 4, 256);
        const topk_part_val = try arena.alloc(K_max * 256 * MAX_TOPK * 4, 256);
        const topk_part_idx = try arena.alloc(K_max * 256 * MAX_TOPK * 4, 256);
        const cand_ids = try arena.alloc(K_max * MAX_TOPK * 4, 256);
        const unary_logits = try arena.alloc(K_max * MAX_TOPK * 4, 256);
        const sel_hidden = try arena.alloc(K_max * @as(usize, cfg.selector_rank) * 2, 256);
        const edge_scores = try arena.alloc(K_max * MAX_TOPK * MAX_TOPK * 4, 256);
        const draft_tokens_dev = try arena.alloc(K_max * 4, 256);

        // SWA-2048 drafter KV cache (FP16 per KvPager spec)
        var df_specs_buf: [32]kv_pager.KvLayerSpec = undefined;
        const n_df_layers = cfg.num_hidden_layers;
        for (0..n_df_layers) |li| {
            df_specs_buf[li] = .{ .window = if (cfg.sliding_window > 0) cfg.sliding_window else 2048 };
        }
        const win_blks: u32 = std.math.divCeil(u32, if (cfg.sliding_window > 0) cfg.sliding_window else 2048, types.KV_BLOCK_SIZE) catch 128;
        const df_total_blks: u32 = win_blks * @as(u32, @intCast(max_active_seqs)) + 16;
        const df_blk_bytes = kv_pager.bytesPerBlock(.fp16, cfg.num_key_value_heads, cfg.head_dim, types.KV_BLOCK_SIZE);
        const kv_arena_bytes = @as(usize, n_df_layers) * df_total_blks * df_blk_bytes + 8 * 1024 * 1024;
        var kv_arena = try Arena.init(rn.device, rn.dev_idx, kv_arena_bytes, mem_kind);
        errdefer kv_arena.deinit(rn.device);

        var kv_p = try kv_pager.KvPager.init(
            allocator,
            rn.device,
            &kv_arena,
            .fp16,
            df_specs_buf[0..n_df_layers],
            max_active_seqs,
            df_total_blks,
            max_seq_len,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        errdefer kv_p.deinit();

        const slots = try allocator.alloc(SlotState, max_active_seqs);
        @memset(slots, .{});

        return .{
            .allocator = allocator,
            .device = rn.device,
            .dev_idx = rn.dev_idx,
            .q = rn.q,
            .sig = rn.sig,
            .weights = w,
            .cfg = cfg,
            .fc_mat = fc_mat,
            .layer_mats = layer_mats,
            .arena = arena,
            .kv_arena = kv_arena,
            .kv_p = kv_p,
            .slots = slots,
            .aux_layer_stages = aux_layer_stages,
            .aux_hidden_buf = aux_hidden_buf,
            .ctx_states = ctx_states,
            .ctx_normed = ctx_normed,
            .ctx_k = ctx_k,
            .ctx_v = ctx_v,
            .q_tok_ids = q_tok_ids,
            .q_embed = q_embed,
            .q_resid_f32 = q_resid_f32,
            .q_h = q_h,
            .q_conv_delta = q_conv_delta,
            .q_conv_in = q_conv_in,
            .q_conv_out_f32 = q_conv_out_f32,
            .q_q = q_q,
            .q_k = q_k,
            .q_v = q_v,
            .q_q_prep = q_q_prep,
            .q_attn_out = q_attn_out,
            .q_gate = q_gate,
            .q_up = q_up,
            .q_swiglu = q_swiglu,
            .q_proj_out = q_proj_out,
            .fc_act_i8 = fc_act_i8,
            .fc_act_sc = fc_act_sc,
            .fc_act_sum = fc_act_sum,
            .draft_logits_f32 = draft_logits_f32,
            .topk_part_val = topk_part_val,
            .topk_part_idx = topk_part_idx,
            .cand_ids = cand_ids,
            .unary_logits = unary_logits,
            .sel_hidden = sel_hidden,
            .edge_scores = edge_scores,
            .draft_tokens_dev = draft_tokens_dev,
        };
    }

    pub fn deinit(self: *GlimmerDFlash2Runtime) void {
        self.graph_cache.deinit();
        self.allocator.free(self.slots);
        self.kv_p.deinit();
        self.kv_arena.deinit(self.device);
        self.allocator.free(self.layer_mats);
        self.arena.deinit(self.device);
        self.weights.deinit();
    }

    fn syncQueue(self: *GlimmerDFlash2Runtime) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
    }

    fn submitKernel(self: *GlimmerDFlash2Runtime, kern: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(self.q, kern, grid, block, 0, std.mem.asBytes(args), null, .{ .barrier = true });
    }

    fn submitQuantizedMat(
        self: *GlimmerDFlash2Runtime,
        rn: *runner_mod.Runner,
        lmat: LinearMat,
        x_va: u64,
        out_va: u64,
        m_tokens: u32,
        use_fc_scratch: bool,
    ) !void {
        const mat = switch (lmat) {
            .w8 => |wm| {
                const wa = abi.Hix2Dflash2W8GemmArgs{
                    .x_va = x_va,
                    .w_u8_va = wm.q_u8.va,
                    .w_scale_va = wm.row_scale.va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = wm.rows,
                    .k_cols = wm.cols,
                    .ldx = wm.cols,
                    .ldo = wm.rows,
                    .out_is_f32 = 0,
                };
                try self.submitKernel(rn.k.dflash2.w8_gemm, .{ (wm.rows + 3) / 4, (m_tokens + 7) / 8, 1 }, .{ 128, 1, 1 }, &wa);
                return;
            },
            .mat => |m| m,
        };
        if (!use_fc_scratch) {
            try rn.launchMatMul(mat, x_va, out_va, m_tokens, false);
            return;
        }
        // `fc` input width is 5 * hidden_size = 33280 > Runner's single-layer `act_i8`.
        const arch = arch_spec.specForGfxTarget(rn.device.gfxTarget(rn.dev_idx));
        switch (mat) {
            .fq4 => |d| {
                const fq4_bpw_x16: u32 = 64 + 512 / @max(@as(u32, 32), d.group_size);
                const qa = abi.Hix2Fq4QuantA8Args{
                    .x_va = x_va,
                    .out_i8_va = self.fc_act_i8.va,
                    .out_sc_va = self.fc_act_sc.va,
                    .out_gsum_va = self.fc_act_sum.va,
                    .n_rows = m_tokens,
                    .k_cols = d.k_cols,
                    .x_stride = 0,
                    .group_size = d.group_size,
                };
                try self.submitKernel(rn.k.fq4_quant_a8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &qa);
                const is_k32 = (d.layout == abi.HIX2_FQ4_LAYOUT_KTILE32 and (d.n_rows & 31) == 0 and (d.k_cols & 255) == 0);
                if (m_tokens <= 8) {
                    const ga = abi.Hix2Fq4GemvA8Args{
                        .packed_va = d.packed_va,
                        .scale_va = d.scale_va,
                        .offset_va = d.offset_va,
                        .x_i8_va = self.fc_act_i8.va,
                        .x_sc_va = self.fc_act_sc.va,
                        .x_gsum_va = self.fc_act_sum.va,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .n_rows = d.n_rows,
                        .k_cols = d.k_cols,
                        .out_stride = d.n_rows,
                        .group_size = d.group_size,
                        .out_f32 = 0,
                        .use_slc = if (arch_spec.useSlcForMatrix(arch, m_tokens, 8, d.n_rows, d.k_cols, fq4_bpw_x16, m_tokens > 1)) 1 else 0,
                        .out_mult = 1.0,
                        .layout = d.layout,
                        .split_k = 1,
                    };
                    if (is_k32) {
                        try self.submitKernel(rn.k.fq4_gemv_a8_k32, .{ d.n_rows / 32, 1, 1 }, .{ 256, 1, 1 }, &ga);
                    } else {
                        const use_sk4 = (m_tokens <= 4 and d.n_rows <= 32768 and (d.n_rows & 1) == 0);
                        if (use_sk4) {
                            try self.submitKernel(rn.k.fq4_gemv_a8_cta_sk4, .{ (d.n_rows + 1) / 2, 1, 1 }, .{ 256, 1, 1 }, &ga);
                        } else {
                            try self.submitKernel(rn.k.fq4_gemv_a8, .{ (d.n_rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &ga);
                        }
                    }
                } else {
                    const ma = abi.Hix2Fq4GemmA8Args{
                        .packed_va = d.packed_va,
                        .scale_va = d.scale_va,
                        .offset_va = d.offset_va,
                        .x_i8_va = self.fc_act_i8.va,
                        .x_sc_va = self.fc_act_sc.va,
                        .x_gsum_va = self.fc_act_sum.va,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .n_rows = d.n_rows,
                        .k_cols = d.k_cols,
                        .out_stride = d.n_rows,
                        .group_size = d.group_size,
                        .out_f32 = 0,
                        // Stream SLC only on coalesced ktile32 M<=16 verify when exceeding LLC threshold; uncoalesced GEMM requires use_slc=0.
                        .use_slc = if (is_k32 and m_tokens <= 16 and arch_spec.useSlcForMatrix(arch, m_tokens, 16, d.n_rows, d.k_cols, fq4_bpw_x16, true)) 1 else 0,
                        .out_mult = 1.0,
                        .layout = d.layout,
                        .split_k = 1,
                    };
                    if (is_k32) {
                        if (m_tokens <= 16) {
                            const kern = if (rn.wmma_enabled) rn.k.fq4_gemm_a8_wmma_m16_k32 else rn.k.fq4_gemm_a8_nowmma_m16_k32;
                            try self.submitKernel(kern, .{ d.n_rows / 32, 1, 1 }, .{ 256, 1, 1 }, &ma);
                        } else if (rn.wmma_enabled) {
                            if (m_tokens >= 128) {
                                const tm = (m_tokens + 127) / 128;
                                const tn = (d.n_rows + 127) / 128;
                                try self.submitKernel(rn.k.fq4_gemm_a8_wmma_128x128_k32, .{ tm * tn, 1, 1 }, .{ 256, 1, 1 }, &ma);
                            } else {
                                const tm = (m_tokens + 63) / 64;
                                const tn = (d.n_rows + 127) / 128;
                                try self.submitKernel(rn.k.fq4_gemm_a8_wmma_k32, .{ tm * tn, 1, 1 }, .{ 256, 1, 1 }, &ma);
                            }
                        } else {
                            try self.submitKernel(rn.k.fq4_gemm_a8_nowmma_k32, .{ (m_tokens + 63) / 64, (d.n_rows + 63) / 64, 1 }, .{ 256, 1, 1 }, &ma);
                        }
                    } else {
                        const kern = if (rn.wmma_enabled) rn.k.fq4_gemm_a8_wmma else rn.k.fq4_gemm_a8_nowmma;
                        try self.submitKernel(kern, .{ (m_tokens + 63) / 64, (d.n_rows + 63) / 64, 1 }, .{ 256, 1, 1 }, &ma);
                    }
                }
            },
            .fitq => |fm| {
                const fd = fm.desc;
                const fk = rn.k.fitq.forCode(fd.code);
                const qa = abi.Hix2FitqQuantA8Args{
                    .x_va = x_va,
                    .sign_in_va = fd.sign_in_va,
                    .out_i8_va = self.fc_act_i8.va,
                    .out_sc_va = self.fc_act_sc.va,
                    .out_sum_va = self.fc_act_sum.va,
                    .n_rows = m_tokens,
                    .k_cols = fd.k_cols,
                    .rot_in = fd.rot_in,
                    .x_stride = 0,
                };
                try self.submitKernel(rn.k.fitq.quant_a8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &qa);
                const g_r = (fd.r_total + 63) / 64;
                if (m_tokens <= 4) {
                    const dv = abi.Hix2FitqGemvA8Args{
                        .x_i8_va = self.fc_act_i8.va,
                        .x_sc_va = self.fc_act_sc.va,
                        .x_sum_va = self.fc_act_sum.va,
                        .desc_va = fm.desc_va,
                        .router_ids_va = 0,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .out_stride = fd.r_total,
                        .expert_mod = 1,
                        .x_src_div = 1,
                        .out_f32 = 0,
                        .use_slc = if (arch_spec.useSlcForMatrix(arch, m_tokens, 4, fd.r_total, fd.k_cols, 64, m_tokens > 1)) 1 else 0,
                    };
                    try self.submitKernel(fk.gemv_a8, .{ g_r, m_tokens, 1 }, .{ 64, 1, 1 }, &dv);
                } else {
                    const mm = abi.Hix2FitqGemmA8Args{
                        .x_i8_va = self.fc_act_i8.va,
                        .x_sc_va = self.fc_act_sc.va,
                        .x_sum_va = self.fc_act_sum.va,
                        .sorted_ids_va = 0,
                        .cta_info_va = 0,
                        .num_ctas_va = 0,
                        .descs_va = fm.desc_va,
                        .out_va = out_va,
                        .pairs = m_tokens,
                        .x_src_div = 1,
                        .out_stride = fd.r_total,
                        .expert_mod = 1,
                        .out_f32 = 0,
                        .split_k = 0,
                    };
                    if (m_tokens <= 16) {
                        try self.submitKernel(fk.gemm_a8_bm16, .{ 1, (fd.r_total + 127) / 128, 1 }, .{ 128, 1, 1 }, &mm);
                    } else {
                        try self.submitKernel(fk.gemm_a8, .{ (m_tokens + 31) / 32, g_r, 1 }, .{ 128, 1, 1 }, &mm);
                    }
                }
                if (fd.rot_out > 1) {
                    const ua = abi.Hix2FitqUnrotOutArgs{
                        .y_va = out_va,
                        .out_signs_va = fd.out_signs_va,
                        .descs_va = fm.desc_va,
                        .eids_va = 0,
                        .n_rows = m_tokens,
                        .n_cols = fd.r_total,
                        .rot_out = fd.rot_out,
                        .out_stride = fd.r_total,
                        .expert_mod = 1,
                        .is_f32 = 0,
                    };
                    try self.submitKernel(rn.k.fitq.unrot_out, .{ (fd.r_total + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ua);
                }
            },
            .ggml => |gm| {
                const gd = gm.desc;
                const kk = rn.k.ggml.forKind(gd.kind);
                const qa = abi.Hix2GgmlQuantA8Args{
                    .x_va = x_va,
                    .out_i8_va = self.fc_act_i8.va,
                    .out_sc_va = self.fc_act_sc.va,
                    .out_sum_va = self.fc_act_sum.va,
                    .n_rows = m_tokens,
                    .k_cols = gd.k_cols,
                    .swiglu_mode = 0,
                    .x_stride = 0,
                };
                try self.submitKernel(rn.k.ggml.quant_a8, .{ (gd.k_cols / 4 + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, &qa);
                const g_r = (gd.r_total + 63) / 64;
                if (m_tokens <= 4) {
                    const dv = abi.Hix2GgmlGemvA8Args{
                        .x_i8_va = self.fc_act_i8.va,
                        .x_sc_va = self.fc_act_sc.va,
                        .x_sum_va = self.fc_act_sum.va,
                        .desc_va = gm.desc_va,
                        .router_ids_va = 0,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .out_stride = gd.r_total,
                        .expert_mod = 1,
                        .x_src_div = 1,
                        .out_f32 = 0,
                        .use_slc = if (arch_spec.useSlcForMatrix(arch, m_tokens, 4, gd.r_total, gd.k_cols, 72, m_tokens > 1)) 1 else 0,
                    };
                    try self.submitKernel(kk.gemv_a8, .{ g_r, m_tokens, 1 }, .{ 64, 1, 1 }, &dv);
                } else {
                    const mm = abi.Hix2GgmlGemmA8Args{
                        .x_i8_va = self.fc_act_i8.va,
                        .x_sc_va = self.fc_act_sc.va,
                        .x_sum_va = self.fc_act_sum.va,
                        .sorted_ids_va = 0,
                        .cta_info_va = 0,
                        .num_ctas_va = 0,
                        .descs_va = gm.desc_va,
                        .out_va = out_va,
                        .pairs = m_tokens,
                        .x_src_div = 1,
                        .out_stride = gd.r_total,
                        .expert_mod = 1,
                        .out_f32 = 0,
                        .split_k = 0,
                    };
                    if (m_tokens <= 16) {
                        try self.submitKernel(kk.gemm_a8_bm16, .{ 1, (gd.r_total + 127) / 128, 1 }, .{ 128, 1, 1 }, &mm);
                    } else {
                        try self.submitKernel(kk.gemm_a8, .{ (m_tokens + 31) / 32, g_r, 1 }, .{ 128, 1, 1 }, &mm);
                    }
                }
            },
            .f16 => |fm| {
                try rn.launchMatMul(.{ .f16 = fm }, x_va, out_va, m_tokens, false);
            },
        }
    }

    fn submitConvProj(self: *GlimmerDFlash2Runtime, rn: *runner_mod.Runner, m: df_weights.DFlash2Matrix, x_va: u64, out_va: u64, m_tokens: u32) !void {
        switch (m.data) {
            .f16 => |sl| {
                const fa = abi.Hix2Dflash2F16GemmArgs{
                    .x_va = x_va,
                    .w_va = sl.va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = m.rows,
                    .k_cols = m.cols,
                    .ldx = m.cols,
                    .ldo = m.rows,
                    .out_is_f32 = 0,
                    .pad = 0,
                };
                try self.submitKernel(rn.k.dflash2.f16_gemm, .{ (m.rows + 3) / 4, (m_tokens + 7) / 8, 1 }, .{ 128, 1, 1 }, &fa);
            },
            .w8 => |w8| {
                const wa = abi.Hix2Dflash2W8GemmArgs{
                    .x_va = x_va,
                    .w_u8_va = w8.q_u8.va,
                    .w_scale_va = w8.row_scale.va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = m.rows,
                    .k_cols = m.cols,
                    .ldx = m.cols,
                    .ldo = m.rows,
                    .out_is_f32 = 0,
                };
                try self.submitKernel(rn.k.dflash2.w8_gemm, .{ (m.rows + 3) / 4, (m_tokens + 7) / 8, 1 }, .{ 128, 1, 1 }, &wa);
            },
            else => {
                const gm = try convertMat(rn.device, &self.arena, m);
                try self.submitQuantizedMat(rn, gm, x_va, out_va, m_tokens, false);
            },
        }
    }

    pub fn auxStageVas(self: *const GlimmerDFlash2Runtime) []const u64 {
        const S = struct {
            var buf: [runner_mod.MAX_DFLASH2_AUX]u64 = undefined;
        };
        const n = self.cfg.num_target_layers;
        for (0..n) |i| S.buf[i] = self.aux_layer_stages[i].va;
        return S.buf[0..n];
    }

    /// Packs captured per-layer aux states `aux_layer_stages[0..num_aux][0..count * H]` into
    /// interleaved `[count, num_aux * H]` (`aux_hidden_buf`) and updates the DFlash-2 context KV cache.
    pub fn precomputeContextKv(
        self: *GlimmerDFlash2Runtime,
        rn: *runner_mod.Runner,
        seq_idx: usize,
        pos_start: u32,
        count: usize,
    ) !void {
        if (count == 0) return;
        const H: usize = self.cfg.hidden_size;
        const num_aux: usize = self.cfg.num_target_layers;

        var pack_args = abi.Hix2GlimmerPackAuxArgs{
            .src_vas = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
            .dst_va = self.aux_hidden_buf.va,
            .count = @intCast(count),
            .num_aux = @intCast(num_aux),
            .hidden = @intCast(H),
            .pad = 0,
        };
        for (0..num_aux) |k_idx| {
            pack_args.src_vas[k_idx] = self.aux_layer_stages[k_idx].va;
        }
        try self.submitKernel(rn.k.pack_aux_f16, .{ @intCast(count), @intCast(num_aux), 1 }, .{ 256, 1, 1 }, &pack_args);

        const m: u32 = @intCast(count);
        try self.kv_p.ensureRangeAllLayers(seq_idx, pos_start, count);
        try self.kv_p.syncTablesToDevice(self.device, &self.kv_arena);

        try self.submitQuantizedMat(rn, self.fc_mat, self.aux_hidden_buf.va, self.ctx_states.va, m, true);
        const rn_args = abi.Hix2Dflash2RmsNormArgs{
            .x_va = self.ctx_states.va,
            .norm_w_va = self.weights.hidden_norm.va,
            .out_f16_va = self.ctx_normed.va,
            .m_tokens = m,
            .hidden_size = @intCast(H),
            .x_is_f32 = 0,
            .eps = self.cfg.rms_norm_eps,
        };
        try self.submitKernel(rn.k.dflash2.rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, &rn_args);

        for (self.layer_mats, 0..) |*lm, l| {
            const lw = &self.weights.layers[l];
            if (lm.k_proj == .mat and lm.v_proj == .mat and lm.k_proj.mat == .fq4 and lm.v_proj.mat == .fq4) {
                try rn.launchQuantForMat(lm.k_proj.mat, self.ctx_normed.va, m);
                try rn.launchMatPreQuanted(lm.k_proj.mat, self.ctx_normed.va, self.ctx_k.va, m, false, .{ .barrier = true });
                try rn.launchMatPreQuanted(lm.v_proj.mat, self.ctx_normed.va, self.ctx_v.va, m, false, .{ .barrier = true });
            } else {
                try self.submitQuantizedMat(rn, lm.k_proj, self.ctx_normed.va, self.ctx_k.va, m, false);
                try self.submitQuantizedMat(rn, lm.v_proj, self.ctx_normed.va, self.ctx_v.va, m, false);
            }
            const kv_prep = abi.Hix2Dflash2CtxKvPrepArgs{
                .k_in_va = self.ctx_k.va,
                .v_in_va = self.ctx_v.va,
                .k_norm_w_va = lw.k_norm.va,
                .kv_pool_va = self.kv_p.kv_pool_slices[l].va,
                .block_table_va = self.kv_p.blockTableVaForSeq(l, seq_idx),
                .m_tokens = m,
                .pos_start = pos_start,
                .num_kv_heads = self.cfg.num_key_value_heads,
                .head_dim = self.cfg.head_dim,
                .block_size = types.KV_BLOCK_SIZE,
                .window_size = self.cfg.sliding_window,
                .rope_theta = self.cfg.rope_theta,
                .eps = self.cfg.rms_norm_eps,
            };
            try self.submitKernel(rn.k.dflash2.ctx_kv_prep, .{ m, self.cfg.num_key_value_heads, 1 }, .{ 64, 1, 1 }, &kv_prep);
        }
        self.slots[seq_idx].synced_pos = pos_start + count;
    }

    /// Runs the 5-layer parallel DFlash-2 draft block for `anchor_tok` at `pos_start`
    /// and outputs `block_size - 1` (up to `15`) drafted token IDs.
    pub fn draftBlock(
        self: *GlimmerDFlash2Runtime,
        rn: *runner_mod.Runner,
        seq_idx: usize,
        anchor_tok: u32,
        pos_start: u32,
        sampling: api.SamplingParams,
        prng_state: *u64,
        out_draft_toks: []u32,
    ) !usize {
        const M: u32 = self.cfg.block_size;
        const K: u32 = M - 1;
        if (out_draft_toks.len < K) return error.BufferTooSmall;
        const H: u32 = self.cfg.hidden_size;
        const I: u32 = self.cfg.intermediate_size;
        const L: usize = self.cfg.num_hidden_layers;
        const conv_proj_dim: u32 = self.cfg.convProjOutDim();
        const top_k: u32 = self.cfg.selector_top_k;
        const rank: u32 = self.cfg.selector_rank;

        var q_toks: [MAX_GLIMMER_DFLASH2_VERIFY]u32 = undefined;
        q_toks[0] = anchor_tok;
        for (1..M) |qi| q_toks[qi] = self.cfg.mask_token_id;

        const embed_kind: u8 = switch (rn.w.embed) {
            .fq4 => 0,
            .f16 => 1,
            else => 2,
        };
        if (embed_kind < 2) {
            try self.device.copyH2D(self.arena.buf, self.q_tok_ids.offset, std.mem.sliceAsBytes(q_toks[0..M]));
        } else {
            try rn.gatherHostEmbeddings(q_toks[0..M], M);
            try self.device.copyH2D(self.arena.buf, self.q_embed.offset, std.mem.sliceAsBytes(rn.host_embed_stage[0 .. @as(usize, M) * H]));
        }

        try self.kv_p.ensureRangeAllLayers(seq_idx, pos_start, M);
        try self.kv_p.syncTablesToDevice(self.device, &self.kv_arena);

        const is_stoch = (sampling.temperature > 0.0);
        const mode: aql_graph.GraphCaptureMode = if (rn.enforce_zero_eager_decode) .strict_zero_eager else .allow_eager_fallback;
        var sink = try aql_graph.GraphCaptureSink.init(mode, true);
        const key = DraftGraphKey{
            .seq_idx = seq_idx,
            .m_tokens = M,
            .is_stoch = is_stoch,
            .wmma_enabled = rn.wmma_enabled,
            .embed_kind = embed_kind,
        };
        var is_hit = false;
        const ent = try self.graph_cache.acquire(self.allocator, self.device, self.dev_idx, key, &is_hit);
        if (!is_hit) {
            sink.markCaptureStart(&ent.graph);
            try self.device.beginGraphCapture(self.q, &ent.graph);
            errdefer _ = self.device.endGraphCapture(self.q) catch {};

            switch (rn.w.embed) {
                .fq4 => |ed| {
                    const ea = abi.Hix2Fq4EmbedLookupArgs{
                        .packed_va = ed.packed_va,
                        .scale_va = ed.scale_va,
                        .offset_va = ed.offset_va,
                        .ids_va = self.q_tok_ids.va,
                        .out_va = self.q_embed.va,
                        .vocab_size = ed.n_rows,
                        .hidden_size = ed.k_cols,
                        .m_tokens = M,
                        .group_size = ed.group_size,
                        .scale_out = 1.0,
                        .pad = 0,
                    };
                    try self.submitKernel(rn.k.fq4_embed_lookup, .{ M, 1, 1 }, .{ 256, 1, 1 }, &ea);
                },
                .f16 => |emb_va| {
                    const ga = abi.Hix2GlimmerEmbedGatherArgs{
                        .emb_va = emb_va,
                        .ids_va = self.q_tok_ids.va,
                        .out_va = self.q_embed.va,
                        .vocab_size = rn.w.mc.vocab_size,
                        .hidden = H,
                        .m_tokens = M,
                        .pad = 0,
                    };
                    try self.submitKernel(rn.k.embed_gather_f16, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, &ga);
                },
                else => {},
            }

            // Apply MuseGlimmerTextNormedEmbedding's weightless RMSNorm so `resid_f32` matches target hidden scale.
            const emb_norm = abi.Hix2GlimmerRmsNormArgs{
                .x_va = self.q_embed.va,
                .w_va = 0,
                .resid_va = 0,
                .out_va = self.q_embed.va,
                .m_tokens = M,
                .hidden = H,
                .eps = rn.w.mc.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rn.k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, &emb_norm);

        const er_args = abi.Hix2Dflash2EmbedRmsNormArgs{
            .embed_va = self.q_embed.va,
            .norm_w_va = self.weights.layers[0].input_layernorm.va,
            .resid_f32_va = self.q_resid_f32.va,
            .out_f16_va = self.q_h.va,
            .m_tokens = M,
            .hidden_size = H,
            .eps = self.cfg.rms_norm_eps,
            .scale = self.cfg.input_embedding_scale,
        };
        try self.submitKernel(rn.k.dflash2.embed_rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, &er_args);

        const attn_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(self.cfg.head_dim))));
        for (self.layer_mats, 0..) |*lm, l| {
            const lw = &self.weights.layers[l];

            try self.submitConvProj(rn, lm.attn_conv_proj, self.q_h.va, self.q_conv_delta.va, M);
            const ac_prep = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = self.q_h.va,
                .delta_va = self.q_conv_delta.va,
                .base_va = lw.attn_conv_base.va,
                .out_va = self.q_conv_in.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = self.cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = 0,
                .out_is_f32 = 0,
                .pad = 0,
            };
            try self.submitKernel(rn.k.dflash2.grouped_conv, .{ M, 1, 1 }, .{ 256, 1, 1 }, &ac_prep);

            if (M <= 16 and lm.q_proj == .mat and lm.k_proj == .mat and lm.v_proj == .mat and
                runner_mod.Runner.fq4K32Desc(lm.q_proj.mat) != null and
                runner_mod.Runner.fq4K32Desc(lm.k_proj.mat) != null and
                runner_mod.Runner.fq4K32Desc(lm.v_proj.mat) != null)
            {
                try rn.launchQuantForMat(lm.q_proj.mat, self.q_conv_in.va, M);
                try rn.launchFq4MultiPreQuanted(
                    &.{
                        runner_mod.Runner.fq4K32Desc(lm.q_proj.mat).?,
                        runner_mod.Runner.fq4K32Desc(lm.k_proj.mat).?,
                        runner_mod.Runner.fq4K32Desc(lm.v_proj.mat).?,
                    },
                    &.{ self.q_q.va, self.q_k.va, self.q_v.va },
                    M,
                    .{ .barrier = true },
                );
            } else {
                try self.submitQuantizedMat(rn, lm.q_proj, self.q_conv_in.va, self.q_q.va, M, false);
                try self.submitQuantizedMat(rn, lm.k_proj, self.q_conv_in.va, self.q_k.va, M, false);
                try self.submitQuantizedMat(rn, lm.v_proj, self.q_conv_in.va, self.q_v.va, M, false);
            }

            const qkp = abi.Hix2Dflash2QkPrepArgs{
                .q_in_va = self.q_q.va,
                .k_in_va = self.q_k.va,
                .v_in_va = self.q_v.va,
                .q_norm_w_va = lw.q_norm.va,
                .k_norm_w_va = lw.k_norm.va,
                .q_out_va = self.q_q_prep.va,
                .kv_pool_va = self.kv_p.kv_pool_slices[l].va,
                .block_table_va = self.kv_p.blockTableVaForSeq(l, seq_idx),
                .m_tokens = M,
                .pos_start = pos_start,
                .num_q_heads = self.cfg.num_attention_heads,
                .num_kv_heads = self.cfg.num_key_value_heads,
                .head_dim = self.cfg.head_dim,
                .block_size = types.KV_BLOCK_SIZE,
                .window_size = self.cfg.sliding_window,
                .rope_theta = self.cfg.rope_theta,
                .eps = self.cfg.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rn.k.dflash2.qk_prep, .{ M, self.cfg.num_attention_heads + self.cfg.num_key_value_heads, 1 }, .{ 64, 1, 1 }, &qkp);
            if (!is_hit) {
                try ent.graph.recordPatch(0, @offsetOf(abi.Hix2Dflash2QkPrepArgs, "pos_start"), .pos_u32);
            }

            const attn_args = abi.Hix2Dflash2AttnArgs{
                .q_va = self.q_q_prep.va,
                .kv_pool_va = self.kv_p.kv_pool_slices[l].va,
                .block_table_va = self.kv_p.blockTableVaForSeq(l, seq_idx),
                .out_va = self.q_attn_out.va,
                .m_tokens = M,
                .pos_start = pos_start,
                .num_q_heads = self.cfg.num_attention_heads,
                .num_kv_heads = self.cfg.num_key_value_heads,
                .head_dim = self.cfg.head_dim,
                .block_size = types.KV_BLOCK_SIZE,
                .window_size = self.cfg.sliding_window,
                .is_causal = @intFromBool(self.cfg.is_causal),
                .attn_scale = attn_scale,
                .pad = 0,
            };
            try self.submitKernel(rn.k.dflash2.attn, .{ M, self.cfg.num_attention_heads, 1 }, .{ 256, 1, 1 }, &attn_args);
            if (!is_hit) {
                try ent.graph.recordPatch(0, @offsetOf(abi.Hix2Dflash2AttnArgs, "pos_start"), .pos_u32);
            }

            try self.submitQuantizedMat(rn, lm.o_proj, self.q_attn_out.va, self.q_proj_out.va, M, false);
            const ac_fin = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = self.q_proj_out.va,
                .delta_va = self.q_conv_delta.va,
                .base_va = lw.attn_conv_base.va + @as(u64, self.cfg.conv_kernel_size) * @as(u64, H) * 2,
                .out_va = self.q_conv_out_f32.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = self.cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = conv_proj_dim / 2,
                .out_is_f32 = 1,
                .pad = 0,
            };
            try self.submitKernel(rn.k.dflash2.grouped_conv, .{ M, 1, 1 }, .{ 256, 1, 1 }, &ac_fin);

            const pan_args = abi.Hix2Dflash2AddRmsNormArgs{
                .delta_f32_va = self.q_conv_out_f32.va,
                .resid_f32_va = self.q_resid_f32.va,
                .norm_w_va = lw.post_attention_layernorm.va,
                .out_f16_va = self.q_h.va,
                .m_tokens = M,
                .hidden_size = H,
                .eps = self.cfg.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rn.k.dflash2.add_rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, &pan_args);

            try self.submitConvProj(rn, lm.mlp_conv_proj, self.q_h.va, self.q_conv_delta.va, M);
            const mc_prep = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = self.q_h.va,
                .delta_va = self.q_conv_delta.va,
                .base_va = lw.mlp_conv_base.va,
                .out_va = self.q_conv_in.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = self.cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = 0,
                .out_is_f32 = 0,
                .pad = 0,
            };
            try self.submitKernel(rn.k.dflash2.grouped_conv, .{ M, 1, 1 }, .{ 256, 1, 1 }, &mc_prep);

            if (M <= 16 and lm.gate_proj == .mat and lm.up_proj == .mat and
                runner_mod.Runner.fq4K32Desc(lm.gate_proj.mat) != null and
                runner_mod.Runner.fq4K32Desc(lm.up_proj.mat) != null)
            {
                try rn.launchQuantForMat(lm.gate_proj.mat, self.q_conv_in.va, M);
                try rn.launchFq4MultiPreQuanted(
                    &.{
                        runner_mod.Runner.fq4K32Desc(lm.gate_proj.mat).?,
                        runner_mod.Runner.fq4K32Desc(lm.up_proj.mat).?,
                    },
                    &.{ self.q_gate.va, self.q_up.va },
                    M,
                    .{ .barrier = true },
                );
            } else {
                try self.submitQuantizedMat(rn, lm.gate_proj, self.q_conv_in.va, self.q_gate.va, M, false);
                try self.submitQuantizedMat(rn, lm.up_proj, self.q_conv_in.va, self.q_up.va, M, false);
            }

            const sw_args = abi.Hix2Dflash2SwigluArgs{
                .gate_va = self.q_gate.va,
                .up_va = self.q_up.va,
                .out_va = self.q_swiglu.va,
                .n_elems = M * I,
                .pad = 0,
            };
            try self.submitKernel(rn.k.dflash2.swiglu, .{ (M * I + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &sw_args);

            try self.submitQuantizedMat(rn, lm.down_proj, self.q_swiglu.va, self.q_proj_out.va, M, false);
            const mc_fin = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = self.q_proj_out.va,
                .delta_va = self.q_conv_delta.va,
                .base_va = lw.mlp_conv_base.va + @as(u64, self.cfg.conv_kernel_size) * @as(u64, H) * 2,
                .out_va = self.q_conv_out_f32.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = self.cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = conv_proj_dim / 2,
                .out_is_f32 = 1,
                .pad = 0,
            };
            try self.submitKernel(rn.k.dflash2.grouped_conv, .{ M, 1, 1 }, .{ 256, 1, 1 }, &mc_fin);

            const next_nw_va: u64 = if (l + 1 < L) self.weights.layers[l + 1].input_layernorm.va else self.weights.norm.va;
            const nxt_args = abi.Hix2Dflash2AddRmsNormArgs{
                .delta_f32_va = self.q_conv_out_f32.va,
                .resid_f32_va = self.q_resid_f32.va,
                .norm_w_va = next_nw_va,
                .out_f16_va = self.q_h.va,
                .m_tokens = M,
                .hidden_size = H,
                .eps = self.cfg.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernel(rn.k.dflash2.add_rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, &nxt_args);
        }

        // Compute logits for mask positions 1..M-1 using target LM head
        const q_h_masks_va: u64 = self.q_h.va + @as(u64, H) * 2;
        try rn.launchMatMul(rn.w.lm_head, q_h_masks_va, self.draft_logits_f32.va, K, true);

        const V: u32 = rn.w.mc.vocab_size;
        const num_parts: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (V + 1023) / 1024));
        const tk_args = abi.Hix2Dflash2TopkArgs{
            .logits_va = self.draft_logits_f32.va,
            .part_val_va = self.topk_part_val.va,
            .part_idx_va = self.topk_part_idx.va,
            .out_ids_va = self.cand_ids.va,
            .out_vals_va = self.unary_logits.va,
            .vocab_size = V,
            .num_steps = K,
            .num_parts = num_parts,
            .top_k = top_k,
            .output_multiplier = self.cfg.output_multiplier,
            .softcap = self.cfg.final_logit_softcapping,
        };
        try self.submitKernel(rn.k.dflash2.topk16_part, .{ num_parts, K, 1 }, .{ 256, 1, 1 }, &tk_args);
        try self.submitKernel(rn.k.dflash2.topk16_final, .{ 1, K, 1 }, .{ 256, 1, 1 }, &tk_args);

        try self.submitConvProj(rn, self.weights.selector_hidden_proj, q_h_masks_va, self.sel_hidden.va, K);
        const pred_parts = try self.weights.selector_pred_cb.w8Parts();
        const succ_parts = try self.weights.selector_succ_cb.w8Parts();
        const se_args = abi.Hix2Dflash2ScoreEdgesArgs{
            .pred_cb_va = pred_parts.data_va,
            .pred_scale_va = pred_parts.scale_va,
            .succ_cb_va = succ_parts.data_va,
            .succ_scale_va = succ_parts.scale_va,
            .cand_ids_va = self.cand_ids.va,
            .unary_va = self.unary_logits.va,
            .hidden_va = self.sel_hidden.va,
            .out_scores_va = self.edge_scores.va,
            .vocab_size = self.cfg.vocab_size,
            .num_steps = K,
            .top_k = top_k,
            .rank = rank,
            .anchor_tok = anchor_tok,
            .pad = 0,
        };
        try self.submitKernel(rn.k.dflash2.score_edges, .{ K, 1, 1 }, .{ 256, 1, 1 }, &se_args);
        if (!is_hit) {
            try ent.graph.recordPatch(0, @offsetOf(abi.Hix2Dflash2ScoreEdgesArgs, "anchor_tok"), .tok_u32);
        }

        if (!is_stoch) {
            const sw_args = abi.Hix2Dflash2SelectorWalkArgs{
                .scores_va = self.edge_scores.va,
                .cand_ids_va = self.cand_ids.va,
                .out_tokens_va = self.draft_tokens_dev.va,
                .out_realized_va = 0,
                .num_steps = K,
                .top_k = top_k,
                .pad0 = 0,
                .pad1 = 0,
            };
            try self.submitKernel(rn.k.dflash2.selector_walk, .{ 1, 1, 1 }, .{ 32, 1, 1 }, &sw_args);
        }
            try self.device.endGraphCapture(self.q);
        }

        const pos_arr = [_]u32{pos_start};
        const tok_arr = [_]u32{anchor_tok};
        ent.graph.applyPatchContext(.{
            .pos_per_seq = &pos_arr,
            .tok_per_seq = &tok_arr,
        });
        _ = try sink.markReplayed(&ent.graph, !is_hit);
        self.last_draft_mode = .aql_graph_replay;
        try self.device.replayGraph(self.q, &ent.graph, self.sig);
        try self.device.waitSignal(self.q, self.sig, 10_000_000_000);

        if (!is_stoch) {
            try self.device.copyD2H(std.mem.sliceAsBytes(out_draft_toks[0..K]), self.arena.buf, self.draft_tokens_dev.offset);
        } else {
            var host_scores: [MAX_GLIMMER_DFLASH2_DRAFT * MAX_TOPK * MAX_TOPK]f32 = undefined;
            var host_cands: [MAX_GLIMMER_DFLASH2_DRAFT * MAX_TOPK]u32 = undefined;
            const n_cands: usize = @as(usize, K) * @as(usize, top_k);
            const n_scores: usize = n_cands * @as(usize, top_k);
            try self.device.copyD2H(std.mem.sliceAsBytes(host_scores[0..n_scores]), self.arena.buf, self.edge_scores.offset);
            try self.device.copyD2H(std.mem.sliceAsBytes(host_cands[0..n_cands]), self.arena.buf, self.cand_ids.offset);

            var probs: [MAX_TOPK]f64 = undefined;
            var tmp_idx: [MAX_TOPK]usize = undefined;
            var prev_idx: usize = 0;
            for (0..K) |s| {
                const s_row = host_scores[(s * top_k + prev_idx) * top_k ..][0..top_k];
                spec.softmaxTempF64(s_row, @floatCast(sampling.temperature), probs[0..top_k]);
                spec.applyTopKTopP(probs[0..top_k], sampling.top_k, @floatCast(sampling.top_p), tmp_idx[0..top_k]);
                const picked = spec.sampleCategorical(probs[0..top_k], prng_state);
                out_draft_toks[s] = host_cands[s * top_k + picked];
                prev_idx = picked;
            }
        }
        return K;
    }

    pub fn verifyAndCommit(
        self: *GlimmerDFlash2Runtime,
        rn: *runner_mod.Runner,
        seq_idx: usize,
        anchor_tok: u32,
        pos_start: u32,
        sampling: api.SamplingParams,
        prng_state: *u64,
        steer_alpha: ?f32,
        out_emitted: *[MAX_GLIMMER_DFLASH2_VERIFY]u32,
    ) !usize {
        var draft_toks: [MAX_GLIMMER_DFLASH2_DRAFT]u32 = undefined;
        const k_draft = try self.draftBlock(rn, seq_idx, anchor_tok, pos_start, sampling, prng_state, &draft_toks);

        var verify_toks: [MAX_GLIMMER_DFLASH2_VERIFY]u32 = undefined;
        verify_toks[0] = anchor_tok;
        @memcpy(verify_toks[1 .. 1 + k_draft], draft_toks[0..k_draft]);
        const m_verify: usize = 1 + k_draft;

        var target_preds: [MAX_GLIMMER_DFLASH2_VERIFY]u32 = undefined;
        try rn.forwardSingleSeq(
            seq_idx,
            verify_toks[0..m_verify],
            pos_start,
            true,
            true,
            true,
            steer_alpha,
            self.auxStageVas(),
            self.cfg.target_layer_ids[0..self.cfg.num_target_layers],
            target_preds[0..m_verify],
        );

        var accepted: usize = 0;
        var bonus_tok: u32 = target_preds[0];
        if (sampling.temperature <= 0.0) {
            while (accepted < k_draft) : (accepted += 1) {
                if (target_preds[accepted] != draft_toks[accepted]) {
                    bonus_tok = target_preds[accepted];
                    break;
                }
            }
            if (accepted == k_draft) bonus_tok = target_preds[k_draft];
        } else {
            // Sample target token step-by-step against draft tokens under stochastic decoding.
            var step_idx: usize = 0;
            while (step_idx < k_draft) : (step_idx += 1) {
                const u = util.sampling.nextPrngU01(prng_state, @intCast(pos_start + step_idx));
                const sampled = try rn.sampleRow(step_idx, sampling.temperature, sampling.top_p, sampling.top_k, @floatCast(u));
                if (sampled != draft_toks[step_idx]) {
                    bonus_tok = sampled;
                    break;
                }
                accepted += 1;
            }
            if (accepted == k_draft) {
                const u = util.sampling.nextPrngU01(prng_state, @intCast(pos_start + k_draft));
                bonus_tok = try rn.sampleRow(k_draft, sampling.temperature, sampling.top_p, sampling.top_k, @floatCast(u));
            }
        }

        const n_keep: usize = pos_start + 1 + accepted;
        rn.kv_pager.truncateSequence(seq_idx, n_keep);
        self.kv_p.truncateSequence(seq_idx, n_keep);

        // Update DFlash-2 context KV with the 1 + accepted target hidden states verified in this step.
        try self.precomputeContextKv(rn, seq_idx, pos_start, 1 + accepted);

        for (0..accepted) |ai| out_emitted[ai] = draft_toks[ai];
        out_emitted[accepted] = bonus_tok;

        self.total_drafts_proposed += k_draft;
        self.total_drafts_accepted += accepted;
        return accepted + 1;
    }
};
