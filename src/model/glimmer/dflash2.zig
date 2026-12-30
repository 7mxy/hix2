//! Native DFlash-2 (block_size=16, max_draft=15) speculative drafter runtime for Muse-Glimmer-1.5.
//! Supports `fractional_q4` (INT4-assistant), `FITQ-t2` (DFlash2-FITQ-t2), `GGUF` (`dflash-*.gguf`),
//! and FP16/W8 checkpoints with non-causal bidirectional attention (`is_causal = false`),
//! `target_layer_ids = [1, 13, 25, 37, 49]`, `mask_token_id = 201818`, and SWA-2048 drafter KV cache.
//!
//! Shared draft-backbone, context-KV, top-k, selector, and stochastic draft-sampling logic
//! lives in `src/spec/dflash2_core.zig`.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const df_weights = @import("../../loader/dflash2_weights.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const dflash2_core = @import("../../spec/dflash2_core.zig");
const types = @import("types.zig");
const runner_mod = @import("runner.zig");

const Arena = arena_mod.VramArena;
const DraftLogits = dflash2_core.DraftLogitsScratch(arena_mod.VramSlice);
const Backbone = dflash2_core.BackboneScratch(arena_mod.VramSlice);

pub const MAX_GLIMMER_DFLASH2_DRAFT: usize = dflash2_core.MAX_DRAFT_TOKENS;
pub const MAX_GLIMMER_DFLASH2_VERIFY: usize = dflash2_core.MAX_VERIFY_TOKENS;
pub const MAX_TOPK: usize = dflash2_core.MAX_TOPK;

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
    fc_act_i8: arena_mod.VramSlice,
    fc_act_sc: arena_mod.VramSlice,
    fc_act_sum: arena_mod.VramSlice,
    bb: Backbone,
    dl: DraftLogits,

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
                lw.q_proj,        lw.k_proj,  lw.v_proj,    lw.o_proj,
                lw.gate_proj,     lw.up_proj, lw.down_proj, lw.attn_conv_proj,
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
        const TargetV: usize = rn.w.mc.vocab_size;
        const num_aux: usize = cfg.num_target_layers;
        const max_chunk: usize = @max(@as(usize, MAX_GLIMMER_DFLASH2_VERIFY), rn.max_chunk);
        const bb_dims: Backbone.Dims = .{
            .max_chunk = max_chunk,
            .block_size = MAX_GLIMMER_DFLASH2_VERIFY,
            .k_draft = MAX_GLIMMER_DFLASH2_DRAFT,
            .hidden_size = H,
            .intermediate_size = cfg.intermediate_size,
            .q_rows = @as(usize, cfg.num_attention_heads) * cfg.head_dim,
            .kv_rows = @as(usize, cfg.num_key_value_heads) * cfg.head_dim,
            .conv_proj_dim = cfg.convProjOutDim(),
            .selector_top_k = MAX_TOPK,
            .selector_rank = cfg.selector_rank,
        };
        const fc_k: usize = num_aux * H;
        const scratch_bytes: usize =
            num_aux * dflash2_core.alignedScratchBytes(max_chunk * H * 2) +
            dflash2_core.alignedScratchBytes(max_chunk * num_aux * H * 2) +
            dflash2_core.alignedScratchBytes(max_chunk * fc_k) +
            2 * dflash2_core.alignedScratchBytes(max_chunk * @max(@as(usize, 1), fc_k / 32) * 4) +
            Backbone.requiredBytes(bb_dims) +
            DraftLogits.requiredBytes(MAX_GLIMMER_DFLASH2_DRAFT, TargetV) +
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
        const fc_act_i8 = try arena.alloc(max_chunk * fc_k, 256);
        const fc_act_sc = try arena.alloc(max_chunk * @max(@as(usize, 1), fc_k / 32) * 4, 256);
        const fc_act_sum = try arena.alloc(max_chunk * @max(@as(usize, 1), fc_k / 32) * 4, 256);
        const bb = try Backbone.alloc(&arena, bb_dims);
        const dl = try DraftLogits.alloc(&arena, MAX_GLIMMER_DFLASH2_DRAFT, TargetV);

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
            .fc_act_i8 = fc_act_i8,
            .fc_act_sc = fc_act_sc,
            .fc_act_sum = fc_act_sum,
            .bb = bb,
            .dl = dl,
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

    fn submitKernelRaw(self: *GlimmerDFlash2Runtime, kern: hal.KernelDesc, grid: [3]u32, block: [3]u32, arg_bytes: []const u8) !void {
        try self.device.submitKernelEx(self.q, kern, grid, block, 0, arg_bytes, null, .{ .barrier = true });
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
                try self.submitKernelRaw(rn.k.dflash2.w8_gemm, .{ (wm.rows + 3) / 4, (m_tokens + 7) / 8, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&wa));
                return;
            },
            .mat => |m| m,
        };
        if (!use_fc_scratch) {
            try rn.launchMatMul(mat, x_va, out_va, m_tokens, false);
            return;
        }
        // `fc` input width is 5 * hidden_size = 33280 > Runner's single-layer `act_i8`.
        try rn.launchMatMulWithBufs(mat, x_va, out_va, m_tokens, false, .{
            .i8_va = self.fc_act_i8.va,
            .sc_va = self.fc_act_sc.va,
            .sum_va = self.fc_act_sum.va,
        });
    }

    fn submitConvProjMat(self: *GlimmerDFlash2Runtime, rn: *runner_mod.Runner, m: df_weights.DFlash2Matrix, x_va: u64, out_va: u64, m_tokens: u32) !void {
        const hooks = CoreHooks{ .rt = self, .rn = rn, .graph = null };
        if (try dflash2_core.submitDenseMatrix(&hooks, m, x_va, out_va, m_tokens, false, hal.DispatchOpts{ .barrier = true })) return;
        const gm = try convertMat(rn.device, &self.arena, m);
        try self.submitQuantizedMat(rn, gm, x_va, out_va, m_tokens, false);
    }

    const CoreHooks = struct {
        rt: *GlimmerDFlash2Runtime,
        rn: *runner_mod.Runner,
        graph: ?*hal.AqlGraph,

        pub fn pipeOpts(_: *const CoreHooks) hal.DispatchOpts {
            return .{ .barrier = true };
        }

        pub fn submitKernel(self: *const CoreHooks, comptime name: []const u8, grid: [3]u32, block: [3]u32, arg_bytes: []const u8, _: hal.DispatchOpts, _: u32) !void {
            try self.rt.submitKernelRaw(@field(self.rn.k.dflash2, name), grid, block, arg_bytes);
        }

        pub fn submitKernelNoChain(self: *const CoreHooks, comptime name: []const u8, grid: [3]u32, block: [3]u32, arg_bytes: []const u8, _: hal.DispatchOpts) !void {
            try self.rt.submitKernelRaw(@field(self.rn.k.dflash2, name), grid, block, arg_bytes);
        }

        pub fn recordPatch(self: *const CoreHooks, off: usize, kind: aql_graph.PatchKind) !void {
            if (self.graph) |g| try g.recordPatch(0, off, kind);
        }

        pub fn submitCtxKv(self: *const CoreHooks, l: usize, x_va: u64, k_va: u64, v_va: u64, m: u32) !void {
            const lm = &self.rt.layer_mats[l];
            if (lm.k_proj == .mat and lm.v_proj == .mat and lm.k_proj.mat == .fq4 and lm.v_proj.mat == .fq4) {
                try self.rn.launchQuantForMat(lm.k_proj.mat, x_va, m);
                try self.rn.launchMatPreQuanted(lm.k_proj.mat, x_va, k_va, m, false, .{ .barrier = true });
                try self.rn.launchMatPreQuanted(lm.v_proj.mat, x_va, v_va, m, false, .{ .barrier = true });
            } else {
                try self.rt.submitQuantizedMat(self.rn, lm.k_proj, x_va, k_va, m, false);
                try self.rt.submitQuantizedMat(self.rn, lm.v_proj, x_va, v_va, m, false);
            }
        }

        pub fn submitConvProj(self: *const CoreHooks, l: usize, is_mlp: bool, x_va: u64, out_va: u64, m: u32) !void {
            const lm = &self.rt.layer_mats[l];
            try self.rt.submitConvProjMat(self.rn, if (is_mlp) lm.mlp_conv_proj else lm.attn_conv_proj, x_va, out_va, m);
        }

        pub fn submitQkv(self: *const CoreHooks, l: usize, x_va: u64, q_va: u64, k_va: u64, v_va: u64, m: u32) !void {
            const lm = &self.rt.layer_mats[l];
            if (m <= 16 and lm.q_proj == .mat and lm.k_proj == .mat and lm.v_proj == .mat and
                runner_mod.Runner.fq4K32Desc(lm.q_proj.mat) != null and
                runner_mod.Runner.fq4K32Desc(lm.k_proj.mat) != null and
                runner_mod.Runner.fq4K32Desc(lm.v_proj.mat) != null)
            {
                try self.rn.launchQuantForMat(lm.q_proj.mat, x_va, m);
                try self.rn.launchFq4MultiPreQuanted(
                    &.{
                        runner_mod.Runner.fq4K32Desc(lm.q_proj.mat).?,
                        runner_mod.Runner.fq4K32Desc(lm.k_proj.mat).?,
                        runner_mod.Runner.fq4K32Desc(lm.v_proj.mat).?,
                    },
                    &.{ q_va, k_va, v_va },
                    m,
                    .{ .barrier = true },
                );
            } else {
                try self.rt.submitQuantizedMat(self.rn, lm.q_proj, x_va, q_va, m, false);
                try self.rt.submitQuantizedMat(self.rn, lm.k_proj, x_va, k_va, m, false);
                try self.rt.submitQuantizedMat(self.rn, lm.v_proj, x_va, v_va, m, false);
            }
        }

        pub fn submitFusedQkv(_: *const CoreHooks, _: usize, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u32, _: u32) !void {
            unreachable;
        }

        pub fn submitOProj(self: *const CoreHooks, l: usize, x_va: u64, out_va: u64, m: u32) !void {
            try self.rt.submitQuantizedMat(self.rn, self.rt.layer_mats[l].o_proj, x_va, out_va, m, false);
        }

        pub fn submitGateUp(self: *const CoreHooks, l: usize, x_va: u64, gate_va: u64, up_va: u64, m: u32) !void {
            const lm = &self.rt.layer_mats[l];
            if (m <= 16 and lm.gate_proj == .mat and lm.up_proj == .mat and
                runner_mod.Runner.fq4K32Desc(lm.gate_proj.mat) != null and
                runner_mod.Runner.fq4K32Desc(lm.up_proj.mat) != null)
            {
                try self.rn.launchQuantForMat(lm.gate_proj.mat, x_va, m);
                try self.rn.launchFq4MultiPreQuanted(
                    &.{
                        runner_mod.Runner.fq4K32Desc(lm.gate_proj.mat).?,
                        runner_mod.Runner.fq4K32Desc(lm.up_proj.mat).?,
                    },
                    &.{ gate_va, up_va },
                    m,
                    .{ .barrier = true },
                );
            } else {
                try self.rt.submitQuantizedMat(self.rn, lm.gate_proj, x_va, gate_va, m, false);
                try self.rt.submitQuantizedMat(self.rn, lm.up_proj, x_va, up_va, m, false);
            }
        }

        pub fn submitFusedGateUp(_: *const CoreHooks, _: usize, _: u64, _: u64, _: u64, _: u64, _: u64, _: u32, _: u32) !void {
            unreachable;
        }

        pub fn submitDownProj(self: *const CoreHooks, l: usize, x_va: u64, out_va: u64, m: u32) !void {
            try self.rt.submitQuantizedMat(self.rn, self.rt.layer_mats[l].down_proj, x_va, out_va, m, false);
        }
    };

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
            .src_vas = @splat(0),
            .dst_va = self.aux_hidden_buf.va,
            .count = @intCast(count),
            .num_aux = @intCast(num_aux),
            .hidden = @intCast(H),
            .pad = 0,
        };
        for (0..num_aux) |k_idx| pack_args.src_vas[k_idx] = self.aux_layer_stages[k_idx].va;
        try self.submitKernelRaw(rn.k.pack_aux_f16, .{ @intCast(count), @intCast(num_aux), 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&pack_args));

        const m: u32 = @intCast(count);
        try self.kv_p.ensureRangeAllLayers(seq_idx, pos_start, count);
        try self.kv_p.syncTablesToDevice(self.device, &self.kv_arena);

        try self.submitQuantizedMat(rn, self.fc_mat, self.aux_hidden_buf.va, self.bb.ctx_states.va, m, true);
        const hooks = CoreHooks{ .rt = self, .rn = rn, .graph = null };
        try dflash2_core.submitContextKvProjection(
            &hooks,
            &self.cfg,
            self.weights.hidden_norm.va,
            self.weights.layers,
            &self.kv_p,
            &self.bb,
            seq_idx,
            pos_start,
            m,
            types.KV_BLOCK_SIZE,
        );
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
        const top_k: u32 = self.cfg.selector_top_k;

        var q_toks: [MAX_GLIMMER_DFLASH2_VERIFY]u32 = undefined;
        dflash2_core.fillQueryTokens(&q_toks, anchor_tok, M, self.cfg.mask_token_id);

        const embed_kind: u8 = switch (rn.w.embed) {
            .fq4 => 0,
            .f16 => 1,
            else => 2,
        };
        if (embed_kind < 2) {
            try self.device.copyH2D(self.arena.buf, self.bb.q_tok_ids.offset, std.mem.sliceAsBytes(q_toks[0..M]));
        } else {
            try rn.gatherHostEmbeddings(q_toks[0..M], M);
            try self.device.copyH2D(self.arena.buf, self.bb.q_embed.offset, std.mem.sliceAsBytes(rn.host_embed_stage[0 .. @as(usize, M) * H]));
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
                        .ids_va = self.bb.q_tok_ids.va,
                        .out_va = self.bb.q_embed.va,
                        .vocab_size = ed.n_rows,
                        .hidden_size = ed.k_cols,
                        .m_tokens = M,
                        .group_size = ed.group_size,
                        .scale_out = 1.0,
                        .pad = 0,
                    };
                    try self.submitKernelRaw(rn.k.fq4_embed_lookup, .{ M, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&ea));
                },
                .f16 => |emb_va| {
                    const ga = abi.Hix2GlimmerEmbedGatherArgs{
                        .emb_va = emb_va,
                        .ids_va = self.bb.q_tok_ids.va,
                        .out_va = self.bb.q_embed.va,
                        .vocab_size = rn.w.mc.vocab_size,
                        .hidden = H,
                        .m_tokens = M,
                        .pad = 0,
                    };
                    try self.submitKernelRaw(rn.k.embed_gather_f16, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&ga));
                },
                else => {},
            }

            // Apply MuseGlimmerTextNormedEmbedding's weightless RMSNorm so `resid_f32` matches target hidden scale.
            const emb_norm = abi.Hix2GlimmerRmsNormArgs{
                .x_va = self.bb.q_embed.va,
                .w_va = 0,
                .resid_va = 0,
                .out_va = self.bb.q_embed.va,
                .m_tokens = M,
                .hidden = H,
                .eps = rn.w.mc.rms_norm_eps,
                .pad = 0,
            };
            try self.submitKernelRaw(rn.k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&emb_norm));

            const hooks = CoreHooks{ .rt = self, .rn = rn, .graph = &ent.graph };
            try dflash2_core.submitDraftBackbone(
                &hooks,
                &self.cfg,
                self.weights.layers,
                self.weights.norm.va,
                &self.kv_p,
                &self.bb,
                seq_idx,
                pos_start,
                types.KV_BLOCK_SIZE,
                false,
            );

            // Compute logits for mask positions 1..M-1 using target LM head
            const q_h_masks_va: u64 = self.bb.q_h.va + @as(u64, H) * 2;
            try rn.launchMatMul(rn.w.lm_head, q_h_masks_va, self.dl.draft_logits_f32.va, K, true);
            try dflash2_core.submitTopk16(
                &hooks,
                &self.dl,
                rn.w.mc.vocab_size,
                K,
                top_k,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
            );
            try self.submitConvProjMat(rn, self.weights.selector_hidden_proj, q_h_masks_va, self.bb.sel_hidden.va, K);
            const pred_parts = try self.weights.selector_pred_cb.w8Parts();
            const succ_parts = try self.weights.selector_succ_cb.w8Parts();
            try dflash2_core.submitSelectorEdgesAndWalk(
                &hooks,
                pred_parts.data_va,
                pred_parts.scale_va,
                succ_parts.data_va,
                succ_parts.scale_va,
                self.dl.cand_ids.va,
                self.dl.unary_logits.va,
                self.bb.sel_hidden.va,
                self.bb.edge_scores.va,
                self.bb.draft_tokens_dev.va,
                self.cfg.vocab_size,
                K,
                top_k,
                self.cfg.selector_rank,
                anchor_tok,
                is_stoch,
            );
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
            try self.device.copyD2H(std.mem.sliceAsBytes(out_draft_toks[0..K]), self.arena.buf, self.bb.draft_tokens_dev.offset);
        } else {
            var host_scores: [MAX_GLIMMER_DFLASH2_DRAFT * MAX_TOPK * MAX_TOPK]f32 = undefined;
            var host_cands: [MAX_GLIMMER_DFLASH2_DRAFT * MAX_TOPK]u32 = undefined;
            const n_cands: usize = @as(usize, K) * @as(usize, top_k);
            const n_scores: usize = n_cands * @as(usize, top_k);
            try self.device.copyD2H(std.mem.sliceAsBytes(host_scores[0..n_scores]), self.arena.buf, self.bb.edge_scores.offset);
            try self.device.copyD2H(std.mem.sliceAsBytes(host_cands[0..n_cands]), self.arena.buf, self.dl.cand_ids.offset);
            dflash2_core.sampleDraftFromHostScores(
                host_scores[0..n_scores],
                host_cands[0..n_cands],
                K,
                top_k,
                sampling.temperature,
                sampling.top_k,
                sampling.top_p,
                prng_state,
                out_draft_toks[0..K],
                null,
            );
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
            const vr = spec.driver.verifyGreedyPreds(draft_toks[0..k_draft], target_preds[0..m_verify]);
            accepted = vr.n_accepted;
            bonus_tok = vr.bonus_or_fix_tok;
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

        _ = spec.driver.copyEmittedTokens(draft_toks[0..k_draft], accepted, bonus_tok, out_emitted);

        self.total_drafts_proposed += k_draft;
        self.total_drafts_accepted += accepted;
        return accepted + 1;
    }
};
