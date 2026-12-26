//! Forward pass, AQL decode graph capture/replay, KvPager execution,
//! GLP v1-v4 hook dispatch, and logits/sampling runner for Muse-Glimmer-1.5.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const model_config = @import("../../loader/model_config.zig");
const fitq2 = @import("../../loader/fitq2.zig");
const ggml_quant = @import("../../loader/ggml_quant.zig");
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
    steer_enabled: bool,
    want_logits: bool,
    sample_all_rows: bool,
    capture_aux: bool,
    attn_splits: u32,
};

const GlimmerGraphCache = aql_graph.AqlGraphCache(GlimmerGraphKey, 8, 768 * 1024);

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
    mlp_gate: arena_mod.VramSlice,
    mlp_up: arena_mod.VramSlice,
    mlp_hid: arena_mod.VramSlice,
    ffn_out: arena_mod.VramSlice,
    act_i8: arena_mod.VramSlice,
    act_sc: arena_mod.VramSlice,
    act_sum: arena_mod.VramSlice,
    dense_partial: arena_mod.VramSlice,
    attn_partial: arena_mod.VramSlice,
    batch_bt: arena_mod.VramSlice,
    batch_pos: arena_mod.VramSlice,
    logits: arena_mod.VramSlice,
    argmax_part_val: arena_mod.VramSlice,
    argmax_part_idx: arena_mod.VramSlice,
    argmax_tp_val: arena_mod.VramSlice,
    argmax_tp_idx: arena_mod.VramSlice,
    out_tok: arena_mod.VramSlice,

    pub fn alloc(arena: *Arena, mc: *const model_config.ModelConfig, max_m: u32) !Scratch {
        const m: usize = @max(@as(usize, 16), max_m);
        const H: usize = mc.hidden_size;
        const I: usize = mc.intermediate_size;
        const Q: usize = @as(usize, mc.num_attention_heads) * mc.head_dim;
        const KV: usize = @as(usize, mc.num_key_value_heads) * mc.head_dim;
        const V: usize = mc.vocab_size;
        const max_k: usize = @max(H, @max(I, Q));
        const sc_elems: usize = @max(@as(usize, 1), max_k / 32);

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
            .mlp_gate = try arena.alloc(m * I * 2, 256),
            .mlp_up = try arena.alloc(m * I * 2, 256),
            .mlp_hid = try arena.alloc(m * I * 2, 256),
            .ffn_out = try arena.alloc(m * H * 2, 256),
            .act_i8 = try arena.alloc(m * max_k, 256),
            .act_sc = try arena.alloc(m * sc_elems * 4, 256),
            .act_sum = try arena.alloc(m * sc_elems * 4, 256),
            .dense_partial = try arena.alloc(16 * 1024 * 1024, 256),
            .attn_partial = try arena.alloc(@as(usize, MAX_LOGIT_ROWS) * mc.num_attention_heads * MAX_ATTN_SPLITS * (mc.head_dim + 2) * 4, 256),
            .batch_bt = try arena.alloc(@as(usize, mc.num_hidden_layers) * types.max_batch_slots * 8, 256),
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
    scratch: Scratch,
    graph_cache: GlimmerGraphCache = .{},

    host_embed_stage: []u16,
    steer: ?types.GlimmerSteerRuntime = null,
    steer_sum_f32: ?arena_mod.VramSlice = null,
    arena_steer: ?Arena = null,

    last_decode_mode: ?aql_graph.DecodeDispatchMode = null,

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
        const info = try weights_mod.readVramInfo(allocator, io, spec_path);
        const wmma_enabled = try cfgm.resolveWmmaEnabled(device.gfxTarget(dev_idx), ecfg.wmma_mode);

        const eff_host_embed = ecfg.host_embed orelse info.host_embed_recommended;
        const est_w = if (eff_host_embed) info.weights_host_embed_bytes else info.weights_dev_embed_bytes;
        const w_budget: usize = @intCast(std.mem.alignForward(u64, @max(est_w, 256 * 1024 * 1024) + 32 * 1024 * 1024, 4096));
        var transferred_to_rn = false;
        var arena_w = try Arena.init(device, dev_idx, w_budget, mem_kind);
        errdefer if (!transferred_to_rn) arena_w.deinit(device);

        var w = try weights_mod.Weights.loadFromSpec(allocator, io, device, &arena_w, spec_path, ecfg.host_embed);
        errdefer if (!transferred_to_rn) w.deinit();

        const scratch_bytes = types.estimateScratchVramBytes(&w.mc, ecfg.max_chunk);
        var arena_scratch = try Arena.init(device, dev_idx, @intCast(scratch_bytes), mem_kind);
        errdefer if (!transferred_to_rn) arena_scratch.deinit(device);

        const scratch = try Scratch.alloc(&arena_scratch, &w.mc, ecfg.max_chunk);

        var specs_buf: [128]kv_pager.KvLayerSpec = undefined;
        const specs = types.buildKvLayerSpecs(&w.mc, &specs_buf);
        const kv_est = types.estimateKvBytes(&w.mc, ecfg.kv_mode, ecfg.max_seq_len, ecfg.max_active_seqs);
        const eff_global_blocks = @max(kv_est.global_blocks, kv_global_blocks);
        const eff_kv_bytes = kv_est.swa_bytes + @as(u64, eff_global_blocks) * kv_est.global_per_block_bytes + 8 * 1024 * 1024;
        var arena_kv = try Arena.init(device, dev_idx, @intCast(eff_kv_bytes), mem_kind);
        errdefer if (!transferred_to_rn) arena_kv.deinit(device);

        var pager = try kv_pager.KvPager.init(
            allocator,
            device,
            &arena_kv,
            ecfg.kv_mode,
            specs,
            ecfg.max_active_seqs,
            eff_global_blocks,
            ecfg.max_seq_len,
            w.mc.num_key_value_heads,
            w.mc.head_dim,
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
            .scratch = scratch,
            .host_embed_stage = host_embed_stage,
        };
        transferred_to_rn = true;
        errdefer rn.deinit();

        if (ecfg.steer_file) |sf| {
            try rn.attachSteer(io, sf, ecfg.steer_alpha, ecfg.steer_layers, ecfg.steer_allow_hook_mismatch);
        }
        return rn;
    }

    pub fn deinit(self: *Runner) void {
        self.graph_cache.deinit();
        if (self.steer) |*sr| sr.deinit();
        if (self.arena_steer) |*as| as.deinit(self.device);
        self.allocator.free(self.host_embed_stage);
        self.allocator.free(self.hsaco_dir);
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
            .fq4, .f16 => return,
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
                    try self.submitKernel(self.k.fitq2.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, &qa, .{ .barrier = true });
                } else {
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
                try hi2_v7_loader.launchFwhtQuantI8(
                    self.device,
                    self.q,
                    kv7,
                    x_va,
                    v7.inv_col_scale_va,
                    bufs.i8_va,
                    bufs.sc_va,
                    m_tokens,
                    v7.cols,
                    v7.rot_in,
                    v7.col_seed,
                    .{ .barrier = true },
                );
            },
            .ggml => |gm| {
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
        const arch = arch_spec.specForGfxTarget(self.device.gfxTarget(self.dev_idx));
        switch (mat) {
            .fq4 => |d| {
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
                if (if (is_v2) !self.k.fitq2.loaded else !self.k.fitq.loaded) return error.MissingKernelModule;
                const fk = if (is_v2) self.k.fitq2.forCode(fd.code) else self.k.fitq.forCode(fd.code);
                const unrot_k = if (is_v2) self.k.fitq2.unrot_out else self.k.fitq.unrot_out;
                const g_r = (fd.r_total + 63) / 64;
                if (m_tokens <= 4) {
                    const use_sk4 = (fd.r_total <= 32768 and (fd.r_total % 64) == 0);
                    const bpw_x16 = fitqBpwX16(is_v2, fd.code);
                    const use_slc: u32 = if (is_v2 and arch.l3_infinity_cache_mb == 0)
                        0
                    else if (arch_spec.useSlcForMatrix(arch, m_tokens, 4, fd.r_total, fd.k_cols, bpw_x16, m_tokens > 1))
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
                        .out_stride = fd.r_total,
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
                        .out_stride = fd.r_total,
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
                        .is_f32 = @intFromBool(out_f32),
                    };
                    try self.submitKernel(unrot_k, .{ (fd.r_total + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ua, .{ .barrier = true });
                }
            },
            .hi2v7 => |v7| {
                const kv7 = self.k.hi2_v7 orelse return error.MissingHi2V7Kernels;
                const tile_bm: u32 = if (m_tokens < 4) 4 else 16;
                const use_slc = arch_spec.useSlcForMatrix(arch, m_tokens, tile_bm, v7.rows, v7.cols, 64, m_tokens > 1);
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

    pub fn fitqBpwX16(is_v2: bool, code: u32) u32 {
        if (!is_v2) return 64;
        if (code >= abi.HIX2_FITQ_CODE_V2_BASE and code < abi.HIX2_FITQ_CODE_V2_PLAIN8) {
            const c: fitq2.Code = @fromBackingInt(@intCast(@as(u8, @intCast(code - abi.HIX2_FITQ_CODE_V2_BASE))));
            return @as(u32, c.spec().quarter_bits) * 4;
        }
        return 128;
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
        fitq2_gemm_bm16,
        fitq2_gemm_bm32,
        fitq2_gemm_bm64,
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
                if (m_tokens <= 4) {
                    const use_sk4 = (fd.r_total <= 32768 and (fd.r_total % 64) == 0);
                    break :blk if (is_v2) (if (use_sk4) .fitq2_gemv_sk4 else .fitq2_gemv) else (if (use_sk4) .fitq1_gemv_sk4 else .fitq1_gemv);
                }
                if (m_tokens <= 16) break :blk if (is_v2) .fitq2_gemm_bm16 else .fitq1_gemm_bm16;
                if (m_tokens <= 32) break :blk if (is_v2) .fitq2_gemm_bm32 else .fitq1_gemm_bm32;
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

    pub fn canShareActivationQuant(a: types.Mat, b: types.Mat) bool {
        if (@as(std.meta.Tag(types.Mat), a) != @as(std.meta.Tag(types.Mat), b)) return false;
        return switch (a) {
            .fq4 => |da| da.k_cols == b.fq4.k_cols and da.group_size == b.fq4.group_size,
            .fitq => |fa| fa.isFitq2() == b.fitq.isFitq2() and fa.desc.k_cols == b.fitq.desc.k_cols and fa.desc.rot_in == b.fitq.desc.rot_in and fa.desc.sign_in_va == b.fitq.desc.sign_in_va,
            .hi2v7 => |va| va.cols == b.hi2v7.cols and va.rot_in == b.hi2v7.rot_in and va.inv_col_scale_va == b.hi2v7.inv_col_scale_va and va.col_seed == b.hi2v7.col_seed,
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
        try sr.glp_rt.submitSite(
            self.q,
            active_graph,
            capturing,
            ctx,
            site,
            @intCast(layer_idx),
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

    fn computeGlimmerAttnSplits(self: *const Runner, m_tokens: u32, kv_len_hint: u32, is_batched: bool) u32 {
        const arch = arch_spec.specForGfxTarget(self.device.gfxTarget(self.dev_idx));
        const cu_count = prefill_heuristics.cuCount(self.device, self.dev_idx);
        const mc = &self.w.mc;
        const head_group: u32 = mc.num_attention_heads / @max(@as(u32, 1), mc.num_key_value_heads);
        const use_tiled_attn: bool = (!is_batched and m_tokens > 8 and (64 % head_group) == 0);
        const br: u32 = if (use_tiled_attn) selectTiledAttnLayout(self.wmma_enabled, m_tokens, head_group).bq else 1;
        const rec_bytes: u64 = @intCast(kv_pager.headRecordBytes(self.kv_mode, mc.head_dim));
        const kv_bytes_per_key: u64 = 2 * @as(u64, mc.num_key_value_heads) * rec_bytes;
        return prefill_heuristics.computeAttnSplitsForArch(
            arch,
            cu_count,
            m_tokens,
            br,
            mc.num_key_value_heads,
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

    fn encodeForwardBody(
        self: *Runner,
        seq_idx: usize,
        is_batched: bool,
        batch_pos_va: u64,
        pos_start: u32,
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
    ) !void {
        const mc = &self.w.mc;
        const H = mc.hidden_size;
        const Q_heads = mc.num_attention_heads;
        const KV_heads = mc.num_key_value_heads;
        const hd = mc.head_dim;
        const I = mc.intermediate_size;
        const V = mc.vocab_size;

        // Gather embeddings on GPU if .fq4 or .f16 (host embeds already copied into h_resid),
        // then apply MuseGlimmerTextNormedEmbedding's weightless RMSNorm in-place.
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

        const kv_mode_u32: u32 = if (self.kv_mode == .int8_per32) 1 else 0;
        const head_group: u32 = Q_heads / KV_heads;
        const is_onepass_masked: bool = (onepass_opt != null and onepass_opt.?.draft_len > 0);
        const use_tiled_attn: bool = (!is_batched and !is_onepass_masked and m_tokens > 8 and (64 % head_group) == 0);
        const attn_splits: u32 = if (is_onepass_masked)
            self.computeGlimmerAttnSplits(1, kv_len_hint, true)
        else
            self.computeGlimmerAttnSplits(m_tokens, kv_len_hint, is_batched);

        var aux_cursor: usize = 0;
        for (self.w.layers, 0..) |*lw, li| {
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
                .pos_start = pos_start,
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
            if (is_onepass_masked) {
                const op = onepass_opt.?;
                const qkp_op = abi.Hix2GlimmerQkPrepOnePassArgs{
                    .base = qkp,
                    .rope_pos_va = op.rope_pos_va,
                    .pad = 0,
                };
                try self.submitKernel(self.k.qk_prep_onepass orelse return error.MissingGlimmerOnePassQkPrepKernel, .{ m_tokens, Q_heads + KV_heads, 1 }, .{ 64, 1, 1 }, &qkp_op, .{ .barrier = true });
                if (capturing and !is_batched) {
                    if (active_graph) |g| {
                        try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerQkPrepOnePassArgs, "base") + @offsetOf(abi.Hix2GlimmerQkPrepArgs, "pos_start"), .pos_u32);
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
                .start_pos = pos_start,
                .n_q = Q_heads,
                .n_kv = KV_heads,
                .head_dim = hd,
                .window = lw.window_size,
                .m_tokens = m_tokens,
                .n_splits = attn_splits,
                .kv_mode = kv_mode_u32,
                .kv_ring_slots = lw.kv_ring_slots,
            };
            if (use_tiled_attn) {
                const G = Q_heads / KV_heads;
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
                            try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), .pos_u32);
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
                            try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), .pos_u32);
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
                        try g.recordPatch(0, @offsetOf(abi.Hix2GlimmerAttnArgs, "start_pos"), .pos_u32);
                    }
                }
                try self.submitKernel(self.k.attn_combine, .{ m_tokens, Q_heads, 1 }, .{ 32, 1, 1 }, &aa, .{ .barrier = true });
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
            try self.submitSteerSite(steer_ctx_opt, active_graph, capturing, .attn_out_pre_residual, li, m_tokens, self.scratch.ffn_out.va, .f16);

            const ffn_all_fq4 = (lw.mlp_gate == .fq4 and lw.mlp_up == .fq4 and (H & 255) == 0);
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
                try self.launchMatMul(lw.mlp_gate, self.scratch.h_norm.va, self.scratch.mlp_gate.va, m_tokens, false);
                if (canShareActivationQuant(lw.mlp_gate, lw.mlp_up)) {
                    try self.launchMatPreQuanted(lw.mlp_up, self.scratch.h_norm.va, self.scratch.mlp_up.va, m_tokens, false, .{ .barrier = false });
                } else {
                    try self.launchMatMul(lw.mlp_up, self.scratch.h_norm.va, self.scratch.mlp_up.va, m_tokens, false);
                }
            }

            if (lw.mlp_down == .fq4 and (I & 255) == 0) {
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
                while (aux_cursor < target_layers.len and aux_cursor < auxs.len and target_layers[aux_cursor] == @as(u32, @intCast(li))) {
                    const count_u32: u32 = @intCast((@as(usize, m_tokens) * H * 2) / 4);
                    const cp = abi.Hix2CopyBytesU32Args{
                        .src_va = self.scratch.h_resid.va,
                        .dst_va = auxs[aux_cursor],
                        .count_u32 = count_u32,
                        .pad = 0,
                    };
                    try self.submitKernel(self.k.copy_bytes_u32, .{ @min(@as(u32, 256), (count_u32 + 1023) / 1024), 1, 1 }, .{ 256, 1, 1 }, &cp, .{ .barrier = true });
                    aux_cursor += 1;
                }
            }
        }

        // 10) Final norm + lm_head + output_multiplier * softcap + greedy argmax
        if (want_logits) {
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
                        .out_tok_va = self.scratch.out_tok.va + @as(u64, si) * 4,
                        .out_val_va = self.scratch.argmax_tp_val.va + @as(u64, si) * 4,
                        .num_parts = n_parts,
                        .pad = 0,
                    };
                    try self.submitKernel(self.k.argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &fa, .{ .barrier = true });
                }
            }
        }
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
        const m_tokens: u32 = @intCast(toks.len);
        if (m_tokens == 0) return;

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
        const attn_splits: u32 = self.computeGlimmerAttnSplits(m_tokens, kv_len_hint, false);
        const can_graph = is_decode_step and m_tokens <= MAX_LOGIT_ROWS;
        const mode: aql_graph.GraphCaptureMode = if (self.enforce_zero_eager_decode) .strict_zero_eager else .allow_eager_fallback;

        if (is_decode_step) {
            var sink = try aql_graph.GraphCaptureSink.init(mode, can_graph);
            if (can_graph) {
                const key = GlimmerGraphKey{
                    .m_tokens = m_tokens,
                    .seq_idx = seq_idx,
                    .is_batched = false,
                    .wmma_enabled = self.wmma_enabled,
                    .kv_mode = self.kv_mode,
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
            m_tokens,
            pos_start + m_tokens,
            want_logits,
            sample_all_rows,
            steer_ctx_opt,
            null,
            false,
            capture_aux_vas,
            target_layers,
            null,
            null,
        );
        try self.syncQueue();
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
        const m_tokens: u32 = @intCast(seq_indices.len);
        if (m_tokens == 0 or m_tokens > types.max_batch_slots) return error.InvalidBatchSize;

        const n_layers = self.w.layers.len;
        const bt_host = try self.allocator.alloc(u64, n_layers * types.max_batch_slots);
        defer self.allocator.free(bt_host);
        @memset(bt_host, 0);

        var max_pos: u32 = 1;
        for (seq_indices, 0..) |si, i| {
            try self.kv_pager.ensureRangeAllLayers(si, pos_arr[i], 1);
            if (pos_arr[i] + 1 > max_pos) max_pos = pos_arr[i] + 1;
            for (0..n_layers) |li| {
                bt_host[li * types.max_batch_slots + i] = self.kv_pager.blockTableVaForSeq(li, si);
            }
        }
        try self.kv_pager.syncTablesToDevice(self.device, &self.arena_kv);

        try self.device.copyH2D(self.arena_scratch.buf, self.scratch.batch_bt.offset, std.mem.sliceAsBytes(bt_host));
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
    var m_v7_draft = m_v7_a;
    m_v7_draft.hi2v7.uniform_cid = hi2_v7.V7_DRAFT_U2_CODE_ID;

    try std.testing.expect(!Runner.canShareActivationQuant(m_fitq1, m_fitq2));
    try std.testing.expect(Runner.canShareActivationQuant(m_fitq2, m_fitq2));
    try std.testing.expect(Runner.canShareActivationQuant(m_v7_a, m_v7_a));
    try std.testing.expect(!Runner.canShareActivationQuant(m_v7_a, m_v7_diff_ics));
    try std.testing.expect(!Runner.canShareActivationQuant(m_v7_a, m_fitq2));

    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq1_gemv_sk4, Runner.selectMatDispatchRoute(m_fitq1, 1));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemv_sk4, Runner.selectMatDispatchRoute(m_fitq2, 1));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemm_bm16, Runner.selectMatDispatchRoute(m_fitq2, 8));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemm_bm32, Runner.selectMatDispatchRoute(m_fitq2, 24));
    try std.testing.expectEqual(Runner.MatDispatchRoute.fitq2_gemm_bm64, Runner.selectMatDispatchRoute(m_fitq2, 128));
    try std.testing.expectEqual(Runner.MatDispatchRoute.hi2v7_gemv, Runner.selectMatDispatchRoute(m_v7_a, 1));
    try std.testing.expectEqual(Runner.MatDispatchRoute.hi2v7_gemm, Runner.selectMatDispatchRoute(m_v7_a, 4));
    try std.testing.expectEqual(Runner.MatDispatchRoute.hi2v7_gemv, Runner.selectMatDispatchRoute(m_v7_draft, 16));
}
