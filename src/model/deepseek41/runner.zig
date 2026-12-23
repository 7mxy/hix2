//! DeepSeek-V4.1-Flash Metal forward runner: prefill (two-pass NAX matmul2d) +
//! decode (SIMD32 GEMV + zero-eager `AqlGraph` Metal replay).

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");
const ds41_cfg = @import("config.zig");
const engram_mod = @import("engram.zig");
const mtp_mod = @import("mtp.zig");
const weights_mod = @import("weights.zig");
const test_ops = @import("test_ops.zig");

const VramArena = arena_mod.VramArena;
const VramSlice = arena_mod.VramSlice;

const Hix2Ds41Bf16GemvArgs = extern struct {
    x_va: u64,
    w_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    w_is_bf16: u32,
    out_f32: u32,
    pad0: u32 = 0,
};

pub const RunnerConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 2048,
    prefill_nax_min_m: u32 = 16,
    nax_row_chunk: u32 = 5120,
    allow_no_engram: bool = false,
};

pub fn validateEngramSupport(mc: *const model_config.ModelConfig, allow_no_engram: bool) !void {
    if (allow_no_engram) return;
    if (mc.engram_layer_mask != 0 or mc.engram_layer_ids_len > 0) {
        const max_ngram = if (mc.engram_max_ngram_size > 0) mc.engram_max_ngram_size else ds41_cfg.DeepSeek41Defaults.engram_max_ngram_size;
        const n_heads = if (mc.engram_n_heads > 0) mc.engram_n_heads else ds41_cfg.DeepSeek41Defaults.engram_n_heads;
        const head_dim = if (mc.engram_head_dim > 0) mc.engram_head_dim else ds41_cfg.DeepSeek41Defaults.engram_head_dim;
        if (max_ngram < 2 or n_heads == 0 or
            head_dim == 0 or (head_dim % 32) != 0)
        {
            return error.UnsupportedEngramLayers;
        }
    }
}

pub fn validateRunnerConfig(mc: *const model_config.ModelConfig, allow_no_engram: bool) !void {
    if (!mc.quant_format.isHi2V6() and !mc.quant_format.isMxfp()) {
        return error.UnsupportedQuantMethod;
    }
    try validateEngramSupport(mc, allow_no_engram);
    if (mc.n_routed_experts > 512) {
        return error.UnsupportedModelDimensions;
    }
    for (0..mc.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        if (ds41_cfg.isKvSourceLayer(mc, l)) {
            const r = ds41_cfg.compressRatioAt(mc, l);
            if (r != 1 and r != 2) return error.UnsupportedModelDimensions;
        }
    }
}

pub const KvState = struct {
    arena: VramArena,
    window_va: u64,       // [n_layers, window_cap, kv_dim] f16
    main_kv_vas: [16]u64,  // [owner][cap, kv_dim] f16
    index_k_vas: [16]u64,  // [owner][cap, idx_dim] f16
    partial_kv_vas: [16]u64,   // [owner][2, kv_dim] f16
    partial_gate_vas: [16]u64, // [owner][2, kv_dim] f16
    window_backup_va: u64,     // [n_layers, MAX_VERIFY, kv_dim] f16
    verify_comp_kv_va: u64,    // [n_owners, MAX_VERIFY, kv_dim] f16
    verify_comp_gate_va: u64,  // [n_owners, MAX_VERIFY, kv_dim] f16
    cand_mask_va: u64,    // [max_cand_tokens, max_comp_len] u8
    owner_ratios: [16]u32,
    n_owners: usize,
    n_layers: u32,
    kv_stride_elems: u32,
    idx_stride_elems: u32,
    max_seq_len: u32,
    window_cap: u32,
    max_verify_tokens: u32,

    pub fn estimateBytes(mc: *const model_config.ModelConfig, rcfg: RunnerConfig) usize {
        const kv_dim: usize = mc.head_dim; // 512
        const idx_dim: usize = mc.indexer_head_dim; // 128
        const win_cap: usize = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const win_bytes = @as(usize, mc.num_hidden_layers) * win_cap * kv_dim * 2;
        const max_v: usize = mtp_mod.MAX_DRAFT_BLOCK + 1;
        const n_owners: usize = @max(@as(usize, mc.kv_source_layer_ids_len), 1);
        const backup_bytes = @as(usize, mc.num_hidden_layers) * max_v * kv_dim * 2 +
            n_owners * max_v * kv_dim * 2 * 2 + 1024;
        var comp_bytes: usize = 0;
        for (0..n_owners) |oi| {
            const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
            const ratio: usize = @max(ds41_cfg.compressRatioAt(mc, lid), 1);
            const cap: usize = (rcfg.max_seq_len + ratio - 1) / ratio + 8;
            comp_bytes += cap * (kv_dim + idx_dim) * 2 + 4 * kv_dim * 2 + 1024;
        }
        const cand_bytes = @as(usize, rcfg.max_chunk) * rcfg.max_seq_len + 4096;
        return win_bytes + backup_bytes + comp_bytes + cand_bytes + 1024 * 1024;
    }

    pub fn init(device: hal.DeviceHAL, mem_kind: hal.MemKind, mc: *const model_config.ModelConfig, rcfg: RunnerConfig) !KvState {
        const total = estimateBytes(mc, rcfg);
        var arena = try VramArena.init(device, 0, total, mem_kind);
        errdefer arena.deinit(device);

        const kv_dim: usize = mc.head_dim;
        const idx_dim: usize = mc.indexer_head_dim;
        const win_cap: u32 = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const max_v: usize = mtp_mod.MAX_DRAFT_BLOCK + 1;
        const win_s = try arena.alloc(@as(usize, mc.num_hidden_layers) * win_cap * kv_dim * 2, 256);
        const win_bk_s = try arena.alloc(@as(usize, mc.num_hidden_layers) * max_v * kv_dim * 2, 256);

        var main_vas: [16]u64 = @splat(0);
        var idx_vas: [16]u64 = @splat(0);
        var pkv_vas: [16]u64 = @splat(0);
        var pg_vas: [16]u64 = @splat(0);
        var owner_ratios: [16]u32 = @splat(1);
        const n_owners: usize = @min(@as(usize, @max(mc.kv_source_layer_ids_len, 1)), 16);
        for (0..n_owners) |oi| {
            const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
            const ratio: usize = @max(ds41_cfg.compressRatioAt(mc, lid), 1);
            owner_ratios[oi] = @intCast(ratio);
            const cap: usize = (rcfg.max_seq_len + ratio - 1) / ratio + 8;
            main_vas[oi] = (try arena.alloc(cap * kv_dim * 2, 256)).va;
            idx_vas[oi] = (try arena.alloc(cap * idx_dim * 2, 256)).va;
            pkv_vas[oi] = (try arena.alloc(2 * kv_dim * 2, 256)).va;
            pg_vas[oi] = (try arena.alloc(2 * kv_dim * 2, 256)).va;
        }
        const vcomp_kv_s = try arena.alloc(n_owners * max_v * kv_dim * 2, 256);
        const vcomp_g_s = try arena.alloc(n_owners * max_v * kv_dim * 2, 256);
        const cand_s = try arena.alloc(@as(usize, rcfg.max_chunk) * rcfg.max_seq_len, 256);

        return .{
            .arena = arena,
            .window_va = win_s.va,
            .main_kv_vas = main_vas,
            .index_k_vas = idx_vas,
            .partial_kv_vas = pkv_vas,
            .partial_gate_vas = pg_vas,
            .window_backup_va = win_bk_s.va,
            .verify_comp_kv_va = vcomp_kv_s.va,
            .verify_comp_gate_va = vcomp_g_s.va,
            .cand_mask_va = cand_s.va,
            .owner_ratios = owner_ratios,
            .n_owners = n_owners,
            .n_layers = mc.num_hidden_layers,
            .kv_stride_elems = @intCast(kv_dim),
            .idx_stride_elems = @intCast(idx_dim),
            .max_seq_len = rcfg.max_seq_len,
            .window_cap = win_cap,
            .max_verify_tokens = @intCast(max_v),
        };
    }

    pub fn deinit(self: *KvState, device: hal.DeviceHAL) void {
        self.arena.deinit(device);
    }
};

const DecodePatch = struct {
    op_idx: u32 = 0,
    ka_off: u32,
    kind: enum {
        rope_pos,
        kv_copy_dst,
        kv_comp_out,
        kv_rmsnorm,
        kv_quant_x,
        kv_idx_wk_out,
        kv_dense_wk,
        kv_mxfp8_wk,
        kv_mxfp4_wk,
        kv_rope_idx,
        kv_rope_main,
        idx_score,
        idx_score_nax,
        idx_topk,
        sparse_mla_pos,
        sparse_mla_mqa_pos,
        win_store_pos,
    },
    owner: u8 = 0,
    row_delta: u8 = 0,
    ratio: u32 = 1,
    m_tokens: u32 = 1,
    seg_idx: u8 = 0,
};

const DecodeParityGraph = struct {
    segs: [3]?aql_graph.AqlGraph = .{ null, null, null },
    seg_slot_masks: [3]u32 = .{ 0, 0, 0 },
    seg_count: u8 = 0,
    patches: std.ArrayList(DecodePatch) = std.ArrayList(DecodePatch).empty,

    fn deinit(self: *DecodeParityGraph, allocator: std.mem.Allocator) void {
        for (&self.segs) |*sg| {
            if (sg.*) |*g| g.deinit();
            sg.* = null;
        }
        self.seg_slot_masks = .{ 0, 0, 0 };
        self.seg_count = 0;
        self.patches.deinit(allocator);
        self.patches = std.ArrayList(DecodePatch).empty;
    }
};

pub const EngramPrefetchHint = struct {
    tokens: []const u32,
    start_pos: u32,
    ngram_opt: ?*engram_mod.NgramHashState,
};

const PrefetchEngramState = struct {
    active: bool = false,
    kv_window_va: u64 = 0,
    start_pos: u32 = 0,
    m_tokens: usize = 0,
    first_tok: u32 = 0,
    last_tok: u32 = 0,
    buf_idx: u1 = 0,

    fn matches(self: *const PrefetchEngramState, kv_window_va: u64, start_pos: u32, tokens: []const u32) bool {
        return self.active and self.kv_window_va == kv_window_va and self.start_pos == start_pos and
            self.m_tokens == tokens.len and tokens.len > 0 and
            self.first_tok == tokens[0] and self.last_tok == tokens[tokens.len - 1];
    }
};

const KvDecodeGraphSet = struct {
    kv_window_va: u64 = 0,
    parity: [2]DecodeParityGraph = .{ .{}, .{} },

    fn deinit(self: *KvDecodeGraphSet, allocator: std.mem.Allocator) void {
        for (&self.parity) |*p| p.deinit(allocator);
        self.kv_window_va = 0;
    }
};

const KvVerifyGraphSet = struct {
    kv_window_va: u64 = 0,
    by_m: [mtp_mod.MAX_DRAFT_BLOCK + 2][2]DecodeParityGraph = @splat(.{ .{}, .{} }),

    fn deinit(self: *KvVerifyGraphSet, allocator: std.mem.Allocator) void {
        for (&self.by_m) |*pair| {
            for (pair) |*p| p.deinit(allocator);
        }
        self.kv_window_va = 0;
    }
};

pub const Runner = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    w: *weights_mod.DeepSeek41Weights,
    rcfg: RunnerConfig,
    prof_phases: bool = false,
    m1_kernel_override: u8 = 0,
    k: test_ops.MetalKernels,
    argmax_k: hal.KernelDesc,
    copy_rows_k: hal.KernelDesc,
    dense_bf16_gemm: ?hal.KernelDesc = null,
    remap_i32_k: ?hal.KernelDesc = null,
    mk_opt: ?mtp_mod.MtpKernels = null,
    engram_dequant_k: ?hal.KernelDesc = null,
    engram_gate_k: ?hal.KernelDesc = null,
    dspark_concat_taps_k: ?hal.KernelDesc = null,
    eids_offset: usize = 0,
    eids_host: []i32 = &.{},
    moe_slot_map_s: VramSlice = .{ .va = 0, .offset = 0, .size = 0 },

    engram_arena: ?VramArena = null,
    engram_raw_q_s: [2][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
    engram_raw_sc_s: [2][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
    engram_row_ids_host: []u64 = &.{},
    engram_row_slot_stride: usize = 0,
    engram_async_slots: [2]AsyncEngramState = .{ .{}, .{} },
    prefetch_eng: PrefetchEngramState = .{},
    engram_emb_va: u64 = 0,
    engram_kv_va: u64 = 0,
    dspark_taps_va: u64 = 0,
    verify_logits_cap: usize = 1,

    scratch_arena: VramArena,
    ids_s: VramSlice,
    res_va: u64,
    gates_va: u64,
    prev_gates_va: u64,
    mhc_part_va: u64,
    router_sc_va: u64,
    router_ch_va: u64,
    layer_in_va: u64,
    norm_out_va: u64,
    x_i8_va: u64,
    x_sc_va: u64,
    x_i8_alt_va: u64,
    x_sc_alt_va: u64,
    w_i8_pf_va: u64,
    qr_va: u64,
    q_va: u64,
    kv_va: u64,
    q_idx_va: u64,
    w_idx_va: u64,
    scores_va: u64,
    selected_slots: [16]u64,
    o_va: u64,
    mla_part_o_va: u64,
    mla_part_lse_va: u64,
    grouped_va: u64,
    delta_va: u64,
    comp_kv_tmp_va: u64,
    comp_gate_tmp_va: u64,
    eids_va: u64,
    eweights_va: u64,
    moe_act_eids_va: u64,
    moe_act_offs_va: u64,
    moe_sorted_pairs_va: u64,
    moe_num_pad_va: u64,
    moe_chunks_va: u64,
    gate_buf_va: u64,
    up_buf_va: u64,
    routed_out_va: u64,
    shared_out_va: u64,
    hidden_last_va: u64,
    logits_s: VramSlice,
    next_tok_s: VramSlice,

    decode_graphs: [8]KvDecodeGraphSet = @splat(.{}),
    next_graph_slot: usize = 0,
    verify_graphs: [4]KvVerifyGraphSet = @splat(.{}),
    next_verify_graph_slot: usize = 0,

fn sharedInterDim(mc: *const model_config.ModelConfig) u32 {
    return if (mc.shared_expert_intermediate_size > 0) mc.shared_expert_intermediate_size else mc.intermediate_size;
}

    pub fn estimateScratchBytes(mc: *const model_config.ModelConfig, rcfg: RunnerConfig) usize {
        const m: usize = rcfg.max_chunk;
        const h: usize = mc.hidden_size; // 5120
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const inter: usize = mc.intermediate_size; // 2304
        const sh_inter: usize = sharedInterDim(mc);
        const o_grp: usize = ds41_cfg.oGroups(mc);
        const o_grp_in_sz: usize = (@as(usize, mc.num_attention_heads) * mc.head_dim) / o_grp;
        const o_tot_rank: usize = ds41_cfg.oTotalRank(mc);
        const max_k: usize = @max(h, @max(mc.q_lora_rank, @max(o_tot_rank, @max(inter, sh_inter))));
        const nax_k: usize = max_k;
        const x_i8_elems: usize = @max(tk * max_k, o_grp * o_grp_in_sz);
        const x_sc_slots: usize = @max(tk, o_grp);
        const w_i8_pf_bytes: usize = @max(@as(usize, rcfg.nax_row_chunk) * nax_k, o_tot_rank * o_grp_in_sz);
        const gate_buf_bytes: usize = @max(m * tk * inter, @max(@as(usize, 2), m) * sh_inter) * 2;
        const up_buf_bytes: usize = @max(m * tk * inter, m * sh_inter) * 2;

        var tot: usize = 0;
        tot += m * 4 + 256; // ids
        tot += m * hc * h * 4 + 256; // res (f32: avoids FP16 65504 overflow on BOS/outliers)
        tot += m * 24 * 4 * 2 + 512; // gates + prev_gates
        tot += m * 64 * 25 * 4 + 512; // mhc_part
        tot += m * mc.n_routed_experts * 4 * 2 + 512; // router scores + choices
        tot += m * h * 4 + m * h * 2 * 3 + 1024; // layer_in (f32), norm_out, delta, shared_out
        tot += m * x_i8_elems + 256; // x_i8
        tot += m * x_sc_slots * 4 + 256; // x_sc
        tot += m * @max(mc.q_lora_rank, @max(inter, sh_inter)) + 256; // x_i8_alt
        tot += m * 4 + 256; // x_sc_alt
        tot += w_i8_pf_bytes + 256; // w_i8_pf
        tot += m * mc.q_lora_rank * 2 + 256; // qr
        tot += m * mc.num_attention_heads * mc.head_dim * 2 * 2 + 512; // q, o
        tot += m * mc.head_dim * 2 * 3 + 512; // kv, comp_kv_tmp, comp_gate_tmp
        const o_grp_in: usize = (@as(usize, mc.num_attention_heads) * mc.head_dim) / ds41_cfg.oGroups(mc);
        const q_idx_elems: usize = @max(@as(usize, mc.indexer_n_heads) * mc.indexer_head_dim, o_grp_in);
        tot += m * q_idx_elems * 2 + 256; // q_idx (+ wo_a prefill gather)
        tot += m * mc.indexer_n_heads * 2 + 256; // w_idx
        tot += m * rcfg.max_seq_len * 4 + 256; // scores
        tot += 16 * m * mc.indexer_budget * 4 + 4096; // selected_slots
        tot += m * ds41_cfg.oTotalRank(mc) * 2 + 256; // grouped
        tot += m * tk * 4 * 2 + 512; // eids, eweights
        const max_moe_blocks: usize = @max(@as(usize, 512), (m * tk + 512 * 32 + 3) / 4 + 64);
        const max_moe_chunks: usize = @max(@as(usize, mc.n_routed_experts), 512) + (m * tk) / 64 + 64;
        tot += max_moe_blocks * 4 * 2 + 512 * 8 + (m * tk + 512 * 32) * 4 + max_moe_chunks * 4 + @max(@as(usize, mc.n_routed_experts), 512) * 4 + 1024; // moe bucket/sort/chunk scratch
        tot += gate_buf_bytes + up_buf_bytes + 512; // gate_buf, up_buf
        tot += m * tk * h * 2 + 256; // routed_out
        tot += h * 2 + 256; // hidden_last
        tot += mc.vocab_size * 4 + 256; // logits f32
        tot += 64; // next_tok
        // Engram & DSpark extra GPU scratch when enabled
        const max_v: usize = mtp_mod.MAX_DRAFT_BLOCK + 1;
        tot += max_v * h * 2 + max_v * mc.vocab_size * 4 + 1024;
        tot += 16 * max_v * @as(usize, mc.num_attention_heads) * @as(usize, mc.head_dim) * 4 + 256; // mla_part_o
        tot += 16 * max_v * @as(usize, mc.num_attention_heads) * 8 + 256; // mla_part_lse
        const n_hash_cols: usize = (@max(mc.engram_max_ngram_size, 2) - 1) * @max(mc.engram_n_heads, 1);
        tot += m * n_hash_cols * @max(mc.engram_head_dim, 256) * 2 + 256; // engram_emb
        tot += m * (hc + 1) * h * 2 + 256; // engram_kv
        tot += m * @max(@as(usize, mc.dspark_target_layer_ids_len), 1) * h * 4 + 256; // dspark_taps (f32)
        return tot + 4 * 1024 * 1024;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        w: *weights_mod.DeepSeek41Weights,
        rcfg: RunnerConfig,
    ) !Runner {
        try validateRunnerConfig(&w.mc, rcfg.allow_no_engram);
        const k = try test_ops.MetalKernels.load(allocator, io, device, hsaco_dir);
        const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_moe.hsaco");
        const mla_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_sparse_mla.hsaco");
        const argmax_k = try device.getKernel(moe_mod, "hix2_ds41_argmax_f32");
        const copy_rows_k = try device.getKernel(mla_mod, "hix2_ds41_copy_rows");
        const dense_bf16_gemm = device.getKernel(moe_mod, "hix2_ds41_dense_bf16_gemm") catch null;

        var mk_opt: ?mtp_mod.MtpKernels = null;
        var remap_i32_k: ?hal.KernelDesc = null;
        var engram_dequant_k: ?hal.KernelDesc = null;
        var engram_gate_k: ?hal.KernelDesc = null;
        var dspark_concat_taps_k: ?hal.KernelDesc = null;
        if (w.mc.quant_format.isMxfp() or w.engram != null or w.mtp != null) {
            mk_opt = try mtp_mod.MtpKernels.load(allocator, io, device, hsaco_dir);
            if (w.has_offloaded_moe or w.engram != null or w.mtp != null) {
                const em_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_engram_mtp.hsaco");
                if (w.has_offloaded_moe) {
                    remap_i32_k = device.getKernel(em_mod, "hix2_ds41_remap_i32") catch null;
                }
                if (w.engram != null) {
                    engram_dequant_k = try device.getKernel(em_mod, "hix2_ds41_engram_dequant_f8_to_f16");
                    engram_gate_k = try device.getKernel(em_mod, "hix2_ds41_engram_gate_add");
                }
                if (w.mtp != null) {
                    dspark_concat_taps_k = try device.getKernel(em_mod, "hix2_ds41_dspark_concat_taps");
                }
            }
        }

        const mc = &w.mc;
        const m: usize = rcfg.max_chunk;
        const h: usize = mc.hidden_size;
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const inter: usize = mc.intermediate_size;
        const sh_inter: usize = sharedInterDim(mc);
        const o_grp: usize = ds41_cfg.oGroups(mc);
        const o_grp_in_sz: usize = (@as(usize, mc.num_attention_heads) * mc.head_dim) / o_grp;
        const o_tot_rank_sz: usize = ds41_cfg.oTotalRank(mc);
        const max_k: usize = @max(h, @max(mc.q_lora_rank, @max(o_tot_rank_sz, @max(inter, sh_inter))));
        const nax_k: usize = max_k;
        const x_i8_elems: usize = @max(tk * max_k, o_grp * o_grp_in_sz);
        const x_sc_slots: usize = @max(tk, o_grp);
        const w_i8_pf_bytes: usize = @max(@as(usize, rcfg.nax_row_chunk) * nax_k, o_tot_rank_sz * o_grp_in_sz);
        const gate_buf_bytes: usize = @max(m * tk * inter, @max(@as(usize, 2), m) * sh_inter) * 2;
        const up_buf_bytes: usize = @max(m * tk * inter, m * sh_inter) * 2;

        var arena = try VramArena.init(device, 0, estimateScratchBytes(mc, rcfg), mem_kind);
        errdefer arena.deinit(device);

        const ids_s = try arena.alloc(m * 4, 256);
        const res_va = (try arena.alloc(m * hc * h * 4, 256)).va;
        const gates_va = (try arena.alloc(m * 24 * 4, 256)).va;
        const prev_gates_va = (try arena.alloc(m * 24 * 4, 256)).va;
        const mhc_part_va = (try arena.alloc(m * 64 * 25 * 4, 256)).va;
        const router_sc_va = (try arena.alloc(m * mc.n_routed_experts * 4, 256)).va;
        const router_ch_va = (try arena.alloc(m * mc.n_routed_experts * 4, 256)).va;
        const layer_in_va = (try arena.alloc(m * h * 4, 256)).va;
        const norm_out_va = (try arena.alloc(m * h * 2, 256)).va;
        const x_i8_va = (try arena.alloc(m * x_i8_elems, 256)).va;
        const x_sc_va = (try arena.alloc(m * x_sc_slots * 4, 256)).va;
        const x_i8_alt_va = (try arena.alloc(m * @max(mc.q_lora_rank, @max(inter, sh_inter)), 256)).va;
        const x_sc_alt_va = (try arena.alloc(m * 4, 256)).va;
        const w_i8_pf_va = (try arena.alloc(w_i8_pf_bytes, 256)).va;
        const qr_va = (try arena.alloc(m * mc.q_lora_rank * 2, 256)).va;
        const q_va = (try arena.alloc(m * mc.num_attention_heads * mc.head_dim * 2, 256)).va;
        const kv_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
        const o_grp_in: usize = (@as(usize, mc.num_attention_heads) * mc.head_dim) / ds41_cfg.oGroups(mc);
        const q_idx_elems: usize = @max(@as(usize, mc.indexer_n_heads) * mc.indexer_head_dim, o_grp_in);
        const q_idx_va = (try arena.alloc(m * q_idx_elems * 2, 256)).va;
        const w_idx_va = (try arena.alloc(m * mc.indexer_n_heads * 2, 256)).va;
        const scores_va = (try arena.alloc(m * rcfg.max_seq_len * 4, 256)).va;
        var selected_slots: [16]u64 = undefined;
        for (&selected_slots) |*slot| {
            slot.* = (try arena.alloc(m * mc.indexer_budget * 4, 256)).va;
        }
        const o_va = (try arena.alloc(m * mc.num_attention_heads * mc.head_dim * 2, 256)).va;
        const mla_part_m: usize = @max(@as(usize, 8), mtp_mod.MAX_DRAFT_BLOCK + 1);
        const mla_part_o_va = (try arena.alloc(@as(usize, 16) * mla_part_m * mc.num_attention_heads * mc.head_dim * 4, 256)).va;
        const mla_part_lse_va = (try arena.alloc(@as(usize, 16) * mla_part_m * mc.num_attention_heads * 8, 256)).va;
        const grouped_va = (try arena.alloc(m * ds41_cfg.oTotalRank(mc) * 2, 256)).va;
        const delta_va = (try arena.alloc(m * h * 2, 256)).va;
        const comp_kv_tmp_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
        const comp_gate_tmp_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
        const eids_s = try arena.alloc(m * tk * 4, 256);
        const eids_va = eids_s.va;
        const eweights_va = (try arena.alloc(m * tk * 4, 256)).va;
        const max_moe_blocks: usize = @max(@as(usize, 512), (m * tk + 512 * 32 + 3) / 4 + 64);
        const moe_act_eids_va = (try arena.alloc(max_moe_blocks * 4, 256)).va;
        const moe_act_offs_va = (try arena.alloc(512 * 8, 256)).va;
        const moe_sorted_pairs_va = (try arena.alloc((m * tk + 512 * 32) * 4, 256)).va;
        const moe_num_pad_va = (try arena.alloc(64, 64)).va;
        const max_moe_chunks: usize = @max(@as(usize, mc.n_routed_experts), 512) + (m * tk) / 64 + 64;
        const moe_chunks_va = (try arena.alloc(max_moe_chunks * 4, 256)).va;
        const moe_slot_map_s = try arena.alloc(@max(@as(usize, mc.n_routed_experts), 512) * 4, 256);
        const eids_host: []i32 = if (w.has_offloaded_moe) try allocator.alloc(i32, m * tk + @max(@as(usize, mc.n_routed_experts), 512)) else &.{};
        errdefer if (eids_host.len > 0) allocator.free(eids_host);
        const gate_buf_va = (try arena.alloc(gate_buf_bytes, 256)).va;
        const up_buf_va = (try arena.alloc(up_buf_bytes, 256)).va;
        const routed_out_va = (try arena.alloc(m * tk * h * 2, 256)).va;
        const shared_out_va = (try arena.alloc(m * h * 2, 256)).va;
        const verify_cap: usize = if (w.mtp != null) mtp_mod.MAX_DRAFT_BLOCK + 1 else 1;
        const hidden_last_va = (try arena.alloc(verify_cap * h * 2, 256)).va;
        const logits_s = try arena.alloc(verify_cap * mc.vocab_size * 4, 256);
        const next_tok_s = try arena.alloc(64, 64);

        var dspark_taps_va: u64 = 0;
        if (w.mtp) |*mw| {
            dspark_taps_va = (try arena.alloc(m * mw.n_taps * h * 4, 256)).va;
        }

        var engram_arena: ?VramArena = null;
        errdefer if (engram_arena) |*ea| ea.deinit(device);
        var engram_raw_q_s: [2][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
        var engram_raw_sc_s: [2][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
        var engram_row_ids_host: []u64 = &.{};
        errdefer if (engram_row_ids_host.len > 0) allocator.free(engram_row_ids_host);
        var engram_row_slot_stride: usize = 0;
        var engram_emb_va: u64 = 0;
        var engram_kv_va: u64 = 0;

        if (w.engram) |*er| {
            var stage_bytes: usize = 4096;
            var max_wkv_k: usize = 0;
            var max_cols: usize = 1;
            for (0..er.layout.n_layers) |es| {
                const tbl = er.nvme.tables[es].?;
                const n_cols = er.layout.layers[es].n_hash_cols;
                max_cols = @max(max_cols, n_cols);
                max_wkv_k = @max(max_wkv_k, n_cols * tbl.head_dim);
                stage_bytes += (m * n_cols * tbl.head_dim + m * n_cols * tbl.n_scales + 1024) * 2;
            }
            const stage_kind: hal.MemKind = .host_gpu_cached;
            var ea = try VramArena.init(device, 0, stage_bytes, stage_kind);
            errdefer ea.deinit(device);
            for (0..2) |bi| {
                for (0..er.layout.n_layers) |es| {
                    const tbl = er.nvme.tables[es].?;
                    const n_cols = er.layout.layers[es].n_hash_cols;
                    engram_raw_q_s[bi][es] = try ea.alloc(m * n_cols * tbl.head_dim, 256);
                    engram_raw_sc_s[bi][es] = try ea.alloc(m * n_cols * tbl.n_scales, 256);
                }
            }
            engram_row_slot_stride = m * max_cols;
            engram_row_ids_host = try allocator.alloc(u64, 2 * er.layout.n_layers * engram_row_slot_stride);
            engram_emb_va = (try arena.alloc(m * max_wkv_k * 2, 256)).va;
            engram_kv_va = (try arena.alloc(m * (hc + 1) * h * 2, 256)).va;
            engram_arena = ea;
        }

        const prof_phases = if (std.c.getenv("HIX2_DSV41_PHASE_PROF")) |raw|
            !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
        else
            false;
        const m1_ov: u8 = if (std.c.getenv("HIX2_DSV41_M1")) |raw| blk_ov: {
            const s = std.mem.sliceTo(raw, 0);
            if (std.mem.eql(u8, s, "sk16")) break :blk_ov 1;
            if (std.mem.eql(u8, s, "sk16_h4")) break :blk_ov 2;
            if (std.mem.eql(u8, s, "c32_h4")) break :blk_ov 3;
            break :blk_ov 0;
        } else 0;

        return .{
            .allocator = allocator,
            .io = io,
            .device = device,
            .q = q,
            .sig = sig,
            .w = w,
            .rcfg = rcfg,
            .prof_phases = prof_phases,
            .m1_kernel_override = m1_ov,
            .k = k,
            .argmax_k = argmax_k,
            .copy_rows_k = copy_rows_k,
            .dense_bf16_gemm = dense_bf16_gemm,
            .remap_i32_k = remap_i32_k,
            .mk_opt = mk_opt,
            .engram_dequant_k = engram_dequant_k,
            .engram_gate_k = engram_gate_k,
            .dspark_concat_taps_k = dspark_concat_taps_k,
            .eids_offset = eids_s.offset,
            .eids_host = eids_host,
            .moe_slot_map_s = moe_slot_map_s,
            .engram_arena = engram_arena,
            .engram_raw_q_s = engram_raw_q_s,
            .engram_raw_sc_s = engram_raw_sc_s,
            .engram_row_ids_host = engram_row_ids_host,
            .engram_row_slot_stride = engram_row_slot_stride,
            .engram_emb_va = engram_emb_va,
            .engram_kv_va = engram_kv_va,
            .dspark_taps_va = dspark_taps_va,
            .verify_logits_cap = verify_cap,
            .scratch_arena = arena,
            .ids_s = ids_s,
            .res_va = res_va,
            .gates_va = gates_va,
            .prev_gates_va = prev_gates_va,
            .mhc_part_va = mhc_part_va,
            .router_sc_va = router_sc_va,
            .router_ch_va = router_ch_va,
            .layer_in_va = layer_in_va,
            .norm_out_va = norm_out_va,
            .x_i8_va = x_i8_va,
            .x_sc_va = x_sc_va,
            .x_i8_alt_va = x_i8_alt_va,
            .x_sc_alt_va = x_sc_alt_va,
            .w_i8_pf_va = w_i8_pf_va,
            .qr_va = qr_va,
            .q_va = q_va,
            .kv_va = kv_va,
            .q_idx_va = q_idx_va,
            .w_idx_va = w_idx_va,
            .scores_va = scores_va,
            .selected_slots = selected_slots,
            .o_va = o_va,
            .mla_part_o_va = mla_part_o_va,
            .mla_part_lse_va = mla_part_lse_va,
            .grouped_va = grouped_va,
            .delta_va = delta_va,
            .comp_kv_tmp_va = comp_kv_tmp_va,
            .comp_gate_tmp_va = comp_gate_tmp_va,
            .eids_va = eids_va,
            .eweights_va = eweights_va,
            .moe_act_eids_va = moe_act_eids_va,
            .moe_act_offs_va = moe_act_offs_va,
            .moe_sorted_pairs_va = moe_sorted_pairs_va,
            .moe_num_pad_va = moe_num_pad_va,
            .moe_chunks_va = moe_chunks_va,
            .gate_buf_va = gate_buf_va,
            .up_buf_va = up_buf_va,
            .routed_out_va = routed_out_va,
            .shared_out_va = shared_out_va,
            .hidden_last_va = hidden_last_va,
            .logits_s = logits_s,
            .next_tok_s = next_tok_s,
        };
    }

    pub fn deinit(self: *Runner) void {
        self.cancelPrefetchEngram();
        for (&self.engram_async_slots) |*st| st.join();
        for (&self.decode_graphs) |*gs| gs.deinit(self.allocator);
        for (&self.verify_graphs) |*gs| gs.deinit(self.allocator);
        if (self.eids_host.len > 0) self.allocator.free(self.eids_host);
        if (self.engram_row_ids_host.len > 0) self.allocator.free(self.engram_row_ids_host);
        if (self.engram_arena) |*ea| ea.deinit(self.device);
        self.scratch_arena.deinit(self.device);
    }

    pub fn baseKernels(self: *const Runner) mtp_mod.BaseDs41Kernels {
        return .{
            .embed_gather = self.k.embed_gather,
            .rmsnorm = self.k.rmsnorm,
            .mhc_gates_p1 = self.k.mhc_gates_p1,
            .mhc_gates_p2 = self.k.mhc_gates_p2,
            .mhc_pre_mix = self.k.mhc_pre_mix,
            .mhc_combine = self.k.mhc_combine,
            .mhc_collapse = self.k.mhc_collapse,
            .rope_partial = self.k.rope_partial,
            .strided_copy_2d = self.k.strided_copy_2d,
            .copy_rows = self.copy_rows_k,
            .router_p1 = self.k.router_p1,
            .router_p2 = self.k.router_p2,
            .clamped_swiglu = self.k.clamped_swiglu,
            .moe_accum = self.k.moe_accum,
            .dense_bf16_gemv = self.k.dense_bf16_gemv,
            .argmax_f32 = self.argmax_k,
        };
    }

    const AsyncEngramState = struct {
        er: *engram_mod.EngramRuntimeData = undefined,
        ea_host: [*]u8 = undefined,
        raw_q_s: [engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 }),
        raw_sc_s: [engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 }),
        row_ids_base: [*]u64 = undefined,
        slot_stride: usize = 0,
        m_tokens: usize = 0,
        ready: [engram_mod.MAX_ENGRAM_LAYERS]std.atomic.Value(bool) = @splat(std.atomic.Value(bool).init(false)),
        err: ?anyerror = null,
        thread: ?std.Thread = null,

        fn run(st: *@This()) void {
            for (0..st.er.layout.n_layers) |es| {
                const tbl = st.er.nvme.tables[es] orelse {
                    st.err = error.MissingEngramWeights;
                    st.markRemainingReady(es);
                    return;
                };
                const n_cols = st.er.layout.layers[es].n_hash_cols;
                const row_ids = st.row_ids_base[es * st.slot_stride .. es * st.slot_stride + st.m_tokens * n_cols];
                const q_buf = st.ea_host + st.raw_q_s[es].offset;
                const sc_buf = st.ea_host + st.raw_sc_s[es].offset;
                const q_bytes = st.m_tokens * n_cols * tbl.head_dim;
                const sc_bytes = st.m_tokens * n_cols * tbl.n_scales;
                st.er.nvme.gatherRows(es, row_ids, q_buf[0..q_bytes], sc_buf[0..sc_bytes]) catch |e| {
                    st.err = e;
                    st.markRemainingReady(es);
                    return;
                };
                st.ready[es].store(true, .release);
            }
        }

        fn markRemainingReady(st: *@This(), from_es: usize) void {
            for (from_es..st.er.layout.n_layers) |es| st.ready[es].store(true, .release);
        }

        fn waitSlot(st: *const @This(), es: usize) !void {
            while (!st.ready[es].load(.acquire)) std.Thread.yield() catch {};
            if (st.err) |e| return e;
        }

        fn join(st: *@This()) void {
            if (st.thread) |th| {
                th.join();
                st.thread = null;
            }
        }
    };

    fn cancelPrefetchEngram(self: *Runner) void {
        if (self.prefetch_eng.active) {
            self.engram_async_slots[self.prefetch_eng.buf_idx].join();
            self.prefetch_eng.active = false;
        }
    }

    fn startEngramAsync(
        self: *Runner,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        buf_idx: u1,
        out_state: *AsyncEngramState,
    ) !bool {
        if (self.rcfg.allow_no_engram) return false;
        const er = if (self.w.engram) |*e| e else return false;
        out_state.join();
        var tmp_ng: engram_mod.NgramHashState = undefined;
        var ng: *engram_mod.NgramHashState = undefined;
        var own_ng = false;
        if (ngram_opt) |ext_ng| {
            ng = ext_ng;
        } else {
            tmp_ng = engram_mod.NgramHashState.init(self.allocator);
            own_ng = true;
            ng = &tmp_ng;
        }
        defer if (own_ng) tmp_ng.deinit();

        const hash_start: u32 = if (own_ng) 0 else start_pos;
        const m_tokens = tokens.len;
        const ea = self.engram_arena orelse return error.MissingHostPtr;
        const ea_host = ea.buf.host_ptr orelse return error.MissingHostPtr;
        const slot_stride = self.engram_row_slot_stride;
        const row_base_off = @as(usize, buf_idx) * er.layout.n_layers * slot_stride;
        for (0..er.layout.n_layers) |es| {
            const n_cols = er.layout.layers[es].n_hash_cols;
            const row_ids = self.engram_row_ids_host[row_base_off + es * slot_stride ..][0 .. m_tokens * n_cols];
            try ng.computeLayerHashes(&er.layout, &er.tmap, tokens, hash_start, null, es, row_ids);
        }
        out_state.* = .{
            .er = er,
            .ea_host = ea_host,
            .raw_q_s = self.engram_raw_q_s[buf_idx],
            .raw_sc_s = self.engram_raw_sc_s[buf_idx],
            .row_ids_base = self.engram_row_ids_host[row_base_off..].ptr,
            .slot_stride = slot_stride,
            .m_tokens = m_tokens,
        };
        out_state.thread = try std.Thread.spawn(.{}, AsyncEngramState.run, .{out_state});
        return true;
    }

    fn startPrefetchEngram(
        self: *Runner,
        kv: *const KvState,
        hint: EngramPrefetchHint,
        buf_idx: u1,
    ) !void {
        if (hint.tokens.len == 0 or hint.tokens.len > self.rcfg.max_chunk) return;
        if (self.w.has_offloaded_moe or self.prof_phases or self.rcfg.allow_no_engram or self.w.engram == null) return;
        self.cancelPrefetchEngram();
        if (try self.startEngramAsync(hint.tokens, hint.start_pos, hint.ngram_opt, buf_idx, &self.engram_async_slots[buf_idx])) {
            self.prefetch_eng = .{
                .active = true,
                .kv_window_va = kv.window_va,
                .start_pos = hint.start_pos,
                .m_tokens = hint.tokens.len,
                .first_tok = hint.tokens[0],
                .last_tok = hint.tokens[hint.tokens.len - 1],
                .buf_idx = buf_idx,
            };
        }
    }

    fn prepareEngram(
        self: *Runner,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
    ) !void {
        if (self.rcfg.allow_no_engram) return;
        const er = &(self.w.engram orelse return);
        var tmp_ng: engram_mod.NgramHashState = undefined;
        var ng: *engram_mod.NgramHashState = undefined;
        var own_ng = false;
        if (ngram_opt) |ext_ng| {
            ng = ext_ng;
        } else {
            tmp_ng = engram_mod.NgramHashState.init(self.allocator);
            own_ng = true;
            ng = &tmp_ng;
        }
        defer if (own_ng) tmp_ng.deinit();

        const hash_start: u32 = if (own_ng) 0 else start_pos;
        const m_tokens = tokens.len;
        const ea = self.engram_arena orelse return error.MissingHostPtr;
        const ea_host = ea.buf.host_ptr orelse return error.MissingHostPtr;
        for (0..er.layout.n_layers) |es| {
            const tbl = er.nvme.tables[es] orelse return error.MissingEngramWeights;
            const n_cols = er.layout.layers[es].n_hash_cols;
            const row_ids = self.engram_row_ids_host[0 .. m_tokens * n_cols];
            try ng.computeLayerHashes(&er.layout, &er.tmap, tokens, hash_start, null, es, row_ids);
            const q_buf = ea_host + self.engram_raw_q_s[0][es].offset;
            const sc_buf = ea_host + self.engram_raw_sc_s[0][es].offset;
            const q_bytes = m_tokens * n_cols * tbl.head_dim;
            const sc_bytes = m_tokens * n_cols * tbl.n_scales;
            try er.nvme.gatherRows(es, row_ids, q_buf[0..q_bytes], sc_buf[0..sc_bytes]);
        }
    }

    fn copyWindowRange(
        self: *const Runner,
        src_va: u64,
        src_stride: u32,
        dst_va: u64,
        dst_stride: u32,
        n_layers: u32,
        n_elems: u32,
    ) !void {
        const tot = n_layers * n_elems;
        if (tot == 0) return;
        try self.sub(self.k.strided_copy_2d, .{ (tot + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
            .src_va = src_va,
            .dst_va = dst_va,
            .m_tokens = n_layers,
            .width = n_elems,
            .src_stride = src_stride,
            .dst_stride = dst_stride,
        });
    }

    fn saveVerifyBackup(self: *const Runner, kv: *const KvState, start_pos: u32, m_tokens: u32) !void {
        const hd = kv.kv_stride_elems;
        const win_cap = kv.window_cap;
        const s0 = start_pos % win_cap;
        const part1 = @min(m_tokens, win_cap - s0);
        const part2 = m_tokens - part1;
        const win_stride = win_cap * hd;
        const bk_stride = kv.max_verify_tokens * hd;
        try self.copyWindowRange(
            kv.window_va + @as(u64, s0) * hd * 2,
            win_stride,
            kv.window_backup_va,
            bk_stride,
            kv.n_layers,
            part1 * hd,
        );
        if (part2 > 0) {
            try self.copyWindowRange(
                kv.window_va,
                win_stride,
                kv.window_backup_va + @as(u64, part1) * hd * 2,
                bk_stride,
                kv.n_layers,
                part2 * hd,
            );
        }
    }

    /// Restores rejected KV window slots and uneven ratio-2 partial buffers after MTP verify mismatch.
    pub fn restoreVerifyBackup(
        self: *const Runner,
        kv: *const KvState,
        start_pos: u32,
        n_acc: u32,
        n_drafted: u32,
    ) !void {
        const hd = kv.kv_stride_elems;
        const win_cap = kv.window_cap;
        const valid_end = start_pos + n_acc + 1;
        const n_rej = n_drafted - n_acc;
        const win_stride = win_cap * hd;
        const bk_stride = kv.max_verify_tokens * hd;

        if (n_rej > 0) {
            const s_rej = valid_end % win_cap;
            const part1 = @min(n_rej, win_cap - s_rej);
            const part2 = n_rej - part1;
            const bk_off = @as(u64, n_acc + 1) * hd * 2;
            try self.copyWindowRange(
                kv.window_backup_va + bk_off,
                bk_stride,
                kv.window_va + @as(u64, s_rej) * hd * 2,
                win_stride,
                kv.n_layers,
                part1 * hd,
            );
            if (part2 > 0) {
                try self.copyWindowRange(
                    kv.window_backup_va + bk_off + @as(u64, part1) * hd * 2,
                    bk_stride,
                    kv.window_va,
                    win_stride,
                    kv.n_layers,
                    part2 * hd,
                );
            }
        }

        if ((valid_end & 1) == 1) {
            const row_off = @as(u64, n_acc) * hd * 2;
            for (0..kv.n_owners) |oi| {
                if (kv.owner_ratios[oi] <= 1) continue;
                const owner_off = @as(u64, oi) * kv.max_verify_tokens * hd * 2;
                try self.sub(self.copy_rows_k, .{ (hd + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = kv.verify_comp_kv_va + owner_off + row_off,
                    .dst_va = kv.partial_kv_vas[oi],
                    .n_elems = hd,
                    .pad0 = 0,
                });
                try self.sub(self.copy_rows_k, .{ (hd + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = kv.verify_comp_gate_va + owner_off + row_off,
                    .dst_va = kv.partial_gate_vas[oi],
                    .n_elems = hd,
                    .pad0 = 0,
                });
            }
        }

        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
    }

    fn sub(self: *const Runner, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(self.q, kd, grid, block, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }

    const M1KernelSel = struct { kd: hal.KernelDesc, blk: [3]u32, row_div: u32 = 16 };

    fn selectM1Kernel(self: *const Runner, allow_fast: bool) M1KernelSel {
        if (!allow_fast) return .{ .kd = self.k.v6_gemv_a8_sk16, .blk = .{ 512, 1, 1 } };
        return switch (self.m1_kernel_override) {
            1 => .{ .kd = self.k.v6_gemv_a8_dsv41_sk16, .blk = .{ 512, 1, 1 } },
            2 => .{ .kd = self.k.v6_gemv_a8_dsv41_sk16_h4, .blk = .{ 512, 1, 1 } },
            3 => .{ .kd = self.k.v6_gemv_a8_dsv41_c32_h4, .blk = .{ 256, 1, 1 } },
            4 => if (self.k.v6_gemv_a8_dsv41_soa_mlp) |mk| .{ .kd = mk, .blk = .{ 256, 1, 1 } } else .{ .kd = self.k.v6_gemv_a8_dsv41_sk16_h4, .blk = .{ 512, 1, 1 } },
            else => if (self.k.v6_gemv_a8_dsv41_soa_h4) |mk|
                .{ .kd = mk, .blk = .{ 256, 1, 1 } }
            else if (self.k.v6_gemv_a8_dsv41_soa_u4_c32) |mk|
                .{ .kd = mk, .blk = .{ 256, 1, 1 } }
            else
                .{ .kd = self.k.v6_gemv_a8_dsv41_sk16_h4, .blk = .{ 512, 1, 1 } },
        };
    }

    fn selectM1KernelForDesc(self: *const Runner, desc: abi.Hix2Hi2V6Desc, allow_fast: bool) M1KernelSel {
        if (allow_fast and self.m1_kernel_override != 1 and
            (desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
            desc.uniform_cid == 23 and desc.blk_k == 0)
        {
            if (self.k.v6_gemv_a8_dsv41_p8_r4) |mk| return .{ .kd = mk, .blk = .{ 128, 1, 1 }, .row_div = 4 };
            if (self.k.v6_gemv_a8_dsv41_soa_u4_c32) |mk| return .{ .kd = mk, .blk = .{ 256, 1, 1 } };
            return .{ .kd = self.k.v6_gemv_a8_dsv41_soa_u4, .blk = .{ 128, 1, 1 } };
        }
        return self.selectM1Kernel(allow_fast);
    }

    fn quantizeAct(self: *const Runner, src_va: u64, n_rows: u32, k_cols: u32, dst_i8_va: u64, dst_sc_va: u64) !void {
        try self.sub(self.k.fwht_quant_i8, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
            .x_va = src_va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = dst_i8_va,
            .out_sc_va = dst_sc_va,
            .n_rows = n_rows,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = k_cols,
            .rot_in = self.w.mc.hi2_rot_in,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = 0,
            .seed = self.w.mc.hi2_col_seed,
        });
    }

    fn projectPreQuantized(
        self: *const Runner,
        mat: weights_mod.Hi2MatrixGpu,
        x_i8_va: u64,
        x_sc_va: u64,
        m_tokens: u32,
        out_va: u64,
    ) !void {
        const r = mat.desc.r_total;
        const k_cols = mat.desc.k_cols;
        if (m_tokens < self.rcfg.prefill_nax_min_m) {
            const use_dsv41_fast = (mat.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) == 0;
            if (m_tokens > 1 and m_tokens <= 8) {
                const is_soa = (mat.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                const has_blk = (mat.desc.blk_scale_va != 0) and (mat.desc.blk_k > 0);
                const use_p8_r4_m8 = use_dsv41_fast and is_soa and !has_blk and mat.desc.uniform_cid == 23 and (k_cols & 15) == 0 and self.m1_kernel_override != 1 and (self.k.v6_gemv_a8_dsv41_p8_r4_m8 != null);
                if (use_p8_r4_m8) {
                    try self.sub(self.k.v6_gemv_a8_dsv41_p8_r4_m8.?, .{ (r + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2V5GemvA8Args{
                        .x_i8_va = x_i8_va,
                        .x_sc_va = x_sc_va,
                        .desc_va = mat.desc_va,
                        .router_ids_va = 0,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .out_stride = r,
                        .expert_mod = 1,
                        .x_src_div = 1,
                        .out_f32 = 0,
                        .use_slc = 0,
                    });
                    return;
                }
                const use_soa_h4_m8 = use_dsv41_fast and self.m1_kernel_override != 1 and (self.k.v6_gemv_a8_dsv41_soa_h4_m8 != null);
                const k_m8 = if (use_soa_h4_m8) self.k.v6_gemv_a8_dsv41_soa_h4_m8.? else if (use_dsv41_fast) self.k.v6_gemv_a8_dsv41_sk16_m8 else self.k.v6_gemv_a8_sk16_m8;
                const blk_m8: [3]u32 = if (use_soa_h4_m8) .{ 256, 1, 1 } else .{ 512, 1, 1 };
                try self.sub(k_m8, .{ (r + 15) / 16, 1, 1 }, blk_m8, abi.Hix2V5GemvA8Args{
                    .x_i8_va = x_i8_va,
                    .x_sc_va = x_sc_va,
                    .desc_va = mat.desc_va,
                    .router_ids_va = 0,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .out_stride = r,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = 0,
                });
                return;
            }
            const m1_sel = self.selectM1KernelForDesc(mat.desc, use_dsv41_fast);
            try self.sub(m1_sel.kd, .{ (r + m1_sel.row_div - 1) / m1_sel.row_div, m_tokens, 1 }, m1_sel.blk, abi.Hix2V5GemvA8Args{
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .desc_va = mat.desc_va,
                .router_ids_va = 0,
                .out_va = out_va,
                .m_tokens = m_tokens,
                .out_stride = r,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = 0,
                .use_slc = 0,
            });
            return;
        }
        const n_kt = k_cols / 16;
        const is_soa = (mat.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
        const no_cb3 = (mat.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) == 0;
        const apply_rs = (mat.desc.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0;
        const use_dec_u4 = is_soa and no_cb3 and (k_cols & 15) == 0;
        const dec_k = if (use_dec_u4) self.k.v6_decode_i8_soa_u4 else if (is_soa) self.k.v6_decode_i8_soa else self.k.v6_decode_i8_nosoa;

        var r0: u32 = 0;
        while (r0 < r) {
            const ns = @min(self.rcfg.nax_row_chunk, r - r0);
            const dec_grid: [3]u32 = if (use_dec_u4 and (ns & 15) == 0 and (r0 & 15) == 0)
                .{ ns / 16, ((n_kt + 15) / 16), 1 }
            else
                .{ ((ns / 16) * n_kt + 7) / 8, 1, 1 };
            const dec_blk: [3]u32 = if (use_dec_u4 and (ns & 15) == 0 and (r0 & 15) == 0)
                .{ 128, 1, 1 }
            else
                .{ 256, 1, 1 };
            const actual_dec_k = if (use_dec_u4 and (ns & 15) == 0 and (r0 & 15) == 0)
                self.k.v6_decode_i8_soa_u4
            else if (is_soa)
                self.k.v6_decode_i8_soa
            else
                self.k.v6_decode_i8_nosoa;
            _ = dec_k;
            try self.sub(actual_dec_k, dec_grid, dec_blk, abi.Hix2V6DecodeToI8Args{
                .desc_va = mat.desc_va,
                .out_i8_va = self.w_i8_pf_va,
                .r0 = r0,
                .ns = ns,
                .n_kt = n_kt,
                ._pad = 0,
            });
            const n_blk: u32 = if (mat.desc.blk_k > 0) k_cols / mat.desc.blk_k else 0;
            const bs_va: u64 = if (mat.desc.blk_scale_va != 0)
                mat.desc.blk_scale_va + @as(u64, r0) * n_blk * 2
            else
                0;
            const rs_va: u64 = if (apply_rs) mat.desc.row_scale_va + @as(u64, r0) * 4 else 0;
            try self.sub(self.k.v6_pf_nax_64x64, .{ (ns + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, abi.Hix2V6PfDot4Args{
                .x_q_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .w_i8_va = self.w_i8_pf_va,
                .blk_scale_va = bs_va,
                .row_scale_va = rs_va,
                .out_va = out_va + @as(u64, r0) * 2,
                .M = m_tokens,
                .ns = ns,
                .K = k_cols,
                .out_stride = r,
                .blk_k = mat.desc.blk_k,
                .n_blk = n_blk,
                .flags = if (apply_rs) abi.HIX2_V6_PF_FLAG_APPLY_RS else 0,
                .split_k = 1,
            });
            r0 += ns;
        }
    }

    fn projectDenseFloat(
        self: *const Runner,
        mat: weights_mod.DenseFloatMatrixGpu,
        x_fp16_va: u64,
        m_tokens: u32,
        out_va: u64,
    ) !void {
        if (m_tokens >= self.rcfg.prefill_nax_min_m and mat.fp16_range_safe) {
            if (self.dense_bf16_gemm) |gemm_k| {
                try self.sub(gemm_k, .{ (mat.n_rows + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, Hix2Ds41Bf16GemvArgs{
                    .x_va = x_fp16_va,
                    .w_va = mat.va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = mat.n_rows,
                    .k_cols = mat.k_cols,
                    .w_is_bf16 = @intFromBool(mat.is_bf16),
                    .out_f32 = 0,
                    .pad0 = 0,
                });
                return;
            }
        }
        const batched = (m_tokens > 1 and m_tokens <= 8);
        try self.sub(self.k.dense_bf16_gemv, .{ (mat.n_rows + 3) / 4, if (batched) 1 else m_tokens, 1 }, .{ 128, 1, 1 }, Hix2Ds41Bf16GemvArgs{
            .x_va = x_fp16_va,
            .w_va = mat.va,
            .out_va = out_va,
            .m_tokens = m_tokens,
            .n_rows = mat.n_rows,
            .k_cols = mat.k_cols,
            .w_is_bf16 = @intFromBool(mat.is_bf16),
            .out_f32 = 0,
            .pad0 = if (batched) 1 else 0,
        });
    }

    fn projectMatrix(
        self: *const Runner,
        mat: weights_mod.MatrixGpu,
        x_fp16_va: u64,
        x_i8_va: u64,
        x_sc_va: u64,
        m_tokens: u32,
        out_va: u64,
    ) !void {
        switch (mat) {
            .hi2_v6 => |m| try self.projectPreQuantized(m, x_i8_va, x_sc_va, m_tokens, out_va),
            .mxfp8 => |m| try mtp_mod.launchMxfpMatmul(self.device, self.q, &self.mk_opt.?, m, false, x_fp16_va, m_tokens, out_va),
            .mxfp4 => |m| try mtp_mod.launchMxfpMatmul(self.device, self.q, &self.mk_opt.?, m, true, x_fp16_va, m_tokens, out_va),
            .dense => |m| try self.projectDenseFloat(m, x_fp16_va, m_tokens, out_va),
        }
    }

    fn resolveOffloadedMoEMap(self: *Runner, lay: *const weights_mod.LayerWeights, pairs: u32) !void {
        if (lay.moe_resident) return;
        const pool = self.w.moe_pool orelse return error.MissingExpertPool;
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
        const n_pairs: usize = pairs;
        const ne_usize: usize = self.w.mc.n_routed_experts;
        const raw_slice = self.eids_host[0..n_pairs];
        const map_slice = self.eids_host[n_pairs .. n_pairs + ne_usize];
        if (self.scratch_arena.buf.host_ptr) |hp| {
            const dev_eids: [*]align(4) const i32 = @ptrCast(@alignCast(hp + self.eids_offset));
            @memcpy(raw_slice, dev_eids[0..n_pairs]);
            try pool.prepareBatchSlotMap(lay.moe_pool_layer_idx, raw_slice, map_slice);
            const dev_map: [*]align(4) i32 = @ptrCast(@alignCast(hp + self.moe_slot_map_s.offset));
            @memcpy(dev_map[0..ne_usize], map_slice);
        } else {
            const eids_s = arena_mod.VramSlice{ .va = self.eids_va, .offset = self.eids_offset, .size = n_pairs * 4 };
            try self.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(raw_slice), eids_s);
            try pool.prepareBatchSlotMap(lay.moe_pool_layer_idx, raw_slice, map_slice);
            const map_s = arena_mod.VramSlice{ .va = self.moe_slot_map_s.va, .offset = self.moe_slot_map_s.offset, .size = ne_usize * 4 };
            try self.scratch_arena.copyIn(self.device, map_s, std.mem.sliceAsBytes(map_slice));
        }
    }

    fn recordPatch(cap: ?*std.ArrayList(DecodePatch), g_opt: *const ?aql_graph.AqlGraph, patch: DecodePatch) !void {
        if (cap) |list| {
            const g = g_opt.*.?;
            var p = patch;
            p.ka_off = g.last_ka_off;
            p.op_idx = @intCast(g.fallback_ops.items.len - 1);
            try list.append(g.allocator, p);
        }
    }

    fn writeScalar(hp: [*]u8, ka_off: u32, comptime T: type, val: T) void {
        const bytes = std.mem.asBytes(&val);
        @memcpy(hp[ka_off..][0..@sizeOf(T)], bytes);
    }

    fn patchDecodeGraph(dg: *DecodeParityGraph, kv: *const KvState, start_pos: u32, mc: *const model_config.ModelConfig) void {
        const head_dim = mc.head_dim;
        const idx_dim = mc.indexer_head_dim;

        for (dg.patches.items) |p| {
            var g = &(dg.segs[p.seg_idx].?);
            const hp = g.kernarg_buf.host_ptr orelse continue;
            switch (p.kind) {
                .rope_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, start_pos),
                .kv_copy_dst => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41CopyRowsArgs, "dst_va"), u64, dst_va);
                },
                .kv_comp_out => {
                    const row_start: u32 = (start_pos / p.ratio) + p.row_delta;
                    const dst_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41CompressPoolArgs, "out_va"), u64, dst_va);
                },
                .kv_rmsnorm => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = if (p.owner & 0x80 != 0)
                        kv.index_k_vas[p.owner & 0x7F] + @as(u64, row_start) * idx_dim * 2
                    else
                        kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RmsNormArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RmsNormArgs, "out_va"), u64, dst_va);
                },
                .kv_quant_x => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2FwhtQuantI8Args, "x_va"), u64, dst_va);
                },
                .kv_idx_wk_out => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2V5GemvA8Args, "out_va"), u64, dst_va);
                },
                .kv_dense_wk => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_va = kv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(Hix2Ds41Bf16GemvArgs, "x_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(Hix2Ds41Bf16GemvArgs, "out_va"), u64, dst_va);
                },
                .kv_mxfp8_wk => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_va = kv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp8GemmArgs, "a_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp8GemmArgs, "c_va"), u64, dst_va);
                },
                .kv_mxfp4_wk => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_va = kv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp4GemmArgs, "a_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp4GemmArgs, "c_va"), u64, dst_va);
                },
                .kv_rope_idx => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, row_start * p.ratio);
                },
                .kv_rope_main => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = kv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, row_start * p.ratio);
                },
                .idx_score => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    g.fallback_ops.items[p.op_idx].kernel.grid[0] = max_c_rows;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "max_kv_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "start_pos"), u32, start_pos);
                },
                .idx_score_nax => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    g.fallback_ops.items[p.op_idx].kernel.grid[0] = (max_c_rows + 31) / 32;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "max_kv_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "start_pos"), u32, start_pos);
                },
                .idx_topk => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "score_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "start_pos"), u32, start_pos);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "fixed_kv_len"), u32, max_c_rows);
                },
                .sparse_mla_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaArgs, "start_pos"), u32, start_pos),
                .sparse_mla_mqa_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaMqaArgs, "start_pos"), u32, start_pos),
                .win_store_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41KvWindowStoreArgs, "start_pos"), u32, start_pos),
            }
        }
    }

    fn replaySegmentedGraph(self: *Runner, dg: *const DecodeParityGraph, engram_async: ?*const AsyncEngramState) !void {
        var si: u8 = 0;
        while (si < dg.seg_count) : (si += 1) {
            if (engram_async) |ea_st| {
                var mask = dg.seg_slot_masks[si];
                while (mask != 0) {
                    const slot: usize = @ctz(mask);
                    try ea_st.waitSlot(slot);
                    mask &= mask - 1;
                }
            }
            const is_last = (si + 1 == dg.seg_count);
            try self.device.replayGraph(self.q, &(dg.segs[si].?), if (is_last) self.sig else null);
        }
        try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
    }

    fn runForwardImpl(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        capture_dg: ?*DecodeParityGraph,
        capture_dspark_taps: bool,
        want_all_logits: bool,
        save_verify_comp: bool,
        engram_buf_idx: u1,
        engram_async: ?*const AsyncEngramState,
    ) !void {
        const no_graph_sentinel: ?aql_graph.AqlGraph = null;
        const patches_out: ?*std.ArrayList(DecodePatch) = if (capture_dg) |dg| &dg.patches else null;
        var active_graph: *const ?aql_graph.AqlGraph = if (capture_dg) |dg| &dg.segs[0] else &no_graph_sentinel;
        var cur_seg: u8 = 0;
        var seg_splits: [2]usize = .{ 0, 0 };
        const mc = &self.w.mc;
        const m_tokens: u32 = @intCast(tokens.len);
        const h = mc.hidden_size;
        const hc: u32 = @max(mc.hc_count, 4);
        const n_heads = mc.num_attention_heads;
        const head_dim = mc.head_dim;
        const q_rank = mc.q_lora_rank;
        const o_groups = ds41_cfg.oGroups(mc);
        const o_rank = mc.o_lora_rank;
        const idx_heads = mc.indexer_n_heads;
        const idx_dim = mc.indexer_head_dim;
        const idx_topk = mc.indexer_budget;
        const tk = mc.num_experts_per_tok;
        const inter = mc.intermediate_size;
        const ne = mc.n_routed_experts;
        const eps = mc.rms_norm_eps;
        const mla_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const idx_w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_heads * idx_dim)));

        try self.sub(self.k.embed_gather, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EmbedArgs{
            .ids_va = self.ids_s.va,
            .embed_va = self.w.embed_va,
            .out_va = self.res_va,
            .m_tokens = m_tokens,
            .hidden = h,
            .stream_count = hc,
            .embed_is_bf16 = @intFromBool(self.w.embed_is_bf16),
            .out_is_f32 = 1,
            .pad0 = 0,
        });

        var has_prev = false;
        const do_prof = self.prof_phases and (active_graph.* == null) and (m_tokens <= 8 or m_tokens >= 256);
        var p_acc: [9]f64 = @splat(0.0);
        const profTick = struct {
            fn tick(r: *const Runner, acc: *[9]f64, idx: usize, t_prev: *std.Io.Timestamp) !void {
                try r.device.submitBarrier(r.q, &.{}, r.sig);
                try r.device.waitSignal(r.q, r.sig, 60_000_000_000);
                const now = std.Io.Timestamp.now(r.io, .awake);
                acc[idx] += @as(f64, @floatFromInt(t_prev.durationTo(now).nanoseconds)) / 1.0e6;
                t_prev.* = now;
            }
        };
        var t_ph = std.Io.Timestamp.now(self.io, .awake);
        if (capture_dg) |dg| {
            if (cur_seg >= 1) {
                const s0 = seg_splits[0];
                const s1 = if (cur_seg >= 2) seg_splits[1] else dg.patches.items.len;
                for (dg.patches.items[s0..s1]) |*p| p.seg_idx = 1;
                if (cur_seg >= 2) {
                    for (dg.patches.items[s1..]) |*p| p.seg_idx = 2;
                }
            }
            dg.seg_count = cur_seg + 1;
        }
        if (do_prof) {
            try self.device.submitBarrier(self.q, &.{}, self.sig);
            try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
            t_ph = std.Io.Timestamp.now(self.io, .awake);
        }
        var cur_gates_va = self.gates_va;
        var cur_prev_gates_va = self.prev_gates_va;
        for (self.w.layers, 0..) |*lay, li| {
            const l_u32: u32 = @intCast(li);
            if (!self.rcfg.allow_no_engram) {
                if (lay.engram) |el| {
                    if (capture_dg) |dg| {
                        if (cur_seg < 2) {
                            const next_seg: u8 = cur_seg + 1;
                            seg_splits[next_seg - 1] = dg.patches.items.len;
                            try self.device.endGraphCapture(self.q);
                            dg.segs[next_seg] = try aql_graph.AqlGraph.init(self.allocator, self.device, 0, if (next_seg == 2) 512 * 1024 else 256 * 1024);
                            cur_seg = next_seg;
                            active_graph = &dg.segs[cur_seg];
                            try self.device.beginGraphCapture(self.q, &(dg.segs[cur_seg].?));
                        }
                        if (el.slot < 32) {
                            dg.seg_slot_masks[cur_seg] |= (@as(u32, 1) << @intCast(el.slot));
                        }
                    } else if (engram_async) |ea_st| {
                        self.device.flushQueue(self.q);
                        try ea_st.waitSlot(el.slot);
                    }
                    const er = &self.w.engram.?;
                    const n_cols: u32 = @intCast(er.layout.layers[el.slot].n_hash_cols);
                    try self.sub(self.engram_dequant_k.?, .{ m_tokens * n_cols, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramDequantArgs{
                        .raw_q_va = self.engram_raw_q_s[engram_buf_idx][el.slot].va,
                        .raw_sc_va = self.engram_raw_sc_s[engram_buf_idx][el.slot].va,
                        .out_f16_va = self.engram_emb_va,
                        .token_mask_va = 0,
                        .m_tokens = m_tokens,
                        .n_hash_cols = n_cols,
                        .head_dim = el.embed_head_dim,
                        .pad0 = 0,
                    });
                    try mtp_mod.launchMxfp8Matmul(self.device, self.q, &self.mk_opt.?, el.wkv, self.engram_emb_va, m_tokens, self.engram_kv_va);
                    try self.sub(self.engram_gate_k.?, .{ m_tokens, hc, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramGateArgs{
                        .res_va = self.res_va,
                        .kv_va = self.engram_kv_va,
                        .qk_weight_va = el.qk_weight_va,
                        .token_mask_va = 0,
                        .m_tokens = m_tokens,
                        .hc_mult = hc,
                        .hidden = h,
                        .res_is_f32 = 1,
                        .rms_eps = eps,
                        .clamp_value = 1e-6,
                        .inv_sqrt_dim = 1.0 / @sqrt(@as(f32, @floatFromInt(h))),
                        .pad1 = 0,
                    });
                }
            }
            if (capture_dspark_taps and self.dspark_taps_va != 0) {
                if (ds41_cfg.dsparkTargetSlotForLayer(mc, l_u32)) |tap_idx| {
                    try self.sub(self.dspark_concat_taps_k.?, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkTapsArgs{
                        .res_va = self.res_va,
                        .out_va = self.dspark_taps_va,
                        .m_tokens = m_tokens,
                        .hc_mult = hc,
                        .hidden = h,
                        .tap_idx = @intCast(tap_idx),
                        .n_taps = self.w.mtp.?.n_taps,
                        .io_flags = 3,
                    });
                }
            }

            const ratio = lay.compress_ratio;
            if (do_prof) try profTick.tick(self, &p_acc, 0, &t_ph);
            const compressed: u32 = if (ratio != 0) 1 else 0;
            const rope_theta: f32 = if (ratio != 0) mc.compress_rope_theta else mc.rope_theta;
            const orig_pos: u32 = if (ratio != 0) mc.rope_compress_orig_max_pos else 0;

            // 1. Attention Delayed mHC gates + pre_mix + attn_norm
            const attn_mhc_args = abi.Hix2Ds41MhcGatesSplitArgs{
                .res_va = self.res_va,
                .fn_va = lay.hc_attn.fn_va,
                .base_va = lay.hc_attn.base_va,
                .scale_va = lay.hc_attn.scale_va,
                .part_va = self.mhc_part_va,
                .out_gates_va = cur_gates_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .n_chunks = if (m_tokens <= 8 and self.k.mhc_gates_p1_r25 != null) 8 else 64,
                .sinkhorn_iters = mc.hc_sinkhorn_iters,
                .hc_eps = mc.hc_eps,
                .rms_eps = eps,
                .res_is_f32 = 1,
                .pad0 = 0,
            };
            if (m_tokens >= 64 and self.k.mhc_gates_pf_nax != null and self.k.mhc_gates_pf_sq_p2 != null) {
                try self.sub(self.k.mhc_gates_pf_nax.?, .{ 1, (m_tokens + 15) / 16, 1 }, .{ 128, 1, 1 }, attn_mhc_args);
                try self.sub(self.k.mhc_gates_pf_sq_p2.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, attn_mhc_args);
            } else if (m_tokens <= 8 and self.k.mhc_gates_p1_r25 != null) {
                try self.sub(self.k.mhc_gates_p1_r25.?, .{ m_tokens, 25, 8 }, .{ 128, 1, 1 }, attn_mhc_args);
                try self.sub(self.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, attn_mhc_args);
            } else {
                try self.sub(self.k.mhc_gates_p1, .{ m_tokens, 64, 1 }, .{ 128, 1, 1 }, attn_mhc_args);
                try self.sub(self.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, attn_mhc_args);
            }
            const need_norm_i8 = (lay.wq_a == .hi2_v6) or (lay.wkv == .hi2_v6) or
                (lay.is_index_source and lay.indexer.?.weights_proj == .hi2_v6) or
                (lay.is_kv_source and (lay.compressor.?.wkv == .hi2_v6 or (lay.compressor.?.wgate != null and lay.compressor.?.wgate.? == .hi2_v6)));
            const all_norm_hi2 = (lay.wq_a == .hi2_v6) and (lay.wkv == .hi2_v6) and
                (!lay.is_index_source or lay.indexer.?.weights_proj == .hi2_v6) and
                (!lay.is_kv_source or (lay.compressor.?.wkv == .hi2_v6 and (lay.compressor.?.wgate == null or lay.compressor.?.wgate.? == .hi2_v6)));
            if (need_norm_i8 and self.k.ds41_rmsnorm_fwht_i8 != null and self.w.mc.hi2_rot_in <= 128 and (h & 127) == 0 and h <= 5120) {
                try self.sub(self.k.ds41_rmsnorm_fwht_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                    .x_va = self.res_va,
                    .w_va = lay.attn_norm_va,
                    .out_f16_va = if (all_norm_hi2) 0 else self.norm_out_va,
                    .out_i8_va = self.x_i8_va,
                    .out_sc_va = self.x_sc_va,
                    .prev_gates_va = if (has_prev) cur_prev_gates_va else 0,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .in_stride = 4 * h,
                    .w_is_bf16 = @intFromBool(lay.attn_norm_is_bf16),
                    .in_is_f32 = 2,
                    .rot_in = self.w.mc.hi2_rot_in,
                    .col_off = 0,
                    .seed = self.w.mc.hi2_col_seed,
                    .eps = eps,
                    .has_prev = @intFromBool(has_prev),
                });
            } else {
                try self.sub(self.k.mhc_pre_mix, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                    .res_va = self.res_va,
                    .prev_gates_va = if (has_prev) cur_prev_gates_va else 0,
                    .out_va = self.layer_in_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .has_prev = @intFromBool(has_prev),
                    .io_flags = 3,
                });
                try self.sub(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = self.layer_in_va,
                    .w_va = lay.attn_norm_va,
                    .out_va = self.norm_out_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .in_stride = h,
                    .out_stride = h,
                    .w_is_bf16 = @intFromBool(lay.attn_norm_is_bf16),
                    .in_is_f32 = 1,
                    .out_is_f32 = 0,
                    .eps = eps,
                });
                if (need_norm_i8) try self.quantizeAct(self.norm_out_va, m_tokens, h, self.x_i8_va, self.x_sc_va);
            }

            // 2. Q & KV projections (shared input norm_out quantized once when HI2 v6 is used)
            const qkv_p8_ok = m_tokens == 1 and self.m1_kernel_override != 1 and self.k.v6_gemv_qkv_p8_r4 != null and
                lay.wq_a == .hi2_v6 and lay.wkv == .hi2_v6 and
                (lay.wq_a.hi2_v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                (lay.wkv.hi2_v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                lay.wq_a.hi2_v6.desc.uniform_cid == 23 and lay.wkv.hi2_v6.desc.uniform_cid == 23 and
                lay.wq_a.hi2_v6.desc.blk_k == 0 and lay.wkv.hi2_v6.desc.blk_k == 0 and
                (lay.wq_a.hi2_v6.desc.r_total & 3) == 0 and (lay.wkv.hi2_v6.desc.r_total & 3) == 0 and
                (!lay.is_index_source or (lay.indexer.?.weights_proj == .hi2_v6 and
                (lay.indexer.?.weights_proj.hi2_v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                lay.indexer.?.weights_proj.hi2_v6.desc.uniform_cid == 23 and
                lay.indexer.?.weights_proj.hi2_v6.desc.blk_k == 0 and
                (lay.indexer.?.weights_proj.hi2_v6.desc.r_total & 3) == 0));
            if (qkv_p8_ok) {
                const rq = lay.wq_a.hi2_v6.desc.r_total;
                const rkv = lay.wkv.hi2_v6.desc.r_total;
                const ridx = if (lay.is_index_source) lay.indexer.?.weights_proj.hi2_v6.desc.r_total else 0;
                try self.sub(self.k.v6_gemv_qkv_p8_r4.?, .{ (rq + rkv + ridx + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2V6QkvP8Args{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .wq_desc_va = lay.wq_a.hi2_v6.desc_va,
                    .wkv_desc_va = lay.wkv.hi2_v6.desc_va,
                    .widx_desc_va = if (lay.is_index_source) lay.indexer.?.weights_proj.hi2_v6.desc_va else 0,
                    .out_q_va = self.qr_va,
                    .out_kv_va = self.kv_va,
                    .out_idx_va = self.w_idx_va,
                    .r_q = rq,
                    .r_kv = rkv,
                    .r_idx = ridx,
                    .pad0 = 0,
                });
            } else {
                try self.projectMatrix(lay.wq_a, self.norm_out_va, self.x_i8_va, self.x_sc_va, m_tokens, self.qr_va);
                try self.projectMatrix(lay.wkv, self.norm_out_va, self.x_i8_va, self.x_sc_va, m_tokens, self.kv_va);
                if (lay.is_index_source) {
                    try self.projectMatrix(lay.indexer.?.weights_proj, self.norm_out_va, self.x_i8_va, self.x_sc_va, m_tokens, self.w_idx_va);
                }
            }

            const need_qr_i8 = (lay.wq_b == .hi2_v6) or (lay.is_index_source and lay.indexer.?.wq_b == .hi2_v6);
            const all_qr_hi2 = (lay.wq_b == .hi2_v6) and (!lay.is_index_source or lay.indexer.?.wq_b == .hi2_v6);
            if (need_qr_i8 and self.k.ds41_rmsnorm_fwht_i8 != null and self.w.mc.hi2_rot_in <= 128 and (q_rank & 127) == 0 and q_rank <= 5120) {
                try self.sub(self.k.ds41_rmsnorm_fwht_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                    .x_va = self.qr_va,
                    .w_va = lay.q_norm_va,
                    .out_f16_va = if (all_qr_hi2) 0 else self.qr_va,
                    .out_i8_va = self.x_i8_alt_va,
                    .out_sc_va = self.x_sc_alt_va,
                    .prev_gates_va = 0,
                    .m_tokens = m_tokens,
                    .hidden = q_rank,
                    .in_stride = q_rank,
                    .w_is_bf16 = @intFromBool(lay.q_norm_is_bf16),
                    .in_is_f32 = 0,
                    .rot_in = self.w.mc.hi2_rot_in,
                    .col_off = 0,
                    .seed = self.w.mc.hi2_col_seed,
                    .eps = eps,
                    .has_prev = 0,
                });
            } else {
                try self.sub(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = self.qr_va,
                    .w_va = lay.q_norm_va,
                    .out_va = self.qr_va,
                    .m_tokens = m_tokens,
                    .hidden = q_rank,
                    .in_stride = q_rank,
                    .out_stride = q_rank,
                    .w_is_bf16 = @intFromBool(lay.q_norm_is_bf16),
                    .in_is_f32 = 0,
                    .out_is_f32 = 0,
                    .eps = eps,
                });
                if (need_qr_i8) try self.quantizeAct(self.qr_va, m_tokens, q_rank, self.x_i8_alt_va, self.x_sc_alt_va);
            }
            try self.projectMatrix(lay.wq_b, self.qr_va, self.x_i8_alt_va, self.x_sc_alt_va, m_tokens, self.q_va);
            try self.sub(self.k.rope_partial, .{ n_heads, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = self.q_va,
                .m_tokens = m_tokens,
                .n_heads = n_heads,
                .head_dim = head_dim,
                .rope_dim = mc.qk_rope_head_dim,
                .start_pos = start_pos,
                .pos_stride = 1,
                .inverse = 0,
                .compressed = compressed,
                .orig_max_pos = orig_pos,
                .theta = rope_theta,
                .factor = mc.rope_compress_factor,
                .beta_fast = mc.rope_compress_beta_fast,
                .beta_slow = mc.rope_compress_beta_slow,
                .pad0 = 0,
            });
            try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

            try self.sub(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = self.kv_va,
                .w_va = lay.kv_norm_va,
                .out_va = self.kv_va,
                .m_tokens = m_tokens,
                .hidden = head_dim,
                .in_stride = head_dim,
                .out_stride = head_dim,
                .w_is_bf16 = @intFromBool(lay.kv_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            try self.sub(self.k.rope_partial, .{ 1, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = self.kv_va,
                .m_tokens = m_tokens,
                .n_heads = 1,
                .head_dim = head_dim,
                .rope_dim = mc.qk_rope_head_dim,
                .start_pos = start_pos,
                .pos_stride = 1,
                .inverse = 0,
                .compressed = compressed,
                .orig_max_pos = orig_pos,
                .theta = rope_theta,
                .factor = mc.rope_compress_factor,
                .beta_fast = mc.rope_compress_beta_fast,
                .beta_slow = mc.rope_compress_beta_slow,
                .pad0 = 0,
            });
            try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

            // 3. Publish compressed main_kv & index_k if kv_source (reuses x_i8_va from norm_out)
            if (do_prof) try profTick.tick(self, &p_acc, 1, &t_ph);
            if (lay.is_kv_source) {
                const owner = lay.kv_source_slot.?;
                const comp = lay.compressor.?;
                const idxr = lay.indexer.?;
                try self.projectMatrix(comp.wkv, self.norm_out_va, self.x_i8_va, self.x_sc_va, m_tokens, self.comp_kv_tmp_va);
                if (ratio > 1) {
                    try self.projectMatrix(comp.wgate.?, self.norm_out_va, self.x_i8_va, self.x_sc_va, m_tokens, self.comp_gate_tmp_va);
                    if (save_verify_comp) {
                        const cp_elems = m_tokens * head_dim;
                        const owner_off = @as(u64, owner) * kv.max_verify_tokens * head_dim * 2;
                        try self.sub(self.copy_rows_k, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_kv_tmp_va,
                            .dst_va = kv.verify_comp_kv_va + owner_off,
                            .n_elems = cp_elems,
                            .pad0 = 0,
                        });
                        try self.sub(self.copy_rows_k, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_gate_tmp_va,
                            .dst_va = kv.verify_comp_gate_va + owner_off,
                            .n_elems = cp_elems,
                            .pad0 = 0,
                        });
                    }
                }

                var new_rows: u32 = 0;
                const row_start: u32 = start_pos / ratio;
                if (ratio == 1) {
                    new_rows = m_tokens;
                    const cp_elems = m_tokens * head_dim;
                    try self.sub(self.copy_rows_k, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                        .src_va = self.comp_kv_tmp_va,
                        .dst_va = kv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2,
                        .n_elems = cp_elems,
                        .pad0 = 0,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_copy_dst, .owner = @intCast(owner), .ratio = ratio });
                } else {
                    // ratio == 2
                    var tok_off: u32 = 0;
                    if ((start_pos & 1) == 1) {
                        try self.sub(self.copy_rows_k, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_kv_tmp_va,
                            .dst_va = kv.partial_kv_vas[owner] + head_dim * 2,
                            .n_elems = head_dim,
                            .pad0 = 0,
                        });
                        try self.sub(self.copy_rows_k, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_gate_tmp_va,
                            .dst_va = kv.partial_gate_vas[owner] + head_dim * 2,
                            .n_elems = head_dim,
                            .pad0 = 0,
                        });
                        try self.sub(self.k.compress_pool, .{ 1, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CompressPoolArgs{
                            .kv_pairs_va = kv.partial_kv_vas[owner],
                            .gate_pairs_va = kv.partial_gate_vas[owner],
                            .out_va = kv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2,
                            .n_pairs = 1,
                            .hidden = head_dim,
                        });
                        try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_comp_out, .owner = @intCast(owner), .ratio = ratio });
                        new_rows += 1;
                        tok_off = 1;
                    }
                    const rem = m_tokens - tok_off;
                    const rem_pairs = rem / 2;
                    if (rem_pairs > 0) {
                        const row_p_start = row_start + new_rows;
                        const tok_byte = @as(u64, tok_off) * head_dim * 2;
                        try self.sub(self.k.compress_pool, .{ rem_pairs, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CompressPoolArgs{
                            .kv_pairs_va = self.comp_kv_tmp_va + tok_byte,
                            .gate_pairs_va = self.comp_gate_tmp_va + tok_byte,
                            .out_va = kv.main_kv_vas[owner] + @as(u64, row_p_start) * head_dim * 2,
                            .n_pairs = rem_pairs,
                            .hidden = head_dim,
                        });
                        try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_comp_out, .owner = @intCast(owner), .row_delta = @intCast(new_rows), .ratio = ratio });
                        new_rows += rem_pairs;
                    }
                    if ((rem & 1) == 1) {
                        const tail_byte = @as(u64, m_tokens - 1) * head_dim * 2;
                        try self.sub(self.copy_rows_k, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_kv_tmp_va + tail_byte,
                            .dst_va = kv.partial_kv_vas[owner],
                            .n_elems = head_dim,
                            .pad0 = 0,
                        });
                        try self.sub(self.copy_rows_k, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                            .src_va = self.comp_gate_tmp_va + tail_byte,
                            .dst_va = kv.partial_gate_vas[owner],
                            .n_elems = head_dim,
                            .pad0 = 0,
                        });
                    }
                }

                if (new_rows > 0) {
                    const main_dst_va = kv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2;
                    const idx_dst_va = kv.index_k_vas[owner] + @as(u64, row_start) * idx_dim * 2;
                    try self.sub(self.k.rmsnorm, .{ new_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                        .x_va = main_dst_va,
                        .w_va = comp.norm_va,
                        .out_va = main_dst_va,
                        .m_tokens = new_rows,
                        .hidden = head_dim,
                        .in_stride = head_dim,
                        .out_stride = head_dim,
                        .w_is_bf16 = @intFromBool(comp.norm_is_bf16),
                        .in_is_f32 = 0,
                        .out_is_f32 = 0,
                        .eps = eps,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rmsnorm, .owner = @intCast(owner), .ratio = ratio });

                    if (idxr.wk.? == .hi2_v6) {
                        try self.quantizeAct(main_dst_va, new_rows, head_dim, self.x_i8_va, self.x_sc_va);
                        try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_quant_x, .owner = @intCast(owner), .ratio = ratio });
                        try self.projectMatrix(idxr.wk.?, main_dst_va, self.x_i8_va, self.x_sc_va, new_rows, idx_dst_va);
                        try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_idx_wk_out, .owner = @intCast(owner), .ratio = ratio });
                    } else {
                        try self.projectMatrix(idxr.wk.?, main_dst_va, self.x_i8_va, self.x_sc_va, new_rows, idx_dst_va);
                        const wk_patch_kind: @TypeOf(@as(DecodePatch, undefined).kind) = switch (idxr.wk.?) {
                            .dense => .kv_dense_wk,
                            .mxfp8 => .kv_mxfp8_wk,
                            .mxfp4 => .kv_mxfp4_wk,
                            .hi2_v6 => unreachable,
                        };
                        try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = wk_patch_kind, .owner = @intCast(owner), .ratio = ratio });
                    }
                    try self.sub(self.k.rmsnorm, .{ new_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                        .x_va = idx_dst_va,
                        .w_va = idxr.k_norm_va,
                        .out_va = idx_dst_va,
                        .m_tokens = new_rows,
                        .hidden = idx_dim,
                        .in_stride = idx_dim,
                        .out_stride = idx_dim,
                        .w_is_bf16 = @intFromBool(idxr.k_norm_is_bf16),
                        .in_is_f32 = 0,
                        .out_is_f32 = 0,
                        .eps = eps,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rmsnorm, .owner = @intCast(owner | 0x80), .ratio = ratio });
                    try self.sub(self.k.rope_partial, .{ 1, new_rows, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                        .x_va = idx_dst_va,
                        .m_tokens = new_rows,
                        .n_heads = 1,
                        .head_dim = idx_dim,
                        .rope_dim = mc.qk_rope_head_dim,
                        .start_pos = row_start * ratio,
                        .pos_stride = ratio,
                        .inverse = 0,
                        .compressed = 1,
                        .orig_max_pos = mc.rope_compress_orig_max_pos,
                        .theta = mc.compress_rope_theta,
                        .factor = mc.rope_compress_factor,
                        .beta_fast = mc.rope_compress_beta_fast,
                        .beta_slow = mc.rope_compress_beta_slow,
                        .pad0 = 0,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rope_idx, .owner = @intCast(owner), .ratio = ratio });

                    try self.sub(self.k.rope_partial, .{ 1, new_rows, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                        .x_va = main_dst_va,
                        .m_tokens = new_rows,
                        .n_heads = 1,
                        .head_dim = head_dim,
                        .rope_dim = mc.qk_rope_head_dim,
                        .start_pos = row_start * ratio,
                        .pos_stride = ratio,
                        .inverse = 0,
                        .compressed = 1,
                        .orig_max_pos = mc.rope_compress_orig_max_pos,
                        .theta = mc.compress_rope_theta,
                        .factor = mc.rope_compress_factor,
                        .beta_fast = mc.rope_compress_beta_fast,
                        .beta_slow = mc.rope_compress_beta_slow,
                        .pad0 = 0,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rope_main, .owner = @intCast(owner), .ratio = ratio });
                }
            }

            // 4. Indexer scoring & topk if index_source
            if (lay.is_index_source) {
                const idxr = lay.indexer.?;
                const owner = lay.index_source_slot.?;
                const kv_owner = lay.kv_source_slot.?;
                const max_c_rows: u32 = (start_pos + m_tokens) / ratio;
                if (max_c_rows > 0) {
                    // Reuse x_i8_alt_va/x_sc_alt_va quantized from qr_va above (or raw qr_va for MXFP/BF16).
                    try self.projectMatrix(idxr.wq_b, self.qr_va, self.x_i8_alt_va, self.x_sc_alt_va, m_tokens, self.q_idx_va);
                    try self.sub(self.k.rope_partial, .{ idx_heads, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                        .x_va = self.q_idx_va,
                        .m_tokens = m_tokens,
                        .n_heads = idx_heads,
                        .head_dim = idx_dim,
                        .rope_dim = mc.qk_rope_head_dim,
                        .start_pos = start_pos,
                        .pos_stride = 1,
                        .inverse = 0,
                        .compressed = 1,
                        .orig_max_pos = mc.rope_compress_orig_max_pos,
                        .theta = mc.compress_rope_theta,
                        .factor = mc.rope_compress_factor,
                        .beta_fast = mc.rope_compress_beta_fast,
                        .beta_slow = mc.rope_compress_beta_slow,
                        .pad0 = 0,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

                    const use_cand: u32 = if (mc.candidate_source_layer_id >= 0 and li > @as(usize, @intCast(mc.candidate_source_layer_id))) 1 else 0;
                    const is_cand_src: bool = (mc.candidate_source_layer_id >= 0 and li == @as(usize, @intCast(mc.candidate_source_layer_id)));

                    if (m_tokens >= 16 and idx_dim == 128) {
                        try self.sub(self.k.indexer_score_nax, .{ (max_c_rows + 31) / 32, (m_tokens + 31) / 32, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
                            .q_idx_va = self.q_idx_va,
                            .weights_va = self.w_idx_va,
                            .k_idx_va = kv.index_k_vas[kv_owner],
                            .cand_mask_va = if (use_cand != 0) kv.cand_mask_va else 0,
                            .out_scores_va = self.scores_va,
                            .m_tokens = m_tokens,
                            .kv_len = max_c_rows,
                            .max_kv_stride = max_c_rows,
                            .n_heads = idx_heads,
                            .head_dim = idx_dim,
                            .use_cand_mask = use_cand,
                            .start_pos = start_pos,
                            .ratio = ratio,
                            .weight_scale = idx_w_scale,
                            .pad0 = 0,
                        });
                    } else if (idx_dim == 128 and idx_heads <= 32 and self.k.indexer_score_m1_nax != null) {
                        try self.sub(self.k.indexer_score_m1_nax.?, .{ (max_c_rows + 31) / 32, m_tokens, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
                            .q_idx_va = self.q_idx_va,
                            .weights_va = self.w_idx_va,
                            .k_idx_va = kv.index_k_vas[kv_owner],
                            .cand_mask_va = if (use_cand != 0) kv.cand_mask_va else 0,
                            .out_scores_va = self.scores_va,
                            .m_tokens = m_tokens,
                            .kv_len = max_c_rows,
                            .max_kv_stride = max_c_rows,
                            .n_heads = idx_heads,
                            .head_dim = idx_dim,
                            .use_cand_mask = use_cand,
                            .start_pos = start_pos,
                            .ratio = ratio,
                            .weight_scale = idx_w_scale,
                            .pad0 = 0,
                        });
                        try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score_nax, .ratio = ratio, .m_tokens = m_tokens });
                    } else {
                        try self.sub(self.k.indexer_score, .{ max_c_rows, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
                            .q_idx_va = self.q_idx_va,
                            .weights_va = self.w_idx_va,
                            .k_idx_va = kv.index_k_vas[kv_owner],
                            .cand_mask_va = if (use_cand != 0) kv.cand_mask_va else 0,
                            .out_scores_va = self.scores_va,
                            .m_tokens = m_tokens,
                            .kv_len = max_c_rows,
                            .max_kv_stride = max_c_rows,
                            .n_heads = idx_heads,
                            .head_dim = idx_dim,
                            .use_cand_mask = use_cand,
                            .start_pos = start_pos,
                            .ratio = ratio,
                            .weight_scale = idx_w_scale,
                            .pad0 = 0,
                        });
                        try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score, .ratio = ratio, .m_tokens = m_tokens });
                    }

                    try self.sub(self.k.indexer_topk, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkArgs{
                        .scores_va = self.scores_va,
                        .out_indices_va = self.selected_slots[owner],
                        .out_cand_va = if (is_cand_src) kv.cand_mask_va else 0,
                        .m_tokens = m_tokens,
                        .score_stride = max_c_rows,
                        .start_pos = start_pos,
                        .ratio = ratio,
                        .fixed_kv_len = max_c_rows,
                        .topk = idx_topk,
                        .candidate_blocks = if (is_cand_src) mc.candidate_topk_blocks else 0,
                        .block_size = mc.candidate_block_size,
                    });
                    try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_topk, .ratio = ratio, .m_tokens = m_tokens });
                }
            }

            // 5. Sparse MLA + SWA window store + inverse RoPE + grouped wo_a -> wo_b
            if (do_prof) try profTick.tick(self, &p_acc, 2, &t_ph);
            const win_layer_va = kv.window_va + li * kv.window_cap * head_dim * 2;
            const kv_owner_opt = lay.kv_source_slot;
            const idx_owner_opt = lay.index_source_slot;
            if (self.k.sparse_mla_mqa_nax != null and head_dim == 512) {
                const split_k: u32 = if (m_tokens == 1) 16 else if (m_tokens <= 8) 8 else 1;
                const mqa_args = abi.Hix2Ds41SparseMlaMqaArgs{
                    .q_va = self.q_va,
                    .window_va = win_layer_va,
                    .recent_kv_va = self.kv_va,
                    .main_kv_va = if (kv_owner_opt) |ko| kv.main_kv_vas[ko] else 0,
                    .selected_va = if (idx_owner_opt) |io_slot| self.selected_slots[io_slot] else 0,
                    .sink_va = lay.attn_sink_va,
                    .out_va = self.o_va,
                    .partial_o_va = self.mla_part_o_va,
                    .partial_lse_va = self.mla_part_lse_va,
                    .m_tokens = m_tokens,
                    .start_pos = start_pos,
                    .n_heads = n_heads,
                    .head_dim = head_dim,
                    .window_cap = kv.window_cap,
                    .ratio = ratio,
                    .selected_k = idx_topk,
                    .selected_stride = idx_topk,
                    .prefill_kv_len = m_tokens,
                    .split_k = split_k,
                    .scale = mla_scale,
                    .pad0 = 0,
                };
                try self.sub(self.k.sparse_mla_mqa_nax.?, .{ (n_heads + 31) / 32, m_tokens, split_k }, .{ 256, 1, 1 }, mqa_args);
                try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_mqa_pos });
                if (split_k > 1) {
                    try self.sub(self.k.sparse_mla_splitk_reduce, .{ n_heads, m_tokens, 1 }, .{ 256, 1, 1 }, mqa_args);
                }
            } else {
                try self.sub(self.k.sparse_mla, .{ n_heads, m_tokens, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41SparseMlaArgs{
                    .q_va = self.q_va,
                    .window_va = win_layer_va,
                    .recent_kv_va = self.kv_va,
                    .main_kv_va = if (kv_owner_opt) |ko| kv.main_kv_vas[ko] else 0,
                    .selected_va = if (idx_owner_opt) |io_slot| self.selected_slots[io_slot] else 0,
                    .sink_va = lay.attn_sink_va,
                    .out_va = self.o_va,
                    .m_tokens = m_tokens,
                    .start_pos = start_pos,
                    .n_heads = n_heads,
                    .head_dim = head_dim,
                    .window_cap = kv.window_cap,
                    .ratio = ratio,
                    .selected_k = idx_topk,
                    .selected_stride = idx_topk,
                    .prefill_kv_len = m_tokens,
                    .scale = mla_scale,
                });
                try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_pos });
            }

            const win_rows = @min(m_tokens, kv.window_cap);
            const win_skip = m_tokens - win_rows;
            try self.sub(self.k.kv_window_store, .{ win_rows, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41KvWindowStoreArgs{
                .kv_va = self.kv_va + @as(u64, win_skip) * head_dim * 2,
                .window_va = win_layer_va,
                .m_tokens = win_rows,
                .start_pos = start_pos + win_skip,
                .hidden = head_dim,
                .window_cap = kv.window_cap,
            });
            try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .win_store_pos });

            try self.sub(self.k.rope_partial, .{ n_heads, m_tokens, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = self.o_va,
                .m_tokens = m_tokens,
                .n_heads = n_heads,
                .head_dim = head_dim,
                .rope_dim = mc.qk_rope_head_dim,
                .start_pos = start_pos,
                .pos_stride = 1,
                .inverse = 1,
                .compressed = compressed,
                .orig_max_pos = orig_pos,
                .theta = rope_theta,
                .factor = mc.rope_compress_factor,
                .beta_fast = mc.rope_compress_beta_fast,
                .beta_slow = mc.rope_compress_beta_slow,
                .pad0 = 0,
            });
            try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

            // Grouped wo_a (o_groups=8, each 4096 in -> 1024 out; o_va is [M, 64*512])
            if (do_prof) try profTick.tick(self, &p_acc, 3, &t_ph);
            const o_grp_in = (n_heads * head_dim) / o_groups; // 4096
            var wo_a_all_hi2 = (lay.wo_a_descs_va != 0);
            var wo_a_all_2p = wo_a_all_hi2 and
                (m_tokens >= self.rcfg.prefill_nax_min_m) and
                (o_groups > 0) and
                (o_grp_in & 31) == 0 and (o_rank & 15) == 0 and
                self.w.mc.hi2_blk_k == 0 and self.w.mc.hi2_rot_in <= 128 and
                self.k.fwht_quant_i8_grouped != null and self.k.v6_wo_a_pf_nax_64x64_2p != null;
            var wo_a_all_p8 = wo_a_all_hi2;
            if (wo_a_all_hi2) {
                for (0..o_groups) |g| {
                    switch (lay.wo_a_groups[g]) {
                        .hi2_v6 => |m| {
                            if ((m.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) {
                                wo_a_all_hi2 = false;
                                wo_a_all_2p = false;
                                wo_a_all_p8 = false;
                            } else {
                                if ((m.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0 or m.desc.blk_k != 0 or m.desc.k_cols != o_grp_in or m.desc.r_total != o_rank) {
                                    wo_a_all_2p = false;
                                    wo_a_all_p8 = false;
                                } else if (m.desc.uniform_cid != 23) {
                                    wo_a_all_p8 = false;
                                }
                            }
                        },
                        else => {
                            wo_a_all_hi2 = false;
                            wo_a_all_2p = false;
                            wo_a_all_p8 = false;
                        },
                    }
                }
            }
            if (wo_a_all_2p) {
                try self.sub(self.k.fwht_quant_i8_grouped.?, .{ m_tokens * o_groups, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
                    .x_va = self.o_va,
                    .inv_col_scale_va = 0,
                    .experts_desc_va = 0,
                    .router_ids_va = 0,
                    .out_i8_va = self.x_i8_va,
                    .out_sc_va = self.x_sc_va,
                    .n_rows = m_tokens * o_groups,
                    .x_src_div = 1,
                    .expert_mod = @intCast(o_groups),
                    .k_cols = o_grp_in,
                    .rot_in = self.w.mc.hi2_rot_in,
                    .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
                    .gate_cap = 0.0,
                    .up_cap = 0.0,
                    .col_off = 0,
                    .seed = self.w.mc.hi2_col_seed,
                });
                const n_kt_wo = o_grp_in / 16;
                try self.sub(self.k.v6_decode_batch_i8_soa_u4, .{ o_rank / 16, (n_kt_wo + 15) / 16, o_groups }, .{ 128, 1, 1 }, abi.Hix2V6DecodeBatchI8Args{
                    .desc_va = lay.wo_a_descs_va,
                    .active_eids_va = 0,
                    .out_i8_va = self.w_i8_pf_va,
                    .r_total = o_rank,
                    .n_kt = n_kt_wo,
                    .expert_mod = @intCast(o_groups),
                    .u_off = 0,
                    .u_cnt = @intCast(o_groups),
                    ._pad0 = 0,
                });
                try self.sub(self.k.v6_wo_a_pf_nax_64x64_2p.?, .{ (o_rank + 63) / 64, (m_tokens + 63) / 64, o_groups }, .{ 128, 1, 1 }, abi.Hix2V6MoeTwoPassArgs{
                    .x_g_i8_va = self.x_i8_va,
                    .x_g_sc_va = self.x_sc_va,
                    .w_batch_i8_va = self.w_i8_pf_va,
                    .desc_va = lay.wo_a_descs_va,
                    .active_eids_va = 0,
                    .active_offs_va = 0,
                    .sorted_pairs_va = 0,
                    .out_va = self.grouped_va,
                    .out_stride = o_groups * o_rank,
                    .expert_mod = @intCast(o_groups),
                    .u_off = m_tokens,
                    .u_cnt = @intCast(o_groups),
                    .out_f32 = 0,
                    ._pad0 = 0,
                });
            } else if (wo_a_all_hi2) {
                try self.quantizeAct(self.o_va, m_tokens * o_groups, o_grp_in, self.x_i8_va, self.x_sc_va);
                const wo_args = abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.wo_a_descs_va,
                    .router_ids_va = 0,
                    .out_va = self.grouped_va,
                    .m_tokens = if (m_tokens == 1) @intCast(o_groups) else m_tokens,
                    .out_stride = o_rank,
                    .expert_mod = @intCast(o_groups),
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = 0,
                };
                if (m_tokens == 1) {
                    const m1_wo: M1KernelSel = if (wo_a_all_p8 and self.m1_kernel_override != 1)
                        (if (self.k.v6_gemv_a8_dsv41_p8_r4) |mk|
                            .{ .kd = mk, .blk = .{ 128, 1, 1 }, .row_div = 4 }
                        else
                            .{ .kd = self.k.v6_gemv_a8_dsv41_soa_u4, .blk = .{ 128, 1, 1 } })
                    else
                        self.selectM1Kernel(true);
                    try self.sub(m1_wo.kd, .{ (o_rank + m1_wo.row_div - 1) / m1_wo.row_div, o_groups, 1 }, m1_wo.blk, wo_args);
                } else if (m_tokens <= 8) {
                    if (wo_a_all_p8 and self.m1_kernel_override != 1 and (o_grp_in & 63) == 0 and (o_rank & 15) == 0 and self.k.v6_p8_nax_16x64 != null) {
                        try self.sub(self.k.v6_p8_nax_16x64.?, .{ (o_rank + 63) / 64, 1, @intCast(o_groups) }, .{ 128, 1, 1 }, wo_args);
                    } else {
                        try self.sub(self.k.v6_wo_a_dsv41_sk16_m8, .{ (o_rank + 15) / 16, o_groups, 1 }, .{ 512, 1, 1 }, wo_args);
                    }
                } else {
                    try self.sub(self.k.v6_wo_a_tg_nax_64x64, .{ (o_rank + 63) / 64, (m_tokens + 63) / 64, o_groups }, .{ 256, 1, 1 }, wo_args);
                }
            } else {
                const row_in_stride = n_heads * head_dim;
                const row_out_stride = o_groups * o_rank;
                const in_elems = m_tokens * o_grp_in;
                const out_elems = m_tokens * o_rank;
                for (0..o_groups) |g| {
                    try self.sub(self.k.strided_copy_2d, .{ (in_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                        .src_va = self.o_va + @as(u64, g) * o_grp_in * 2,
                        .dst_va = self.q_idx_va,
                        .m_tokens = m_tokens,
                        .width = o_grp_in,
                        .src_stride = row_in_stride,
                        .dst_stride = o_grp_in,
                    });
                    if (lay.wo_a_groups[g] == .hi2_v6) try self.quantizeAct(self.q_idx_va, m_tokens, o_grp_in, self.x_i8_va, self.x_sc_va);
                    try self.projectMatrix(lay.wo_a_groups[g], self.q_idx_va, self.x_i8_va, self.x_sc_va, m_tokens, self.norm_out_va);
                    try self.sub(self.k.strided_copy_2d, .{ (out_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                        .src_va = self.norm_out_va,
                        .dst_va = self.grouped_va + @as(u64, g) * o_rank * 2,
                        .m_tokens = m_tokens,
                        .width = o_rank,
                        .src_stride = o_rank,
                        .dst_stride = row_out_stride,
                    });
                }
            }
            const o_tot = o_groups * o_rank;
            if (lay.wo_b == .hi2_v6) try self.quantizeAct(self.grouped_va, m_tokens, o_tot, self.x_i8_va, self.x_sc_va);
            try self.projectMatrix(lay.wo_b, self.grouped_va, self.x_i8_va, self.x_sc_va, m_tokens, self.delta_va);

            try self.sub(self.k.mhc_combine, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                .res_va = self.res_va,
                .delta_va = self.delta_va,
                .gates_va = cur_gates_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .res_is_f32 = 1,
                .pad0 = 0,
            });
            std.mem.swap(u64, &cur_gates_va, &cur_prev_gates_va);
            has_prev = true;

            // 6. FFN Delayed mHC + MoE (routed top_k + shared; Engram layers gated by validateEngramSupport)
            if (do_prof) try profTick.tick(self, &p_acc, 4, &t_ph);
            const ffn_mhc_args = abi.Hix2Ds41MhcGatesSplitArgs{
                .res_va = self.res_va,
                .fn_va = lay.hc_ffn.fn_va,
                .base_va = lay.hc_ffn.base_va,
                .scale_va = lay.hc_ffn.scale_va,
                .part_va = self.mhc_part_va,
                .out_gates_va = cur_gates_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .n_chunks = if (m_tokens <= 8 and self.k.mhc_gates_p1_r25 != null) 8 else 64,
                .sinkhorn_iters = mc.hc_sinkhorn_iters,
                .hc_eps = mc.hc_eps,
                .rms_eps = eps,
                .res_is_f32 = 1,
                .pad0 = 0,
            };
            if (m_tokens >= 64 and self.k.mhc_gates_pf_nax != null and self.k.mhc_gates_pf_sq_p2 != null) {
                try self.sub(self.k.mhc_gates_pf_nax.?, .{ 1, (m_tokens + 15) / 16, 1 }, .{ 128, 1, 1 }, ffn_mhc_args);
                try self.sub(self.k.mhc_gates_pf_sq_p2.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, ffn_mhc_args);
            } else if (m_tokens <= 8 and self.k.mhc_gates_p1_r25 != null) {
                try self.sub(self.k.mhc_gates_p1_r25.?, .{ m_tokens, 25, 8 }, .{ 128, 1, 1 }, ffn_mhc_args);
                try self.sub(self.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, ffn_mhc_args);
            } else {
                try self.sub(self.k.mhc_gates_p1, .{ m_tokens, 64, 1 }, .{ 128, 1, 1 }, ffn_mhc_args);
                try self.sub(self.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, ffn_mhc_args);
            }
            const ffn_need_norm_i8 = (lay.shared_w1 == .hi2_v6) or (lay.shared_w3 == .hi2_v6) or (!lay.moe_is_mxfp);
            const ffn_fused_norm = ffn_need_norm_i8 and self.k.ds41_rmsnorm_fwht_i8 != null and self.w.mc.hi2_rot_in <= 128 and (h & 127) == 0 and h <= 5120;
            if (ffn_fused_norm) {
                try self.sub(self.k.ds41_rmsnorm_fwht_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                    .x_va = self.res_va,
                    .w_va = lay.ffn_norm_va,
                    .out_f16_va = self.norm_out_va,
                    .out_i8_va = self.x_i8_va,
                    .out_sc_va = self.x_sc_va,
                    .prev_gates_va = cur_prev_gates_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .in_stride = 4 * h,
                    .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                    .in_is_f32 = 2,
                    .rot_in = self.w.mc.hi2_rot_in,
                    .col_off = 0,
                    .seed = self.w.mc.hi2_col_seed,
                    .eps = eps,
                    .has_prev = 1,
                });
            } else {
                try self.sub(self.k.mhc_pre_mix, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                    .res_va = self.res_va,
                    .prev_gates_va = cur_prev_gates_va,
                    .out_va = self.layer_in_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .has_prev = 1,
                    .io_flags = 3,
                });
                try self.sub(self.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                    .x_va = self.layer_in_va,
                    .w_va = lay.ffn_norm_va,
                    .out_va = self.norm_out_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .in_stride = h,
                    .out_stride = h,
                    .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                    .in_is_f32 = 1,
                    .out_is_f32 = 0,
                    .eps = eps,
                });
            }

            const rt_args = abi.Hix2Ds41RouterSplitArgs{
                .x_va = self.norm_out_va,
                .gate_w_va = lay.gate_w_va,
                .gate_bias_va = lay.gate_bias_va,
                .scores_va = self.router_sc_va,
                .choices_va = self.router_ch_va,
                .out_eids_va = self.eids_va,
                .out_weights_va = self.eweights_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .n_experts = ne,
                .top_k = tk,
                .w_is_bf16 = @intFromBool(lay.gate_w_is_bf16),
                .scoring_sqrtsoftplus = @intFromBool(mc.scoring_func_sqrtsoftplus),
                .norm_topk_prob = @intFromBool(mc.norm_topk_prob),
                .routed_scaling_factor = mc.routed_scaling_factor,
            };
            if (m_tokens >= 64 and self.k.router_pf_nax != null and self.k.router_p2_raw != null) {
                try self.sub(self.k.router_pf_nax.?, .{ (ne + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, rt_args);
                try self.sub(self.k.router_p2_raw.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, rt_args);
            } else {
                try self.sub(self.k.router_p1, .{ (ne + 7) / 8, m_tokens, 1 }, .{ 256, 1, 1 }, rt_args);
                try self.sub(self.k.router_p2, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, rt_args);
            }

            if (ffn_need_norm_i8 and !ffn_fused_norm) try self.quantizeAct(self.norm_out_va, m_tokens, h, self.x_i8_va, self.x_sc_va);
            const sh_inter: u32 = sharedInterDim(mc);
            // Shared expert (m_tokens == 1 HI2 v6 batches w1+w3 in 1 launch into contiguous [2, sh_inter])
            if (m_tokens == 1 and lay.shared_w13_descs_va != 0) {
                const sh_both_p8 = !lay.shared_w13_has_cb3 and
                    lay.shared_w1 == .hi2_v6 and lay.shared_w3 == .hi2_v6 and
                    (lay.shared_w1.hi2_v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                    (lay.shared_w3.hi2_v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                    lay.shared_w1.hi2_v6.desc.uniform_cid == 23 and
                    lay.shared_w3.hi2_v6.desc.uniform_cid == 23 and
                    lay.shared_w1.hi2_v6.desc.blk_k == 0 and
                    lay.shared_w3.hi2_v6.desc.blk_k == 0;
                const sh_sel = if (sh_both_p8)
                    self.selectM1KernelForDesc(lay.shared_w1.hi2_v6.desc, true)
                else
                    self.selectM1Kernel(!lay.shared_w13_has_cb3);
                try self.sub(sh_sel.kd, .{ (sh_inter + sh_sel.row_div - 1) / sh_sel.row_div, 2, 1 }, sh_sel.blk, abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.x_i8_va,
                    .x_sc_va = self.x_sc_va,
                    .desc_va = lay.shared_w13_descs_va,
                    .router_ids_va = 0,
                    .out_va = self.gate_buf_va,
                    .m_tokens = 2,
                    .out_stride = sh_inter,
                    .expert_mod = 2,
                    .x_src_div = 2,
                    .out_f32 = 0,
                    .use_slc = 0,
                });
                if (lay.shared_w2 == .hi2_v6 and self.w.mc.hi2_rot_in <= 128) {
                    try self.sub(self.k.fwht_quant_i8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
                        .x_va = self.gate_buf_va,
                        .inv_col_scale_va = 0,
                        .experts_desc_va = 0,
                        .router_ids_va = 0,
                        .out_i8_va = self.x_i8_alt_va,
                        .out_sc_va = self.x_sc_alt_va,
                        .n_rows = 1,
                        .x_src_div = 1,
                        .expert_mod = 1,
                        .k_cols = sh_inter,
                        .rot_in = self.w.mc.hi2_rot_in,
                        .swiglu_mode = abi.HIX2_ACT_SWIGLU_SOFTCAPPED,
                        .gate_cap = mc.swiglu_limit,
                        .up_cap = mc.swiglu_limit,
                        .col_off = 0,
                        .seed = self.w.mc.hi2_col_seed,
                    });
                } else {
                    try self.sub(self.k.clamped_swiglu, .{ (sh_inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                        .gate_va = self.gate_buf_va,
                        .up_va = self.gate_buf_va + @as(u64, sh_inter) * 2,
                        .out_va = self.gate_buf_va,
                        .n_rows = 1,
                        .inter_dim = sh_inter,
                        .in_stride = sh_inter,
                        .out_stride = sh_inter,
                        .limit = mc.swiglu_limit,
                        .pad0 = 0,
                    });
                    if (lay.shared_w2 == .hi2_v6) try self.quantizeAct(self.gate_buf_va, m_tokens, sh_inter, self.x_i8_alt_va, self.x_sc_alt_va);
                }
            } else {
                try self.projectMatrix(lay.shared_w1, self.norm_out_va, self.x_i8_va, self.x_sc_va, m_tokens, self.gate_buf_va);
                try self.projectMatrix(lay.shared_w3, self.norm_out_va, self.x_i8_va, self.x_sc_va, m_tokens, self.up_buf_va);
                try self.sub(self.k.clamped_swiglu, .{ (m_tokens * sh_inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                    .gate_va = self.gate_buf_va,
                    .up_va = self.up_buf_va,
                    .out_va = self.gate_buf_va,
                    .n_rows = m_tokens,
                    .inter_dim = sh_inter,
                    .in_stride = sh_inter,
                    .out_stride = sh_inter,
                    .limit = mc.swiglu_limit,
                    .pad0 = 0,
                });
                if (lay.shared_w2 == .hi2_v6) try self.quantizeAct(self.gate_buf_va, m_tokens, sh_inter, self.x_i8_alt_va, self.x_sc_alt_va);
            }
            try self.projectMatrix(lay.shared_w2, self.gate_buf_va, self.x_i8_alt_va, self.x_sc_alt_va, m_tokens, self.shared_out_va);

            // Routed experts w1 & w3
            if (do_prof) try profTick.tick(self, &p_acc, 5, &t_ph);
            const pairs = m_tokens * tk;
            if (lay.moe_is_mxfp) {
                const mk = self.mk_opt.?;
                try self.resolveOffloadedMoEMap(lay, pairs);
                const use_moe_gemv = (m_tokens <= 8);
                const block_m: u32 = if (use_moe_gemv) 4 else 32;
                try self.sub(mk.mxfp_moe_sort, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MxfpMoeSortArgs{
                    .eids_va = self.eids_va,
                    .sorted_token_ids_va = self.moe_sorted_pairs_va,
                    .expert_ids_va = self.moe_act_eids_va,
                    .num_tokens_post_padded_va = self.moe_num_pad_va,
                    .size_m = m_tokens,
                    .top_k = tk,
                    .n_experts = ne,
                    .block_m = block_m,
                    .identity_routes = 0,
                    .pad0 = 0,
                });
                const max_act_blocks: u32 = (pairs + @min(pairs, ne) * (block_m - 1) + block_m - 1) / block_m;
                if (!lay.moe_resident) {
                    const remap_k = self.remap_i32_k orelse return error.MissingKernel;
                    try self.sub(remap_k, .{ (max_act_blocks + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RemapI32Args{
                        .map_va = self.moe_slot_map_s.va,
                        .vals_va = self.moe_act_eids_va,
                        .n_elems = max_act_blocks,
                        .map_len = ne,
                    });
                }
                if (lay.moe_is_mxfp4) {
                    const k13 = if (use_moe_gemv) mk.mxfp4_moe_gemv else mk.mxfp4_moe_gemm;
                    const gx13: u32 = if (use_moe_gemv) (inter + 1) / 2 else (inter + 63) / 64;
                    const blk13: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                    try self.sub(k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp4MoeArgs{
                        .a_va = self.norm_out_va,
                        .a_scale_va = 0,
                        .c_va = self.gate_buf_va,
                        .b_q_va = lay.experts_w1_q_va,
                        .b_scale_va = lay.experts_w1_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = self.moe_sorted_pairs_va,
                        .expert_ids_va = self.moe_act_eids_va,
                        .num_tokens_post_padded_va = self.moe_num_pad_va,
                        .size_m = m_tokens,
                        .size_n = inter,
                        .size_k = h,
                        .top_k = tk,
                        .expert_weight_stride = lay.w13_weight_stride,
                        .expert_scales_stride = lay.w13_scales_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .use_slc = 0,
                        .out_f32 = 0,
                    });
                    try self.sub(k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp4MoeArgs{
                        .a_va = self.norm_out_va,
                        .a_scale_va = 0,
                        .c_va = self.up_buf_va,
                        .b_q_va = lay.experts_w3_q_va,
                        .b_scale_va = lay.experts_w3_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = self.moe_sorted_pairs_va,
                        .expert_ids_va = self.moe_act_eids_va,
                        .num_tokens_post_padded_va = self.moe_num_pad_va,
                        .size_m = m_tokens,
                        .size_n = inter,
                        .size_k = h,
                        .top_k = tk,
                        .expert_weight_stride = lay.w13_weight_stride,
                        .expert_scales_stride = lay.w13_scales_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .use_slc = 0,
                        .out_f32 = 0,
                    });
                } else {
                    const k13 = if (use_moe_gemv) mk.mxfp8_moe_gemv else mk.mxfp8_moe_gemm;
                    const gx13: u32 = if (use_moe_gemv) (inter + 1) / 2 else (inter + 63) / 64;
                    const blk13: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                    try self.sub(k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp8MoeArgs{
                        .a_va = self.norm_out_va,
                        .a_scale_va = 0,
                        .c_va = self.gate_buf_va,
                        .b_q_va = lay.experts_w1_q_va,
                        .b_scale_va = lay.experts_w1_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = self.moe_sorted_pairs_va,
                        .expert_ids_va = self.moe_act_eids_va,
                        .num_tokens_post_padded_va = self.moe_num_pad_va,
                        .size_m = m_tokens,
                        .size_n = inter,
                        .size_k = h,
                        .group_size = 32,
                        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                        .top_k = tk,
                        .expert_weight_stride = lay.w13_weight_stride * 4,
                        .expert_scales_stride = lay.w13_scales_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .use_slc = 0,
                        .a_scale_k_groups = 0,
                        .out_f32 = 0,
                        .pad = 0,
                    });
                    try self.sub(k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp8MoeArgs{
                        .a_va = self.norm_out_va,
                        .a_scale_va = 0,
                        .c_va = self.up_buf_va,
                        .b_q_va = lay.experts_w3_q_va,
                        .b_scale_va = lay.experts_w3_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = self.moe_sorted_pairs_va,
                        .expert_ids_va = self.moe_act_eids_va,
                        .num_tokens_post_padded_va = self.moe_num_pad_va,
                        .size_m = m_tokens,
                        .size_n = inter,
                        .size_k = h,
                        .group_size = 32,
                        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                        .top_k = tk,
                        .expert_weight_stride = lay.w13_weight_stride * 4,
                        .expert_scales_stride = lay.w13_scales_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .use_slc = 0,
                        .a_scale_k_groups = 0,
                        .out_f32 = 0,
                        .pad = 0,
                    });
                }
                try self.sub(self.k.clamped_swiglu, .{ (pairs * inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                    .gate_va = self.gate_buf_va,
                    .up_va = self.up_buf_va,
                    .out_va = self.gate_buf_va,
                    .n_rows = pairs,
                    .inter_dim = inter,
                    .in_stride = inter,
                    .out_stride = inter,
                    .limit = mc.swiglu_limit,
                    .pad0 = 0,
                });
                if (lay.moe_is_mxfp4) {
                    const k2 = if (use_moe_gemv) mk.mxfp4_moe_gemv else mk.mxfp4_moe_gemm;
                    const gx2: u32 = if (use_moe_gemv) (h + 1) / 2 else (h + 63) / 64;
                    const blk2: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                    try self.sub(k2, .{ gx2, max_act_blocks, 1 }, blk2, abi.Hix2Mxfp4MoeArgs{
                        .a_va = self.gate_buf_va,
                        .a_scale_va = 0,
                        .c_va = self.routed_out_va,
                        .b_q_va = lay.experts_w2_q_va,
                        .b_scale_va = lay.experts_w2_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = self.moe_sorted_pairs_va,
                        .expert_ids_va = self.moe_act_eids_va,
                        .num_tokens_post_padded_va = self.moe_num_pad_va,
                        .size_m = pairs,
                        .size_n = h,
                        .size_k = inter,
                        .top_k = 1,
                        .expert_weight_stride = lay.w2_weight_stride,
                        .expert_scales_stride = lay.w2_scales_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .use_slc = 0,
                        .out_f32 = 0,
                    });
                } else {
                    const k2 = if (use_moe_gemv) mk.mxfp8_moe_gemv else mk.mxfp8_moe_gemm;
                    const gx2: u32 = if (use_moe_gemv) (h + 1) / 2 else (h + 63) / 64;
                    const blk2: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                    try self.sub(k2, .{ gx2, max_act_blocks, 1 }, blk2, abi.Hix2Mxfp8MoeArgs{
                        .a_va = self.gate_buf_va,
                        .a_scale_va = 0,
                        .c_va = self.routed_out_va,
                        .b_q_va = lay.experts_w2_q_va,
                        .b_scale_va = lay.experts_w2_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = self.moe_sorted_pairs_va,
                        .expert_ids_va = self.moe_act_eids_va,
                        .num_tokens_post_padded_va = self.moe_num_pad_va,
                        .size_m = pairs,
                        .size_n = h,
                        .size_k = inter,
                        .group_size = 32,
                        .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                        .top_k = 1,
                        .expert_weight_stride = lay.w2_weight_stride * 4,
                        .expert_scales_stride = lay.w2_scales_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .use_slc = 0,
                        .a_scale_k_groups = 0,
                        .out_f32 = 0,
                        .pad = 0,
                    });
                }
            } else {
                const use_dsv41_moe = !lay.moe_has_cb3;
                const use_moe_nax = (m_tokens >= 64 and mc.hi2_blk_k == 0 and !lay.moe_has_blk_scales and !lay.moe_has_cb3 and (inter & 15) == 0 and (h & 63) == 0);
                const use_chunked_moe = use_moe_nax and m_tokens >= 1024 and self.k.moe_make_chunks != null and self.k.v6_moe_nax_bucketed_bm64_bk128_chunked != null;
                const use_fused_m1_w13 = (m_tokens == 1) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (self.k.v6_moe_m1_w13_swiglu != null);
                const use_fused_m8_w13_opt = (m_tokens > 1 and m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (self.k.v6_moe_bucketed_w13_soa_h4_opt != null);
                const use_fused_m8_w13 = use_fused_m8_w13_opt or ((m_tokens > 1 and m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (self.k.v6_moe_bucketed_w13_soa_h4 != null));
                if (m_tokens > 1) {
                    const max_act_u = @min(pairs, ne);
                    try self.sub(self.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                        .eids_va = self.eids_va,
                        .active_eids_va = self.moe_act_eids_va,
                        .active_offs_va = self.moe_act_offs_va,
                        .sorted_pairs_va = self.moe_sorted_pairs_va,
                        .pairs = pairs,
                        .n_experts = ne,
                    });
                    if (use_chunked_moe) {
                        const max_chunks: u32 = max_act_u + pairs / 64;
                        try self.sub(self.k.moe_make_chunks.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                            .eids_va = 0,
                            .active_eids_va = self.moe_chunks_va,
                            .active_offs_va = self.moe_act_offs_va,
                            .sorted_pairs_va = 0,
                            .pairs = max_act_u,
                            .n_experts = max_chunks,
                        });
                        const chk_k = if (lay.moe_all_soa_shfl and self.k.v6_moe_nax_bk128_shfl != null)
                            self.k.v6_moe_nax_bk128_shfl.?
                        else
                            self.k.v6_moe_nax_bucketed_bm64_bk128_chunked.?;
                        try self.sub(chk_k, .{ (inter + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeChunkedArgs{
                            .x_i8_va = self.x_i8_va,
                            .x_sc_va = self.x_sc_va,
                            .desc_va = lay.w1_descs_va,
                            .active_eids_va = self.moe_act_eids_va,
                            .active_offs_va = self.moe_act_offs_va,
                            .sorted_pairs_va = self.moe_sorted_pairs_va,
                            .chunks_va = self.moe_chunks_va,
                            .out_va = self.gate_buf_va,
                            .max_chunks = max_chunks,
                            .out_stride = inter,
                            .expert_mod = ne,
                            .x_src_div = tk,
                            .out_f32 = 0,
                            ._pad0 = 0,
                        });
                        try self.sub(chk_k, .{ (inter + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeChunkedArgs{
                            .x_i8_va = self.x_i8_va,
                            .x_sc_va = self.x_sc_va,
                            .desc_va = lay.w3_descs_va,
                            .active_eids_va = self.moe_act_eids_va,
                            .active_offs_va = self.moe_act_offs_va,
                            .sorted_pairs_va = self.moe_sorted_pairs_va,
                            .chunks_va = self.moe_chunks_va,
                            .out_va = self.up_buf_va,
                            .max_chunks = max_chunks,
                            .out_stride = inter,
                            .expert_mod = ne,
                            .x_src_div = tk,
                            .out_f32 = 0,
                            ._pad0 = 0,
                        });
                    } else if (use_fused_m8_w13) {
                        const w13_k = if (use_fused_m8_w13_opt) self.k.v6_moe_bucketed_w13_soa_h4_opt.? else self.k.v6_moe_bucketed_w13_soa_h4.?;
                        const w13_blk: [3]u32 = if (use_fused_m8_w13_opt) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                        try self.sub(w13_k, .{ (inter + 15) / 16, max_act_u, 1 }, w13_blk, abi.Hix2V6MoeW13Args{
                            .x_i8_va = self.x_i8_va,
                            .x_sc_va = self.x_sc_va,
                            .w1_desc_va = lay.w1_descs_va,
                            .w3_desc_va = lay.w3_descs_va,
                            .active_eids_va = self.moe_act_eids_va,
                            .active_offs_va = self.moe_act_offs_va,
                            .sorted_pairs_va = self.moe_sorted_pairs_va,
                            .out_va = self.gate_buf_va,
                            .max_active_u = max_act_u,
                            .out_stride = inter,
                            .expert_mod = ne,
                            .x_src_div = tk,
                            .out_f32 = 0,
                            .grid_z = 1,
                            .swiglu_limit = mc.swiglu_limit,
                            ._pad0 = 0,
                        });
                    } else {
                        const use_bk128 = use_moe_nax and m_tokens >= 3072 and self.k.v6_moe_nax_bucketed_bm64_bk128 != null;
                        const moe_k13 = if (use_bk128)
                            self.k.v6_moe_nax_bucketed_bm64_bk128.?
                        else if (use_moe_nax)
                            (if (m_tokens >= 3072) self.k.v6_moe_nax_bucketed_bm64 else self.k.v6_moe_nax_bucketed)
                        else
                            (if (use_dsv41_moe) self.k.v6_gemv_a8_dsv41_bucketed_lds_u4 else self.k.v6_gemv_a8_bucketed);
                        const grid_x13: u32 = if (use_moe_nax) (inter + 63) / 64 else (inter + 15) / 16;
                        const blk13: [3]u32 = if (use_bk128) .{ 256, 1, 1 } else if (use_moe_nax or use_dsv41_moe) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                        try self.sub(moe_k13, .{ grid_x13, max_act_u, 1 }, blk13, abi.Hix2V6BucketGemvArgs{
                            .x_i8_va = self.x_i8_va,
                            .x_sc_va = self.x_sc_va,
                            .desc_va = lay.w1_descs_va,
                            .active_eids_va = self.moe_act_eids_va,
                            .active_offs_va = self.moe_act_offs_va,
                            .sorted_pairs_va = self.moe_sorted_pairs_va,
                            .out_va = self.gate_buf_va,
                            .max_active_u = max_act_u,
                            .out_stride = inter,
                            .expert_mod = ne,
                            .x_src_div = tk,
                            .out_f32 = 0,
                            ._pad0 = 0,
                        });
                        try self.sub(moe_k13, .{ grid_x13, max_act_u, 1 }, blk13, abi.Hix2V6BucketGemvArgs{
                            .x_i8_va = self.x_i8_va,
                            .x_sc_va = self.x_sc_va,
                            .desc_va = lay.w3_descs_va,
                            .active_eids_va = self.moe_act_eids_va,
                            .active_offs_va = self.moe_act_offs_va,
                            .sorted_pairs_va = self.moe_sorted_pairs_va,
                            .out_va = self.up_buf_va,
                            .max_active_u = max_act_u,
                            .out_stride = inter,
                            .expert_mod = ne,
                            .x_src_div = tk,
                            .out_f32 = 0,
                            ._pad0 = 0,
                        });
                    }
                } else if (use_fused_m1_w13) {
                    try self.sub(self.k.v6_moe_m1_w13_swiglu.?, .{ (inter + 15) / 16, pairs, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeM1W13Args{
                        .x_i8_va = self.x_i8_va,
                        .x_sc_va = self.x_sc_va,
                        .w1_desc_va = lay.w1_descs_va,
                        .w3_desc_va = lay.w3_descs_va,
                        .router_ids_va = self.eids_va,
                        .out_va = self.gate_buf_va,
                        .m_tokens = pairs,
                        .out_stride = inter,
                        .expert_mod = ne,
                        .x_src_div = tk,
                        .out_f32 = 0,
                        .limit = mc.swiglu_limit,
                    });
                } else {
                    const moe_sel13 = self.selectM1Kernel(use_dsv41_moe);
                    try self.sub(moe_sel13.kd, .{ (inter + moe_sel13.row_div - 1) / moe_sel13.row_div, pairs, 1 }, moe_sel13.blk, abi.Hix2V5GemvA8Args{
                        .x_i8_va = self.x_i8_va,
                        .x_sc_va = self.x_sc_va,
                        .desc_va = lay.w1_descs_va,
                        .router_ids_va = self.eids_va,
                        .out_va = self.gate_buf_va,
                        .m_tokens = pairs,
                        .out_stride = inter,
                        .expert_mod = ne,
                        .x_src_div = tk,
                        .out_f32 = 0,
                        .use_slc = 0,
                    });
                    try self.sub(moe_sel13.kd, .{ (inter + moe_sel13.row_div - 1) / moe_sel13.row_div, pairs, 1 }, moe_sel13.blk, abi.Hix2V5GemvA8Args{
                        .x_i8_va = self.x_i8_va,
                        .x_sc_va = self.x_sc_va,
                        .desc_va = lay.w3_descs_va,
                        .router_ids_va = self.eids_va,
                        .out_va = self.up_buf_va,
                        .m_tokens = pairs,
                        .out_stride = inter,
                        .expert_mod = ne,
                        .x_src_div = tk,
                        .out_f32 = 0,
                        .use_slc = 0,
                    });
                }
                if (!use_fused_m1_w13 and !use_fused_m8_w13) {
                    try self.sub(self.k.clamped_swiglu, .{ (pairs * inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                        .gate_va = self.gate_buf_va,
                        .up_va = self.up_buf_va,
                        .out_va = self.gate_buf_va,
                        .n_rows = pairs,
                        .inter_dim = inter,
                        .in_stride = inter,
                        .out_stride = inter,
                        .limit = mc.swiglu_limit,
                        .pad0 = 0,
                    });
                }
                try self.quantizeAct(self.gate_buf_va, pairs, inter, self.x_i8_va, self.x_sc_va);
                if (m_tokens > 1) {
                    const max_act_u = @min(pairs, ne);
                    if (use_chunked_moe) {
                        const max_chunks: u32 = max_act_u + pairs / 64;
                        const chk_k2 = if (lay.moe_all_soa_shfl and self.k.v6_moe_nax_bk128_shfl != null)
                            self.k.v6_moe_nax_bk128_shfl.?
                        else
                            self.k.v6_moe_nax_bucketed_bm64_bk128_chunked.?;
                        try self.sub(chk_k2, .{ (h + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeChunkedArgs{
                            .x_i8_va = self.x_i8_va,
                            .x_sc_va = self.x_sc_va,
                            .desc_va = lay.w2_descs_va,
                            .active_eids_va = self.moe_act_eids_va,
                            .active_offs_va = self.moe_act_offs_va,
                            .sorted_pairs_va = self.moe_sorted_pairs_va,
                            .chunks_va = self.moe_chunks_va,
                            .out_va = self.routed_out_va,
                            .max_chunks = max_chunks,
                            .out_stride = h,
                            .expert_mod = ne,
                            .x_src_div = 1,
                            .out_f32 = 0,
                            ._pad0 = 0,
                        });
                    } else {
                        const use_bkt_soa_w4 = !use_moe_nax and (m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (self.k.v6_moe_bucketed_soa_h4_w4 != null);
                        const use_bkt_soa_w2 = use_bkt_soa_w4 or (!use_moe_nax and (m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (self.k.v6_moe_bucketed_soa_h4 != null));
                        const use_bk128_2 = use_moe_nax and m_tokens >= 3072 and self.k.v6_moe_nax_bucketed_bm64_bk128 != null;
                        const moe_k2 = if (use_bk128_2)
                            self.k.v6_moe_nax_bucketed_bm64_bk128.?
                        else if (use_moe_nax)
                            (if (m_tokens >= 3072) self.k.v6_moe_nax_bucketed_bm64 else self.k.v6_moe_nax_bucketed)
                        else if (use_bkt_soa_w4)
                            self.k.v6_moe_bucketed_soa_h4_w4.?
                        else if (use_bkt_soa_w2)
                            self.k.v6_moe_bucketed_soa_h4.?
                        else
                            (if (use_dsv41_moe) self.k.v6_gemv_a8_dsv41_bucketed_lds_u4 else self.k.v6_gemv_a8_bucketed);
                        const grid_x2: u32 = if (use_moe_nax) (h + 63) / 64 else (h + 15) / 16;
                        const blk2: [3]u32 = if (use_bkt_soa_w4) .{ 128, 1, 1 } else if (use_bk128_2 or use_bkt_soa_w2) .{ 256, 1, 1 } else if (use_moe_nax or use_dsv41_moe) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                        try self.sub(moe_k2, .{ grid_x2, max_act_u, 1 }, blk2, abi.Hix2V6BucketGemvArgs{
                            .x_i8_va = self.x_i8_va,
                            .x_sc_va = self.x_sc_va,
                            .desc_va = lay.w2_descs_va,
                            .active_eids_va = self.moe_act_eids_va,
                            .active_offs_va = self.moe_act_offs_va,
                            .sorted_pairs_va = self.moe_sorted_pairs_va,
                            .out_va = self.routed_out_va,
                            .max_active_u = max_act_u,
                            .out_stride = h,
                            .expert_mod = ne,
                            .x_src_div = 1,
                            .out_f32 = 0,
                            ._pad0 = 0,
                        });
                    }
                } else {
                    const moe_sel2 = self.selectM1Kernel(use_dsv41_moe);
                    try self.sub(moe_sel2.kd, .{ (h + moe_sel2.row_div - 1) / moe_sel2.row_div, pairs, 1 }, moe_sel2.blk, abi.Hix2V5GemvA8Args{
                        .x_i8_va = self.x_i8_va,
                        .x_sc_va = self.x_sc_va,
                        .desc_va = lay.w2_descs_va,
                        .router_ids_va = self.eids_va,
                        .out_va = self.routed_out_va,
                        .m_tokens = pairs,
                        .out_stride = h,
                        .expert_mod = ne,
                        .x_src_div = 1,
                        .out_f32 = 0,
                        .use_slc = 0,
                    });
                }
            }
            if (self.k.moe_accum_mhc_combine) |am_k| {
                try self.sub(am_k, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumMhcArgs{
                    .routed_va = self.routed_out_va,
                    .shared_va = self.shared_out_va,
                    .weights_va = self.eweights_va,
                    .res_va = self.res_va,
                    .gates_va = cur_gates_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .top_k = tk,
                    .has_shared = 1,
                    .res_is_f32 = 1,
                    .pad0 = 0,
                });
            } else {
                try self.sub(self.k.moe_accum, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumArgs{
                    .routed_va = self.routed_out_va,
                    .shared_va = self.shared_out_va,
                    .weights_va = self.eweights_va,
                    .out_va = self.delta_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .top_k = tk,
                    .has_shared = 1,
                });

                try self.sub(self.k.mhc_combine, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                    .res_va = self.res_va,
                    .delta_va = self.delta_va,
                    .gates_va = cur_gates_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .res_is_f32 = 1,
                    .pad0 = 0,
                });
            }
            std.mem.swap(u64, &cur_gates_va, &cur_prev_gates_va);
            if (do_prof) try profTick.tick(self, &p_acc, 6, &t_ph);
        }

        // Collapse 4 streams (last token or all verify tokens) + final norm + LM head + greedy argmax
        const n_out: u32 = if (want_all_logits) m_tokens else 1;
        const out_res_va = if (want_all_logits) self.res_va else self.res_va + @as(u64, m_tokens - 1) * hc * h * 4;
        const out_pg_va = if (want_all_logits) cur_prev_gates_va else cur_prev_gates_va + @as(u64, m_tokens - 1) * 24 * 4;
        try self.sub(self.k.mhc_collapse, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
            .res_va = out_res_va,
            .prev_gates_va = out_pg_va,
            .norm_w_va = self.w.norm_va,
            .out_va = self.hidden_last_va,
            .m_tokens = n_out,
            .hidden = h,
            .has_prev = @intFromBool(has_prev),
            .w_is_bf16 = @intFromBool(self.w.norm_is_bf16),
            .rms_eps = eps,
            .res_is_f32 = 1,
        });
        const lm_batched = (n_out > 1 and n_out <= 8);
        try self.sub(self.k.dense_bf16_gemv, .{ (mc.vocab_size + 3) / 4, if (lm_batched) 1 else n_out, 1 }, .{ 128, 1, 1 }, Hix2Ds41Bf16GemvArgs{
            .x_va = self.hidden_last_va,
            .w_va = self.w.head_va,
            .out_va = self.logits_s.va,
            .m_tokens = n_out,
            .n_rows = mc.vocab_size,
            .k_cols = h,
            .w_is_bf16 = @intFromBool(self.w.head_is_bf16),
            .out_f32 = 1,
            .pad0 = if (lm_batched) 1 else 0,
        });
        try self.sub(self.argmax_k, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxArgs{
            .logits_va = self.logits_s.va,
            .out_ids_va = self.next_tok_s.va,
            .m_tokens = n_out,
            .vocab = mc.vocab_size,
        });
        if (capture_dg) |dg| {
            if (cur_seg >= 1) {
                const s0 = seg_splits[0];
                const s1 = if (cur_seg >= 2) seg_splits[1] else dg.patches.items.len;
                for (dg.patches.items[s0..s1]) |*p| p.seg_idx = 1;
                if (cur_seg >= 2) {
                    for (dg.patches.items[s1..]) |*p| p.seg_idx = 2;
                }
            }
            dg.seg_count = cur_seg + 1;
        }
        if (do_prof) {
            try profTick.tick(self, &p_acc, 7, &t_ph);
            std.debug.print(
                "[DSV41-PROF m={d} pos={d}] engram_gpu={d:.2}ms qkv={d:.2}ms comp_idx={d:.2}ms mla={d:.2}ms wo={d:.2}ms ffn_sh={d:.2}ms moe={d:.2}ms lm={d:.2}ms | sum={d:.2}ms\n",
                .{ m_tokens, start_pos, p_acc[0], p_acc[1], p_acc[2], p_acc[3], p_acc[4], p_acc[5], p_acc[6], p_acc[7], p_acc[0] + p_acc[1] + p_acc[2] + p_acc[3] + p_acc[4] + p_acc[5] + p_acc[6] + p_acc[7] },
            );
        }
    }

    fn getOrInitKvGraphSet(self: *Runner, kv: *const KvState) *KvDecodeGraphSet {
        for (&self.decode_graphs) |*gs| {
            if (gs.kv_window_va == kv.window_va) return gs;
        }
        for (&self.decode_graphs) |*gs| {
            if (gs.kv_window_va == 0) {
                gs.kv_window_va = kv.window_va;
                return gs;
            }
        }
        const slot = self.next_graph_slot % self.decode_graphs.len;
        self.next_graph_slot += 1;
        self.decode_graphs[slot].deinit(self.allocator);
        self.decode_graphs[slot].kv_window_va = kv.window_va;
        return &self.decode_graphs[slot];
    }

    fn getOrInitKvVerifyGraphSet(self: *Runner, kv: *const KvState) *KvVerifyGraphSet {
        for (&self.verify_graphs) |*gs| {
            if (gs.kv_window_va == kv.window_va) return gs;
        }
        for (&self.verify_graphs) |*gs| {
            if (gs.kv_window_va == 0) {
                gs.kv_window_va = kv.window_va;
                return gs;
            }
        }
        const slot = self.next_verify_graph_slot % self.verify_graphs.len;
        self.next_verify_graph_slot += 1;
        self.verify_graphs[slot].deinit(self.allocator);
        self.verify_graphs[slot].kv_window_va = kv.window_va;
        return &self.verify_graphs[slot];
    }

    pub fn forwardStep(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        capture_dspark_taps: bool,
    ) !u32 {
        return self.forwardStepWithPrefetch(kv, tokens, start_pos, ngram_opt, capture_dspark_taps, null);
    }

    pub fn forwardStepWithPrefetch(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        capture_dspark_taps: bool,
        next_prefetch: ?EngramPrefetchHint,
    ) !u32 {
        if (tokens.len == 0 or tokens.len > self.rcfg.max_chunk) return error.InvalidArgs;
        const graph_taps = (self.dspark_taps_va != 0);
        const use_graph = (!self.prof_phases and !self.w.has_offloaded_moe and tokens.len == 1 and start_pos >= 2 and capture_dspark_taps == graph_taps);
        const can_async_engram = (!self.w.has_offloaded_moe and !self.prof_phases and !self.rcfg.allow_no_engram and self.w.engram != null and (tokens.len >= 64 or use_graph));
        var active_buf: u1 = 0;
        var has_async = false;
        var async_ptr: ?*AsyncEngramState = null;
        defer if (has_async) if (async_ptr) |ap| ap.join();

        const t_eng = std.Io.Timestamp.now(self.io, .awake);
        if (!use_graph and self.prefetch_eng.matches(kv.window_va, start_pos, tokens)) {
            active_buf = self.prefetch_eng.buf_idx;
            self.prefetch_eng.active = false;
            has_async = true;
            async_ptr = &self.engram_async_slots[active_buf];
        } else {
            self.cancelPrefetchEngram();
            if (can_async_engram) {
                has_async = try self.startEngramAsync(tokens, start_pos, ngram_opt, 0, &self.engram_async_slots[0]);
                if (has_async) async_ptr = &self.engram_async_slots[0];
            } else {
                try self.prepareEngram(tokens, start_pos, ngram_opt);
            }
        }
        if (self.prof_phases and (tokens.len == 1 or tokens.len >= 256)) {
            const eng_ms = @as(f64, @floatFromInt(t_eng.durationTo(std.Io.Timestamp.now(self.io, .awake)).nanoseconds)) / 1.0e6;
            std.debug.print("[DSV41-PROF m={d} pos={d}] engram_host={d:.2}ms\n", .{ tokens.len, start_pos, eng_ms });
        }
        try self.scratch_arena.copyIn(self.device, self.ids_s, std.mem.sliceAsBytes(tokens));

        if (use_graph) {
            const gs = self.getOrInitKvGraphSet(kv);
            const dg = &gs.parity[start_pos & 1];
            if (dg.seg_count == 0) {
                const seg0_bytes: usize = if (has_async) 256 * 1024 else 512 * 1024;
                dg.segs[0] = try aql_graph.AqlGraph.init(self.allocator, self.device, 0, seg0_bytes);
                try self.device.beginGraphCapture(self.q, &(dg.segs[0].?));
                errdefer {
                    _ = self.device.endGraphCapture(self.q) catch {};
                    dg.deinit(self.allocator);
                }
                try self.runForwardImpl(kv, tokens, start_pos, dg, graph_taps, false, false, 0, null);
                try self.device.endGraphCapture(self.q);
            } else {
                patchDecodeGraph(dg, kv, start_pos, &self.w.mc);
            }
            try self.replaySegmentedGraph(dg, async_ptr);
            if (has_async) {
                if (async_ptr) |ap| ap.join();
                has_async = false;
            }
        } else {
            try self.runForwardImpl(kv, tokens, start_pos, null, capture_dspark_taps, false, false, active_buf, async_ptr);
            if (has_async) {
                if (async_ptr) |ap| ap.join();
                has_async = false;
            }
            try self.device.submitBarrier(self.q, &.{}, self.sig);
            if (next_prefetch) |np| {
                try self.startPrefetchEngram(kv, np, active_buf ^ 1);
            }
            try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
        }

        var next_tok: u32 = 0;
        try self.scratch_arena.copyOut(self.device, std.mem.asBytes(&next_tok), .{
            .va = self.next_tok_s.va,
            .offset = self.next_tok_s.offset,
            .size = 4,
        });
        return next_tok;
    }

    pub fn forwardVerifyStep(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        out_logits_rows: ?[]f32,
        out_argmax: []u32,
    ) !void {
        if (tokens.len == 0 or tokens.len > self.verify_logits_cap or tokens.len > self.rcfg.max_chunk) return error.InvalidArgs;
        if (out_argmax.len != tokens.len) return error.LengthMismatch;
        if (out_logits_rows) |lr| {
            if (lr.len != tokens.len * self.w.mc.vocab_size) return error.LengthMismatch;
        }
        self.cancelPrefetchEngram();
        const use_graph = (!self.prof_phases and !self.w.has_offloaded_moe and start_pos >= 2 and tokens.len <= mtp_mod.MAX_DRAFT_BLOCK + 1 and tokens.len <= kv.window_cap);
        var has_async = false;
        var async_ptr: ?*AsyncEngramState = null;
        defer if (has_async) if (async_ptr) |ap| ap.join();
        if (use_graph and !self.rcfg.allow_no_engram and self.w.engram != null) {
            has_async = try self.startEngramAsync(tokens, start_pos, ngram_opt, 0, &self.engram_async_slots[0]);
            if (has_async) async_ptr = &self.engram_async_slots[0];
        } else {
            try self.prepareEngram(tokens, start_pos, ngram_opt);
        }
        try self.saveVerifyBackup(kv, start_pos, @intCast(tokens.len));
        try self.scratch_arena.copyIn(self.device, self.ids_s, std.mem.sliceAsBytes(tokens));
        const graph_taps = (self.dspark_taps_va != 0);
        if (use_graph) {
            const vgs = self.getOrInitKvVerifyGraphSet(kv);
            const dg = &vgs.by_m[tokens.len][start_pos & 1];
            if (dg.seg_count == 0) {
                const seg0_bytes: usize = if (has_async) 256 * 1024 else 512 * 1024;
                dg.segs[0] = try aql_graph.AqlGraph.init(self.allocator, self.device, 0, seg0_bytes);
                try self.device.beginGraphCapture(self.q, &(dg.segs[0].?));
                errdefer {
                    _ = self.device.endGraphCapture(self.q) catch {};
                    dg.deinit(self.allocator);
                }
                try self.runForwardImpl(kv, tokens, start_pos, dg, graph_taps, true, true, 0, null);
                try self.device.endGraphCapture(self.q);
            } else {
                patchDecodeGraph(dg, kv, start_pos, &self.w.mc);
            }
            try self.replaySegmentedGraph(dg, async_ptr);
            if (has_async) {
                if (async_ptr) |ap| ap.join();
                has_async = false;
            }
        } else {
            try self.runForwardImpl(kv, tokens, start_pos, null, graph_taps, true, true, 0, null);
            try self.device.submitBarrier(self.q, &.{}, self.sig);
            try self.device.waitSignal(self.q, self.sig, 60_000_000_000);
        }
        try self.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_argmax), .{
            .va = self.next_tok_s.va,
            .offset = self.next_tok_s.offset,
            .size = tokens.len * 4,
        });
        if (out_logits_rows) |lr| {
            try self.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(lr), .{
                .va = self.logits_s.va,
                .offset = self.logits_s.offset,
                .size = tokens.len * self.w.mc.vocab_size * 4,
            });
        }
    }

    /// Reads the `f32` logits vector from the last single-output `forwardStep` call (length = `mc.vocab_size`).
    pub fn readLastLogits(self: *const Runner, out_logits: []f32) !void {
        if (out_logits.len != self.w.mc.vocab_size) return error.LengthMismatch;
        try self.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_logits), .{
            .va = self.logits_s.va,
            .offset = self.logits_s.offset,
            .size = self.w.mc.vocab_size * 4,
        });
    }
};

test "deepseek41 validateEngramSupport validates Engram geometry cleanly" {
    var mc = model_config.ModelConfig{};
    mc.engram_layer_mask = 0;
    try validateEngramSupport(&mc, false);
    try validateEngramSupport(&mc, true);

    mc.engram_layer_mask = ds41_cfg.DeepSeek41Defaults.engram_layer_mask;
    mc.engram_max_ngram_size = 4;
    mc.engram_n_heads = 8;
    mc.engram_head_dim = 256;
    try validateEngramSupport(&mc, false);
    try validateEngramSupport(&mc, true);
    mc.engram_head_dim = 17;
    try std.testing.expectError(error.UnsupportedEngramLayers, validateEngramSupport(&mc, false));
    try validateEngramSupport(&mc, true);

    mc.engram_layer_mask = 0;
    mc.num_hidden_layers = 4;
    mc.quant_format = .mxfp4_mxfp8;
    try validateRunnerConfig(&mc, true);
    mc.quant_format = .mxfp4;
    try validateRunnerConfig(&mc, true);
    mc.quant_format = .mxfp8;
    try validateRunnerConfig(&mc, true);
    mc.quant_format = .none;
    try std.testing.expectError(error.UnsupportedQuantMethod, validateRunnerConfig(&mc, true));

    mc.quant_format = .hi2_v6_1;
    mc.n_routed_experts = 513;
    try std.testing.expectError(error.UnsupportedModelDimensions, validateRunnerConfig(&mc, true));

    mc.n_routed_experts = 384;
    mc.kv_source_layer_ids_len = 1;
    mc.kv_source_layer_ids[0] = 2;
    mc.compress_ratios_len = 4;
    mc.compress_ratios = @splat(0);
    mc.compress_ratios[2] = 4;
    try std.testing.expectError(error.UnsupportedModelDimensions, validateRunnerConfig(&mc, true));

    mc.compress_ratios[2] = 2;
    try validateRunnerConfig(&mc, true);

    mc.intermediate_size = 1024;
    mc.shared_expert_intermediate_size = 0;
    try std.testing.expectEqual(@as(u32, 1024), Runner.sharedInterDim(&mc));
    const base_scratch = Runner.estimateScratchBytes(&mc, .{ .max_seq_len = 4096, .max_chunk = 16 });
    mc.shared_expert_intermediate_size = 8192;
    try std.testing.expectEqual(@as(u32, 8192), Runner.sharedInterDim(&mc));
    const sh8_scratch = Runner.estimateScratchBytes(&mc, .{ .max_seq_len = 4096, .max_chunk = 16 });
    try std.testing.expect(sh8_scratch > base_scratch);
    mc.shared_expert_intermediate_size = 16384;
    const sh16_scratch = Runner.estimateScratchBytes(&mc, .{ .max_seq_len = 4096, .max_chunk = 16, .nax_row_chunk = 5120 });
    try std.testing.expect(sh16_scratch - sh8_scratch >= 8192 * 5120);
}

test "deepseek41 DecodeParityGraph deinit resets graph and patches for slot reuse" {
    const allocator = std.testing.allocator;
    var pg = DecodeParityGraph{};
    try pg.patches.append(allocator, .{ .ka_off = 4, .kind = .rope_pos });
    pg.deinit(allocator);
    try std.testing.expect(pg.segs[0] == null);
    try std.testing.expectEqual(@as(u8, 0), pg.seg_count);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0 }, &pg.seg_slot_masks);
    try std.testing.expectEqual(@as(usize, 0), pg.patches.items.len);
    try pg.patches.append(allocator, .{ .ka_off = 8, .kind = .idx_score_nax, .m_tokens = 6, .seg_idx = 2 });
    pg.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), pg.patches.items.len);
    const pf = PrefetchEngramState{ .active = true, .kv_window_va = 0x1000, .start_pos = 4096, .m_tokens = 3, .first_tok = 11, .last_tok = 33, .buf_idx = 1 };
    try std.testing.expect(pf.matches(0x1000, 4096, &.{ 11, 22, 33 }));
    try std.testing.expect(!pf.matches(0x2000, 4096, &.{ 11, 22, 33 }));
    try std.testing.expect(!pf.matches(0x1000, 4096, &.{ 11, 22, 99 }));
}
