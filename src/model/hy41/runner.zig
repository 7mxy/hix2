//! Hy4.1-Flash-INT4 + DFly2.1 `hix2-kir` KernelBundle binder, live `TP=4`/`EP=4`
//! GPU runtime, KV cache (sparse latent + SWA-512 ring + compressed `idx_k`),
//! and rank-0 disk-Engram gather/broadcast dispatcher.
//!
//! Binds all 8 Wave32 `hix2-kir` `.hsaco` modules (38 kernels) via compile-time
//! checked `src/hal/kernel_bundle.zig`.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const kb = @import("../../hal/kernel_bundle.zig");
const arena_mod = @import("../../mem/arena.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const p2p_tp = @import("../../sched/p2p_tp.zig");
const ebpf_monitor = @import("../../sched/ebpf_monitor.zig");
const hy_abi = @import("hix2_hy41_abi.zig");
const hy_cfg = @import("config.zig");
const hy_weights = @import("weights.zig");
const hy_loader = @import("loader.zig");
const hy_engram = @import("engram_disk.zig");
const hy_dfly = @import("dfly21.zig");
const hy_steer = @import("steer.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");

pub const Fp8B128Kernels = struct {
    gemv: hal.KernelDesc,
    gemm: hal.KernelDesc,
    gemm_bm64n64: hal.KernelDesc,
    lmhead: hal.KernelDesc,
};

pub const I4G128Kernels = struct {
    gemv: hal.KernelDesc,
    moe_gate_up_swiglu: hal.KernelDesc,
    moe_down_accum: hal.KernelDesc,
    moe_group_local: hal.KernelDesc,
    moe_gate_up_grouped: hal.KernelDesc,
    moe_down_grouped: hal.KernelDesc,
    moe_down_reduce: hal.KernelDesc,
    moe_router_topk16: hal.KernelDesc,
    i4_quant_x_g128: hal.KernelDesc,
    moe_gate_up_sdot4: hal.KernelDesc,
    moe_down_sdot4: hal.KernelDesc,
};

pub const IhcKernels = struct {
    pre_mix: hal.KernelDesc,
    post_add: hal.KernelDesc,
    head_collapse: hal.KernelDesc,
};

pub const MlaKernels = struct {
    mrope_tail64: hal.KernelDesc,
    absorb_q: hal.KernelDesc,
    sparse_attn: hal.KernelDesc,
    sparse_attn_split: ?hal.KernelDesc = null,
    sparse_attn_reduce: ?hal.KernelDesc = null,
    proj_gate: hal.KernelDesc,
    absorb_q_bm64n64: hal.KernelDesc,
    proj_gate_bm64n64: hal.KernelDesc,
    swa_attn_bm8_i8: hal.KernelDesc,
    swa_prep_q_i8: hal.KernelDesc,
    swa_prep_kv_i8: hal.KernelDesc,
    swa_qk_sdot4: hal.KernelDesc,
    swa_softmax_p8: hal.KernelDesc,
    swa_pv_sdot4: hal.KernelDesc,
    sparse_attn_h8_i8: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
};

pub const IndexerKernels = struct {
    pool_gated: hal.KernelDesc,
    score_16h: hal.KernelDesc,
    score_16h_bm16: hal.KernelDesc,
    select_groups: hal.KernelDesc,
};

pub const EngramKernels = struct {
    head_norm_f32: hal.KernelDesc,
    gated_update: hal.KernelDesc,
    bcast4_u4: hal.KernelDesc,
};

pub const Dfly21Kernels = struct {
    fuse012: hal.KernelDesc,
    lc_swiglu_i4: hal.KernelDesc,
    lc_add_logits_i4: hal.KernelDesc,
    confidence: hal.KernelDesc,
};

pub const DenseKernels = struct {
    bf16_gemv: hal.KernelDesc,
    bf16_gemm: hal.KernelDesc,
    bf16_gemm_bm64n64: hal.KernelDesc,
    embed_gather_bf16: hal.KernelDesc,
    swiglu_plain: hal.KernelDesc,
    add_f16: hal.KernelDesc,
    kv_store: hal.KernelDesc,
    argmax_f32: hal.KernelDesc,
    split_pair_f16: hal.KernelDesc,
};

pub const I8GemmKernels = struct {
    quant_x_row: hal.KernelDesc,
    quant_w_bf16_row: hal.KernelDesc,
    quant_w_fp8_b128_row: hal.KernelDesc,
    i8_row_gemm_128x128: hal.KernelDesc,
};

pub const Hy41KernelSet = struct {
    fp8: Fp8B128Kernels,
    i4: I4G128Kernels,
    ihc: IhcKernels,
    mla: MlaKernels,
    indexer: IndexerKernels,
    engram: EngramKernels,
    dfly: Dfly21Kernels,
    dense: DenseKernels,
    i8_gemm: I8GemmKernels,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        dev: u32,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
    ) !Hy41KernelSet {
        const m_fp8 = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_fp8_b128.hsaco");
        const m_i4 = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_i4_g128.hsaco");
        const m_ihc = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_ihc.hsaco");
        const m_mla = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_mla.hsaco");
        const m_idx = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_indexer.hsaco");
        const m_eng = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_engram.hsaco");
        const m_df = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_dfly21.hsaco");
        const m_dn = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_dense.hsaco");
        const m_i8 = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_i8_gemm.hsaco");

        return .{
            .fp8 = try kb.loadRequired(Fp8B128Kernels, device, m_fp8, .{
                .gemv = "hix2_hy41_fp8_b128_gemv",
                .gemm = "hix2_hy41_fp8_b128_gemm",
                .gemm_bm64n64 = "hix2_hy41_fp8_b128_gemm_bm64n64",
                .lmhead = "hix2_hy41_fp8_b128_lmhead",
            }),
            .i4 = try kb.loadRequired(I4G128Kernels, device, m_i4, .{
                .gemv = "hix2_hy41_i4_g128_gemv",
                .moe_gate_up_swiglu = "hix2_hy41_i4_g128_moe_gate_up_swiglu",
                .moe_down_accum = "hix2_hy41_i4_g128_moe_down_accum",
                .moe_group_local = "hix2_hy41_moe_group_local",
                .moe_gate_up_grouped = "hix2_hy41_i4_g128_moe_gate_up_grouped",
                .moe_down_grouped = "hix2_hy41_i4_g128_moe_down_grouped",
                .moe_down_reduce = "hix2_hy41_i4_g128_moe_down_reduce",
                .moe_router_topk16 = "hix2_hy41_moe_router_topk16",
                .i4_quant_x_g128 = "hix2_hy41_i4_quant_x_g128",
                .moe_gate_up_sdot4 = "hix2_hy41_i4_g128_moe_gate_up_sdot4",
                .moe_down_sdot4 = "hix2_hy41_i4_g128_moe_down_sdot4",
            }),
            .ihc = try kb.loadRequired(IhcKernels, device, m_ihc, .{
                .pre_mix = "hix2_hy41_ihc_pre_mix",
                .post_add = "hix2_hy41_ihc_post_add",
                .head_collapse = "hix2_hy41_ihc_head_collapse",
            }),
            .mla = blk: {
                var mk: MlaKernels = .{
                    .mrope_tail64 = undefined,
                    .absorb_q = undefined,
                    .sparse_attn = undefined,
                    .proj_gate = undefined,
                    .absorb_q_bm64n64 = undefined,
                    .proj_gate_bm64n64 = undefined,
                    .swa_attn_bm8_i8 = undefined,
                    .swa_prep_q_i8 = undefined,
                    .swa_prep_kv_i8 = undefined,
                    .swa_qk_sdot4 = undefined,
                    .swa_softmax_p8 = undefined,
                    .swa_pv_sdot4 = undefined,
                    .sparse_attn_h8_i8 = undefined,
                    .rmsnorm = undefined,
                };
                try kb.loadRequiredInto(&mk, device, m_mla, .{
                    .mrope_tail64 = "hix2_hy41_mrope_interleaved_tail64",
                    .absorb_q = "hix2_hy41_mla_absorb_q",
                    .sparse_attn = "hix2_hy41_mla_sparse_attn",
                    .proj_gate = "hix2_hy41_mla_proj_gate",
                    .absorb_q_bm64n64 = "hix2_hy41_mla_absorb_q_bm64n64",
                    .proj_gate_bm64n64 = "hix2_hy41_mla_proj_gate_bm64n64",
                    .swa_attn_bm8_i8 = "hix2_hy41_mla_swa_attn_bm8_i8",
                    .swa_prep_q_i8 = "hix2_hy41_mla_swa_prep_q_i8",
                    .swa_prep_kv_i8 = "hix2_hy41_mla_swa_prep_kv_i8",
                    .swa_qk_sdot4 = "hix2_hy41_mla_swa_qk_sdot4",
                    .swa_softmax_p8 = "hix2_hy41_mla_swa_softmax_p8",
                    .swa_pv_sdot4 = "hix2_hy41_mla_swa_pv_sdot4",
                    .sparse_attn_h8_i8 = "hix2_hy41_mla_sparse_attn_h8_i8",
                    .rmsnorm = "hix2_hy41_rmsnorm",
                });
                try kb.loadOptionalInto(&mk, device, m_mla, .{
                    .sparse_attn_split = "hix2_hy41_mla_sparse_attn_split",
                    .sparse_attn_reduce = "hix2_hy41_mla_sparse_attn_reduce",
                }, .allow_missing);
                break :blk mk;
            },
            .indexer = try kb.loadRequired(IndexerKernels, device, m_idx, .{
                .pool_gated = "hix2_hy41_indexer_pool_gated",
                .score_16h = "hix2_hy41_indexer_score_16h",
                .score_16h_bm16 = "hix2_hy41_indexer_score_16h_bm16",
                .select_groups = "hix2_hy41_indexer_select_groups",
            }),
            .engram = try kb.loadRequired(EngramKernels, device, m_eng, .{
                .head_norm_f32 = "hix2_hy41_engram_head_norm_f32",
                .gated_update = "hix2_hy41_engram_gated_update",
                .bcast4_u4 = "hix2_hy41_engram_bcast4_u4",
            }),
            .dfly = try kb.loadRequired(Dfly21Kernels, device, m_df, .{
                .fuse012 = "hix2_hy41_dfly_fuse012",
                .lc_swiglu_i4 = "hix2_hy41_dfly_lc_swiglu_i4",
                .lc_add_logits_i4 = "hix2_hy41_dfly_lc_add_logits_i4",
                .confidence = "hix2_hy41_dfly_confidence",
            }),
            .dense = try kb.loadRequired(DenseKernels, device, m_dn, .{
                .bf16_gemv = "hix2_hy41_bf16_gemv",
                .bf16_gemm = "hix2_hy41_bf16_gemm",
                .bf16_gemm_bm64n64 = "hix2_hy41_bf16_gemm_bm64n64",
                .embed_gather_bf16 = "hix2_hy41_embed_gather_bf16",
                .swiglu_plain = "hix2_hy41_swiglu_plain",
                .add_f16 = "hix2_hy41_add_f16",
                .kv_store = "hix2_hy41_kv_store",
                .argmax_f32 = "hix2_hy41_argmax_f32",
                .split_pair_f16 = "hix2_hy41_split_pair_f16",
            }),
            .i8_gemm = try kb.loadRequired(I8GemmKernels, device, m_i8, .{
                .quant_x_row = "hix2_hy41_quant_x_row",
                .quant_w_bf16_row = "hix2_hy41_quant_w_bf16_row",
                .quant_w_fp8_b128_row = "hix2_hy41_quant_w_fp8_b128_row",
                .i8_row_gemm_128x128 = "hix2_hy41_i8_row_gemm_128x128",
            }),
        };
    }

    pub fn kernelCount() usize {
        var total: usize = 0;
        for (hy_abi.ALL_BUNDLES) |b| total += b.kernels.len;
        return total;
    }
};

pub const LayerStep = enum(u8) {
    engram_inject,
    ihc_attn_pre,
    attn_norm,
    q_kv_proj_and_store,
    compressed_indexer,
    mla_absorbed_attn,
    o_proj_allreduce,
    post_attn_norm,
    ihc_attn_post,
    ihc_mlp_pre,
    mlp_norm,
    dense_ffn,
    latent_moe_ep,
    post_mlp_norm,
    ihc_mlp_post,
};

/// Build the exact ordered operator trace for backbone layer `layer_idx`.
pub fn buildLayerPlan(cfg: *const hy_cfg.Hy41Config, layer_idx: usize, out: []LayerStep) usize {
    var n: usize = 0;
    if (cfg.engramSlotForLayer(layer_idx) != null) {
        out[n] = .engram_inject;
        n += 1;
    }
    out[n] = .ihc_attn_pre;
    n += 1;
    out[n] = .attn_norm;
    n += 1;
    out[n] = .q_kv_proj_and_store;
    n += 1;
    if (cfg.isSparseLayer(layer_idx)) {
        out[n] = .compressed_indexer;
        n += 1;
    }
    out[n] = .mla_absorbed_attn;
    n += 1;
    out[n] = .o_proj_allreduce;
    n += 1;
    if (cfg.sandwich_norm and !cfg.dsa_skip_attn_post_norm) {
        out[n] = .post_attn_norm;
        n += 1;
    }
    out[n] = .ihc_attn_post;
    n += 1;
    out[n] = .ihc_mlp_pre;
    n += 1;
    out[n] = .mlp_norm;
    n += 1;
    out[n] = if (cfg.layer_mlp[layer_idx] == .dense) .dense_ffn else .latent_moe_ep;
    n += 1;
    if (cfg.sandwich_norm) {
        out[n] = .post_mlp_norm;
        n += 1;
    }
    out[n] = .ihc_mlp_post;
    n += 1;
    return n;
}

// ---------------------------------------------------------------------------
// Live TP=4 / EP=4 GPU Runtime
// ---------------------------------------------------------------------------

pub const RuntimeStats = struct {
    engram_hits: u64 = 0,
    engram_misses: u64 = 0,
    engram_bytes_read: u64 = 0,
    engram_stall_ns: u64 = 0,
    engram_bcast_bytes: u64 = 0,
    kfd_evicted_ms_delta: u64 = 0,
    graph_hits: u64 = 0,
    graph_misses: u64 = 0,
};

pub const Hy41SegKey = struct {
    m: u32,
    seg: u16,
    aux: u8 = 0, // flags/rem_pre/save_prenorm
    is_full_ctx: u8 = 0,
};

pub const Hy41PatchKind = enum(u8) {
    slot_base,
    ring_start,
};

pub const Hy41GraphPatch = struct {
    ka_off: u32,
    kind: Hy41PatchKind,
};

const HY41_GRAPH_CAP: usize = 256;
const Hy41GraphCache = aql_graph.AqlGraphCache(Hy41SegKey, HY41_GRAPH_CAP, 16 * 1024);

fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

fn i4QuantBytes(m_rows: usize, k_in: usize) usize {
    const n_words = (k_in + 7) >> 3;
    const n_groups = (k_in + 127) >> 7;
    return align256(m_rows * n_words * 8) + align256(m_rows * n_groups * 4) + align256(m_rows * n_groups * 4);
}

fn i4QuantBytesG64(m_rows: usize, k_in: usize) usize {
    const n_words = (k_in + 7) >> 3;
    const n_g64 = (k_in + 63) >> 6;
    return align256(m_rows * n_words * 8) + align256(m_rows * n_g64 * 4) + align256(m_rows * n_g64 * 4);
}

pub const RankCtx = struct {
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: hal.Signal,
    kernels: Hy41KernelSet,
    weights: hy_weights.Hy41Weights,
    kv_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,

    // Per-layer KV cache & optional INT8 per-row FP16 scales (DFly2.1 = 0 extra!).
    kv_va: [hy_cfg.MAX_LAYERS]u64 = @splat(0),
    kv_scale_va: [hy_cfg.MAX_LAYERS]u64 = @splat(0),
    kv_ring_cap: [hy_cfg.MAX_LAYERS]u32 = @splat(0),
    idx_k: [hy_cfg.MAX_LAYERS]arena_mod.VramSlice = undefined,
    idx_recent: [hy_cfg.MAX_LAYERS]arena_mod.VramSlice = undefined,
    idx_tail: [hy_cfg.MAX_LAYERS]arena_mod.VramSlice = undefined,

    // Shared scratch buffers sized for `max_batch`.
    tok_ids: arena_mod.VramSlice = undefined,
    pos3d: arena_mod.VramSlice = undefined,
    inv_freq_sparse: arena_mod.VramSlice = undefined,
    inv_freq_swa: arena_mod.VramSlice = undefined,
    streams: arena_mod.VramSlice = undefined,
    streams_alt: arena_mod.VramSlice = undefined,
    streams_parity: u1 = 0,
    post_w: arena_mod.VramSlice = undefined,
    h: arena_mod.VramSlice = undefined,
    h_norm: arena_mod.VramSlice = undefined,
    prenorm_h: arena_mod.VramSlice = undefined,
    q_lora: arena_mod.VramSlice = undefined,
    q_lora_norm: arena_mod.VramSlice = undefined,
    q_full: arena_mod.VramSlice = undefined,
    q_nope: arena_mod.VramSlice = undefined,
    q_rope: arena_mod.VramSlice = undefined,
    q_abs: arena_mod.VramSlice = undefined,
    kv_a_raw: arena_mod.VramSlice = undefined,
    kv_lat: arena_mod.VramSlice = undefined,
    k_rope: arena_mod.VramSlice = undefined,
    attn_gate: arena_mod.VramSlice = undefined,
    attn_read: arena_mod.VramSlice = undefined,
    attn_out: arena_mod.VramSlice = undefined,
    mla_split_buf: arena_mod.VramSlice = undefined,
    proj_out: arena_mod.VramSlice = undefined,
    proj_norm: arena_mod.VramSlice = undefined,
    dense_g: arena_mod.VramSlice = undefined,
    dense_u: arena_mod.VramSlice = undefined,
    dense_act: arena_mod.VramSlice = undefined,
    moe_lat: arena_mod.VramSlice = undefined,
    router_logits_f32: arena_mod.VramSlice = undefined,
    topk_idx: arena_mod.VramSlice = undefined,
    topk_w: arena_mod.VramSlice = undefined,
    moe_gu: arena_mod.VramSlice = undefined,
    moe_xq: arena_mod.VramSlice = undefined,
    moe_guq: arena_mod.VramSlice = undefined,
    i8_xq: arena_mod.VramSlice = undefined,
    i8_wq: arena_mod.VramSlice = undefined,
    i8_xq_va: u64 = 0,
    i8_xq_m: u32 = 0,
    i8_xq_k: u32 = 0,
    i8_xq_flags: u32 = 0,
    moe_group_meta: arena_mod.VramSlice = undefined,
    moe_down_slot_f32: arena_mod.VramSlice = undefined,
    moe_down_f32: arena_mod.VramSlice = undefined,
    moe_out: arena_mod.VramSlice = undefined,
    graph_cache: Hy41GraphCache = .{},
    graph_patches: [HY41_GRAPH_CAP][4]Hy41GraphPatch = @splat(@splat(.{ .ka_off = 0, .kind = .slot_base })),
    graph_patch_lens: [HY41_GRAPH_CAP]u8 = @splat(0),
    active_graph: ?*aql_graph.AqlGraph = null,
    active_graph_slot: usize = 0,
    sh_g: arena_mod.VramSlice = undefined,
    sh_u: arena_mod.VramSlice = undefined,
    sh_act: arena_mod.VramSlice = undefined,
    sh_out: arena_mod.VramSlice = undefined,
    indices_i32: arena_mod.VramSlice = undefined,
    logits_f32: arena_mod.VramSlice = undefined,
    argmax_v: arena_mod.VramSlice = undefined,
    argmax_i: arena_mod.VramSlice = undefined,
    eng_rows: [hy_cfg.MAX_ENGRAM_LAYERS]arena_mod.VramSlice = undefined,
    eng_hashes: [hy_cfg.MAX_ENGRAM_LAYERS]arena_mod.VramSlice = undefined,
    eng_normed: arena_mod.VramSlice = undefined,
    eng_proj: arena_mod.VramSlice = undefined,
    idx_q: arena_mod.VramSlice = undefined,
    idx_tk: arena_mod.VramSlice = undefined,
    idx_head_w: arena_mod.VramSlice = undefined,
    idx_scores: arena_mod.VramSlice = undefined,
    idx_grp_pos3d: [hy_cfg.MAX_LAYERS]arena_mod.VramSlice = undefined,
    last_prenorm_h: arena_mod.VramSlice = undefined,
    dfly_target_topk: [hy_cfg.MAX_DFLY_LAYERS]arena_mod.VramSlice = undefined,
    dfly_blocks: arena_mod.VramSlice = undefined,
    dfly_eh_in: arena_mod.VramSlice = undefined,
    dfly_fused: arena_mod.VramSlice = undefined,
    dfly_indices_i32: [hy_cfg.MAX_DFLY_LAYERS]arena_mod.VramSlice = undefined,
    dfly_prev_tok: arena_mod.VramSlice = undefined,
    dfly_prev_emb: arena_mod.VramSlice = undefined,
    dfly_lc_h: arena_mod.VramSlice = undefined,
    dfly_lc_e: arena_mod.VramSlice = undefined,
    dfly_lc_mid: arena_mod.VramSlice = undefined,
    dfly_lc_low: arena_mod.VramSlice = undefined,
    dfly_mlp_g: arena_mod.VramSlice = undefined,
    dfly_mlp_u: arena_mod.VramSlice = undefined,
    dfly_mlp_act: arena_mod.VramSlice = undefined,
    dfly_argmax_v: arena_mod.VramSlice = undefined,
    dfly_argmax_i: arena_mod.VramSlice = undefined,
    dfly_conf_logit: arena_mod.VramSlice = undefined,
};

fn buildInvFreq(allocator: std.mem.Allocator, rope_dim: u32, theta: f32) ![]f32 {
    const half = rope_dim / 2;
    const out = try allocator.alloc(f32, half);
    for (0..half) |i| {
        const exp: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rope_dim));
        out[i] = 1.0 / std.math.pow(f32, theta, exp);
    }
    return out;
}

pub const Hy41Runtime = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    tp_group: p2p_tp.TpGroup,
    cfg: hy_cfg.Hy41Config,
    max_seq_len: u32,
    max_batch: u32,
    kv_i8: bool,
    ranks: []RankCtx,
    stats: RuntimeStats = .{},
    kfd_evicted_start_ms: u64 = 0,
    // Host staging buffers for disk-Engram pipelined gather, index list, and DFly2.1.
    eng_buckets_slots: [hy_cfg.MAX_ENGRAM_LAYERS][]i32,
    eng_rows_slots: [hy_cfg.MAX_ENGRAM_LAYERS][]u8,
    eng_rows_gtt: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.GpuBuf = @splat(null),
    eng_hashes_gtt: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.GpuBuf = @splat(null),
    eng_bcast_sig: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.Signal = @splat(null),
    eng_bcast_peer_ok: bool = false,
    eng_mu: std.Io.Mutex = .init,
    eng_cv: std.Io.Condition = .init,
    eng_thread: ?std.Thread = null,
    eng_stop: bool = false,
    eng_job_gen: u64 = 0,
    eng_job_started_gen: u64 = 0,
    eng_slot_done: [hy_cfg.MAX_ENGRAM_LAYERS]u64 = @splat(0),
    eng_slot_err: [hy_cfg.MAX_ENGRAM_LAYERS]?anyerror = @splat(null),
    eng_slot_hits: [hy_cfg.MAX_ENGRAM_LAYERS]u64 = @splat(0),
    eng_slot_misses: [hy_cfg.MAX_ENGRAM_LAYERS]u64 = @splat(0),
    eng_job_tokens: []const u32 = &.{},
    eng_job_history: []const u32 = &.{},
    eng_job_pos_base: u32 = 0,
    eng_job_active: bool = false,
    idx_host: []i32,
    pos3d_host: []i32,
    idx_grp_pos3d_host: []i32,
    dfly_idx_host: []i32,
    dfly_topk_row_host: []i32,
    last_target_k_len: [hy_cfg.MAX_DFLY_LAYERS]u32 = @splat(0),
    last_target_idx_stride: [hy_cfg.MAX_DFLY_LAYERS]u32 = @splat(0),
    last_target_row: u32 = 0,
    ar_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    ar_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    ar_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    ar_sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
    steer: ?hy_steer.Hy41SteerRuntime = null,

    pub const KV_ARENA_SLACK_BYTES: usize = 64 * 1024 * 1024;
    pub const WEIGHT_ARENA_SLACK_BYTES: usize = 256 * 1024 * 1024;
    pub const BASE_HEADROOM_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

    /// Exact per-rank scratch arena sizing used by `Hy41Runtime.init`.
    pub fn estimateScratchBytes(
        cfg: *const hy_cfg.Hy41Config,
        tp_world: u32,
        max_seq_len: u32,
        max_batch: u32,
    ) usize {
        const sparse_n: usize = cfg.sparseLayerCount();
        const max_h_local: usize = cfg.swa_num_heads / tp_world;
        const mb: usize = max_batch;
        const H: usize = cfg.hidden_size;
        const eng_cols: usize = @as(usize, cfg.engram_max_ngram_size - 1) * cfg.engram_n_head_per_ngram;
        const eng_row_b: usize = @intCast(cfg.engramRowBytes());
        const dfly_key_cap: usize = cfg.dfly.keyListCapacity();
        return mb * 64 * 1024 + // ids/pos/misc
            mb * cfg.hc_mult * H * 4 + // streams + alt
            mb * H * 36 + // h/norm/proj/moe/shared/last_prenorm_h
            mb * max_h_local * (cfg.qkHeadDim() * 6 + cfg.kv_lora_rank * 4 + cfg.v_head_dim * 4) +
            64 * (2 + 512) * 4 + // mla_split_buf (decode split-K partials, hm * n_splits <= 64)
            mb * cfg.dense_intermediate_size / tp_world * 8 +
            mb * cfg.num_experts_per_tok * cfg.moe_intermediate_size * 4 +
            i4QuantBytes(mb, cfg.routed_expert_hidden_size) +
            i4QuantBytesG64(mb * cfg.num_experts_per_tok, cfg.moe_intermediate_size) +
            align256(mb * 4096) + align256(mb * 4) +
            align256(4096 * 4096) + align256(4096 * 4) +
            (2 * cfg.n_routed_experts + mb * cfg.num_experts_per_tok) * 4 +
            mb * cfg.num_experts_per_tok * cfg.routed_expert_hidden_size * 4 +
            mb * cfg.n_routed_experts * 4 +
            mb * cfg.candidate_topk * 4 +
            @min(mb, hy_dfly.MAX_BLOCK_SIZE) * cfg.vocab_size * 4 + // logits_f32 (only decode/verify block rows)
            mb * eng_cols * eng_row_b * 8 +
            mb * cfg.index_n_heads * cfg.index_head_dim * 4 +
            sparse_n * (mb + cfg.compress_ratio) * cfg.index_head_dim * 2 +
            mb * ((max_seq_len + cfg.compress_ratio - 1) / cfg.compress_ratio) * 4 +
            sparse_n * 3 * ((mb + cfg.compress_ratio - 1) / cfg.compress_ratio + 1) * 4 +
            hy_cfg.MAX_DFLY_LAYERS * mb * cfg.candidate_topk * 4 +
            hy_cfg.MAX_DFLY_LAYERS * hy_dfly.MAX_SPEC_TOKENS * dfly_key_cap * 4 +
            96 * 1024 * 1024;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
        topo: hal.TopologyInfo,
        mem_kind: hal.MemKind,
        gpu_ids: []const u32,
        model_dir: []const u8,
        max_seq_len: u32,
        max_batch: u32,
        kv_i8: bool,
        load_dfly: bool,
        engram_cache_rows: usize,
        out_log: anytype,
    ) !*Hy41Runtime {
        const tp_world: u32 = @intCast(gpu_ids.len);
        var manifest = try hy_loader.Hy41Manifest.open(allocator, model_dir);
        defer manifest.deinit();
        const cfg = manifest.config;
        try out_log.print(
            "[hy41] manifest OK: layers={d} sparse={d} engram_shards={d} ({d:.2} GiB disk, 0 GiB VRAM) dfly21={}\n",
            .{
                cfg.num_hidden_layers,
                cfg.sparseLayerCount(),
                manifest.num_engram_shards,
                @as(f64, @floatFromInt(manifest.totalEngramDiskBytes())) / (1024.0 * 1024.0 * 1024.0),
                manifest.has_dfly21,
            },
        );

        const max_p2p_bytes = @as(usize, max_batch) * cfg.hc_mult * cfg.hidden_size * 4;
        var tp_group = try p2p_tp.TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_ids, max_p2p_bytes);
        // Keep Hy4.1 FP16 async collectives strictly on exact lossless paths (no legacy 6-bit TI8).
        tp_group.use_ti8 = false;
        errdefer tp_group.deinit();

        const ranks = try allocator.alloc(RankCtx, tp_world);
        var init_count: usize = 0;
        errdefer {
            for (ranks[0..init_count]) |*rc| {
                rc.scratch_arena.deinit(device);
                rc.kv_arena.deinit(device);
                rc.weights.deinit();
                device.freeSignal(rc.dev_idx, rc.sig);
                device.destroyQueue(rc.q);
            }
            allocator.free(ranks);
        }

        const inv_sp = try buildInvFreq(allocator, cfg.qk_rope_head_dim, cfg.sparse_rope_theta);
        defer allocator.free(inv_sp);
        const inv_sw = try buildInvFreq(allocator, cfg.qk_rope_head_dim, cfg.swa_rope_theta);
        defer allocator.free(inv_sw);

        const swa_ring_cap: u32 = cfg.sliding_window + max_batch;
        const kv_elem: usize = if (kv_i8) 1 else 2;
        const kv_stride: usize = cfg.kvCacheDim();
        const sparse_n: usize = cfg.sparseLayerCount();
        const swa_n: usize = cfg.num_hidden_layers - sparse_n;
        const kv_scale_bytes_total: usize = if (kv_i8)
            (sparse_n * @as(usize, max_seq_len) + swa_n * @as(usize, swa_ring_cap)) * 2
        else
            0;
        const kv_total_bytes: usize =
            sparse_n * @as(usize, max_seq_len) * kv_stride * kv_elem +
            swa_n * @as(usize, swa_ring_cap) * kv_stride * kv_elem +
            sparse_n * ((@as(usize, max_seq_len) + cfg.compress_ratio - 1) / cfg.compress_ratio) * cfg.index_head_dim * 2 +
            kv_scale_bytes_total +
            KV_ARENA_SLACK_BYTES;

        const max_h_local: usize = cfg.swa_num_heads / tp_world;
        const mb: usize = max_batch;
        const H: usize = cfg.hidden_size;
        const eng_cols: usize = @as(usize, cfg.engram_max_ngram_size - 1) * cfg.engram_n_head_per_ngram;
        const eng_row_b: usize = @intCast(cfg.engramRowBytes());
        const dfly_key_cap: usize = cfg.dfly.keyListCapacity();
        const scratch_bytes: usize = estimateScratchBytes(&cfg, tp_world, max_seq_len, max_batch);

        for (0..tp_world) |ri| {
            const dev_i: u32 = @intCast(ri);
            const plan = try hy_weights.TpEpShardPlan.init(&cfg, tp_world, @intCast(ri), tp_world, @intCast(ri));
            const q = try device.createQueue(dev_i, .high);
            errdefer device.destroyQueue(q);
            const sig = try device.allocSignal(dev_i);
            errdefer device.freeSignal(dev_i, sig);
            const kernels = try Hy41KernelSet.load(allocator, io, dev_i, device, hsaco_dir);
            try out_log.print("[hy41] rank {d}/{d} (gpu {d}): uploading weights (EP={d} experts [{d}..{d}))...\n", .{
                ri, tp_world, gpu_ids[ri], tp_world, plan.local_expert_start, plan.local_expert_start + plan.local_expert_count,
            });
            var weights = try hy_weights.Hy41Weights.loadFromManifest(
                allocator,
                device,
                dev_i,
                mem_kind,
                &manifest,
                plan,
                load_dfly,
                engram_cache_rows,
                0,
            );
            errdefer weights.deinit();
            try out_log.print("[hy41] rank {d}: uploaded {d:.2} GiB VRAM (0 GiB Engram)\n", .{
                ri, @as(f64, @floatFromInt(weights.uploaded_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });

            var kv_arena = try arena_mod.VramArena.init(device, dev_i, kv_total_bytes, mem_kind);
            errdefer kv_arena.deinit(device);
            var scratch_arena = try arena_mod.VramArena.init(device, dev_i, scratch_bytes, mem_kind);
            errdefer scratch_arena.deinit(device);

            var rc = RankCtx{
                .dev_idx = dev_i,
                .q = q,
                .sig = sig,
                .kernels = kernels,
                .weights = weights,
                .kv_arena = kv_arena,
                .scratch_arena = scratch_arena,
            };

            // Allocate KV caches per layer (0 extra for DFly2.1!).
            for (0..cfg.num_hidden_layers) |li| {
                const is_sp = cfg.isSparseLayer(li);
                const cap: u32 = if (is_sp) max_seq_len else swa_ring_cap;
                rc.kv_ring_cap[li] = if (is_sp) 0 else swa_ring_cap;
                rc.kv_va[li] = (try rc.kv_arena.alloc(@as(usize, cap) * kv_stride * kv_elem, 256)).va;
                if (kv_i8) {
                    rc.kv_scale_va[li] = (try rc.kv_arena.alloc(@as(usize, cap) * 2, 256)).va;
                }
                if (is_sp) {
                    const n_grp: usize = (@as(usize, max_seq_len) + cfg.compress_ratio - 1) / cfg.compress_ratio;
                    rc.idx_k[li] = try rc.kv_arena.alloc(n_grp * cfg.index_head_dim * 2, 256);
                }
            }

            // Allocate scratch slices.
            rc.tok_ids = try rc.scratch_arena.alloc(mb * 4, 256);
            rc.pos3d = try rc.scratch_arena.alloc(3 * mb * 4, 256);
            rc.inv_freq_sparse = try rc.scratch_arena.allocUpload(device, std.mem.sliceAsBytes(inv_sp), 256);
            rc.inv_freq_swa = try rc.scratch_arena.allocUpload(device, std.mem.sliceAsBytes(inv_sw), 256);
            rc.streams = try rc.scratch_arena.alloc(mb * cfg.hc_mult * H * 2, 256);
            rc.streams_alt = try rc.scratch_arena.alloc(mb * cfg.hc_mult * H * 2, 256);
            rc.post_w = try rc.scratch_arena.alloc(mb * cfg.hc_mult * 4, 256);
            rc.h = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.h_norm = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.prenorm_h = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.q_lora = try rc.scratch_arena.alloc(mb * cfg.q_lora_rank * 2, 256);
            rc.q_lora_norm = try rc.scratch_arena.alloc(mb * cfg.q_lora_rank * 2, 256);
            rc.q_full = try rc.scratch_arena.alloc(mb * max_h_local * cfg.qkHeadDim() * 2, 256);
            rc.q_nope = try rc.scratch_arena.alloc(mb * max_h_local * cfg.qk_nope_head_dim * 2, 256);
            rc.q_rope = try rc.scratch_arena.alloc(mb * max_h_local * cfg.qk_rope_head_dim * 2, 256);
            rc.q_abs = try rc.scratch_arena.alloc(mb * max_h_local * cfg.kv_lora_rank * 2, 256);
            rc.kv_a_raw = try rc.scratch_arena.alloc(mb * kv_stride * 2, 256);
            rc.kv_lat = try rc.scratch_arena.alloc(mb * cfg.kv_lora_rank * 2, 256);
            rc.k_rope = try rc.scratch_arena.alloc(mb * cfg.qk_rope_head_dim * 2, 256);
            rc.attn_gate = try rc.scratch_arena.alloc(mb * max_h_local * cfg.v_head_dim * 2, 256);
            rc.attn_read = try rc.scratch_arena.alloc(mb * max_h_local * cfg.kv_lora_rank * 2, 256);
            rc.attn_out = try rc.scratch_arena.alloc(mb * max_h_local * cfg.v_head_dim * 2, 256);
            rc.mla_split_buf = try rc.scratch_arena.alloc(64 * (2 + 512) * 4, 256);
            rc.proj_out = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.proj_norm = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.dense_g = try rc.scratch_arena.alloc(mb * plan.local_dense_inter * 2, 256);
            rc.dense_u = try rc.scratch_arena.alloc(mb * plan.local_dense_inter * 2, 256);
            rc.dense_act = try rc.scratch_arena.alloc(mb * plan.local_dense_inter * 2, 256);
            rc.moe_lat = try rc.scratch_arena.alloc(mb * cfg.routed_expert_hidden_size * 2, 256);
            rc.router_logits_f32 = try rc.scratch_arena.alloc(mb * cfg.n_routed_experts * 4, 256);
            rc.topk_idx = try rc.scratch_arena.alloc(mb * cfg.num_experts_per_tok * 4, 256);
            rc.topk_w = try rc.scratch_arena.alloc(mb * cfg.num_experts_per_tok * 4, 256);
            rc.moe_gu = try rc.scratch_arena.alloc(mb * cfg.num_experts_per_tok * cfg.moe_intermediate_size * 2, 256);
            rc.moe_xq = try rc.scratch_arena.alloc(i4QuantBytes(mb, cfg.routed_expert_hidden_size), 256);
            rc.moe_guq = try rc.scratch_arena.alloc(i4QuantBytesG64(mb * cfg.num_experts_per_tok, cfg.moe_intermediate_size), 256);
            rc.i8_xq = try rc.scratch_arena.alloc(align256(mb * 4096) + align256(mb * 4), 256);
            rc.i8_wq = try rc.scratch_arena.alloc(align256(4096 * 4096) + align256(4096 * 4), 256);
            rc.moe_group_meta = try rc.scratch_arena.alloc((2 * cfg.n_routed_experts + mb * cfg.num_experts_per_tok) * 4, 256);
            rc.moe_down_slot_f32 = try rc.scratch_arena.alloc(mb * cfg.num_experts_per_tok * cfg.routed_expert_hidden_size * 4, 256);
            rc.moe_down_f32 = try rc.scratch_arena.alloc(mb * cfg.routed_expert_hidden_size * 4, 256);
            rc.moe_out = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.sh_g = try rc.scratch_arena.alloc(mb * plan.local_shared_inter * 2, 256);
            rc.sh_u = try rc.scratch_arena.alloc(mb * plan.local_shared_inter * 2, 256);
            rc.sh_act = try rc.scratch_arena.alloc(mb * plan.local_shared_inter * 2, 256);
            rc.sh_out = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.indices_i32 = try rc.scratch_arena.alloc(mb * cfg.candidate_topk * 4, 256);
            rc.logits_f32 = try rc.scratch_arena.alloc(@min(mb, hy_dfly.MAX_BLOCK_SIZE) * cfg.vocab_size * 4, 256);
            rc.argmax_v = try rc.scratch_arena.alloc(mb * 4, 256);
            rc.argmax_i = try rc.scratch_arena.alloc(mb * 4, 256);
            for (0..cfg.num_engram_layers) |es| {
                rc.eng_rows[es] = try rc.scratch_arena.alloc(mb * eng_cols * eng_row_b, 256);
                rc.eng_hashes[es] = try rc.scratch_arena.alloc(mb * eng_cols * 4, 256);
            }
            rc.eng_normed = try rc.scratch_arena.alloc(mb * eng_cols * cfg.engramHeadDim() * 2, 256);
            rc.eng_proj = try rc.scratch_arena.alloc(mb * (cfg.hc_mult + 1) * H * 2, 256);
            rc.idx_q = try rc.scratch_arena.alloc(mb * cfg.index_n_heads * cfg.index_head_dim * 2, 256);
            rc.idx_tk = try rc.scratch_arena.alloc(mb * cfg.index_head_dim * 2, 256);
            rc.idx_head_w = try rc.scratch_arena.alloc(mb * cfg.index_n_heads * 2, 256);
            rc.idx_scores = try rc.scratch_arena.alloc(mb * ((@as(usize, max_seq_len) + cfg.compress_ratio - 1) / cfg.compress_ratio) * 4, 256);
            for (0..cfg.num_hidden_layers) |li| {
                if (cfg.isSparseLayer(li)) {
                    rc.idx_grp_pos3d[li] = try rc.scratch_arena.alloc(3 * ((mb + cfg.compress_ratio - 1) / cfg.compress_ratio + 1) * 4, 256);
                    rc.idx_recent[li] = try rc.scratch_arena.alloc((mb + cfg.compress_ratio) * cfg.index_head_dim * 2, 256);
                    rc.idx_tail[li] = try rc.scratch_arena.alloc(cfg.compress_ratio * cfg.index_head_dim * 2, 256);
                }
            }
            rc.last_prenorm_h = try rc.scratch_arena.alloc(mb * H * 2, 256);
            for (0..cfg.dfly.num_hidden_layers) |dl| {
                rc.dfly_target_topk[dl] = try rc.scratch_arena.alloc(mb * cfg.candidate_topk * 4, 256);
            }
            rc.dfly_blocks = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * H * 2, 256);
            rc.dfly_eh_in = try rc.scratch_arena.alloc(2 * H * 2, 256);
            rc.dfly_fused = try rc.scratch_arena.alloc(H * 2, 256);
            for (0..cfg.dfly.num_hidden_layers) |dl| {
                rc.dfly_indices_i32[dl] = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * dfly_key_cap * 4, 256);
            }
            rc.dfly_prev_tok = try rc.scratch_arena.alloc(4, 256);
            rc.dfly_prev_emb = try rc.scratch_arena.alloc(H * 2, 256);
            rc.dfly_lc_h = try rc.scratch_arena.alloc(H * 2, 256);
            rc.dfly_lc_e = try rc.scratch_arena.alloc(H * 2, 256);
            rc.dfly_lc_mid = try rc.scratch_arena.alloc(cfg.dfly.logit_correction_intermediate_size * 2, 256);
            rc.dfly_lc_low = try rc.scratch_arena.alloc(cfg.dfly.logit_correction_rank * 2, 256);
            rc.dfly_mlp_g = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * plan.local_dfly_inter * 2, 256);
            rc.dfly_mlp_u = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * plan.local_dfly_inter * 2, 256);
            rc.dfly_mlp_act = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * plan.local_dfly_inter * 2, 256);
            rc.dfly_argmax_v = try rc.scratch_arena.alloc(4, 256);
            rc.dfly_argmax_i = try rc.scratch_arena.alloc(4, 256);
            rc.dfly_conf_logit = try rc.scratch_arena.alloc(4, 256);

            ranks[ri] = rc;
            init_count += 1;
        }

        const rt = try allocator.create(Hy41Runtime);
        var eng_buckets_slots: [hy_cfg.MAX_ENGRAM_LAYERS][]i32 = @splat(&.{});
        var eng_rows_slots: [hy_cfg.MAX_ENGRAM_LAYERS][]u8 = @splat(&.{});
        var eng_rows_gtt: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.GpuBuf = @splat(null);
        var eng_hashes_gtt: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.GpuBuf = @splat(null);
        var eng_bcast_sig: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.Signal = @splat(null);
        var eng_bcast_peer_ok = (tp_world <= 4);
        if (cfg.num_engram_layers > 0 and eng_bcast_peer_ok) {
            for (1..tp_world) |ri| {
                _ = device.enablePeerAccess(@intCast(ri), 0, ranks[ri].scratch_arena.buf) catch {
                    eng_bcast_peer_ok = false;
                    break;
                };
            }
        }
        for (0..cfg.num_engram_layers) |es| {
            const rb_bytes = mb * eng_cols * eng_row_b;
            const hb_bytes = mb * eng_cols * 4;
            if (eng_bcast_peer_ok) {
                if (device.allocMem(0, rb_bytes, .host_pinned)) |gbuf| {
                    if (gbuf.host_ptr != null) {
                        eng_rows_gtt[es] = gbuf;
                    } else {
                        device.freeMem(gbuf);
                        eng_bcast_peer_ok = false;
                    }
                } else |_| {
                    eng_bcast_peer_ok = false;
                }
                if (eng_bcast_peer_ok) {
                    if (device.allocMem(0, hb_bytes, .host_pinned)) |hbuf| {
                        if (hbuf.host_ptr != null) {
                            eng_hashes_gtt[es] = hbuf;
                        } else {
                            device.freeMem(hbuf);
                            eng_bcast_peer_ok = false;
                        }
                    } else |_| {
                        eng_bcast_peer_ok = false;
                    }
                }
                if (eng_bcast_peer_ok) {
                    eng_bcast_sig[es] = device.allocSignal(0) catch null;
                    if (eng_bcast_sig[es] == null) eng_bcast_peer_ok = false;
                }
            }
            if (eng_rows_gtt[es]) |gbuf| {
                eng_rows_slots[es] = gbuf.host_ptr.?[0..rb_bytes];
            } else {
                eng_rows_slots[es] = try allocator.alloc(u8, rb_bytes);
            }
            if (eng_hashes_gtt[es]) |hbuf| {
                eng_buckets_slots[es] = @as([*]i32, @ptrCast(@alignCast(hbuf.host_ptr.?)))[0 .. mb * eng_cols];
            } else {
                eng_buckets_slots[es] = try allocator.alloc(i32, mb * eng_cols);
            }
        }
        const max_new_grps = (mb + cfg.compress_ratio - 1) / cfg.compress_ratio + 1;
        rt.* = .{
            .allocator = allocator,
            .io = io,
            .device = device,
            .tp_group = tp_group,
            .cfg = cfg,
            .max_seq_len = max_seq_len,
            .max_batch = max_batch,
            .kv_i8 = kv_i8,
            .ranks = ranks,
            .kfd_evicted_start_ms = ebpf_monitor.readEvictedMsSelf(io, allocator),
            .eng_buckets_slots = eng_buckets_slots,
            .eng_rows_slots = eng_rows_slots,
            .eng_rows_gtt = eng_rows_gtt,
            .eng_hashes_gtt = eng_hashes_gtt,
            .eng_bcast_sig = eng_bcast_sig,
            .eng_bcast_peer_ok = eng_bcast_peer_ok,
            .idx_host = try allocator.alloc(i32, mb * cfg.candidate_topk),
            .pos3d_host = try allocator.alloc(i32, 3 * mb),
            .idx_grp_pos3d_host = try allocator.alloc(i32, 3 * max_new_grps),
            .dfly_idx_host = try allocator.alloc(i32, hy_dfly.MAX_SPEC_TOKENS * dfly_key_cap),
            .dfly_topk_row_host = try allocator.alloc(i32, cfg.candidate_topk),
        };
        if (cfg.num_engram_layers > 0) {
            rt.eng_thread = std.Thread.spawn(.{}, engramWorkerMain, .{rt}) catch null;
        }
        for (ranks, 0..) |*rc, ri| {
            rt.ar_queues[ri] = rc.q;
            rt.ar_sigs[ri] = rc.sig;
        }
        return rt;
    }

    pub fn deinit(self: *Hy41Runtime) void {
        if (self.eng_thread) |th| {
            self.eng_mu.lockUncancelable(self.io);
            self.eng_stop = true;
            self.eng_cv.broadcast(self.io);
            self.eng_mu.unlock(self.io);
            th.join();
            self.eng_thread = null;
        }
        self.allocator.free(self.dfly_topk_row_host);
        self.allocator.free(self.dfly_idx_host);
        self.allocator.free(self.idx_grp_pos3d_host);
        self.allocator.free(self.pos3d_host);
        self.allocator.free(self.idx_host);
        for (0..hy_cfg.MAX_ENGRAM_LAYERS) |es| {
            if (self.eng_bcast_sig[es]) |s| self.device.freeSignal(0, s);
            if (self.eng_rows_gtt[es]) |gbuf| {
                self.device.freeMem(gbuf);
            } else if (self.eng_rows_slots[es].len > 0) {
                self.allocator.free(self.eng_rows_slots[es]);
            }
            if (self.eng_hashes_gtt[es]) |hbuf| {
                self.device.freeMem(hbuf);
            } else if (self.eng_buckets_slots[es].len > 0) {
                self.allocator.free(self.eng_buckets_slots[es]);
            }
        }
        for (self.ranks) |*rc| {
            rc.graph_cache.deinit();
            rc.scratch_arena.deinit(self.device);
            rc.kv_arena.deinit(self.device);
            rc.weights.deinit();
            self.device.freeSignal(rc.dev_idx, rc.sig);
            self.device.destroyQueue(rc.q);
        }
        if (self.steer) |*st| {
            st.deinit();
            self.steer = null;
        }
        self.allocator.free(self.ranks);
        self.tp_group.deinit();
        self.allocator.destroy(self);
    }

    fn syncAll(self: *Hy41Runtime) !void {
        for (self.ranks) |*rc| {
            try self.device.submitBarrier(rc.q, &.{}, &rc.sig);
            try self.device.waitSignal(rc.q, &rc.sig, 60 * 1_000_000_000);
        }
    }

    fn allReduceF16(self: *Hy41Runtime, get_va: fn (*const RankCtx) u64, n_elems: usize) !void {
        if (self.ranks.len <= 1) return;
        for (self.ranks, 0..) |*rc, ri| {
            const va = get_va(rc);
            self.ar_in_vas[ri] = va;
            self.ar_out_vas[ri] = va;
        }
        try self.tp_group.allReduceF16Async(
            self.ar_in_vas[0..self.ranks.len],
            self.ar_out_vas[0..self.ranks.len],
            n_elems,
            self.ar_queues[0..self.ranks.len],
        );
    }

    fn getStreamsVa(rc: *const RankCtx) u64 {
        return rc.streams.va;
    }
    fn getProjOutVa(rc: *const RankCtx) u64 {
        return rc.proj_out.va;
    }
    fn getDflyBlocksVa(rc: *const RankCtx) u64 {
        return rc.dfly_blocks.va;
    }
    fn getDflyPrevEmbVa(rc: *const RankCtx) u64 {
        return rc.dfly_prev_emb.va;
    }

    pub fn hasDfly21(self: *const Hy41Runtime) bool {
        return self.ranks.len > 0 and self.ranks[0].weights.dfly.loaded;
    }

    pub fn updateKfdEvictedDelta(self: *Hy41Runtime) void {
        const cur = ebpf_monitor.readEvictedMsSelf(self.io, self.allocator);
        self.stats.kfd_evicted_ms_delta = cur -| self.kfd_evicted_start_ms;
    }

    fn dflySlotForTargetLayer(self: *const Hy41Runtime, li: usize) ?usize {
        for (0..self.cfg.dfly.num_hidden_layers) |dl| {
            if (self.cfg.dfly.target_kv_layers[dl] == li) return dl;
        }
        return null;
    }

    fn beginGraphSeg(self: *Hy41Runtime, rc: *RankCtx, key: Hy41SegKey, pos_base: u32) !bool {
        var is_hit = false;
        const ent = try rc.graph_cache.acquire(self.allocator, self.device, rc.dev_idx, key, &is_hit);
        const slot = (@intFromPtr(ent) - @intFromPtr(&rc.graph_cache.entries[0])) / @sizeOf(Hy41GraphCache.Entry);
        if (is_hit) {
            self.stats.graph_hits += 1;
            const hp = ent.graph.kernarg_buf.host_ptr orelse return false;
            const plen = rc.graph_patch_lens[slot];
            for (rc.graph_patches[slot][0..plen]) |p| {
                const off: usize = p.ka_off;
                std.mem.writeInt(u32, hp[off .. off + 4][0..4], pos_base, .little);
            }
            try self.device.replayGraph(rc.q, &ent.graph, null);
            return true;
        }
        self.stats.graph_misses += 1;
        rc.graph_patch_lens[slot] = 0;
        rc.active_graph = &ent.graph;
        rc.active_graph_slot = slot;
        try self.device.beginGraphCapture(rc.q, &ent.graph);
        return false;
    }

    fn abortGraphSeg(self: *Hy41Runtime, rc: *RankCtx) void {
        if (rc.active_graph == null) return;
        rc.active_graph = null;
        _ = self.device.endGraphCapture(rc.q) catch {};
    }

    fn recordSegPatch(rc: *RankCtx, field_byte_off: usize, kind: Hy41PatchKind) void {
        const g = rc.active_graph orelse return;
        const slot = rc.active_graph_slot;
        const idx = rc.graph_patch_lens[slot];
        if (idx >= rc.graph_patches[slot].len) return;
        rc.graph_patches[slot][idx] = .{
            .ka_off = @intCast(@as(usize, g.last_ka_off) + field_byte_off),
            .kind = kind,
        };
        rc.graph_patch_lens[slot] = idx + 1;
    }

    fn endAndReplayGraphSeg(self: *Hy41Runtime, rc: *RankCtx) !void {
        const g = rc.active_graph orelse return;
        rc.active_graph = null;
        try self.device.endGraphCapture(rc.q);
        try self.device.replayGraph(rc.q, g, null);
    }

    fn submitQuantXRowCached(self: *Hy41Runtime, rc: *RankCtx, x_va: u64, m: u32, k_in: u32, flags: u32) !void {
        const dt_flags = flags & 10;
        const cacheable = (x_va == rc.h_norm.va) or (x_va == rc.eng_normed.va);
        if (cacheable and rc.i8_xq_va == x_va and rc.i8_xq_m == m and rc.i8_xq_k == k_in and rc.i8_xq_flags == dt_flags) {
            return;
        }
        const qxa = hy_abi.Hix2Hy41DenseArgs{
            .x_va = x_va,
            .out_va = rc.i8_xq.va,
            .m_tokens = m,
            .k_in = k_in,
            .flags = dt_flags,
        };
        try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.quant_x_row, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qxa), null);
        if (cacheable) {
            rc.i8_xq_va = x_va;
            rc.i8_xq_m = m;
            rc.i8_xq_k = k_in;
            rc.i8_xq_flags = dt_flags;
        } else {
            rc.i8_xq_va = 0;
        }
    }

    fn launchBf16Gemv(
        self: *Hy41Runtime,
        rc: *RankCtx,
        x_va: u64,
        w_va: u64,
        bias_va: u64,
        out_va: u64,
        m: u32,
        n_out: u32,
        k_in: u32,
        out_row_offset: u32,
        out_stride: u32,
        flags: u32,
    ) !void {
        const a = hy_abi.Hix2Hy41DenseArgs{
            .x_va = x_va,
            .w_va = w_va,
            .bias_va = bias_va,
            .out_va = out_va,
            .m_tokens = m,
            .n_out = n_out,
            .k_in = k_in,
            .out_row_offset = out_row_offset,
            .flags = flags,
            .out_stride = out_stride,
        };
        const max_xq_bytes: usize = @as(usize, self.max_batch) * 4096;
        const max_wq_bytes: usize = 4096 * 4096;
        if (m >= 128 and (k_in & 63) == 0 and (x_va & 15) == 0 and (w_va & 15) == 0 and
            (@as(usize, m) * k_in <= max_xq_bytes) and (@as(usize, n_out) * k_in <= max_wq_bytes))
        {
            const qwa = hy_abi.Hix2Hy41DenseArgs{
                .w_va = w_va,
                .out_va = rc.i8_wq.va,
                .n_out = n_out,
                .k_in = k_in,
            };
            const ga = hy_abi.Hix2Hy41DenseArgs{
                .x_va = rc.i8_xq.va,
                .w_va = rc.i8_wq.va,
                .bias_va = bias_va,
                .out_va = out_va,
                .m_tokens = m,
                .n_out = n_out,
                .k_in = k_in,
                .out_row_offset = out_row_offset,
                .flags = flags,
                .out_stride = out_stride,
            };
            try self.submitQuantXRowCached(rc, x_va, m, k_in, flags);
            try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.quant_w_bf16_row, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qwa), null);
            try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.i8_row_gemm_128x128, .{ (n_out + 127) / 128, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ga), null);
        } else if (m >= 32) {
            try self.device.submitKernel(rc.q, rc.kernels.dense.bf16_gemm_bm64n64, .{ (n_out + 63) / 64, (m + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
        } else if (m >= 2) {
            try self.device.submitKernel(rc.q, rc.kernels.dense.bf16_gemm, .{ (n_out + 3) / 4, (m + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null);
        } else {
            try self.device.submitKernel(rc.q, rc.kernels.dense.bf16_gemv, .{ (n_out + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null);
        }
    }

    fn launchFp8Gemv(
        self: *Hy41Runtime,
        rc: *RankCtx,
        w_va: u64,
        sc_va: u64,
        x_va: u64,
        out_va: u64,
        m: u32,
        n_out: u32,
        k_in: u32,
    ) !void {
        const a = hy_abi.Hix2Hy41Fp8B128Args{
            .w_e4m3_va = w_va,
            .w_scale_bf16_va = sc_va,
            .x_f16_va = x_va,
            .out_va = out_va,
            .m_tokens = m,
            .n_out = n_out,
            .k_in = k_in,
        };
        const max_xq_bytes: usize = @as(usize, self.max_batch) * 4096;
        const max_wq_bytes: usize = 4096 * 4096;
        if (m >= 128 and (k_in & 63) == 0 and (x_va & 15) == 0 and (w_va & 15) == 0 and
            (@as(usize, m) * k_in <= max_xq_bytes) and (@as(usize, n_out) * k_in <= max_wq_bytes))
        {
            const qwa = hy_abi.Hix2Hy41Fp8B128Args{
                .w_e4m3_va = w_va,
                .w_scale_bf16_va = sc_va,
                .out_va = rc.i8_wq.va,
                .n_out = n_out,
                .k_in = k_in,
            };
            const ga = hy_abi.Hix2Hy41DenseArgs{
                .x_va = rc.i8_xq.va,
                .w_va = rc.i8_wq.va,
                .out_va = out_va,
                .m_tokens = m,
                .n_out = n_out,
                .k_in = k_in,
            };
            try self.submitQuantXRowCached(rc, x_va, m, k_in, 0);
            try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.quant_w_fp8_b128_row, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qwa), null);
            try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.i8_row_gemm_128x128, .{ (n_out + 127) / 128, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ga), null);
        } else if (m >= 32) {
            try self.device.submitKernel(rc.q, rc.kernels.fp8.gemm_bm64n64, .{ (n_out + 63) / 64, (m + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
        } else if (m >= 2) {
            try self.device.submitKernel(rc.q, rc.kernels.fp8.gemm, .{ (n_out + 3) / 4, (m + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null);
        } else {
            try self.device.submitKernel(rc.q, rc.kernels.fp8.gemv, .{ (n_out + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null);
        }
    }

    fn launchRmsNorm(self: *Hy41Runtime, rc: *RankCtx, x_va: u64, w_va: u64, out_va: u64, n_rows: u32, dim: u32, eps: f32) !void {
        // io_is_bf16 = 2: FP16 activations, BF16 norm weights (exact checkpoint dtype).
        const a = hy_abi.Hix2Hy41RmsNormArgs{
            .x_va = x_va,
            .w_va = w_va,
            .out_va = out_va,
            .n_rows = n_rows,
            .dim = dim,
            .eps = eps,
            .io_is_bf16 = 2,
        };
        if (out_va == rc.h_norm.va) rc.i8_xq_va = 0;
        try self.device.submitKernel(rc.q, rc.kernels.mla.rmsnorm, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
    }

    fn gatherEngramSlot(self: *Hy41Runtime, slot: usize, tokens: []const u32, history: []const u32, pos_base: u32) void {
        const r0 = &self.ranks[0];
        const hasher = &(r0.weights.engram_hasher orelse return);
        var tbl = &(r0.weights.engram_tables[slot] orelse return);
        const m: usize = tokens.len;
        const eng_cols: usize = hasher.num_hash_cols;
        const row_bytes: usize = @intCast(self.cfg.engramRowBytes());
        const h_before = tbl.cache.hits;
        const m_before = tbl.cache.misses;
        for (0..m) |mi| {
            const pos: usize = pos_base + mi;
            var ngram_toks: [hy_cfg.MAX_ENGRAM_ORDERS]u32 = @splat(hy_engram.DOC_START_SENTINEL);
            for (0..self.cfg.engram_max_ngram_size) |k| {
                if (k <= pos) {
                    const hp = pos - k;
                    ngram_toks[k] = if (hp >= pos_base) tokens[hp - pos_base] else if (hp < history.len) history[hp] else hy_engram.DOC_START_SENTINEL;
                }
            }
            const b_dst = self.eng_buckets_slots[slot][mi * eng_cols .. (mi + 1) * eng_cols];
            hasher.hashToken(slot, ngram_toks[0..self.cfg.engram_max_ngram_size], b_dst);
        }
        const used_buckets = self.eng_buckets_slots[slot][0 .. m * eng_cols];
        const used_rows = self.eng_rows_slots[slot][0 .. m * eng_cols * row_bytes];
        tbl.gatherRows(used_buckets, used_rows) catch |err| {
            self.eng_slot_err[slot] = err;
            return;
        };
        self.eng_slot_err[slot] = null;
        self.eng_slot_hits[slot] = tbl.cache.hits - h_before;
        self.eng_slot_misses[slot] = tbl.cache.misses - m_before;
    }

    fn engramWorkerMain(self: *Hy41Runtime) void {
        while (true) {
            self.eng_mu.lockUncancelable(self.io);
            while (!self.eng_stop and self.eng_job_started_gen == self.eng_job_gen) {
                self.eng_cv.waitUncancelable(self.io, &self.eng_mu);
            }
            if (self.eng_stop) {
                self.eng_mu.unlock(self.io);
                return;
            }
            const gen = self.eng_job_gen;
            self.eng_job_started_gen = gen;
            const toks = self.eng_job_tokens;
            const hist = self.eng_job_history;
            const pb = self.eng_job_pos_base;
            self.eng_mu.unlock(self.io);

            for (0..self.cfg.num_engram_layers) |slot| {
                self.gatherEngramSlot(slot, toks, hist, pb);
                self.eng_mu.lockUncancelable(self.io);
                self.eng_slot_done[slot] = gen;
                self.eng_cv.broadcast(self.io);
                self.eng_mu.unlock(self.io);
            }
        }
    }

    fn submitEngramJob(self: *Hy41Runtime, tokens: []const u32, history: []const u32, pos_base: u32) void {
        if (self.cfg.num_engram_layers == 0) return;
        if (self.eng_thread == null) {
            const t0 = util.common.nowNs();
            for (0..self.cfg.num_engram_layers) |slot| {
                self.gatherEngramSlot(slot, tokens, history, pos_base);
                self.eng_slot_done[slot] = self.eng_job_gen + 1;
            }
            self.eng_job_gen += 1;
            self.eng_job_active = true;
            const dt_ns = util.common.nowNs() - t0;
            if (dt_ns > 0) self.stats.engram_stall_ns += @intCast(dt_ns);
            return;
        }
        self.eng_mu.lockUncancelable(self.io);
        self.eng_job_tokens = tokens;
        self.eng_job_history = history;
        self.eng_job_pos_base = pos_base;
        self.eng_job_gen += 1;
        self.eng_job_active = true;
        self.eng_cv.broadcast(self.io);
        self.eng_mu.unlock(self.io);
    }

    fn waitAndBroadcastEngramSlot(self: *Hy41Runtime, slot: usize, m: usize) !void {
        const gen = self.eng_job_gen;
        const t0 = util.common.nowNs();
        if (self.eng_thread != null) {
            self.eng_mu.lockUncancelable(self.io);
            while (self.eng_slot_done[slot] < gen) {
                self.eng_cv.waitUncancelable(self.io, &self.eng_mu);
            }
            self.eng_mu.unlock(self.io);
        }
        if (self.eng_slot_err[slot]) |err| return err;
        const r0 = &self.ranks[0];
        const hasher = &(r0.weights.engram_hasher orelse return);
        const eng_cols: usize = hasher.num_hash_cols;
        const row_bytes: usize = @intCast(self.cfg.engramRowBytes());
        const used_buckets = self.eng_buckets_slots[slot][0 .. m * eng_cols];
        const used_rows = self.eng_rows_slots[slot][0 .. m * eng_cols * row_bytes];
        self.stats.engram_hits += self.eng_slot_hits[slot];
        self.stats.engram_misses += self.eng_slot_misses[slot];
        self.stats.engram_bytes_read += self.eng_slot_misses[slot] * row_bytes;
        const rows_gtt = self.eng_rows_gtt[slot];
        const hashes_gtt = self.eng_hashes_gtt[slot];
        const bsig = self.eng_bcast_sig[slot];
        if (self.eng_bcast_peer_ok and rows_gtt != null and hashes_gtt != null and bsig != null and
            (used_rows.len & 15) == 0 and (std.mem.sliceAsBytes(used_buckets).len & 15) == 0)
        {
            if (comptime @import("builtin").cpu.arch == .x86_64) {
                asm volatile ("sfence" ::: .{ .memory = true });
            } else if (comptime @import("builtin").cpu.arch == .aarch64) {
                asm volatile ("dmb ishst" ::: .{ .memory = true });
            }
            const g_hp: *const volatile u8 = @ptrCast(rows_gtt.?.host_ptr.?);
            _ = g_hp.*;
            const h_vec16: u32 = @intCast(std.mem.sliceAsBytes(used_buckets).len >> 4);
            const r_vec16: u32 = @intCast(used_rows.len >> 4);
            const h_args = hy_abi.Hix2Hy41EngramArgs{
                .rows_va = hashes_gtt.?.va,
                .out_va = self.ranks[0].eng_hashes[slot].va,
                .proj_va = if (self.ranks.len > 1) self.ranks[1].eng_hashes[slot].va else 0,
                .hidden_va = if (self.ranks.len > 2) self.ranks[2].eng_hashes[slot].va else 0,
                .norm_w_va = if (self.ranks.len > 3) self.ranks[3].eng_hashes[slot].va else 0,
                .dim = h_vec16,
            };
            const r_args = hy_abi.Hix2Hy41EngramArgs{
                .rows_va = rows_gtt.?.va,
                .out_va = self.ranks[0].eng_rows[slot].va,
                .proj_va = if (self.ranks.len > 1) self.ranks[1].eng_rows[slot].va else 0,
                .hidden_va = if (self.ranks.len > 2) self.ranks[2].eng_rows[slot].va else 0,
                .norm_w_va = if (self.ranks.len > 3) self.ranks[3].eng_rows[slot].va else 0,
                .dim = r_vec16,
            };
            const gh: u32 = @min(@as(u32, 256), (h_vec16 + 255) / 256);
            const gr: u32 = @min(@as(u32, 256), (r_vec16 + 255) / 256);
            try self.device.submitKernel(r0.q, r0.kernels.engram.bcast4_u4, .{ @max(gh, 1), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&h_args), null);
            try self.device.submitKernel(r0.q, r0.kernels.engram.bcast4_u4, .{ @max(gr, 1), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), &self.eng_bcast_sig[slot].?);
            // GPU-0 sig_pool_buf is only mapped on dev 0; wait locally before ranks 1..3 read VRAM.
            try self.device.waitSignal(r0.q, &self.eng_bcast_sig[slot].?, 60 * 1_000_000_000);
        } else {
            for (self.ranks) |*rc| {
                try self.device.copyH2D(rc.scratch_arena.buf, rc.eng_hashes[slot].offset, std.mem.sliceAsBytes(used_buckets));
                try self.device.copyH2D(rc.scratch_arena.buf, rc.eng_rows[slot].offset, used_rows);
            }
        }
        self.stats.engram_bcast_bytes += used_rows.len * (self.ranks.len -| 1);
        const dt_ns = util.common.nowNs() - t0;
        if (dt_ns > 0) self.stats.engram_stall_ns += @intCast(dt_ns);
    }

    fn waitEngramAll(self: *Hy41Runtime) void {
        if (!self.eng_job_active) return;
        const gen = self.eng_job_gen;
        if (self.eng_thread != null) {
            self.eng_mu.lockUncancelable(self.io);
            for (0..self.cfg.num_engram_layers) |slot| {
                while (self.eng_slot_done[slot] < gen) {
                    self.eng_cv.waitUncancelable(self.io, &self.eng_mu);
                }
            }
            self.eng_mu.unlock(self.io);
        }
        self.eng_job_active = false;
    }

    fn buildAndUploadIndicesTo(
        self: *Hy41Runtime,
        rc: *RankCtx,
        dst_slice: arena_mod.VramSlice,
        is_sparse: bool,
        m: u32,
        pos_base: u32,
        k_len: u32,
    ) !void {
        const cap: usize = @min(@as(usize, k_len), @as(usize, self.cfg.candidate_topk));
        for (0..m) |mi| {
            const cur_pos: u32 = pos_base + @as(u32, @intCast(mi));
            const row = self.idx_host[mi * cap .. (mi + 1) * cap];
            if (is_sparse) {
                const avail: u32 = @min(cur_pos + 1, k_len);
                const start: u32 = (cur_pos + 1) - avail;
                for (0..avail) |k| row[k] = @intCast(start + @as(u32, @intCast(k)));
                for (avail..cap) |k| row[k] = -1;
            } else {
                const win = self.cfg.sliding_window;
                const ring_cap = self.cfg.sliding_window + self.max_batch;
                const avail: u32 = @min(cur_pos + 1, @min(win, k_len));
                const start: u32 = (cur_pos + 1) - avail;
                for (0..avail) |k| row[k] = @intCast((start + @as(u32, @intCast(k))) % ring_cap);
                for (avail..cap) |k| row[k] = -1;
            }
        }
        try self.device.copyH2D(rc.scratch_arena.buf, dst_slice.offset, std.mem.sliceAsBytes(self.idx_host[0 .. @as(usize, m) * cap]));
    }

    /// Save the trailing `(pos_base + token_count) % R` token keys strictly on GPU via
    /// `hix2_hy41_add_f16` copy mode (`flags=2`) — eliminates all 12 host-GPU sync stalls/tok!
    fn saveIndexerTailGpu(self: *Hy41Runtime, rc: *RankCtx, li: usize, pos_base: u32, token_count: u32) !void {
        const R: u32 = self.cfg.compress_ratio;
        const D: u32 = self.cfg.index_head_dim;
        const rem_post: u32 = (pos_base + token_count) % R;
        if (rem_post == 0) return;
        const total_tok: u32 = (pos_base % R) + token_count;
        const start_row: u64 = total_tok - rem_post;
        const cp_a = hy_abi.Hix2Hy41DenseArgs{
            .x_va = rc.idx_recent[li].va + start_row * D * 2,
            .out_va = rc.idx_tail[li].va,
            .m_tokens = rem_post,
            .n_out = D,
            .flags = 2,
        };
        try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (D + 255) / 256, rem_post, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_a), null);
    }

    /// Launch `pool_gated` + `mrope_tail64` on newly completed groups for sparse layer `li`.
    fn poolCompletedIndexerGroups(
        self: *Hy41Runtime,
        rc: *RankCtx,
        li: usize,
        pos_base: u32,
        token_count: u32,
    ) !void {
        const lv = &rc.weights.layers[li];
        const R: u32 = self.cfg.compress_ratio;
        const D: u32 = self.cfg.index_head_dim;
        const rem_pre: u32 = pos_base % R;
        const total_tok: u32 = rem_pre + token_count;
        const n_new_grps: u32 = total_tok / R;
        if (n_new_grps > 0) {
            const first_grp: u32 = pos_base / R;
            const grp_va = rc.idx_k[li].va + @as(u64, first_grp) * D * 2;
            const pa = hy_abi.Hix2Hy41IndexerArgs{
                .token_k_va = rc.idx_recent[li].va,
                .val_proj_f32_va = lv.idx_val_proj_f32,
                .gate_proj_f32_va = lv.idx_gate_proj_f32,
                .ape_f32_va = lv.idx_ape_f32,
                .key_norm_f32_va = lv.idx_key_norm_f32,
                .k_grp_va = grp_va,
                .n_groups = n_new_grps,
                .head_dim = D,
                .compress_ratio = R,
                .eps = self.cfg.rms_norm_eps,
            };
            try self.device.submitKernel(rc.q, rc.kernels.indexer.pool_gated, .{ n_new_grps, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pa), null);
            const ng: usize = n_new_grps;
            for (0..ng) |g| {
                const gp: i32 = @intCast((first_grp + @as(u32, @intCast(g))) * R);
                self.idx_grp_pos3d_host[0 * ng + g] = gp;
                self.idx_grp_pos3d_host[1 * ng + g] = gp;
                self.idx_grp_pos3d_host[2 * ng + g] = gp;
            }
            try self.device.copyH2D(rc.scratch_arena.buf, rc.idx_grp_pos3d[li].offset, std.mem.sliceAsBytes(self.idx_grp_pos3d_host[0 .. 3 * ng]));
            const mk = hy_abi.Hix2Hy41MropeArgs{
                .x_va = grp_va,
                .pos3d_i32_va = rc.idx_grp_pos3d[li].va,
                .inv_freq_f32_va = rc.inv_freq_sparse.va,
                .m_tokens = n_new_grps,
                .n_heads = 1,
                .head_dim = D,
                .rope_dim = self.cfg.qk_rope_head_dim,
                .sec_h = self.cfg.mrope_section[1],
                .sec_w = self.cfg.mrope_section[2],
            };
            try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ n_new_grps, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mk), null);
        }
    }

    /// Select the committed target top-k row matching `accepted_slot`, clamped to the
    /// last row populated by `forwardGreedyAll` so rejected draft slots are skipped.
    pub fn selectDflyTargetRow(accepted_slot: u32, last_target_row: u32) u32 {
        return @min(accepted_slot, last_target_row);
    }

    /// Whether DFly2.1 confidence-head gating is active for a draft step.
    pub fn isDflyConfidenceGatingActive(
        enable_confidence_head: bool,
        conf_w_va: u64,
        dfly_state: ?*const hy_dfly.Dfly21State,
    ) bool {
        return enable_confidence_head and conf_w_va != 0 and dfly_state != null;
    }

    /// Return `true` when `Dfly21State.shouldAcceptConfidence` rejects `confidence_logit`.
    pub fn shouldStopDraftOnConfidence(
        dfly_state: ?*const hy_dfly.Dfly21State,
        confidence_logit: f32,
    ) bool {
        const st = dfly_state orelse return false;
        return !st.shouldAcceptConfidence(confidence_logit);
    }

    /// Commit exact compressed-indexer group pool + tail after speculative verify accepts `emit_count` tokens.
    pub fn commitSpecTail(self: *Hy41Runtime, pos_base: u32, emit_count: u32) !void {
        if (emit_count == 0) return;
        self.last_target_row = selectDflyTargetRow(emit_count - 1, self.last_target_row);
        for (0..self.cfg.num_hidden_layers) |li| {
            if (!self.cfg.isSparseLayer(li)) continue;
            for (self.ranks) |*rc| {
                try self.poolCompletedIndexerGroups(rc, li, pos_base, emit_count);
                try self.saveIndexerTailGpu(rc, li, pos_base, emit_count);
            }
        }
    }

    fn ihcPostAddGridX(hidden: u32, out_va: u64, streams_va: u64) u32 {
        const elems: u32 = if ((hidden & 7) == 0 and ((out_va | streams_va) & 15) == 0)
            hidden >> 3
        else
            hidden;
        return (elems + 255) / 256;
    }

    fn submitMlaSparseAttn(self: *Hy41Runtime, rc: *RankCtx, mla_a: hy_abi.Hix2Hy41MlaArgs) !void {
        if (mla_a.is_ring != 0 and mla_a.kv_is_int8 != 0 and mla_a.m_tokens >= 64 and mla_a.kv_lora == 512 and mla_a.qk_rope == 64 and mla_a.k_len == 512 and mla_a.pad0 > 0) {
            const win_len: usize = @as(usize, mla_a.k_len) + @as(usize, mla_a.m_tokens);
            const win_pad: usize = (win_len + 127) & ~@as(usize, 127);
            const mh_b: usize = @as(usize, mla_a.n_heads) * @as(usize, mla_a.m_tokens);
            const req_bytes: usize =
                align256(mh_b * 576) + align256(mh_b * 4) +
                align256(win_len * 576) + align256(win_len * 4) +
                align256(512 * win_pad) +
                align256(mh_b * 640 * 2) + align256(mh_b * 640) + align256(mh_b * 4);
            if (req_bytes <= rc.moe_gu.size) {
                var swa_a = mla_a;
                swa_a.gate_va = rc.moe_gu.va;
                const m = mla_a.m_tokens;
                const h = mla_a.n_heads;
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_prep_q_i8, .{ (m + 7) / 8, h, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_prep_kv_i8, .{ @intCast((win_pad + 31) / 32), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_qk_sdot4, .{ 5, (m + 127) / 128, h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_softmax_p8, .{ (m + 3) / 4, h, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_pv_sdot4, .{ 4, (m + 127) / 128, h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                return;
            }
        }
        if (mla_a.is_ring != 0 and mla_a.kv_is_int8 != 0 and mla_a.m_tokens >= 16 and mla_a.kv_lora == 512 and mla_a.qk_rope == 64 and mla_a.pad0 > 0) {
            try self.device.submitKernel(rc.q, rc.kernels.mla.swa_attn_bm8_i8, .{ mla_a.n_heads, (mla_a.m_tokens + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
            return;
        }
        if (mla_a.is_ring == 0 and mla_a.kv_is_int8 != 0 and mla_a.m_tokens >= 8 and mla_a.kv_lora == 512 and mla_a.qk_rope == 64) {
            try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn_h8_i8, .{ mla_a.m_tokens, (mla_a.n_heads + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
            return;
        }
        const hm = mla_a.n_heads * mla_a.m_tokens;
        const n_splits: u32 = if (mla_a.m_tokens <= 4 and mla_a.k_len >= 512 and mla_a.kv_lora <= 512 and hm < 32)
            (if (hm <= 8) 8 else if (hm <= 16) 4 else 2)
        else
            1;
        if (n_splits > 1 and rc.kernels.mla.sparse_attn_split != null and rc.kernels.mla.sparse_attn_reduce != null) {
            const sp_a = hy_abi.Hix2Hy41MlaSplitArgs{
                .q_abs_va = mla_a.q_abs_va,
                .q_nope_va = mla_a.q_nope_va,
                .q_rope_va = mla_a.q_rope_va,
                .kv_cache_va = mla_a.kv_cache_va,
                .kv_b_va = mla_a.kv_b_va,
                .indices_i32_va = mla_a.indices_i32_va,
                .sink_f32_va = mla_a.sink_f32_va,
                .gate_va = mla_a.gate_va,
                .out_va = mla_a.out_va,
                .kv_scale_va = mla_a.kv_scale_va,
                .m_tokens = mla_a.m_tokens,
                .n_heads = mla_a.n_heads,
                .k_len = mla_a.k_len,
                .kv_lora = mla_a.kv_lora,
                .qk_nope = mla_a.qk_nope,
                .qk_rope = mla_a.qk_rope,
                .v_dim = mla_a.v_dim,
                .scale = mla_a.scale,
                .is_ring = mla_a.is_ring,
                .ring_start = mla_a.ring_start,
                .kv_is_int8 = mla_a.kv_is_int8,
                .pad0 = mla_a.pad0,
                .partial_va = rc.mla_split_buf.va,
                .n_splits = n_splits,
                .pad1 = 0,
            };
            try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn_split.?, .{ mla_a.n_heads, n_splits, mla_a.m_tokens }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
            if (mla_a.is_ring != 0) recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaSplitArgs, "ring_start"), .ring_start);
            try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn_reduce.?, .{ mla_a.n_heads, mla_a.m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
            return;
        }
        try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn, .{ mla_a.n_heads, mla_a.m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
        if (mla_a.is_ring != 0) recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaArgs, "ring_start"), .ring_start);
    }

    /// Run compressed indexer (`pool_gated` -> `mrope_tail64` -> `score_16h` -> `select_groups`)
    /// for sparse layer `li`. When `pos_base + m <= candidate_topk`, uses exact causal window
    /// after pooling completed groups into `idx_k`.
    fn runCompressedIndexer(
        self: *Hy41Runtime,
        rc: *RankCtx,
        li: usize,
        out_idx_slice: arena_mod.VramSlice,
        m: u32,
        pos_base: u32,
        k_len: u32,
        save_tail: bool,
    ) !void {
        const lv = &rc.weights.layers[li];
        const H: u32 = self.cfg.hidden_size;
        const R: u32 = self.cfg.compress_ratio;
        const D: u32 = self.cfg.index_head_dim;
        const nh: u32 = self.cfg.index_n_heads;
        const rem_pre: u32 = pos_base % R;

        if (rem_pre > 0) {
            const cp_in = hy_abi.Hix2Hy41DenseArgs{
                .x_va = rc.idx_tail[li].va,
                .out_va = rc.idx_recent[li].va,
                .m_tokens = rem_pre,
                .n_out = D,
                .flags = 2,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (D + 255) / 256, rem_pre, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_in), null);
        }
        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.idx_tk_proj, 0, rc.idx_tk.va, m, D, H, 0, 0, 0);
        try self.launchRmsNorm(rc, rc.idx_tk.va, lv.idx_tk_norm, rc.idx_recent[li].va + @as(u64, rem_pre) * D * 2, m, D, self.cfg.rms_norm_eps);
        try self.poolCompletedIndexerGroups(rc, li, pos_base, m);
        if (save_tail) {
            try self.saveIndexerTailGpu(rc, li, pos_base, m);
        }

        if (pos_base + m <= self.cfg.candidate_topk) {
            try self.buildAndUploadIndicesTo(rc, out_idx_slice, true, m, pos_base, k_len);
            return;
        }

        // Long context (> 2048): 16-head ReLU-weighted compressed group scoring + causal top-511 + own group.
        const n_groups: u32 = (pos_base + m) / R;
        try self.launchBf16Gemv(rc, rc.q_lora_norm.va, lv.idx_q_proj, 0, rc.idx_q.va, m, nh * D, self.cfg.q_lora_rank, 0, 0, 0);
        const mq = hy_abi.Hix2Hy41MropeArgs{
            .x_va = rc.idx_q.va,
            .pos3d_i32_va = rc.pos3d.va,
            .inv_freq_f32_va = rc.inv_freq_sparse.va,
            .m_tokens = m,
            .n_heads = nh,
            .head_dim = D,
            .rope_dim = self.cfg.qk_rope_head_dim,
            .sec_h = self.cfg.mrope_section[1],
            .sec_w = self.cfg.mrope_section[2],
        };
        try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ m * nh, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mq), null);
        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.idx_head_w_proj, 0, rc.idx_head_w.va, m, nh, H, 0, 0, 0);

        const sc_a = hy_abi.Hix2Hy41IndexerArgs{
            .q_idx_va = rc.idx_q.va,
            .head_w_va = rc.idx_head_w.va,
            .k_grp_va = rc.idx_k[li].va,
            .scores_f32_va = rc.idx_scores.va,
            .out_idx_i32_va = out_idx_slice.va,
            .m_tokens = m,
            .n_groups = n_groups,
            .n_heads = nh,
            .head_dim = D,
            .compress_ratio = R,
            .group_topk = self.cfg.group_topk,
            .query_pos_base = pos_base,
            .eps = self.cfg.rms_norm_eps,
        };
        if (m >= 16) {
            try self.device.submitKernel(rc.q, rc.kernels.indexer.score_16h_bm16, .{ (n_groups + 63) / 64, (m + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_a), null);
        } else {
            try self.device.submitKernel(rc.q, rc.kernels.indexer.score_16h, .{ (n_groups + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sc_a), null);
        }
        try self.device.submitKernel(rc.q, rc.kernels.indexer.select_groups, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_a), null);
    }

    pub fn attachSteer(
        self: *Hy41Runtime,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
    ) !void {
        var dev_ids: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
        for (self.ranks, 0..) |rc, ri| dev_ids[ri] = rc.dev_idx;
        if (self.steer) |*old| {
            old.deinit();
            self.steer = null;
        }
        self.steer = try hy_steer.Hy41SteerRuntime.init(
            self.allocator,
            self.io,
            self.device,
            &self.cfg,
            steer_file,
            steer_alpha,
            steer_layers,
            steer_allow_hook_mismatch,
            dev_ids[0..self.ranks.len],
            hsaco_dir,
            mem_kind,
            self.max_batch,
        );
    }

    pub fn attachActProg(
        self: *Hy41Runtime,
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
        alloc_probe_out: bool,
        mem_kind: hal.MemKind,
    ) !void {
        const st = if (self.steer) |*s| s else return error.SteerRuntimeNotAttached;
        try st.attachActProg(&self.cfg, prog, hook_point, alloc_probe_out, mem_kind);
    }

    fn submitSteerSite(
        self: *Hy41Runtime,
        ri: usize,
        rc: *RankCtx,
        steer_ctxs: []const glp_runtime.GlpStepCtx,
        ap_ctxs: []const glp_runtime.GlpStepCtx,
        site: glp.HookPoint,
        layer_idx: usize,
        m_tokens: u32,
        x_io_va: u64,
        is_single_row: bool,
    ) !void {
        const st = if (self.steer) |*s| s else return;
        const l_u32: u32 = @intCast(layer_idx);
        try st.ranks[ri].submitSiteEx(
            rc.q,
            null,
            false,
            steer_ctxs[ri],
            site,
            l_u32,
            m_tokens,
            x_io_va,
            .f16,
            true,
            is_single_row,
        );
        if (st.act_prog_hook == site) {
            if (st.act_prog_ranks[ri]) |*ap| {
                try ap.submit(rc.q, null, false, ap_ctxs[ri], l_u32, m_tokens, x_io_va, .f16, true);
            }
        }
    }

    /// Forward `tokens` (`1 <= tokens.len <= max_batch`) starting at `pos_base`, returning the
    /// exact global greedy argmax token for the last token in `tokens`.
    pub fn forwardGreedy(self: *Hy41Runtime, tokens: []const u32, history: []const u32, pos_base: u32) !u32 {
        var out: [1]u32 = .{0};
        try self.forwardGreedyAll(tokens, history, pos_base, &out, false, true);
        return out[0];
    }

    /// Forward `tokens` (`1 <= tokens.len <= max_batch`) starting at `pos_base`.
    /// When `out_argmax.len == tokens.len`, computes exact TP-global argmax for EVERY row
    /// (used by DFly2.1 speculative verification); when `out_argmax.len == 1`, computes last row only.
    pub fn forwardGreedyAll(
        self: *Hy41Runtime,
        tokens: []const u32,
        history: []const u32,
        pos_base: u32,
        out_argmax: []u32,
        save_prenorm_last: bool,
        save_tail: bool,
    ) !void {
        return self.forwardGreedyAllSteered(tokens, history, pos_base, out_argmax, save_prenorm_last, save_tail, null);
    }

    pub fn forwardGreedyAllSteered(
        self: *Hy41Runtime,
        tokens: []const u32,
        history: []const u32,
        pos_base: u32,
        out_argmax: []u32,
        save_prenorm_last: bool,
        save_tail: bool,
        steer_alpha: ?f32,
    ) !void {
        const m: u32 = @intCast(tokens.len);
        if (m == 0 or m > self.max_batch) return error.InvalidBatchSize;
        if (pos_base + m > self.max_seq_len) return error.SequenceTooLong;
        if (out_argmax.len != 1 and out_argmax.len != tokens.len) return error.InvalidArgmaxOutputLen;

        const steer_active = (self.steer != null);
        var steer_ctxs: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx = @splat(.{});
        var ap_ctxs: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx = @splat(.{});
        if (self.steer) |*st| {
            try st.prepareStepUniform(m, steer_alpha, &steer_ctxs, &ap_ctxs);
        }

        const H: u32 = self.cfg.hidden_size;
        const m_usize: usize = tokens.len;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.qkHeadDim())));
        const eng_cols: u32 = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_head_per_ngram;
        const eng_d: u32 = self.cfg.engramHeadDim();
        const eng_in_dim: u32 = eng_cols * eng_d;

        // 1. Launch pipelined rank-0 disk-Engram worker BEFORE embed/Layer 0.
        // Each slot (layers 1, 11, 21, 31) is awaited right before its layer executes.
        self.submitEngramJob(tokens, history, pos_base);
        defer self.waitEngramAll();

        // Prepare uniform 3D MRoPE positions (T=H=W=pos for text-only).
        for (0..m_usize) |mi| {
            const p: i32 = @intCast(pos_base + @as(u32, @intCast(mi)));
            self.pos3d_host[0 * m_usize + mi] = p;
            self.pos3d_host[1 * m_usize + mi] = p;
            self.pos3d_host[2 * m_usize + mi] = p;
        }

        // 2. Upload token ids & positions; run TP-sharded embed gather + all-reduce.
        for (self.ranks) |*rc| {
            try self.device.copyH2D(rc.scratch_arena.buf, rc.tok_ids.offset, std.mem.sliceAsBytes(tokens));
            try self.device.copyH2D(rc.scratch_arena.buf, rc.pos3d.offset, std.mem.sliceAsBytes(self.pos3d_host[0 .. 3 * m_usize]));
            const ea = hy_abi.Hix2Hy41DenseArgs{
                .w_va = rc.weights.embed_tokens_va,
                .out_va = rc.streams.va,
                .aux_va = rc.tok_ids.va,
                .m_tokens = m,
                .n_out = rc.weights.plan.local_vocab_count,
                .k_in = H,
                .out_row_offset = rc.weights.plan.local_vocab_start,
                .aux_u32 = self.cfg.hc_mult,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dense.embed_gather_bf16, .{ (H + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ea), null);
        }
        try self.allReduceF16(getStreamsVa, m_usize * self.cfg.hc_mult * H);

        // 3. Backbone layers 0..41.
        for (0..self.cfg.num_hidden_layers) |li| {
            const is_sp = self.cfg.isSparseLayer(li);
            const k_len: u32 = if (is_sp)
                @min(pos_base + m, self.cfg.candidate_topk)
            else
                @min(pos_base + m, self.cfg.sliding_window);
            const qk_dim = self.cfg.qkHeadDim();
            const kv_stride = self.cfg.kvCacheDim();

            // Wait for just this layer's Engram slot & upload right before it executes.
            if (self.cfg.engramSlotForLayer(li)) |es| {
                try self.waitAndBroadcastEngramSlot(es, m_usize);
            }

            for (self.ranks) |*rc| {
                const lv = &rc.weights.layers[li];
                const local_h: u32 = if (is_sp) rc.weights.plan.local_sparse_heads else rc.weights.plan.local_swa_heads;

                // Optional Engram injection (layers 1, 11, 21, 31) with eps = FLT_EPSILON.
                if (lv.has_engram) {
                    const es = lv.engram_slot;
                    const hn_a = hy_abi.Hix2Hy41EngramArgs{
                        .rows_va = rc.eng_rows[es].va,
                        .hashes_i32_va = rc.eng_hashes[es].va,
                        .norm_w_va = lv.engram.lookup_head_norms_bf16,
                        .out_va = rc.eng_normed.va,
                        .m_tokens = m,
                        .n_heads = eng_cols,
                        .head_dim = eng_d,
                        .eps = self.cfg.engram_norm_eps,
                        .n_hash_cols = eng_cols,
                    };
                    rc.i8_xq_va = 0;
                    try self.device.submitKernel(rc.q, rc.kernels.engram.head_norm_f32, .{ m * eng_cols, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&hn_a), null);
                    // Project key_projs[0..3] + value_proj packed straight into [M, 5, H] via out_stride!
                    for (0..4) |c| {
                        try self.launchBf16Gemv(rc, rc.eng_normed.va, lv.engram.key_projs_w[c], lv.engram.key_projs_b[c], rc.eng_proj.va, m, H, eng_in_dim, @intCast(c * H), (self.cfg.hc_mult + 1) * H, 4);
                    }
                    try self.launchBf16Gemv(rc, rc.eng_normed.va, lv.engram.value_proj_w, lv.engram.value_proj_b, rc.eng_proj.va, m, H, eng_in_dim, self.cfg.hc_mult * H, (self.cfg.hc_mult + 1) * H, 4);
                    const up_a = hy_abi.Hix2Hy41EngramArgs{
                        .hidden_va = rc.streams.va,
                        .proj_va = rc.eng_proj.va,
                        .hashes_i32_va = rc.eng_hashes[es].va,
                        .norm_w_va = lv.engram.norm_key_bf16,
                        .q_norm_w_va = lv.engram.norm_query_bf16,
                        .pre_gamma_va = lv.engram.pre_gamma_bf16,
                        .hc_scales_va = lv.engram.hc_scales_bf16,
                        .out_va = rc.streams_alt.va,
                        .m_tokens = m,
                        .dim = H,
                        .hc_mult = self.cfg.hc_mult,
                        .eps = self.cfg.engram_norm_eps,
                        .n_hash_cols = eng_cols,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.engram.gated_update, .{ m, self.cfg.hc_mult, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&up_a), null);
                    const tmp = rc.streams;
                    rc.streams = rc.streams_alt;
                    rc.streams_alt = tmp;
                    rc.streams_parity ^= 1;
                }

                // --- Attention sublayer ---
                const use_attn_graph = !steer_active and (m <= 8) and (!is_sp) and (pos_base + m > self.cfg.sliding_window);
                const use_attn_pre_graph = !steer_active and (m <= 8) and is_sp;
                const attn_seg_id: u16 = @intCast(li * 3);
                var attn_graph_hit = false;
                var attn_pre_hit = false;
                if (use_attn_graph) {
                    const key = Hy41SegKey{
                        .m = m,
                        .seg = attn_seg_id,
                        .aux = rc.streams_parity,
                        .is_full_ctx = 1,
                    };
                    attn_graph_hit = try self.beginGraphSeg(rc, key, pos_base);
                } else if (use_attn_pre_graph) {
                    const key = Hy41SegKey{
                        .m = m,
                        .seg = attn_seg_id,
                        .aux = 2 | @as(u8, rc.streams_parity),
                        .is_full_ctx = 0,
                    };
                    attn_pre_hit = try self.beginGraphSeg(rc, key, pos_base);
                }
                if (!attn_graph_hit) {
                    errdefer self.abortGraphSeg(rc);
                    if (!attn_pre_hit) {
                        const ihc_a = hy_abi.Hix2Hy41IhcArgs{
                            .streams_va = rc.streams.va,
                            .fn_f32_va = lv.hc_attn_fn,
                            .base_f32_va = lv.hc_attn_base,
                            .scale_f32_va = lv.hc_attn_scale,
                            .out_va = rc.h.va,
                            .post_f32_va = rc.post_w.va,
                            .m_tokens = m,
                            .hidden = H,
                            .hc_mult = self.cfg.hc_mult,
                            .rms_eps = self.cfg.rms_norm_eps,
                            .hc_eps = self.cfg.hc_eps,
                            .hc_magnitude = self.cfg.hc_magnitude,
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.ihc.pre_mix, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ihc_a), null);
                        try self.launchRmsNorm(rc, rc.h.va, lv.input_ln, rc.h_norm.va, m, H, self.cfg.rms_norm_eps);

                        // Q/KV projections
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.q_a_proj, 0, rc.q_lora.va, m, self.cfg.q_lora_rank, H, 0, 0, 0);
                        try self.launchRmsNorm(rc, rc.q_lora.va, lv.q_a_ln, rc.q_lora_norm.va, m, self.cfg.q_lora_rank, self.cfg.rms_norm_eps);
                        if (lv.is_fp8_attn) {
                            try self.launchFp8Gemv(rc, lv.q_b_proj, lv.q_b_scale, rc.q_lora_norm.va, rc.q_full.va, m, local_h * qk_dim, self.cfg.q_lora_rank);
                            try self.launchFp8Gemv(rc, lv.linear_gate, lv.linear_gate_scale, rc.h_norm.va, rc.attn_gate.va, m, local_h * self.cfg.v_head_dim, H);
                        } else {
                            try self.launchBf16Gemv(rc, rc.q_lora_norm.va, lv.q_b_proj, 0, rc.q_full.va, m, local_h * qk_dim, self.cfg.q_lora_rank, 0, 0, 0);
                            try self.launchBf16Gemv(rc, rc.h_norm.va, lv.linear_gate, 0, rc.attn_gate.va, m, local_h * self.cfg.v_head_dim, H, 0, 0, 0);
                        }
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.kv_a_proj, 0, rc.kv_a_raw.va, m, kv_stride, H, 0, 0, 0);

                        // Split KV_a -> (kv_lat, k_rope) and norm kv_lat.
                        const sp_kv = hy_abi.Hix2Hy41DenseArgs{
                            .x_va = rc.kv_a_raw.va,
                            .out_va = rc.kv_lat.va,
                            .aux_va = rc.k_rope.va,
                            .m_tokens = m,
                            .n_out = self.cfg.kv_lora_rank,
                            .k_in = self.cfg.qk_rope_head_dim,
                            .aux_u32 = 1,
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.dense.split_pair_f16, .{ (kv_stride + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_kv), null);
                        try self.launchRmsNorm(rc, rc.kv_lat.va, lv.kv_a_ln, rc.kv_lat.va, m, self.cfg.kv_lora_rank, self.cfg.rms_norm_eps);

                        // Interleaved 3D MRoPE on trailing 64 dims of Q and K_rope.
                        const inv_va = if (is_sp) rc.inv_freq_sparse.va else rc.inv_freq_swa.va;
                        const mq = hy_abi.Hix2Hy41MropeArgs{
                            .x_va = rc.q_full.va,
                            .pos3d_i32_va = rc.pos3d.va,
                            .inv_freq_f32_va = inv_va,
                            .m_tokens = m,
                            .n_heads = local_h,
                            .head_dim = qk_dim,
                            .rope_dim = self.cfg.qk_rope_head_dim,
                            .sec_h = self.cfg.mrope_section[1],
                            .sec_w = self.cfg.mrope_section[2],
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ m * local_h, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mq), null);
                        const mk = hy_abi.Hix2Hy41MropeArgs{
                            .x_va = rc.k_rope.va,
                            .pos3d_i32_va = rc.pos3d.va,
                            .inv_freq_f32_va = inv_va,
                            .m_tokens = m,
                            .n_heads = 1,
                            .head_dim = self.cfg.qk_rope_head_dim,
                            .rope_dim = self.cfg.qk_rope_head_dim,
                            .sec_h = self.cfg.mrope_section[1],
                            .sec_w = self.cfg.mrope_section[2],
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ m, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mk), null);

                        // Split Q_full -> (q_nope, q_rope).
                        const sp_q = hy_abi.Hix2Hy41DenseArgs{
                            .x_va = rc.q_full.va,
                            .out_va = rc.q_nope.va,
                            .aux_va = rc.q_rope.va,
                            .m_tokens = m,
                            .n_out = self.cfg.qk_nope_head_dim,
                            .k_in = self.cfg.qk_rope_head_dim,
                            .aux_u32 = local_h,
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.dense.split_pair_f16, .{ (qk_dim + 255) / 256, m * local_h, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_q), null);

                        // Store latent KV row (FP16 or INT8+FP16 scale).
                        const kvs_a = hy_abi.Hix2Hy41KvStoreArgs{
                            .kv_in_va = rc.kv_lat.va,
                            .k_rope_va = rc.k_rope.va,
                            .cache_va = rc.kv_va[li],
                            .scale_va = rc.kv_scale_va[li],
                            .m_tokens = m,
                            .slot_base = pos_base,
                            .kv_lora = self.cfg.kv_lora_rank,
                            .qk_rope = self.cfg.qk_rope_head_dim,
                            .ring_cap = rc.kv_ring_cap[li],
                            .is_int8 = @intFromBool(self.kv_i8),
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.dense.kv_store, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kvs_a), null);
                        recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41KvStoreArgs, "slot_base"), .slot_base);
                        if (use_attn_pre_graph) try self.endAndReplayGraphSeg(rc);
                    }

                    // Compressed Indexer (sparse) or SWA-512 ring indices (SWA).
                    const dfly_dl = self.dflySlotForTargetLayer(li);
                    const idx_slice = if (dfly_dl) |dl| rc.dfly_target_topk[dl] else rc.indices_i32;
                    if (is_sp) {
                        try self.runCompressedIndexer(rc, li, idx_slice, m, pos_base, k_len, save_tail);
                        if (dfly_dl) |dl| {
                            self.last_target_k_len[dl] = k_len;
                            self.last_target_idx_stride[dl] = @min(k_len, self.cfg.candidate_topk);
                        }
                    }

                    // Absorbed Q, Sparse/SWA MLA attention with learnable sink, absorbed V + sigmoid gate.
                    // SWA uses zero-upload causal ring addressing on GPU (pad0=ring_cap, ring_start=pos_base).
                    const mla_a = hy_abi.Hix2Hy41MlaArgs{
                        .q_abs_va = rc.q_abs.va,
                        .q_nope_va = rc.q_nope.va,
                        .q_rope_va = rc.q_rope.va,
                        .kv_cache_va = rc.kv_va[li],
                        .kv_b_va = lv.kv_b_proj,
                        .indices_i32_va = if (is_sp) idx_slice.va else 0,
                        .sink_f32_va = lv.learnable_sink_f32,
                        .gate_va = rc.attn_gate.va,
                        .out_va = rc.attn_read.va,
                        .kv_scale_va = rc.kv_scale_va[li],
                        .m_tokens = m,
                        .n_heads = local_h,
                        .k_len = k_len,
                        .kv_lora = self.cfg.kv_lora_rank,
                        .qk_nope = self.cfg.qk_nope_head_dim,
                        .qk_rope = self.cfg.qk_rope_head_dim,
                        .v_dim = self.cfg.v_head_dim,
                        .scale = attn_scale,
                        .is_ring = @intFromBool(!is_sp),
                        .ring_start = if (is_sp) 0 else pos_base,
                        .kv_is_int8 = @intFromBool(self.kv_i8),
                        .pad0 = if (is_sp) 0 else rc.kv_ring_cap[li],
                    };
                    if (m >= 16) {
                        try self.device.submitKernel(rc.q, rc.kernels.mla.absorb_q_bm64n64, .{ (self.cfg.kv_lora_rank + 63) / 64, (m + 63) / 64, local_h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
                    } else {
                        const kv_splits: u32 = (self.cfg.kv_lora_rank + 127) / 128;
                        try self.device.submitKernel(rc.q, rc.kernels.mla.absorb_q, .{ local_h * kv_splits, (m + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
                    }
                    try self.submitMlaSparseAttn(rc, mla_a);
                    var pg_a = mla_a;
                    pg_a.q_abs_va = rc.attn_read.va;
                    pg_a.out_va = rc.attn_out.va;
                    if (m >= 16) {
                        try self.device.submitKernel(rc.q, rc.kernels.mla.proj_gate_bm64n64, .{ (self.cfg.v_head_dim + 63) / 64, (m + 63) / 64, local_h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pg_a), null);
                    } else {
                        try self.device.submitKernel(rc.q, rc.kernels.mla.proj_gate, .{ (self.cfg.v_head_dim + 3) / 4, m * local_h, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pg_a), null);
                    }

                    // o_proj (row-partial across TP heads).
                    if (lv.is_fp8_attn) {
                        try self.launchFp8Gemv(rc, lv.o_proj, lv.o_proj_scale, rc.attn_out.va, rc.proj_out.va, m, H, local_h * self.cfg.v_head_dim);
                    } else {
                        try self.launchBf16Gemv(rc, rc.attn_out.va, lv.o_proj, 0, rc.proj_out.va, m, H, local_h * self.cfg.v_head_dim, 0, 0, 0);
                    }
                    if (use_attn_graph) try self.endAndReplayGraphSeg(rc);
                }
            }
            try self.allReduceF16(getProjOutVa, m_usize * H);

            if (steer_active) {
                for (self.ranks, 0..) |*rc, ri| {
                    try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .attn_out_pre_residual, li, m, rc.proj_out.va, true);
                    if (self.steer.?.plan.hook_point == .hc_fold_pre_engram) {
                        try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .hc_fold_pre_engram, li, m, rc.proj_out.va, true);
                    }
                }
            }

            for (self.ranks) |*rc| {
                const lv = &rc.weights.layers[li];
                const use_mlp_graph = !steer_active and (m <= 8);
                const mlp_key = Hy41SegKey{ .m = m, .seg = @intCast(li * 3 + 1), .aux = rc.streams_parity, .is_full_ctx = 0 };
                const mlp_hit = if (use_mlp_graph) try self.beginGraphSeg(rc, mlp_key, 0) else false;
                if (!mlp_hit) {
                    errdefer self.abortGraphSeg(rc);
                    try self.launchRmsNorm(rc, rc.proj_out.va, lv.post_proj_norm, rc.proj_norm.va, m, H, self.cfg.rms_norm_eps);
                    const pa = hy_abi.Hix2Hy41IhcArgs{
                        .streams_va = rc.streams.va,
                        .out_va = rc.proj_norm.va,
                        .post_f32_va = rc.post_w.va,
                        .m_tokens = m,
                        .hidden = H,
                        .hc_mult = self.cfg.hc_mult,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.ihc.post_add, .{ ihcPostAddGridX(H, pa.out_va, pa.streams_va), m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pa), null);

                    // --- MLP sublayer ---
                    const ihc_m = hy_abi.Hix2Hy41IhcArgs{
                        .streams_va = rc.streams.va,
                        .fn_f32_va = lv.hc_mlp_fn,
                        .base_f32_va = lv.hc_mlp_base,
                        .scale_f32_va = lv.hc_mlp_scale,
                        .out_va = rc.h.va,
                        .post_f32_va = rc.post_w.va,
                        .m_tokens = m,
                        .hidden = H,
                        .hc_mult = self.cfg.hc_mult,
                        .rms_eps = self.cfg.rms_norm_eps,
                        .hc_eps = self.cfg.hc_eps,
                        .hc_magnitude = self.cfg.hc_magnitude,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.ihc.pre_mix, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ihc_m), null);
                    try self.launchRmsNorm(rc, rc.h.va, lv.post_attn_ln, rc.h_norm.va, m, H, self.cfg.rms_norm_eps);

                    if (self.cfg.layer_mlp[li] == .dense) {
                        const di = rc.weights.plan.local_dense_inter;
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.dense_gate, 0, rc.dense_g.va, m, di, H, 0, 0, 0);
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.dense_up, 0, rc.dense_u.va, m, di, H, 0, 0, 0);
                        const sw_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dense_g.va, .w_va = rc.dense_u.va, .out_va = rc.dense_act.va, .m_tokens = m, .n_out = di };
                        try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (di + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_a), null);
                        try self.launchBf16Gemv(rc, rc.dense_act.va, lv.dense_down, 0, rc.proj_out.va, m, H, di, 0, 0, 0);
                    } else {
                        const rdim = self.cfg.routed_expert_hidden_size;
                        const mid = self.cfg.moe_intermediate_size;
                        const tk = self.cfg.num_experts_per_tok;
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.routed_down_proj, 0, rc.moe_lat.va, m, rdim, H, 0, 0, 0);
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.router_w, 0, rc.router_logits_f32.va, m, self.cfg.n_routed_experts, H, 0, 0, 1);
                        const r_a = hy_abi.Hix2Hy41MoeRouterArgs{
                            .x_va = rc.router_logits_f32.va,
                            .w_bf16_va = 0,
                            .bias_f32_va = lv.router_bias_f32,
                            .out_idx_va = rc.topk_idx.va,
                            .out_w_va = rc.topk_w.va,
                            .m_tokens = m,
                            .n_experts = self.cfg.n_routed_experts,
                            .hidden = H,
                            .top_k = tk,
                            .scaling_factor = self.cfg.routed_scaling_factor,
                            .norm_topk = @intFromBool(self.cfg.norm_topk_prob),
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.i4.moe_router_topk16, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_a), null);
                        const e_cnt = rc.weights.plan.local_expert_count;
                        if (m >= 64 and e_cnt <= 512) {
                            const grp_a = hy_abi.Hix2Hy41I4G128Args{
                                .out_va = rc.moe_group_meta.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .m_tokens = m,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_group_local, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&grp_a), null);
                            const qx_a = hy_abi.Hix2Hy41I4G128Args{
                                .x_va = rc.moe_lat.va,
                                .out_va = rc.moe_xq.va,
                                .m_tokens = m,
                                .k_in = rdim,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.i4_quant_x_g128, .{ (((rdim + 127) / 128) + 7) / 8, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qx_a), null);
                            const gu_a = hy_abi.Hix2Hy41I4G128Args{
                                .w_packed_va = lv.mlp_gate_up_packed,
                                .w_scale_bf16_va = lv.mlp_gate_up_scale,
                                .x_va = rc.moe_xq.va,
                                .out_va = rc.moe_guq.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.moe_group_meta.va,
                                .m_tokens = m,
                                .n_out = mid,
                                .k_in = rdim,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_gate_up_sdot4, .{ (mid + 63) / 64, e_cnt, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gu_a), null);
                            const dn_a = hy_abi.Hix2Hy41I4G128Args{
                                .w_packed_va = lv.mlp_down_packed,
                                .w_scale_bf16_va = lv.mlp_down_scale,
                                .x_va = rc.moe_guq.va,
                                .out_va = rc.moe_down_slot_f32.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.moe_group_meta.va,
                                .m_tokens = m,
                                .n_out = rdim,
                                .k_in = mid,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_down_sdot4, .{ (rdim + 63) / 64, e_cnt, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dn_a), null);
                            const rd_a = hy_abi.Hix2Hy41I4G128Args{
                                .x_va = rc.moe_down_slot_f32.va,
                                .out_va = rc.moe_down_f32.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.topk_w.va,
                                .m_tokens = m,
                                .n_out = rdim,
                                .k_in = mid,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_down_reduce, .{ (rdim + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rd_a), null);
                        } else {
                            const gu_a = hy_abi.Hix2Hy41I4G128Args{
                                .w_packed_va = lv.mlp_gate_up_packed,
                                .w_scale_bf16_va = lv.mlp_gate_up_scale,
                                .x_va = rc.moe_lat.va,
                                .out_va = rc.moe_gu.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.topk_w.va,
                                .m_tokens = m,
                                .n_out = mid,
                                .k_in = rdim,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_gate_up_swiglu, .{ (mid + 3) / 4, m * tk, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gu_a), null);
                            const dn_a = hy_abi.Hix2Hy41I4G128Args{
                                .w_packed_va = lv.mlp_down_packed,
                                .w_scale_bf16_va = lv.mlp_down_scale,
                                .x_va = rc.moe_gu.va,
                                .out_va = rc.moe_down_f32.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.topk_w.va,
                                .m_tokens = m,
                                .n_out = rdim,
                                .k_in = mid,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_down_accum, .{ (rdim + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dn_a), null);
                        }
                        // Linearity: sum_r(W_up * moe_down_r + sh_out_r) == W_up * sum_r(moe_down_r) + sum_r(sh_out_r).
                        // Eliminates all 41 allReduceF32(moe_down_f32) collectives and merges tail_seg into mlp_seg.
                        try self.launchBf16Gemv(rc, rc.moe_down_f32.va, lv.routed_up_proj, 0, rc.moe_out.va, m, H, self.cfg.routed_expert_hidden_size, 0, 0, 8);
                        const shi = rc.weights.plan.local_shared_inter;
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.shared_gate, 0, rc.sh_g.va, m, shi, H, 0, 0, 0);
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.shared_up, 0, rc.sh_u.va, m, shi, H, 0, 0, 0);
                        const ssw = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.sh_g.va, .w_va = rc.sh_u.va, .out_va = rc.sh_act.va, .m_tokens = m, .n_out = shi };
                        try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (shi + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ssw), null);
                        try self.launchBf16Gemv(rc, rc.sh_act.va, lv.shared_down, 0, rc.sh_out.va, m, H, shi, 0, 0, 0);
                        const add_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.moe_out.va, .w_va = rc.sh_out.va, .out_va = rc.proj_out.va, .m_tokens = m, .n_out = H };
                        try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (H + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&add_a), null);
                    }
                    if (use_mlp_graph) try self.endAndReplayGraphSeg(rc);
                }
            }

            try self.allReduceF16(getProjOutVa, m_usize * H);

            for (self.ranks, 0..) |*rc, ri| {
                if (steer_active) {
                    try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .ffn_out_pre_residual, li, m, rc.proj_out.va, true);
                }
                const lv = &rc.weights.layers[li];
                try self.launchRmsNorm(rc, rc.proj_out.va, lv.post_mlp_norm, rc.proj_norm.va, m, H, self.cfg.rms_norm_eps);
                const pm = hy_abi.Hix2Hy41IhcArgs{
                    .streams_va = rc.streams.va,
                    .out_va = rc.proj_norm.va,
                    .post_f32_va = rc.post_w.va,
                    .m_tokens = m,
                    .hidden = H,
                    .hc_mult = self.cfg.hc_mult,
                };
                try self.device.submitKernel(rc.q, rc.kernels.ihc.post_add, .{ ihcPostAddGridX(H, pm.out_va, pm.streams_va), m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pm), null);
                if (steer_active) {
                    try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .residual_stream_post_layer, li, m, rc.streams.va, false);
                    try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .hc_fold_pre_engram, li, m, rc.streams.va, false);
                }
            }
        }

        // 4. Final hc_head collapse -> prenorm_h (also DFly2.1 fuse012 tap) -> model.norm -> TP lm_head -> argmax.
        const n_out_rows: u32 = @intCast(out_argmax.len);
        for (self.ranks) |*rc| {
            const use_head_graph = !steer_active and (m <= 8);
            const head_key = Hy41SegKey{
                .m = m,
                .seg = @intCast(hy_cfg.MAX_LAYERS * 3),
                .aux = (@as(u8, @intFromBool(save_prenorm_last)) << 5) | (@as(u8, rc.streams_parity) << 4) | @as(u8, @intCast(@min(n_out_rows, 15))),
                .is_full_ctx = 0,
            };
            const head_hit = if (use_head_graph) try self.beginGraphSeg(rc, head_key, 0) else false;
            if (!head_hit) {
                errdefer self.abortGraphSeg(rc);
                const tap_va = if (save_prenorm_last) rc.last_prenorm_h.va else rc.prenorm_h.va;
                const hc_a = hy_abi.Hix2Hy41IhcArgs{
                    .streams_va = rc.streams.va,
                    .fn_f32_va = rc.weights.hc_head_fn_va,
                    .base_f32_va = rc.weights.hc_head_base_va,
                    .scale_f32_va = rc.weights.hc_head_scale_va,
                    .out_va = tap_va,
                    .m_tokens = m,
                    .hidden = H,
                    .hc_mult = self.cfg.hc_mult,
                    .rms_eps = self.cfg.rms_norm_eps,
                    .hc_eps = self.cfg.hc_eps,
                    .hc_magnitude = self.cfg.hc_magnitude,
                };
                try self.device.submitKernel(rc.q, rc.kernels.ihc.head_collapse, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&hc_a), null);
                try self.launchRmsNorm(rc, tap_va, rc.weights.final_norm_va, rc.h_norm.va, m, H, self.cfg.rms_norm_eps);
                const lm_in_va = if (n_out_rows == 1) rc.h_norm.va + @as(u64, m - 1) * H * 2 else rc.h_norm.va;
                const lv_count = rc.weights.plan.local_vocab_count;
                const lv_start = rc.weights.plan.local_vocab_start;
                try self.launchBf16Gemv(rc, lm_in_va, rc.weights.lm_head_va, 0, rc.logits_f32.va, n_out_rows, lv_count, H, 0, lv_count, 1);
                const am_a = hy_abi.Hix2Hy41ArgmaxArgs{
                    .logits_va = rc.logits_f32.va,
                    .out_val_va = rc.argmax_v.va,
                    .out_idx_va = rc.argmax_i.va,
                    .m_tokens = n_out_rows,
                    .n_vocab = lv_count,
                    .row_offset = lv_start,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dense.argmax_f32, .{ n_out_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_a), null);
                if (use_head_graph) try self.endAndReplayGraphSeg(rc);
            }
        }
        try self.syncAll();

        var best_vs: [hy_dfly.MAX_BLOCK_SIZE]f32 = @splat(-std.math.inf(f32));
        var best_is: [hy_dfly.MAX_BLOCK_SIZE]u32 = @splat(0);
        var host_vs: [hy_dfly.MAX_BLOCK_SIZE]f32 = @splat(-std.math.inf(f32));
        var host_is: [hy_dfly.MAX_BLOCK_SIZE]u32 = @splat(0xffffffff);
        const use_stack = (n_out_rows <= hy_dfly.MAX_BLOCK_SIZE);
        if (!use_stack) return error.InvalidArgmaxOutputLen;
        for (self.ranks) |*rc| {
            try self.device.copyD2H(std.mem.sliceAsBytes(host_vs[0..n_out_rows]), rc.scratch_arena.buf, rc.argmax_v.offset);
            try self.device.copyD2H(std.mem.sliceAsBytes(host_is[0..n_out_rows]), rc.scratch_arena.buf, rc.argmax_i.offset);
            for (0..n_out_rows) |r| {
                const rv = host_vs[r];
                const ri = host_is[r];
                if (!std.math.isNan(rv) and ri != 0xffffffff and (rv > best_vs[r] or (rv == best_vs[r] and ri < best_is[r]))) {
                    best_vs[r] = rv;
                    best_is[r] = ri;
                }
            }
        }
        for (0..n_out_rows) |r| {
            if (!std.math.isFinite(best_vs[r])) return error.NonFiniteLogits;
            out_argmax[r] = best_is[r];
        }
        self.last_target_row = m - 1;
        self.updateKfdEvictedDelta();
    }

    /// DFly2.1 5-layer KV-Share + Index-Share speculative draft step (`sample_from_anchor=true`, 0 extra KV).
    /// When `dfly_state` is provided and confidence-head weights are loaded/enabled, evaluates the
    /// confidence head per slot and stops before emitting low-confidence draft tokens.
    /// Returns number of drafted tokens written into `out_draft` (`<= 7`).
    pub fn draftDfly21(
        self: *Hy41Runtime,
        anchor_tok: u32,
        anchor_pos: u32,
        accepted_slot: u32,
        dfly_state: ?*const hy_dfly.Dfly21State,
        out_draft: []u32,
    ) !usize {
        if (!self.hasDfly21()) return 0;
        const max_spec = @min(out_draft.len, self.cfg.dfly.specTokensPerStep());
        if (anchor_pos >= self.max_seq_len) return 0;
        const n_spec: u32 = @intCast(@min(max_spec, self.max_seq_len - anchor_pos));
        if (n_spec == 0) return 0;
        const target_row = selectDflyTargetRow(accepted_slot, self.last_target_row);
        const use_conf = isDflyConfidenceGatingActive(
            self.cfg.dfly.enable_confidence_head,
            self.ranks[0].weights.dfly.conf_w,
            dfly_state,
        );

        const H: u32 = self.cfg.hidden_size;
        const V: u32 = self.cfg.vocab_size;
        const qk_dim = self.cfg.qkHeadDim();
        const kv_stride = self.cfg.kvCacheDim();
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(qk_dim)));
        const n_spec_usize: usize = n_spec;

        var block_ids: [hy_dfly.MAX_SPEC_TOKENS]u32 = @splat(self.cfg.dfly.mask_token_id);
        block_ids[0] = anchor_tok;
        for (0..n_spec_usize) |mi| {
            const p: i32 = @intCast(anchor_pos + @as(u32, @intCast(mi)));
            self.pos3d_host[0 * n_spec_usize + mi] = p;
            self.pos3d_host[1 * n_spec_usize + mi] = p;
            self.pos3d_host[2 * n_spec_usize + mi] = p;
        }

        // 1. Embed [anchor, mask, ...] with hc_mult=1 + TP all-reduce, then fuse012 into slots 0..2.
        for (self.ranks) |*rc| {
            try self.device.copyH2D(rc.scratch_arena.buf, rc.tok_ids.offset, std.mem.sliceAsBytes(block_ids[0..n_spec_usize]));
            try self.device.copyH2D(rc.scratch_arena.buf, rc.pos3d.offset, std.mem.sliceAsBytes(self.pos3d_host[0 .. 3 * n_spec_usize]));
            const ea = hy_abi.Hix2Hy41DenseArgs{
                .w_va = rc.weights.embed_tokens_va,
                .out_va = rc.dfly_blocks.va,
                .aux_va = rc.tok_ids.va,
                .m_tokens = n_spec,
                .n_out = rc.weights.plan.local_vocab_count,
                .k_in = H,
                .out_row_offset = rc.weights.plan.local_vocab_start,
                .aux_u32 = 1,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dense.embed_gather_bf16, .{ (H + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ea), null);
        }
        try self.allReduceF16(getDflyBlocksVa, n_spec_usize * H);

        for (self.ranks) |*rc| {
            const df = &rc.weights.dfly;
            const pre_va = rc.last_prenorm_h.va + @as(u64, target_row) * H * 2;
            try self.launchRmsNorm(rc, rc.dfly_blocks.va, df.enorm, rc.dfly_eh_in.va, 1, H, self.cfg.dfly.rms_norm_eps);
            try self.launchRmsNorm(rc, pre_va, df.hnorm, rc.dfly_eh_in.va + @as(u64, H) * 2, 1, H, self.cfg.dfly.rms_norm_eps);
            try self.launchBf16Gemv(rc, rc.dfly_eh_in.va, df.eh_proj, 0, rc.dfly_fused.va, 1, H, 2 * H, 0, 0, 0);
            const fa = hy_abi.Hix2Hy41DflyFuseArgs{
                .blocks_va = rc.dfly_blocks.va,
                .fused_va = rc.dfly_fused.va,
                .gate0_va = df.gate0,
                .gate1_va = df.gate1,
                .gate2_va = df.gate2,
                .batch_size = 1,
                .block_size = n_spec,
                .hidden = H,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dfly.fuse012, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fa), null);
        }

        // 2. Five dense FP8 layers aliasing target sparse KV + top-k indices (0 extra KV!).
        for (0..self.cfg.dfly.num_hidden_layers) |dl| {
            const tl: usize = self.cfg.dfly.target_kv_layers[dl];
            const tgt_klen: u32 = self.last_target_k_len[dl];
            const k_len_dfly: u32 = @min(tgt_klen + n_spec, @as(u32, @intCast(self.cfg.dfly.keyListCapacity())));
            const n_ctx: usize = @min(@as(usize, tgt_klen), @as(usize, self.cfg.dfly.target_index_topk));

            // Snapshot rank-0 target top-k row (replicated across ranks) and append causal draft positions.
            if (n_ctx > 0) {
                const r0 = &self.ranks[0];
                try self.device.submitBarrier(r0.q, &.{}, &r0.sig);
                try self.device.waitSignal(r0.q, &r0.sig, 60 * 1_000_000_000);
                const stride_i32: usize = if (self.last_target_idx_stride[dl] > 0) self.last_target_idx_stride[dl] else self.cfg.candidate_topk;
                const row_off: usize = r0.dfly_target_topk[dl].offset + @as(usize, target_row) * stride_i32 * 4;
                try self.device.copyD2H(std.mem.sliceAsBytes(self.dfly_topk_row_host[0..n_ctx]), r0.scratch_arena.buf, row_off);
            }
            for (0..n_spec_usize) |s| {
                const dst = self.dfly_idx_host[s * k_len_dfly .. (s + 1) * k_len_dfly];
                var w: usize = 0;
                for (0..n_ctx) |ci| {
                    if (w >= k_len_dfly) break;
                    dst[w] = self.dfly_topk_row_host[ci];
                    w += 1;
                }
                for (0..s + 1) |b| {
                    if (w >= k_len_dfly) break;
                    dst[w] = @intCast(anchor_pos + @as(u32, @intCast(b)));
                    w += 1;
                }
                while (w < k_len_dfly) : (w += 1) dst[w] = -1;
            }

            for (self.ranks) |*rc| {
                const dv = &rc.weights.dfly.layers[dl];
                const local_h: u32 = rc.weights.plan.local_dfly_heads;
                try self.device.copyH2D(rc.scratch_arena.buf, rc.dfly_indices_i32[dl].offset, std.mem.sliceAsBytes(self.dfly_idx_host[0 .. n_spec_usize * k_len_dfly]));

                try self.launchRmsNorm(rc, rc.dfly_blocks.va, dv.input_ln, rc.h_norm.va, n_spec, H, self.cfg.dfly.rms_norm_eps);
                try self.launchBf16Gemv(rc, rc.h_norm.va, dv.q_a_proj, 0, rc.q_lora.va, n_spec, self.cfg.q_lora_rank, H, 0, 0, 0);
                try self.launchRmsNorm(rc, rc.q_lora.va, dv.q_a_ln, rc.q_lora_norm.va, n_spec, self.cfg.q_lora_rank, self.cfg.dfly.rms_norm_eps);
                try self.launchFp8Gemv(rc, dv.q_b_proj, dv.q_b_scale, rc.q_lora_norm.va, rc.q_full.va, n_spec, local_h * qk_dim, self.cfg.q_lora_rank);
                try self.launchFp8Gemv(rc, dv.linear_gate, dv.linear_gate_scale, rc.h_norm.va, rc.attn_gate.va, n_spec, local_h * self.cfg.v_head_dim, H);
                try self.launchBf16Gemv(rc, rc.h_norm.va, dv.kv_a_proj, 0, rc.kv_a_raw.va, n_spec, kv_stride, H, 0, 0, 0);

                const sp_kv = hy_abi.Hix2Hy41DenseArgs{
                    .x_va = rc.kv_a_raw.va,
                    .out_va = rc.kv_lat.va,
                    .aux_va = rc.k_rope.va,
                    .m_tokens = n_spec,
                    .n_out = self.cfg.kv_lora_rank,
                    .k_in = self.cfg.qk_rope_head_dim,
                    .aux_u32 = 1,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dense.split_pair_f16, .{ (kv_stride + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_kv), null);
                try self.launchRmsNorm(rc, rc.kv_lat.va, dv.kv_a_ln, rc.kv_lat.va, n_spec, self.cfg.kv_lora_rank, self.cfg.dfly.rms_norm_eps);

                const mq = hy_abi.Hix2Hy41MropeArgs{
                    .x_va = rc.q_full.va,
                    .pos3d_i32_va = rc.pos3d.va,
                    .inv_freq_f32_va = rc.inv_freq_sparse.va,
                    .m_tokens = n_spec,
                    .n_heads = local_h,
                    .head_dim = qk_dim,
                    .rope_dim = self.cfg.qk_rope_head_dim,
                    .sec_h = self.cfg.mrope_section[1],
                    .sec_w = self.cfg.mrope_section[2],
                };
                try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ n_spec * local_h, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mq), null);
                const mk = hy_abi.Hix2Hy41MropeArgs{
                    .x_va = rc.k_rope.va,
                    .pos3d_i32_va = rc.pos3d.va,
                    .inv_freq_f32_va = rc.inv_freq_sparse.va,
                    .m_tokens = n_spec,
                    .n_heads = 1,
                    .head_dim = self.cfg.qk_rope_head_dim,
                    .rope_dim = self.cfg.qk_rope_head_dim,
                    .sec_h = self.cfg.mrope_section[1],
                    .sec_w = self.cfg.mrope_section[2],
                };
                try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ n_spec, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mk), null);

                const sp_q = hy_abi.Hix2Hy41DenseArgs{
                    .x_va = rc.q_full.va,
                    .out_va = rc.q_nope.va,
                    .aux_va = rc.q_rope.va,
                    .m_tokens = n_spec,
                    .n_out = self.cfg.qk_nope_head_dim,
                    .k_in = self.cfg.qk_rope_head_dim,
                    .aux_u32 = local_h,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dense.split_pair_f16, .{ (qk_dim + 255) / 256, n_spec * local_h, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_q), null);

                // Write temporary draft KV into uncommitted slots [anchor_pos .. anchor_pos + n_spec) of target sparse layer.
                const kvs_a = hy_abi.Hix2Hy41KvStoreArgs{
                    .kv_in_va = rc.kv_lat.va,
                    .k_rope_va = rc.k_rope.va,
                    .cache_va = rc.kv_va[tl],
                    .scale_va = rc.kv_scale_va[tl],
                    .m_tokens = n_spec,
                    .slot_base = anchor_pos,
                    .kv_lora = self.cfg.kv_lora_rank,
                    .qk_rope = self.cfg.qk_rope_head_dim,
                    .ring_cap = 0,
                    .is_int8 = @intFromBool(self.kv_i8),
                };
                try self.device.submitKernel(rc.q, rc.kernels.dense.kv_store, .{ n_spec, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kvs_a), null);

                const mla_a = hy_abi.Hix2Hy41MlaArgs{
                    .q_abs_va = rc.q_abs.va,
                    .q_nope_va = rc.q_nope.va,
                    .q_rope_va = rc.q_rope.va,
                    .kv_cache_va = rc.kv_va[tl],
                    .kv_b_va = dv.kv_b_proj,
                    .indices_i32_va = rc.dfly_indices_i32[dl].va,
                    .sink_f32_va = dv.learnable_sink_f32,
                    .gate_va = rc.attn_gate.va,
                    .out_va = rc.attn_read.va,
                    .kv_scale_va = rc.kv_scale_va[tl],
                    .m_tokens = n_spec,
                    .n_heads = local_h,
                    .k_len = k_len_dfly,
                    .kv_lora = self.cfg.kv_lora_rank,
                    .qk_nope = self.cfg.qk_nope_head_dim,
                    .qk_rope = self.cfg.qk_rope_head_dim,
                    .v_dim = self.cfg.v_head_dim,
                    .scale = attn_scale,
                    .is_ring = 0,
                    .kv_is_int8 = @intFromBool(self.kv_i8),
                };
                const kv_splits: u32 = (self.cfg.kv_lora_rank + 127) / 128;
                try self.device.submitKernel(rc.q, rc.kernels.mla.absorb_q, .{ local_h * kv_splits, (n_spec + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
                try self.submitMlaSparseAttn(rc, mla_a);
                var pg_a = mla_a;
                pg_a.q_abs_va = rc.attn_read.va;
                pg_a.out_va = rc.attn_out.va;
                try self.device.submitKernel(rc.q, rc.kernels.mla.proj_gate, .{ (self.cfg.v_head_dim + 3) / 4, n_spec * local_h, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pg_a), null);
                try self.launchFp8Gemv(rc, dv.o_proj, dv.o_proj_scale, rc.attn_out.va, rc.proj_out.va, n_spec, H, local_h * self.cfg.v_head_dim);
            }
            try self.allReduceF16(getProjOutVa, n_spec_usize * H);

            for (self.ranks) |*rc| {
                const dv = &rc.weights.dfly.layers[dl];
                try self.launchRmsNorm(rc, rc.proj_out.va, dv.post_proj_norm, rc.proj_norm.va, n_spec, H, self.cfg.dfly.rms_norm_eps);
                const add_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dfly_blocks.va, .w_va = rc.proj_norm.va, .out_va = rc.dfly_blocks.va, .m_tokens = n_spec, .n_out = H };
                try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (H + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&add_a), null);

                try self.launchRmsNorm(rc, rc.dfly_blocks.va, dv.post_attn_ln, rc.h_norm.va, n_spec, H, self.cfg.dfly.rms_norm_eps);
                const di = rc.weights.plan.local_dfly_inter;
                try self.launchFp8Gemv(rc, dv.mlp_gate, dv.mlp_gate_scale, rc.h_norm.va, rc.dfly_mlp_g.va, n_spec, di, H);
                try self.launchFp8Gemv(rc, dv.mlp_up, dv.mlp_up_scale, rc.h_norm.va, rc.dfly_mlp_u.va, n_spec, di, H);
                const sw_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dfly_mlp_g.va, .w_va = rc.dfly_mlp_u.va, .out_va = rc.dfly_mlp_act.va, .m_tokens = n_spec, .n_out = di };
                try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (di + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_a), null);
                try self.launchFp8Gemv(rc, dv.mlp_down, dv.mlp_down_scale, rc.dfly_mlp_act.va, rc.proj_out.va, n_spec, H, di);
            }
            try self.allReduceF16(getProjOutVa, n_spec_usize * H);

            for (self.ranks) |*rc| {
                const add_m = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dfly_blocks.va, .w_va = rc.proj_out.va, .out_va = rc.dfly_blocks.va, .m_tokens = n_spec, .n_out = H };
                try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (H + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&add_m), null);
            }
        }

        // 3. Final norm + batched FP8 private lm_head across all draft slots (out_stride = full vocab).
        for (self.ranks) |*rc| {
            const df = &rc.weights.dfly;
            try self.launchRmsNorm(rc, rc.dfly_blocks.va, df.final_norm, rc.dfly_blocks.va, n_spec, H, self.cfg.dfly.rms_norm_eps);
            const lh_a = hy_dfly.makeDflyLmHeadArgs(
                df.lm_head_fp8,
                df.lm_head_scale,
                rc.dfly_blocks.va,
                rc.logits_f32.va,
                n_spec,
                rc.weights.plan.local_vocab_count,
                H,
                rc.weights.plan.local_vocab_start,
                V,
                true,
                false,
            );
            if (n_spec >= 2) {
                try self.device.submitKernel(rc.q, rc.kernels.fp8.gemm, .{ (rc.weights.plan.local_vocab_count + 3) / 4, (n_spec + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&lh_a), null);
            } else {
                try self.device.submitKernel(rc.q, rc.kernels.fp8.lmhead, .{ (rc.weights.plan.local_vocab_count + 7) / 8, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&lh_a), null);
            }
        }

        // 4. Sequential INT4 logit_correction + slot_scale[s] + global TP argmax for slots 0..n_spec-1.
        var previous: u32 = anchor_tok;
        const lc_inter = self.cfg.dfly.logit_correction_intermediate_size;
        const lc_rank = self.cfg.dfly.logit_correction_rank;
        for (0..n_spec_usize) |s| {
            const prev_arr: [1]u32 = .{previous};
            for (self.ranks) |*rc| {
                try self.device.copyH2D(rc.scratch_arena.buf, rc.dfly_prev_tok.offset, std.mem.sliceAsBytes(&prev_arr));
                const ea = hy_abi.Hix2Hy41DenseArgs{
                    .w_va = rc.weights.embed_tokens_va,
                    .out_va = rc.dfly_prev_emb.va,
                    .aux_va = rc.dfly_prev_tok.va,
                    .m_tokens = 1,
                    .n_out = rc.weights.plan.local_vocab_count,
                    .k_in = H,
                    .out_row_offset = rc.weights.plan.local_vocab_start,
                    .aux_u32 = 1,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dense.embed_gather_bf16, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ea), null);
            }
            try self.allReduceF16(getDflyPrevEmbVa, H);

            for (self.ranks) |*rc| {
                const df = &rc.weights.dfly;
                const slot_h_va = rc.dfly_blocks.va + @as(u64, s) * H * 2;
                const slot_logits_va = rc.logits_f32.va + @as(u64, s) * V * 4;
                try self.launchRmsNorm(rc, slot_h_va, df.lc_hidden_norm, rc.dfly_lc_h.va, 1, H, self.cfg.dfly.rms_norm_eps);
                try self.launchRmsNorm(rc, rc.dfly_prev_emb.va, df.lc_embed_norm, rc.dfly_lc_e.va, 1, H, self.cfg.dfly.rms_norm_eps);
                const gu_a = hy_abi.Hix2Hy41DflyLcArgs{
                    .w_packed_va = df.lc_gate_up_packed,
                    .w_scale_bf16_va = df.lc_gate_up_scale,
                    .h_va = rc.dfly_lc_h.va,
                    .e_va = rc.dfly_lc_e.va,
                    .low_va = rc.dfly_lc_mid.va,
                    .batch_size = 1,
                    .in_dim = 2 * H,
                    .out_dim = lc_inter,
                    .rank = lc_rank,
                    .slot_id = @intCast(s),
                };
                try self.device.submitKernel(rc.q, rc.kernels.dfly.lc_swiglu_i4, .{ (lc_inter + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gu_a), null);
                const dn_a = hy_abi.Hix2Hy41I4G128Args{
                    .w_packed_va = df.lc_down_packed,
                    .w_scale_bf16_va = df.lc_down_scale,
                    .x_va = rc.dfly_lc_mid.va,
                    .out_va = rc.dfly_lc_low.va,
                    .m_tokens = 1,
                    .n_out = lc_rank,
                    .k_in = lc_inter,
                    .top_k = 1,
                };
                try self.device.submitKernel(rc.q, rc.kernels.i4.gemv, .{ (lc_rank + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dn_a), null);
                const lv_count = rc.weights.plan.local_vocab_count;
                const lv_start = rc.weights.plan.local_vocab_start;
                const out_a = hy_abi.Hix2Hy41DflyLcArgs{
                    .w_packed_va = df.lc_out_packed,
                    .w_scale_bf16_va = df.lc_out_scale,
                    .low_va = rc.dfly_lc_low.va,
                    .logits_va = slot_logits_va,
                    .slot_scale_va = df.lc_slot_scale,
                    .batch_size = 1,
                    .in_dim = lc_rank,
                    .out_dim = lv_count,
                    .rank = lc_rank,
                    .out_row_offset = lv_start,
                    .slot_id = @intCast(s),
                    .out_stride = V,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dfly.lc_add_logits_i4, .{ (lv_count + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&out_a), null);
                const am_a = hy_abi.Hix2Hy41ArgmaxArgs{
                    .logits_va = slot_logits_va + @as(u64, lv_start) * 4,
                    .out_val_va = rc.dfly_argmax_v.va,
                    .out_idx_va = rc.dfly_argmax_i.va,
                    .m_tokens = 1,
                    .n_vocab = lv_count,
                    .row_offset = lv_start,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dense.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_a), null);
            }
            if (use_conf) {
                const r0 = &self.ranks[0];
                const use_lc = self.cfg.dfly.confidence_head_with_lc;
                const conf_a = hy_abi.Hix2Hy41DflyFuseArgs{
                    .blocks_va = r0.dfly_blocks.va + @as(u64, s) * H * 2,
                    .fused_va = if (use_lc) r0.dfly_lc_low.va else 0,
                    .gate0_va = r0.weights.dfly.conf_w,
                    .out_va = r0.dfly_conf_logit.va,
                    .batch_size = 1,
                    .block_size = if (use_lc) lc_rank else 0,
                    .hidden = H,
                    .bias_f32 = r0.weights.dfly.conf_bias_f32,
                };
                try self.device.submitKernel(r0.q, r0.kernels.dfly.confidence, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&conf_a), null);
            }
            try self.syncAll();

            var best_v: f32 = -std.math.inf(f32);
            var best_i: u32 = 0;
            for (self.ranks) |*rc| {
                var rv: f32 = -std.math.inf(f32);
                var ri: u32 = 0xffffffff;
                try self.device.copyD2H(std.mem.asBytes(&rv), rc.scratch_arena.buf, rc.dfly_argmax_v.offset);
                try self.device.copyD2H(std.mem.asBytes(&ri), rc.scratch_arena.buf, rc.dfly_argmax_i.offset);
                if (!std.math.isNan(rv) and ri != 0xffffffff and (rv > best_v or (rv == best_v and ri < best_i))) {
                    best_v = rv;
                    best_i = ri;
                }
            }
            if (!std.math.isFinite(best_v)) return error.NonFiniteLogits;
            if (use_conf) {
                const r0 = &self.ranks[0];
                var conf_logit: f32 = std.math.nan(f32);
                try self.device.copyD2H(std.mem.asBytes(&conf_logit), r0.scratch_arena.buf, r0.dfly_conf_logit.offset);
                if (shouldStopDraftOnConfidence(dfly_state, conf_logit)) {
                    return s;
                }
            }
            out_draft[s] = best_i;
            previous = best_i;
        }
        return n_spec_usize;
    }
};
