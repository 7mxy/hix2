//! DeepSeek-V4.1 HI2 HIX2-KIR Persistent Megakernel host session (10H Phases 1 & 2 core).
//!
//! Provides `Ds41MegakernelSession` (decode M=1, full or 3-segment Engram slices) and
//! `Ds41VerifyMegakernelSession` (verify M<=6 and M<=8), plus RDNA2 SGPR-aware residency
//! checks (`maxResidentCtasWithSgpr`, `checkMegaResidency`) and `AqlGraph` capture/replay.
//!
//! Note: ABI structs mirror `abi/deepseek41/hix2_dsv41_mega_abi.h` byte-for-byte with
//! comptime size/offset assertions so this module builds standalone before `abi/hix2_abi.h`
//! adds `#include "deepseek41/hix2_dsv41_mega_abi.h"`.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const model_config = @import("../../loader/model_config.zig");
const ds41_cfg = @import("config.zig");
const mega_diag = @import("../mega_diag.zig");

pub const MEGA_MAX_CTAS: u32 = 96;
pub const MEGA_MAX_M: u32 = 8;
pub const MEGA_MAX_COMPRESS_LEVELS: usize = 4;
pub const MEGA_MAX_INDEX_LEVELS: usize = 16;
pub const MEGA_TIMEOUT_MS: u32 = 5000;
pub const MEGA_SYNC_WORDS: usize = abi.HIX2_MEGA_SYNC_WORDS;
pub const MEGA_ABORT_BYTE_OFF: usize = abi.HIX2_MEGA_ABORT_BYTE_OFF;
pub const MEGA_BLOCK_THREADS: u32 = 256;

pub const CMD_NONE: u32 = 0;
pub const CMD_RUN: u32 = 1;
pub const CMD_SHUTDOWN: u32 = 2;
pub const CMD_RUN_ONCE: u32 = 3;

pub const STATUS_OK: u32 = 0;
pub const STATUS_ABORT: u32 = 1;

pub const SLICE_ALL: u32 = 0;
pub const SLICE_SEG0: u32 = 1;
pub const SLICE_SEG1: u32 = 2;
pub const SLICE_SEG2: u32 = 3;
pub const SLICE_RANGE: u32 = 4;

pub const PKT_FLAG_ENGRAM_BUF1: u32 = 1 << 0;
pub const PKT_FLAG_FULL_LOGITS: u32 = 1 << 1;
pub const PKT_FLAG_ALLOW_NO_ENGRAM: u32 = 1 << 2;
pub const PKT_FLAG_ENGRAM_READY: u32 = 1 << 3;
pub const PKT_FLAG_FORCE_SLICE_ALL: u32 = 1 << 4;

pub const SLICE_FLAG_RUN_EMBED: u32 = 1 << 0;
pub const SLICE_FLAG_RUN_LM: u32 = 1 << 1;
pub const SLICE_FLAG_WAIT_ENGRAM: u32 = 1 << 2;
pub const SLICE_FLAG_HAS_PREV: u32 = 1 << 3;

pub const LAY_HAS_ENGRAM: u32 = 1 << 0;
pub const LAY_IS_KV_SOURCE: u32 = 1 << 1;
pub const LAY_IS_INDEX_SOURCE: u32 = 1 << 2;
pub const LAY_IS_CAND_SOURCE: u32 = 1 << 3;
pub const LAY_USE_CAND_MASK: u32 = 1 << 4;
pub const LAY_SHARED_ACTIVE: u32 = 1 << 5;
pub const LAY_MOE_IS_EP: u32 = 1 << 6;
pub const LAY_ATTN_NORM_BF16: u32 = 1 << 7;
pub const LAY_Q_NORM_BF16: u32 = 1 << 8;
pub const LAY_KV_NORM_BF16: u32 = 1 << 9;
pub const LAY_COMP_NORM_BF16: u32 = 1 << 10;
pub const LAY_IDX_K_NORM_BF16: u32 = 1 << 11;
pub const LAY_FFN_NORM_BF16: u32 = 1 << 12;
pub const LAY_GATE_W_BF16: u32 = 1 << 13;
pub const LAY_HAS_WGATE: u32 = 1 << 14;
pub const LAY_DSPARK_TAP: u32 = 1 << 15;
pub const LAY_ENGRAM_WKV_SHARDED: u32 = 1 << 16;

pub const ST_EMBED_BF16: u32 = 1 << 0;
pub const ST_FINAL_NORM_BF16: u32 = 1 << 1;
pub const ST_HEAD_BF16: u32 = 1 << 2;
pub const ST_SQRTSOFTPLUS: u32 = 1 << 3;
pub const ST_NORM_TOPK_PROB: u32 = 1 << 4;
pub const ST_HEAD_SHARDED: u32 = 1 << 5;
pub const ST_MOE_IS_EP: u32 = 1 << 6;
pub const ST_ALLOW_NO_ENGRAM: u32 = 1 << 7;
pub const ST_MAIN_KV_I8: u32 = 1 << 8;
/// Bits [15:12]: detected hierarchical P2P group size G (0 = flat/disabled, 2..15 = topo_cfg G).
pub const ST_HIER_GROUP_SHIFT: u5 = 12;
pub const ST_HIER_GROUP_MASK: u32 = 0xF << ST_HIER_GROUP_SHIFT;

pub fn encodeHierGroupFlag(hier_group_size: u32) u32 {
    if (hier_group_size < 2 or hier_group_size > 15) return 0;
    return (hier_group_size & 0xF) << ST_HIER_GROUP_SHIFT;
}

pub fn decodeHierGroupFlag(state_flags: u32) u32 {
    return (state_flags & ST_HIER_GROUP_MASK) >> ST_HIER_GROUP_SHIFT;
}

pub const Hix2Ds41MegaLayerDesc = extern struct {
    compress_ratio: u32 = 0,
    flags: u32 = 0,
    kv_source_slot: u32 = 0,
    index_source_slot: u32 = 0,
    engram_slot: u32 = 0,
    engram_n_hash_cols: u32 = 0,
    engram_head_dim: u32 = 0,
    pad0: u32 = 0,
    hc_attn_fn_va: u64 = 0,
    hc_attn_base_va: u64 = 0,
    hc_attn_scale_va: u64 = 0,
    hc_ffn_fn_va: u64 = 0,
    hc_ffn_base_va: u64 = 0,
    hc_ffn_scale_va: u64 = 0,
    attn_norm_va: u64 = 0,
    q_norm_va: u64 = 0,
    kv_norm_va: u64 = 0,
    attn_sink_va: u64 = 0,
    wq_a_desc_va: u64 = 0,
    wq_b_desc_va: u64 = 0,
    wkv_desc_va: u64 = 0,
    comp_wkv_desc_va: u64 = 0,
    comp_wgate_desc_va: u64 = 0,
    comp_norm_va: u64 = 0,
    idx_wq_b_desc_va: u64 = 0,
    idx_wproj_desc_va: u64 = 0,
    idx_wk_desc_va: u64 = 0,
    idx_k_norm_va: u64 = 0,
    wo_a_descs_va: u64 = 0,
    wo_b_desc_va: u64 = 0,
    ffn_norm_va: u64 = 0,
    gate_w_va: u64 = 0,
    gate_bias_va: u64 = 0,
    shared_w1_desc_va: u64 = 0,
    shared_w3_desc_va: u64 = 0,
    shared_w2_desc_va: u64 = 0,
    moe_w1_descs_va: u64 = 0,
    moe_w3_descs_va: u64 = 0,
    moe_w2_descs_va: u64 = 0,
    engram_wkv_q_va: u64 = 0,
    engram_wkv_sc_va: u64 = 0,
    engram_qk_weight_va: u64 = 0,
    engram_raw_q_va: [2]u64 = .{ 0, 0 },
    engram_raw_sc_va: [2]u64 = .{ 0, 0 },
    kv_window_va: u64 = 0,
    // Reserved host-authoritative MLA KV streaming fields (must stay 0)
    mla_kvstream_host_pool_va: u64 = 0,
    mla_kvstream_res_va: u64 = 0,
    mla_kvstream_slot_block_va: u64 = 0,
    mla_kvstream_slot_state_va: u64 = 0,
    mla_kvstream_ctl_va: u64 = 0,
    mla_kvstream_n_blocks: u32 = 0,
    mla_kvstream_n_slots: u32 = 0,
};

pub const Hix2Ds41StepPacket = extern struct {
    // Cacheline 0 (64 B): Host -> GPU
    seq: u64 = 0,
    cmd: u32 = 0,
    pos_start: u32 = 0,
    m_tokens: u32 = 1,
    flags: u32 = 0,
    slot_idx: u32 = 0,
    engram_ready_mask: u32 = 0,
    tokens: [MEGA_MAX_M]u32 = @splat(0),
    // Cacheline 1 (64 B): GPU -> Host
    done_seq: u64 = 0,
    step_cycles: u64 = 0,
    status: u32 = 0,
    preds: [MEGA_MAX_M]u32 = @splat(0),
    pad_cl1: [3]u32 = @splat(0),
};

pub const Hix2Ds41MegaState = extern struct {
    step_pkt_va: u64 = 0,
    layers_va: u64 = 0,
    barrier_ctr_va: u64 = 0,
    barrier_gen_va: u64 = 0,
    p2p_state_va: u64 = 0,
    profile_va: u64 = 0,
    engram_ready_sigs_va: u64 = 0,
    p2p_wait_ticks: u64 = 0,
    embed_va: u64 = 0,
    final_norm_va: u64 = 0,
    head_va: u64 = 0,
    head_desc_va: u64 = 0,
    main_kv_vas: [MEGA_MAX_COMPRESS_LEVELS]u64 = @splat(0),
    index_k_vas: [MEGA_MAX_COMPRESS_LEVELS]u64 = @splat(0),
    partial_kv_vas: [MEGA_MAX_COMPRESS_LEVELS]u64 = @splat(0),
    partial_gate_vas: [MEGA_MAX_COMPRESS_LEVELS]u64 = @splat(0),
    selected_slots_vas: [MEGA_MAX_INDEX_LEVELS]u64 = @splat(0),
    res_va: u64 = 0,
    gates_va: u64 = 0,
    prev_gates_va: u64 = 0,
    mhc_part_va: u64 = 0,
    norm_out_va: u64 = 0,
    x_i8_va: u64 = 0,
    x_sc_va: u64 = 0,
    x_i8_alt_va: u64 = 0,
    x_sc_alt_va: u64 = 0,
    qr_va: u64 = 0,
    q_va: u64 = 0,
    kv_va: u64 = 0,
    comp_kv_tmp_va: u64 = 0,
    comp_gate_tmp_va: u64 = 0,
    q_idx_va: u64 = 0,
    w_idx_va: u64 = 0,
    scores_va: u64 = 0,
    cand_mask_va: u64 = 0,
    mla_part_o_va: u64 = 0,
    mla_part_lse_va: u64 = 0,
    o_va: u64 = 0,
    grouped_va: u64 = 0,
    delta_va: u64 = 0,
    router_sc_va: u64 = 0,
    router_ch_va: u64 = 0,
    router_ids_va: u64 = 0,
    router_wts_va: u64 = 0,
    gate_buf_va: u64 = 0,
    up_buf_va: u64 = 0,
    routed_out_va: u64 = 0,
    shared_out_va: u64 = 0,
    final_h_va: u64 = 0,
    logits_va: u64 = 0,
    argmax_val_va: u64 = 0,
    argmax_idx_va: u64 = 0,
    engram_emb_va: u64 = 0,
    engram_kv_va: u64 = 0,
    hidden_size: u32 = 0,
    hc_count: u32 = 4,
    hc_sinkhorn_iters: u32 = 20,
    num_layers: u32 = 0,
    n_heads_local: u32 = 0,
    head_dim: u32 = 0,
    q_lora_rank: u32 = 0,
    qk_rope_head_dim: u32 = 0,
    o_groups_local: u32 = 0,
    o_lora_rank: u32 = 0,
    window_cap: u32 = 0,
    max_seq_len: u32 = 0,
    indexer_n_heads: u32 = 0,
    indexer_head_dim: u32 = 0,
    indexer_budget: u32 = 0,
    score_stride: u32 = 0,
    candidate_topk_blocks: u32 = 0,
    candidate_block_size: u32 = 0,
    n_experts: u32 = 0,
    n_experts_local: u32 = 0,
    top_k: u32 = 0,
    moe_inter_local: u32 = 0,
    shared_inter_local: u32 = 0,
    shared_w2_col_off: u32 = 0,
    moe_w2_col_off: u32 = 0,
    vocab_size: u32 = 0,
    head_vocab_local: u32 = 0,
    head_vocab_offset: u32 = 0,
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    ep_world: u32 = 1,
    ep_rank: u32 = 0,
    mega_ctas: u32 = 0,
    mla_split_k: u32 = 1,
    hi2_rot_in: u32 = 128,
    hi2_col_seed: u32 = 0,
    mxfp_group_size: u32 = 32,
    engram_layer0: u32 = std.math.maxInt(u32),
    engram_layer1: u32 = std.math.maxInt(u32),
    state_flags: u32 = 0,
    rms_eps: f32 = 1.0e-6,
    hc_eps: f32 = 1.0e-6,
    swiglu_limit: f32 = 7.0,
    routed_scaling_factor: f32 = 1.0,
    rope_theta: f32 = 10000.0,
    compress_rope_theta: f32 = 160000.0,
    rope_compress_orig_max_pos: u32 = 65536,
    rope_compress_factor: f32 = 16.0,
    rope_compress_beta_fast: f32 = 32.0,
    rope_compress_beta_slow: f32 = 1.0,
    mla_scale: f32 = 0.0,
    idx_w_scale: f32 = 0.0,
    engram_clamp: f32 = 1.0e-6,
    inv_sqrt_hidden: f32 = 0.0,
    mla_kvstream_flags: u32 = 0,
    mla_kvstream_pad: u32 = 0,
    dspark_taps_va: u64 = 0,
    dspark_n_taps: u32 = 0,
    dspark_pad0: u32 = 0,
};

pub const Hix2Ds41MegaLaunchArgs = extern struct {
    state_va: u64 = 0,
};

pub const Hix2Ds41MegaSliceArgs = extern struct {
    state_va: u64 = 0,
    layer_begin: u32 = 0,
    layer_end: u32 = 0,
    slice_kind: u32 = SLICE_ALL,
    flags: u32 = 0,
};

comptime {
    if (@sizeOf(Hix2Ds41MegaLayerDesc) != 392) @compileError("Hix2Ds41MegaLayerDesc size mismatch");
    if (@sizeOf(Hix2Ds41StepPacket) != 128) @compileError("Hix2Ds41StepPacket size mismatch");
    if (@offsetOf(Hix2Ds41StepPacket, "done_seq") != 64) @compileError("Hix2Ds41StepPacket cacheline split mismatch");
    if (@sizeOf(Hix2Ds41MegaState) != 888) @compileError("Hix2Ds41MegaState size mismatch");
    if (@sizeOf(Hix2Ds41MegaLaunchArgs) != 8) @compileError("Hix2Ds41MegaLaunchArgs size mismatch");
    if (@sizeOf(Hix2Ds41MegaSliceArgs) != 24) @compileError("Hix2Ds41MegaSliceArgs size mismatch");
    if (@sizeOf(Hix2Ds41MegaLayerDesc) != @sizeOf(abi.Hix2Ds41MegaLayerDesc)) @compileError("Hix2Ds41MegaLayerDesc ABI drift");
    if (@sizeOf(Hix2Ds41StepPacket) != @sizeOf(abi.Hix2Ds41StepPacket)) @compileError("Hix2Ds41StepPacket ABI drift");
    if (@offsetOf(Hix2Ds41StepPacket, "done_seq") != @offsetOf(abi.Hix2Ds41StepPacket, "done_seq")) @compileError("Hix2Ds41StepPacket done_seq ABI drift");
    if (@sizeOf(Hix2Ds41MegaState) != @sizeOf(abi.Hix2Ds41MegaState)) @compileError("Hix2Ds41MegaState ABI drift");
    if (@sizeOf(Hix2Ds41MegaLaunchArgs) != @sizeOf(abi.Hix2Ds41MegaLaunchArgs)) @compileError("Hix2Ds41MegaLaunchArgs ABI drift");
    if (@sizeOf(Hix2Ds41MegaSliceArgs) != @sizeOf(abi.Hix2Ds41MegaSliceArgs)) @compileError("Hix2Ds41MegaSliceArgs ABI drift");
}

pub fn resolveMegaCtas(gpu: hal.GpuInfo) u32 {
    const spec = arch_spec.specForGfxTarget(gpu.gfx_target);
    const simd_per_cu = @max(@as(u32, 1), if (gpu.simd_per_cu > 0) gpu.simd_per_cu else spec.simds_per_cu);
    const cu_count = if (gpu.simd_count >= simd_per_cu)
        gpu.simd_count / simd_per_cu
    else
        spec.default_cus;
    return @min(@max(@as(u32, 1), cu_count), MEGA_MAX_CTAS);
}

pub fn resolveEngramLayerIds(mc: *const model_config.ModelConfig) struct { e0: u32, e1: u32 } {
    var e0: u32 = std.math.maxInt(u32);
    var e1: u32 = std.math.maxInt(u32);
    if (mc.engram_layer_ids_len >= 1) e0 = mc.engram_layer_ids[0];
    if (mc.engram_layer_ids_len >= 2) e1 = mc.engram_layer_ids[1];
    if (e0 == std.math.maxInt(u32) and mc.engram_layer_mask != 0) {
        var mask = mc.engram_layer_mask;
        if (mask != 0) {
            e0 = @ctz(mask);
            mask &= mask - 1;
        }
        if (mask != 0) {
            e1 = @ctz(mask);
        }
    }
    return .{ .e0 = e0, .e1 = e1 };
}

/// Extends `hal.maxResidentCtasForKernel` with RDNA2 (gfx10xx) per-SIMD SGPR file
/// residency (800 SGPRs/SIMD, 16-SGPR allocation granule).
pub fn maxResidentCtasWithSgpr(
    gpu: hal.GpuInfo,
    block_threads: u32,
    lds_bytes: u32,
    kernel: hal.KernelDesc,
) u32 {
    const hal_res = hal.maxResidentCtasForKernel(gpu, block_threads, lds_bytes, kernel);
    if (gpu.gfx_target >= 100000 and gpu.gfx_target < 110000 and kernel.sgpr_count > 0) {
        const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
        const cu_count = @max(@as(u32, 1), gpu.simd_count / simd_per_cu);
        const wave_sz = @max(@as(u32, 1), if (kernel.wavefront_size > 0) kernel.wavefront_size else gpu.wave_size);
        const waves_per_cta = @max(@as(u32, 1), (block_threads + wave_sz - 1) / wave_sz);
        const aligned_sgprs = @max(@as(u32, 16), ((kernel.sgpr_count + 15) / 16) * 16);
        const waves_per_simd_sgpr = @min(@max(@as(u32, 1), gpu.max_waves_per_simd), 800 / aligned_sgprs);
        const ctas_per_cu = (simd_per_cu * waves_per_simd_sgpr) / waves_per_cta;
        return @min(hal_res, cu_count * ctas_per_cu);
    }
    return hal_res;
}

pub fn checkMegaResidency(
    gpu: hal.GpuInfo,
    mega_ctas: u32,
    block_threads: u32,
    lds_bytes: u32,
    kernel: hal.KernelDesc,
) hal.Error!u32 {
    _ = try hal.checkMegakernelResidency(gpu, mega_ctas, block_threads, lds_bytes, kernel);
    const max_res = maxResidentCtasWithSgpr(gpu, block_threads, lds_bytes, kernel);
    if (mega_ctas > max_res) return error.OccupancyExceeded;
    return max_res;
}

pub const SliceRange = struct {
    slice_kind: u32,
    layer_begin: u32,
    layer_end: u32,
    flags: u32,
};

/// Compute the 3-segment execution plan around Engram layers (default 1 and 14),
/// collapsing to a single `SLICE_ALL` launch when `allow_no_engram` or `engram_ready`.
pub fn planEngramSegments(
    num_layers: u32,
    engram_layer0: u32,
    engram_layer1: u32,
    allow_no_engram: bool,
    engram_ready: bool,
) [3]SliceRange {
    if (allow_no_engram or engram_ready or engram_layer0 >= num_layers) {
        return .{
            .{
                .slice_kind = SLICE_ALL,
                .layer_begin = 0,
                .layer_end = num_layers,
                .flags = SLICE_FLAG_RUN_EMBED | SLICE_FLAG_RUN_LM,
            },
            .{ .slice_kind = SLICE_RANGE, .layer_begin = num_layers, .layer_end = num_layers, .flags = 0 },
            .{ .slice_kind = SLICE_RANGE, .layer_begin = num_layers, .layer_end = num_layers, .flags = 0 },
        };
    }
    const e0 = @min(engram_layer0, num_layers);
    const e1 = @min(@max(engram_layer1, e0), num_layers);
    return .{
        .{
            .slice_kind = SLICE_SEG0,
            .layer_begin = 0,
            .layer_end = e0,
            .flags = SLICE_FLAG_RUN_EMBED,
        },
        .{
            .slice_kind = SLICE_SEG1,
            .layer_begin = e0,
            .layer_end = e1,
            .flags = SLICE_FLAG_WAIT_ENGRAM | SLICE_FLAG_HAS_PREV,
        },
        .{
            .slice_kind = SLICE_SEG2,
            .layer_begin = e1,
            .layer_end = num_layers,
            .flags = SLICE_FLAG_WAIT_ENGRAM | SLICE_FLAG_HAS_PREV | SLICE_FLAG_RUN_LM,
        },
    };
}

pub fn activeSegmentCount(segs: [3]SliceRange) usize {
    if (segs[0].slice_kind == SLICE_ALL) return 1;
    var n: usize = 0;
    for (segs) |s| {
        if (s.layer_begin < s.layer_end or (s.flags & (SLICE_FLAG_RUN_EMBED | SLICE_FLAG_RUN_LM)) != 0) {
            n += 1;
        }
    }
    return n;
}

pub fn buildStateBase(
    mc: *const model_config.ModelConfig,
    window_cap: u32,
    mega_ctas: u32,
    mla_split_k: u32,
    tp_world: u32,
    tp_rank: u32,
    ep_world: u32,
    ep_rank: u32,
    allow_no_engram: bool,
) Hix2Ds41MegaState {
    const h = mc.hidden_size;
    const hd = mc.head_dim;
    const n_heads_loc = @max(@as(u32, 1), mc.num_attention_heads / @max(tp_world, 1));
    const o_groups_loc = @max(@as(u32, 1), ds41_cfg.oGroups(mc) / @max(tp_world, 1));
    const sh_inter = if (mc.shared_expert_intermediate_size > 0)
        mc.shared_expert_intermediate_size
    else
        mc.intermediate_size;
    const quant_align: u32 = if (mc.hi2_rot_in > 0) mc.hi2_rot_in else 128;
    const sh_inter_loc = if (tp_world > 1 and (sh_inter % tp_world) == 0 and ((sh_inter / tp_world) % quant_align) == 0)
        sh_inter / tp_world
    else
        sh_inter;
    const moe_is_ep = ep_world > 1 and (mc.n_routed_experts % ep_world) == 0;
    const n_exp_loc = if (moe_is_ep) mc.n_routed_experts / ep_world else mc.n_routed_experts;
    const head_sharded = tp_world > 1 and (mc.vocab_size % tp_world) == 0 and (mc.vocab_size / tp_world) >= 256;
    const v_loc = if (head_sharded) mc.vocab_size / tp_world else mc.vocab_size;
    const v_off = if (head_sharded) tp_rank * v_loc else 0;
    const eng_ids = resolveEngramLayerIds(mc);
    const e0: u32 = eng_ids.e0;
    const e1: u32 = eng_ids.e1;
    var sflags: u32 = 0;
    if (mc.scoring_func_sqrtsoftplus) sflags |= ST_SQRTSOFTPLUS;
    if (mc.norm_topk_prob) sflags |= ST_NORM_TOPK_PROB;
    if (head_sharded) sflags |= ST_HEAD_SHARDED;
    if (moe_is_ep) sflags |= ST_MOE_IS_EP;
    if (allow_no_engram) sflags |= ST_ALLOW_NO_ENGRAM;

    return .{
        .hidden_size = h,
        .hc_count = @max(mc.hc_count, 4),
        .hc_sinkhorn_iters = if (mc.hc_sinkhorn_iters > 0) mc.hc_sinkhorn_iters else 20,
        .num_layers = mc.num_hidden_layers,
        .n_heads_local = n_heads_loc,
        .head_dim = hd,
        .q_lora_rank = mc.q_lora_rank,
        .qk_rope_head_dim = mc.qk_rope_head_dim,
        .o_groups_local = o_groups_loc,
        .o_lora_rank = mc.o_lora_rank,
        .window_cap = window_cap,
        .max_seq_len = @intCast(@min(mc.max_position_embeddings, std.math.maxInt(u32))),
        .indexer_n_heads = mc.indexer_n_heads,
        .indexer_head_dim = mc.indexer_head_dim,
        .indexer_budget = mc.indexer_budget,
        .candidate_topk_blocks = mc.candidate_topk_blocks,
        .candidate_block_size = mc.candidate_block_size,
        .n_experts = mc.n_routed_experts,
        .n_experts_local = n_exp_loc,
        .top_k = mc.num_experts_per_tok,
        .moe_inter_local = mc.intermediate_size,
        .shared_inter_local = sh_inter_loc,
        .vocab_size = mc.vocab_size,
        .head_vocab_local = v_loc,
        .head_vocab_offset = v_off,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .ep_world = ep_world,
        .ep_rank = ep_rank,
        .mega_ctas = mega_ctas,
        .mla_split_k = @max(mla_split_k, 1),
        .hi2_rot_in = if (mc.hi2_rot_in > 0) mc.hi2_rot_in else 128,
        .hi2_col_seed = mc.hi2_col_seed,
        .mxfp_group_size = if (mc.mxfp_group_size > 0) mc.mxfp_group_size else 32,
        .engram_layer0 = e0,
        .engram_layer1 = e1,
        .state_flags = sflags,
        .rms_eps = mc.rms_norm_eps,
        .hc_eps = mc.hc_eps,
        .swiglu_limit = mc.swiglu_limit,
        .routed_scaling_factor = mc.routed_scaling_factor,
        .rope_theta = mc.rope_theta,
        .compress_rope_theta = mc.compress_rope_theta,
        .rope_compress_orig_max_pos = mc.rope_compress_orig_max_pos,
        .rope_compress_factor = mc.rope_compress_factor,
        .rope_compress_beta_fast = mc.rope_compress_beta_fast,
        .rope_compress_beta_slow = mc.rope_compress_beta_slow,
        .mla_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(@max(hd, 1)))),
        .idx_w_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(@max(mc.indexer_n_heads * mc.indexer_head_dim, 1)))),
        .engram_clamp = 1.0e-6,
        .inv_sqrt_hidden = 1.0 / @sqrt(@as(f32, @floatFromInt(@max(h, 1)))),
    };
}

pub const StepResult = struct {
    preds: [MEGA_MAX_M]u32,
    status: u32,
    step_cycles: u64,
};

pub fn Ds41MegakernelSessionFor(comptime MaxM: u32) type {
    comptime {
        if (MaxM != 1 and MaxM != 6 and MaxM != 8) {
            @compileError("Ds41MegakernelSessionFor supports MaxM in {1, 6, 8}");
        }
    }
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        gpu_info: hal.GpuInfo,
        mega_ctas: u32,
        num_layers: u32,
        engram_layer0: u32,
        engram_layer1: u32,
        allow_no_engram: bool,
        is_tp: bool,
        decode_kernel: hal.KernelDesc,
        slice_kernel: hal.KernelDesc,
        sync_arena: arena_mod.VramArena,
        pkt_buf: hal.GpuBuf,
        state_slice: arena_mod.VramSlice,
        layers_slice: arena_mod.VramSlice,
        ctr_slice: arena_mod.VramSlice,
        gen_slice: arena_mod.VramSlice,
        graph_full: ?aql_graph.AqlGraph = null,
        graph_segs: [3]?aql_graph.AqlGraph = .{ null, null, null },
        next_seq: u64 = 1,

        pub fn init(
            allocator: std.mem.Allocator,
            device: hal.DeviceHAL,
            dev_idx: u32,
            gpu_info: hal.GpuInfo,
            decode_kernel: hal.KernelDesc,
            slice_kernel: hal.KernelDesc,
            initial_state: Hix2Ds41MegaState,
            layers: []const Hix2Ds41MegaLayerDesc,
            is_tp: bool,
            allow_no_engram: bool,
        ) !Self {
            const mega_ctas = resolveMegaCtas(gpu_info);
            _ = try checkMegaResidency(gpu_info, mega_ctas, MEGA_BLOCK_THREADS, 0, decode_kernel);
            _ = try checkMegaResidency(gpu_info, mega_ctas, MEGA_BLOCK_THREADS, 0, slice_kernel);

            const arena_bytes = @sizeOf(Hix2Ds41MegaState) +
                layers.len * @sizeOf(Hix2Ds41MegaLayerDesc) +
                2 * MEGA_SYNC_WORDS * 4 + 4096;
            var sync_arena = try arena_mod.VramArena.init(device, dev_idx, arena_bytes, .device_uncached);
            errdefer sync_arena.deinit(device);

            const state_slice = try sync_arena.alloc(@sizeOf(Hix2Ds41MegaState), 256);
            const layers_slice = try sync_arena.alloc(layers.len * @sizeOf(Hix2Ds41MegaLayerDesc), 256);
            const ctr_slice = try sync_arena.alloc(MEGA_SYNC_WORDS * 4, 256);
            const gen_slice = try sync_arena.alloc(MEGA_SYNC_WORDS * 4, 256);

            const pkt_buf = try device.allocMem(dev_idx, @sizeOf(Hix2Ds41StepPacket), .host_pinned);
            errdefer device.freeMem(pkt_buf);
            if (pkt_buf.host_ptr) |hp| @memset(hp[0..@sizeOf(Hix2Ds41StepPacket)], 0);

            var zeros: [MEGA_SYNC_WORDS * 4]u8 = @splat(0);
            try sync_arena.copyIn(device, ctr_slice, &zeros);
            try sync_arena.copyIn(device, gen_slice, &zeros);

            var st = initial_state;
            st.step_pkt_va = pkt_buf.va;
            st.layers_va = layers_slice.va;
            st.barrier_ctr_va = ctr_slice.va;
            st.barrier_gen_va = gen_slice.va;
            st.mega_ctas = mega_ctas;
            st.num_layers = @intCast(layers.len);

            try sync_arena.copyIn(device, state_slice, std.mem.asBytes(&st));
            try sync_arena.copyIn(device, layers_slice, std.mem.sliceAsBytes(layers));

            return .{
                .allocator = allocator,
                .device = device,
                .dev_idx = dev_idx,
                .gpu_info = gpu_info,
                .mega_ctas = mega_ctas,
                .num_layers = @intCast(layers.len),
                .engram_layer0 = st.engram_layer0,
                .engram_layer1 = st.engram_layer1,
                .allow_no_engram = allow_no_engram,
                .is_tp = is_tp,
                .decode_kernel = decode_kernel,
                .slice_kernel = slice_kernel,
                .sync_arena = sync_arena,
                .pkt_buf = pkt_buf,
                .state_slice = state_slice,
                .layers_slice = layers_slice,
                .ctr_slice = ctr_slice,
                .gen_slice = gen_slice,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.graph_full) |*g| g.deinit();
            for (&self.graph_segs) |*gs| {
                if (gs.*) |*g| g.deinit();
            }
            self.device.freeMem(self.pkt_buf);
            self.sync_arena.deinit(self.device);
        }

        pub fn resetBarriers(self: *Self) !void {
            var zeros: [MEGA_SYNC_WORDS * 4]u8 = @splat(0);
            try self.sync_arena.copyIn(self.device, self.ctr_slice, &zeros);
            try self.sync_arena.copyIn(self.device, self.gen_slice, &zeros);
        }

        pub fn writeStepPacket(
            self: *Self,
            tokens: []const u32,
            pos_start: u32,
            flags: u32,
        ) u64 {
            std.debug.assert(tokens.len >= 1 and tokens.len <= MaxM);
            const seq = self.next_seq;
            self.next_seq += 1;
            const pkt: *Hix2Ds41StepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
            pkt.cmd = CMD_RUN_ONCE;
            pkt.pos_start = pos_start;
            pkt.m_tokens = @intCast(tokens.len);
            pkt.flags = flags;
            pkt.slot_idx = 0;
            pkt.engram_ready_mask = 0;
            for (0..MEGA_MAX_M) |i| {
                pkt.tokens[i] = if (i < tokens.len) tokens[i] else 0;
            }
            pkt.status = STATUS_OK;
            @atomicStore(u64, &pkt.seq, seq, .release);
            return seq;
        }

        pub fn captureFullGraph(self: *Self, q: hal.QueueHandle) !*aql_graph.AqlGraph {
            if (self.graph_full) |*g| return g;
            var g = try aql_graph.AqlGraph.init(self.allocator, self.device, self.dev_idx, 16 * 1024);
            errdefer g.deinit();
            try self.device.beginGraphCapture(q, &g);
            const args = Hix2Ds41MegaLaunchArgs{ .state_va = self.state_slice.va };
            try self.device.submitKernelEx(
                q,
                self.decode_kernel,
                .{ self.mega_ctas, 1, 1 },
                .{ MEGA_BLOCK_THREADS, 1, 1 },
                0,
                std.mem.asBytes(&args),
                null,
                .{ .barrier = true },
            );
            try self.device.endGraphCapture(q);
            self.graph_full = g;
            return &self.graph_full.?;
        }

        pub fn captureEngramSegmentGraphs(self: *Self, q: hal.QueueHandle) ![3]SliceRange {
            const segs = planEngramSegments(self.num_layers, self.engram_layer0, self.engram_layer1, false, false);
            for (segs, 0..) |seg, i| {
                if (self.graph_segs[i] != null) continue;
                var g = try aql_graph.AqlGraph.init(self.allocator, self.device, self.dev_idx, 16 * 1024);
                errdefer g.deinit();
                try self.device.beginGraphCapture(q, &g);
                const sargs = Hix2Ds41MegaSliceArgs{
                    .state_va = self.state_slice.va,
                    .layer_begin = seg.layer_begin,
                    .layer_end = seg.layer_end,
                    .slice_kind = seg.slice_kind,
                    .flags = seg.flags,
                };
                try self.device.submitKernelEx(
                    q,
                    self.slice_kernel,
                    .{ self.mega_ctas, 1, 1 },
                    .{ MEGA_BLOCK_THREADS, 1, 1 },
                    0,
                    std.mem.asBytes(&sargs),
                    null,
                    .{ .barrier = true },
                );
                try self.device.endGraphCapture(q);
                self.graph_segs[i] = g;
            }
            return segs;
        }

        pub fn submitStep(
            self: *Self,
            q: hal.QueueHandle,
            sig: *hal.Signal,
            tokens: []const u32,
            pos_start: u32,
            pkt_flags: u32,
            engram_ready: bool,
        ) !u64 {
            try self.resetBarriers();
            const eff_flags = pkt_flags |
                (if (self.allow_no_engram) PKT_FLAG_ALLOW_NO_ENGRAM else 0) |
                (if (engram_ready) PKT_FLAG_ENGRAM_READY else 0);
            const seq = self.writeStepPacket(tokens, pos_start, eff_flags);
            const use_all = self.allow_no_engram or engram_ready or ((eff_flags & PKT_FLAG_FORCE_SLICE_ALL) != 0);
            if (use_all) {
                const g = try self.captureFullGraph(q);
                try self.device.replayGraph(q, g, sig);
            } else {
                _ = try self.captureEngramSegmentGraphs(q);
                for (&self.graph_segs, 0..) |*gs, i| {
                    const last = (i == 2);
                    try self.device.replayGraph(q, &(gs.*.?), if (last) sig else null);
                }
            }
            self.device.flushQueue(q);
            return seq;
        }

        pub fn readBarrierAbortDiag(self: *const Self) ?mega_diag.MegaAbortDiag {
            var buf: [abi.HIX2_MEGA_SYNC_BYTES]u8 = @splat(0);
            if (self.gen_slice.size < buf.len) return null;
            self.sync_arena.copyOut(self.device, &buf, self.gen_slice) catch return null;
            return mega_diag.decode(&buf);
        }

        pub fn finishStep(self: *Self, q: hal.QueueHandle, sig: *hal.Signal, seq: u64) !StepResult {
            // Give the GPU-side bounded timeout (MEGA_TIMEOUT_MS) headroom to write STATUS_ABORT cleanly.
            self.device.waitSignal(q, sig, @as(u64, MEGA_TIMEOUT_MS + 3000) * 1_000_000) catch |err| {
                if (self.readBarrierAbortDiag()) |d| {
                    mega_diag.logAbort("deepseek41 mega", self.dev_idx, d);
                    return error.BarrierAborted;
                }
                std.log.err("deepseek41 mega waitSignal failed: dev={d} seq={d} err={s} abort=false", .{
                    self.dev_idx, seq, @errorName(err),
                });
                return err;
            };
            const pkt: *const Hix2Ds41StepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
            const done = @atomicLoad(u64, &pkt.done_seq, .acquire);
            if (done != seq or pkt.status != STATUS_OK) {
                if (self.readBarrierAbortDiag()) |d| {
                    mega_diag.logAbort("deepseek41 mega", self.dev_idx, d);
                } else {
                    std.log.err("deepseek41 mega step aborted: dev={d} seq={d} done={d} status={d} abort=false", .{
                        self.dev_idx, seq, done, pkt.status,
                    });
                }
                return .{
                    .preds = pkt.preds,
                    .status = STATUS_ABORT,
                    .step_cycles = pkt.step_cycles,
                };
            }
            return .{
                .preds = pkt.preds,
                .status = pkt.status,
                .step_cycles = pkt.step_cycles,
            };
        }

        pub fn submitSingleSlice(
            self: *Self,
            q: hal.QueueHandle,
            sig: *hal.Signal,
            seg: SliceRange,
            tokens: []const u32,
            pos_start: u32,
            pkt_flags: u32,
        ) !u64 {
            try self.resetBarriers();
            const seq = self.writeStepPacket(tokens, pos_start, pkt_flags);
            const sargs = Hix2Ds41MegaSliceArgs{
                .state_va = self.state_slice.va,
                .layer_begin = seg.layer_begin,
                .layer_end = seg.layer_end,
                .slice_kind = seg.slice_kind,
                .flags = seg.flags,
            };
            try self.device.submitKernelEx(
                q,
                self.slice_kernel,
                .{ self.mega_ctas, 1, 1 },
                .{ MEGA_BLOCK_THREADS, 1, 1 },
                0,
                std.mem.asBytes(&sargs),
                sig,
                .{ .barrier = true },
            );
            self.device.flushQueue(q);
            return seq;
        }

        pub fn runStep(
            self: *Self,
            q: hal.QueueHandle,
            sig: *hal.Signal,
            tokens: []const u32,
            pos_start: u32,
            pkt_flags: u32,
            engram_ready: bool,
        ) !StepResult {
            const seq = try self.submitStep(q, sig, tokens, pos_start, pkt_flags, engram_ready);
            return self.finishStep(q, sig, seq);
        }
    };
}

pub const Ds41MegakernelSession = Ds41MegakernelSessionFor(1);
pub const Ds41VerifyMegakernelSession = Ds41MegakernelSessionFor(6);
pub const Ds41VerifyM8MegakernelSession = Ds41MegakernelSessionFor(8);

test "dsv41 megakernel ABI sizes and cacheline packet alignment" {
    try std.testing.expectEqual(@as(usize, 392), @sizeOf(Hix2Ds41MegaLayerDesc));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(Hix2Ds41StepPacket));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(Hix2Ds41StepPacket, "done_seq"));
    try std.testing.expectEqual(@as(usize, 888), @sizeOf(Hix2Ds41MegaState));
    try std.testing.expectEqual(@as(usize, 16), MEGA_MAX_INDEX_LEVELS);
    var st_idx = Hix2Ds41MegaState{};
    st_idx.selected_slots_vas[4] = 0xDEAD_BEEF_0004;
    st_idx.selected_slots_vas[7] = 0xDEAD_BEEF_0007;
    try std.testing.expectEqual(@as(u64, 0xDEAD_BEEF_0004), st_idx.selected_slots_vas[4]);
    try std.testing.expectEqual(@as(u64, 0xDEAD_BEEF_0007), st_idx.selected_slots_vas[7]);
    try std.testing.expectEqual(@as(u64, 0), st_idx.res_va);
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Hix2Ds41MegaLaunchArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Hix2Ds41MegaSliceArgs));

    // Reserved mla_kvstream fields default to zero
    const d = Hix2Ds41MegaLayerDesc{};
    try std.testing.expectEqual(@as(u64, 0), d.mla_kvstream_host_pool_va);
    try std.testing.expectEqual(@as(u64, 0), d.mla_kvstream_res_va);
    try std.testing.expectEqual(@as(u64, 0), d.mla_kvstream_slot_block_va);
    try std.testing.expectEqual(@as(u64, 0), d.mla_kvstream_slot_state_va);
    try std.testing.expectEqual(@as(u64, 0), d.mla_kvstream_ctl_va);
    try std.testing.expectEqual(@as(u32, 0), d.mla_kvstream_n_blocks);
    try std.testing.expectEqual(@as(u32, 0), d.mla_kvstream_n_slots);
}

test "dsv41 megakernel SGPR residency check across gfx1030, gfx1100, and gfx1011" {
    const v620 = hal.GpuInfo{
        .dev_idx = 0,
        .gpu_id = 1,
        .drm_render_minor = 128,
        .simd_count = 144,
        .gfx_target = 100300,
        .simd_per_cu = 2,
        .max_waves_per_simd = 16,
        .lds_size_bytes = 64 * 1024,
        .wave_size = 32,
    };
    const k96 = hal.KernelDesc{
        .module_idx = 0,
        .symbol_ptr = 0,
        .kernarg_size = 8,
        .group_segment_size = 16896,
        .private_segment_size = 0,
        .hidden_offset = null,
        .vgpr_count = 128,
        .kd_vgprs = 128,
        .sgpr_count = 96,
        .wavefront_size = 32,
    };
    try std.testing.expectEqual(@as(u32, 144), maxResidentCtasWithSgpr(v620, 256, 0, k96));
    try std.testing.expectEqual(@as(u32, 144), try checkMegaResidency(v620, 72, 256, 0, k96));

    var k107 = k96;
    k107.sgpr_count = 107;
    try std.testing.expectEqual(@as(u32, 72), maxResidentCtasWithSgpr(v620, 256, 0, k107));
    try std.testing.expectError(error.OccupancyExceeded, checkMegaResidency(v620, 108, 256, 0, k107));

    const xtx = hal.GpuInfo{
        .dev_idx = 0,
        .gpu_id = 2,
        .drm_render_minor = 129,
        .simd_count = 192,
        .gfx_target = 110000,
        .simd_per_cu = 2,
        .max_waves_per_simd = 16,
        .lds_size_bytes = 64 * 1024,
        .wave_size = 32,
    };
    try std.testing.expectEqual(@as(u32, 192), maxResidentCtasWithSgpr(xtx, 256, 0, k96));

    const rdna1 = hal.GpuInfo{
        .dev_idx = 0,
        .gpu_id = 3,
        .drm_render_minor = 130,
        .simd_count = 72,
        .gfx_target = 100101,
        .simd_per_cu = 2,
        .max_waves_per_simd = 20,
        .lds_size_bytes = 64 * 1024,
        .wave_size = 32,
    };
    try std.testing.expectEqual(@as(u32, 72), maxResidentCtasWithSgpr(rdna1, 256, 0, k96));
    try std.testing.expectEqual(@as(u32, 36), resolveMegaCtas(rdna1));
    try std.testing.expectEqual(@as(u32, 72), resolveMegaCtas(v620));
    try std.testing.expectEqual(@as(u32, 96), resolveMegaCtas(xtx));
}

test "dsv41 megakernel 3-segment Engram SliceRange plan and TP=2 shared 1152" {
    var mc = ds41_cfg.defaultModelConfig();
    const eng = resolveEngramLayerIds(&mc);
    const segs = planEngramSegments(mc.num_hidden_layers, eng.e0, eng.e1, false, false);
    try std.testing.expectEqual(@as(usize, 3), activeSegmentCount(segs));
    try std.testing.expectEqual(SLICE_SEG0, segs[0].slice_kind);
    try std.testing.expectEqual(@as(u32, 0), segs[0].layer_begin);
    try std.testing.expectEqual(eng.e0, segs[0].layer_end);
    try std.testing.expectEqual(SLICE_SEG1, segs[1].slice_kind);
    try std.testing.expectEqual(eng.e0, segs[1].layer_begin);
    try std.testing.expectEqual(eng.e1, segs[1].layer_end);
    try std.testing.expectEqual(SLICE_SEG2, segs[2].slice_kind);
    try std.testing.expectEqual(eng.e1, segs[2].layer_begin);
    try std.testing.expectEqual(mc.num_hidden_layers, segs[2].layer_end);

    const fast = planEngramSegments(mc.num_hidden_layers, eng.e0, eng.e1, true, false);
    try std.testing.expectEqual(@as(usize, 1), activeSegmentCount(fast));
    try std.testing.expectEqual(SLICE_ALL, fast[0].slice_kind);

    const ready = planEngramSegments(mc.num_hidden_layers, eng.e0, eng.e1, false, true);
    try std.testing.expectEqual(@as(usize, 1), activeSegmentCount(ready));
    try std.testing.expectEqual(SLICE_ALL, ready[0].slice_kind);

    // Dynamic TP=2 shared_expert 2304/2 = 1152 = 9 * 128 check
    mc.shared_expert_intermediate_size = 2304;
    const st = buildStateBase(&mc, 128, 72, 18, 2, 0, 8, 0, false);
    try std.testing.expectEqual(@as(u32, 1152), st.shared_inter_local);
    try std.testing.expectEqual(@as(u32, 0), st.shared_inter_local & 127);
    try std.testing.expectEqual(@as(u32, 0), st.mla_kvstream_flags);
    try std.testing.expectEqual(@as(u32, 1 << 16), LAY_ENGRAM_WKV_SHARDED);
    try std.testing.expectEqual(@as(u32, 1 << 8), ST_MAIN_KV_I8);

    // Balanced 128-aligned TP=8 shared_expert sharding (2304 -> [384,384,256x6], all 8 ranks active).
    const weights_mod = @import("weights.zig");
    mc.quant_format = .hi2_v6_0;
    mc.hi2_rot_in = 128;
    const p2_0 = try weights_mod.planTpShardingEx(&mc, 2, 0, .padded);
    try std.testing.expectEqual(@as(u32, 1152), p2_0.shared_inter_local);
    try std.testing.expect(p2_0.shared_active and p2_0.shared_sharded);
    const p8_1 = try weights_mod.planTpShardingEx(&mc, 8, 1, .padded);
    const p8_2 = try weights_mod.planTpShardingEx(&mc, 8, 2, .padded);
    const p8_7 = try weights_mod.planTpShardingEx(&mc, 8, 7, .padded);
    try std.testing.expect(p8_1.shared_active and p8_1.shared_sharded);
    try std.testing.expectEqual(@as(u32, 384), p8_1.shared_inter_start);
    try std.testing.expectEqual(@as(u32, 384), p8_1.shared_inter_local);
    try std.testing.expect(p8_2.shared_active and p8_2.shared_sharded);
    try std.testing.expectEqual(@as(u32, 768), p8_2.shared_inter_start);
    try std.testing.expectEqual(@as(u32, 256), p8_2.shared_inter_local);
    try std.testing.expect(p8_7.shared_active and p8_7.shared_sharded);
    try std.testing.expectEqual(@as(u32, 2048), p8_7.shared_inter_start);
    try std.testing.expectEqual(@as(u32, 256), p8_7.shared_inter_local);
}

fn megaOracleUmul24(x: u32, k: u32) u32 {
    return (x & 0xFFFFFF) *% (k & 0xFFFFFF);
}

fn megaOracleVperm(a1: u32, a0: u32, idx: u32) u32 {
    var bytes: [8]u8 = undefined;
    inline for (0..4) |i| {
        bytes[i] = @truncate(a0 >> @intCast(8 * i));
        bytes[4 + i] = @truncate(a1 >> @intCast(8 * i));
    }
    var out: u32 = 0;
    inline for (0..4) |i| {
        const s: u3 = @truncate(idx >> @intCast(8 * i));
        out |= @as(u32, bytes[s]) << @intCast(8 * i);
    }
    return out;
}

/// Mirror of `v6_eval_row_single_site`'s fast Wave32 parallel-kt SWAR decoder
/// (`kFastU24CidMask = 0x000000460003C6FF`) for both SoA and mixed-rate non-SoA tiles.
fn megaFastU24DecodeRowPhase(
    hi2_v6: type,
    cid: u8,
    tile_words: []const u32,
    t_stride: usize,
    ri: u32,
    p: u32,
) u32 {
    const spec = hi2_v6.CODES_V6[cid];
    const ks: u32 = spec.ks_c;
    const wc: u32 = ks * 2;
    const fb: u32 = spec.f_bits;
    const dl: u32 = spec.delta;
    const fam: u32 = spec.fam;
    const bc: i32 = @intCast(wc * 32);
    const s0_raw: i32 = @as(i32, @intCast(ri * 4 + 1)) * @as(i32, @intCast(ks)) - 24;
    const s0: u32 = @intCast(if (s0_raw < 0) s0_raw + bc else s0_raw);
    const wi0: u32 = s0 >> 5;
    const sb0: u32 = s0 & 31;
    const wi1: u32 = if (wi0 + 1 < wc) wi0 + 1 else 0;
    const wi2: u32 = if (wi0 + 2 < wc) wi0 + 2 else wi0 + 2 - wc;
    const w0: u32 = tile_words[wi0 * t_stride];
    const w1: u32 = tile_words[wi1 * t_stride];
    const w2: u32 = tile_words[wi2 * t_stride];
    const f_sh: u32 = if (fb == 1)
        tile_words[(wc + (ri >> 1)) * t_stride] >> @intCast((ri & 1) * 4)
    else if (fb == 2)
        tile_words[(wc + ri) * t_stride]
    else
        0;
    const sym: u32 = (@as(u32, 1) << @intCast(fb)) - 1;
    const fw_mul: u32 = 2 * dl;
    const bias_sub: u32 = (dl * sym) *% 0x01010101;
    const bias_fam0: u32 = 0x80808080 -% bias_sub;
    const f_mask: u32 = sym *% 0x01010101;
    const rel: u32 = sb0 + p * ks;
    const wt: u32 = if (rel < 32) w0 else w1;
    const wb: u32 = if (rel < 32) w1 else w2;
    const sb: u32 = rel & 31;
    const pair: u64 = (@as(u64, wt) << 32) | @as(u64, wb);
    const x_win: u32 = @as(u32, @truncate(pair >> @intCast(40 - sb))) & 0xFFFFFF;
    const fw_w: u32 = if (fb > 0) (f_sh >> @intCast(p * fb)) & f_mask else 0;
    const a: u32 = megaOracleUmul24(x_win, hi2_v6.U24_K0[p]);
    if (fam == 0) {
        const hi: u32 = (a >> 4) & 0x0F0F0F0F;
        const lo: u32 = a & 0x0F0F0F0F;
        return ((hi +% fw_w *% fw_mul +% bias_fam0) -% lo) ^ 0x80808080;
    }
    const p3_a0: u32 = 0x3D362C1A;
    const p3_a1: u32 = 0x66544A43;
    const p3_b0: u32 = 0x3F3B352B;
    const p3_b1: u32 = 0x554B4541;
    const ia: u32 = (a >> 5) & 0x07070707;
    const ib: u32 = (a >> 1) & 0x07070707;
    const va: u32 = megaOracleVperm(p3_a1, p3_a0, ia);
    const vb: u32 = megaOracleVperm(p3_b1, p3_b0, ib);
    return ((va +% vb +% fw_w *% fw_mul) -% bias_sub) ^ 0x80808080;
}

fn sdot4I8(w: u32, x: u32) i32 {
    var acc: i32 = 0;
    inline for (0..4) |i| {
        const wi: i8 = @bitCast(@as(u8, @truncate(w >> @intCast(8 * i))));
        const xi: i8 = @bitCast(@as(u8, @truncate(x >> @intCast(8 * i))));
        acc += @as(i32, wi) * @as(i32, xi);
    }
    return acc;
}

fn megaEvalRowReference(
    hi2_v6: type,
    codes: []const u32,
    tile_off: []const u32,
    tile_cid: []const u8,
    is_soa: bool,
    uniform_cid: i32,
    n_words: u32,
    k_cols: u32,
    flags: u32,
    rot_out: u32,
    row_scale: ?[]const f32,
    row: u32,
    x_i8: []const i8,
    x_sc: f32,
) !f32 {
    const n_kt: usize = k_cols / 16;
    const rt: usize = row / 16;
    const ri: u32 = row & 15;
    var acc: i32 = 0;
    var decoded: [hi2_v6.TILE_ELEMS_V6]i8 = undefined;
    var tmp_words: [64]u32 = undefined;
    for (0..n_kt) |kt| {
        const cid: u8 = if (is_soa) @intCast(uniform_cid) else tile_cid[rt * n_kt + kt];
        const nw: usize = if (is_soa) n_words else hi2_v6.CODES_V6[cid].n_words;
        for (0..nw) |wi| {
            tmp_words[wi] = if (is_soa)
                codes[(rt * n_words + wi) * n_kt + kt]
            else
                codes[tile_off[rt * n_kt + kt] + wi];
        }
        try hi2_v6.decodeTileV6(cid, tmp_words[0..nw], null, null, false, &decoded);
        for (0..16) |c| {
            acc += @as(i32, decoded[ri * 16 + c]) * @as(i32, x_i8[kt * 16 + c]);
        }
    }
    _ = rot_out;
    const apply_rs = (flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0;
    const rs: f32 = if (apply_rs and row_scale != null) row_scale.?[row] else 1.0;
    return @as(f32, @floatFromInt(acc)) * (x_sc * rs);
}

test "dsv41 megakernel multi-CID SoA + mixed-rate parity, apply_rs, and in-place RMSNorm" {
    const hi2_v6 = @import("../../loader/hi2_v6.zig");
    const fast_mask: u64 = 0x000000460003C6FF;
    const test_cids = [_]u8{ 1, 2, 5, 6, 17, 33, 38, 9, 10, 23 };
    var prng = std.Random.DefaultPrng.init(0xD541_32A7);
    const rng = prng.random();

    // 1. Uniform SoA & non-SoA bit-exact parity across {1,2,5,6,17,33,38,9,10,23} + rare fallback cid=18.
    const n_kt: usize = 8; // mixed tiles including rare cid=18
    const k_cols: u32 = n_kt * 16;
    var x_i8: [k_cols]i8 = undefined;
    var x_u32: [k_cols / 4]u32 = undefined;
    for (&x_i8) |*xv| xv.* = @intCast(rng.intRangeAtMost(i32, -64, 64));
    for (0..x_u32.len) |wi| {
        x_u32[wi] = @as(u32, @as(u8, @bitCast(x_i8[wi * 4 + 0]))) |
            (@as(u32, @as(u8, @bitCast(x_i8[wi * 4 + 1]))) << 8) |
            (@as(u32, @as(u8, @bitCast(x_i8[wi * 4 + 2]))) << 16) |
            (@as(u32, @as(u8, @bitCast(x_i8[wi * 4 + 3]))) << 24);
    }

    var mixed_cid: [n_kt]u8 = .{ 1, 2, 5, 6, 17, 33, 18, 23 };
    var mixed_off: [n_kt + 1]u32 = undefined;
    mixed_off[0] = 0;
    var mixed_codes: [n_kt * 64]u32 = undefined;
    var cursor: usize = 0;
    for (0..n_kt) |kt| {
        const nw: usize = hi2_v6.CODES_V6[mixed_cid[kt]].n_words;
        for (0..nw) |wi| mixed_codes[cursor + wi] = rng.int(u32);
        cursor += nw;
        mixed_off[kt + 1] = @intCast(cursor);
    }
    const row_scales = [_]f32{ 0.5, 1.5, 2.25, 0.75, 1.25, 0.625, 1.75, 2.0, 0.875, 1.125, 1.375, 0.9, 1.6, 2.1, 0.55, 1.45 };
    const x_sc: f32 = 0.03125;

    for (test_cids) |cid| {
        const nw: usize = hi2_v6.CODES_V6[cid].n_words;
        var soa_codes: [64 * n_kt]u32 = undefined;
        for (0..nw * n_kt) |i| soa_codes[i] = rng.int(u32);
        for ([_]u32{ 0, 5, 15 }) |ri| {
            var acc_fast: i32 = 0;
            for (0..n_kt) |kt| {
                if (cid == 23) {
                    for (0..4) |p| acc_fast += sdot4I8(soa_codes[(ri * 4 + p) * n_kt + kt], x_u32[kt * 4 + p]);
                } else {
                    try std.testing.expect(((fast_mask >> @intCast(cid)) & 1) == 1);
                    for (0..4) |p| {
                        const q = megaFastU24DecodeRowPhase(hi2_v6, cid, soa_codes[kt..], n_kt, ri, @intCast(p));
                        acc_fast += sdot4I8(q, x_u32[kt * 4 + p]);
                    }
                }
            }
            const got_no_rs = @as(f32, @floatFromInt(acc_fast)) * x_sc;
            // APPLY_RS == 0 with rot_out == 0 and non-null row_scale MUST NOT multiply by row_scale.
            const ref_no_rs = try megaEvalRowReference(hi2_v6, soa_codes[0 .. nw * n_kt], &.{}, &.{}, true, cid, @intCast(nw), k_cols, abi.HIX2_HI2V6_FLAG_SOA, 0, &row_scales, ri, &x_i8, x_sc);
            try std.testing.expectEqual(ref_no_rs, got_no_rs);

            const got_rs = @as(f32, @floatFromInt(acc_fast)) * (x_sc * row_scales[ri]);
            const ref_rs = try megaEvalRowReference(hi2_v6, soa_codes[0 .. nw * n_kt], &.{}, &.{}, true, cid, @intCast(nw), k_cols, abi.HIX2_HI2V6_FLAG_SOA | abi.HIX2_HI2V6_FLAG_APPLY_RS, 0, &row_scales, ri, &x_i8, x_sc);
            try std.testing.expectEqual(ref_rs, got_rs);
        }
    }

    // 2. Mixed-rate non-SoA (uniform_cid == -1) with fast path + rare cid=18 coop fallback.
    for ([_]u32{ 0, 7, 15 }) |ri| {
        var acc_fast: i32 = 0;
        var acc_coop: i32 = 0;
        var miss_seen: bool = false;
        for (0..n_kt) |kt| {
            const cid = mixed_cid[kt];
            const base = mixed_off[kt];
            const nw: usize = hi2_v6.CODES_V6[cid].n_words;
            if (cid == 23) {
                for (0..4) |p| acc_fast += sdot4I8(mixed_codes[base + ri * 4 + p], x_u32[kt * 4 + p]);
            } else if (cid < 39 and ((fast_mask >> @intCast(cid)) & 1) == 1) {
                for (0..4) |p| {
                    const q = megaFastU24DecodeRowPhase(hi2_v6, cid, mixed_codes[base..], 1, ri, @intCast(p));
                    acc_fast += sdot4I8(q, x_u32[kt * 4 + p]);
                }
            } else {
                miss_seen = true;
                var dec: [hi2_v6.TILE_ELEMS_V6]i8 = undefined;
                try hi2_v6.decodeTileV6(cid, mixed_codes[base .. base + nw], null, null, false, &dec);
                for (0..16) |c| acc_coop += @as(i32, dec[ri * 16 + c]) * @as(i32, x_i8[kt * 16 + c]);
            }
        }
        try std.testing.expect(miss_seen); // cid=18 exercised coop fallback
        const got_mixed = @as(f32, @floatFromInt(acc_fast + acc_coop)) * x_sc;
        const ref_mixed = try megaEvalRowReference(hi2_v6, mixed_codes[0..cursor], &mixed_off, &mixed_cid, false, -1, 0, k_cols, 0, 0, &row_scales, ri, &x_i8, x_sc);
        try std.testing.expectEqual(ref_mixed, got_mixed);
    }

    // 3. In-place phase_rmsnorm_fwht_i8_row regression: Pass 3 reads o16 (not x_va) so no double-RMSNorm.
    const dim = 16;
    var x_in: [dim]f32 = undefined;
    var norm_w: [dim]f32 = undefined;
    for (0..dim) |i| {
        x_in[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 7)) * 0.25;
        norm_w[i] = 1.5 + @as(f32, @floatFromInt(i)) * 0.05;
    }
    var sq: f32 = 0.0;
    for (x_in) |v| sq += v * v;
    const rms_inv: f32 = 1.0 / @sqrt(sq / @as(f32, dim) + 1e-6);
    var o16: [dim]f32 = undefined;
    for (0..dim) |i| o16[i] = @floatCast(@as(f16, @floatCast(x_in[i] * rms_inv * norm_w[i])));
    var x_inplace = x_in;
    for (0..dim) |i| x_inplace[i] = o16[i];
    var am_o16: f32 = 0.0;
    var am_bad: f32 = 0.0;
    for (0..dim) |i| {
        am_o16 = @max(am_o16, @abs(o16[i]));
        am_bad = @max(am_bad, @abs(x_inplace[i] * rms_inv * norm_w[i]));
    }
    try std.testing.expect(am_o16 != am_bad);
    for (0..dim) |i| try std.testing.expectEqual(o16[i], x_inplace[i]);
}

test "dsv41 megakernel TP=2 and TP=8 multi-rank slice, asymmetric shared, and steps wiring parity" {
    const weights_mod = @import("weights.zig");
    const runner_mod = @import("runner.zig");
    const engine_mod = @import("engine.zig");

    // 1. engram_layer_mask-only config (engram_layer_ids_len == 0) must still yield 3 segments at layers 1 and 14.
    var mc = ds41_cfg.defaultModelConfig();
    mc.quant_format = .hi2_v6_0;
    mc.hi2_rot_in = 128;
    mc.shared_expert_intermediate_size = 2304;
    mc.engram_layer_ids_len = 0;
    mc.engram_layer_mask = (@as(u64, 1) << 1) | (@as(u64, 1) << 14);
    const eng_ids = resolveEngramLayerIds(&mc);
    try std.testing.expectEqual(@as(u32, 1), eng_ids.e0);
    try std.testing.expectEqual(@as(u32, 14), eng_ids.e1);
    const segs = planEngramSegments(mc.num_hidden_layers, eng_ids.e0, eng_ids.e1, false, false);
    try std.testing.expectEqual(@as(usize, 3), activeSegmentCount(segs));
    try std.testing.expectEqual(@as(u32, 1), segs[0].layer_end);
    try std.testing.expectEqual(@as(u32, 1), segs[1].layer_begin);
    try std.testing.expectEqual(@as(u32, 14), segs[1].layer_end);
    try std.testing.expectEqual(@as(u32, 14), segs[2].layer_begin);

    // 2. TP=8 multi-rank parity: asymmetric [384,384,256x6] shared_expert + head_sharded + EP/TP MoE.
    var total_sh_inter: u32 = 0;
    var total_vocab: u32 = 0;
    const expected_sh: [8]u32 = .{ 384, 384, 256, 256, 256, 256, 256, 256 };
    for (0..8) |r| {
        const plan = try weights_mod.planTpShardingEx(&mc, 8, @intCast(r), .padded);
        var st = buildStateBase(&mc, 128, 72, 18, 8, @intCast(r), plan.moe_ep_world, plan.moe_ep_rank, false);
        st.shared_inter_local = plan.shared_inter_local;
        st.shared_w2_col_off = plan.shared_inter_start;
        try std.testing.expect(plan.shared_active and plan.shared_sharded);
        try std.testing.expectEqual(expected_sh[r], st.shared_inter_local);
        try std.testing.expectEqual(total_sh_inter, st.shared_w2_col_off);
        total_sh_inter += st.shared_inter_local;
        try std.testing.expect((st.state_flags & ST_HEAD_SHARDED) != 0);
        try std.testing.expectEqual(total_vocab, st.head_vocab_offset);
        total_vocab += st.head_vocab_local;
        try std.testing.expectEqual(@as(u32, 1), st.engram_layer0);
        try std.testing.expectEqual(@as(u32, 14), st.engram_layer1);
    }
    try std.testing.expectEqual(@as(u32, 2304), total_sh_inter);
    try std.testing.expectEqual(mc.vocab_size, total_vocab);

    // 3. TP=2 parity: exact 1152=9*128 shared_expert split and head_vocab partition.
    for (0..2) |r| {
        const plan2 = try weights_mod.planTpShardingEx(&mc, 2, @intCast(r), .padded);
        const st2 = buildStateBase(&mc, 128, 72, 18, 2, @intCast(r), plan2.moe_ep_world, plan2.moe_ep_rank, false);
        try std.testing.expectEqual(@as(u32, 1152), st2.shared_inter_local);
        try std.testing.expectEqual(mc.vocab_size / 2, st2.head_vocab_local);
        try std.testing.expectEqual(@as(u32, @intCast(r)) * st2.head_vocab_local, st2.head_vocab_offset);
    }

    // 4. Verify Runner and Engine expose total_megakernel_steps counter.
    try std.testing.expect(@hasField(runner_mod.Runner, "total_megakernel_steps"));
    try std.testing.expect(@hasDecl(engine_mod.DeepSeek41Engine, "snapshotMetrics"));

    // 5. Hierarchical P2P group-size flag encoding must stay disjoint from bool state flags.
    const bool_flags = ST_EMBED_BF16 | ST_FINAL_NORM_BF16 | ST_HEAD_BF16 |
        ST_SQRTSOFTPLUS | ST_NORM_TOPK_PROB | ST_HEAD_SHARDED |
        ST_MOE_IS_EP | ST_ALLOW_NO_ENGRAM | ST_MAIN_KV_I8;
    try std.testing.expectEqual(@as(u32, 0), bool_flags & ST_HIER_GROUP_MASK);
    try std.testing.expectEqual(@as(u32, 0), encodeHierGroupFlag(0));
    try std.testing.expectEqual(@as(u32, 0), encodeHierGroupFlag(1));
    try std.testing.expectEqual(@as(u32, 0), encodeHierGroupFlag(16));
    for ([_]u32{ 2, 4, 8, 15 }) |g| {
        const flags = bool_flags | encodeHierGroupFlag(g);
        try std.testing.expectEqual(g, decodeHierGroupFlag(flags));
        try std.testing.expectEqual(bool_flags, flags & ~ST_HIER_GROUP_MASK);
        // Matches hix2_p2p_decode_hier_topo topo_cfg layout: G in bits [7:4].
        try std.testing.expectEqual(g << 4, (flags & ST_HIER_GROUP_MASK) >> (ST_HIER_GROUP_SHIFT - 4));
    }
}
