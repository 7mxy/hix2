//! Kernel descriptors, weight types, sharding metadata, and per-sequence state
//! for Mistral-5-Nano (`Mistral5ForCausalLM`, `95B-A7B`) in both HI2 v6.2 and Native MXFP4.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const kv_o1_mod = @import("../../mem/kv_o1.zig");
const model_config = @import("../../loader/model_config.zig");
const vocab_head = @import("../../loader/vocab_head.zig");
const dense_gemm = @import("../dense_gemm.zig");
const cfgm = @import("config.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");

pub const MAX_TP_WORLD: usize = abi.HIX2_TP_MAX_WORLD;
pub const MAX_MTP_K: u32 = 3;
pub const MAX_GDP_BANKS: usize = MAX_MTP_K + 1;
pub const GDP_BANKS: usize = 2;

pub const MtpHiddenSource = enum(u2) {
    from_wide_streams = 0,
    from_pending_h = 1,
    from_mtp_stream = 2,
};

pub const QuantMode = enum {
    hi2_v6,
    fitq2,
    mxfp4,
};

pub const FitqMat = struct {
    desc: abi.Hix2FitqDesc,
    desc_va: u64,
    has_out_rot: bool = false,
};

pub const F16Mat = struct {
    va: u64,
    rows: u32,
    cols: u32,
};

pub const Hi2V6Mat = struct {
    desc_va: u64,
    desc0: abi.Hix2Hi2V6Desc,
    rows: u32,
    cols: u32,
    all_soa: bool = false,
    all_cid18_soa_no_cb3: bool = false,
    uniform_soa_cid_no_cb3: ?i32 = null,
};

pub const RowI8Emb = struct {
    row_i8_va: u64,
    row_scale_va: u64,
    rows: u32,
    cols: u32,
};

pub const VocabHeadKernels = struct {
    loaded: bool = false,
    quant_a16: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    nt1_stage: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    nt2_stage: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    nt3_scatter: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    nt4_scatter: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gather: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
};

pub const VocabHeadWeight = struct {
    n_classes: u32,
    total_padded: u32,
    vocab_local: u32,
    k_cols: u32,
    rot_in: u16,
    col_seed: u32,
    col_off: u32,
    classes_desc: arena_mod.VramSlice,
    row_map: arena_mod.VramSlice,
    vrow_to_stage: arena_mod.VramSlice,
    x_hi: arena_mod.VramSlice,
    x_lo: arena_mod.VramSlice,
    x_scale: arena_mod.VramSlice,
    stage: arena_mod.VramSlice,
};

pub const Mat = union(enum) {
    f16: F16Mat,
    hi2v6: Hi2V6Mat,
    fitq2: FitqMat,

    pub fn rows(self: Mat) u32 {
        return switch (self) {
            .f16 => |m| m.rows,
            .hi2v6 => |m| m.rows,
            .fitq2 => |m| m.desc.r_total,
        };
    }

    pub fn cols(self: Mat) u32 {
        return switch (self) {
            .f16 => |m| m.cols,
            .hi2v6 => |m| m.cols,
            .fitq2 => |m| m.desc.k_cols,
        };
    }
};

pub const ExpertBank = union(enum) {
    hi2v6: struct {
        w1_descs_va: u64,
        w2_descs_va: u64,
        w1_desc0: abi.Hix2Hi2V6Desc,
        w2_desc0: abi.Hix2Hi2V6Desc,
        n_experts: u32,
        w1_rows_local: u32,
        w1_cols: u32,
        w2_rows: u32,
        w2_cols_local: u32,
        w2_col_off: u32,
        w1_all_soa: bool = false,
        w2_all_soa: bool = false,
        w1_all_cid18_soa_no_cb3: bool = false,
        w2_all_cid18_soa_no_cb3: bool = false,
        w1_uniform_soa_cid: ?i32 = null,
        w2_uniform_soa_cid: ?i32 = null,
    },
    fitq2: struct {
        w1_descs_va: u64,
        w2_descs_va: u64,
        w1_desc0: abi.Hix2FitqDesc,
        w2_desc0: abi.Hix2FitqDesc,
        n_experts: u32,
        w1_rows_local: u32,
        w1_cols: u32,
        w2_rows: u32,
        w2_cols_local: u32,
        w2_col_off: u32,
        w1_code_mask: u32 = 0,
        w2_code_mask: u32 = 0,
        w1_has_out_rot: bool = false,
        w2_has_out_rot: bool = false,
        w2_out_signs_resident: bool = false,
    },
    mxfp4: struct {
        w1_q4_va: u64,
        w1_sc_va: u64,
        w2_q4_va: u64,
        w2_sc_va: u64,
        n_experts: u32,
        w1_rows_local: u32,
        w1_cols: u32,
        w1_q_stride_u32: u32,
        w1_sc_stride: u32,
        w2_rows: u32,
        w2_cols_local: u32,
        w2_q_stride_u32: u32,
        w2_sc_stride: u32,
    },
};

pub const GdpWeights = struct {
    attn_norm_va: u64,
    conn_read_va: u64,
    conn_ret_va: u64,
    conn_write_va: u64,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo_gate: Mat,
    wo: Mat,
    w_decay: F16Mat,
    w_beta: F16Mat,
    q_conv1d_va: u64,
    k_conv1d_va: u64,
    v_conv1d_va: u64,
    a_log_va: u64,
    dt_bias_va: u64,
    o_norm_va: u64,
    n_heads_local: u32,
    wo_col_off: u32,
};

pub const DsaWeights = struct {
    attn_norm_va: u64,
    conn_read_va: u64,
    conn_ret_va: u64,
    conn_write_va: u64,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    idx_wq_b: Mat,
    idx_wk: Mat,
    idx_q_norm_w_va: u64,
    idx_q_norm_b_va: u64,
    idx_k_norm_w_va: u64,
    idx_k_norm_b_va: u64,
    idx_weights_proj: F16Mat,
    n_q_local: u32,
    wo_col_off: u32,
};

pub const DenseFfnWeights = struct {
    ffn_norm_va: u64,
    conn_read_va: u64,
    conn_ret_va: u64,
    conn_write_va: u64,
    w1: Mat,
    w2: Mat,
    inter_local: u32,
    w2_col_off: u32,
};

pub const ShortcutMoeWeights = struct {
    ffn_norm_va: u64,
    conn_read_va: u64,
    conn_ret_va: u64,
    conn_write_va: u64,
    shortcut_read_va: u64,
    shortcut_norm_va: u64,
    gate: F16Mat,
    router_biases_va: u64,
    shared_w1: Mat,
    shared_w2: Mat,
    routed_down: Mat,
    routed_norm_va: u64,
    routed_up: Mat,
    experts: ExpertBank,
    shared_inter_local: u32,
    shared_w2_col_off: u32,
};

pub const BlockWeights = struct {
    block_index: u32,
    src_layer_index: u32,
    attn_kind: cfgm.AttnKind,
    ffn_kind: cfgm.FfnKind,
    gdp_idx: u32,
    dsa_idx: u32,
    moe_idx: u32,
    gdp: ?GdpWeights = null,
    dsa: ?DsaWeights = null,
    dense: ?DenseFfnWeights = null,
    moe: ?ShortcutMoeWeights = null,
};

pub const MtpWeights = struct {
    norm_h_va: u64,
    norm_e_va: u64,
    linear: F16Mat,
    norm_va: u64,
    dsa: DsaWeights,
    moe: ShortcutMoeWeights,
    swap_order: bool = true,
};

pub const VisionBlockWeights = struct {
    attn_norm_va: u64,
    wqkv: F16Mat,
    wo: F16Mat,
    ffn_norm_va: u64,
    w13: F16Mat,
    w2: F16Mat,
};

pub const VisionWeights = struct {
    patch_conv: F16Mat,
    ln_pre_va: u64,
    blocks: []VisionBlockWeights,
    pre_mm_norm_va: u64,
    patch_merger: F16Mat,
    adapter_w_in: F16Mat,
    adapter_w_out: F16Mat,
    hidden_size: u32,
    intermediate_size: u32,
    num_heads: u32,
    head_dim: u32,
    patch_size: u32,
    patch_k_raw: u32,
    patch_k_pad: u32,
    spatial_merge_size: u32,
    max_image_size: u32,
    rope_theta: f32,
    layer_norm_eps: f32,
    projector_gelu_tanh: bool,
    image_token_id: u32,
    image_break_token_id: u32,
    image_end_token_id: u32,
};

pub const Weights = struct {
    mc: model_config.ModelConfig,
    quant_mode: QuantMode,
    blocks_meta: []cfgm.LayerBlock,
    blocks: []BlockWeights,
    tok_embeddings: ?F16Mat = null,
    tok_embeddings_i8: ?RowI8Emb = null,
    wide_readout_logit_va: u64,
    final_norm_va: u64,
    output_local: ?F16Mat = null,
    output_fitq2: ?FitqMat = null,
    vocab_lm_head: ?VocabHeadWeight = null,
    vocab_start: u32,
    vocab_local: u32,
    expert_pager: ?expert_pager.MoeExpertPager = null,
    mtp: ?MtpWeights = null,
    vision: ?VisionWeights = null,
    n_gdp: u32,
    n_dsa: u32,
    n_moe: u32,
    tp_world: u32,
    tp_rank: u32,
    hi2_col_seed: u32,

    pub fn deinit(self: *Weights, allocator: std.mem.Allocator) void {
        if (self.expert_pager) |*ep| ep.deinit();
        if (self.vision) |v| allocator.free(v.blocks);
        allocator.free(self.blocks);
        allocator.free(self.blocks_meta);
    }
};

pub const Kernels = struct {
    // mistral5_ops.hsaco
    wide_embed_init: hal.KernelDesc,
    wide_embed_init_i8: hal.KernelDesc,
    embed_inject: hal.KernelDesc,
    wide_read_rmsnorm: hal.KernelDesc,
    wide_read_rmsnorm_fwht: hal.KernelDesc,
    wide_write: hal.KernelDesc,
    wide_write_steered: hal.KernelDesc,
    vec_add_f32: hal.KernelDesc,
    wide_write_v4: hal.KernelDesc,
    clamped_relu2: hal.KernelDesc,
    clamped_relu2_fwht: hal.KernelDesc,
    layernorm: hal.KernelDesc,
    rmsnorm_add: hal.KernelDesc,
    mtp_prep: hal.KernelDesc,
    gdp_conv4_silu: hal.KernelDesc,
    gdp_conv4_silu_banked: hal.KernelDesc,
    gdp_conv4_silu_2d: hal.KernelDesc,
    gdp_conv_state_commit: hal.KernelDesc,
    gdp_conv4_silu_batch: hal.KernelDesc,
    gdp_step: hal.KernelDesc,
    gdp_step_banked: hal.KernelDesc,
    gdp_step_split: hal.KernelDesc,
    gdp_prefill_prep: hal.KernelDesc,
    gdp_step_prefill: hal.KernelDesc,
    gdp_norm_gate: hal.KernelDesc,
    dsa_kv_commit: hal.KernelDesc,
    dsa_kv_commit_i8: hal.KernelDesc,
    dsa_idx_scores: hal.KernelDesc,
    dsa_idx_scores_i8: hal.KernelDesc,
    dsa_idx_topk: hal.KernelDesc,
    dsa_mqa_decode_splitk: hal.KernelDesc,
    dsa_mqa_decode_splitk_i8: hal.KernelDesc,
    dsa_mqa_decode_4h: hal.KernelDesc,
    dsa_mqa_decode_4h_i8: hal.KernelDesc,
    dsa_mqa_reduce: hal.KernelDesc,
    dsa_mqa_prefill: hal.KernelDesc,
    dsa_mqa_prefill_i8: hal.KernelDesc,
    dsa_kv_resolve_meta: hal.KernelDesc,
    dsa_kv_copy_misses: hal.KernelDesc,
    sigmoid_topk_route: hal.KernelDesc,
    mxfp_moe_sort_1cta: hal.KernelDesc,
    moe_weighted_reduce: hal.KernelDesc,

    // common_ops.hsaco + dense_gemm.hsaco
    dense_gemv: hal.KernelDesc,
    dense_gemv_m8: hal.KernelDesc,
    dense_gemv_smalln: hal.KernelDesc,
    dense_gemm: dense_gemm.Kernels,
    argmax_val: hal.KernelDesc,
    argmax_part: hal.KernelDesc,
    argmax_final: hal.KernelDesc,
    sample_logits: hal.KernelDesc,
    copy_bytes_u32: hal.KernelDesc,

    // hi2_v5.hsaco + hi2_v6_gemm.hsaco + qwen4_moe.hsaco (optional unless HI2 mode)
    v5_fwht_quant: ?hal.KernelDesc = null,
    v5_fwht_quant_multirow: ?hal.KernelDesc = null,
    v6_gemv_a8: ?hal.KernelDesc = null,
    v6_gemv_a8_cta_sk4: ?hal.KernelDesc = null,
    v6_gemv_a8_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_m6: ?hal.KernelDesc = null,
    v6_gemv_a8_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_grouped: ?hal.KernelDesc = null,
    v6_gemv_a8_cid18_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid18_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid18_soa_grouped: ?hal.KernelDesc = null,
    v6_gemv_a8_cid2_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid2_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid2_soa_grouped: ?hal.KernelDesc = null,
    v6_gemv_a8_cid5_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid5_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid5_soa_grouped: ?hal.KernelDesc = null,
    v6_gemv_a8_plain8_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_plain8_soa_m8: ?hal.KernelDesc = null,
    v6_gemm_a8: ?hal.KernelDesc = null,
    v6_gemm_a8_bm16: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64: ?hal.KernelDesc = null,
    v6_gemm_a8_bm32_bn128: ?hal.KernelDesc = null,
    v6_gemm_a8_bm32_bn128_plain8: ?hal.KernelDesc = null,
    v6_gemm_a8_bm32_bn128_cid9: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_plain8: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid9: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid18: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid2: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid5: ?hal.KernelDesc = null,
    qwen4_moe_sort_tiles_1cta: ?hal.KernelDesc = null,
    qwen4_moe_group_small_m: ?hal.KernelDesc = null,
    vocab_head: VocabHeadKernels = .{},
    fitq2: fitq_loader_common.Fitq2Kernels = .{},
    clamped_relu2_fitq2_quant_a8_blk128: ?hal.KernelDesc = null,

    // mxfp_gemm.hsaco
    mxfp4_quant_act_i8: hal.KernelDesc,
    mxfp4_moe_gemv_f16: hal.KernelDesc,
    mxfp4_moe_w4a8_gemv: hal.KernelDesc,
    mxfp4_moe_gemm_f16: hal.KernelDesc,

    // weightle.ss GLP v1-v4 steering kernels (glp_common.hsaco)
    glp: glp_runtime.GlpKernels,
};

pub fn loadKernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    hsaco_dir: []const u8,
) !Kernels {
    return loadKernelsEx(allocator, io, device, dev_idx, hsaco_dir, false);
}

pub fn loadKernelsEx(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    hsaco_dir: []const u8,
    load_fitq2: bool,
) !Kernels {
    const m5_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mistral5_ops.hsaco");
    const common_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "common_ops.hsaco");
    const dgemm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco");
    const mxfp_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mxfp_gemm.hsaco");

    const qmoe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_moe.hsaco");
    const v5_mod = if (!load_fitq2) try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v5.hsaco") else null;
    const v6_mod = if (!load_fitq2) try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v6.hsaco") else null;

    var k = Kernels{
        .wide_embed_init = try device.getKernel(m5_mod, "hix2_mistral5_wide_embed_init_f16"),
        .wide_embed_init_i8 = try device.getKernel(m5_mod, "hix2_mistral5_wide_embed_init_i8"),
        .embed_inject = try device.getKernel(m5_mod, "hix2_mistral5_embed_inject_f16"),
        .wide_read_rmsnorm = try device.getKernel(m5_mod, "hix2_mistral5_wide_read_rmsnorm_f16"),
        .wide_read_rmsnorm_fwht = try device.getKernel(m5_mod, "hix2_mistral5_wide_read_rmsnorm_fwht_i8"),
        .wide_write = try device.getKernel(m5_mod, "hix2_mistral5_wide_write_f16"),
        .wide_write_steered = try device.getKernel(m5_mod, "hix2_mistral5_wide_write_steered_f16"),
        .vec_add_f32 = try device.getKernel(m5_mod, "hix2_mistral5_vec_add_f32"),
        .wide_write_v4 = try device.getKernel(m5_mod, "hix2_mistral5_wide_write_v4_f16"),
        .clamped_relu2 = try device.getKernel(m5_mod, "hix2_mistral5_clamped_relu2_f16"),
        .clamped_relu2_fwht = try device.getKernel(m5_mod, "hix2_mistral5_clamped_relu2_fwht_i8"),
        .layernorm = try device.getKernel(m5_mod, "hix2_mistral5_layernorm_f16"),
        .rmsnorm_add = try device.getKernel(m5_mod, "hix2_mistral5_rmsnorm_add_f16"),
        .mtp_prep = try device.getKernel(m5_mod, "hix2_mistral5_mtp_prep_f16"),
        .gdp_conv4_silu = try device.getKernel(m5_mod, "hix2_mistral5_gdp_conv4_silu_f16"),
        .gdp_conv4_silu_banked = try device.getKernel(m5_mod, "hix2_mistral5_gdp_conv4_silu_banked_f16"),
        .gdp_conv4_silu_2d = try device.getKernel(m5_mod, "hix2_mistral5_gdp_conv4_silu_2d_f16"),
        .gdp_conv_state_commit = try device.getKernel(m5_mod, "hix2_mistral5_gdp_conv_state_commit_f16"),
        .gdp_conv4_silu_batch = try device.getKernel(m5_mod, "hix2_mistral5_gdp_conv4_silu_batch_f16"),
        .gdp_step = try device.getKernel(m5_mod, "hix2_mistral5_gdp_step_f32"),
        .gdp_step_banked = try device.getKernel(m5_mod, "hix2_mistral5_gdp_step_banked_f32"),
        .gdp_step_split = try device.getKernel(m5_mod, "hix2_mistral5_gdp_step_split_f32"),
        .gdp_prefill_prep = try device.getKernel(m5_mod, "hix2_mistral5_gdp_prefill_prep_f32"),
        .gdp_step_prefill = try device.getKernel(m5_mod, "hix2_mistral5_gdp_step_prefill_f32"),
        .gdp_norm_gate = try device.getKernel(m5_mod, "hix2_mistral5_gdp_norm_gate_f16"),
        .dsa_kv_commit = try device.getKernel(m5_mod, "hix2_mistral5_dsa_kv_commit_f16"),
        .dsa_kv_commit_i8 = try device.getKernel(m5_mod, "hix2_mistral5_dsa_kv_commit_i8"),
        .dsa_idx_scores = try device.getKernel(m5_mod, "hix2_mistral5_dsa_idx_scores_f16"),
        .dsa_idx_scores_i8 = try device.getKernel(m5_mod, "hix2_mistral5_dsa_idx_scores_i8"),
        .dsa_idx_topk = try device.getKernel(m5_mod, "hix2_mistral5_dsa_idx_topk_select"),
        .dsa_mqa_decode_splitk = try device.getKernel(m5_mod, "hix2_mistral5_dsa_mqa_decode_splitk_f16"),
        .dsa_mqa_decode_splitk_i8 = try device.getKernel(m5_mod, "hix2_mistral5_dsa_mqa_decode_splitk_i8"),
        .dsa_mqa_decode_4h = try device.getKernel(m5_mod, "hix2_mistral5_dsa_mqa_decode_4h_f16"),
        .dsa_mqa_decode_4h_i8 = try device.getKernel(m5_mod, "hix2_mistral5_dsa_mqa_decode_4h_i8"),
        .dsa_mqa_reduce = try device.getKernel(m5_mod, "hix2_mistral5_dsa_mqa_reduce_f16"),
        .dsa_mqa_prefill = try device.getKernel(m5_mod, "hix2_mistral5_dsa_mqa_prefill_f16"),
        .dsa_mqa_prefill_i8 = try device.getKernel(m5_mod, "hix2_mistral5_dsa_mqa_prefill_i8"),
        .dsa_kv_resolve_meta = try device.getKernel(m5_mod, "hix2_mistral5_dsa_kv_resolve_meta"),
        .dsa_kv_copy_misses = try device.getKernel(m5_mod, "hix2_mistral5_dsa_kv_copy_misses"),
        .sigmoid_topk_route = try device.getKernel(m5_mod, "hix2_mistral5_sigmoid_topk_route"),
        .mxfp_moe_sort_1cta = try device.getKernel(m5_mod, "hix2_mistral5_mxfp_moe_sort_1cta"),
        .moe_weighted_reduce = try device.getKernel(m5_mod, "hix2_mistral5_moe_weighted_reduce_f16"),
        .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
        .dense_gemv_m8 = try device.getKernel(common_mod, "hix2_dense_gemv_f16_m8"),
        .dense_gemv_smalln = try device.getKernel(common_mod, "hix2_dense_gemv_f16_smalln"),
        .dense_gemm = try dense_gemm.Kernels.load(device, dgemm_mod),
        .argmax_val = try device.getKernel(common_mod, "hix2_softcap_argmax_val_f32"),
        .argmax_part = try device.getKernel(common_mod, "hix2_softcap_argmax_part_f32"),
        .argmax_final = try device.getKernel(common_mod, "hix2_softcap_argmax_final_f32"),
        .sample_logits = try device.getKernel(common_mod, "hix2_sample_logits_f32"),
        .copy_bytes_u32 = try device.getKernel(common_mod, "hix2_copy_bytes_u32"),
        .mxfp4_quant_act_i8 = try device.getKernel(mxfp_mod, "hix2_mxfp4_quant_act_i8"),
        .mxfp4_moe_gemv_f16 = try device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemv_f16"),
        .mxfp4_moe_w4a8_gemv = try device.getKernel(mxfp_mod, "hix2_mxfp4_moe_w4a8_gemv"),
        .mxfp4_moe_gemm_f16 = try device.getKernel(mxfp_mod, "hix2_mxfp4_moe_gemm_f16"),
        .glp = try glp_runtime.GlpKernels.load(device, allocator, io, dev_idx, hsaco_dir),
    };
    if (!load_fitq2) {
        const m5_v5 = v5_mod.?;
        const m5_v6 = v6_mod.?;
        k.v5_fwht_quant = try device.getKernel(m5_v5, "hix2_v5_fwht_quant_i8");
        k.v5_fwht_quant_multirow = try device.getKernel(m5_v5, "hix2_v5_fwht_quant_i8_multirow");
        k.v6_gemv_a8 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8");
        k.v6_gemv_a8_cta_sk4 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cta_sk4");
        k.v6_gemv_a8_m4 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_m4");
        k.v6_gemv_a8_m6 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_m6");
        k.v6_gemv_a8_m8 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_m8");
        k.v6_gemv_a8_grouped = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_grouped");
        k.v6_gemv_a8_cid18_soa_m4 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cid18_soa_m4");
        k.v6_gemv_a8_cid18_soa_m8 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cid18_soa_m8");
        k.v6_gemv_a8_cid18_soa_grouped = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cid18_soa_grouped");
        k.v6_gemv_a8_cid2_soa_m4 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cid2_soa_m4");
        k.v6_gemv_a8_cid2_soa_m8 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cid2_soa_m8");
        k.v6_gemv_a8_cid2_soa_grouped = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cid2_soa_grouped");
        k.v6_gemv_a8_cid5_soa_m4 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cid5_soa_m4");
        k.v6_gemv_a8_cid5_soa_m8 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cid5_soa_m8");
        k.v6_gemv_a8_cid5_soa_grouped = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_cid5_soa_grouped");
        k.v6_gemv_a8_plain8_soa_m4 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_plain8_soa_m4");
        k.v6_gemv_a8_plain8_soa_m8 = try device.getKernel(m5_v6, "hix2_v6_gemv_a8_plain8_soa_m8");
        k.v6_gemm_a8 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8");
        k.v6_gemm_a8_bm16 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm16");
        k.v6_gemm_a8_bm64 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm64");
        k.v6_gemm_a8_bm32_bn128 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm32_bn128");
        k.v6_gemm_a8_bm32_bn128_plain8 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm32_bn128_plain8");
        k.v6_gemm_a8_bm32_bn128_cid9 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm32_bn128_cid9");
        k.v6_gemm_a8_bm64_bn128 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm64_bn128");
        k.v6_gemm_a8_bm64_bn128_plain8 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm64_bn128_plain8");
        k.v6_gemm_a8_bm64_bn128_cid9 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm64_bn128_cid9");
        k.v6_gemm_a8_bm64_bn128_cid18 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm64_bn128_cid18");
        k.v6_gemm_a8_bm64_bn128_cid2 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm64_bn128_cid2");
        k.v6_gemm_a8_bm64_bn128_cid5 = try device.getKernel(m5_v6, "hix2_v6_gemm_a8_bm64_bn128_cid5");
    } else {
        k.fitq2 = try fitq_loader_common.Fitq2Kernels.load(allocator, io, device, dev_idx, hsaco_dir);
        const fitq2_mod = hal.ModuleHandle{ .dev_idx = dev_idx, .idx = k.fitq2.quant_a8_blk128.module_idx };
        k.clamped_relu2_fitq2_quant_a8_blk128 = device.getKernel(fitq2_mod, "hix2_clamped_relu2_fitq2_quant_a8_blk128") catch null;
    }
    k.qwen4_moe_sort_tiles_1cta = try device.getKernel(qmoe_mod, "hix2_qwen4_moe_sort_tiles_1cta");
    k.qwen4_moe_group_small_m = try device.getKernel(qmoe_mod, "hix2_qwen4_moe_group_small_m");
    k.vocab_head = if (!load_fitq2)
        (if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "vocab_head.hsaco")) |vh_mod| .{
            .loaded = true,
            .quant_a16 = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_quant_a16"),
            .nt1_stage = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_nt1_stage"),
            .nt2_stage = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_nt2_stage"),
            .nt3_scatter = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_nt3_scatter"),
            .nt4_scatter = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_nt4_scatter"),
            .gather = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_gather"),
        } else |_| .{})
    else
        .{};
    return k;
}

pub const KV_BLOCK_SIZE: u32 = abi.HIX2_M5_KV_BLOCK_SIZE;
pub const KvCacheMode = kv_pager.KvCacheMode;

pub inline fn kvDsaLayerBytesPerToken(mode: KvCacheMode, head_dim: u64, idx_dim: u64) u64 {
    return switch (mode) {
        .fp16 => head_dim * 2 + head_dim * 2 + idx_dim * 2,
        .int8_per32 => (head_dim + (head_dim / 32) * 2) * 2 + (idx_dim + (idx_dim / 32) * 2),
    };
}

pub inline fn kvPoolBlockBytes(mode: KvCacheMode, dim: u64) u64 {
    return switch (mode) {
        .fp16 => @as(u64, KV_BLOCK_SIZE) * dim * 2,
        .int8_per32 => @as(u64, KV_BLOCK_SIZE) * (dim + (dim / 32) * 2),
    };
}

pub inline fn isKvO1Tier0Active(kv_o1: ?kv_o1_mod.KvO1EngineOptions) bool {
    const ko = kv_o1 orelse return false;
    return ko.mode == .active_fuse;
}

/// Maps Mistral-5 DSA KV cache mode to `Hix2KvO1FwDeltaKvBlockArgs.kv_mode`.
/// Note Mistral-5 INT8 uses planar symmetric-f16 (`KV_MODE_INT8_PLANAR_SYM = 2`),
/// NOT Glimmer's packed affine (`KV_MODE_INT8_PER32 = 1`).
pub inline fn kvO1BlockMode(kv_mode: KvCacheMode) u32 {
    return switch (kv_mode) {
        .fp16 => kv_o1_mod.KV_MODE_FP16,
        .int8_per32 => kv_o1_mod.KV_MODE_INT8_PLANAR_SYM,
    };
}

pub const SeqState = struct {
    max_seq_len: u32,
    n_gdp: u32,
    n_heads_local: u32,
    n_gdp_banks: u32 = GDP_BANKS,

    // Per-GDP-layer banked states (n_gdp_banks in 1..MAX_GDP_BANKS for speculative verification + zero recompute rollback)
    gdp_conv_q_banks: []align(64) [MAX_GDP_BANKS]u64,
    gdp_conv_k_banks: []align(64) [MAX_GDP_BANKS]u64,
    gdp_conv_v_banks: []align(64) [MAX_GDP_BANKS]u64,
    gdp_state_banks: []align(64) [MAX_GDP_BANKS]u64,
    gdp_bank_offsets: [MAX_GDP_BANKS]u64 = @splat(0),
    gdp_bank_bytes: usize = 0,

    // Paged DSA/MTP block table (`u32[ceil(max_seq_len / KV_BLOCK_SIZE)]`)
    block_table_va: u64 = 0,
    block_table_offset: u64 = 0,
    mtp_pending_h_va: u64 = 0,

    // GPU-resident pos counter (`u32`) for AQL graph decode
    pos_gpu_va: u64 = 0,

    pub fn deinit(self: *SeqState, allocator: std.mem.Allocator) void {
        allocator.free(self.gdp_conv_q_banks);
        allocator.free(self.gdp_conv_k_banks);
        allocator.free(self.gdp_conv_v_banks);
        allocator.free(self.gdp_state_banks);
    }
};

pub const SeqSlot = struct {
    ranks: [MAX_TP_WORLD]SeqState = undefined,
    n_ranks: u32 = 1,
    slot_idx: usize = 0,
    pos: u32 = 0,
    active_bank: u32 = 0,
    has_mtp_pending: bool = false,
    steer_alpha: ?f32 = null,
    blocks: std.ArrayList(u32) = .empty,
    uploaded_blocks: u32 = 0,

    pub fn deinit(self: *SeqSlot, allocator: std.mem.Allocator) void {
        self.blocks.deinit(allocator);
        for (0..self.n_ranks) |ri| {
            self.ranks[ri].deinit(allocator);
        }
    }
};

pub fn glpHookTable(mc: *const model_config.ModelConfig) glp_runtime.GlpHookTable {
    const s_cnt: u32 = mc.wide_residual_streams;
    return .{
        .model_name = "mistral5",
        .supported_hooks_mask = glp.HookPoint.residual_stream_post_layer.bit() |
            glp.HookPoint.attn_out_pre_residual.bit() |
            glp.HookPoint.ffn_out_pre_residual.bit(),
        .default_hook = .residual_stream_post_layer,
        .hidden_size = mc.hidden_size,
        .hc_count = s_cnt,
        .is_hc_model = (s_cnt > 1),
        .supports_companion_attn_writer = false,
        .suppresses_next_layer_norm_fuse = false,
    };
}

pub const Mistral5SteerRuntime = struct {
    allocator: std.mem.Allocator,
    plan: glp.SteeringPlan,
    default_alpha: f32,
    host_tok_alphas: []f32,
    ranks: [MAX_TP_WORLD]glp_runtime.GlpRuntime = undefined,
    allocated_ranks: [MAX_TP_WORLD]bool = @splat(false),
    tp_world: u32,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        mc: *const model_config.ModelConfig,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        dev_indices: []const u32,
        rank_glp_kernels: []const glp_runtime.GlpKernels,
        mem_kind: hal.MemKind,
        max_batch_tokens: u32,
    ) !Mistral5SteerRuntime {
        const tp_world: u32 = @intCast(rank_glp_kernels.len);
        const filter_opt: ?[]bool = if (steer_layers) |ls|
            try glp.parseLayerFilter(allocator, ls, mc.num_hidden_layers)
        else
            null;
        defer if (filter_opt) |lf| allocator.free(lf);

        const table = glpHookTable(mc);
        var owned_by_rt = false;
        var plan = try glp.loadFromFile(allocator, io, steer_file, table.loadOptions(
            mc.num_hidden_layers,
            steer_allow_hook_mismatch,
            filter_opt,
        ));
        errdefer if (!owned_by_rt) plan.deinit();
        try table.validatePlan(&plan);

        const default_alpha: f32 = steer_alpha orelse plan.alpha_default;
        plan.alpha_default = default_alpha;
        const max_m: usize = @max(@as(usize, max_batch_tokens), 64);
        const host_tok_alphas = try allocator.alloc(f32, max_m);
        errdefer if (!owned_by_rt) allocator.free(host_tok_alphas);
        @memset(host_tok_alphas, default_alpha);

        var rt = Mistral5SteerRuntime{
            .allocator = allocator,
            .plan = plan,
            .default_alpha = default_alpha,
            .host_tok_alphas = host_tok_alphas,
            .tp_world = tp_world,
        };
        owned_by_rt = true;
        errdefer rt.deinit();

        for (0..tp_world) |r| {
            rt.ranks[r] = try glp_runtime.GlpRuntime.initEx(
                allocator,
                device,
                dev_indices[r],
                rank_glp_kernels[r],
                &rt.plan,
                @intCast(max_m),
                mem_kind,
            );
            rt.allocated_ranks[r] = true;
        }
        return rt;
    }

    pub fn deinit(self: *Mistral5SteerRuntime) void {
        for (0..self.tp_world) |r| {
            if (self.allocated_ranks[r]) {
                self.ranks[r].deinit();
                self.allocated_ranks[r] = false;
            }
        }
        self.allocator.free(self.host_tok_alphas);
        self.plan.deinit();
    }

    pub fn cacheSalt(self: *const Mistral5SteerRuntime, req_alpha: ?f32, req_layer_mask: ?[2]u64) u128 {
        return self.ranks[0].cacheSalt(req_alpha, req_layer_mask);
    }

    pub fn prepareStepSlices(
        self: *Mistral5SteerRuntime,
        tok_alphas: []const f32,
        tok_layer_masks: ?[]const [2]u64,
        out_ctxs: *[MAX_TP_WORLD]glp_runtime.GlpStepCtx,
    ) !void {
        for (0..self.tp_world) |r| {
            out_ctxs[r] = try self.ranks[r].prepareStepSlices(tok_alphas, tok_layer_masks);
        }
    }
};
