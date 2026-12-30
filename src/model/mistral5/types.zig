//! Kernel descriptors, weight types, sharding metadata, and per-sequence state
//! for Mistral-5-Nano (`Mistral5ForCausalLM`, `95B-A7B`) in both HI2 v6.2 and Native MXFP4.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const kernel_bundle = @import("../../hal/kernel_bundle.zig");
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
    dsa_kv_commit_rkv: ?hal.KernelDesc = null,
    dsa_idx_scores_rkv_8b: ?hal.KernelDesc = null,
    dsa_idx_scores_rkv_6b: ?hal.KernelDesc = null,
    dsa_idx_scores_rkv_5b: ?hal.KernelDesc = null,
    dsa_idx_scores_rkv_4b: ?hal.KernelDesc = null,
    dsa_mqa_decode_rkv_8b: ?hal.KernelDesc = null,
    dsa_mqa_prefill_rkv_8b: ?hal.KernelDesc = null,
    dsa_mqa_decode_rkv_6b: ?hal.KernelDesc = null,
    dsa_mqa_prefill_rkv_6b: ?hal.KernelDesc = null,
    dsa_mqa_decode_rkv_5b: ?hal.KernelDesc = null,
    dsa_mqa_prefill_rkv_5b: ?hal.KernelDesc = null,
    dsa_mqa_decode_rkv_4b: ?hal.KernelDesc = null,
    dsa_mqa_prefill_rkv_4b: ?hal.KernelDesc = null,
    dsa_mqa_decode_rkv_hi4: ?hal.KernelDesc = null,
    dsa_mqa_prefill_rkv_hi4: ?hal.KernelDesc = null,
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

pub fn loadFitq2Into(
    k: *Kernels,
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    hsaco_dir: []const u8,
) !void {
    k.fitq2 = try fitq_loader_common.Fitq2Kernels.load(allocator, io, device, dev_idx, hsaco_dir);
    const fitq2_mod = hal.ModuleHandle{ .dev_idx = dev_idx, .idx = k.fitq2.quant_a8_blk128.module_idx };
    try kernel_bundle.loadOptionalInto(k, device, fitq2_mod, .{
        .clamped_relu2_fitq2_quant_a8_blk128 = "hix2_clamped_relu2_fitq2_quant_a8_blk128",
    }, .require_on_rocm);
}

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
    const m5_rkv_mod_opt: ?hal.ModuleHandle = device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mistral5_rkv_dsa.hsaco") catch null;
    const common_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "common_ops.hsaco");
    const dgemm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco");
    const mxfp_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mxfp_gemm.hsaco");

    const qmoe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_moe.hsaco");
    const v5_mod = if (!load_fitq2) try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v5.hsaco") else null;
    const v6_mod = if (!load_fitq2) try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v6.hsaco") else null;

    var k: Kernels = undefined;
    {
        const info = @typeInfo(Kernels).@"struct";
        inline for (info.field_names, info.field_types) |fname, FType| {
            if (@typeInfo(FType) == .optional) @field(k, fname) = null;
        }
    }
    k.vocab_head = .{};
    k.fitq2 = .{};

    try kernel_bundle.loadRequiredInto(&k, device, m5_mod, .{
        .wide_embed_init = "hix2_mistral5_wide_embed_init_f16",
        .wide_embed_init_i8 = "hix2_mistral5_wide_embed_init_i8",
        .embed_inject = "hix2_mistral5_embed_inject_f16",
        .wide_read_rmsnorm = "hix2_mistral5_wide_read_rmsnorm_f16",
        .wide_read_rmsnorm_fwht = "hix2_mistral5_wide_read_rmsnorm_fwht_i8",
        .wide_write = "hix2_mistral5_wide_write_f16",
        .wide_write_steered = "hix2_mistral5_wide_write_steered_f16",
        .vec_add_f32 = "hix2_mistral5_vec_add_f32",
        .wide_write_v4 = "hix2_mistral5_wide_write_v4_f16",
        .clamped_relu2 = "hix2_mistral5_clamped_relu2_f16",
        .clamped_relu2_fwht = "hix2_mistral5_clamped_relu2_fwht_i8",
        .layernorm = "hix2_mistral5_layernorm_f16",
        .rmsnorm_add = "hix2_mistral5_rmsnorm_add_f16",
        .mtp_prep = "hix2_mistral5_mtp_prep_f16",
        .gdp_conv4_silu = "hix2_mistral5_gdp_conv4_silu_f16",
        .gdp_conv4_silu_banked = "hix2_mistral5_gdp_conv4_silu_banked_f16",
        .gdp_conv4_silu_2d = "hix2_mistral5_gdp_conv4_silu_2d_f16",
        .gdp_conv_state_commit = "hix2_mistral5_gdp_conv_state_commit_f16",
        .gdp_conv4_silu_batch = "hix2_mistral5_gdp_conv4_silu_batch_f16",
        .gdp_step = "hix2_mistral5_gdp_step_f32",
        .gdp_step_banked = "hix2_mistral5_gdp_step_banked_f32",
        .gdp_step_split = "hix2_mistral5_gdp_step_split_f32",
        .gdp_prefill_prep = "hix2_mistral5_gdp_prefill_prep_f32",
        .gdp_step_prefill = "hix2_mistral5_gdp_step_prefill_f32",
        .gdp_norm_gate = "hix2_mistral5_gdp_norm_gate_f16",
        .dsa_kv_commit = "hix2_mistral5_dsa_kv_commit_f16",
        .dsa_kv_commit_i8 = "hix2_mistral5_dsa_kv_commit_i8",
        .dsa_idx_scores = "hix2_mistral5_dsa_idx_scores_f16",
        .dsa_idx_scores_i8 = "hix2_mistral5_dsa_idx_scores_i8",
        .dsa_idx_topk = "hix2_mistral5_dsa_idx_topk_select",
        .dsa_mqa_decode_splitk = "hix2_mistral5_dsa_mqa_decode_splitk_f16",
        .dsa_mqa_decode_splitk_i8 = "hix2_mistral5_dsa_mqa_decode_splitk_i8",
        .dsa_mqa_decode_4h = "hix2_mistral5_dsa_mqa_decode_4h_f16",
        .dsa_mqa_decode_4h_i8 = "hix2_mistral5_dsa_mqa_decode_4h_i8",
        .dsa_mqa_reduce = "hix2_mistral5_dsa_mqa_reduce_f16",
        .dsa_mqa_prefill = "hix2_mistral5_dsa_mqa_prefill_f16",
        .dsa_mqa_prefill_i8 = "hix2_mistral5_dsa_mqa_prefill_i8",
        .dsa_kv_resolve_meta = "hix2_mistral5_dsa_kv_resolve_meta",
        .dsa_kv_copy_misses = "hix2_mistral5_dsa_kv_copy_misses",
        .sigmoid_topk_route = "hix2_mistral5_sigmoid_topk_route",
        .mxfp_moe_sort_1cta = "hix2_mistral5_mxfp_moe_sort_1cta",
        .moe_weighted_reduce = "hix2_mistral5_moe_weighted_reduce_f16",
    });
    if (m5_rkv_mod_opt) |rm| {
        k.dsa_kv_commit_rkv = device.getKernel(rm, "hix2_mistral5_dsa_kv_commit_rkv") catch null;
        k.dsa_idx_scores_rkv_8b = device.getKernel(rm, "hix2_mistral5_dsa_idx_scores_rkv_8b") catch null;
        k.dsa_idx_scores_rkv_6b = device.getKernel(rm, "hix2_mistral5_dsa_idx_scores_rkv_6b") catch null;
        k.dsa_idx_scores_rkv_5b = device.getKernel(rm, "hix2_mistral5_dsa_idx_scores_rkv_5b") catch null;
        k.dsa_idx_scores_rkv_4b = device.getKernel(rm, "hix2_mistral5_dsa_idx_scores_rkv_4b") catch null;
        k.dsa_mqa_decode_rkv_8b = device.getKernel(rm, "hix2_mistral5_dsa_mqa_decode_rkv_8b") catch null;
        k.dsa_mqa_prefill_rkv_8b = device.getKernel(rm, "hix2_mistral5_dsa_mqa_prefill_rkv_8b") catch null;
        k.dsa_mqa_decode_rkv_6b = device.getKernel(rm, "hix2_mistral5_dsa_mqa_decode_rkv_6b") catch null;
        k.dsa_mqa_prefill_rkv_6b = device.getKernel(rm, "hix2_mistral5_dsa_mqa_prefill_rkv_6b") catch null;
        k.dsa_mqa_decode_rkv_5b = device.getKernel(rm, "hix2_mistral5_dsa_mqa_decode_rkv_5b") catch null;
        k.dsa_mqa_prefill_rkv_5b = device.getKernel(rm, "hix2_mistral5_dsa_mqa_prefill_rkv_5b") catch null;
        k.dsa_mqa_decode_rkv_4b = device.getKernel(rm, "hix2_mistral5_dsa_mqa_decode_rkv_4b") catch null;
        k.dsa_mqa_prefill_rkv_4b = device.getKernel(rm, "hix2_mistral5_dsa_mqa_prefill_rkv_4b") catch null;
        k.dsa_mqa_decode_rkv_hi4 = device.getKernel(rm, "hix2_mistral5_dsa_mqa_decode_rkv_hi4") catch null;
        k.dsa_mqa_prefill_rkv_hi4 = device.getKernel(rm, "hix2_mistral5_dsa_mqa_prefill_rkv_hi4") catch null;
    }
    try kernel_bundle.loadRequiredInto(&k, device, common_mod, .{
        .dense_gemv = "hix2_dense_gemv_f16",
        .dense_gemv_m8 = "hix2_dense_gemv_f16_m8",
        .dense_gemv_smalln = "hix2_dense_gemv_f16_smalln",
        .argmax_val = "hix2_softcap_argmax_val_f32",
        .argmax_part = "hix2_softcap_argmax_part_f32",
        .argmax_final = "hix2_softcap_argmax_final_f32",
        .sample_logits = "hix2_sample_logits_f32",
        .copy_bytes_u32 = "hix2_copy_bytes_u32",
    });
    try kernel_bundle.loadRequiredInto(&k, device, mxfp_mod, .{
        .mxfp4_quant_act_i8 = "hix2_mxfp4_quant_act_i8",
        .mxfp4_moe_gemv_f16 = "hix2_mxfp4_moe_gemv_f16",
        .mxfp4_moe_w4a8_gemv = "hix2_mxfp4_moe_w4a8_gemv",
        .mxfp4_moe_gemm_f16 = "hix2_mxfp4_moe_gemm_f16",
    });
    k.dense_gemm = try dense_gemm.Kernels.load(device, dgemm_mod);
    k.glp = try glp_runtime.GlpKernels.load(device, allocator, io, dev_idx, hsaco_dir);
    if (!load_fitq2) {
        try kernel_bundle.loadOptionalInto(&k, device, v5_mod.?, .{
            .v5_fwht_quant = "hix2_v5_fwht_quant_i8",
            .v5_fwht_quant_multirow = "hix2_v5_fwht_quant_i8_multirow",
        }, .require_on_rocm);
        try kernel_bundle.loadOptionalInto(&k, device, v6_mod.?, .{
            .v6_gemv_a8 = "hix2_v6_gemv_a8",
            .v6_gemv_a8_cta_sk4 = "hix2_v6_gemv_a8_cta_sk4",
            .v6_gemv_a8_m4 = "hix2_v6_gemv_a8_m4",
            .v6_gemv_a8_m6 = "hix2_v6_gemv_a8_m6",
            .v6_gemv_a8_m8 = "hix2_v6_gemv_a8_m8",
            .v6_gemv_a8_grouped = "hix2_v6_gemv_a8_grouped",
            .v6_gemv_a8_cid18_soa_m4 = "hix2_v6_gemv_a8_cid18_soa_m4",
            .v6_gemv_a8_cid18_soa_m8 = "hix2_v6_gemv_a8_cid18_soa_m8",
            .v6_gemv_a8_cid18_soa_grouped = "hix2_v6_gemv_a8_cid18_soa_grouped",
            .v6_gemv_a8_cid2_soa_m4 = "hix2_v6_gemv_a8_cid2_soa_m4",
            .v6_gemv_a8_cid2_soa_m8 = "hix2_v6_gemv_a8_cid2_soa_m8",
            .v6_gemv_a8_cid2_soa_grouped = "hix2_v6_gemv_a8_cid2_soa_grouped",
            .v6_gemv_a8_cid5_soa_m4 = "hix2_v6_gemv_a8_cid5_soa_m4",
            .v6_gemv_a8_cid5_soa_m8 = "hix2_v6_gemv_a8_cid5_soa_m8",
            .v6_gemv_a8_cid5_soa_grouped = "hix2_v6_gemv_a8_cid5_soa_grouped",
            .v6_gemv_a8_plain8_soa_m4 = "hix2_v6_gemv_a8_plain8_soa_m4",
            .v6_gemv_a8_plain8_soa_m8 = "hix2_v6_gemv_a8_plain8_soa_m8",
            .v6_gemm_a8 = "hix2_v6_gemm_a8",
            .v6_gemm_a8_bm16 = "hix2_v6_gemm_a8_bm16",
            .v6_gemm_a8_bm64 = "hix2_v6_gemm_a8_bm64",
            .v6_gemm_a8_bm32_bn128 = "hix2_v6_gemm_a8_bm32_bn128",
            .v6_gemm_a8_bm32_bn128_plain8 = "hix2_v6_gemm_a8_bm32_bn128_plain8",
            .v6_gemm_a8_bm32_bn128_cid9 = "hix2_v6_gemm_a8_bm32_bn128_cid9",
            .v6_gemm_a8_bm64_bn128 = "hix2_v6_gemm_a8_bm64_bn128",
            .v6_gemm_a8_bm64_bn128_plain8 = "hix2_v6_gemm_a8_bm64_bn128_plain8",
            .v6_gemm_a8_bm64_bn128_cid9 = "hix2_v6_gemm_a8_bm64_bn128_cid9",
            .v6_gemm_a8_bm64_bn128_cid18 = "hix2_v6_gemm_a8_bm64_bn128_cid18",
            .v6_gemm_a8_bm64_bn128_cid2 = "hix2_v6_gemm_a8_bm64_bn128_cid2",
            .v6_gemm_a8_bm64_bn128_cid5 = "hix2_v6_gemm_a8_bm64_bn128_cid5",
        }, .require_on_rocm);
    } else {
        try loadFitq2Into(&k, allocator, io, device, dev_idx, hsaco_dir);
    }
    try kernel_bundle.loadOptionalInto(&k, device, qmoe_mod, .{
        .qwen4_moe_sort_tiles_1cta = "hix2_qwen4_moe_sort_tiles_1cta",
        .qwen4_moe_group_small_m = "hix2_qwen4_moe_group_small_m",
    }, .require_on_rocm);
    if (!load_fitq2) {
        if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "vocab_head.hsaco")) |vh_mod| {
            k.vocab_head.loaded = true;
            try kernel_bundle.loadRequiredInto(&k.vocab_head, device, vh_mod, .{
                .quant_a16 = "hix2_kir_vocab_lm_head_quant_a16",
                .nt1_stage = "hix2_kir_vocab_lm_head_nt1_stage",
                .nt2_stage = "hix2_kir_vocab_lm_head_nt2_stage",
                .nt3_scatter = "hix2_kir_vocab_lm_head_nt3_scatter",
                .nt4_scatter = "hix2_kir_vocab_lm_head_nt4_scatter",
                .gather = "hix2_kir_vocab_lm_head_gather",
            });
        } else |_| {}
    }
    return k;
}

pub const KV_BLOCK_SIZE: u32 = abi.HIX2_M5_KV_BLOCK_SIZE;
pub const KvCacheMode = kv_pager.KvCacheMode;
pub const DSA_RKV_SINK_ROWS: u32 = 4;
pub const DSA_RKV_WIN_CAP: u32 = 32;

/// Self-verifying exact-FP16 [S4+W32] side-slot + u32 tags bytes per (dsa_layer, seq) for MQA (h_kv=1).
pub inline fn dsaRkvSideSlotBytes(head_dim: u64) usize {
    const n_slots: usize = @intCast(DSA_RKV_SINK_ROWS + DSA_RKV_WIN_CAP);
    const kv_bytes: usize = 2 * n_slots * @as(usize, @intCast(head_dim)) * 2;
    const tag_bytes: usize = n_slots * @sizeOf(u32);
    return std.mem.alignForward(usize, kv_bytes + tag_bytes, 256);
}

pub inline fn kvDsaLayerBytesPerToken(mode: KvCacheMode, head_dim: u64, idx_dim: u64) u64 {
    return switch (mode) {
        .fp16 => head_dim * 2 + head_dim * 2 + idx_dim * 2,
        .int8_per32 => (head_dim + (head_dim / 32) * 2) * 2 + (idx_dim + (idx_dim / 32) * 2),
        else => kv_pager.headRecordBytesK(mode, @intCast(head_dim)) +
            kv_pager.headRecordBytesV(mode, @intCast(head_dim)) +
            kv_pager.mlaLatentRecordBytes(mode, @intCast(idx_dim)),
    };
}

pub inline fn kvPoolBlockBytesK(mode: KvCacheMode, dim: u64) u64 {
    return switch (mode) {
        .fp16 => @as(u64, KV_BLOCK_SIZE) * dim * 2,
        .int8_per32 => @as(u64, KV_BLOCK_SIZE) * (dim + (dim / 32) * 2),
        else => @as(u64, KV_BLOCK_SIZE) * kv_pager.headRecordBytesK(mode, @intCast(dim)),
    };
}

pub inline fn kvPoolBlockBytesV(mode: KvCacheMode, dim: u64) u64 {
    return switch (mode) {
        .fp16 => @as(u64, KV_BLOCK_SIZE) * dim * 2,
        .int8_per32 => @as(u64, KV_BLOCK_SIZE) * (dim + (dim / 32) * 2),
        else => @as(u64, KV_BLOCK_SIZE) * kv_pager.headRecordBytesV(mode, @intCast(dim)),
    };
}

pub inline fn kvPoolBlockBytes(mode: KvCacheMode, dim: u64) u64 {
    return switch (mode) {
        .fp16 => @as(u64, KV_BLOCK_SIZE) * dim * 2,
        .int8_per32 => @as(u64, KV_BLOCK_SIZE) * (dim + (dim / 32) * 2),
        else => @as(u64, KV_BLOCK_SIZE) * kv_pager.mlaLatentRecordBytes(mode, @intCast(dim)),
    };
}

test "mistral5 kvPoolBlockBytesK/V matches asymmetric hi2-5b kvDsaLayerBytesPerToken" {
    const t = std.testing;
    const kb = kvPoolBlockBytesK(.hi2_5b, 128);
    const vb = kvPoolBlockBytesV(.hi2_5b, 128);
    const ikb = kvPoolBlockBytes(.hi2_5b, 128);
    try t.expectEqual(@as(u64, KV_BLOCK_SIZE) * 104, kb);
    try t.expectEqual(@as(u64, KV_BLOCK_SIZE) * 72, vb);
    try t.expectEqual(@as(u64, KV_BLOCK_SIZE) * 88, ikb);
    try t.expectEqual(@as(u64, KV_BLOCK_SIZE) * kvDsaLayerBytesPerToken(.hi2_5b, 128, 128), kb + vb + ikb);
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
        else => @backingInt(kv_mode),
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

pub fn wideWriteGlpFlagsForMode(mode: glp.Mode) u32 {
    return if (mode.isV5()) abi.HIX2_M5_WIDE_WRITE_GLP_ALLOW_ZERO_ALPHA else 0;
}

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
        stage_opt: ?@import("../../sched/pp_plan.zig").StageSlice,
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

        const layer_start: u32 = if (stage_opt) |st| st.layer_start else 0;
        const layer_end: u32 = if (stage_opt) |st| st.layer_end else mc.num_hidden_layers;
        for (0..tp_world) |r| {
            rt.ranks[r] = try glp_runtime.GlpRuntime.initSliceEx(
                allocator,
                device,
                dev_indices[r],
                rank_glp_kernels[r],
                &rt.plan,
                layer_start,
                layer_end,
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

test "Mistral5 Metal 4 FITQ 2.0 loads clamped_relu2_fitq2_quant_a8_blk128 and matches CPU oracle" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const io = std.testing.io;
    const metallib_dir = "zig-out/metallib";
    std.Io.Dir.cwd().access(io, metallib_dir ++ "/fitq2_metal.metallib", .{}) catch return error.SkipZigTest;

    const a = std.testing.allocator;
    const metal_hal = @import("../../hal/metal_hal.zig");
    const mctx = try metal_hal.MetalHal.create(a);
    const dev = mctx.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    var k: Kernels = std.mem.zeroes(Kernels);
    k.clamped_relu2_fitq2_quant_a8_blk128 = null;
    try loadFitq2Into(&k, a, io, dev, 0, metallib_dir);
    try std.testing.expect(k.fitq2.loaded);
    const crelu_k = k.clamped_relu2_fitq2_quant_a8_blk128 orelse return error.MissingKernelSymbol;

    const M: u32 = 3;
    const K: u32 = 256;
    const k_blk: u32 = K / 128;
    const x_h = try a.alloc(u16, M * K);
    defer a.free(x_h);
    for (0..K) |c| {
        const v0: f32 = if ((c % 7) == 0) -3.5 else if ((c % 11) == 0) 64.0 else @as(f32, @floatFromInt(@as(i32, @intCast(c % 19)) - 9)) * 0.75;
        x_h[0 * K + c] = @bitCast(@as(f16, @floatCast(v0)));
        x_h[1 * K + c] = @bitCast(@as(f16, @floatCast(-@as(f32, @floatFromInt(c + 1)) * 0.1)));
        x_h[2 * K + c] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(c % 13)) * 0.5 - 1.5)));
    }
    var signs: [K / 32]u32 = undefined;
    for (&signs, 0..) |*sw, i| sw.* = 0xA5C3_3C5A +% @as(u32, @intCast(i)) *% 0x9E37_79B9;

    var arena = try arena_mod.VramArena.init(dev, 0, 1024 * 1024, .device_cached);
    defer arena.deinit(dev);
    const x_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(x_h), 256);
    const sig_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(&signs), 256);
    const i8_d = try arena.alloc(M * K, 256);
    const sc_d = try arena.alloc(M * k_blk * 4, 256);
    const sum_d = try arena.alloc(M * k_blk * 4, 256);

    const got_i8 = try a.alloc(i8, M * K);
    defer a.free(got_i8);
    const got_sc = try a.alloc(f32, M * k_blk);
    defer a.free(got_sc);
    const got_sum = try a.alloc(i32, M * k_blk);
    defer a.free(got_sum);
    const scratch = try a.alloc(f32, K);
    defer a.free(scratch);

    for ([_]f32{ 0.0, 16.0 }) |clamp_scale| {
        for ([_]u32{ 1, 128, 256 }) |rot_in| {
            const args = abi.Hix2FitqQuantA8Blk128Args{
                .x_va = x_d.va,
                .sign_in_va = if (rot_in > 1) sig_d.va else 0,
                .out_i8_va = i8_d.va,
                .out_sc_va = sc_d.va,
                .out_sum_va = sum_d.va,
                .n_rows = M,
                .k_cols = K,
                .rot_in = rot_in,
                .x_stride = 0,
                .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
                ._pad = @bitCast(clamp_scale),
            };
            try dev.submitKernelEx(q, crelu_k, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), &sig, .{});
            try dev.waitSignal(q, &sig, 5_000_000_000);
            try arena.copyOut(dev, std.mem.sliceAsBytes(got_i8), i8_d);
            try arena.copyOut(dev, std.mem.sliceAsBytes(got_sc), sc_d);
            try arena.copyOut(dev, std.mem.sliceAsBytes(got_sum), sum_d);

            // Row 1 is strictly negative => zero block.
            for (0..k_blk) |kb| {
                try std.testing.expectEqual(@as(f32, 0.0), got_sc[1 * k_blk + kb]);
                try std.testing.expectEqual(@as(i32, 0), got_sum[1 * k_blk + kb]);
            }
            // Compare every element against CPU oracle.
            for (0..M) |r| {
                for (0..K) |c| {
                    const xf: f32 = @floatCast(@as(f16, @bitCast(x_h[r * K + c])));
                    var v: f32 = if (xf <= 0.0) 0.0 else blk: {
                        const z = if (clamp_scale > 0.0) clamp_scale * std.math.tanh(xf / clamp_scale) else xf;
                        break :blk z * z;
                    };
                    if (rot_in > 1 and ((signs[c >> 5] >> @intCast(c & 31)) & 1) != 0) v = -v;
                    scratch[c] = v;
                }
                if (rot_in > 1) {
                    var c0: usize = 0;
                    while (c0 < K) : (c0 += rot_in) {
                        var len: usize = 1;
                        while (len < rot_in) : (len <<= 1) {
                            var i: usize = 0;
                            while (i < rot_in) : (i += len << 1) {
                                for (0..len) |j| {
                                    const u = scratch[c0 + i + j];
                                    const w = scratch[c0 + i + j + len];
                                    scratch[c0 + i + j] = u + w;
                                    scratch[c0 + i + j + len] = u - w;
                                }
                            }
                        }
                        const inv = 1.0 / @sqrt(@as(f32, @floatFromInt(rot_in)));
                        for (0..rot_in) |i| scratch[c0 + i] *= inv;
                    }
                }
                for (0..k_blk) |kb| {
                    var amax: f32 = 0.0;
                    for (0..128) |i| amax = @max(amax, @abs(scratch[kb * 128 + i]));
                    const ref_sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                    try std.testing.expectApproxEqAbs(ref_sc, got_sc[r * k_blk + kb], 1.0e-4);
                    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                    for (0..128) |i| {
                        const rq: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(scratch[kb * 128 + i] * inv))), -127, 127);
                        try std.testing.expect(@abs(@as(i32, got_i8[r * K + kb * 128 + i]) - rq) <= 1);
                    }
                }
            }
        }
    }
}

test "Mistral5 Hix2Mistral5WideWriteGlpArgs ABI and GLP v5 zero-alpha flag policy" {
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(abi.Hix2Mistral5WideWriteGlpArgs));
    try std.testing.expectEqual(@as(usize, 88), @offsetOf(abi.Hix2Mistral5WideWriteGlpArgs, "flags"));
    try std.testing.expectEqual(@as(usize, 92), @offsetOf(abi.Hix2Mistral5WideWriteGlpArgs, "pad"));
    try std.testing.expectEqual(@as(u32, 0), wideWriteGlpFlagsForMode(.add));
    try std.testing.expectEqual(@as(u32, 0), wideWriteGlpFlagsForMode(.project));
    try std.testing.expectEqual(
        @as(u32, abi.HIX2_M5_WIDE_WRITE_GLP_ALLOW_ZERO_ALPHA),
        wideWriteGlpFlagsForMode(.set),
    );
    try std.testing.expectEqual(
        @as(u32, abi.HIX2_M5_WIDE_WRITE_GLP_ALLOW_ZERO_ALPHA),
        wideWriteGlpFlagsForMode(.basis),
    );
}
