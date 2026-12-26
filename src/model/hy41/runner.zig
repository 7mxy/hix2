//! Hy4.1-Flash-INT4 + DFly2.1 `hix2-kir` KernelBundle binder & forward dispatch plan.
//!
//! Binds all 8 Wave32 `hix2-kir` `.hsaco` modules (30 kernels) via compile-time
//! checked `src/hal/kernel_bundle.zig`.

const std = @import("std");
const hal = @import("../../hal/hal.zig");
const kb = @import("../../hal/kernel_bundle.zig");
const hy_abi = @import("hy41_abi.zig");
const hy_cfg = @import("config.zig");

pub const Fp8B128Kernels = struct {
    gemv: hal.KernelDesc,
    gemm: hal.KernelDesc,
    lmhead: hal.KernelDesc,
};

pub const I4G128Kernels = struct {
    gemv: hal.KernelDesc,
    moe_gate_up_swiglu: hal.KernelDesc,
    moe_down_accum: hal.KernelDesc,
    moe_router_topk16: hal.KernelDesc,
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
    proj_gate: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
};

pub const IndexerKernels = struct {
    pool_gated: hal.KernelDesc,
    score_16h: hal.KernelDesc,
    select_groups: hal.KernelDesc,
};

pub const EngramKernels = struct {
    head_norm_f32: hal.KernelDesc,
    gated_update: hal.KernelDesc,
};

pub const Dfly21Kernels = struct {
    fuse012: hal.KernelDesc,
    lc_swiglu_i4: hal.KernelDesc,
    lc_add_logits_i4: hal.KernelDesc,
    confidence: hal.KernelDesc,
};

pub const DenseKernels = struct {
    bf16_gemv: hal.KernelDesc,
    embed_gather_bf16: hal.KernelDesc,
    swiglu_plain: hal.KernelDesc,
    add_f16: hal.KernelDesc,
    kv_store: hal.KernelDesc,
    argmax_f32: hal.KernelDesc,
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

        return .{
            .fp8 = try kb.loadRequired(Fp8B128Kernels, device, m_fp8, .{
                .gemv = "hix2_hy41_fp8_b128_gemv",
                .gemm = "hix2_hy41_fp8_b128_gemm",
                .lmhead = "hix2_hy41_fp8_b128_lmhead",
            }),
            .i4 = try kb.loadRequired(I4G128Kernels, device, m_i4, .{
                .gemv = "hix2_hy41_i4_g128_gemv",
                .moe_gate_up_swiglu = "hix2_hy41_i4_g128_moe_gate_up_swiglu",
                .moe_down_accum = "hix2_hy41_i4_g128_moe_down_accum",
                .moe_router_topk16 = "hix2_hy41_moe_router_topk16",
            }),
            .ihc = try kb.loadRequired(IhcKernels, device, m_ihc, .{
                .pre_mix = "hix2_hy41_ihc_pre_mix",
                .post_add = "hix2_hy41_ihc_post_add",
                .head_collapse = "hix2_hy41_ihc_head_collapse",
            }),
            .mla = try kb.loadRequired(MlaKernels, device, m_mla, .{
                .mrope_tail64 = "hix2_hy41_mrope_interleaved_tail64",
                .absorb_q = "hix2_hy41_mla_absorb_q",
                .sparse_attn = "hix2_hy41_mla_sparse_attn",
                .proj_gate = "hix2_hy41_mla_proj_gate",
                .rmsnorm = "hix2_hy41_rmsnorm",
            }),
            .indexer = try kb.loadRequired(IndexerKernels, device, m_idx, .{
                .pool_gated = "hix2_hy41_indexer_pool_gated",
                .score_16h = "hix2_hy41_indexer_score_16h",
                .select_groups = "hix2_hy41_indexer_select_groups",
            }),
            .engram = try kb.loadRequired(EngramKernels, device, m_eng, .{
                .head_norm_f32 = "hix2_hy41_engram_head_norm_f32",
                .gated_update = "hix2_hy41_engram_gated_update",
            }),
            .dfly = try kb.loadRequired(Dfly21Kernels, device, m_df, .{
                .fuse012 = "hix2_hy41_dfly_fuse012",
                .lc_swiglu_i4 = "hix2_hy41_dfly_lc_swiglu_i4",
                .lc_add_logits_i4 = "hix2_hy41_dfly_lc_add_logits_i4",
                .confidence = "hix2_hy41_dfly_confidence",
            }),
            .dense = try kb.loadRequired(DenseKernels, device, m_dn, .{
                .bf16_gemv = "hix2_hy41_bf16_gemv",
                .embed_gather_bf16 = "hix2_hy41_embed_gather_bf16",
                .swiglu_plain = "hix2_hy41_swiglu_plain",
                .add_f16 = "hix2_hy41_add_f16",
                .kv_store = "hix2_hy41_kv_store",
                .argmax_f32 = "hix2_hy41_argmax_f32",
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
