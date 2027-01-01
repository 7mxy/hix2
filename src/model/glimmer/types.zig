//! Kernel descriptors, weight representations (`fq4`, `fitq`, `ggml`, `f16`),
//! GLP v1-v4 integration, KV footprint math, and sequence state for Muse-Glimmer-1.5.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const kernel_bundle = @import("../../hal/kernel_bundle.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const kv_o1_mod = @import("../../mem/kv_o1.zig");
const model_config = @import("../../loader/model_config.zig");
const fitq = @import("../../loader/fitq.zig");
const fitq2 = @import("../../loader/fitq2.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const ggml_quant = @import("../../loader/ggml_quant.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const dense_gemm = @import("../dense_gemm.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const spec = @import("../../spec/spec.zig");
const pp_plan = @import("../../sched/pp_plan.zig");

pub const KV_BLOCK_SIZE: u32 = abi.HIX2_GLIMMER_KV_BLOCK_SIZE;
pub const KvCacheMode = kv_pager.KvCacheMode;
pub const max_batch_slots: usize = abi.HIX2_GLIMMER_MAX_BATCH;
pub const max_attn_splits: u32 = 48;

pub const F16Mat = struct {
    va: u64,
    rows: u32,
    cols: u32,
};

pub const FitqMat = struct {
    desc: abi.Hix2FitqDesc,
    desc_va: u64,

    pub fn isFitq2(self: FitqMat) bool {
        return (self.desc.flags & abi.HIX2_FITQ_FLAG_V2) != 0;
    }
};

pub const GgmlMat = struct {
    desc: abi.Hix2GgmlDesc,
    desc_va: u64,
};

pub const Mat = union(enum) {
    fq4: abi.Hix2Fq4Desc,
    fitq: FitqMat,
    hi2v7: hi2_v7_loader.Hi2V7Mat,
    ggml: GgmlMat,
    f16: F16Mat,

    pub fn rows(self: Mat) u32 {
        return switch (self) {
            .fq4 => |m| m.n_rows,
            .fitq => |m| m.desc.r_total,
            .hi2v7 => |m| m.rows,
            .ggml => |m| m.desc.r_total,
            .f16 => |m| m.rows,
        };
    }

    pub fn cols(self: Mat) u32 {
        return switch (self) {
            .fq4 => |m| m.k_cols,
            .fitq => |m| m.desc.k_cols,
            .hi2v7 => |m| m.cols,
            .ggml => |m| m.desc.k_cols,
            .f16 => |m| m.cols,
        };
    }

    pub fn isFitq2(self: Mat) bool {
        return switch (self) {
            .fitq => |fm| fm.isFitq2(),
            else => false,
        };
    }

    pub fn isHi2V7(self: Mat) bool {
        return self == .hi2v7;
    }
};

pub const EmbedStorage = union(enum) {
    none,
    fq4: abi.Hix2Fq4Desc,
    f16: u64,
    host_fq4: struct {
        packed_u8: []const u8,
        scale_f16: []const u16,
        offset_f16: []const u16,
        vocab: u32,
        hidden: u32,
        group_size: u32,
    },
    host_bf16: struct {
        data: []const u16,
        vocab: u32,
        hidden: u32,
    },
    host_f16: struct {
        data: []const u16,
        vocab: u32,
        hidden: u32,
    },
    host_int8row: struct {
        q: []const i8,
        scales: []const f32,
        vocab: u32,
        hidden: u32,
    },
    host_ggml: struct {
        kind: ggml_quant.GgmlKind,
        raw: []const u8,
        vocab: u32,
        hidden: u32,
    },
};

pub const GLIMMER_SWA_RING_MARGIN: u32 = 512;

pub const LayerWeights = struct {
    input_norm_va: u64, // float[H] (1+w pre-baked if centered)
    post_attn_norm_va: u64, // float[H]
    pre_ffn_norm_va: u64, // float[H]
    post_ffn_norm_va: u64, // float[H]
    q_norm_va: u64, // float[head_dim] or 0 (weightless)
    k_norm_va: u64, // float[head_dim] or 0 (weightless)

    q_proj: Mat,
    k_proj: Mat,
    v_proj: Mat,
    gate_proj: Mat,
    o_proj: Mat,

    mlp_gate: Mat,
    mlp_up: Mat,
    mlp_down: Mat,

    is_sliding: bool,
    window_size: u32,
    kv_ring_slots: u32 = 0,
    rope_theta: f32,
};

pub const FitqCodecKernels = struct {
    gemv_a8: hal.KernelDesc = undefined,
    gemv_a8_cta_sk4: hal.KernelDesc = undefined,
    gemm_a8: hal.KernelDesc = undefined,
    gemm_a8_bm16: hal.KernelDesc = undefined,
    gemm_a8_bm64: hal.KernelDesc = undefined,
};

pub const FitqKernels = struct {
    loaded: bool = false,
    quant_a8: hal.KernelDesc = undefined,
    unrot_out: hal.KernelDesc = undefined,
    codecs: [8]FitqCodecKernels = undefined,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !FitqKernels {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "fitq2_quant.hsaco");
        var out: FitqKernels = .{ .loaded = true };
        try kernel_bundle.loadRequiredInto(&out, device, mod, .{
            .quant_a8 = "hix2_fitq_quant_a8",
            .unrot_out = "hix2_fitq_unrot_out",
        });
        const names = [_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8" };
        inline for (names, 0..) |nm, idx| {
            out.codecs[idx] = try kernel_bundle.loadRequired(FitqCodecKernels, device, mod, .{
                .gemv_a8 = "hix2_fitq_" ++ nm ++ "_gemv_a8",
                .gemv_a8_cta_sk4 = "hix2_fitq_" ++ nm ++ "_gemv_a8_cta_sk4",
                .gemm_a8 = "hix2_fitq_" ++ nm ++ "_gemm_a8",
                .gemm_a8_bm16 = "hix2_fitq_" ++ nm ++ "_gemm_a8_bm16",
                .gemm_a8_bm64 = "hix2_fitq_" ++ nm ++ "_gemm_a8_bm64",
            });
        }
        return out;
    }

    pub fn forCode(self: *const FitqKernels, code: u32) FitqCodecKernels {
        return self.codecs[@min(@as(usize, code), self.codecs.len - 1)];
    }
};

pub const Fitq2CodeKernels = fitq_loader_common.Fitq2CodeKernels;
pub const Fitq2Kernels = fitq_loader_common.Fitq2Kernels;

pub const GgmlKindKernels = struct {
    gemv_a8: hal.KernelDesc = undefined,
    gemv_a8_cta_sk4: hal.KernelDesc = undefined,
    gemm_a8: hal.KernelDesc = undefined,
    gemm_a8_bm16: hal.KernelDesc = undefined,
    gemm_a8_bm64: hal.KernelDesc = undefined,
};

pub const GgmlKernels = struct {
    loaded: bool = false,
    quant_a8: hal.KernelDesc = undefined,
    by_kind: [6]GgmlKindKernels = undefined,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !GgmlKernels {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "ggml_quant.hsaco");
        var out: GgmlKernels = .{ .loaded = true };
        try kernel_bundle.loadRequiredInto(&out, device, mod, .{
            .quant_a8 = "hix2_ggml_quant_a8",
        });
        inline for (.{ "iq4_nl", "iq4_xs", "q4_k", "q5_k", "q6_k", "q8_0" }, 0..) |sfx, ki| {
            out.by_kind[ki] = try kernel_bundle.loadRequired(GgmlKindKernels, device, mod, .{
                .gemv_a8 = "hix2_ggml_" ++ sfx ++ "_gemv_a8",
                .gemv_a8_cta_sk4 = "hix2_ggml_" ++ sfx ++ "_gemv_a8_cta_sk4",
                .gemm_a8 = "hix2_ggml_" ++ sfx ++ "_gemm_a8",
                .gemm_a8_bm16 = "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm16",
                .gemm_a8_bm64 = "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm64",
            });
        }
        return out;
    }

    pub fn forKind(self: *const GgmlKernels, kind: u32) GgmlKindKernels {
        return self.by_kind[@min(@as(usize, kind), self.by_kind.len - 1)];
    }
};

pub const DFlash2Kernels = struct {
    loaded: bool = false,
    embed_rmsnorm: hal.KernelDesc = undefined,
    rmsnorm: hal.KernelDesc = undefined,
    add_rmsnorm: hal.KernelDesc = undefined,
    w8_gemm: hal.KernelDesc = undefined,
    f16_gemm: hal.KernelDesc = undefined,
    grouped_conv: hal.KernelDesc = undefined,
    conv_add_rmsnorm: hal.KernelDesc = undefined,
    conv_w8_gemm: hal.KernelDesc = undefined,
    conv_f16_gemm: hal.KernelDesc = undefined,
    ctx_kv_prep: hal.KernelDesc = undefined,
    qk_prep: hal.KernelDesc = undefined,
    attn: hal.KernelDesc = undefined,
    swiglu: hal.KernelDesc = undefined,
    topk16_part: hal.KernelDesc = undefined,
    topk16_final: hal.KernelDesc = undefined,
    score_edges: hal.KernelDesc = undefined,
    selector_walk: hal.KernelDesc = undefined,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !DFlash2Kernels {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dflash2.hsaco");
        var out: DFlash2Kernels = .{ .loaded = true };
        try kernel_bundle.loadRequiredInto(&out, device, mod, .{
            .embed_rmsnorm = "hix2_dflash2_embed_rmsnorm_f16",
            .rmsnorm = "hix2_dflash2_rmsnorm_f16",
            .add_rmsnorm = "hix2_dflash2_add_rmsnorm_f32_to_f16",
            .w8_gemm = "hix2_dflash2_w8_gemm",
            .f16_gemm = "hix2_dflash2_f16_gemm",
            .grouped_conv = "hix2_dflash2_grouped_conv_f16",
            .conv_add_rmsnorm = "hix2_dflash2_conv_add_rmsnorm_f32_to_f16",
            .conv_w8_gemm = "hix2_dflash2_conv_w8_gemm",
            .conv_f16_gemm = "hix2_dflash2_conv_f16_gemm",
            .ctx_kv_prep = "hix2_dflash2_ctx_kv_prep_f16",
            .qk_prep = "hix2_dflash2_qk_prep_f16",
            .attn = "hix2_dflash2_attn_f16",
            .swiglu = "hix2_dflash2_swiglu_f16",
            .topk16_part = "hix2_dflash2_topk16_part_f32",
            .topk16_final = "hix2_dflash2_topk16_final_f32",
            .score_edges = "hix2_dflash2_score_edges_f32",
            .selector_walk = "hix2_dflash2_selector_walk",
        });
        return out;
    }
};

pub const SoloSpecKernels = struct {
    loaded: bool = false,
    soft_embed: hal.KernelDesc = undefined,
    lora_down: hal.KernelDesc = undefined,
    lora_up_add: hal.KernelDesc = undefined,
    carry_part: hal.KernelDesc = undefined,
    carry_final: hal.KernelDesc = undefined,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !SoloSpecKernels {
        const mod_name = if (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET) "solospec_ops.hsaco" else "solospec_kir.hsaco";
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, mod_name);
        var out: SoloSpecKernels = .{ .loaded = true };
        try kernel_bundle.loadRequiredInto(&out, device, mod, .{
            .soft_embed = "hix2_solospec_soft_embed_f16",
            .lora_down = "hix2_solospec_lora_down_f16",
            .lora_up_add = "hix2_solospec_lora_up_add_f16",
            .carry_part = "hix2_solospec_carry_part_f32",
            .carry_final = "hix2_solospec_carry_final_f32",
        });
        return out;
    }
};

pub const Kernels = struct {
    is_metal: bool = false,

    // glimmer_ops.hsaco / glimmer_ops.metallib
    rmsnorm: hal.KernelDesc,
    post_add_rmsnorm: hal.KernelDesc,
    qk_prep: hal.KernelDesc,
    qk_prep_onepass: ?hal.KernelDesc = null,
    attn_split_f16: hal.KernelDesc,
    attn_split_i8: hal.KernelDesc,
    attn_split_masked_f16: ?hal.KernelDesc = null,
    attn_split_masked_i8: ?hal.KernelDesc = null,
    attn_combine: hal.KernelDesc,
    attn_tiled_f16: hal.KernelDesc,
    attn_tiled_i8: hal.KernelDesc,
    attn_tiled_nowmma_f16: hal.KernelDesc,
    attn_tiled_nowmma_i8: hal.KernelDesc,
    attn_tiled_split_f16: hal.KernelDesc,
    attn_tiled_split_i8: hal.KernelDesc,
    attn_tiled_split_nowmma_f16: hal.KernelDesc,
    attn_tiled_split_nowmma_i8: hal.KernelDesc,
    attn_tiled_bq8_f16: hal.KernelDesc,
    attn_tiled_bq8_i8: hal.KernelDesc,
    attn_tiled_split_bq8_f16: hal.KernelDesc,
    attn_tiled_split_bq8_i8: hal.KernelDesc,
    attn_prefill_i8_sdot4: ?hal.KernelDesc = null,
    attn_prefill_split_i8_sdot4: ?hal.KernelDesc = null,
    swiglu: hal.KernelDesc,
    logit_scale_softcap: hal.KernelDesc,
    embed_gather_f16: hal.KernelDesc,
    rmsnorm_quant_fq4: hal.KernelDesc,
    post_add_rmsnorm_quant_fq4: hal.KernelDesc,
    swiglu_quant_fq4: hal.KernelDesc,
    rmsnorm_fwht_quant_i8: ?hal.KernelDesc = null,
    post_add_rmsnorm_fwht_quant_i8: ?hal.KernelDesc = null,
    swiglu_strip_fwht_quant_i8: ?hal.KernelDesc = null,
    pack_aux_f16: hal.KernelDesc,

    // fq4_quant.hsaco
    fq4_embed_lookup: hal.KernelDesc,
    fq4_quant_a8: hal.KernelDesc,
    fq4_gemv_a8: hal.KernelDesc,
    fq4_gemv_a8_cta_sk4: hal.KernelDesc,
    fq4_gemv_a8_k32: hal.KernelDesc,
    fq4_gemv_a8_multi4_k32: hal.KernelDesc,
    fq4_gemm_a8_nowmma: hal.KernelDesc,
    fq4_gemm_a8_wmma: hal.KernelDesc,
    fq4_gemm_a8_nowmma_k32: hal.KernelDesc,
    fq4_gemm_a8_wmma_k32: hal.KernelDesc,
    fq4_gemm_a8_wmma_128x128_k32: hal.KernelDesc,
    fq4_gemm_a8_nowmma_multi4_k32: hal.KernelDesc,
    fq4_gemm_a8_wmma_multi4_k32: hal.KernelDesc,
    fq4_gemm_a8_nowmma_m16_k32: hal.KernelDesc,
    fq4_gemm_a8_wmma_m16_k32: hal.KernelDesc,
    fq4_gemm_a8_nowmma_m16_multi4_k32: hal.KernelDesc,
    fq4_gemm_a8_wmma_m16_multi4_k32: hal.KernelDesc,

    // common_ops.hsaco + dense_gemm.hsaco + lfm3_block (embed_gather only if device f16 embed)
    dense_gemv: hal.KernelDesc,
    dense_gemv_m8: hal.KernelDesc,
    dense_gemm: dense_gemm.Kernels,
    argmax_val: hal.KernelDesc,
    argmax_part: hal.KernelDesc,
    argmax_final: hal.KernelDesc,
    sample_logits: hal.KernelDesc,
    copy_bytes_u32: hal.KernelDesc,

    // Optional format & speculator modules
    fitq: FitqKernels = .{},
    fitq2: Fitq2Kernels = .{},
    hi2_v7: ?hi2_v7_loader.Hi2V7Kernels = null,
    ggml: GgmlKernels = .{},
    dflash2: DFlash2Kernels = .{},
    solospec: SoloSpecKernels = .{},
    glp: ?glp_runtime.GlpKernels = null,
    rkv_qk_prep: ?hal.KernelDesc = null,
    rkv_attn_split: [5]?hal.KernelDesc = .{ null, null, null, null, null },
    rkv_attn_prefill: [5]?hal.KernelDesc = .{ null, null, null, null, null },
    rkv_attn_prefill_split: [5]?hal.KernelDesc = .{ null, null, null, null, null },
};

pub const RKV_SINK_ROWS_FULL: u32 = 4;
pub const RKV_WIN_CAP: u32 = 32;

pub fn rkvModeIdx(kv_mode: KvCacheMode) usize {
    return switch (kv_mode) {
        .hi2_8b => 0,
        .hi2_6b => 1,
        .hi2_5b => 2,
        .hi2_4b => 3,
        .hi4_kv => 4,
        else => unreachable,
    };
}

pub fn rkvSinkRows(window_size: u32) u32 {
    return if (window_size == 0) RKV_SINK_ROWS_FULL else 0;
}

pub fn rkvSideSlotBytesPerKvHead(window_size: u32, head_dim: usize) usize {
    const sink_rows: usize = if (window_size == 0) RKV_SINK_ROWS_FULL else 0;
    const n_slots = sink_rows + @as(usize, RKV_WIN_CAP);
    const raw = n_slots * (2 * head_dim * @sizeOf(u16) + @sizeOf(u32));
    return std.mem.alignForward(usize, raw, 256);
}

pub fn loadKernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    hsaco_dir: []const u8,
    load_fitq: bool,
    load_ggml: bool,
    load_dflash2: bool,
    load_glp: bool,
) !Kernels {
    return loadKernelsFull(allocator, io, device, dev_idx, hsaco_dir, load_fitq, false, false, load_ggml, load_dflash2, false, load_glp);
}

pub fn loadKernelsEx(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    hsaco_dir: []const u8,
    load_fitq: bool,
    load_ggml: bool,
    load_dflash2: bool,
    load_solospec: bool,
    load_glp: bool,
) !Kernels {
    return loadKernelsFull(allocator, io, device, dev_idx, hsaco_dir, load_fitq, false, false, load_ggml, load_dflash2, load_solospec, load_glp);
}

pub fn loadKernelsFull(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    hsaco_dir: []const u8,
    load_fitq: bool,
    load_fitq2: bool,
    load_hi2v7: bool,
    load_ggml: bool,
    load_dflash2: bool,
    load_solospec: bool,
    load_glp: bool,
) !Kernels {
    const is_metal = (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET);
    if (is_metal and (load_fitq or load_ggml)) return error.UnsupportedFormatOnMetal;

    const gl_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "glimmer_ops.hsaco");
    const fq4_mod: ?hal.ModuleHandle = if (is_metal) null else try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "fq4_quant.hsaco");
    const common_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "common_ops.hsaco");
    const dgemm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco");
    const zero_kd = std.mem.zeroes(hal.KernelDesc);

    var out: Kernels = undefined;
    out.is_metal = is_metal;
    out.qk_prep_onepass = null;
    out.attn_split_masked_f16 = null;
    out.attn_split_masked_i8 = null;
    out.rkv_qk_prep = null;
    out.rkv_attn_split = .{ null, null, null, null, null };
    out.rkv_attn_prefill = .{ null, null, null, null, null };
    out.rkv_attn_prefill_split = .{ null, null, null, null, null };

    try kernel_bundle.loadRequiredInto(&out, device, gl_mod, .{
        .rmsnorm = "hix2_glimmer_rmsnorm_f16",
        .post_add_rmsnorm = "hix2_glimmer_post_add_rmsnorm_f16",
        .qk_prep = "hix2_glimmer_qk_prep_f16",
        .attn_split_f16 = "hix2_glimmer_attn_split_f16",
        .attn_split_i8 = "hix2_glimmer_attn_split_i8",
        .attn_combine = "hix2_glimmer_attn_combine_f16",
        .attn_tiled_f16 = "hix2_glimmer_attn_tiled_f16",
        .attn_tiled_i8 = "hix2_glimmer_attn_tiled_i8",
        .attn_tiled_nowmma_f16 = "hix2_glimmer_attn_tiled_nowmma_f16",
        .attn_tiled_nowmma_i8 = "hix2_glimmer_attn_tiled_nowmma_i8",
        .attn_tiled_split_f16 = "hix2_glimmer_attn_tiled_split_f16",
        .attn_tiled_split_i8 = "hix2_glimmer_attn_tiled_split_i8",
        .attn_tiled_split_nowmma_f16 = "hix2_glimmer_attn_tiled_split_nowmma_f16",
        .attn_tiled_split_nowmma_i8 = "hix2_glimmer_attn_tiled_split_nowmma_i8",
        .attn_tiled_bq8_f16 = "hix2_glimmer_attn_tiled_bq8_f16",
        .attn_tiled_bq8_i8 = "hix2_glimmer_attn_tiled_bq8_i8",
        .attn_tiled_split_bq8_f16 = "hix2_glimmer_attn_tiled_split_bq8_f16",
        .attn_tiled_split_bq8_i8 = "hix2_glimmer_attn_tiled_split_bq8_i8",
        .swiglu = "hix2_glimmer_swiglu_f16",
        .logit_scale_softcap = "hix2_glimmer_logit_scale_softcap_f32",
        .embed_gather_f16 = "hix2_glimmer_embed_gather_f16",
        .rmsnorm_quant_fq4 = "hix2_glimmer_rmsnorm_quant_fq4",
        .post_add_rmsnorm_quant_fq4 = "hix2_glimmer_post_add_rmsnorm_quant_fq4",
        .swiglu_quant_fq4 = "hix2_glimmer_swiglu_quant_fq4",
        .pack_aux_f16 = "hix2_glimmer_pack_aux_f16",
    });
    try kernel_bundle.loadOptionalInto(&out, device, gl_mod, .{
        .qk_prep_onepass = "hix2_glimmer_qk_prep_onepass_f16",
        .attn_split_masked_f16 = "hix2_glimmer_attn_split_masked_f16",
        .attn_split_masked_i8 = "hix2_glimmer_attn_split_masked_i8",
        .rmsnorm_fwht_quant_i8 = "hix2_glimmer_rmsnorm_fwht_quant_i8",
        .post_add_rmsnorm_fwht_quant_i8 = "hix2_glimmer_post_add_rmsnorm_fwht_quant_i8",
        .swiglu_strip_fwht_quant_i8 = "hix2_glimmer_swiglu_strip_fwht_quant_i8",
        .attn_prefill_i8_sdot4 = "hix2_glimmer_attn_prefill_i8_sdot4",
        .attn_prefill_split_i8_sdot4 = "hix2_glimmer_attn_prefill_split_i8_sdot4",
    }, .allow_missing);
    const fq4_syms = .{
        .fq4_embed_lookup = "hix2_fq4_embed_lookup",
        .fq4_quant_a8 = "hix2_fq4_quant_a8",
        .fq4_gemv_a8 = "hix2_fq4_gemv_a8",
        .fq4_gemv_a8_cta_sk4 = "hix2_fq4_gemv_a8_cta_sk4",
        .fq4_gemv_a8_k32 = "hix2_fq4_gemv_a8_k32",
        .fq4_gemv_a8_multi4_k32 = "hix2_fq4_gemv_a8_multi4_k32",
        .fq4_gemm_a8_nowmma = "hix2_fq4_gemm_a8_nowmma",
        .fq4_gemm_a8_wmma = "hix2_fq4_gemm_a8_wmma",
        .fq4_gemm_a8_nowmma_k32 = "hix2_fq4_gemm_a8_nowmma_k32",
        .fq4_gemm_a8_wmma_k32 = "hix2_fq4_gemm_a8_wmma_k32",
        .fq4_gemm_a8_wmma_128x128_k32 = "hix2_fq4_gemm_a8_wmma_128x128_k32",
        .fq4_gemm_a8_nowmma_multi4_k32 = "hix2_fq4_gemm_a8_nowmma_multi4_k32",
        .fq4_gemm_a8_wmma_multi4_k32 = "hix2_fq4_gemm_a8_wmma_multi4_k32",
        .fq4_gemm_a8_nowmma_m16_k32 = "hix2_fq4_gemm_a8_nowmma_m16_k32",
        .fq4_gemm_a8_wmma_m16_k32 = "hix2_fq4_gemm_a8_wmma_m16_k32",
        .fq4_gemm_a8_nowmma_m16_multi4_k32 = "hix2_fq4_gemm_a8_nowmma_m16_multi4_k32",
        .fq4_gemm_a8_wmma_m16_multi4_k32 = "hix2_fq4_gemm_a8_wmma_m16_multi4_k32",
    };
    if (fq4_mod) |m| {
        try kernel_bundle.loadRequiredInto(&out, device, m, fq4_syms);
    } else {
        inline for (@typeInfo(@TypeOf(fq4_syms)).@"struct".field_names) |fname| {
            @field(out, fname) = zero_kd;
        }
    }
    try kernel_bundle.loadRequiredInto(&out, device, common_mod, .{
        .dense_gemv = "hix2_dense_gemv_f16",
        .dense_gemv_m8 = "hix2_dense_gemv_f16_m8",
        .argmax_val = "hix2_softcap_argmax_val_f32",
        .argmax_part = "hix2_softcap_argmax_part_f32",
        .argmax_final = "hix2_softcap_argmax_final_f32",
        .sample_logits = "hix2_sample_logits_f32",
        .copy_bytes_u32 = "hix2_copy_bytes_u32",
    });
    out.dense_gemm = try dense_gemm.Kernels.load(device, dgemm_mod);
    out.fitq = if (load_fitq) try FitqKernels.load(allocator, io, device, dev_idx, hsaco_dir) else .{};
    out.fitq2 = if (load_fitq2) try Fitq2Kernels.load(allocator, io, device, dev_idx, hsaco_dir) else .{};
    out.hi2_v7 = if (load_hi2v7) try hi2_v7_loader.Hi2V7Kernels.loadOnDevice(allocator, io, device, dev_idx, hsaco_dir) else null;
    out.ggml = if (load_ggml) try GgmlKernels.load(allocator, io, device, dev_idx, hsaco_dir) else .{};
    out.dflash2 = if (load_dflash2) try DFlash2Kernels.load(allocator, io, device, dev_idx, hsaco_dir) else .{};
    out.solospec = if (load_solospec) try SoloSpecKernels.load(allocator, io, device, dev_idx, hsaco_dir) else .{};
    out.glp = if (load_glp) try glp_runtime.GlpKernels.load(device, allocator, io, dev_idx, hsaco_dir) else null;
    const rkv_mod_opt: ?hal.ModuleHandle = if (is_metal)
        gl_mod
    else
        (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "glimmer_rkv_attn.hsaco") catch null);
    if (rkv_mod_opt) |rm| {
        out.rkv_qk_prep = device.getKernel(rm, "hix2_glimmer_qk_prep_rkv") catch null;
        out.rkv_attn_split = .{
            device.getKernel(rm, "hix2_glimmer_attn_split_rkv_8b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_split_rkv_6b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_split_rkv_5b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_split_rkv_4b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_split_rkv_hi4") catch null,
        };
        out.rkv_attn_prefill = .{
            device.getKernel(rm, "hix2_glimmer_attn_prefill_rkv_8b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_prefill_rkv_6b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_prefill_rkv_5b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_prefill_rkv_4b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_prefill_rkv_hi4") catch null,
        };
        out.rkv_attn_prefill_split = .{
            device.getKernel(rm, "hix2_glimmer_attn_prefill_split_rkv_8b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_prefill_split_rkv_6b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_prefill_split_rkv_5b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_prefill_split_rkv_4b") catch null,
            device.getKernel(rm, "hix2_glimmer_attn_prefill_split_rkv_hi4") catch null,
        };
    }
    return out;
}

pub fn glpHookTable(mc: *const model_config.ModelConfig) glp_runtime.GlpHookTable {
    return .{
        .model_name = "muse_glimmer",
        .supported_hooks_mask = glp.HookPoint.residual_stream_post_layer.bit() |
            glp.HookPoint.attn_out_pre_residual.bit() |
            glp.HookPoint.ffn_out_pre_residual.bit(),
        .default_hook = .residual_stream_post_layer,
        .hidden_size = mc.hidden_size,
        .hc_count = 1,
        .is_hc_model = false,
        .supports_companion_attn_writer = false,
        .suppresses_next_layer_norm_fuse = true,
    };
}

pub const GlimmerSteerRuntime = struct {
    allocator: std.mem.Allocator,
    plan: glp.SteeringPlan,
    default_alpha: f32,
    host_tok_alphas: []f32,
    glp_rt: glp_runtime.GlpRuntime,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        mc: *const model_config.ModelConfig,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        dev_idx: u32,
        glp_kernels: glp_runtime.GlpKernels,
        mem_kind: hal.MemKind,
        max_batch_tokens: u32,
        stage_opt: ?pp_plan.StageSlice,
    ) !GlimmerSteerRuntime {
        const filter_opt: ?[]bool = if (steer_layers) |ls|
            try glp.parseLayerFilter(allocator, ls, mc.num_hidden_layers)
        else
            null;
        defer if (filter_opt) |lf| allocator.free(lf);

        const table = glpHookTable(mc);
        var owned = false;
        var plan = try glp.loadFromFile(allocator, io, steer_file, table.loadOptions(
            mc.num_hidden_layers,
            steer_allow_hook_mismatch,
            filter_opt,
        ));
        errdefer if (!owned) plan.deinit();
        try table.validatePlan(&plan);

        const default_alpha: f32 = steer_alpha orelse plan.alpha_default;
        plan.alpha_default = default_alpha;
        const max_m: usize = @max(@as(usize, max_batch_tokens), 64);
        const host_tok_alphas = try allocator.alloc(f32, max_m);
        errdefer if (!owned) allocator.free(host_tok_alphas);
        @memset(host_tok_alphas, default_alpha);

        const layer_start: u32 = if (stage_opt) |st| st.layer_start else 0;
        const layer_end: u32 = if (stage_opt) |st| st.layer_end else mc.num_hidden_layers;
        var glp_rt = try glp_runtime.GlpRuntime.initSliceEx(
            allocator,
            device,
            dev_idx,
            glp_kernels,
            &plan,
            layer_start,
            layer_end,
            @intCast(max_m),
            mem_kind,
        );
        owned = true;
        errdefer glp_rt.deinit();

        return .{
            .allocator = allocator,
            .plan = plan,
            .default_alpha = default_alpha,
            .host_tok_alphas = host_tok_alphas,
            .glp_rt = glp_rt,
        };
    }

    pub fn deinit(self: *GlimmerSteerRuntime) void {
        self.glp_rt.deinit();
        self.allocator.free(self.host_tok_alphas);
        self.plan.deinit();
    }

    pub fn cacheSalt(self: *const GlimmerSteerRuntime, req_alpha: ?f32, req_layer_mask: ?[2]u64) u128 {
        return self.glp_rt.cacheSalt(req_alpha, req_layer_mask);
    }

    pub fn prepareStepSlices(
        self: *GlimmerSteerRuntime,
        tok_alphas: []const f32,
        tok_layer_masks: ?[]const [2]u64,
    ) !glp_runtime.GlpStepCtx {
        return self.glp_rt.prepareStepSlices(tok_alphas, tok_layer_masks);
    }
};

pub const EngineConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 512,
    max_active_seqs: usize = 4,
    served_model_name: []const u8 = "muse-glimmer-1.5",
    kv_mode: KvCacheMode = .int8_per32,
    host_embed: ?bool = null,
    wmma_mode: @import("util").common.WmmaMode = .auto,
    dflash2_model_spec: ?[]const u8 = null,
    solospec_adapter_spec: ?[]const u8 = null,
    solospec_mask_token_id: ?u32 = null,
    solospec_block_mode: spec.SoloSpecBlockMode = .auto,
    enforce_zero_eager_decode: bool = true,
    steer_file: ?[]const u8 = null,
    steer_alpha: ?f32 = null,
    steer_layers: ?[]const u8 = null,
    steer_allow_hook_mismatch: bool = false,
    steer_vram_bytes: usize = 0,
    dflash2_vram_bytes: u64 = 0,
    kv_o1: ?kv_o1_mod.KvO1EngineOptions = null,
    /// Optional hard VRAM budget (total bytes incl. KFD safety reserve) enforced fail-closed
    /// via `VramBudgetArbiter` before Glimmer `Runner.init` allocates arenas (`0` => disabled).
    vram_budget_bytes: u64 = 0,
    kfd_safety_reserve_bytes: u64 = 512 * 1024 * 1024,
    /// Optional contiguous pipeline-parallel stage slice (`null` => full model).
    stage: ?pp_plan.StageSlice = null,
    /// Tensor-parallel group size (`1` => single rank) and rank within the group.
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
};

/// Generic tensor-parallel sharding plan for Muse-Glimmer-1.5.
/// - `tp_world <= num_key_value_heads`: shards KV heads cleanly with zero duplication (e.g. TP=2: 16Q/1KV).
/// - `tp_world > num_key_value_heads`: replicates each KV head across `tp_world / num_key_value_heads` ranks
///   so each rank still owns exactly 1 KV head (e.g. TP=4 on 32Q/2KV: 8Q/1KV, pairs (0,1)->KV0 and (2,3)->KV1).
pub const GlimmerTpPlan = struct {
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    q_heads_loc: u32,
    q_head_start: u32,
    kv_heads_loc: u32,
    kv_head_start: u32,
    kv_replicated: bool,
    inter_loc: u32,
    inter_start: u32,
    vocab_loc: u32,
    vocab_start: u32,

    pub fn initSingle(mc: *const model_config.ModelConfig) GlimmerTpPlan {
        return .{
            .tp_world = 1,
            .tp_rank = 0,
            .q_heads_loc = mc.num_attention_heads,
            .q_head_start = 0,
            .kv_heads_loc = mc.num_key_value_heads,
            .kv_head_start = 0,
            .kv_replicated = false,
            .inter_loc = mc.intermediate_size,
            .inter_start = 0,
            .vocab_loc = mc.vocab_size,
            .vocab_start = 0,
        };
    }

    pub fn init(mc: *const model_config.ModelConfig, tp_world: u32, tp_rank: u32) !GlimmerTpPlan {
        if (tp_world == 0 or tp_rank >= tp_world or tp_world > abi.HIX2_TP_MAX_WORLD) {
            return error.InvalidTpWorld;
        }
        if (tp_world == 1) return initSingle(mc);
        if ((mc.num_attention_heads % tp_world) != 0) return error.InvalidTpWorld;
        if ((mc.intermediate_size % tp_world) != 0) return error.InvalidTpWorld;
        if ((mc.vocab_size % tp_world) != 0) return error.InvalidTpWorld;
        const inter_loc = mc.intermediate_size / tp_world;
        const vocab_loc = mc.vocab_size / tp_world;
        if ((inter_loc % 16) != 0 or (vocab_loc % 16) != 0) return error.InvalidTpWorld;

        const q_heads_loc = mc.num_attention_heads / tp_world;
        const kv_replicated = (mc.num_key_value_heads < tp_world);
        var kv_heads_loc: u32 = undefined;
        var kv_head_start: u32 = undefined;
        if (!kv_replicated) {
            if ((mc.num_key_value_heads % tp_world) != 0) return error.InvalidTpWorld;
            kv_heads_loc = mc.num_key_value_heads / tp_world;
            kv_head_start = tp_rank * kv_heads_loc;
        } else {
            if (mc.num_key_value_heads == 0 or (tp_world % mc.num_key_value_heads) != 0) return error.InvalidTpWorld;
            const ranks_per_kv = tp_world / mc.num_key_value_heads;
            kv_heads_loc = 1;
            kv_head_start = tp_rank / ranks_per_kv;
        }
        return .{
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .q_heads_loc = q_heads_loc,
            .q_head_start = tp_rank * q_heads_loc,
            .kv_heads_loc = kv_heads_loc,
            .kv_head_start = kv_head_start,
            .kv_replicated = kv_replicated,
            .inter_loc = inter_loc,
            .inter_start = tp_rank * inter_loc,
            .vocab_loc = vocab_loc,
            .vocab_start = tp_rank * vocab_loc,
        };
    }

    /// Returns a view of `mc` with per-rank tensor dimensions for reusing single-GPU VRAM helpers.
    pub fn localModelConfig(self: GlimmerTpPlan, mc: *const model_config.ModelConfig) model_config.ModelConfig {
        var out = mc.*;
        out.num_attention_heads = self.q_heads_loc;
        out.num_key_value_heads = self.kv_heads_loc;
        out.intermediate_size = self.inter_loc;
        out.vocab_size = self.vocab_loc;
        return out;
    }
};

pub const VramEstimate = struct {
    weights_bytes: u64,
    scratch_bytes: u64,
    kv_swa_bytes: u64,
    kv_global_per_block_bytes: u64,
    kv_global_blocks: u32,
    kv_global_bytes: u64,
    kv_o1_bytes: u64 = 0,
    dflash2_bytes: u64,
    steer_bytes: u64,
    total_bytes: u64,
};

pub fn slidingRingSlots(window_size: u32) u32 {
    return if (window_size > 0) window_size + GLIMMER_SWA_RING_MARGIN else 0;
}

pub fn buildKvLayerSpecsForStage(
    mc: *const model_config.ModelConfig,
    stage_opt: ?pp_plan.StageSlice,
    out: []kv_pager.KvLayerSpec,
) []kv_pager.KvLayerSpec {
    const st = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
    const n: usize = @min(out.len, st.layerCount());
    for (0..n) |local_li| {
        const global_li: u32 = st.layer_start + @as(u32, @intCast(local_li));
        const is_swa = mc.isSlidingLayer(global_li);
        out[local_li] = .{ .window = if (is_swa) slidingRingSlots(mc.sliding_window_size) else 0 };
    }
    return out[0..n];
}

pub fn buildKvLayerSpecs(mc: *const model_config.ModelConfig, out: []kv_pager.KvLayerSpec) []kv_pager.KvLayerSpec {
    return buildKvLayerSpecsForStage(mc, null, out);
}

pub fn isKvO1Tier0Active(kv_o1: ?kv_o1_mod.KvO1EngineOptions) bool {
    const ko = kv_o1 orelse return false;
    return ko.mode == .active_fuse;
}

pub const KvBytesEstimate = struct {
    swa_bytes: u64,
    global_bytes: u64,
    global_per_block_bytes: u64,
    global_blocks: u32,
    per_seq_global_blocks: u32,
};

/// Computes exact per-layer hybrid SWA-2048 + Global KV footprint for a pipeline stage slice.
/// Only global layers assigned to `stage_opt` grow with sequence context; SWA layers are capped at 2048 tokens/seq.
/// When `kv_o1` is `.active_fuse`, global layers are allocated strictly O(1) for
/// `max_active_seqs * (tier0_blocks + chunk_headroom + staging_blocks + tier0_reserve_blocks)`.
pub fn estimateKvBytesWithO1ForStage(
    mc: *const model_config.ModelConfig,
    stage_opt: ?pp_plan.StageSlice,
    kv_mode: KvCacheMode,
    max_seq_len: u32,
    max_active_seqs: usize,
    kv_o1: ?kv_o1_mod.KvO1EngineOptions,
    max_chunk: u32,
) KvBytesEstimate {
    var specs_buf: [128]kv_pager.KvLayerSpec = undefined;
    const specs = buildKvLayerSpecsForStage(mc, stage_opt, &specs_buf);

    var n_swa: u64 = 0;
    var n_global: u64 = 0;
    for (specs) |sp| {
        if (sp.window > 0) n_swa += 1 else n_global += 1;
    }

    const blk_bytes = kv_pager.bytesPerBlock(kv_mode, mc.num_key_value_heads, mc.head_dim, KV_BLOCK_SIZE);
    const swa_ring = slidingRingSlots(mc.sliding_window_size);
    const swa_blks_per_seq = std.math.divCeil(u64, swa_ring, KV_BLOCK_SIZE) catch 1;
    const swa_bytes: u64 = n_swa * max_active_seqs * swa_blks_per_seq * blk_bytes + n_swa * 512;

    const per_seq_global_blocks: u32 = if (isKvO1Tier0Active(kv_o1))
        kv_o1.?.perSeqTier0Blocks(max_chunk)
    else
        @intCast(std.math.divCeil(u64, max_seq_len, KV_BLOCK_SIZE) catch 1);
    const raw_global_blocks: u32 = if (isKvO1Tier0Active(kv_o1))
        @intCast(@as(usize, per_seq_global_blocks) * @max(max_active_seqs, 1))
    else
        per_seq_global_blocks;
    const global_blocks: u32 = raw_global_blocks;
    const global_per_block_bytes: u64 = n_global * blk_bytes;
    const global_bytes: u64 = @as(u64, global_blocks) * global_per_block_bytes + n_global * 512;

    return .{
        .swa_bytes = swa_bytes,
        .global_bytes = global_bytes,
        .global_per_block_bytes = global_per_block_bytes,
        .global_blocks = global_blocks,
        .per_seq_global_blocks = per_seq_global_blocks,
    };
}

pub fn estimateKvBytesWithO1(
    mc: *const model_config.ModelConfig,
    kv_mode: KvCacheMode,
    max_seq_len: u32,
    max_active_seqs: usize,
    kv_o1: ?kv_o1_mod.KvO1EngineOptions,
    max_chunk: u32,
) KvBytesEstimate {
    return estimateKvBytesWithO1ForStage(mc, null, kv_mode, max_seq_len, max_active_seqs, kv_o1, max_chunk);
}

pub fn estimateKvBytes(
    mc: *const model_config.ModelConfig,
    kv_mode: KvCacheMode,
    max_seq_len: u32,
    max_active_seqs: usize,
) struct { swa_bytes: u64, global_bytes: u64, global_per_block_bytes: u64, global_blocks: u32 } {
    const res = estimateKvBytesWithO1(mc, kv_mode, max_seq_len, max_active_seqs, null, 0);
    return .{
        .swa_bytes = res.swa_bytes,
        .global_bytes = res.global_bytes,
        .global_per_block_bytes = res.global_per_block_bytes,
        .global_blocks = res.global_blocks,
    };
}

pub fn estimateWeightsVramBytesForStage(
    mc: *const model_config.ModelConfig,
    stage_opt: ?pp_plan.StageSlice,
    host_embed: bool,
) u64 {
    const st = stage_opt orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
    const H: u64 = mc.hidden_size;
    const I: u64 = mc.intermediate_size;
    const L: u64 = st.layerCount();
    const V: u64 = mc.vocab_size;
    const q_rows: u64 = @as(u64, mc.num_attention_heads) * mc.head_dim;
    const kv_rows: u64 = @as(u64, mc.num_key_value_heads) * mc.head_dim;

    const layer_elems: u64 =
        q_rows * H + kv_rows * H + kv_rows * H + q_rows * H + H * q_rows +
        I * H + I * H + H * I;

    const norm_bytes: u64 = L * (4 * H * 4) + (if (st.has_head) H * 4 else @as(u64, 0));
    return switch (mc.quant_format) {
        .fractional_q4 => blk: {
            const gs: u64 = @max(@as(u64, 1), mc.fq4_group_size);
            const per_elem_num: u64 = 1; // 0.5 byte weight
            const linear_bytes = (L * layer_elems * per_elem_num) / 2 +
                (L * (layer_elems / gs) * 4);
            const full_head_bytes = (V * H) / 2 + ((V * H) / gs) * 4;
            const head_bytes = if (st.has_head) full_head_bytes else @as(u64, 0);
            const emb_bytes = if (!st.has_embed or host_embed) @as(u64, 0) else full_head_bytes;
            break :blk linear_bytes + head_bytes + emb_bytes + norm_bytes + 64 * 1024 * 1024;
        },
        .fitq => blk: {
            // FITQ 1.0 ~4.5 bpw, FITQ 2.0 fallback ~6 bpw (e.g. Muse-Glimmer-1.5-30B-FITQ2-K6);
            // readVramInfo overrides with exact manifest shard sums when available.
            const linear_bytes = if (mc.quant_version == 2)
                (L * layer_elems * 3) / 4 + L * (128 * 1024)
            else
                (L * layer_elems * 9) / 16 + L * (128 * 1024);
            const head_bytes = if (st.has_head) V * H + V * 4 else @as(u64, 0);
            const emb_bytes = if (!st.has_embed or host_embed) @as(u64, 0) else (V * H * 2);
            break :blk linear_bytes + head_bytes + emb_bytes + norm_bytes + 64 * 1024 * 1024;
        },
        .ggml, .iq4_nl, .iq4_xs => blk: {
            // Q4_K / IQ4_XS ~4.5 bpw + Q6_K/Q4_K lm_head; `--no-host-embed` expands quantized embed to FP16 on GPU.
            const linear_bytes = (L * layer_elems * 9) / 16 + L * (128 * 1024);
            const head_bytes = if (st.has_head) (V * H * 11) / 16 else @as(u64, 0);
            const emb_bytes = if (!st.has_embed or host_embed) @as(u64, 0) else (V * H * 2);
            break :blk linear_bytes + head_bytes + emb_bytes + norm_bytes + 64 * 1024 * 1024;
        },
        else => blk: {
            const linear_bytes = L * layer_elems * 2;
            const full_head_bytes = V * H * 2;
            const head_bytes = if (st.has_head) full_head_bytes else @as(u64, 0);
            const emb_bytes = if (!st.has_embed or host_embed) @as(u64, 0) else full_head_bytes;
            break :blk linear_bytes + head_bytes + emb_bytes + norm_bytes + 64 * 1024 * 1024;
        },
    };
}

pub fn estimateWeightsVramBytes(mc: *const model_config.ModelConfig, host_embed: bool) u64 {
    return estimateWeightsVramBytesForStage(mc, null, host_embed);
}

pub fn hi2v7CleanScratchBytes(mc: *const model_config.ModelConfig, max_chunk: u32) u64 {
    const m: u64 = @max(@as(u64, 16), max_chunk);
    const H: u64 = mc.hidden_size;
    const I: u64 = mc.intermediate_size;
    const Q: u64 = @as(u64, mc.num_attention_heads) * mc.head_dim;
    const max_k: u64 = @max(H, @max(I, Q));
    return std.mem.alignForward(u64, m * max_k * 2, 256) + 256;
}

pub fn estimateScratchVramBytes(mc: *const model_config.ModelConfig, max_chunk: u32) u64 {
    const m: u64 = @max(@as(u64, 16), max_chunk);
    const H: u64 = mc.hidden_size;
    const I: u64 = mc.intermediate_size;
    const Q: u64 = @as(u64, mc.num_attention_heads) * mc.head_dim;
    const KV: u64 = @as(u64, mc.num_key_value_heads) * mc.head_dim;
    const max_k: u64 = @max(H, @max(I, Q));
    const n_groups: u64 = @max(@as(u64, 1), max_k / abi.HIX2_FQ4_GROUP_SIZE);

    var b: u64 = 0;
    b += m * 4; // tok_ids
    b += 3 * m * H * 2; // h_resid, h_norm, ffn_out
    b += 4 * m * Q * 2; // q_buf, q_prep, attn_gate, attn_out
    b += 2 * m * KV * 2; // k_buf, v_buf
    b += 3 * m * I * 2; // mlp_gate, mlp_up, mlp_hid
    b += m * max_k + 2 * m * n_groups * 4; // quant a8 buffers (act_i8, act_sc, act_sum)
    b += max_attn_splits * @as(u64, mc.num_attention_heads) * 16 * (mc.head_dim + 2) * 4; // attn_partial
    b += @as(u64, mc.num_hidden_layers) * max_batch_slots * 8 + max_batch_slots * 4; // batch_bt, batch_pos
    b += 16 * mc.vocab_size * 4; // logits (max batch decode / verify chunk = 16)
    b += 16 * 64 * 4 * 2 + 16 * 4 * 3; // argmax partials + out_tok
    b += 32 * 1024 * 1024; // dense_partial (16 MiB) + alignment/workspace headroom
    return b;
}

pub fn estimateVramBreakdown(
    mc: *const model_config.ModelConfig,
    weights_bytes_override: ?u64,
    host_embed: bool,
    df2_bytes: u64,
    ecfg: EngineConfig,
) VramEstimate {
    const tp = GlimmerTpPlan.init(mc, ecfg.tp_world, ecfg.tp_rank) catch GlimmerTpPlan.initSingle(mc);
    const local_mc = tp.localModelConfig(mc);
    const st = ecfg.stage orelse pp_plan.StageSlice.fullModel(mc.num_hidden_layers);
    const w_bytes = weights_bytes_override orelse estimateWeightsVramBytesForStage(&local_mc, ecfg.stage, host_embed);
    const s_bytes = estimateScratchVramBytes(&local_mc, ecfg.max_chunk);
    const kv = estimateKvBytesWithO1ForStage(&local_mc, ecfg.stage, ecfg.kv_mode, ecfg.max_seq_len, ecfg.max_active_seqs, ecfg.kv_o1, ecfg.max_chunk);
    const steer_bytes: u64 = if (ecfg.steer_file == null)
        0
    else if (ecfg.steer_vram_bytes > 0)
        ecfg.steer_vram_bytes
    else
        glp_runtime.estimateMaxDeviceVramBytes(mc.num_hidden_layers, mc.hidden_size, 1);
    const kv_o1_bytes: u64 = if (ecfg.kv_o1) |ko| blk_o1: {
        var n_global: usize = 0;
        for (st.layer_start..st.layer_end) |l| {
            if (!mc.isSlidingLayer(@intCast(l))) n_global += 1;
        }
        break :blk_o1 kv_o1_mod.estimateDeviceBytes(
            ko.withMinDeltaTokens(ecfg.max_chunk),
            n_global,
            local_mc.num_key_value_heads,
            local_mc.head_dim,
            local_mc.head_dim,
            ecfg.max_active_seqs,
        ) catch 0;
    } else 0;

    const total = w_bytes + s_bytes + kv.swa_bytes + kv.global_bytes + kv_o1_bytes + df2_bytes + steer_bytes;
    return .{
        .weights_bytes = w_bytes,
        .scratch_bytes = s_bytes,
        .kv_swa_bytes = kv.swa_bytes,
        .kv_global_per_block_bytes = kv.global_per_block_bytes,
        .kv_global_blocks = kv.global_blocks,
        .kv_global_bytes = kv.global_bytes,
        .kv_o1_bytes = kv_o1_bytes,
        .dflash2_bytes = df2_bytes,
        .steer_bytes = steer_bytes,
        .total_bytes = total,
    };
}

test "Muse-Glimmer-1.5 52L hybrid SWA-2048 + 13 Global KV math fits 262K comfortably on 24 GiB" {
    const mc = model_config.defaultsForArch(.muse_glimmer);
    var mc_fq4 = mc;
    mc_fq4.quant_format = .fractional_q4;

    const kv_262k_i8 = estimateKvBytes(&mc_fq4, .int8_per32, 262_144, 1);
    const kv_262k_f16 = estimateKvBytes(&mc_fq4, .fp16, 262_144, 1);
    // 13 global layers * 2 * 2 kv_heads * 128 hd * 2B = 13,312 B/tok FP16; INT8_PER32 = 7,488 B/tok
    try std.testing.expect(kv_262k_i8.global_bytes < 2 * @as(u64, 1024 * 1024 * 1024));
    try std.testing.expect(kv_262k_f16.global_bytes < 4 * @as(u64, 1024 * 1024 * 1024));
    try std.testing.expect(kv_262k_i8.swa_bytes < 64 * 1024 * 1024);

    const vram_262k = estimateVramBreakdown(&mc_fq4, null, false, 1600 * 1024 * 1024, .{
        .max_seq_len = 262_144,
        .max_chunk = 512,
        .max_active_seqs = 1,
        .kv_mode = .int8_per32,
    });
    // INT4 LM (~13.8 GiB) + INT4 DFlash2 (~1.5 GiB) + 262K KV INT8 (~1.9 GiB) + scratch < 19 GiB
    try std.testing.expect(vram_262k.total_bytes < 20 * @as(u64, 1024 * 1024 * 1024));
}

test "glpHookTable exposes Muse-Glimmer single-residual non-fused hook policy" {
    const mc = model_config.defaultsForArch(.muse_glimmer);
    const tbl = glpHookTable(&mc);
    try std.testing.expectEqualStrings("muse_glimmer", tbl.model_name);
    try std.testing.expectEqual(@as(u32, 6656), tbl.hidden_size);
    try std.testing.expectEqual(@as(u32, 1), tbl.hc_count);
    try std.testing.expect(!tbl.is_hc_model);
    try std.testing.expect(tbl.suppresses_next_layer_norm_fuse);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.residual_stream_post_layer.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.attn_out_pre_residual.bit()) != 0);
    try std.testing.expect((tbl.supported_hooks_mask & glp.HookPoint.ffn_out_pre_residual.bit()) != 0);
}

test "estimateScratchVramBytes covers all aligned Scratch.alloc allocations through chunk=1024" {
    const mc = model_config.defaultsForArch(.muse_glimmer);
    for ([_]u32{ 512, 1024 }) |chunk| {
        const m: u64 = @max(@as(u64, 16), chunk);
        const H: u64 = mc.hidden_size;
        const I: u64 = mc.intermediate_size;
        const Q: u64 = @as(u64, mc.num_attention_heads) * mc.head_dim;
        const KV: u64 = @as(u64, mc.num_key_value_heads) * mc.head_dim;
        const V: u64 = mc.vocab_size;
        const max_k: u64 = @max(H, @max(I, Q));
        const sc_elems: u64 = @max(@as(u64, 1), max_k / 32);

        const sizes = [_]u64{
            m * 4,
            m * H * 2,
            m * H * 2,
            m * Q * 2,
            m * Q * 2,
            m * Q * 2,
            m * Q * 2,
            m * KV * 2,
            m * KV * 2,
            m * I * 2,
            m * I * 2,
            m * I * 2,
            m * H * 2,
            m * max_k,
            m * sc_elems * 4,
            m * sc_elems * 4,
            16 * 1024 * 1024,
            16 * mc.num_attention_heads * max_attn_splits * (mc.head_dim + 2) * 4,
            @as(u64, mc.num_hidden_layers) * max_batch_slots * 8,
            max_batch_slots * 4,
            16 * V * 4,
            16 * 64 * 4,
            16 * 64 * 4,
            16 * 4,
            16 * 4,
            16 * 4,
        };
        var exact_aligned: u64 = 0;
        for (sizes) |sz| {
            exact_aligned = std.mem.alignForward(u64, exact_aligned, 256) + sz;
        }
        const est = estimateScratchVramBytes(&mc, chunk);
        try std.testing.expect(est >= exact_aligned);
    }
}

test "FITQ2 and HI2BLOB7 Mat helpers, code routing, and VRAM estimates" {
    const dummy_v2_desc = abi.Hix2FitqDesc{
        .qdata_va = 0x1000,
        .eff_scale_va = 0x2000,
        .sign_in_va = 0x3000,
        .out_signs_va = 0,
        .r_total = 4096,
        .k_cols = 6656,
        .code = fitq2.abiCodeFor(.fq6),
        .rot_in = 128,
        .rot_out = 1,
        .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR,
        .pad = .{ @bitCast(fitq2.Code.fq6.spec().unit32()), 0 },
    };
    const m_v2: Mat = .{ .fitq = .{ .desc = dummy_v2_desc, .desc_va = 0x4000 } };
    try std.testing.expect(m_v2.isFitq2());
    try std.testing.expect(!m_v2.isHi2V7());
    try std.testing.expectEqual(@as(u32, 4096), m_v2.rows());
    try std.testing.expectEqual(@as(u32, 6656), m_v2.cols());

    const m_v1: Mat = .{ .fitq = .{ .desc = .{
        .qdata_va = 0x1000,
        .eff_scale_va = 0x2000,
        .sign_in_va = 0,
        .out_signs_va = 0,
        .r_total = 256,
        .k_cols = 512,
        .code = abi.HIX2_FITQ_CODE_T4,
        .rot_in = 1,
        .rot_out = 1,
        .flags = 0,
        .pad = .{ 0, 0 },
    }, .desc_va = 0x5000 } };
    try std.testing.expect(!m_v1.isFitq2());

    const m_v7: Mat = .{ .hi2v7 = .{
        .desc_va = 0x6000,
        .codes_va = 0x7000,
        .row_scale_va = 0x8000,
        .rows = 1024,
        .cols = 6656,
        .n_words = 64,
        .flags = 0,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 0,
        .uniform_cid = 40,
        .col_seed = 0,
        .row_seed = 0,
    } };
    try std.testing.expect(m_v7.isHi2V7());
    try std.testing.expect(!m_v7.isFitq2());
    try std.testing.expectEqual(@as(u32, 1024), m_v7.rows());
    try std.testing.expectEqual(@as(u32, 6656), m_v7.cols());

    var fk2: Fitq2Kernels = .{ .loaded = true };
    for (0..16) |i| {
        fk2.by_code[i].gemv_a8 = std.mem.zeroes(hal.KernelDesc);
        fk2.by_code[i].gemv_a8.symbol_ptr = @intCast(100 + i);
    }
    try std.testing.expectEqual(@as(u64, 114), fk2.forCode(abi.HIX2_FITQ_CODE_FQ6).gemv_a8.symbol_ptr);
    try std.testing.expectEqual(@as(u64, 115), fk2.forCode(abi.HIX2_FITQ_CODE_V2_PLAIN8).gemv_a8.symbol_ptr);
    try std.testing.expectEqual(@as(u64, 100), fk2.forCode(abi.HIX2_FITQ_CODE_FQ0P5).gemv_a8.symbol_ptr);
    try std.testing.expectEqual(@as(u64, 115), fk2.forCode(999).gemv_a8.symbol_ptr);

    var mc_v1 = model_config.defaultsForArch(.muse_glimmer);
    mc_v1.quant_format = .fitq;
    mc_v1.quant_version = 1;
    var mc_v2 = mc_v1;
    mc_v2.quant_version = 2;
    try std.testing.expect(estimateWeightsVramBytes(&mc_v2, true) > estimateWeightsVramBytes(&mc_v1, true));
}

test "estimateVramBreakdown prices KirKvO1 strictly on global layers and O(1) across 64K->262K" {
    const mc = model_config.defaultsForArch(.muse_glimmer);
    const off_est = estimateVramBreakdown(&mc, 0, true, 0, .{
        .max_seq_len = 262_144,
        .max_active_seqs = 2,
    });
    try std.testing.expectEqual(@as(u64, 0), off_est.kv_o1_bytes);

    const ko_opts = kv_o1_mod.KvO1EngineOptions.fromBudget(.active_fuse, 4096);
    const est_64k = estimateVramBreakdown(&mc, 0, true, 0, .{
        .max_seq_len = 65_536,
        .max_active_seqs = 2,
        .max_chunk = 512,
        .kv_o1 = ko_opts,
    });
    const est_262k = estimateVramBreakdown(&mc, 0, true, 0, .{
        .max_seq_len = 262_144,
        .max_active_seqs = 2,
        .max_chunk = 512,
        .kv_o1 = ko_opts,
    });
    const expected_o1 = try kv_o1_mod.estimateDeviceBytes(ko_opts, 13, mc.num_key_value_heads, mc.head_dim, mc.head_dim, 2);
    try std.testing.expectEqual(expected_o1, est_64k.kv_o1_bytes);
    try std.testing.expectEqual(est_64k.kv_o1_bytes, est_262k.kv_o1_bytes);
    // True O(1) Tier-0 global KV sizing: identical blocks & bytes at 64K and 262K, far smaller than 262K full KV.
    const expected_global_blks: u32 = 2 * ko_opts.perSeqTier0Blocks(512);
    try std.testing.expectEqual(expected_global_blks, est_64k.kv_global_blocks);
    try std.testing.expectEqual(est_64k.kv_global_blocks, est_262k.kv_global_blocks);
    try std.testing.expectEqual(est_64k.kv_global_bytes, est_262k.kv_global_bytes);
    try std.testing.expect(est_262k.kv_global_bytes + est_262k.kv_o1_bytes < off_est.kv_global_bytes);
    try std.testing.expect(est_262k.kv_o1_bytes < 8 * 1024 * 1024);

    // Shadow-observe mode retains full max_seq_len global KV sizing.
    var sh_opts = ko_opts;
    sh_opts.mode = .shadow_observe;
    const est_sh = estimateVramBreakdown(&mc, 0, true, 0, .{
        .max_seq_len = 262_144,
        .max_active_seqs = 2,
        .max_chunk = 512,
        .kv_o1 = sh_opts,
    });
    try std.testing.expectEqual(off_est.kv_global_blocks, est_sh.kv_global_blocks);
    try std.testing.expectEqual(off_est.kv_global_bytes, est_sh.kv_global_bytes);
}

test "GlimmerTpPlan handles TP=1, zero-dup KV TP=2, and pair-shared 1KV TP=4" {
    const mc = model_config.defaultsForArch(.muse_glimmer);
    const tp1 = try GlimmerTpPlan.init(&mc, 1, 0);
    try std.testing.expectEqual(@as(u32, 32), tp1.q_heads_loc);
    try std.testing.expectEqual(@as(u32, 2), tp1.kv_heads_loc);
    try std.testing.expect(!tp1.kv_replicated);

    const tp2_r1 = try GlimmerTpPlan.init(&mc, 2, 1);
    try std.testing.expectEqual(@as(u32, 16), tp2_r1.q_heads_loc);
    try std.testing.expectEqual(@as(u32, 16), tp2_r1.q_head_start);
    try std.testing.expectEqual(@as(u32, 1), tp2_r1.kv_heads_loc);
    try std.testing.expectEqual(@as(u32, 1), tp2_r1.kv_head_start);
    try std.testing.expect(!tp2_r1.kv_replicated);
    try std.testing.expectEqual(@as(u32, 9984), tp2_r1.inter_loc);
    try std.testing.expectEqual(@as(u32, 101024), tp2_r1.vocab_loc);

    const tp4_pairs = [_]u32{ 0, 0, 1, 1 };
    for (tp4_pairs, 0..) |want_kv, r| {
        const tp4 = try GlimmerTpPlan.init(&mc, 4, @intCast(r));
        try std.testing.expectEqual(@as(u32, 8), tp4.q_heads_loc);
        try std.testing.expectEqual(@as(u32, @intCast(r * 8)), tp4.q_head_start);
        try std.testing.expectEqual(@as(u32, 1), tp4.kv_heads_loc);
        try std.testing.expectEqual(want_kv, tp4.kv_head_start);
        try std.testing.expect(tp4.kv_replicated);
        try std.testing.expectEqual(@as(u32, 4992), tp4.inter_loc);
        try std.testing.expectEqual(@as(u32, 50512), tp4.vocab_loc);
    }

    try std.testing.expectError(error.InvalidTpWorld, GlimmerTpPlan.init(&mc, 3, 0));
    try std.testing.expectError(error.InvalidTpWorld, GlimmerTpPlan.init(&mc, 4, 4));
}

test "Muse-Glimmer-1.5 PP stage slicing partitions KV specs and weights cleanly" {
    const mc = model_config.defaultsForArch(.muse_glimmer);
    const plan = try pp_plan.planStages(mc.num_hidden_layers, 1, 2, 2, .{}, null);
    try std.testing.expectEqual(@as(u32, 26), plan.stages[0].layerCount());
    try std.testing.expectEqual(@as(u32, 26), plan.stages[1].layerCount());

    var specs0: [128]kv_pager.KvLayerSpec = undefined;
    var specs1: [128]kv_pager.KvLayerSpec = undefined;
    const s0 = buildKvLayerSpecsForStage(&mc, plan.stages[0], &specs0);
    const s1 = buildKvLayerSpecsForStage(&mc, plan.stages[1], &specs1);
    try std.testing.expectEqual(@as(usize, 26), s0.len);
    try std.testing.expectEqual(@as(usize, 26), s1.len);

    var n_glob: usize = 0;
    for (s0) |sp| if (sp.window == 0) {
        n_glob += 1;
    };
    for (s1) |sp| if (sp.window == 0) {
        n_glob += 1;
    };
    try std.testing.expectEqual(@as(usize, 13), n_glob);

    var mc_fq4 = mc;
    mc_fq4.quant_format = .fractional_q4;
    const w_full = estimateWeightsVramBytes(&mc_fq4, true);
    const w_s0 = estimateWeightsVramBytesForStage(&mc_fq4, plan.stages[0], true);
    const w_s1 = estimateWeightsVramBytesForStage(&mc_fq4, plan.stages[1], true);
    try std.testing.expect(w_s0 < w_full);
    try std.testing.expect(w_s1 < w_full);
    // Stage 1 carries lm_head + final norm, so its host-embed weight footprint exceeds stage 0.
    try std.testing.expect(w_s1 > w_s0);
}
