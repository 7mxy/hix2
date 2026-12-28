// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Zero-runtime-overhead comptime model architecture trait kit (`ModelSpec`).
//!
//! Captures the orthogonal axes of every supported hix2 model family as compile-time
//! enums and invariants, composing existing kernel/policy building blocks with zero
//! hardcoded architecture-string checks:
//!   - `Fitq2Kernels` (`src/loader/fitq_loader_common.zig`)
//!   - `Hi2V7Kernels` (`src/quant/hi2_v7_loader.zig`)
//!   - `kernel_bundle` (`src/hal/kernel_bundle.zig`)
//!   - `arch_policy` (`ArchCaps`, `GemmMode`, `shouldUseSlc`, `chooseSplitK`,
//!     `defaultMinWavesForVgprs`, `selectGemmMode`)
//!
//! Pure and additive: existing model runners are unchanged.

const std = @import("std");
const hal = @import("../hal/hal.zig");
pub const kernel_bundle = @import("../hal/kernel_bundle.zig");
pub const arch_policy = @import("../hal/arch_policy.zig");
pub const fitq_loader_common = @import("../loader/fitq_loader_common.zig");
pub const hi2_v7_loader = @import("../quant/hi2_v7_loader.zig");

pub const ArchCaps = arch_policy.ArchCaps;
pub const GemmMode = arch_policy.GemmMode;
pub const OptionalPolicy = kernel_bundle.OptionalPolicy;
pub const KernelBundle = kernel_bundle;
pub const Fitq2Kernels = fitq_loader_common.Fitq2Kernels;
pub const Hi2V7Kernels = hi2_v7_loader.Hi2V7Kernels;

pub const AttnKind = enum {
    gqa,
    mla,
    gdn_hybrid,
    qsa,
    dsa_sparse,
    sliding_conv_hybrid,
};

pub const FfnKind = enum {
    dense_swiglu,
    moe_topk,
    latent_moe,
};

pub const NormKind = enum {
    rms_norm,
    qk_norm_rms,
    hc_mhc,
};

pub const SideStateKind = enum {
    none,
    ple,
    engram_disk,
    ngram_hash,
};

pub const MultimodalKind = enum {
    text_only,
    vit_vcn,
    audio_mel_codec,
    dit,
};

pub const QuantKind = enum {
    fitq2,
    hi2_v7,
    mxfp,
    fp16,
};

/// Returns the canonical pre-wired kernel-table type for a quantization family.
/// `.mxfp` and `.fp16` bind per-model kernel structs directly via `kernel_bundle`.
pub fn QuantKernelTable(comptime q: QuantKind) type {
    return switch (q) {
        .fitq2 => Fitq2Kernels,
        .hi2_v7 => Hi2V7Kernels,
        .mxfp => void,
        .fp16 => void,
    };
}

pub const ModelSpecConfig = struct {
    name: []const u8,
    attn: AttnKind,
    ffn: FfnKind,
    norm: NormKind,
    side_state: SideStateKind = .none,
    multimodal: MultimodalKind = .text_only,
    quant: QuantKind,
    num_layers: u32 = 1,
    hidden_size: u32 = 0,
    head_dim: u32 = 0,
    num_heads: u32 = 0,
    num_kv_heads: u32 = 0,
    num_experts: u32 = 0,
    experts_per_tok: u32 = 0,
    latent_dim: u32 = 0,
    sliding_window: u32 = 0,
    full_attn_interval: u32 = 0,
    full_attn_offset: ?u32 = null,
    full_attn_layer_mask: ?u64 = null,
    hc_streams: u32 = 0,
    max_rot_in: u32 = 128,
    has_recurrent_layers: bool = false,
    has_ngram_hash: bool = false,
    has_sparse_index: bool = false,
    has_qk_norm: bool = false,
};

const ModelSpecBrand = opaque {};

fn validateConfig(comptime cfg: ModelSpecConfig) void {
    if (cfg.name.len == 0) {
        @compileError("ModelSpec: name must be non-empty");
    }
    if (cfg.num_layers == 0) {
        @compileError("ModelSpec(" ++ cfg.name ++ "): num_layers must be > 0");
    }
    if (cfg.num_kv_heads > 0 and cfg.num_heads > 0) {
        if (cfg.num_kv_heads > cfg.num_heads or (cfg.num_heads % cfg.num_kv_heads) != 0) {
            @compileError("ModelSpec(" ++ cfg.name ++ "): num_heads must be divisible by num_kv_heads");
        }
    }
    switch (cfg.ffn) {
        .dense_swiglu => {
            if (cfg.num_experts != 0 or cfg.experts_per_tok != 0) {
                @compileError("ModelSpec(" ++ cfg.name ++ "): dense_swiglu cannot declare experts");
            }
        },
        .moe_topk => {
            if (cfg.num_experts == 0 or cfg.experts_per_tok == 0 or cfg.experts_per_tok > cfg.num_experts) {
                @compileError("ModelSpec(" ++ cfg.name ++ "): moe_topk requires 1 <= experts_per_tok <= num_experts");
            }
        },
        .latent_moe => {
            if (cfg.num_experts == 0 or cfg.experts_per_tok == 0 or cfg.experts_per_tok > cfg.num_experts) {
                @compileError("ModelSpec(" ++ cfg.name ++ "): latent_moe requires 1 <= experts_per_tok <= num_experts");
            }
            if (cfg.latent_dim == 0) {
                @compileError("ModelSpec(" ++ cfg.name ++ "): latent_moe requires latent_dim > 0");
            }
        },
    }
    if (cfg.norm == .hc_mhc and cfg.hc_streams < 2) {
        @compileError("ModelSpec(" ++ cfg.name ++ "): hc_mhc requires hc_streams >= 2");
    }
    if (cfg.attn == .sliding_conv_hybrid and cfg.sliding_window == 0) {
        @compileError("ModelSpec(" ++ cfg.name ++ "): sliding_conv_hybrid requires sliding_window > 0");
    }
    if (cfg.full_attn_offset) |off| {
        if (cfg.full_attn_interval == 0 or off >= cfg.full_attn_interval) {
            @compileError("ModelSpec(" ++ cfg.name ++ "): full_attn_offset requires full_attn_offset < full_attn_interval");
        }
    }
    if (cfg.full_attn_layer_mask != null) {
        if (cfg.num_layers > 64) {
            @compileError("ModelSpec(" ++ cfg.name ++ "): full_attn_layer_mask supports up to 64 layers");
        }
        if (cfg.full_attn_interval != 0 or cfg.full_attn_offset != null) {
            @compileError("ModelSpec(" ++ cfg.name ++ "): full_attn_layer_mask cannot be combined with full_attn_interval/full_attn_offset");
        }
    }
    if (cfg.max_rot_in == 0) {
        @compileError("ModelSpec(" ++ cfg.name ++ "): max_rot_in must be > 0");
    }
}

/// Zero-overhead comptime trait & contract descriptor for a model family.
pub fn ModelSpec(comptime cfg: ModelSpecConfig) type {
    comptime validateConfig(cfg);

    return struct {
        pub const __model_spec_brand: type = ModelSpecBrand;
        pub const config: ModelSpecConfig = cfg;
        pub const model_name: []const u8 = cfg.name;
        pub const attn: AttnKind = cfg.attn;
        pub const ffn: FfnKind = cfg.ffn;
        pub const norm: NormKind = cfg.norm;
        pub const side_state: SideStateKind = cfg.side_state;
        pub const multimodal: MultimodalKind = cfg.multimodal;
        pub const quant: QuantKind = cfg.quant;

        pub const KernelTable = QuantKernelTable(cfg.quant);
        pub const uses_moe: bool = (cfg.ffn != .dense_swiglu);
        pub const uses_latent_moe: bool = (cfg.ffn == .latent_moe);
        pub const uses_sparse_index: bool = cfg.has_sparse_index or
            (cfg.attn == .qsa or cfg.attn == .dsa_sparse);
        pub const uses_recurrent_state: bool = cfg.has_recurrent_layers or
            (cfg.attn == .gdn_hybrid or cfg.attn == .sliding_conv_hybrid);
        pub const uses_kv_latent: bool = (cfg.attn == .mla);
        pub const uses_hyper_connections: bool = (cfg.norm == .hc_mhc);
        pub const uses_qk_norm: bool = cfg.has_qk_norm or (cfg.norm == .qk_norm_rms);
        pub const uses_side_table: bool = (cfg.side_state != .none);
        pub const uses_disk_side_state: bool = (cfg.side_state == .engram_disk);
        pub const uses_ngram_hash: bool = cfg.has_ngram_hash or (cfg.side_state == .ngram_hash);
        pub const uses_vision_vcn: bool = (cfg.multimodal == .vit_vcn);
        pub const uses_audio_codec: bool = (cfg.multimodal == .audio_mel_codec);
        pub const uses_dit_diffusion: bool = (cfg.multimodal == .dit);
        pub const has_prewired_quant_kernels: bool = (cfg.quant == .fitq2 or cfg.quant == .hi2_v7);

        /// Dynamic LDS byte requirement for FITQ 2.0 activation FWHT quantization.
        pub const quant_dyn_lds_bytes: u32 = switch (cfg.quant) {
            .fitq2 => fitq_loader_common.quantDynLdsBytes(cfg.max_rot_in),
            .hi2_v7, .mxfp, .fp16 => 0,
        };

        /// GQA head group ratio (0 when head counts are unspecified).
        pub const gqa_ratio: u32 = if (cfg.num_kv_heads > 0 and cfg.num_heads > 0)
            cfg.num_heads / cfg.num_kv_heads
        else
            0;

        pub inline fn isFullAttnLayer(layer_idx: u32) bool {
            if (cfg.full_attn_layer_mask) |mask| {
                if (layer_idx >= 64) return false;
                return ((mask >> @intCast(layer_idx)) & 1) != 0;
            }
            if (cfg.full_attn_interval == 0) return true;
            const offset = cfg.full_attn_offset orelse (cfg.full_attn_interval - 1);
            return (layer_idx % cfg.full_attn_interval) == offset;
        }

        pub inline fn isQuantized() bool {
            return cfg.quant != .fp16;
        }

        /// Zero-overhead `kernel_bundle` binding helpers.
        pub inline fn bindRequired(
            comptime T: type,
            device: hal.DeviceHAL,
            mod: hal.ModuleHandle,
            comptime symbols: anytype,
        ) hal.Error!T {
            return kernel_bundle.loadRequired(T, device, mod, symbols);
        }

        pub inline fn bindOptional(
            comptime T: type,
            device: hal.DeviceHAL,
            mod: ?hal.ModuleHandle,
            comptime symbols: anytype,
            policy: OptionalPolicy,
        ) hal.Error!T {
            return kernel_bundle.loadOptional(T, device, mod, symbols, policy);
        }

        /// Capability-driven dispatch helpers delegating strictly to `arch_policy`
        /// (zero arch-string checks).
        pub inline fn shouldUseSlc(
            caps: ArchCaps,
            working_set_bytes: u64,
            is_streaming_weight: bool,
        ) bool {
            return arch_policy.shouldUseSlc(caps, working_set_bytes, is_streaming_weight);
        }

        pub inline fn chooseSplitK(
            caps: ArchCaps,
            m_tiles: u32,
            n_tiles: u32,
            k_tiles: u32,
            max_sk: u32,
        ) u32 {
            return arch_policy.chooseSplitK(caps, m_tiles, n_tiles, k_tiles, max_sk);
        }

        pub inline fn defaultMinWavesForVgprs(caps: ArchCaps, vgprs: u32) u32 {
            return arch_policy.defaultMinWavesForVgprs(caps, vgprs);
        }

        pub inline fn selectGemmMode(caps: ArchCaps, prefer_wmma: bool) GemmMode {
            return arch_policy.selectGemmMode(caps, prefer_wmma);
        }

        /// Recommends an INT8 `GemmMode` purely from hardware capability flags and `QuantKind`.
        /// Returns `null` for non-INT8 specs (`.mxfp` / `.fp16`) or when the device exposes
        /// neither `has_wmma_i8` nor `has_dot4_i8` (e.g. `gfx1010`).
        pub inline fn recommendGemmMode(caps: ArchCaps) ?GemmMode {
            const uses_int8_gemm = comptime (cfg.quant == .fitq2 or cfg.quant == .hi2_v7);
            if (!uses_int8_gemm) return null;
            if (!caps.has_wmma_i8 and !caps.has_dot4_i8) return null;
            return arch_policy.selectGemmMode(caps, caps.has_wmma_i8);
        }

        pub fn contractSummary() []const u8 {
            return comptime (cfg.name ++
                " [attn=" ++ @tagName(cfg.attn) ++
                ", ffn=" ++ @tagName(cfg.ffn) ++
                ", norm=" ++ @tagName(cfg.norm) ++
                ", side=" ++ @tagName(cfg.side_state) ++
                ", mm=" ++ @tagName(cfg.multimodal) ++
                ", quant=" ++ @tagName(cfg.quant) ++ "]");
        }
    };
}

/// Returns true iff `T` is a genuine `ModelSpec(cfg)` instantiation.
pub fn isModelSpec(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct") return false;
    if (!@hasDecl(T, "config") or @TypeOf(T.config) != ModelSpecConfig) return false;
    if (!@hasDecl(T, "__model_spec_brand") or @TypeOf(T.__model_spec_brand) != type) return false;
    if (T.__model_spec_brand != ModelSpecBrand) return false;
    return T == ModelSpec(T.config);
}

/// Comptime contract check verifying that a model spec/runner type declares a valid
/// `ModelSpec` instantiation via `pub const Spec = ModelSpec(...)`.
pub fn assertImplementsContract(comptime Runner: type) void {
    if (!@hasDecl(Runner, "Spec")) {
        @compileError("traits: " ++ @typeName(Runner) ++ " must declare `pub const Spec = traits.ModelSpec(...)`");
    }
    if (!isModelSpec(Runner.Spec)) {
        @compileError("traits: " ++ @typeName(Runner) ++ ".Spec is not a ModelSpec instantiation");
    }
}

/// Canonical trait declarations for all supported model families.
pub const Presets = struct {
    /// Qwen4 / Qwen3.8-Flash-Next (GDN linear + QSA sparse full attn every 4th layer,
    /// 256-expert top-8 MoE, HC-4, PLE/ngram side table, ViT/VCN vision, HI2 v7).
    pub const Qwen4 = ModelSpec(.{
        .name = "Qwen4",
        .attn = .qsa,
        .ffn = .moe_topk,
        .norm = .hc_mhc,
        .side_state = .ple,
        .multimodal = .vit_vcn,
        .quant = .hi2_v7,
        .num_layers = 40,
        .hidden_size = 2048,
        .head_dim = 256,
        .num_heads = 16,
        .num_kv_heads = 2,
        .num_experts = 256,
        .experts_per_tok = 8,
        .full_attn_interval = 4,
        .hc_streams = 4,
        .max_rot_in = 128,
        .has_recurrent_layers = true,
        .has_ngram_hash = true,
        .has_qk_norm = true,
    });

    /// Qwen4 GDN-hybrid / FITQ2 variant exercising `gdn_hybrid` + `ngram_hash` + `fitq2`.
    pub const Qwen4GdnFitq2 = ModelSpec(.{
        .name = "Qwen4-GDN-FITQ2",
        .attn = .gdn_hybrid,
        .ffn = .moe_topk,
        .norm = .hc_mhc,
        .side_state = .ngram_hash,
        .multimodal = .vit_vcn,
        .quant = .fitq2,
        .num_layers = 40,
        .hidden_size = 2048,
        .head_dim = 128,
        .num_heads = 16,
        .num_kv_heads = 2,
        .num_experts = 256,
        .experts_per_tok = 8,
        .full_attn_interval = 4,
        .hc_streams = 4,
        .max_rot_in = 2048,
    });

    /// Mistral-5-Nano (DSA sparse MQA + GDP, 512-expert top-10 Latent MoE,
    /// 3-stream wide residual, ViT/VCN vision, FITQ 2.0).
    pub const Mistral5 = ModelSpec(.{
        .name = "Mistral-5",
        .attn = .dsa_sparse,
        .ffn = .latent_moe,
        .norm = .hc_mhc,
        .side_state = .none,
        .multimodal = .vit_vcn,
        .quant = .fitq2,
        .num_layers = 44,
        .hidden_size = 3072,
        .head_dim = 256,
        .num_heads = 16,
        .num_kv_heads = 1,
        .num_experts = 512,
        .experts_per_tok = 10,
        .latent_dim = 768,
        // DSA blocks {5, 9, 14, 19, 24, 29, 34, 38} in Mistral-5-Nano's 44-block pattern.
        .full_attn_layer_mask = 0x4421084220,
        .hc_streams = 3,
        .max_rot_in = 128,
        .has_recurrent_layers = true,
    });

    /// DeepSeek-V4.1-Flash (Sparse MLA, 128-expert top-6 MoE, HC-4, disk Engram, MXFP).
    pub const DeepSeek41 = ModelSpec(.{
        .name = "DeepSeek-V4.1",
        .attn = .mla,
        .ffn = .moe_topk,
        .norm = .hc_mhc,
        .side_state = .engram_disk,
        .multimodal = .text_only,
        .quant = .mxfp,
        .num_layers = 50,
        .hidden_size = 6144,
        .head_dim = 128,
        .num_heads = 64,
        .num_experts = 128,
        .experts_per_tok = 6,
        .hc_streams = 4,
        .has_sparse_index = true,
        .has_ngram_hash = true,
    });

    /// Muse-Glimmer-1.5 (SWA-2048 / full GQA every 4th layer, dense SwiGLU, QK norm, FITQ 2.0).
    pub const MuseGlimmer15 = ModelSpec(.{
        .name = "Muse-Glimmer-1.5",
        .attn = .gqa,
        .ffn = .dense_swiglu,
        .norm = .qk_norm_rms,
        .side_state = .none,
        .multimodal = .text_only,
        .quant = .fitq2,
        .num_layers = 52,
        .hidden_size = 6656,
        .head_dim = 128,
        .num_heads = 32,
        .num_kv_heads = 2,
        .sliding_window = 2048,
        .full_attn_interval = 4,
        .max_rot_in = 128,
    });

    /// Inkling-2 (Sliding-window + sconv hybrid, 128-expert top-8 MoE, RMSNorm, ViT/VCN, HI2 v7).
    pub const Inkling2 = ModelSpec(.{
        .name = "Inkling-2",
        .attn = .sliding_conv_hybrid,
        .ffn = .moe_topk,
        .norm = .rms_norm,
        .side_state = .none,
        .multimodal = .vit_vcn,
        .quant = .hi2_v7,
        .num_layers = 24,
        .hidden_size = 2304,
        .head_dim = 128,
        .num_heads = 24,
        .num_kv_heads = 8,
        .num_experts = 128,
        .experts_per_tok = 8,
        .sliding_window = 1024,
        .full_attn_interval = 6,
    });

    /// LFM3-Omni (Conv + SWA-256 + full GQA every 4th layer, dense SwiGLU, audio mel/codec, FITQ 2.0).
    pub const Lfm3 = ModelSpec(.{
        .name = "LFM3",
        .attn = .sliding_conv_hybrid,
        .ffn = .dense_swiglu,
        .norm = .qk_norm_rms,
        .side_state = .none,
        .multimodal = .audio_mel_codec,
        .quant = .fitq2,
        .num_layers = 24,
        .hidden_size = 2048,
        .head_dim = 128,
        .num_heads = 16,
        .num_kv_heads = 4,
        .sliding_window = 256,
        .full_attn_interval = 4,
        .full_attn_offset = 2,
        .max_rot_in = 128,
    });

    /// Hy4.1-Flash (Hybrid MLA, 512-expert top-16 Latent MoE, iHC-4, disk Engram, MXFP/INT4).
    pub const Hy41 = ModelSpec(.{
        .name = "Hy4.1",
        .attn = .mla,
        .ffn = .latent_moe,
        .norm = .hc_mhc,
        .side_state = .engram_disk,
        .multimodal = .text_only,
        .quant = .mxfp,
        .num_layers = 42,
        .hidden_size = 3072,
        .head_dim = 192,
        .num_heads = 32,
        .num_experts = 512,
        .experts_per_tok = 16,
        .latent_dim = 1536,
        .sliding_window = 512,
        // Sparse MLA on layers {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}; sliding MLA elsewhere.
        .full_attn_layer_mask = 0x22222222223,
        .hc_streams = 4,
        .has_sparse_index = true,
        .has_ngram_hash = true,
    });

    /// Diffusion Transformer (DiT) audio/video backbone (ACE-Music-V1-Flash / MiniMax-H3).
    pub const Dit = ModelSpec(.{
        .name = "ACE-Music-DiT",
        .attn = .gqa,
        .ffn = .dense_swiglu,
        .norm = .qk_norm_rms,
        .side_state = .none,
        .multimodal = .dit,
        .quant = .fp16,
        .num_layers = 24,
        .hidden_size = 1024,
        .head_dim = 64,
        .num_heads = 16,
        .num_kv_heads = 16,
    });

    /// Standalone audio mel/codec model trait preset.
    pub const AudioCodec = ModelSpec(.{
        .name = "Audio-Mel-Codec",
        .attn = .gqa,
        .ffn = .dense_swiglu,
        .norm = .rms_norm,
        .side_state = .none,
        .multimodal = .audio_mel_codec,
        .quant = .fp16,
        .num_layers = 12,
        .hidden_size = 1024,
        .head_dim = 64,
        .num_heads = 16,
        .num_kv_heads = 4,
    });
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "ModelSpec presets cover all supported model families and trait enums" {
    // Check kernel table wiring maps cleanly onto existing loader structs.
    try std.testing.expect(Presets.Qwen4.KernelTable == Hi2V7Kernels);
    try std.testing.expect(Presets.Inkling2.KernelTable == Hi2V7Kernels);
    try std.testing.expect(Presets.Mistral5.KernelTable == Fitq2Kernels);
    try std.testing.expect(Presets.MuseGlimmer15.KernelTable == Fitq2Kernels);
    try std.testing.expect(Presets.Lfm3.KernelTable == Fitq2Kernels);
    try std.testing.expect(Presets.DeepSeek41.KernelTable == void);
    try std.testing.expect(Presets.Hy41.KernelTable == void);
    try std.testing.expect(Presets.Dit.KernelTable == void);
    try std.testing.expect(Presets.AudioCodec.KernelTable == void);

    // Check architectural traits.
    try std.testing.expect(Presets.Qwen4.uses_moe);
    try std.testing.expect(Presets.Qwen4.uses_sparse_index);
    try std.testing.expect(Presets.Qwen4.uses_recurrent_state);
    try std.testing.expect(Presets.Qwen4.uses_hyper_connections);
    try std.testing.expect(Presets.Qwen4.uses_qk_norm);
    try std.testing.expect(Presets.Qwen4.uses_side_table);
    try std.testing.expect(!Presets.Qwen4.uses_disk_side_state);
    try std.testing.expect(Presets.Qwen4.uses_ngram_hash);
    try std.testing.expect(Presets.Qwen4.uses_vision_vcn);
    try std.testing.expectEqual(@as(u32, 8), Presets.Qwen4.gqa_ratio);
    for (0..Presets.Qwen4.config.num_layers) |li| {
        const idx: u32 = @intCast(li);
        try std.testing.expectEqual(((idx + 1) % 4) == 0, Presets.Qwen4.isFullAttnLayer(idx));
        try std.testing.expectEqual(((idx + 1) % 4) == 0, Presets.Qwen4GdnFitq2.isFullAttnLayer(idx));
    }

    try std.testing.expect(Presets.Qwen4GdnFitq2.uses_recurrent_state);
    try std.testing.expect(Presets.Qwen4GdnFitq2.uses_ngram_hash);
    try std.testing.expectEqual(@as(u32, 16384), Presets.Qwen4GdnFitq2.quant_dyn_lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), Presets.Mistral5.quant_dyn_lds_bytes);

    try std.testing.expect(Presets.Mistral5.uses_latent_moe);
    try std.testing.expect(Presets.Mistral5.uses_sparse_index);
    try std.testing.expect(Presets.Mistral5.uses_recurrent_state);
    try std.testing.expect(Presets.Mistral5.uses_vision_vcn);
    try std.testing.expectEqual(@as(u32, 16), Presets.Mistral5.gqa_ratio);
    for (0..Presets.Mistral5.config.num_layers) |li| {
        const idx: u32 = @intCast(li);
        const want = (idx == 5 or idx == 9 or idx == 14 or idx == 19 or
            idx == 24 or idx == 29 or idx == 34 or idx == 38);
        try std.testing.expectEqual(want, Presets.Mistral5.isFullAttnLayer(idx));
    }
    try std.testing.expect(!Presets.Mistral5.isFullAttnLayer(64));

    try std.testing.expect(Presets.DeepSeek41.uses_kv_latent);
    try std.testing.expect(Presets.DeepSeek41.uses_sparse_index);
    try std.testing.expect(Presets.DeepSeek41.uses_moe);
    try std.testing.expect(!Presets.DeepSeek41.uses_recurrent_state);
    try std.testing.expect(Presets.DeepSeek41.uses_disk_side_state);
    try std.testing.expect(Presets.DeepSeek41.uses_ngram_hash);
    try std.testing.expect(!Presets.DeepSeek41.has_prewired_quant_kernels);
    for (0..Presets.DeepSeek41.config.num_layers) |li| {
        try std.testing.expect(Presets.DeepSeek41.isFullAttnLayer(@intCast(li)));
    }

    try std.testing.expect(!Presets.MuseGlimmer15.uses_moe);
    try std.testing.expect(!Presets.MuseGlimmer15.uses_recurrent_state);
    try std.testing.expect(Presets.MuseGlimmer15.uses_qk_norm);
    try std.testing.expectEqual(@as(u32, 16), Presets.MuseGlimmer15.gqa_ratio);
    try std.testing.expect(!Presets.MuseGlimmer15.isFullAttnLayer(0));
    try std.testing.expect(Presets.MuseGlimmer15.isFullAttnLayer(3));
    for (0..Presets.MuseGlimmer15.config.num_layers) |li| {
        const idx: u32 = @intCast(li);
        try std.testing.expectEqual(((idx + 1) % 4) == 0, Presets.MuseGlimmer15.isFullAttnLayer(idx));
    }

    try std.testing.expect(Presets.Inkling2.uses_recurrent_state);
    try std.testing.expect(Presets.Inkling2.uses_moe);
    try std.testing.expect(Presets.Inkling2.uses_vision_vcn);
    try std.testing.expectEqual(@as(u32, 3), Presets.Inkling2.gqa_ratio);
    for (0..Presets.Inkling2.config.num_layers) |li| {
        const idx: u32 = @intCast(li);
        const want = (idx == 5 or idx == 11 or idx == 17 or idx == 23);
        try std.testing.expectEqual(want, Presets.Inkling2.isFullAttnLayer(idx));
    }

    try std.testing.expect(Presets.Lfm3.uses_recurrent_state);
    try std.testing.expect(Presets.Lfm3.uses_audio_codec);
    try std.testing.expect(!Presets.Lfm3.uses_moe);
    for (0..Presets.Lfm3.config.num_layers) |li| {
        const idx: u32 = @intCast(li);
        const want = (idx == 2 or idx == 6 or idx == 10 or idx == 14 or idx == 18 or idx == 22);
        try std.testing.expectEqual(want, Presets.Lfm3.isFullAttnLayer(idx));
    }

    try std.testing.expect(Presets.Hy41.uses_kv_latent);
    try std.testing.expect(Presets.Hy41.uses_sparse_index);
    try std.testing.expect(Presets.Hy41.uses_latent_moe);
    try std.testing.expect(!Presets.Hy41.uses_recurrent_state);
    try std.testing.expect(Presets.Hy41.uses_disk_side_state);
    try std.testing.expect(Presets.Hy41.uses_ngram_hash);
    try std.testing.expect(Presets.Hy41.uses_hyper_connections);

    // Plain MLA without sparse indexer keeps uses_sparse_index == false.
    const PlainMla = ModelSpec(.{
        .name = "Plain-MLA",
        .attn = .mla,
        .ffn = .dense_swiglu,
        .norm = .rms_norm,
        .quant = .fp16,
    });
    try std.testing.expect(PlainMla.uses_kv_latent);
    try std.testing.expect(!PlainMla.uses_sparse_index);
    for (0..Presets.Hy41.config.num_layers) |li| {
        const idx: u32 = @intCast(li);
        const want = (idx == 0 or idx == 1 or (idx >= 5 and (idx - 1) % 4 == 0));
        try std.testing.expectEqual(want, Presets.Hy41.isFullAttnLayer(idx));
    }
    try std.testing.expect(!Presets.Hy41.isFullAttnLayer(64));

    try std.testing.expect(Presets.Dit.uses_dit_diffusion);
    try std.testing.expect(!Presets.Dit.uses_recurrent_state);
    try std.testing.expect(!Presets.Dit.isQuantized());
    for (0..Presets.Dit.config.num_layers) |li| {
        try std.testing.expect(Presets.Dit.isFullAttnLayer(@intCast(li)));
    }
    try std.testing.expect(Presets.AudioCodec.uses_audio_codec);
    try std.testing.expect(!Presets.AudioCodec.uses_recurrent_state);
    try std.testing.expect(!Presets.AudioCodec.isQuantized());
    for (0..Presets.AudioCodec.config.num_layers) |li| {
        try std.testing.expect(Presets.AudioCodec.isFullAttnLayer(@intCast(li)));
    }

    // Zero-size comptime contract check.
    const MockRunner = struct {
        pub const Spec = Presets.Mistral5;
    };
    comptime assertImplementsContract(MockRunner);
    try std.testing.expect(comptime isModelSpec(Presets.Qwen4));
    try std.testing.expect(comptime isModelSpec(Presets.Mistral5));
    try std.testing.expect(std.mem.indexOf(u8, Presets.Mistral5.contractSummary(), "attn=dsa_sparse") != null);

    // Reject unrelated structs masquerading as ModelSpec.
    const FakeDeclNames = struct {
        pub const config: ModelSpecConfig = Presets.Mistral5.config;
        pub const attn: AttnKind = .dsa_sparse;
        pub const ffn: FfnKind = .latent_moe;
        pub const norm: NormKind = .hc_mhc;
        pub const side_state: SideStateKind = .none;
        pub const multimodal: MultimodalKind = .vit_vcn;
        pub const quant: QuantKind = .fitq2;
        pub const KernelTable = Fitq2Kernels;
    };
    const FakeWrongConfigType = struct {
        pub const config: u32 = 42;
        pub const __model_spec_brand: type = ModelSpecBrand;
    };
    const FakeForgedBrand = struct {
        pub const __model_spec_brand: type = ModelSpecBrand;
        pub const config: ModelSpecConfig = Presets.Mistral5.config;
        pub const attn: AttnKind = .dsa_sparse;
        pub const ffn: FfnKind = .latent_moe;
        pub const norm: NormKind = .hc_mhc;
        pub const side_state: SideStateKind = .none;
        pub const multimodal: MultimodalKind = .vit_vcn;
        pub const quant: QuantKind = .fitq2;
        pub const KernelTable = Fitq2Kernels;
    };
    const FakeBadConfig = struct {
        pub const config: ModelSpecConfig = .{
            .name = "Bad",
            .attn = .gqa,
            .ffn = .dense_swiglu,
            .norm = .rms_norm,
            .quant = .fp16,
            .num_layers = 0,
        };
    };
    try std.testing.expect(comptime !isModelSpec(FakeDeclNames));
    try std.testing.expect(comptime !isModelSpec(FakeWrongConfigType));
    try std.testing.expect(comptime !isModelSpec(FakeForgedBrand));
    try std.testing.expect(comptime !isModelSpec(FakeBadConfig));
    try std.testing.expect(comptime !isModelSpec(u32));
}

test "ModelSpec delegates dispatch policy to arch_policy without arch strings" {
    const rdna2_caps: ArchCaps = .{
        .l3_infinity_cache_mb = 128,
        .cu_count = 72,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .has_wmma_i8 = false,
        .has_dot4_i8 = true,
        .l2_mb = 4,
        .vram_bytes = 32 * 1024 * 1024 * 1024,
    };
    const rdna3_caps: ArchCaps = .{
        .l3_infinity_cache_mb = 96,
        .cu_count = 96,
        .vgprs_per_simd = 1536,
        .vgpr_granule = 24,
        .has_wmma_i8 = true,
        .has_dot4_i8 = true,
        .l2_mb = 6,
        .vram_bytes = 24 * 1024 * 1024 * 1024,
    };
    const mib: u64 = 1024 * 1024;

    // SLC policy matches arch_policy thresholds.
    try std.testing.expect(!Presets.Qwen4.shouldUseSlc(rdna2_caps, 96 * mib, true));
    try std.testing.expect(Presets.Qwen4.shouldUseSlc(rdna2_caps, 97 * mib, true));
    try std.testing.expect(!Presets.Qwen4.shouldUseSlc(rdna2_caps, 128 * mib, false));

    // Split-K scales with live CU count.
    try std.testing.expectEqual(@as(u32, 9), Presets.Mistral5.chooseSplitK(rdna2_caps, 4, 4, 64, 16));
    try std.testing.expectEqual(@as(u32, 12), Presets.Mistral5.chooseSplitK(rdna3_caps, 4, 4, 64, 16));

    // Wave32 VGPR occupancy matches arch_policy.
    try std.testing.expectEqual(@as(u32, 16), Presets.MuseGlimmer15.defaultMinWavesForVgprs(rdna2_caps, 64));
    try std.testing.expectEqual(@as(u32, 16), Presets.MuseGlimmer15.defaultMinWavesForVgprs(rdna3_caps, 96));

    // GEMM mode dispatch relies purely on INT8 capability flags + QuantKind.
    const no_int8_caps: ArchCaps = .{
        .l3_infinity_cache_mb = 0,
        .cu_count = 40,
        .vgprs_per_simd = 1024,
        .vgpr_granule = 16,
        .has_wmma_i8 = false,
        .has_dot4_i8 = false,
        .l2_mb = 4,
        .vram_bytes = 8 * 1024 * 1024 * 1024,
    };
    const wmma_only_caps: ArchCaps = .{
        .l3_infinity_cache_mb = 96,
        .cu_count = 96,
        .vgprs_per_simd = 1536,
        .vgpr_granule = 24,
        .has_wmma_i8 = true,
        .has_dot4_i8 = false,
        .l2_mb = 6,
        .vram_bytes = 24 * 1024 * 1024 * 1024,
    };
    try std.testing.expectEqual(@as(?GemmMode, .wave32_sdot4), Presets.Mistral5.recommendGemmMode(rdna2_caps));
    try std.testing.expectEqual(@as(?GemmMode, .wmma_i8), Presets.Mistral5.recommendGemmMode(rdna3_caps));
    try std.testing.expectEqual(@as(?GemmMode, .wmma_i8), Presets.Qwen4.recommendGemmMode(rdna3_caps));
    try std.testing.expectEqual(@as(?GemmMode, .wmma_i8), Presets.Qwen4.recommendGemmMode(wmma_only_caps));
    try std.testing.expectEqual(@as(?GemmMode, null), Presets.Mistral5.recommendGemmMode(no_int8_caps));
    try std.testing.expectEqual(@as(?GemmMode, null), Presets.Qwen4.recommendGemmMode(no_int8_caps));
    try std.testing.expectEqual(@as(?GemmMode, null), Presets.Dit.recommendGemmMode(rdna3_caps));
    try std.testing.expectEqual(@as(?GemmMode, null), Presets.DeepSeek41.recommendGemmMode(rdna3_caps));
    try std.testing.expectEqual(@as(?GemmMode, null), Presets.Dit.recommendGemmMode(rdna2_caps));
    try std.testing.expectEqual(@as(?GemmMode, null), Presets.DeepSeek41.recommendGemmMode(rdna2_caps));
}

test "ModelSpec bindRequired and bindOptional compose kernel_bundle cleanly" {
    const Bundle = struct {
        k0: hal.KernelDesc,
    };
    const OptBundle = struct {
        opt: ?hal.KernelDesc,
    };
    const Mock = struct {
        fn getKernel(_: *anyopaque, mod: hal.ModuleHandle, sym: [:0]const u8) hal.Error!hal.KernelDesc {
            if (std.mem.eql(u8, sym, "k_ok")) {
                return .{
                    .module_idx = mod.idx,
                    .symbol_ptr = 0x42,
                    .kernarg_size = 0,
                    .group_segment_size = 0,
                    .private_segment_size = 0,
                    .hidden_offset = null,
                };
            }
            return error.KernelNotFound;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return hal.METAL_GFX_TARGET;
        }
    };
    var dummy: u8 = 0;
    var vt: hal.DeviceHAL.VTable = undefined;
    vt = .{
        .initDevices = undefined,
        .deinit = undefined,
        .gpuInfo = null,
        .allocMem = undefined,
        .importDmabuf = undefined,
        .freeMem = undefined,
        .enablePeerAccess = undefined,
        .loadHsaco = undefined,
        .getKernel = Mock.getKernel,
        .createQueue = undefined,
        .destroyQueue = undefined,
        .submitKernel = undefined,
        .submitKernelEx = undefined,
        .flushQueue = undefined,
        .submitBarrier = undefined,
        .waitSignal = undefined,
        .pollSignal = undefined,
        .submitCopyAsync = undefined,
        .submitCopyBatchAsync = undefined,
        .copyH2D = undefined,
        .copyD2H = undefined,
        .allocSignal = undefined,
        .freeSignal = undefined,
        .simdCount = undefined,
        .gfxTarget = Mock.gfxTarget,
        .beginGraphCapture = undefined,
        .endGraphCapture = undefined,
        .replayGraph = undefined,
    };
    const dev: hal.DeviceHAL = .{ .ctx = &dummy, .vtable = &vt };
    const mod: hal.ModuleHandle = .{ .dev_idx = 0, .idx = 3 };

    const req = try Presets.Lfm3.bindRequired(Bundle, dev, mod, .{ .k0 = "k_ok" });
    try std.testing.expectEqual(@as(u64, 0x42), req.k0.symbol_ptr);
    try std.testing.expectEqual(@as(usize, 3), req.k0.module_idx);

    const opt = try Presets.Lfm3.bindOptional(OptBundle, dev, mod, .{ .opt = "k_absent" }, .allow_missing);
    try std.testing.expect(opt.opt == null);
}
