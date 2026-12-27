const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};
const hi2_v6 = @import("hi2_v6.zig");

pub const Inkling2Defaults = struct {
    pub const vocab_size: u32 = 200_058;
    pub const padded_vocab_size: u32 = 201_024;
    pub const max_position_embeddings: usize = 1_048_576;
    pub const hidden_size: u32 = 2304;
    pub const num_hidden_layers: u32 = 24;
    pub const loop_start: u32 = 6;
    pub const loop_end: u32 = 18;
    pub const loop_num_passes: u32 = 3;
    pub const loop_gate_rank: u32 = 64;
    pub const num_attention_heads: u32 = 24;
    pub const num_key_value_heads: u32 = 8;
    pub const head_dim: u32 = 128;
    pub const sliding_window_size: u32 = 1024;
    pub const d_rel: u32 = 16;
    pub const rel_extent: u32 = 1024;
    pub const log_scaling_n_floor: u32 = 8192;
    pub const log_scaling_alpha: f32 = 0.1;
    pub const rms_norm_eps: f32 = 1.0e-6;
    pub const sconv_kernel_size: u32 = 4;
    pub const intermediate_size: u32 = 1152;
    pub const n_routed_experts: u32 = 128;
    pub const num_experts_per_tok: u32 = 8;
    pub const route_scale: f32 = 8.0;
    pub const qk_l2_clip_threshold: f32 = 22.627416997969522;
    pub const rel_l2_clip_threshold: f32 = 8.0;
    pub const n_layers_per_attn_res_block: u32 = 6;
    pub const mlp_gate_softcap: f32 = 4.0;
    pub const mlp_up_softcap: f32 = 25.0;
    pub const final_logit_softcapping: f32 = 30.0;
    pub const image_token_id: u32 = 200_054;
};

const cfg = Inkling2Defaults;

pub const ModelArch = enum {
    inkling2_loop,
    qwen4_moe,
    lfm3_omni,
    lfm3_vl,
    lfm3,
    deepseek41,
    mistral5,
    muse_glimmer,
    modernbert,
    hy41,
};

pub const D1AttentionKind = enum {
    causal,
    state,
    prompt,
    set,
};

pub const D1BoxEdges = enum {
    median,
    interp,
};

pub const QuantFormat = enum {
    none,
    hi2_v4_1,
    hi2_v5_0,
    hi2_v6_0,
    hi2_v6_1,
    hi2_v7_0,
    hi4_v0,
    iq4_nl,
    iq4_xs,
    ggml,
    fitq,
    fractional_q4,
    mxfp4,
    mxfp8,
    mxfp4_mxfp8,
    trellismx,

    pub fn isHi2V6(self: QuantFormat) bool {
        return self == .hi2_v6_0 or self == .hi2_v6_1;
    }

    pub fn isHi2V7(self: QuantFormat) bool {
        return self == .hi2_v7_0;
    }

    pub fn isHi4(self: QuantFormat) bool {
        return self == .hi4_v0;
    }

    pub fn isIq4(self: QuantFormat) bool {
        return self == .iq4_nl or self == .iq4_xs;
    }

    pub fn isGgml(self: QuantFormat) bool {
        return self == .ggml or self.isIq4();
    }

    pub fn isFitq(self: QuantFormat) bool {
        return self == .fitq;
    }

    pub fn isFractionalQ4(self: QuantFormat) bool {
        return self == .fractional_q4;
    }

    pub fn isMxfp(self: QuantFormat) bool {
        return self == .mxfp4 or self == .mxfp8 or self == .mxfp4_mxfp8;
    }

    pub fn isTrellisMx(self: QuantFormat) bool {
        return self == .trellismx;
    }
};

pub const KvLatentFormat = enum(u8) {
    bf16 = 0,
    e4m3_e4m3_16 = 1,
    e4m3_ue8m0_32 = 2,
};

pub const ChatTemplateKind = enum {
    inkling2,
    chatml,
    lfm3,
    mistral5,
    muse_glimmer,
    deepseek41,
};

pub const OutputGateKind = enum(u32) {
    sigmoid = 0,
    silu = 1,
};

pub const MAX_MOE_TOPK_SUPPORTED: u32 = 16;

/// Test-time MoE token-alpha norm rescaling mode (Ebing & Glavas, arXiv:2612.13386,
/// EMNLP 2026 Eq. 4). `auto` enables rescaling iff active `r != num_experts_per_tok`.
pub const MoeTokenAlphaMode = enum {
    auto,
    on,
    off,
};

pub fn parseMoeTokenAlphaMode(s: []const u8) ?MoeTokenAlphaMode {
    if (std.mem.eql(u8, s, "auto")) return .auto;
    if (std.mem.eql(u8, s, "on")) return .on;
    if (std.mem.eql(u8, s, "off")) return .off;
    return null;
}

pub const ModelConfig = struct {
    // Architecture & quantization dispatch
    arch: ModelArch = .inkling2_loop,
    quant_format: QuantFormat = .hi2_v4_1,
    quant_version: u32 = 4,
    hi2_rot_in: u16 = 128,
    hi2_rot_out: u16 = 1,
    hi2_blk_k: u32 = 0,
    hi2_outer_svh: bool = false,
    hi4_group_size: u32 = 32,
    hi4_rotation: bool = true,
    hi4_activation_qad: bool = false,
    hi4_had_block: u32 = 128,
    hi4_midrise16: bool = false,
    hi4_use_asym_zp: bool = false,
    hi2_col_seed: u32 = hi2_v6.SEED_COL,
    hi2_row_seed: u32 = hi2_v6.SEED_ROW_V6,
    hi2_profile_buf: [32]u8 = @splat(0),
    hi2_profile_len: u8 = 0,
    hi2_codebook_buf: [32]u8 = @splat(0),
    hi2_codebook_len: u8 = 0,
    hi2_requires_mask: u64 = 0,
    hi2_has_requires: bool = false,
    chat_template: ChatTemplateKind = .inkling2,

    // Text backbone
    vocab_size: u32 = cfg.vocab_size,
    padded_vocab_size: u32 = cfg.padded_vocab_size,
    max_position_embeddings: usize = cfg.max_position_embeddings,
    hidden_size: u32 = cfg.hidden_size,
    num_hidden_layers: u32 = cfg.num_hidden_layers,
    intermediate_size: u32 = cfg.intermediate_size,
    n_routed_experts: u32 = cfg.n_routed_experts,
    num_experts_per_tok: u32 = cfg.num_experts_per_tok,
    num_attention_heads: u32 = cfg.num_attention_heads,
    num_key_value_heads: u32 = cfg.num_key_value_heads,
    head_dim: u32 = cfg.head_dim,
    d_rel: u32 = cfg.d_rel,
    rel_extent: u32 = cfg.rel_extent,
    sliding_window_size: u32 = cfg.sliding_window_size,
    sconv_kernel_size: u32 = cfg.sconv_kernel_size,
    n_layers_per_attn_res_block: u32 = cfg.n_layers_per_attn_res_block,
    local_layer_mask: u64 = defaultLocalLayerMask(),

    // Loop / AttnRes
    loop_start: u32 = cfg.loop_start,
    loop_end: u32 = cfg.loop_end,
    loop_num_passes: u32 = cfg.loop_num_passes,
    loop_gate_rank: u32 = cfg.loop_gate_rank,

    // Qwen4 hybrid GDN / sparse attention / HC / PLE / MRoPE fields
    full_attention_interval: u32 = 4,
    full_attn_layer_mask: u64 = 0,
    full_attn_layer_mask_hi: u64 = 0,
    shared_expert_intermediate_size: u32 = 0,
    hc_count: u32 = 1,
    hc_lowrank: u32 = 0,
    linear_conv_kernel_dim: u32 = 0,
    linear_key_head_dim: u32 = 0,
    linear_num_key_heads: u32 = 0,
    linear_num_value_heads: u32 = 0,
    linear_value_head_dim: u32 = 0,
    indexer_budget: u32 = 0,
    indexer_compress_ratio: u32 = 0,
    indexer_head_dim: u32 = 0,
    indexer_kv_heads: u32 = 0,
    indexer_n_heads: u32 = 0,
    ple_layer_id: ?u32 = null,
    ple_embed_dim: u32 = 0,
    ple_conv_kernel_size: u32 = 0,
    ngram_size: u32 = 0,
    ngram_vocab_size_base: u32 = 0,
    heads_per_ngram: u32 = 0,
    split_ngram_parts: u32 = 0,
    make_ngram_vocab_size_divisible_by: u32 = 512,
    output_gate_type: OutputGateKind = .sigmoid,
    norm_topk_prob: bool = true,
    moe_topk_override: ?u32 = null,
    moe_token_alpha: MoeTokenAlphaMode = .auto,
    rope_theta: f32 = 10_000_000.0,
    partial_rotary_factor: f32 = 1.0,
    mrope_interleaved: bool = false,
    mrope_section: [3]u32 = .{ 0, 0, 0 },

    // DeepSeek-V4.1 sparse MLA + Engram + MXFP4/MXFP8 fields
    q_lora_rank: u32 = 0,
    kv_lora_rank: u32 = 0,
    o_groups: u32 = 0,
    o_lora_rank: u32 = 0,
    qk_nope_head_dim: u32 = 0,
    qk_rope_head_dim: u32 = 0,
    v_head_dim: u32 = 0,
    hc_sinkhorn_iters: u32 = 20,
    hc_eps: f32 = 1e-6,
    swiglu_limit: f32 = 0.0,
    compress_rope_theta: f32 = 0.0,
    compress_ratios: [64]u32 = @splat(0),
    compress_ratios_len: u8 = 0,
    kv_source_layer_ids: [16]i32 = @splat(-1),
    kv_source_layer_ids_len: u8 = 0,
    index_source_layer_ids: [16]i32 = @splat(-1),
    index_source_layer_ids_len: u8 = 0,
    candidate_source_layer_id: i32 = -1,
    candidate_topk_blocks: u32 = 0,
    candidate_block_size: u32 = 0,
    engram_layer_mask: u64 = 0,
    engram_layer_ids: [8]u32 = @splat(0),
    engram_layer_ids_len: u8 = 0,
    engram_max_ngram_size: u32 = 0,
    engram_n_heads: u32 = 0,
    engram_head_dim: u32 = 0,
    engram_pad_token_id: u32 = 0,
    engram_num_embeddings: u32 = 0,
    engram_num_embeddings_per_layer: [8]u64 = @splat(0),
    engram_vocab_size: u32 = 0,
    engram_compressed_vocab_size: u32 = 0,
    scoring_func_sqrtsoftplus: bool = true,
    rope_compress_factor: f32 = 16.0,
    rope_compress_beta_fast: f32 = 32.0,
    rope_compress_beta_slow: f32 = 1.0,
    rope_compress_orig_max_pos: u32 = 65_536,
    rope_main_factor: f32 = 1.0,
    rope_main_orig_max_pos: u32 = 1_048_576,
    routed_scaling_factor: f32 = 1.0,
    mxfp_group_size: u32 = 32,
    kv_latent_format: KvLatentFormat = .e4m3_ue8m0_32,
    index_key_format: KvLatentFormat = .e4m3_e4m3_16,

    // Mistral-5-Nano (GDP + DSA + Shortcut Latent MoE + Wide Residual)
    wide_residual_streams: u32 = 1,
    wide_residual_max_forget: f32 = 0.0,
    hybrid_layer_pattern_buf: [128]u8 = @splat(0),
    hybrid_layer_pattern_len: u8 = 0,
    num_populated_layers: u32 = 0,
    gdp_n_qk_heads: u32 = 24,
    gdp_n_v_heads: u32 = 24,
    gdp_qk_head_dim: u32 = 128,
    gdp_v_head_dim: u32 = 64,
    gdp_conv_kernel_size: u32 = 4,
    gdp_num_householder: u32 = 3,
    dsa_n_heads: u32 = 4,
    dsa_head_dim: u32 = 128,
    dsa_topk: u32 = 2048,
    dsa_norm_eps: f32 = 1e-6,
    moe_latent_dim: u32 = 0,
    squared_relu_clamp_scale: f32 = 0.0,

    // Scaling & softcaps
    final_logit_softcapping: f32 = cfg.final_logit_softcapping,
    output_multiplier: f32 = 1.0,
    qk_scale_factor: f32 = 1.0,
    mlp_gate_softcap: f32 = cfg.mlp_gate_softcap,
    mlp_up_softcap: f32 = cfg.mlp_up_softcap,
    rms_norm_eps: f32 = cfg.rms_norm_eps,
    post_norm_eps: f32 = 1.0e-8,
    fq4_group_size: u32 = 256,
    route_scale: f32 = cfg.route_scale,
    qk_l2_clip_threshold: f32 = cfg.qk_l2_clip_threshold,
    rel_l2_clip_threshold: f32 = cfg.rel_l2_clip_threshold,
    log_scaling_alpha: f32 = cfg.log_scaling_alpha,
    log_scaling_n_floor: u32 = cfg.log_scaling_n_floor,

    // MTP / DSpark
    mtp_hidden_size: u32 = cfg.hidden_size,
    mtp_intermediate_size: u32 = 9216,
    mtp_markov_rank: u32 = 256,
    mtp_num_hidden_layers: u32 = 3,
    mtp_depth: u32 = 0,
    mtp_block_size: u32 = 8,
    mtp_num_attention_heads: u32 = cfg.num_attention_heads,
    mtp_num_key_value_heads: u32 = cfg.num_key_value_heads,
    mtp_head_dim: u32 = cfg.head_dim,
    mtp_sliding_window_size: u32 = cfg.sliding_window_size,
    mtp_rope_theta: f32 = 1_000_000.0,
    mtp_rms_norm_eps: f32 = cfg.rms_norm_eps,
    dspark_noise_token_id: u32 = 128_799,
    dspark_target_layer_ids: [8]u32 = @splat(0),
    dspark_target_layer_ids_len: u8 = 0,
    dspark_n_routed_experts: u32 = 0,
    dspark_num_experts_per_tok: u32 = 0,

    // Vision encoder
    vis_hidden_size: u32 = 1024,
    vis_num_hidden_layers: u32 = 23,
    vis_num_attention_heads: u32 = 16,
    vis_projection_hidden_dim: u32 = 4096,
    vis_native_patch_size: u32 = 20,
    vis_adapter_merge_size: u32 = 2,
    vis_posemb_grid_size: u32 = 32,
    vis_layer_norm_eps: f32 = 1.0e-5,
    vis_depth: u32 = 27,
    vis_intermediate_size: u32 = 4304,
    vis_out_hidden_size: u32 = 2048,
    vis_num_heads: u32 = 16,
    vis_patch_size: u32 = 16,
    vis_temporal_patch_size: u32 = 2,
    vis_spatial_merge_size: u32 = 2,
    vis_num_position_embeddings: u32 = 2304,
    vis_image_size: u32 = 1540,
    vis_rope_theta: f32 = 10_000.0,
    vis_image_break_token_id: ?u32 = null,
    vis_image_end_token_id: ?u32 = null,
    vis_pre_mm_norm: bool = true,
    vis_projector_gelu_tanh: bool = true,

    // Special tokens & sampling defaults
    eos_token_id: ?u32 = null,
    eos_token_ids: [4]u32 = .{ 0, 0, 0, 0 },
    eos_token_count: u8 = 0,
    pad_token_id: ?u32 = null,
    bos_token_id: ?u32 = null,
    image_token_id: ?u32 = cfg.image_token_id,
    video_token_id: ?u32 = null,
    vision_start_token_id: ?u32 = null,
    vision_end_token_id: ?u32 = null,
    default_temperature: ?f32 = null,

    // Liquid AI d1 / System One decision model configuration
    is_d1: bool = false,
    d1_codes: u32 = 1,
    d1_attention: D1AttentionKind = .causal,
    d1_numbers: bool = false,
    d1_set_size: u32 = 4,
    d1_vision_max_pixels: u32 = 1024 * 1024,
    d1_box_edges: D1BoxEdges = .median,
    d1_prompt: u32 = 1,

    pub fn hybridLayerPatternSlice(self: *const ModelConfig) []const u8 {
        return self.hybrid_layer_pattern_buf[0..self.hybrid_layer_pattern_len];
    }

    pub fn hi2Profile(self: *const ModelConfig) []const u8 {
        return self.hi2_profile_buf[0..self.hi2_profile_len];
    }

    pub fn hi2Codebook(self: *const ModelConfig) []const u8 {
        return self.hi2_codebook_buf[0..self.hi2_codebook_len];
    }

    pub fn addEosTokenId(self: *ModelConfig, id: u32) void {
        if (self.eos_token_id == null) self.eos_token_id = id;
        for (self.eos_token_ids[0..self.eos_token_count]) |existing| {
            if (existing == id) return;
        }
        if (self.eos_token_count < self.eos_token_ids.len) {
            self.eos_token_ids[self.eos_token_count] = id;
            self.eos_token_count += 1;
        }
    }

    pub fn eosTokenSlice(self: *const ModelConfig) []const u32 {
        return self.eos_token_ids[0..self.eos_token_count];
    }

    pub fn isEosToken(self: *const ModelConfig, tok: u32) bool {
        for (self.eos_token_ids[0..self.eos_token_count]) |eid| {
            if (eid == tok) return true;
        }
        if (self.eos_token_id) |eid| return tok == eid;
        return false;
    }

    fn addEosTokenIdsFromJson(self: *ModelConfig, val: std.json.Value) void {
        switch (val) {
            .integer => |i| {
                if (i >= 0 and i <= std.math.maxInt(u32)) self.addEosTokenId(@intCast(i));
            },
            .array => |arr| {
                for (arr.items) |it| {
                    if (it == .integer and it.integer >= 0 and it.integer <= std.math.maxInt(u32)) {
                        self.addEosTokenId(@intCast(it.integer));
                    }
                }
            },
            else => {},
        }
    }

    pub fn defaultLocalLayerMask() u64 {
        var mask: u64 = 0;
        var l: u32 = 0;
        while (l < cfg.num_hidden_layers) : (l += 1) {
            if (((l + 1) % cfg.n_layers_per_attn_res_block) != 0) {
                mask |= (@as(u64, 1) << @intCast(l));
            }
        }
        return mask;
    }

    pub fn isSlidingLayer(self: *const ModelConfig, layer_idx: u32) bool {
        if (self.arch == .muse_glimmer) {
            return !self.isFullAttnLayer(layer_idx);
        }
        if (layer_idx < 64) {
            return (self.local_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
        }
        return ((layer_idx + 1) % self.n_layers_per_attn_res_block) != 0;
    }

    pub fn isLoopLayer(self: *const ModelConfig, layer_idx: u32) bool {
        return layer_idx >= self.loop_start and layer_idx < self.loop_end;
    }

    pub fn totalVisits(self: *const ModelConfig) u32 {
        const span = self.loop_end -| self.loop_start;
        const extra_passes = self.loop_num_passes -| 1;
        return self.num_hidden_layers + extra_passes * span;
    }

    pub fn swaVisits(self: *const ModelConfig) u32 {
        var swa: u32 = 0;
        var l: u32 = 0;
        while (l < self.num_hidden_layers) : (l += 1) {
            if (self.isSlidingLayer(l)) {
                swa += if (self.isLoopLayer(l)) self.loop_num_passes else 1;
            }
        }
        return swa;
    }

    pub fn fullAttnVisits(self: *const ModelConfig) u32 {
        return self.totalVisits() -| self.swaVisits();
    }

    pub fn isPleLayer(self: *const ModelConfig, layer_idx: u32) bool {
        if (self.ple_layer_id) |pid| {
            return (layer_idx + 1) == pid;
        }
        return false;
    }

    pub fn isFullAttnLayer(self: *const ModelConfig, layer_idx: u32) bool {
        if (self.arch == .qwen4_moe or self.arch == .muse_glimmer) {
            if (layer_idx < 64) {
                return (self.full_attn_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
            }
            if (layer_idx < 128) {
                return (self.full_attn_layer_mask_hi & (@as(u64, 1) << @intCast(layer_idx - 64))) != 0;
            }
            return ((layer_idx + 1) % @max(@as(u32, 1), self.full_attention_interval)) == 0;
        }
        return !self.isSlidingLayer(layer_idx);
    }

    pub fn glimmerLayerRopeTheta(self: *const ModelConfig, layer_idx: u32) f32 {
        return if (self.isFullAttnLayer(layer_idx)) 0.0 else self.rope_theta;
    }

    pub fn validateKernelSupport(self: *const ModelConfig) !void {
        switch (self.arch) {
            .inkling2_loop => {
                if (self.hidden_size != cfg.hidden_size or
                    self.num_hidden_layers != cfg.num_hidden_layers or
                    self.n_routed_experts != cfg.n_routed_experts or
                    self.intermediate_size != cfg.intermediate_size or
                    self.num_attention_heads != cfg.num_attention_heads or
                    self.num_key_value_heads != cfg.num_key_value_heads or
                    self.head_dim != cfg.head_dim)
                {
                    return error.UnsupportedModelDimensions;
                }
            },
            .lfm3_omni, .lfm3_vl, .lfm3 => {
                if (self.hidden_size != 2048 or
                    self.num_hidden_layers != 24 or
                    self.num_attention_heads != 16 or
                    self.num_key_value_heads != 4 or
                    self.head_dim != 128)
                {
                    return error.UnsupportedModelDimensions;
                }
            },
            .qwen4_moe => {
                if (self.hidden_size < 128 or
                    self.hidden_size > 4096 or
                    (self.hidden_size % 128) != 0 or
                    self.num_hidden_layers < 1 or
                    self.num_hidden_layers > 128 or
                    self.n_routed_experts < 1 or
                    self.n_routed_experts > 512 or
                    self.num_experts_per_tok < 1 or
                    self.num_experts_per_tok > 16 or
                    self.intermediate_size < 128 or
                    (self.intermediate_size % 128) != 0 or
                    self.shared_expert_intermediate_size < 128 or
                    (self.shared_expert_intermediate_size % 128) != 0 or
                    self.hc_count != 4 or
                    self.hc_lowrank < 64 or
                    (self.hc_lowrank % 64) != 0 or
                    self.head_dim != 256 or
                    self.num_attention_heads < 1 or
                    self.num_key_value_heads < 1 or
                    (self.num_attention_heads % self.num_key_value_heads) != 0 or
                    self.linear_conv_kernel_dim != 4 or
                    self.linear_key_head_dim != 128 or
                    self.linear_value_head_dim != 128 or
                    self.indexer_head_dim != 128 or
                    self.indexer_compress_ratio != 4)
                {
                    return error.UnsupportedModelDimensions;
                }
            },
            .deepseek41, .hy41 => {
                if (self.hidden_size < 128 or
                    (self.hidden_size % 128) != 0 or
                    self.num_hidden_layers < 1 or
                    self.num_hidden_layers > 256 or
                    self.num_attention_heads < 1 or
                    self.qk_rope_head_dim == 0 or
                    self.n_routed_experts > 512)
                {
                    return error.UnsupportedModelDimensions;
                }
            },
            .mistral5 => {
                if (self.hidden_size < 128 or
                    (self.hidden_size % 128) != 0 or
                    self.num_hidden_layers < 1 or
                    self.num_hidden_layers > 128 or
                    self.num_attention_heads < 1 or
                    self.head_dim == 0 or
                    self.wide_residual_streams != 3 or
                    self.gdp_qk_head_dim != 128 or
                    self.gdp_v_head_dim != 64 or
                    self.gdp_conv_kernel_size != 4 or
                    self.gdp_num_householder != 3 or
                    self.hybrid_layer_pattern_len == 0)
                {
                    return error.UnsupportedModelDimensions;
                }
            },
            .muse_glimmer => {
                if (self.hidden_size < 256 or
                    (self.hidden_size % 256) != 0 or
                    self.intermediate_size < 256 or
                    (self.intermediate_size % 256) != 0 or
                    self.num_hidden_layers < 1 or
                    self.num_hidden_layers > 128 or
                    self.num_attention_heads < 1 or
                    self.num_key_value_heads < 1 or
                    (self.num_attention_heads % self.num_key_value_heads) != 0 or
                    (self.num_attention_heads / self.num_key_value_heads) > 16 or
                    self.head_dim != 128 or
                    self.vocab_size == 0 or
                    (self.quant_format == .fractional_q4 and self.fq4_group_size != 256))
                {
                    return error.UnsupportedModelDimensions;
                }
            },
            .modernbert => {
                if (self.hidden_size == 0 or
                    self.intermediate_size == 0 or
                    self.num_hidden_layers < 1 or
                    self.num_hidden_layers > 128 or
                    self.num_attention_heads < 1 or
                    self.head_dim == 0 or
                    (self.head_dim % 2) != 0 or
                    self.hidden_size != self.num_attention_heads * self.head_dim or
                    self.vocab_size == 0)
                {
                    return error.UnsupportedModelDimensions;
                }
            },
        }
    }

    pub fn activeMoeTopk(self: *const ModelConfig) u32 {
        return self.moe_topk_override orelse self.num_experts_per_tok;
    }

    pub fn allocMoeTopk(self: *const ModelConfig) u32 {
        return @max(self.num_experts_per_tok, self.activeMoeTopk());
    }

    pub fn isMoeTokenAlphaActive(self: *const ModelConfig) bool {
        const r = self.activeMoeTopk();
        return switch (self.moe_token_alpha) {
            .auto => r != self.num_experts_per_tok,
            .on => true,
            .off => false,
        };
    }

    pub fn moeRouterAlphaTrainedTopk(self: *const ModelConfig) ?u32 {
        if (!self.isMoeTokenAlphaActive()) return null;
        const r = self.activeMoeTopk();
        if (r == self.num_experts_per_tok) return null;
        return self.num_experts_per_tok;
    }

    pub fn validateMoeTopkOverride(self: *const ModelConfig) !void {
        const r = self.activeMoeTopk();
        if (r == 0 or r > MAX_MOE_TOPK_SUPPORTED or r > self.n_routed_experts) {
            return error.UnsupportedMoeTopk;
        }
    }

    pub fn applyGenerationConfigJson(self: *ModelConfig, allocator: std.mem.Allocator, gen_json_bytes: []const u8) void {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, gen_json_bytes, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const obj = parsed.value.object;
        if (obj.get("eos_token_id")) |ev| self.addEosTokenIdsFromJson(ev);
        if (self.pad_token_id == null) {
            if (obj.get("pad_token_id")) |pv| self.pad_token_id = extractFirstTokenId(pv);
        }
        if (self.bos_token_id == null) {
            if (obj.get("bos_token_id")) |bv| self.bos_token_id = extractFirstTokenId(bv);
        }
        if (self.default_temperature == null) {
            if (obj.get("temperature")) |tv| self.default_temperature = jsonFloatF32(tv);
        }
    }
};

fn jsonIntU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn jsonIntUsize(val: std.json.Value) ?usize {
    return switch (val) {
        .integer => |i| if (i > 0) @intCast(i) else null,
        else => null,
    };
}

fn jsonFloatF32(val: std.json.Value) ?f32 {
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn extractFirstTokenId(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .array => |arr| blk: {
            for (arr.items) |it| {
                if (it == .integer and it.integer >= 0 and it.integer <= std.math.maxInt(u32)) {
                    break :blk @intCast(it.integer);
                }
            }
            break :blk null;
        },
        else => null,
    };
}

fn parseHi2QuantVersion(qobj: std.json.ObjectMap) !struct { fmt: QuantFormat, ver: u32 } {
    const v_val = qobj.get("format_version") orelse qobj.get("version");
    if (v_val) |vv| {
        switch (vv) {
            .integer => |i| switch (i) {
                4 => return .{ .fmt = .hi2_v4_1, .ver = 4 },
                5 => return .{ .fmt = .hi2_v5_0, .ver = 5 },
                6 => return .{ .fmt = .hi2_v6_0, .ver = 6 },
                7 => return .{ .fmt = .hi2_v7_0, .ver = 7 },
                else => return error.UnsupportedHi2Version,
            },
            .float => |f| {
                if (f == 4.0 or f == 4.1) return .{ .fmt = .hi2_v4_1, .ver = 4 };
                if (f == 5.0) return .{ .fmt = .hi2_v5_0, .ver = 5 };
                if (f == 6.0) return .{ .fmt = .hi2_v6_0, .ver = 6 };
                if (f == 6.1) return .{ .fmt = .hi2_v6_1, .ver = 6 };
                if (f == 6.2) return .{ .fmt = .hi2_v6_1, .ver = 6 };
                if (f == 6.3) return .{ .fmt = .hi2_v6_1, .ver = 6 };
                if (f == 7.0) return .{ .fmt = .hi2_v7_0, .ver = 7 };
                return error.UnsupportedHi2Version;
            },
            .string => |s| {
                if (std.mem.eql(u8, s, "4") or std.mem.eql(u8, s, "4.0") or std.mem.eql(u8, s, "4.1") or
                    std.mem.eql(u8, s, "v4") or std.mem.eql(u8, s, "v4.0") or std.mem.eql(u8, s, "v4.1") or
                    std.mem.eql(u8, s, "hi2v4") or std.mem.eql(u8, s, "hi2v4.0") or std.mem.eql(u8, s, "hi2v4.1"))
                {
                    return .{ .fmt = .hi2_v4_1, .ver = 4 };
                }
                if (std.mem.eql(u8, s, "5") or std.mem.eql(u8, s, "5.0") or
                    std.mem.eql(u8, s, "v5") or std.mem.eql(u8, s, "v5.0") or
                    std.mem.eql(u8, s, "hi2v5") or std.mem.eql(u8, s, "hi2v5.0"))
                {
                    return .{ .fmt = .hi2_v5_0, .ver = 5 };
                }
                if (std.mem.eql(u8, s, "6") or std.mem.eql(u8, s, "6.0") or
                    std.mem.eql(u8, s, "v6") or std.mem.eql(u8, s, "v6.0") or
                    std.mem.eql(u8, s, "hi2v6") or std.mem.eql(u8, s, "hi2v6.0"))
                {
                    return .{ .fmt = .hi2_v6_0, .ver = 6 };
                }
                if (std.mem.eql(u8, s, "6.1") or
                    std.mem.eql(u8, s, "v6.1") or
                    std.mem.eql(u8, s, "hi2v6.1") or
                    std.mem.eql(u8, s, "6.2") or
                    std.mem.eql(u8, s, "v6.2") or
                    std.mem.eql(u8, s, "hi2v6.2") or
                    std.mem.eql(u8, s, "6.3") or
                    std.mem.eql(u8, s, "v6.3") or
                    std.mem.eql(u8, s, "hi2v6.3"))
                {
                    return .{ .fmt = .hi2_v6_1, .ver = 6 };
                }
                if (std.mem.eql(u8, s, "7") or std.mem.eql(u8, s, "7.0") or
                    std.mem.eql(u8, s, "v7") or std.mem.eql(u8, s, "v7.0") or
                    std.mem.eql(u8, s, "hi2v7") or std.mem.eql(u8, s, "hi2v7.0"))
                {
                    return .{ .fmt = .hi2_v7_0, .ver = 7 };
                }
                return error.UnsupportedHi2Version;
            },
            else => return error.UnsupportedHi2Version,
        }
    }
    return .{ .fmt = .hi2_v4_1, .ver = 4 };
}

fn copyShortHi2Str(dst: *[32]u8, len_out: *u8, val: std.json.Value) ![]const u8 {
    if (val != .string) return error.UnsupportedHi2Config;
    const s = val.string;
    if (s.len > dst.len) return error.UnsupportedHi2Config;
    @memcpy(dst[0..s.len], s);
    len_out.* = @intCast(s.len);
    return dst[0..s.len];
}

pub fn defaultsForArch(arch: ModelArch) ModelConfig {
    return switch (arch) {
        .inkling2_loop => .{},
        .lfm3_omni, .lfm3_vl, .lfm3 => .{
            .arch = arch,
            .chat_template = .lfm3,
            .final_logit_softcapping = 0.0,
            .mlp_gate_softcap = 0.0,
            .mlp_up_softcap = 0.0,
            .route_scale = 1.0,
            .loop_start = 0,
            .loop_end = 0,
            .loop_num_passes = 1,
            .local_layer_mask = 0,
            .mtp_num_hidden_layers = 1,
        },
        .qwen4_moe => .{
            .arch = .qwen4_moe,
            .chat_template = .chatml,
            .final_logit_softcapping = 0.0,
            .mlp_gate_softcap = 0.0,
            .mlp_up_softcap = 0.0,
            .route_scale = 1.0,
            .loop_start = 0,
            .loop_end = 0,
            .loop_num_passes = 1,
            .local_layer_mask = 0,
            .mtp_num_hidden_layers = 1,
        },
        .hy41 => .{
            .arch = .hy41,
            .chat_template = .chatml,
            .vocab_size = 120_832,
            .padded_vocab_size = 120_832,
            .max_position_embeddings = 1_048_576,
            .hidden_size = 3072,
            .num_hidden_layers = 42,
            .num_attention_heads = 32,
            .num_key_value_heads = 32,
            .q_lora_rank = 1024,
            .kv_lora_rank = 512,
            .qk_nope_head_dim = 192,
            .qk_rope_head_dim = 64,
            .v_head_dim = 256,
            .n_routed_experts = 512,
            .num_experts_per_tok = 16,
            .intermediate_size = 13_824,
            .shared_expert_intermediate_size = 1536,
            .final_logit_softcapping = 0.0,
            .mlp_gate_softcap = 0.0,
            .mlp_up_softcap = 0.0,
            .route_scale = 1.0,
            .loop_start = 0,
            .loop_end = 0,
            .loop_num_passes = 1,
            .local_layer_mask = 0,
            .hc_count = 4,
            .hc_sinkhorn_iters = 0,
            .hc_eps = 1.0e-6,
            .rms_norm_eps = 1.0e-5,
            .norm_topk_prob = true,
            .routed_scaling_factor = 3.998,
            .engram_max_ngram_size = 3,
            .engram_n_heads = 8,
            .engram_head_dim = 96,
            .engram_pad_token_id = 120_002,
            .eos_token_id = 120_025,
            .bos_token_id = 120_000,
        },
        .deepseek41 => .{
            .arch = .deepseek41,
            .chat_template = .deepseek41,
            .final_logit_softcapping = 0.0,
            .mlp_gate_softcap = 0.0,
            .mlp_up_softcap = 0.0,
            .route_scale = 1.0,
            .loop_start = 0,
            .loop_end = 0,
            .loop_num_passes = 1,
            .local_layer_mask = 0,
            .mtp_num_hidden_layers = 1,
            .hc_count = 4,
            .hc_sinkhorn_iters = 20,
            .hc_eps = 1e-6,
            .rms_norm_eps = 1e-6,
            .norm_topk_prob = true,
            .routed_scaling_factor = 1.0,
            .mxfp_group_size = 32,
            .mtp_intermediate_size = 0,
            .engram_max_ngram_size = 4,
            .engram_vocab_size = 16_000_000,
            .engram_n_heads = 8,
            .engram_head_dim = 256,
            .engram_pad_token_id = 2,
        },
        .mistral5 => blk_m5: {
            var m5 = ModelConfig{
                .arch = .mistral5,
                .chat_template = .mistral5,
                .vocab_size = 262_144,
                .padded_vocab_size = 262_144,
                .max_position_embeddings = 1_048_576,
                .hidden_size = 3072,
                .num_hidden_layers = 44,
                .intermediate_size = 4096, // moe expert_hidden_dim
                .shared_expert_intermediate_size = 4096,
                .n_routed_experts = 512,
                .num_experts_per_tok = 10,
                .num_attention_heads = 16,
                .num_key_value_heads = 1,
                .head_dim = 256,
                .final_logit_softcapping = 0.0,
                .mlp_gate_softcap = 0.0,
                .mlp_up_softcap = 0.0,
                .rms_norm_eps = 1e-5,
                .route_scale = 3.16,
                .routed_scaling_factor = 3.16,
                .norm_topk_prob = true,
                .rope_theta = 10_000.0,
                .loop_start = 0,
                .loop_end = 0,
                .loop_num_passes = 1,
                .local_layer_mask = 0,
                .bos_token_id = 1,
                .eos_token_id = 2,
                .image_token_id = 10,
                .vis_image_break_token_id = 12,
                .vis_image_end_token_id = 13,
                .vis_hidden_size = 2048,
                .vis_intermediate_size = 6144,
                .vis_num_hidden_layers = 30,
                .vis_num_attention_heads = 16,
                .vis_num_heads = 16,
                .vis_patch_size = 14,
                .vis_spatial_merge_size = 2,
                .vis_image_size = 1540,
                .vis_out_hidden_size = 3072,
                .vis_rope_theta = 10_000.0,
                .vis_layer_norm_eps = 1.0e-5,
                .vis_pre_mm_norm = true,
                .vis_projector_gelu_tanh = true,
                .mtp_num_hidden_layers = 1,
                .mtp_depth = 3,
                .mtp_hidden_size = 3072,
                .mtp_intermediate_size = 4096,
                .wide_residual_streams = 3,
                .wide_residual_max_forget = 0.1,
                .num_populated_layers = 44,
                .gdp_n_qk_heads = 24,
                .gdp_n_v_heads = 24,
                .gdp_qk_head_dim = 128,
                .gdp_v_head_dim = 64,
                .gdp_conv_kernel_size = 4,
                .gdp_num_householder = 3,
                .dsa_n_heads = 4,
                .dsa_head_dim = 128,
                .dsa_topk = 2048,
                .dsa_norm_eps = 1e-6,
                .moe_latent_dim = 768,
                .squared_relu_clamp_scale = 16.0,
                .mxfp_group_size = 32,
            };
            const default_pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
            @memcpy(m5.hybrid_layer_pattern_buf[0..default_pat.len], default_pat);
            m5.hybrid_layer_pattern_len = default_pat.len;
            m5.addEosTokenId(2);
            break :blk_m5 m5;
        },
        .muse_glimmer => blk_mg: {
            var mg = ModelConfig{
                .arch = .muse_glimmer,
                .chat_template = .muse_glimmer,
                .vocab_size = 202_048,
                .padded_vocab_size = 202_048,
                .max_position_embeddings = 1_048_576,
                .hidden_size = 6656,
                .num_hidden_layers = 52,
                .intermediate_size = 19_968,
                .num_attention_heads = 32,
                .num_key_value_heads = 2,
                .head_dim = 128,
                .sliding_window_size = 2048,
                .full_attention_interval = 4,
                .full_attn_layer_mask = 0x0008_8888_8888_8888,
                .local_layer_mask = 0x000F_FFFF_FFFF_FFFF ^ 0x0008_8888_8888_8888,
                .rms_norm_eps = 1.0e-5,
                .post_norm_eps = 1.0e-8,
                .qk_scale_factor = 3.87,
                .rope_theta = 500_000.0,
                .output_multiplier = 0.19611613513818404,
                .final_logit_softcapping = 20.0,
                .mlp_gate_softcap = 0.0,
                .mlp_up_softcap = 0.0,
                .route_scale = 1.0,
                .loop_start = 0,
                .loop_end = 0,
                .loop_num_passes = 1,
                .hc_count = 1,
                .bos_token_id = 200_000,
                .pad_token_id = 200_018,
                .fq4_group_size = 256,
            };
            mg.addEosTokenId(200_001);
            mg.addEosTokenId(200_008);
            break :blk_mg mg;
        },
        .modernbert => blk_mb: {
            var mb = ModelConfig{
                .arch = .modernbert,
                .quant_format = .none,
                .quant_version = 0,
                .chat_template = .chatml,
                .vocab_size = 256_000,
                .padded_vocab_size = 256_000,
                .max_position_embeddings = 8192,
                .hidden_size = 384,
                .num_hidden_layers = 22,
                .intermediate_size = 1152,
                .num_attention_heads = 6,
                .num_key_value_heads = 6,
                .head_dim = 64,
                .sliding_window_size = 128,
                .full_attention_interval = 3,
                .rms_norm_eps = 1.0e-5,
                .rope_theta = 160_000.0,
                .final_logit_softcapping = 0.0,
                .mlp_gate_softcap = 0.0,
                .mlp_up_softcap = 0.0,
                .route_scale = 1.0,
                .loop_start = 0,
                .loop_end = 0,
                .loop_num_passes = 1,
                .local_layer_mask = 0,
                .bos_token_id = 2,
                .eos_token_id = 1,
                .pad_token_id = 0,
            };
            mb.addEosTokenId(1);
            break :blk_mb mb;
        },
    };
}

pub fn parseConfigJson(allocator: std.mem.Allocator, json_bytes: []const u8) !ModelConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;
    const obj = parsed.value.object;

    var detected_arch: ?ModelArch = null;
    if (obj.get("model_type")) |mt| {
        if (mt == .string) {
            if (std.mem.eql(u8, mt.string, "inkling2_loop")) {
                detected_arch = .inkling2_loop;
            } else if (std.mem.eql(u8, mt.string, "qwen4_moe") or std.mem.eql(u8, mt.string, "qwen4_moe_text") or std.mem.eql(u8, mt.string, "qwen4_exp")) {
                detected_arch = .qwen4_moe;
            } else if (std.mem.eql(u8, mt.string, "lfm3_omni")) {
                detected_arch = .lfm3_omni;
            } else if (std.mem.eql(u8, mt.string, "lfm3_vl")) {
                detected_arch = .lfm3_vl;
            } else if (std.mem.eql(u8, mt.string, "lfm3")) {
                detected_arch = .lfm3;
            } else if (std.mem.eql(u8, mt.string, "deepseek41") or
                std.mem.eql(u8, mt.string, "deepseek_v41") or
                std.mem.eql(u8, mt.string, "deepseek_v4"))
            {
                detected_arch = .deepseek41;
            } else if (std.mem.eql(u8, mt.string, "mistral5") or
                std.mem.eql(u8, mt.string, "mistral5_nano"))
            {
                detected_arch = .mistral5;
            } else if (std.mem.eql(u8, mt.string, "hy_v4_flash")) {
                detected_arch = .hy41;
            } else if (std.mem.eql(u8, mt.string, "muse_glimmer") or
                std.mem.eql(u8, mt.string, "muse_glimmer_text"))
            {
                detected_arch = .muse_glimmer;
            }
        }
    }
    var is_d1_arch = false;
    if (obj.get("architectures")) |ar| {
        if (ar == .array) {
            for (ar.array.items) |a| {
                if (a != .string) continue;
                if (std.mem.eql(u8, a.string, "D1Model")) {
                    is_d1_arch = true;
                    continue;
                }
                if (detected_arch != null) continue;
                if (std.mem.eql(u8, a.string, "Inkling2LoopForConditionalGeneration")) {
                    detected_arch = .inkling2_loop;
                } else if (std.mem.eql(u8, a.string, "Qwen4MoeForConditionalGeneration") or std.mem.eql(u8, a.string, "Qwen4ExpForConditionalGeneration")) {
                    detected_arch = .qwen4_moe;
                } else if (std.mem.eql(u8, a.string, "Lfm3OmniForConditionalGeneration")) {
                    detected_arch = .lfm3_omni;
                } else if (std.mem.eql(u8, a.string, "Lfm3VlForConditionalGeneration")) {
                    detected_arch = .lfm3_vl;
                } else if (std.mem.eql(u8, a.string, "Lfm3ForCausalLM") or std.mem.eql(u8, a.string, "Lfm3TextForCausalLM")) {
                    detected_arch = .lfm3;
                } else if (std.mem.eql(u8, a.string, "Deepseek41ForCausalLM") or
                    std.mem.eql(u8, a.string, "Deepseek41ForConditionalGeneration") or
                    std.mem.eql(u8, a.string, "DeepseekV41ForCausalLM") or
                    std.mem.eql(u8, a.string, "DeepseekV4ForCausalLM"))
                {
                    detected_arch = .deepseek41;
                } else if (std.mem.eql(u8, a.string, "Mistral5ForCausalLM")) {
                    detected_arch = .mistral5;
                } else if (std.mem.eql(u8, a.string, "MuseGlimmerForConditionalGeneration") or
                    std.mem.eql(u8, a.string, "MuseGlimmerForCausalLM"))
                {
                    detected_arch = .muse_glimmer;
                } else if (std.mem.eql(u8, a.string, "HYV4FlashForConditionalGeneration") or
                    std.mem.eql(u8, a.string, "HYV4FlashForCausalLM"))
                {
                    detected_arch = .hy41;
                } else if (std.mem.eql(u8, a.string, "ModernBertForTokenClassification")) {
                    detected_arch = .modernbert;
                }
            }
        }
    }
    if (detected_arch == null and is_d1_arch) {
        if (obj.get("audio_encoder_config") != null) {
            detected_arch = .lfm3_omni;
        } else if (obj.get("vision_config") != null) {
            detected_arch = .lfm3_vl;
        } else {
            detected_arch = .lfm3;
        }
    }
    if (detected_arch == null) {
        if (obj.get("hybrid_layer_pattern") != null and obj.get("gdp") != null and obj.get("dsa") != null) {
            detected_arch = .mistral5;
        }
    }
    const arch = detected_arch orelse return error.UnsupportedModelArchitecture;

    var quant_format: QuantFormat = .none;
    var quant_version: u32 = 0;
    var hi2_rot_in: u16 = 128;
    var hi2_rot_out: u16 = 1;
    var hi2_blk_k: u32 = 0;
    var hi2_outer_svh: ?bool = null;
    var hi2_col_seed: u32 = hi2_v6.SEED_COL;
    var hi2_row_seed: u32 = hi2_v6.SEED_ROW_V6;
    var hi2_profile_buf: [32]u8 = @splat(0);
    var hi2_profile_len: u8 = 0;
    var hi2_codebook_buf: [32]u8 = @splat(0);
    var hi2_codebook_len: u8 = 0;
    var hi2_requires_mask: u64 = 0;
    var hi2_has_requires: bool = false;
    var hi4_group_size: u32 = 32;
    var hi4_rotation: bool = true;
    var hi4_activation_qad: bool = false;
    var hi4_had_block: u32 = 128;
    var hi4_midrise16: ?bool = null;
    var hi4_use_asym_zp: bool = false;
    if (obj.get("quantization_config")) |qc| {
        if (qc == .object) {
            if (qc.object.get("quant_method")) |qm| {
                if (qm != .string) return error.UnsupportedQuantMethod;
                if (std.mem.eql(u8, qm.string, "hi2")) {
                    const hv = try parseHi2QuantVersion(qc.object);
                    quant_format = hv.fmt;
                    quant_version = hv.ver;
                } else if (std.mem.eql(u8, qm.string, "ggml")) {
                    quant_format = .ggml;
                    quant_version = 1;
                } else if (std.mem.eql(u8, qm.string, "fitq")) {
                    quant_format = .fitq;
                    quant_version = 1;
                } else if (std.mem.eql(u8, qm.string, "fractional_q4")) {
                    quant_format = .fractional_q4;
                    quant_version = 1;
                } else if (std.mem.eql(u8, qm.string, "hi4")) {
                    quant_format = .hi4_v0;
                    quant_version = 0;
                    if (qc.object.get("version")) |vv| {
                        if (vv != .string) return error.UnsupportedHi4Version;
                        if (std.mem.eql(u8, vv.string, "hi4-v0") or
                            std.mem.eql(u8, vv.string, "v0") or
                            std.mem.eql(u8, vv.string, "0"))
                        {
                            quant_version = 0;
                        } else if (std.mem.eql(u8, vv.string, "hi4-v1") or
                            std.mem.eql(u8, vv.string, "v1") or
                            std.mem.eql(u8, vv.string, "1"))
                        {
                            quant_version = 1;
                        } else if (std.mem.eql(u8, vv.string, "hi4-v2") or
                            std.mem.eql(u8, vv.string, "v2") or
                            std.mem.eql(u8, vv.string, "2"))
                        {
                            quant_version = 2;
                        } else return error.UnsupportedHi4Version;
                    }
                    if (qc.object.get("group_size")) |gv| {
                        const g = jsonIntU32(gv) orelse return error.UnsupportedHi4Config;
                        const ok_group = if (quant_version == 2) (g == 32 or g == 128) else (g == 16 or g == 32);
                        if (!ok_group) return error.UnsupportedHi4Config;
                        hi4_group_size = g;
                    }
                    if (qc.object.get("had_block")) |hbv| {
                        const hb = jsonIntU32(hbv) orelse return error.UnsupportedHi4Config;
                        if (hb != 32 and hb != 64 and hb != 128) return error.UnsupportedHi4Config;
                        hi4_had_block = hb;
                    }
                    if (qc.object.get("midrise16")) |mrv| {
                        if (mrv != .bool) return error.UnsupportedHi4Config;
                        hi4_midrise16 = mrv.bool;
                    }
                    if (qc.object.get("use_asym_zp")) |azv| {
                        if (azv != .bool) return error.UnsupportedHi4Config;
                        hi4_use_asym_zp = azv.bool;
                    }
                    if (qc.object.get("rotation")) |rv| {
                        if (rv != .string) return error.UnsupportedHi4Config;
                        if (std.mem.eql(u8, rv.string, "had")) {
                            hi4_rotation = true;
                        } else if (std.mem.eql(u8, rv.string, "none")) {
                            hi4_rotation = false;
                        } else return error.UnsupportedHi4Config;
                    }
                    if (qc.object.get("activation_qad")) |qv| {
                        if (qv != .bool) return error.UnsupportedHi4Config;
                        hi4_activation_qad = qv.bool;
                    }
                } else if (std.mem.eql(u8, qm.string, "mxfp4")) {
                    quant_format = .mxfp4;
                    quant_version = 1;
                } else if (std.mem.eql(u8, qm.string, "mxfp8") or std.mem.eql(u8, qm.string, "fp8")) {
                    quant_format = .mxfp8;
                    if (arch == .deepseek41) {
                        if (qc.object.get("expert_dtype")) |expert_dtype| {
                            if (expert_dtype == .string and std.mem.eql(u8, expert_dtype.string, "fp4")) {
                                quant_format = .mxfp4_mxfp8;
                            }
                        }
                    }
                    quant_version = 1;
                } else if (std.mem.eql(u8, qm.string, "mxfp4_mxfp8") or std.mem.eql(u8, qm.string, "mixed_mxfp")) {
                    quant_format = .mxfp4_mxfp8;
                    quant_version = 1;
                } else if (arch == .hy41 and std.mem.eql(u8, qm.string, "compressed-tensors")) {
                    // Hy4.1-flash-INT4 uses compressed-tensors pack-quantized INT4 g128 + FP8 E4M3 128x128 blocks.
                    quant_format = .mxfp4;
                    quant_version = 1;
                } else {
                    return error.UnsupportedQuantMethod;
                }
            } else if (qc.object.get("format_version") != null or qc.object.get("version") != null) {
                return error.UnsupportedQuantMethod;
            }
            if (qc.object.get("rot_in")) |rv| {
                const r_u = jsonIntU32(rv) orelse return error.UnsupportedHi2Rotation;
                if (r_u != 128 and r_u != 256 and r_u != 512) return error.UnsupportedHi2Rotation;
                hi2_rot_in = @intCast(r_u);
            }
            if (qc.object.get("rot_out")) |rv| {
                const r_u = jsonIntU32(rv) orelse return error.UnsupportedHi2Rotation;
                if (r_u != 1 and r_u != 128) return error.UnsupportedHi2Rotation;
                hi2_rot_out = @intCast(r_u);
            }
            if (qc.object.get("blk_k")) |bkv| {
                if (bkv != .null) {
                    const bk = jsonIntU32(bkv) orelse return error.UnsupportedHi2Config;
                    // v6.2 configs emit blk_k=0 when block scales are disabled.
                    if (bk != 0 and (bk % hi2_rot_in) != 0) return error.UnsupportedHi2Config;
                    if (!quant_format.isHi2V6() and !quant_format.isHi2V7()) return error.UnsupportedHi2Config;
                    hi2_blk_k = bk;
                }
            }
            if (qc.object.get("outer_svh")) |osv| {
                if (osv != .bool) return error.UnsupportedHi2Config;
                hi2_outer_svh = osv.bool;
            }
            if (qc.object.get("col_seed")) |csv| {
                hi2_col_seed = jsonIntU32(csv) orelse return error.UnsupportedHi2Config;
            }
            if (qc.object.get("row_seed")) |rsv| {
                hi2_row_seed = jsonIntU32(rsv) orelse return error.UnsupportedHi2Config;
            }
            if (qc.object.get("profile")) |pv| {
                _ = try copyShortHi2Str(&hi2_profile_buf, &hi2_profile_len, pv);
            }
            if (qc.object.get("codebook")) |cbv| {
                const cb_name = try copyShortHi2Str(&hi2_codebook_buf, &hi2_codebook_len, cbv);
                if (quant_format.isHi2V6() and !std.mem.eql(u8, cb_name, "u24_trellis")) {
                    return error.UnsupportedHi2Codebook;
                }
            }
            if (qc.object.get("requires")) |reqv| {
                if (reqv != .array) return error.UnsupportedHi2Config;
                hi2_has_requires = true;
                for (reqv.array.items) |it| {
                    if (it != .string) return error.UnsupportedHi2Config;
                    if (quant_format.isHi2V6()) {
                        const cid = hi2_v6.codeIdByName(it.string) orelse return error.UnsupportedHi2Codec;
                        hi2_requires_mask |= (@as(u64, 1) << @intCast(cid));
                    }
                }
            }
        }
    }

    var mc = defaultsForArch(arch);
    mc.quant_format = quant_format;
    mc.quant_version = quant_version;
    mc.hi2_rot_in = hi2_rot_in;
    mc.hi2_rot_out = hi2_rot_out;
    mc.hi2_blk_k = hi2_blk_k;
    mc.hi2_outer_svh = hi2_outer_svh orelse (quant_format.isHi2V6() or quant_format.isHi2V7());
    mc.hi4_group_size = hi4_group_size;
    mc.hi4_rotation = hi4_rotation;
    mc.hi4_activation_qad = hi4_activation_qad;
    mc.hi4_had_block = hi4_had_block;
    mc.hi4_midrise16 = hi4_midrise16 orelse (quant_version == 2);
    mc.hi4_use_asym_zp = hi4_use_asym_zp;
    mc.hi2_col_seed = hi2_col_seed;
    mc.hi2_row_seed = hi2_row_seed;
    mc.hi2_profile_buf = hi2_profile_buf;
    mc.hi2_profile_len = hi2_profile_len;
    mc.hi2_codebook_buf = hi2_codebook_buf;
    mc.hi2_codebook_len = hi2_codebook_len;
    mc.hi2_requires_mask = hi2_requires_mask;
    mc.hi2_has_requires = hi2_has_requires;

    mc.is_d1 = is_d1_arch;
    if (obj.get("d1_codes")) |v| if (jsonIntU32(v)) |x| {
        mc.d1_codes = x;
        mc.is_d1 = true;
    };
    if (obj.get("d1_attention")) |v| if (v == .string) {
        mc.is_d1 = true;
        if (std.mem.eql(u8, v.string, "set")) {
            mc.d1_attention = .set;
        } else if (std.mem.eql(u8, v.string, "prompt")) {
            mc.d1_attention = .prompt;
        } else if (std.mem.eql(u8, v.string, "state")) {
            mc.d1_attention = .state;
        } else {
            mc.d1_attention = .causal;
        }
    };
    if (obj.get("d1_numbers")) |v| if (v == .bool) {
        mc.d1_numbers = v.bool;
        mc.is_d1 = true;
    };
    if (obj.get("d1_set_size")) |v| if (jsonIntU32(v)) |x| {
        mc.d1_set_size = @max(@as(u32, 1), x);
        mc.is_d1 = true;
    };
    if (obj.get("d1_vision_max_pixels")) |v| if (jsonIntU32(v)) |x| {
        mc.d1_vision_max_pixels = @max(@as(u32, 1), x);
        mc.is_d1 = true;
    };
    if (obj.get("d1_box_edges")) |v| if (v == .string) {
        mc.is_d1 = true;
        mc.d1_box_edges = if (std.mem.eql(u8, v.string, "interp")) .interp else .median;
    };
    if (obj.get("d1_prompt")) |v| if (jsonIntU32(v)) |x| {
        mc.d1_prompt = x;
        mc.is_d1 = true;
    };

    if (obj.get("eos_token_id")) |ev| mc.addEosTokenIdsFromJson(ev);
    if (obj.get("pad_token_id")) |pv| mc.pad_token_id = extractFirstTokenId(pv);
    if (obj.get("bos_token_id")) |bv| mc.bos_token_id = extractFirstTokenId(bv);
    if (obj.get("image_token_id")) |iv| mc.image_token_id = extractFirstTokenId(iv);
    if (obj.get("video_token_id")) |vv| mc.video_token_id = extractFirstTokenId(vv);
    if (obj.get("vision_start_token_id")) |vs| mc.vision_start_token_id = extractFirstTokenId(vs);
    if (obj.get("vision_end_token_id")) |ve| mc.vision_end_token_id = extractFirstTokenId(ve);

    const text_obj: std.json.ObjectMap = if (obj.get("text_config")) |tc| blk: {
        if (tc == .object) break :blk tc.object;
        break :blk obj;
    } else obj;

    // LFM3 keeps its special-token ids inside text_config, not at the top level.
    if (arch == .lfm3_omni or arch == .lfm3_vl) {
        if (text_obj.get("eos_token_id")) |ev| mc.addEosTokenIdsFromJson(ev);
        if (text_obj.get("pad_token_id")) |pv| mc.pad_token_id = extractFirstTokenId(pv);
        if (text_obj.get("bos_token_id")) |bv| mc.bos_token_id = extractFirstTokenId(bv);
    }

    if (text_obj.get("hidden_size")) |v| if (jsonIntU32(v)) |x| {
        mc.hidden_size = x;
    };
    if (text_obj.get("num_hidden_layers")) |v| if (jsonIntU32(v)) |x| {
        mc.num_hidden_layers = x;
    };
    if (text_obj.get("intermediate_size")) |v| if (jsonIntU32(v)) |x| {
        mc.intermediate_size = x;
    };
    if (text_obj.get("moe_intermediate_size")) |v| if (jsonIntU32(v)) |x| {
        mc.intermediate_size = x;
    };
    if (text_obj.get("n_routed_experts")) |v| if (jsonIntU32(v)) |x| {
        mc.n_routed_experts = x;
    };
    if (text_obj.get("num_experts")) |v| if (jsonIntU32(v)) |x| {
        mc.n_routed_experts = x;
    };
    if (text_obj.get("num_experts_per_tok")) |v| if (jsonIntU32(v)) |x| {
        mc.num_experts_per_tok = x;
    };
    if (text_obj.get("shared_expert_intermediate_size")) |v| if (jsonIntU32(v)) |x| {
        mc.shared_expert_intermediate_size = x;
    };
    if (text_obj.get("num_attention_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.num_attention_heads = x;
    };
    if (text_obj.get("num_key_value_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.num_key_value_heads = x;
    };
    var has_head_dim = false;
    if (text_obj.get("head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.head_dim = x;
        has_head_dim = true;
    };
    if (text_obj.get("d_rel")) |v| if (jsonIntU32(v)) |x| {
        mc.d_rel = x;
    };
    if (text_obj.get("rel_extent")) |v| if (jsonIntU32(v)) |x| {
        mc.rel_extent = x;
    };
    if (text_obj.get("sliding_window_size") orelse text_obj.get("sliding_window") orelse text_obj.get("local_attention")) |v| if (jsonIntU32(v)) |x| {
        mc.sliding_window_size = x;
    };
    if (text_obj.get("global_attn_every_n_layers")) |v| if (jsonIntU32(v)) |x| {
        mc.full_attention_interval = @max(@as(u32, 1), x);
    };
    if (arch == .modernbert) {
        if (text_obj.get("head_dim") == null and mc.num_attention_heads > 0 and (mc.hidden_size % mc.num_attention_heads) == 0) {
            mc.head_dim = mc.hidden_size / mc.num_attention_heads;
        }
        mc.num_key_value_heads = mc.num_attention_heads;
        if (text_obj.get("norm_eps")) |v| if (jsonFloatF32(v)) |x| {
            mc.rms_norm_eps = x;
        };
    }
    if (text_obj.get("sconv_kernel_size")) |v| if (jsonIntU32(v)) |x| {
        mc.sconv_kernel_size = x;
    };
    if (text_obj.get("n_layers_per_attn_res_block")) |v| if (jsonIntU32(v)) |x| {
        mc.n_layers_per_attn_res_block = @max(@as(u32, 1), x);
    };
    if (text_obj.get("full_attention_interval")) |v| if (jsonIntU32(v)) |x| {
        mc.full_attention_interval = @max(@as(u32, 1), x);
    };
    if (text_obj.get("hc_count")) |v| if (jsonIntU32(v)) |x| {
        mc.hc_count = x;
    };
    if (text_obj.get("hc_lowrank")) |v| if (jsonIntU32(v)) |x| {
        mc.hc_lowrank = x;
    };
    if (text_obj.get("linear_conv_kernel_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_conv_kernel_dim = x;
    };
    if (text_obj.get("linear_key_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_key_head_dim = x;
    };
    if (text_obj.get("linear_num_key_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_num_key_heads = x;
    };
    if (text_obj.get("linear_num_value_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_num_value_heads = x;
    };
    if (text_obj.get("linear_value_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_value_head_dim = x;
    };
    if (text_obj.get("indexer_budget")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_budget = x;
    };
    if (text_obj.get("indexer_compress_ratio")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_compress_ratio = x;
    };
    if (text_obj.get("indexer_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_head_dim = x;
    };
    if (text_obj.get("indexer_kv_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_kv_heads = x;
    };
    if (text_obj.get("indexer_n_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_n_heads = x;
    };
    if (text_obj.get("ple_embed_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.ple_embed_dim = x;
    };
    if (text_obj.get("ple_conv_kernel_size")) |v| if (jsonIntU32(v)) |x| {
        mc.ple_conv_kernel_size = x;
    };
    if (text_obj.get("ngram_size")) |v| if (jsonIntU32(v)) |x| {
        mc.ngram_size = x;
    };
    if (text_obj.get("ngram_vocab_size_base")) |v| if (jsonIntU32(v)) |x| {
        mc.ngram_vocab_size_base = x;
    };
    if (text_obj.get("heads_per_ngram")) |v| if (jsonIntU32(v)) |x| {
        mc.heads_per_ngram = x;
    };
    if (text_obj.get("split_ngram_parts")) |v| if (jsonIntU32(v)) |x| {
        mc.split_ngram_parts = x;
    };
    if (text_obj.get("make_ngram_vocab_size_divisible_by")) |v| if (jsonIntU32(v)) |x| {
        mc.make_ngram_vocab_size_divisible_by = @max(@as(u32, 1), x);
    };
    if (text_obj.get("norm_topk_prob")) |v| if (v == .bool) {
        mc.norm_topk_prob = v.bool;
    };
    if (text_obj.get("output_gate_type")) |v| if (v == .string) {
        if (std.mem.eql(u8, v.string, "silu") or std.mem.eql(u8, v.string, "swish")) {
            mc.output_gate_type = .silu;
        } else {
            mc.output_gate_type = .sigmoid;
        }
    };

    if (text_obj.get("ple_layer_ids")) |plv| {
        if (plv == .array and plv.array.items.len > 0) {
            if (jsonIntU32(plv.array.items[0])) |x| mc.ple_layer_id = x;
        }
    }

    if (text_obj.get("vocab_size")) |v| if (jsonIntU32(v)) |x| {
        mc.padded_vocab_size = x;
        mc.vocab_size = x;
    };
    if (text_obj.get("unpadded_vocab_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vocab_size = x;
    };

    if (text_obj.get("max_position_embeddings")) |v| if (jsonIntUsize(v)) |x| {
        mc.max_position_embeddings = x;
    };
    if (text_obj.get("model_max_length")) |v| if (jsonIntUsize(v)) |x| {
        mc.max_position_embeddings = x;
    };

    if (text_obj.get("layer_types")) |ltv| {
        if (ltv == .array) {
            var full_mask: u64 = 0;
            var full_mask_hi: u64 = 0;
            for (ltv.array.items, 0..) |it, idx| {
                if (it == .string and std.mem.eql(u8, it.string, "full_attention")) {
                    if (idx < 64) {
                        full_mask |= (@as(u64, 1) << @intCast(idx));
                    } else if (idx < 128) {
                        full_mask_hi |= (@as(u64, 1) << @intCast(idx - 64));
                    }
                }
            }
            mc.full_attn_layer_mask = full_mask;
            mc.full_attn_layer_mask_hi = full_mask_hi;
        }
    } else if (arch == .qwen4_moe or arch == .muse_glimmer) {
        var full_mask: u64 = 0;
        var full_mask_hi: u64 = 0;
        var l: u32 = 0;
        const limit = @min(@as(u32, 128), mc.num_hidden_layers);
        while (l < limit) : (l += 1) {
            if (((l + 1) % mc.full_attention_interval) == 0) {
                if (l < 64) {
                    full_mask |= (@as(u64, 1) << @intCast(l));
                } else {
                    full_mask_hi |= (@as(u64, 1) << @intCast(l - 64));
                }
            }
        }
        mc.full_attn_layer_mask = full_mask;
        mc.full_attn_layer_mask_hi = full_mask_hi;
    }
    if (arch == .muse_glimmer) {
        var local_mask: u64 = 0;
        var l: u32 = 0;
        const limit = @min(@as(u32, 64), mc.num_hidden_layers);
        while (l < limit) : (l += 1) {
            if ((mc.full_attn_layer_mask & (@as(u64, 1) << @intCast(l))) == 0) {
                local_mask |= (@as(u64, 1) << @intCast(l));
            }
        }
        mc.local_layer_mask = local_mask;
    }

    if (text_obj.get("rope_parameters")) |rpv| {
        if (rpv == .object) {
            const rpo = rpv.object;
            if (rpo.get("rope_theta")) |v| if (jsonFloatF32(v)) |x| {
                mc.rope_theta = x;
            };
            if (rpo.get("full_attention")) |fa| {
                if (fa == .object) {
                    if (fa.object.get("rope_theta")) |v| if (jsonFloatF32(v)) |x| {
                        mc.rope_theta = x;
                    };
                }
            }
            if (rpo.get("partial_rotary_factor")) |v| if (jsonFloatF32(v)) |x| {
                mc.partial_rotary_factor = x;
            };
            if (rpo.get("mrope_interleaved")) |v| if (v == .bool) {
                mc.mrope_interleaved = v.bool;
            };
            if (rpo.get("mrope_section")) |msv| {
                if (msv == .array) {
                    for (0..@min(msv.array.items.len, 3)) |si| {
                        if (jsonIntU32(msv.array.items[si])) |x| mc.mrope_section[si] = x;
                    }
                }
            }
        }
    } else if (text_obj.get("rope_theta")) |v| {
        if (jsonFloatF32(v)) |x| mc.rope_theta = x;
    }
    if (text_obj.get("partial_rotary_factor")) |v| if (jsonFloatF32(v)) |x| {
        mc.partial_rotary_factor = x;
    };

    if (text_obj.get("local_layer_ids")) |llv| {
        if (llv == .array) {
            var mask: u64 = 0;
            for (llv.array.items) |it| {
                if (it == .integer and it.integer >= 0 and it.integer < 64) {
                    mask |= (@as(u64, 1) << @intCast(it.integer));
                }
            }
            mc.local_layer_mask = mask;
        }
    } else if (arch == .inkling2_loop) {
        var mask: u64 = 0;
        var l: u32 = 0;
        const limit = @min(@as(u32, 64), mc.num_hidden_layers);
        while (l < limit) : (l += 1) {
            if (((l + 1) % mc.n_layers_per_attn_res_block) != 0) {
                mask |= (@as(u64, 1) << @intCast(l));
            }
        }
        mc.local_layer_mask = mask;
    }

    if (text_obj.get("loop_config")) |lc| {
        if (lc == .object) {
            if (lc.object.get("core_start")) |v| if (jsonIntU32(v)) |x| {
                mc.loop_start = x;
            };
            if (lc.object.get("core_end")) |v| if (jsonIntU32(v)) |x| {
                mc.loop_end = x;
            };
            if (lc.object.get("num_passes")) |v| if (jsonIntU32(v)) |x| {
                mc.loop_num_passes = x;
            };
            if (lc.object.get("gate_rank")) |v| if (jsonIntU32(v)) |x| {
                mc.loop_gate_rank = x;
            };
        }
    }

    if (text_obj.get("final_logit_softcapping")) |v| if (jsonFloatF32(v)) |x| {
        mc.final_logit_softcapping = x;
    };
    if (text_obj.get("output_multiplier")) |v| if (jsonFloatF32(v)) |x| {
        mc.output_multiplier = x;
    };
    if (text_obj.get("qk_scale_factor")) |v| if (jsonFloatF32(v)) |x| {
        mc.qk_scale_factor = x;
    };
    if (text_obj.get("post_norm_eps")) |v| if (jsonFloatF32(v)) |x| {
        mc.post_norm_eps = x;
    };
    if (text_obj.get("mlp_gate_softcap")) |v| if (jsonFloatF32(v)) |x| {
        mc.mlp_gate_softcap = x;
    };
    if (text_obj.get("mlp_up_softcap")) |v| if (jsonFloatF32(v)) |x| {
        mc.mlp_up_softcap = x;
    };

    // DeepSeek-V4.1 sparse MLA, MXFP group size, and Engram fields
    if (obj.get("quantization_config")) |qc| {
        if (qc == .object) {
            if (qc.object.get("group_size")) |gv| {
                if (jsonIntU32(gv)) |g| {
                    if (g != 0) {
                        mc.mxfp_group_size = g;
                        if (quant_format == .fractional_q4) mc.fq4_group_size = g;
                    }
                }
            } else if (qc.object.get("weight_block_size")) |wb| {
                if (wb == .array and wb.array.items.len >= 2) {
                    if (jsonIntU32(wb.array.items[1])) |g| {
                        if (g != 0) mc.mxfp_group_size = g;
                    }
                }
            }
        }
    }
    if (text_obj.get("q_lora_rank")) |v| if (jsonIntU32(v)) |x| {
        mc.q_lora_rank = x;
    };
    if (text_obj.get("kv_lora_rank")) |v| if (jsonIntU32(v)) |x| {
        mc.kv_lora_rank = x;
    };
    if (text_obj.get("o_groups")) |v| if (jsonIntU32(v)) |x| {
        mc.o_groups = x;
    };
    if (text_obj.get("o_lora_rank")) |v| if (jsonIntU32(v)) |x| {
        mc.o_lora_rank = x;
    };
    if (text_obj.get("qk_nope_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.qk_nope_head_dim = x;
    };
    if (text_obj.get("qk_rope_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.qk_rope_head_dim = x;
    };
    if (text_obj.get("v_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.v_head_dim = x;
    };
    if (text_obj.get("hc_mult")) |v| if (jsonIntU32(v)) |x| {
        mc.hc_count = x;
    };
    if (text_obj.get("hc_sinkhorn_iters")) |v| if (jsonIntU32(v)) |x| {
        mc.hc_sinkhorn_iters = x;
    };
    if (text_obj.get("hc_eps")) |v| if (jsonFloatF32(v)) |x| {
        mc.hc_eps = x;
    };
    if (text_obj.get("swiglu_limit")) |v| if (jsonFloatF32(v)) |x| {
        mc.swiglu_limit = x;
    };
    if (text_obj.get("routed_scaling_factor")) |v| if (jsonFloatF32(v)) |x| {
        mc.routed_scaling_factor = x;
    };
    if (text_obj.get("compress_rope_theta")) |v| if (jsonFloatF32(v)) |x| {
        mc.compress_rope_theta = x;
    };
    if (text_obj.get("index_n_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_n_heads = x;
    };
    if (text_obj.get("index_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_head_dim = x;
    };
    if (text_obj.get("index_topk")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_budget = x;
    };
    if (text_obj.get("candidate_source_layer_id")) |v| {
        if (v == .integer) mc.candidate_source_layer_id = @intCast(v.integer);
    }
    if (text_obj.get("candidate_topk_blocks")) |v| if (jsonIntU32(v)) |x| {
        mc.candidate_topk_blocks = x;
    };
    if (text_obj.get("candidate_block_size")) |v| if (jsonIntU32(v)) |x| {
        mc.candidate_block_size = x;
    };
    if (text_obj.get("compress_ratios")) |cr| {
        if (cr == .array) {
            const cnt = @min(cr.array.items.len, mc.compress_ratios.len);
            mc.compress_ratios_len = @intCast(cnt);
            for (0..cnt) |ci| {
                if (jsonIntU32(cr.array.items[ci])) |x| mc.compress_ratios[ci] = x;
            }
        }
    }
    if (text_obj.get("kv_source_layer_ids")) |kv| {
        if (kv == .array) {
            const cnt = @min(kv.array.items.len, mc.kv_source_layer_ids.len);
            mc.kv_source_layer_ids_len = @intCast(cnt);
            for (0..cnt) |ki| {
                const it = kv.array.items[ki];
                if (it == .integer) mc.kv_source_layer_ids[ki] = @intCast(it.integer);
            }
        }
    }
    if (text_obj.get("index_source_layer_ids")) |iv| {
        if (iv == .array) {
            const cnt = @min(iv.array.items.len, mc.index_source_layer_ids.len);
            mc.index_source_layer_ids_len = @intCast(cnt);
            for (0..cnt) |ii| {
                const it = iv.array.items[ii];
                if (it == .integer) mc.index_source_layer_ids[ii] = @intCast(it.integer);
            }
        }
    }
    if (text_obj.get("scoring_func")) |sv| if (sv == .string) {
        mc.scoring_func_sqrtsoftplus = !std.mem.eql(u8, sv.string, "sigmoid");
    };
    if (text_obj.get("rope_scaling") orelse text_obj.get("rope_parameters")) |rsv| {
        if (rsv == .object) {
            const rso = rsv.object;
            if (rso.get("compress")) |co_v| {
                if (co_v == .object) {
                    const co = co_v.object;
                    if (co.get("factor")) |v| if (jsonFloatF32(v)) |x| {
                        mc.rope_compress_factor = x;
                    };
                    if (co.get("beta_fast")) |v| if (jsonFloatF32(v)) |x| {
                        mc.rope_compress_beta_fast = x;
                    };
                    if (co.get("beta_slow")) |v| if (jsonFloatF32(v)) |x| {
                        mc.rope_compress_beta_slow = x;
                    };
                    if (co.get("original_max_position_embeddings")) |v| if (jsonIntU32(v)) |x| {
                        mc.rope_compress_orig_max_pos = x;
                    };
                }
            } else {
                if (rso.get("factor")) |v| if (jsonFloatF32(v)) |x| {
                    mc.rope_compress_factor = x;
                };
                if (rso.get("beta_fast")) |v| if (jsonFloatF32(v)) |x| {
                    mc.rope_compress_beta_fast = x;
                };
                if (rso.get("beta_slow")) |v| if (jsonFloatF32(v)) |x| {
                    mc.rope_compress_beta_slow = x;
                };
                if (rso.get("original_max_position_embeddings")) |v| if (jsonIntU32(v)) |x| {
                    mc.rope_compress_orig_max_pos = x;
                };
            }
            if (rso.get("main")) |mo_v| {
                if (mo_v == .object) {
                    const mo = mo_v.object;
                    if (mo.get("factor")) |v| if (jsonFloatF32(v)) |x| {
                        mc.rope_main_factor = x;
                    };
                    if (mo.get("original_max_position_embeddings")) |v| if (jsonIntU32(v)) |x| {
                        mc.rope_main_orig_max_pos = x;
                    };
                }
            }
        }
    }
    if (text_obj.get("engram_layer_ids")) |ev| {
        if (ev == .array) {
            var mask: u64 = 0;
            var e_len: u8 = 0;
            for (ev.array.items) |it| {
                if (it == .integer and it.integer >= 0 and it.integer < 64) {
                    const lid: u32 = @intCast(it.integer);
                    mask |= (@as(u64, 1) << @intCast(lid));
                    if (e_len >= mc.engram_layer_ids.len) return error.UnsupportedModelDimensions;
                    mc.engram_layer_ids[e_len] = lid;
                    e_len += 1;
                }
            }
            mc.engram_layer_mask = mask;
            mc.engram_layer_ids_len = e_len;
        }
    }
    if (text_obj.get("engram_max_ngram_size")) |v| if (jsonIntU32(v)) |x| {
        mc.engram_max_ngram_size = x;
    };
    if (text_obj.get("engram_n_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.engram_n_heads = x;
    };
    if (text_obj.get("engram_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.engram_head_dim = x;
    };
    if (text_obj.get("engram_pad_token_id")) |v| if (jsonIntU32(v)) |x| {
        mc.engram_pad_token_id = x;
    };
    if (text_obj.get("engram_vocab_size")) |v| if (jsonIntU32(v)) |x| {
        mc.engram_vocab_size = x;
    };
    if (text_obj.get("engram_compressed_vocab_size")) |v| if (jsonIntU32(v)) |x| {
        mc.engram_compressed_vocab_size = x;
    };
    if (text_obj.get("engram_num_embeddings")) |v| {
        if (jsonIntU32(v)) |x| {
            mc.engram_num_embeddings = x;
            mc.engram_num_embeddings_per_layer[0] = x;
        } else if (v == .array) {
            for (v.array.items, 0..) |item, ei| {
                if (ei >= mc.engram_num_embeddings_per_layer.len) break;
                if (item == .integer and item.integer >= 0) {
                    mc.engram_num_embeddings_per_layer[ei] = @intCast(item.integer);
                    if (ei == 0 and item.integer <= std.math.maxInt(u32)) {
                        mc.engram_num_embeddings = @intCast(item.integer);
                    }
                }
            }
        }
    }
    if (text_obj.get("kv_latent_format")) |v| if (v == .string) {
        if (std.mem.eql(u8, v.string, "bf16")) mc.kv_latent_format = .bf16 else if (std.mem.eql(u8, v.string, "e4m3_e4m3_16")) mc.kv_latent_format = .e4m3_e4m3_16 else if (std.mem.eql(u8, v.string, "e4m3_ue8m0_32")) mc.kv_latent_format = .e4m3_ue8m0_32;
    };
    if (text_obj.get("index_key_format")) |v| if (v == .string) {
        if (std.mem.eql(u8, v.string, "bf16")) mc.index_key_format = .bf16 else if (std.mem.eql(u8, v.string, "e4m3_e4m3_16")) mc.index_key_format = .e4m3_e4m3_16 else if (std.mem.eql(u8, v.string, "e4m3_ue8m0_32")) mc.index_key_format = .e4m3_ue8m0_32;
    };
    if (text_obj.get("rms_norm_eps")) |v| if (jsonFloatF32(v)) |x| {
        mc.rms_norm_eps = x;
    };
    if (text_obj.get("route_scale")) |v| if (jsonFloatF32(v)) |x| {
        mc.route_scale = x;
    };
    if (text_obj.get("qk_l2_clip_threshold")) |v| if (jsonFloatF32(v)) |x| {
        mc.qk_l2_clip_threshold = x;
    };
    if (text_obj.get("rel_l2_clip_threshold")) |v| if (jsonFloatF32(v)) |x| {
        mc.rel_l2_clip_threshold = x;
    };
    if (text_obj.get("log_scaling_alpha")) |v| if (jsonFloatF32(v)) |x| {
        mc.log_scaling_alpha = x;
    };
    if (text_obj.get("log_scaling_n_floor")) |v| if (jsonIntU32(v)) |x| {
        mc.log_scaling_n_floor = x;
    };
    if (text_obj.get("eos_token_id")) |ev| mc.addEosTokenIdsFromJson(ev);
    if (mc.pad_token_id == null) {
        if (text_obj.get("pad_token_id")) |pv| mc.pad_token_id = extractFirstTokenId(pv);
    }
    if (mc.bos_token_id == null) {
        if (text_obj.get("bos_token_id")) |bv| mc.bos_token_id = extractFirstTokenId(bv);
    }

    if (arch == .deepseek41) {
        if ((!has_head_dim or mc.head_dim == 0) and (mc.qk_nope_head_dim != 0 or mc.qk_rope_head_dim != 0)) {
            mc.head_dim = mc.qk_nope_head_dim + mc.qk_rope_head_dim;
        }
        if (mc.qk_nope_head_dim == 0 and mc.head_dim > mc.qk_rope_head_dim) {
            mc.qk_nope_head_dim = mc.head_dim - mc.qk_rope_head_dim;
        }
        if (mc.v_head_dim == 0) mc.v_head_dim = mc.head_dim;
        if (mc.kv_lora_rank == 0) mc.kv_lora_rank = mc.head_dim;
        if (mc.shared_expert_intermediate_size == 0) {
            mc.shared_expert_intermediate_size = mc.intermediate_size;
        }
    }

    if (obj.get("mtp_config") orelse text_obj.get("mtp_config")) |mv| {
        if (mv == .object) {
            const mo = mv.object;
            if (mo.get("hidden_size")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_hidden_size = x;
            };
            if (mo.get("intermediate_size")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_intermediate_size = x;
            };
            if (mo.get("markov_rank")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_markov_rank = x;
            };
            if (mo.get("num_hidden_layers")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_num_hidden_layers = x;
            };
            if (mo.get("block_size")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_block_size = x;
            };
            if (mo.get("num_attention_heads")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_num_attention_heads = x;
            };
            if (mo.get("num_key_value_heads")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_num_key_value_heads = x;
            };
            if (mo.get("head_dim")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_head_dim = x;
            };
            if (mo.get("sliding_window_size")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_sliding_window_size = x;
            };
            if (mo.get("rope_theta")) |v| if (jsonFloatF32(v)) |x| {
                mc.mtp_rope_theta = x;
            };
            if (mo.get("rms_norm_eps")) |v| if (jsonFloatF32(v)) |x| {
                mc.mtp_rms_norm_eps = x;
            };
        }
    }
    if (text_obj.get("mtp_num_hidden_layers")) |v| if (jsonIntU32(v)) |x| {
        mc.mtp_num_hidden_layers = x;
    };
    if (text_obj.get("num_nextn_predict_layers")) |v| if (jsonIntU32(v)) |x| {
        mc.mtp_num_hidden_layers = x;
    };
    if (text_obj.get("dspark_block_size")) |v| if (jsonIntU32(v)) |x| {
        mc.mtp_block_size = x;
    };
    if (text_obj.get("dspark_noise_token_id")) |v| if (jsonIntU32(v)) |x| {
        mc.dspark_noise_token_id = x;
    };
    if (text_obj.get("dspark_markov_rank")) |v| if (jsonIntU32(v)) |x| {
        mc.mtp_markov_rank = x;
    };
    if (text_obj.get("dspark_n_routed_experts")) |v| if (jsonIntU32(v)) |x| {
        mc.dspark_n_routed_experts = x;
    };
    if (text_obj.get("dspark_num_experts_per_tok")) |v| if (jsonIntU32(v)) |x| {
        mc.dspark_num_experts_per_tok = x;
    };
    if (text_obj.get("dspark_target_layer_ids")) |tv| if (tv == .array) {
        var t_len: u8 = 0;
        for (tv.array.items) |item| {
            if (t_len >= mc.dspark_target_layer_ids.len) break;
            if (jsonIntU32(item)) |lid| {
                mc.dspark_target_layer_ids[t_len] = lid;
                t_len += 1;
            }
        }
        mc.dspark_target_layer_ids_len = t_len;
    };

    if (obj.get("vision_config")) |vv| {
        if (vv == .object) {
            applyVisionEncoderObj(&mc, vv.object);
        }
    }
    if (obj.get("vision_encoder")) |vv| {
        if (vv == .object) {
            applyVisionEncoderObj(&mc, vv.object);
        }
    }

    if (arch == .mistral5) {
        const m5_src: std.json.ObjectMap = if (obj.get("mistral5_params")) |mp| blk_mp: {
            if (mp == .object) break :blk_mp mp.object;
            break :blk_mp obj;
        } else obj;

        if (m5_src.get("dim")) |v| if (jsonIntU32(v)) |x| {
            mc.hidden_size = x;
            mc.mtp_hidden_size = x;
        };
        if (m5_src.get("hidden_dim")) |v| if (jsonIntU32(v)) |x| {
            mc.d_rel = x; // Dense `-` block intermediate_size (12288)
        };
        if (obj.get("intermediate_size")) |v| if (jsonIntU32(v)) |x| {
            if (x > 4096) mc.d_rel = x;
        };
        if (m5_src.get("n_heads")) |v| if (jsonIntU32(v)) |x| {
            mc.num_attention_heads = x;
        };
        if (m5_src.get("n_kv_heads")) |v| if (jsonIntU32(v)) |x| {
            mc.num_key_value_heads = x;
        };
        if (m5_src.get("norm_eps")) |v| if (jsonFloatF32(v)) |x| {
            mc.rms_norm_eps = x;
        };
        if (m5_src.get("hybrid_layer_pattern")) |pv| if (pv == .string) {
            if (pv.string.len > mc.hybrid_layer_pattern_buf.len) return error.UnsupportedModelDimensions;
            @memcpy(mc.hybrid_layer_pattern_buf[0..pv.string.len], pv.string);
            mc.hybrid_layer_pattern_len = @intCast(pv.string.len);
            var pop: u32 = 0;
            var idx: usize = 0;
            while (idx < pv.string.len) {
                const c = pv.string[idx];
                if (c == '*' and idx + 1 < pv.string.len and pv.string[idx + 1] == 'E') {
                    pop += 1;
                    idx += 2;
                } else if (c == 'M' and idx + 1 < pv.string.len and pv.string[idx + 1] == 'E') {
                    pop += 1;
                    idx += 2;
                } else {
                    pop += 1;
                    idx += 1;
                }
            }
            mc.num_populated_layers = pop;
            mc.num_hidden_layers = pop;
        };
        if (obj.get("num_populated_layers")) |v| if (jsonIntU32(v)) |x| {
            mc.num_populated_layers = x;
            mc.num_hidden_layers = x;
        };
        if (m5_src.get("squared_relu_tanh_clamp_scale")) |v| if (jsonFloatF32(v)) |x| {
            mc.squared_relu_clamp_scale = x;
        };
        if (m5_src.get("gdp")) |gv| if (gv == .object) {
            const go = gv.object;
            if (go.get("n_qk_heads")) |v| if (jsonIntU32(v)) |x| {
                mc.gdp_n_qk_heads = x;
            };
            if (go.get("n_v_heads")) |v| if (jsonIntU32(v)) |x| {
                mc.gdp_n_v_heads = x;
            };
            if (go.get("qk_head_dim")) |v| if (jsonIntU32(v)) |x| {
                mc.gdp_qk_head_dim = x;
            };
            if (go.get("v_head_dim")) |v| if (jsonIntU32(v)) |x| {
                mc.gdp_v_head_dim = x;
            };
            if (go.get("conv_kernel_size")) |v| if (jsonIntU32(v)) |x| {
                mc.gdp_conv_kernel_size = x;
            };
            if (go.get("num_householder")) |v| if (jsonIntU32(v)) |x| {
                mc.gdp_num_householder = x;
            };
        };
        if (m5_src.get("dsa")) |dv| if (dv == .object) {
            const do = dv.object;
            if (do.get("topk")) |v| if (jsonIntU32(v)) |x| {
                mc.dsa_topk = x;
                mc.indexer_budget = x;
            };
            if (do.get("n_heads")) |v| if (jsonIntU32(v)) |x| {
                mc.dsa_n_heads = x;
                mc.indexer_n_heads = x;
            };
            if (do.get("head_dim")) |v| if (jsonIntU32(v)) |x| {
                mc.dsa_head_dim = x;
                mc.indexer_head_dim = x;
            };
            if (do.get("norm_eps")) |v| if (jsonFloatF32(v)) |x| {
                mc.dsa_norm_eps = x;
            };
        };
        if (m5_src.get("moe")) |mv| if (mv == .object) {
            const mo = mv.object;
            if (mo.get("num_experts")) |v| if (jsonIntU32(v)) |x| {
                mc.n_routed_experts = x;
            };
            if (mo.get("num_experts_per_tok")) |v| if (jsonIntU32(v)) |x| {
                mc.num_experts_per_tok = x;
            };
            if (mo.get("routed_scale")) |v| if (jsonFloatF32(v)) |x| {
                mc.route_scale = x;
                mc.routed_scaling_factor = x;
            };
            if (mo.get("expert_hidden_dim")) |v| if (jsonIntU32(v)) |x| {
                mc.intermediate_size = x;
                mc.shared_expert_intermediate_size = x;
                mc.mtp_intermediate_size = x;
            };
            if (mo.get("expert_latent_dim")) |v| if (jsonIntU32(v)) |x| {
                mc.moe_latent_dim = x;
            };
            if (mc.quant_format == .none) {
                if (mo.get("experts_fake_quant")) |efq| if (efq == .string and std.mem.eql(u8, efq.string, "mxfp4")) {
                    mc.quant_format = .mxfp4;
                    mc.quant_version = 1;
                };
            }
        };
        if (m5_src.get("residual")) |rv| if (rv == .object) {
            if (rv.object.get("wide_residual")) |wrv| if (wrv == .object) {
                const wr = wrv.object;
                if (wr.get("num_residuals")) |v| if (jsonIntU32(v)) |x| {
                    mc.wide_residual_streams = x;
                };
                if (wr.get("retention")) |retv| if (retv == .object) {
                    if (retv.object.get("max_forget")) |v| if (jsonFloatF32(v)) |x| {
                        mc.wide_residual_max_forget = x;
                    };
                };
            };
        };
        if (m5_src.get("mtp")) |mtpv| if (mtpv == .object) {
            if (mtpv.object.get("n_layers")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_num_hidden_layers = x;
            };
            if (mtpv.object.get("depth")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_depth = x;
            };
        };
    }

    return mc;
}

fn applyVisionEncoderObj(mc: *ModelConfig, vo: std.json.ObjectMap) void {
    if (vo.get("hidden_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_hidden_size = x;
    };
    if (vo.get("num_hidden_layers")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_num_hidden_layers = x;
    };
    if (vo.get("num_attention_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_num_attention_heads = x;
        mc.vis_num_heads = x;
    };
    if (vo.get("projection_hidden_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_projection_hidden_dim = x;
    };
    if (vo.get("native_patch_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_native_patch_size = x;
    };
    if (vo.get("adapter_merge_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_adapter_merge_size = x;
    };
    if (vo.get("posemb_grid_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_posemb_grid_size = x;
    };
    if (vo.get("layer_norm_eps")) |v| if (jsonFloatF32(v)) |x| {
        mc.vis_layer_norm_eps = x;
    };
    if (vo.get("depth")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_depth = x;
    };
    if (vo.get("intermediate_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_intermediate_size = x;
    };
    if (vo.get("out_hidden_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_out_hidden_size = x;
    };
    if (vo.get("num_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_num_heads = x;
    };
    if (vo.get("patch_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_patch_size = x;
    };
    if (vo.get("temporal_patch_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_temporal_patch_size = x;
    };
    if (vo.get("spatial_merge_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_spatial_merge_size = x;
    };
    if (vo.get("num_position_embeddings")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_num_position_embeddings = x;
    };
    if (vo.get("image_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_image_size = x;
    };
    if (vo.get("max_image_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_image_size = x;
    };
    if (vo.get("rope_theta")) |v| if (jsonFloatF32(v)) |x| {
        mc.vis_rope_theta = x;
    };
    if (vo.get("image_token_id")) |v| if (jsonIntU32(v)) |x| {
        mc.image_token_id = x;
    };
    if (vo.get("image_break_token_id")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_image_break_token_id = x;
    };
    if (vo.get("image_end_token_id")) |v| if (jsonIntU32(v)) |x| {
        mc.vis_image_end_token_id = x;
    };
    if (vo.get("add_pre_mm_projector_layer_norm")) |v| if (v == .bool) {
        mc.vis_pre_mm_norm = v.bool;
    };
    if (vo.get("projector_gelu_tanh_approximate")) |v| if (v == .bool) {
        mc.vis_projector_gelu_tanh = v.bool;
    };
}

pub fn applyParamsJson(mc: *ModelConfig, allocator: std.mem.Allocator, json_bytes: []const u8) void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;
    if (parsed.value.object.get("vision_encoder")) |vv| {
        if (vv == .object) applyVisionEncoderObj(mc, vv.object);
    }
    if (parsed.value.object.get("mtp")) |mtpv| if (mtpv == .object) {
        if (mtpv.object.get("n_layers")) |v| if (jsonIntU32(v)) |x| {
            mc.mtp_num_hidden_layers = x;
        };
        if (mtpv.object.get("depth")) |v| if (jsonIntU32(v)) |x| {
            mc.mtp_depth = x;
        };
    };
}

pub fn readSmallFilePosix(allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) !?[]u8 {
    if (comptime !is_linux) {
        const io = std.Io.Threaded.global_single_threaded.io();
        const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes)) catch |err| switch (err) {
            error.FileNotFound => return null,
            error.StreamTooLong => return error.FileTooLarge,
            else => return err,
        };
        return data;
    }
    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);

    const rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [16384]u8 = undefined;
    while (true) {
        const r = linux.read(fd, &buf, buf.len);
        if (linux.errno(r) != .SUCCESS) return error.ReadFailed;
        if (r == 0) break;
        if (out.items.len + r > max_bytes) return error.FileTooLarge;
        try out.appendSlice(allocator, buf[0..r]);
    }
    return try out.toOwnedSlice(allocator);
}

pub fn loadFromDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !?ModelConfig {
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    defer allocator.free(cfg_path);
    const cfg_bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024)) catch blk_p: {
        const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{dir_path});
        defer allocator.free(params_path);
        break :blk_p std.Io.Dir.cwd().readFileAlloc(io, params_path, allocator, .limited(4 * 1024 * 1024)) catch return null;
    };
    defer allocator.free(cfg_bytes);

    var mc = try parseConfigJson(allocator, cfg_bytes);

    const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{dir_path});
    defer allocator.free(params_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, params_path, allocator, .limited(4 * 1024 * 1024))) |params_bytes| {
        defer allocator.free(params_bytes);
        applyParamsJson(&mc, allocator, params_bytes);
    } else |_| {}

    const gen_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{dir_path});
    defer allocator.free(gen_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, gen_path, allocator, .limited(1024 * 1024))) |gen_bytes| {
        defer allocator.free(gen_bytes);
        mc.applyGenerationConfigJson(allocator, gen_bytes);
    } else |_| {}

    if (mc.quant_format == .none) {
        const pq_path = try std.fmt.allocPrint(allocator, "{s}/packed_quant_config.json", .{dir_path});
        defer allocator.free(pq_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, pq_path, allocator, .limited(1024 * 1024))) |pq_bytes| {
            defer allocator.free(pq_bytes);
            if (std.json.parseFromSlice(std.json.Value, allocator, pq_bytes, .{})) |pq_parsed| {
                defer pq_parsed.deinit();
                if (pq_parsed.value == .object) {
                    if (pq_parsed.value.object.get("quant_method")) |qm| {
                        if (qm == .string and std.mem.eql(u8, qm.string, "fractional_q4")) {
                            mc.quant_format = .fractional_q4;
                            mc.quant_version = 1;
                            if (pq_parsed.value.object.get("group_size")) |gv| {
                                if (jsonIntU32(gv)) |g| {
                                    if (g != 0) mc.fq4_group_size = g;
                                }
                            }
                        }
                    }
                }
            } else |_| {}
        } else |_| {}
    }

    if (mc.arch == .deepseek41) {
        const tm_probe = try std.fmt.allocPrint(allocator, "{s}/trellismx_tp2/layer-000-rank-0.safetensors", .{dir_path});
        defer allocator.free(tm_probe);
        if (std.Io.Dir.cwd().statFile(io, tm_probe, .{})) |_| {
            mc.quant_format = .trellismx;
        } else |_| {}
    }

    return mc;
}

test "parseConfigJson extracts Inkling-2-Mini text, mtp, vision, and generation fields" {
    const sample =
        \\{
        \\  "architectures": ["Inkling2LoopForConditionalGeneration"],
        \\  "eos_token_id": 200006,
        \\  "model_type": "inkling2_loop",
        \\  "quantization_config": {"quant_method": "hi2", "version": "4.1"},
        \\  "mtp_config": {"hidden_size": 2304, "intermediate_size": 9216, "markov_rank": 256, "num_hidden_layers": 3, "block_size": 8, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128},
        \\  "text_config": {
        \\    "hidden_size": 2304,
        \\    "intermediate_size": 1152,
        \\    "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        \\    "loop_config": {"core_end": 18, "core_start": 6, "gate_rank": 64, "num_passes": 3},
        \\    "model_max_length": 1048576,
        \\    "n_layers_per_attn_res_block": 6,
        \\    "n_routed_experts": 128,
        \\    "num_attention_heads": 24,
        \\    "num_hidden_layers": 24,
        \\    "num_key_value_heads": 8,
        \\    "head_dim": 128,
        \\    "d_rel": 16,
        \\    "rel_extent": 1024,
        \\    "sliding_window_size": 1024,
        \\    "unpadded_vocab_size": 200058,
        \\    "vocab_size": 201024
        \\  },
        \\  "vision_config": {"hidden_size": 1024, "num_hidden_layers": 23, "num_attention_heads": 16, "projection_hidden_dim": 4096, "native_patch_size": 20, "posemb_grid_size": 32}
        \\}
    ;
    var mc = try parseConfigJson(std.testing.allocator, sample);
    mc.applyGenerationConfigJson(std.testing.allocator, "{\"eos_token_id\":200006,\"pad_token_id\":199999,\"temperature\":1.0}");

    try mc.validateKernelSupport();
    try std.testing.expectEqual(@as(u32, 200_058), mc.vocab_size);
    try std.testing.expectEqual(@as(u32, 201_024), mc.padded_vocab_size);
    try std.testing.expectEqual(@as(usize, 1_048_576), mc.max_position_embeddings);
    try std.testing.expectEqual(@as(u32, 48), mc.totalVisits());
    try std.testing.expectEqual(@as(u32, 40), mc.swaVisits());
    try std.testing.expectEqual(@as(u32, 8), mc.fullAttnVisits());
    try std.testing.expect(mc.isSlidingLayer(0));
    try std.testing.expect(!mc.isSlidingLayer(5));
    try std.testing.expect(!mc.isLoopLayer(5));
    try std.testing.expect(mc.isLoopLayer(6));
    try std.testing.expectEqual(@as(?u32, 200006), mc.eos_token_id);
    try std.testing.expectEqual(@as(?u32, 199999), mc.pad_token_id);
    try std.testing.expectEqual(@as(u32, 256), mc.mtp_markov_rank);
    try std.testing.expectEqual(@as(u32, 23), mc.vis_num_hidden_layers);

    const bad_arch = "{\"architectures\":[\"LlamaForCausalLM\"],\"model_type\":\"llama\"}";
    try std.testing.expectError(error.UnsupportedModelArchitecture, parseConfigJson(std.testing.allocator, bad_arch));

    const bad_quant = "{\"model_type\":\"inkling2_loop\",\"quantization_config\":{\"quant_method\":\"gptq\"}}";
    try std.testing.expectError(error.UnsupportedQuantMethod, parseConfigJson(std.testing.allocator, bad_quant));
}

test "parseConfigJson extracts Qwen4-35B-A3B geometry, multi-EOS, and HI2 v5.0 config" {
    const qwen4_sample =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "image_token_id": 248056,
        \\  "video_token_id": 248057,
        \\  "vision_start_token_id": 248053,
        \\  "vision_end_token_id": 248054,
        \\  "quantization_config": {"quant_method": "hi2", "format_version": 5, "rot_in": 256, "rot_out": 128},
        \\  "text_config": {
        \\    "hidden_size": 2048,
        \\    "num_hidden_layers": 40,
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "num_experts": 256,
        \\    "num_experts_per_tok": 8,
        \\    "moe_intermediate_size": 512,
        \\    "shared_expert_intermediate_size": 512,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 256,
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_key_head_dim": 128,
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 32,
        \\    "linear_value_head_dim": 128,
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": 128,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": 4,
        \\    "ple_embed_dim": 2048,
        \\    "ple_conv_kernel_size": 4,
        \\    "ple_layer_ids": [2],
        \\    "ngram_size": 3,
        \\    "ngram_vocab_size_base": 10000000,
        \\    "heads_per_ngram": 8,
        \\    "split_ngram_parts": 128,
        \\    "make_ngram_vocab_size_divisible_by": 512,
        \\    "output_gate_type": "sigmoid",
        \\    "vocab_size": 248320,
        \\    "max_position_embeddings": 1048576,
        \\    "bos_token_id": 248044,
        \\    "eos_token_id": 248044,
        \\    "full_attention_interval": 4,
        \\    "layer_types": [
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention"
        \\    ],
        \\    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_interleaved": true, "mrope_section": [11, 11, 10]}
        \\  }
        \\}
    ;
    var mc = try parseConfigJson(std.testing.allocator, qwen4_sample);
    mc.applyGenerationConfigJson(std.testing.allocator, "{\"eos_token_id\":[248046,248044],\"pad_token_id\":248044,\"temperature\":1.0}");

    try mc.validateKernelSupport();
    try std.testing.expectEqual(ModelArch.qwen4_moe, mc.arch);
    try std.testing.expectEqual(QuantFormat.hi2_v5_0, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 5), mc.quant_version);
    try std.testing.expectEqual(@as(u16, 256), mc.hi2_rot_in);
    try std.testing.expectEqual(@as(u16, 128), mc.hi2_rot_out);
    try std.testing.expectEqual(ChatTemplateKind.chatml, mc.chat_template);
    try std.testing.expectEqual(@as(u32, 10), @popCount(mc.full_attn_layer_mask));
    try std.testing.expectEqual(@as(u32, 256), mc.n_routed_experts);
    try std.testing.expectEqual(@as(u32, 512), mc.intermediate_size);
    try std.testing.expectEqual(@as(u32, 256), mc.head_dim);
    try std.testing.expectEqual(@as(?u32, 2), mc.ple_layer_id);
    try std.testing.expect(mc.isPleLayer(1));
    try std.testing.expect(!mc.isPleLayer(2));
    try std.testing.expect(!mc.isFullAttnLayer(0));
    try std.testing.expect(mc.isFullAttnLayer(3));
    try std.testing.expectEqual(OutputGateKind.sigmoid, mc.output_gate_type);
    try std.testing.expectEqual(@as(u32, 512), mc.make_ngram_vocab_size_divisible_by);
    try std.testing.expect(mc.norm_topk_prob);
    try std.testing.expectEqual(@as(f32, 1.0), mc.route_scale);
    try std.testing.expectEqual(@as(u32, 128), mc.split_ngram_parts);
    try std.testing.expectEqual(@as(f32, 0.25), mc.partial_rotary_factor);
    try std.testing.expect(mc.mrope_interleaved);
    try std.testing.expectEqualSlices(u32, &.{ 11, 11, 10 }, &mc.mrope_section);
    try std.testing.expectEqual(@as(usize, 2), mc.eosTokenSlice().len);
    try std.testing.expect(mc.isEosToken(248046));
    try std.testing.expect(mc.isEosToken(248044));
    try std.testing.expect(!mc.isEosToken(1));

    const unquant = "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"model_type\":\"qwen4_moe\",\"text_config\":{\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":256,\"moe_intermediate_size\":512}}";
    const mc_unq = try parseConfigJson(std.testing.allocator, unquant);
    try std.testing.expectEqual(QuantFormat.none, mc_unq.quant_format);
    try std.testing.expectEqual(@as(u32, 0), mc_unq.quant_version);

    const bad_rot = "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"version\":\"5.0\",\"rot_in\":64},\"text_config\":{\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":256,\"moe_intermediate_size\":512}}";
    try std.testing.expectError(error.UnsupportedHi2Rotation, parseConfigJson(std.testing.allocator, bad_rot));
}

test "parseConfigJson detects LFM3-Omni and reads the backbone from text_config" {
    const json =
        \\{
        \\  "architectures": ["Lfm3OmniForConditionalGeneration"],
        \\  "model_type": "lfm3_omni",
        \\  "image_token_id": 125030,
        \\  "video_token_id": 125029,
        \\  "text_config": {
        \\    "hidden_size": 2048, "intermediate_size": 7680, "head_dim": 128,
        \\    "num_attention_heads": 16, "num_key_value_heads": 4, "num_hidden_layers": 24,
        \\    "vocab_size": 128000, "max_position_embeddings": 128000,
        \\    "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893,
        \\    "layer_types": ["conv","conv","full_attention","conv","sliding_attention"]
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, json);
    try std.testing.expectEqual(ModelArch.lfm3_omni, mc.arch);
    try std.testing.expectEqual(ChatTemplateKind.lfm3, mc.chat_template);
    try std.testing.expectEqual(QuantFormat.none, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 2048), mc.hidden_size);
    try std.testing.expectEqual(@as(u32, 7680), mc.intermediate_size);
    try std.testing.expectEqual(@as(u32, 128000), mc.vocab_size);
    try std.testing.expectEqual(@as(?u32, 124894), mc.bos_token_id);
    try std.testing.expect(mc.isEosToken(124900));
    try std.testing.expectEqual(@as(?u32, 125030), mc.image_token_id);
    // only layer 2 is "full_attention"; sliding_attention and conv are not
    try std.testing.expectEqual(@as(u64, 1 << 2), mc.full_attn_layer_mask);
}

test "parseConfigJson detects D1Model on lfm3_vl and lfm3_omni" {
    const json_vl =
        \\{
        \\  "architectures": ["D1Model"],
        \\  "model_type": "lfm3_vl",
        \\  "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893,
        \\  "image_token_id": 125030, "video_token_id": 125029,
        \\  "vision_start_token_id": 125009, "vision_end_token_id": 125010,
        \\  "d1_codes": 2,
        \\  "d1_attention": "set",
        \\  "d1_numbers": true,
        \\  "d1_set_size": 16,
        \\  "d1_vision_max_pixels": 1638400,
        \\  "text_config": {
        \\    "hidden_size": 2048, "intermediate_size": 7680, "head_dim": 128,
        \\    "num_attention_heads": 16, "num_key_value_heads": 4, "num_hidden_layers": 24,
        \\    "vocab_size": 128000, "max_position_embeddings": 128000,
        \\    "layer_types": ["conv","conv","full_attention","conv","sliding_attention"]
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, json_vl);
    try std.testing.expectEqual(ModelArch.lfm3_vl, mc.arch);
    try std.testing.expect(mc.is_d1);
    try std.testing.expectEqual(@as(u32, 2), mc.d1_codes);
    try std.testing.expectEqual(D1AttentionKind.set, mc.d1_attention);
    try std.testing.expect(mc.d1_numbers);
    try std.testing.expectEqual(@as(u32, 16), mc.d1_set_size);
    try std.testing.expectEqual(@as(u32, 1638400), mc.d1_vision_max_pixels);
    try std.testing.expectEqual(D1BoxEdges.median, mc.d1_box_edges);
    try std.testing.expectEqual(@as(u32, 1), mc.d1_prompt);
}

test "parseConfigJson detects Qwen4Exp and parses vision_config" {
    const json =
        \\{
        \\  "architectures": ["Qwen4ExpForConditionalGeneration"],
        \\  "model_type": "qwen4_exp",
        \\  "image_token_id": 248056,
        \\  "vision_config": {
        \\    "depth": 27, "hidden_size": 1152, "intermediate_size": 4304,
        \\    "out_hidden_size": 2560, "num_heads": 16, "patch_size": 16,
        \\    "temporal_patch_size": 2, "spatial_merge_size": 2,
        \\    "num_position_embeddings": 2304
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
        \\    "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256, "moe_intermediate_size": 512
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, json);
    try std.testing.expectEqual(ModelArch.qwen4_moe, mc.arch);
    try std.testing.expectEqual(@as(u32, 27), mc.vis_depth);
    try std.testing.expectEqual(@as(u32, 1152), mc.vis_hidden_size);
    try std.testing.expectEqual(@as(u32, 4304), mc.vis_intermediate_size);
    try std.testing.expectEqual(@as(u32, 2560), mc.vis_out_hidden_size);
    try std.testing.expectEqual(@as(u32, 16), mc.vis_num_heads);
    try std.testing.expectEqual(@as(u32, 16), mc.vis_patch_size);
    try std.testing.expectEqual(@as(u32, 2), mc.vis_temporal_patch_size);
    try std.testing.expectEqual(@as(u32, 2), mc.vis_spatial_merge_size);
    try std.testing.expectEqual(@as(u32, 2304), mc.vis_num_position_embeddings);
}

test "parseConfigJson parses HI2 v6.0 metadata and rejects unknown HI2 versions" {
    const v6_sample =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "6.0",
        \\    "codebook": "u24_trellis",
        \\    "requires": ["plain8", "u24_tri_f2_k4_d2"],
        \\    "outer_svh": true,
        \\    "profile": "quality",
        \\    "rot_in": 128,
        \\    "rot_out": 1,
        \\    "col_seed": 305419896,
        \\    "row_seed": 2654435769
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
        \\    "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256, "moe_intermediate_size": 512
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, v6_sample);
    try std.testing.expectEqual(QuantFormat.hi2_v6_0, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 6), mc.quant_version);
    try std.testing.expect(mc.hi2_outer_svh);
    try std.testing.expectEqual(@as(u16, 128), mc.hi2_rot_in);
    try std.testing.expectEqual(@as(u16, 1), mc.hi2_rot_out);
    try std.testing.expectEqual(@as(u32, 0x12345678), mc.hi2_col_seed);
    try std.testing.expectEqual(@as(u32, 0x9E3779B9), mc.hi2_row_seed);
    try std.testing.expectEqualStrings("quality", mc.hi2Profile());
    try std.testing.expectEqualStrings("u24_trellis", mc.hi2Codebook());
    try std.testing.expect(mc.hi2_has_requires);
    try std.testing.expectEqual((@as(u64, 1) << 23) | (@as(u64, 1) << 9), mc.hi2_requires_mask);

    // Integer format_version: 6 also parses as v6.0
    const v6_int = "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":6,\"outer_svh\":false},\"text_config\":{\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":256,\"moe_intermediate_size\":512}}";
    const mc_int = try parseConfigJson(std.testing.allocator, v6_int);
    try std.testing.expectEqual(QuantFormat.hi2_v6_0, mc_int.quant_format);
    try std.testing.expectEqual(@as(u32, 6), mc_int.quant_version);
    try std.testing.expect(!mc_int.hi2_outer_svh);

    // HI2 v7.0 parses cleanly across integer, float, and string aliases
    inline for (.{ "7", "7.0", "v7", "v7.0", "hi2v7", "hi2v7.0" }) |ver_str| {
        const v7_cfg = std.fmt.comptimePrint("{{\"model_type\":\"qwen4_moe\",\"quantization_config\":{{\"quant_method\":\"hi2\",\"format_version\":\"{s}\"}}}}", .{ver_str});
        const mc_v7 = try parseConfigJson(std.testing.allocator, v7_cfg);
        try std.testing.expectEqual(QuantFormat.hi2_v7_0, mc_v7.quant_format);
        try std.testing.expectEqual(@as(u32, 7), mc_v7.quant_version);
        try std.testing.expect(mc_v7.quant_format.isHi2V7());
        try std.testing.expect(!mc_v7.quant_format.isHi2V6());
        try std.testing.expect(mc_v7.hi2_outer_svh);
    }
    const v7_int = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":7}}";
    const mc_v7_int = try parseConfigJson(std.testing.allocator, v7_int);
    try std.testing.expectEqual(QuantFormat.hi2_v7_0, mc_v7_int.quant_format);
    try std.testing.expectEqual(@as(u32, 7), mc_v7_int.quant_version);
    const v7_flt = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":7.0,\"blk_k\":128,\"outer_svh\":false}}";
    const mc_v7_flt = try parseConfigJson(std.testing.allocator, v7_flt);
    try std.testing.expectEqual(QuantFormat.hi2_v7_0, mc_v7_flt.quant_format);
    try std.testing.expectEqual(@as(u32, 7), mc_v7_flt.quant_version);
    try std.testing.expectEqual(@as(u32, 128), mc_v7_flt.hi2_blk_k);
    try std.testing.expect(!mc_v7_flt.hi2_outer_svh);

    // Unknown HI2 versions MUST fail loudly (never silently downgrade to v4 or v5)
    const bad_ver_str = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"8.0\"}}";
    try std.testing.expectError(error.UnsupportedHi2Version, parseConfigJson(std.testing.allocator, bad_ver_str));
    const bad_ver_minor = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.4\"}}";
    try std.testing.expectError(error.UnsupportedHi2Version, parseConfigJson(std.testing.allocator, bad_ver_minor));
    const v62 = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.2\",\"blk_k\":0,\"requires\":[\"u24_p3sum_k2\",\"u24_tri_k2p5\"]}}";
    const mc_v62 = try parseConfigJson(std.testing.allocator, v62);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc_v62.quant_format);
    try std.testing.expectEqual(@as(u32, 6), mc_v62.quant_version);
    try std.testing.expectEqual(@as(u32, 0), mc_v62.hi2_blk_k);
    const v63 = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.3\"}}";
    const mc_v63 = try parseConfigJson(std.testing.allocator, v63);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc_v63.quant_format);
    const bad_ver_int = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":99}}";
    try std.testing.expectError(error.UnsupportedHi2Version, parseConfigJson(std.testing.allocator, bad_ver_int));
    const bad_ver_txt = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"version\":\"abc\"}}";
    try std.testing.expectError(error.UnsupportedHi2Version, parseConfigJson(std.testing.allocator, bad_ver_txt));

    // Unknown v6 codebook or unknown required codec MUST fail
    const bad_cb = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.0\",\"codebook\":\"bogus\"}}";
    try std.testing.expectError(error.UnsupportedHi2Codebook, parseConfigJson(std.testing.allocator, bad_cb));
    const bad_codec = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.0\",\"requires\":[\"plain8\",\"nope_codec\"]}}";
    try std.testing.expectError(error.UnsupportedHi2Codec, parseConfigJson(std.testing.allocator, bad_codec));
}

test "parseConfigJson parses HI2 v6.1 metadata and validates optional blk_k" {
    const v61_sample =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "6.1",
        \\    "codebook": "u24_trellis",
        \\    "requires": ["plain8", "u24_tri_f2_k4_d2"],
        \\    "outer_svh": true,
        \\    "rot_in": 128,
        \\    "rot_out": 128,
        \\    "blk_k": 128
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
        \\    "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256, "moe_intermediate_size": 512
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, v61_sample);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc.quant_format);
    try std.testing.expect(mc.quant_format.isHi2V6());
    try std.testing.expectEqual(@as(u32, 6), mc.quant_version);
    try std.testing.expect(mc.hi2_outer_svh);
    try std.testing.expectEqual(@as(u16, 128), mc.hi2_rot_in);
    try std.testing.expectEqual(@as(u16, 128), mc.hi2_rot_out);
    try std.testing.expectEqual(@as(u32, 128), mc.hi2_blk_k);

    // Optional blk_k omitted or null parses with hi2_blk_k == 0; float 6.1 and "v6.1"/"hi2v6.1" accepted
    const v61_no_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":6.1,\"blk_k\":null,\"rot_in\":256}}";
    const mc_no_bk = try parseConfigJson(std.testing.allocator, v61_no_bk);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc_no_bk.quant_format);
    try std.testing.expectEqual(@as(u32, 0), mc_no_bk.hi2_blk_k);
    try std.testing.expectEqual(@as(u16, 256), mc_no_bk.hi2_rot_in);

    const v61_prefix = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"hi2v6.1\",\"blk_k\":256,\"rot_in\":128}}";
    const mc_pfx = try parseConfigJson(std.testing.allocator, v61_prefix);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc_pfx.quant_format);
    try std.testing.expectEqual(@as(u32, 256), mc_pfx.hi2_blk_k);

    // Negative blk_k validation
    const zero_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"blk_k\":0}}";
    const mc_zero_bk = try parseConfigJson(std.testing.allocator, zero_bk);
    try std.testing.expectEqual(@as(u32, 0), mc_zero_bk.hi2_blk_k);
    const neg_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"blk_k\":-128}}";
    try std.testing.expectError(error.UnsupportedHi2Config, parseConfigJson(std.testing.allocator, neg_bk));
    const unaligned_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"rot_in\":256,\"blk_k\":128}}";
    try std.testing.expectError(error.UnsupportedHi2Config, parseConfigJson(std.testing.allocator, unaligned_bk));
    const v5_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":5,\"blk_k\":128}}";
    try std.testing.expectError(error.UnsupportedHi2Config, parseConfigJson(std.testing.allocator, v5_bk));
    const bad_cb_v61 = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"codebook\":\"bogus\"}}";
    try std.testing.expectError(error.UnsupportedHi2Codebook, parseConfigJson(std.testing.allocator, bad_cb_v61));
}

test "parseConfigJson and validateKernelSupport accept Qwen3.8-Flash-Next (qwen4_exp HI2 v6.1)" {
    const flash_next_cfg =
        \\{
        \\  "architectures": ["Qwen4ExpForConditionalGeneration"],
        \\  "model_type": "qwen4_exp",
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "6.1",
        \\    "codebook": "u24_trellis",
        \\    "requires": ["plain8", "u24_p3sum_k3p75", "u24_p4sum_f3", "u24_p4sum_k3p25", "u24_tri_f2_k4p25_d2"],
        \\    "outer_svh": true,
        \\    "rot_in": 128,
        \\    "rot_out": 1,
        \\    "blk_k": 128
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 2560,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 320,
        \\    "num_hidden_layers": 48,
        \\    "num_experts": 512,
        \\    "num_experts_per_tok": 10,
        \\    "moe_intermediate_size": 640,
        \\    "shared_expert_intermediate_size": 640,
        \\    "num_attention_heads": 24,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "linear_num_key_heads": 16,
        \\    "linear_key_head_dim": 128,
        \\    "linear_num_value_heads": 48,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": 128,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": 4,
        \\    "ple_layer_ids": [2],
        \\    "ple_embed_dim": 2560,
        \\    "mtp_num_hidden_layers": 1,
        \\    "vocab_size": 248320
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, flash_next_cfg);
    try mc.validateKernelSupport();
    try std.testing.expectEqual(ModelArch.qwen4_moe, mc.arch);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 2560), mc.hidden_size);
    try std.testing.expectEqual(@as(u32, 320), mc.hc_lowrank);
    try std.testing.expectEqual(@as(u32, 48), mc.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 512), mc.n_routed_experts);
    try std.testing.expectEqual(@as(u32, 10), mc.num_experts_per_tok);
    try std.testing.expectEqual(@as(u32, 640), mc.intermediate_size);
    try std.testing.expectEqual(@as(u32, 640), mc.shared_expert_intermediate_size);
    try std.testing.expectEqual(@as(u32, 24), mc.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 48), mc.linear_num_value_heads);
    try std.testing.expect(!mc.isPleLayer(0));
    try std.testing.expect(mc.isPleLayer(1));
    try std.testing.expect(!mc.isPleLayer(2));
}

test "parseConfigJson accepts HI4 v0 and rejects unknown HI4 versions" {
    const hi4_sample =
        \\{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe",
        \\ "quantization_config":{"quant_method":"hi4","version":"hi4-v0",
        \\ "group_size":16,"rotation":"had","activation_qad":true,
        \\ "activation_quant":"per_token_asym_int4"},
        \\ "text_config":{"hidden_size":2048,"num_hidden_layers":16}}
    ;
    const mc = try parseConfigJson(std.testing.allocator, hi4_sample);
    try std.testing.expectEqual(QuantFormat.hi4_v0, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 0), mc.quant_version);
    try std.testing.expectEqual(@as(u32, 16), mc.hi4_group_size);
    try std.testing.expect(mc.hi4_rotation);
    try std.testing.expect(mc.hi4_activation_qad);

    const bad_ver = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi4\",\"version\":\"hi4-v9\"}}";
    try std.testing.expectError(error.UnsupportedHi4Version, parseConfigJson(std.testing.allocator, bad_ver));
    const bad_group = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi4\",\"group_size\":24}}";
    try std.testing.expectError(error.UnsupportedHi4Config, parseConfigJson(std.testing.allocator, bad_group));
}

test "parseConfigJson accepts HI4 v1 and v2 config fields and rejects invalid combinations" {
    const v1_json =
        \\{"model_type":"lfm3","quantization_config":{"quant_method":"hi4","version":"hi4-v1","group_size":32},
        \\ "hidden_size":256,"num_hidden_layers":2}
    ;
    const mc1 = try parseConfigJson(std.testing.allocator, v1_json);
    try std.testing.expectEqual(@as(u32, 1), mc1.quant_version);
    try std.testing.expectEqual(@as(u32, 32), mc1.hi4_group_size);
    try std.testing.expectEqual(@as(u32, 128), mc1.hi4_had_block);
    try std.testing.expect(!mc1.hi4_midrise16);
    try std.testing.expect(!mc1.hi4_use_asym_zp);

    const v2_default =
        \\{"model_type":"lfm3","quantization_config":{"quant_method":"hi4","version":"hi4-v2","group_size":128},
        \\ "hidden_size":256,"num_hidden_layers":2}
    ;
    const mc2 = try parseConfigJson(std.testing.allocator, v2_default);
    try std.testing.expectEqual(@as(u32, 2), mc2.quant_version);
    try std.testing.expectEqual(@as(u32, 128), mc2.hi4_group_size);
    try std.testing.expectEqual(@as(u32, 128), mc2.hi4_had_block);
    try std.testing.expect(mc2.hi4_midrise16);
    try std.testing.expect(!mc2.hi4_use_asym_zp);

    const v2_custom =
        \\{"model_type":"lfm3","quantization_config":{"quant_method":"hi4","version":"hi4-v2","group_size":32,
        \\ "had_block":64,"midrise16":false,"use_asym_zp":true},
        \\ "hidden_size":256,"num_hidden_layers":2}
    ;
    const mc2c = try parseConfigJson(std.testing.allocator, v2_custom);
    try std.testing.expectEqual(@as(u32, 2), mc2c.quant_version);
    try std.testing.expectEqual(@as(u32, 32), mc2c.hi4_group_size);
    try std.testing.expectEqual(@as(u32, 64), mc2c.hi4_had_block);
    try std.testing.expect(!mc2c.hi4_midrise16);
    try std.testing.expect(mc2c.hi4_use_asym_zp);

    const bad_v2_g = "{\"model_type\":\"lfm3\",\"quantization_config\":{\"quant_method\":\"hi4\",\"version\":\"hi4-v2\",\"group_size\":16}}";
    try std.testing.expectError(error.UnsupportedHi4Config, parseConfigJson(std.testing.allocator, bad_v2_g));

    const bad_v0_g = "{\"model_type\":\"lfm3\",\"quantization_config\":{\"quant_method\":\"hi4\",\"version\":\"hi4-v0\",\"group_size\":128}}";
    try std.testing.expectError(error.UnsupportedHi4Config, parseConfigJson(std.testing.allocator, bad_v0_g));

    const bad_hb = "{\"model_type\":\"lfm3\",\"quantization_config\":{\"quant_method\":\"hi4\",\"version\":\"hi4-v2\",\"had_block\":48}}";
    try std.testing.expectError(error.UnsupportedHi4Config, parseConfigJson(std.testing.allocator, bad_hb));
}

test "parseConfigJson accepts FITQ quant_method" {
    const fitq_sample =
        \\{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp",
        \\ "quantization_config":{"quant_method":"fitq"},
        \\ "text_config":{"hidden_size":2560,"num_hidden_layers":48}}
    ;
    const mc = try parseConfigJson(std.testing.allocator, fitq_sample);
    try std.testing.expectEqual(QuantFormat.fitq, mc.quant_format);
    try std.testing.expect(mc.quant_format.isFitq());
    try std.testing.expectEqual(@as(u32, 1), mc.quant_version);
}

test "ModelConfig MoE top-k scaling and token-alpha resolution" {
    var mc = ModelConfig{
        .arch = .qwen4_moe,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
    };
    try std.testing.expectEqual(@as(u32, 8), mc.activeMoeTopk());
    try std.testing.expectEqual(@as(u32, 8), mc.allocMoeTopk());
    try std.testing.expect(!mc.isMoeTokenAlphaActive());
    try std.testing.expectEqual(@as(?u32, null), mc.moeRouterAlphaTrainedTopk());

    // Expansion 8 -> 16 with auto
    mc.moe_topk_override = 16;
    try mc.validateMoeTopkOverride();
    try std.testing.expectEqual(@as(u32, 16), mc.activeMoeTopk());
    try std.testing.expectEqual(@as(u32, 16), mc.allocMoeTopk());
    try std.testing.expect(mc.isMoeTokenAlphaActive());
    try std.testing.expectEqual(@as(?u32, 8), mc.moeRouterAlphaTrainedTopk());

    // Reduction 8 -> 4 with auto, then explicit off
    mc.moe_topk_override = 4;
    try mc.validateMoeTopkOverride();
    try std.testing.expectEqual(@as(u32, 4), mc.activeMoeTopk());
    try std.testing.expectEqual(@as(u32, 8), mc.allocMoeTopk());
    try std.testing.expect(mc.isMoeTokenAlphaActive());
    try std.testing.expectEqual(@as(?u32, 8), mc.moeRouterAlphaTrainedTopk());
    mc.moe_token_alpha = .off;
    try std.testing.expect(!mc.isMoeTokenAlphaActive());
    try std.testing.expectEqual(@as(?u32, null), mc.moeRouterAlphaTrainedTopk());

    // Baseline r == k_trained with explicit on keeps fast path alpha=1.0
    mc.moe_topk_override = 8;
    mc.moe_token_alpha = .on;
    try std.testing.expect(mc.isMoeTokenAlphaActive());
    try std.testing.expectEqual(@as(?u32, null), mc.moeRouterAlphaTrainedTopk());

    // Bounds validation
    mc.moe_topk_override = 0;
    try std.testing.expectError(error.UnsupportedMoeTopk, mc.validateMoeTopkOverride());
    mc.moe_topk_override = 17;
    try std.testing.expectError(error.UnsupportedMoeTopk, mc.validateMoeTopkOverride());
    mc.n_routed_experts = 12;
    mc.moe_topk_override = 16;
    try std.testing.expectError(error.UnsupportedMoeTopk, mc.validateMoeTopkOverride());
}

test "parseConfigJson extracts DeepSeek-V4.1 MXFP4/MXFP8 sparse MLA and Engram config" {
    const ds41_sample =
        \\{
        \\  "architectures": ["Deepseek41ForCausalLM"],
        \\  "model_type": "deepseek41",
        \\  "quantization_config": {"quant_method": "mxfp4_mxfp8", "group_size": 32},
        \\  "hidden_size": 6144,
        \\  "num_hidden_layers": 50,
        \\  "num_attention_heads": 64,
        \\  "q_lora_rank": 1536,
        \\  "kv_lora_rank": 512,
        \\  "o_groups": 32,
        \\  "o_lora_rank": 1024,
        \\  "qk_nope_head_dim": 128,
        \\  "qk_rope_head_dim": 64,
        \\  "v_head_dim": 128,
        \\  "n_routed_experts": 128,
        \\  "num_experts_per_tok": 6,
        \\  "hc_mult": 4,
        \\  "hc_sinkhorn_iters": 20,
        \\  "swiglu_limit": 7.0,
        \\  "compress_ratios": [1, 4, 16, 64],
        \\  "kv_source_layer_ids": [-1, -1, 0, 1],
        \\  "index_source_layer_ids": [-1, -1, 0, 1],
        \\  "candidate_source_layer_id": 1,
        \\  "candidate_topk_blocks": 32,
        \\  "candidate_block_size": 64,
        \\  "index_n_heads": 32,
        \\  "index_head_dim": 128,
        \\  "index_topk": 2048,
        \\  "engram_layer_ids": [1, 14],
        \\  "engram_max_ngram_size": 3,
        \\  "engram_n_heads": 8,
        \\  "engram_head_dim": 256,
        \\  "engram_pad_token_id": 2,
        \\  "engram_num_embeddings": 1000000,
        \\  "kv_latent_format": "e4m3_ue8m0_32",
        \\  "index_key_format": "e4m3_e4m3_16"
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, ds41_sample);
    try mc.validateKernelSupport();
    try std.testing.expectEqual(ModelArch.deepseek41, mc.arch);
    try std.testing.expectEqual(QuantFormat.mxfp4_mxfp8, mc.quant_format);
    try std.testing.expect(mc.quant_format.isMxfp());
    try std.testing.expectEqual(@as(u32, 6144), mc.hidden_size);
    try std.testing.expectEqual(@as(u32, 50), mc.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 1536), mc.q_lora_rank);
    try std.testing.expectEqual(@as(u32, 512), mc.kv_lora_rank);
    try std.testing.expectEqual(@as(u32, 32), mc.o_groups);
    try std.testing.expectEqual(@as(u32, 1024), mc.o_lora_rank);
    try std.testing.expectEqual(@as(u32, 64), mc.qk_rope_head_dim);
    try std.testing.expectEqual(@as(u8, 4), mc.compress_ratios_len);
    try std.testing.expectEqual(@as(u32, 16), mc.compress_ratios[2]);
    try std.testing.expectEqual(@as(i32, 0), mc.kv_source_layer_ids[2]);
    try std.testing.expectEqual(@as(i32, 1), mc.candidate_source_layer_id);
    try std.testing.expectEqual(@as(u64, (@as(u64, 1) << 1) | (@as(u64, 1) << 14)), mc.engram_layer_mask);
    try std.testing.expectEqual(@as(u32, 1_000_000), mc.engram_num_embeddings);
    try std.testing.expectEqual(KvLatentFormat.e4m3_ue8m0_32, mc.kv_latent_format);
    try std.testing.expectEqual(KvLatentFormat.e4m3_e4m3_16, mc.index_key_format);
}

test "parseConfigJson supports Mistral-5-Nano HI2 v6.2 config.json and raw MXFP4 params.json" {
    const hi2_cfg =
        \\{
        \\  "architectures": ["Mistral5ForCausalLM"],
        \\  "model_type": "mistral5_nano",
        \\  "vocab_size": 262144,
        \\  "hidden_size": 3072,
        \\  "intermediate_size": 12288,
        \\  "num_hidden_layers": 72,
        \\  "num_populated_layers": 44,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 1,
        \\  "head_dim": 256,
        \\  "rms_norm_eps": 0.00001,
        \\  "mistral5_params": {
        \\    "dim": 3072,
        \\    "hidden_dim": 12288,
        \\    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\    "squared_relu_tanh_clamp_scale": 16,
        \\    "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\    "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 0.000001},
        \\    "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "expert_latent_dim": 768},
        \\    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
        \\  },
        \\  "quantization_config": {"quant_method": "hi2", "format_version": "6.2", "outer_svh": true, "rot_in": 128, "rot_out": 1}
        \\}
    ;
    const mc_hi2 = try parseConfigJson(std.testing.allocator, hi2_cfg);
    try mc_hi2.validateKernelSupport();
    try std.testing.expectEqual(ModelArch.mistral5, mc_hi2.arch);
    try std.testing.expectEqual(ChatTemplateKind.mistral5, mc_hi2.chat_template);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc_hi2.quant_format);
    try std.testing.expectEqual(@as(u32, 44), mc_hi2.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 12288), mc_hi2.d_rel);
    try std.testing.expectEqual(@as(u32, 4096), mc_hi2.intermediate_size);
    try std.testing.expectEqual(@as(u32, 768), mc_hi2.moe_latent_dim);
    try std.testing.expectEqual(@as(u32, 3), mc_hi2.wide_residual_streams);
    try std.testing.expectEqual(@as(u32, 3), mc_hi2.mtp_depth);

    const raw_params =
        \\{
        \\  "dim": 3072,
        \\  "n_layers": 72,
        \\  "head_dim": 256,
        \\  "hidden_dim": 12288,
        \\  "n_heads": 16,
        \\  "n_kv_heads": 1,
        \\  "vocab_size": 262144,
        \\  "hybrid_layer_pattern": "M-M-M*E",
        \\  "squared_relu_tanh_clamp_scale": 16.0,
        \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "expert_latent_dim": 768, "experts_fake_quant": "mxfp4"},
        \\  "mtp": {"n_layers": 1, "depth": 3},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
        \\}
    ;
    const mc_mx = try parseConfigJson(std.testing.allocator, raw_params);
    try mc_mx.validateKernelSupport();
    try std.testing.expectEqual(ModelArch.mistral5, mc_mx.arch);
    try std.testing.expectEqual(QuantFormat.mxfp4, mc_mx.quant_format);
    try std.testing.expectEqual(@as(u32, 6), mc_mx.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 3), mc_mx.mtp_depth);
}

test "parseConfigJson extracts DeepSeek-V4.1-Flash HI2 v6.2 checkpoint schema" {
    const dsv41_hi2 =
        \\{
        \\  "architectures": ["DeepseekV41ForCausalLM"],
        \\  "model_type": "deepseek_v41",
        \\  "vocab_size": 129280,
        \\  "hidden_size": 5120,
        \\  "moe_intermediate_size": 2304,
        \\  "num_hidden_layers": 40,
        \\  "num_attention_heads": 64,
        \\  "num_key_value_heads": 1,
        \\  "head_dim": 512,
        \\  "qk_rope_head_dim": 64,
        \\  "q_lora_rank": 1280,
        \\  "o_lora_rank": 1024,
        \\  "o_groups": 8,
        \\  "swiglu_limit": 10.0,
        \\  "rms_norm_eps": 1e-20,
        \\  "n_routed_experts": 384,
        \\  "n_shared_experts": 1,
        \\  "num_experts_per_tok": 6,
        \\  "scoring_func": "sqrtsoftplus",
        \\  "topk_method": "noaux_tc",
        \\  "norm_topk_prob": true,
        \\  "routed_scaling_factor": 1.5,
        \\  "sliding_window": 128,
        \\  "rope_theta": 10000,
        \\  "compress_rope_theta": 160000,
        \\  "rope_scaling": {
        \\    "type": "yarn",
        \\    "factor": 16.0,
        \\    "beta_fast": 32.0,
        \\    "beta_slow": 1.0,
        \\    "original_max_position_embeddings": 65536
        \\  },
        \\  "compress_ratios": [0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],
        \\  "kv_source_layer_ids": [2, 8, 14, 20],
        \\  "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        \\  "candidate_source_layer_id": 20,
        \\  "candidate_topk_blocks": 2048,
        \\  "candidate_block_size": 8,
        \\  "index_n_heads": 32,
        \\  "index_head_dim": 128,
        \\  "index_topk": 512,
        \\  "hc_mult": 4,
        \\  "hc_sinkhorn_iters": 20,
        \\  "hc_eps": 1e-6,
        \\  "engram_layer_ids": [1, 14],
        \\  "engram_num_embeddings": [500000, 500000],
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "6.2",
        \\    "rot_in": 128,
        \\    "rot_out": 1,
        \\    "outer_svh": true
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, dsv41_hi2);
    try mc.validateKernelSupport();
    try std.testing.expectEqual(ModelArch.deepseek41, mc.arch);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 5120), mc.hidden_size);
    try std.testing.expectEqual(@as(u32, 40), mc.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 384), mc.n_routed_experts);
    try std.testing.expectEqual(@as(u32, 8), mc.o_groups);
    try std.testing.expectEqual(@as(u32, 1024), mc.o_lora_rank);
    try std.testing.expectEqual(@as(u8, 43), mc.compress_ratios_len);
    try std.testing.expectEqual(@as(u32, 2), mc.compress_ratios[2]);
    try std.testing.expectEqual(@as(u32, 1), mc.compress_ratios[20]);
    try std.testing.expectEqual(@as(u8, 4), mc.kv_source_layer_ids_len);
    try std.testing.expectEqual(@as(u8, 8), mc.index_source_layer_ids_len);
    try std.testing.expectEqual(@as(i32, 20), mc.candidate_source_layer_id);
    try std.testing.expectEqual(@as(u32, 512), mc.indexer_budget);
    try std.testing.expectEqual(@as(u32, 500_000), mc.engram_num_embeddings);
    try std.testing.expectEqual(@as(u64, 500_000), mc.engram_num_embeddings_per_layer[1]);
    try std.testing.expectEqual(@as(f32, 16.0), mc.rope_compress_factor);
    try std.testing.expectEqual(@as(u32, 65536), mc.rope_compress_orig_max_pos);

    const no_hd =
        \\{"architectures":["DeepseekV41ForCausalLM"],"hidden_size":5120,"num_hidden_layers":40,
        \\ "num_attention_heads":64,"qk_nope_head_dim":448,"qk_rope_head_dim":64}
    ;
    const mc_no_hd = try parseConfigJson(std.testing.allocator, no_hd);
    try std.testing.expectEqual(@as(u32, 512), mc_no_hd.head_dim);
    try std.testing.expectEqual(@as(u32, 4), mc.engram_max_ngram_size);
    try std.testing.expectEqual(@as(u32, 8), mc.engram_n_heads);
    try std.testing.expectEqual(@as(u32, 256), mc.engram_head_dim);
    try std.testing.expectEqual(@as(u32, 16_000_000), mc.engram_vocab_size);
    try std.testing.expectEqual(@as(u32, 2), mc.engram_pad_token_id);

    const too_many_engrams =
        \\{"architectures":["DeepseekV41ForCausalLM"],"hidden_size":5120,"num_hidden_layers":40,
        \\ "num_attention_heads":64,"engram_layer_ids":[0,1,2,3,4,5,6,7,8]}
    ;
    try std.testing.expectError(error.UnsupportedModelDimensions, parseConfigJson(std.testing.allocator, too_many_engrams));
    try std.testing.expectEqual(@as(u32, 0), mc.mtp_intermediate_size);

    const ds41_mtp_inter =
        \\{"architectures":["DeepseekV41ForCausalLM"],"hidden_size":5120,"num_hidden_layers":40,
        \\ "num_attention_heads":64,"moe_intermediate_size":2304,"mtp_config":{"intermediate_size":1024}}
    ;
    const mc_mtp_inter = try parseConfigJson(std.testing.allocator, ds41_mtp_inter);
    try std.testing.expectEqual(@as(u32, 2304), mc_mtp_inter.intermediate_size);
    try std.testing.expectEqual(@as(u32, 1024), mc_mtp_inter.mtp_intermediate_size);
}

test "parseConfigJson requires ModernBertForTokenClassification and rejects base ModernBertModel" {
    const tok_cls_json =
        \\{"architectures":["ModernBertForTokenClassification"],"model_type":"modernbert","hidden_size":384,"num_hidden_layers":22,"num_attention_heads":6}
    ;
    const mc = try parseConfigJson(std.testing.allocator, tok_cls_json);
    try std.testing.expectEqual(ModelArch.modernbert, mc.arch);

    const base_json =
        \\{"architectures":["ModernBertModel"],"model_type":"modernbert","hidden_size":384,"num_hidden_layers":22,"num_attention_heads":6}
    ;
    try std.testing.expectError(error.UnsupportedModelArchitecture, parseConfigJson(std.testing.allocator, base_json));

    const bare_json =
        \\{"model_type":"modernbert","hidden_size":384,"num_hidden_layers":22,"num_attention_heads":6}
    ;
    try std.testing.expectError(error.UnsupportedModelArchitecture, parseConfigJson(std.testing.allocator, bare_json));
}
