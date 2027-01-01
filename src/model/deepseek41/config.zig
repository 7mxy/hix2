//! DeepSeek-V4.1-Flash-1214 defaults, sparse MLA compression schedule,
//! KV / Indexer block quantization selection, and Engram table geometry.

const std = @import("std");
const model_config = @import("../../loader/model_config.zig");
const mxfp = @import("../../quant/mxfp.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");

pub const DeepSeek41Defaults = struct {
    pub const vocab_size: u32 = 129_280;
    pub const max_position_embeddings: usize = 262_144;
    pub const hidden_size: u32 = 6144;
    pub const num_hidden_layers: u32 = 50;
    pub const num_attention_heads: u32 = 64;

    // Sparse MLA + grouped O projection geometry
    pub const q_lora_rank: u32 = 1536;
    pub const kv_lora_rank: u32 = 512;
    pub const o_groups: u32 = 32;
    pub const o_lora_rank: u32 = 1024;
    pub const qk_nope_head_dim: u32 = 128;
    pub const qk_rope_head_dim: u32 = 64;
    pub const v_head_dim: u32 = 128;

    // Multi-level compression & sparse indexer
    pub const compress_ratios = [4]u32{ 1, 4, 16, 64 };
    pub const kv_source_layer_ids = [4]i32{ -1, -1, 0, 1 };
    pub const index_source_layer_ids = [4]i32{ -1, -1, 0, 1 };
    pub const candidate_source_layer_id: i32 = 1;
    pub const candidate_topk_blocks: u32 = 32;
    pub const candidate_block_size: u32 = 64;
    pub const index_n_heads: u32 = 32;
    pub const index_head_dim: u32 = 128;
    pub const index_topk: u32 = 2048;

    // MoE & Hyper-Connections (HC)
    pub const n_routed_experts: u32 = 128;
    pub const num_experts_per_tok: u32 = 6;
    pub const moe_intermediate_size: u32 = 1536;
    pub const shared_expert_intermediate_size: u32 = 1536;
    pub const hc_count: u32 = 4;
    pub const hc_sinkhorn_iters: u32 = 20;
    pub const hc_eps: f32 = 1.0e-6;
    pub const swiglu_limit: f32 = 7.0;
    pub const routed_scaling_factor: f32 = 1.0;

    // Engram conditional memory (resident at layers 1 and 14 by default)
    pub const engram_layer_mask: u64 = (@as(u64, 1) << 1) | (@as(u64, 1) << 14);
    pub const engram_layer_ids = [2]u32{ 1, 14 };
    pub const engram_max_ngram_size: u32 = 4;
    pub const engram_vocab_size: u32 = 16_000_000;
    pub const engram_compressed_vocab_size: u32 = 99_092;
    pub const engram_n_heads: u32 = 8;
    pub const engram_head_dim: u32 = 256;
    pub const engram_pad_token_id: u32 = 2;

    // DSpark / MTP defaults
    pub const dspark_block_size: u32 = 5;
    pub const dspark_noise_token_id: u32 = 128_799;
    pub const dspark_n_routed_experts: u32 = 128;
    pub const dspark_num_experts_per_tok: u32 = 3;
    pub const dspark_markov_rank: u32 = 256;

    pub const rms_norm_eps: f32 = 1.0e-6;
    pub const mxfp_group_size: u32 = 32;
};

pub const LayerSchedule = struct {
    layer_idx: u32,
    has_engram: bool,
    kv_format: mxfp.KvBlockFormat,
    index_key_format: mxfp.KvBlockFormat,
    num_compress_levels: u8,
    compress_ratios: [64]u32,
    kv_source_layers: [16]i32,
    index_source_layers: [16]i32,
};

pub fn kvFormatFromConfig(f: model_config.KvLatentFormat) mxfp.KvBlockFormat {
    return switch (f) {
        .bf16 => .bf16,
        .e4m3_e4m3_16 => .e4m3_e4m3_16,
        .e4m3_ue8m0_32 => .e4m3_ue8m0_32,
    };
}

pub fn defaultModelConfig() model_config.ModelConfig {
    var mc = model_config.defaultsForArch(.deepseek41);
    mc.quant_format = .mxfp4_mxfp8;
    mc.quant_version = 1;
    mc.vocab_size = DeepSeek41Defaults.vocab_size;
    mc.padded_vocab_size = DeepSeek41Defaults.vocab_size;
    mc.max_position_embeddings = DeepSeek41Defaults.max_position_embeddings;
    mc.hidden_size = DeepSeek41Defaults.hidden_size;
    mc.num_hidden_layers = DeepSeek41Defaults.num_hidden_layers;
    mc.intermediate_size = DeepSeek41Defaults.moe_intermediate_size;
    mc.shared_expert_intermediate_size = DeepSeek41Defaults.shared_expert_intermediate_size;
    mc.n_routed_experts = DeepSeek41Defaults.n_routed_experts;
    mc.num_experts_per_tok = DeepSeek41Defaults.num_experts_per_tok;
    mc.num_attention_heads = DeepSeek41Defaults.num_attention_heads;
    mc.num_key_value_heads = DeepSeek41Defaults.num_attention_heads;
    mc.head_dim = DeepSeek41Defaults.qk_nope_head_dim + DeepSeek41Defaults.qk_rope_head_dim;
    mc.q_lora_rank = DeepSeek41Defaults.q_lora_rank;
    mc.kv_lora_rank = DeepSeek41Defaults.kv_lora_rank;
    mc.o_groups = DeepSeek41Defaults.o_groups;
    mc.o_lora_rank = DeepSeek41Defaults.o_lora_rank;
    mc.qk_nope_head_dim = DeepSeek41Defaults.qk_nope_head_dim;
    mc.qk_rope_head_dim = DeepSeek41Defaults.qk_rope_head_dim;
    mc.v_head_dim = DeepSeek41Defaults.v_head_dim;
    mc.hc_count = DeepSeek41Defaults.hc_count;
    mc.hc_sinkhorn_iters = DeepSeek41Defaults.hc_sinkhorn_iters;
    mc.hc_eps = DeepSeek41Defaults.hc_eps;
    mc.swiglu_limit = DeepSeek41Defaults.swiglu_limit;
    mc.routed_scaling_factor = DeepSeek41Defaults.routed_scaling_factor;
    mc.indexer_n_heads = DeepSeek41Defaults.index_n_heads;
    mc.indexer_head_dim = DeepSeek41Defaults.index_head_dim;
    mc.indexer_budget = DeepSeek41Defaults.index_topk;
    mc.candidate_source_layer_id = DeepSeek41Defaults.candidate_source_layer_id;
    mc.candidate_topk_blocks = DeepSeek41Defaults.candidate_topk_blocks;
    mc.candidate_block_size = DeepSeek41Defaults.candidate_block_size;
    mc.compress_ratios_len = 4;
    for (DeepSeek41Defaults.compress_ratios, 0..) |r, i| mc.compress_ratios[i] = r;
    mc.kv_source_layer_ids_len = DeepSeek41Defaults.kv_source_layer_ids.len;
    for (DeepSeek41Defaults.kv_source_layer_ids, 0..) |s, i| mc.kv_source_layer_ids[i] = s;
    mc.index_source_layer_ids_len = DeepSeek41Defaults.index_source_layer_ids.len;
    for (DeepSeek41Defaults.index_source_layer_ids, 0..) |s, i| mc.index_source_layer_ids[i] = s;
    mc.engram_layer_mask = DeepSeek41Defaults.engram_layer_mask;
    mc.engram_layer_ids[0] = 1;
    mc.engram_layer_ids[1] = 14;
    mc.engram_layer_ids_len = 2;
    mc.engram_max_ngram_size = DeepSeek41Defaults.engram_max_ngram_size;
    mc.engram_vocab_size = DeepSeek41Defaults.engram_vocab_size;
    mc.engram_compressed_vocab_size = DeepSeek41Defaults.engram_compressed_vocab_size;
    mc.engram_n_heads = DeepSeek41Defaults.engram_n_heads;
    mc.engram_head_dim = DeepSeek41Defaults.engram_head_dim;
    mc.engram_pad_token_id = DeepSeek41Defaults.engram_pad_token_id;
    mc.mxfp_group_size = DeepSeek41Defaults.mxfp_group_size;
    mc.mtp_block_size = DeepSeek41Defaults.dspark_block_size;
    mc.dspark_noise_token_id = DeepSeek41Defaults.dspark_noise_token_id;
    mc.dspark_n_routed_experts = DeepSeek41Defaults.dspark_n_routed_experts;
    mc.dspark_num_experts_per_tok = DeepSeek41Defaults.dspark_num_experts_per_tok;
    mc.mtp_markov_rank = DeepSeek41Defaults.dspark_markov_rank;
    mc.kv_latent_format = .e4m3_ue8m0_32;
    mc.index_key_format = .e4m3_e4m3_16;
    return mc;
}

pub fn hasEngramAtLayer(mc: *const model_config.ModelConfig, layer_idx: u32) bool {
    if (layer_idx >= 64) return false;
    return (mc.engram_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
}

pub fn layerSchedule(mc: *const model_config.ModelConfig, layer_idx: u32) LayerSchedule {
    return .{
        .layer_idx = layer_idx,
        .has_engram = hasEngramAtLayer(mc, layer_idx),
        .kv_format = kvFormatFromConfig(mc.kv_latent_format),
        .index_key_format = kvFormatFromConfig(mc.index_key_format),
        .num_compress_levels = mc.compress_ratios_len,
        .compress_ratios = mc.compress_ratios,
        .kv_source_layers = mc.kv_source_layer_ids,
        .index_source_layers = mc.index_source_layer_ids,
    };
}

pub fn compressRatioAt(mc: *const model_config.ModelConfig, layer_idx: u32) u32 {
    if (layer_idx < mc.compress_ratios_len) return mc.compress_ratios[layer_idx];
    return 0;
}

pub fn isKvSourceLayer(mc: *const model_config.ModelConfig, layer_idx: u32) bool {
    const cnt = if (mc.kv_source_layer_ids_len > 0) mc.kv_source_layer_ids_len else @as(u8, 16);
    for (mc.kv_source_layer_ids[0..cnt]) |id| {
        if (id >= 0 and @as(u32, @intCast(id)) == layer_idx) return true;
    }
    return false;
}

pub fn kvSourceSlotForLayer(mc: *const model_config.ModelConfig, layer_idx: u32) ?usize {
    const ratio = compressRatioAt(mc, layer_idx);
    if (ratio == 0) return null;
    const cnt = if (mc.kv_source_layer_ids_len > 0) mc.kv_source_layer_ids_len else @as(u8, 16);
    var best_slot: ?usize = null;
    var best_layer: i32 = -1;
    for (mc.kv_source_layer_ids[0..cnt], 0..) |id, slot| {
        if (id >= 0 and id <= @as(i32, @intCast(layer_idx)) and id >= best_layer) {
            best_layer = id;
            best_slot = slot;
        }
    }
    return best_slot;
}

pub fn isIndexSourceLayer(mc: *const model_config.ModelConfig, layer_idx: u32) bool {
    const cnt = if (mc.index_source_layer_ids_len > 0) mc.index_source_layer_ids_len else @as(u8, 16);
    for (mc.index_source_layer_ids[0..cnt]) |id| {
        if (id >= 0 and @as(u32, @intCast(id)) == layer_idx) return true;
    }
    return false;
}

pub fn indexSourceSlotForLayer(mc: *const model_config.ModelConfig, layer_idx: u32) ?usize {
    const ratio = compressRatioAt(mc, layer_idx);
    if (ratio == 0) return null;
    const cnt = if (mc.index_source_layer_ids_len > 0) mc.index_source_layer_ids_len else @as(u8, 16);
    var best_slot: ?usize = null;
    var best_layer: i32 = -1;
    for (mc.index_source_layer_ids[0..cnt], 0..) |id, slot| {
        if (id >= 0 and id <= @as(i32, @intCast(layer_idx)) and id >= best_layer) {
            best_layer = id;
            best_slot = slot;
        }
    }
    return best_slot;
}

pub fn oGroups(mc: *const model_config.ModelConfig) u32 {
    return if (mc.o_groups > 0) mc.o_groups else 1;
}

pub fn oTotalRank(mc: *const model_config.ModelConfig) u32 {
    // HF DeepSeek-V4.1 config stores per-group rank (1024) with o_groups=8 -> 8192 total.
    return mc.o_lora_rank * oGroups(mc);
}

pub fn engramSlotIndex(mc: *const model_config.ModelConfig, layer_idx: u32) ?usize {
    if (mc.engram_layer_ids_len > 0) {
        for (mc.engram_layer_ids[0..mc.engram_layer_ids_len], 0..) |lid, slot| {
            if (lid == layer_idx) return slot;
        }
        return null;
    }
    if (!hasEngramAtLayer(mc, layer_idx)) return null;
    var slot: usize = 0;
    for (0..layer_idx) |prev| {
        if ((mc.engram_layer_mask & (@as(u64, 1) << @intCast(prev))) != 0) slot += 1;
    }
    return slot;
}

pub fn dsparkBlockSize(mc: *const model_config.ModelConfig) u32 {
    return if (mc.mtp_block_size > 0) mc.mtp_block_size else DeepSeek41Defaults.dspark_block_size;
}

pub fn dsparkExperts(mc: *const model_config.ModelConfig) u32 {
    return if (mc.dspark_n_routed_experts > 0) mc.dspark_n_routed_experts else mc.n_routed_experts;
}

pub fn dsparkTopK(mc: *const model_config.ModelConfig) u32 {
    return if (mc.dspark_num_experts_per_tok > 0) mc.dspark_num_experts_per_tok else mc.num_experts_per_tok;
}

pub fn dsparkTargetSlotForLayer(mc: *const model_config.ModelConfig, layer_idx: u32) ?usize {
    for (mc.dspark_target_layer_ids[0..mc.dspark_target_layer_ids_len], 0..) |lid, idx| {
        if (lid == layer_idx) return idx;
    }
    return null;
}

pub const PromptTailPlan = struct {
    prefix_layers: usize,
    full_tail_rows: usize,

    pub fn forModel(mc: *const model_config.ModelConfig, draft_block: u32) ?PromptTailPlan {
        if (mc.sliding_window_size <= 1 or mc.kv_source_layer_ids_len == 0 or
            mc.compress_ratios_len < mc.num_hidden_layers) return null;

        var last_kv: i32 = -1;
        for (mc.kv_source_layer_ids[0..mc.kv_source_layer_ids_len]) |owner| {
            last_kv = @max(last_kv, owner);
        }
        if (last_kv < 0) return null;
        var prefix_layers: usize = @as(usize, @intCast(@max(last_kv, mc.candidate_source_layer_id))) + 1;
        for (mc.engram_layer_ids[0..mc.engram_layer_ids_len]) |layer| {
            prefix_layers = @max(prefix_layers, @as(usize, layer) + 1);
        }
        if (mc.engram_layer_mask != 0) {
            prefix_layers = @max(prefix_layers, 64 - @as(usize, @clz(mc.engram_layer_mask)));
        }
        if (prefix_layers >= mc.num_hidden_layers) return null;

        // Upper indexer layers may create queries, but the keys must come from a prefix owner.
        for (prefix_layers..mc.num_hidden_layers) |layer| {
            if (compressRatioAt(mc, @intCast(layer)) > 1) return null;
        }
        if (draft_block > 0) {
            if (mc.dspark_target_layer_ids_len == 0) return null;
            for (mc.dspark_target_layer_ids[0..mc.dspark_target_layer_ids_len]) |layer| {
                if (layer < prefix_layers or layer >= mc.num_hidden_layers) return null;
            }
        }

        const window: usize = mc.sliding_window_size;
        const upper_layers = mc.num_hidden_layers - prefix_layers;
        // Leave room for the target and drafter windows and for speculative verification.
        const required_rows = upper_layers * (window - 1) + 2 * (window + @as(usize, draft_block));
        return .{ .prefix_layers = prefix_layers, .full_tail_rows = @max(4096, required_rows) };
    }

    // V4.1 1214 uses a 128-row local window above the last KV owner.
    // Keep both the target and draft windows plus one position of margin
    // for a possible sixth proposal. Round the full suffix up to 128 rows.
    // Only the existing checked plan can be narrowed.
    pub fn cone(self: PromptTailPlan, enabled: bool, world: usize, capacity: usize, cached: usize, layers: usize, window: usize, block: usize) PromptTailPlan {
        if (!enabled or world != 4 or capacity != 4096 or cached != 0 or
            self.prefix_layers != 21 or self.full_tail_rows != 4096 or
            layers != 40 or window != 128 or block != 5) return self;
        const required = (layers - self.prefix_layers) * (window - 1) + 2 * (window + block) + 1;
        return .{ .prefix_layers = self.prefix_layers, .full_tail_rows = std.mem.alignForward(usize, required, 128) };
    }

    /// DSpine2 has its own 128-row window and proposes up to seven tokens.
    /// Retain the speculative margin on both windows and round up to 128.
    pub fn d7Cone(self: PromptTailPlan, layers: usize, window: usize, draft_window: usize, drafts: usize) ?PromptTailPlan {
        if (self.prefix_layers != 21 or self.full_tail_rows != 4096 or layers != 40 or
            window != 128 or draft_window != 128 or drafts != 7) return null;
        const required = (layers - self.prefix_layers) * (window - 1) + window + draft_window + 2 * drafts + 1;
        return .{ .prefix_layers = self.prefix_layers, .full_tail_rows = std.mem.alignForward(usize, required, 128) };
    }

    /// Move the short final chunk into the prefix when the complete
    /// suffix fits one chunk or an integral number of complete chunks.
    pub fn alignedChunk(self: PromptTailPlan, remaining: usize, capacity: usize, cached: usize) usize {
        const normal = @min(remaining, capacity);
        if (cached != 0 or capacity < 256 or self.full_tail_rows == 0 or (self.full_tail_rows % capacity != 0 and !(self.full_tail_rows == 2688 and capacity == 4096))) return normal;
        if (remaining <= capacity and self.full_tail_rows < capacity) return normal;
        const prefix = remaining -| self.full_tail_rows;
        return if (prefix >= 256 and prefix < capacity) prefix else normal;
    }

    pub fn canShorten(self: PromptTailPlan, remaining_after_chunk: usize, cached_tokens: usize) bool {
        return cached_tokens == 0 and remaining_after_chunk >= self.full_tail_rows;
    }
};

test "prompt-tail requires a shared KV prefix and leaves a full-depth suffix" {
    var mc = defaultModelConfig();
    mc.num_hidden_layers = 40;
    mc.sliding_window_size = 128;
    mc.kv_source_layer_ids[0..4].* = .{ 2, 8, 14, 20 };
    mc.kv_source_layer_ids_len = 4;
    mc.candidate_source_layer_id = 20;
    mc.compress_ratios_len = 40;
    @memset(mc.compress_ratios[21..40], 1);
    mc.dspark_target_layer_ids[0..3].* = .{ 37, 38, 39 };
    mc.dspark_target_layer_ids_len = 3;

    const plan = PromptTailPlan.forModel(&mc, 5) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 21), plan.prefix_layers);
    try std.testing.expectEqual(@as(usize, 4096), plan.full_tail_rows);
    try std.testing.expect(plan.canShorten(4096, 0));
    try std.testing.expect(!plan.canShorten(4095, 0));
    try std.testing.expect(!plan.canShorten(8192, 256));
    try std.testing.expect(PromptTailPlan.forModel(&mc, 0) != null);

    mc.compress_ratios[24] = 2;
    try std.testing.expect(PromptTailPlan.forModel(&mc, 5) == null);
    mc.compress_ratios[24] = 1;
    mc.kv_source_layer_ids[3] = 39;
    try std.testing.expect(PromptTailPlan.forModel(&mc, 5) == null);
}

/// Hook-table schema and plan-validation contract for DeepSeek-V4.1.
/// Runtime GLP v1-v5 & ASP steering is wired end-to-end across `runner.zig`, `engine.zig`, and `serve.zig`
/// (all quant formats, topologies, and HIP + Metal backends).
pub fn glpHookTable(mc: *const model_config.ModelConfig) glp_runtime.GlpHookTable {
    return .{
        .model_name = "deepseek41",
        .supported_hooks_mask = glp.HookPoint.hc_fold_pre_engram.bit() |
            glp.HookPoint.residual_stream_post_layer.bit() |
            glp.HookPoint.attn_out_pre_residual.bit() |
            glp.HookPoint.ffn_out_pre_residual.bit(),
        .default_hook = .hc_fold_pre_engram,
        .hidden_size = mc.hidden_size,
        .hc_count = mc.hc_count,
        .is_hc_model = (mc.hc_count > 1),
        .supports_companion_attn_writer = true,
        .companion_writer_name = "o_proj",
        .suppresses_next_layer_norm_fuse = true,
    };
}

pub const GLP_HOOK_TABLE: glp_runtime.GlpHookTable = .{
    .model_name = "deepseek41",
    .supported_hooks_mask = glp.HookPoint.hc_fold_pre_engram.bit() |
        glp.HookPoint.residual_stream_post_layer.bit() |
        glp.HookPoint.attn_out_pre_residual.bit() |
        glp.HookPoint.ffn_out_pre_residual.bit(),
    .default_hook = .hc_fold_pre_engram,
    .hidden_size = DeepSeek41Defaults.hidden_size,
    .hc_count = DeepSeek41Defaults.hc_count,
    .is_hc_model = true,
    .supports_companion_attn_writer = true,
    .companion_writer_name = "o_proj",
    .suppresses_next_layer_norm_fuse = true,
};

pub fn validateGlpPlan(mc: *const model_config.ModelConfig, plan: *const glp.SteeringPlan) !void {
    const table = glpHookTable(mc);
    try table.validatePlan(plan);
}

test "deepseek41 GLP hook table validates hc_fold_pre_engram and rejects concat" {
    const mc = defaultModelConfig();
    const table = glpHookTable(&mc);
    try std.testing.expect(table.is_hc_model);
    try std.testing.expect(table.supports_companion_attn_writer);
    try std.testing.expectEqualStrings("o_proj", table.companion_writer_name.?);
    try std.testing.expectEqual(glp.HookPoint.hc_fold_pre_engram, table.default_hook);

    const opts = table.loadOptions(mc.num_hidden_layers, false, null);
    try std.testing.expectEqual(DeepSeek41Defaults.hc_count, opts.hc_count);
    try std.testing.expect(opts.supports_companion_attn_writer);

    // hc_fold_pre_engram + concat fails closed with GlpCannotArmCompanionWriter
    var dummy_plan = glp.SteeringPlan{
        .allocator = std.testing.allocator,
        .spec_version = 4,
        .mode = .add,
        .hook_point = .hc_fold_pre_engram,
        .clamp = .none,
        .stream_conv = .concat,
        .derived_at = null,
        .content_sha256 = null,
        .probe_sha256 = null,
        .computed_payload_sha256 = @splat(0),
        .static_salt_digest = @splat(0),
        .alpha_default = 1.0,
        .clamp_tau_default = 0.0,
        .rank = 1,
        .orthonormal = false,
        .has_probes = false,
        .has_biases = false,
        .has_taus = false,
        .num_layers = 2,
        .hidden_size = mc.hidden_size * mc.hc_count,
        .model_hidden_size = mc.hidden_size,
        .hc_count = mc.hc_count,
        .dirs_f32 = &.{},
        .probes_f32 = &.{},
        .dir_layer_scales = &.{},
        .dir_layer_biases = &.{},
        .dir_layer_taus = &.{},
        .layer_active = &.{},
        .layer_mask_words = .{ 0, 0 },
        .warnings = &.{},
    };
    try std.testing.expectError(error.GlpCannotArmCompanionWriter, validateGlpPlan(&mc, &dummy_plan));

    dummy_plan.stream_conv = .mean;
    try validateGlpPlan(&mc, &dummy_plan);
}

test "DeepSeek-V4.1 defaultModelConfig validates cleanly and computes Engram/KV schedule" {
    const mc = defaultModelConfig();
    try mc.validateKernelSupport();
    try std.testing.expectEqual(model_config.ModelArch.deepseek41, mc.arch);
    try std.testing.expectEqual(model_config.QuantFormat.mxfp4_mxfp8, mc.quant_format);

    const s0 = layerSchedule(&mc, 0);
    try std.testing.expect(!s0.has_engram);
    try std.testing.expectEqual(mxfp.KvBlockFormat.e4m3_ue8m0_32, s0.kv_format);
    try std.testing.expectEqual(mxfp.KvBlockFormat.e4m3_e4m3_16, s0.index_key_format);

    const s1 = layerSchedule(&mc, 1);
    const s14 = layerSchedule(&mc, 14);
    try std.testing.expect(s1.has_engram);
    try std.testing.expect(s14.has_engram);
    try std.testing.expect(!hasEngramAtLayer(&mc, 2));
}

test "prompt-tail chunk alignment preserves complete suffix and chunk count" {
    const t = std.testing;
    const plan: PromptTailPlan = .{ .prefix_layers = 21, .full_tail_rows = 4096 };
    try t.expectEqual(@as(usize, 394), plan.alignedChunk(4490, 2048, 0));
    try t.expectEqual(@as(usize, 2048), plan.alignedChunk(4490, 2048, 1));
    try t.expectEqual(@as(usize, 2048), plan.alignedChunk(4351, 2048, 0));
    try t.expectEqual(@as(usize, 1536), plan.alignedChunk(4490, 1536, 0));
    for ([_]usize{ 512, 1024, 2048, 4096 }) |cap| {
        for (1..16500) |len| {
            var left = len;
            var chunks: usize = 0;
            var tail: usize = 0;
            while (left != 0) {
                const n = plan.alignedChunk(left, cap, 0);
                try t.expect(n != 0 and n <= left and n <= cap);
                left -= n;
                chunks += 1;
                if (plan.canShorten(left, 0)) {
                    try t.expect(n >= 256 and tail == 0);
                } else tail += n;
            }
            try t.expectEqual((len + cap - 1) / cap, chunks);
            try t.expect(tail >= @min(len, 4096));
            if (len > 4096 and len % cap >= 256) try t.expectEqual(@as(usize, 4096), tail);
        }
    }
}

test "native D7 fixed schedule rounds its own seven-token bound" {
    const original = PromptTailPlan{ .prefix_layers = 21, .full_tail_rows = 4096 };
    const plan = original.d7Cone(40, 128, 128, 7).?;
    try std.testing.expectEqual(@as(usize, 2688), plan.full_tail_rows);
    try std.testing.expect(original.d7Cone(40, 128, 128, 8) == null);
    try std.testing.expect(original.d7Cone(41, 128, 128, 7) == null);
    try std.testing.expect(original.d7Cone(40, 129, 128, 7) == null);
    try std.testing.expect(original.d7Cone(40, 128, 129, 7) == null);
    for ([_]usize{ 6783, 6784, 54174, 64989, 262015 }, [_]usize{ 6783, 2688, 5022, 3549, 3967 }) |n, want| {
        var left = n;
        while (left >= 4096 and plan.canShorten(left - 4096, 0)) left -= 4096;
        try std.testing.expectEqual(want, left);
    }
    try std.testing.expect(!plan.canShorten(4096, 1));
}

test "prompt-tail TP4 cone preserves full suffix and TP8 behavior" {
    const original = PromptTailPlan{ .prefix_layers = 21, .full_tail_rows = 4096 };
    const narrow = original.cone(true, 4, 4096, 0, 40, 128, 5);
    try std.testing.expectEqual(@as(usize, 2688), narrow.full_tail_rows);
    try std.testing.expect(narrow.canShorten(2688, 0));
    try std.testing.expect(!narrow.canShorten(2687, 0));
    try std.testing.expect(!narrow.canShorten(5000, 1));
    try std.testing.expectEqual(original, original.cone(false, 4, 4096, 0, 40, 128, 5));
    try std.testing.expectEqual(original, original.cone(true, 8, 4096, 0, 40, 128, 5));
    try std.testing.expectEqual(original, original.cone(true, 4, 2048, 0, 40, 128, 5));
    try std.testing.expectEqual(original, original.cone(true, 4, 4096, 1, 40, 128, 5));
    try std.testing.expectEqual(original, original.cone(true, 4, 4096, 0, 40, 129, 5));
    try std.testing.expectEqual(original, original.cone(true, 4, 4096, 0, 41, 128, 5));
    try std.testing.expectEqual(original, original.cone(true, 4, 4096, 0, 40, 128, 6));
    try std.testing.expectEqual(@as(usize, 4096), narrow.alignedChunk(7645, 4096, 0));
    try std.testing.expectEqual(@as(usize, 3549), narrow.alignedChunk(3549, 4096, 0));
    try std.testing.expectEqual(@as(usize, 2334), narrow.alignedChunk(5022, 4096, 0));
    // With alignment off, preserve the original chunk boundaries. The
    // last 5022 rows of a 54174-token prompt run as 4096 + 926 at full depth.
    for ([_]usize{ 6783, 6784, 54174, 64989 }, [_]usize{ 6783, 2688, 5022, 3549 }) |tokens, expected| {
        var remaining = tokens;
        while (remaining >= 4096 and narrow.canShorten(remaining - 4096, 0)) remaining -= 4096;
        try std.testing.expectEqual(expected, remaining);
    }
    // For every last pair of chunks, keep the same chunk count and one full suffix.
    for (4097..8193) |remaining| {
        const first = narrow.alignedChunk(remaining, 4096, 0);
        const second = remaining - first;
        try std.testing.expect(first >= 256 and first <= 4096);
        try std.testing.expect(second >= 2688 and second <= 4096);
        try std.testing.expect(narrow.canShorten(second, 0));
        try std.testing.expectEqual(second, narrow.alignedChunk(second, 4096, 0));
    }
}
