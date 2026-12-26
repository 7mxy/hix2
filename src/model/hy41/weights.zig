//! Hy4.1-Flash-INT4 + DFly2.1 `TP=4`/`EP=4` sharding plan, VRAM budget estimator,
//! tensor-name mapper, and zero-repack safetensors weight holder.
//!
//! Strictly enforces:
//!   - Engram 4x BF16 tables (`~126.72 GB`) live on NVMe disk (`0 GiB` VRAM).
//!   - ViT (`vit.*`) skipped for text-only serving.
//!   - Routed MoE INT4 experts (`41 x 512`) sharded under `EP=4` (`128` experts/rank).
//!   - Attention/dense/shared/embed/`lm_head`/`DFly2.1` sharded under `TP=4`.
//!   - Preserves `F32` for `key_compressor`, `e_score_correction_bias`, `hc_*`, `learnable_sink_param`.

const std = @import("std");
const hy_cfg = @import("config.zig");
const hy_loader = @import("loader.zig");
const hy_engram = @import("engram_disk.zig");

pub const TpEpShardPlan = struct {
    tp_world: u32,
    tp_rank: u32,
    ep_world: u32,
    ep_rank: u32,

    local_sparse_heads: u32,
    local_swa_heads: u32,
    local_expert_start: u32,
    local_expert_count: u32,
    local_vocab_start: u32,
    local_vocab_count: u32,
    local_dense_inter: u32,
    local_shared_inter: u32,
    local_dfly_inter: u32,
    local_dfly_heads: u32,

    pub fn init(cfg: *const hy_cfg.Hy41Config, tp_world: u32, tp_rank: u32, ep_world: u32, ep_rank: u32) !TpEpShardPlan {
        if (tp_world == 0 or ep_world == 0) return error.InvalidParallelWorld;
        if (tp_rank >= tp_world or ep_rank >= ep_world) return error.InvalidParallelRank;
        if (cfg.sparse_num_heads % tp_world != 0) return error.HeadsNotDivisibleByTp;
        if (cfg.swa_num_heads % tp_world != 0) return error.SwaHeadsNotDivisibleByTp;
        if (cfg.n_routed_experts % ep_world != 0) return error.ExpertsNotDivisibleByEp;
        if (cfg.dense_intermediate_size % tp_world != 0) return error.DenseInterNotDivisibleByTp;
        if (cfg.moe_intermediate_size % tp_world != 0) return error.SharedInterNotDivisibleByTp;
        if (cfg.dfly.intermediate_size % tp_world != 0) return error.DflyInterNotDivisibleByTp;

        const base_v = cfg.vocab_size / tp_world;
        const rem_v = cfg.vocab_size % tp_world;
        const v_start = tp_rank * base_v + @min(tp_rank, rem_v);
        const v_count = base_v + @as(u32, if (tp_rank < rem_v) 1 else 0);
        if (tp_world > 1 and cfg.dfly.has_own_lm_head and cfg.fp8_block_m > 0) {
            if (v_start % cfg.fp8_block_m != 0 or v_count % cfg.fp8_block_m != 0) {
                return error.VocabShardNotFp8BlockAligned;
            }
        }
        const exp_per_rank = cfg.n_routed_experts / ep_world;

        return .{
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .ep_world = ep_world,
            .ep_rank = ep_rank,
            .local_sparse_heads = cfg.sparse_num_heads / tp_world,
            .local_swa_heads = cfg.swa_num_heads / tp_world,
            .local_expert_start = ep_rank * exp_per_rank,
            .local_expert_count = exp_per_rank,
            .local_vocab_start = v_start,
            .local_vocab_count = v_count,
            .local_dense_inter = cfg.dense_intermediate_size / tp_world,
            .local_shared_inter = cfg.moe_intermediate_size / tp_world,
            .local_dfly_inter = cfg.dfly.intermediate_size / tp_world,
            .local_dfly_heads = cfg.sparse_num_heads / tp_world,
        };
    }

    pub fn ownsExpert(self: *const TpEpShardPlan, expert_global: u32) bool {
        return expert_global >= self.local_expert_start and
            expert_global < self.local_expert_start + self.local_expert_count;
    }

    pub fn isEngramGatherRank(self: *const TpEpShardPlan) bool {
        return self.tp_rank == 0;
    }
};

pub const VramBudget = struct {
    routed_moe_bytes: u64,
    tp_sharded_attn_dense_bytes: u64,
    replicated_bytes: u64,
    embed_lm_head_bytes: u64,
    dfly21_bytes: u64,
    engram_vram_bytes: u64, // Always 0!
    vit_vram_bytes: u64, // Always 0 for text-only!
    kv_cache_bytes: u64,
    total_resident_bytes: u64,
    total_with_kv_bytes: u64,
    headroom_bytes: i64,

    pub fn fitsInDevice(self: VramBudget, device_vram_bytes: u64) bool {
        return self.total_with_kv_bytes <= device_vram_bytes;
    }
};

/// Compute exact per-rank resident VRAM + KV budget under `(tp_world, ep_world)`.
pub fn estimateRankVramBudget(
    cfg: *const hy_cfg.Hy41Config,
    plan: *const TpEpShardPlan,
    device_vram_bytes: u64,
    max_seq_len: u64,
    max_active_seqs: u64,
    kv_elem_bytes: u64,
    idx_elem_bytes: u64,
    dfly_enabled: bool,
) VramBudget {
    const H: u64 = cfg.hidden_size;
    const V: u64 = cfg.vocab_size;
    const sparse_n: u64 = cfg.sparseLayerCount();
    const swa_n: u64 = if (cfg.num_hidden_layers > sparse_n) cfg.num_hidden_layers - sparse_n else 0;
    const moe_n: u64 = if (cfg.num_hidden_layers > cfg.first_k_dense_replace) cfg.num_hidden_layers - cfg.first_k_dense_replace else 0;
    const tp: u64 = plan.tp_world;

    // 1. Routed MoE INT4 experts (EP-sharded: 128/512 experts per rank at EP=4).
    const exp_rows: u64 = @as(u64, cfg.moe_intermediate_size) * 2 + cfg.routed_expert_hidden_size;
    const one_exp_bytes =
        hy_loader.int4PackedBytes(exp_rows, cfg.routed_expert_hidden_size) +
        hy_loader.int4ScaleBytes(exp_rows, cfg.routed_expert_hidden_size, cfg.moe_int4_group_size);
    const routed_moe_bytes = moe_n * @as(u64, plan.local_expert_count) * one_exp_bytes;

    // 2. TP-sharded attn (q_b, kv_b, linear_gate, o_proj) + dense L0 MLP + shared experts.
    const sp_h: u64 = cfg.sparse_num_heads;
    const sw_h: u64 = cfg.swa_num_heads;
    const qk_d: u64 = cfg.qkHeadDim();
    const v_d: u64 = cfg.v_head_dim;
    const l0_bf16 = (sp_h * qk_d * cfg.q_lora_rank + H * sp_h * v_d + sp_h * v_d * H +
        cfg.kv_lora_rank * sp_h * (cfg.qk_nope_head_dim + v_d) +
        3 * H * cfg.dense_intermediate_size) * 2;
    const sp_rest_n: u64 = if (sparse_n > 0) sparse_n - 1 else 0;
    const sp_layer_tp = (sp_h * qk_d * cfg.q_lora_rank + H * sp_h * v_d + sp_h * v_d * H) +
        hy_loader.fp8BlockScaleBytes(sp_h * qk_d, cfg.q_lora_rank, 128, 128) +
        hy_loader.fp8BlockScaleBytes(sp_h * v_d, H, 128, 128) +
        hy_loader.fp8BlockScaleBytes(H, sp_h * v_d, 128, 128) +
        cfg.kv_lora_rank * sp_h * (cfg.qk_nope_head_dim + v_d) * 2;
    const sw_layer_tp = (sw_h * qk_d * cfg.q_lora_rank + H * sw_h * v_d + sw_h * v_d * H) +
        hy_loader.fp8BlockScaleBytes(sw_h * qk_d, cfg.q_lora_rank, 128, 128) +
        hy_loader.fp8BlockScaleBytes(sw_h * v_d, H, 128, 128) +
        hy_loader.fp8BlockScaleBytes(H, sw_h * v_d, 128, 128) +
        cfg.kv_lora_rank * sw_h * (cfg.qk_nope_head_dim + v_d) * 2;
    const shared_tp = moe_n * 3 * H * cfg.moe_intermediate_size * 2;
    const tp_sharded_attn_dense_bytes = (l0_bf16 + sp_rest_n * sp_layer_tp + swa_n * sw_layer_tp + shared_tp) / tp;

    // 3. Replicated per rank (small BF16/F32 projections, indexer, iHC, Engram dense projs).
    const qa_kva = @as(u64, cfg.num_hidden_layers) * (H * cfg.q_lora_rank + H * cfg.kvCacheDim()) * 2;
    const latent_projs = moe_n * 2 * H * cfg.routed_expert_hidden_size * 2;
    const router = moe_n * (@as(u64, cfg.n_routed_experts) * H * 2 + @as(u64, cfg.n_routed_experts) * 4);
    const idx_d: u64 = cfg.index_head_dim;
    const idx_n: u64 = cfg.index_n_heads;
    const indexer = sparse_n * ((@as(u64, cfg.q_lora_rank) * idx_n * idx_d + H * idx_d + H * idx_n) * 2 +
        (2 * idx_d * idx_d + cfg.compress_ratio * idx_d + idx_d) * 4);
    const engram_d: u64 = if (cfg.engram_max_ngram_size > 1)
        @as(u64, cfg.engram_max_ngram_size - 1) * cfg.engram_n_embed_per_ngram
    else
        0;
    const engram_projs = @as(u64, cfg.num_engram_layers) * ((cfg.hc_mult + 1) * H * engram_d * 2 +
        (cfg.hc_mult + 1) * H * 2 + (cfg.hc_mult * 2 + 1 + cfg.hc_mult) * H * 2);
    const ihc = @as(u64, cfg.num_hidden_layers) * 2 * (2 * cfg.hc_mult * cfg.hc_mult * H + 2 * cfg.hc_mult + 2) * 4 +
        (cfg.hc_mult * cfg.hc_mult * H + cfg.hc_mult + 1) * 4;
    const replicated_bytes = qa_kva + latent_projs + router + indexer + engram_projs + ihc;

    // 4. TP-sharded embed_tokens (BF16) + target lm_head (FP32 when enabled, else BF16).
    const lm_head_elem_bytes: u64 = if (cfg.enable_lm_head_fp32) 4 else 2;
    const embed_lm_head_bytes = @as(u64, plan.local_vocab_count) * H * (2 + lm_head_elem_bytes);

    // 5. DFly2.1 (5 layers FP8/BF16 + block scales + FP8 private lm_head + INT4 logit_correction).
    var dfly21_bytes: u64 = 0;
    if (dfly_enabled) {
        const dl: u64 = cfg.dfly.num_hidden_layers;
        const di: u64 = cfg.dfly.intermediate_size;
        const dfly_layer_scales =
            hy_loader.fp8BlockScaleBytes(sp_h * qk_d, cfg.q_lora_rank, cfg.fp8_block_m, cfg.fp8_block_k) +
            hy_loader.fp8BlockScaleBytes(sp_h * v_d, H, cfg.fp8_block_m, cfg.fp8_block_k) +
            hy_loader.fp8BlockScaleBytes(H, sp_h * v_d, cfg.fp8_block_m, cfg.fp8_block_k) +
            2 * hy_loader.fp8BlockScaleBytes(di, H, cfg.fp8_block_m, cfg.fp8_block_k) +
            hy_loader.fp8BlockScaleBytes(H, di, cfg.fp8_block_m, cfg.fp8_block_k);
        const dfly_tp = dl * ((sp_h * qk_d * cfg.q_lora_rank + H * sp_h * v_d + sp_h * v_d * H) +
            cfg.kv_lora_rank * sp_h * (cfg.qk_nope_head_dim + v_d) * 2 + 3 * H * di + dfly_layer_scales) +
            V * H + hy_loader.fp8BlockScaleBytes(V, H, 128, 128) +
            hy_loader.int4PackedBytes(V, cfg.dfly.logit_correction_rank) +
            hy_loader.int4ScaleBytes(V, cfg.dfly.logit_correction_rank, 128);
        const dfly_rep = dl * (H * cfg.q_lora_rank + H * cfg.kvCacheDim()) * 2 +
            hy_loader.int4PackedBytes(2 * cfg.dfly.logit_correction_intermediate_size, 2 * H) +
            hy_loader.int4ScaleBytes(2 * cfg.dfly.logit_correction_intermediate_size, 2 * H, 128) +
            hy_loader.int4PackedBytes(cfg.dfly.logit_correction_rank, cfg.dfly.logit_correction_intermediate_size) +
            hy_loader.int4ScaleBytes(cfg.dfly.logit_correction_rank, cfg.dfly.logit_correction_intermediate_size, 128) +
            (2 * H * H + 5 * H + (H + cfg.dfly.logit_correction_rank)) * 2;
        dfly21_bytes = dfly_tp / tp + dfly_rep;
    }

    // 6. KV cache (replicated MLA latent shared across all heads; DFly2.1 = 0 extra!).
    //    INT8 KV stores one 2-byte FP16 scale per cached row (sparse + SWA ring).
    const kv_scale_per_row: u64 = if (kv_elem_bytes == 1) 2 else 0;
    const kv_scale_bytes = max_active_seqs * (sparse_n * max_seq_len + swa_n * cfg.sliding_window) * kv_scale_per_row;
    const kv_cache_bytes = max_active_seqs * (max_seq_len * cfg.kvBytesPerToken(kv_elem_bytes, idx_elem_bytes) +
        cfg.swaRingBytes(kv_elem_bytes)) + kv_scale_bytes;

    const total_resident = routed_moe_bytes + tp_sharded_attn_dense_bytes + replicated_bytes + embed_lm_head_bytes + dfly21_bytes;
    const total_with_kv = total_resident + kv_cache_bytes;
    const headroom: i64 = @as(i64, @intCast(device_vram_bytes)) - @as(i64, @intCast(total_with_kv));

    return .{
        .routed_moe_bytes = routed_moe_bytes,
        .tp_sharded_attn_dense_bytes = tp_sharded_attn_dense_bytes,
        .replicated_bytes = replicated_bytes,
        .embed_lm_head_bytes = embed_lm_head_bytes,
        .dfly21_bytes = dfly21_bytes,
        .engram_vram_bytes = 0,
        .vit_vram_bytes = 0,
        .kv_cache_bytes = kv_cache_bytes,
        .total_resident_bytes = total_resident,
        .total_with_kv_bytes = total_with_kv,
        .headroom_bytes = headroom,
    };
}

/// Exact verified checkpoint tensor names matching `tencent/Hy4.1-flash-INT4`.
pub const TensorNames = struct {
    pub const embed_tokens = "model.embed_tokens.weight";
    pub const lm_head = "lm_head.weight";
    pub const final_norm = "model.norm.weight";
    pub const hc_head_fn = "model.hc_head.hc_head_fn";
    pub const hc_head_base = "model.hc_head.hc_head_base";
    pub const hc_head_scale = "model.hc_head.hc_head_scale";
    pub const dfly_lm_head = "model.dfly_layers.lm_head.weight";
    pub const dfly_lm_head_scale = "model.dfly_layers.lm_head.weight_scale";
    pub const dfly_final_norm = "model.dfly_layers.final_norm.weight";
    pub const dfly_conf_w = "model.dfly_layers.confidence_head.proj.weight";
    pub const dfly_conf_b = "model.dfly_layers.confidence_head.proj.bias";
    pub const dfly_lc_slot_scale = "model.dfly_layers.logit_correction.slot_scale";
    pub const dfly_mtp_eh_proj = "model.dfly_layers.mtp_fusion.eh_proj.weight";
    pub const dfly_mtp_enorm = "model.dfly_layers.mtp_fusion.enorm.weight";
    pub const dfly_mtp_hnorm = "model.dfly_layers.mtp_fusion.hnorm.weight";
    pub const dfly_mtp_gate0 = "model.dfly_layers.mtp_fusion.gate";
    pub const dfly_mtp_gate1 = "model.dfly_layers.mtp_fusion.gate1";
    pub const dfly_mtp_gate2 = "model.dfly_layers.mtp_fusion.gate2";

    pub fn layerKey(buf: []u8, layer_idx: usize, suffix: []const u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ layer_idx, suffix });
    }

    pub fn dflyLayerKey(buf: []u8, layer_idx: usize, suffix: []const u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "model.dfly_layers.{d}.{s}", .{ layer_idx, suffix });
    }
};

/// Returns true for tensors that must stay strictly off VRAM (ViT + Engram tables).
pub fn isExcludedFromVram(tensor_name: []const u8) bool {
    if (std.mem.startsWith(u8, tensor_name, "vit.")) return true;
    if (std.mem.startsWith(u8, tensor_name, "visual.")) return true;
    if (std.mem.endsWith(u8, tensor_name, ".engram_layer.multi_head_embedding.embedding.weight")) return true;
    if (std.mem.endsWith(u8, tensor_name, ".engram_layer.lookup_table")) return true;
    return false;
}

/// Device VA table for one backbone layer (populated during GPU load in PR C / serve).
pub const Hy41LayerVAs = struct {
    // iHC (F32)
    hc_attn_fn: u64 = 0,
    hc_attn_base: u64 = 0,
    hc_attn_scale: u64 = 0,
    hc_mlp_fn: u64 = 0,
    hc_mlp_base: u64 = 0,
    hc_mlp_scale: u64 = 0,
    // Norms (BF16)
    input_ln: u64 = 0,
    post_proj_norm: u64 = 0,
    post_attn_ln: u64 = 0,
    post_mlp_norm: u64 = 0, // post_fc2_norm (L0) or combine_output_norm (L1..41)
    q_a_ln: u64 = 0,
    kv_a_ln: u64 = 0,
    // MLA attention
    q_a_proj: u64 = 0,
    q_b_proj: u64 = 0,
    q_b_scale: u64 = 0,
    kv_a_proj: u64 = 0,
    kv_b_proj: u64 = 0,
    linear_gate: u64 = 0,
    linear_gate_scale: u64 = 0,
    o_proj: u64 = 0,
    o_proj_scale: u64 = 0,
    learnable_sink_f32: u64 = 0,
    // Compressed Indexer (12 sparse layers only)
    idx_q_proj: u64 = 0,
    idx_tk_proj: u64 = 0,
    idx_tk_norm: u64 = 0,
    idx_val_proj_f32: u64 = 0,
    idx_gate_proj_f32: u64 = 0,
    idx_ape_f32: u64 = 0,
    idx_key_norm_f32: u64 = 0,
    idx_head_w_proj: u64 = 0,
    // Dense MLP (L0) OR LatentMoE (L1..41)
    mlp_gate_up_packed: u64 = 0,
    mlp_gate_up_scale: u64 = 0,
    mlp_down_packed: u64 = 0,
    mlp_down_scale: u64 = 0,
    dense_gate: u64 = 0,
    dense_up: u64 = 0,
    dense_down: u64 = 0,
    routed_down_proj: u64 = 0,
    routed_up_proj: u64 = 0,
    router_w: u64 = 0,
    router_bias_f32: u64 = 0,
    shared_gate: u64 = 0,
    shared_up: u64 = 0,
    shared_down: u64 = 0,
};

pub const Hy41Weights = struct {
    allocator: std.mem.Allocator,
    config: hy_cfg.Hy41Config,
    plan: TpEpShardPlan,
    embed_tokens_va: u64 = 0,
    lm_head_va: u64 = 0,
    final_norm_va: u64 = 0,
    hc_head_fn_va: u64 = 0,
    hc_head_base_va: u64 = 0,
    hc_head_scale_va: u64 = 0,
    layers: []Hy41LayerVAs,
    engram_tables: [hy_cfg.MAX_ENGRAM_LAYERS]?hy_engram.DiskEngramTable = @splat(null),
    num_engram_tables: u32 = 0,
    engram_hasher: ?hy_engram.EngramHasher = null,

    pub fn initSkeleton(
        allocator: std.mem.Allocator,
        cfg: hy_cfg.Hy41Config,
        plan: TpEpShardPlan,
    ) !Hy41Weights {
        const layers = try allocator.alloc(Hy41LayerVAs, cfg.num_hidden_layers);
        @memset(layers, .{});
        return .{
            .allocator = allocator,
            .config = cfg,
            .plan = plan,
            .layers = layers,
        };
    }

    pub fn deinit(self: *Hy41Weights) void {
        if (self.engram_hasher) |*h| {
            h.deinit();
            self.engram_hasher = null;
        }
        for (&self.engram_tables) |*slot| {
            if (slot.*) |*t| {
                t.deinit();
                slot.* = null;
            }
        }
        self.allocator.free(self.layers);
    }

    /// Open the 4 Engram shards strictly as disk-only `pread` + bounded LRU descriptors.
    /// Called only on rank 0 when `plan.isEngramGatherRank()` is true (saves 4x NVMe IOPS!).
    pub fn attachDiskEngramTables(
        self: *Hy41Weights,
        manifest: *const hy_loader.Hy41Manifest,
        cache_rows_per_layer: usize,
    ) !void {
        if (!self.plan.isEngramGatherRank()) return;
        for (0..manifest.num_engram_shards) |i| {
            const desc = manifest.engram_shards[i] orelse continue;
            if (self.engram_tables[i]) |*existing| {
                existing.deinit();
                self.engram_tables[i] = null;
            }
            self.engram_tables[i] = try hy_engram.DiskEngramTable.init(
                self.allocator,
                desc.shard_path,
                desc.data_offset,
                desc.total_rows,
                @intCast(desc.row_bytes),
                cache_rows_per_layer,
            );
        }
        var count: u32 = 0;
        for (&self.engram_tables) |*slot| {
            if (slot.* != null) count += 1;
        }
        self.num_engram_tables = count;
    }
};
