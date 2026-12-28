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
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const st = @import("../../loader/safetensors.zig");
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

    // 4. TP-sharded embed_tokens (BF16) + target lm_head (stored BF16 in tencent/Hy4.1-flash-INT4).
    const embed_lm_head_bytes = 2 * @as(u64, plan.local_vocab_count) * H * 2;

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

/// Device VAs for Engram dense projections/norms on layers 1, 11, 21, 31.
/// The 4 embedding tables (~126.72 GB BF16) stay strictly on NVMe disk (0 GiB VRAM).
pub const Hy41EngramVAs = struct {
    lookup_head_norms_bf16: u64 = 0, // contiguous [16, 96] BF16
    key_projs_w: [4]u64 = @splat(0), // each [3072, 1536] BF16
    key_projs_b: [4]u64 = @splat(0), // each [3072] BF16
    value_proj_w: u64 = 0, // [3072, 1536] BF16
    value_proj_b: u64 = 0, // [3072] BF16
    norm_key_bf16: u64 = 0, // contiguous [4, 3072] BF16
    norm_query_bf16: u64 = 0, // contiguous [4, 3072] BF16
    hc_scales_bf16: u64 = 0, // contiguous [4, 3072] BF16
    pre_gamma_bf16: u64 = 0, // [3072] BF16
};

/// Device VAs for one DFly2.1 layer (5 dense FP8 layers, NO iHC, KV-Share + Index-Share).
pub const Hy41DflyLayerVAs = struct {
    input_ln: u64 = 0,
    post_attn_ln: u64 = 0,
    post_proj_norm: u64 = 0,
    q_a_ln: u64 = 0,
    kv_a_ln: u64 = 0,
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
    mlp_gate: u64 = 0,
    mlp_gate_scale: u64 = 0,
    mlp_up: u64 = 0,
    mlp_up_scale: u64 = 0,
    mlp_down: u64 = 0,
    mlp_down_scale: u64 = 0,
};

pub const Hy41DflyVAs = struct {
    loaded: bool = false,
    layers: [hy_cfg.MAX_DFLY_LAYERS]Hy41DflyLayerVAs = @splat(.{}),
    lm_head_fp8: u64 = 0,
    lm_head_scale: u64 = 0,
    final_norm: u64 = 0,
    eh_proj: u64 = 0,
    enorm: u64 = 0,
    hnorm: u64 = 0,
    gate0: u64 = 0,
    gate1: u64 = 0,
    gate2: u64 = 0,
    lc_hidden_norm: u64 = 0,
    lc_embed_norm: u64 = 0,
    lc_gate_up_packed: u64 = 0,
    lc_gate_up_scale: u64 = 0,
    lc_down_packed: u64 = 0,
    lc_down_scale: u64 = 0,
    lc_out_packed: u64 = 0,
    lc_out_scale: u64 = 0,
    lc_slot_scale: u64 = 0,
    conf_w: u64 = 0,
    conf_b: u64 = 0,
    conf_bias_f32: f32 = 0.0,
};

/// Device VA table for one backbone layer (populated during GPU load in PR C / serve).
pub const Hy41LayerVAs = struct {
    is_fp8_attn: bool = false,
    has_indexer: bool = false,
    has_engram: bool = false,
    engram_slot: u32 = 0,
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
    engram: Hy41EngramVAs = .{},
};

const ShardReader = struct {
    allocator: std.mem.Allocator,
    manifest: *const hy_loader.Hy41Manifest,
    arena: *arena_mod.VramArena,
    device: hal.DeviceHAL,
    staging: []u8,
    cached_path: ?[]u8 = null,
    cached_file: ?std.Io.File = null,

    fn deinit(self: *ShardReader) void {
        if (self.cached_file) |f| f.close(std.Io.Threaded.global_single_threaded.io());
        if (self.cached_path) |p| self.allocator.free(p);
        self.allocator.free(self.staging);
    }

    const TensorHandle = struct {
        fd: std.posix.fd_t,
        data_off: u64,
        byte_len: usize,
        dtype: st.DType,
        shape: [8]usize,
        ndim: u8,
    };

    fn openTensor(self: *ShardReader, name: []const u8) !TensorHandle {
        var loc = (try self.manifest.dir.getTensorLocation(self.allocator, name)) orelse {
            std.debug.print("[hy41-load] missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        defer loc.deinit(self.allocator);
        const need_open = if (self.cached_path) |p| !std.mem.eql(u8, p, loc.shard_path) else true;
        if (need_open) {
            if (self.cached_file) |f| {
                f.close(std.Io.Threaded.global_single_threaded.io());
                self.cached_file = null;
            }
            if (self.cached_path) |p| {
                self.allocator.free(p);
                self.cached_path = null;
            }
            const file = try std.Io.Dir.cwd().openFile(std.Io.Threaded.global_single_threaded.io(), loc.shard_path, .{});
            errdefer file.close(std.Io.Threaded.global_single_threaded.io());
            self.cached_path = try self.allocator.dupe(u8, loc.shard_path);
            self.cached_file = file;
        }
        return .{
            .fd = self.cached_file.?.handle,
            .data_off = loc.file_offset,
            .byte_len = loc.byte_len,
            .dtype = loc.dtype,
            .shape = loc.shape,
            .ndim = loc.ndim,
        };
    }

    fn uploadStream(self: *ShardReader, fd: std.posix.fd_t, file_off: u64, nbytes: usize, alignment: usize) !u64 {
        const sl = try self.arena.alloc(nbytes, alignment);
        var done: usize = 0;
        while (done < nbytes) {
            const chunk = @min(nbytes - done, self.staging.len);
            try hy_engram.DiskEngramTable.preadExact(fd, self.staging[0..chunk], file_off + done);
            try self.device.copyH2D(self.arena.buf, sl.offset + done, self.staging[0..chunk]);
            done += chunk;
        }
        return sl.va;
    }

    fn uploadFull(self: *ShardReader, name: []const u8) !u64 {
        if (isExcludedFromVram(name)) return error.AttemptedEngramOrVitVramUpload;
        const t = try self.openTensor(name);
        return self.uploadStream(t.fd, t.data_off, t.byte_len, 256);
    }

    /// Contiguous slice along dimension 0 (used for row-sharded TP weights, head-sharded kv_b,
    /// and contiguous EP=4 MoE expert slices).
    fn uploadDim0Slice(self: *ShardReader, name: []const u8, start: u64, count: u64) !u64 {
        if (isExcludedFromVram(name)) return error.AttemptedEngramOrVitVramUpload;
        const t = try self.openTensor(name);
        const dim0: u64 = t.shape[0];
        if (start + count > dim0) return error.TensorSliceOutOfBounds;
        const row_bytes: u64 = t.byte_len / dim0;
        return self.uploadStream(t.fd, t.data_off + start * row_bytes, @intCast(count * row_bytes), 256);
    }

    /// Column-sharded 2D upload `[rows, cols] -> [rows, col_count]` starting at `col_start`.
    fn uploadColSlice2D(self: *ShardReader, name: []const u8, col_start: u64, col_count: u64) !u64 {
        if (isExcludedFromVram(name)) return error.AttemptedEngramOrVitVramUpload;
        const t = try self.openTensor(name);
        if (t.ndim != 2) return error.Expected2DTensor;
        const rows: u64 = t.shape[0];
        const cols: u64 = t.shape[1];
        if (col_start + col_count > cols) return error.TensorSliceOutOfBounds;
        const elem_bytes: u64 = t.dtype.byteSize();
        const src_stride = cols * elem_bytes;
        const dst_row_bytes: usize = @intCast(col_count * elem_bytes);
        const total_dst: usize = @intCast(rows * dst_row_bytes);
        const sl = try self.arena.alloc(total_dst, 256);
        const col_off = col_start * elem_bytes;
        var r: u64 = 0;
        while (r < rows) : (r += 1) {
            const batch_rows = @min(rows - r, @max(@as(u64, 1), self.staging.len / dst_row_bytes));
            var br: u64 = 0;
            while (br < batch_rows) : (br += 1) {
                const dst_off: usize = @intCast(br * dst_row_bytes);
                try hy_engram.DiskEngramTable.preadExact(
                    t.fd,
                    self.staging[dst_off .. dst_off + dst_row_bytes],
                    t.data_off + (r + br) * src_stride + col_off,
                );
            }
            const out_off: usize = sl.offset + @as(usize, @intCast(r * dst_row_bytes));
            try self.device.copyH2D(self.arena.buf, out_off, self.staging[0..@intCast(batch_rows * dst_row_bytes)]);
            if (batch_rows > 1) r += batch_rows - 1;
        }
        return sl.va;
    }

    /// Contiguous dim-0 slice uploaded as F32 (converting BF16->F32 when needed, e.g. DFly sinks).
    fn uploadDim0SliceAsF32(self: *ShardReader, name: []const u8, start: u64, count: u64) !u64 {
        if (isExcludedFromVram(name)) return error.AttemptedEngramOrVitVramUpload;
        const t = try self.openTensor(name);
        if (t.dtype == .f32) return self.uploadDim0Slice(name, start, count);
        if (t.dtype != .bf16) return error.ExpectedBf16OrF32Tensor;
        const dim0: u64 = t.shape[0];
        if (start + count > dim0) return error.TensorSliceOutOfBounds;
        const n_elems: usize = @intCast(count);
        const src_buf = try self.allocator.alloc(u16, n_elems);
        defer self.allocator.free(src_buf);
        const dst_buf = try self.allocator.alloc(f32, n_elems);
        defer self.allocator.free(dst_buf);
        try hy_engram.DiskEngramTable.preadExact(
            t.fd,
            std.mem.sliceAsBytes(src_buf),
            t.data_off + start * @sizeOf(u16),
        );
        for (src_buf, 0..) |b, i| {
            dst_buf[i] = @bitCast(@as(u32, b) << 16);
        }
        const sl = try self.arena.alloc(n_elems * @sizeOf(f32), 256);
        try self.device.copyH2D(self.arena.buf, sl.offset, std.mem.sliceAsBytes(dst_buf));
        return sl.va;
    }

    fn uploadConcatFull(self: *ShardReader, names: []const []const u8) !u64 {
        var total: usize = 0;
        for (names) |n| {
            const t = try self.openTensor(n);
            total += t.byte_len;
        }
        const sl = try self.arena.alloc(total, 256);
        var off: usize = 0;
        for (names) |n| {
            const t = try self.openTensor(n);
            const nb: usize = t.byte_len;
            var done: usize = 0;
            while (done < nb) {
                const chunk = @min(nb - done, self.staging.len);
                try hy_engram.DiskEngramTable.preadExact(t.fd, self.staging[0..chunk], t.data_off + done);
                try self.device.copyH2D(self.arena.buf, sl.offset + off + done, self.staging[0..chunk]);
                done += chunk;
            }
            off += nb;
        }
        return sl.va;
    }

    fn readHostI32(self: *ShardReader, name: []const u8) ![]i32 {
        const t = try self.openTensor(name);
        if (t.dtype != .i32) return error.ExpectedI32Tensor;
        const count = t.byte_len / @sizeOf(i32);
        const out = try self.allocator.alloc(i32, count);
        errdefer self.allocator.free(out);
        try hy_engram.DiskEngramTable.preadExact(t.fd, std.mem.sliceAsBytes(out), t.data_off);
        return out;
    }

    fn readHostScalarF32(self: *ShardReader, name: []const u8) !f32 {
        const t = try self.openTensor(name);
        return switch (t.dtype) {
            .f32 => blk: {
                if (t.byte_len < @sizeOf(f32)) return error.InvalidScalarTensor;
                var raw: [4]u8 = undefined;
                try hy_engram.DiskEngramTable.preadExact(t.fd, &raw, t.data_off);
                break :blk @bitCast(std.mem.readInt(u32, &raw, .little));
            },
            .bf16 => blk: {
                if (t.byte_len < @sizeOf(u16)) return error.InvalidScalarTensor;
                var raw: [2]u8 = undefined;
                try hy_engram.DiskEngramTable.preadExact(t.fd, &raw, t.data_off);
                const b = std.mem.readInt(u16, &raw, .little);
                break :blk @bitCast(@as(u32, b) << 16);
            },
            .f16 => blk: {
                if (t.byte_len < @sizeOf(u16)) return error.InvalidScalarTensor;
                var raw: [2]u8 = undefined;
                try hy_engram.DiskEngramTable.preadExact(t.fd, &raw, t.data_off);
                const h: f16 = @bitCast(std.mem.readInt(u16, &raw, .little));
                break :blk @floatCast(h);
            },
            else => error.ExpectedFloatScalarTensor,
        };
    }
};

pub const Hy41Weights = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL = null,
    arena: ?arena_mod.VramArena = null,
    uploaded_bytes: u64 = 0,
    config: hy_cfg.Hy41Config,
    plan: TpEpShardPlan,
    embed_tokens_va: u64 = 0,
    lm_head_va: u64 = 0,
    final_norm_va: u64 = 0,
    hc_head_fn_va: u64 = 0,
    hc_head_base_va: u64 = 0,
    hc_head_scale_va: u64 = 0,
    dfly: Hy41DflyVAs = .{},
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

    /// Stream real `tencent/Hy4.1-flash-INT4` weights into a single per-rank `VramArena`.
    /// Strictly keeps the 4 Engram shards (~126.72 GB) on NVMe disk (0 GiB VRAM) and skips ViT.
    pub fn loadFromManifest(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        manifest: *const hy_loader.Hy41Manifest,
        plan: TpEpShardPlan,
        load_dfly: bool,
        cache_rows_per_layer: usize,
        extra_arena_bytes: usize,
    ) !Hy41Weights {
        const cfg = manifest.config;
        const est = estimateRankVramBudget(&cfg, &plan, 32 * 1024 * 1024 * 1024, 0, 0, 2, 2, load_dfly and manifest.has_dfly21);
        // Add 256 MiB alignment slack across ~2000 tensor slices.
        const arena_bytes: usize = @intCast(est.total_resident_bytes + 256 * 1024 * 1024 + extra_arena_bytes);
        var arena = try arena_mod.VramArena.init(device, dev_idx, arena_bytes, mem_kind);
        const layers = allocator.alloc(Hy41LayerVAs, cfg.num_hidden_layers) catch |err| {
            arena.deinit(device);
            return err;
        };
        @memset(layers, .{});

        var self = Hy41Weights{
            .allocator = allocator,
            .device = device,
            .arena = arena,
            .config = cfg,
            .plan = plan,
            .layers = layers,
        };
        errdefer self.deinit();

        const staging = try allocator.alloc(u8, 16 * 1024 * 1024);
        var sr = ShardReader{
            .allocator = allocator,
            .manifest = manifest,
            .arena = &self.arena.?,
            .device = device,
            .staging = staging,
        };
        defer sr.deinit();

        const tp = plan.tp_world;
        const rank = plan.tp_rank;

        // Top-level TP-sharded embed/lm_head + replicated norm & hc_head.
        self.embed_tokens_va = try sr.uploadDim0Slice(TensorNames.embed_tokens, plan.local_vocab_start, plan.local_vocab_count);
        self.lm_head_va = try sr.uploadDim0Slice(TensorNames.lm_head, plan.local_vocab_start, plan.local_vocab_count);
        self.final_norm_va = try sr.uploadFull(TensorNames.final_norm);
        self.hc_head_fn_va = try sr.uploadFull(TensorNames.hc_head_fn);
        self.hc_head_base_va = try sr.uploadFull(TensorNames.hc_head_base);
        self.hc_head_scale_va = try sr.uploadFull(TensorNames.hc_head_scale);

        // Backbone layers 0..41.
        var kb: [160]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var lv = &self.layers[li];
            const is_sp = cfg.isSparseLayer(li);
            const n_heads = cfg.numHeads(li);
            const local_h: u64 = n_heads / tp;
            const head_start: u64 = @as(u64, rank) * local_h;
            const q_rows_per_h: u64 = cfg.qkHeadDim();
            const v_rows_per_h: u64 = cfg.v_head_dim;
            const is_fp8 = (li > 0);
            lv.is_fp8_attn = is_fp8;
            lv.has_indexer = is_sp;

            // iHC (F32)
            lv.hc_attn_fn = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "hc_attn_layer.hc_pre.hc_fn"));
            lv.hc_attn_base = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "hc_attn_layer.hc_pre.hc_base"));
            lv.hc_attn_scale = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "hc_attn_layer.hc_pre.hc_scale"));
            lv.hc_mlp_fn = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "hc_mlp_layer.hc_pre.hc_fn"));
            lv.hc_mlp_base = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "hc_mlp_layer.hc_pre.hc_base"));
            lv.hc_mlp_scale = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "hc_mlp_layer.hc_pre.hc_scale"));

            // Norms (BF16)
            lv.input_ln = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "input_layernorm.weight"));
            lv.post_proj_norm = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.post_proj_norm.weight"));
            lv.post_attn_ln = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "post_attention_layernorm.weight"));
            lv.q_a_ln = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.q_a_layernorm.weight"));
            lv.kv_a_ln = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.kv_a_layernorm.weight"));

            // MLA projections (q_a/kv_a replicated; q_b/kv_b/linear_gate row/head-sharded; o_proj col-sharded).
            lv.q_a_proj = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.q_a_proj.weight"));
            lv.kv_a_proj = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.kv_a_proj_with_mqa.weight"));
            lv.kv_b_proj = try sr.uploadDim0Slice(
                try TensorNames.layerKey(&kb, li, "self_attn.kv_b_proj.weight"),
                head_start * (cfg.qk_nope_head_dim + cfg.v_head_dim),
                local_h * (cfg.qk_nope_head_dim + cfg.v_head_dim),
            );
            lv.q_b_proj = try sr.uploadDim0Slice(
                try TensorNames.layerKey(&kb, li, "self_attn.q_b_proj.weight"),
                head_start * q_rows_per_h,
                local_h * q_rows_per_h,
            );
            lv.linear_gate = try sr.uploadDim0Slice(
                try TensorNames.layerKey(&kb, li, "self_attn.linear_gate.weight"),
                head_start * v_rows_per_h,
                local_h * v_rows_per_h,
            );
            lv.o_proj = try sr.uploadColSlice2D(
                try TensorNames.layerKey(&kb, li, "self_attn.o_proj.weight"),
                head_start * v_rows_per_h,
                local_h * v_rows_per_h,
            );
            if (is_fp8) {
                const qb_blk_h = (local_h * q_rows_per_h) / cfg.fp8_block_m;
                const qb_blk_s = (head_start * q_rows_per_h) / cfg.fp8_block_m;
                lv.q_b_scale = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "self_attn.q_b_proj.weight_scale"), qb_blk_s, qb_blk_h);
                const lg_blk_h = (local_h * v_rows_per_h) / cfg.fp8_block_m;
                const lg_blk_s = (head_start * v_rows_per_h) / cfg.fp8_block_m;
                lv.linear_gate_scale = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "self_attn.linear_gate.weight_scale"), lg_blk_s, lg_blk_h);
                lv.o_proj_scale = try sr.uploadColSlice2D(try TensorNames.layerKey(&kb, li, "self_attn.o_proj.weight_scale"), lg_blk_s, lg_blk_h);
            }
            lv.learnable_sink_f32 = try sr.uploadDim0Slice(
                try TensorNames.layerKey(&kb, li, "self_attn.learnable_sink_param"),
                head_start,
                local_h,
            );

            // Compressed Indexer (12 sparse layers, replicated).
            if (is_sp) {
                lv.idx_q_proj = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.query_projection.weight"));
                lv.idx_tk_proj = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.token_key_projection.weight"));
                lv.idx_tk_norm = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.token_key_norm.weight"));
                lv.idx_val_proj_f32 = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.key_value_projection.weight"));
                lv.idx_gate_proj_f32 = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.key_gate_projection.weight"));
                lv.idx_ape_f32 = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.intra_group_ape"));
                lv.idx_key_norm_f32 = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.key_norm.weight"));
                lv.idx_head_w_proj = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.head_weight_projection.weight"));
            }

            // Dense MLP (L0) or LatentMoE EP=4 + TP=4 shared (L1..41).
            if (cfg.layer_mlp[li] == .dense) {
                const di_s: u64 = @as(u64, rank) * plan.local_dense_inter;
                lv.dense_gate = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "mlp.gate_proj.weight"), di_s, plan.local_dense_inter);
                lv.dense_up = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "mlp.up_proj.weight"), di_s, plan.local_dense_inter);
                lv.dense_down = try sr.uploadColSlice2D(try TensorNames.layerKey(&kb, li, "mlp.down_proj.weight"), di_s, plan.local_dense_inter);
                lv.post_mlp_norm = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "mlp.post_fc2_norm.weight"));
            } else {
                const e_s: u64 = plan.local_expert_start;
                const e_n: u64 = plan.local_expert_count;
                lv.mlp_gate_up_packed = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "mlp.experts.gate_up_proj_packed"), e_s, e_n);
                lv.mlp_gate_up_scale = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "mlp.experts.gate_up_proj_scale"), e_s, e_n);
                lv.mlp_down_packed = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "mlp.experts.down_proj_packed"), e_s, e_n);
                lv.mlp_down_scale = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "mlp.experts.down_proj_scale"), e_s, e_n);
                lv.routed_down_proj = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "mlp.routed_expert_down_proj.weight"));
                lv.routed_up_proj = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "mlp.routed_expert_up_proj.weight"));
                lv.router_w = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "mlp.gate.weight"));
                lv.router_bias_f32 = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "mlp.gate.e_score_correction_bias"));
                const sh_s: u64 = @as(u64, rank) * plan.local_shared_inter;
                lv.shared_gate = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "mlp.shared_experts.gate_proj.weight"), sh_s, plan.local_shared_inter);
                lv.shared_up = try sr.uploadDim0Slice(try TensorNames.layerKey(&kb, li, "mlp.shared_experts.up_proj.weight"), sh_s, plan.local_shared_inter);
                lv.shared_down = try sr.uploadColSlice2D(try TensorNames.layerKey(&kb, li, "mlp.shared_experts.down_proj.weight"), sh_s, plan.local_shared_inter);
                lv.post_mlp_norm = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "mlp.combine_output_norm.weight"));
            }

            // Engram dense projs/norms ONLY (126.72 GB BF16 tables stay strictly on NVMe disk!).
            if (cfg.engramSlotForLayer(li)) |slot| {
                lv.has_engram = true;
                lv.engram_slot = @intCast(slot);
                var hn_buf: [16][160]u8 = undefined;
                var hn_names: [16][]const u8 = undefined;
                for (0..16) |h| {
                    hn_names[h] = try std.fmt.bufPrint(&hn_buf[h], "model.layers.{d}.engram_layer.lookup_per_head_norms.{d}.weight", .{ li, h });
                }
                lv.engram.lookup_head_norms_bf16 = try sr.uploadConcatFull(&hn_names);
                var nk_buf: [4][160]u8 = undefined;
                var nk_names: [4][]const u8 = undefined;
                var nq_buf: [4][160]u8 = undefined;
                var nq_names: [4][]const u8 = undefined;
                var hs_buf: [4][160]u8 = undefined;
                var hs_names: [4][]const u8 = undefined;
                for (0..4) |c| {
                    lv.engram.key_projs_w[c] = try sr.uploadFull(try std.fmt.bufPrint(&kb, "model.layers.{d}.engram_layer.key_projs.{d}.weight", .{ li, c }));
                    lv.engram.key_projs_b[c] = try sr.uploadFull(try std.fmt.bufPrint(&kb, "model.layers.{d}.engram_layer.key_projs.{d}.bias", .{ li, c }));
                    nk_names[c] = try std.fmt.bufPrint(&nk_buf[c], "model.layers.{d}.engram_layer.norm_key.{d}.weight", .{ li, c });
                    nq_names[c] = try std.fmt.bufPrint(&nq_buf[c], "model.layers.{d}.engram_layer.norm_query.{d}.weight", .{ li, c });
                    hs_names[c] = try std.fmt.bufPrint(&hs_buf[c], "model.layers.{d}.engram_layer.unified_per_hc_scales.{d}", .{ li, c });
                }
                lv.engram.value_proj_w = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "engram_layer.value_proj.weight"));
                lv.engram.value_proj_b = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "engram_layer.value_proj.bias"));
                lv.engram.norm_key_bf16 = try sr.uploadConcatFull(&nk_names);
                lv.engram.norm_query_bf16 = try sr.uploadConcatFull(&nq_names);
                lv.engram.hc_scales_bf16 = try sr.uploadConcatFull(&hs_names);
                lv.engram.pre_gamma_bf16 = try sr.uploadFull(try TensorNames.layerKey(&kb, li, "engram_layer.unified_pre_gamma"));
            }
        }

        // DFly2.1 drafter (5 dense FP8 layers + private FP8 lm_head + INT4 logit_correction).
        if (load_dfly and manifest.has_dfly21) {
            const local_h: u64 = cfg.sparse_num_heads / tp;
            const head_start: u64 = @as(u64, rank) * local_h;
            const q_rows_per_h: u64 = cfg.qkHeadDim();
            const v_rows_per_h: u64 = cfg.v_head_dim;
            const df_i_s: u64 = @as(u64, rank) * plan.local_dfly_inter;
            const df_i_n: u64 = plan.local_dfly_inter;
            const df_blk_s = df_i_s / cfg.fp8_block_m;
            const df_blk_n = df_i_n / cfg.fp8_block_m;
            for (0..cfg.dfly.num_hidden_layers) |dl| {
                var dv = &self.dfly.layers[dl];
                dv.input_ln = try sr.uploadFull(try TensorNames.dflyLayerKey(&kb, dl, "input_layernorm.weight"));
                dv.post_attn_ln = try sr.uploadFull(try TensorNames.dflyLayerKey(&kb, dl, "post_attention_layernorm.weight"));
                dv.post_proj_norm = try sr.uploadFull(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.post_proj_norm.weight"));
                dv.q_a_ln = try sr.uploadFull(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.q_a_layernorm.weight"));
                dv.kv_a_ln = try sr.uploadFull(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.kv_a_layernorm.weight"));
                dv.q_a_proj = try sr.uploadFull(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.q_a_proj.weight"));
                dv.kv_a_proj = try sr.uploadFull(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.kv_a_proj_with_mqa.weight"));
                dv.kv_b_proj = try sr.uploadDim0Slice(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.kv_b_proj.weight"), head_start * (cfg.qk_nope_head_dim + cfg.v_head_dim), local_h * (cfg.qk_nope_head_dim + cfg.v_head_dim));
                dv.q_b_proj = try sr.uploadDim0Slice(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.q_b_proj.weight"), head_start * q_rows_per_h, local_h * q_rows_per_h);
                dv.q_b_scale = try sr.uploadDim0Slice(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.q_b_proj.weight_scale"), (head_start * q_rows_per_h) / cfg.fp8_block_m, (local_h * q_rows_per_h) / cfg.fp8_block_m);
                dv.linear_gate = try sr.uploadDim0Slice(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.linear_gate.weight"), head_start * v_rows_per_h, local_h * v_rows_per_h);
                dv.linear_gate_scale = try sr.uploadDim0Slice(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.linear_gate.weight_scale"), (head_start * v_rows_per_h) / cfg.fp8_block_m, (local_h * v_rows_per_h) / cfg.fp8_block_m);
                dv.o_proj = try sr.uploadColSlice2D(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.o_proj.weight"), head_start * v_rows_per_h, local_h * v_rows_per_h);
                dv.o_proj_scale = try sr.uploadColSlice2D(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.o_proj.weight_scale"), (head_start * v_rows_per_h) / cfg.fp8_block_m, (local_h * v_rows_per_h) / cfg.fp8_block_m);
                dv.learnable_sink_f32 = try sr.uploadDim0SliceAsF32(try TensorNames.dflyLayerKey(&kb, dl, "self_attn.learnable_sink_param"), head_start, local_h);
                dv.mlp_gate = try sr.uploadDim0Slice(try TensorNames.dflyLayerKey(&kb, dl, "mlp.gate_proj.weight"), df_i_s, df_i_n);
                dv.mlp_gate_scale = try sr.uploadDim0Slice(try TensorNames.dflyLayerKey(&kb, dl, "mlp.gate_proj.weight_scale"), df_blk_s, df_blk_n);
                dv.mlp_up = try sr.uploadDim0Slice(try TensorNames.dflyLayerKey(&kb, dl, "mlp.up_proj.weight"), df_i_s, df_i_n);
                dv.mlp_up_scale = try sr.uploadDim0Slice(try TensorNames.dflyLayerKey(&kb, dl, "mlp.up_proj.weight_scale"), df_blk_s, df_blk_n);
                dv.mlp_down = try sr.uploadColSlice2D(try TensorNames.dflyLayerKey(&kb, dl, "mlp.down_proj.weight"), df_i_s, df_i_n);
                dv.mlp_down_scale = try sr.uploadColSlice2D(try TensorNames.dflyLayerKey(&kb, dl, "mlp.down_proj.weight_scale"), df_blk_s, df_blk_n);
            }
            self.dfly.lm_head_fp8 = try sr.uploadDim0Slice(TensorNames.dfly_lm_head, plan.local_vocab_start, plan.local_vocab_count);
            self.dfly.lm_head_scale = try sr.uploadDim0Slice(TensorNames.dfly_lm_head_scale, plan.local_vocab_start / cfg.fp8_block_m, plan.local_vocab_count / cfg.fp8_block_m);
            self.dfly.final_norm = try sr.uploadFull(TensorNames.dfly_final_norm);
            self.dfly.eh_proj = try sr.uploadFull(TensorNames.dfly_mtp_eh_proj);
            self.dfly.enorm = try sr.uploadFull(TensorNames.dfly_mtp_enorm);
            self.dfly.hnorm = try sr.uploadFull(TensorNames.dfly_mtp_hnorm);
            self.dfly.gate0 = try sr.uploadFull(TensorNames.dfly_mtp_gate0);
            self.dfly.gate1 = try sr.uploadFull(TensorNames.dfly_mtp_gate1);
            self.dfly.gate2 = try sr.uploadFull(TensorNames.dfly_mtp_gate2);
            self.dfly.lc_hidden_norm = try sr.uploadFull("model.dfly_layers.logit_correction.hidden_norm.weight");
            self.dfly.lc_embed_norm = try sr.uploadFull("model.dfly_layers.logit_correction.embed_norm.weight");
            self.dfly.lc_gate_up_packed = try sr.uploadConcatFull(&.{
                "model.dfly_layers.logit_correction.gate_proj.weight_packed",
                "model.dfly_layers.logit_correction.up_proj.weight_packed",
            });
            self.dfly.lc_gate_up_scale = try sr.uploadConcatFull(&.{
                "model.dfly_layers.logit_correction.gate_proj.weight_scale",
                "model.dfly_layers.logit_correction.up_proj.weight_scale",
            });
            self.dfly.lc_down_packed = try sr.uploadFull("model.dfly_layers.logit_correction.down_proj.weight_packed");
            self.dfly.lc_down_scale = try sr.uploadFull("model.dfly_layers.logit_correction.down_proj.weight_scale");
            self.dfly.lc_out_packed = try sr.uploadDim0Slice("model.dfly_layers.logit_correction.out_proj.weight_packed", plan.local_vocab_start, plan.local_vocab_count);
            self.dfly.lc_out_scale = try sr.uploadDim0Slice("model.dfly_layers.logit_correction.out_proj.weight_scale", plan.local_vocab_start, plan.local_vocab_count);
            self.dfly.lc_slot_scale = try sr.uploadFull(TensorNames.dfly_lc_slot_scale);
            self.dfly.conf_w = try sr.uploadFull(TensorNames.dfly_conf_w);
            self.dfly.conf_b = try sr.uploadFull(TensorNames.dfly_conf_b);
            self.dfly.conf_bias_f32 = try sr.readHostScalarF32(TensorNames.dfly_conf_b);
            self.dfly.loaded = true;
        }

        // Rank 0 only: host-side lookup_table -> EngramHasher + disk-only Engram table descriptors.
        if (plan.isEngramGatherRank() and cfg.num_engram_layers > 0) {
            const first_li = cfg.engram_layers[0].backbone_layer_idx;
            const lt_host = try sr.readHostI32(try TensorNames.layerKey(&kb, first_li, "engram_layer.lookup_table"));
            defer allocator.free(lt_host);
            self.engram_hasher = try hy_engram.EngramHasher.init(allocator, &cfg, lt_host);
            try self.attachDiskEngramTables(manifest, cache_rows_per_layer);
        }

        self.uploaded_bytes = self.arena.?.usedBytes();
        return self;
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
        if (self.arena) |*a| {
            if (self.device) |dev| a.deinit(dev);
            self.arena = null;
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
        var threads: [hy_cfg.MAX_ENGRAM_LAYERS]?std.Thread = @splat(null);
        for (&self.engram_tables, 0..) |*slot, i| {
            if (slot.*) |*tbl| {
                count += 1;
                const Ctx = struct {
                    fn run(t: *hy_engram.DiskEngramTable) void {
                        t.preloadToPageCache();
                    }
                };
                threads[i] = std.Thread.spawn(.{}, Ctx.run, .{tbl}) catch null;
                if (threads[i] == null) tbl.preloadToPageCache();
            }
        }
        for (&threads) |*th| {
            if (th.*) |t| {
                t.join();
                th.* = null;
            }
        }
        self.num_engram_tables = count;
    }
};
