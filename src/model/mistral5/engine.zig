//! Continuous-batching `EngineBackend` for Mistral-5-Nano (`Mistral5ForCausalLM`):
//! - TP=1/2/4 across HI2 v6.2 + QAD and Native zero-requant MXFP4 checkpoints
//! - Chunked prefill + batched AQL-graph decode (`c=1..8`)
//! - Strict zero-eager decode enforcement via `aql_graph.GraphCaptureSink`
//! - Optional MTP speculative decode (`mtp_layers.0`) with banked zero-copy GDP rollback

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const vcn = @import("../../hal/vcn.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const kv_o1_mod = @import("../../mem/kv_o1.zig");
const model_config = @import("../../loader/model_config.zig");
const backend_mod = @import("../backend.zig");
const vcn_pool_mod = @import("../vcn_vision_pool.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const runner_mod = @import("runner.zig");
const dsa_kvstream = @import("dsa_kvstream.zig");
const types = @import("types.zig");
const vision_mod = @import("vision.zig");
const weights_mod = @import("weights.zig");
const prof_mod = @import("../../sched/prof.zig");
const TwoPassPlanner = @import("../../sched/two_pass_planner.zig");
const pp_plan = @import("../../sched/pp_plan.zig");
const pp_coord = @import("../../sched/pp_coord.zig");
const p2p_pp = @import("../../hal/p2p_pp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const spotlight_head_mod = @import("../spotlight_head.zig");
const spec = @import("../../spec/spec.zig");

const M5StepPlanner = TwoPassPlanner.Planner(max_batch_slots, types.KV_BLOCK_SIZE);

pub const max_batch_slots: usize = 8;

pub const EngineConfig = struct {
    max_seq_len: u32 = 131_072,
    max_chunk: u32 = 512,
    max_active_seqs: usize = 4,
    served_model_name: []const u8 = "mistral5-nano",
    kv_mode: types.KvCacheMode = .fp16,
    kv_pool_blocks: u32 = 0,
    kv_resident_tokens: u32 = 0,
    kv_o1: ?kv_o1_mod.KvO1EngineOptions = null,
    enforce_min_safe_ring: bool = true,
    enable_prefix_cache: bool = true,
    max_snapshots: usize = 32,
    use_mtp: bool = true,
    mtp_steps: spec.MtpStepsMode = .auto,
    mtp_max_k: u32 = 0, // optional cap (0 = auto / mc.mtp_depth)
    solospec_adapter_spec: ?[]const u8 = null,
    solospec_block_mode: spec.SoloSpecBlockMode = .auto,
    no_vision: bool = false,
    has_vcn_jpeg: bool = true,
    mtp_swap_order: bool = true,
    enforce_zero_eager_decode: bool = false,
    weights_vram_budget: usize = 0,
    scratch_vram_budget: usize = 0,
    kv_vram_budget: usize = 0,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    moe_offload_disk_path: ?[]const u8 = null,
    moe_ssd_cache_dir: ?[]const u8 = null,
    stage: ?pp_plan.StageSlice = null,
    moe_ssd_offload: ?bool = null,
    steer_file: ?[]const u8 = null,
    steer_alpha: ?f32 = null,
    steer_layers: ?[]const u8 = null,
    steer_allow_hook_mismatch: bool = false,
    steer_vram_bytes: usize = 0,
};

pub fn steerVramBytes(info: *const weights_mod.PackVramInfo, cfg: EngineConfig) u64 {
    if (cfg.steer_file == null) return 0;
    if (cfg.steer_vram_bytes > 0) return cfg.steer_vram_bytes;
    return glp_runtime.estimateMaxDeviceVramBytes(
        info.mc.num_hidden_layers,
        info.mc.hidden_size,
        @max(@as(u32, 1), info.mc.wide_residual_streams),
    );
}

pub const VramBreakdown = struct {
    weights_bytes: u64,
    moe_offload_vram_bytes: u64 = 0,
    scratch_bytes: u64,
    vision_scratch_bytes: u64 = 0,
    gdp_per_slot_bytes: u64,
    kv_pool_bytes: u64,
    kv_o1_bytes: u64 = 0,
    kv_stream_vram_bytes: u64 = 0,
    kv_host_bytes: u64 = 0,
    kv_ring_slots: u32 = 0,
    kv_stream_active: bool = false,
    kv_pool_blocks: u32,
    kv_per_slot_bytes: u64,
    steer_bytes: u64 = 0,
    total_bytes: u64,
};

pub fn resolvedMtpMaxKForMode(
    cfg: EngineConfig,
    mc: *const model_config.ModelConfig,
    has_mtp: bool,
    mode: spec.MtpStepsMode,
) u32 {
    if (!cfg.use_mtp or !has_mtp) return 0;
    const mode_k: u32 = switch (mode) {
        .auto => if (mc.mtp_depth > 0) @min(mc.mtp_depth, types.MAX_MTP_K) else types.MAX_MTP_K,
        .k1 => 1,
        .k2 => 2,
        .k3, .k4, .k5 => 3,
    };
    const cfg_cap: u32 = if (cfg.mtp_max_k > 0) @min(cfg.mtp_max_k, types.MAX_MTP_K) else types.MAX_MTP_K;
    const max_m_cap: u32 = if (cfg.max_chunk > 1) @min(types.MAX_MTP_K, cfg.max_chunk - 1) else 0;
    return @min(@min(mode_k, cfg_cap), max_m_cap);
}

pub fn resolvedMtpMaxK(cfg: EngineConfig, mc: *const model_config.ModelConfig, has_mtp: bool) u32 {
    return resolvedMtpMaxKForMode(cfg, mc, has_mtp, cfg.mtp_steps);
}

pub fn effectiveGdpBanks(cfg: EngineConfig, mc: *const model_config.ModelConfig, has_mtp: bool) u32 {
    const max_k = resolvedMtpMaxK(cfg, mc, has_mtp);
    return @min(@as(u32, @intCast(types.MAX_GDP_BANKS)), max_k + 1);
}

pub fn estimateGdpBytesPerSlotWithBanks(
    mc: *const model_config.ModelConfig,
    n_gdp: u32,
    has_mtp: bool,
    max_seq_len: u32,
    tp_world: u32,
    n_gdp_banks_in: u32,
) u64 {
    const n_banks: u64 = std.math.clamp(n_gdp_banks_in, 1, @as(u32, @intCast(types.MAX_GDP_BANKS)));
    const h_loc: u64 = mc.gdp_n_v_heads / tp_world;
    const gdp_bank_bytes: u64 =
        h_loc * 128 * 3 * 2 +
        h_loc * 3 * 128 * 3 * 2 +
        h_loc * 3 * 64 * 3 * 2 +
        h_loc * 64 * 128 * 4;
    const gdp_tot: u64 = @as(u64, n_gdp) * n_banks * gdp_bank_bytes;
    const max_blocks: u64 = std.math.divCeil(u32, max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
    const bt_bytes: u64 = @max(@as(u64, 256), max_blocks * 4);
    const mtp_h: u64 = if (has_mtp) @as(u64, mc.hidden_size) * 2 + 256 else 0;
    return std.mem.alignForward(u64, gdp_tot + bt_bytes + mtp_h + 4096, 4096);
}

pub fn estimateGdpBytesPerSlot(
    mc: *const model_config.ModelConfig,
    n_gdp: u32,
    has_mtp: bool,
    max_seq_len: u32,
    tp_world: u32,
) u64 {
    return estimateGdpBytesPerSlotWithBanks(mc, n_gdp, has_mtp, max_seq_len, tp_world, if (has_mtp) types.GDP_BANKS else 1);
}

pub fn kvPoolBlockBytesTotal(
    mc: *const model_config.ModelConfig,
    n_dsa: u32,
    has_mtp: bool,
    kv_mode: types.KvCacheMode,
) u64 {
    const n_dsa_all: u64 = n_dsa + @as(u64, if (has_mtp) 1 else 0);
    return n_dsa_all * (types.kvPoolBlockBytesK(kv_mode, mc.head_dim) + types.kvPoolBlockBytesV(kv_mode, mc.head_dim) + types.kvPoolBlockBytes(kv_mode, mc.dsa_head_dim));
}

pub fn kvIdxPoolBlockBytesTotal(
    mc: *const model_config.ModelConfig,
    n_dsa: u32,
    has_mtp: bool,
    kv_mode: types.KvCacheMode,
) u64 {
    const n_dsa_all: u64 = n_dsa + @as(u64, if (has_mtp) 1 else 0);
    return n_dsa_all * types.kvPoolBlockBytes(kv_mode, mc.dsa_head_dim);
}

pub fn effectivePoolBlocksWithO1(
    max_seq_len: u32,
    max_active_seqs: usize,
    kv_pool_blocks: u32,
    kv_o1: ?kv_o1_mod.KvO1EngineOptions,
    max_chunk: u32,
) u32 {
    if (types.isKvO1Tier0Active(kv_o1)) {
        const per_seq = kv_o1.?.perSeqTier0Blocks(max_chunk);
        return @intCast(@as(usize, per_seq) * @max(@as(usize, 1), max_active_seqs));
    }
    return effectivePoolBlocks(max_seq_len, max_active_seqs, kv_pool_blocks);
}

pub fn effectivePoolBlocks(max_seq_len: u32, max_active_seqs: usize, kv_pool_blocks: u32) u32 {
    const min_blocks = std.math.divCeil(u32, max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
    if (kv_pool_blocks > 0) return kv_pool_blocks;
    return min_blocks * @as(u32, @intCast(@max(@as(usize, 1), max_active_seqs)));
}

pub fn estimateKvBytesPerSlot(
    mc: *const model_config.ModelConfig,
    n_gdp: u32,
    n_dsa: u32,
    has_mtp: bool,
    max_seq_len: u32,
    tp_world: u32,
) u64 {
    const gdp_b = estimateGdpBytesPerSlot(mc, n_gdp, has_mtp, max_seq_len, tp_world);
    const n_dsa_all: u64 = n_dsa + @as(u64, if (has_mtp) 1 else 0);
    const dsa_tot: u64 = n_dsa_all * max_seq_len * types.kvDsaLayerBytesPerToken(.fp16, mc.head_dim, mc.dsa_head_dim);
    return std.mem.alignForward(u64, gdp_b + dsa_tot, 4096);
}

pub fn estimateScratchBytes(
    mc: *const model_config.ModelConfig,
    max_m: u32,
    max_seq_len: u32,
    tp_world: u32,
) u64 {
    const m: u64 = max_m;
    const H: u64 = mc.hidden_size;
    const S: u64 = mc.wide_residual_streams;
    const gdp_h: u64 = mc.gdp_n_v_heads / tp_world;
    const dsa_qh: u64 = mc.num_attention_heads / tp_world;
    const hd: u64 = mc.head_dim;
    const top_k: u64 = mc.num_experts_per_tok;
    const e_hid_loc: u64 = mc.intermediate_size / tp_world;
    const d_dense_loc: u64 = mc.d_rel / tp_world;
    const l_lat: u64 = mc.moe_latent_dim;
    const n_exp: u64 = mc.n_routed_experts;
    const vocab_loc: u64 = mc.vocab_size / tp_world;
    const max_i8_k: u64 = @max(H, @max(d_dense_loc, @max(dsa_qh * hd, @max(mc.shared_expert_intermediate_size / tp_world, @max(gdp_h * 64, l_lat)))));
    const moe_i8_k: u64 = @max(l_lat, e_hid_loc);
    const dense_k_blk: u64 = @max(@as(u64, 1), (max_i8_k + 127) / 128);
    const moe_k_blk: u64 = @max(@as(u64, 1), (moe_i8_k + 127) / 128);
    const x_sc_elems: u64 = @max(m * top_k, @max(m * dense_k_blk, m * top_k * moe_k_blk));
    const moe_in_k_blk: u64 = @max(@as(u64, 1), (l_lat + 127) / 128);
    const max_logits: u64 = 16;
    const dsa_dec_m: u64 = @min(m, 16);

    const perm_raw: u64 =
        m * 4 +
        m * H * 2 +
        m * 4 +
        m * S * H * 2 +
        m * H * 2 +
        m * H * 2 +
        m * @max(d_dense_loc, mc.shared_expert_intermediate_size / tp_world) * 2 +
        @max(m * max_i8_k, m * top_k * moe_i8_k) +
        x_sc_elems * 8 + // x_sc (f32) + x_sum (i32) for FITQ 2.0 blk128 quant
        m * H * 2 +
        m * (H + l_lat) * 2 +
        max_logits * (H * 2 + vocab_loc * 4 + 64 * 8 + 16) +
        (m + 1) * 3 * H * 2 +
        4 * 1024 * 1024;
    const gdp_raw: u64 =
        m * gdp_h * (128 + 3 * 128 + 3 * 64 + 64 + 1 + 3 + 64) * 2 +
        m * gdp_h * (128 * 2 + 3 * 128 * 2 + 3 * 64 * 2 + 4 * 128 * 4 + 16 * 4 + 64 * 4) +
        4096;
    const dsa_raw: u64 =
        m * (dsa_qh * hd * 2 + hd * 2 + hd * 2 + mc.dsa_n_heads * mc.dsa_head_dim * 2 + mc.dsa_head_dim * 2 + mc.dsa_n_heads * 2) +
        @as(u64, runner_mod.DSA_IDX_BATCH) * @as(u64, max_seq_len) * 4 +
        m * mc.dsa_topk * 4 +
        dsa_dec_m * dsa_qh * 64 * hd * 4 +
        dsa_dec_m * dsa_qh * 64 * 4 +
        m * dsa_qh * hd * 2 +
        4096;
    const moe_raw: u64 =
        m * (n_exp * 2 + top_k * 4 + top_k * 4 + top_k * e_hid_loc * 2 + top_k * l_lat * 2 + l_lat * 2 +
            l_lat + moe_in_k_blk * 8 + runner_mod.MAX_BATCHED_MOE_WAVES * top_k * 4) +
        (m * top_k + n_exp * 32 + 64) * 16 +
        4096;
    const steer_raw: u64 = m * H * 4 + 4096;
    const raw: u64 = perm_raw + @max(gdp_raw, @max(dsa_raw, @max(moe_raw, steer_raw))) + 8 * 1024 * 1024;
    return std.mem.alignForward(u64, raw, 4096);
}

inline fn effectiveHasMtp(info: *const weights_mod.PackVramInfo, cfg: EngineConfig) bool {
    return info.has_mtp and cfg.use_mtp and !types.isKvO1Tier0Active(cfg.kv_o1);
}

pub fn effectiveWeightsBytes(info: *const weights_mod.PackVramInfo, cfg: EngineConfig) u64 {
    const pager_active = (cfg.moe_offload_vram_mb > 0 and (info.quant_mode == .hi2_v6 or info.quant_mode == .fitq2) and info.n_moe > 0 and info.non_moe_weights_bytes_per_rank > 0);
    var base: u64 = if (pager_active)
        info.non_moe_weights_bytes_per_rank + @as(u64, cfg.moe_offload_vram_mb) * 1024 * 1024
    else
        info.weights_bytes_per_rank;
    if (cfg.no_vision and info.has_vision) {
        base -|= info.vis_weights_bytes;
    }
    if (!effectiveHasMtp(info, cfg) and info.has_mtp) {
        base -|= info.mtp_weights_bytes_per_rank;
    }
    return base;
}

fn estimateVisionScratchBytes(info: *const weights_mod.PackVramInfo, cfg: EngineConfig) u64 {
    if (cfg.no_vision or !info.has_vision) return 0;
    const vc = vision_mod.Mistral5VisionConfig.fromModelConfig(info.mc);
    const resize_tmp_max_b: u64 = @as(u64, vision_mod.MAX_STAGE_DIM) * @as(u64, vc.max_image_size) * 3 * @sizeOf(f32);
    // Reserve CPU RGB staging (MAX_STAGE_PIXELS * 3 = 192 MiB) plus VCN NV12 slots sized to the
    // worst-case JPEG surface accepted by validateStageDims(MAX_STAGE_DIM, MAX_STAGE_PIXELS)
    // (~205 MiB for 2 slots vs the old 832 MiB hardcoded delta) plus 64 MiB command/BSD headroom.
    const vcn_slots_b: u64 = if (cfg.has_vcn_jpeg)
        vcn_pool_mod.VcnVisionPool.estimatedSlotsBytesForBudget(vision_mod.MAX_STAGE_DIM, vision_mod.MAX_STAGE_PIXELS) + 64 * 1024 * 1024
    else
        0;
    const staging_b: u64 = vision_mod.MAX_STAGE_PIXELS * 3 + resize_tmp_max_b + vcn_slots_b;
    return std.mem.alignForward(u64, vision_mod.Mistral5Vision.actBytes(vc, vc.maxPatches()) + staging_b, 4096);
}

pub fn estimateVramBreakdown(
    info: *const weights_mod.PackVramInfo,
    cfg: EngineConfig,
    tp_world: u32,
) VramBreakdown {
    const has_mtp_eff = effectiveHasMtp(info, cfg);
    const n_banks = effectiveGdpBanks(cfg, &info.mc, has_mtp_eff);
    const gdp_per = estimateGdpBytesPerSlotWithBanks(&info.mc, info.n_gdp, has_mtp_eff, cfg.max_seq_len, tp_world, n_banks);
    const sc = estimateScratchBytes(&info.mc, cfg.max_chunk, cfg.max_seq_len, tp_world);
    const vis_sc = estimateVisionScratchBytes(info, cfg);
    const pool_blks = effectivePoolBlocksWithO1(cfg.max_seq_len, cfg.max_active_seqs, cfg.kv_pool_blocks, cfg.kv_o1, cfg.max_chunk);
    const n_dsa_all: usize = @as(usize, info.n_dsa) + @as(usize, if (has_mtp_eff) 1 else 0);
    var pool_bytes: u64 = 0;
    var stream_vram: u64 = 0;
    var host_bytes: u64 = 0;
    var ring_slots: u32 = 0;
    const stream_active = (cfg.kv_resident_tokens > 0);
    if (!stream_active) {
        const blk_b = kvPoolBlockBytesTotal(&info.mc, info.n_dsa, has_mtp_eff, cfg.kv_mode);
        pool_bytes = std.mem.alignForward(u64, @as(u64, pool_blks) * blk_b + 65_536, 4096);
    } else {
        const idx_b = kvIdxPoolBlockBytesTotal(&info.mc, info.n_dsa, has_mtp_eff, cfg.kv_mode);
        const idx_pool_bytes = std.mem.alignForward(u64, @as(u64, pool_blks) * idx_b + 65_536, 4096);
        const min_safe = dsa_kvstream.computeMinSafeRingSlots(cfg.max_active_seqs, info.mc.dsa_topk, pool_blks);
        const n_ring = dsa_kvstream.computeEffectiveRingSlots(cfg.kv_resident_tokens, pool_blks, min_safe, cfg.enforce_min_safe_ring);
        const plan = dsa_kvstream.planFromParams(info.mc.head_dim, n_dsa_all, cfg.kv_mode, pool_blks, n_ring);
        pool_bytes = idx_pool_bytes + plan.vram_total_bytes;
        stream_vram = plan.vram_total_bytes;
        host_bytes = plan.host_total_bytes;
        ring_slots = @intCast(n_ring);
    }
    const kv_o1_bytes: u64 = if (cfg.kv_o1) |ko|
        (if (ko.mode != .off and n_dsa_all > 0)
            kv_o1_mod.estimateDeviceBytes(
                ko.withMinDeltaTokens(cfg.max_chunk),
                n_dsa_all,
                1,
                info.mc.head_dim,
                info.mc.head_dim,
                cfg.max_active_seqs,
            ) catch 0
        else
            0)
    else
        0;
    const kv_tot = gdp_per * @as(u64, cfg.max_active_seqs) + pool_bytes + kv_o1_bytes + 8 * 1024 * 1024;
    const wb = effectiveWeightsBytes(info, cfg);
    const pager_pool_b: u64 = if (cfg.moe_offload_vram_mb > 0 and (info.quant_mode == .hi2_v6 or info.quant_mode == .fitq2) and info.n_moe > 0 and info.non_moe_weights_bytes_per_rank > 0)
        @as(u64, cfg.moe_offload_vram_mb) * 1024 * 1024
    else
        0;
    const sb = steerVramBytes(info, cfg);
    const kv_per_equiv = gdp_per + (pool_bytes + kv_o1_bytes) / @max(@as(u64, 1), cfg.max_active_seqs);
    return .{
        .weights_bytes = wb,
        .moe_offload_vram_bytes = pager_pool_b,
        .scratch_bytes = sc,
        .vision_scratch_bytes = vis_sc,
        .gdp_per_slot_bytes = gdp_per,
        .kv_pool_bytes = pool_bytes,
        .kv_o1_bytes = kv_o1_bytes,
        .kv_stream_vram_bytes = stream_vram,
        .kv_host_bytes = host_bytes,
        .kv_ring_slots = ring_slots,
        .kv_stream_active = stream_active,
        .kv_pool_blocks = pool_blks,
        .kv_per_slot_bytes = kv_per_equiv,
        .steer_bytes = sb,
        .total_bytes = wb + sc + vis_sc + kv_tot + sb,
    };
}

pub fn computePoolBlocksForBudget(
    info: *const weights_mod.PackVramInfo,
    cfg: EngineConfig,
    tp_world: u32,
    budget_bytes: u64,
) u32 {
    const has_mtp_eff = effectiveHasMtp(info, cfg);
    const n_banks = effectiveGdpBanks(cfg, &info.mc, has_mtp_eff);
    const gdp_per = estimateGdpBytesPerSlotWithBanks(&info.mc, info.n_gdp, has_mtp_eff, cfg.max_seq_len, tp_world, n_banks);
    const sc = estimateScratchBytes(&info.mc, cfg.max_chunk, cfg.max_seq_len, tp_world);
    const vis_sc = estimateVisionScratchBytes(info, cfg);
    const wb = effectiveWeightsBytes(info, cfg);
    const sb = steerVramBytes(info, cfg);
    const n_dsa_all: usize = @as(usize, info.n_dsa) + @as(usize, if (has_mtp_eff) 1 else 0);
    const kv_o1_b: u64 = if (cfg.kv_o1) |ko|
        (if (ko.mode != .off and n_dsa_all > 0)
            kv_o1_mod.estimateDeviceBytes(
                ko.withMinDeltaTokens(cfg.max_chunk),
                n_dsa_all,
                1,
                info.mc.head_dim,
                info.mc.head_dim,
                cfg.max_active_seqs,
            ) catch 0
        else
            0)
    else
        0;
    const overhead = wb + sc + vis_sc + gdp_per * @as(u64, cfg.max_active_seqs) + kv_o1_b + sb + 8 * 1024 * 1024;
    if (budget_bytes <= overhead) return 0;
    const rem_pool_aligned = (budget_bytes - overhead) & ~@as(u64, 4095);
    if (rem_pool_aligned <= 65_536) return 0;
    const min_blks: u64 = if (types.isKvO1Tier0Active(cfg.kv_o1))
        cfg.kv_o1.?.perSeqTier0Blocks(cfg.max_chunk)
    else
        std.math.divCeil(u32, cfg.max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
    const max_useful: u64 = min_blks * @as(u64, @max(@as(usize, 1), cfg.max_active_seqs));
    if (cfg.kv_resident_tokens == 0) {
        const blk_b = kvPoolBlockBytesTotal(&info.mc, info.n_dsa, has_mtp_eff, cfg.kv_mode);
        if (blk_b == 0) return 0;
        const rkv_side_tot: u64 = if (@import("../../mem/kv_pager.zig").isHi2Kv(cfg.kv_mode))
            @as(u64, @max(@as(usize, 1), cfg.max_active_seqs)) * @as(u64, n_dsa_all) * (types.dsaRkvSideSlotBytes(info.mc.head_dim) + 256)
        else
            0;
        const usable = rem_pool_aligned -| (65_536 + rkv_side_tot);
        const fit: u64 = usable / blk_b;
        return @intCast(@min(fit, max_useful));
    }

    const min_safe = dsa_kvstream.computeMinSafeRingSlots(cfg.max_active_seqs, info.mc.dsa_topk, @intCast(max_useful));
    const n_ring = dsa_kvstream.computeEffectiveRingSlots(cfg.kv_resident_tokens, @intCast(max_useful), min_safe, cfg.enforce_min_safe_ring);
    const ring_plan = dsa_kvstream.planFromParams(info.mc.head_dim, n_dsa_all, cfg.kv_mode, 1, n_ring);
    const stream_fixed = 65_536 + ring_plan.vram_total_bytes + 4096;
    if (rem_pool_aligned <= stream_fixed) return 0;
    const idx_blk_b = kvIdxPoolBlockBytesTotal(&info.mc, info.n_dsa, has_mtp_eff, cfg.kv_mode);
    const map_per_blk: u64 = @as(u64, n_dsa_all) * @sizeOf(i32);
    const per_blk_vram = idx_blk_b + map_per_blk;
    if (per_blk_vram == 0) return 0;
    const vram_fit: u64 = (rem_pool_aligned - stream_fixed) / per_blk_vram;

    var host_fit: u64 = max_useful;
    if (dsa_kvstream.readLinuxMemAvailableBytes()) |avail_ram| {
        const headroom: u64 = @min(avail_ram / 4, 16 * 1024 * 1024 * 1024);
        const host_per_rank_budget: u64 = (avail_ram -| headroom) / @max(@as(u64, 1), tp_world);
        const host_per_blk: u64 = @as(u64, n_dsa_all) * dsa_kvstream.blockPairBytes(info.mc.head_dim, cfg.kv_mode);
        if (host_per_blk > 0) host_fit = host_per_rank_budget / host_per_blk;
    }
    return @intCast(@min(@min(vram_fit, host_fit), max_useful));
}

const Waiting = struct {
    req_id: u64,
    prompt_tokens: []u32,
    orig_prompt_len: usize,
    prior_generated: usize = 0,
    vis_emb: []u16 = &.{},
    vis_dst_pos: []u32 = &.{},
    sampling: util.sampling.SamplingParams,
    eos_token_id: ?u32,
};

const Slot = struct {
    seq: types.SeqSlot,
    in_use: bool = false,
    req_id: u64 = 0,
    history: std.ArrayList(u32) = .empty,
    vis_emb: []u16 = &.{},
    vis_dst_pos: []u32 = &.{},
    sampling: util.sampling.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    orig_prompt_len: usize = 0,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    cached_prompt_tokens: usize = 0,
    last_captured_prefix_pos: usize = 0,
    generated_count: usize = 0,
    pending_tok: u32 = 0,
    has_draft: bool = false,
    mtp_kv_valid: bool = true,
    draft_toks: [types.MAX_MTP_K]u32 = @splat(0),
    num_drafts: u32 = 0,
    mtp_tracker: MtpSlotTracker = .{},

    fn freeVision(sl: *Slot, allocator: std.mem.Allocator) void {
        if (sl.vis_emb.len > 0) allocator.free(sl.vis_emb);
        if (sl.vis_dst_pos.len > 0) allocator.free(sl.vis_dst_pos);
        sl.vis_emb = &.{};
        sl.vis_dst_pos = &.{};
    }
};

pub const MtpSlotTracker = struct {
    alpha_ema: f64 = 0.72,
    alpha_trials_ema: f64 = 1.0,
    alpha_decay: f64 = 0.85,
    verify_steps: u32 = 0,

    /// Updates per-token conditional acceptance via an unbiased ratio-of-EMAs
    /// using the renewal identity `trials = min(accepted + 1, drafted)`:
    /// `E[accepted] / E[trials] = p`, avoiding the Jensen's-inequality downward
    /// bias of `E[accepted / trials]` (matching `spec.mtp_core.MtpDepthState`).
    pub fn observe(self: *MtpSlotTracker, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const trials: u32 = if (accepted < drafted) accepted + 1 else drafted;
        const acc_f: f64 = @floatFromInt(accepted);
        const tri_f: f64 = @floatFromInt(trials);
        const d = self.alpha_decay;
        const prev_tri = if (self.alpha_trials_ema > 0.0) self.alpha_trials_ema else 1.0;
        const prev_acc = self.alpha_ema * prev_tri;
        const new_tri = d * prev_tri + (1.0 - d) * tri_f;
        const new_acc = d * prev_acc + (1.0 - d) * acc_f;
        self.alpha_trials_ema = new_tri;
        self.alpha_ema = if (new_tri > 0.0) new_acc / new_tri else 0.0;
        self.verify_steps +|= 1;
    }

    pub fn selectK(
        mode: spec.MtpStepsMode,
        batch_size: usize,
        max_k_cap: u32,
        max_m_cap: u32,
        alpha_ema: f64,
        max_room_tokens: usize,
        radix_dist: usize,
    ) u32 {
        if (batch_size == 0 or max_k_cap == 0 or max_room_tokens <= 1 or radix_dist <= 1) return 0;
        const eff_max_m: u32 = @min(max_m_cap, 16);
        const batch_per_slot_cap: u32 = (eff_max_m / @as(u32, @intCast(batch_size))) -| 1;
        const room_cap: u32 = @intCast(@min(max_room_tokens - 1, types.MAX_MTP_K));
        const radix_cap: u32 = @intCast(@min(radix_dist - 1, types.MAX_MTP_K));
        const hard_cap: u32 = @min(max_k_cap, @min(batch_per_slot_cap, @min(room_cap, radix_cap)));
        if (hard_cap == 0) return 0;

        if (mode != .auto) {
            return @min(hard_cap, @as(u32, @backingInt(mode)));
        }
        const k: u32 = switch (batch_size) {
            1 => if (alpha_ema >= 0.65) 3 else if (alpha_ema >= 0.25) 2 else 1,
            2 => if (alpha_ema >= 0.75) 3 else if (alpha_ema >= 0.40) 2 else 1,
            3 => if (alpha_ema >= 0.65) 2 else 1,
            4 => if (alpha_ema >= 0.45) 1 else 0,
            else => if (alpha_ema >= 0.88) 1 else 0,
        };
        return @min(hard_cap, k);
    }

    /// Cost-model-driven draft depth selection for Mistral-5 MTP (reuses shared
    /// `spec.adaptive_cost`). Respects all hard batch/room/radix caps identically
    /// to `selectK` and returns 0/min_draft when `cost` is null or calibrated.
    pub fn selectKWithCostModel(
        mode: spec.MtpStepsMode,
        batch_size: usize,
        max_k_cap: u32,
        max_m_cap: u32,
        alpha_ema: f64,
        max_room_tokens: usize,
        radix_dist: usize,
        cost_opt: ?*const spec.adaptive_cost.StepCostModel,
        min_draft: u32,
        verify_steps: u32,
    ) u32 {
        if (cost_opt == null or mode != .auto) {
            return selectK(mode, batch_size, max_k_cap, max_m_cap, alpha_ema, max_room_tokens, radix_dist);
        }
        if (batch_size == 0 or max_k_cap == 0 or max_room_tokens <= 1 or radix_dist <= 1) return 0;
        const eff_max_m: u32 = @min(max_m_cap, 16);
        const batch_per_slot_cap: u32 = (eff_max_m / @as(u32, @intCast(batch_size))) -| 1;
        const room_cap: u32 = @intCast(@min(max_room_tokens - 1, types.MAX_MTP_K));
        const radix_cap: u32 = @intCast(@min(radix_dist - 1, types.MAX_MTP_K));
        const hard_cap: u32 = @min(max_k_cap, @min(batch_per_slot_cap, @min(room_cap, radix_cap)));
        if (hard_cap == 0) return 0;
        const alpha = if (std.math.isFinite(alpha_ema)) std.math.clamp(alpha_ema, 0.0, 1.0) else 0.0;
        const est = [_]spec.adaptive_cost.AcceptanceEstimate{.{ .first = alpha, .rest = alpha }};
        const chosen = spec.adaptive_cost.selectBestKFromEstimates(
            cost_opt.?,
            @intCast(batch_size),
            hard_cap,
            &est,
            verify_steps >= 4,
            .{ .min_tokens = min_draft },
        );
        return @min(hard_cap, chosen);
    }
};

const GdpSnapSlot = struct {
    used: bool = false,
    last_used_seq: u64 = 0,
    steer_cache_salt: u128 = 0,
    rank_bufs: [types.MAX_TP_WORLD][]u8 = @splat(&.{}),
};

pub const SpotlightGqaKernels = struct {
    lse_f16: hal.KernelDesc,
    accum_f16: hal.KernelDesc,
};

pub const SpotlightGqaLayerParams = struct {
    q_va: u64,
    kv_pool_va: u64,
    kv_host_pool_va: u64 = 0,
    kv_res_va: u64 = 0,
    kv_res_count: u32 = 0,
    block_table_va: u64,
    lse_l2_va: u64,
    head_weights_va: u64 = 0,
    head_inv_temps_va: u64 = 0,
    out_scores_va: u64,
    topk_ids_va: u64 = 0,
    topk: u32 = 0,
    num_q_heads: u32,
    num_kv_heads: u32 = 1,
    head_dim: u32,
    kv_mode: types.KvCacheMode,
    q_m: u32,
    q_pos_start: u32,
    ctx_start: u32,
    ctx_len: u32,
    inv_q_total: f32,
};

pub const SpotlightProbeSlice = struct {
    q_off: u32,
    q_m: u32,
    q_pos_start: u32,
};

pub fn computeSpotlightProbeSlice(
    chunk_start: u32,
    chunk_m: u32,
    probe_start: u32,
    probe_end: u32,
) ?SpotlightProbeSlice {
    const chunk_end = chunk_start +| chunk_m;
    const lo = @max(chunk_start, probe_start);
    const hi = @min(chunk_end, probe_end);
    if (lo >= hi) return null;
    return .{
        .q_off = lo - chunk_start,
        .q_m = hi - lo,
        .q_pos_start = lo,
    };
}

pub fn loadSpotlightGqaKernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
) !SpotlightGqaKernels {
    const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "spotlight_gqa_kir.hsaco");
    return .{
        .lse_f16 = try device.getKernel(mod, "hix2_spotlight_gqa_lse_f16"),
        .accum_f16 = try device.getKernel(mod, "hix2_spotlight_gqa_accum_f16"),
    };
}

pub fn validateSpotlightKvMode(kv_mode: types.KvCacheMode) !void {
    switch (kv_mode) {
        .fp16, .int8_per32 => {},
        else => return error.UnsupportedSpotlightKvMode,
    }
}

pub fn validateSpotlightHeadShape(
    sh: *const spotlight_head_mod.SpotlightHead,
    expected_layers: usize,
    expected_heads: usize,
) !void {
    if (expected_layers == 0 or expected_heads == 0 or
        sh.n_global_layers != expected_layers or sh.n_q_heads != expected_heads)
    {
        return error.InvalidSpotlightHeadShape;
    }
}

pub fn buildSpotlightGqaArgs(p: SpotlightGqaLayerParams) !abi.Hix2SpotlightGqaArgs {
    try validateSpotlightKvMode(p.kv_mode);
    if (p.head_dim != 64 and p.head_dim != 128 and p.head_dim != 256) {
        return error.InvalidSpotlightRequest;
    }
    if (p.num_q_heads == 0 or p.num_kv_heads == 0 or (p.num_q_heads % p.num_kv_heads) != 0) {
        return error.InvalidSpotlightRequest;
    }
    if (p.q_m == 0 or p.ctx_len == 0 or p.q_va == 0 or p.kv_pool_va == 0 or p.lse_l2_va == 0 or p.out_scores_va == 0) {
        return error.InvalidSpotlightRequest;
    }
    if (p.kv_res_va != 0 and p.kv_host_pool_va == 0) {
        return error.InvalidSpotlightRequest;
    }
    if (p.topk_ids_va != 0 and p.topk == 0) {
        return error.InvalidSpotlightRequest;
    }
    if (!std.math.isFinite(p.inv_q_total) or p.inv_q_total <= 0.0) {
        return error.InvalidSpotlightRequest;
    }
    return .{
        .q_va = p.q_va,
        .q_scale_va = 0,
        .kv_pool_va = p.kv_pool_va,
        .kv_host_pool_va = p.kv_host_pool_va,
        .kv_res_va = p.kv_res_va,
        .block_table_va = p.block_table_va,
        .lse_l2_va = p.lse_l2_va,
        .head_weights_va = p.head_weights_va,
        .head_inv_temps_va = p.head_inv_temps_va,
        .sinks_va = 0,
        .out_scores_va = p.out_scores_va,
        .topk_ids_va = p.topk_ids_va,
        .num_q_heads = p.num_q_heads,
        .num_kv_heads = p.num_kv_heads,
        .head_dim = p.head_dim,
        .block_size = types.KV_BLOCK_SIZE,
        .kv_mode = switch (p.kv_mode) {
            .fp16 => abi.HIX2_SPOTLIGHT_GQA_KV_MODE_FP16,
            .int8_per32 => abi.HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PLANAR_SYM,
            else => return error.UnsupportedSpotlightKvMode,
        },
        .kv_layout = abi.HIX2_SPOTLIGHT_GQA_KV_PLANAR_SPLIT,
        .window = 0,
        .q_m = p.q_m,
        .q_pos_start = p.q_pos_start,
        .ctx_start = p.ctx_start,
        .ctx_len = p.ctx_len,
        .kv_res_count = p.kv_res_count,
        .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(p.head_dim))),
        .qk_clip = 0.0,
        .q_log_alpha = 0.0,
        .q_log_n_floor = 0.0,
        .inv_q_total = p.inv_q_total,
        .topk = p.topk,
    };
}

pub fn submitSpotlightGqaLayer(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sk: SpotlightGqaKernels,
    args: *const abi.Hix2SpotlightGqaArgs,
    opts: hal.DispatchOpts,
) !void {
    const weighted = (args.head_weights_va != 0);
    const lse_grid: [3]u32 = .{ args.q_m, args.num_q_heads, 1 };
    const accum_grid: [3]u32 = .{ args.ctx_len, if (weighted) 1 else args.num_q_heads, 1 };
    const block: [3]u32 = .{ 32, 1, 1 };
    try device.submitKernelEx(q, sk.lse_f16, lse_grid, block, 0, std.mem.asBytes(args), null, opts);
    try device.submitKernelEx(q, sk.accum_f16, accum_grid, block, 0, std.mem.asBytes(args), null, .{
        .barrier = true,
        .flush_doorbell = opts.flush_doorbell,
    });
}

pub const Mistral5Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: EngineConfig,
    info: weights_mod.PackVramInfo,
    rn: runner_mod.Runner,
    slots: []Slot,
    radix: ?RadixMod.RadixTree = null,
    snaps: []GdpSnapSlot = &.{},
    snap_lru_clock: u64 = 0,
    waiting: std.ArrayList(Waiting) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos: backend_mod.EosSet = .{},
    active_mtp: bool = false,
    mtp_max_k: u32 = 0,
    mtp_k_mode: spec.MtpStepsMode = .auto,
    prefer_prefill: bool = false,
    vision: ?vision_mod.Mistral5Vision = null,
    vision_cfg: vision_mod.Mistral5VisionConfig = .{},
    vcn_ctx: ?vcn.VcnContext = null,
    vcn_pool: ?vcn_pool_mod.VcnVisionPool = null,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    total_mtp_steps: u64 = 0,
    total_mtp_drafted: u64 = 0,
    total_mtp_accepted: u64 = 0,
    total_radix_hits: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_vcn_decodes: u64 = 0,
    prof: ?*prof_mod.ProfSession = null,
    spotlight_k: ?SpotlightGqaKernels = null,
    spotlight_head: ?spotlight_head_mod.SpotlightHead = null,

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        topo: hal.TopologyInfo,
        dev_indices: []const u32,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg_in: EngineConfig,
    ) !*Mistral5Engine {
        const tp_world: u32 = @intCast(dev_indices.len);
        const info = try weights_mod.readPackVramInfoForStage(allocator, io, pack_path, tp_world, cfg_in.stage);
        var cfg = cfg_in;
        cfg.max_active_seqs = std.math.clamp(cfg.max_active_seqs, 1, max_batch_slots);
        if (types.isKvO1Tier0Active(cfg.kv_o1)) {
            cfg.use_mtp = false;
            cfg.enable_prefix_cache = false;
            cfg.enforce_zero_eager_decode = false;
        }
        cfg.kv_pool_blocks = effectivePoolBlocksWithO1(cfg.max_seq_len, cfg.max_active_seqs, cfg.kv_pool_blocks, cfg.kv_o1, cfg.max_chunk);
        const br = estimateVramBreakdown(&info, cfg, tp_world);
        const w_budget: usize = if (cfg.weights_vram_budget > 0)
            cfg.weights_vram_budget
        else
            @intCast(br.weights_bytes -| br.moe_offload_vram_bytes);
        const s_budget: usize = if (cfg.scratch_vram_budget > 0) cfg.scratch_vram_budget else @intCast(br.scratch_bytes);
        const k_budget: usize = if (cfg.kv_vram_budget > 0)
            cfg.kv_vram_budget
        else
            @intCast(br.gdp_per_slot_bytes * cfg.max_active_seqs + (br.kv_pool_bytes - br.kv_stream_vram_bytes) + 8 * 1024 * 1024);

        const eng = try allocator.create(Mistral5Engine);
        errdefer allocator.destroy(eng);

        const mtp_max_k = resolvedMtpMaxK(cfg, &info.mc, info.has_mtp);
        const n_gdp_banks = effectiveGdpBanks(cfg, &info.mc, info.has_mtp);
        const mtp_k_mode: spec.MtpStepsMode = if (cfg.mtp_steps != .auto)
            cfg.mtp_steps
        else if (cfg.mtp_max_k > 0)
            @fromBackingInt(@intCast(@min(cfg.mtp_max_k, types.MAX_MTP_K)))
        else
            .auto;
        const offload_cfg_opt: ?expert_pager.MoeOffloadConfig = if (cfg.moe_offload_vram_mb > 0 and (info.quant_mode == .hi2_v6 or info.quant_mode == .fitq2) and info.n_moe > 0) .{
            .dev_idx = dev_indices[0],
            .vram_kind = mem_kind,
            .vram_budget_mb = cfg.moe_offload_vram_mb,
            .ram_budget_mb = cfg.moe_offload_ram_mb,
            .disk_path = cfg.moe_offload_disk_path,
            .ssd_cache_dir = cfg.moe_ssd_cache_dir,
            .ssd_offload = cfg.moe_ssd_offload,
            .min_slots_per_layer = @max(@as(usize, 8), info.mc.num_experts_per_tok),
            .non_inclusive = util.env.isMoeNonInclusiveEnabled(),
        } else null;

        var rn = try runner_mod.Runner.initExStage(
            allocator,
            io,
            device,
            topo,
            dev_indices,
            hsaco_dir,
            mem_kind,
            pack_path,
            cfg.max_chunk,
            cfg.max_seq_len,
            cfg.kv_mode,
            cfg.kv_pool_blocks,
            cfg.kv_resident_tokens,
            cfg.max_active_seqs,
            cfg.enforce_min_safe_ring,
            w_budget,
            s_budget,
            k_budget,
            !cfg.no_vision,
            cfg.use_mtp,
            offload_cfg_opt,
            cfg.stage,
        );
        errdefer rn.deinit();
        rn.n_gdp_banks = n_gdp_banks;
        rn.enforce_zero_eager_decode = cfg.enforce_zero_eager_decode;
        if (cfg.steer_file) |sf| {
            try rn.attachSteer(io, sf, cfg.steer_alpha, cfg.steer_layers, cfg.steer_allow_hook_mismatch, dev_indices, mem_kind);
        }
        if (cfg.kv_o1) |ko_opts| {
            if (ko_opts.mode != .off) {
                try rn.attachKvO1(io, hsaco_dir, ko_opts, cfg.max_active_seqs, mem_kind);
            }
        }

        if (rn.ranks[0].w.mtp != null) {
            for (rn.ranks) |*rk| {
                rk.w.mtp.?.swap_order = cfg.mtp_swap_order;
            }
        }

        const slots = try allocator.alloc(Slot, cfg.max_active_seqs);
        errdefer allocator.free(slots);
        var alloc_slots: usize = 0;
        errdefer for (0..alloc_slots) |si| slots[si].seq.deinit(allocator);

        for (slots, 0..) |*sl, si| {
            var seq = try runner_mod.allocSeqSlotEx(allocator, device, rn.ranks, cfg.max_seq_len, n_gdp_banks);
            seq.slot_idx = si;
            sl.* = .{ .seq = seq };
            alloc_slots += 1;
        }

        var radix: ?RadixMod.RadixTree = if (cfg.enable_prefix_cache and cfg.max_snapshots > 0)
            RadixMod.RadixTree.initWithLayers(allocator, &.{0})
        else
            null;
        errdefer if (radix) |*rt| rt.deinit();

        const snaps: []GdpSnapSlot = if (radix != null) blk_sn: {
            const s_arr = try allocator.alloc(GdpSnapSlot, cfg.max_snapshots);
            @memset(s_arr, .{});
            break :blk_sn s_arr;
        } else &.{};
        errdefer if (snaps.len > 0) allocator.free(snaps);

        eng.* = .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .info = info,
            .rn = rn,
            .slots = slots,
            .radix = radix,
            .snaps = snaps,
            .active_mtp = (mtp_max_k > 0) and (rn.ranks[0].w.mtp != null),
            .mtp_max_k = if (rn.ranks[0].w.mtp != null) mtp_max_k else 0,
            .mtp_k_mode = mtp_k_mode,
        };
        if (eng.rn.ranks.len == 1 and
            (cfg.stage == null or cfg.stage.?.pp_world == 1) and
            !eng.rn.isKvO1Tier0Active() and
            eng.device.gfxTarget(eng.rn.ranks[0].dev_idx) != hal.METAL_GFX_TARGET)
        {
            eng.loadSpotlightKernels(io, hsaco_dir) catch |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            };
        }
        if (!cfg.no_vision) {
            if (rn.ranks[0].w.vision) |*vw| {
                eng.vision = try vision_mod.Mistral5Vision.initFromWeights(
                    allocator,
                    io,
                    device,
                    eng.rn.ranks[0].dev_idx,
                    mem_kind,
                    eng.rn.ranks[0].q,
                    &eng.rn.sigs[0],
                    hsaco_dir,
                    vw,
                    eng.rn.ranks[0].w.mc.hidden_size,
                    null,
                );
                eng.vision_cfg = eng.vision.?.cfg;
            }
        }
        if (info.mc.eos_token_id) |eid| eng.eos.set(&.{eid});
        const prof_mode = prof_mod.parseProfModeEnv();
        if (prof_mode != .off) {
            if (prof_mod.ProfSession.init(allocator, device, eng.rn.ranks[0].q, prof_mode)) |p| {
                eng.prof = p;
            } else |_| {}
        }
        return eng;
    }

    pub fn jpegAvailable(self: *const Mistral5Engine) bool {
        return if (self.vcn_ctx) |*vc| vc.probe.hasHardwareJpeg() else false;
    }

    pub fn attachVcn(self: *Mistral5Engine, drm_render_minor: u32) !void {
        if (self.vcn_ctx != null) return;
        if (!self.cfg.has_vcn_jpeg) return error.VcnJpegUnavailable;
        var ctx = try vcn.VcnContext.openForRenderMinor(self.allocator, drm_render_minor);
        if (!ctx.hasHardwareJpeg()) {
            ctx.deinit();
            return error.VcnJpegUnavailable;
        }
        self.vcn_ctx = ctx;
        errdefer {
            if (self.vcn_ctx) |*vc| vc.deinit();
            self.vcn_ctx = null;
        }
        var pool = try vcn_pool_mod.VcnVisionPool.init(self.device, self.rn.ranks[0].dev_idx);
        pool.setMaxSlotDstBytes(vcn_pool_mod.VcnVisionPool.maxSlotDstBytesForBudget(
            vision_mod.MAX_STAGE_DIM,
            vision_mod.MAX_STAGE_PIXELS,
        ));
        self.vcn_pool = pool;
    }

    pub fn deinit(self: *Mistral5Engine) void {
        if (self.radix) |*rt| {
            _ = rt.clearUniformAll(self.rn.uniformBlockPool());
            rt.deinit();
            self.radix = null;
        }
        if (self.snaps.len > 0) {
            for (self.snaps) |*sp| {
                for (0..self.rn.ranks.len) |ri| {
                    if (sp.rank_bufs[ri].len > 0) self.allocator.free(sp.rank_bufs[ri]);
                }
            }
            self.allocator.free(self.snaps);
            self.snaps = &.{};
        }
        if (self.total_radix_hits > 0 or self.total_radix_evictions > 0) {
            std.debug.print(
                "[hix2-mistral5] prefix_cache: radix_hit_blocks={d} radix_evicted_blocks={d}\n",
                .{ self.total_radix_hits, self.total_radix_evictions },
            );
        }
        if (self.rn.ranks.len > 0) {
            if (self.rn.ranks[0].dsa_kv_stream) |*ds| {
                if (ds.snapshotStats()) |st| {
                    std.debug.print(
                        "[hix2-mistral5] dsa_kvstream rank0: slots={d}/{d} lookups={d} hits={d} misses={d} placed={d} hit_rate={d:.4} overflow={} max_ws_blocks={d}\n",
                        .{ ds.cfg.n_ring_slots, ds.cfg.n_host_blocks, st.total_lookups, st.total_hits, st.total_misses, st.total_placed, st.hitRate(), st.any_overflow, st.max_working_set_blocks },
                    );
                } else |_| {}
            }
        }
        if (self.prof) |p| {
            p.deinit(true);
            self.prof = null;
        }
        if (self.spotlight_head) |*sh| sh.deinit();
        if (self.vcn_pool) |*vp| {
            vp.deinit(if (self.vcn_ctx) |*vc| vc else null, self.rn.ranks[0].q);
            self.vcn_pool = null;
        }
        if (self.vcn_ctx) |*vc| {
            vc.deinit();
            self.vcn_ctx = null;
        }
        if (self.vision) |*v| {
            v.deinit();
            self.vision = null;
        }
        for (self.waiting.items) |wr| {
            self.allocator.free(wr.prompt_tokens);
            if (wr.vis_emb.len > 0) self.allocator.free(wr.vis_emb);
            if (wr.vis_dst_pos.len > 0) self.allocator.free(wr.vis_dst_pos);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| {
            sl.freeVision(self.allocator);
            sl.history.deinit(self.allocator);
            sl.seq.deinit(self.allocator);
        }
        self.allocator.free(self.slots);
        self.rn.deinit();
        self.allocator.destroy(self);
    }

    fn isEos(self: *const Mistral5Engine, sl: *const Slot, tok: u32) bool {
        return self.eos.contains(sl.eos_token_id, tok);
    }

    fn emitToken(self: *Mistral5Engine, sl: *Slot, tok: u32) !void {
        try sl.history.append(self.allocator, tok);
        sl.generated_count += 1;
        const stop_eos = self.isEos(sl, tok);
        const hit_len = (sl.generated_count >= sl.sampling.max_tokens) or (sl.history.items.len >= self.cfg.max_seq_len);
        const finished = stop_eos or hit_len;
        const reason: []const u8 = if (stop_eos) "stop" else if (hit_len) "length" else "";

        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .emit_text = !stop_eos,
            .finished = finished,
            .finish_reason = reason,
            .prompt_tokens = sl.orig_prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
        if (finished) {
            try self.rn.releaseSeqBlocks(&sl.seq);
            sl.freeVision(self.allocator);
            sl.in_use = false;
            sl.has_draft = false;
            sl.num_drafts = 0;
            self.total_requests_completed += 1;
        }
    }

    fn extraBlocksForLen(owned_blocks: usize, max_seq_len: u32, end_pos: u32) u32 {
        const clamped = @min(max_seq_len, end_pos);
        const req_blks = std.math.divCeil(u32, clamped, types.KV_BLOCK_SIZE) catch unreachable;
        return req_blks -| @as(u32, @intCast(owned_blocks));
    }

    fn extraBlocksForEndPos(seq: *const types.SeqSlot, max_seq_len: u32, end_pos: u32) u32 {
        return extraBlocksForLen(seq.blocks.items.len, max_seq_len, end_pos);
    }

    fn evictRadixLru(self: *Mistral5Engine, target_blocks: usize) usize {
        if (target_blocks == 0) return 0;
        const rt = if (self.radix) |*r| r else return 0;
        var released_snaps = std.ArrayList(u32).empty;
        defer released_snaps.deinit(self.allocator);
        const freed = rt.evictUniformLru(self.rn.uniformBlockPool(), target_blocks, &released_snaps, self.allocator);
        for (released_snaps.items) |ss| {
            if (ss < self.snaps.len) self.snaps[ss].used = false;
        }
        self.total_radix_evictions += freed;
        return freed;
    }

    fn allocOrRecycleSnapSlot(self: *Mistral5Engine) !?u32 {
        if (self.snaps.len == 0) return null;
        var pick: ?u32 = null;
        for (self.snaps, 0..) |*sp, idx| {
            if (!sp.used) {
                pick = @intCast(idx);
                break;
            }
        }
        if (pick == null) {
            var oldest_idx: u32 = 0;
            var oldest_seq: u64 = self.snaps[0].last_used_seq;
            for (self.snaps[1..], 1..) |*sp, idx| {
                if (sp.last_used_seq < oldest_seq) {
                    oldest_seq = sp.last_used_seq;
                    oldest_idx = @intCast(idx);
                }
            }
            if (self.radix) |*rt| rt.detachSnapshotSlot(oldest_idx);
            self.snaps[oldest_idx].used = false;
            pick = oldest_idx;
        }
        const ss = pick.?;
        const sp = &self.snaps[ss];
        if (self.slots.len > 0) {
            const need_bytes = self.slots[0].seq.ranks[0].gdp_bank_bytes;
            for (0..self.rn.ranks.len) |ri| {
                if (sp.rank_bufs[ri].len < need_bytes) {
                    if (sp.rank_bufs[ri].len > 0) self.allocator.free(sp.rank_bufs[ri]);
                    sp.rank_bufs[ri] = try self.allocator.alloc(u8, need_bytes);
                }
            }
        }
        self.snap_lru_clock += 1;
        sp.used = true;
        sp.last_used_seq = self.snap_lru_clock;
        return ss;
    }

    fn nextPrefillCheckpoint(self: *const Mistral5Engine, sl: *const Slot) ?usize {
        if (self.radix == null or sl.prompt_len <= types.KV_BLOCK_SIZE) return null;
        const end_boundary = ((sl.prompt_len - 1) / types.KV_BLOCK_SIZE) * types.KV_BLOCK_SIZE;
        if (sl.processed_pos >= end_boundary) return null;
        const stride: usize = @max(@as(usize, types.KV_BLOCK_SIZE), self.cfg.max_chunk);
        var best: usize = end_boundary;
        const next_stride = ((sl.processed_pos / stride) + 1) * stride;
        if (next_stride > sl.processed_pos and next_stride < best) {
            best = next_stride;
        }
        return best;
    }

    fn shouldCapturePrefillCheckpoint(self: *const Mistral5Engine, sl: *const Slot, is_last: bool) bool {
        if (self.radix == null) return false;
        if (sl.processed_pos <= sl.last_captured_prefix_pos) return false;
        if (sl.processed_pos % types.KV_BLOCK_SIZE != 0) return false;
        if (is_last) return true;
        if (sl.prompt_len > types.KV_BLOCK_SIZE) {
            const end_boundary = ((sl.prompt_len - 1) / types.KV_BLOCK_SIZE) * types.KV_BLOCK_SIZE;
            if (sl.processed_pos == end_boundary) return true;
        }
        const stride: usize = @max(@as(usize, types.KV_BLOCK_SIZE), self.cfg.max_chunk);
        return (sl.processed_pos % stride == 0);
    }

    fn effectiveSteerCacheSalt(self: *const Mistral5Engine, req_alpha: ?f32) u128 {
        const st = if (self.rn.steer) |*s| s else return 0;
        return st.cacheSalt(req_alpha, null);
    }

    fn steerSaltMatchesSnap(self: *const Mistral5Engine, snap_slot_opt: ?u32, salt: u128) bool {
        const ss = snap_slot_opt orelse return false;
        if (ss >= self.snaps.len or !self.snaps[ss].used) return false;
        if (self.rn.steer == null) return true;
        return self.snaps[ss].steer_cache_salt == salt;
    }

    fn captureRadixPrefix(self: *Mistral5Engine, sl: *Slot) !void {
        const rt = if (self.radix) |*r| r else return;
        const pos = sl.seq.pos;
        if (pos <= sl.last_captured_prefix_pos) return;
        if (pos % types.KV_BLOCK_SIZE != 0) return;
        if (sl.history.items.len < pos) return;

        const steer_salt = self.effectiveSteerCacheSalt(sl.sampling.steer_alpha);
        const prefix_toks = sl.history.items[0..pos];
        const existing = rt.matchPrefixSalted(prefix_toks, steer_salt);
        if (existing.matched_tokens == pos and existing.snapshot_tokens == pos and self.steerSaltMatchesSnap(existing.snapshot_slot, steer_salt)) {
            if (existing.snapshot_slot) |old_ss| {
                if (old_ss < self.snaps.len and self.snaps[old_ss].used) {
                    self.snap_lru_clock += 1;
                    self.snaps[old_ss].last_used_seq = self.snap_lru_clock;
                    sl.last_captured_prefix_pos = pos;
                    return;
                }
            }
        }

        const ss = (try self.allocOrRecycleSnapSlot()) orelse return;
        self.snaps[ss].steer_cache_salt = steer_salt;
        try self.rn.syncAll();
        try self.rn.captureGdpSnapshot(&sl.seq, self.snaps[ss].rank_bufs[0..self.rn.ranks.len]);
        const n_blks = pos / types.KV_BLOCK_SIZE;
        _ = try rt.insertUniformBlocksSalted(self.rn.uniformBlockPool(), sl.seq.blocks.items[0..n_blks], prefix_toks, ss, steer_salt);
        sl.last_captured_prefix_pos = pos;
    }

    fn admitWaiting(self: *Mistral5Engine) !void {
        while (self.waiting.items.len > 0) {
            const is_kvo1_tier0 = types.isKvO1Tier0Active(self.cfg.kv_o1);
            var free_slot: ?*Slot = null;
            var reserved_active_blks: u32 = 0;
            for (self.slots) |*sl| {
                if (!sl.in_use) {
                    if (free_slot == null) free_slot = sl;
                } else if (is_kvo1_tier0) {
                    const per_seq = self.cfg.kv_o1.?.perSeqTier0Blocks(self.cfg.max_chunk);
                    reserved_active_blks +|= per_seq -| @as(u32, @intCast(sl.seq.blocks.items.len));
                } else {
                    const target_end: u32 = @intCast(@min(
                        @as(usize, self.cfg.max_seq_len),
                        @max(sl.prompt_len + 1, sl.processed_pos + 2),
                    ));
                    reserved_active_blks +|= extraBlocksForEndPos(&sl.seq, self.cfg.max_seq_len, target_end);
                }
            }
            const sl = free_slot orelse break;
            const wr0 = self.waiting.items[0];
            const min_need: u32 = if (is_kvo1_tier0)
                @min(self.cfg.max_seq_len, @as(u32, @intCast(@min(wr0.prompt_tokens.len + 1, self.cfg.kv_o1.?.perSeqTier0Blocks(self.cfg.max_chunk) * types.KV_BLOCK_SIZE))))
            else
                @min(self.cfg.max_seq_len, @as(u32, @intCast(wr0.prompt_tokens.len + 1)));
            const need_blks: u32 = if (is_kvo1_tier0)
                self.cfg.kv_o1.?.perSeqTier0Blocks(self.cfg.max_chunk)
            else
                std.math.divCeil(u32, min_need, types.KV_BLOCK_SIZE) catch unreachable;
            const max_usable_blks: usize = if (wr0.prompt_tokens.len > 1)
                (wr0.prompt_tokens.len - 1) / types.KV_BLOCK_SIZE
            else
                0;

            try self.rn.releaseSeqBlocks(&sl.seq);
            var matched_snap_slot: ?u32 = null;
            var matched_snap_tokens: usize = 0;
            var matched_blocks: usize = 0;
            if (self.radix) |*rt| {
                if (max_usable_blks > 0) {
                    const wr_salt = self.effectiveSteerCacheSalt(wr0.sampling.steer_alpha);
                    const mr = try rt.bindPrefixUniformSalted(&sl.seq.blocks, self.allocator, self.rn.uniformBlockPool(), wr0.prompt_tokens, max_usable_blks, wr_salt);
                    if (self.steerSaltMatchesSnap(mr.snapshot_slot, wr_salt)) {
                        if (mr.snapshot_slot) |ss| {
                            if (mr.snapshot_tokens > 0 and ss < self.snaps.len and self.snaps[ss].used) {
                                matched_snap_slot = ss;
                                matched_snap_tokens = mr.snapshot_tokens;
                                matched_blocks = mr.matched_blocks;
                            } else {
                                try self.rn.releaseSeqBlocks(&sl.seq);
                            }
                        } else {
                            try self.rn.releaseSeqBlocks(&sl.seq);
                        }
                    } else {
                        try self.rn.releaseSeqBlocks(&sl.seq);
                    }
                }
            }
            const reusable_blks: u32 = @intCast(sl.seq.blocks.items.len);
            const effective_need = (need_blks -| reusable_blks) +| reserved_active_blks;
            if (self.rn.freeBlocksCount() < effective_need) {
                // Matched prefix blocks are already ref-counted in sl.seq.blocks so eviction only frees other leaves.
                _ = self.evictRadixLru(effective_need - self.rn.freeBlocksCount());
                if (self.rn.freeBlocksCount() < effective_need) {
                    try self.rn.releaseSeqBlocks(&sl.seq);
                    break;
                }
            }

            const wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);

            var restored_tokens: usize = 0;
            if (matched_snap_slot) |ss| {
                self.snap_lru_clock += 1;
                self.snaps[ss].last_used_seq = self.snap_lru_clock;
                sl.seq.pos = @intCast(matched_snap_tokens);
                sl.seq.uploaded_blocks = 0;
                try self.rn.restoreGdpSnapshot(&sl.seq, self.snaps[ss].rank_bufs[0..self.rn.ranks.len]);
                restored_tokens = matched_snap_tokens;
                self.total_radix_hits += matched_blocks;
            } else {
                try runner_mod.resetSeqSlot(self.allocator, self.device, self.rn.ranks, &sl.seq);
            }
            try self.rn.resetKvO1Slot(sl.seq.slot_idx);
            try self.rn.ensureSeqBlocks(&sl.seq, min_need);
            sl.freeVision(self.allocator);
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.vis_emb = wr.vis_emb;
            sl.vis_dst_pos = wr.vis_dst_pos;
            sl.sampling = wr.sampling;
            sl.seq.steer_alpha = wr.sampling.steer_alpha;
            sl.eos_token_id = wr.eos_token_id;
            sl.orig_prompt_len = wr.orig_prompt_len;
            sl.prompt_len = wr.prompt_tokens.len;
            sl.processed_pos = restored_tokens;
            sl.cached_prompt_tokens = @min(restored_tokens, wr.orig_prompt_len);
            sl.last_captured_prefix_pos = restored_tokens;
            sl.generated_count = wr.prior_generated;
            sl.pending_tok = 0;
            sl.has_draft = false;
            sl.mtp_kv_valid = true;
            sl.draft_toks = @splat(0);
            sl.num_drafts = 0;
            sl.mtp_tracker = .{};
        }
    }

    fn randU01(sl: *const Slot) f64 {
        return if (sl.sampling.temperature > 0.0)
            @floatCast(util.sampling.randU01FromSeed(sl.sampling.seed, sl.generated_count))
        else
            0.0;
    }

    fn sampleSingleRow(self: *Mistral5Engine, sl: *const Slot, row_idx: u32) !u32 {
        return self.rn.sampleStepTokenHost(row_idx, sl.sampling, randU01(sl));
    }

    pub fn tryReserveExtraBlocks(need: u32, reserved_blocks: *u32, free_blocks: u32) bool {
        if (need == 0) return true;
        const total_need = reserved_blocks.* +| need;
        if (total_need > free_blocks) return false;
        reserved_blocks.* = total_need;
        return true;
    }

    fn ensureExtraBlocksWithReserve(
        self: *Mistral5Engine,
        seq: *types.SeqSlot,
        end_pos: u32,
        reserved_blocks: *u32,
    ) bool {
        if (end_pos > self.cfg.max_seq_len) return false;
        const need = extraBlocksForEndPos(seq, self.cfg.max_seq_len, end_pos);
        if (need == 0) return true;
        const total_need = reserved_blocks.* +| need;
        var free_rem = self.rn.freeBlocksCount();
        if (total_need > free_rem) {
            _ = self.evictRadixLru(total_need - free_rem);
            free_rem = self.rn.freeBlocksCount();
        }
        return tryReserveExtraBlocks(need, reserved_blocks, free_rem);
    }

    fn ensureExtraBlocksOrEvict(self: *Mistral5Engine, seq: *types.SeqSlot, end_pos: u32) bool {
        var reserved: u32 = 0;
        return self.ensureExtraBlocksWithReserve(seq, end_pos, &reserved);
    }

    const SlotMtpPlan = struct {
        k_next: u32,
        sync_only: bool,
    };

    /// Determine per-slot draft count `k_next` and whether a zero-K pause must
    /// keep `mtp_layers.0` KV synchronized (`sync_only`) so future steps can
    /// resume drafting once concurrency drops or the radix boundary clears.
    pub fn planSlotMtpState(
        active_mtp: bool,
        mtp_max_k: u32,
        mtp_kv_valid: bool,
        sampling: util.sampling.SamplingParams,
        max_seq_len: usize,
        seq_pos: u32,
        generated_count: usize,
        last_captured_prefix_pos: usize,
        has_radix: bool,
        mtp_k_mode: spec.MtpStepsMode,
        max_m_cap: u32,
        alpha_ema: f64,
        batch_size: usize,
        batch_sync_eligible: bool,
        batch_draft_eligible: bool,
    ) SlotMtpPlan {
        if (!batch_sync_eligible or !active_mtp or mtp_max_k == 0 or !mtp_kv_valid) {
            return .{ .k_next = 0, .sync_only = false };
        }
        if (sampling.temperature > 0.0 or sampling.top_k == 1 or sampling.top_p < 1.0) {
            return .{ .k_next = 0, .sync_only = false };
        }
        const seq_room: usize = max_seq_len -| (@as(usize, seq_pos) + 1);
        const gen_room: usize = sampling.max_tokens -| generated_count;
        const max_room = @min(seq_room, gen_room);
        if (max_room <= 1) return .{ .k_next = 0, .sync_only = false };
        if (!batch_draft_eligible) {
            return .{ .k_next = 0, .sync_only = true };
        }
        const radix_dist = radixDistToNextCheckpoint(seq_pos, last_captured_prefix_pos, has_radix);
        const k_next = MtpSlotTracker.selectK(
            mtp_k_mode,
            batch_size,
            mtp_max_k,
            max_m_cap,
            alpha_ema,
            max_room,
            radix_dist,
        );
        return .{
            .k_next = k_next,
            .sync_only = (k_next == 0),
        };
    }

    fn planSlotMtp(
        self: *const Mistral5Engine,
        sl: *const Slot,
        batch_size: usize,
        batch_sync_eligible: bool,
        batch_draft_eligible: bool,
    ) SlotMtpPlan {
        return planSlotMtpState(
            self.active_mtp,
            self.mtp_max_k,
            sl.mtp_kv_valid,
            sl.sampling,
            self.cfg.max_seq_len,
            sl.seq.pos,
            sl.generated_count,
            sl.last_captured_prefix_pos,
            self.radix != null,
            self.mtp_k_mode,
            self.rn.max_m,
            sl.mtp_tracker.alpha_ema,
            batch_size,
            batch_sync_eligible,
            batch_draft_eligible,
        );
    }

    fn runExtraMultiSeqDraftSteps(
        self: *Mistral5Engine,
        mode: aql_graph.GraphCaptureMode,
        m_active: usize,
        active_slots: []const *Slot,
        active_k_target: []u32,
        prev_stream_row: []u32,
        init_prev_total_rows: u32,
        any_replayed: ?*bool,
    ) !void {
        var prev_total_rows: u32 = init_prev_total_rows;
        var step_k: u32 = 1;
        while (step_k < types.MAX_MTP_K) : (step_k += 1) {
            var sub_indices: [8]usize = undefined;
            var sub_seq_ptrs: [8]*types.SeqSlot = undefined;
            var sub_pos: [8]u32 = undefined;
            var sub_src_offs: [8]u32 = undefined;
            var sub_toks: [8][1]u32 = undefined;
            var sub_tok_slices: [8][]const u32 = undefined;
            var sub_draft_out: [8]u32 = undefined;
            var m_sub: usize = 0;
            var step_reserved_blocks: u32 = 0;

            for (0..m_active) |idx| {
                if (active_k_target[idx] <= step_k) continue;
                const sl = active_slots[idx];
                if (!self.ensureExtraBlocksWithReserve(&sl.seq, sl.seq.pos + step_k, &step_reserved_blocks)) {
                    // Cap target so subsequent step_k iterations retain the shorter prefix.
                    active_k_target[idx] = step_k;
                    continue;
                }
                sub_indices[m_sub] = idx;
                sub_seq_ptrs[m_sub] = &sl.seq;
                sub_pos[m_sub] = sl.seq.pos - 1 + step_k;
                sub_src_offs[m_sub] = prev_stream_row[idx];
                sub_toks[m_sub][0] = sl.draft_toks[step_k - 1];
                sub_tok_slices[m_sub] = &sub_toks[m_sub];
                m_sub += 1;
            }
            if (m_sub == 0) break;

            var step_sink = try aql_graph.GraphCaptureSink.init(mode, true);
            const step_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &step_sink else null;
            try self.rn.forwardMtpMultiSeqEx(
                prev_total_rows,
                sub_seq_ptrs[0..m_sub],
                sub_pos[0..m_sub],
                sub_src_offs[0..m_sub],
                sub_tok_slices[0..m_sub],
                .from_mtp_stream,
                sub_draft_out[0..m_sub],
                step_sink_ptr,
                true,
            );
            if (any_replayed) |rep| rep.* = rep.* and step_sink.replayed;
            for (0..m_sub) |si| {
                const idx = sub_indices[si];
                const sl = active_slots[idx];
                sl.draft_toks[step_k] = sub_draft_out[si];
                sl.num_drafts = step_k + 1;
                prev_stream_row[idx] = @intCast(si);
            }
            prev_total_rows = @intCast(m_sub);
        }
    }

    fn runPrefillChunk(self: *Mistral5Engine, sl: *Slot, chunk_cap: u32) !void {
        const rem = sl.prompt_len - sl.processed_pos;
        var chunk: usize = @min(@as(usize, @min(self.cfg.max_chunk, chunk_cap)), rem);
        if (self.nextPrefillCheckpoint(sl)) |cp| {
            if (cp > sl.processed_pos and cp - sl.processed_pos < chunk) {
                chunk = cp - sl.processed_pos;
            }
        }
        const start_pos: u32 = @intCast(sl.processed_pos);
        const is_last = (sl.processed_pos + chunk == sl.prompt_len);
        const want_logits = is_last and (sl.sampling.max_tokens > 0);
        const toks = sl.history.items[sl.processed_pos..][0..chunk];

        const seqs = [_]*types.SeqSlot{&sl.seq};
        const tps = [_][]const u32{toks};
        const H_dim: usize = self.info.mc.hidden_size;

        // Slice any pre-computed vision embeddings overlapping [start_pos .. start_pos + chunk)
        var vis_lo: usize = 0;
        var vis_hi: usize = 0;
        while (vis_lo < sl.vis_dst_pos.len and sl.vis_dst_pos[vis_lo] < start_pos) vis_lo += 1;
        vis_hi = vis_lo;
        const end_pos: u32 = start_pos + @as(u32, @intCast(chunk));
        while (vis_hi < sl.vis_dst_pos.len and sl.vis_dst_pos[vis_hi] < end_pos) vis_hi += 1;

        var local_pos_stack: [512]u32 = undefined;
        var local_pos_heap: ?[]u32 = null;
        defer if (local_pos_heap) |h| self.allocator.free(h);
        var vis_override: ?runner_mod.VisionEmbedInject = null;
        if (vis_hi > vis_lo) {
            const cnt = vis_hi - vis_lo;
            const lpos = if (cnt <= local_pos_stack.len) local_pos_stack[0..cnt] else blk_lp: {
                local_pos_heap = try self.allocator.alloc(u32, cnt);
                break :blk_lp local_pos_heap.?;
            };
            for (sl.vis_dst_pos[vis_lo..vis_hi], 0..) |gp, i| {
                lpos[i] = gp - start_pos;
            }
            vis_override = .{
                .vis_emb_f16 = sl.vis_emb[vis_lo * H_dim .. vis_hi * H_dim],
                .vis_positions = lpos,
            };
        }

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        if (self.prof) |p| p.beginKernelTraceStep();
        errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
        try self.rn.forwardTokensEx(&seqs, &tps, false, want_logits, null, vis_override);

        var y0: u32 = 0;
        if (want_logits) {
            y0 = try self.sampleSingleRow(sl, 0);
        } else {
            try self.rn.syncAll();
        }
        if (self.prof) |p| {
            p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, 0, 0, 1, chunk, false, false, false, 0);
        }

        var have_mtp_pending = false;
        // Populate MTP DSA KV cache across the prompt chunk when MTP is enabled
        if (self.active_mtp and (sl.sampling.max_tokens > 0)) {
            const need_pending = (start_pos > 0) and sl.seq.has_mtp_pending;
            const dst_off: u32 = if (need_pending) 1 else 0;
            try self.rn.captureBaseStreamsForMtp(&sl.seq, @intCast(chunk), dst_off, false);
            if (need_pending) {
                _ = try self.rn.forwardMtpBatchEx(&sl.seq, toks, start_pos - 1, true, false, false, null, vis_override);
            } else if (chunk > 1) {
                var mtp_vis_override: ?runner_mod.VisionEmbedInject = null;
                var mtp_pos_stack: [512]u32 = undefined;
                var mtp_pos_heap: ?[]u32 = null;
                defer if (mtp_pos_heap) |mh| self.allocator.free(mh);
                if (vis_override) |vo| {
                    var skip0: usize = 0;
                    if (vo.vis_positions.len > 0 and vo.vis_positions[0] == 0) skip0 = 1;
                    const rem_cnt = vo.vis_positions.len - skip0;
                    if (rem_cnt > 0) {
                        const mlpos = if (rem_cnt <= mtp_pos_stack.len) mtp_pos_stack[0..rem_cnt] else blk_mp: {
                            mtp_pos_heap = try self.allocator.alloc(u32, rem_cnt);
                            break :blk_mp mtp_pos_heap.?;
                        };
                        for (vo.vis_positions[skip0..], 0..) |lp, i| {
                            mlpos[i] = lp - 1;
                        }
                        mtp_vis_override = .{
                            .vis_emb_f16 = vo.vis_emb_f16[skip0 * H_dim ..],
                            .vis_positions = mlpos,
                        };
                    }
                }
                _ = try self.rn.forwardMtpBatchEx(&sl.seq, toks[1..], start_pos, false, false, false, null, mtp_vis_override);
            }
            const last_scratch_row: u32 = dst_off + @as(u32, @intCast(chunk)) - 1;
            try self.rn.saveMtpPendingFromScratch(&sl.seq, last_scratch_row);
            have_mtp_pending = true;
        }

        sl.seq.pos = end_pos;
        sl.processed_pos += chunk;
        self.total_prefill_tokens_computed += chunk;

        if (self.shouldCapturePrefillCheckpoint(sl, is_last)) {
            try self.captureRadixPrefix(sl);
        }

        if (!is_last) return;
        if (sl.sampling.max_tokens == 0) {
            try self.rn.releaseSeqBlocks(&sl.seq);
            try self.deltas.append(self.allocator, .{
                .req_id = sl.req_id,
                .token_id = 0,
                .emit_text = false,
                .finished = true,
                .finish_reason = "length",
                .prompt_tokens = sl.orig_prompt_len,
                .completion_tokens = 0,
                .cached_prompt_tokens = sl.cached_prompt_tokens,
            });
            sl.freeVision(self.allocator);
            sl.in_use = false;
            sl.has_draft = false;
            sl.num_drafts = 0;
            self.total_requests_completed += 1;
            return;
        }

        sl.pending_tok = y0;
        try self.emitToken(sl, y0);
        if (!sl.in_use) return;

        sl.has_draft = false;
        sl.num_drafts = 0;
        if (have_mtp_pending and want_logits) {
            const plan = self.planSlotMtp(sl, 1, true, true);
            const k_init = plan.k_next;
            if ((k_init > 0 or plan.sync_only) and self.ensureExtraBlocksOrEvict(&sl.seq, end_pos)) {
                const d0 = try self.rn.forwardMtpDraftStepEx(&sl.seq, 0, y0, end_pos - 1, .from_pending_h, null, k_init > 0);
                sl.mtp_kv_valid = true;
                if (k_init > 0) {
                    sl.draft_toks[0] = d0;
                    sl.num_drafts = 1;
                    sl.has_draft = true;
                    var step_k: u32 = 1;
                    while (step_k < k_init) : (step_k += 1) {
                        if (!self.ensureExtraBlocksOrEvict(&sl.seq, end_pos + step_k)) break;
                        const dk = try self.rn.forwardMtpDraftStepEx(&sl.seq, 0, sl.draft_toks[step_k - 1], end_pos - 1 + step_k, .from_mtp_stream, null, true);
                        sl.draft_toks[step_k] = dk;
                        sl.num_drafts = step_k + 1;
                    }
                }
                self.rn.rewindSeqBlocks(&sl.seq, end_pos + sl.num_drafts);
            } else {
                sl.mtp_kv_valid = false;
            }
        }
    }

    fn runMtpVerifyStep(self: *Mistral5Engine, sl: *Slot) !void {
        const mode: aql_graph.GraphCaptureMode = if (self.cfg.enforce_zero_eager_decode)
            .strict_zero_eager
        else
            .allow_eager_fallback;
        var capture_sink = try aql_graph.GraphCaptureSink.init(mode, true);

        const base_pos = sl.seq.pos;
        const base_bank = sl.seq.active_bank;
        const k_cap: u32 = @max(@as(u32, 1), @min(self.rn.max_m -| 1, types.MAX_MTP_K));
        const k: u32 = @min(@max(@as(u32, 1), sl.num_drafts), k_cap);
        const m_verify: u32 = 1 + k;

        var verify_toks: [1 + types.MAX_MTP_K]u32 = undefined;
        verify_toks[0] = sl.pending_tok;
        for (0..k) |j| verify_toks[1 + j] = sl.draft_toks[j];

        const seqs = [_]*types.SeqSlot{&sl.seq};
        const tps = [_][]const u32{verify_toks[0..m_verify]};

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        if (self.prof) |p| p.beginKernelTraceStep();
        errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
        try self.rn.forwardTokens(&seqs, &tps, true, true, &capture_sink);

        var targets: [1 + types.MAX_MTP_K]u32 = undefined;
        try self.rn.argmaxStepTokens(m_verify, targets[0..m_verify]);
        if (self.prof) |p| {
            p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, 0, 1, 0, 0, false, capture_sink.replayed, false, 0);
        }
        self.total_decode_steps += 1;
        self.total_mtp_steps += 1;
        self.total_mtp_drafted += k;

        var n_acc: u32 = 0;
        while (n_acc < k) : (n_acc += 1) {
            if (targets[n_acc] != verify_toks[1 + n_acc]) break;
        }
        const next_tok = targets[n_acc];

        self.total_mtp_accepted += n_acc;
        sl.mtp_tracker.observe(n_acc, k);

        const new_pos = base_pos + 1 + n_acc;
        sl.seq.pos = new_pos;
        sl.seq.active_bank = (base_bank + n_acc) % self.rn.n_gdp_banks;
        sl.processed_pos += 1 + n_acc;
        sl.pending_tok = next_tok;

        var j: u32 = 0;
        while (j < n_acc and sl.in_use) : (j += 1) {
            try self.emitToken(sl, verify_toks[1 + j]);
        }
        if (sl.in_use) {
            try self.emitToken(sl, next_tok);
        }
        if (!sl.in_use) return;

        if (self.radix != null and sl.seq.pos >= sl.last_captured_prefix_pos + 128 and sl.seq.pos % types.KV_BLOCK_SIZE == 0) {
            try self.captureRadixPrefix(sl);
        }

        sl.has_draft = false;
        sl.num_drafts = 0;
        const plan = self.planSlotMtp(sl, 1, true, true);
        const k_next = plan.k_next;
        if (k_next > 0 or plan.sync_only) {
            var mtp_toks: [1 + types.MAX_MTP_K]u32 = undefined;
            for (0..n_acc) |ti| mtp_toks[ti] = verify_toks[1 + ti];
            mtp_toks[n_acc] = next_tok;

            const t1_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
            if (self.prof) |p| p.beginKernelTraceStep();
            errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
            var mtp_sink = try aql_graph.GraphCaptureSink.init(mode, true);
            const mtp_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &mtp_sink else null;
            const d0 = if (n_acc == 0)
                try self.rn.forwardMtpDraftStepEx(&sl.seq, 0, next_tok, base_pos, .from_wide_streams, mtp_sink_ptr, k_next > 0)
            else
                try self.rn.forwardMtpBatchEx(&sl.seq, mtp_toks[0 .. n_acc + 1], base_pos, false, k_next > 0, true, mtp_sink_ptr, null);
            var any_replayed = mtp_sink.replayed;
            sl.mtp_kv_valid = true;

            if (k_next > 0) {
                sl.draft_toks[0] = d0;
                sl.num_drafts = 1;
                sl.has_draft = true;
                var step_k: u32 = 1;
                while (step_k < k_next) : (step_k += 1) {
                    if (!self.ensureExtraBlocksOrEvict(&sl.seq, new_pos + step_k)) break;
                    var step_sink = try aql_graph.GraphCaptureSink.init(mode, true);
                    const step_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &step_sink else null;
                    const dk = try self.rn.forwardMtpDraftStepEx(&sl.seq, 0, sl.draft_toks[step_k - 1], new_pos - 1 + step_k, .from_mtp_stream, step_sink_ptr, true);
                    any_replayed = any_replayed and step_sink.replayed;
                    sl.draft_toks[step_k] = dk;
                    sl.num_drafts = step_k + 1;
                }
            }
            if (self.prof) |p| {
                p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
                p.recordStepEx(prof_mod.nowMonotonicNs() -| t1_ns, 0, 1, 0, 0, false, any_replayed, false, 0);
            }
        } else {
            sl.mtp_kv_valid = false;
        }
        self.rn.rewindSeqBlocks(&sl.seq, new_pos + sl.num_drafts);
    }

    fn runMtpVerifyBatch(self: *Mistral5Engine, dec: []const *Slot) !void {
        const mode: aql_graph.GraphCaptureMode = if (self.cfg.enforce_zero_eager_decode)
            .strict_zero_eager
        else
            .allow_eager_fallback;
        var capture_sink = try aql_graph.GraphCaptureSink.init(mode, true);

        const n = dec.len;
        var seq_ptrs: [8]*types.SeqSlot = undefined;
        var verify_toks: [8][1 + types.MAX_MTP_K]u32 = undefined;
        var verify_k: [8]u32 = undefined;
        var tok_slices: [8][]const u32 = undefined;
        var base_pos: [8]u32 = undefined;
        var base_bank: [8]u32 = undefined;
        var seq_row_off: [8]u32 = undefined;
        var total_m: u32 = 0;

        for (dec, 0..) |sl, i| {
            const k_i: u32 = @min(@max(@as(u32, 1), sl.num_drafts), types.MAX_MTP_K);
            verify_k[i] = k_i;
            base_pos[i] = sl.seq.pos;
            base_bank[i] = sl.seq.active_bank;
            seq_row_off[i] = total_m;
            seq_ptrs[i] = &sl.seq;
            verify_toks[i][0] = sl.pending_tok;
            for (0..k_i) |j| verify_toks[i][1 + j] = sl.draft_toks[j];
            tok_slices[i] = verify_toks[i][0 .. 1 + k_i];
            total_m += 1 + k_i;
        }

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        if (self.prof) |p| p.beginKernelTraceStep();
        errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
        try self.rn.forwardTokens(seq_ptrs[0..n], tok_slices[0..n], true, true, &capture_sink);

        var targets: [16]u32 = undefined;
        try self.rn.argmaxStepTokens(total_m, targets[0..total_m]);
        if (self.prof) |p| {
            p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, 0, n, 0, 0, false, capture_sink.replayed, false, 0);
        }
        self.total_decode_steps += 1;

        var active_slots: [8]*Slot = undefined;
        var active_seq_ptrs: [8]*types.SeqSlot = undefined;
        var active_pos: [8]u32 = undefined;
        var active_src_offs: [8]u32 = undefined;
        var active_toks: [8][1 + types.MAX_MTP_K]u32 = undefined;
        var active_tok_slices: [8][]const u32 = undefined;
        var active_k_target: [8]u32 = undefined;
        var prev_stream_row: [8]u32 = undefined;
        var m_active: usize = 0;

        for (dec, 0..) |sl, i| {
            const k_i = verify_k[i];
            const row0 = seq_row_off[i];
            var n_acc: u32 = 0;
            while (n_acc < k_i) : (n_acc += 1) {
                if (targets[row0 + n_acc] != verify_toks[i][1 + n_acc]) break;
            }
            const next_tok = targets[row0 + n_acc];
            self.total_mtp_steps += 1;
            self.total_mtp_drafted += k_i;
            self.total_mtp_accepted += n_acc;
            sl.mtp_tracker.observe(n_acc, k_i);

            const new_pos = base_pos[i] + 1 + n_acc;
            sl.seq.pos = new_pos;
            sl.seq.active_bank = (base_bank[i] + n_acc) % self.rn.n_gdp_banks;
            sl.processed_pos += 1 + n_acc;
            sl.pending_tok = next_tok;

            var j: u32 = 0;
            while (j < n_acc and sl.in_use) : (j += 1) {
                try self.emitToken(sl, verify_toks[i][1 + j]);
            }
            if (sl.in_use) {
                try self.emitToken(sl, next_tok);
            }
            if (!sl.in_use) continue;

            if (self.radix != null and sl.seq.pos >= sl.last_captured_prefix_pos + 128 and sl.seq.pos % types.KV_BLOCK_SIZE == 0) {
                try self.captureRadixPrefix(sl);
            }

            sl.has_draft = false;
            sl.num_drafts = 0;
            const plan = self.planSlotMtp(sl, n, true, self.rn.m5_batch_mtp and self.rn.m5_gdp_split);
            const k_target = plan.k_next;
            if (k_target > 0 or plan.sync_only) {
                active_slots[m_active] = sl;
                active_seq_ptrs[m_active] = &sl.seq;
                active_pos[m_active] = base_pos[i];
                active_src_offs[m_active] = row0;
                for (0..n_acc) |ti| active_toks[m_active][ti] = verify_toks[i][1 + ti];
                active_toks[m_active][n_acc] = next_tok;
                active_tok_slices[m_active] = active_toks[m_active][0 .. n_acc + 1];
                active_k_target[m_active] = k_target;
                prev_stream_row[m_active] = @intCast(m_active);
                m_active += 1;
            } else {
                sl.mtp_kv_valid = false;
                self.rn.rewindSeqBlocks(&sl.seq, new_pos);
            }
        }

        if (m_active > 0) {
            const t1_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
            if (self.prof) |p| p.beginKernelTraceStep();
            errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
            var mtp_sink = try aql_graph.GraphCaptureSink.init(mode, true);
            const mtp_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &mtp_sink else null;
            var any_want_draft = false;
            for (active_k_target[0..m_active]) |kt| {
                if (kt > 0) {
                    any_want_draft = true;
                    break;
                }
            }
            var draft_out: [8]u32 = undefined;
            try self.rn.forwardMtpMultiSeqEx(
                total_m,
                active_seq_ptrs[0..m_active],
                active_pos[0..m_active],
                active_src_offs[0..m_active],
                active_tok_slices[0..m_active],
                .from_wide_streams,
                draft_out[0..m_active],
                mtp_sink_ptr,
                any_want_draft,
            );
            var any_replayed = mtp_sink.replayed;
            for (0..m_active) |idx| {
                const sl = active_slots[idx];
                sl.mtp_kv_valid = true;
                if (active_k_target[idx] > 0) {
                    sl.draft_toks[0] = draft_out[idx];
                    sl.num_drafts = 1;
                    sl.has_draft = true;
                }
            }

            try self.runExtraMultiSeqDraftSteps(
                mode,
                m_active,
                active_slots[0..m_active],
                active_k_target[0..m_active],
                prev_stream_row[0..m_active],
                @intCast(m_active),
                &any_replayed,
            );

            if (self.prof) |p| {
                p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
                p.recordStepEx(prof_mod.nowMonotonicNs() -| t1_ns, 0, m_active, 0, 0, false, any_replayed, false, 0);
            }
            for (0..m_active) |idx| {
                const sl = active_slots[idx];
                self.rn.rewindSeqBlocks(&sl.seq, sl.seq.pos + sl.num_drafts);
            }
        }
    }

    fn runDecodeBatch(self: *Mistral5Engine, dec: []const *Slot) !void {
        const mode: aql_graph.GraphCaptureMode = if (self.cfg.enforce_zero_eager_decode)
            .strict_zero_eager
        else
            .allow_eager_fallback;
        var capture_sink = try aql_graph.GraphCaptureSink.init(mode, true);

        const n = dec.len;
        var seq_ptrs: [max_batch_slots]*types.SeqSlot = undefined;
        var tok_vals: [max_batch_slots][1]u32 = undefined;
        var tok_slices: [max_batch_slots][]const u32 = undefined;
        var all_greedy = true;

        for (dec, 0..) |sl, i| {
            seq_ptrs[i] = &sl.seq;
            tok_vals[i][0] = sl.pending_tok;
            tok_slices[i] = &tok_vals[i];
            if (sl.sampling.temperature > 0.0 or sl.sampling.top_k == 1 or sl.sampling.top_p < 1.0) {
                all_greedy = false;
            }
        }

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        if (self.prof) |p| p.beginKernelTraceStep();
        errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
        try self.rn.forwardTokens(seq_ptrs[0..n], tok_slices[0..n], true, true, &capture_sink);

        var out_toks: [max_batch_slots]u32 = @splat(0);
        if (all_greedy) {
            try self.rn.argmaxStepTokens(@intCast(n), out_toks[0..n]);
        } else {
            for (dec, 0..) |sl, i| {
                out_toks[i] = try self.sampleSingleRow(sl, @intCast(i));
            }
        }
        if (self.prof) |p| {
            p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, 0, n, 0, 0, false, capture_sink.replayed, false, 0);
        }
        self.total_decode_steps += 1;

        var active_slots: [8]*Slot = undefined;
        var active_seq_ptrs: [8]*types.SeqSlot = undefined;
        var active_pos: [8]u32 = undefined;
        var active_src_offs: [8]u32 = undefined;
        var active_toks: [8][1]u32 = undefined;
        var active_tok_slices: [8][]const u32 = undefined;
        var active_k_target: [8]u32 = undefined;
        var prev_stream_row: [8]u32 = undefined;
        var m_active: usize = 0;

        for (dec, 0..) |sl, i| {
            const old_pos = sl.seq.pos;
            sl.seq.pos += 1;
            sl.processed_pos += 1;
            const nxt = out_toks[i];
            sl.pending_tok = nxt;
            sl.has_draft = false;
            sl.num_drafts = 0;

            try self.emitToken(sl, nxt);
            if (!sl.in_use) continue;

            if (self.radix != null and sl.seq.pos >= sl.last_captured_prefix_pos + 128 and sl.seq.pos % types.KV_BLOCK_SIZE == 0) {
                try self.captureRadixPrefix(sl);
            }

            const batch_sync_eligible = (n <= 8);
            const batch_draft_eligible = (n == 1) or (n <= 8 and self.rn.m5_batch_mtp and self.rn.m5_gdp_split and (2 * n) <= self.rn.max_m);
            const plan = self.planSlotMtp(sl, n, batch_sync_eligible, batch_draft_eligible);
            const k_next = plan.k_next;
            if (k_next > 0 or plan.sync_only) {
                if (n == 1 or !self.rn.m5_batch_mtp) {
                    var mtp_sink = try aql_graph.GraphCaptureSink.init(mode, true);
                    const mtp_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &mtp_sink else null;
                    const d0 = try self.rn.forwardMtpDraftStepEx(&sl.seq, @intCast(i), nxt, old_pos, .from_wide_streams, mtp_sink_ptr, k_next > 0);
                    sl.mtp_kv_valid = true;
                    if (k_next > 0) {
                        sl.draft_toks[0] = d0;
                        sl.num_drafts = 1;
                        sl.has_draft = true;
                        var step_k: u32 = 1;
                        while (step_k < k_next) : (step_k += 1) {
                            if (!self.ensureExtraBlocksOrEvict(&sl.seq, sl.seq.pos + step_k)) break;
                            var step_sink = try aql_graph.GraphCaptureSink.init(mode, true);
                            const step_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &step_sink else null;
                            const dk = try self.rn.forwardMtpDraftStepEx(&sl.seq, 0, sl.draft_toks[step_k - 1], old_pos + step_k, .from_mtp_stream, step_sink_ptr, true);
                            sl.draft_toks[step_k] = dk;
                            sl.num_drafts = step_k + 1;
                        }
                        self.rn.rewindSeqBlocks(&sl.seq, sl.seq.pos + sl.num_drafts);
                    }
                } else {
                    active_slots[m_active] = sl;
                    active_seq_ptrs[m_active] = &sl.seq;
                    active_pos[m_active] = old_pos;
                    active_src_offs[m_active] = @intCast(i);
                    active_toks[m_active][0] = nxt;
                    active_tok_slices[m_active] = &active_toks[m_active];
                    active_k_target[m_active] = k_next;
                    prev_stream_row[m_active] = @intCast(m_active);
                    m_active += 1;
                }
            } else {
                sl.mtp_kv_valid = false;
            }
        }

        if (m_active > 0) {
            var mtp_sink = try aql_graph.GraphCaptureSink.init(mode, true);
            const mtp_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &mtp_sink else null;
            var any_want_draft = false;
            for (active_k_target[0..m_active]) |kt| {
                if (kt > 0) {
                    any_want_draft = true;
                    break;
                }
            }
            var draft_out: [8]u32 = undefined;
            try self.rn.forwardMtpMultiSeqEx(
                @intCast(n),
                active_seq_ptrs[0..m_active],
                active_pos[0..m_active],
                active_src_offs[0..m_active],
                active_tok_slices[0..m_active],
                .from_wide_streams,
                draft_out[0..m_active],
                mtp_sink_ptr,
                any_want_draft,
            );
            for (0..m_active) |idx| {
                const sl = active_slots[idx];
                sl.mtp_kv_valid = true;
                if (active_k_target[idx] > 0) {
                    sl.draft_toks[0] = draft_out[idx];
                    sl.num_drafts = 1;
                    sl.has_draft = true;
                }
            }

            try self.runExtraMultiSeqDraftSteps(
                mode,
                m_active,
                active_slots[0..m_active],
                active_k_target[0..m_active],
                prev_stream_row[0..m_active],
                @intCast(m_active),
                null,
            );
            for (0..m_active) |idx| {
                const sl = active_slots[idx];
                self.rn.rewindSeqBlocks(&sl.seq, sl.seq.pos + sl.num_drafts);
            }
        }
    }

    pub fn enqueue(
        self: *Mistral5Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: util.sampling.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.PromptTooLong;
        if (!types.isKvO1Tier0Active(self.cfg.kv_o1)) {
            const need_blks = std.math.divCeil(u32, @as(u32, @intCast(prompt_tokens.len + 1)), types.KV_BLOCK_SIZE) catch unreachable;
            if (need_blks > self.rn.kv_pool_blocks) return error.PromptTooLong;
        }

        var vis_emb: []u16 = &.{};
        var vis_dst_pos: []u32 = &.{};
        errdefer {
            if (vis_emb.len > 0) self.allocator.free(vis_emb);
            if (vis_dst_pos.len > 0) self.allocator.free(vis_dst_pos);
        }

        if (images.len > 0) {
            const vis = if (self.vision) |*v| v else return error.UnsupportedMultimodal;
            const H_out: usize = self.info.mc.hidden_size;
            const img_tok_id = vis.cfg.image_token_id;

            var pos_list = std.ArrayList(u32).empty;
            defer pos_list.deinit(self.allocator);
            for (prompt_tokens, 0..) |tok, pi| {
                if (tok == img_tok_id) {
                    try pos_list.append(self.allocator, @intCast(pi));
                }
            }

            const grids = try self.allocator.alloc(vision_mod.ImageGrid, images.len);
            defer self.allocator.free(grids);
            var total_vis_tok: usize = 0;
            for (images, 0..) |im, k| {
                if (im.audio_f32 != null) return error.UnsupportedMediaType;
                grids[k] = try vision_mod.computeImageGrid(vis.cfg, im.width, im.height);
                total_vis_tok += grids[k].n_merged;
            }
            if (total_vis_tok != pos_list.items.len) return error.ImageTokenCountMismatch;

            const max_host_vis_bytes: usize = 1024 * 1024 * 1024;
            const req_vis_bytes: usize = total_vis_tok * H_out * @sizeOf(u16) + total_vis_tok * @sizeOf(u32);
            var used_vis_bytes: usize = 0;
            for (self.waiting.items) |wr| {
                used_vis_bytes += wr.vis_emb.len * @sizeOf(u16) + wr.vis_dst_pos.len * @sizeOf(u32);
            }
            for (self.slots) |sl| {
                if (sl.in_use) {
                    used_vis_bytes += sl.vis_emb.len * @sizeOf(u16) + sl.vis_dst_pos.len * @sizeOf(u32);
                }
            }
            if (used_vis_bytes + req_vis_bytes > max_host_vis_bytes) return error.VisionBudgetExceeded;

            vis_emb = try self.allocator.alloc(u16, total_vis_tok * H_out);
            vis_dst_pos = try pos_list.toOwnedSlice(self.allocator);

            const rk0_q = self.rn.ranks[0].q;
            var out_off: usize = 0;
            for (images, 0..) |im, k| {
                const grid = grids[k];
                const slot_id: usize = k % vcn_pool_mod.VcnVisionPool.NUM_SLOTS;
                if (im.rgb.len > 0) {
                    _ = try vis.encodeImage(.{ .rgb_u8 = im.rgb }, im.width, im.height, grid);
                } else if (im.hw_surface != null) {
                    const rgb_tmp = try im.materializeRgbAlloc(self.allocator);
                    defer self.allocator.free(rgb_tmp);
                    _ = try vis.encodeImage(.{ .rgb_u8 = rgb_tmp }, im.width, im.height, grid);
                } else if (im.jpeg_bytes) |jb| {
                    const pool_opt: ?*vcn_pool_mod.VcnVisionPool = if (self.vcn_pool != null) &(self.vcn_pool.?) else null;
                    const vctx_opt: ?*vcn.VcnContext = if (self.vcn_ctx != null) &(self.vcn_ctx.?) else null;
                    var dec = try vcn_pool_mod.decodeJpegWithCpuFallback(self.allocator, pool_opt, vctx_opt, rk0_q, slot_id, jb);
                    defer dec.deinit();
                    switch (dec) {
                        .nv12 => |frame| {
                            _ = try vis.encodeImage(.{ .nv12_va = .{
                                .y = frame.y_va,
                                .uv = frame.uv_va,
                                .y_pitch = frame.y_pitch,
                                .uv_pitch = frame.uv_pitch,
                                .is_gray = frame.is_gray,
                            } }, frame.width, frame.height, grid);
                            try pool_opt.?.markSlotGpuBusy(rk0_q, slot_id);
                            self.total_vcn_decodes += 1;
                        },
                        .rgb => |rgb_img| {
                            _ = try vis.encodeImage(.{ .rgb_u8 = rgb_img.rgb }, rgb_img.width, rgb_img.height, grid);
                        },
                    }
                } else {
                    return error.InvalidMediaPayload;
                }
                const need_elems = @as(usize, grid.n_merged) * H_out;
                try vis.readOutEmbeddings(grid.n_merged, std.mem.sliceAsBytes(vis_emb[out_off .. out_off + need_elems]));
                out_off += need_elems;
            }
        }

        const rid = self.next_req_id;
        self.next_req_id += 1;
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        try self.waiting.append(self.allocator, .{
            .req_id = rid,
            .prompt_tokens = copy,
            .orig_prompt_len = prompt_tokens.len,
            .prior_generated = 0,
            .vis_emb = vis_emb,
            .vis_dst_pos = vis_dst_pos,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        for (images) |*im| im.deinit();
        return rid;
    }

    pub fn cancelRequest(self: *Mistral5Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, idx| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                if (wr.vis_emb.len > 0) self.allocator.free(wr.vis_emb);
                if (wr.vis_dst_pos.len > 0) self.allocator.free(wr.vis_dst_pos);
                _ = self.waiting.orderedRemove(idx);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                self.rn.releaseSeqBlocks(&sl.seq) catch {};
                sl.freeVision(self.allocator);
                sl.in_use = false;
                sl.has_draft = false;
                sl.num_drafts = 0;
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    pub fn nextDecodeRadixCheckpoint(pos: u32, last_captured_prefix_pos: usize) u32 {
        const min_cap: u32 = @max(
            pos + 1,
            @as(u32, @intCast(@min(@as(usize, std.math.maxInt(u32) - types.KV_BLOCK_SIZE), last_captured_prefix_pos + 128))),
        );
        return std.mem.alignForward(u32, min_cap, types.KV_BLOCK_SIZE);
    }

    pub fn radixDistToNextCheckpoint(pos: u32, last_captured_prefix_pos: usize, has_radix: bool) usize {
        if (!has_radix) return std.math.maxInt(usize);
        const next_cap = nextDecodeRadixCheckpoint(pos, last_captured_prefix_pos);
        return @intCast(next_cap - pos);
    }

    fn isDecodeBoundaryAlignNeeded(pos: u32, last_captured_prefix_pos: usize, has_radix: bool) bool {
        return radixDistToNextCheckpoint(pos, last_captured_prefix_pos, has_radix) == 1;
    }

    fn canBatchMtpState(
        active_mtp: bool,
        batch_mtp: bool,
        gdp_split: bool,
        max_m: u32,
        n_dec: usize,
        has_draft: bool,
        temperature: f32,
        processed_pos: usize,
        seq_pos: u32,
        last_captured_prefix_pos: usize,
        max_seq_len: u32,
        has_radix: bool,
    ) bool {
        if (n_dec < 2 or n_dec > 8 or (2 * n_dec) > max_m or !active_mtp or !batch_mtp or !gdp_split) return false;
        if (!has_draft or temperature > 0.0 or processed_pos + 2 >= max_seq_len) return false;
        return !isDecodeBoundaryAlignNeeded(seq_pos, last_captured_prefix_pos, has_radix);
    }

    fn canBatchMtpSlot(
        active_mtp: bool,
        batch_mtp: bool,
        gdp_split: bool,
        max_m: u32,
        n_dec: usize,
        sl: *const Slot,
        max_seq_len: u32,
        has_radix: bool,
    ) bool {
        if (sl.num_drafts == 0) return false;
        return canBatchMtpState(
            active_mtp,
            batch_mtp,
            gdp_split,
            max_m,
            n_dec,
            sl.has_draft,
            sl.sampling.temperature,
            sl.processed_pos,
            sl.seq.pos,
            sl.last_captured_prefix_pos,
            max_seq_len,
            has_radix,
        );
    }

    pub fn trimBatchMtpDraftCounts(num_drafts: []u32, max_m: u32) bool {
        if (num_drafts.len < 2 or num_drafts.len > 8) return false;
        const row_cap: u32 = @min(max_m, 16);
        if (2 * @as(u32, @intCast(num_drafts.len)) > row_cap) return false;
        var total: u32 = 0;
        for (num_drafts) |*k| {
            k.* = @min(@max(@as(u32, 1), k.*), types.MAX_MTP_K);
            total += 1 + k.*;
        }
        while (total > row_cap) {
            var best_idx: ?usize = null;
            var best_k: u32 = 1;
            for (num_drafts, 0..) |k, i| {
                if (k > best_k) {
                    best_k = k;
                    best_idx = i;
                }
            }
            const bi = best_idx orelse return false;
            num_drafts[bi] -= 1;
            total -= 1;
        }
        return true;
    }

    fn needDecodeBoundaryAlign(self: *const Mistral5Engine, sl: *const Slot) bool {
        return isDecodeBoundaryAlignNeeded(sl.seq.pos, sl.last_captured_prefix_pos, self.radix != null);
    }

    pub const StepSlotView = TwoPassPlanner.StepSlotView;
    pub const OffloadChunkHint = TwoPassPlanner.OffloadChunkHint;
    pub const StepPlan = M5StepPlanner.StepPlan;
    pub const prefillChunkTarget = M5StepPlanner.prefillChunkTarget;
    pub const prefillAvailChunkCap = M5StepPlanner.prefillAvailChunkCap;
    pub const prefillAvailChunkCapWithContext = M5StepPlanner.prefillAvailChunkCapWithContext;
    pub const planTwoPassStep = M5StepPlanner.planTwoPassStep;
    pub const planTwoPassStepWithOffload = M5StepPlanner.planTwoPassStepWithOffload;

    fn offloadChunkHint(self: *const Mistral5Engine) OffloadChunkHint {
        for (self.rn.ranks) |*rk| {
            if (rk.w.expert_pager != null) {
                return .{ .offload_active = true };
            }
        }
        return .{};
    }

    pub fn computeDecodeLookahead(
        active_mtp: bool,
        mtp_max_m: u32,
        has_draft: bool,
        num_drafts: u32,
        need_boundary_align: bool,
        temperature: f32,
        max_seq_len: u32,
        processed_pos: usize,
    ) u32 {
        const k_slot: u32 = @min(num_drafts, types.MAX_MTP_K);
        const use_mtp_step = active_mtp and (2 <= mtp_max_m) and has_draft and (k_slot > 0) and
            !need_boundary_align and temperature <= 0.0 and
            (processed_pos + 2 < max_seq_len);
        if (!use_mtp_step) return 1;
        const room_k: u32 = @intCast(@min(@as(usize, max_seq_len - 1) - processed_pos - 1, types.MAX_MTP_K));
        // Bind k_eff to u32 before adding 1 so Zig 0.17 does not narrow `@min(..., 3)` to `u2`.
        const k_eff: u32 = @min(k_slot, @min(mtp_max_m -| 1, room_k));
        return @as(u32, 1) + k_eff;
    }

    pub fn step(self: *Mistral5Engine) !bool {
        try self.admitWaiting();

        const safe_dec_m: usize = if (self.rn.minLayerVramSlots()) |min_slots|
            @max(@as(usize, 1), min_slots / @max(@as(usize, 1), self.info.mc.num_experts_per_tok))
        else
            self.rn.max_m;
        const mtp_max_m: u32 = @intCast(@min(@as(usize, self.rn.max_m), safe_dec_m));

        var slot_views: [max_batch_slots]StepSlotView = undefined;
        const n_slots = @min(self.slots.len, max_batch_slots);
        for (self.slots[0..n_slots], 0..) |*sl, idx| {
            const is_pf = sl.in_use and (sl.processed_pos < sl.prompt_len);
            const dec_lookahead: u32 = if (sl.in_use and !is_pf)
                computeDecodeLookahead(
                    self.active_mtp,
                    mtp_max_m,
                    sl.has_draft,
                    sl.num_drafts,
                    self.needDecodeBoundaryAlign(sl),
                    sl.sampling.temperature,
                    self.cfg.max_seq_len,
                    sl.processed_pos,
                )
            else
                1;
            slot_views[idx] = .{
                .in_use = sl.in_use,
                .req_id = sl.req_id,
                .is_prefill = is_pf,
                .prompt_len = sl.prompt_len,
                .processed_pos = sl.processed_pos,
                .seq_pos = sl.seq.pos,
                .owned_blocks = sl.seq.blocks.items.len,
                .dec_lookahead = dec_lookahead,
            };
        }

        const EngineKvPool = struct {
            eng: *Mistral5Engine,
            pub fn freeBlocksCount(p: @This()) u32 {
                return p.eng.rn.freeBlocksCount();
            }
            pub fn evictRadixLru(p: @This(), target_blocks: usize) usize {
                return p.eng.evictRadixLru(target_blocks);
            }
        };
        const offload_hint = self.offloadChunkHint();
        const plan = planTwoPassStepWithOffload(
            slot_views[0..n_slots],
            self.cfg.max_seq_len,
            self.cfg.max_chunk,
            self.prefer_prefill,
            EngineKvPool{ .eng = self },
            offload_hint,
        );

        var dec_slots: [max_batch_slots]*Slot = undefined;
        const n_dec = plan.n_dec;
        for (plan.dec_indices[0..n_dec], 0..) |idx, i| {
            dec_slots[i] = &self.slots[idx];
        }
        const pf_slot: ?*Slot = if (plan.pf_index) |pi| &self.slots[pi] else null;
        const any_in_use = plan.any_in_use;
        const newest_active: ?*Slot = if (plan.newest_active_index) |ni| &self.slots[ni] else null;

        if (n_dec == 0 and pf_slot == null) {
            if (!any_in_use) return false;
            // All active slots stalled on shared KV blocks: preempt newest active slot (or finish if un-readmittable).
            if (newest_active) |victim| {
                const re_need_len: u32 = @min(self.cfg.max_seq_len, @as(u32, @intCast(victim.history.items.len + 1)));
                const re_need_blks = std.math.divCeil(u32, re_need_len, types.KV_BLOCK_SIZE) catch unreachable;
                if (!types.isKvO1Tier0Active(self.cfg.kv_o1) and re_need_blks > self.rn.kv_pool_blocks) {
                    try self.deltas.append(self.allocator, .{
                        .req_id = victim.req_id,
                        .token_id = 0,
                        .emit_text = false,
                        .finished = true,
                        .finish_reason = "length",
                        .prompt_tokens = victim.orig_prompt_len,
                        .completion_tokens = victim.generated_count,
                        .cached_prompt_tokens = victim.cached_prompt_tokens,
                    });
                    self.total_requests_completed += 1;
                    victim.freeVision(self.allocator);
                } else {
                    const full_toks = try self.allocator.dupe(u32, victim.history.items);
                    errdefer self.allocator.free(full_toks);
                    try self.waiting.insert(self.allocator, 0, .{
                        .req_id = victim.req_id,
                        .prompt_tokens = full_toks,
                        .orig_prompt_len = victim.orig_prompt_len,
                        .prior_generated = victim.generated_count,
                        .vis_emb = victim.vis_emb,
                        .vis_dst_pos = victim.vis_dst_pos,
                        .sampling = victim.sampling,
                        .eos_token_id = victim.eos_token_id,
                    });
                    victim.vis_emb = &.{};
                    victim.vis_dst_pos = &.{};
                }
                try self.rn.releaseSeqBlocks(&victim.seq);
                victim.in_use = false;
                victim.has_draft = false;
                victim.num_drafts = 0;
            }
            return self.hasActiveWork();
        }

        if (n_dec > 0 and (pf_slot == null or !self.prefer_prefill)) {
            if (n_dec == 1 and (2 <= mtp_max_m) and self.active_mtp and dec_slots[0].has_draft and
                dec_slots[0].num_drafts > 0 and
                !self.needDecodeBoundaryAlign(dec_slots[0]) and
                dec_slots[0].sampling.temperature <= 0.0 and
                dec_slots[0].processed_pos + 2 < self.cfg.max_seq_len)
            {
                const sl0 = dec_slots[0];
                const room_k: u32 = @intCast(@min(@as(usize, self.cfg.max_seq_len - 1) - sl0.processed_pos - 1, types.MAX_MTP_K));
                sl0.num_drafts = @min(sl0.num_drafts, @min(mtp_max_m -| 1, room_k));
                try self.runMtpVerifyStep(sl0);
            } else if (n_dec >= 2 and n_dec <= 8 and (2 * n_dec) <= mtp_max_m and self.active_mtp and self.rn.m5_batch_mtp and self.rn.m5_gdp_split and blk_bm: {
                var k_buf: [8]u32 = undefined;
                for (dec_slots[0..n_dec], 0..) |sl, idx| {
                    if (!canBatchMtpSlot(self.active_mtp, self.rn.m5_batch_mtp, self.rn.m5_gdp_split, mtp_max_m, n_dec, sl, self.cfg.max_seq_len, self.radix != null)) {
                        break :blk_bm false;
                    }
                    const room_k: u32 = @intCast(@min(@as(usize, self.cfg.max_seq_len - 1) - sl.processed_pos - 1, types.MAX_MTP_K));
                    k_buf[idx] = @min(sl.num_drafts, room_k);
                }
                if (!trimBatchMtpDraftCounts(k_buf[0..n_dec], mtp_max_m)) break :blk_bm false;
                for (dec_slots[0..n_dec], 0..) |sl, idx| sl.num_drafts = k_buf[idx];
                break :blk_bm true;
            }) {
                try self.runMtpVerifyBatch(dec_slots[0..n_dec]);
            } else {
                var off: usize = 0;
                while (off < n_dec) {
                    const end = @min(n_dec, off + @max(@as(usize, 1), safe_dec_m));
                    try self.runDecodeBatch(dec_slots[off..end]);
                    off = end;
                }
            }
            self.prefer_prefill = (pf_slot != null);
        } else if (pf_slot) |pf| {
            const pf_rem: u32 = @intCast(pf.prompt_len - pf.processed_pos);
            const chunk_cap = prefillAvailChunkCapWithContext(
                pf_rem,
                self.cfg.max_chunk,
                n_dec,
                self.rn.freeBlocksCount(),
                plan.reserved_dec_blocks,
                pf.seq.blocks.items.len,
                pf.seq.pos,
                plan.max_dec_kv_len,
                offload_hint,
            );
            try self.runPrefillChunk(pf, chunk_cap);
            self.prefer_prefill = false;
        }
        return self.hasActiveWork();
    }

    pub fn takeDeltas(self: *Mistral5Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const slice = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return slice;
    }

    pub fn hasActiveWork(self: *const Mistral5Engine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| if (sl.in_use) return true;
        return false;
    }

    pub fn snapshotMetrics(self: *const Mistral5Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            active += @intFromBool(sl.in_use);
        }
        var moe_hits: u64 = 0;
        var moe_demand_misses: u64 = 0;
        var moe_misses: u64 = 0;
        var moe_la_pref: u64 = 0;
        var moe_la_hits: u64 = 0;
        var moe_cpu_cold: u64 = 0;
        var moe_rebal: u64 = 0;
        for (self.rn.ranks) |*rk| {
            if (rk.w.expert_pager) |*ep| {
                const st = ep.snapshotStats();
                moe_hits += st.hits_vram;
                moe_demand_misses += st.demand_misses;
                moe_misses += st.misses_h2d;
                moe_la_pref += st.lookahead_prefetches;
                moe_la_hits += st.lookahead_hits;
                moe_cpu_cold += st.cpu_cold_evals;
                moe_rebal += st.rebalances;
            }
        }
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = @intCast(self.rn.ranks.len),
            .kv_blocks_total = self.rn.kv_pool_blocks,
            .kv_blocks_free = self.rn.freeBlocksCount(),
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_spec_steps = self.total_mtp_steps,
            .total_spec_proposed = self.total_mtp_drafted,
            .total_spec_accepted = self.total_mtp_accepted,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
            .total_radix_hits = self.total_radix_hits,
            .total_radix_evictions = self.total_radix_evictions,
            .total_vcn_decodes = self.total_vcn_decodes,
            .moe_offload_vram_mb = self.cfg.moe_offload_vram_mb,
            .moe_offload_hits = moe_hits,
            .moe_offload_demand_misses = moe_demand_misses,
            .moe_offload_misses_h2d = moe_misses,
            .moe_offload_lookahead_prefetches = moe_la_pref,
            .moe_offload_lookahead_hits = moe_la_hits,
            .moe_offload_cpu_cold_evals = moe_cpu_cold,
            .moe_offload_rebalances = moe_rebal,
        };
    }

    fn expandMistral5ImageTokens(
        ctx: ?*const anyopaque,
        allocator: std.mem.Allocator,
        out: *std.ArrayList(u32),
        width: u32,
        height: u32,
    ) anyerror!void {
        const vcfg: *const vision_mod.Mistral5VisionConfig = @ptrCast(@alignCast(ctx orelse return error.UnsupportedMultimodal));
        const grid = try vision_mod.computeImageGrid(vcfg.*, width, height);
        try vision_mod.appendExpandedImageTokens(allocator, out, vcfg.*, grid);
    }

    pub fn modelInfo(self: *const Mistral5Engine) backend_mod.ModelInfo {
        const has_vis = self.vision != null;
        return .{
            .arch = .mistral5,
            .quant_format = self.info.mc.quant_format,
            .chat_template = .mistral5,
            .vocab_size = self.info.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .image_token_id = self.vision_cfg.image_token_id,
            .supports_vision = has_vis,
            .vision_max_cells = if (has_vis) self.vision.?.max_patches else 0,
            .vision_max_images = if (has_vis) 16 else 0,
            .has_vcn = self.jpegAvailable(),
            .expand_image_tokens = if (has_vis) expandMistral5ImageTokens else null,
            .expand_image_ctx = if (has_vis) @ptrCast(&self.vision_cfg) else null,
        };
    }

    pub fn clearRadixCache(self: *Mistral5Engine) void {
        if (self.radix) |*rt| {
            const freed = rt.clearUniformAll(self.rn.uniformBlockPool());
            self.total_radix_evictions += freed;
            // Surviving nodes pinned by active requests must drop snapshot refs before slot reuse.
            rt.detachAllSnapshots();
        }
        for (self.snaps) |*sp| sp.used = false;
    }

    pub fn setEosTokens(self: *Mistral5Engine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn formatProfileJson(self: *const Mistral5Engine, allocator: std.mem.Allocator) !?[]u8 {
        const p = self.prof orelse return null;
        return try p.formatJsonAlloc(allocator);
    }

    pub fn snapshotKvStreamStats(self: *Mistral5Engine) !?dsa_kvstream.Stats {
        if (self.rn.ranks.len == 0) return null;
        if (self.rn.ranks[0].dsa_kv_stream) |*ds| {
            return try ds.snapshotStats();
        }
        return null;
    }

    pub fn profSessionOpaque(self: *const Mistral5Engine) ?*anyopaque {
        return if (self.prof) |p| @ptrCast(p) else null;
    }

    pub fn dsaQHeads(self: *const Mistral5Engine) u32 {
        if (self.rn.ranks.len == 0) return 0;
        for (self.rn.ranks[0].w.blocks) |blk| {
            if (blk.dsa) |d| return d.n_q_local;
        }
        return 0;
    }

    pub fn numDsaLayers(self: *const Mistral5Engine) usize {
        if (self.rn.ranks.len == 0) return 0;
        return self.rn.ranks[0].w.n_dsa;
    }

    pub fn loadSpotlightKernels(self: *Mistral5Engine, io: std.Io, hsaco_dir: []const u8) !void {
        if (self.rn.ranks.len != 1) return error.SpotlightNotSupported;
        try validateSpotlightKvMode(self.rn.kv_mode);
        self.spotlight_k = try loadSpotlightGqaKernelsForDev(
            self.allocator,
            io,
            self.device,
            hsaco_dir,
            self.rn.ranks[0].dev_idx,
        );
    }

    pub fn setSpotlightHead(self: *Mistral5Engine, sh: spotlight_head_mod.SpotlightHead) !void {
        try validateSpotlightHeadShape(&sh, self.numDsaLayers(), self.dsaQHeads());
        if (self.spotlight_head) |*old| old.deinit();
        self.spotlight_head = sh;
    }

    pub fn loadSpotlightHead(self: *Mistral5Engine, io: std.Io, path: []const u8) !void {
        const sh = try spotlight_head_mod.SpotlightHead.loadFromFileForShape(
            self.allocator,
            io,
            path,
            self.numDsaLayers(),
            self.dsaQHeads(),
        );
        errdefer {
            var tmp = sh;
            tmp.deinit();
        }
        try self.setSpotlightHead(sh);
    }

    pub fn loadSpotlightHeadFromSlice(self: *Mistral5Engine, data: []const u8) !void {
        const sh = try spotlight_head_mod.SpotlightHead.loadFromSliceForShape(
            self.allocator,
            data,
            self.numDsaLayers(),
            self.dsaQHeads(),
        );
        errdefer {
            var tmp = sh;
            tmp.deinit();
        }
        try self.setSpotlightHead(sh);
    }

    pub fn supportsSpotlight(self: *const Mistral5Engine) bool {
        if (self.spotlight_k == null or self.rn.ranks.len != 1) return false;
        if (self.rn.isKvO1Tier0Active()) return false;
        const rk0 = &self.rn.ranks[0];
        const hd = rk0.w.mc.head_dim;
        if (hd != 64 and hd != 128 and hd != 256) return false;
        return self.numDsaLayers() > 0 and self.dsaQHeads() > 0;
    }

    pub fn spotlightSidecarNeedsPerHead(
        use_sidecar: bool,
        mlp_hidden: usize,
        num_lines: usize,
        ctx_len: usize,
        max_seq_len: usize,
    ) bool {
        return use_sidecar and mlp_hidden > 0 and num_lines > 0 and ctx_len <= max_seq_len;
    }

    pub fn validateSpotlightRequest(self: *const Mistral5Engine, req: backend_mod.SpotlightRequest) !void {
        try validateSpotlightKvMode(self.rn.kv_mode);
        if (self.spotlight_head) |*sh| {
            try validateSpotlightHeadShape(sh, self.numDsaLayers(), self.dsaQHeads());
        }
        const prefix_len = req.prefix_tokens.len;
        if (prefix_len == 0 or req.queries.len == 0 or
            req.ctx_tok_end <= req.ctx_tok_start or
            req.ctx_tok_end > prefix_len or
            req.heads.len > backend_mod.MAX_SPOTLIGHT_HEADS)
        {
            return error.InvalidSpotlightRequest;
        }
        const max_seq = self.cfg.max_seq_len;
        for (req.queries) |qr| {
            const q_end = qr.resolvedEnd();
            if (qr.tokens.len == 0 or qr.probe_start >= q_end or q_end > qr.tokens.len or
                prefix_len + qr.tokens.len > max_seq)
            {
                return error.InvalidSpotlightRequest;
            }
        }
        const ctx_len = req.ctx_tok_end - req.ctx_tok_start;
        if (self.spotlight_head != null and req.heads.len == 0) {
            try self.spotlight_head.?.validateContextLimitForMaxSeq(ctx_len, req.num_lines, max_seq);
        }
        if (req.per_head and (ctx_len > backend_mod.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS or req.queries.len > 1)) {
            return error.InvalidSpotlightRequest;
        }
    }

    pub fn scoreQueryDsaQ(
        self: *Mistral5Engine,
        q_handle: hal.QueueHandle,
        args_in: runner_mod.SpotlightDsaArgs,
        q_va: u64,
        q_m: u32,
        q_pos_start: u32,
        ctx_start: u32,
        ctx_len: u32,
        lse_l2_va: u64,
        head_weights_va: u64,
        head_inv_temps_va: u64,
        out_scores_va: u64,
        topk_ids_va: u64,
        topk: u32,
        inv_q_total: f32,
    ) !void {
        const sk = self.spotlight_k orelse return error.SpotlightNotSupported;
        if (args_in.rank != 0 or self.rn.ranks.len != 1) return error.SpotlightNotSupported;
        const hd = self.rn.ranks[0].w.mc.head_dim;
        const gqa_args = try buildSpotlightGqaArgs(.{
            .q_va = q_va,
            .kv_pool_va = args_in.k_cache_va,
            .kv_host_pool_va = args_in.host_kv_va,
            .kv_res_va = args_in.res_va,
            .kv_res_count = args_in.res_count,
            .block_table_va = args_in.block_table_va,
            .lse_l2_va = lse_l2_va,
            .head_weights_va = head_weights_va,
            .head_inv_temps_va = head_inv_temps_va,
            .out_scores_va = out_scores_va,
            .topk_ids_va = topk_ids_va,
            .topk = topk,
            .num_q_heads = args_in.n_q_heads,
            .num_kv_heads = 1,
            .head_dim = hd,
            .kv_mode = self.rn.kv_mode,
            .q_m = q_m,
            .q_pos_start = q_pos_start,
            .ctx_start = ctx_start,
            .ctx_len = ctx_len,
            .inv_q_total = inv_q_total,
        });
        try submitSpotlightGqaLayer(self.device, q_handle, sk, &gqa_args, .{
            .barrier = true,
            .flush_doorbell = args_in.dispatch_opts.flush_doorbell,
        });
    }

    pub const SpotlightCaptureCtx = struct {
        eng: *Mistral5Engine,
        ctx_start: u32,
        ctx_len: u32,
        query_start: u32,
        query_end: u32,
        inv_q_total: f32,
        per_head: bool,
        lse_va: u64,
        out_scores_va: u64,
        layer_active: []const bool,
        layer_head_w_va: []const u64,
        layer_head_inv_temp_va: []const u64,

        pub fn onDsa(ctx_ptr: *anyopaque, q_handle: hal.QueueHandle, args: runner_mod.SpotlightDsaArgs) anyerror!void {
            const self: *SpotlightCaptureCtx = @ptrCast(@alignCast(ctx_ptr));
            const sub_i: usize = args.dsa_idx;
            if (sub_i >= self.layer_active.len or !self.layer_active[sub_i]) return;
            const sl = computeSpotlightProbeSlice(args.q_pos_start, args.q_m, self.query_start, self.query_end) orelse return;
            const nh: u64 = args.n_q_heads;
            const hd: u64 = self.eng.rn.ranks[0].w.mc.head_dim;
            const q_va = args.q_va + @as(u64, sl.q_off) * nh * hd * @sizeOf(u16);
            const out_va = if (self.per_head)
                self.out_scores_va + @as(u64, sub_i) * nh * self.ctx_len * @sizeOf(f32)
            else
                self.out_scores_va;
            const topk_va: u64 = if (args.topk_ids_va != 0 and args.topk > 0)
                args.topk_ids_va + @as(u64, sl.q_off) * args.topk * @sizeOf(i32)
            else
                0;
            try self.eng.scoreQueryDsaQ(
                q_handle,
                args,
                q_va,
                sl.q_m,
                sl.q_pos_start,
                self.ctx_start,
                self.ctx_len,
                self.lse_va,
                if (self.per_head) 0 else self.layer_head_w_va[sub_i],
                self.layer_head_inv_temp_va[sub_i],
                out_va,
                topk_va,
                args.topk,
                self.inv_q_total,
            );
        }
    };

    pub fn spotlightScore(
        self: *Mistral5Engine,
        allocator: std.mem.Allocator,
        req: backend_mod.SpotlightRequest,
    ) anyerror!backend_mod.SpotlightResult {
        if (self.hasActiveWork()) return error.EngineBusy;
        if (!self.supportsSpotlight()) return error.SpotlightNotSupported;
        try self.validateSpotlightRequest(req);

        const rk0 = &self.rn.ranks[0];
        const n_dsa = self.numDsaLayers();
        const n_q: usize = self.dsaQHeads();
        const n_total_heads = n_dsa * n_q;
        const prefix_len = req.prefix_tokens.len;
        const ctx_start: u32 = @intCast(req.ctx_tok_start);
        const ctx_len: u32 = @intCast(req.ctx_tok_end - req.ctx_tok_start);
        const use_sidecar = (self.spotlight_head != null and req.heads.len == 0);
        const sidecar_mlp = if (use_sidecar)
            spotlightSidecarNeedsPerHead(true, self.spotlight_head.?.mlp_hidden, req.num_lines, ctx_len, self.cfg.max_seq_len)
        else
            false;
        const capture_per_head = req.per_head or sidecar_mlp;

        const layer_active = try allocator.alloc(bool, n_dsa);
        defer allocator.free(layer_active);
        @memset(layer_active, false);

        const layer_head_w_va = try allocator.alloc(u64, n_dsa);
        defer allocator.free(layer_head_w_va);
        @memset(layer_head_w_va, 0);

        const layer_head_inv_temp_va = try allocator.alloc(u64, n_dsa);
        defer allocator.free(layer_head_inv_temp_va);
        @memset(layer_head_inv_temp_va, 0);

        const flat_weights = try allocator.alloc(f32, n_total_heads);
        defer allocator.free(flat_weights);
        @memset(flat_weights, 0.0);

        if (req.heads.len > 0) {
            const sub_by_layer = try allocator.alloc(?usize, rk0.w.blocks_meta.len);
            defer allocator.free(sub_by_layer);
            @memset(sub_by_layer, null);
            for (rk0.w.blocks_meta, 0..) |bm, bi| {
                if (bm.attn_kind == .dsa) sub_by_layer[bi] = bm.dsa_idx;
            }
            try backend_mod.normalizeSpotlightHeadWeights(
                allocator,
                req.heads,
                sub_by_layer,
                n_dsa,
                n_q,
                flat_weights,
            );
            for (0..n_dsa) |di| {
                const src = flat_weights[di * n_q ..][0..n_q];
                var active = capture_per_head;
                for (src) |w| {
                    if (w != 0.0) active = true;
                }
                layer_active[di] = active;
            }
        } else if (use_sidecar) {
            const sh = self.spotlight_head.?;
            @memcpy(flat_weights, sh.head_weights[0..n_total_heads]);
            @memset(layer_active, true);
        } else {
            const first_di: usize = switch (req.thinking) {
                .low => n_dsa - @max(@as(usize, 1), n_dsa / 3),
                .med => n_dsa / 2,
                .high, .max => 0,
            };
            const active_layers = n_dsa - first_di;
            const uniform_w: f32 = 1.0 / @as(f32, @floatFromInt(active_layers * n_q));
            for (first_di..n_dsa) |di| {
                @memset(flat_weights[di * n_q ..][0..n_q], uniform_w);
                layer_active[di] = true;
            }
            if (capture_per_head) @memset(layer_active, true);
        }

        var gpu_idle = true;
        const lse_bytes = std.math.mul(usize, @as(usize, self.rn.max_m) * n_q, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
        const lse_buf = try self.device.allocMem(rk0.dev_idx, lse_bytes, .host_pinned);
        defer if (gpu_idle) self.device.freeMem(lse_buf);

        const out_elems = if (capture_per_head)
            std.math.mul(usize, n_total_heads, ctx_len) catch return error.InvalidSpotlightRequest
        else
            ctx_len;
        const out_bytes = std.math.mul(usize, out_elems, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
        const out_buf = try self.device.allocMem(rk0.dev_idx, out_bytes, .host_pinned);
        defer if (gpu_idle) self.device.freeMem(out_buf);
        const out_host_bytes = out_buf.host_ptr orelse return error.OutOfMemory;

        var hw_buf_opt: ?hal.GpuBuf = null;
        defer if (gpu_idle) {
            if (hw_buf_opt) |hb| self.device.freeMem(hb);
        };
        if (!capture_per_head) {
            const hw_bytes = n_total_heads * @sizeOf(f32);
            const hw_buf = try self.device.allocMem(rk0.dev_idx, hw_bytes, .host_pinned);
            hw_buf_opt = hw_buf;
            const hw_ptr = hw_buf.host_ptr orelse return error.OutOfMemory;
            const hw_f32: [*]f32 = @ptrCast(@alignCast(hw_ptr));
            @memcpy(hw_f32[0..n_total_heads], flat_weights);
            for (0..n_dsa) |di| {
                layer_head_w_va[di] = hw_buf.va + di * n_q * @sizeOf(f32);
            }
        }

        var inv_t_buf_opt: ?hal.GpuBuf = null;
        defer if (gpu_idle) {
            if (inv_t_buf_opt) |ib| self.device.freeMem(ib);
        };
        if (use_sidecar) {
            const sh = self.spotlight_head.?;
            if (sh.has_nonunit_temps) {
                const it_bytes = n_total_heads * @sizeOf(f32);
                const it_buf = try self.device.allocMem(rk0.dev_idx, it_bytes, .host_pinned);
                inv_t_buf_opt = it_buf;
                const it_ptr = it_buf.host_ptr orelse return error.OutOfMemory;
                const it_f32: [*]f32 = @ptrCast(@alignCast(it_ptr));
                @memcpy(it_f32[0..n_total_heads], sh.head_inv_temps[0..n_total_heads]);
                for (0..n_dsa) |di| {
                    layer_head_inv_temp_va[di] = it_buf.va + di * n_q * @sizeOf(f32);
                }
            }
        }

        var cap = SpotlightCaptureCtx{
            .eng = self,
            .ctx_start = ctx_start,
            .ctx_len = ctx_len,
            .query_start = 0,
            .query_end = 0,
            .inv_q_total = 1.0,
            .per_head = capture_per_head,
            .lse_va = lse_buf.va,
            .out_scores_va = out_buf.va,
            .layer_active = layer_active,
            .layer_head_w_va = layer_head_w_va,
            .layer_head_inv_temp_va = layer_head_inv_temp_va,
        };

        const sl = &self.slots[0];
        self.rn.spotlight = null;
        defer self.rn.spotlight = null;
        defer if (gpu_idle) {
            self.rn.releaseSeqBlocks(&sl.seq) catch {};
            sl.seq.pos = 0;
        };
        errdefer {
            if (self.device.submitBarrier(rk0.q, &.{}, &self.rn.sigs[0])) |_| {
                self.device.waitSignal(rk0.q, &self.rn.sigs[0], 60_000_000_000) catch {
                    gpu_idle = false;
                };
            } else |_| {
                gpu_idle = false;
            }
        }

        var max_q_len: usize = 0;
        for (req.queries) |qr| max_q_len = @max(max_q_len, qr.tokens.len);
        const total_blks_needed = std.math.divCeil(usize, prefix_len + max_q_len + 2, types.KV_BLOCK_SIZE) catch return error.InvalidSpotlightRequest;
        const free_now = self.rn.freeBlocksCount();
        if (free_now < total_blks_needed) {
            _ = self.evictRadixLru(total_blks_needed - free_now);
        }

        const q_scores = try allocator.alloc(backend_mod.SpotlightQueryScores, req.queries.len);
        var q_done: usize = 0;
        errdefer {
            for (q_scores[0..q_done]) |qs| {
                allocator.free(qs.token_scores);
                if (qs.line_scores.len > 0) allocator.free(qs.line_scores);
                for (qs.head_scores) |hs| allocator.free(hs.token_scores);
                if (qs.head_scores.len > 0) allocator.free(qs.head_scores);
            }
            allocator.free(q_scores);
        }

        const out_f32: [*]const f32 = @ptrCast(@alignCast(out_host_bytes));
        const seqs = [_]*types.SeqSlot{&sl.seq};

        for (req.queries, 0..) |q_item, qi| {
            self.rn.spotlight = null;
            try self.rn.releaseSeqBlocks(&sl.seq);
            try runner_mod.resetSeqSlot(self.allocator, self.device, self.rn.ranks, &sl.seq);

            var ppos: usize = 0;
            while (ppos < prefix_len) {
                const chunk = @min(@as(usize, self.rn.max_m), prefix_len - ppos);
                const tps = [_][]const u32{req.prefix_tokens[ppos .. ppos + chunk]};
                try self.rn.forwardTokens(&seqs, &tps, false, false, null);
                ppos += chunk;
                sl.seq.pos = @intCast(ppos);
                self.total_prefill_tokens_computed += chunk;
            }

            @memset(out_host_bytes[0..out_bytes], 0);
            const q_end = q_item.resolvedEnd();
            cap.query_start = @intCast(prefix_len + q_item.probe_start);
            cap.query_end = @intCast(prefix_len + q_end);
            cap.inv_q_total = 1.0 / @as(f32, @floatFromInt(q_end - q_item.probe_start));
            self.rn.spotlight = .{ .ctx = &cap, .onDsa = SpotlightCaptureCtx.onDsa };

            var q_off: usize = 0;
            while (q_off < q_item.tokens.len) {
                const chunk = @min(@as(usize, self.rn.max_m), q_item.tokens.len - q_off);
                const tps = [_][]const u32{q_item.tokens[q_off .. q_off + chunk]};
                try self.rn.forwardTokens(&seqs, &tps, false, false, null);
                q_off += chunk;
                sl.seq.pos = @intCast(prefix_len + q_off);
                self.total_prefill_tokens_computed += chunk;
            }
            self.rn.spotlight = null;
            try self.rn.syncAll();

            if (capture_per_head and !req.per_head and use_sidecar) {
                const sh = &self.spotlight_head.?;
                const scored = try sh.scoreTokensAndLines(
                    allocator,
                    out_f32[0 .. n_total_heads * ctx_len],
                    ctx_len,
                    req.num_lines,
                    req.line_entries,
                    req.line_weights,
                );
                q_scores[qi] = .{ .token_scores = scored.token_scores, .line_scores = scored.line_scores };
            } else if (req.per_head) {
                const token_scores = try allocator.alloc(f32, ctx_len);
                errdefer allocator.free(token_scores);
                @memset(token_scores, 0.0);
                const head_scores = try allocator.alloc(backend_mod.SpotlightHeadScores, n_total_heads);
                var h_done: usize = 0;
                errdefer {
                    for (head_scores[0..h_done]) |hs| allocator.free(hs.token_scores);
                    allocator.free(head_scores);
                }
                for (rk0.w.blocks_meta, 0..) |bm, bi| {
                    if (bm.attn_kind != .dsa) continue;
                    const di: usize = bm.dsa_idx;
                    for (0..n_q) |h| {
                        const src_off = (di * n_q + h) * ctx_len;
                        const h_buf = try allocator.alloc(f32, ctx_len);
                        @memcpy(h_buf, out_f32[src_off .. src_off + ctx_len]);
                        const w = flat_weights[di * n_q + h];
                        if (w != 0.0) {
                            for (0..ctx_len) |ti| token_scores[ti] += h_buf[ti] * w;
                        }
                        head_scores[h_done] = .{
                            .layer = @intCast(bi),
                            .head = @intCast(h),
                            .token_scores = h_buf,
                        };
                        h_done += 1;
                    }
                }
                var line_scores: []f32 = &.{};
                if (use_sidecar and req.num_lines > 0) {
                    const sh = &self.spotlight_head.?;
                    const scored = try sh.scoreTokensAndLines(
                        allocator,
                        out_f32[0 .. n_total_heads * ctx_len],
                        ctx_len,
                        req.num_lines,
                        req.line_entries,
                        req.line_weights,
                    );
                    allocator.free(scored.token_scores);
                    line_scores = scored.line_scores;
                }
                q_scores[qi] = .{ .token_scores = token_scores, .line_scores = line_scores, .head_scores = head_scores };
            } else {
                const token_scores = try allocator.alloc(f32, ctx_len);
                errdefer allocator.free(token_scores);
                @memcpy(token_scores, out_f32[0..ctx_len]);
                var line_scores: []f32 = &.{};
                if (use_sidecar and req.num_lines > 0) {
                    const sh = &self.spotlight_head.?;
                    line_scores = try sh.calibrateWeightedLines(
                        allocator,
                        token_scores,
                        req.num_lines,
                        req.line_entries,
                        req.line_weights,
                    );
                }
                q_scores[qi] = .{ .token_scores = token_scores, .line_scores = line_scores };
            }
            q_done += 1;
        }

        return .{ .query_scores = q_scores };
    }

    pub fn backend(self: *Mistral5Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(Mistral5Engine, self);
    }

    pub fn setPpChannels(
        self: *Mistral5Engine,
        pp_in: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel,
        pp_out: [abi.HIX2_TP_MAX_WORLD]?*p2p_pp.StageChannel,
    ) void {
        self.rn.pp_in = pp_in;
        self.rn.pp_out = pp_out;
    }

    fn ppStageRunStep(
        ptr: *anyopaque,
        slot_idx: usize,
        tokens: []const u32,
        pos_start: u32,
        do_sample: bool,
        sampling: api.SamplingParams,
        pp_seq: u32,
    ) anyerror!?u32 {
        const self: *Mistral5Engine = @ptrCast(@alignCast(ptr));
        if (slot_idx >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot_idx];
        if (pos_start == 0) {
            self.rn.releaseSeqBlocks(&sl.seq) catch {};
            try runner_mod.resetSeqSlot(self.allocator, self.device, self.rn.ranks, &sl.seq);
            sl.seq.pos = 0;
            sl.processed_pos = 0;
            sl.generated_count = 0;
            sl.in_use = true;
            sl.sampling = sampling;
        }
        sl.in_use = true;
        sl.sampling = sampling;
        sl.seq.pos = pos_start;
        self.rn.pp_seq = if (pp_seq == 0) 1 else pp_seq;
        const is_decode = (pos_start > 0 and tokens.len == 1 and sl.processed_pos >= pos_start);
        const seqs = [_]*types.SeqSlot{&sl.seq};
        const tps = [_][]const u32{tokens};
        try self.rn.forwardTokens(&seqs, &tps, is_decode, do_sample, null);
        sl.seq.pos = pos_start + @as(u32, @intCast(tokens.len));
        sl.processed_pos = pos_start + tokens.len;
        if (do_sample) {
            const tok = try self.sampleSingleRow(sl, 0);
            sl.generated_count += 1;
            sl.pending_tok = tok;
            return tok;
        }
        return null;
    }

    fn ppStageRunBatchStep(
        ptr: *anyopaque,
        items: []const pp_coord.BatchDecodeItem,
        pp_seq: u32,
        out_tokens: []u32,
    ) anyerror!void {
        const self: *Mistral5Engine = @ptrCast(@alignCast(ptr));
        if (items.len == 0 or items.len > runner_mod.MAX_LOGIT_ROWS) return error.InvalidBatchSize;
        const do_sample = (out_tokens.len == items.len);
        var tok_bufs: [runner_mod.MAX_LOGIT_ROWS][1]u32 = undefined;
        var seq_ptrs: [runner_mod.MAX_LOGIT_ROWS]*types.SeqSlot = undefined;
        var tok_slices: [runner_mod.MAX_LOGIT_ROWS][]const u32 = undefined;
        var all_greedy = true;
        for (items, 0..) |it, bi| {
            if (it.slot_idx >= self.slots.len) return error.InvalidSlot;
            const sl = &self.slots[it.slot_idx];
            sl.in_use = true;
            sl.sampling = it.sampling;
            sl.seq.pos = it.pos_start;
            tok_bufs[bi] = .{it.token};
            seq_ptrs[bi] = &sl.seq;
            tok_slices[bi] = &tok_bufs[bi];
            if (it.sampling.temperature > 0.0 or it.sampling.top_k == 1 or it.sampling.top_p < 1.0) {
                all_greedy = false;
            }
        }
        self.rn.pp_seq = if (pp_seq == 0) 1 else pp_seq;
        try self.rn.forwardTokens(seq_ptrs[0..items.len], tok_slices[0..items.len], true, do_sample, null);
        if (do_sample) {
            if (all_greedy) {
                try self.rn.argmaxStepTokens(@intCast(items.len), out_tokens[0..items.len]);
            } else {
                for (items, 0..) |it, bi| {
                    out_tokens[bi] = try self.sampleSingleRow(&self.slots[it.slot_idx], @intCast(bi));
                }
            }
        }
        for (items, 0..) |it, bi| {
            const sl = &self.slots[it.slot_idx];
            sl.seq.pos = it.pos_start + 1;
            sl.processed_pos = it.pos_start + 1;
            if (do_sample) {
                sl.generated_count += 1;
                sl.pending_tok = out_tokens[bi];
            }
        }
    }

    fn ppStageResetSlot(ptr: *anyopaque, slot_idx: usize) void {
        const self: *Mistral5Engine = @ptrCast(@alignCast(ptr));
        if (slot_idx >= self.slots.len) return;
        const sl = &self.slots[slot_idx];
        self.rn.releaseSeqBlocks(&sl.seq) catch {};
        sl.in_use = false;
        sl.seq.pos = 0;
        sl.processed_pos = 0;
        sl.generated_count = 0;
    }

    fn ppStageSnapshotMetrics(ptr: *anyopaque) api.EngineMetricsSnapshot {
        const self: *Mistral5Engine = @ptrCast(@alignCast(ptr));
        return self.snapshotMetrics();
    }

    fn ppStageModelInfo(ptr: *anyopaque) backend_mod.ModelInfo {
        const self: *Mistral5Engine = @ptrCast(@alignCast(ptr));
        return self.modelInfo();
    }

    fn ppStageDeinit(ptr: *anyopaque) void {
        const self: *Mistral5Engine = @ptrCast(@alignCast(ptr));
        self.deinit();
    }

    const pp_stage_vtable = pp_coord.StageHandle.VTable{
        .runStep = ppStageRunStep,
        .runBatchStep = ppStageRunBatchStep,
        .max_batch_decode = runner_mod.MAX_LOGIT_ROWS,
        .resetSlot = ppStageResetSlot,
        .snapshotMetrics = ppStageSnapshotMetrics,
        .modelInfo = ppStageModelInfo,
        .deinit = ppStageDeinit,
    };

    pub fn asPpStage(self: *Mistral5Engine) pp_coord.StageHandle {
        return .{ .ptr = self, .vtable = &pp_stage_vtable };
    }
};

test "Mistral5 estimateVramBreakdown and computePoolBlocksForBudget account for GLP steering" {
    var mc = std.mem.zeroes(model_config.ModelConfig);
    mc.arch = .mistral5;
    mc.hidden_size = 2048;
    mc.num_hidden_layers = 24;
    mc.head_dim = 128;
    mc.wide_residual_streams = 3;
    mc.gdp_n_v_heads = 8;
    mc.dsa_head_dim = 128;
    mc.n_routed_experts = 32;
    mc.num_experts_per_tok = 4;
    const info = weights_mod.PackVramInfo{
        .mc = mc,
        .quant_mode = .hi2_v6,
        .n_gdp = 12,
        .n_dsa = 12,
        .has_mtp = false,
        .has_vision = false,
        .weights_bytes_per_rank = 4 * 1024 * 1024 * 1024,
        .vis_weights_bytes = 0,
    };
    const cfg_base = EngineConfig{ .max_seq_len = 8192, .max_active_seqs = 1 };
    const cfg_steer = EngineConfig{
        .max_seq_len = 8192,
        .max_active_seqs = 1,
        .steer_file = "dummy.glp",
        .steer_vram_bytes = 256 * 1024 * 1024,
    };
    const br_base = estimateVramBreakdown(&info, cfg_base, 1);
    const br_steer = estimateVramBreakdown(&info, cfg_steer, 1);
    try std.testing.expectEqual(@as(u64, 0), br_base.steer_bytes);
    try std.testing.expectEqual(@as(u64, 256 * 1024 * 1024), br_steer.steer_bytes);
    try std.testing.expectEqual(br_base.total_bytes + 256 * 1024 * 1024, br_steer.total_bytes);

    const tight_budget = br_base.total_bytes + 64 * 1024 * 1024;
    const blocks_base = computePoolBlocksForBudget(&info, cfg_base, 1, tight_budget);
    const blocks_steer = computePoolBlocksForBudget(&info, cfg_steer, 1, tight_budget);
    try std.testing.expect(blocks_steer < blocks_base);
}

test "mistral5 batched MTP eligibility checks max_m capacity and boundary alignment" {
    // 3 slots * 2 = 6 rows exceeds max_m = 4 -> rejected, fits max_m = 6 -> accepted.
    try std.testing.expect(!Mistral5Engine.canBatchMtpState(true, true, true, 4, 3, true, 0.0, 120, 125, 0, 4096, true));
    try std.testing.expect(Mistral5Engine.canBatchMtpState(true, true, true, 6, 3, true, 0.0, 120, 125, 0, 4096, true));

    // Odd slot right before 128-token prefix checkpoint must drop to 1-token boundary alignment when radix is active.
    try std.testing.expect(!Mistral5Engine.canBatchMtpState(true, true, true, 8, 2, true, 0.0, 120, 127, 0, 4096, true));
    // Without radix cache, boundary alignment is not triggered.
    try std.testing.expect(Mistral5Engine.canBatchMtpState(true, true, true, 8, 2, true, 0.0, 120, 127, 0, 4096, false));
}

test "mistral5 resolvedMtpMaxK and effectiveGdpBanks keep TP=1/2 zero-extra-VRAM for K<=1 or MTP off" {
    var mc = std.mem.zeroes(model_config.ModelConfig);
    mc.arch = .mistral5;
    mc.hidden_size = 3072;
    mc.num_hidden_layers = 44;
    mc.head_dim = 256;
    mc.wide_residual_streams = 3;
    mc.gdp_n_qk_heads = 24;
    mc.gdp_n_v_heads = 24;
    mc.gdp_qk_head_dim = 128;
    mc.gdp_v_head_dim = 64;
    mc.gdp_conv_kernel_size = 4;
    mc.dsa_head_dim = 128;
    mc.n_routed_experts = 512;
    mc.num_experts_per_tok = 10;
    mc.mtp_depth = 3;

    const info_no_mtp = weights_mod.PackVramInfo{
        .mc = mc,
        .quant_mode = .hi2_v6,
        .n_gdp = 19,
        .n_dsa = 7,
        .has_mtp = false,
        .has_vision = false,
        .weights_bytes_per_rank = 8 * 1024 * 1024 * 1024,
        .vis_weights_bytes = 0,
    };
    var info_mtp = info_no_mtp;
    info_mtp.has_mtp = true;

    const cfg_auto = EngineConfig{ .max_seq_len = 8192, .max_active_seqs = 1 };
    const cfg_step_k1 = EngineConfig{ .max_seq_len = 8192, .max_active_seqs = 1, .mtp_steps = .k1 };
    const cfg_step_k2 = EngineConfig{ .max_seq_len = 8192, .max_active_seqs = 1, .mtp_steps = .k2 };
    const cfg_k1 = EngineConfig{ .max_seq_len = 8192, .max_active_seqs = 1, .mtp_max_k = 1 };
    const cfg_k2 = EngineConfig{ .max_seq_len = 8192, .max_active_seqs = 1, .mtp_max_k = 2 };
    const cfg_off = EngineConfig{ .max_seq_len = 8192, .max_active_seqs = 1, .use_mtp = false };

    try std.testing.expectEqual(@as(u32, 0), resolvedMtpMaxK(cfg_auto, &mc, false));
    try std.testing.expectEqual(@as(u32, 3), resolvedMtpMaxK(cfg_auto, &mc, true));
    try std.testing.expectEqual(@as(u32, 1), resolvedMtpMaxK(cfg_step_k1, &mc, true));
    try std.testing.expectEqual(@as(u32, 2), resolvedMtpMaxK(cfg_step_k2, &mc, true));
    try std.testing.expectEqual(@as(u32, 0), resolvedMtpMaxKForMode(cfg_auto, &mc, false, .auto));
    try std.testing.expectEqual(@as(u32, 0), resolvedMtpMaxKForMode(cfg_off, &mc, true, .k3));
    try std.testing.expectEqual(@as(u32, 3), resolvedMtpMaxKForMode(cfg_auto, &mc, true, .auto));
    try std.testing.expectEqual(@as(u32, 1), resolvedMtpMaxKForMode(cfg_auto, &mc, true, .k1));
    try std.testing.expectEqual(@as(u32, 2), resolvedMtpMaxKForMode(cfg_auto, &mc, true, .k2));
    try std.testing.expectEqual(@as(u32, 1), resolvedMtpMaxKForMode(cfg_k1, &mc, true, .k3));
    try std.testing.expectEqual(@as(u32, 2), resolvedMtpMaxKForMode(cfg_k2, &mc, true, .k3));

    try std.testing.expectEqual(@as(u32, 1), effectiveGdpBanks(cfg_auto, &mc, false));
    try std.testing.expectEqual(@as(u32, 1), effectiveGdpBanks(cfg_off, &mc, true));
    try std.testing.expectEqual(@as(u32, 2), effectiveGdpBanks(cfg_step_k1, &mc, true));
    try std.testing.expectEqual(@as(u32, 3), effectiveGdpBanks(cfg_step_k2, &mc, true));
    try std.testing.expectEqual(@as(u32, 2), effectiveGdpBanks(cfg_k1, &mc, true));
    try std.testing.expectEqual(@as(u32, 3), effectiveGdpBanks(cfg_k2, &mc, true));
    try std.testing.expectEqual(@as(u32, 4), effectiveGdpBanks(cfg_auto, &mc, true));

    // Verify 2-bank wrapper matches K=1 identically on TP=1 and TP=2, and scales proportionally for 1/3/4 banks.
    for ([_]u32{ 1, 2 }) |tp| {
        const g1 = estimateGdpBytesPerSlotWithBanks(&mc, 19, true, 8192, tp, 1);
        const g2 = estimateGdpBytesPerSlotWithBanks(&mc, 19, true, 8192, tp, 2);
        const g3 = estimateGdpBytesPerSlotWithBanks(&mc, 19, true, 8192, tp, 3);
        const g4 = estimateGdpBytesPerSlotWithBanks(&mc, 19, true, 8192, tp, 4);
        try std.testing.expectEqual(estimateGdpBytesPerSlot(&mc, 19, true, 8192, tp), g2);
        try std.testing.expect(g1 < g2 and g2 < g3 and g3 < g4);
        // Each added bank scales linearly up to the final 4 KiB page alignment.
        try std.testing.expect(@abs(@as(i64, @intCast(g3 - g2)) - @as(i64, @intCast(g2 - g1))) <= 4096);
        try std.testing.expect(@abs(@as(i64, @intCast(g4 - g3)) - @as(i64, @intCast(g3 - g2))) <= 4096);

        const br1 = estimateVramBreakdown(&info_mtp, cfg_k1, tp);
        const br3 = estimateVramBreakdown(&info_mtp, cfg_auto, tp);
        try std.testing.expectEqual(br1.kv_per_slot_bytes + (g4 - g2), br3.kv_per_slot_bytes);
        const budget = br3.total_bytes + 64 * 1024 * 1024;
        const blks_k1 = computePoolBlocksForBudget(&info_mtp, cfg_k1, tp, budget);
        const blks_k3 = computePoolBlocksForBudget(&info_mtp, cfg_auto, tp, budget);
        try std.testing.expect(blks_k1 >= blks_k3);
    }
}

test "mistral5 MtpSlotTracker renewal estimator and concurrency-adaptive K selection" {
    // Renewal identity trials = min(accepted + 1, drafted) gives consistent steady-state alpha across K=1 and K=3.
    var t1 = MtpSlotTracker{ .alpha_ema = 0.70, .alpha_decay = 0.85 };
    var t3 = MtpSlotTracker{ .alpha_ema = 0.70, .alpha_decay = 0.85 };
    // Mean geometric length for p=0.75 at K=3: 2.25/3 = 0.75; at K=1: 0.75/1 = 0.75.
    t1.observe(1, 1);
    t1.observe(1, 1);
    t1.observe(1, 1);
    t1.observe(0, 1);
    try std.testing.expect(t1.alpha_ema > 0.68 and t1.alpha_ema < 0.78);
    // Single K=3 step with 2 accepted drafts -> 3 trials -> trial-weighted ratio-of-EMAs.
    t3.observe(2, 3);
    const exp_tri = 0.85 * 1.0 + 0.15 * 3.0;
    const exp_acc = 0.85 * 0.70 + 0.15 * 2.0;
    try std.testing.expectApproxEqAbs(exp_acc / exp_tri, t3.alpha_ema, 1e-9);
    // All 3 drafts accepted -> 3 trials -> pulls unbiased estimate upward.
    t3.observe(3, 3);
    try std.testing.expect(t3.alpha_ema > 0.75);

    // Exact renewal ratio-of-EMAs eliminates Jensen downward bias across draft depths.
    // Geometric(p=0.50) at K=3: E[acc]/E[tri] = 0.875/1.75 = 0.500 (naive E[acc/tri] = 0.333).
    var unbiased = MtpSlotTracker{ .alpha_decay = 0.99 };
    var naive_ema: f64 = 0.72;
    var rng = std.Random.DefaultPrng.init(0x5eed);
    const rand = rng.random();
    var sum_unbiased: f64 = 0.0;
    var sum_naive: f64 = 0.0;
    const n_iters: usize = 4000;
    for (0..n_iters) |_| {
        var acc: u32 = 0;
        for (0..3) |_| {
            if (rand.float(f64) < 0.50) acc += 1 else break;
        }
        const trials: u32 = if (acc < 3) acc + 1 else 3;
        naive_ema = 0.99 * naive_ema + 0.01 * (@as(f64, @floatFromInt(acc)) / @as(f64, @floatFromInt(trials)));
        unbiased.observe(acc, 3);
        if (unbiased.verify_steps > 500) {
            sum_unbiased += unbiased.alpha_ema;
            sum_naive += naive_ema;
        }
    }
    const mean_unbiased = sum_unbiased / @as(f64, @floatFromInt(n_iters - 500));
    const mean_naive = sum_naive / @as(f64, @floatFromInt(n_iters - 500));
    try std.testing.expectApproxEqAbs(@as(f64, 0.50), mean_unbiased, 0.03);
    try std.testing.expect(mean_naive < 0.38);

    // High acceptance (0.80): K=3 at c=1,2; K=2 at c=3; K=1 at c=4 (m=8 fast GEMV); skip at c>=5 unless >=0.88.
    try std.testing.expectEqual(@as(u32, 3), MtpSlotTracker.selectK(.auto, 1, 3, 16, 0.80, 1024, 128));
    try std.testing.expectEqual(@as(u32, 3), MtpSlotTracker.selectK(.auto, 2, 3, 16, 0.80, 1024, 128));
    try std.testing.expectEqual(@as(u32, 2), MtpSlotTracker.selectK(.auto, 3, 3, 16, 0.80, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1), MtpSlotTracker.selectK(.auto, 4, 3, 16, 0.80, 1024, 128));
    try std.testing.expectEqual(@as(u32, 0), MtpSlotTracker.selectK(.auto, 5, 3, 16, 0.80, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1), MtpSlotTracker.selectK(.auto, 5, 3, 16, 0.90, 1024, 128));

    // Typical acceptance (0.50..0.60): K=2 at c=1,2; K=1 at c=3,4; adaptive skip at c=4 (<0.45) and c>=5.
    try std.testing.expectEqual(@as(u32, 2), MtpSlotTracker.selectK(.auto, 1, 3, 16, 0.55, 1024, 128));
    try std.testing.expectEqual(@as(u32, 2), MtpSlotTracker.selectK(.auto, 2, 3, 16, 0.55, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1), MtpSlotTracker.selectK(.auto, 3, 3, 16, 0.55, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1), MtpSlotTracker.selectK(.auto, 4, 3, 16, 0.55, 1024, 128));
    try std.testing.expectEqual(@as(u32, 0), MtpSlotTracker.selectK(.auto, 4, 3, 16, 0.35, 1024, 128));
    try std.testing.expectEqual(@as(u32, 0), MtpSlotTracker.selectK(.auto, 8, 3, 16, 0.55, 1024, 128));
    // Low acceptance never latches K=0 at c=1..3 so EMA can recover when acceptance rises.
    try std.testing.expectEqual(@as(u32, 1), MtpSlotTracker.selectK(.auto, 1, 3, 16, 0.10, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1), MtpSlotTracker.selectK(.auto, 2, 3, 16, 0.10, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1), MtpSlotTracker.selectK(.auto, 3, 3, 16, 0.10, 1024, 128));

    // Overrides, max_m guard, token room, and radix checkpoint distance bounds.
    try std.testing.expectEqual(@as(u32, 1), MtpSlotTracker.selectK(.k1, 1, 3, 16, 0.90, 1024, 128));
    try std.testing.expectEqual(@as(u32, 2), MtpSlotTracker.selectK(.k2, 4, 3, 16, 0.20, 1024, 128));
    try std.testing.expectEqual(@as(u32, 2), MtpSlotTracker.selectK(.k3, 2, 2, 16, 0.90, 1024, 128));
    try std.testing.expectEqual(@as(u32, 1), MtpSlotTracker.selectK(.k3, 3, 3, 8, 0.90, 1024, 128));
    try std.testing.expectEqual(@as(u32, 0), MtpSlotTracker.selectK(.k3, 1, 3, 16, 0.90, 1, 128));
    try std.testing.expectEqual(@as(u32, 2), MtpSlotTracker.selectK(.k3, 1, 3, 16, 0.90, 3, 128));
    try std.testing.expectEqual(@as(u32, 0), MtpSlotTracker.selectK(.k3, 1, 3, 16, 0.90, 1024, 1));
    try std.testing.expectEqual(@as(u32, 2), MtpSlotTracker.selectK(.k3, 1, 3, 16, 0.90, 1024, 3));

    // Optional StepCostModel hook: null preserves heuristic identically; calibrated curve respects caps & floor.
    try std.testing.expectEqual(
        MtpSlotTracker.selectK(.auto, 1, 3, 16, 0.80, 1024, 128),
        MtpSlotTracker.selectKWithCostModel(.auto, 1, 3, 16, 0.80, 1024, 128, null, 2, 16),
    );
    const k_hi = MtpSlotTracker.selectKWithCostModel(
        .auto,
        1,
        3,
        16,
        0.85,
        1024,
        128,
        &spec.adaptive_cost.v620_tp4_mtp_cost,
        2,
        16,
    );
    try std.testing.expect(k_hi >= 2 and k_hi <= 3);
    try std.testing.expectEqual(
        @as(u32, 2),
        MtpSlotTracker.selectKWithCostModel(
            .auto,
            1,
            3,
            16,
            0.05,
            1024,
            128,
            &spec.adaptive_cost.v620_tp4_mtp_cost,
            2,
            0,
        ),
    );
}

test "mistral5 K=1..3 circular GDP bank rollback, radix checkpoint guard, and batch draft trimming" {
    // 4-bank circular index wraparound: next_bank = (base_bank + n_acc) % 4.
    const n_banks: u32 = 4;
    try std.testing.expectEqual(@as(u32, 3), (3 + 0) % n_banks); // all rejected -> stays at base bank
    try std.testing.expectEqual(@as(u32, 0), (3 + 1) % n_banks); // partial 1/3 accepted
    try std.testing.expectEqual(@as(u32, 1), (3 + 2) % n_banks); // partial 2/3 accepted
    try std.testing.expectEqual(@as(u32, 2), (3 + 3) % n_banks); // full 3/3 accepted

    // Radix alignment distance keeps pos + 1 + K <= next checkpoint (128).
    try std.testing.expectEqual(@as(u32, 128), Mistral5Engine.nextDecodeRadixCheckpoint(124, 0));
    try std.testing.expectEqual(@as(usize, 4), Mistral5Engine.radixDistToNextCheckpoint(124, 0, true));
    try std.testing.expectEqual(@as(usize, 2), Mistral5Engine.radixDistToNextCheckpoint(126, 0, true));
    try std.testing.expect(!Mistral5Engine.isDecodeBoundaryAlignNeeded(126, 0, true));
    try std.testing.expect(Mistral5Engine.isDecodeBoundaryAlignNeeded(127, 0, true));
    try std.testing.expectEqual(@as(usize, 128), Mistral5Engine.radixDistToNextCheckpoint(128, 128, true));

    // Batch trimming respects min(max_m, 16) total verify rows without dropping prefix drafts.
    var d3 = [_]u32{ 3, 3, 3 };
    try std.testing.expect(Mistral5Engine.trimBatchMtpDraftCounts(&d3, 16));
    try std.testing.expectEqualSlices(u32, &.{ 3, 3, 3 }, &d3);

    var d5 = [_]u32{ 3, 3, 3, 3, 3 };
    try std.testing.expect(Mistral5Engine.trimBatchMtpDraftCounts(&d5, 16));
    var sum_rows: u32 = 0;
    for (d5) |k| {
        try std.testing.expect(k >= 2 and k <= 3);
        sum_rows += 1 + k;
    }
    try std.testing.expectEqual(@as(u32, 16), sum_rows);

    var d3_tight = [_]u32{ 3, 3, 3 };
    try std.testing.expect(!Mistral5Engine.trimBatchMtpDraftCounts(&d3_tight, 4));
}

test "mistral5 --no-vision drops ViT weights and vision scratch from VRAM budget" {
    var mc = std.mem.zeroes(model_config.ModelConfig);
    mc.arch = .mistral5;
    mc.hidden_size = 3072;
    mc.num_hidden_layers = 44;
    mc.head_dim = 256;
    mc.wide_residual_streams = 3;
    mc.gdp_n_qk_heads = 24;
    mc.gdp_n_v_heads = 24;
    mc.gdp_qk_head_dim = 128;
    mc.gdp_v_head_dim = 64;
    mc.gdp_conv_kernel_size = 4;
    mc.dsa_head_dim = 128;
    mc.n_routed_experts = 512;
    mc.num_experts_per_tok = 10;
    mc.vis_hidden_size = 1024;
    mc.vis_intermediate_size = 4096;
    mc.vis_num_hidden_layers = 24;
    mc.vis_num_attention_heads = 16;
    mc.vis_patch_size = 14;
    mc.vis_spatial_merge_size = 2;
    mc.vis_image_size = 1540;

    const vis_w_b: u64 = 800 * 1024 * 1024;
    const info = weights_mod.PackVramInfo{
        .mc = mc,
        .quant_mode = .hi2_v6,
        .n_gdp = 19,
        .n_dsa = 7,
        .has_mtp = true,
        .has_vision = true,
        .weights_bytes_per_rank = 18 * 1024 * 1024 * 1024,
        .vis_weights_bytes = vis_w_b,
    };

    const cfg_vis = EngineConfig{ .max_seq_len = 262_144, .max_active_seqs = 4, .kv_mode = .int8_per32, .kv_resident_tokens = 0 };
    const cfg_novis = EngineConfig{ .max_seq_len = 262_144, .max_active_seqs = 4, .kv_mode = .int8_per32, .kv_resident_tokens = 0, .no_vision = true };

    const br_vis = estimateVramBreakdown(&info, cfg_vis, 2);
    const br_novis = estimateVramBreakdown(&info, cfg_novis, 2);
    try std.testing.expect(br_vis.vision_scratch_bytes > 1024 * 1024 * 1024);
    try std.testing.expectEqual(@as(u64, 0), br_novis.vision_scratch_bytes);
    try std.testing.expectEqual(br_vis.weights_bytes - vis_w_b, br_novis.weights_bytes);
    try std.testing.expectEqual(br_vis.total_bytes - vis_w_b - br_vis.vision_scratch_bytes, br_novis.total_bytes);

    const tight_budget = br_vis.weights_bytes + br_vis.scratch_bytes + br_vis.vision_scratch_bytes +
        br_vis.gdp_per_slot_bytes * @as(u64, cfg_vis.max_active_seqs) + 128 * 1024 * 1024;
    const blks_vis = computePoolBlocksForBudget(&info, cfg_vis, 2, tight_budget);
    const blks_novis = computePoolBlocksForBudget(&info, cfg_novis, 2, tight_budget);
    try std.testing.expect(blks_novis > blks_vis);
}

test "mistral5 adaptive zero-K preserves MTP KV sync and recovers when concurrency drops" {
    const greedy = util.sampling.SamplingParams{ .max_tokens = 256, .temperature = 0.0 };

    // At c=5 with default alpha_ema=0.72, auto selects K=0 and must set sync_only=true
    // rather than invalidating mtp_kv_valid permanently.
    const c5_plan = Mistral5Engine.planSlotMtpState(
        true,
        3,
        true,
        greedy,
        8192,
        100,
        10,
        0,
        true,
        .auto,
        16,
        0.72,
        5,
        true,
        true,
    );
    try std.testing.expectEqual(@as(u32, 0), c5_plan.k_next);
    try std.testing.expect(c5_plan.sync_only);

    // Same at c=4 when alpha_ema < 0.45.
    const c4_low_plan = Mistral5Engine.planSlotMtpState(
        true,
        3,
        true,
        greedy,
        8192,
        100,
        10,
        0,
        true,
        .auto,
        16,
        0.30,
        4,
        true,
        true,
    );
    try std.testing.expectEqual(@as(u32, 0), c4_low_plan.k_next);
    try std.testing.expect(c4_low_plan.sync_only);

    // Multi-sequence batch when m5_gdp_split is disabled: sync without wasting drafts,
    // then resume drafting when concurrency drops to c=1.
    const no_gdp_split_c2 = Mistral5Engine.planSlotMtpState(
        true,
        3,
        true,
        greedy,
        8192,
        100,
        10,
        0,
        true,
        .auto,
        16,
        0.72,
        2,
        true,
        false,
    );
    try std.testing.expectEqual(@as(u32, 0), no_gdp_split_c2.k_next);
    try std.testing.expect(no_gdp_split_c2.sync_only);

    // Once active concurrency falls (c=2 or c=1), the slot recovers K >= 1 seamlessly.
    const c2_rec = Mistral5Engine.planSlotMtpState(
        true,
        3,
        true,
        greedy,
        8192,
        105,
        15,
        0,
        true,
        .auto,
        16,
        0.72,
        2,
        true,
        true,
    );
    try std.testing.expectEqual(@as(u32, 2), c2_rec.k_next);
    try std.testing.expect(!c2_rec.sync_only);

    const c1_rec = Mistral5Engine.planSlotMtpState(
        true,
        3,
        true,
        greedy,
        8192,
        105,
        15,
        0,
        true,
        .auto,
        16,
        0.72,
        1,
        true,
        true,
    );
    try std.testing.expectEqual(@as(u32, 3), c1_rec.k_next);
    try std.testing.expect(!c1_rec.sync_only);

    // Radix checkpoint distance == 1 also preserves sync_only=true.
    const radix_pause = Mistral5Engine.planSlotMtpState(
        true,
        3,
        true,
        greedy,
        8192,
        127,
        10,
        0,
        true,
        .auto,
        16,
        0.72,
        1,
        true,
        true,
    );
    try std.testing.expectEqual(@as(u32, 0), radix_pause.k_next);
    try std.testing.expect(radix_pause.sync_only);

    // Permanent / ineligible conditions must NOT sync_only or revive MTP.
    const invalid_kv = Mistral5Engine.planSlotMtpState(
        true,
        3,
        false,
        greedy,
        8192,
        100,
        10,
        0,
        true,
        .auto,
        16,
        0.72,
        1,
        true,
        true,
    );
    try std.testing.expectEqual(@as(u32, 0), invalid_kv.k_next);
    try std.testing.expect(!invalid_kv.sync_only);

    const non_greedy = Mistral5Engine.planSlotMtpState(
        true,
        3,
        true,
        .{ .max_tokens = 256, .temperature = 0.6 },
        8192,
        100,
        10,
        0,
        true,
        .auto,
        16,
        0.72,
        1,
        true,
        true,
    );
    try std.testing.expectEqual(@as(u32, 0), non_greedy.k_next);
    try std.testing.expect(!non_greedy.sync_only);

    const tail_room = Mistral5Engine.planSlotMtpState(
        true,
        3,
        true,
        .{ .max_tokens = 11, .temperature = 0.0 },
        8192,
        100,
        10,
        0,
        true,
        .auto,
        16,
        0.72,
        1,
        true,
        true,
    );
    try std.testing.expectEqual(@as(u32, 0), tail_room.k_next);
    try std.testing.expect(!tail_room.sync_only);

    const not_batch_sync = Mistral5Engine.planSlotMtpState(
        true,
        3,
        true,
        greedy,
        8192,
        100,
        10,
        0,
        true,
        .auto,
        16,
        0.72,
        5,
        false,
        false,
    );
    try std.testing.expectEqual(@as(u32, 0), not_batch_sync.k_next);
    try std.testing.expect(!not_batch_sync.sync_only);
}

test "mistral5 batched draft step KV block reservation avoids overcommitting last free block" {
    var reserved: u32 = 0;
    const free_blocks: u32 = 1;

    // Candidate requiring 0 extra blocks succeeds without consuming the free block.
    try std.testing.expect(Mistral5Engine.tryReserveExtraBlocks(0, &reserved, free_blocks));
    try std.testing.expectEqual(@as(u32, 0), reserved);

    // First candidate needing 1 block reserves the lone free block.
    try std.testing.expect(Mistral5Engine.tryReserveExtraBlocks(1, &reserved, free_blocks));
    try std.testing.expectEqual(@as(u32, 1), reserved);

    // Second candidate needing 1 block is rejected so it keeps its shorter draft prefix
    // instead of hitting OutOfKvBlocks inside forwardMtpMultiSeqEx.
    try std.testing.expect(!Mistral5Engine.tryReserveExtraBlocks(1, &reserved, free_blocks));
    try std.testing.expectEqual(@as(u32, 1), reserved);
}

test "Mistral5 estimateVramBreakdown and computePoolBlocksForBudget support MoeExpertPager offload" {
    var mc = std.mem.zeroes(model_config.ModelConfig);
    mc.arch = .mistral5;
    mc.hidden_size = 3072;
    mc.num_hidden_layers = 40;
    mc.head_dim = 128;
    mc.wide_residual_streams = 4;
    mc.gdp_n_v_heads = 32;
    mc.dsa_head_dim = 128;
    mc.n_routed_experts = 128;
    mc.num_experts_per_tok = 8;
    const info = weights_mod.PackVramInfo{
        .mc = mc,
        .quant_mode = .hi2_v6,
        .n_gdp = 28,
        .n_dsa = 12,
        .n_moe = 36,
        .has_mtp = true,
        .has_vision = false,
        .weights_bytes_per_rank = 30 * 1024 * 1024 * 1024,
        .non_moe_weights_bytes_per_rank = 7 * 1024 * 1024 * 1024,
        .moe_experts_bytes_per_rank = 23 * 1024 * 1024 * 1024,
        .max_moe_page_bytes = 6 * 1024 * 1024,
        .mtp_weights_bytes_per_rank = 512 * 1024 * 1024,
        .vis_weights_bytes = 0,
    };

    const cfg_full = EngineConfig{ .max_seq_len = 262_144, .max_active_seqs = 1, .kv_mode = .int8_per32, .kv_resident_tokens = 65_536 };
    const cfg_off = EngineConfig{
        .max_seq_len = 262_144,
        .max_active_seqs = 1,
        .kv_mode = .int8_per32,
        .kv_resident_tokens = 65_536,
        .moe_offload_vram_mb = 10_240,
    };
    const cfg_no_mtp = EngineConfig{
        .max_seq_len = 262_144,
        .max_active_seqs = 1,
        .kv_mode = .int8_per32,
        .kv_resident_tokens = 65_536,
        .use_mtp = false,
        .moe_offload_vram_mb = 10_240,
    };

    const br_full = estimateVramBreakdown(&info, cfg_full, 1);
    const br_off = estimateVramBreakdown(&info, cfg_off, 1);
    const br_no_mtp = estimateVramBreakdown(&info, cfg_no_mtp, 1);

    try std.testing.expectEqual(@as(u64, 0), br_full.moe_offload_vram_bytes);
    try std.testing.expectEqual(@as(u64, 10_240 * 1024 * 1024), br_off.moe_offload_vram_bytes);
    try std.testing.expectEqual(@as(u64, 7 * 1024 * 1024 * 1024 + 10_240 * 1024 * 1024), br_off.weights_bytes);
    try std.testing.expectEqual(br_off.weights_bytes - 512 * 1024 * 1024, br_no_mtp.weights_bytes);

    // On 1x V620 (28.8 GiB budget), 30 GiB full weights leave 0 KV blocks while 17 GiB offloaded leaves >= 16384 blocks (262K ctx).
    const v620_budget: u64 = 29 * 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(u32, 0), computePoolBlocksForBudget(&info, cfg_full, 1, v620_budget));
    try std.testing.expect(computePoolBlocksForBudget(&info, cfg_off, 1, v620_budget) >= 16_384);
}

test "mistral5 two-pass step planner reserves decode lookahead before prefill and evicts Radix LRU for prefill chunks" {
    const MockPool = struct {
        free_blocks: u32,
        evictable_blocks: u32,
        evict_calls: u32 = 0,
        evict_requested_sum: usize = 0,

        pub fn freeBlocksCount(self: *const @This()) u32 {
            return self.free_blocks;
        }

        pub fn evictRadixLru(self: *@This(), target_blocks: usize) usize {
            self.evict_calls += 1;
            self.evict_requested_sum += target_blocks;
            const take: u32 = @intCast(@min(target_blocks, @as(usize, self.evictable_blocks)));
            self.evictable_blocks -= take;
            self.free_blocks += take;
            return take;
        }
    };

    const bs = types.KV_BLOCK_SIZE;

    // 1. Prefill slot at index 0 must NOT steal the sole free block needed by decode slot at index 1
    //    (multi-step MTP lookahead=4 crosses block boundary), nor bypass reserved_dec_blocks.
    {
        var pool = MockPool{ .free_blocks = 1, .evictable_blocks = 0 };
        const slots = [_]Mistral5Engine.StepSlotView{
            .{
                .in_use = true,
                .req_id = 1,
                .is_prefill = true,
                .prompt_len = bs * 4,
                .processed_pos = bs,
                .seq_pos = bs,
                .owned_blocks = 1,
                .dec_lookahead = 1,
            },
            .{
                .in_use = true,
                .req_id = 2,
                .is_prefill = false,
                .prompt_len = 16,
                .processed_pos = 16,
                .seq_pos = bs - 2, // +4 lookahead crosses into block 2 -> needs 1 extra block
                .owned_blocks = 1,
                .dec_lookahead = 4,
            },
        };
        const plan = Mistral5Engine.planTwoPassStep(&slots, 262_144, 2048, true, &pool);
        try std.testing.expectEqual(@as(usize, 1), plan.n_dec);
        try std.testing.expectEqual(@as(usize, 1), plan.dec_indices[0]);
        try std.testing.expectEqual(@as(u32, 1), plan.reserved_dec_blocks);
        try std.testing.expectEqual(@as(?usize, null), plan.pf_index);
    }

    // 2. When prefill executes (prefer_prefill=true or decode-free), Pass 2 evicts enough Radix LRU
    //    blocks for the whole prefill chunk_target while keeping reserved_dec_blocks protected.
    {
        var pool = MockPool{ .free_blocks = 1, .evictable_blocks = 6 };
        const slots = [_]Mistral5Engine.StepSlotView{
            .{
                .in_use = true,
                .req_id = 10,
                .is_prefill = true,
                .prompt_len = bs * 5,
                .processed_pos = bs,
                .seq_pos = bs,
                .owned_blocks = 1,
                .dec_lookahead = 1,
            },
            .{
                .in_use = true,
                .req_id = 11,
                .is_prefill = false,
                .prompt_len = 16,
                .processed_pos = 16,
                .seq_pos = bs, // +4 lookahead needs 1 extra block
                .owned_blocks = 1,
                .dec_lookahead = 4,
            },
        };
        const max_chunk = bs * 2; // chunk_target with n_dec>0 is min(max_chunk, 512) = min(2*bs, 512)
        const expected_chunk = Mistral5Engine.prefillChunkTarget(bs * 4, max_chunk, 1);
        const expected_pf_blks = std.math.divCeil(u32, expected_chunk, bs) catch unreachable;
        const plan = Mistral5Engine.planTwoPassStep(&slots, 262_144, max_chunk, true, &pool);
        try std.testing.expectEqual(@as(usize, 1), plan.n_dec);
        try std.testing.expectEqual(@as(u32, 1), plan.reserved_dec_blocks);
        try std.testing.expectEqual(@as(?usize, 0), plan.pf_index);
        try std.testing.expectEqual(@as(u32, 1), pool.evict_calls);
        try std.testing.expectEqual(@as(usize, expected_pf_blks), pool.evict_requested_sum);

        const cap = Mistral5Engine.prefillAvailChunkCap(
            bs * 4,
            max_chunk,
            plan.n_dec,
            pool.freeBlocksCount(),
            plan.reserved_dec_blocks,
            1,
            bs,
        );
        try std.testing.expectEqual(expected_chunk, cap);
        // Decode slot's reserved block remains unconsumed by prefillAvailChunkCap.
        try std.testing.expect(pool.freeBlocksCount() >= plan.reserved_dec_blocks + expected_pf_blks);
    }

    // 3. Prefill chunk cap respects reserved_dec_blocks even when Radix cache is empty.
    {
        // free_blocks=2, reserved_dec_blocks=1 -> prefill sees at most 1 block (bs tokens) plus trailing space.
        const cap = Mistral5Engine.prefillAvailChunkCap(bs * 4, bs * 4, 1, 2, 1, 1, bs);
        try std.testing.expectEqual(@min(@as(u32, 512), bs), cap);
    }

    // 4. computeDecodeLookahead must preserve full 1+K (4 for K=3) without u2 wraparound.
    {
        try std.testing.expectEqual(@as(u32, 4), Mistral5Engine.computeDecodeLookahead(true, 16, true, 3, false, 0.0, 262_144, 197_214));
        try std.testing.expectEqual(@as(u32, 3), Mistral5Engine.computeDecodeLookahead(true, 16, true, 2, false, 0.0, 262_144, 197_214));
        try std.testing.expectEqual(@as(u32, 2), Mistral5Engine.computeDecodeLookahead(true, 16, true, 1, false, 0.0, 262_144, 197_214));
        try std.testing.expectEqual(@as(u32, 1), Mistral5Engine.computeDecodeLookahead(true, 16, true, 3, true, 0.0, 262_144, 197_214));
        try std.testing.expectEqual(@as(u32, 1), Mistral5Engine.computeDecodeLookahead(true, 1, true, 3, false, 0.0, 262_144, 197_214));
        try std.testing.expectEqual(@as(u32, 2), Mistral5Engine.computeDecodeLookahead(true, 16, true, 3, false, 0.0, 262_144, 262_141));
    }
}

test "Mistral5 Vision ON 262K fits 7624 MiB per rank when has_vcn_jpeg is false" {
    var mc = std.mem.zeroes(model_config.ModelConfig);
    mc.arch = .mistral5;
    mc.hidden_size = 3072;
    mc.num_hidden_layers = 44;
    mc.num_attention_heads = 32;
    mc.head_dim = 128;
    mc.intermediate_size = 4096;
    mc.d_rel = 12288;
    mc.shared_expert_intermediate_size = 4096;
    mc.vocab_size = 262144;
    mc.wide_residual_streams = 4;
    mc.gdp_n_v_heads = 32;
    mc.dsa_n_heads = 32;
    mc.dsa_head_dim = 128;
    mc.dsa_topk = 2048;
    mc.moe_latent_dim = 1024;
    mc.n_routed_experts = 512;
    mc.num_experts_per_tok = 8;
    mc.vis_image_size = 1540;
    mc.vis_patch_size = 14;
    mc.vis_hidden_size = 2048;
    mc.vis_num_hidden_layers = 30;
    mc.vis_num_attention_heads = 16;
    mc.vis_intermediate_size = 6144;
    mc.vis_spatial_merge_size = 2;

    const vis_b: u64 = 3185 * 1024 * 1024;
    const non_moe_b: u64 = 1274 * 1024 * 1024 + vis_b;
    const moe_b: u64 = 7122 * 1024 * 1024;
    const info = weights_mod.PackVramInfo{
        .mc = mc,
        .quant_mode = .hi2_v6,
        .n_gdp = 33,
        .n_dsa = 11,
        .n_moe = 43,
        .has_mtp = true,
        .has_vision = true,
        .weights_bytes_per_rank = non_moe_b + moe_b,
        .non_moe_weights_bytes_per_rank = non_moe_b,
        .moe_experts_bytes_per_rank = moe_b,
        .max_moe_page_bytes = 524_288,
        .mtp_weights_bytes_per_rank = 280 * 1024 * 1024,
        .vis_weights_bytes = vis_b,
    };

    const budget: u64 = 7624 * 1024 * 1024;
    const base_cfg = EngineConfig{
        .max_seq_len = 262_144,
        .max_chunk = 512,
        .max_active_seqs = 1,
        .kv_mode = .int8_per32,
        .kv_resident_tokens = 65_536,
        .moe_offload_vram_mb = 512,
        .no_vision = false,
        .has_vcn_jpeg = true,
    };
    const br_vcn = estimateVramBreakdown(&info, base_cfg, 4);
    var no_vcn_cfg = base_cfg;
    no_vcn_cfg.has_vcn_jpeg = false;
    const br_no_vcn = estimateVramBreakdown(&info, no_vcn_cfg, 4);

    const expected_vcn_delta: u64 = vcn_pool_mod.VcnVisionPool.estimatedSlotsBytesForBudget(
        vision_mod.MAX_STAGE_DIM,
        vision_mod.MAX_STAGE_PIXELS,
    ) + 64 * 1024 * 1024;
    try std.testing.expectEqual(br_no_vcn.vision_scratch_bytes + expected_vcn_delta, br_vcn.vision_scratch_bytes);
    try std.testing.expect(br_vcn.vision_scratch_bytes >= br_no_vcn.vision_scratch_bytes + vcn_pool_mod.VcnVisionPool.estimatedSlotsBytes(16_000, 4_000));
    try std.testing.expect(br_vcn.vision_scratch_bytes >= br_no_vcn.vision_scratch_bytes + vcn_pool_mod.VcnVisionPool.estimatedSlotsBytes(4_096, 16_384));
    try std.testing.expect(br_no_vcn.total_bytes < budget);

    // Accepted large CPU image (e.g. 16000x4000 JPEG <= 64M pixels) must fit within budgeted scratch,
    // while exceeding MAX_STAGE_PIXELS / MAX_STAGE_DIM must be rejected.
    const vc = vision_mod.Mistral5VisionConfig.fromModelConfig(mc);
    const act_b = vision_mod.Mistral5Vision.actBytes(vc, vc.maxPatches());
    const cpu_staging_budget = br_no_vcn.vision_scratch_bytes - act_b;
    const raw_16k_4k: u64 = 16_000 * 4_000 * 3;
    const tmp_16k_4k: u64 = 4_000 * @as(u64, vc.max_image_size) * 3 * @sizeOf(f32);
    try vision_mod.validateStageDims(16_000, 4_000);
    try vision_mod.validateStageDims(4_096, 16_384);
    try std.testing.expect(raw_16k_4k + tmp_16k_4k <= cpu_staging_budget);
    try std.testing.expectError(error.InvalidImageDimensions, vision_mod.validateStageDims(0, 100));
    try std.testing.expectError(error.ImageTooLarge, vision_mod.validateStageDims(16_384, 16_384));
    try std.testing.expectError(error.ImageTooLarge, vision_mod.validateStageDims(16_385, 1));
}

test "Mistral5 KirKvO1 Tier-0 VRAM sizing is O(1) across 64K and 262K for FP16/INT8 and streaming/non-streaming" {
    try std.testing.expectEqual(kv_o1_mod.KV_MODE_FP16, types.kvO1BlockMode(.fp16));
    try std.testing.expectEqual(kv_o1_mod.KV_MODE_INT8_PLANAR_SYM, types.kvO1BlockMode(.int8_per32));

    var mc = model_config.defaultsForArch(.mistral5);
    mc.quant_format = .hi2_v6_1;
    const info = weights_mod.PackVramInfo{
        .mc = mc,
        .quant_mode = .hi2_v6,
        .weights_bytes_per_rank = 16 * 1024 * 1024 * 1024,
        .non_moe_weights_bytes_per_rank = 4 * 1024 * 1024 * 1024,
        .n_gdp = 27,
        .n_dsa = 9,
        .n_moe = 36,
        .has_mtp = true,
        .has_vision = false,
        .vis_weights_bytes = 0,
    };

    const ko_on = kv_o1_mod.KvO1EngineOptions.fromBudget(.active_fuse, 4096);
    var ko_shadow = ko_on;
    ko_shadow.mode = .shadow_observe;

    for ([_]types.KvCacheMode{ .fp16, .int8_per32 }) |kv_mode| {
        for ([_]u32{ 0, 65_536 }) |res_toks| {
            const off_262k = estimateVramBreakdown(&info, .{
                .max_seq_len = 262_144,
                .max_chunk = 512,
                .max_active_seqs = 2,
                .kv_mode = kv_mode,
                .kv_resident_tokens = res_toks,
                .use_mtp = false,
            }, 4);
            const on_64k = estimateVramBreakdown(&info, .{
                .max_seq_len = 65_536,
                .max_chunk = 512,
                .max_active_seqs = 2,
                .kv_mode = kv_mode,
                .kv_resident_tokens = res_toks,
                .kv_o1 = ko_on,
                .use_mtp = false,
            }, 4);
            const on_262k = estimateVramBreakdown(&info, .{
                .max_seq_len = 262_144,
                .max_chunk = 512,
                .max_active_seqs = 2,
                .kv_mode = kv_mode,
                .kv_resident_tokens = res_toks,
                .kv_o1 = ko_on,
                .use_mtp = false,
            }, 4);
            const sh_262k = estimateVramBreakdown(&info, .{
                .max_seq_len = 262_144,
                .max_chunk = 512,
                .max_active_seqs = 2,
                .kv_mode = kv_mode,
                .kv_resident_tokens = res_toks,
                .kv_o1 = ko_shadow,
                .use_mtp = false,
            }, 4);

            const expected_blks: u32 = 2 * ko_on.perSeqTier0Blocks(512);
            try std.testing.expectEqual(expected_blks, on_64k.kv_pool_blocks);
            try std.testing.expectEqual(on_64k.kv_pool_blocks, on_262k.kv_pool_blocks);
            try std.testing.expectEqual(on_64k.kv_pool_bytes, on_262k.kv_pool_bytes);
            try std.testing.expectEqual(on_64k.kv_o1_bytes, on_262k.kv_o1_bytes);
            try std.testing.expect(on_262k.kv_o1_bytes > 0);
            try std.testing.expect(on_262k.kv_pool_bytes + on_262k.kv_o1_bytes < off_262k.kv_pool_bytes);
            try std.testing.expectEqual(off_262k.kv_pool_blocks, sh_262k.kv_pool_blocks);
            try std.testing.expectEqual(off_262k.kv_pool_bytes, sh_262k.kv_pool_bytes);

            // Regression for PRRT_kwDOWFp85c7JIUQf: with --kv-o1 on, computePoolBlocksForBudget
            // and estimateVramBreakdown must exclude MTP pools even when info.has_mtp && cfg.use_mtp.
            var info_with_mtp_w = info;
            info_with_mtp_w.mtp_weights_bytes_per_rank = 512 * 1024 * 1024;
            var info_no_mtp = info;
            info_no_mtp.has_mtp = false;
            info_no_mtp.weights_bytes_per_rank -= info_with_mtp_w.mtp_weights_bytes_per_rank;
            info_no_mtp.mtp_weights_bytes_per_rank = 0;
            const cfg_o1_mtp_flag = EngineConfig{
                .max_seq_len = 262_144,
                .max_chunk = 512,
                .max_active_seqs = 2,
                .kv_mode = kv_mode,
                .kv_resident_tokens = res_toks,
                .kv_o1 = ko_on,
                .use_mtp = true,
            };
            const br_o1_with_flag = estimateVramBreakdown(&info_with_mtp_w, cfg_o1_mtp_flag, 4);
            const br_o1_no_mtp = estimateVramBreakdown(&info_no_mtp, cfg_o1_mtp_flag, 4);
            try std.testing.expectEqual(br_o1_no_mtp.total_bytes, br_o1_with_flag.total_bytes);
            try std.testing.expectEqual(br_o1_no_mtp.kv_pool_bytes, br_o1_with_flag.kv_pool_bytes);
            const tight_budget = br_o1_no_mtp.total_bytes + 16 * 1024;
            try std.testing.expectEqual(
                computePoolBlocksForBudget(&info_no_mtp, cfg_o1_mtp_flag, 4, tight_budget),
                computePoolBlocksForBudget(&info_with_mtp_w, cfg_o1_mtp_flag, 4, tight_budget),
            );
            try std.testing.expect(computePoolBlocksForBudget(&info_with_mtp_w, cfg_o1_mtp_flag, 4, tight_budget) >= expected_blks);
        }
    }
}

test "Mistral5 estimateVisionScratchBytes bounds VCN staging from accepted source dimensions" {
    var mc = model_config.defaultsForArch(.mistral5);
    mc.vis_image_size = 1540;
    const info = weights_mod.PackVramInfo{
        .mc = mc,
        .quant_mode = .hi2_v6,
        .has_vision = true,
        .has_mtp = true,
        .n_gdp = 1,
        .n_dsa = 1,
        .n_moe = 1,
        .weights_bytes_per_rank = 1024 * 1024,
        .mtp_weights_bytes_per_rank = 0,
        .non_moe_weights_bytes_per_rank = 1024 * 1024,
        .max_moe_page_bytes = 512 * 1024,
        .vis_weights_bytes = 0,
    };
    const no_vcn = estimateVisionScratchBytes(&info, .{ .no_vision = false, .has_vcn_jpeg = false });
    const with_vcn = estimateVisionScratchBytes(&info, .{ .no_vision = false, .has_vcn_jpeg = true });
    const expected_delta: u64 = vcn_pool_mod.VcnVisionPool.estimatedSlotsBytesForBudget(
        vision_mod.MAX_STAGE_DIM,
        vision_mod.MAX_STAGE_PIXELS,
    ) + 64 * 1024 * 1024;
    try std.testing.expectEqual(expected_delta, with_vcn - no_vcn);
    try std.testing.expect(expected_delta < 300 * 1024 * 1024);
}

test "Mistral5 Spotlight GQA ABI builder covers split-KV planar-sym and validation" {
    const a_f16 = try buildSpotlightGqaArgs(.{
        .q_va = 0x1000,
        .kv_pool_va = 0x2000,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .out_scores_va = 0x5000,
        .num_q_heads = 16,
        .num_kv_heads = 1,
        .head_dim = 256,
        .kv_mode = .fp16,
        .q_m = 4,
        .q_pos_start = 64,
        .ctx_start = 0,
        .ctx_len = 64,
        .inv_q_total = 0.25,
    });
    try std.testing.expectEqual(@as(u32, abi.HIX2_SPOTLIGHT_GQA_KV_PLANAR_SPLIT), a_f16.kv_layout);
    try std.testing.expectEqual(@as(u32, abi.HIX2_SPOTLIGHT_GQA_KV_MODE_FP16), a_f16.kv_mode);
    try std.testing.expectEqual(@as(u32, types.KV_BLOCK_SIZE), a_f16.block_size);
    try std.testing.expectEqual(@as(u32, 0), a_f16.window);
    try std.testing.expectEqual(@as(u32, 1), a_f16.num_kv_heads);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / @sqrt(256.0)), a_f16.attn_scale, 1.0e-6);

    const a_i8 = try buildSpotlightGqaArgs(.{
        .q_va = 0x1000,
        .kv_pool_va = 0x2000,
        .kv_host_pool_va = 0x6000,
        .kv_res_va = 0x7000,
        .kv_res_count = 32,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .out_scores_va = 0x5000,
        .num_q_heads = 16,
        .num_kv_heads = 1,
        .head_dim = 256,
        .kv_mode = .int8_per32,
        .q_m = 4,
        .q_pos_start = 64,
        .ctx_start = 0,
        .ctx_len = 64,
        .inv_q_total = 0.25,
    });
    try std.testing.expectEqual(@as(u32, abi.HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PLANAR_SYM), a_i8.kv_mode);
    try std.testing.expectEqual(@as(u64, 0x6000), a_i8.kv_host_pool_va);
    try std.testing.expectEqual(@as(u64, 0x7000), a_i8.kv_res_va);
    try std.testing.expectEqual(@as(u32, 32), a_i8.kv_res_count);

    const a_tk = try buildSpotlightGqaArgs(.{
        .q_va = 0x1000,
        .kv_pool_va = 0x2000,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .out_scores_va = 0x5000,
        .topk_ids_va = 0x8000,
        .topk = 2048,
        .num_q_heads = 16,
        .num_kv_heads = 1,
        .head_dim = 256,
        .kv_mode = .fp16,
        .q_m = 4,
        .q_pos_start = 4096,
        .ctx_start = 0,
        .ctx_len = 4096,
        .inv_q_total = 0.25,
    });
    try std.testing.expectEqual(@as(u64, 0x8000), a_tk.topk_ids_va);
    try std.testing.expectEqual(@as(u32, 2048), a_tk.topk);

    // Fail-closed: non-zero topk_ids_va requires topk > 0.
    try std.testing.expectError(error.InvalidSpotlightRequest, buildSpotlightGqaArgs(.{
        .q_va = 0x1000,
        .kv_pool_va = 0x2000,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .out_scores_va = 0x5000,
        .topk_ids_va = 0x8000,
        .topk = 0,
        .num_q_heads = 16,
        .num_kv_heads = 1,
        .head_dim = 256,
        .kv_mode = .fp16,
        .q_m = 4,
        .q_pos_start = 4096,
        .ctx_start = 0,
        .ctx_len = 4096,
        .inv_q_total = 0.25,
    }));

    // Fail-closed: streaming residency table requires a backing host pool VA.
    try std.testing.expectError(error.InvalidSpotlightRequest, buildSpotlightGqaArgs(.{
        .q_va = 0x1000,
        .kv_pool_va = 0x2000,
        .kv_res_va = 0x7000,
        .block_table_va = 0x3000,
        .lse_l2_va = 0x4000,
        .out_scores_va = 0x5000,
        .num_q_heads = 16,
        .num_kv_heads = 1,
        .head_dim = 256,
        .kv_mode = .int8_per32,
        .q_m = 4,
        .q_pos_start = 64,
        .ctx_start = 0,
        .ctx_len = 64,
        .inv_q_total = 0.25,
    }));

    try std.testing.expect(computeSpotlightProbeSlice(32, 16, 0, 32) == null);
    const sl = computeSpotlightProbeSlice(32, 16, 40, 64).?;
    try std.testing.expectEqual(@as(u32, 8), sl.q_off);
    try std.testing.expectEqual(@as(u32, 8), sl.q_m);
    try std.testing.expectEqual(@as(u32, 40), sl.q_pos_start);
}

test "Mistral5 engine and runner semantic closure" {
    std.testing.refAllDecls(Mistral5Engine);
    std.testing.refAllDecls(runner_mod.Runner);
    std.testing.refAllDecls(weights_mod);
}

test "Mistral5 FITQ 2.0 VRAM breakdown tracks MoE pager pool and Metal kernel bundle" {
    const mc = model_config.defaultsForArch(.mistral5);
    const info = weights_mod.PackVramInfo{
        .mc = mc,
        .quant_mode = .fitq2,
        .has_vision = false,
        .has_mtp = true,
        .n_gdp = 1,
        .n_dsa = 1,
        .n_moe = 2,
        .weights_bytes_per_rank = 16 * 1024 * 1024 * 1024,
        .mtp_weights_bytes_per_rank = 512 * 1024 * 1024,
        .non_moe_weights_bytes_per_rank = 4 * 1024 * 1024 * 1024,
        .max_moe_page_bytes = 64 * 1024 * 1024,
        .vis_weights_bytes = 0,
    };
    const br = estimateVramBreakdown(&info, .{ .max_seq_len = 65_536, .max_active_seqs = 2, .moe_offload_vram_mb = 2048 }, 1);
    try std.testing.expectEqual(@as(u64, 2048 * 1024 * 1024), br.moe_offload_vram_bytes);
    try std.testing.expect(br.weights_bytes >= br.moe_offload_vram_bytes);
}
