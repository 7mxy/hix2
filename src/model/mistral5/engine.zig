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
const glp_runtime = @import("../glp_runtime.zig");

pub const max_batch_slots: usize = 8;

pub const EngineConfig = struct {
    max_seq_len: u32 = 131_072,
    max_chunk: u32 = 512,
    max_active_seqs: usize = 4,
    served_model_name: []const u8 = "mistral5-nano",
    kv_mode: types.KvCacheMode = .fp16,
    kv_pool_blocks: u32 = 0,
    kv_resident_tokens: u32 = 0,
    enforce_min_safe_ring: bool = true,
    enable_prefix_cache: bool = true,
    max_snapshots: usize = 32,
    use_mtp: bool = true,
    mtp_swap_order: bool = true,
    enforce_zero_eager_decode: bool = false,
    weights_vram_budget: usize = 0,
    scratch_vram_budget: usize = 0,
    kv_vram_budget: usize = 0,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    moe_offload_disk_path: ?[]const u8 = null,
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
    kv_stream_vram_bytes: u64 = 0,
    kv_host_bytes: u64 = 0,
    kv_ring_slots: u32 = 0,
    kv_stream_active: bool = false,
    kv_pool_blocks: u32,
    kv_per_slot_bytes: u64,
    steer_bytes: u64 = 0,
    total_bytes: u64,
};

pub fn effectiveWeightsBytes(info: *const weights_mod.PackVramInfo, cfg: EngineConfig) u64 {
    const pager_active = (cfg.moe_offload_vram_mb > 0 and info.quant_mode == .hi2_v6 and info.n_moe > 0 and info.non_moe_weights_bytes_per_rank > 0);
    const base: u64 = if (pager_active)
        info.non_moe_weights_bytes_per_rank + @as(u64, cfg.moe_offload_vram_mb) * 1024 * 1024
    else
        info.weights_bytes_per_rank;
    if (!cfg.use_mtp and info.has_mtp) {
        return base -| info.mtp_weights_bytes_per_rank;
    }
    return base;
}

pub fn estimateGdpBytesPerSlot(
    mc: *const model_config.ModelConfig,
    n_gdp: u32,
    has_mtp: bool,
    max_seq_len: u32,
    tp_world: u32,
) u64 {
    const h_loc: u64 = mc.gdp_n_v_heads / tp_world;
    const gdp_bank_bytes: u64 =
        h_loc * 128 * 3 * 2 +
        h_loc * 3 * 128 * 3 * 2 +
        h_loc * 3 * 64 * 3 * 2 +
        h_loc * 64 * 128 * 4;
    const gdp_tot: u64 = @as(u64, n_gdp) * types.GDP_BANKS * gdp_bank_bytes;
    const max_blocks: u64 = std.math.divCeil(u32, max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
    const bt_bytes: u64 = @max(@as(u64, 256), max_blocks * 4);
    const mtp_h: u64 = if (has_mtp) @as(u64, mc.hidden_size) * 2 + 256 else 0;
    return std.mem.alignForward(u64, gdp_tot + bt_bytes + mtp_h + 4096, 4096);
}

pub fn kvPoolBlockBytesTotal(
    mc: *const model_config.ModelConfig,
    n_dsa: u32,
    has_mtp: bool,
    kv_mode: types.KvCacheMode,
) u64 {
    const n_dsa_all: u64 = n_dsa + @as(u64, if (has_mtp) 1 else 0);
    return n_dsa_all * (types.kvPoolBlockBytes(kv_mode, mc.head_dim) * 2 + types.kvPoolBlockBytes(kv_mode, mc.dsa_head_dim));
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
        m * top_k * 4 +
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
        32 * @as(u64, max_seq_len) * 4 +
        m * mc.dsa_topk * 4 +
        dsa_dec_m * dsa_qh * 64 * hd * 4 +
        dsa_dec_m * dsa_qh * 64 * 4 +
        m * dsa_qh * hd * 2 +
        4096;
    const moe_raw: u64 =
        m * (n_exp * 2 + top_k * 4 + top_k * 4 + top_k * e_hid_loc * 2 + top_k * l_lat * 2 + l_lat * 2) +
        (m * top_k + n_exp * 32 + 64) * 16 +
        4096;
    const steer_raw: u64 = m * H * 4 + 4096;
    const raw: u64 = perm_raw + @max(gdp_raw, @max(dsa_raw, @max(moe_raw, steer_raw))) + 8 * 1024 * 1024;
    return std.mem.alignForward(u64, raw, 4096);
}

fn estimateVisionScratchBytes(info: *const weights_mod.PackVramInfo) u64 {
    if (!info.has_vision) return 0;
    const vc = vision_mod.Mistral5VisionConfig.fromModelConfig(info.mc);
    // VCN permits frames up to 16384/side with <=256 MiB NV12 (<=512 MiB RGB + 16384*max_image_size*12 resize_tmp + 2*256 MiB VCN slots).
    const staging_b: u64 = 512 * 1024 * 1024 + 16384 * @as(u64, vc.max_image_size) * 3 * @sizeOf(f32) + 512 * 1024 * 1024;
    return std.mem.alignForward(u64, vision_mod.Mistral5Vision.actBytes(vc, vc.maxPatches()) + staging_b, 4096);
}

pub fn estimateVramBreakdown(
    info: *const weights_mod.PackVramInfo,
    cfg: EngineConfig,
    tp_world: u32,
) VramBreakdown {
    const gdp_per = estimateGdpBytesPerSlot(&info.mc, info.n_gdp, info.has_mtp, cfg.max_seq_len, tp_world);
    const sc = estimateScratchBytes(&info.mc, cfg.max_chunk, cfg.max_seq_len, tp_world);
    const vis_sc = estimateVisionScratchBytes(info);
    const pool_blks = effectivePoolBlocks(cfg.max_seq_len, cfg.max_active_seqs, cfg.kv_pool_blocks);
    const n_dsa_all: usize = @as(usize, info.n_dsa) + @as(usize, if (info.has_mtp) 1 else 0);
    var pool_bytes: u64 = 0;
    var stream_vram: u64 = 0;
    var host_bytes: u64 = 0;
    var ring_slots: u32 = 0;
    const stream_active = (cfg.kv_resident_tokens > 0);
    if (!stream_active) {
        const blk_b = kvPoolBlockBytesTotal(&info.mc, info.n_dsa, info.has_mtp, cfg.kv_mode);
        pool_bytes = std.mem.alignForward(u64, @as(u64, pool_blks) * blk_b + 65_536, 4096);
    } else {
        const idx_b = kvIdxPoolBlockBytesTotal(&info.mc, info.n_dsa, info.has_mtp, cfg.kv_mode);
        const idx_pool_bytes = std.mem.alignForward(u64, @as(u64, pool_blks) * idx_b + 65_536, 4096);
        const min_safe = dsa_kvstream.computeMinSafeRingSlots(cfg.max_active_seqs, info.mc.dsa_topk, pool_blks);
        const n_ring = dsa_kvstream.computeEffectiveRingSlots(cfg.kv_resident_tokens, pool_blks, min_safe, cfg.enforce_min_safe_ring);
        const plan = dsa_kvstream.planFromParams(info.mc.head_dim, n_dsa_all, cfg.kv_mode, pool_blks, n_ring);
        pool_bytes = idx_pool_bytes + plan.vram_total_bytes;
        stream_vram = plan.vram_total_bytes;
        host_bytes = plan.host_total_bytes;
        ring_slots = @intCast(n_ring);
    }
    const kv_tot = gdp_per * @as(u64, cfg.max_active_seqs) + pool_bytes + 8 * 1024 * 1024;
    const wb = effectiveWeightsBytes(info, cfg);
    const pager_pool_b: u64 = if (cfg.moe_offload_vram_mb > 0 and info.quant_mode == .hi2_v6 and info.n_moe > 0 and info.non_moe_weights_bytes_per_rank > 0)
        @as(u64, cfg.moe_offload_vram_mb) * 1024 * 1024
    else
        0;
    const sb = steerVramBytes(info, cfg);
    const kv_per_equiv = gdp_per + pool_bytes / @max(@as(u64, 1), cfg.max_active_seqs);
    return .{
        .weights_bytes = wb,
        .moe_offload_vram_bytes = pager_pool_b,
        .scratch_bytes = sc,
        .vision_scratch_bytes = vis_sc,
        .gdp_per_slot_bytes = gdp_per,
        .kv_pool_bytes = pool_bytes,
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
    const gdp_per = estimateGdpBytesPerSlot(&info.mc, info.n_gdp, info.has_mtp, cfg.max_seq_len, tp_world);
    const sc = estimateScratchBytes(&info.mc, cfg.max_chunk, cfg.max_seq_len, tp_world);
    const vis_sc = estimateVisionScratchBytes(info);
    const sb = steerVramBytes(info, cfg);
    const overhead = effectiveWeightsBytes(info, cfg) + sc + vis_sc + gdp_per * @as(u64, cfg.max_active_seqs) + sb + 8 * 1024 * 1024;
    if (budget_bytes <= overhead) return 0;
    const rem_pool_aligned = (budget_bytes - overhead) & ~@as(u64, 4095);
    if (rem_pool_aligned <= 65_536) return 0;
    const min_blks: u64 = std.math.divCeil(u32, cfg.max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
    const max_useful: u64 = min_blks * @as(u64, @max(@as(usize, 1), cfg.max_active_seqs));
    if (cfg.kv_resident_tokens == 0) {
        const blk_b = kvPoolBlockBytesTotal(&info.mc, info.n_dsa, info.has_mtp, cfg.kv_mode);
        if (blk_b == 0) return 0;
        const fit: u64 = (rem_pool_aligned - 65_536) / blk_b;
        return @intCast(@min(fit, max_useful));
    }

    const n_dsa_all: usize = @as(usize, info.n_dsa) + @as(usize, if (info.has_mtp) 1 else 0);
    const min_safe = dsa_kvstream.computeMinSafeRingSlots(cfg.max_active_seqs, info.mc.dsa_topk, @intCast(max_useful));
    const n_ring = dsa_kvstream.computeEffectiveRingSlots(cfg.kv_resident_tokens, @intCast(max_useful), min_safe, cfg.enforce_min_safe_ring);
    const ring_plan = dsa_kvstream.planFromParams(info.mc.head_dim, n_dsa_all, cfg.kv_mode, 1, n_ring);
    const stream_fixed = 65_536 + ring_plan.vram_total_bytes + 4096;
    if (rem_pool_aligned <= stream_fixed) return 0;
    const idx_blk_b = kvIdxPoolBlockBytesTotal(&info.mc, info.n_dsa, info.has_mtp, cfg.kv_mode);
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
    draft_tok: u32 = 0,

    fn freeVision(sl: *Slot, allocator: std.mem.Allocator) void {
        if (sl.vis_emb.len > 0) allocator.free(sl.vis_emb);
        if (sl.vis_dst_pos.len > 0) allocator.free(sl.vis_dst_pos);
        sl.vis_emb = &.{};
        sl.vis_dst_pos = &.{};
    }
};

const GdpSnapSlot = struct {
    used: bool = false,
    last_used_seq: u64 = 0,
    steer_cache_salt: u128 = 0,
    rank_bufs: [types.MAX_TP_WORLD][]u8 = @splat(&.{}),
};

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
    prefer_prefill: bool = false,
    vision: ?vision_mod.Mistral5Vision = null,
    vision_cfg: vision_mod.Mistral5VisionConfig = .{},
    vcn_ctx: ?vcn.VcnContext = null,
    vcn_pool: ?vcn_pool_mod.VcnVisionPool = null,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    total_mtp_drafted: u64 = 0,
    total_mtp_accepted: u64 = 0,
    total_radix_hits: u64 = 0,
    total_radix_evictions: u64 = 0,
    prof: ?*prof_mod.ProfSession = null,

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
        const info = try weights_mod.readPackVramInfo(allocator, pack_path, tp_world);
        var cfg = cfg_in;
        cfg.max_active_seqs = std.math.clamp(cfg.max_active_seqs, 1, max_batch_slots);
        cfg.kv_pool_blocks = effectivePoolBlocks(cfg.max_seq_len, cfg.max_active_seqs, cfg.kv_pool_blocks);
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

        const offload_cfg_opt: ?expert_pager.MoeOffloadConfig = if (cfg.moe_offload_vram_mb > 0 and info.quant_mode == .hi2_v6 and info.n_moe > 0) .{
            .dev_idx = dev_indices[0],
            .vram_kind = mem_kind,
            .vram_budget_mb = cfg.moe_offload_vram_mb,
            .ram_budget_mb = cfg.moe_offload_ram_mb,
            .disk_path = cfg.moe_offload_disk_path,
            .min_slots_per_layer = @max(@as(usize, 8), info.mc.num_experts_per_tok),
            .non_inclusive = util.env.isMoeNonInclusiveEnabled(),
        } else null;

        var rn = try runner_mod.Runner.initEx(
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
            cfg.use_mtp,
            offload_cfg_opt,
        );
        errdefer rn.deinit();
        rn.enforce_zero_eager_decode = cfg.enforce_zero_eager_decode;
        if (cfg.steer_file) |sf| {
            try rn.attachSteer(io, sf, cfg.steer_alpha, cfg.steer_layers, cfg.steer_allow_hook_mismatch, dev_indices, mem_kind);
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

        for (slots) |*sl| {
            const seq = try runner_mod.allocSeqSlot(allocator, device, rn.ranks, cfg.max_seq_len);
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
            .active_mtp = cfg.use_mtp and (rn.ranks[0].w.mtp != null),
        };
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
        self.vcn_ctx = try vcn.VcnContext.openForRenderMinor(self.allocator, drm_render_minor);
        errdefer {
            if (self.vcn_ctx) |*vc| vc.deinit();
            self.vcn_ctx = null;
        }
        self.vcn_pool = try vcn_pool_mod.VcnVisionPool.init(self.device, self.rn.ranks[0].dev_idx);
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
            self.total_requests_completed += 1;
        }
    }

    fn extraBlocksForEndPos(seq: *const types.SeqSlot, max_seq_len: u32, end_pos: u32) u32 {
        const clamped = @min(max_seq_len, end_pos);
        const req_blks = std.math.divCeil(u32, clamped, types.KV_BLOCK_SIZE) catch unreachable;
        return req_blks -| @as(u32, @intCast(seq.blocks.items.len));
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
            var free_slot: ?*Slot = null;
            var reserved_active_blks: u32 = 0;
            for (self.slots) |*sl| {
                if (!sl.in_use) {
                    if (free_slot == null) free_slot = sl;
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
            const min_need: u32 = @min(self.cfg.max_seq_len, @as(u32, @intCast(wr0.prompt_tokens.len + 1)));
            const need_blks = std.math.divCeil(u32, min_need, types.KV_BLOCK_SIZE) catch unreachable;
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
            sl.draft_tok = 0;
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

        // Populate MTP DSA KV cache across the prompt chunk when MTP is enabled
        if (self.active_mtp) {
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
            if (want_logits) {
                sl.draft_tok = try self.rn.forwardMtpDraftStep(&sl.seq, 0, y0, start_pos + @as(u32, @intCast(chunk)) - 1, true, null);
                sl.has_draft = true;
            }
        }

        sl.seq.pos += @intCast(chunk);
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
            self.total_requests_completed += 1;
            return;
        }

        sl.pending_tok = y0;
        try self.emitToken(sl, y0);
    }

    fn runMtpVerifyStep(self: *Mistral5Engine, sl: *Slot) !void {
        const mode: aql_graph.GraphCaptureMode = if (self.cfg.enforce_zero_eager_decode)
            .strict_zero_eager
        else
            .allow_eager_fallback;
        var capture_sink = try aql_graph.GraphCaptureSink.init(mode, true);

        const base_pos = sl.seq.pos;
        const base_bank = sl.seq.active_bank;
        const draft = sl.draft_tok;
        const pair = [2]u32{ sl.pending_tok, draft };
        const seqs = [_]*types.SeqSlot{&sl.seq};
        const tps = [_][]const u32{&pair};

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        if (self.prof) |p| p.beginKernelTraceStep();
        errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
        try self.rn.forwardTokens(&seqs, &tps, true, true, &capture_sink);

        var targets: [2]u32 = undefined;
        try self.rn.argmaxStepTokens(2, &targets);
        if (self.prof) |p| {
            p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, 0, 1, 0, 0, false, capture_sink.replayed, false, 0);
        }
        self.total_decode_steps += 1;
        self.total_mtp_drafted += 1;

        if (targets[0] == draft) {
            // Accepted both pending_tok (at base_pos) and draft (at base_pos+1)
            self.total_mtp_accepted += 1;
            sl.seq.pos = base_pos + 2;
            sl.seq.active_bank = (base_bank + 1) % @as(u32, types.GDP_BANKS);
            sl.processed_pos += 2;

            try self.emitToken(sl, draft);
            if (sl.in_use) {
                const t1_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
                if (self.prof) |p| p.beginKernelTraceStep();
                errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
                var mtp_sink = try aql_graph.GraphCaptureSink.init(mode, true);
                const mtp_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &mtp_sink else null;
                const t1 = targets[1];
                const pair_mtp = [2]u32{ draft, t1 };
                sl.draft_tok = try self.rn.forwardMtpBatchEx(&sl.seq, &pair_mtp, base_pos, false, true, true, mtp_sink_ptr, null);
                sl.pending_tok = t1;
                sl.has_draft = true;
                if (self.prof) |p| {
                    p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
                    p.recordStepEx(prof_mod.nowMonotonicNs() -| t1_ns, 0, 1, 0, 0, false, mtp_sink.replayed, false, 0);
                }
                try self.emitToken(sl, t1);
            }
        } else {
            // Rejected draft: base_bank holds exact GDP state after pending_tok (zero rollback!)
            sl.seq.pos = base_pos + 1;
            sl.seq.active_bank = base_bank;
            sl.processed_pos += 1;

            const t0 = targets[0];
            try self.emitToken(sl, t0);
            if (sl.in_use) {
                const t1_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
                if (self.prof) |p| p.beginKernelTraceStep();
                errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
                var mtp_sink = try aql_graph.GraphCaptureSink.init(mode, true);
                const mtp_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &mtp_sink else null;
                sl.draft_tok = try self.rn.forwardMtpDraftStep(&sl.seq, 0, t0, base_pos, false, mtp_sink_ptr);
                sl.pending_tok = t0;
                sl.has_draft = true;
                if (self.prof) |p| {
                    p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
                    p.recordStepEx(prof_mod.nowMonotonicNs() -| t1_ns, 0, 1, 0, 0, false, mtp_sink.replayed, false, 0);
                }
            }
        }
        if (sl.in_use and self.radix != null and sl.seq.pos >= sl.last_captured_prefix_pos + 128 and sl.seq.pos % types.KV_BLOCK_SIZE == 0) {
            try self.captureRadixPrefix(sl);
        }
    }

    fn runMtpVerifyBatch(self: *Mistral5Engine, dec: []const *Slot) !void {
        const mode: aql_graph.GraphCaptureMode = if (self.cfg.enforce_zero_eager_decode)
            .strict_zero_eager
        else
            .allow_eager_fallback;
        var capture_sink = try aql_graph.GraphCaptureSink.init(mode, true);

        const n = dec.len;
        var seq_ptrs: [8]*types.SeqSlot = undefined;
        var pair_vals: [8][2]u32 = undefined;
        var tok_slices: [8][]const u32 = undefined;
        var base_pos: [8]u32 = undefined;
        var old_draft: [8]u32 = undefined;

        for (dec, 0..) |sl, i| {
            base_pos[i] = sl.seq.pos;
            old_draft[i] = sl.draft_tok;
            seq_ptrs[i] = &sl.seq;
            pair_vals[i] = .{ sl.pending_tok, sl.draft_tok };
            tok_slices[i] = &pair_vals[i];
        }

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        if (self.prof) |p| p.beginKernelTraceStep();
        errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
        try self.rn.forwardTokens(seq_ptrs[0..n], tok_slices[0..n], true, true, &capture_sink);

        var targets: [16]u32 = undefined;
        try self.rn.argmaxStepTokens(@intCast(2 * n), targets[0 .. 2 * n]);
        if (self.prof) |p| {
            p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, 0, n, 0, 0, false, capture_sink.replayed, false, 0);
        }
        self.total_decode_steps += 1;
        self.total_mtp_drafted += n;

        var active_slots: [8]*Slot = undefined;
        var active_seq_ptrs: [8]*types.SeqSlot = undefined;
        var active_pos: [8]u32 = undefined;
        var active_src_offs: [8]u32 = undefined;
        var active_pairs: [8][2]u32 = undefined;
        var active_tok_slices: [8][]const u32 = undefined;
        var active_accepted: [8]bool = undefined;
        var active_next_tok: [8]u32 = undefined;
        var m_active: usize = 0;

        for (dec, 0..) |sl, i| {
            const t0 = targets[2 * i];
            const t1 = targets[2 * i + 1];
            const draft = old_draft[i];
            if (t0 == draft) {
                self.total_mtp_accepted += 1;
                sl.seq.pos = base_pos[i] + 2;
                sl.seq.active_bank = (sl.seq.active_bank + 1) % @as(u32, types.GDP_BANKS);
                sl.processed_pos += 2;
                try self.emitToken(sl, draft);
                if (sl.in_use) {
                    active_slots[m_active] = sl;
                    active_seq_ptrs[m_active] = &sl.seq;
                    active_pos[m_active] = base_pos[i];
                    active_src_offs[m_active] = @intCast(2 * i);
                    active_pairs[m_active] = .{ draft, t1 };
                    active_tok_slices[m_active] = active_pairs[m_active][0..2];
                    active_accepted[m_active] = true;
                    active_next_tok[m_active] = t1;
                    m_active += 1;
                }
            } else {
                sl.seq.pos = base_pos[i] + 1;
                sl.processed_pos += 1;
                try self.emitToken(sl, t0);
                if (sl.in_use) {
                    active_slots[m_active] = sl;
                    active_seq_ptrs[m_active] = &sl.seq;
                    active_pos[m_active] = base_pos[i];
                    active_src_offs[m_active] = @intCast(2 * i);
                    active_pairs[m_active] = .{ t0, 0 };
                    active_tok_slices[m_active] = active_pairs[m_active][0..1];
                    active_accepted[m_active] = false;
                    active_next_tok[m_active] = t0;
                    m_active += 1;
                }
            }
        }

        if (m_active > 0) {
            const t1_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
            if (self.prof) |p| p.beginKernelTraceStep();
            errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
            var mtp_sink = try aql_graph.GraphCaptureSink.init(mode, true);
            const mtp_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &mtp_sink else null;
            var draft_out: [8]u32 = undefined;
            try self.rn.forwardMtpMultiSeq(
                @intCast(2 * n),
                active_seq_ptrs[0..m_active],
                active_pos[0..m_active],
                active_src_offs[0..m_active],
                active_tok_slices[0..m_active],
                draft_out[0..m_active],
                mtp_sink_ptr,
            );
            if (self.prof) |p| {
                p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
                p.recordStepEx(prof_mod.nowMonotonicNs() -| t1_ns, 0, m_active, 0, 0, false, mtp_sink.replayed, false, 0);
            }
            for (0..m_active) |k| {
                const sl = active_slots[k];
                const nxt = active_next_tok[k];
                sl.draft_tok = draft_out[k];
                sl.pending_tok = nxt;
                sl.has_draft = true;
                if (active_accepted[k]) {
                    try self.emitToken(sl, nxt);
                }
                if (sl.in_use and self.radix != null and sl.seq.pos >= sl.last_captured_prefix_pos + 128 and sl.seq.pos % types.KV_BLOCK_SIZE == 0) {
                    try self.captureRadixPrefix(sl);
                }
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

        for (dec, 0..) |sl, i| {
            const old_pos = sl.seq.pos;
            sl.seq.pos += 1;
            sl.processed_pos += 1;
            const nxt = out_toks[i];
            sl.pending_tok = nxt;
            if (self.active_mtp and n == 1 and sl.mtp_kv_valid and sl.sampling.temperature <= 0.0 and sl.processed_pos + 2 < self.cfg.max_seq_len) {
                // Keep MTP KV synchronized when single-seq greedy becomes eligible
                var mtp_sink = try aql_graph.GraphCaptureSink.init(mode, true);
                const mtp_sink_ptr: ?*aql_graph.GraphCaptureSink = if (self.rn.m5_graph_mtp) &mtp_sink else null;
                sl.draft_tok = try self.rn.forwardMtpDraftStep(&sl.seq, 0, nxt, old_pos, false, mtp_sink_ptr);
                sl.has_draft = true;
            } else {
                sl.has_draft = false;
                sl.mtp_kv_valid = false;
            }
            try self.emitToken(sl, nxt);
            if (sl.in_use and self.radix != null and sl.seq.pos >= sl.last_captured_prefix_pos + 128 and sl.seq.pos % types.KV_BLOCK_SIZE == 0) {
                try self.captureRadixPrefix(sl);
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
        const need_blks = std.math.divCeil(u32, @as(u32, @intCast(prompt_tokens.len + 1)), types.KV_BLOCK_SIZE) catch unreachable;
        if (need_blks > self.rn.kv_pool_blocks) return error.PromptTooLong;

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
                } else if (im.jpeg_bytes) |jb| {
                    if (self.jpegAvailable() and self.vcn_pool != null) {
                        const pool = &(self.vcn_pool.?);
                        const vctx = &(self.vcn_ctx.?);
                        const job = try pool.submitJpeg(vctx, rk0_q, slot_id, jb);
                        const frame = try pool.finishJpeg(vctx, job);
                        _ = try vis.encodeImage(.{ .nv12_va = .{
                            .y = frame.y_va,
                            .uv = frame.uv_va,
                            .y_pitch = frame.y_pitch,
                            .uv_pitch = frame.uv_pitch,
                            .is_gray = frame.is_gray,
                        } }, frame.width, frame.height, grid);
                        try pool.markSlotGpuBusy(rk0_q, slot_id);
                    } else {
                        var dec = try mm.decodeBaselineJpegRgb(self.allocator, jb);
                        defer dec.deinit();
                        _ = try vis.encodeImage(.{ .rgb_u8 = dec.rgb }, dec.width, dec.height, grid);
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
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    fn isDecodeBoundaryAlignNeeded(pos: u32, last_captured_prefix_pos: usize, has_radix: bool) bool {
        if (!has_radix) return false;
        if ((pos & 1) == 0) return false;
        // Take one 1-token normal decode step right before a >=128-token block boundary so odd
        // prompt lengths or prior MTP rejections re-align to even positions for all future blocks.
        return (@as(usize, pos) + 1 >= last_captured_prefix_pos + 128) and
            ((pos + 1) % types.KV_BLOCK_SIZE == 0);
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

    fn needDecodeBoundaryAlign(self: *const Mistral5Engine, sl: *const Slot) bool {
        return isDecodeBoundaryAlignNeeded(sl.seq.pos, sl.last_captured_prefix_pos, self.radix != null);
    }

    pub fn step(self: *Mistral5Engine) !bool {
        try self.admitWaiting();

        var free_rem: u32 = self.rn.freeBlocksCount();
        var reserved_dec_blocks: u32 = 0;
        var dec_slots: [max_batch_slots]*Slot = undefined;
        var n_dec: usize = 0;
        var pf_slot: ?*Slot = null;
        var any_in_use: bool = false;
        var newest_active: ?*Slot = null;

        for (self.slots) |*sl| {
            if (!sl.in_use) continue;
            any_in_use = true;
            if (newest_active == null or sl.req_id > newest_active.?.req_id) newest_active = sl;
            if (sl.processed_pos < sl.prompt_len) {
                if (pf_slot == null) {
                    const next_need = extraBlocksForEndPos(&sl.seq, self.cfg.max_seq_len, sl.seq.pos + 1);
                    if (next_need > free_rem) {
                        _ = self.evictRadixLru(next_need - free_rem);
                        free_rem = self.rn.freeBlocksCount() -| reserved_dec_blocks;
                    }
                    if (next_need <= free_rem) pf_slot = sl;
                }
            } else {
                if (n_dec < max_batch_slots) {
                    const use_mtp_step = self.active_mtp and (2 <= self.rn.max_m) and sl.has_draft and !self.needDecodeBoundaryAlign(sl);
                    const dec_lookahead: u32 = if (use_mtp_step) 2 else 1;
                    const need_b = extraBlocksForEndPos(&sl.seq, self.cfg.max_seq_len, sl.seq.pos + dec_lookahead);
                    if (need_b > free_rem) {
                        _ = self.evictRadixLru(need_b - free_rem);
                        free_rem = self.rn.freeBlocksCount() -| reserved_dec_blocks;
                    }
                    if (need_b <= free_rem) {
                        free_rem -= need_b;
                        reserved_dec_blocks += need_b;
                        dec_slots[n_dec] = sl;
                        n_dec += 1;
                    }
                }
            }
        }

        if (n_dec == 0 and pf_slot == null) {
            if (!any_in_use) return false;
            // All active slots stalled on shared KV blocks: preempt newest active slot (or finish if un-readmittable).
            if (newest_active) |victim| {
                const re_need_len: u32 = @min(self.cfg.max_seq_len, @as(u32, @intCast(victim.history.items.len + 1)));
                const re_need_blks = std.math.divCeil(u32, re_need_len, types.KV_BLOCK_SIZE) catch unreachable;
                if (re_need_blks > self.rn.kv_pool_blocks) {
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
            }
            return self.hasActiveWork();
        }

        if (n_dec > 0 and (pf_slot == null or !self.prefer_prefill)) {
            if (n_dec == 1 and (2 <= self.rn.max_m) and self.active_mtp and dec_slots[0].has_draft and
                !self.needDecodeBoundaryAlign(dec_slots[0]) and
                dec_slots[0].sampling.temperature <= 0.0 and
                dec_slots[0].processed_pos + 2 < self.cfg.max_seq_len)
            {
                try self.runMtpVerifyStep(dec_slots[0]);
            } else if (n_dec >= 2 and n_dec <= 8 and (2 * n_dec) <= self.rn.max_m and self.active_mtp and self.rn.m5_batch_mtp and self.rn.m5_gdp_split and blk_bm: {
                for (dec_slots[0..n_dec]) |sl| {
                    if (!canBatchMtpSlot(self.active_mtp, self.rn.m5_batch_mtp, self.rn.m5_gdp_split, self.rn.max_m, n_dec, sl, self.cfg.max_seq_len, self.radix != null)) {
                        break :blk_bm false;
                    }
                }
                break :blk_bm true;
            }) {
                try self.runMtpVerifyBatch(dec_slots[0..n_dec]);
            } else {
                try self.runDecodeBatch(dec_slots[0..n_dec]);
            }
            self.prefer_prefill = (pf_slot != null);
        } else if (pf_slot) |pf| {
            var chunk_cap: u32 = if (n_dec > 0) @min(self.cfg.max_chunk, 512) else self.cfg.max_chunk;
            const avail_toks: u32 = self.rn.freeBlocksCount() *| types.KV_BLOCK_SIZE +
                (@as(u32, @intCast(pf.seq.blocks.items.len)) *| types.KV_BLOCK_SIZE -| pf.seq.pos);
            if (avail_toks > 0) chunk_cap = @min(chunk_cap, avail_toks);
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
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = @intCast(self.rn.ranks.len),
            .kv_blocks_total = self.rn.kv_pool_blocks,
            .kv_blocks_free = self.rn.freeBlocksCount(),
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_spec_steps = self.total_mtp_drafted,
            .total_spec_proposed = self.total_mtp_drafted,
            .total_spec_accepted = self.total_mtp_accepted,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
            .total_radix_hits = self.total_radix_hits,
            .total_radix_evictions = self.total_radix_evictions,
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

    pub fn backend(self: *Mistral5Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(Mistral5Engine, self);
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

test "Mistral5 engine and runner semantic closure" {
    std.testing.refAllDecls(Mistral5Engine);
    std.testing.refAllDecls(runner_mod.Runner);
    std.testing.refAllDecls(weights_mod);
}
