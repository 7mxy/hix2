const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util").common;
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const KvOffloadMod = @import("../../mem/kv_offload.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const vram_arbiter = @import("../../mem/vram_arbiter.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const safetensors = @import("../../loader/safetensors.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const df_weights = @import("../../loader/dflash2_weights.zig");
const solospec_adapter = @import("../../loader/solospec_adapter.zig");
const spec_mod = @import("../../spec/spec.zig");
const mtp_core = @import("../../spec/mtp_core.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_v7 = @import("../../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const vocab_head = @import("../../loader/vocab_head.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const ggml_quant = @import("../../loader/ggml_quant.zig");
const model_config = @import("../../loader/model_config.zig");
const pp_plan = @import("../../sched/pp_plan.zig");
const fitq_loader = @import("fitq_loader.zig");
const fitq2_loader = @import("fitq2_loader.zig");

pub fn isFitq2Pack(pack_path: []const u8) bool {
    if (std.mem.endsWith(u8, pack_path, ".fitq")) return false;
    var threaded = std.Io.Threaded.init_single_threaded;
    return fitq2_loader.isFitq2Path(threaded.io(), pack_path);
}
const pack_qwen4 = @import("pack.zig");
const api = @import("../../server/openai_anthropic.zig");
const ngram = @import("ngram.zig");
const types = @import("types.zig");
const qsa_kvstream_mod = @import("qsa_kvstream.zig");
const vision_mod = @import("vision.zig");
const cpu_pool = @import("../../cpu/pool.zig");

pub fn validateQwen4LoadInvariants(mc: *const model_config.ModelConfig) !void {
    if (!mc.quant_format.isGgml() and !mc.quant_format.isFitq()) {
        return pack_qwen4.validateQwen4KernelInvariants(mc);
    }
    if (mc.arch != .qwen4_moe) return error.UnsupportedModelArchitecture;
    if (mc.hidden_size < 128 or
        mc.hidden_size > 4096 or
        (mc.hidden_size % 128) != 0 or
        mc.hc_count != 4 or
        mc.hc_lowrank < 64 or
        (mc.hc_lowrank % 64) != 0 or
        mc.head_dim != 256 or
        mc.linear_conv_kernel_dim != 4 or
        mc.linear_key_head_dim != 128 or
        mc.linear_value_head_dim != 128 or
        mc.indexer_head_dim != 128 or
        mc.indexer_compress_ratio != 4 or
        mc.n_routed_experts == 0 or
        mc.n_routed_experts > 512 or
        mc.num_experts_per_tok == 0 or
        mc.num_experts_per_tok > 16 or
        mc.intermediate_size == 0 or
        (mc.intermediate_size % 128) != 0 or
        mc.shared_expert_intermediate_size == 0 or
        (mc.shared_expert_intermediate_size % 128) != 0)
    {
        return error.UnsupportedModelDimensions;
    }
}

fn visionVramBytes(mc: *const model_config.ModelConfig, has_vision: bool) u64 {
    if (!has_vision) return 0;
    const vcfg = vision_mod.Qwen4VisionConfig.fromModelConfig(mc.*);
    return @intCast(vision_mod.Qwen4Vision.weightBytes(vcfg) + vision_mod.Qwen4Vision.actBytes(vcfg, 4096));
}

pub const PackVramInfo = struct {
    mc: model_config.ModelConfig,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    embed_bytes: u64 = 0,
    ple_ngram_bytes: u64 = 0,
    hc_shard_savings_bytes: u64 = 0,
    min_moe_pool_bytes: u64 = 0,
    min_moe_pool_per_slot_bytes: u64 = 0,
    has_mtp: bool,

    pub fn minMoePoolBytes(self: PackVramInfo) u64 {
        if (self.min_moe_pool_per_slot_bytes == 0) return self.min_moe_pool_bytes;
        const n_exp: u64 = @max(@as(u64, 1), @as(u64, @intCast(self.mc.n_routed_experts)));
        const top_k: u64 = @max(@as(u64, 1), @min(n_exp, @as(u64, @intCast(self.mc.allocMoeTopk()))));
        return self.min_moe_pool_per_slot_bytes * top_k;
    }
};

pub fn readPackVramInfo(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    tp_world: u32,
) !PackVramInfo {
    return readPackVramInfoEx(allocator, pack_path, tp_world, false);
}

fn computePreflightWeightVramBytes(
    entries: []const hix2pack.Hix2PackEntry,
    mc: *const model_config.ModelConfig,
    offload_moe: bool,
    tp_world: u32,
    shard_qsa_kv: bool,
    hc_sharded: bool,
    stage_opt: ?pp_plan.StageSlice,
) !u64 {
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh_tp = try types.Qwen4ShardingPlan.initWithOptions(mc, w, 0, .{
        .allow_hc_shard = hc_sharded,
        .allow_moe_ep = false,
    });
    const est_tp = types.computeWeightVramBytesTpExStageWithMoeBudget(
        entries,
        mc.n_routed_experts,
        offload_moe,
        w,
        shard_qsa_kv,
        hc_sharded,
        stage_opt,
        sh_tp.moeShardBudget(mc),
    );
    if (offload_moe or w <= 1 or !types.Qwen4ShardingPlan.resolveAllowMoeEp(mc, w)) return est_tp;
    const sh_ep = try types.Qwen4ShardingPlan.initWithOptions(mc, w, 0, .{
        .allow_hc_shard = hc_sharded,
        .allow_moe_ep = true,
    });
    const est_ep = types.computeWeightVramBytesTpExStageWithMoeBudget(
        entries,
        mc.n_routed_experts,
        offload_moe,
        w,
        shard_qsa_kv,
        hc_sharded,
        stage_opt,
        sh_ep.moeShardBudget(mc),
    );
    return @max(est_tp, est_ep);
}

pub fn readPackVramInfoEx(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    tp_world: u32,
    no_vision: bool,
) !PackVramInfo {
    if (std.mem.endsWith(u8, pack_path, ".fitq")) {
        return try fitq_loader.readFitqVramInfo(allocator, pack_path, tp_world);
    }
    if (isFitq2Pack(pack_path)) {
        return try fitq2_loader.readFitq2VramInfo(allocator, pack_path, tp_world);
    }
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
    defer allocator.free(cfg_bytes);
    var mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    const has_v7_pack = (stream.getEntry("lm_head.hi2v7blob") != null);
    if (!has_v7_pack) {
        try validateQwen4LoadInvariants(&mc);
    } else if (!mc.quant_format.isHi2V7()) {
        mc.quant_format = .hi2_v7_0;
    }
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try types.Qwen4ShardingPlan.init(&mc, w, 0);
    const vis_bytes = visionVramBytes(&mc, !no_vision and stream.getEntry("vis.patch_w") != null);
    const hc_i8_bytes = computeHcI8Overhead(&mc, sh);
    const min_moe_pool_per_slot_bytes: u64 = if (mc.n_routed_experts > 0) blk_min: {
        if (has_v7_pack) {
            const moe_sh0 = sh.moeShardForLayer(&mc, 0);
            const ts_opt: ?Qwen4Weights.Hi2V7MoeTpShard = if (w > 1) .{
                .half_inter = mc.intermediate_size,
                .off = moe_sh0.off,
                .len = moe_sh0.len,
            } else null;
            if (try Qwen4Weights.measureStreamedHi2V7PageBytesFromStream(
                allocator,
                &stream,
                null,
                @intCast(mc.num_hidden_layers),
                @intCast(mc.n_routed_experts),
                ts_opt,
            )) |pb_per_layer| {
                defer allocator.free(pb_per_layer);
                var max_pb: u64 = 0;
                for (pb_per_layer) |pb| max_pb = @max(max_pb, pb);
                break :blk_min @as(u64, pb_per_layer.len) * max_pb;
            }
            break :blk_min 0;
        }
        if (w == 1 and mc.quant_format == .hi2_v5_0) {
            if (try Qwen4Weights.measureStreamedV5PageBytesFromStream(
                allocator,
                &stream,
                null,
                @intCast(mc.num_hidden_layers),
                @intCast(mc.n_routed_experts),
                "hi2v5blob",
            )) |pb_per_layer| {
                defer allocator.free(pb_per_layer);
                var max_pb: u64 = 0;
                for (pb_per_layer) |pb| max_pb = @max(max_pb, pb);
                break :blk_min @as(u64, pb_per_layer.len) * max_pb;
            }
        }
        break :blk_min 0;
    } else 0;
    const min_moe_top_k: u64 = @max(@as(u64, 1), @min(@as(u64, @intCast(@max(mc.n_routed_experts, 1))), @as(u64, @intCast(mc.allocMoeTopk()))));
    const min_moe_pool_bytes: u64 = min_moe_pool_per_slot_bytes * min_moe_top_k;
    const full_no_hc = (try computePreflightWeightVramBytes(stream.entries, &mc, false, w, sh.shard_qsa_kv, false, null)) + vis_bytes + hc_i8_bytes;
    const off_no_hc = (try computePreflightWeightVramBytes(stream.entries, &mc, true, w, sh.shard_qsa_kv, false, null)) + vis_bytes + hc_i8_bytes;
    const sh_hc = try types.Qwen4ShardingPlan.initWithOptions(&mc, w, 0, .{
        .allow_hc_shard = true,
        .allow_moe_ep = false,
    });
    const hc_shard_savings: u64 = if (sh_hc.hc_sharded) blk_hs: {
        const full_hc = (try computePreflightWeightVramBytes(stream.entries, &mc, false, w, sh_hc.shard_qsa_kv, true, null)) + vis_bytes + computeHcI8Overhead(&mc, sh_hc);
        break :blk_hs full_no_hc -| full_hc;
    } else 0;
    return .{
        .mc = mc,
        .full_weights_bytes = full_no_hc,
        .offloaded_weights_bytes = off_no_hc,
        .embed_bytes = types.computeEmbedVramBytes(stream.entries),
        .ple_ngram_bytes = types.computePleNgramBytes(stream.entries),
        .hc_shard_savings_bytes = hc_shard_savings,
        .min_moe_pool_bytes = min_moe_pool_bytes,
        .min_moe_pool_per_slot_bytes = min_moe_pool_per_slot_bytes,
        .has_mtp = stream.getEntry("mtp.fc_embedding") != null,
    };
}

/// Estimates per-stage weight VRAM directly from the pack's stage-filtered entries,
/// matching `Qwen4Weights.loadFromPackTp` placement rules (without double-charging
/// embeddings/heads or charging GPU VRAM for host-resident embeddings).
pub fn estimateStageWeightsVramBytesEx(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    mc: *const model_config.ModelConfig,
    stage: pp_plan.StageSlice,
    tp_world: u32,
    host_embed: bool,
    allow_hc_shard: bool,
    load_mtp: bool,
) !?u64 {
    if (std.mem.endsWith(u8, pack_path, ".fitq")) {
        return try fitq_loader.estimateFitqStageWeightsVramBytesEx(allocator, pack_path, mc, stage, tp_world, host_embed, allow_hc_shard, load_mtp);
    }
    if (isFitq2Pack(pack_path)) {
        return try fitq2_loader.estimateFitq2StageWeightsVramBytesEx(allocator, pack_path, mc, stage, tp_world, host_embed, allow_hc_shard, load_mtp);
    }
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    const w: u32 = @max(@as(u32, 1), tp_world);
    var mc_eff = mc.*;
    if (stream.getEntry("lm_head.hi2v7blob") != null and !mc_eff.quant_format.isHi2V7()) {
        mc_eff.quant_format = .hi2_v7_0;
    }
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc_eff, w, 0, .{
        .allow_hc_shard = allow_hc_shard,
        .allow_moe_ep = false,
    });
    const eff_mtp = load_mtp and stage.has_head;
    const raw_emb: u64 = types.computeEmbedVramBytes(stream.entries);
    const embed_vram_bytes: u64 = if ((stage.has_embed or eff_mtp) and host_embed) raw_emb else 0;
    const extra_mtp_emb: u64 = if (eff_mtp and !stage.has_embed) raw_emb else 0;
    const mtp_bytes: u64 = if (eff_mtp) types.Qwen4MtpWeights.computeWeightVramBytes(&mc_eff, w) + 64 * 1024 else 0;
    const base_vram_bytes: u64 = (try computePreflightWeightVramBytes(stream.entries, &mc_eff, false, w, sh.shard_qsa_kv, sh.hc_sharded, stage)) +|
        computeHcI8OverheadForLayers(&mc_eff, sh, @intCast(stage.layerCount())) +|
        extra_mtp_emb +|
        mtp_bytes;
    return base_vram_bytes -| embed_vram_bytes;
}

pub fn estimateStageWeightsVramBytes(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    mc: *const model_config.ModelConfig,
    stage: pp_plan.StageSlice,
    tp_world: u32,
    host_embed: bool,
    allow_hc_shard: bool,
) !?u64 {
    return estimateStageWeightsVramBytesEx(allocator, pack_path, mc, stage, tp_world, host_embed, allow_hc_shard, false);
}

pub fn estimateAutoPleRamBytes(ple_ngram_bytes: u64, reserved_extra_bytes: u64) u64 {
    if (ple_ngram_bytes == 0) return 0;
    return if (ngram.resolvePleStorageModeEx(.auto, ple_ngram_bytes, reserved_extra_bytes) == .ram)
        ple_ngram_bytes
    else
        0;
}

/// Reads per-layer streamed MoE expert page sizes directly from the pack header
/// tables for any paged Qwen4 format (`hi2_v5_0`, `hi2_v6_0`, `hi2_v6_1`, `.fitq`)
/// and `tp_world >= 1`; returns `null` for non-paged formats (`.ggml`, dense).
pub fn readPackPageBytesPerLayer(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
) !?[]usize {
    if (mc.n_routed_experts == 0) return null;
    if (std.mem.endsWith(u8, pack_path, ".fitq")) {
        return try fitq_loader.readFitqPageBytesPerLayer(allocator, pack_path, mc, tp_world, tp_rank);
    }
    if (isFitq2Pack(pack_path)) {
        return try fitq2_loader.readFitq2PageBytesPerLayer(allocator, pack_path, mc, tp_world, tp_rank);
    }
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    return try Qwen4Weights.measureStreamedPageBytesForConfig(allocator, &stream, null, mc, tp_world, tp_rank);
}

/// Computes the worst-case (maximum across TP ranks) cold host RAM needed to
/// avoid disk spill for a paged Qwen4 pack using `ExpertPager.computeColdRamNoSpillBytes`.
pub fn computePackColdRamNoSpillBytes(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    moe_offload_vram_mb: usize,
    min_slots_per_layer: usize,
    non_inclusive: bool,
) !?u64 {
    if (mc.n_routed_experts == 0) return null;
    if (std.mem.endsWith(u8, pack_path, ".fitq")) {
        return try fitq_loader.computeFitqColdRamNoSpillBytes(
            allocator,
            pack_path,
            mc,
            tp_world,
            moe_offload_vram_mb,
            min_slots_per_layer,
            non_inclusive,
        );
    }
    if (isFitq2Pack(pack_path)) {
        return try fitq2_loader.computeFitq2ColdRamNoSpillBytes(
            allocator,
            pack_path,
            mc,
            tp_world,
            moe_offload_vram_mb,
            min_slots_per_layer,
            non_inclusive,
        );
    }
    const w: u32 = @max(@as(u32, 1), tp_world);
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();

    var max_cold_bytes: ?u64 = null;
    for (0..w) |r| {
        const pb_per_layer = try Qwen4Weights.measureStreamedPageBytesForConfig(allocator, &stream, null, mc, w, @intCast(r)) orelse return null;
        defer allocator.free(pb_per_layer);
        const rank_cold = try expert_pager.MoeExpertPager.computeColdRamNoSpillBytes(
            allocator,
            pb_per_layer.len,
            @intCast(mc.n_routed_experts),
            pb_per_layer,
            .{
                .vram_budget_mb = moe_offload_vram_mb,
                .min_slots_per_layer = @max(@as(usize, 1), min_slots_per_layer),
                .non_inclusive = non_inclusive,
            },
        );
        max_cold_bytes = if (max_cold_bytes) |cur| @max(cur, rank_cold) else rank_cold;
    }
    return max_cold_bytes;
}

fn computeHcI8Overhead(mc: *const model_config.ModelConfig, sh: types.Qwen4ShardingPlan) usize {
    return computeHcI8OverheadForLayers(mc, sh, @intCast(mc.num_hidden_layers));
}

pub fn computeHcI8OverheadForLayers(mc: *const model_config.ModelConfig, sh: types.Qwen4ShardingPlan, layer_count: usize) usize {
    const H_loc: usize = if (sh.hc_sharded) @intCast(sh.hc_h_local) else @intCast(mc.hidden_size);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const up_rows: usize = HC * H_loc;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const down_rows: usize = if (sh.hc_sharded) @intCast(sh.hc_r_local) else R_hc;
    if (up_rows == 0 or down_rows == 0 or R_hc == 0 or HCH == 0) return 0;
    const up_i8_b = std.mem.alignForward(usize, @max(up_rows * R_hc, 64), 128) + 256;
    const up_sc_b = std.mem.alignForward(usize, @max(up_rows * 4, 64), 128) + 256;
    const down_i8_b = std.mem.alignForward(usize, @max(down_rows * HCH, 64), 128) + 256;
    const down_sc_b = std.mem.alignForward(usize, @max(down_rows * 4, 64), 128) + 256;
    return 2 * layer_count * (up_i8_b + up_sc_b + down_i8_b + down_sc_b);
}

pub const LayerKindCounts = struct { ple: usize, gdn: usize, qsa: usize };

pub fn countLayerKinds(mc: *const model_config.ModelConfig) LayerKindCounts {
    var ple: usize = 0;
    var gdn: usize = 0;
    var qsa: usize = 0;
    for (0..@as(usize, @intCast(mc.num_hidden_layers))) |l| {
        if (mc.isPleLayer(@intCast(l))) ple += 1;
        if (mc.isFullAttnLayer(@intCast(l))) qsa += 1 else gdn += 1;
    }
    return .{ .ple = ple, .gdn = gdn, .qsa = qsa };
}

pub fn computeKvBytesPerBlockTp(
    mc: *const model_config.ModelConfig,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
) u64 {
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = types.Qwen4ShardingPlan.init(mc, w, 0) catch types.Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
    const counts = countLayerKinds(mc);
    const qsa_layers: usize = counts.qsa + @as(usize, if (want_mtp) 1 else 0);
    const D: usize = @intCast(mc.head_dim);
    return @intCast(qsa_layers * KvPagerMod.bytesPerBlock(kv_mode, sh.h_kv_local, D, RadixMod.BLOCK_SIZE));
}

pub fn estimateServingVramFromConfig(
    mc: *const model_config.ModelConfig,
    base_weights_bytes: u64,
    max_seq: u32,
    max_chunk: u32,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
) !types.Qwen4VramEstimate {
    const w: u32 = @max(@as(u32, 1), tp_world);
    const counts = countLayerKinds(mc);
    const s_bytes = types.computePerSlotStateBytesTp(mc, counts.ple, counts.gdn, counts.qsa, @intCast(max_seq), kv_mode, w);
    const est_scratch = types.computeScratchVramBytesTp(mc, @intCast(max_seq), @intCast(max_chunk), 1, w, false);
    const snap_one = VramQwen4PrefixSnapshot.estimatePoolBytesTp(mc, counts.ple, counts.gdn, counts.qsa, @intCast(max_seq), 1, w);
    var est = types.Qwen4VramEstimate{
        .weights_bytes = base_weights_bytes,
        .per_slot_bytes = s_bytes,
        .scratch_bytes = est_scratch,
        .snapshot_slot_bytes = if (counts.qsa > 0) snap_one.fit_bytes else 0,
    };
    if (want_mtp) {
        est.weights_bytes += types.Qwen4MtpWeights.computeWeightVramBytes(mc, w) + 128 * 1024;
        const extra = try computeMtpVramExtra(mc, max_seq, max_chunk, kv_mode, w);
        est.per_slot_bytes += extra.per_slot_bytes;
        est.scratch_bytes += extra.scratch_bytes;
    }
    return est;
}

pub fn estimateServingVramFromPackTp(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) !types.Qwen4VramEstimate {
    return estimateServingVramFromPackTpEx(allocator, pack_path, max_seq, max_chunk, moe_offload_vram_mb, kv_mode, tp_world, false);
}

pub fn estimateServingVramFromPackTpEx(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    no_vision: bool,
) !types.Qwen4VramEstimate {
    if (std.mem.endsWith(u8, pack_path, ".fitq")) {
        return try fitq_loader.estimateServingVramFromFitqTp(
            allocator,
            pack_path,
            max_seq,
            max_chunk,
            moe_offload_vram_mb,
            kv_mode,
            tp_world,
        );
    }
    if (isFitq2Pack(pack_path)) {
        return try fitq2_loader.estimateServingVramFromFitq2Tp(
            allocator,
            pack_path,
            max_seq,
            max_chunk,
            moe_offload_vram_mb,
            kv_mode,
            tp_world,
        );
    }
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
    defer allocator.free(cfg_bytes);
    var mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    const has_v7_pack = (stream.getEntry("lm_head.hi2v7blob") != null);
    if (!has_v7_pack) {
        try validateQwen4LoadInvariants(&mc);
    } else if (!mc.quant_format.isHi2V7()) {
        mc.quant_format = .hi2_v7_0;
    }

    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try types.Qwen4ShardingPlan.init(&mc, w, 0);
    const offload_moe = (moe_offload_vram_mb > 0);
    const vis_bytes = visionVramBytes(&mc, !no_vision and stream.getEntry("vis.patch_w") != null);
    const w_bytes = (try computePreflightWeightVramBytes(stream.entries, &mc, offload_moe, w, sh.shard_qsa_kv, false, null)) +
        vis_bytes +
        computeHcI8Overhead(&mc, sh) +
        (if (offload_moe) @as(u64, moe_offload_vram_mb) * 1024 * 1024 else 0);
    return try estimateServingVramFromConfig(&mc, w_bytes, max_seq, max_chunk, kv_mode, w, false);
}

pub fn packHasMtp(allocator: std.mem.Allocator, pack_path: []const u8) !bool {
    if (std.mem.endsWith(u8, pack_path, ".fitq") or isFitq2Pack(pack_path)) {
        const info = try readPackVramInfo(allocator, pack_path, 1);
        return info.has_mtp;
    }
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    return stream.getEntry("mtp.fc_embedding") != null;
}

pub const MtpVramExtra = struct {
    per_slot_bytes: u64,
    scratch_bytes: u64,
};

pub fn computeMtpVramExtra(
    mc: *const model_config.ModelConfig,
    max_seq: u32,
    max_chunk: u32,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) !MtpVramExtra {
    return computeMtpVramExtraEx(mc, max_seq, max_chunk, kv_mode, tp_world, 1, null);
}

pub fn computeMtpVramExtraEx(
    mc: *const model_config.ModelConfig,
    max_seq: u32,
    max_chunk: u32,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    max_active_seqs: usize,
    stage_counts: ?LayerKindCounts,
) !MtpVramExtra {
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try types.Qwen4ShardingPlan.init(mc, w, 0);
    const counts = stage_counts orelse countLayerKinds(mc);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const D: usize = @intCast(mc.head_dim);
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const h_v: usize = @intCast(sh.h_v_local);
    const d_k: usize = @intCast(sh.d_k);
    const d_v: usize = @intCast(sh.d_v);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) -| 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
    const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) -| 1);
    const max_slots: usize = @max(@as(usize, 1), max_active_seqs);
    const max_verify_rows_cap: usize = @max(@as(usize, 8), @min(@as(usize, 64), max_slots * 8));
    const max_chunk_eff: usize = @max(max_verify_rows_cap, @as(usize, max_chunk));
    const max_seq_us: usize = @intCast(max_seq);
    const num_blks_per_seq: usize = (max_seq_us + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE + 2;
    const qsa_specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};

    const per_slot_kv = KvPagerMod.KvPager.requiredArenaBytes(
        kv_mode,
        &qsa_specs,
        1,
        num_blks_per_seq,
        max_seq_us,
        sh.h_kv_local,
        D,
    );
    const ring_sz = i_comp * i_d * 2;
    const comp_sz = (max_seq_us / i_comp + 2) * i_d * 2;
    const cooldown_s_sz = 32 * HCH * 2; // MtpRankRuntime.COOLDOWN_S_CAP
    const per_slot_extra =
        std.mem.alignForward(usize, HCH * 2, 256) + 256 +
        std.mem.alignForward(usize, ring_sz, 256) * 2 +
        std.mem.alignForward(usize, comp_sz, 256) +
        std.mem.alignForward(usize, cooldown_s_sz, 256) + 1280;

    const chunk_scratch = max_chunk_eff * (2 * H + 3 * HCH + @as(usize, sh.max_sh_inter_local)) * 2;
    const sz_gather = @max(@as(usize, 64), max_verify_rows_cap) * HCH * 2;
    const verify_scratch = sz_gather + max_verify_rows_cap * (H * 2 + @as(usize, sh.vocab_local) * 4 + 12 + 64 * 8);
    const ple_st_sz = HCH * ple_k_m1_dil * 2;
    const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
    const gdn_rec_sz = h_v * d_v * d_k * 4;
    const fixed_snap_stride =
        counts.ple * std.mem.alignForward(usize, ple_st_sz, 256) +
        counts.gdn * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256)) +
        counts.qsa * std.mem.alignForward(usize, ring_sz, 256);
    // Five shared target recurrent state banks (bank 1..5) for 6-bank verify in MtpRankRuntime.
    const rollback_snap_bytes: usize = 5 * (std.mem.alignForward(usize, fixed_snap_stride, 256) + 256);
    return .{
        .per_slot_bytes = @intCast(per_slot_kv + per_slot_extra),
        .scratch_bytes = @intCast(64 * 1024 + chunk_scratch + verify_scratch + rollback_snap_bytes + 4096),
    };
}

pub fn estimateServingVramFromPackTpWithSpec(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
) !types.Qwen4VramEstimate {
    var est = try estimateServingVramFromPackTp(allocator, pack_path, max_seq, max_chunk, moe_offload_vram_mb, kv_mode, tp_world);
    if (want_mtp) {
        if (std.mem.endsWith(u8, pack_path, ".fitq") or isFitq2Pack(pack_path)) {
            const info = try readPackVramInfo(allocator, pack_path, tp_world);
            est.weights_bytes += types.Qwen4MtpWeights.computeWeightVramBytes(&info.mc, tp_world) + 128 * 1024;
            const extra = try computeMtpVramExtra(&info.mc, max_seq, max_chunk, kv_mode, tp_world);
            est.per_slot_bytes += extra.per_slot_bytes;
            est.scratch_bytes += extra.scratch_bytes;
        } else {
            var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer stream.deinit();
            const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
            defer allocator.free(cfg_bytes);
            const mc = try model_config.parseConfigJson(allocator, cfg_bytes);
            est.weights_bytes += types.Qwen4MtpWeights.computeWeightVramBytes(&mc, tp_world) + 128 * 1024;
            const extra = try computeMtpVramExtra(&mc, max_seq, max_chunk, kv_mode, tp_world);
            est.per_slot_bytes += extra.per_slot_bytes;
            est.scratch_bytes += extra.scratch_bytes;
        }
    }
    return est;
}

pub fn addDFlash2VramEstimate(
    allocator: std.mem.Allocator,
    est: *types.Qwen4VramEstimate,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    tp_world: u32,
    df_model_spec: ?[]const u8,
) !void {
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
    defer allocator.free(cfg_bytes);
    const mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    const sh = try types.Qwen4ShardingPlan.init(&mc, @max(@as(u32, 1), tp_world), 0);

    var df_cfg = df_weights.DFlash2Config{};
    if (df_model_spec) |ms| {
        if (df_weights.resolveSpecPaths(allocator, ms)) |paths| {
            defer paths.deinit(allocator);
            if (paths.config_path) |cp| {
                if (df_weights.DFlash2Config.loadFromFile(allocator, cp)) |loaded_cfg| {
                    df_cfg = loaded_cfg;
                } else |_| {}
            }
        } else |_| {}
    }

    const use_w8 = df_weights.DFlash2Weights.resolveUseW8A16();
    est.weights_bytes += df_weights.DFlash2Weights.computeWeightVramBytes(df_cfg, use_w8);

    const win_blocks_per_seq: usize = (df_cfg.sliding_window + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
    var kv_specs_buf: [16]KvPagerMod.KvLayerSpec = undefined;
    const L: usize = df_cfg.num_hidden_layers;
    for (0..L) |li| kv_specs_buf[li] = .{ .window = df_cfg.sliding_window };
    const per_slot_kv = KvPagerMod.KvPager.requiredArenaBytes(
        .fp16,
        kv_specs_buf[0..L],
        1,
        win_blocks_per_seq,
        max_seq,
        df_cfg.num_key_value_heads,
        df_cfg.head_dim,
    );
    est.per_slot_bytes += @intCast(per_slot_kv);

    const eff_chunk: u64 = @max(@as(u64, 8), @as(u64, max_chunk));
    const aux_bytes = eff_chunk * @as(u64, df_cfg.num_target_layers) * @as(u64, df_cfg.hidden_size) * 2;
    const verify_logits_bytes = @as(u64, df_cfg.block_size) * @as(u64, sh.vocab_local) * 4;
    const draft_logits_bytes = @as(u64, df_cfg.numDraftTokens()) * @as(u64, sh.vocab_local) * 4;
    const snap_and_scratch_bytes: u64 = 456 * 1024 * 1024;
    est.scratch_bytes += aux_bytes + verify_logits_bytes + draft_logits_bytes + snap_and_scratch_bytes;
}

pub fn addSoloSpecVramEstimate(
    allocator: std.mem.Allocator,
    io: std.Io,
    est: *types.Qwen4VramEstimate,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    adapter_spec: ?[]const u8,
    litetree_mode: spec_mod.LiteTreeMode,
    block_mode: spec_mod.SoloSpecBlockMode,
) !void {
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try types.Qwen4ShardingPlan.init(mc, w, 0);
    const counts = countLayerKinds(mc);
    const H: u32 = mc.hidden_size;
    const D: u32 = mc.head_dim;
    const HCH: usize = @as(usize, mc.hc_count) * @as(usize, H);
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const h_v: usize = @intCast(sh.h_v_local);
    const d_k: usize = @intCast(sh.d_k);
    const d_v: usize = @intCast(sh.d_v);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) -| 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
    const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) -| 1);

    const ple_st_sz = HCH * ple_k_m1_dil * 2;
    const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
    const gdn_rec_sz = h_v * d_v * d_k * 4;
    const ring_sz = i_comp * i_d * 2;

    const fixed_snap_stride =
        counts.ple * std.mem.alignForward(usize, ple_st_sz, 256) +
        counts.gdn * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256)) +
        counts.qsa * std.mem.alignForward(usize, ring_sz, 256);

    const snap_chunk: usize = 256 * 1024;
    const max_snap_descs: usize =
        counts.ple * ((ple_st_sz + snap_chunk - 1) / snap_chunk) +
        counts.gdn * (((gdn_cst_sz + snap_chunk - 1) / snap_chunk) + ((gdn_rec_sz + snap_chunk - 1) / snap_chunk)) +
        counts.qsa * ((ring_sz + snap_chunk - 1) / snap_chunk);
    const desc_alloc_bytes = @max(@as(usize, 256), max_snap_descs * @sizeOf(abi.Hix2BatchCopyDesc));

    var r_est: u32 = 16;
    var block_cap_est: usize = spec_mod.litetree.resolveEffectiveBlockSize(
        block_mode,
        solospec_adapter.MAX_SOLOSPEC_BLOCK,
        false,
        abi.HIX2_QWEN4_VERIFY_BANKS,
        solospec_adapter.MAX_SOLOSPEC_BLOCK,
    );
    var lora_vram: usize = 4096;
    var litetree_vram: usize = 0;
    var used_meta = false;
    if (adapter_spec) |dir| {
        if (solospec_adapter.loadAdapterMetaSummary(allocator, io, dir)) |meta_val| {
            var meta = meta_val;
            defer meta.deinit();
            r_est = meta.cfg.r;
            block_cap_est = spec_mod.litetree.resolveEffectiveBlockSize(
                block_mode,
                meta.cfg.block_size,
                false,
                abi.HIX2_QWEN4_VERIFY_BANKS,
                solospec_adapter.MAX_SOLOSPEC_BLOCK,
            );
            const want_lt = (litetree_mode == .on) or (litetree_mode == .auto and (meta.cfg.litetree_enabled or meta.cfg.has_litetree));
            if (want_lt) {
                const lt_cfg_opt = (solospec_adapter.loadLiteTreeConfigForBlock(
                    allocator,
                    io,
                    dir,
                    &meta.cfg,
                    @intCast(block_cap_est),
                ) catch null) orelse (if (meta.cfg.has_litetree) meta.cfg.litetree else null);
                if (lt_cfg_opt) |lt_cfg| {
                    if (litetree_mode == .on or (lt_cfg.d_embed == mc.hidden_size and lt_cfg.d_h == mc.hidden_size)) {
                        litetree_vram = solospec_adapter.computeSoloSpecLiteTreeVramBytes(lt_cfg, block_cap_est);
                    }
                }
            }
            const num_layers: u32 = mc.num_hidden_layers;
            for (meta.pairs) |p| {
                if (p.layer_idx >= num_layers) continue;
                const dims = solospec_adapter.slicedLoraDims(p.proj, p.in_features, p.out_features, H, D, sh) catch continue;
                lora_vram += std.mem.alignForward(usize, @as(usize, p.r) * dims.in_dim * 2, 256) + 256;
                lora_vram += std.mem.alignForward(usize, @as(usize, dims.out_dim) * p.r * 2, 256) + 256;
            }
            used_meta = true;
        } else |_| {}
    }
    if (!used_meta) {
        // Conservative fallback when adapter directory metadata cannot be inspected ahead of load.
        const pair_bytes = struct {
            fn add(r: u32, in_d: u32, out_d: u32) usize {
                return std.mem.alignForward(usize, @as(usize, r) * in_d * 2, 256) + 256 +
                    std.mem.alignForward(usize, @as(usize, out_d) * r * 2, 256) + 256;
            }
        };
        const qsa_lora =
            pair_bytes.add(r_est, H, sh.qsa_q_rows_local) +
            pair_bytes.add(r_est, H, sh.qsa_kv_rows_local) * 2 +
            pair_bytes.add(r_est, sh.qsa_o_k_slice, H);
        const gdn_lora =
            pair_bytes.add(r_est, H, sh.c_gdn_local) +
            pair_bytes.add(r_est, H, sh.v_dim_local) +
            pair_bytes.add(r_est, H, sh.h_v_local) * 2 +
            pair_bytes.add(r_est, sh.v_dim_local, H);
        lora_vram += counts.qsa * qsa_lora + counts.gdn * gdn_lora;
    }

    const runtime_scratch = solospec_adapter.computeSoloSpecRuntimeScratchBytesForBlock(
        block_cap_est,
        r_est,
        H,
        @intCast(sh.vocab_local),
        fixed_snap_stride,
        abi.HIX2_QWEN4_VERIFY_BANKS,
    );
    est.weights_bytes += @intCast(lora_vram);
    est.scratch_bytes += @intCast(runtime_scratch + desc_alloc_bytes + litetree_vram);
}

pub fn resolveSoloSpecMaskTokenId(
    allocator: std.mem.Allocator,
    io: std.Io,
    pack_path: []const u8,
    tokenizer_path: ?[]const u8,
) ?u32 {
    if (tokenizer_path) |tp| {
        if (std.Io.Dir.cwd().readFileAlloc(io, tp, allocator, .limited(32 * 1024 * 1024))) |tok_bytes| {
            defer allocator.free(tok_bytes);
            if (solospec_adapter.resolveMaskTokenIdFromTokenizerJson(allocator, tok_bytes)) |id| return id;
        } else |_| {}
    }
    if (!std.mem.endsWith(u8, pack_path, ".fitq") and !isFitq2Pack(pack_path)) {
        if (hix2pack.Hix2PackStream.open(allocator, pack_path, false, false)) |stream_val| {
            var stream = stream_val;
            defer stream.deinit();
            if (stream.readEntryOptAlloc(allocator, "meta.tokenizer_json")) |tok_bytes_opt| {
                if (tok_bytes_opt) |tok_bytes| {
                    defer allocator.free(tok_bytes);
                    if (solospec_adapter.resolveMaskTokenIdFromTokenizerJson(allocator, tok_bytes)) |id| return id;
                }
            } else |_| {}
        } else |_| {}
    }
    return null;
}

test "computeMtpVramExtra scales per_slot_bytes with context length" {
    const mc = model_config.ModelConfig{
        .hidden_size = 2048,
        .hc_count = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .indexer_compress_ratio = 4,
        .indexer_head_dim = 128,
        .shared_expert_intermediate_size = 512,
        .vocab_size = 248320,
    };
    const e16 = try computeMtpVramExtra(&mc, 16384, 512, .fp16, 1);
    const e128 = try computeMtpVramExtra(&mc, 131072, 512, .fp16, 1);
    try std.testing.expect(e128.per_slot_bytes > e16.per_slot_bytes + 128 * 1024 * 1024);
    try std.testing.expectEqual(e16.scratch_bytes, e128.scratch_bytes);
    const e1_s8 = try computeMtpVramExtraEx(&mc, 16384, 512, .fp16, 1, 8, null);
    try std.testing.expect(e1_s8.scratch_bytes > e16.scratch_bytes);
    const e_full = try computeMtpVramExtraEx(&mc, 16384, 512, .fp16, 1, 4, .{ .ple = 1, .gdn = 30, .qsa = 10 });
    const e_stage = try computeMtpVramExtraEx(&mc, 16384, 512, .fp16, 1, 4, .{ .ple = 0, .gdn = 13, .qsa = 5 });
    try std.testing.expect(e_stage.scratch_bytes < e_full.scratch_bytes);

    var mc40 = mc;
    mc40.arch = .qwen4_moe;
    mc40.num_hidden_layers = 40;
    mc40.full_attention_interval = 4;
    mc40.full_attn_layer_mask = 0x88_8888_8888;
    mc40.ple_layer_id = 2;
    mc40.linear_num_key_heads = 16;
    mc40.linear_num_value_heads = 32;
    mc40.linear_key_head_dim = 128;
    mc40.linear_value_head_dim = 128;
    mc40.linear_conv_kernel_dim = 4;
    mc40.ple_conv_kernel_size = 4;
    mc40.ngram_size = 3;
    const est_no_mtp = try estimateServingVramFromConfig(&mc40, 19_000_000_000, 131072, 768, .int8_per32, 1, false);
    const est_with_mtp = try estimateServingVramFromConfig(&mc40, 19_000_000_000, 131072, 768, .int8_per32, 1, true);
    try std.testing.expect(est_no_mtp.snapshot_slot_bytes > 80 * 1024 * 1024);
    try std.testing.expectEqual(est_no_mtp.snapshot_slot_bytes, est_with_mtp.snapshot_slot_bytes);

    var est_ss = try estimateServingVramFromConfig(&mc40, 19_000_000_000, 131072, 768, .int8_per32, 1, false);
    const w_before = est_ss.weights_bytes;
    const s_before = est_ss.scratch_bytes;
    try addSoloSpecVramEstimate(std.testing.allocator, std.testing.io, &est_ss, &mc40, 1, null, .auto, .auto);
    try std.testing.expect(est_ss.weights_bytes > w_before);
    try std.testing.expect(est_ss.scratch_bytes > s_before + 64 * 1024 * 1024);

    // Preflight scratch estimate must follow adapter metadata block_size and explicit --solospec-block / --solospec-litetree overrides.
    var tmp_ss = std.testing.tmpDir(.{});
    defer tmp_ss.cleanup();
    const io = std.testing.io;
    try tmp_ss.dir.writeFile(io, .{
        .sub_path = "adapter_config.json",
        .data = "{\"peft_type\":\"LORA\",\"r\":16,\"lora_alpha\":32,\"block_size\":8}",
    });
    try tmp_ss.dir.writeFile(io, .{
        .sub_path = "solospec_config.json",
        .data = "{\"block_size\":8,\"litetree_enabled\":true,\"litetree_depth15_path\":\"litetree\",\"litetree_depth31_path\":\"litetree_depth31/litetree\"}",
    });
    try tmp_ss.dir.createDirPath(io, "litetree");
    const lt15_cfg = try std.fmt.allocPrint(
        std.testing.allocator,
        "{{\"d_embed\":{d},\"depth\":15,\"K\":8,\"r\":32,\"d_h\":{d},\"hid\":32,\"m_h\":8}}",
        .{ mc40.hidden_size, mc40.hidden_size },
    );
    defer std.testing.allocator.free(lt15_cfg);
    try tmp_ss.dir.writeFile(io, .{ .sub_path = "litetree/config.json", .data = lt15_cfg });
    try tmp_ss.dir.createDirPath(io, "litetree_depth31/litetree");
    const lt31_cfg = try std.fmt.allocPrint(
        std.testing.allocator,
        "{{\"d_embed\":{d},\"depth\":31,\"K\":12,\"r\":32,\"d_h\":{d},\"hid\":32,\"m_h\":8}}",
        .{ mc40.hidden_size, mc40.hidden_size },
    );
    defer std.testing.allocator.free(lt31_cfg);
    try tmp_ss.dir.writeFile(io, .{ .sub_path = "litetree_depth31/litetree/config.json", .data = lt31_cfg });
    const st_hdr = try std.fmt.allocPrint(
        std.testing.allocator,
        "{{\"model.layers.3.self_attn.q_proj.lora_A.weight\":{{\"dtype\":\"F16\",\"shape\":[16,{d}],\"data_offsets\":[0,0]}},\"model.layers.3.self_attn.q_proj.lora_B.weight\":{{\"dtype\":\"F16\",\"shape\":[{d},16],\"data_offsets\":[0,0]}}}}",
        .{ mc40.hidden_size, mc40.hidden_size },
    );
    defer std.testing.allocator.free(st_hdr);
    var st_buf: std.ArrayList(u8) = .empty;
    defer st_buf.deinit(std.testing.allocator);
    var hdr_len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_le, @intCast(st_hdr.len), .little);
    try st_buf.appendSlice(std.testing.allocator, &hdr_len_le);
    try st_buf.appendSlice(std.testing.allocator, st_hdr);
    try tmp_ss.dir.writeFile(io, .{ .sub_path = "adapter_model.safetensors", .data = st_buf.items });
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp_ss.dir.realPath(io, &tmp_buf);
    var est_ss_b8_nolt = try estimateServingVramFromConfig(&mc40, 19_000_000_000, 131072, 768, .int8_per32, 1, false);
    try addSoloSpecVramEstimate(std.testing.allocator, io, &est_ss_b8_nolt, &mc40, 1, tmp_buf[0..tmp_len], .off, .auto);
    var est_ss_b8_lt = try estimateServingVramFromConfig(&mc40, 19_000_000_000, 131072, 768, .int8_per32, 1, false);
    try addSoloSpecVramEstimate(std.testing.allocator, io, &est_ss_b8_lt, &mc40, 1, tmp_buf[0..tmp_len], .auto, .auto);
    var est_ss_b32_lt = try estimateServingVramFromConfig(&mc40, 19_000_000_000, 131072, 768, .int8_per32, 1, false);
    try addSoloSpecVramEstimate(std.testing.allocator, io, &est_ss_b32_lt, &mc40, 1, tmp_buf[0..tmp_len], .on, .b32);
    const sh1 = try types.Qwen4ShardingPlan.init(&mc40, 1, 0);
    const saved_bytes = solospec_adapter.computeSoloSpecRuntimeScratchBytesForBlock(32, 16, mc40.hidden_size, @intCast(sh1.vocab_local), 0, 0) -
        solospec_adapter.computeSoloSpecRuntimeScratchBytesForBlock(8, 16, mc40.hidden_size, @intCast(sh1.vocab_local), 0, 0);
    try std.testing.expectEqual(est_ss.scratch_bytes - @as(u64, saved_bytes), est_ss_b8_nolt.scratch_bytes);
    try std.testing.expect(est_ss_b8_nolt.scratch_bytes < est_ss.scratch_bytes);
    const lt15_exp = solospec_adapter.computeSoloSpecLiteTreeVramBytes(.{ .d_embed = mc40.hidden_size, .depth = 15, .topk = 8, .r = 32, .d_h = mc40.hidden_size, .hid = 32, .m_h = 8 }, 8);
    const lt31_exp = solospec_adapter.computeSoloSpecLiteTreeVramBytes(.{ .d_embed = mc40.hidden_size, .depth = 31, .topk = 12, .r = 32, .d_h = mc40.hidden_size, .hid = 32, .m_h = 8 }, 32);
    try std.testing.expectEqual(est_ss_b8_nolt.scratch_bytes + @as(u64, lt15_exp), est_ss_b8_lt.scratch_bytes);
    try std.testing.expectEqual(est_ss.scratch_bytes + @as(u64, lt31_exp), est_ss_b32_lt.scratch_bytes);
    // Optional snapshots must not be folded into required scratch_bytes
    try std.testing.expect(est_no_mtp.scratch_bytes < 700 * 1024 * 1024);
    // MTP 3 rollback banks (~185 MiB) must be reflected above non-MTP scratch
    try std.testing.expect(est_with_mtp.scratch_bytes > est_no_mtp.scratch_bytes + 180 * 1024 * 1024);

    // Vision weight+act budget on Qwen4 defaults must not double-count block bytes (~925 MiB, not ~1.7 GiB)
    const vis_b = visionVramBytes(&mc40, true);
    try std.testing.expect(vis_b > 800 * 1024 * 1024 and vis_b < 1100 * 1024 * 1024);
    try std.testing.expectEqual(@as(u64, 0), visionVramBytes(&mc40, false));
}

test "measureStreamedV5PageBytesFromStream frees on null and bounds-checks truncated mmap" {
    const allocator = std.testing.allocator;
    const min_tbl_len = @sizeOf(hi2_v5.Hi2V5BlobHeader) + @sizeOf(hi2_v5.Hi2V5BlobRecord);
    const names_buf = [_][]u8{
        @constCast("L0.moe.w13.hi2v5blob"),
        @constCast("L0.moe.w2.hi2v5blob"),
    };
    var entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = names_buf[0], .dtype = .u8, .ndim = 1, .shape = .{ min_tbl_len, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = min_tbl_len },
        .{ .name = names_buf[1], .dtype = .u8, .ndim = 1, .shape = .{ min_tbl_len, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 128, .byte_len = min_tbl_len },
    };
    var name_map = std.StringHashMap(usize).init(allocator);
    defer name_map.deinit();
    try name_map.put(names_buf[0], 0);
    try name_map.put(names_buf[1], 1);

    const stream = hix2pack.Hix2PackStream{
        .allocator = allocator,
        .fd = -1,
        .header = .{
            .magic = hix2pack.PACK_MAGIC,
            .version = hix2pack.PACK_VERSION,
            .meta = .{},
            .num_entries = 2,
            .toc_offset = 0,
            .payload_offset = 64,
            .payload_bytes = 512,
            .sha256 = @splat(0),
        },
        .entries = &entries,
        .name_map = name_map,
        .use_io_uring = false,
    };

    // Truncated mmap slice smaller than payload_offset + tbl_len -> returns InvalidPackLayout cleanly with zero leak.
    const trunc_mm: [16]u8 = @splat(0);
    try std.testing.expectError(
        error.InvalidPackLayout,
        Qwen4Weights.measureStreamedV5PageBytesFromStream(allocator, &stream, &trunc_mm, 1, 1, "hi2v5blob"),
    );

    // Invalid blob header at layer 0 triggers null early return -> frees pb_per_layer with zero leak.
    const bad_hdr_mm: [64 + min_tbl_len]u8 = @splat(0);
    const got = try Qwen4Weights.measureStreamedV5PageBytesFromStream(allocator, &stream, &bad_hdr_mm, 2, 1, "hi2v5blob");
    try std.testing.expect(got == null);
}

test "measureStreamedPageBytesForConfig matches pager slab sizes for hi2v5 and hi2v6 across TP=1 and TP=4" {
    const allocator = std.testing.allocator;
    const inter: u32 = 512;
    const hidden: u32 = 512;
    const n_exp: usize = 2;

    var mc = model_config.ModelConfig{
        .num_hidden_layers = 1,
        .n_routed_experts = n_exp,
        .vocab_size = 4096,
        .hidden_size = hidden,
        .intermediate_size = inter,
        .shared_expert_intermediate_size = inter,
        .num_attention_heads = 4,
        .num_key_value_heads = 4,
        .head_dim = 128,
        .linear_num_key_heads = 4,
        .linear_key_head_dim = 128,
        .linear_num_value_heads = 8,
        .linear_value_head_dim = 128,
        .hi2_rot_in = 128,
        .hi2_rot_out = 1,
        .hi2_blk_k = 0,
        .quant_format = .hi2_v5_0,
    };

    const buildV5Slice = struct {
        fn make(alloc: std.mem.Allocator, rows: u32, cols: u32, b0: u8, b1: u8) !hi2_v5.RepackedV5Slice {
            const g_r: usize = rows / hi2_v5.ROW_GROUP;
            const bnb = try alloc.alloc(u8, g_r);
            errdefer alloc.free(bnb);
            for (0..g_r) |g| bnb[g] = if (g < g_r / 2) b0 else b1;

            const bo = try alloc.alloc(u32, g_r + 1);
            errdefer alloc.free(bo);
            bo[0] = 0;
            var tot_w: u32 = 0;
            for (0..g_r) |g| {
                const wr = try hi2_v5.rowWordsV5(cols, bnb[g]);
                tot_w += wr * hi2_v5.ROW_GROUP;
                bo[g + 1] = tot_w;
            }
            const codes = try alloc.alloc(u32, tot_w);
            errdefer alloc.free(codes);
            @memset(codes, 0x11223344);
            const rs = try alloc.alloc(f32, rows);
            errdefer alloc.free(rs);
            @memset(rs, 1.0);
            return .{
                .allocator = alloc,
                .r_total = rows,
                .k_cols = cols,
                .rot_in = 128,
                .rot_out = 1,
                .flags = 0,
                .col_off = 0,
                .row_off = 0,
                .cb2_i8 = 0,
                .cb3_i8_pos = 0,
                .cb3_i8_neg = 0,
                .cb4_i8 = @splat(0),
                .kfirst_codes = codes,
                .kfirst_block_off = bo,
                .block_nbits = bnb,
                .row_scale = rs,
                .inv_col_scale = null,
            };
        }
    }.make;

    var s13 = [_]hi2_v5.RepackedV5Slice{
        try buildV5Slice(allocator, 2 * inter, hidden, 2, 4),
        try buildV5Slice(allocator, 2 * inter, hidden, 4, 8),
    };
    defer for (&s13) |*s| s.deinit();
    var s2 = [_]hi2_v5.RepackedV5Slice{
        try buildV5Slice(allocator, hidden, inter, 2, 2),
        try buildV5Slice(allocator, hidden, inter, 4, 8),
    };
    defer for (&s2) |*s| s.deinit();

    const v5_w13 = try hi2_v5.packHi2V5BlobFromSlices(allocator, &s13);
    defer allocator.free(v5_w13);
    const v5_w2 = try hi2_v5.packHi2V5BlobFromSlices(allocator, &s2);
    defer allocator.free(v5_w2);

    const makeMockStream = struct {
        fn run(alloc: std.mem.Allocator, ext: []const u8, b13: []const u8, b2: []const u8) !struct {
            stream: hix2pack.Hix2PackStream,
            buf: []u8,
            entries: [2]hix2pack.Hix2PackEntry,
            names: [2][]u8,
        } {
            const n0 = try std.fmt.allocPrint(alloc, "L0.moe.w13.{s}", .{ext});
            errdefer alloc.free(n0);
            const n1 = try std.fmt.allocPrint(alloc, "L0.moe.w2.{s}", .{ext});
            errdefer alloc.free(n1);
            const buf = try alloc.alloc(u8, b13.len + b2.len);
            errdefer alloc.free(buf);
            @memcpy(buf[0..b13.len], b13);
            @memcpy(buf[b13.len..][0..b2.len], b2);
            var nm = std.StringHashMap(usize).init(alloc);
            errdefer nm.deinit();
            try nm.put(n0, 0);
            try nm.put(n1, 1);
            return .{
                .buf = buf,
                .names = .{ n0, n1 },
                .entries = .{
                    .{ .name = n0, .dtype = .u8, .ndim = 1, .shape = .{ b13.len, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = b13.len },
                    .{ .name = n1, .dtype = .u8, .ndim = 1, .shape = .{ b2.len, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = b13.len, .byte_len = b2.len },
                },
                .stream = .{
                    .allocator = alloc,
                    .fd = -1,
                    .header = .{
                        .magic = hix2pack.PACK_MAGIC,
                        .version = hix2pack.PACK_VERSION,
                        .meta = .{},
                        .num_entries = 2,
                        .toc_offset = 0,
                        .payload_offset = 0,
                        .payload_bytes = buf.len,
                        .sha256 = @splat(0),
                    },
                    .entries = &.{},
                    .name_map = nm,
                    .use_io_uring = false,
                },
            };
        }
    }.run;

    var st_v5 = try makeMockStream(allocator, "hi2v5blob", v5_w13, v5_w2);
    st_v5.stream.entries = &st_v5.entries;
    defer {
        st_v5.stream.name_map.deinit();
        allocator.free(st_v5.names[0]);
        allocator.free(st_v5.names[1]);
        allocator.free(st_v5.buf);
    }

    for ([_]u32{ 1, 4 }) |tp_w| {
        for (0..tp_w) |rk_u| {
            const rk: u32 = @intCast(rk_u);
            const got_pb = (try Qwen4Weights.measureStreamedPageBytesForConfig(allocator, &st_v5.stream, st_v5.buf, &mc, tp_w, rk)).?;
            defer allocator.free(got_pb);

            const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc, tp_w, rk, .{ .allow_hc_shard = false, .allow_moe_ep = false });
            const moe_sh = sh.moeShardForLayer(&mc, 0);
            const shard_w13 = if (tp_w == 1) try allocator.dupe(u8, v5_w13) else try hi2_v5.sliceSplitHalfRowShardedV5Blob(
                allocator,
                v5_w13,
                inter,
                moe_sh.off / hi2_v5.ROW_GROUP,
                (moe_sh.off + moe_sh.len + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP,
                moe_sh.len,
            );
            defer allocator.free(shard_w13);
            const shard_w2 = if (tp_w == 1) try allocator.dupe(u8, v5_w2) else try hi2_v5.sliceKShardedV5Blob(allocator, v5_w2, moe_sh.off, moe_sh.len);
            defer allocator.free(shard_w2);

            var pager = try expert_pager.MoeExpertPager.initFromBlobs(allocator, null, null, &.{shard_w13}, &.{shard_w2}, .{
                .vram_slots_per_layer = 1,
                .min_slots_per_layer = 1,
                .non_inclusive = true,
            });
            defer pager.deinit();
            try std.testing.expectEqual(pager.core.layers[0].pool.cfg.page_bytes, got_pb[0]);
        }
    }

    // HI2 v6 mixed non-SoA parity across TP=1 and TP=4
    const buildV6Mixed = struct {
        fn make(alloc: std.mem.Allocator, rows: u32, cols: u32) ![]align(64) u8 {
            const n_rt = rows / hi2_v6.TILE_H_V6;
            const n_kt = cols / hi2_v6.TILE_W_V6;
            const tps = n_rt * n_kt;
            const tile_cid = try alloc.alloc(u8, n_exp * tps);
            defer alloc.free(tile_cid);
            const tile_off = try alloc.alloc(u32, n_exp * tps + 1);
            defer alloc.free(tile_off);
            const nw_lo = (try hi2_v6.codeSpec(1)).n_words;
            const nw_hi = (try hi2_v6.codeSpec(20)).n_words;
            var cur_w: u32 = 0;
            for (0..n_exp) |e| {
                for (0..tps) |t| {
                    const idx = e * tps + t;
                    const cid: u8 = if (e == 0) 1 else 20;
                    tile_cid[idx] = cid;
                    tile_off[idx] = cur_w;
                    cur_w += if (cid == 1) nw_lo else nw_hi;
                }
            }
            tile_off[n_exp * tps] = cur_w;
            const codes = try alloc.alloc(u32, cur_w);
            defer alloc.free(codes);
            @memset(codes, 0x55AA33CC);
            const rs = try alloc.alloc(f32, n_exp * rows);
            defer alloc.free(rs);
            @memset(rs, 1.0);
            return try hi2_v6.buildHi2V6Blob(alloc, .{
                .num_slices = n_exp,
                .r_slice = rows,
                .k_pad = cols,
                .codes = codes,
                .tile_off = tile_off,
                .tile_code_id = tile_cid,
                .row_scale = rs,
                .rot_in = 128,
                .rot_out = 1,
                .outer_svh = true,
            });
        }
    }.make;

    const v6_w13 = try buildV6Mixed(allocator, 2 * inter, hidden);
    defer allocator.free(v6_w13);
    const v6_w2 = try buildV6Mixed(allocator, hidden, inter);
    defer allocator.free(v6_w2);

    var st_v6 = try makeMockStream(allocator, "hi2v6blob", v6_w13, v6_w2);
    st_v6.stream.entries = &st_v6.entries;
    defer {
        st_v6.stream.name_map.deinit();
        allocator.free(st_v6.names[0]);
        allocator.free(st_v6.names[1]);
        allocator.free(st_v6.buf);
    }

    mc.quant_format = .hi2_v6_0;
    for ([_]u32{ 1, 4 }) |tp_w| {
        for (0..tp_w) |rk_u| {
            const rk: u32 = @intCast(rk_u);
            const got_pb = (try Qwen4Weights.measureStreamedPageBytesForConfig(allocator, &st_v6.stream, st_v6.buf, &mc, tp_w, rk)).?;
            defer allocator.free(got_pb);

            const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc, tp_w, rk, .{ .allow_hc_shard = false, .allow_moe_ep = false });
            const moe_sh = sh.moeShardForLayer(&mc, 0);
            const shard_w13_owned: ?[]align(64) u8 = if (tp_w == 1) null else try hi2_v6.sliceHi2V6BlobSplitHalfRowSharded(allocator, v6_w13, inter, moe_sh.off, moe_sh.len);
            defer if (shard_w13_owned) |b| allocator.free(b);
            const shard_w13: []const u8 = shard_w13_owned orelse v6_w13;
            const shard_w2_owned: ?[]align(64) u8 = if (tp_w == 1) null else try hi2_v6.sliceHi2V6BlobKShard(allocator, v6_w2, moe_sh.off, moe_sh.len);
            defer if (shard_w2_owned) |b| allocator.free(b);
            const shard_w2: []const u8 = shard_w2_owned orelse v6_w2;

            var pager = try expert_pager.MoeExpertPager.initFromBlobs(allocator, null, null, &.{shard_w13}, &.{shard_w2}, .{
                .vram_slots_per_layer = 1,
                .min_slots_per_layer = 1,
                .non_inclusive = true,
            });
            defer pager.deinit();
            try std.testing.expectEqual(pager.core.layers[0].pool.cfg.page_bytes, got_pb[0]);

            // Also verify computePlannedMoeRamBytesForRank uses measured per-layer sizes
            // (not the serialized-bytes fallback) when stream_moe is false (e.g. hi2_v6 / TP>1).
            const plan_cfg = expert_pager.MoeOffloadConfig{
                .vram_slots_per_layer = 1,
                .min_slots_per_layer = 1,
                .non_inclusive = true,
            };
            const planned_ram = try Qwen4Weights.computePlannedMoeRamBytesForRank(
                allocator,
                &st_v6.stream,
                st_v6.buf,
                &mc,
                tp_w,
                rk,
                null,
                plan_cfg,
                sh,
                0,
            );
            const expected_ram = try expert_pager.MoeExpertPager.computePlannedRamBytes(allocator, 1, n_exp, got_pb, plan_cfg);
            try std.testing.expectEqual(expected_ram, planned_ram);
        }
    }
}

pub const LoadProfile = struct {
    open_mmap_ns: u64 = 0,
    embed_lm_ns: u64 = 0,
    ple_ns: u64 = 0,
    hc_quant_ns: u64 = 0,
    attn_ns: u64 = 0,
    moe_read_ns: u64 = 0,
    moe_slice_ns: u64 = 0,
    upload_ns: u64 = 0,
    mtp_ns: u64 = 0,
    rank_total_ns: u64 = 0,
    upload_bytes: u64 = 0,
};

pub const SharedEmbedView = struct {
    i8_sl: arena_mod.VramSlice,
    sc_sl: arena_mod.VramSlice,
};

pub const SharedPackOptions = struct {
    shared_mmap: ?[]const u8 = null,
    /// Optional host-pinned embedding slices owned by rank 0 (`host_embed_buf == null`
    /// on peer ranks) and already granted access via `DeviceHAL.grantHostBufferAccess`.
    shared_embed: ?SharedEmbedView = null,
    /// Optional read-only PLE RAM backing borrowed from another in-process engine
    /// (`tp_rank == 0` only; caller guarantees owner outlives this engine).
    shared_ple: ?[]const types.PleShardBacking = null,
};

const QuantBlobShard = union(enum) {
    full,
    row_shard: struct { row_lo: u32, row_count: u32 },
    row_ranges: []const hi2_v6.RowRange,
    k_shard: struct { k_lo: u32, k_slice: u32 },
    split_half_row_shard: struct { half_rows: u32, part_off: u32, part_len: u32 },
    expert_shard: struct { ep_world: u32, ep_rank: u32 },
};

const MtpTensorValues = struct {
    vals: []const u16,
    owned: ?[]u16 = null,

    fn deinit(self: MtpTensorValues, allocator: std.mem.Allocator) void {
        if (self.owned) |buf| allocator.free(buf);
    }
};

const PackView = struct {
    bytes: []const u8,
    owned_alloc: ?[]align(64) u8,

    fn deinit(self: PackView, allocator: std.mem.Allocator) void {
        if (self.owned_alloc) |buf| allocator.free(buf);
    }
};

pub fn shouldUsePackMmap(stream: *const hix2pack.Hix2PackStream) bool {
    if (std.c.getenv("HIX2_PACK_MMAP")) |raw| {
        const s = std.mem.sliceTo(raw, 0);
        if (std.mem.eql(u8, s, "0")) return false;
        if (std.mem.eql(u8, s, "1")) return true;
    }
    return !stream.drop_page_cache;
}

fn elapsedNsSince(t0: i128) u64 {
    const dt = util.nowNs() - t0;
    return if (dt > 0) @intCast(dt) else 0;
}

fn prefaultRangeWorker(views: []const ngram.ShardInt8View, lo: usize, hi: usize) void {
    var acc: u8 = 0;
    for (views[lo..hi]) |v| {
        const i8_bytes = std.mem.sliceAsBytes(v.row_i8);
        var off: usize = 0;
        while (off < i8_bytes.len) : (off += 4096) {
            acc +%= @as(*const volatile u8, @ptrCast(i8_bytes.ptr + off)).*;
        }
        const sc_bytes = std.mem.sliceAsBytes(v.row_scale_f16);
        off = 0;
        while (off < sc_bytes.len) : (off += 4096) {
            acc +%= @as(*const volatile u8, @ptrCast(sc_bytes.ptr + off)).*;
        }
    }
    std.mem.doNotOptimizeAway(acc);
}

fn prefaultPleShardsParallel(views: []const ngram.ShardInt8View, total_bytes: u64) void {
    if (views.len == 0 or total_bytes < 1024 * 1024) return;
    if (std.c.getenv("HIX2_PLE_PREFAULT")) |raw| {
        if (std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")) return;
    }
    const max_workers: usize = @min(views.len, 12);
    if (max_workers <= 1) {
        prefaultRangeWorker(views, 0, views.len);
        return;
    }
    var thrs: [12]?std.Thread = @splat(null);
    const chunk = (views.len + max_workers - 1) / max_workers;
    for (0..max_workers) |wi| {
        const lo = wi * chunk;
        if (lo >= views.len) break;
        const hi = @min(views.len, lo + chunk);
        thrs[wi] = std.Thread.spawn(.{}, prefaultRangeWorker, .{ views, lo, hi }) catch {
            prefaultRangeWorker(views, lo, hi);
            continue;
        };
    }
    for (thrs) |t_opt| {
        if (t_opt) |t| t.join();
    }
}

const PleReadJob = struct {
    i8_ent: *const hix2pack.Hix2PackEntry,
    sc_ent: *const hix2pack.Hix2PackEntry,
    i8_buf: []align(64) u8,
    sc_buf: []align(64) u8,
};

const PleReadCtx = struct {
    stream: *const hix2pack.Hix2PackStream,
    jobs: []const PleReadJob,
    err_flag: std.atomic.Value(bool) = .init(false),
};

fn pleReadWorker(ctx: *PleReadCtx, lo: usize, hi: usize) void {
    for (ctx.jobs[lo..hi]) |job| {
        ctx.stream.readEntryIntoPread(job.i8_ent, job.i8_buf) catch {
            ctx.err_flag.store(true, .release);
            return;
        };
        ctx.stream.readEntryIntoPread(job.sc_ent, job.sc_buf) catch {
            ctx.err_flag.store(true, .release);
            return;
        };
        if (ctx.stream.drop_page_cache) {
            ctx.stream.dropEntryPageCache(job.i8_ent);
            ctx.stream.dropEntryPageCache(job.sc_ent);
        }
    }
}

pub const Qwen4Weights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32 = 0,
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    sh: types.Qwen4ShardingPlan,
    mc: model_config.ModelConfig,
    stream: ?hix2pack.Hix2PackStream,
    mapped_pack: ?[]const u8 = null,
    owned_mmap: ?[]align(4096) const u8 = null,
    profile: LoadProfile = .{},
    active_read_ns: ?*u64 = null,
    active_slice_ns: ?*u64 = null,
    ple_storage: ngram.PleStorageMode,
    ple_total_bytes: u64,
    ple_fds: []util.Fd = &.{},
    weights_arena: arena_mod.VramArena,
    is_real_weights: bool,
    has_hi2v7: bool = false,
    has_vision: bool = false,
    host_embed: bool = false,
    host_embed_buf: ?hal.GpuBuf = null,
    mtp: ?types.Qwen4MtpWeights = null,

    embed_row_i8: arena_mod.VramSlice,
    embed_row_scale: arena_mod.VramSlice,
    final_hc_norm: arena_mod.VramSlice,
    final_hc_down: arena_mod.VramSlice,
    final_hc_up: arena_mod.VramSlice,
    lm_head: types.V5WeightHandle,
    vocab_lm_head: ?types.VocabHeadWeight = null,

    layers: []types.LayerWeights,
    num_ple_layers: usize,
    num_gdn_layers: usize,
    num_qsa_layers: usize,
    q_copy: ?hal.QueueHandle = null,
    expert_pager: ?expert_pager.MoeExpertPager = null,

    pub fn useVocabHead(self: *const Qwen4Weights, k: *const types.Qwen4Kernels) bool {
        return self.vocab_lm_head != null and k.vocab_head.loaded and @import("util").env.getVocabHeadEnabled();
    }

    fn readPackEntry(self: *const Qwen4Weights, name: []const u8) ![]align(64) u8 {
        const s = &(self.stream.?);
        if (self.mapped_pack) |mp| {
            const e = s.getEntry(name) orelse return error.MissingEntry;
            const abs_off: usize = @intCast(s.header.payload_offset + e.data_offset);
            const len: usize = @intCast(e.byte_len);
            if (abs_off + len > mp.len) return error.InvalidPackLayout;
            const buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(64), len);
            @memcpy(buf, mp[abs_off..][0..len]);
            return buf;
        }
        if (self.tp_world > 1 and self.tp_rank + 1 < self.tp_world) {
            return try s.readEntryAlloc(self.allocator, name);
        }
        return try s.readEntryAllocDropCache(self.allocator, name);
    }

    fn readPackView(self: *const Qwen4Weights, name: []const u8) !PackView {
        const t0 = util.nowNs();
        defer if (self.active_read_ns) |acc| {
            acc.* += elapsedNsSince(t0);
        };
        const s = &(self.stream.?);
        if (self.mapped_pack) |mp| {
            const e = s.getEntry(name) orelse return error.MissingEntry;
            const abs_off: usize = @intCast(s.header.payload_offset + e.data_offset);
            const len: usize = @intCast(e.byte_len);
            if (abs_off + len > mp.len) return error.InvalidPackLayout;
            const slice = mp[abs_off..][0..len];
            if ((@intFromPtr(slice.ptr) & 63) == 0) {
                return .{ .bytes = slice, .owned_alloc = null };
            }
        }
        const buf = try self.readPackEntry(name);
        return .{ .bytes = buf, .owned_alloc = buf };
    }

    fn uploadSlice(self: *Qwen4Weights, bytes: []const u8, alignment: usize) !arena_mod.VramSlice {
        const t0 = util.nowNs();
        const sl = try self.weights_arena.allocUpload(self.device, bytes, alignment);
        self.profile.upload_ns += elapsedNsSince(t0);
        self.profile.upload_bytes += bytes.len;
        return sl;
    }

    fn uploadVocabHead(self: *Qwen4Weights, sh: types.Qwen4ShardingPlan) !types.VocabHeadWeight {
        const v = try self.readPackView("lm_head.vocab_v6blob");
        defer v.deinit(self.allocator);

        const row_lo: u32 = sh.lm_block_lo * hi2_v5.ROW_GROUP;
        var shard = try vocab_head.sliceVocabHeadBlobRowRange(
            self.allocator,
            v.bytes,
            row_lo,
            sh.vocab_local,
        );
        defer shard.deinit();

        const parsed = try vocab_head.parseVocabHeadHeader(shard.blob);
        const hdr = parsed.header;
        if (hdr.rot_out > 1) return error.UnsupportedHi2Rotation;
        const n_classes: usize = parsed.classes.len;

        var descs_host = try self.allocator.alloc(abi.Hix2VocabHeadClassDesc, n_classes);
        defer self.allocator.free(descs_host);

        var fallback_v6: [vocab_head.MAX_CLASSES]?types.V5WeightHandle = @splat(null);
        var fallback_stage_offs: [vocab_head.MAX_CLASSES]u32 = @splat(0);

        for (parsed.classes, 0..) |ch, ci| {
            const codes_slice = try self.uploadSlice(std.mem.sliceAsBytes(parsed.classCodes(ci)), 128);
            const scales_slice = try self.uploadSlice(std.mem.sliceAsBytes(parsed.classScales(ci)), 128);
            var blk_va: u64 = 0;
            if (parsed.classBlkScales(ci)) |bs| {
                const blk_slice = try self.uploadSlice(std.mem.sliceAsBytes(bs), 128);
                blk_va = blk_slice.va;
            }
            descs_host[ci] = .{
                .codes_va = codes_slice.va,
                .scales_va = scales_slice.va,
                .blk_scale_va = blk_va,
                .stage_off = ch.stage_off,
                .n_rows_valid = ch.n_rows_valid,
                .n_rows_padded = ch.n_rows_padded,
                .n_words = ch.n_words,
                .code_id = ch.code_id,
                .blk_k = ch.blk_k,
                .row_off = row_lo,
                ._pad = 0,
            };

            const flags: u32 = abi.HIX2_HI2V6_FLAG_APPLY_RS |
                (if (blk_va != 0) abi.HIX2_HI2V6_FLAG_HAS_BLK_SCALE else 0);
            const d6 = abi.Hix2Hi2V6Desc{
                .codes_va = codes_slice.va,
                .tile_off_va = 0,
                .tile_cid_va = 0,
                .row_scale_va = scales_slice.va,
                .cb3_a_words = .{ 0, 0 },
                .cb3_b_words = .{ 0, 0 },
                .r_total = ch.n_rows_padded,
                .k_cols = hdr.k_cols,
                .uniform_cid = @intCast(ch.code_id),
                .n_words = ch.n_words,
                .rot_in = hdr.rot_in,
                .rot_out = 1,
                .flags = flags,
                .col_off = 0,
                .row_off = 0,
                .col_seed = hdr.col_seed,
                .row_seed = hdr.row_seed,
                .blk_scale_va = blk_va,
                .blk_k = ch.blk_k,
                ._pad = 0,
            };
            const d6_slice = try self.uploadSlice(std.mem.asBytes(&d6), 128);
            fallback_v6[ci] = .{
                .version = .v6,
                .blob = codes_slice,
                .descs = d6_slice,
                .desc0 = v5MirrorFromV6Desc(d6),
                .v6_desc0 = d6,
                .num_slices = 1,
                .needs_pair_quant = false,
            };
            fallback_stage_offs[ci] = ch.stage_off;
        }

        const classes_desc = try self.uploadSlice(std.mem.sliceAsBytes(descs_host), 128);
        const row_map = try self.uploadSlice(std.mem.sliceAsBytes(parsed.row_ids), 128);
        const vrow_to_stage = try self.uploadSlice(std.mem.sliceAsBytes(shard.vrow_to_stage), 128);

        const H: usize = hdr.k_cols;
        const pass_m: usize = vocab_head.PASS_MAX_M;
        const stage_m: usize = vocab_head.STAGE_MAX_M;
        const x_hi = try self.weights_arena.alloc(pass_m * H, 128);
        const x_lo = try self.weights_arena.alloc(pass_m * H, 128);
        const x_scale = try self.weights_arena.alloc(pass_m * (H / vocab_head.K_BLOCK) * @sizeOf(f32), 128);
        const stage = try self.weights_arena.alloc(@as(usize, hdr.total_padded) * stage_m * @sizeOf(f32), 128);

        return .{
            .n_classes = @intCast(n_classes),
            .total_padded = hdr.total_padded,
            .vocab_local = sh.vocab_local,
            .k_cols = hdr.k_cols,
            .rot_in = hdr.rot_in,
            .col_seed = hdr.col_seed,
            .col_off = 0,
            .classes_desc = classes_desc,
            .row_map = row_map,
            .vrow_to_stage = vrow_to_stage,
            .x_hi = x_hi,
            .x_lo = x_lo,
            .x_scale = x_scale,
            .stage = stage,
            .fallback_v6 = fallback_v6,
            .fallback_stage_offs = fallback_stage_offs,
            .has_dense_fallback = false,
        };
    }

    fn uploadEntry(self: *Qwen4Weights, name: []const u8) !arena_mod.VramSlice {
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        return try self.uploadSlice(v.bytes, 128);
    }

    fn readMtpRawF16Bytes(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        expected_elems: usize,
    ) ![]u16 {
        if (src_opt) |ms| {
            const vals = try ms.loadTensorAsF16U16(self.allocator, hf_name);
            errdefer self.allocator.free(vals);
            if (vals.len != expected_elems) return error.ShapeMismatch;
            return vals;
        }
        const ent = self.stream.?.getEntry(pack_name) orelse return error.MissingPackEntry;
        if (ent.byte_len != expected_elems * 2) return error.ShapeMismatch;
        const v = try self.readPackView(pack_name);
        defer v.deinit(self.allocator);
        const out = try self.allocator.alloc(u16, expected_elems);
        @memcpy(std.mem.sliceAsBytes(out), v.bytes);
        return out;
    }

    fn quantizeAndUploadMtpW8(
        self: *Qwen4Weights,
        vals: []const u16,
        rows: usize,
        cols: usize,
    ) !types.MtpW8Weight {
        std.debug.assert(vals.len == rows * cols);
        const q_u8 = try self.allocator.alloc(u8, rows * cols);
        defer self.allocator.free(q_u8);
        const scales = try self.allocator.alloc(f32, rows);
        defer self.allocator.free(scales);

        for (0..rows) |r_i| {
            const row = vals[r_i * cols ..][0..cols];
            var amax: f32 = 0.0;
            for (row) |hb| {
                const v: f32 = @floatCast(@as(f16, @bitCast(hb)));
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            scales[r_i] = sc;
            const dst_row = q_u8[r_i * cols ..][0..cols];
            for (row, 0..) |hb, c_i| {
                const v: f32 = @floatCast(@as(f16, @bitCast(hb)));
                const qi: i32 = @intFromFloat(std.math.clamp(@round(v * inv), -127.0, 127.0));
                dst_row[c_i] = @intCast(qi + 128);
            }
        }
        return .{
            .q_u8 = try self.weights_arena.allocUpload(self.device, q_u8, 256),
            .row_scale = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(scales), 256),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
        };
    }

    fn sliceMtpTensor(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        total_rows: usize,
        total_cols: usize,
        row_off: usize,
        row_cnt: usize,
        col_off: usize,
        col_cnt: usize,
    ) !MtpTensorValues {
        const vals = try self.readMtpRawF16Bytes(src_opt, hf_name, pack_name, total_rows * total_cols);
        if (row_off == 0 and row_cnt == total_rows and col_off == 0 and col_cnt == total_cols) {
            return .{ .vals = vals, .owned = vals };
        }
        if (col_off == 0 and col_cnt == total_cols) {
            return .{
                .vals = vals[row_off * total_cols .. (row_off + row_cnt) * total_cols],
                .owned = vals,
            };
        }
        const sliced = self.allocator.alloc(u16, row_cnt * col_cnt) catch |err| {
            self.allocator.free(vals);
            return err;
        };
        for (0..row_cnt) |r_i| {
            @memcpy(sliced[r_i * col_cnt ..][0..col_cnt], vals[(row_off + r_i) * total_cols + col_off ..][0..col_cnt]);
        }
        self.allocator.free(vals);
        return .{ .vals = sliced, .owned = sliced };
    }

    fn uploadMtpTensorW8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        rows: usize,
        cols: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, rows, cols, 0, rows, 0, cols);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, rows, cols);
    }

    fn uploadMtpTensorRowSliceW8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        total_rows: usize,
        cols: usize,
        row_off: usize,
        row_cnt: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, total_rows, cols, row_off, row_cnt, 0, cols);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, row_cnt, cols);
    }

    fn uploadMtpTensorColSliceW8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        rows: usize,
        total_cols: usize,
        col_off: usize,
        col_cnt: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, rows, total_cols, 0, rows, col_off, col_cnt);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, rows, col_cnt);
    }

    fn sliceMtpExpertsW13(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        inter: usize,
        H: usize,
        part_off: usize,
        inter_local: usize,
    ) !MtpTensorValues {
        const vals = try self.readMtpRawF16Bytes(src_opt, "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.L0.moe.w13", n_exp * 2 * inter * H);
        if (part_off == 0 and inter_local == inter) {
            return .{ .vals = vals, .owned = vals };
        }
        const sliced = self.allocator.alloc(u16, n_exp * 2 * inter_local * H) catch |err| {
            self.allocator.free(vals);
            return err;
        };
        for (0..n_exp) |e| {
            const src_e = vals[e * 2 * inter * H ..][0 .. 2 * inter * H];
            const dst_e = sliced[e * 2 * inter_local * H ..][0 .. 2 * inter_local * H];
            @memcpy(dst_e[0 .. inter_local * H], src_e[part_off * H ..][0 .. inter_local * H]);
            @memcpy(dst_e[inter_local * H .. 2 * inter_local * H], src_e[(inter + part_off) * H ..][0 .. inter_local * H]);
        }
        self.allocator.free(vals);
        return .{ .vals = sliced, .owned = sliced };
    }

    fn uploadMtpExpertsW13W8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        inter: usize,
        H: usize,
        part_off: usize,
        inter_local: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpExpertsW13(src_opt, n_exp, inter, H, part_off, inter_local);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, n_exp * 2 * inter_local, H);
    }

    fn sliceMtpExpertsW2(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        H: usize,
        inter: usize,
        k_lo: usize,
        inter_local: usize,
    ) !MtpTensorValues {
        const vals = try self.readMtpRawF16Bytes(src_opt, "mtp.layers.0.mlp.experts.down_proj", "mtp.L0.moe.w2", n_exp * H * inter);
        if (k_lo == 0 and inter_local == inter) {
            return .{ .vals = vals, .owned = vals };
        }
        const sliced = self.allocator.alloc(u16, n_exp * H * inter_local) catch |err| {
            self.allocator.free(vals);
            return err;
        };
        for (0..n_exp) |e| {
            for (0..H) |r_i| {
                const src_off = (e * H + r_i) * inter + k_lo;
                const dst_off = (e * H + r_i) * inter_local;
                @memcpy(sliced[dst_off..][0..inter_local], vals[src_off..][0..inter_local]);
            }
        }
        self.allocator.free(vals);
        return .{ .vals = sliced, .owned = sliced };
    }

    fn uploadMtpExpertsW2W8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        H: usize,
        inter: usize,
        k_lo: usize,
        inter_local: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpExpertsW2(src_opt, n_exp, H, inter, k_lo, inter_local);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, n_exp * H, inter_local);
    }

    pub fn quantizeQ4LmGroup(vals_f: *const [128]f32, dst_q4_grp: *[64]u8, dst_sc: *u16) void {
        mtp_core.quantizeQ4LmGroup(vals_f, dst_q4_grp, dst_sc);
    }

    fn buildQ4ShadowLmHeadV6(self: *Qwen4Weights) !?types.MtpQ4Weight {
        const H: usize = @intCast(self.mc.hidden_size);
        if (H == 0 or H > 4096 or (H & 127) != 0) return null;
        if (self.stream.?.getEntry("lm_head.hi2v6blob") == null) return null;
        const v = try self.readPackView("lm_head.hi2v6blob");
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        const hdr = hi2_v6.parseBlobHeader(raw) catch return null;
        if (hdr.num_slices != 1 or hdr.rot_out != 1 or
            (hdr.rot_in != 128 and hdr.rot_in != 0) or
            hdr.col_seed != hi2_v6.SEED_COL or hdr.k_pad != H or
            (hdr.r_slice % hi2_v6.TILE_H_V6) != 0 or (H % hi2_v6.TILE_W_V6) != 0)
        {
            return null;
        }
        const row_start: usize = @as(usize, self.sh.lm_block_lo) * hi2_v5.ROW_GROUP;
        const v_loc: usize = self.sh.vocab_local;
        if (v_loc == 0 or row_start + v_loc > hdr.r_slice) return null;

        const is_soa = (hdr.flags & hi2_v6.BLOB_FLAG_SOA) != 0;
        const has_cb3 = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_CB3) != 0 and hdr.cb3_words_off != 0;
        const has_blk_scale = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_BLK_SCALE) != 0 and hdr.blk_k > 0 and hdr.blk_scale_off != 0;
        if (is_soa and (hdr.uniform_cid < 0 or hdr.n_words == 0 or hdr.n_words > 64)) return null;

        const src_codes: [*]const u32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.codes_off))));
        const src_rs: [*]const f32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.row_scale_off))));
        const src_bs: ?[*]const u16 = if (has_blk_scale)
            @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.blk_scale_off))))
        else
            null;
        const n_blk_k: usize = if (has_blk_scale) H / hdr.blk_k else 0;
        const tile_off: ?[*]const u32 = if (!is_soa)
            @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.tile_off_off))))
        else
            null;
        const tile_cid: ?[*]const u8 = if (!is_soa)
            raw.ptr + @as(usize, @intCast(hdr.tile_cid_off))
        else
            null;

        var cb3_a: ?[8]i8 = null;
        var cb3_b: ?[8]i8 = null;
        if (has_cb3) {
            const cb_ptr: [*]const i8 = @ptrCast(raw.ptr + @as(usize, @intCast(hdr.cb3_words_off)));
            cb3_a = cb_ptr[0..8].*;
            cb3_b = cb_ptr[8..16].*;
        }

        const n_groups: usize = H >> 7;
        const n_kt: usize = H / hi2_v6.TILE_W_V6;
        const nw: usize = hdr.n_words;
        const is_plain8_soa = is_soa and (hdr.uniform_cid == hi2_v6.PLAIN8_CODE_ID);

        const w_q4 = try self.allocator.alloc(u8, v_loc * (H >> 1));
        defer self.allocator.free(w_q4);
        const w_scale = try self.allocator.alloc(u16, v_loc * n_groups);
        defer self.allocator.free(w_scale);

        const rt0: usize = row_start / hi2_v6.TILE_H_V6;
        const rt1: usize = (row_start + v_loc + hi2_v6.TILE_H_V6 - 1) / hi2_v6.TILE_H_V6;
        var tile_words: [64]u32 = undefined;
        var tile_i8: [hi2_v6.TILE_ELEMS_V6]i8 = undefined;
        var tile_group_i8: [hi2_v6.TILE_H_V6][128]i8 = undefined;
        var vals_f: [128]f32 = undefined;

        for (rt0..rt1) |rt| {
            const rt_code_base = rt * n_kt * nw;
            for (0..n_groups) |grp| {
                const kt_base = grp * 8;
                for (0..8) |tk| {
                    const kt = kt_base + tk;
                    if (is_plain8_soa) {
                        for (0..64) |t| {
                            const w = src_codes[rt_code_base + t * n_kt + kt];
                            const tr = t >> 2;
                            const tc0 = tk * 16 + (t & 3) * 4;
                            inline for (0..4) |b| {
                                const v_raw: i8 = @bitCast(@as(u8, @truncate(w >> (b * 8))));
                                tile_group_i8[tr][tc0 + b] = if (v_raw == -128) -127 else v_raw;
                            }
                        }
                    } else {
                        if (is_soa) {
                            for (0..nw) |wi| {
                                tile_words[wi] = src_codes[rt_code_base + wi * n_kt + kt];
                            }
                            try hi2_v6.decodeTileV6(
                                @intCast(hdr.uniform_cid),
                                tile_words[0..nw],
                                cb3_a,
                                cb3_b,
                                false,
                                &tile_i8,
                            );
                        } else {
                            const tid = rt * n_kt + kt;
                            const w0 = tile_off.?[tid];
                            const w1 = tile_off.?[tid + 1];
                            try hi2_v6.decodeTileV6(
                                tile_cid.?[tid],
                                src_codes[w0..w1],
                                cb3_a,
                                cb3_b,
                                false,
                                &tile_i8,
                            );
                        }
                        for (0..hi2_v6.TILE_H_V6) |tr| {
                            @memcpy(tile_group_i8[tr][tk * 16 ..][0..16], tile_i8[tr * 16 ..][0..16]);
                        }
                    }
                }

                for (0..hi2_v6.TILE_H_V6) |tr| {
                    const r_abs = rt * hi2_v6.TILE_H_V6 + tr;
                    if (r_abs < row_start or r_abs >= row_start + v_loc) continue;
                    const r_i = r_abs - row_start;
                    const rs = src_rs[r_abs];
                    const dst_q4_row = w_q4[r_i * (H >> 1) ..][0..(H >> 1)];
                    const dst_sc_row = w_scale[r_i * n_groups ..][0..n_groups];
                    if (src_bs) |bs| {
                        const bs_row = bs + r_abs * n_blk_k;
                        const blk_k: usize = hdr.blk_k;
                        for (0..128) |j| {
                            const bs_f: f32 = @floatCast(@as(f16, @bitCast(bs_row[(grp * 128 + j) / blk_k])));
                            vals_f[j] = @as(f32, @floatFromInt(tile_group_i8[tr][j])) * rs * bs_f;
                        }
                    } else {
                        for (0..128) |j| {
                            vals_f[j] = @as(f32, @floatFromInt(tile_group_i8[tr][j])) * rs;
                        }
                    }
                    quantizeQ4LmGroup(&vals_f, dst_q4_row[grp * 64 ..][0..64], &dst_sc_row[grp]);
                }
            }
        }

        return .{
            .w_q4 = try self.weights_arena.allocUpload(self.device, w_q4, 256),
            .w_scale = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(w_scale), 256),
            .vocab_local = @intCast(v_loc),
            .hidden_size = @intCast(H),
            .col_off = hdr.col_off,
            .rot_in = hdr.rot_in,
        };
    }

    fn buildQ4ShadowLmHeadV7(self: *Qwen4Weights) !?types.MtpQ4Weight {
        const H: usize = @intCast(self.mc.hidden_size);
        if (H == 0 or H > 4096 or (H & 127) != 0) return null;
        if (self.stream.?.getEntry("lm_head.hi2v7blob") == null) return null;
        const v = try self.readPackView("lm_head.hi2v7blob");
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        const view = hi2_v7.parseBlob(raw) catch return null;
        const hdr = view.hdr;
        if (hdr.num_slices != 1 or hdr.rot_out != 1 or hdr.k_out != 0 or
            (hdr.rot_in != 128 and hdr.rot_in != 0) or
            hdr.col_seed != hi2_v6.SEED_COL or hdr.k_pad != H or
            hdr.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID or
            (hdr.r_slice % hi2_v7.TILE_H_V7) != 0 or (H % hi2_v7.TILE_W_V7) != 0)
        {
            return null;
        }
        const row_start: usize = @as(usize, self.sh.lm_block_lo) * hi2_v5.ROW_GROUP;
        const v_loc: usize = self.sh.vocab_local;
        if (v_loc == 0 or row_start + v_loc > hdr.r_slice) return null;

        const qad_mult: ?[]f32 = if (self.stream.?.getEntry("lm_head.hi2v7_scale_mult") != null) blk: {
            const qm = try self.readPackView("lm_head.hi2v7_scale_mult");
            defer qm.deinit(self.allocator);
            if (qm.bytes.len != @as(usize, hdr.r_slice) * @sizeOf(f32)) return null;
            const buf = try self.allocator.alloc(f32, hdr.r_slice);
            @memcpy(std.mem.sliceAsBytes(buf), qm.bytes);
            break :blk buf;
        } else null;
        defer if (qad_mult) |qm| self.allocator.free(qm);

        var cb3_a: ?[8]i8 = null;
        var cb3_b: ?[8]i8 = null;
        if (view.cb3_words) |cb3| {
            const cb_bytes = std.mem.sliceAsBytes(&cb3);
            const cb_i8: []const i8 = @ptrCast(cb_bytes);
            cb3_a = cb_i8[0..8].*;
            cb3_b = cb_i8[8..16].*;
        }

        const is_soa = view.isSoa();
        const n_groups: usize = H >> 7;
        const n_rt: usize = hdr.r_slice / hi2_v7.TILE_H_V7;
        const n_kt: usize = H / hi2_v7.TILE_W_V7;
        const nw: usize = hdr.n_words;
        const micro_exp = view.microExp(0);
        const has_exp = micro_exp.blk_k > 0 and micro_exp.packed_u4.len > 0;
        const exp_row_bytes: usize = if (has_exp) (H / micro_exp.blk_k) / 2 else 0;

        const w_q4 = try self.allocator.alloc(u8, v_loc * (H >> 1));
        defer self.allocator.free(w_q4);
        const w_scale = try self.allocator.alloc(u16, v_loc * n_groups);
        defer self.allocator.free(w_scale);

        const rt0: usize = row_start / hi2_v7.TILE_H_V7;
        const rt1: usize = (row_start + v_loc + hi2_v7.TILE_H_V7 - 1) / hi2_v7.TILE_H_V7;
        var tile_words: [64]u32 = undefined;
        var tile_i8: [hi2_v7.TILE_ELEMS_V7]i8 = undefined;
        var tile_group_i8: [hi2_v7.TILE_H_V7][128]i8 = undefined;
        var vals_f: [128]f32 = undefined;

        for (rt0..rt1) |rt| {
            for (0..n_groups) |grp| {
                const kt_base = grp * 8;
                for (0..8) |tk| {
                    const kt = kt_base + tk;
                    if (is_soa) {
                        for (0..nw) |wi| {
                            tile_words[wi] = view.codes[hi2_v7.inputMajorSoaWordOffset(rt, kt, wi, n_rt, nw)];
                        }
                        try hi2_v7.decodeTileV7(hdr.uniform_cid, tile_words[0..nw], cb3_a, cb3_b, view.w4nl_lut, false, &tile_i8);
                    } else {
                        const tidx = hi2_v7.inputMajorTileIndex(rt, kt, n_rt, n_kt);
                        const w_off = tidx * nw;
                        try hi2_v7.decodeTileV7(hdr.uniform_cid, view.codes[w_off..][0..nw], cb3_a, cb3_b, view.w4nl_lut, false, &tile_i8);
                    }
                    for (0..hi2_v7.TILE_H_V7) |tr| {
                        @memcpy(tile_group_i8[tr][tk * 16 ..][0..16], tile_i8[tr * 16 ..][0..16]);
                    }
                }

                for (0..hi2_v7.TILE_H_V7) |tr| {
                    const r_abs = rt * hi2_v7.TILE_H_V7 + tr;
                    if (r_abs < row_start or r_abs >= row_start + v_loc) continue;
                    const r_i = r_abs - row_start;
                    const rs = view.row_scale[r_abs] * (if (qad_mult) |qm| qm[r_abs] else 1.0);
                    const dst_q4_row = w_q4[r_i * (H >> 1) ..][0..(H >> 1)];
                    const dst_sc_row = w_scale[r_i * n_groups ..][0..n_groups];
                    if (has_exp) {
                        const row_bytes = micro_exp.packed_u4[r_abs * exp_row_bytes ..][0..exp_row_bytes];
                        const blk_k: usize = micro_exp.blk_k;
                        for (0..128) |j| {
                            const delta = hi2_v7.MicroExpU4.unpack(row_bytes, (grp * 128 + j) / blk_k);
                            const eff_s = hi2_v7.MicroExpU4.effectiveScaleF32(rs, delta);
                            vals_f[j] = @as(f32, @floatFromInt(tile_group_i8[tr][j])) * eff_s;
                        }
                    } else {
                        for (0..128) |j| {
                            vals_f[j] = @as(f32, @floatFromInt(tile_group_i8[tr][j])) * rs;
                        }
                    }
                    quantizeQ4LmGroup(&vals_f, dst_q4_row[grp * 64 ..][0..64], &dst_sc_row[grp]);
                }
            }
        }

        return .{
            .w_q4 = try self.weights_arena.allocUpload(self.device, w_q4, 256),
            .w_scale = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(w_scale), 256),
            .vocab_local = @intCast(v_loc),
            .hidden_size = @intCast(H),
            .col_off = hdr.col_off,
            .rot_in = hdr.rot_in,
        };
    }

    fn buildQ4ShadowLmHead(self: *Qwen4Weights) !?types.MtpQ4Weight {
        if (self.mc.quant_format.isHi2V7()) return try self.buildQ4ShadowLmHeadV7();
        if (self.mc.quant_format.isHi2V6()) return try self.buildQ4ShadowLmHeadV6();
        if (self.mc.quant_format != .hi2_v5_0) return null;
        const H: usize = @intCast(self.mc.hidden_size);
        if (H == 0 or H > 4096 or (H & 127) != 0) return null;
        const v = try self.readPackView("lm_head.hi2v5blob");
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        if (raw.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) + @sizeOf(hi2_v5.Hi2V5BlobRecord)) return null;
        const hdr: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(raw.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or hdr.num_experts != 1) return null;
        const rec: *const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(raw.ptr + @sizeOf(hi2_v5.Hi2V5BlobHeader)));
        if (rec.rot_out != 1 or rec.inv_col_scale_off != 0 or (rec.rot_in != 128 and rec.rot_in != 0) or rec.k_cols != H) {
            return null;
        }
        const row_start: usize = @as(usize, self.sh.lm_block_lo) * hi2_v5.ROW_GROUP;
        const v_loc: usize = self.sh.vocab_local;
        if (v_loc == 0 or row_start + v_loc > rec.r_total) return null;

        var cb2: [4]i8 = undefined;
        for (0..4) |i| cb2[i] = @bitCast(@as(u8, @intCast((rec.cb2_i8 >> @intCast(i * 8)) & 0xFF)));
        var cb3: [8]i8 = undefined;
        for (0..4) |m| {
            cb3[4 + m] = @bitCast(@as(u8, @intCast((rec.cb3_i8_pos >> @intCast(m * 8)) & 0xFF)));
            cb3[3 - m] = @bitCast(@as(u8, @intCast((rec.cb3_i8_neg >> @intCast(m * 8)) & 0xFF)));
        }
        var cb4: [16]i8 = undefined;
        for (0..4) |wi| {
            for (0..4) |bi| {
                cb4[wi * 4 + bi] = @bitCast(@as(u8, @intCast((rec.cb4_i8[wi] >> @intCast(bi * 8)) & 0xFF)));
            }
        }

        const src_bo: [*]const u32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(rec.block_off_off))));
        const src_bnb = raw.ptr + @as(usize, @intCast(rec.block_nbits_off));
        const src_codes: [*]const u32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(rec.codes_off))));
        const src_rs: [*]const f32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(rec.row_scale_off))));

        const n_groups: usize = H >> 7;
        const w_q4 = try self.allocator.alloc(u8, v_loc * (H >> 1));
        defer self.allocator.free(w_q4);
        const w_scale = try self.allocator.alloc(u16, v_loc * n_groups);
        defer self.allocator.free(w_scale);
        const row_words = try self.allocator.alloc(u32, H);
        defer self.allocator.free(row_words);
        const row_codes = try self.allocator.alloc(u8, H);
        defer self.allocator.free(row_codes);

        for (0..v_loc) |r_i| {
            const r_abs = row_start + r_i;
            const g = r_abs / hi2_v5.ROW_GROUP;
            const lr = r_abs % hi2_v5.ROW_GROUP;
            const nb = src_bnb[g];
            const wr = try hi2_v5.rowWordsV5(@intCast(H), nb);
            const blk_base = src_bo[g];
            for (0..wr) |wi| {
                row_words[wi] = src_codes[blk_base + wi * hi2_v5.ROW_GROUP + lr];
            }
            try hi2_v5.unpackCodesV5(row_words[0..wr], nb, row_codes);
            const rs = src_rs[r_abs];
            const dst_q4_row = w_q4[r_i * (H >> 1) ..][0..(H >> 1)];
            const dst_sc_row = w_scale[r_i * n_groups ..][0..n_groups];

            for (0..n_groups) |grp| {
                const c0 = grp * 128;
                var vals_f: [128]f32 = undefined;
                for (0..128) |j| {
                    const code = row_codes[c0 + j];
                    const w_i8: i8 = switch (nb) {
                        2 => cb2[code],
                        3 => cb3[code],
                        4 => cb4[code],
                        8 => @bitCast(code),
                        else => return error.UnsupportedNbits,
                    };
                    vals_f[j] = @as(f32, @floatFromInt(w_i8)) * rs;
                }
                quantizeQ4LmGroup(&vals_f, dst_q4_row[grp * 64 ..][0..64], &dst_sc_row[grp]);
            }
        }
        return .{
            .w_q4 = try self.weights_arena.allocUpload(self.device, w_q4, 256),
            .w_scale = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(w_scale), 256),
            .vocab_local = @intCast(v_loc),
            .hidden_size = @intCast(H),
            .col_off = rec.col_off,
            .rot_in = rec.rot_in,
        };
    }

    fn uploadMtpTensor(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        expected_elems: usize,
    ) !arena_mod.VramSlice {
        if (src_opt == null) {
            const ent = self.stream.?.getEntry(pack_name) orelse return error.MissingPackEntry;
            if (ent.byte_len != expected_elems * 2) return error.ShapeMismatch;
            return try self.uploadEntry(pack_name);
        }
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, 1, expected_elems, 0, 1, 0, expected_elems);
        defer sliced.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced.vals), 128);
    }

    fn uploadMtpTensorRowSlice(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        total_rows: usize,
        cols: usize,
        row_off: usize,
        row_cnt: usize,
    ) !arena_mod.VramSlice {
        if (row_off == 0 and row_cnt == total_rows) {
            return try self.uploadMtpTensor(src_opt, hf_name, pack_name, total_rows * cols);
        }
        if (src_opt == null) {
            const ent = self.stream.?.getEntry(pack_name) orelse return error.MissingPackEntry;
            if (ent.byte_len != total_rows * cols * 2) return error.ShapeMismatch;
            return try self.uploadEntryByteRange(pack_name, row_off * cols * 2, row_cnt * cols * 2);
        }
        const sliced_vals = try self.sliceMtpTensor(src_opt, hf_name, pack_name, total_rows, cols, row_off, row_cnt, 0, cols);
        defer sliced_vals.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced_vals.vals), 128);
    }

    fn uploadMtpTensorColSlice(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        rows: usize,
        total_cols: usize,
        col_off: usize,
        col_cnt: usize,
    ) !arena_mod.VramSlice {
        if (col_off == 0 and col_cnt == total_cols) {
            return try self.uploadMtpTensor(src_opt, hf_name, pack_name, rows * total_cols);
        }
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, rows, total_cols, 0, rows, col_off, col_cnt);
        defer sliced.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced.vals), 128);
    }

    fn uploadMtpExpertsW13(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        inter: usize,
        H: usize,
        part_off: usize,
        inter_local: usize,
    ) !arena_mod.VramSlice {
        if (part_off == 0 and inter_local == inter) {
            return try self.uploadMtpTensor(src_opt, "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.L0.moe.w13", n_exp * 2 * inter * H);
        }
        const sliced = try self.sliceMtpExpertsW13(src_opt, n_exp, inter, H, part_off, inter_local);
        defer sliced.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced.vals), 128);
    }

    fn uploadMtpExpertsW2(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        H: usize,
        inter: usize,
        k_lo: usize,
        inter_local: usize,
    ) !arena_mod.VramSlice {
        if (k_lo == 0 and inter_local == inter) {
            return try self.uploadMtpTensor(src_opt, "mtp.layers.0.mlp.experts.down_proj", "mtp.L0.moe.w2", n_exp * H * inter);
        }
        const sliced = try self.sliceMtpExpertsW2(src_opt, n_exp, H, inter, k_lo, inter_local);
        defer sliced.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced.vals), 128);
    }

    fn uploadEntryByteRange(self: *Qwen4Weights, name: []const u8, byte_off: usize, byte_len: usize) !arena_mod.VramSlice {
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        if (byte_off + byte_len > v.bytes.len) return error.ShapeMismatch;
        return try self.uploadSlice(v.bytes[byte_off..][0..byte_len], 128);
    }

    fn uploadHcProjectionWithI8(
        self: *Qwen4Weights,
        kind: enum { down, up },
        name: []const u8,
        want_i8: bool,
    ) !struct { f16_slice: arena_mod.VramSlice, i8_slice: arena_mod.VramSlice, sc_slice: arena_mod.VramSlice } {
        const HC: usize = @intCast(self.mc.hc_count);
        const H: usize = @intCast(self.mc.hidden_size);
        const R_hc: usize = @intCast(self.mc.hc_lowrank);
        const HCH: usize = HC * H;
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        var owned: ?[]u8 = null;
        defer {
            if (owned) |buf| self.allocator.free(buf);
        }
        var f16_bytes: []const u8 = undefined;
        var n_rows: usize = undefined;
        var k_cols: usize = undefined;
        switch (kind) {
            .down => {
                const R_loc: usize = if (self.sh.hc_sharded) @intCast(self.sh.hc_r_local) else @intCast(self.mc.hc_lowrank);
                const row_bytes: usize = HCH * 2;
                const byte_off: usize = if (self.sh.hc_sharded) @as(usize, self.sh.hc_r_off) * row_bytes else 0;
                const byte_len: usize = R_loc * row_bytes;
                if (byte_off + byte_len > raw.len) return error.ShapeMismatch;
                f16_bytes = raw[byte_off..][0..byte_len];
                n_rows = R_loc;
                k_cols = HCH;
            },
            .up => {
                if (raw.len != HC * H * R_hc * 2) return error.ShapeMismatch;
                if (!self.sh.hc_sharded) {
                    f16_bytes = raw;
                    n_rows = HC * H;
                    k_cols = R_hc;
                } else {
                    const H_loc: usize = @intCast(self.sh.hc_h_local);
                    const chunk_bytes: usize = H_loc * R_hc * 2;
                    const src_chan_bytes: usize = H * R_hc * 2;
                    const off_bytes: usize = @as(usize, self.sh.hc_h_off) * R_hc * 2;
                    const dst = try self.allocator.alloc(u8, HC * chunk_bytes);
                    owned = dst;
                    for (0..HC) |c| {
                        @memcpy(dst[c * chunk_bytes ..][0..chunk_bytes], raw[c * src_chan_bytes + off_bytes ..][0..chunk_bytes]);
                    }
                    f16_bytes = dst;
                    n_rows = HC * H_loc;
                    k_cols = R_hc;
                }
            },
        }
        const empty = arena_mod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
        const f16_sl = try self.uploadSlice(f16_bytes, 128);
        if (!want_i8) return .{ .f16_slice = f16_sl, .i8_slice = empty, .sc_slice = empty };
        const q = try quantizeF16RowsToI8(self.allocator, f16_bytes, n_rows, k_cols);
        defer self.allocator.free(q.i8_buf);
        defer self.allocator.free(q.sc_buf);
        const i8_sl = try self.uploadSlice(q.i8_buf, 128);
        const sc_sl = try self.uploadSlice(std.mem.sliceAsBytes(q.sc_buf), 128);
        return .{ .f16_slice = f16_sl, .i8_slice = i8_sl, .sc_slice = sc_sl };
    }

    fn quantizeF16RowsToI8(
        allocator: std.mem.Allocator,
        f16_bytes: []const u8,
        n_rows: usize,
        k_cols: usize,
    ) !struct { i8_buf: []u8, sc_buf: []f32 } {
        const i8_buf = try allocator.alloc(u8, n_rows * k_cols);
        errdefer allocator.free(i8_buf);
        const sc_buf = try allocator.alloc(f32, n_rows);
        errdefer allocator.free(sc_buf);
        for (0..n_rows) |r| {
            const src_off = r * k_cols * 2;
            const dst_off = r * k_cols;
            var amax: f32 = 0.0;
            for (0..k_cols) |k| {
                const bits = std.mem.readInt(u16, f16_bytes[src_off + k * 2 ..][0..2], .little);
                const fv: f32 = @floatCast(@as(f16, @bitCast(bits)));
                amax = @max(amax, @abs(fv));
            }
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            sc_buf[r] = amax * (1.0 / 127.0);
            for (0..k_cols) |k| {
                const bits = std.mem.readInt(u16, f16_bytes[src_off + k * 2 ..][0..2], .little);
                const fv: f32 = @floatCast(@as(f16, @bitCast(bits)));
                const qf = std.math.clamp(@round(fv * inv), -127.0, 127.0);
                const qi: i8 = @intFromFloat(qf);
                i8_buf[dst_off + k] = @bitCast(qi);
            }
        }
        return .{ .i8_buf = i8_buf, .sc_buf = sc_buf };
    }

    fn uploadGdnConv1dShard(self: *Qwen4Weights, name: []const u8, kernel_size: u32) !arena_mod.VramSlice {
        if (self.tp_world == 1) return self.uploadEntry(name);
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        const bytes = v.bytes;
        const row_bytes: usize = @as(usize, kernel_size) * 2;
        const sh = self.sh;
        const total_rows: usize = sh.c_gdn_local;
        const dst = try self.allocator.alloc(u8, total_rows * row_bytes);
        defer self.allocator.free(dst);

        const q_off = @as(usize, sh.gdn_q_row_off) * row_bytes;
        const k_off = @as(usize, sh.gdn_k_row_off) * row_bytes;
        const v_off = @as(usize, sh.gdn_v_row_off) * row_bytes;
        const q_len = @as(usize, sh.k_dim_local) * row_bytes;
        const v_len = @as(usize, sh.v_dim_local) * row_bytes;
        if (q_off + q_len > bytes.len or k_off + q_len > bytes.len or v_off + v_len > bytes.len) {
            return error.ShapeMismatch;
        }
        @memcpy(dst[0..q_len], bytes[q_off..][0..q_len]);
        @memcpy(dst[q_len..][0..q_len], bytes[k_off..][0..q_len]);
        @memcpy(dst[2 * q_len ..][0..v_len], bytes[v_off..][0..v_len]);
        return try self.uploadSlice(dst, 128);
    }

    fn v5MirrorFromV6Desc(d6: abi.Hix2Hi2V6Desc) abi.Hix2Hi2V5Desc {
        var d5 = std.mem.zeroes(abi.Hix2Hi2V5Desc);
        d5.row_scale_va = d6.row_scale_va;
        d5.r_total = d6.r_total;
        d5.k_cols = d6.k_cols;
        d5.rot_in = d6.rot_in;
        d5.rot_out = d6.rot_out;
        d5.col_off = d6.col_off;
        d5.row_off = d6.row_off;
        return d5;
    }

    fn v5MirrorFromV7Desc(d7: abi.Hix2Hi2V7Desc) abi.Hix2Hi2V5Desc {
        var d5 = std.mem.zeroes(abi.Hix2Hi2V5Desc);
        d5.row_scale_va = d7.row_scale_va;
        d5.r_total = d7.r_total;
        d5.k_cols = d7.k_cols;
        d5.rot_in = d7.rot_in;
        d5.rot_out = d7.rot_out;
        return d5;
    }

    fn v5MirrorFromGgmlDesc(dg: abi.Hix2GgmlDesc) abi.Hix2Hi2V5Desc {
        var d5 = std.mem.zeroes(abi.Hix2Hi2V5Desc);
        d5.r_total = dg.r_total;
        d5.k_cols = dg.k_cols;
        d5.rot_in = 1;
        d5.rot_out = 1;
        return d5;
    }

    fn copyGgmlKShardPlane(
        allocator: std.mem.Allocator,
        src: []const u8,
        rg_cnt: usize,
        n_kb_src: usize,
        kb_off: usize,
        n_kb_dst: usize,
        per_kb_bytes: usize,
    ) ![]u8 {
        if (per_kb_bytes == 0) return &.{};
        const out = try allocator.alloc(u8, rg_cnt * n_kb_dst * per_kb_bytes);
        const src_rg_stride = n_kb_src * per_kb_bytes;
        const dst_rg_stride = n_kb_dst * per_kb_bytes;
        for (0..rg_cnt) |rg| {
            const s_off = rg * src_rg_stride + kb_off * per_kb_bytes;
            const d_off = rg * dst_rg_stride;
            @memcpy(out[d_off..][0..dst_rg_stride], src[s_off..][0..dst_rg_stride]);
        }
        return out;
    }

    const GgmlRgRange = struct { rg_lo: usize, rg_cnt: usize };

    fn copyGgmlRowRangesPlane(
        allocator: std.mem.Allocator,
        src: []const u8,
        rg_ranges: []const GgmlRgRange,
        total_rg: usize,
        per_rg_bytes: usize,
    ) ![]u8 {
        if (per_rg_bytes == 0) return &.{};
        const out = try allocator.alloc(u8, total_rg * per_rg_bytes);
        var cursor: usize = 0;
        for (rg_ranges) |rr| {
            const n_bytes = rr.rg_cnt * per_rg_bytes;
            @memcpy(out[cursor..][0..n_bytes], src[rr.rg_lo * per_rg_bytes ..][0..n_bytes]);
            cursor += n_bytes;
        }
        return out;
    }

    fn ggmlKindFromU32(v: u32) !ggml_quant.GgmlKind {
        return switch (v) {
            abi.HIX2_GGML_KIND_IQ4_NL => .iq4_nl,
            abi.HIX2_GGML_KIND_IQ4_XS => .iq4_xs,
            abi.HIX2_GGML_KIND_Q4_K => .q4_k,
            abi.HIX2_GGML_KIND_Q5_K => .q5_k,
            abi.HIX2_GGML_KIND_Q6_K => .q6_k,
            abi.HIX2_GGML_KIND_Q8_0 => .q8_0,
            else => error.UnsupportedGgmlType,
        };
    }

    fn sliceGgmlBlob(allocator: std.mem.Allocator, raw: []const u8, shard: QuantBlobShard) ![]u8 {
        const n_slices = try ggml_quant.parseGgmlBlobNumDescs(raw);
        const src_descs = try allocator.alloc(abi.Hix2GgmlDesc, n_slices);
        defer allocator.free(src_descs);
        _ = try ggml_quant.fillGgmlDescsFromBlob(raw, 0, src_descs);

        const out_count: usize = switch (shard) {
            .expert_shard => |es| blk: {
                if ((n_slices % es.ep_world) != 0) return error.InvalidTpWorld;
                break :blk n_slices / es.ep_world;
            },
            else => n_slices,
        };
        const out_slices = try allocator.alloc(ggml_quant.RepackedGgmlSlice, out_count);
        var n_built: usize = 0;
        defer {
            for (0..n_built) |i| out_slices[i].deinit(allocator);
            allocator.free(out_slices);
        }

        for (0..out_count) |oi| {
            const si: usize = switch (shard) {
                .expert_shard => |es| es.ep_rank + oi * es.ep_world,
                else => oi,
            };
            const sd = src_descs[si];
            const kind = try ggmlKindFromU32(sd.kind);
            const bk = kind.blkElems();
            if ((sd.r_total % ggml_quant.ROW_GROUP) != 0 or sd.k_cols == 0 or (sd.k_cols % bk) != 0) {
                return error.CorruptGgmlBlob;
            }
            const rg_src: usize = @intCast(sd.r_total / ggml_quant.ROW_GROUP);
            const n_kb: usize = @intCast(sd.k_cols / bk);
            const qs_per_kb: usize = kind.qsWordsPerBlk() * 64 * 4;
            const d_per_kb: usize = 64 * kind.dWordBytes();
            const sc_per_kb: usize = kind.scalesWordsPerBlk() * 64 * 4;
            const aux_per_kb: usize = kind.auxWordsPerBlk() * 64 * 4;

            const qs_rg_bytes = n_kb * qs_per_kb;
            const d_rg_bytes = n_kb * d_per_kb;
            const sc_rg_bytes = n_kb * sc_per_kb;
            const aux_rg_bytes = n_kb * aux_per_kb;

            const src_qs = raw[@intCast(sd.qs_va)..][0 .. rg_src * qs_rg_bytes];
            const src_d = raw[@intCast(sd.d_va)..][0 .. rg_src * d_rg_bytes];
            const src_sc: []const u8 = if (sc_rg_bytes > 0) raw[@intCast(sd.scales_va)..][0 .. rg_src * sc_rg_bytes] else &.{};
            const src_aux: []const u8 = if (aux_rg_bytes > 0) raw[@intCast(sd.aux_va)..][0 .. rg_src * aux_rg_bytes] else &.{};

            switch (shard) {
                .k_shard => |s| {
                    if (s.k_slice == 0 or (s.k_lo % bk) != 0 or (s.k_slice % bk) != 0) return error.UnalignedKCols;
                    if (s.k_lo + s.k_slice > sd.k_cols) return error.SliceOutOfBounds;
                    const kb_off: usize = @intCast(s.k_lo / bk);
                    const n_kb_out: usize = @intCast(s.k_slice / bk);
                    const qs_out = try copyGgmlKShardPlane(allocator, src_qs, rg_src, n_kb, kb_off, n_kb_out, qs_per_kb);
                    errdefer if (qs_out.len > 0) allocator.free(qs_out);
                    const d_out = try copyGgmlKShardPlane(allocator, src_d, rg_src, n_kb, kb_off, n_kb_out, d_per_kb);
                    errdefer if (d_out.len > 0) allocator.free(d_out);
                    const sc_out = try copyGgmlKShardPlane(allocator, src_sc, rg_src, n_kb, kb_off, n_kb_out, sc_per_kb);
                    errdefer if (sc_out.len > 0) allocator.free(sc_out);
                    const aux_out = try copyGgmlKShardPlane(allocator, src_aux, rg_src, n_kb, kb_off, n_kb_out, aux_per_kb);
                    out_slices[oi] = .{
                        .qs_bytes = qs_out,
                        .d_bytes = d_out,
                        .scales_bytes = sc_out,
                        .aux_bytes = aux_out,
                        .r_logical = sd.r_total,
                        .r_total = sd.r_total,
                        .k_cols = s.k_slice,
                        .kind = kind,
                        .flags = sd.flags,
                    };
                },
                .full, .row_shard, .row_ranges, .split_half_row_shard, .expert_shard => {
                    var rg_buf: [8]GgmlRgRange = undefined;
                    var n_rg_ranges: usize = 0;
                    var r_logical_out: u32 = sd.r_total;
                    switch (shard) {
                        .full, .expert_shard => {
                            rg_buf[0] = .{ .rg_lo = 0, .rg_cnt = rg_src };
                            n_rg_ranges = 1;
                        },
                        .row_shard => |s| {
                            if ((s.row_lo % ggml_quant.ROW_GROUP) != 0) return error.InvalidRowSlice;
                            const r_aligned = std.mem.alignForward(u32, s.row_count, ggml_quant.ROW_GROUP);
                            if (s.row_lo + s.row_count > sd.r_total or (s.row_lo + r_aligned) > sd.r_total) {
                                return error.SliceOutOfBounds;
                            }
                            rg_buf[0] = .{ .rg_lo = s.row_lo / ggml_quant.ROW_GROUP, .rg_cnt = r_aligned / ggml_quant.ROW_GROUP };
                            n_rg_ranges = 1;
                            r_logical_out = s.row_count;
                        },
                        .row_ranges => |ranges| {
                            if (ranges.len > rg_buf.len) return error.InvalidRowSlice;
                            var sum_r: u32 = 0;
                            for (ranges, 0..) |rg, idx| {
                                if ((rg.row_start % ggml_quant.ROW_GROUP) != 0 or (rg.row_count % ggml_quant.ROW_GROUP) != 0) {
                                    return error.InvalidRowSlice;
                                }
                                if (rg.row_start + rg.row_count > sd.r_total) return error.SliceOutOfBounds;
                                rg_buf[idx] = .{ .rg_lo = rg.row_start / ggml_quant.ROW_GROUP, .rg_cnt = rg.row_count / ggml_quant.ROW_GROUP };
                                sum_r += rg.row_count;
                            }
                            n_rg_ranges = ranges.len;
                            r_logical_out = sum_r;
                        },
                        .split_half_row_shard => |s| {
                            if ((s.half_rows % ggml_quant.ROW_GROUP) != 0 or
                                (s.part_off % ggml_quant.ROW_GROUP) != 0 or
                                (s.part_len % ggml_quant.ROW_GROUP) != 0)
                            {
                                return error.InvalidRowSlice;
                            }
                            if (2 * s.half_rows > sd.r_total or s.part_off + s.part_len > s.half_rows) {
                                return error.SliceOutOfBounds;
                            }
                            rg_buf[0] = .{ .rg_lo = s.part_off / ggml_quant.ROW_GROUP, .rg_cnt = s.part_len / ggml_quant.ROW_GROUP };
                            rg_buf[1] = .{ .rg_lo = (s.half_rows + s.part_off) / ggml_quant.ROW_GROUP, .rg_cnt = s.part_len / ggml_quant.ROW_GROUP };
                            n_rg_ranges = 2;
                            r_logical_out = 2 * s.part_len;
                        },
                        .k_shard => unreachable,
                    }
                    var total_rg: usize = 0;
                    for (rg_buf[0..n_rg_ranges]) |rr| total_rg += rr.rg_cnt;
                    const qs_out = try copyGgmlRowRangesPlane(allocator, src_qs, rg_buf[0..n_rg_ranges], total_rg, qs_rg_bytes);
                    errdefer if (qs_out.len > 0) allocator.free(qs_out);
                    const d_out = try copyGgmlRowRangesPlane(allocator, src_d, rg_buf[0..n_rg_ranges], total_rg, d_rg_bytes);
                    errdefer if (d_out.len > 0) allocator.free(d_out);
                    const sc_out = try copyGgmlRowRangesPlane(allocator, src_sc, rg_buf[0..n_rg_ranges], total_rg, sc_rg_bytes);
                    errdefer if (sc_out.len > 0) allocator.free(sc_out);
                    const aux_out = try copyGgmlRowRangesPlane(allocator, src_aux, rg_buf[0..n_rg_ranges], total_rg, aux_rg_bytes);
                    out_slices[oi] = .{
                        .qs_bytes = qs_out,
                        .d_bytes = d_out,
                        .scales_bytes = sc_out,
                        .aux_bytes = aux_out,
                        .r_logical = r_logical_out,
                        .r_total = @intCast(total_rg * ggml_quant.ROW_GROUP),
                        .k_cols = sd.k_cols,
                        .kind = kind,
                        .flags = sd.flags,
                    };
                },
            }
            n_built += 1;
        }
        return ggml_quant.buildGgmlBlob(allocator, out_slices);
    }

    fn fillV5OrV6BlobDescs(self: *Qwen4Weights, blob_bytes: []const u8, upload_blob: bool) !types.V5WeightHandle {
        if (blob_bytes.len >= ggml_quant.GGML_BLOB_MAGIC.len and
            std.mem.eql(u8, blob_bytes[0..ggml_quant.GGML_BLOB_MAGIC.len], &ggml_quant.GGML_BLOB_MAGIC))
        {
            const n_slices = try ggml_quant.parseGgmlBlobNumDescs(blob_bytes);
            const blob_slice: arena_mod.VramSlice = if (upload_blob)
                try self.uploadSlice(blob_bytes, 256)
            else
                .{ .va = 0, .offset = 0, .size = 0 };
            const descs_host = try self.allocator.alloc(abi.Hix2GgmlDesc, n_slices);
            defer self.allocator.free(descs_host);
            _ = try ggml_quant.fillGgmlDescsFromBlob(blob_bytes, blob_slice.va, descs_host);
            const d0 = descs_host[0];
            const kind = try ggmlKindFromU32(d0.kind);
            for (descs_host[1..]) |dj| {
                if (dj.kind != d0.kind) return error.MixedGgmlBlobKinds;
            }
            const descs_slice = try self.uploadSlice(std.mem.sliceAsBytes(descs_host), 256);
            return .{
                .version = .ggml,
                .blob = blob_slice,
                .descs = descs_slice,
                .desc0 = v5MirrorFromGgmlDesc(d0),
                .ggml_desc0 = d0,
                .ggml_kind = kind,
                .num_slices = n_slices,
                .needs_pair_quant = false,
            };
        }
        if (blob_bytes.len >= @sizeOf(hi2_v7.Hi2V7BlobHeader) and
            std.mem.eql(u8, blob_bytes[0..8], &hi2_v7.HI2_V7_BLOB_MAGIC))
        {
            const view = try hi2_v7.parseBlob(blob_bytes);
            const mat = try hi2_v7_loader.uploadHi2V7Blob(
                self.device,
                &self.weights_arena,
                blob_bytes,
                .{},
                view.hdr.r_slice,
                view.hdr.k_pad,
            );
            const d7 = abi.Hix2Hi2V7Desc{
                .codes_va = mat.codes_va,
                .row_scale_va = mat.row_scale_va,
                .qad_scale_mult_va = mat.qad_scale_mult_va,
                .exp_u4_va = mat.exp_u4_va,
                .out_idx_va = mat.out_idx_va,
                .out_w_va = mat.out_w_va,
                .out_scale_va = mat.out_scale_va,
                .draft_scale_va = mat.draft_scale_va,
                .draft_zp_va = mat.draft_zp_va,
                .w4nl_lut_words = mat.w4nl_lut_words,
                .r_total = mat.rows,
                .k_cols = mat.cols,
                .n_words = mat.n_words,
                .flags = mat.flags,
                .blk_k = mat.blk_k,
                .rot_in = mat.rot_in,
                .rot_out = mat.rot_out,
                .k_out = mat.k_out,
                .uniform_cid = mat.uniform_cid,
                .tile_order = 0,
                .col_seed = mat.col_seed,
                .row_seed = mat.row_seed,
                ._pad0 = 0,
            };
            var d5 = v5MirrorFromV7Desc(d7);
            d5.inv_col_scale_va = mat.inv_col_scale_va;
            d5.col_off = mat.col_off;
            d5.row_off = mat.row_off;
            return .{
                .version = .v7,
                .blob = .{ .va = mat.codes_va, .offset = 0, .size = blob_bytes.len },
                .descs = .{ .va = mat.desc_va, .offset = 0, .size = @sizeOf(abi.Hix2Hi2V7Desc) },
                .desc0 = d5,
                .v7_desc0 = d7,
                .v7_mat0 = mat,
                .num_slices = 1,
                .needs_pair_quant = false,
            };
        }
        if (blob_bytes.len >= @sizeOf(hi2_v6.Hi2V6BlobHeader) and
            std.mem.eql(u8, blob_bytes[0..8], &hi2_v6.HI2_V6_BLOB_MAGIC))
        {
            const hdr = try hi2_v6.parseBlobHeader(blob_bytes);
            if (hdr.num_slices == 0) return error.InvalidBlobMagic;
            const n_slices: usize = hdr.num_slices;
            const blob_slice: arena_mod.VramSlice = if (upload_blob)
                try self.uploadSlice(blob_bytes, 128)
            else
                .{ .va = 0, .offset = 0, .size = 0 };
            const descs_host = try self.allocator.alloc(abi.Hix2Hi2V6Desc, n_slices);
            defer self.allocator.free(descs_host);
            try hi2_blob.fillV6DescsFromBlob(blob_bytes, blob_slice.va, descs_host);
            const descs_slice = try self.uploadSlice(std.mem.sliceAsBytes(descs_host), 128);
            const d6 = descs_host[0];
            return .{
                .version = .v6,
                .blob = blob_slice,
                .descs = descs_slice,
                .desc0 = v5MirrorFromV6Desc(d6),
                .v6_desc0 = d6,
                .num_slices = hdr.num_slices,
                .needs_pair_quant = false,
            };
        }
        if (blob_bytes.len < @sizeOf(hi2_v5.Hi2V5BlobHeader)) return error.InvalidBlob;
        const hdr: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or hdr.num_experts == 0) {
            return error.InvalidBlobMagic;
        }
        const n_slices: usize = hdr.num_experts;
        const blob_slice: arena_mod.VramSlice = if (upload_blob)
            try self.uploadSlice(blob_bytes, 128)
        else
            .{ .va = 0, .offset = 0, .size = 0 };
        const descs_host = try self.allocator.alloc(abi.Hix2Hi2V5Desc, n_slices);
        defer self.allocator.free(descs_host);
        try hi2_v5.fillV5DescsFromBlob(blob_bytes, blob_slice.va, descs_host);
        const descs_slice = try self.uploadSlice(std.mem.sliceAsBytes(descs_host), 128);
        const d0 = descs_host[0];
        var needs_pair = (n_slices > 1 and d0.inv_col_scale_va != 0);
        if (!needs_pair and n_slices > 1) {
            for (descs_host[1..]) |dj| {
                if (dj.inv_col_scale_va != 0 or dj.rot_in != d0.rot_in or dj.col_off != d0.col_off) {
                    needs_pair = true;
                    break;
                }
            }
        }
        return .{
            .version = .v5,
            .blob = blob_slice,
            .descs = descs_slice,
            .desc0 = d0,
            .num_slices = hdr.num_experts,
            .needs_pair_quant = needs_pair,
        };
    }

    fn sliceQuantBlob(self: *Qwen4Weights, name: []const u8, shard: QuantBlobShard) !types.V5WeightHandle {
        switch (shard) {
            .full => {
                const v = try self.readPackView(name);
                defer v.deinit(self.allocator);
                return self.fillV5OrV6BlobDescs(v.bytes, true);
            },
            .row_shard, .row_ranges, .k_shard, .split_half_row_shard => {
                if (self.tp_world == 1) return self.sliceQuantBlob(name, .full);
            },
            .expert_shard => |es| {
                if (es.ep_world <= 1) return self.sliceQuantBlob(name, .full);
            },
        }
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        const ts0 = util.nowNs();
        if (std.mem.endsWith(u8, name, ".hi2v7blob")) {
            const sliced: []align(64) u8 = switch (shard) {
                .full => unreachable,
                .row_shard => |s| try hi2_v7.sliceHi2V7BlobRowSharded(self.allocator, raw, s.row_lo, s.row_count),
                .row_ranges => |ranges| blk_rr: {
                    var v7_ranges: [8]hi2_v7.RowRange = undefined;
                    if (ranges.len > v7_ranges.len) return error.InvalidRowSlice;
                    for (ranges, 0..) |rg, idx| {
                        v7_ranges[idx] = .{
                            .row_start = rg.row_start,
                            .row_count = rg.row_count,
                        };
                    }
                    break :blk_rr try hi2_v7.sliceHi2V7BlobRowRanges(self.allocator, raw, v7_ranges[0..ranges.len]);
                },
                .k_shard => |s| try hi2_v7.sliceHi2V7BlobKShard(self.allocator, raw, s.k_lo, s.k_slice),
                .split_half_row_shard => |s| try hi2_v7.sliceHi2V7BlobSplitHalfRowSharded(self.allocator, raw, s.half_rows, s.part_off, s.part_len),
                .expert_shard => |s| try hi2_v7.sliceHi2V7BlobExpertShard(self.allocator, raw, s.ep_world, s.ep_rank),
            };
            if (self.active_slice_ns) |acc| acc.* += elapsedNsSince(ts0);
            defer self.allocator.free(sliced);
            return self.fillV5OrV6BlobDescs(sliced, true);
        }
        if (self.mc.quant_format.isGgml()) {
            const sliced = try sliceGgmlBlob(self.allocator, raw, shard);
            if (self.active_slice_ns) |acc| acc.* += elapsedNsSince(ts0);
            defer self.allocator.free(sliced);
            return self.fillV5OrV6BlobDescs(sliced, true);
        }
        if (self.mc.quant_format.isHi2V6()) {
            const sliced: []align(64) u8 = switch (shard) {
                .full => unreachable,
                .row_shard => |s| try hi2_v6.sliceHi2V6BlobRowSharded(self.allocator, raw, s.row_lo, s.row_count),
                .row_ranges => |ranges| try hi2_v6.sliceHi2V6BlobRowRanges(self.allocator, raw, ranges),
                .k_shard => |s| try hi2_v6.sliceHi2V6BlobKShard(self.allocator, raw, s.k_lo, s.k_slice),
                .split_half_row_shard => |s| try hi2_v6.sliceHi2V6BlobSplitHalfRowSharded(self.allocator, raw, s.half_rows, s.part_off, s.part_len),
                .expert_shard => |s| try hi2_v6.sliceHi2V6BlobExpertShard(self.allocator, raw, s.ep_world, s.ep_rank),
            };
            if (self.active_slice_ns) |acc| acc.* += elapsedNsSince(ts0);
            defer self.allocator.free(sliced);
            return self.fillV5OrV6BlobDescs(sliced, true);
        }
        const sliced: []u8 = switch (shard) {
            .full => unreachable,
            .row_shard => |s| blk: {
                const b_lo = s.row_lo / hi2_v5.ROW_GROUP;
                const b_hi = (s.row_lo + s.row_count) / hi2_v5.ROW_GROUP;
                break :blk try hi2_v5.sliceRowShardedV5Blob(self.allocator, raw, b_lo, b_hi, s.row_count);
            },
            .row_ranges => |ranges| blk: {
                var v5_ranges: [8]hi2_v5.RowBlockRange = undefined;
                if (ranges.len > v5_ranges.len) return error.InvalidRowSlice;
                for (ranges, 0..) |rg, idx| {
                    v5_ranges[idx] = .{
                        .block_lo = rg.row_start / hi2_v5.ROW_GROUP,
                        .block_hi = (rg.row_start + rg.row_count) / hi2_v5.ROW_GROUP,
                        .r_slice = rg.row_count,
                    };
                }
                break :blk try hi2_v5.sliceRowRangesV5Blob(self.allocator, raw, v5_ranges[0..ranges.len]);
            },
            .k_shard => |s| try hi2_v5.sliceKShardedV5Blob(self.allocator, raw, s.k_lo, s.k_slice),
            .split_half_row_shard => |s| try hi2_v5.sliceSplitHalfRowShardedV5Blob(
                self.allocator,
                raw,
                s.half_rows,
                s.part_off / hi2_v5.ROW_GROUP,
                (s.part_off + s.part_len + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP,
                s.part_len,
            ),
            .expert_shard => |s| try hi2_v5.sliceExpertShardedV5Blob(self.allocator, raw, s.ep_world, s.ep_rank),
        };
        if (self.active_slice_ns) |acc| acc.* += elapsedNsSince(ts0);
        defer self.allocator.free(sliced);
        return self.fillV5OrV6BlobDescs(sliced, true);
    }

    const V5DescsOnlyRes = struct {
        handle: types.V5WeightHandle,
        blob_bytes: []align(64) u8,
    };

    fn uploadV5DescsOnly(self: *Qwen4Weights, name: []const u8, shard_kind: enum { none, w13, w2 }, shard_off: u32, shard_len: u32) !V5DescsOnlyRes {
        const blob_bytes: []align(64) u8 = if (self.tp_world == 1 or shard_kind == .none)
            try self.readPackEntry(name)
        else blk: {
            const v = try self.readPackView(name);
            defer v.deinit(self.allocator);
            const raw = v.bytes;
            const ts0 = util.nowNs();
            defer if (self.active_slice_ns) |acc| {
                acc.* += elapsedNsSince(ts0);
            };
            if (std.mem.endsWith(u8, name, ".hi2v7blob")) {
                break :blk switch (shard_kind) {
                    .none => unreachable,
                    .w13 => try hi2_v7.sliceHi2V7BlobSplitHalfRowSharded(self.allocator, raw, self.mc.intermediate_size, shard_off, shard_len),
                    .w2 => try hi2_v7.sliceHi2V7BlobKShard(self.allocator, raw, shard_off, shard_len),
                };
            }
            if (self.mc.quant_format.isGgml()) {
                const sliced = try sliceGgmlBlob(self.allocator, raw, switch (shard_kind) {
                    .none => unreachable,
                    .w13 => .{ .split_half_row_shard = .{ .half_rows = self.mc.intermediate_size, .part_off = shard_off, .part_len = shard_len } },
                    .w2 => .{ .k_shard = .{ .k_lo = shard_off, .k_slice = shard_len } },
                });
                defer self.allocator.free(sliced);
                const aligned = try self.allocator.alignedAlloc(u8, .@"64", sliced.len);
                @memcpy(aligned, sliced);
                break :blk aligned;
            }
            if (self.mc.quant_format.isHi2V6()) {
                break :blk switch (shard_kind) {
                    .none => unreachable,
                    .w13 => try hi2_v6.sliceHi2V6BlobSplitHalfRowSharded(self.allocator, raw, self.mc.intermediate_size, shard_off, shard_len),
                    .w2 => try hi2_v6.sliceHi2V6BlobKShard(self.allocator, raw, shard_off, shard_len),
                };
            }
            const sliced = switch (shard_kind) {
                .none => unreachable,
                .w13 => try hi2_v5.sliceSplitHalfRowShardedV5Blob(
                    self.allocator,
                    raw,
                    self.mc.intermediate_size,
                    shard_off / hi2_v5.ROW_GROUP,
                    (shard_off + shard_len + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP,
                    shard_len,
                ),
                .w2 => try hi2_v5.sliceKShardedV5Blob(self.allocator, raw, shard_off, shard_len),
            };
            defer self.allocator.free(sliced);
            const aligned = try self.allocator.alignedAlloc(u8, .@"64", sliced.len);
            @memcpy(aligned, sliced);
            break :blk aligned;
        };
        errdefer self.allocator.free(blob_bytes);
        const handle = try self.fillV5OrV6BlobDescs(blob_bytes, false);
        return .{ .handle = handle, .blob_bytes = blob_bytes };
    }

    fn loadStreamRange(
        st: *const hix2pack.Hix2PackStream,
        mm: ?[]const u8,
        ent: *const hix2pack.Hix2PackEntry,
        rel_off: u64,
        dst: []u8,
    ) !void {
        if (mm) |m_bytes| {
            const total_off = std.math.add(u64, st.header.payload_offset, std.math.add(u64, ent.data_offset, rel_off) catch return error.InvalidPackLayout) catch return error.InvalidPackLayout;
            const off = std.math.cast(usize, total_off) orelse return error.InvalidPackLayout;
            if (off > m_bytes.len or dst.len > m_bytes.len - off) return error.InvalidPackLayout;
            @memcpy(dst, m_bytes[off .. off + dst.len]);
        } else {
            try st.readEntryRange(ent, rel_off, dst);
        }
    }

    fn measureV5EntryExpertSlabs(
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        ent: *const hix2pack.Hix2PackEntry,
        n_exp: usize,
        is_w13: bool,
        half_rows: u32,
        shard_off: u32,
        shard_len: u32,
        tp_world: u32,
        out_sizes: []u64,
    ) !bool {
        const hdr_len = @sizeOf(hi2_v5.Hi2V5BlobHeader);
        const rec_len = @sizeOf(hi2_v5.Hi2V5BlobRecord);
        const tbl_len = hdr_len + n_exp * rec_len;
        if (ent.byte_len < tbl_len) return false;
        const tbl_buf = try allocator.alignedAlloc(u8, .@"8", tbl_len);
        defer allocator.free(tbl_buf);
        try loadStreamRange(sref, mm_opt, ent, 0, tbl_buf);

        const hdr: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(tbl_buf.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or hdr.num_experts != n_exp) return false;
        const recs: [*]const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(tbl_buf.ptr + hdr_len));

        if (tp_world > 1 and is_w13) {
            if (half_rows == 0 or (half_rows % hi2_v5.ROW_GROUP) != 0) return false;
        }
        const half_blocks: usize = half_rows / hi2_v5.ROW_GROUP;
        const part_block_lo: usize = shard_off / hi2_v5.ROW_GROUP;
        const part_block_hi: usize = (shard_off + shard_len + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;

        var bo_scratch: std.ArrayList(u8) = .empty;
        defer bo_scratch.deinit(allocator);
        var bnb_scratch: std.ArrayList(u8) = .empty;
        defer bnb_scratch.deinit(allocator);

        for (0..n_exp) |e| {
            const rec = recs[e];
            const g_r: usize = (rec.r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
            if (rec.block_off_off + @as(u64, g_r + 1) * 4 > ent.byte_len) return false;

            var codes_len: u64 = 0;
            var g_new: usize = g_r;
            var r_new: u64 = rec.r_total;
            var k_new: u64 = rec.k_cols;

            if (tp_world == 1) {
                var end_word_buf: [4]u8 align(4) = undefined;
                try loadStreamRange(sref, mm_opt, ent, rec.block_off_off + @as(u64, g_r) * 4, &end_word_buf);
                codes_len = @as(u64, std.mem.readInt(u32, &end_word_buf, .little)) * 4;
            } else if (is_w13) {
                if (half_blocks + part_block_hi > g_r) return false;
                const bo_bytes = (g_r + 1) * 4;
                try bo_scratch.resize(allocator, bo_bytes);
                try loadStreamRange(sref, mm_opt, ent, rec.block_off_off, bo_scratch.items);
                const src_bo: [*]const u32 = @ptrCast(@alignCast(bo_scratch.items.ptr));
                const seg1 = src_bo[part_block_hi] -| src_bo[part_block_lo];
                const seg2 = src_bo[half_blocks + part_block_hi] -| src_bo[half_blocks + part_block_lo];
                codes_len = (@as(u64, seg1) + @as(u64, seg2)) * 4;
                g_new = 2 * (part_block_hi - part_block_lo);
                r_new = 2 * @as(u64, shard_len);
            } else {
                if (rec.block_nbits_off + @as(u64, g_r) > ent.byte_len) return false;
                try bnb_scratch.resize(allocator, g_r);
                try loadStreamRange(sref, mm_opt, ent, rec.block_nbits_off, bnb_scratch.items);
                var total_w: u64 = 0;
                for (bnb_scratch.items) |nb| {
                    const wr = hi2_v5.rowWordsV5(shard_len, nb) catch return false;
                    total_w += @as(u64, wr) * hi2_v5.ROW_GROUP;
                }
                codes_len = total_w * 4;
                k_new = shard_len;
            }

            const bo_len: u64 = @as(u64, g_new + 1) * 4;
            const bnb_len: u64 = @as(u64, g_new);
            const rs_len: u64 = r_new * 4;
            const ics_len: u64 = if (rec.inv_col_scale_off != 0) k_new * 2 else 0;
            out_sizes[e] = std.mem.alignForward(u64, codes_len, 64) +
                std.mem.alignForward(u64, bo_len, 64) +
                std.mem.alignForward(u64, bnb_len, 64) +
                std.mem.alignForward(u64, rs_len, 64) +
                std.mem.alignForward(u64, ics_len, 64);
        }
        return true;
    }

    fn measureV6EntryExpertSlabs(
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        ent: *const hix2pack.Hix2PackEntry,
        n_exp: usize,
        is_w13: bool,
        half_rows: u32,
        shard_off: u32,
        shard_len: u32,
        tp_world: u32,
        out_sizes: []u64,
    ) !bool {
        const hdr_len = @sizeOf(hi2_v6.Hi2V6BlobHeader);
        if (ent.byte_len < hdr_len) return false;
        var hdr_bytes: [hdr_len]u8 align(@alignOf(hi2_v6.Hi2V6BlobHeader)) = undefined;
        try loadStreamRange(sref, mm_opt, ent, 0, &hdr_bytes);
        const hdr: *const hi2_v6.Hi2V6BlobHeader = @ptrCast(&hdr_bytes);
        if (!std.mem.eql(u8, &hdr.magic, &hi2_v6.HI2_V6_BLOB_MAGIC) or
            hdr.num_slices == 0 or
            hdr.num_slices != n_exp or
            hdr.r_slice == 0 or
            hdr.k_pad == 0)
        {
            return false;
        }

        const is_soa = (hdr.flags & hi2_v6.BLOB_FLAG_SOA) != 0;
        const has_blk_scale = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_BLK_SCALE) != 0;
        const r_new: u64 = if (tp_world == 1) hdr.r_slice else if (is_w13) 2 * @as(u64, shard_len) else hdr.r_slice;
        const k_new: u64 = if (tp_world == 1) hdr.k_pad else if (is_w13) hdr.k_pad else shard_len;
        if ((r_new % hi2_v6.TILE_H_V6) != 0 or (k_new % hi2_v6.TILE_W_V6) != 0) return false;

        const n_rt_new: usize = @intCast(r_new / hi2_v6.TILE_H_V6);
        const n_kt_new: usize = @intCast(k_new / hi2_v6.TILE_W_V6);
        const tiles_new: usize = n_rt_new * n_kt_new;
        const to_len: u64 = if (is_soa) 0 else @as(u64, tiles_new + 1) * 4;
        const tc_len: u64 = if (is_soa) 0 else @as(u64, tiles_new);
        const rs_len: u64 = r_new * 4;
        const bs_len: u64 = if (has_blk_scale and hdr.blk_k > 0) r_new * (k_new / hdr.blk_k) * 2 else 0;
        const fixed_tail = std.mem.alignForward(u64, to_len, 64) +
            std.mem.alignForward(u64, tc_len, 64) +
            std.mem.alignForward(u64, rs_len, 64) +
            std.mem.alignForward(u64, bs_len, 64);

        if (is_soa) {
            const codes_len = @as(u64, tiles_new) * hdr.n_words * 4;
            const total = std.mem.alignForward(u64, codes_len, 64) + fixed_tail;
            @memset(out_sizes, total);
            return true;
        }

        const n_rt_src: usize = hdr.r_slice / hi2_v6.TILE_H_V6;
        const n_kt_src: usize = hdr.k_pad / hi2_v6.TILE_W_V6;
        const tiles_src: usize = n_rt_src * n_kt_src;
        const to_tbl_bytes: usize = n_exp * (tiles_src + 1) * 4;
        if (hdr.tile_off_off + to_tbl_bytes > ent.byte_len) return false;
        const to_buf = try allocator.alignedAlloc(u8, .@"4", to_tbl_bytes);
        defer allocator.free(to_buf);
        try loadStreamRange(sref, mm_opt, ent, hdr.tile_off_off, to_buf);
        const to_all: [*]const u32 = @ptrCast(@alignCast(to_buf.ptr));

        for (0..n_exp) |e| {
            const s_to = to_all + e * (tiles_src + 1);
            var words: u64 = 0;
            if (tp_world == 1) {
                words = s_to[tiles_src];
            } else if (is_w13) {
                const t0_lo: usize = (shard_off / hi2_v6.TILE_H_V6) * n_kt_src;
                const t1_lo: usize = ((shard_off + shard_len) / hi2_v6.TILE_H_V6) * n_kt_src;
                const t0_hi: usize = ((half_rows + shard_off) / hi2_v6.TILE_H_V6) * n_kt_src;
                const t1_hi: usize = ((half_rows + shard_off + shard_len) / hi2_v6.TILE_H_V6) * n_kt_src;
                words = @as(u64, s_to[t1_lo] -| s_to[t0_lo]) + @as(u64, s_to[t1_hi] -| s_to[t0_hi]);
            } else {
                const kt0: usize = shard_off / hi2_v6.TILE_W_V6;
                for (0..n_rt_src) |rt| {
                    const row_base = rt * n_kt_src;
                    words += s_to[row_base + kt0 + n_kt_new] -| s_to[row_base + kt0];
                }
            }
            out_sizes[e] = std.mem.alignForward(u64, words * 4, 64) + fixed_tail;
        }
        return true;
    }

    fn measureGgmlEntryExpertSlabs(
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        ent: *const hix2pack.Hix2PackEntry,
        n_exp: usize,
        is_w13: bool,
        shard_len: u32,
        tp_world: u32,
        out_sizes: []u64,
    ) !bool {
        const hdr_len: usize = 16;
        const entry_len: usize = 80;
        const tbl_len: usize = hdr_len + n_exp * entry_len;
        if (ent.byte_len < tbl_len) return false;
        const tbl = try allocator.alloc(u8, tbl_len);
        defer allocator.free(tbl);
        try loadStreamRange(sref, mm_opt, ent, 0, tbl);
        if (!std.mem.eql(u8, tbl[0..8], &ggml_quant.GGML_BLOB_MAGIC)) return false;
        const n_descs = std.mem.readInt(u32, tbl[8..12], .little);
        if (n_descs != n_exp) return false;

        for (0..n_exp) |e| {
            const eo = hdr_len + e * entry_len;
            const kind_u32 = std.mem.readInt(u32, tbl[eo + 0 ..][0..4], .little);
            const kind = ggmlKindFromU32(kind_u32) catch return false;
            const r_total = std.mem.readInt(u32, tbl[eo + 8 ..][0..4], .little);
            const k_cols = std.mem.readInt(u32, tbl[eo + 12 ..][0..4], .little);
            const r_out: u64 = if (tp_world > 1 and is_w13)
                2 * @as(u64, std.mem.alignForward(u32, shard_len, ggml_quant.ROW_GROUP))
            else
                r_total;
            const k_out: u64 = if (tp_world > 1 and !is_w13) shard_len else k_cols;
            const bk: u64 = kind.blkElems();
            if (r_out == 0 or (r_out % ggml_quant.ROW_GROUP) != 0 or k_out == 0 or (k_out % bk) != 0) return false;
            const rg_cnt = r_out / ggml_quant.ROW_GROUP;
            const n_kb = k_out / bk;
            const blks = rg_cnt * n_kb;
            const qs_len = blks * kind.qsWordsPerBlk() * 64 * 4;
            const d_len = blks * 64 * kind.dWordBytes();
            const sc_len = blks * kind.scalesWordsPerBlk() * 64 * 4;
            const aux_len = blks * kind.auxWordsPerBlk() * 64 * 4;
            out_sizes[e] = std.mem.alignForward(u64, qs_len, 64) +
                std.mem.alignForward(u64, d_len, 64) +
                std.mem.alignForward(u64, sc_len, 64) +
                std.mem.alignForward(u64, aux_len, 64);
        }
        return true;
    }

    const Hi2V7MoeTpShard = struct {
        half_inter: u32,
        off: u32,
        len: u32,
    };

    const Hi2V7PackLayerCopyCtx = struct {
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        layer_idx: usize,
        tp_shard: ?Hi2V7MoeTpShard = null,

        fn readOptionalTypedBytes(
            self: *const @This(),
            base: []const u8,
            suffix: []const u8,
            want_dtype: safetensors.DType,
            elem_bytes: usize,
        ) !?[]u8 {
            var nbuf: [320]u8 = undefined;
            const name = try std.fmt.bufPrint(&nbuf, "{s}{s}", .{ base, suffix });
            const ent = self.sref.getEntry(name) orelse return null;
            if (ent.dtype != want_dtype) return error.UnexpectedDType;
            const nbytes: usize = @intCast(ent.byte_len);
            if ((nbytes % elem_bytes) != 0) return error.UnexpectedShape;
            const buf = try self.allocator.alloc(u8, nbytes);
            errdefer self.allocator.free(buf);
            try loadStreamRange(self.sref, self.mm_opt, ent, 0, buf);
            return buf;
        }

        fn copy(
            ctx_ptr: *const anyopaque,
            eid: usize,
            is_w13: bool,
            dst: expert_pager.Hi2V7SliceDst,
        ) anyerror!void {
            const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
            var bbuf: [256]u8 = undefined;
            var nbuf: [320]u8 = undefined;
            const base = try std.fmt.bufPrint(&bbuf, "L{d}.moe.e{d}.{s}", .{
                self.layer_idx,
                eid,
                if (is_w13) "w13" else "w2",
            });
            const blob_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{base});
            const ent = self.sref.getEntry(blob_name) orelse return error.MissingPackEntry;
            if (ent.dtype != .u8 and ent.dtype != .i8) return error.UnexpectedDType;
            const raw_blob_buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(ent.byte_len));
            defer self.allocator.free(raw_blob_buf);
            try loadStreamRange(self.sref, self.mm_opt, ent, 0, raw_blob_buf);

            const sliced_blob: ?[]align(64) u8 = if (self.tp_shard) |ts|
                if (is_w13)
                    try hi2_v7.sliceHi2V7BlobSplitHalfRowSharded(self.allocator, raw_blob_buf, ts.half_inter, ts.off, ts.len)
                else
                    try hi2_v7.sliceHi2V7BlobKShard(self.allocator, raw_blob_buf, ts.off, ts.len)
            else
                null;
            defer if (sliced_blob) |sb| self.allocator.free(sb);
            const blob_buf: []const u8 = if (sliced_blob) |sb| sb else raw_blob_buf;

            const view = try hi2_v7.parseBlob(blob_buf);
            for (view.row_scale) |v| if (!std.math.isFinite(v)) return error.NonFiniteHi2V7Scale;

            const codes_bytes = std.mem.sliceAsBytes(view.codes);
            if (codes_bytes.len != dst.codes.len) return error.LengthMismatch;
            @memcpy(dst.codes, codes_bytes);

            if (dst.row_scale.len > 0) {
                const rs_bytes = std.mem.sliceAsBytes(view.row_scale);
                if (rs_bytes.len != dst.row_scale.len) return error.LengthMismatch;
                @memcpy(dst.row_scale, rs_bytes);
            }
            if (dst.qad_scale_mult.len > 0 or dst.post_unrot_scale.len > 0) {
                const raw_sm_buf = (try self.readOptionalTypedBytes(base, ".hi2v7_scale_mult", .f32, @sizeOf(f32))) orelse return error.MissingPackEntry;
                defer self.allocator.free(raw_sm_buf);
                var sh_sm_buf: ?[]u8 = null;
                defer if (sh_sm_buf) |sb| self.allocator.free(sb);
                const sm_buf: []const u8 = if (is_w13 and self.tp_shard != null) blk_sm: {
                    const ts = self.tp_shard.?;
                    const half: usize = ts.half_inter;
                    if (raw_sm_buf.len != 2 * half * @sizeOf(f32)) return error.InvalidSidecarSize;
                    const out_sm = try self.allocator.alloc(u8, 2 * @as(usize, ts.len) * @sizeOf(f32));
                    const row_b = @as(usize, ts.len) * @sizeOf(f32);
                    const off0 = @as(usize, ts.off) * @sizeOf(f32);
                    const off1 = (half + @as(usize, ts.off)) * @sizeOf(f32);
                    @memcpy(out_sm[0..row_b], raw_sm_buf[off0 .. off0 + row_b]);
                    @memcpy(out_sm[row_b .. 2 * row_b], raw_sm_buf[off1 .. off1 + row_b]);
                    sh_sm_buf = out_sm;
                    break :blk_sm out_sm;
                } else raw_sm_buf;
                const n_rows = sm_buf.len / @sizeOf(f32);
                if (n_rows != view.row_scale.len) return error.UnexpectedShape;
                for (0..n_rows) |i| {
                    const mult: f32 = @bitCast(std.mem.readInt(u32, sm_buf[i * 4 ..][0..4], .little));
                    if (!std.math.isFinite(mult)) return error.NonFiniteHi2V7Scale;
                    if (dst.post_unrot_scale.len > 0) {
                        const prod = view.row_scale[i] * mult;
                        if (!std.math.isFinite(prod)) return error.NonFiniteHi2V7Scale;
                        std.mem.writeInt(u32, dst.post_unrot_scale[i * 4 ..][0..4], @bitCast(prod), .little);
                    }
                }
                if (dst.qad_scale_mult.len > 0) {
                    if (sm_buf.len != dst.qad_scale_mult.len) return error.LengthMismatch;
                    @memcpy(dst.qad_scale_mult, sm_buf);
                }
            }
            if (dst.exp_u4.len > 0) {
                if (view.exp_u4.len != dst.exp_u4.len) return error.LengthMismatch;
                @memcpy(dst.exp_u4, view.exp_u4);
            }
            if (dst.out_idx.len > 0) {
                const oi_bytes = std.mem.sliceAsBytes(view.out_idx);
                if (oi_bytes.len != dst.out_idx.len) return error.LengthMismatch;
                @memcpy(dst.out_idx, oi_bytes);
            }
            if (dst.out_w.len > 0) {
                const ow_bytes = std.mem.sliceAsBytes(view.out_w);
                if (ow_bytes.len != dst.out_w.len) return error.LengthMismatch;
                @memcpy(dst.out_w, ow_bytes);
            }
            if (dst.out_scale.len > 0) {
                const os_bytes = std.mem.sliceAsBytes(view.out_scale);
                if (os_bytes.len != dst.out_scale.len) return error.LengthMismatch;
                @memcpy(dst.out_scale, os_bytes);
            }
            if (dst.draft_scale.len > 0 or dst.draft_zp.len > 0) {
                if (self.tp_shard != null) return error.UnsupportedHi2V7TpSharding;
                const ds_buf = (try self.readOptionalTypedBytes(base, ".hi2v7_draft_scale", .f16, @sizeOf(u16))) orelse return error.MissingDraftU2Params;
                defer self.allocator.free(ds_buf);
                const dz_buf = (try self.readOptionalTypedBytes(base, ".hi2v7_draft_zp", .f16, @sizeOf(u16))) orelse return error.MissingDraftU2Params;
                defer self.allocator.free(dz_buf);
                if (ds_buf.len != dz_buf.len) return error.InvalidDraftU2Params;
                const n_p = ds_buf.len / @sizeOf(u16);
                for (0..n_p) |i| {
                    const p = hi2_v7.DraftU2GroupParams{
                        .scale = std.mem.readInt(u16, ds_buf[i * 2 ..][0..2], .little),
                        .zp = std.mem.readInt(u16, dz_buf[i * 2 ..][0..2], .little),
                    };
                    try p.validate();
                }
                if (dst.draft_scale.len > 0) {
                    if (ds_buf.len != dst.draft_scale.len) return error.LengthMismatch;
                    @memcpy(dst.draft_scale, ds_buf);
                }
                if (dst.draft_zp.len > 0) {
                    if (dz_buf.len != dst.draft_zp.len) return error.LengthMismatch;
                    @memcpy(dst.draft_zp, dz_buf);
                }
            }
            if (dst.inv_col_scale.len > 0) {
                const raw_ics_buf = (try self.readOptionalTypedBytes(base, ".hi2v7_inv_col_scale", .f16, @sizeOf(u16))) orelse return error.MissingPackEntry;
                defer self.allocator.free(raw_ics_buf);
                var sh_ics_buf: ?[]u8 = null;
                defer if (sh_ics_buf) |sb| self.allocator.free(sb);
                const ics_buf: []const u8 = if (!is_w13 and self.tp_shard != null) blk_ics: {
                    const ts = self.tp_shard.?;
                    if (raw_ics_buf.len != @as(usize, ts.half_inter) * @sizeOf(u16)) return error.InvalidSidecarSize;
                    const off_b = @as(usize, ts.off) * @sizeOf(u16);
                    const len_b = @as(usize, ts.len) * @sizeOf(u16);
                    const out_ic = try self.allocator.alloc(u8, len_b);
                    @memcpy(out_ic, raw_ics_buf[off_b .. off_b + len_b]);
                    sh_ics_buf = out_ic;
                    break :blk_ics out_ic;
                } else raw_ics_buf;
                const n_c = ics_buf.len / @sizeOf(u16);
                for (0..n_c) |i| {
                    const h: f16 = @bitCast(std.mem.readInt(u16, ics_buf[i * 2 ..][0..2], .little));
                    if (!std.math.isFinite(h)) return error.NonFiniteHi2V7Scale;
                }
                if (ics_buf.len != dst.inv_col_scale.len) return error.LengthMismatch;
                @memcpy(dst.inv_col_scale, ics_buf);
            }
        }
    };

    fn readHi2V7ExpertSliceLayoutFromStream(
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        layer_idx: usize,
        eid: usize,
        is_w13: bool,
        tp_shard: ?Hi2V7MoeTpShard,
    ) !?expert_pager.Hi2V7SliceLayout {
        var bbuf: [256]u8 = undefined;
        var nbuf: [320]u8 = undefined;
        const base = try std.fmt.bufPrint(&bbuf, "L{d}.moe.e{d}.{s}", .{
            layer_idx,
            eid,
            if (is_w13) "w13" else "w2",
        });
        const ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{base})) orelse return null;
        if (ent.dtype != .u8 and ent.dtype != .i8) return error.UnexpectedDType;
        if (ent.byte_len < @sizeOf(hi2_v7.Hi2V7BlobHeader)) return error.TruncatedHi2V7Blob;

        var hdr_bytes: [@sizeOf(hi2_v7.Hi2V7BlobHeader)]u8 = undefined;
        try loadStreamRange(sref, mm_opt, ent, 0, &hdr_bytes);
        var hdr: hi2_v7.Hi2V7BlobHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), &hdr_bytes);

        var lut_opt: ?[16]i8 = null;
        if ((hdr.flags & hi2_v7.BLOB_FLAG_HAS_W4NL_LUT) != 0) {
            if (hdr.w4nl_lut_off < @sizeOf(hi2_v7.Hi2V7BlobHeader) or
                (hdr.w4nl_lut_off & 63) != 0 or
                hdr.w4nl_lut_off + 16 > ent.byte_len)
            {
                return error.InvalidBlobSectionOffset;
            }
            var lut_bytes: [16]u8 = undefined;
            try loadStreamRange(sref, mm_opt, ent, hdr.w4nl_lut_off, &lut_bytes);
            const lut: [16]i8 = @bitCast(lut_bytes);
            try hi2_v7.validateW4nlLut(lut);
            lut_opt = lut;
        }

        const sm_len_raw: usize = if (sref.getEntry(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_scale_mult", .{base}))) |e| blk: {
            if (e.dtype != .f32) return error.UnexpectedDType;
            break :blk @intCast(e.byte_len);
        } else 0;
        const ds_len: usize = if (sref.getEntry(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_draft_scale", .{base}))) |e| blk: {
            if (e.dtype != .f16) return error.UnexpectedDType;
            break :blk @intCast(e.byte_len);
        } else 0;
        const dz_len: usize = if (sref.getEntry(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_draft_zp", .{base}))) |e| blk: {
            if (e.dtype != .f16) return error.UnexpectedDType;
            break :blk @intCast(e.byte_len);
        } else 0;
        const ics_len_raw: usize = if (sref.getEntry(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_inv_col_scale", .{base}))) |e| blk: {
            if (e.dtype != .f16) return error.UnexpectedDType;
            break :blk @intCast(e.byte_len);
        } else 0;

        var sm_len = sm_len_raw;
        var ics_len = ics_len_raw;
        if (tp_shard) |ts| {
            if (ds_len != 0 or dz_len != 0) return error.UnsupportedHi2V7TpSharding;
            if (hdr.num_slices != 1) return error.UnsupportedHi2V7Slices;
            if (is_w13) {
                const new_r: u32 = 2 * ts.len;
                if (new_r == 0 or (new_r % hi2_v7.TILE_H_V7) != 0) return error.InvalidHi2V7Shape;
                hdr.r_slice = new_r;
                hdr.total_words = (hdr.r_slice / hi2_v7.TILE_H_V7) * (hdr.k_pad / hi2_v7.TILE_W_V7) * hdr.n_words;
                if (sm_len > 0) sm_len = @as(usize, new_r) * @sizeOf(f32);
            } else {
                const k0 = ts.off;
                const k_len = ts.len;
                const k_end = std.math.add(u32, k0, k_len) catch return error.KShardOutOfBounds;
                if (k_len == 0 or (k0 % hdr.rot_in) != 0 or (k_len % hdr.rot_in) != 0) return error.UnsupportedHi2V7Rotation;
                if ((k0 % hi2_v7.TILE_W_V7) != 0 or (k_len % hi2_v7.TILE_W_V7) != 0 or k_end > hdr.k_pad) return error.KShardOutOfBounds;
                if (hdr.k_out > 0) {
                    var idx_buf: [16]u16 = undefined;
                    if (hdr.k_out > idx_buf.len or hdr.out_idx_off + @as(u64, hdr.k_out) * 2 > ent.byte_len) {
                        return error.InvalidOutlierStripShape;
                    }
                    const oi_bytes = std.mem.sliceAsBytes(idx_buf[0..hdr.k_out]);
                    try loadStreamRange(sref, mm_opt, ent, hdr.out_idx_off, oi_bytes);
                    var k_out_new: u16 = 0;
                    for (idx_buf[0..hdr.k_out]) |col| {
                        if (col >= k0 and col < k_end) k_out_new += 1;
                    }
                    hdr.k_out = k_out_new;
                    if (k_out_new == 0) hdr.flags &= ~hi2_v7.BLOB_FLAG_HAS_OUTLIER_STRIP;
                }
                hdr.k_pad = k_len;
                hdr.col_off += k0;
                hdr.total_words = (hdr.r_slice / hi2_v7.TILE_H_V7) * (hdr.k_pad / hi2_v7.TILE_W_V7) * hdr.n_words;
                if (ics_len > 0) ics_len = @as(usize, k_len) * @sizeOf(u16);
            }
        }

        return try expert_pager.hi2V7LayoutFromHeader(&hdr, lut_opt, sm_len, ds_len, dz_len, ics_len);
    }

    pub const StreamedHi2V7Sizes = struct {
        pb_per_layer: []usize,
        expert_bytes_per_layer: [][]usize,

        pub fn deinit(self: *StreamedHi2V7Sizes, allocator: std.mem.Allocator) void {
            for (self.expert_bytes_per_layer) |row| allocator.free(row);
            allocator.free(self.expert_bytes_per_layer);
            allocator.free(self.pb_per_layer);
            self.* = undefined;
        }
    };

    pub fn measureStreamedHi2V7SizesFromStream(
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        num_layers: usize,
        n_exp: usize,
        tp_shard: ?Hi2V7MoeTpShard,
    ) !?StreamedHi2V7Sizes {
        if (num_layers == 0 or n_exp == 0) return null;
        const pb_per_layer = try allocator.alloc(usize, num_layers);
        errdefer allocator.free(pb_per_layer);
        const ebl = try allocator.alloc([]usize, num_layers);
        errdefer allocator.free(ebl);
        var inited_layers: usize = 0;
        errdefer for (ebl[0..inited_layers]) |row| allocator.free(row);
        for (0..num_layers) |l| {
            const row = try allocator.alloc(usize, n_exp);
            ebl[l] = row;
            inited_layers = l + 1;
            var max_slab_l: usize = 256;
            for (0..n_exp) |e| {
                const l13 = (try readHi2V7ExpertSliceLayoutFromStream(sref, mm_opt, l, e, true, tp_shard)) orelse {
                    for (ebl[0..inited_layers]) |r| allocator.free(r);
                    allocator.free(ebl);
                    allocator.free(pb_per_layer);
                    return null;
                };
                const l2 = (try readHi2V7ExpertSliceLayoutFromStream(sref, mm_opt, l, e, false, tp_shard)) orelse {
                    for (ebl[0..inited_layers]) |r| allocator.free(r);
                    allocator.free(ebl);
                    allocator.free(pb_per_layer);
                    return null;
                };
                const sb = try expert_pager.computeHi2V7ExpertSlabBytes(.{ .w13 = l13, .w2 = l2 });
                row[e] = sb;
                max_slab_l = @max(max_slab_l, sb);
            }
            pb_per_layer[l] = max_slab_l;
        }
        return .{ .pb_per_layer = pb_per_layer, .expert_bytes_per_layer = ebl };
    }

    pub fn measureStreamedHi2V7PageBytesFromStream(
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        num_layers: usize,
        n_exp: usize,
        tp_shard: ?Hi2V7MoeTpShard,
    ) !?[]usize {
        const sizes = (try measureStreamedHi2V7SizesFromStream(allocator, sref, mm_opt, num_layers, n_exp, tp_shard)) orelse return null;
        for (sizes.expert_bytes_per_layer) |row| allocator.free(row);
        allocator.free(sizes.expert_bytes_per_layer);
        return sizes.pb_per_layer;
    }

    pub fn measureStreamedPageBytesForConfig(
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        mc: *const model_config.ModelConfig,
        tp_world: u32,
        tp_rank: u32,
    ) !?[]usize {
        if (mc.n_routed_experts == 0) return null;
        const w: u32 = @max(@as(u32, 1), tp_world);
        if (tp_rank >= w) return error.InvalidTpRank;
        if (sref.getEntry("lm_head.hi2v7blob") != null) {
            const sh_v7 = try types.Qwen4ShardingPlan.initWithOptions(mc, w, tp_rank, .{
                .allow_hc_shard = false,
                .allow_moe_ep = false,
            });
            const moe_sh0 = sh_v7.moeShardForLayer(mc, 0);
            const ts_opt: ?Hi2V7MoeTpShard = if (w > 1) .{
                .half_inter = mc.intermediate_size,
                .off = moe_sh0.off,
                .len = moe_sh0.len,
            } else null;
            return try measureStreamedHi2V7PageBytesFromStream(
                allocator,
                sref,
                mm_opt,
                @intCast(mc.num_hidden_layers),
                @intCast(mc.n_routed_experts),
                ts_opt,
            );
        }
        const is_v6 = mc.quant_format.isHi2V6();
        const is_ggml = mc.quant_format.isGgml();
        const blob_ext: []const u8 = if (is_ggml) "ggmlblob" else if (is_v6) "hi2v6blob" else "hi2v5blob";
        const sh = try types.Qwen4ShardingPlan.initWithOptions(mc, w, tp_rank, .{
            .allow_hc_shard = false,
            .allow_moe_ep = false,
        });
        return try measureStreamedPageBytesImpl(
            allocator,
            sref,
            mm_opt,
            @intCast(mc.num_hidden_layers),
            @intCast(mc.n_routed_experts),
            mc,
            sh,
            w,
            blob_ext,
            is_v6,
            is_ggml,
        );
    }

    fn measureStreamedPageBytesImpl(
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        num_layers: usize,
        n_exp: usize,
        mc_opt: ?*const model_config.ModelConfig,
        sh_opt: ?types.Qwen4ShardingPlan,
        tp_world: u32,
        blob_ext: []const u8,
        is_v6: bool,
        is_ggml: bool,
    ) !?[]usize {
        if (num_layers == 0 or n_exp == 0) return null;
        const m13_sizes = try allocator.alloc(u64, n_exp);
        defer allocator.free(m13_sizes);
        const m2_sizes = try allocator.alloc(u64, n_exp);
        defer allocator.free(m2_sizes);

        const pb_per_layer = try allocator.alloc(usize, num_layers);
        var keep_pb = false;
        defer if (!keep_pb) allocator.free(pb_per_layer);

        var nbuf: [256]u8 = undefined;
        for (0..num_layers) |l| {
            const e13 = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.{s}", .{ l, blob_ext })) orelse return null;
            const e2 = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.{s}", .{ l, blob_ext })) orelse return null;

            const moe_sh = if (tp_world > 1)
                sh_opt.?.moeShardForLayer(mc_opt.?, l)
            else
                types.Qwen4ShardingPlan.InterShard{ .off = 0, .len = if (mc_opt) |mc| mc.intermediate_size else 0 };
            const half_rows: u32 = if (mc_opt) |mc| mc.intermediate_size else 0;

            const ok13 = if (is_ggml)
                try measureGgmlEntryExpertSlabs(allocator, sref, mm_opt, e13, n_exp, true, moe_sh.len, tp_world, m13_sizes)
            else if (is_v6)
                try measureV6EntryExpertSlabs(allocator, sref, mm_opt, e13, n_exp, true, half_rows, moe_sh.off, moe_sh.len, tp_world, m13_sizes)
            else
                try measureV5EntryExpertSlabs(allocator, sref, mm_opt, e13, n_exp, true, half_rows, moe_sh.off, moe_sh.len, tp_world, m13_sizes);
            if (!ok13) return null;

            const ok2 = if (is_ggml)
                try measureGgmlEntryExpertSlabs(allocator, sref, mm_opt, e2, n_exp, false, moe_sh.len, tp_world, m2_sizes)
            else if (is_v6)
                try measureV6EntryExpertSlabs(allocator, sref, mm_opt, e2, n_exp, false, half_rows, moe_sh.off, moe_sh.len, tp_world, m2_sizes)
            else
                try measureV5EntryExpertSlabs(allocator, sref, mm_opt, e2, n_exp, false, half_rows, moe_sh.off, moe_sh.len, tp_world, m2_sizes);
            if (!ok2) return null;

            var max_slab_l: usize = 256;
            for (0..n_exp) |e| {
                const w2_base = std.mem.alignForward(u64, m13_sizes[e], 64);
                max_slab_l = @max(max_slab_l, @as(usize, @intCast(w2_base + m2_sizes[e])));
            }
            pb_per_layer[l] = std.mem.alignForward(usize, max_slab_l, 256);
        }
        keep_pb = true;
        return pb_per_layer;
    }

    fn computePlannedMoeRamBytesForRank(
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        mc: *const model_config.ModelConfig,
        tp_world: u32,
        tp_rank: u32,
        streamed_pb_opt: ?[]const usize,
        pager_cfg_plan: expert_pager.MoeOffloadConfig,
        sh: types.Qwen4ShardingPlan,
        moe_offload_ram_slots_per_layer: usize,
    ) !u64 {
        const num_layers: usize = @intCast(mc.num_hidden_layers);
        if (streamed_pb_opt) |pb| {
            return try expert_pager.MoeExpertPager.computePlannedRamBytes(
                allocator,
                num_layers,
                @intCast(mc.n_routed_experts),
                pb,
                pager_cfg_plan,
            );
        }
        if (try measureStreamedPageBytesForConfig(allocator, sref, mm_opt, mc, tp_world, tp_rank)) |measured_pb| {
            defer allocator.free(measured_pb);
            return try expert_pager.MoeExpertPager.computePlannedRamBytes(
                allocator,
                num_layers,
                @intCast(mc.n_routed_experts),
                measured_pb,
                pager_cfg_plan,
            );
        }
        const full_w = types.computeWeightVramBytesTpExStageWithMoeBudget(sref.entries, mc.n_routed_experts, false, tp_world, sh.shard_qsa_kv, sh.hc_sharded, null, sh.moeShardBudget(mc));
        const off_w = types.computeWeightVramBytesTpExStageWithMoeBudget(sref.entries, mc.n_routed_experts, true, tp_world, sh.shard_qsa_kv, sh.hc_sharded, null, sh.moeShardBudget(mc));
        const tot_exp = full_w -| off_w;
        const non_inc = pager_cfg_plan.resolveNonInclusive();
        const vram_cap_bytes = @as(u64, pager_cfg_plan.vram_budget_mb) * 1024 * 1024;
        if (moe_offload_ram_slots_per_layer > 0 and mc.n_routed_experts > 0) {
            const frac = @min(@as(u64, moe_offload_ram_slots_per_layer), @as(u64, @intCast(mc.n_routed_experts)));
            return (tot_exp * frac) / @as(u64, @intCast(mc.n_routed_experts));
        }
        if (pager_cfg_plan.ram_budget_mb > 0) {
            const req = @as(u64, pager_cfg_plan.ram_budget_mb) * 1024 * 1024;
            if (non_inc) return @min(tot_exp -| vram_cap_bytes, req);
            return @min(tot_exp, @max(req, vram_cap_bytes));
        }
        return if (non_inc) (tot_exp -| vram_cap_bytes) else tot_exp;
    }

    fn measureStreamedV5PageBytesFromStream(
        allocator: std.mem.Allocator,
        sref: *const hix2pack.Hix2PackStream,
        mm_opt: ?[]const u8,
        num_layers: usize,
        n_exp: usize,
        blob_ext: []const u8,
    ) !?[]usize {
        return try measureStreamedPageBytesImpl(allocator, sref, mm_opt, num_layers, n_exp, null, null, 1, blob_ext, false, false);
    }

    fn readI64Array(self: *const Qwen4Weights, name: []const u8) ![]i64 {
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        if ((raw.len % 8) != 0) return error.CorruptPack;
        const n = raw.len / 8;
        const out = try self.allocator.alloc(i64, n);
        for (0..n) |i| {
            out[i] = std.mem.readInt(i64, raw[i * 8 ..][0..8], .little);
        }
        return out;
    }

    fn freePleBacking(allocator: std.mem.Allocator, backing: types.PleShardBacking) void {
        switch (backing) {
            .ram => |rb| {
                if (!rb.owns_allocs) return;
                for (rb.i8_allocs) |b| allocator.free(b);
                for (rb.scale_allocs) |b| allocator.free(b);
                allocator.free(rb.i8_allocs);
                allocator.free(rb.scale_allocs);
                allocator.free(rb.views);
            },
            .disk => |descs| allocator.free(descs),
        }
    }

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        ple_storage_req: ngram.PleStorageMode,
    ) !Qwen4Weights {
        return initFromPackWithConfig(allocator, device, mem_kind, pack_path, .{
            .ple_storage = ple_storage_req,
        });
    }

    pub fn initFromPackWithConfig(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
    ) !Qwen4Weights {
        return initFromPackSharded(allocator, device, 0, mem_kind, pack_path, cfg, 1, 0);
    }

    pub fn initFromPackSharded(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
        tp_world: u32,
        tp_rank: u32,
    ) !Qwen4Weights {
        return initFromPackShardedEx(allocator, device, dev_idx, mem_kind, pack_path, cfg, tp_world, tp_rank, .{});
    }

    pub fn initFromPackShardedEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
        tp_world: u32,
        tp_rank: u32,
        opts: SharedPackOptions,
    ) !Qwen4Weights {
        if (std.mem.endsWith(u8, pack_path, ".fitq")) {
            return try fitq_loader.initFromFitqShardedExWithSharedEmbed(allocator, device, dev_idx, mem_kind, pack_path, cfg, tp_world, tp_rank, opts.shared_embed);
        }
        if (isFitq2Pack(pack_path)) {
            return try fitq2_loader.initFromFitq2ShardedExWithSharedEmbed(allocator, device, dev_idx, mem_kind, pack_path, cfg, tp_world, tp_rank, opts.shared_embed);
        }
        const t_total0 = util.nowNs();
        const t_open0 = util.nowNs();
        var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
        const drop_page_cache_val = stream.drop_page_cache;
        var stream_owned = true;
        errdefer if (stream_owned) stream.deinit();

        var owned_mmap_local: ?[]align(4096) const u8 = null;
        errdefer if (owned_mmap_local) |mm| hix2pack.Hix2PackStream.munmapReadOnly(mm);
        const mapped_pack: ?[]const u8 = if (opts.shared_mmap) |sm|
            sm
        else if (shouldUsePackMmap(&stream)) blk_mm: {
            const mm = stream.mmapReadOnly() catch null;
            owned_mmap_local = mm;
            break :blk_mm if (mm) |m| @as([]const u8, m) else null;
        } else null;
        const has_v5_flag = (stream.header.meta.flags & hix2pack.PACK_FLAG_HI2_V5) != 0;
        const has_v6_flag = (stream.header.meta.flags & hix2pack.PACK_FLAG_HI2_V6) != 0;
        const has_v6_1_flag = (stream.header.meta.flags & hix2pack.PACK_FLAG_HI2_V6_1) != 0;
        const has_ggml_flag = (stream.header.meta.flags & hix2pack.PACK_FLAG_GGML) != 0;
        const has_v7_pack = (stream.getEntry("lm_head.hi2v7blob") != null);
        if ((stream.header.meta.flags & hix2pack.PACK_FLAG_ARCH_QWEN4) == 0 or (!has_v5_flag and !has_v6_flag and !has_v7_pack and !has_ggml_flag)) {
            return error.UnsupportedPackFormat;
        }

        const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
        defer allocator.free(cfg_bytes);
        var mc = try model_config.parseConfigJson(allocator, cfg_bytes);
        if (try stream.readEntryOptAlloc(allocator, "meta.generation_config_json")) |gb| {
            defer allocator.free(gb);
            mc.applyGenerationConfigJson(allocator, gb);
        }
        if (!has_v7_pack) {
            try validateQwen4LoadInvariants(&mc);
        } else if (!mc.quant_format.isHi2V7()) {
            // Packs created before PR #414 stripped format_version="7.0" from meta.config_json.
            mc.quant_format = .hi2_v7_0;
        }
        mc.moe_topk_override = cfg.moe_topk_override;
        mc.moe_token_alpha = cfg.moe_token_alpha;
        try mc.validateMoeTopkOverride();
        if (!has_v7_pack and
            ((mc.quant_format == .hi2_v6_1 and (!has_v6_flag or !has_v6_1_flag)) or
                (mc.quant_format == .hi2_v6_0 and !has_v6_flag) or
                (mc.quant_format == .hi2_v5_0 and !has_v5_flag) or
                (mc.quant_format.isGgml() and !has_ggml_flag)))
        {
            return error.UnsupportedPackFormat;
        }
        const blob_ext: []const u8 = if (has_v7_pack)
            "hi2v7blob"
        else if (mc.quant_format.isGgml())
            "ggmlblob"
        else if (mc.quant_format.isHi2V6())
            "hi2v6blob"
        else
            "hi2v5blob";

        const offload_moe = cfg.moeOffloadEnabled();
        const gfx_tgt = device.gfxTarget(dev_idx);
        const is_rdna1 = (gfx_tgt >= 100100 and gfx_tgt < 100300);
        const allow_hc_shard = if (std.c.getenv("HIX2_QWEN4_HC_SHARD")) |raw|
            !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
        else if (cfg.hc_sharded_opt) |hs|
            hs
        else
            (offload_moe and (!is_rdna1 or tp_world <= 2));
        const allow_moe_ep = (!offload_moe) and types.Qwen4ShardingPlan.resolveAllowMoeEp(&mc, tp_world);
        const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc, tp_world, tp_rank, .{
            .allow_hc_shard = allow_hc_shard,
            .allow_moe_ep = allow_moe_ep,
        });
        if (tp_rank == 0 and tp_world > 1) {
            std.log.info(
                "qwen4 tp sharding: world={d} moe_ep={} ep_experts={d}/{d} inter_local={d} hc_sharded={}",
                .{ tp_world, sh.moe_ep, sh.n_routed_experts_local, mc.n_routed_experts, sh.inter_local, sh.hc_sharded },
            );
        }

        const num_layers: usize = @intCast(mc.num_hidden_layers);
        const stage = cfg.stage orelse pp_plan.StageSlice.fullModel(@intCast(num_layers));
        try stage.validate(@intCast(num_layers));
        if (offload_moe and !stage.isFullModel(@intCast(num_layers))) {
            return error.Unsupported;
        }
        const has_v7_experts_pack = has_v7_pack and mc.n_routed_experts > 0 and
            (stream.getEntry("L0.moe.e0.w13.hi2v7blob") != null);
        const moe_sh0_plan = sh.moeShardForLayer(&mc, 0);
        const v7_tp_shard_opt: ?Hi2V7MoeTpShard = if (tp_world > 1) .{
            .half_inter = mc.intermediate_size,
            .off = moe_sh0_plan.off,
            .len = moe_sh0_plan.len,
        } else null;
        const stream_moe = offload_moe and (has_v7_experts_pack or (tp_world == 1 and mc.quant_format == .hi2_v5_0));
        var v7_sizes: ?StreamedHi2V7Sizes = if (stream_moe and has_v7_experts_pack)
            (try measureStreamedHi2V7SizesFromStream(
                allocator,
                &stream,
                mapped_pack,
                num_layers,
                @intCast(mc.n_routed_experts),
                v7_tp_shard_opt,
            )) orelse return error.InvalidBlob
        else
            null;
        defer if (v7_sizes) |*s| s.deinit(allocator);
        const streamed_v5_pb: ?[]usize = if (stream_moe and !has_v7_experts_pack)
            (try measureStreamedV5PageBytesFromStream(
                allocator,
                &stream,
                mapped_pack,
                num_layers,
                @intCast(mc.n_routed_experts),
                blob_ext,
            )) orelse return error.InvalidBlob
        else
            null;
        defer if (streamed_v5_pb) |pb| allocator.free(pb);
        const streamed_pb_per_layer: ?[]usize = if (v7_sizes) |s| s.pb_per_layer else streamed_v5_pb;

        const pager_cfg_plan = expert_pager.MoeOffloadConfig{
            .dev_idx = dev_idx,
            .vram_kind = mem_kind,
            .vram_budget_mb = cfg.moe_offload_vram_mb,
            .ram_budget_mb = cfg.moe_offload_ram_mb,
            .vram_slots_per_layer = cfg.moe_offload_vram_slots_per_layer,
            .ram_slots_per_layer = cfg.moe_offload_ram_slots_per_layer,
            .disk_path = cfg.moe_offload_disk_path,
            .ssd_cache_dir = cfg.moe_ssd_cache_dir,
            .ssd_offload = cfg.moe_ssd_offload,
            .non_inclusive = cfg.moe_non_inclusive,
            .min_slots_per_layer = @max(@as(usize, 1), @as(usize, @intCast(mc.allocMoeTopk()))),
            .expert_bytes_per_layer = if (v7_sizes) |s| s.expert_bytes_per_layer else null,
            .lookahead_stage_disk = false,
        };
        const moe_planned_ram_bytes: u64 = if (!offload_moe)
            0
        else
            try computePlannedMoeRamBytesForRank(
                allocator,
                &stream,
                mapped_pack,
                &mc,
                tp_world,
                tp_rank,
                streamed_pb_per_layer,
                pager_cfg_plan,
                sh,
                cfg.moe_offload_ram_slots_per_layer,
            );

        var ple_total_bytes: u64 = 0;
        for (stream.entries) |ent| {
            if (std.mem.indexOf(u8, ent.name, ".ple.ngram.") != null) {
                ple_total_bytes += ent.byte_len;
            }
        }
        const ple_reserved_ram_bytes: u64 =
            moe_planned_ram_bytes +
            @as(u64, cfg.kv_offload_ram_mb) * 1024 * 1024 +
            (if (offload_moe and cfg.moe_offload_disk_path != null) @as(u64, 4) * 1024 * 1024 * 1024 else 0);
        const ple_mode = ngram.resolvePleStorageModeEx(cfg.ple_storage, ple_total_bytes, ple_reserved_ram_bytes);

        const has_mtp_pack = (stream.getEntry("mtp.fc_embedding") != null);
        if (stage.has_head and cfg.speculator_mode == .mtp and cfg.mtp_model_path == null and !has_mtp_pack) {
            return error.MissingMtpWeights;
        }
        const is_full_model = stage.isFullModel(@intCast(num_layers));
        const load_mtp = stage.has_head and ((is_full_model and cfg.speculator_mode == .auto) or cfg.speculator_mode == .mtp) and
            (cfg.mtp_model_path != null or has_mtp_pack);

        const need_embed = stage.has_embed or load_mtp;
        const raw_embed_bytes: usize = @intCast(types.computeEmbedVramBytes(stream.entries));
        const embed_vram_bytes: usize = if (need_embed and cfg.host_embed) raw_embed_bytes else 0;
        const extra_mtp_embed: usize = if (load_mtp and !stage.has_embed) raw_embed_bytes else 0;
        const base_vram_bytes = types.computeWeightVramBytesTpExStageWithMoeBudget(stream.entries, mc.n_routed_experts, offload_moe, tp_world, sh.shard_qsa_kv, sh.hc_sharded, cfg.stage, sh.moeShardBudget(&mc)) +
            computeHcI8OverheadForLayers(&mc, sh, @intCast(stage.layerCount())) +
            extra_mtp_embed +
            (if (load_mtp) types.Qwen4MtpWeights.computeWeightVramBytes(&mc, tp_world) + 64 * 1024 else 0);
        const extra_v7_tbl_bytes: usize = if (has_v7_experts_pack and offload_moe)
            @as(usize, @intCast(stage.layerCount())) * (2 * @as(usize, @intCast(mc.n_routed_experts)) * @sizeOf(types.hi2v7_moe_abi.Hix2Hi2V7MoeExpertEntry) + 512)
        else
            0;
        const vram_bytes = (base_vram_bytes + extra_v7_tbl_bytes) -| embed_vram_bytes;

        var weights_arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
        errdefer weights_arena.deinit(device);

        const layers = try allocator.alloc(types.LayerWeights, num_layers);
        errdefer allocator.free(layers);

        const moe_w13_blobs: ?[][]u8 = if (offload_moe and !stream_moe) try allocator.alloc([]u8, num_layers) else null;
        if (moe_w13_blobs) |b| @memset(b, &.{});
        defer if (moe_w13_blobs) |b| {
            for (b) |sl| if (sl.len > 0) allocator.free(@as([]align(64) u8, @alignCast(sl)));
            allocator.free(b);
        };
        const moe_w2_blobs: ?[][]u8 = if (offload_moe and !stream_moe) try allocator.alloc([]u8, num_layers) else null;
        if (moe_w2_blobs) |b| @memset(b, &.{});
        defer if (moe_w2_blobs) |b| {
            for (b) |sl| if (sl.len > 0) allocator.free(@as([]align(64) u8, @alignCast(sl)));
            allocator.free(b);
        };

        var self = Qwen4Weights{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .sh = sh,
            .mc = mc,
            .stream = stream,
            .mapped_pack = mapped_pack,
            .owned_mmap = owned_mmap_local,
            .ple_storage = ple_mode,
            .ple_total_bytes = ple_total_bytes,
            .weights_arena = weights_arena,
            .is_real_weights = num_layers >= 40,
            .host_embed = cfg.host_embed,
            .embed_row_i8 = undefined,
            .embed_row_scale = undefined,
            .final_hc_norm = undefined,
            .final_hc_down = undefined,
            .final_hc_up = undefined,
            .lm_head = undefined,
            .layers = layers,
            .num_ple_layers = 0,
            .num_gdn_layers = 0,
            .num_qsa_layers = 0,
        };
        stream_owned = false;
        owned_mmap_local = null;
        errdefer if (self.stream) |*s| s.deinit();
        errdefer if (self.owned_mmap) |mm| hix2pack.Hix2PackStream.munmapReadOnly(mm);
        errdefer {
            if (self.expert_pager) |*ep| {
                ep.deinit();
                self.expert_pager = null;
            }
            if (self.q_copy) |qc| {
                device.destroyQueue(qc);
                self.q_copy = null;
            }
        }
        self.profile.open_mmap_ns = elapsedNsSince(t_open0);
        self.has_vision = stage.has_embed and (self.stream.?.getEntry("vis.patch_w") != null);

        if (streamed_pb_per_layer) |pb_per_layer| {
            const qc = try device.createQueue(dev_idx, .normal);
            self.q_copy = qc;
            self.expert_pager = try expert_pager.MoeExpertPager.initStaged(
                allocator,
                device,
                qc,
                num_layers,
                @intCast(mc.n_routed_experts),
                pb_per_layer,
                pager_cfg_plan,
            );
        }

        const t_emb0 = util.nowNs();
        if (stage.has_embed or load_mtp) {
            const emb_i8_ent = self.stream.?.getEntry("embed.row_i8") orelse return error.MissingPackEntry;
            if (emb_i8_ent.ndim != 2 or
                emb_i8_ent.shape[0] < @as(usize, @intCast(mc.vocab_size)) or
                emb_i8_ent.shape[1] != @as(usize, @intCast(mc.hidden_size)))
            {
                return error.ShapeMismatch;
            }
            const emb_scale_ent = self.stream.?.getEntry("embed.row_scale") orelse return error.MissingPackEntry;
            if (emb_scale_ent.ndim != 1 or emb_scale_ent.shape[0] != emb_i8_ent.shape[0]) {
                return error.ShapeMismatch;
            }

            if (cfg.host_embed) {
                if (opts.shared_embed) |se| {
                    self.embed_row_i8 = se.i8_sl;
                    self.embed_row_scale = se.sc_sl;
                } else {
                    const v_i8 = try self.readPackView("embed.row_i8");
                    defer v_i8.deinit(self.allocator);
                    const v_sc = try self.readPackView("embed.row_scale");
                    defer v_sc.deinit(self.allocator);
                    const i8_aligned = std.mem.alignForward(usize, @max(v_i8.bytes.len, 64), 128);
                    const total_host = std.mem.alignForward(usize, i8_aligned + @max(v_sc.bytes.len, 64), 4096);
                    const hbuf = try self.device.allocMem(self.dev_idx, total_host, .host_pinned);
                    errdefer self.device.freeMem(hbuf);
                    try self.device.copyH2D(hbuf, 0, v_i8.bytes);
                    try self.device.copyH2D(hbuf, i8_aligned, v_sc.bytes);
                    self.host_embed_buf = hbuf;
                    self.embed_row_i8 = .{ .va = hbuf.va, .offset = 0, .size = v_i8.bytes.len };
                    self.embed_row_scale = .{ .va = hbuf.va + i8_aligned, .offset = i8_aligned, .size = v_sc.bytes.len };
                }
            } else {
                self.embed_row_i8 = try self.uploadEntry("embed.row_i8");
                self.embed_row_scale = try self.uploadEntry("embed.row_scale");
            }
        } else {
            self.embed_row_i8 = .{ .va = 0, .offset = 0, .size = 0 };
            self.embed_row_scale = .{ .va = 0, .offset = 0, .size = 0 };
        }
        errdefer if (self.host_embed_buf) |hb| {
            self.device.freeMem(hb);
            self.host_embed_buf = null;
        };
        var nbuf: [256]u8 = undefined;
        if (stage.has_head) {
            self.final_hc_norm = try self.uploadEntry("final_hc.norm");
            self.final_hc_down = (try self.uploadHcProjectionWithI8(.down, "final_hc.down", false)).f16_slice;
            self.final_hc_up = (try self.uploadHcProjectionWithI8(.up, "final_hc.up", false)).f16_slice;
            if (self.stream.?.getEntry("lm_head.vocab_v6blob") != null) {
                var vhw = try self.uploadVocabHead(sh);
                const dense_name = try std.fmt.bufPrint(&nbuf, "lm_head.{s}", .{blob_ext});
                if (self.stream.?.getEntry(dense_name) != null) {
                    self.lm_head = try self.sliceQuantBlob(
                        dense_name,
                        .{ .row_shard = .{ .row_lo = sh.lm_block_lo * hi2_v5.ROW_GROUP, .row_count = sh.vocab_local } },
                    );
                    vhw.has_dense_fallback = true;
                } else {
                    self.lm_head = std.mem.zeroes(types.V5WeightHandle);
                }
                self.vocab_lm_head = vhw;
            } else {
                self.lm_head = try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "lm_head.{s}", .{blob_ext}),
                    .{ .row_shard = .{ .row_lo = sh.lm_block_lo * hi2_v5.ROW_GROUP, .row_count = sh.vocab_local } },
                );
                self.vocab_lm_head = null;
            }
        } else {
            self.final_hc_norm = .{ .va = 0, .offset = 0, .size = 0 };
            self.final_hc_down = .{ .va = 0, .offset = 0, .size = 0 };
            self.final_hc_up = .{ .va = 0, .offset = 0, .size = 0 };
            self.lm_head = std.mem.zeroes(types.V5WeightHandle);
            self.vocab_lm_head = null;
        }
        self.profile.embed_lm_ns = elapsedNsSince(t_emb0);

        var loaded_layers: usize = 0;
        errdefer {
            for (self.layers[0..loaded_layers]) |*lw| {
                if (lw.ple) |*p| {
                    allocator.free(p.layer_multipliers);
                    allocator.free(p.ngram_offsets);
                    allocator.free(p.ngram_vocab_sizes);
                    freePleBacking(allocator, p.ngram_backing);
                }
            }
        }

        const n_parts: usize = @intCast(mc.split_ngram_parts);
        const H: usize = @intCast(mc.hidden_size);
        for (0..num_layers) |l| {
            if (!stage.containsLayer(@intCast(l))) {
                self.layers[l] = .{
                    .ple = null,
                    .ple_idx = 0,
                    .attn_hc = std.mem.zeroes(types.LayerHcWeights),
                    .mlp_hc = std.mem.zeroes(types.LayerHcWeights),
                    .attn = .{ .gdn = std.mem.zeroes(types.LayerGdnWeights) },
                    .sub_idx = 0,
                    .moe = std.mem.zeroes(types.LayerMoeWeights),
                };
                self.layers[l].moe.v7_w13 = null;
                self.layers[l].moe.v7_w2 = null;
                loaded_layers = l + 1;
                continue;
            }
            var lw: types.LayerWeights = undefined;
            lw.ple = null;
            lw.ple_idx = 0;

            if (mc.isPleLayer(@intCast(l))) {
                const t_ple0 = util.nowNs();
                const mults = try self.readI64Array(try std.fmt.bufPrint(&nbuf, "L{d}.ple.layer_multipliers", .{l}));
                errdefer allocator.free(mults);
                const offs = try self.readI64Array(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_offsets", .{l}));
                errdefer allocator.free(offs);
                const vszs = try self.readI64Array(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_vocab_sizes", .{l}));
                errdefer allocator.free(vszs);

                const head_dim: u32 = if (mults.len > 0) mc.ple_embed_dim / @as(u32, @intCast(offs.len)) else 128;
                const spec = ngram.computeTableSpec(vszs, @intCast(n_parts), mc.make_ngram_vocab_size_divisible_by, head_dim);

                var backing: types.PleShardBacking = undefined;
                if (tp_rank > 0) {
                    backing = .{ .ram = .{
                        .views = try allocator.alloc(ngram.ShardInt8View, 0),
                        .i8_allocs = try allocator.alloc([]align(64) u8, 0),
                        .scale_allocs = try allocator.alloc([]align(64) u8, 0),
                    } };
                } else if (opts.shared_ple != null and self.num_ple_layers < opts.shared_ple.?.len and opts.shared_ple.?[self.num_ple_layers] == .ram) {
                    const rb = opts.shared_ple.?[self.num_ple_layers].ram;
                    backing = .{ .ram = .{
                        .views = rb.views,
                        .i8_allocs = &.{},
                        .scale_allocs = &.{},
                        .owns_allocs = false,
                    } };
                } else if (ple_mode == .ram) {
                    const sref = &(self.stream.?);
                    const views = try allocator.alloc(ngram.ShardInt8View, n_parts);
                    errdefer allocator.free(views);

                    var can_mmap_ple = (self.mapped_pack != null);
                    if (self.mapped_pack) |mp| {
                        var layer_ple_bytes: u64 = 0;
                        for (0..n_parts) |s| {
                            const i8_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s })) orelse return error.MissingPackEntry;
                            const sc_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s })) orelse return error.MissingPackEntry;
                            if ((sc_ent.byte_len % 2) != 0) return error.CorruptPack;
                            const rows: usize = @intCast(sc_ent.byte_len / 2);
                            if (i8_ent.byte_len != @as(u64, rows) * @as(u64, head_dim)) return error.CorruptPack;
                            const i8_off: usize = @intCast(sref.header.payload_offset + i8_ent.data_offset);
                            const sc_off: usize = @intCast(sref.header.payload_offset + sc_ent.data_offset);
                            if (i8_off + i8_ent.byte_len > mp.len or sc_off + sc_ent.byte_len > mp.len) return error.InvalidPackLayout;
                            const i8_sl = mp[i8_off..][0..@intCast(i8_ent.byte_len)];
                            const sc_sl = mp[sc_off..][0..@intCast(sc_ent.byte_len)];
                            if ((@intFromPtr(sc_sl.ptr) & 1) != 0) {
                                can_mmap_ple = false;
                                break;
                            }
                            views[s] = .{
                                .rows = rows,
                                .row_i8 = @as([*]const i8, @ptrCast(i8_sl.ptr))[0..i8_sl.len],
                                .row_scale_f16 = @as([*]const u16, @ptrCast(@alignCast(sc_sl.ptr)))[0..rows],
                            };
                            layer_ple_bytes += i8_ent.byte_len + sc_ent.byte_len;
                        }
                        if (can_mmap_ple) {
                            prefaultPleShardsParallel(views, layer_ple_bytes);
                            const i8_allocs = try allocator.alloc([]align(64) u8, 0);
                            errdefer allocator.free(i8_allocs);
                            const scale_allocs = try allocator.alloc([]align(64) u8, 0);
                            backing = .{ .ram = .{
                                .views = views,
                                .i8_allocs = i8_allocs,
                                .scale_allocs = scale_allocs,
                            } };
                        }
                    }

                    if (!can_mmap_ple) {
                        const i8_allocs = try allocator.alloc([]align(64) u8, n_parts);
                        errdefer allocator.free(i8_allocs);
                        const scale_allocs = try allocator.alloc([]align(64) u8, n_parts);
                        errdefer allocator.free(scale_allocs);

                        var loaded_shards: usize = 0;
                        errdefer {
                            for (0..loaded_shards) |si| {
                                allocator.free(i8_allocs[si]);
                                allocator.free(scale_allocs[si]);
                            }
                        }

                        const jobs = try allocator.alloc(PleReadJob, n_parts);
                        defer allocator.free(jobs);
                        for (0..n_parts) |s| {
                            const i8_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s })) orelse return error.MissingPackEntry;
                            const sc_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s })) orelse return error.MissingPackEntry;
                            if ((sc_ent.byte_len % 2) != 0) return error.CorruptPack;
                            const rows: usize = @intCast(sc_ent.byte_len / 2);
                            if (i8_ent.byte_len != @as(u64, rows) * @as(u64, head_dim)) return error.CorruptPack;
                            const i8_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(i8_ent.byte_len));
                            errdefer allocator.free(i8_buf);
                            const sc_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(sc_ent.byte_len));
                            i8_allocs[s] = i8_buf;
                            scale_allocs[s] = sc_buf;
                            loaded_shards = s + 1;
                            jobs[s] = .{ .i8_ent = i8_ent, .sc_ent = sc_ent, .i8_buf = i8_buf, .sc_buf = sc_buf };
                            views[s] = .{
                                .rows = rows,
                                .row_i8 = @as([*]const i8, @ptrCast(i8_buf.ptr))[0..i8_buf.len],
                                .row_scale_f16 = @as([*]const u16, @ptrCast(@alignCast(sc_buf.ptr)))[0..rows],
                            };
                        }

                        var rctx = PleReadCtx{ .stream = sref, .jobs = jobs };
                        const max_workers: usize = @min(n_parts, 12);
                        if (max_workers <= 1) {
                            pleReadWorker(&rctx, 0, n_parts);
                        } else {
                            var thrs: [12]?std.Thread = @splat(null);
                            const chunk = (n_parts + max_workers - 1) / max_workers;
                            for (0..max_workers) |wi| {
                                const lo = wi * chunk;
                                if (lo >= n_parts) break;
                                const hi = @min(n_parts, lo + chunk);
                                thrs[wi] = std.Thread.spawn(.{}, pleReadWorker, .{ &rctx, lo, hi }) catch {
                                    pleReadWorker(&rctx, lo, hi);
                                    continue;
                                };
                            }
                            for (thrs) |t_opt| {
                                if (t_opt) |t| t.join();
                            }
                        }
                        if (rctx.err_flag.load(.acquire)) return error.UnexpectedEndOfFile;

                        backing = .{ .ram = .{
                            .views = views,
                            .i8_allocs = i8_allocs,
                            .scale_allocs = scale_allocs,
                        } };
                    }
                } else {
                    const descs = try allocator.alloc(ngram.ShardDiskDesc, n_parts);
                    errdefer allocator.free(descs);
                    const sref = &(self.stream.?);
                    for (0..n_parts) |s| {
                        const i8_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s })) orelse return error.MissingPackEntry;
                        const sc_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s })) orelse return error.MissingPackEntry;
                        if ((sc_ent.byte_len % 2) != 0) return error.CorruptPack;
                        const rows: usize = @intCast(sc_ent.byte_len / 2);
                        if (i8_ent.byte_len != @as(u64, rows) * @as(u64, head_dim)) return error.CorruptPack;
                        descs[s] = .{
                            .rows = rows,
                            .i8_file_off = sref.header.payload_offset + i8_ent.data_offset,
                            .scale_file_off = sref.header.payload_offset + sc_ent.data_offset,
                        };
                    }
                    backing = .{ .disk = descs };
                }
                errdefer freePleBacking(allocator, backing);

                lw.ple = .{
                    .key_proj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.key_proj", .{l})),
                    .value_proj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.value_proj", .{l})),
                    .norm_key = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_key", .{l})),
                    .norm_query = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_query", .{l})),
                    .norm_conv = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_conv", .{l})),
                    .conv1d = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.conv1d", .{l})),
                    .layer_multipliers = mults,
                    .ngram_offsets = offs,
                    .ngram_vocab_sizes = vszs,
                    .ngram_spec = spec,
                    .ngram_backing = backing,
                };
                lw.ple_idx = self.num_ple_layers;
                self.num_ple_layers += 1;
                self.profile.ple_ns += elapsedNsSince(t_ple0);
            }

            const t_hc0 = util.nowNs();
            const attn_hc_down = try self.uploadHcProjectionWithI8(.down, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l}), true);
            const attn_hc_up = try self.uploadHcProjectionWithI8(.up, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l}), true);
            lw.attn_hc = .{
                .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.norm", .{l})),
                .down = attn_hc_down.f16_slice,
                .down_i8 = attn_hc_down.i8_slice,
                .down_sc = attn_hc_down.sc_slice,
                .up = attn_hc_up.f16_slice,
                .up_i8 = attn_hc_up.i8_slice,
                .up_sc = attn_hc_up.sc_slice,
                .inj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l})),
            };
            const mlp_hc_down = try self.uploadHcProjectionWithI8(.down, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l}), true);
            const mlp_hc_up = try self.uploadHcProjectionWithI8(.up, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l}), true);
            lw.mlp_hc = .{
                .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.norm", .{l})),
                .down = mlp_hc_down.f16_slice,
                .down_i8 = mlp_hc_down.i8_slice,
                .down_sc = mlp_hc_down.sc_slice,
                .up = mlp_hc_up.f16_slice,
                .up_i8 = mlp_hc_up.i8_slice,
                .up_sc = mlp_hc_up.sc_slice,
                .inj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l})),
            };
            self.profile.hc_quant_ns += elapsedNsSince(t_hc0);

            const t_attn0 = util.nowNs();
            if (!mc.isFullAttnLayer(@intCast(l))) {
                const qkv_ranges = [_]hi2_v6.RowRange{
                    .{ .row_start = sh.gdn_q_row_off, .row_count = sh.k_dim_local },
                    .{ .row_start = sh.gdn_k_row_off, .row_count = sh.k_dim_local },
                    .{ .row_start = sh.gdn_v_row_off, .row_count = sh.v_dim_local },
                };
                const hv_off: usize = sh.gdn_hv_lo;
                const hv_loc: usize = sh.h_v_local;
                lw.attn = .{ .gdn = .{
                    .qkv = try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.{s}", .{ l, blob_ext }), .{ .row_ranges = &qkv_ranges }),
                    .z = try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.{s}", .{ l, blob_ext }),
                        .{ .row_shard = .{ .row_lo = sh.gdn_z_row_off, .row_count = sh.v_dim_local } },
                    ),
                    .out = try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.{s}", .{ l, blob_ext }), .{ .k_shard = .{ .k_lo = sh.gdn_out_k_lo, .k_slice = sh.v_dim_local } }),
                    .in_proj_a = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l}), hv_off * H * 2, hv_loc * H * 2),
                    .in_proj_b = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l}), hv_off * H * 2, hv_loc * H * 2),
                    .conv1d = try self.uploadGdnConv1dShard(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l}), mc.linear_conv_kernel_dim),
                    .a_log = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l}), hv_off * 4, hv_loc * 4),
                    .dt_bias = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l}), hv_off * 2, hv_loc * 2),
                    .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l})),
                } };
                lw.sub_idx = self.num_gdn_layers;
                self.num_gdn_layers += 1;
            } else {
                const q_name = try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.{s}", .{ l, blob_ext });
                const q_vh = try self.sliceQuantBlob(q_name, .{ .row_shard = .{ .row_lo = sh.qsa_q_row_off, .row_count = sh.qsa_q_rows_local } });
                const k_vh = if (sh.shard_qsa_kv)
                    try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.{s}", .{ l, blob_ext }),
                        .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } },
                    )
                else
                    try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.{s}", .{ l, blob_ext }), .full);
                const v_vh = if (sh.shard_qsa_kv)
                    try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.{s}", .{ l, blob_ext }),
                        .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } },
                    )
                else
                    try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.{s}", .{ l, blob_ext }), .full);

                lw.attn = .{ .qsa = .{
                    .q = q_vh,
                    .k = k_vh,
                    .v = v_vh,
                    .o = try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.{s}", .{ l, blob_ext }), .{ .k_shard = .{ .k_lo = sh.qsa_o_k_lo, .k_slice = sh.qsa_o_k_slice } }),
                    .q_norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q_norm", .{l})),
                    .k_norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k_norm", .{l})),
                    .idx_qk = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_qk", .{l})),
                    .idx_q_ln = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_q_ln", .{l})),
                    .idx_k_ln = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_k_ln", .{l})),
                } };
                lw.sub_idx = self.num_qsa_layers;
                self.num_qsa_layers += 1;
            }
            self.profile.attn_ns += elapsedNsSince(t_attn0);

            self.active_read_ns = &self.profile.moe_read_ns;
            self.active_slice_ns = &self.profile.moe_slice_ns;
            defer {
                self.active_read_ns = null;
                self.active_slice_ns = null;
            }
            const moe_sh = sh.moeShardForLayer(&mc, l);
            const sh_sh = sh.shShardForLayer(&mc, l);

            const has_v7_experts = has_v7_pack and
                (self.stream.?.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.e0.w13.hi2v7blob", .{l})) != null);
            var v7_w13_opt: ?[]hi2_v7_loader.Hi2V7Mat = null;
            var v7_w2_opt: ?[]hi2_v7_loader.Hi2V7Mat = null;
            var v7_w13_tbl: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
            var v7_w2_tbl: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
            errdefer {
                if (v7_w13_opt) |sl| allocator.free(sl);
                if (v7_w2_opt) |sl| allocator.free(sl);
            }

            var v7_paged_w13: ?V5DescsOnlyRes = null;
            var v7_paged_w2: ?V5DescsOnlyRes = null;
            var v7_paged_grouped_opt: ?types.V7PagedGroupedInfo = null;
            if (has_v7_experts and self.expert_pager != null) {
                const layer_ts: ?Hi2V7MoeTpShard = if (tp_world > 1) .{
                    .half_inter = mc.intermediate_size,
                    .off = moe_sh.off,
                    .len = moe_sh.len,
                } else null;
                const n_e: usize = @intCast(mc.n_routed_experts);
                const layouts = try allocator.alloc(expert_pager.Hi2V7ExpertLayout, n_e);
                defer allocator.free(layouts);
                for (0..n_e) |e| {
                    const l13 = (try readHi2V7ExpertSliceLayoutFromStream(&(self.stream.?), self.mapped_pack, l, e, true, layer_ts)) orelse return error.MissingPackEntry;
                    const l2 = (try readHi2V7ExpertSliceLayoutFromStream(&(self.stream.?), self.mapped_pack, l, e, false, layer_ts)) orelse return error.MissingPackEntry;
                    layouts[e] = .{ .w13 = l13, .w2 = l2 };
                }
                const desc_tbl_bytes = n_e * @sizeOf(abi.Hix2Hi2V7Desc);
                const descs13_sl = try self.weights_arena.alloc(desc_tbl_bytes, 256);
                const descs2_sl = try self.weights_arena.alloc(desc_tbl_bytes, 256);
                const zero_descs = try allocator.alloc(u8, desc_tbl_bytes);
                defer allocator.free(zero_descs);
                @memset(zero_descs, 0);
                try self.device.copyH2D(self.weights_arena.buf, descs13_sl.offset, zero_descs);
                try self.device.copyH2D(self.weights_arena.buf, descs2_sl.offset, zero_descs);

                const pack_ctx = Hi2V7PackLayerCopyCtx{
                    .allocator = allocator,
                    .sref = &(self.stream.?),
                    .mm_opt = self.mapped_pack,
                    .layer_idx = l,
                    .tp_shard = layer_ts,
                };
                var ep = &(self.expert_pager.?);
                try ep.stageLayerHi2V7(l, .{
                    .experts = layouts,
                    .copy_ctx = &pack_ctx,
                    .copy_fn = Hi2V7PackLayerCopyCtx.copy,
                });
                ep.attachLayerDescTables(
                    l,
                    self.weights_arena.buf,
                    descs13_sl.offset,
                    self.weights_arena.buf,
                    descs2_sl.offset,
                );

                // Build static `Hix2Hi2V7MoeExpertEntry` tables when no expert carries dynamic
                // per-slot `inv_col_scale` pointers; `post_unrot_scale_va` for OUTER_SVH w2 is
                // updated dynamically by `expert_pager.writeExpertDescs` via `attachLayerV7W2PostUnrotTable`.
                var tbl_ok = (n_e > 0 and (mc.hidden_size % 128) == 0 and (moe_sh.len % 128) == 0);
                var sorted_ok = true;
                var bm128_codecs_ok = true;
                var p3tri_w13_ok = true;
                var p3tri_w2_ok = true;
                var uniform_w13_fwht = true;
                var ref_rot_in: u16 = 0;
                var ref_col_seed: u32 = 0;
                var ref_col_off: u32 = 0;
                var has_w2_col_off = false;
                var has_w13_k_out = false;
                for (layouts, 0..) |ex, e| {
                    const m13 = ex.w13;
                    const m2 = ex.w2;
                    if (m13.k_out > 0) has_w13_k_out = true;
                    if (m2.col_off != 0) has_w2_col_off = true;
                    if (!hi2_v7_loader.isGpuDirectCodec(m13.uniform_cid) or !hi2_v7_loader.isGpuDirectCodec(m2.uniform_cid) or
                        (m13.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0 or (m2.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0 or
                        m13.rot_out != 1 or m13.col_off != 0 or
                        m13.inv_col_scale_len != 0 or m13.fixed_inv_col_scale_va != 0 or
                        m2.k_out != 0 or (m2.rot_out != 1 and m2.rot_out != 128) or
                        m2.inv_col_scale_len != 0 or m2.fixed_inv_col_scale_va != 0 or
                        m13.rot_in == 0 or (m13.rot_in != 128 and m13.rot_in != 256 and m13.rot_in != 512) or (m13.cols % m13.rot_in) != 0 or
                        m2.rot_in == 0 or (m2.rot_in != 128 and m2.rot_in != 256 and m2.rot_in != 512) or (m2.cols % m2.rot_in) != 0)
                    {
                        tbl_ok = false;
                        break;
                    }
                    const c13 = m13.uniform_cid;
                    const c2 = m2.uniform_cid;
                    if (c13 == hi2_v7.V7_DRAFT_U2_CODE_ID or (m13.blk_k != 0 and m13.exp_u4_len != 0) or
                        c2 == hi2_v7.V7_DRAFT_U2_CODE_ID or m2.rot_out != 128 or (m2.blk_k != 0 and m2.exp_u4_len != 0))
                    {
                        sorted_ok = false;
                    }
                    if (!(c13 == 5 or c13 == 6 or c13 == 9 or c13 == 10 or c13 == 17 or c13 == 18 or c13 == 38 or c13 == abi.HIX2_HI2V7_CID_PLAIN8)) {
                        p3tri_w13_ok = false;
                        bm128_codecs_ok = false;
                    }
                    if (!(c2 == 5 or c2 == 6 or c2 == 9 or c2 == 10 or c2 == 17 or c2 == 18 or c2 == 38 or c2 == abi.HIX2_HI2V7_CID_PLAIN8)) {
                        p3tri_w2_ok = false;
                        bm128_codecs_ok = false;
                    }
                    if (e == 0) {
                        ref_rot_in = m13.rot_in;
                        ref_col_seed = m13.col_seed;
                        ref_col_off = m13.col_off;
                    } else if (m13.rot_in != ref_rot_in or m13.col_seed != ref_col_seed or m13.col_off != ref_col_off) {
                        uniform_w13_fwht = false;
                    }
                }
                if (tbl_ok) {
                    const tbl13 = try allocator.alloc(types.hi2v7_moe_abi.Hix2Hi2V7MoeExpertEntry, n_e);
                    defer allocator.free(tbl13);
                    const tbl2 = try allocator.alloc(types.hi2v7_moe_abi.Hix2Hi2V7MoeExpertEntry, n_e);
                    defer allocator.free(tbl2);
                    for (layouts, 0..) |ex, e| {
                        tbl13[e] = .{
                            .desc_va = descs13_sl.va + @as(u64, e) * @sizeOf(abi.Hix2Hi2V7Desc),
                            .inv_col_scale_va = 0,
                            .post_unrot_scale_va = 0,
                            .pad0 = ex.w13.col_off,
                        };
                        tbl2[e] = .{
                            .desc_va = descs2_sl.va + @as(u64, e) * @sizeOf(abi.Hix2Hi2V7Desc),
                            .inv_col_scale_va = 0,
                            .post_unrot_scale_va = 0,
                            .pad0 = ex.w2.col_off,
                        };
                    }
                    v7_w13_tbl = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(tbl13), 256);
                    v7_w2_tbl = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(tbl2), 256);
                    ep.attachLayerV7W2PostUnrotTable(
                        l,
                        self.weights_arena.buf,
                        v7_w2_tbl.offset,
                        @sizeOf(types.hi2v7_moe_abi.Hix2Hi2V7MoeExpertEntry),
                        @offsetOf(types.hi2v7_moe_abi.Hix2Hi2V7MoeExpertEntry, "post_unrot_scale_va"),
                    );
                    v7_paged_grouped_opt = .{
                        .n_exp = @intCast(n_e),
                        .sorted_ok = sorted_ok,
                        .bm128_codecs_ok = bm128_codecs_ok,
                        .p3tri_w13_ok = p3tri_w13_ok,
                        .p3tri_w2_ok = p3tri_w2_ok,
                        .uniform_w13_fwht = uniform_w13_fwht,
                        .w13_rot_in = ref_rot_in,
                        .w13_col_seed = ref_col_seed,
                        .w13_col_off = ref_col_off,
                        .has_w2_col_off = has_w2_col_off,
                        .has_w13_k_out = has_w13_k_out,
                    };
                }

                const d0_13 = ep.getExpertMeta(l, 0).makeDescV7W13(0);
                const d0_2 = ep.getExpertMeta(l, 0).makeDescV7W2(0);
                v7_paged_w13 = .{
                    .handle = .{
                        .version = .v7,
                        .blob = .{ .va = 0, .offset = 0, .size = 0 },
                        .descs = descs13_sl,
                        .desc0 = v5MirrorFromV7Desc(d0_13),
                        .v7_desc0 = d0_13,
                        .num_slices = @intCast(n_e),
                        .needs_pair_quant = false,
                    },
                    .blob_bytes = &.{},
                };
                v7_paged_w2 = .{
                    .handle = .{
                        .version = .v7,
                        .blob = .{ .va = 0, .offset = 0, .size = 0 },
                        .descs = descs2_sl,
                        .desc0 = v5MirrorFromV7Desc(d0_2),
                        .v7_desc0 = d0_2,
                        .num_slices = @intCast(n_e),
                        .needs_pair_quant = false,
                    },
                    .blob_bytes = &.{},
                };
            }

            const w13_res: V5DescsOnlyRes = if (v7_paged_w13) |r|
                r
            else if (has_v7_experts) blk_v7_13: {
                const n_e: usize = @intCast(mc.n_routed_experts);
                const list = try allocator.alloc(hi2_v7_loader.Hi2V7Mat, n_e);
                @memset(list, std.mem.zeroes(hi2_v7_loader.Hi2V7Mat));
                var first_mat: ?hi2_v7_loader.Hi2V7Mat = null;
                for (0..n_e) |e| {
                    if (sh.moe_ep and ((@as(u32, @intCast(e)) % sh.moe_ep_world) != sh.moe_ep_rank)) {
                        continue;
                    }
                    const base = try std.fmt.bufPrint(&nbuf, "L{d}.moe.e{d}.w13", .{ l, e });
                    list[e] = if (self.tp_world == 1 or sh.moe_ep)
                        (try hi2_v7_loader.loadHi2V7FromPack(
                            allocator,
                            self.device,
                            &self.weights_arena,
                            &(self.stream.?),
                            base,
                            2 * mc.intermediate_size,
                            mc.hidden_size,
                        )) orelse return error.MissingPackEntry
                    else blk_tp13: {
                        const blob_name = try std.fmt.bufPrint(&nbuf, "L{d}.moe.e{d}.w13.hi2v7blob", .{ l, e });
                        const v = try self.readPackView(blob_name);
                        defer v.deinit(allocator);
                        const sliced = try hi2_v7.sliceHi2V7BlobSplitHalfRowSharded(allocator, v.bytes, mc.intermediate_size, moe_sh.off, moe_sh.len);
                        defer allocator.free(sliced);
                        const sm_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_scale_mult", .{base});
                        const sm_opt = if (self.stream.?.getEntry(sm_name) != null) try self.readPackView(sm_name) else null;
                        defer if (sm_opt) |sv| sv.deinit(allocator);
                        var sm_sh: ?[]f32 = null;
                        defer if (sm_sh) |sb| allocator.free(sb);
                        if (sm_opt) |sv| {
                            const half: usize = mc.intermediate_size;
                            if (sv.bytes.len != 2 * half * @sizeOf(f32)) return error.InvalidSidecarSize;
                            const out_sm = try allocator.alloc(f32, 2 * moe_sh.len);
                            const row_b = moe_sh.len * @sizeOf(f32);
                            const off0 = moe_sh.off * @sizeOf(f32);
                            const off1 = (half + moe_sh.off) * @sizeOf(f32);
                            @memcpy(std.mem.sliceAsBytes(out_sm[0..moe_sh.len]), sv.bytes[off0 .. off0 + row_b]);
                            @memcpy(std.mem.sliceAsBytes(out_sm[moe_sh.len .. 2 * moe_sh.len]), sv.bytes[off1 .. off1 + row_b]);
                            sm_sh = out_sm;
                        }
                        const ics_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_inv_col_scale", .{base});
                        const ics_opt = if (self.stream.?.getEntry(ics_name) != null) try self.readPackView(ics_name) else null;
                        defer if (ics_opt) |iv| iv.deinit(allocator);
                        var ics_buf: ?[]u16 = null;
                        defer if (ics_buf) |ib| allocator.free(ib);
                        if (ics_opt) |iv| {
                            if (iv.bytes.len != @as(usize, mc.hidden_size) * @sizeOf(u16)) return error.InvalidSidecarSize;
                            const out_ic = try allocator.alloc(u16, mc.hidden_size);
                            @memcpy(std.mem.sliceAsBytes(out_ic), iv.bytes);
                            ics_buf = out_ic;
                        }
                        break :blk_tp13 try hi2_v7_loader.uploadHi2V7Blob(self.device, &self.weights_arena, sliced, .{
                            .qad_scale_mult = sm_sh,
                            .inv_col_scale = ics_buf,
                        }, 2 * moe_sh.len, mc.hidden_size);
                    };
                    if (first_mat == null) first_mat = list[e];
                }
                v7_w13_opt = list;
                const tbl = try allocator.alloc(types.hi2v7_moe_abi.Hix2Hi2V7MoeExpertEntry, n_e);
                defer allocator.free(tbl);
                for (list, 0..) |m, e| {
                    tbl[e] = .{
                        .desc_va = m.desc_va,
                        .inv_col_scale_va = m.inv_col_scale_va,
                        .post_unrot_scale_va = m.post_unrot_scale_va,
                        .pad0 = m.col_off,
                    };
                }
                v7_w13_tbl = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(tbl), 256);
                const m0 = first_mat orelse return error.MissingPackEntry;
                break :blk_v7_13 .{
                    .handle = .{
                        .version = .v7,
                        .blob = .{ .va = m0.codes_va, .offset = 0, .size = 0 },
                        .descs = .{ .va = m0.desc_va, .offset = 0, .size = @sizeOf(abi.Hix2Hi2V7Desc) },
                        .desc0 = v5MirrorFromV7Desc(.{
                            .codes_va = m0.codes_va,
                            .row_scale_va = m0.row_scale_va,
                            .qad_scale_mult_va = m0.qad_scale_mult_va,
                            .exp_u4_va = m0.exp_u4_va,
                            .out_idx_va = m0.out_idx_va,
                            .out_w_va = m0.out_w_va,
                            .out_scale_va = m0.out_scale_va,
                            .draft_scale_va = m0.draft_scale_va,
                            .draft_zp_va = m0.draft_zp_va,
                            .w4nl_lut_words = hi2_v7.packLut16Words(hi2_v7.DEFAULT_W4NL_LUT),
                            .r_total = m0.rows,
                            .k_cols = m0.cols,
                            .n_words = m0.n_words,
                            .flags = m0.flags,
                            .blk_k = m0.blk_k,
                            .rot_in = m0.rot_in,
                            .rot_out = m0.rot_out,
                            .k_out = m0.k_out,
                            .uniform_cid = m0.uniform_cid,
                            .tile_order = 0,
                            .col_seed = m0.col_seed,
                            .row_seed = m0.row_seed,
                            ._pad0 = 0,
                        }),
                        .v7_mat0 = m0,
                        .num_slices = @intCast(n_e),
                        .needs_pair_quant = false,
                    },
                    .blob_bytes = &.{},
                };
            } else if (self.expert_pager != null)
                try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.{s}", .{ l, blob_ext }), .w13, moe_sh.off, moe_sh.len)
            else if (offload_moe) blk: {
                const r = try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.{s}", .{ l, blob_ext }), .w13, moe_sh.off, moe_sh.len);
                moe_w13_blobs.?[l] = r.blob_bytes;
                break :blk r;
            } else .{
                .handle = if (sh.moe_ep)
                    try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.{s}", .{ l, blob_ext }),
                        .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } },
                    )
                else
                    try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.{s}", .{ l, blob_ext }),
                        .{ .split_half_row_shard = .{ .half_rows = mc.intermediate_size, .part_off = moe_sh.off, .part_len = moe_sh.len } },
                    ),
                .blob_bytes = &.{},
            };
            defer if (moe_w13_blobs == null and w13_res.blob_bytes.len > 0) allocator.free(w13_res.blob_bytes);

            const w2_res: V5DescsOnlyRes = if (v7_paged_w2) |r|
                r
            else if (has_v7_experts) blk_v7_2: {
                const n_e: usize = @intCast(mc.n_routed_experts);
                const list = try allocator.alloc(hi2_v7_loader.Hi2V7Mat, n_e);
                @memset(list, std.mem.zeroes(hi2_v7_loader.Hi2V7Mat));
                var first_mat: ?hi2_v7_loader.Hi2V7Mat = null;
                for (0..n_e) |e| {
                    if (sh.moe_ep and ((@as(u32, @intCast(e)) % sh.moe_ep_world) != sh.moe_ep_rank)) {
                        continue;
                    }
                    const base = try std.fmt.bufPrint(&nbuf, "L{d}.moe.e{d}.w2", .{ l, e });
                    list[e] = if (self.tp_world == 1 or sh.moe_ep)
                        (try hi2_v7_loader.loadHi2V7FromPack(
                            allocator,
                            self.device,
                            &self.weights_arena,
                            &(self.stream.?),
                            base,
                            mc.hidden_size,
                            mc.intermediate_size,
                        )) orelse return error.MissingPackEntry
                    else blk_tp2: {
                        const blob_name = try std.fmt.bufPrint(&nbuf, "L{d}.moe.e{d}.w2.hi2v7blob", .{ l, e });
                        const v = try self.readPackView(blob_name);
                        defer v.deinit(allocator);
                        const sliced = try hi2_v7.sliceHi2V7BlobKShard(allocator, v.bytes, moe_sh.off, moe_sh.len);
                        defer allocator.free(sliced);
                        const sm_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_scale_mult", .{base});
                        const sm_opt = if (self.stream.?.getEntry(sm_name) != null) try self.readPackView(sm_name) else null;
                        defer if (sm_opt) |sv| sv.deinit(allocator);
                        var sm_buf: ?[]f32 = null;
                        defer if (sm_buf) |sb| allocator.free(sb);
                        if (sm_opt) |sv| {
                            if (sv.bytes.len != @as(usize, mc.hidden_size) * @sizeOf(f32)) return error.InvalidSidecarSize;
                            const out_sm = try allocator.alloc(f32, mc.hidden_size);
                            @memcpy(std.mem.sliceAsBytes(out_sm), sv.bytes);
                            sm_buf = out_sm;
                        }
                        const ics_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_inv_col_scale", .{base});
                        const ics_opt = if (self.stream.?.getEntry(ics_name) != null) try self.readPackView(ics_name) else null;
                        defer if (ics_opt) |iv| iv.deinit(allocator);
                        var ics_sh: ?[]u16 = null;
                        defer if (ics_sh) |ib| allocator.free(ib);
                        if (ics_opt) |iv| {
                            if (iv.bytes.len != @as(usize, mc.intermediate_size) * @sizeOf(u16)) return error.InvalidSidecarSize;
                            const out_ic = try allocator.alloc(u16, moe_sh.len);
                            const off_b = moe_sh.off * @sizeOf(u16);
                            @memcpy(std.mem.sliceAsBytes(out_ic), iv.bytes[off_b .. off_b + moe_sh.len * @sizeOf(u16)]);
                            ics_sh = out_ic;
                        }
                        break :blk_tp2 try hi2_v7_loader.uploadHi2V7Blob(self.device, &self.weights_arena, sliced, .{
                            .qad_scale_mult = sm_buf,
                            .inv_col_scale = ics_sh,
                        }, mc.hidden_size, moe_sh.len);
                    };
                    if (first_mat == null) first_mat = list[e];
                }
                v7_w2_opt = list;
                const tbl = try allocator.alloc(types.hi2v7_moe_abi.Hix2Hi2V7MoeExpertEntry, n_e);
                defer allocator.free(tbl);
                for (list, 0..) |m, e| {
                    tbl[e] = .{
                        .desc_va = m.desc_va,
                        .inv_col_scale_va = m.inv_col_scale_va,
                        .post_unrot_scale_va = m.post_unrot_scale_va,
                        .pad0 = m.col_off,
                    };
                }
                v7_w2_tbl = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(tbl), 256);
                const m0 = first_mat orelse return error.MissingPackEntry;
                break :blk_v7_2 .{
                    .handle = .{
                        .version = .v7,
                        .blob = .{ .va = m0.codes_va, .offset = 0, .size = 0 },
                        .descs = .{ .va = m0.desc_va, .offset = 0, .size = @sizeOf(abi.Hix2Hi2V7Desc) },
                        .desc0 = v5MirrorFromV7Desc(.{
                            .codes_va = m0.codes_va,
                            .row_scale_va = m0.row_scale_va,
                            .qad_scale_mult_va = m0.qad_scale_mult_va,
                            .exp_u4_va = m0.exp_u4_va,
                            .out_idx_va = m0.out_idx_va,
                            .out_w_va = m0.out_w_va,
                            .out_scale_va = m0.out_scale_va,
                            .draft_scale_va = m0.draft_scale_va,
                            .draft_zp_va = m0.draft_zp_va,
                            .w4nl_lut_words = hi2_v7.packLut16Words(hi2_v7.DEFAULT_W4NL_LUT),
                            .r_total = m0.rows,
                            .k_cols = m0.cols,
                            .n_words = m0.n_words,
                            .flags = m0.flags,
                            .blk_k = m0.blk_k,
                            .rot_in = m0.rot_in,
                            .rot_out = m0.rot_out,
                            .k_out = m0.k_out,
                            .uniform_cid = m0.uniform_cid,
                            .tile_order = 0,
                            .col_seed = m0.col_seed,
                            .row_seed = m0.row_seed,
                            ._pad0 = 0,
                        }),
                        .v7_mat0 = m0,
                        .num_slices = @intCast(n_e),
                        .needs_pair_quant = false,
                    },
                    .blob_bytes = &.{},
                };
            } else if (self.expert_pager != null)
                try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.{s}", .{ l, blob_ext }), .w2, moe_sh.off, moe_sh.len)
            else if (offload_moe) blk: {
                const r = try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.{s}", .{ l, blob_ext }), .w2, moe_sh.off, moe_sh.len);
                moe_w2_blobs.?[l] = r.blob_bytes;
                break :blk r;
            } else .{
                .handle = if (sh.moe_ep)
                    try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.{s}", .{ l, blob_ext }),
                        .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } },
                    )
                else
                    try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.{s}", .{ l, blob_ext }),
                        .{ .k_shard = .{ .k_lo = moe_sh.off, .k_slice = moe_sh.len } },
                    ),
                .blob_bytes = &.{},
            };
            defer if (moe_w2_blobs == null and w2_res.blob_bytes.len > 0) allocator.free(w2_res.blob_bytes);

            if (self.expert_pager) |*ep| {
                if (!has_v7_experts) {
                    try ep.stageLayer(l, w13_res.blob_bytes, w2_res.blob_bytes);
                    ep.attachLayerDescTables(
                        l,
                        self.weights_arena.buf,
                        w13_res.handle.descs.offset,
                        self.weights_arena.buf,
                        w2_res.handle.descs.offset,
                    );
                }
            }

            if (has_v7_pack) self.has_hi2v7 = true;
            lw.moe = .{
                .gate = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l})),
                .sh_gate_w = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l})),
                .w13 = w13_res.handle,
                .w2 = w2_res.handle,
                .v7_w13 = v7_w13_opt,
                .v7_w2 = v7_w2_opt,
                .v7_w13_tbl = v7_w13_tbl,
                .v7_w2_tbl = v7_w2_tbl,
                .v7_paged_grouped = v7_paged_grouped_opt,
                .sh_gate = try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.{s}", .{ l, blob_ext }),
                    .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } },
                ),
                .sh_up = try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.{s}", .{ l, blob_ext }),
                    .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } },
                ),
                .sh_down = try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.{s}", .{ l, blob_ext }),
                    .{ .k_shard = .{ .k_lo = sh_sh.off, .k_slice = sh_sh.len } },
                ),
                .inter_local = moe_sh.len,
                .w13_part_off = moe_sh.off,
                .sh_inter_local = sh_sh.len,
            };
            self.active_read_ns = null;
            self.active_slice_ns = null;

            self.layers[l] = lw;
            loaded_layers = l + 1;
        }

        if (load_mtp) {
            const t_mtp0 = util.nowNs();
            defer self.profile.mtp_ns = elapsedNsSince(t_mtp0);
            var mtp_src_opt: ?st_dir.MtpTensorSource = if (cfg.mtp_model_path) |mp|
                try st_dir.MtpTensorSource.open(allocator, mp)
            else
                null;
            defer if (mtp_src_opt) |*ms| ms.deinit();
            const ms_ptr: ?*st_dir.MtpTensorSource = if (mtp_src_opt) |*ms| ms else null;

            const HC_mtp: usize = @intCast(mc.hc_count);
            const HCH_mtp: usize = HC_mtp * H;
            const R_hc_mtp: usize = @intCast(mc.hc_lowrank);
            const h_q_mtp: usize = @intCast(mc.num_attention_heads);
            const h_kv_mtp: usize = @intCast(mc.num_key_value_heads);
            const D_mtp: usize = @intCast(mc.head_dim);
            const i_h_mtp: usize = @intCast(mc.indexer_n_heads);
            const i_d_mtp: usize = @intCast(mc.indexer_head_dim);
            const n_exp_mtp: usize = @intCast(mc.n_routed_experts);
            const inter_mtp: usize = @intCast(mc.intermediate_size);
            const sh_inter_mtp: usize = @intCast(mc.shared_expert_intermediate_size);

            self.mtp = .{
                .pre_fc_norm_embedding = try self.uploadMtpTensor(ms_ptr, "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding", H),
                .pre_fc_norm_hidden = try self.uploadMtpTensor(ms_ptr, "mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden", HCH_mtp),
                .fc_embedding = try self.uploadMtpTensorW8(ms_ptr, "mtp.fc_embedding.weight", "mtp.fc_embedding", H, H),
                .fc_hidden = try self.uploadMtpTensorW8(ms_ptr, "mtp.fc_hidden.weight", "mtp.fc_hidden", H, H),
                .final_hc = .{
                    .norm = try self.uploadMtpTensor(ms_ptr, "mtp.hyper_connection_mixer.hc_norm.weight", "mtp.final_hc.norm", HCH_mtp),
                    .down = try self.uploadMtpTensor(ms_ptr, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", "mtp.final_hc.down", R_hc_mtp * HCH_mtp),
                    .up = try self.uploadMtpTensor(ms_ptr, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", "mtp.final_hc.up", HCH_mtp * R_hc_mtp),
                    .inj = .{ .va = 0, .offset = 0, .size = 0 },
                },
                .attn_hc = .{
                    .norm = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", "mtp.L0.attn_hc.norm", HCH_mtp),
                    .down = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "mtp.L0.attn_hc.down", R_hc_mtp * HCH_mtp),
                    .up = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "mtp.L0.attn_hc.up", HCH_mtp * R_hc_mtp),
                    .inj = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "mtp.L0.attn_hc.inj", HC_mtp * HCH_mtp),
                },
                .mlp_hc = .{
                    .norm = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "mtp.L0.mlp_hc.norm", HCH_mtp),
                    .down = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", "mtp.L0.mlp_hc.down", R_hc_mtp * HCH_mtp),
                    .up = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "mtp.L0.mlp_hc.up", HCH_mtp * R_hc_mtp),
                    .inj = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", "mtp.L0.mlp_hc.inj", HC_mtp * HCH_mtp),
                },
                .q_proj = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.self_attn.q_proj.weight", "mtp.L0.qsa.q", 2 * h_q_mtp * D_mtp, H, sh.qsa_q_row_off, sh.qsa_q_rows_local),
                .k_proj = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.self_attn.k_proj.weight", "mtp.L0.qsa.k", h_kv_mtp * D_mtp, H, sh.qsa_kv_row_off, sh.qsa_kv_rows_local),
                .v_proj = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.self_attn.v_proj.weight", "mtp.L0.qsa.v", h_kv_mtp * D_mtp, H, sh.qsa_kv_row_off, sh.qsa_kv_rows_local),
                .o_proj = try self.uploadMtpTensorColSliceW8(ms_ptr, "mtp.layers.0.self_attn.o_proj.weight", "mtp.L0.qsa.o", H, h_q_mtp * D_mtp, sh.qsa_o_k_lo, sh.qsa_o_k_slice),
                .q_norm = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.self_attn.q_norm.weight", "mtp.L0.qsa.q_norm", D_mtp),
                .k_norm = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.self_attn.k_norm.weight", "mtp.L0.qsa.k_norm", D_mtp),
                .idx_qk = try self.uploadMtpTensorW8(ms_ptr, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", "mtp.L0.qsa.idx_qk", (i_h_mtp + 1) * i_d_mtp, H),
                .idx_q_ln = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", "mtp.L0.qsa.idx_q_ln", i_d_mtp),
                .idx_k_ln = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", "mtp.L0.qsa.idx_k_ln", i_d_mtp),
                .moe_gate = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp.gate.weight", "mtp.L0.moe.gate", n_exp_mtp * H),
                .sh_gate_w = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp.shared_expert_gate.weight", "mtp.L0.moe.sh_gate_w", H),
                .sh_gate = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", "mtp.L0.moe.sh_gate", sh_inter_mtp, H, sh.moe_sh_off, sh.sh_inter_local),
                .sh_up = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.mlp.shared_expert.up_proj.weight", "mtp.L0.moe.sh_up", sh_inter_mtp, H, sh.moe_sh_off, sh.sh_inter_local),
                .sh_down = try self.uploadMtpTensorColSliceW8(ms_ptr, "mtp.layers.0.mlp.shared_expert.down_proj.weight", "mtp.L0.moe.sh_down", H, sh_inter_mtp, sh.moe_sh_off, sh.sh_inter_local),
                .experts_w13 = try self.uploadMtpExpertsW13W8(ms_ptr, n_exp_mtp, inter_mtp, H, sh.tp_moe_off, sh.tp_inter_local),
                .experts_w2 = try self.uploadMtpExpertsW2W8(ms_ptr, n_exp_mtp, H, inter_mtp, sh.tp_moe_off, sh.tp_inter_local),
                .lm_head_q4 = try self.buildQ4ShadowLmHead(),
            };
        }

        if (offload_moe and self.expert_pager == null) {
            const qc: hal.QueueHandle = try device.createQueue(dev_idx, .normal);
            self.q_copy = qc;
            errdefer {
                device.destroyQueue(qc);
                self.q_copy = null;
            }
            var ep = try expert_pager.MoeExpertPager.initFromBlobs(
                allocator,
                device,
                qc,
                moe_w13_blobs.?,
                moe_w2_blobs.?,
                .{
                    .dev_idx = dev_idx,
                    .vram_kind = mem_kind,
                    .vram_budget_mb = cfg.moe_offload_vram_mb,
                    .ram_budget_mb = cfg.moe_offload_ram_mb,
                    .vram_slots_per_layer = cfg.moe_offload_vram_slots_per_layer,
                    .ram_slots_per_layer = cfg.moe_offload_ram_slots_per_layer,
                    .disk_path = cfg.moe_offload_disk_path,
                    .ssd_cache_dir = cfg.moe_ssd_cache_dir,
                    .ssd_offload = cfg.moe_ssd_offload,
                    .non_inclusive = cfg.moe_non_inclusive,
                    .min_slots_per_layer = @max(@as(usize, 1), @as(usize, @intCast(mc.allocMoeTopk()))),
                    .lookahead_stage_disk = false,
                },
            );
            errdefer ep.deinit();
            for (0..num_layers) |l| {
                if (!stage.containsLayer(@intCast(l))) continue;
                ep.attachLayerDescTables(
                    l,
                    self.weights_arena.buf,
                    self.layers[l].moe.w13.descs.offset,
                    self.weights_arena.buf,
                    self.layers[l].moe.w2.descs.offset,
                );
            }
            self.expert_pager = ep;
        }

        if (self.ple_storage == .ram or self.num_ple_layers == 0 or tp_rank > 0) {
            if (self.stream) |*s| s.deinit();
            self.stream = null;
        }
        if (self.num_ple_layers == 0 or tp_rank > 0 or self.ple_storage != .ram) {
            if (self.owned_mmap) |mm| {
                hix2pack.Hix2PackStream.munmapReadOnly(mm);
                self.owned_mmap = null;
            }
            self.mapped_pack = null;
        }
        self.profile.rank_total_ns = elapsedNsSince(t_total0);
        if (self.is_real_weights or std.c.getenv("HIX2_LOAD_PROF") != null) {
            const ns_to_ms = 1.0 / 1_000_000.0;
            std.log.info(
                "load_profile rank={d}/{d} mmap={} drop_cache={} total={d:.1}ms open_mmap={d:.1}ms embed_lm={d:.1}ms ple={d:.1}ms hc={d:.1}ms attn={d:.1}ms moe_read={d:.1}ms moe_slice={d:.1}ms upload={d:.1}ms ({d:.2}GiB)",
                .{
                    tp_rank,
                    tp_world,
                    self.mapped_pack != null,
                    drop_page_cache_val,
                    @as(f64, @floatFromInt(self.profile.rank_total_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.open_mmap_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.embed_lm_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.ple_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.hc_quant_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.attn_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.moe_read_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.moe_slice_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.upload_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.upload_bytes)) / (1024.0 * 1024.0 * 1024.0),
                },
            );
        }

        return self;
    }

    pub fn deinit(self: *Qwen4Weights) void {
        if (self.expert_pager) |*ep| {
            ep.deinit();
            self.expert_pager = null;
        }
        if (self.q_copy) |qc| {
            self.device.destroyQueue(qc);
            self.q_copy = null;
        }
        for (self.layers) |*lw| {
            if (lw.moe.v7_w13) |sl| self.allocator.free(sl);
            if (lw.moe.v7_w2) |sl| self.allocator.free(sl);
            if (lw.ple) |*p| {
                self.allocator.free(p.layer_multipliers);
                self.allocator.free(p.ngram_offsets);
                self.allocator.free(p.ngram_vocab_sizes);
                freePleBacking(self.allocator, p.ngram_backing);
            }
        }
        self.allocator.free(self.layers);
        if (self.host_embed_buf) |hb| {
            self.device.freeMem(hb);
            self.host_embed_buf = null;
        }
        self.weights_arena.deinit(self.device);
        for (self.ple_fds) |pfd| util.closeFd(pfd);
        if (self.ple_fds.len > 0) self.allocator.free(self.ple_fds);
        if (self.stream) |*s| s.deinit();
        if (self.owned_mmap) |mm| {
            hix2pack.Hix2PackStream.munmapReadOnly(mm);
            self.owned_mmap = null;
        }
        self.mapped_pack = null;
    }
};

pub const Qwen4PrefixSnapshot = struct {
    prefix_tokens: usize = 0,
    comp_bytes: usize = 0,
    ple_states: [][]u8 = &.{},
    gdn_cstates: [][]u8 = &.{},
    gdn_rstates: [][]u8 = &.{},
    qsa_rings: [][]u8 = &.{},
    qsa_comps: [][]u8 = &.{},

    fn allocAndCopyArr(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        arena: *const arena_mod.VramArena,
        slices: []const arena_mod.VramSlice,
        cap_bytes: ?usize,
    ) ![][]u8 {
        const out = try allocator.alloc([]u8, slices.len);
        var n_init: usize = 0;
        errdefer {
            for (0..n_init) |i| allocator.free(out[i]);
            allocator.free(out);
        }
        for (slices, 0..) |slc, i| {
            const sz = if (cap_bytes) |cb| @min(slc.size, cb) else slc.size;
            const buf = try allocator.alloc(u8, sz);
            errdefer allocator.free(buf);
            if (sz > 0) {
                try arena.copyOut(device, buf, .{ .va = slc.va, .offset = slc.offset, .size = sz });
            }
            out[i] = buf;
            n_init = i + 1;
        }
        return out;
    }

    fn freeArr(allocator: std.mem.Allocator, arr: [][]u8) void {
        for (arr) |b| allocator.free(b);
        if (arr.len > 0) allocator.free(arr);
    }

    pub fn compBytesForPrefix(mc: *const model_config.ModelConfig, prefix_tokens: usize) usize {
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
        const i_d: usize = @intCast(mc.indexer_head_dim);
        return (prefix_tokens / i_comp) * i_d * 2;
    }

    pub fn saveFromArenaSlot(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mc: *const model_config.ModelConfig,
        state_arena: *const arena_mod.VramArena,
        sl: *const types.Qwen4SeqSlot,
        prefix_tokens: usize,
    ) !Qwen4PrefixSnapshot {
        const comp_bytes = compBytesForPrefix(mc, prefix_tokens);
        const ple = try allocAndCopyArr(allocator, device, state_arena, sl.ple_conv_state, null);
        errdefer freeArr(allocator, ple);
        const gdc = try allocAndCopyArr(allocator, device, state_arena, sl.gdn_conv_state, null);
        errdefer freeArr(allocator, gdc);
        const gdr = try allocAndCopyArr(allocator, device, state_arena, sl.gdn_rec_state, null);
        errdefer freeArr(allocator, gdr);
        const qr = try allocAndCopyArr(allocator, device, state_arena, sl.qsa_idx_k_ring, null);
        errdefer freeArr(allocator, qr);
        const qc = try allocAndCopyArr(allocator, device, state_arena, sl.qsa_idx_k_comp, comp_bytes);
        return .{
            .prefix_tokens = prefix_tokens,
            .comp_bytes = comp_bytes,
            .ple_states = ple,
            .gdn_cstates = gdc,
            .gdn_rstates = gdr,
            .qsa_rings = qr,
            .qsa_comps = qc,
        };
    }

    pub fn restoreToArenaSlot(
        self: *const Qwen4PrefixSnapshot,
        device: hal.DeviceHAL,
        state_arena: *const arena_mod.VramArena,
        sl: *const types.Qwen4SeqSlot,
    ) !void {
        for (self.ple_states, 0..) |b, i| try state_arena.copyIn(device, sl.ple_conv_state[i], b);
        for (self.gdn_cstates, 0..) |b, i| try state_arena.copyIn(device, sl.gdn_conv_state[i], b);
        for (self.gdn_rstates, 0..) |b, i| try state_arena.copyIn(device, sl.gdn_rec_state[i], b);
        for (self.qsa_rings, 0..) |b, i| try state_arena.copyIn(device, sl.qsa_idx_k_ring[i], b);
        for (self.qsa_comps, 0..) |b, i| {
            if (b.len > 0) {
                const dst = sl.qsa_idx_k_comp[i];
                try state_arena.copyIn(device, .{ .va = dst.va, .offset = dst.offset, .size = b.len }, b);
            }
        }
    }

    pub fn deinit(self: *Qwen4PrefixSnapshot, allocator: std.mem.Allocator) void {
        freeArr(allocator, self.ple_states);
        freeArr(allocator, self.gdn_cstates);
        freeArr(allocator, self.gdn_rstates);
        freeArr(allocator, self.qsa_rings);
        freeArr(allocator, self.qsa_comps);
        self.* = .{};
    }
};

/// Async VRAM-to-VRAM prefix snapshot engine using `hix2_batch_copy_u32` on a rank's
/// in-order compute queue (`rk.q`). Keeps zero PCIe BAR reads on capture/restore whenever
/// `snap_pool_buf` fits in VRAM, falling back to `Qwen4PrefixSnapshot` only on OOM.
pub const VramQwen4PrefixSnapshot = struct {
    pool_buf: hal.GpuBuf,
    descs_buf: hal.GpuBuf,
    slot_stride: usize,
    descs_per_slot: usize,
    num_slots: usize,
    max_comp_bytes: usize,
    ring_cap: usize,
    ring_cursor: usize = 0,

    pub const PoolEstimate = struct {
        full_bytes: u64,
        fit_bytes: u64,
        slot_stride_full: u64,
    };

    pub fn estimatePoolBytesTp(
        mc: *const model_config.ModelConfig,
        num_ple: usize,
        num_gdn: usize,
        num_qsa: usize,
        max_seq: usize,
        snap_n: usize,
        tp_world: u32,
    ) PoolEstimate {
        if (num_qsa == 0 or snap_n == 0) return .{ .full_bytes = 0, .fit_bytes = 0, .slot_stride_full = 0 };
        const sh = types.Qwen4ShardingPlan.init(mc, tp_world, 0) catch types.Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
        const H: usize = @intCast(mc.hidden_size);
        const HC: usize = @intCast(mc.hc_count);
        const HCH: usize = HC * H;
        const c_gdn: usize = @intCast(sh.c_gdn_local);
        const h_v: usize = @intCast(sh.h_v_local);
        const d_k: usize = @intCast(sh.d_k);
        const d_v: usize = @intCast(sh.d_v);
        const i_d: usize = @intCast(mc.indexer_head_dim);
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
        const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) -| 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
        const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) -| 1);

        const ple_st_sz = HCH * ple_k_m1_dil * 2;
        const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
        const gdn_rec_sz = h_v * d_v * d_k * 4;
        const qsa_ring_sz = i_comp * i_d * 2;
        const fixed_stride: u64 = @intCast(num_ple * std.mem.alignForward(usize, ple_st_sz, 256) +
            num_gdn * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256)) +
            num_qsa * std.mem.alignForward(usize, qsa_ring_sz, 256));

        const comp_full = ((max_seq + i_comp - 1) / i_comp) * i_d * 2;
        const fit_seq: usize = @min(max_seq, @as(usize, 65536));
        const comp_fit = ((fit_seq + i_comp - 1) / i_comp) * i_d * 2;

        const stride_full = fixed_stride + @as(u64, num_qsa * std.mem.alignForward(usize, comp_full, 256));
        const stride_fit = fixed_stride + @as(u64, num_qsa * std.mem.alignForward(usize, comp_fit, 256));
        const n64: u64 = @intCast(snap_n);
        return .{
            .full_bytes = n64 * stride_full,
            .fit_bytes = n64 * stride_fit,
            .slot_stride_full = stride_full,
        };
    }

    pub fn tryInit(
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        snap_n: usize,
        slot_stride: usize,
        descs_per_slot: usize,
        max_active_seqs: usize,
    ) ?VramQwen4PrefixSnapshot {
        return tryInitWithComp(device, dev_idx, mem_kind, snap_n, slot_stride, std.math.maxInt(usize), descs_per_slot, max_active_seqs);
    }

    fn tryInitWithComp(
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        snap_n: usize,
        slot_stride: usize,
        max_comp_bytes: usize,
        descs_per_slot: usize,
        max_active_seqs: usize,
    ) ?VramQwen4PrefixSnapshot {
        if (snap_n == 0 or slot_stride == 0 or descs_per_slot == 0) return null;
        const pool_bytes = snap_n * slot_stride;
        const pool_buf = device.allocMem(dev_idx, pool_bytes, mem_kind) catch return null;
        const ring_cap = @max(snap_n * 2 + 8, max_active_seqs * 4 + 8);
        const descs_buf = device.allocMem(
            dev_idx,
            ring_cap * descs_per_slot * @sizeOf(abi.Hix2BatchCopyDesc),
            .host_pinned,
        ) catch {
            device.freeMem(pool_buf);
            return null;
        };
        if (descs_buf.host_ptr == null) {
            device.freeMem(descs_buf);
            device.freeMem(pool_buf);
            return null;
        }
        return .{
            .pool_buf = pool_buf,
            .descs_buf = descs_buf,
            .slot_stride = slot_stride,
            .descs_per_slot = descs_per_slot,
            .num_slots = snap_n,
            .max_comp_bytes = max_comp_bytes,
            .ring_cap = ring_cap,
        };
    }

    /// Attempts full VRAM snapshot pool first, then right-sizes `max_comp_bytes` and
    /// `num_slots` on OOM so tight-VRAM GPUs keep VRAM-to-VRAM snapshots without falling
    /// back to synchronous PCIe BAR `copyD2H`.
    pub fn tryInitFit(
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        snap_n: usize,
        fixed_stride: usize,
        num_qsa_layers: usize,
        full_comp_sz: usize,
        descs_per_slot: usize,
        max_active_seqs: usize,
    ) ?VramQwen4PrefixSnapshot {
        if (snap_n == 0 or descs_per_slot == 0) return null;
        const comp_candidates = [_]usize{
            full_comp_sz,
            std.mem.alignForward(usize, full_comp_sz / 2, 256),
            std.mem.alignForward(usize, full_comp_sz / 4, 256),
            std.mem.alignForward(usize, full_comp_sz / 8, 256),
        };
        for (comp_candidates) |c_raw| {
            const c_cap = @min(full_comp_sz, c_raw);
            const stride = fixed_stride + num_qsa_layers * std.mem.alignForward(usize, c_cap, 256);
            if (tryInitWithComp(device, dev_idx, mem_kind, snap_n, stride, c_cap, descs_per_slot, max_active_seqs)) |vs| {
                return vs;
            }
        }
        var n = snap_n / 2;
        const small_comp = @min(full_comp_sz, std.mem.alignForward(usize, full_comp_sz / 4, 256));
        const small_stride = fixed_stride + num_qsa_layers * std.mem.alignForward(usize, small_comp, 256);
        while (n >= 2) : (n /= 2) {
            if (tryInitWithComp(device, dev_idx, mem_kind, n, small_stride, small_comp, descs_per_slot, max_active_seqs)) |vs| {
                return vs;
            }
        }
        return null;
    }

    pub fn deinit(self: *VramQwen4PrefixSnapshot, device: hal.DeviceHAL) void {
        device.freeMem(self.descs_buf);
        device.freeMem(self.pool_buf);
    }

    pub fn buildSlotCopyDescs(
        sl: *const types.Qwen4SeqSlot,
        snap_base_va: u64,
        comp_bytes: usize,
        is_save: bool,
        out_descs: []abi.Hix2BatchCopyDesc,
    ) usize {
        return buildSlotCopyDescsBounded(sl, snap_base_va, comp_bytes, std.math.maxInt(usize), is_save, out_descs);
    }

    pub fn buildSlotCopyDescsBounded(
        sl: *const types.Qwen4SeqSlot,
        snap_base_va: u64,
        comp_bytes: usize,
        max_comp_bytes: usize,
        is_save: bool,
        out_descs: []abi.Hix2BatchCopyDesc,
    ) usize {
        var n_descs: usize = 0;
        var off: usize = 0;
        const fixed_groups = [_][]const arena_mod.VramSlice{
            sl.ple_conv_state,
            sl.gdn_conv_state,
            sl.gdn_rec_state,
            sl.qsa_idx_k_ring,
        };
        for (fixed_groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) {
                    const snap_va = snap_base_va + off;
                    out_descs[n_descs] = .{
                        .src_va = if (is_save) s.va else snap_va,
                        .dst_va = if (is_save) snap_va else s.va,
                        .count_u32 = @intCast(s.size / 4),
                        .pad = 0,
                    };
                    n_descs += 1;
                }
                off += std.mem.alignForward(usize, s.size, 256);
            }
        }
        for (sl.qsa_idx_k_comp) |s| {
            const cap = @min(s.size, max_comp_bytes);
            const copy_bytes = @min(cap, comp_bytes);
            if (copy_bytes > 0) {
                const snap_va = snap_base_va + off;
                out_descs[n_descs] = .{
                    .src_va = if (is_save) s.va else snap_va,
                    .dst_va = if (is_save) snap_va else s.va,
                    .count_u32 = @intCast(copy_bytes / 4),
                    .pad = 0,
                };
                n_descs += 1;
            }
            off += std.mem.alignForward(usize, cap, 256);
        }
        return n_descs;
    }

    pub fn submitSlotCopyAsync(
        self: *VramQwen4PrefixSnapshot,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        snap_idx: usize,
        sl: *const types.Qwen4SeqSlot,
        comp_bytes: usize,
        is_save: bool,
    ) !void {
        if (snap_idx >= self.num_slots or comp_bytes > self.max_comp_bytes) return error.OutOfMemory;
        const ring_slot = self.ring_cursor % self.ring_cap;
        self.ring_cursor +%= 1;
        const base_idx = ring_slot * self.descs_per_slot;
        const descs: [*]abi.Hix2BatchCopyDesc = @ptrCast(@alignCast(self.descs_buf.host_ptr.?));
        const snap_base_va = self.pool_buf.va + snap_idx * self.slot_stride;
        const n_descs = buildSlotCopyDescsBounded(
            sl,
            snap_base_va,
            comp_bytes,
            self.max_comp_bytes,
            is_save,
            descs[base_idx .. base_idx + self.descs_per_slot],
        );
        if (n_descs == 0) return;
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.descs_buf.va + base_idx * @sizeOf(abi.Hix2BatchCopyDesc),
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try device.submitKernelEx(
            q,
            batch_copy_u32,
            .{ @intCast(n_descs), 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            types.q_sys,
        );
    }
};

pub const Qwen4SnapSlot = struct {
    used: bool = false,
    in_vram: bool = false,
    last_used_seq: u64 = 0,
    comp_bytes: usize = 0,
    steer_cache_salt: u128 = 0,
    snap: Qwen4PrefixSnapshot = .{},
};

pub const Qwen4SwappedState = struct {
    num_blocks: usize = 0,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: u32 = 0,
    cached_prefix_len: usize = 0,
    cached_prompt_tokens: usize = 0,
    rope_delta: i32 = 0,
    mrope_pos: []u32 = &.{},
    vis_emb: []u16 = &.{},
    vis_dst_pos: []u32 = &.{},
    history: std.ArrayList(u32) = .empty,
    swapped_kv: KvOffloadMod.SwappedSeq = .{},
    snap: Qwen4PrefixSnapshot = .{},
    peer_swapped_kv: []KvOffloadMod.SwappedSeq = &.{},
    peer_snaps: []Qwen4PrefixSnapshot = &.{},
};

pub const Qwen4WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    vis_emb: []u16 = &.{},
    vis_dst_pos: []u32 = &.{},
    mrope_pos: []u32 = &.{},
    rope_delta: i32 = 0,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    preserved_cached_prompt_tokens: ?usize = null,
    arrival_seq: u64 = 0,
    enqueued_ns: u64 = 0,
    swapped: ?Qwen4SwappedState = null,

    pub fn freeVisionHostState(self: *Qwen4WaitingReq, allocator: std.mem.Allocator) void {
        if (self.mrope_pos.len > 0) allocator.free(self.mrope_pos);
        if (self.vis_emb.len > 0) allocator.free(self.vis_emb);
        if (self.vis_dst_pos.len > 0) allocator.free(self.vis_dst_pos);
        self.mrope_pos = &.{};
        self.vis_emb = &.{};
        self.vis_dst_pos = &.{};
        self.rope_delta = 0;
    }
};

pub const PleWorker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    w: *const Qwen4Weights,
    disk_reader: ?*ngram.DiskPleReader,
    host_ngram_rids: []u64,
    ple_stage_bufs: [2]hal.GpuBuf,
    ple_stage_vas: [abi.HIX2_TP_MAX_WORLD][2]u64 = @splat(.{ 0, 0 }),
    ple_ready_sigs: []hal.Signal,
    tp_world: u32 = 1,
    use_async: bool,

    mutex: std.Io.Mutex = .init,
    cv_work: std.Io.Condition = .init,
    cv_done: std.Io.Condition = .init,
    stop: bool = false,
    has_job: bool = false,
    busy: bool = false,
    job_buf_idx: u8 = 0,
    job_m_tot: u32 = 0,
    job_ple_e_stride: usize = 0,
    job_ng_eos: u32 = 0,
    job_items: []types.PleSeqSlice,
    job_n_items: usize = 0,
    last_err: ?anyerror = null,
    thread: ?std.Thread = null,
    pool: ?*cpu_pool.ThreadPool = null,

    const min_mt_tokens: u32 = 32;

    pub fn pleSig(self: *const PleWorker, rank: usize, ple_idx: usize) hal.Signal {
        return self.ple_ready_sigs[ple_idx * @max(@as(usize, 1), self.tp_world) + rank];
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        w: *const Qwen4Weights,
        disk_reader: ?*ngram.DiskPleReader,
        host_ngram_rids: []u64,
        max_active_seqs: usize,
        stage_bytes: usize,
        tp_world: u32,
        enable_async: bool,
    ) !*PleWorker {
        const pw = try allocator.create(PleWorker);
        errdefer allocator.destroy(pw);

        const max_s = @max(max_active_seqs, 1);
        const job_items = try allocator.alloc(types.PleSeqSlice, max_s);
        errdefer allocator.free(job_items);

        const num_ple = w.num_ple_layers;
        const w_cnt: usize = @max(@as(usize, 1), tp_world);
        var stage0: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
        var stage1: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
        var stage_vas: [abi.HIX2_TP_MAX_WORLD][2]u64 = @splat(.{ 0, 0 });
        var sigs: []hal.Signal = &.{};
        var use_async = false;

        if (enable_async and num_ple > 0 and w_cnt <= abi.HIX2_TP_MAX_WORLD) {
            const total_sigs = num_ple * w_cnt;
            sigs = try allocator.alloc(hal.Signal, total_sigs);
            errdefer allocator.free(sigs);
            var sigs_inited: usize = 0;
            errdefer {
                for (0..sigs_inited) |idx| {
                    device.freeSignal(@intCast(idx % w_cnt), sigs[idx]);
                }
            }
            for (0..total_sigs) |idx| {
                sigs[idx] = try device.allocSignal(@intCast(idx % w_cnt));
                sigs_inited += 1;
            }
            var all_sigs_ok = true;
            for (sigs) |s| {
                if (s.host_ptr == null or s.handle_va == 0) {
                    all_sigs_ok = false;
                    break;
                }
            }
            if (all_sigs_ok) {
                stage0 = try device.allocMem(0, stage_bytes, .host_pinned);
                errdefer device.freeMem(stage0);
                stage1 = try device.allocMem(0, stage_bytes, .host_pinned);
                errdefer device.freeMem(stage1);
                if (stage0.host_ptr != null and stage1.host_ptr != null) {
                    stage_vas[0] = .{ stage0.va, stage1.va };
                    var peer_ok = true;
                    for (1..w_cnt) |r| {
                        stage_vas[r][0] = device.enablePeerAccess(0, @intCast(r), stage0) catch {
                            peer_ok = false;
                            break;
                        };
                        stage_vas[r][1] = device.enablePeerAccess(0, @intCast(r), stage1) catch {
                            peer_ok = false;
                            break;
                        };
                    }
                    if (peer_ok) {
                        use_async = true;
                    } else {
                        device.freeMem(stage1);
                        device.freeMem(stage0);
                        stage0.size = 0;
                        stage1.size = 0;
                    }
                } else {
                    device.freeMem(stage1);
                    device.freeMem(stage0);
                    stage0.size = 0;
                    stage1.size = 0;
                }
            }
        }

        pw.* = .{
            .allocator = allocator,
            .io = io,
            .w = w,
            .disk_reader = disk_reader,
            .host_ngram_rids = host_ngram_rids,
            .ple_stage_bufs = .{ stage0, stage1 },
            .ple_stage_vas = stage_vas,
            .ple_ready_sigs = sigs,
            .tp_world = @intCast(w_cnt),
            .use_async = use_async,
            .job_items = job_items,
        };
        return pw;
    }

    pub fn stopAndJoin(self: *PleWorker) void {
        self.mutex.lockUncancelable(self.io);
        self.stop = true;
        self.cv_work.signal(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |thr| {
            thr.join();
            self.thread = null;
        }
    }

    pub fn freeGpuAndDestroy(self: *PleWorker, device: hal.DeviceHAL, gpu_idle: bool) void {
        self.stopAndJoin();
        if (self.pool) |p| {
            p.deinit();
            self.pool = null;
        }
        if (gpu_idle) {
            if (self.ple_stage_bufs[1].size > 0) device.freeMem(self.ple_stage_bufs[1]);
            if (self.ple_stage_bufs[0].size > 0) device.freeMem(self.ple_stage_bufs[0]);
            const w_cnt: usize = @max(@as(usize, 1), self.tp_world);
            for (self.ple_ready_sigs, 0..) |s, idx| device.freeSignal(@intCast(idx % w_cnt), s);
        }
        if (self.ple_ready_sigs.len > 0) self.allocator.free(self.ple_ready_sigs);
        self.allocator.free(self.job_items);
        self.allocator.destroy(self);
    }

    pub fn startJob(
        self: *PleWorker,
        buf_idx: u8,
        m_tot: u32,
        ple_e_stride: usize,
        ng_eos: u32,
        items: []const types.PleSeqSlice,
    ) !void {
        if (self.thread == null) {
            self.thread = try std.Thread.spawn(.{}, run, .{self});
        }
        std.debug.assert(items.len <= self.job_items.len);
        for (self.ple_ready_sigs) |sig| {
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
        }
        self.mutex.lockUncancelable(self.io);
        std.debug.assert(!self.has_job and !self.busy);
        self.job_buf_idx = buf_idx;
        self.job_m_tot = m_tot;
        self.job_ple_e_stride = ple_e_stride;
        self.job_ng_eos = ng_eos;
        @memcpy(self.job_items[0..items.len], items);
        self.job_n_items = items.len;
        self.last_err = null;
        self.has_job = true;
        self.cv_work.signal(self.io);
        self.mutex.unlock(self.io);
    }

    pub fn waitDone(self: *PleWorker) !void {
        self.mutex.lockUncancelable(self.io);
        while (self.has_job or self.busy) {
            self.cv_done.waitUncancelable(self.io, &self.mutex);
        }
        const err = self.last_err;
        self.last_err = null;
        self.mutex.unlock(self.io);
        if (err) |e| return e;
    }

    fn computeItemRowIds(
        self: *PleWorker,
        pw: *const types.LayerPleWeights,
        it: types.PleSeqSlice,
        m_tot: u32,
        ng_eos: u32,
        n_ng_heads: usize,
        it_rids: []u64,
    ) !void {
        const mc = &self.w.mc;
        const history = it.history_ptr[0..it.history_len];
        if (m_tot >= min_mt_tokens and it.len >= 64) {
            if (self.pool) |pool| {
                const HashCtx = struct {
                    history: []const u32,
                    pos_start: usize,
                    ng_eos: u32,
                    ngram_size: u32,
                    heads_per_ngram: u32,
                    n_ng_heads: usize,
                    mults: []const i64,
                    vsizes: []const i64,
                    offs: []const i64,
                    out_rids: []u64,
                    err_flag: std.atomic.Value(u32),
                };
                var hctx = HashCtx{
                    .history = history,
                    .pos_start = it.pos_start,
                    .ng_eos = ng_eos,
                    .ngram_size = mc.ngram_size,
                    .heads_per_ngram = mc.heads_per_ngram,
                    .n_ng_heads = n_ng_heads,
                    .mults = pw.layer_multipliers,
                    .vsizes = pw.ngram_vocab_sizes,
                    .offs = pw.ngram_offsets,
                    .out_rids = it_rids,
                    .err_flag = .init(0),
                };
                const hashWork = struct {
                    fn run(ctx: *const HashCtx, start: usize, end: usize) void {
                        if (start >= end) return;
                        ngram.computeNgramRowIdsFromHistory(
                            ctx.history,
                            ctx.pos_start + start,
                            end - start,
                            ctx.ng_eos,
                            ctx.ngram_size,
                            ctx.heads_per_ngram,
                            ctx.mults,
                            ctx.vsizes,
                            ctx.offs,
                            ctx.out_rids[start * ctx.n_ng_heads .. end * ctx.n_ng_heads],
                        ) catch {
                            @constCast(&ctx.err_flag).store(1, .release);
                        };
                    }
                }.run;
                pool.parallelForStatic(it.len, &hctx, hashWork);
                if (hctx.err_flag.load(.acquire) != 0) return error.OutOfBounds;
                return;
            }
        }
        try ngram.computeNgramRowIdsFromHistory(
            history,
            it.pos_start,
            it.len,
            ng_eos,
            mc.ngram_size,
            mc.heads_per_ngram,
            pw.layer_multipliers,
            pw.ngram_vocab_sizes,
            pw.ngram_offsets,
            it_rids,
        );
    }

    fn gatherRamShards(
        self: *PleWorker,
        pw: *const types.LayerPleWeights,
        views: []const ngram.ShardInt8View,
        m_tot: u32,
        rids_slice: []const u64,
        e_slice: []u16,
    ) !void {
        if (m_tot >= min_mt_tokens and rids_slice.len >= 512) {
            if (self.pool) |pool| {
                const GatherCtx = struct {
                    rids: []const u64,
                    views: []const ngram.ShardInt8View,
                    spec: ngram.NgramTableSpec,
                    out_f16: []u16,
                    hd: usize,
                    err_code: std.atomic.Value(u32),
                };
                var gctx = GatherCtx{
                    .rids = rids_slice,
                    .views = views,
                    .spec = pw.ngram_spec,
                    .out_f16 = e_slice,
                    .hd = @intCast(pw.ngram_spec.head_dim),
                    .err_code = .init(0),
                };
                const gatherWork = struct {
                    fn run(ctx: *const GatherCtx, start: usize, end: usize) void {
                        if (start >= end) return;
                        ngram.gatherInt8ShardsToF16(
                            ctx.rids[start..end],
                            ctx.views,
                            ctx.spec,
                            ctx.out_f16[start * ctx.hd .. end * ctx.hd],
                        ) catch |e| {
                            const code: u32 = switch (e) {
                                error.InvalidShardIndex => 1,
                                error.InvalidRowIndex => 2,
                                else => 3,
                            };
                            @constCast(&ctx.err_code).store(code, .release);
                        };
                    }
                }.run;
                pool.parallelForStatic(rids_slice.len, &gctx, gatherWork);
                return switch (gctx.err_code.load(.acquire)) {
                    0 => {},
                    1 => error.InvalidShardIndex,
                    2 => error.InvalidRowIndex,
                    else => error.LengthMismatch,
                };
            }
        }
        try ngram.gatherInt8ShardsToF16(rids_slice, views, pw.ngram_spec, e_slice);
    }

    fn gatherForJob(
        self: *PleWorker,
        buf_idx: u8,
        m_tot: u32,
        ple_e_stride: usize,
        ng_eos: u32,
        items: []const types.PleSeqSlice,
    ) void {
        const mc = &self.w.mc;
        const ple_dim: usize = @intCast(mc.ple_embed_dim);
        const rid_stride: usize = @as(usize, m_tot) * @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
        const stage_hp = self.ple_stage_bufs[buf_idx].host_ptr.?;
        var released: usize = 0;
        var run_err: ?anyerror = null;

        defer {
            if (released < self.ple_ready_sigs.len) {
                for (self.ple_ready_sigs[released..]) |sig| {
                    @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 0, .release);
                }
            }
            self.mutex.lockUncancelable(self.io);
            if (run_err) |e| self.last_err = e;
            self.busy = false;
            self.cv_done.broadcast(self.io);
            self.mutex.unlock(self.io);
        }

        if (m_tot >= min_mt_tokens and self.pool == null) {
            const cpu_cnt = std.Thread.getCpuCount() catch 1;
            const n_thr = @max(@as(usize, 1), @min(cpu_cnt, 8));
            if (n_thr > 1) {
                self.pool = cpu_pool.ThreadPool.init(self.allocator, n_thr) catch null;
            }
        }

        for (self.w.layers) |*lw| {
            const pw = if (lw.ple) |*p| p else continue;
            const n_ng_heads: usize = pw.ngram_offsets.len;
            const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. @as(usize, m_tot) * n_ng_heads];
            const dst_ptr: [*]u16 = @ptrCast(@alignCast(stage_hp + lw.ple_idx * ple_e_stride));
            const e_slice = dst_ptr[0 .. @as(usize, m_tot) * ple_dim];

            for (items) |it| {
                const it_rids = rids_slice[@as(usize, it.tok_off) * n_ng_heads ..][0 .. @as(usize, it.len) * n_ng_heads];
                self.computeItemRowIds(pw, it, m_tot, ng_eos, n_ng_heads, it_rids) catch |e| {
                    run_err = e;
                    return;
                };
            }

            switch (pw.ngram_backing) {
                .ram => |rb| self.gatherRamShards(pw, rb.views, m_tot, rids_slice, e_slice) catch |e| {
                    run_err = e;
                    return;
                },
                .disk => |descs| {
                    const job = [_]ngram.DiskPleReader.GatherJob{.{
                        .row_ids = rids_slice,
                        .shards = descs,
                        .spec = pw.ngram_spec,
                        .out_f16 = e_slice,
                    }};
                    self.disk_reader.?.gatherManyToF16(&job) catch |e| {
                        run_err = e;
                        return;
                    };
                },
            }

            if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("sfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishst" ::: .{ .memory = true });
            const w_cnt: usize = @max(@as(usize, 1), self.tp_world);
            const sig_base = lw.ple_idx * w_cnt;
            const sig_end = sig_base + w_cnt;
            for (self.ple_ready_sigs[sig_base..sig_end]) |sig| {
                const sig_ptr: *i64 = @ptrCast(@volatileCast(sig.host_ptr.?));
                @atomicStore(i64, sig_ptr, 0, .release);
            }
            released = sig_end;
        }
    }

    fn run(self: *PleWorker) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (!self.has_job and !self.stop) {
                self.cv_work.waitUncancelable(self.io, &self.mutex);
            }
            if (self.stop and !self.has_job) {
                self.mutex.unlock(self.io);
                return;
            }
            self.has_job = false;
            self.busy = true;
            const buf_idx = self.job_buf_idx;
            const m_tot = self.job_m_tot;
            const ple_e_stride = self.job_ple_e_stride;
            const ng_eos = self.job_ng_eos;
            const n_items = self.job_n_items;
            self.mutex.unlock(self.io);

            self.gatherForJob(buf_idx, m_tot, ple_e_stride, ng_eos, self.job_items[0..n_items]);
        }
    }
};

pub const Qwen4PeerRank = struct {
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: hal.Signal,
    drain_sig: hal.Signal,
    k: types.Qwen4Kernels,
    w: Qwen4Weights,
    state_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,
    kv_pager: ?KvPagerMod.KvPager = null,
    qsa_kvstream: ?qsa_kvstream_mod.QsaKvStream = null,
    radix: ?RadixMod.RadixTree = null,
    kv_q_copy: ?hal.QueueHandle = null,
    owns_kv_q_copy: bool = false,
    kv_offload: ?KvOffloadMod.KvOffloadStore = null,
    snaps: []Qwen4PrefixSnapshot,
    vram_snap: ?VramQwen4PrefixSnapshot = null,
    tp_logits_stage: ?hal.GpuBuf = null,
    scratch: types.Qwen4Scratch,
    slots: []types.Qwen4SeqSlot,
    zero_descs_buf: hal.GpuBuf,
    graph_cache: types.Qwen4GraphCache = .{},
    split_graph_cache: types.Qwen4SplitGraphCache = .{},
};

pub const Qwen4RankView = struct {
    rank: usize,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    drain_sig: *hal.Signal,
    k: *const types.Qwen4Kernels,
    w: *Qwen4Weights,
    state_arena: *arena_mod.VramArena,
    scratch_arena: *arena_mod.VramArena,
    kv_pager: *?KvPagerMod.KvPager,
    qsa_kvstream: *?qsa_kvstream_mod.QsaKvStream,
    radix: *?RadixMod.RadixTree,
    kv_offload: *?KvOffloadMod.KvOffloadStore,
    vram_snap: *?VramQwen4PrefixSnapshot,
    tp_logits_stage: ?hal.GpuBuf,
    scratch: *const types.Qwen4Scratch,
    slots: []types.Qwen4SeqSlot,
    zero_descs_buf: hal.GpuBuf,
};

pub const RankResources = struct {
    state_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,
    kv_pager: ?KvPagerMod.KvPager,
    qsa_kvstream: ?qsa_kvstream_mod.QsaKvStream,
    radix: ?RadixMod.RadixTree,
    kv_q_copy: ?hal.QueueHandle,
    owns_kv_q_copy: bool,
    kv_offload: ?KvOffloadMod.KvOffloadStore,
    vram_snap: ?VramQwen4PrefixSnapshot,
    tp_logits_stage: ?hal.GpuBuf,
    scratch: types.Qwen4Scratch,
    slots: []types.Qwen4SeqSlot,
    zero_descs_buf: hal.GpuBuf,
    zero_descs_per_slot: usize,
    max_split_toks: u32,
    arbiter_plan: ?Qwen4ArbiterPlan = null,

    pub fn deinitAll(self: *RankResources, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        self.arbiter_plan = null;
        if (self.tp_logits_stage) |b| device.freeMem(b);
        if (self.vram_snap) |*vs| vs.deinit(device);
        if (self.radix) |*rt| rt.deinit();
        for (self.slots) |*sl| {
            sl.history.deinit(allocator);
            allocator.free(sl.ple_conv_state);
            allocator.free(sl.gdn_conv_state);
            allocator.free(sl.gdn_rec_state);
            allocator.free(sl.qsa_idx_k_ring);
            allocator.free(sl.qsa_idx_k_comp);
            if (sl.qsa_rkv_side_slot.len > 0) allocator.free(sl.qsa_rkv_side_slot);
        }
        allocator.free(self.slots);
        if (self.kv_offload) |*kvo| kvo.deinit();
        if (self.qsa_kvstream) |*qs| qs.deinit();
        if (self.owns_kv_q_copy) {
            if (self.kv_q_copy) |kc| device.destroyQueue(kc);
        }
        if (self.kv_pager) |*kp| kp.deinit();
        device.freeMem(self.zero_descs_buf);
        self.scratch_arena.deinit(device);
        self.state_arena.deinit(device);
    }
};

pub fn initRankResources(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    weights: *const Qwen4Weights,
    cfg: types.Qwen4EngineConfig,
    tp_world: u32,
    use_qsa_ws: bool,
) !RankResources {
    const mc = &weights.mc;
    const sh = weights.sh;
    const max_m: usize = @intCast(cfg.max_chunk);
    const max_seq: usize = @intCast(cfg.max_seq_len);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const d_k: usize = @intCast(sh.d_k);
    const h_v: usize = @intCast(sh.h_v_local);
    const d_v: usize = @intCast(sh.d_v);
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const vdim: usize = @intCast(sh.v_dim_local);
    const h_q: usize = @intCast(sh.h_q_local);
    const h_kv: usize = @intCast(sh.h_kv_local);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const top_k: usize = @intCast(mc.allocMoeTopk());
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(sh.max_inter_local);
    const sh_inter: usize = @intCast(sh.max_sh_inter_local);
    const vocab_local: usize = @intCast(sh.vocab_local);
    const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) -| 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
    const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) -| 1);
    const blk_sz: usize = 16;
    const num_blocks: usize = (max_seq + blk_sz - 1) / blk_sz;
    const num_comp_blocks: usize = (max_seq + i_comp - 1) / i_comp;
    const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
    const max_pairs: usize = max_m * top_k;
    const max_ctas: usize = types.moeMaxCtas(@intCast(max_pairs), @intCast(n_exp), 16);

    const ple_st_sz = HCH * ple_k_m1_dil * 2;
    const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
    const gdn_rec_sz = h_v * d_v * d_k * 4;
    const qsa_ring_sz = i_comp * i_d * 2;
    const qsa_comp_sz = num_comp_blocks * i_d * 2;

    const rkv_side_sz: usize = if (KvPagerMod.isHi2Kv(cfg.kv_mode))
        types.qsaRkvSideSlotBytes(@intCast(h_kv), @intCast(D), types.QSA_RKV_SINK_ROWS, types.QSA_RKV_WIN_CAP)
    else
        0;
    const zero_descs_per_slot: usize = weights.num_ple_layers + 2 * weights.num_gdn_layers + weights.num_qsa_layers +
        (if (KvPagerMod.isHi2Kv(cfg.kv_mode)) weights.num_qsa_layers else 0);
    const snap_descs_per_slot: usize = zero_descs_per_slot + weights.num_qsa_layers;
    const zero_descs_buf = try device.allocMem(
        dev_idx,
        @max(@as(usize, 1), cfg.max_active_seqs * zero_descs_per_slot) * @sizeOf(abi.Hix2BatchCopyDesc),
        .host_pinned,
    );
    errdefer device.freeMem(zero_descs_buf);

    const non_kv_per_slot =
        weights.num_ple_layers * (std.mem.alignForward(usize, ple_st_sz, 256) + 256) +
        weights.num_gdn_layers * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256) + 512) +
        weights.num_qsa_layers * (std.mem.alignForward(usize, qsa_ring_sz, 256) + std.mem.alignForward(usize, qsa_comp_sz, 256) + rkv_side_sz + 512);
    const use_qsa_stream = (weights.num_qsa_layers > 0 and !use_qsa_ws and cfg.kv_resident_tokens > 0);
    const blk_bytes = KvPagerMod.bytesPerBlock(cfg.kv_mode, h_kv, D, blk_sz);
    const has_spec_verify = (cfg.speculator_mode != .none) and
        (cfg.speculator_mode == .dflash2 or cfg.speculator_mode == .solospec or
            (cfg.speculator_mode == .auto and cfg.solospec_adapter_path != null) or
            cfg.mtp_model_path != null or weights.mtp != null);
    const total_host_qsa = weights.num_qsa_layers + @as(usize, if (cfg.speculator_mode != .none and (cfg.speculator_mode == .mtp or weights.mtp != null)) 1 else 0);
    const stream_plan_opt: ?qsa_kvstream_mod.StreamPlan = if (use_qsa_stream)
        qsa_kvstream_mod.planFromParamsEx(
            weights.num_qsa_layers,
            total_host_qsa,
            cfg.max_seq_len,
            cfg.kv_resident_tokens,
            cfg.kv_host_tokens,
            cfg.max_active_seqs,
            mc.indexer_budget,
            @intCast(i_comp),
            blk_sz,
            blk_bytes,
            tp_world,
            .{ .has_spec_verify = has_spec_verify },
        )
    else
        null;
    const kv_blocks: usize = if (cfg.kv_blocks_per_layer > 0)
        cfg.kv_blocks_per_layer
    else if (stream_plan_opt) |sp|
        sp.n_host_blocks
    else
        cfg.max_active_seqs * num_blocks;
    const qsa_specs = try allocator.alloc(KvPagerMod.KvLayerSpec, weights.num_qsa_layers);
    defer allocator.free(qsa_specs);
    @memset(qsa_specs, KvPagerMod.KvLayerSpec{ .window = 0 });
    const kv_arena_bytes = if (weights.num_qsa_layers > 0 and use_qsa_stream)
        KvPagerMod.KvPager.requiredMetadataArenaBytes(qsa_specs, cfg.max_active_seqs, max_seq)
    else if (weights.num_qsa_layers > 0 and !use_qsa_ws)
        KvPagerMod.KvPager.requiredArenaBytes(cfg.kv_mode, qsa_specs, cfg.max_active_seqs, kv_blocks, max_seq, h_kv, D)
    else
        0;
    const state_bytes = cfg.max_active_seqs * non_kv_per_slot + kv_arena_bytes + 16384;

    var state_arena = try arena_mod.VramArena.init(device, dev_idx, state_bytes, mem_kind);
    errdefer state_arena.deinit(device);

    const slots = try allocator.alloc(types.Qwen4SeqSlot, cfg.max_active_seqs);
    errdefer allocator.free(slots);
    var slots_inited: usize = 0;
    errdefer {
        for (slots[0..slots_inited]) |*sl| {
            allocator.free(sl.ple_conv_state);
            allocator.free(sl.gdn_conv_state);
            allocator.free(sl.gdn_rec_state);
            allocator.free(sl.qsa_idx_k_ring);
            allocator.free(sl.qsa_idx_k_comp);
            if (sl.qsa_rkv_side_slot.len > 0) allocator.free(sl.qsa_rkv_side_slot);
        }
    }
    for (0..cfg.max_active_seqs) |si| {
        const p_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_ple_layers);
        errdefer allocator.free(p_arr);
        for (p_arr) |*v| v.* = try state_arena.alloc(ple_st_sz, 256);

        const gc_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_gdn_layers);
        errdefer allocator.free(gc_arr);
        for (gc_arr) |*v| v.* = try state_arena.alloc(gdn_cst_sz, 256);

        const gr_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_gdn_layers);
        errdefer allocator.free(gr_arr);
        for (gr_arr) |*v| v.* = try state_arena.alloc(gdn_rec_sz, 256);

        const qr_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
        errdefer allocator.free(qr_arr);
        for (qr_arr) |*v| v.* = try state_arena.alloc(qsa_ring_sz, 256);

        const qc_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
        errdefer allocator.free(qc_arr);
        for (qc_arr) |*v| v.* = try state_arena.alloc(qsa_comp_sz, 256);

        const qside_arr: []arena_mod.VramSlice = if (rkv_side_sz > 0 and weights.num_qsa_layers > 0) blk_side: {
            const arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
            errdefer allocator.free(arr);
            const zbuf = try allocator.alloc(u8, rkv_side_sz);
            defer allocator.free(zbuf);
            @memset(zbuf, 0);
            for (arr) |*v| {
                v.* = try state_arena.alloc(rkv_side_sz, 256);
                try device.copyH2D(state_arena.buf, v.offset, zbuf);
            }
            break :blk_side arr;
        } else &.{};

        slots[si] = .{
            .slot_idx = si,
            .ple_conv_state = p_arr,
            .gdn_conv_state = gc_arr,
            .gdn_rec_state = gr_arr,
            .qsa_idx_k_ring = qr_arr,
            .qsa_idx_k_comp = qc_arr,
            .qsa_rkv_side_slot = qside_arr,
        };
        slots_inited = si + 1;
    }

    var kv_pager_opt: ?KvPagerMod.KvPager = if (weights.num_qsa_layers > 0 and !use_qsa_ws)
        try KvPagerMod.KvPager.initEx(allocator, device, &state_arena, cfg.kv_mode, qsa_specs, cfg.max_active_seqs, kv_blocks, max_seq, h_kv, D, !use_qsa_stream)
    else
        null;
    errdefer if (kv_pager_opt) |*kp| kp.deinit();

    var radix_opt: ?RadixMod.RadixTree = if (weights.num_qsa_layers > 0 and !use_qsa_ws) blk: {
        const l_idxs = try allocator.alloc(usize, weights.num_qsa_layers);
        defer allocator.free(l_idxs);
        for (0..weights.num_qsa_layers) |qi| l_idxs[qi] = qi;
        break :blk RadixMod.RadixTree.initWithLayers(allocator, l_idxs);
    } else null;
    errdefer if (radix_opt) |*rt| rt.deinit();

    var kv_q_copy: ?hal.QueueHandle = weights.q_copy;
    var owns_kv_q_copy = false;
    errdefer if (owns_kv_q_copy) {
        if (kv_q_copy) |kc| device.destroyQueue(kc);
    };
    var kv_offload_opt: ?KvOffloadMod.KvOffloadStore = null;
    if (cfg.kvOffloadEnabled() and !use_qsa_stream) {
        if (kv_pager_opt) |*kp| {
            if (kv_q_copy == null) {
                kv_q_copy = try device.createQueue(dev_idx, .normal);
                owns_kv_q_copy = true;
            }
            const slot_bytes = std.mem.alignForward(usize, weights.num_qsa_layers * kp.block_bytes, 4096);
            const n_ram = if (cfg.kv_offload_ram_slots > 0)
                cfg.kv_offload_ram_slots
            else
                @max(@as(usize, 4), (cfg.kv_offload_ram_mb * 1024 * 1024) / @max(@as(usize, 1), slot_bytes));
            kv_offload_opt = try KvOffloadMod.KvOffloadStore.init(allocator, device, kv_q_copy, .{
                .dev_idx = dev_idx,
                .block_bytes = kp.block_bytes,
                .num_tracked_layers = weights.num_qsa_layers,
                .num_ram_slots = n_ram,
                .disk_path = cfg.kv_offload_disk_path,
            });
        }
    }
    errdefer if (kv_offload_opt) |*kvo| kvo.deinit();

    var qsa_kvstream_opt: ?qsa_kvstream_mod.QsaKvStream = if (stream_plan_opt) |sp| blk: {
        var stream_cfg = sp.toConfig(
            dev_idx,
            weights.num_qsa_layers,
            blk_sz,
            @intCast(i_comp),
            @intCast(max_sel),
            blk_bytes,
            mem_kind,
        );
        stream_cfg.n_host_blocks = kv_blocks;
        stream_cfg.stage_cap_blocks = @min(kv_blocks, sp.stage_cap_blocks);
        stream_cfg.n_ring_slots = qsa_kvstream_mod.computeEffectiveRingSlotsEx(
            cfg.kv_resident_tokens,
            kv_blocks,
            @max(cfg.max_active_seqs, 1),
            has_spec_verify,
            mc.indexer_budget,
            @intCast(i_comp),
            blk_sz,
        );
        break :blk try qsa_kvstream_mod.QsaKvStream.init(allocator, device, kv_q_copy, stream_cfg);
    } else null;
    errdefer if (qsa_kvstream_opt) |*qs| qs.deinit();

    const max_s: usize = @max(cfg.max_active_seqs, 1);
    const max_split_toks: usize = @max(@min(max_m, @max(max_s * 4, 32)), 4);
    const num_ple_slices: usize = @max(@as(usize, 1), weights.num_ple_layers);
    const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
    const qsa_score_stride = max_seq / i_comp + 1;
    const x_i8_max_cols = @max(H, @max(c_gdn, @max(h_q * 2 * D, @max(h_q * D, @max(inter, sh_inter)))));
    const is_ggml = mc.quant_format.isGgml();
    const is_fitq = mc.quant_format.isFitq();
    const is_fitq2 = is_fitq and mc.quant_version == 2;
    const x_sc_cols: usize = if (is_ggml) @max(@as(usize, 1), x_i8_max_cols / 32) else if (is_fitq2) @max(@as(usize, 1), (x_i8_max_cols + 127) / 128) else 1;
    const h_sc_cols: usize = if (is_ggml) @max(@as(usize, 1), H / 32) else if (is_fitq2) @max(@as(usize, 1), (H + 127) / 128) else 1;
    const sh_sc_cols: usize = if (is_ggml) @max(@as(usize, 1), @max(H, sh_inter) / 32) else if (is_fitq2) @max(@as(usize, 1), (@max(H, sh_inter) + 127) / 128) else 1;
    const scratch_bytes = types.computeScratchVramBytesTpForPle(mc, max_seq, max_m, cfg.max_active_seqs, tp_world, use_qsa_ws, weights.num_ple_layers);

    var scratch_arena = try arena_mod.VramArena.init(device, dev_idx, scratch_bytes, mem_kind);
    errdefer scratch_arena.deinit(device);

    const tp_logits_stage_stride = std.mem.alignForward(usize, @max(max_s * vocab_local * 4, 64), 256);
    const tp_logits_stage: ?hal.GpuBuf = if (tp_world > 1)
        device.allocMem(dev_idx, 2 * tp_logits_stage_stride, .host_pinned) catch null
    else
        null;
    errdefer if (tp_logits_stage) |b| device.freeMem(b);

    // Allocate optional VRAM prefix snapshot pool after required scratch_arena so tight-VRAM GPUs keep full context & chunk.
    const vram_snap_n: usize = cfg.max_vram_snapshots orelse @max(@as(usize, 1), cfg.max_snapshots);
    const snap_fixed_stride =
        weights.num_ple_layers * std.mem.alignForward(usize, ple_st_sz, 256) +
        weights.num_gdn_layers * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256)) +
        weights.num_qsa_layers * std.mem.alignForward(usize, qsa_ring_sz, 256);
    var vram_snap_opt: ?VramQwen4PrefixSnapshot = if (radix_opt != null and vram_snap_n > 0)
        VramQwen4PrefixSnapshot.tryInitFit(device, dev_idx, mem_kind, vram_snap_n, snap_fixed_stride, weights.num_qsa_layers, qsa_comp_sz, snap_descs_per_slot, cfg.max_active_seqs)
    else
        null;
    errdefer if (vram_snap_opt) |*vs| vs.deinit(device);

    var v5_partials: [types.v5_splitk_slots]arena_mod.VramSlice = undefined;
    for (&v5_partials) |*slot| {
        slot.* = try scratch_arena.alloc(hi2_v5.V5_SPLITK_MAX_ELEMS * 4, 256);
    }

    const max_mrope: usize = @min(max_seq, @as(usize, 65536));
    const scratch = types.Qwen4Scratch{
        .tok_ids = try scratch_arena.alloc(max_m * 4, 256),
        .x = try scratch_arena.alloc(max_m * H * 2, 256),
        .vis_emb = try scratch_arena.alloc(max_m * H * 2, 256),
        .vis_dst_pos = try scratch_arena.alloc(max_m * 4, 256),
        .mrope_pos = try scratch_arena.alloc(max_mrope * 3 * 4, 256),
        .s = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .s_hat = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .hc_u = try scratch_arena.alloc(max_m * R_hc * 2, 256),
        .hc_u_shard = try scratch_arena.alloc(if (weights.sh.hc_sharded or weights.sh.hc_hybrid) max_m * @as(usize, weights.sh.hc_r_shard) * 2 else 64, 256),
        .hc_out_shard = try scratch_arena.alloc(if (weights.sh.hc_sharded or weights.sh.hc_hybrid) max_m * @as(usize, weights.sh.hc_h_shard) * 2 else 64, 256),
        .hc_inj = try scratch_arena.alloc(max_m * HC * 2, 256),
        .blk_in = try scratch_arena.alloc(max_m * H * 2, 256),
        .sub_out = try scratch_arena.alloc(max_m * H * 2, 256),
        .ple_e = try scratch_arena.alloc(num_ple_slices * types.pleEStrideBytes(max_m, ple_emb_dim), 256),
        .ple_key = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .ple_val = try scratch_arena.alloc(max_m * H * 2, 256),
        .ple_gated = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .ple_conv_in = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .gdn_qkv = try scratch_arena.alloc(max_m * c_gdn * 2, 256),
        .gdn_z = try scratch_arena.alloc(max_m * vdim * 2, 256),
        .gdn_a = try scratch_arena.alloc(max_m * h_v * 2, 256),
        .gdn_b = try scratch_arena.alloc(max_m * h_v * 2, 256),
        .gdn_out = try scratch_arena.alloc(max_m * vdim * 2, 256),
        .gdn_y_raw = try scratch_arena.alloc(max_m * vdim * 4, 256),
        .gdn_arrive_ctr = try scratch_arena.alloc(64, 256),
        .fitq2_unrot_ctr = try scratch_arena.alloc(types.fitq2_unrot_ctr_bytes, 256),
        .qsa_q_gate = try scratch_arena.alloc(max_m * h_q * 2 * D * 2, 256),
        .qsa_k = try scratch_arena.alloc(max_m * h_kv * D * 2, 256),
        .qsa_v = try scratch_arena.alloc(max_m * h_kv * D * 2, 256),
        .qsa_q = try scratch_arena.alloc(max_m * h_q * D * 2, 256),
        .qsa_gate = try scratch_arena.alloc(max_m * h_q * D * 2, 256),
        .qsa_idx_qk = try scratch_arena.alloc(max_m * (i_h + 1) * i_d * 2, 256),
        .qsa_idx_q = try scratch_arena.alloc(max_m * i_h * i_d * 2, 256),
        .qsa_scores = try scratch_arena.alloc(types.qsaScoresScratchBytes(max_m, qsa_score_stride, use_qsa_ws), 256),
        .qsa_sel_blocks = try scratch_arena.alloc(max_m * max_sel * 4, 256),
        .qsa_sel_counts = try scratch_arena.alloc(max_m * 4, 256),
        .qsa_attn_out = try scratch_arena.alloc(max_m * h_q * D * 2, 256),
        .qsa_split_ml = try scratch_arena.alloc(max_split_toks * h_q * types.qsa_max_splits * 2 * 4, 256),
        .qsa_split_acc = try scratch_arena.alloc(max_split_toks * h_q * types.qsa_max_splits * D * 4, 256),
        .rids = try scratch_arena.alloc(max_pairs * 4, 256),
        .rwts = try scratch_arena.alloc(max_pairs * 4, 256),
        .srt = try scratch_arena.alloc(max_pairs * 4, 256),
        .cta = try scratch_arena.alloc(max_ctas * @sizeOf(abi.Hix2MoeCtaInfo), 256),
        .ncta = try scratch_arena.alloc(64, 256),
        .x_i8 = try scratch_arena.alloc(types.xI8ScratchBytes(max_m, max_pairs, H, c_gdn, h_q, D, inter, sh_inter), 256),
        .x_sc = try scratch_arena.alloc(max_pairs * x_sc_cols * 4, 256),
        .x_sum = try scratch_arena.alloc(if (is_ggml or is_fitq2) max_pairs * x_sc_cols * 4 else if (is_fitq) max_pairs * 4 else 64, 256),
        .aux_x_i8_0 = try scratch_arena.alloc(max_m * @as(usize, hi2_v7_loader.paddedFwhtStride(@intCast(H))), 256),
        .aux_x_i8_1 = try scratch_arena.alloc(max_m * @as(usize, hi2_v7_loader.paddedFwhtStride(@intCast(H))), 256),
        .aux_x_sc_0 = try scratch_arena.alloc(max_m * h_sc_cols * 4, 256),
        .aux_x_sc_1 = try scratch_arena.alloc(max_m * h_sc_cols * 4, 256),
        .aux_x_sum_0 = try scratch_arena.alloc(if (is_ggml or is_fitq2) max_m * h_sc_cols * 4 else if (is_fitq) max_m * 4 else 64, 256),
        .aux_x_sum_1 = try scratch_arena.alloc(if (is_ggml or is_fitq2) max_m * h_sc_cols * 4 else if (is_fitq) max_m * 4 else 64, 256),
        .sh_x_i8 = try scratch_arena.alloc(max_m * @as(usize, hi2_v7_loader.paddedFwhtStride(@intCast(@max(H, sh_inter)))), 256),
        .sh_x_sc = try scratch_arena.alloc(max_m * sh_sc_cols * 4, 256),
        .sh_x_sum = try scratch_arena.alloc(if (is_ggml or is_fitq2) max_m * sh_sc_cols * 4 else if (is_fitq) max_m * 4 else 64, 256),
        .gu = try scratch_arena.alloc(max_pairs * 2 * inter * 2, 256),
        .r_out = try scratch_arena.alloc(max_pairs * H * 2, 256),
        .sh_gu = try scratch_arena.alloc(max_m * 2 * sh_inter * 2, 256),
        .sh_out = try scratch_arena.alloc(max_m * H * 2, 256),
        .final_h = try scratch_arena.alloc(max_s * H * 2, 256),
        .logits = try scratch_arena.alloc(max_s * vocab_local * 4 + (if (is_ggml) @as(usize, 256) else 0), 256),
        .out_tok = try scratch_arena.alloc(@max(max_s * 4, 64), 256),
        .argmax_part_val = try scratch_arena.alloc(max_s * 64 * 4, 256),
        .argmax_part_idx = try scratch_arena.alloc(max_s * 64 * 4, 256),
        .argmax_tp_val = try scratch_arena.alloc(max_s * 4, 256),
        .argmax_tp_idx = try scratch_arena.alloc(max_s * 4, 256),
        .v5_splitk_partials = v5_partials,
        .dense_sk_partial = try scratch_arena.alloc(16 * 1024 * 1024, 256),
        .pred_rids = try scratch_arena.alloc(@max(top_k, 8) * 4, 256),
        .pred_rwts = try scratch_arena.alloc(@max(top_k, 8) * 4, 256),
    };
    try scratch_arena.zeroSlice(allocator, device, scratch.gdn_arrive_ctr);
    try scratch_arena.zeroSlice(allocator, device, scratch.fitq2_unrot_ctr);

    const arbiter_plan: ?Qwen4ArbiterPlan = if (weights.expert_pager != null) blk_arb: {
        const w_bytes: u64 = @intCast(weights.weights_arena.buf.size);
        const kv_actual_bytes: u64 = @intCast(kv_arena_bytes);
        const kv_scratch_bytes: u64 = @intCast(scratch_bytes);
        const full_kv_baseline_bytes: u64 = @as(u64, cfg.max_active_seqs) *
            @as(u64, num_blocks) *
            @as(u64, weights.num_qsa_layers) *
            @as(u64, blk_bytes);
        const reserve_bytes: u64 = 512 * 1024 * 1024;
        const pager_vram_bytes: u64 = @as(u64, cfg.moe_offload_vram_mb) * 1024 * 1024;
        const total_budget_bytes = w_bytes +| kv_actual_bytes +| kv_scratch_bytes +| pager_vram_bytes +| reserve_bytes;
        const qsa_stage_bytes = @as(u64, @max(weights.num_qsa_layers, 1)) * @as(u64, blk_bytes) * 4;
        const staging_cap = @max(
            vram_arbiter.MIN_KV_STAGING_RESERVE_BYTES * 2,
            std.mem.alignForward(u64, qsa_stage_bytes, 1024 * 1024),
        );
        break :blk_arb try planQwen4KvArbiterBudget(
            total_budget_bytes,
            reserve_bytes,
            w_bytes,
            kv_actual_bytes,
            0,
            kv_scratch_bytes,
            full_kv_baseline_bytes,
            staging_cap,
        );
    } else null;

    return .{
        .state_arena = state_arena,
        .scratch_arena = scratch_arena,
        .kv_pager = kv_pager_opt,
        .qsa_kvstream = qsa_kvstream_opt,
        .radix = radix_opt,
        .kv_q_copy = kv_q_copy,
        .owns_kv_q_copy = owns_kv_q_copy,
        .kv_offload = kv_offload_opt,
        .vram_snap = vram_snap_opt,
        .tp_logits_stage = tp_logits_stage,
        .scratch = scratch,
        .slots = slots,
        .zero_descs_buf = zero_descs_buf,
        .zero_descs_per_slot = zero_descs_per_slot,
        .max_split_toks = @intCast(max_split_toks),
        .arbiter_plan = arbiter_plan,
    };
}

test "sliceQuantBlob(.full) uploads dense HI2BLOB7 with parsed blob dimensions" {
    const a = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const codes = try a.alloc(u32, (rows / 16) * (cols / 16) * 64);
    defer a.free(codes);
    @memset(codes, 0);
    var row_scale: [16]f32 = @splat(0.125);
    const blob = try hi2_v7_loader.buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 23, // plain8
        .is_soa = false,
        .outer_svh = false,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .codes = codes,
        .row_scale = &row_scale,
    });
    defer a.free(blob);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_p = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir_p);
    const pack_p = try std.fmt.allocPrint(a, "{s}/dense_v7.hix2pack", .{dir_p});
    defer a.free(pack_p);

    var specs = std.ArrayList(@import("../pack.zig").PlanSpec).empty;
    defer @import("../pack.zig").deinitPlanSpecs(a, &specs);
    try @import("../pack.zig").pushPlanSpec(a, &specs, "lm_head.hi2v7blob", .u8, &.{blob.len});
    const items = try @import("../pack.zig").allocPlanItems(a, specs.items);
    defer a.free(items);
    var sw = try hix2pack.PackStreamWriter.beginExclusive(a, pack_p, .{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = cols,
        .num_layers = 1,
        .vocab_size = rows,
        .n_experts = 0,
        .intermediate_size = 0,
        .flags = hix2pack.PACK_FLAG_ARCH_QWEN4,
    }, items);
    var sw_open = true;
    defer if (sw_open) sw.deinit();
    try sw.writeNextEntry("lm_head.hi2v7blob", blob);
    _ = try sw.finish();
    sw.deinit();
    sw_open = false;

    const stream = try hix2pack.Hix2PackStream.open(a, pack_p, false, false);

    const FakeCtx = struct {
        mem: []u8,
        fn copyH2D(ctx: *anyopaque, _: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(self.mem[off..][0..src.len], src);
        }
    };
    var backing: [64 * 1024]u8 align(256) = @splat(0);
    var fake = FakeCtx{ .mem = &backing };
    const vt = hal.DeviceHAL.VTable{
        .initDevices = undefined,
        .deinit = undefined,
        .allocMem = undefined,
        .importDmabuf = undefined,
        .freeMem = undefined,
        .enablePeerAccess = undefined,
        .loadHsaco = undefined,
        .getKernel = undefined,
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
        .copyH2D = FakeCtx.copyH2D,
        .copyD2H = undefined,
        .allocSignal = undefined,
        .freeSignal = undefined,
        .simdCount = undefined,
        .gfxTarget = undefined,
        .beginGraphCapture = undefined,
        .endGraphCapture = undefined,
        .replayGraph = undefined,
    };
    const dev = hal.DeviceHAL{ .ctx = @ptrCast(&fake), .vtable = &vt };

    var qw: Qwen4Weights = undefined;
    qw.allocator = a;
    qw.device = dev;
    qw.tp_world = 1;
    qw.stream = stream;
    defer qw.stream.?.deinit();
    qw.mapped_pack = null;
    qw.active_read_ns = null;
    qw.active_slice_ns = null;
    qw.weights_arena = arena_mod.VramArena.initFromBuf(.{
        .va = 0x2000_0000,
        .size = backing.len,
        .handle = 0,
        .host_ptr = null,
        .kind = .device_cached,
        .dev_idx = 0,
    });

    const vh = try qw.sliceQuantBlob("lm_head.hi2v7blob", .full);
    try std.testing.expectEqual(types.QuantVersion.v7, vh.version);
    try std.testing.expectEqual(@as(u32, 1), vh.num_slices);
    try std.testing.expectEqual(rows, vh.rTotal());
    try std.testing.expectEqual(cols, vh.kCols());
    try std.testing.expectEqual(@as(u8, 23), vh.v7_desc0.uniform_cid);
    try std.testing.expect(vh.v7_mat0 != null);
    try std.testing.expectEqual(rows, vh.v7_mat0.?.rows);
    try std.testing.expectEqual(cols, vh.v7_mat0.?.cols);
}

test "HI2BLOB7 pack measurement, copy round-trip, and computeWeightVramBytesTpEx sidecar exclusion" {
    const a = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const n_exp: usize = 2;
    const n_rt: usize = rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = cols / hi2_v7.TILE_W_V7;
    const codes = try a.alloc(u32, n_rt * n_kt * 28); // cid=38
    defer a.free(codes);
    for (codes, 0..) |*c, i| c.* = @truncate(i *% 2654435761 +% 3);
    const rs: [rows]f32 = @splat(0.25);
    const sm: [rows]f32 = @splat(1.5);
    const ics: [cols]u16 = @splat(@bitCast(@as(f16, 0.75)));
    const out_idx = [_]u16{ 2, 6, 10, 14 };
    const out_w: [rows * 4]i8 = @splat(2);
    const out_sc: [rows]u16 = @splat(@bitCast(@as(f16, 0.5)));

    const b13 = try hi2_v7_loader.buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 38,
        .rot_in = 128,
        .rot_out = 1,
        .codes = codes,
        .row_scale = &rs,
        .out_idx = &out_idx,
        .out_w = &out_w,
        .out_scale = &out_sc,
    });
    defer a.free(b13);
    const b2 = try hi2_v7_loader.buildBlobBytes(a, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 38,
        .outer_svh = true,
        .rot_in = 128,
        .rot_out = 128,
        .codes = codes,
        .row_scale = &rs,
    });
    defer a.free(b2);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &pbuf);
    const pack_path = try std.fmt.allocPrintSentinel(a, "{s}/hi2v7_offload_test.hix2pack", .{pbuf[0..dir_len]}, 0);
    defer a.free(pack_path);

    var specs = std.ArrayList(@import("../pack.zig").PlanSpec).empty;
    defer @import("../pack.zig").deinitPlanSpecs(a, &specs);
    var nbuf: [256]u8 = undefined;
    for (0..n_exp) |e| {
        try @import("../pack.zig").pushPlanSpec(a, &specs, try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w13.hi2v7blob", .{e}), .u8, &.{b13.len});
        try @import("../pack.zig").pushPlanSpec(a, &specs, try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w13.hi2v7_scale_mult", .{e}), .f32, &.{rows});
        try @import("../pack.zig").pushPlanSpec(a, &specs, try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w13.hi2v7_inv_col_scale", .{e}), .f16, &.{cols});
        try @import("../pack.zig").pushPlanSpec(a, &specs, try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w2.hi2v7blob", .{e}), .u8, &.{b2.len});
        try @import("../pack.zig").pushPlanSpec(a, &specs, try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w2.hi2v7_scale_mult", .{e}), .f32, &.{rows});
        try @import("../pack.zig").pushPlanSpec(a, &specs, try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w2.hi2v7_inv_col_scale", .{e}), .f16, &.{cols});
    }
    const items = try @import("../pack.zig").allocPlanItems(a, specs.items);
    defer a.free(items);
    var sw = try hix2pack.PackStreamWriter.beginExclusive(a, pack_path, .{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = cols,
        .num_layers = 1,
        .vocab_size = 128,
        .n_experts = n_exp,
        .intermediate_size = rows / 2,
        .flags = hix2pack.PACK_FLAG_ARCH_QWEN4,
    }, items);
    defer sw.deinit();
    for (0..n_exp) |e| {
        try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w13.hi2v7blob", .{e}), b13);
        try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w13.hi2v7_scale_mult", .{e}), std.mem.sliceAsBytes(&sm));
        try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w13.hi2v7_inv_col_scale", .{e}), std.mem.sliceAsBytes(&ics));
        try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w2.hi2v7blob", .{e}), b2);
        try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w2.hi2v7_scale_mult", .{e}), std.mem.sliceAsBytes(&sm));
        try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L0.moe.e{d}.w2.hi2v7_inv_col_scale", .{e}), std.mem.sliceAsBytes(&ics));
    }
    _ = try sw.finish();

    var stream = try hix2pack.Hix2PackStream.open(a, pack_path, false, false);
    defer stream.deinit();

    // Under offload_moe=true, computeWeightVramBytesTpEx must exclude both blobs and sidecars,
    // keeping only descriptor reservations.
    const full_bytes = types.computeWeightVramBytesTpEx(stream.entries, n_exp, false, 1, false, false);
    const off_bytes = types.computeWeightVramBytesTpEx(stream.entries, n_exp, true, 1, false, false);
    try std.testing.expect(off_bytes < full_bytes);
    const expected_off = 64 * 1024 + (2 * n_exp) * (std.mem.alignForward(usize, @sizeOf(abi.Hix2Hi2V7Desc), 128) + 256);
    try std.testing.expectEqual(expected_off, off_bytes);

    // Streamed measurement must match pager staging end-to-end.
    const pb = (try Qwen4Weights.measureStreamedHi2V7PageBytesFromStream(a, &stream, null, 1, n_exp, null)).?;
    defer a.free(pb);
    var pager = try expert_pager.MoeExpertPager.initStaged(a, null, null, 1, n_exp, pb, .{
        .vram_slots_per_layer = 1,
        .min_slots_per_layer = 1,
        .shared_vram_slab = false,
        .non_inclusive = false,
    });
    defer pager.deinit();

    var layouts: [n_exp]expert_pager.Hi2V7ExpertLayout = undefined;
    for (0..n_exp) |e| {
        layouts[e] = .{
            .w13 = (try Qwen4Weights.readHi2V7ExpertSliceLayoutFromStream(&stream, null, 0, e, true, null)).?,
            .w2 = (try Qwen4Weights.readHi2V7ExpertSliceLayoutFromStream(&stream, null, 0, e, false, null)).?,
        };
    }
    const ctx = Qwen4Weights.Hi2V7PackLayerCopyCtx{
        .allocator = a,
        .sref = &stream,
        .mm_opt = null,
        .layer_idx = 0,
    };
    try pager.stageLayerHi2V7(0, .{
        .experts = &layouts,
        .copy_ctx = &ctx,
        .copy_fn = Qwen4Weights.Hi2V7PackLayerCopyCtx.copy,
    });

    var emu_w13: [n_exp]abi.Hix2Hi2V7Desc = @splat(std.mem.zeroes(abi.Hix2Hi2V7Desc));
    var emu_w2: [n_exp]abi.Hix2Hi2V7Desc = @splat(std.mem.zeroes(abi.Hix2Hi2V7Desc));
    pager.attachHostEmuHi2V7Descs(0, &emu_w13, &emu_w2);

    try pager.prepareLayerExperts(0, &.{0}, null);
    try pager.prepareLayerExperts(0, &.{1}, null);
    const va1 = pager.getExpertActiveSlotVa(0, 1).?;
    const m1 = pager.getExpertMeta(0, 1);
    try std.testing.expectEqual(va1 + m1.w13.codes_rel, emu_w13[1].codes_va);
    try std.testing.expectEqual(@as(u64, 0), emu_w2[1].row_scale_va);
    const slot1_ptr: [*]const u8 = @ptrFromInt(va1);
    const post_off: usize = @intCast(m1.w2.v7.?.post_unrot_scale_rel);
    const got_post: f32 = @bitCast(std.mem.readInt(u32, slot1_ptr[post_off..][0..4], .little));
    try std.testing.expectApproxEqAbs(@as(f32, 0.25 * 1.5), got_post, 1e-6);
}

pub const Qwen4ArbiterPlan = struct {
    arbiter: vram_arbiter.VramBudgetArbiter,
    kv_staging_ring: vram_arbiter.SharedStagingRing,
    expert_expansion_bytes: u64,
};

/// Single-source VRAM & staging plan for Qwen4 when `MoeExpertPager` shares VRAM
/// and pinned staging with QSA paged / `KirKvO1` KV caches (zero hardcoded sizes).
/// Retains the `SharedStagingRing` inside the returned plan so callers enforce the
/// `SdmaLane.bulk` reservation across the lifetime of the runtime.
pub fn planQwen4KvArbiterBudget(
    total_vram_bytes: u64,
    kfd_safety_reserve_bytes: u64,
    weights_bytes: u64,
    kv_tier0_bytes: u64,
    kv_landmark_bytes: u64,
    kv_scratch_bytes: u64,
    full_kv_baseline_bytes: u64,
    staging_ring_capacity_bytes: u64,
) !Qwen4ArbiterPlan {
    var arb = try vram_arbiter.VramBudgetArbiter.init(total_vram_bytes, kfd_safety_reserve_bytes);
    try arb.grant(.weights, weights_bytes);
    try arb.grant(.kv_tier0, kv_tier0_bytes);
    try arb.grant(.kv_landmark, kv_landmark_bytes);
    try arb.grant(.kv_scratch, kv_scratch_bytes);
    const ring = try vram_arbiter.SharedStagingRing.init(staging_ring_capacity_bytes);
    return .{
        .arbiter = arb,
        .kv_staging_ring = ring,
        .expert_expansion_bytes = arb.expertExpansionFromKvSavings(full_kv_baseline_bytes),
    };
}

test "planQwen4KvArbiterBudget routes saved KV bytes to MoeExpertPager and reserves bulk staging" {
    const GiB: u64 = 1024 * 1024 * 1024;
    const MiB: u64 = 1024 * 1024;
    const plan = try planQwen4KvArbiterBudget(
        32 * GiB,
        1 * GiB,
        22 * GiB,
        50 * MiB,
        20 * MiB,
        12 * MiB,
        2880 * MiB, // 262K INT8 Qwen4 full QSA KV baseline
        128 * MiB,
    );
    try std.testing.expect(plan.arbiter.invariantHolds());
    try std.testing.expectEqual(32 * MiB, plan.kv_staging_ring.kv_reserved_bytes);
    try std.testing.expectEqual(2880 * MiB - 82 * MiB, plan.expert_expansion_bytes);
    try std.testing.expectError(
        error.VramWatermarkExceeded,
        planQwen4KvArbiterBudget(16 * GiB, 1 * GiB, 15 * GiB, 50 * MiB, 0, 0, 2880 * MiB, 64 * MiB),
    );
}

pub const sliceStagePageBytes = pp_plan.sliceStagePageBytes;

test "computeHcI8OverheadForLayers scales strictly with PP stage layer count" {
    const mc = @import("config.zig").defaultModelConfig();
    const sh = try types.Qwen4ShardingPlan.init(&mc, 1, 0);
    const full = computeHcI8Overhead(&mc, sh);
    const plan = try pp_plan.planStages(mc.num_hidden_layers, 1, 3, 3, .{}, null);
    var sum: usize = 0;
    for (plan.slice()) |st| {
        const sb = computeHcI8OverheadForLayers(&mc, sh, st.layerCount());
        try std.testing.expect(sb > 0 and sb < full);
        sum += sb;
    }
    try std.testing.expectEqual(full, sum);

    var pb_full: [40]usize = undefined;
    for (&pb_full, 0..) |*v, i| v.* = (i + 1) * 1024;
    const s1 = sliceStagePageBytes(&pb_full, plan.stages[1]);
    try std.testing.expectEqual(@as(usize, plan.stages[1].layerCount()), s1.len);
    try std.testing.expectEqual(pb_full[plan.stages[1].layer_start], s1[0]);
    try std.testing.expectEqual(pb_full[plan.stages[1].layer_end - 1], s1[s1.len - 1]);
}

test "computePreflightWeightVramBytes covers heaviest EP rank when v7 expert sizes vary" {
    const t = std.testing;
    var mc = model_config.defaultsForArch(.qwen4_moe);
    mc.quant_format = .hi2_v7_0;
    mc.n_routed_experts = 256;
    mc.intermediate_size = 512;
    mc.shared_expert_intermediate_size = 512;

    var n_e0 = "L0.moe.e0.w13.hi2v7blob".*;
    var n_e1 = "L0.moe.e1.w13.hi2v7blob".*;
    const big_sz: u64 = 2 * 1024 * 1024;
    const small_sz: u64 = 256 * 1024;
    const entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &n_e0, .dtype = .u8, .ndim = 1, .shape = .{ big_sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = big_sz },
        .{ .name = &n_e1, .dtype = .u8, .ndim = 1, .shape = .{ small_sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = small_sz },
    };
    const est_tp2 = try computePreflightWeightVramBytes(&entries, &mc, false, 2, false, false, null);
    try t.expect(est_tp2 >= big_sz + 64 * 1024);

    // PP stage preflight must match the loader's EP arena estimate for unequal expert sizes.
    const st0 = pp_plan.StageSlice{ .stage_idx = 0, .pp_world = 2, .layer_start = 0, .layer_end = 20, .has_embed = true, .has_head = false };
    const st1 = pp_plan.StageSlice{ .stage_idx = 1, .pp_world = 2, .layer_start = 20, .layer_end = 40, .has_embed = false, .has_head = true };
    const sh_ep = try types.Qwen4ShardingPlan.initWithOptions(&mc, 2, 0, .{ .allow_hc_shard = false, .allow_moe_ep = true });
    const loader_st0 = types.computeWeightVramBytesTpExStageWithMoeBudget(&entries, mc.n_routed_experts, false, 2, false, false, st0, sh_ep.moeShardBudget(&mc));
    const preflight_st0 = try computePreflightWeightVramBytes(&entries, &mc, false, 2, false, false, st0);
    const preflight_st1 = try computePreflightWeightVramBytes(&entries, &mc, false, 2, false, false, st1);
    try t.expectEqual(loader_st0, preflight_st0);
    try t.expect(preflight_st0 > preflight_st1 + big_sz / 2);

    // Offloaded estimate remains on its non-EP path.
    const off_est = try computePreflightWeightVramBytes(&entries, &mc, true, 2, false, false, null);
    try t.expect(off_est < big_sz);
}
