const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const kb = @import("../../hal/kernel_bundle.zig");
pub const qsa_idx_abi = @import("qwen4_qsa_idx_abi.zig");
pub const hi2v7_moe_abi = @import("qwen4_hi2v7_moe_abi.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const KvOffloadMod = @import("../../mem/kv_offload.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_v7 = @import("../../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const vocab_head = @import("../../loader/vocab_head.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const ggml_quant = @import("../../loader/ggml_quant.zig");
const model_config = @import("../../loader/model_config.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const dense_gemm = @import("../dense_gemm.zig");
const spec = @import("../../spec/spec.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const ngram = @import("ngram.zig");
const moe_routing = @import("moe_routing.zig");
const moe_adaptive_skip = @import("../moe_adaptive_skip.zig");
const tp_policy = @import("../../sched/tp_policy.zig");
const pp_plan = @import("../../sched/pp_plan.zig");

pub const packQwen4RouterNormFlags = moe_routing.packRouterNormFlags;

comptime {
    if (@sizeOf(abi.Hix2Qwen4MtpGemmaNormArgs) != 40) @compileError("Hix2Qwen4MtpGemmaNormArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpBroadcastAddArgs) != 40) @compileError("Hix2Qwen4MtpBroadcastAddArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpSwigluArgs) != 32) @compileError("Hix2Qwen4MtpSwigluArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMoeGateUpArgs) != 48) @compileError("Hix2Qwen4MtpMoeGateUpArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMoeDownArgs) != 48) @compileError("Hix2Qwen4MtpMoeDownArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpDenseW8Args) != 48) @compileError("Hix2Qwen4MtpDenseW8Args size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMoeGateUpW8Args) != 56) @compileError("Hix2Qwen4MtpMoeGateUpW8Args size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMoeDownW8Args) != 56) @compileError("Hix2Qwen4MtpMoeDownW8Args size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpQ4LmArgmaxArgs) != 64) @compileError("Hix2Qwen4MtpQ4LmArgmaxArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMegaState) != 784) @compileError("Hix2Qwen4MtpMegaState size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMegaStepArgs) != 72) @compileError("Hix2Qwen4MtpMegaStepArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2HcMeanArgs) != 40) @compileError("Hix2Dflash2HcMeanArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2EmbedRmsNormArgs) != 48) @compileError("Hix2Dflash2EmbedRmsNormArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2RmsNormArgs) != 40) @compileError("Hix2Dflash2RmsNormArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2AddRmsNormArgs) != 48) @compileError("Hix2Dflash2AddRmsNormArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2W8GemmArgs) != 56) @compileError("Hix2Dflash2W8GemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2F16GemmArgs) != 56) @compileError("Hix2Dflash2F16GemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2GroupedConvArgs) != 64) @compileError("Hix2Dflash2GroupedConvArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2CtxKvPrepArgs) != 72) @compileError("Hix2Dflash2CtxKvPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2QkPrepArgs) != 104) @compileError("Hix2Dflash2QkPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2AttnArgs) != 72) @compileError("Hix2Dflash2AttnArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2SwigluArgs) != 32) @compileError("Hix2Dflash2SwigluArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2TopkArgs) != 64) @compileError("Hix2Dflash2TopkArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2ScoreEdgesArgs) != 88) @compileError("Hix2Dflash2ScoreEdgesArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2SelectorWalkArgs) != 48) @compileError("Hix2Dflash2SelectorWalkArgs size mismatch");
    if (@sizeOf(abi.Hix2VocabHeadClassDesc) != 56) @compileError("Hix2VocabHeadClassDesc size mismatch");
    if (@sizeOf(abi.Hix2VocabHeadQuantArgs) != 56) @compileError("Hix2VocabHeadQuantArgs size mismatch");
    if (@sizeOf(abi.Hix2VocabHeadGemmArgs) != 80) @compileError("Hix2VocabHeadGemmArgs size mismatch");
    if (@sizeOf(abi.Hix2VocabHeadGatherArgs) != 48) @compileError("Hix2VocabHeadGatherArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2ConvAddRmsNormArgs) != 80) @compileError("Hix2Dflash2ConvAddRmsNormArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2ConvW8GemmArgs) != 88) @compileError("Hix2Dflash2ConvW8GemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2ConvF16GemmArgs) != 88) @compileError("Hix2Dflash2ConvF16GemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaPrepArgs) != 152) @compileError("Hix2Qwen4QsaPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaIdxPrepArgs) != 96) @compileError("Hix2Qwen4QsaIdxPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4VitGemmArgs) != 64) @compileError("Hix2Qwen4VitGemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4VitPosAddArgs) != 48) @compileError("Hix2Qwen4VitPosAddArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4VitQkvRopeArgs) != 40) @compileError("Hix2Qwen4VitQkvRopeArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4VitAttnArgs) != 48) @compileError("Hix2Qwen4VitAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4EmbedInjectArgs) != 32) @compileError("Hix2Qwen4EmbedInjectArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaIdxTopkArgs) != 72) @compileError("Hix2Qwen4QsaIdxTopkArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4SpotlightArgs) != 152) @compileError("Hix2Qwen4SpotlightArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4RouterTopk8Args) != 56) @compileError("Hix2Qwen4RouterTopk8Args size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MoeCombineArgs) != 64) @compileError("Hix2Qwen4MoeCombineArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnArgs) != 112) @compileError("Hix2Qwen4QsaAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnSplitArgs) != 120) @compileError("Hix2Qwen4QsaAttnSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnReduceArgs) != 48) @compileError("Hix2Qwen4QsaAttnReduceArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvResolveItem) != 40) @compileError("Hix2Qwen4QsaKvResolveItem size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvResolveArgs) != 80) @compileError("Hix2Qwen4QsaKvResolveArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvCopyMissesArgs) != 56) @compileError("Hix2Qwen4QsaKvCopyMissesArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvStageCopyArgs) != 32) @compileError("Hix2Qwen4QsaKvStageCopyArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvResetRingArgs) != 40) @compileError("Hix2Qwen4QsaKvResetRingArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnRecurrenceBatchedArgs) != 144) @compileError("Hix2Qwen4GdnRecurrenceBatchedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnRecNormGateFwhtArgs) != 216) @compileError("Hix2Qwen4GdnRecNormGateFwhtArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnConvSilu2dArgs) != 48) @compileError("Hix2Qwen4GdnConvSilu2dArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnConvStateCommitArgs) != 32) @compileError("Hix2Qwen4GdnConvStateCommitArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnChunkPrepArgs) != 112) @compileError("Hix2Qwen4GdnChunkPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnChunkScanArgs) != 80) @compileError("Hix2Qwen4GdnChunkScanArgs size mismatch");
    if (@sizeOf(abi.Hix2MoeUniqueGroup) != 24) @compileError("Hix2MoeUniqueGroup size mismatch");
    if (@sizeOf(abi.Hix2V5GemvA8GroupedArgs) != 64) @compileError("Hix2V5GemvA8GroupedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4PleConvAddBankedArgs) != 120) @compileError("Hix2Qwen4PleConvAddBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnConvSiluBankedArgs) != 104) @compileError("Hix2Qwen4GdnConvSiluBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnRecNormGateFwhtBankedArgs) != 224) @compileError("Hix2Qwen4GdnRecNormGateFwhtBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnRecurrenceBankedArgs) != 144) @compileError("Hix2Qwen4GdnRecurrenceBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaIdxRingCommitBankedArgs) != 104) @compileError("Hix2Qwen4QsaIdxRingCommitBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MoeGroupSmallMArgs) != 40) @compileError("Hix2Qwen4MoeGroupSmallMArgs size mismatch");
    if (@sizeOf(abi.Hix2CpuTailSlotHdr) != 128) @compileError("Hix2CpuTailSlotHdr size mismatch");
    if (@sizeOf(abi.Hix2Qwen4CpuTailMergeArgs) != 64) @compileError("Hix2Qwen4CpuTailMergeArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4CpuTailFallbackQuantArgs) != 64) @compileError("Hix2Qwen4CpuTailFallbackQuantArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4CpuTailFallbackSwigluArgs) != 72) @compileError("Hix2Qwen4CpuTailFallbackSwigluArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4CpuTailFallbackPostArgs) != 40) @compileError("Hix2Qwen4CpuTailFallbackPostArgs size mismatch");
    if (@sizeOf(abi.Hix2GgmlDesc) != 64) @compileError("Hix2GgmlDesc size mismatch");
    if (@sizeOf(abi.Hix2GgmlQuantA8Args) != 48) @compileError("Hix2GgmlQuantA8Args size mismatch");
    if (@sizeOf(abi.Hix2GgmlGemvA8Args) != 72) @compileError("Hix2GgmlGemvA8Args size mismatch");
    if (@sizeOf(abi.Hix2GgmlGemvA8GroupedArgs) != 72) @compileError("Hix2GgmlGemvA8GroupedArgs size mismatch");
    if (@sizeOf(abi.Hix2GgmlGemmA8Args) != 88) @compileError("Hix2GgmlGemmA8Args size mismatch");
    if (@sizeOf(abi.Hix2FitqDesc) != 64) @compileError("Hix2FitqDesc size mismatch");
    if (@sizeOf(abi.Hix2FitqQuantA8Args) != 56) @compileError("Hix2FitqQuantA8Args size mismatch");
    if (@sizeOf(abi.Hix2FitqQuantA8Blk128Args) != 64) @compileError("Hix2FitqQuantA8Blk128Args size mismatch");
    if (@sizeOf(abi.Hix2FitqSwigluQuantA8Args) != 72) @compileError("Hix2FitqSwigluQuantA8Args size mismatch");
    if (@sizeOf(abi.Hix2FitqUnrotOutArgs) != 56) @compileError("Hix2FitqUnrotOutArgs size mismatch");
    if (@sizeOf(abi.Hix2FitqMoeUnrotReduceArgs) != 88) @compileError("Hix2FitqMoeUnrotReduceArgs size mismatch");
    if (@sizeOf(abi.Hix2FitqGemvA8Args) != 72) @compileError("Hix2FitqGemvA8Args size mismatch");
    if (@sizeOf(abi.Hix2FitqGemvA8GroupedArgs) != 72) @compileError("Hix2FitqGemvA8GroupedArgs size mismatch");
    if (@sizeOf(abi.Hix2FitqGemmA8Args) != 88) @compileError("Hix2FitqGemmA8Args size mismatch");
    if (@sizeOf(abi.Hix2FitqSplitKReduceUnrotArgs) != 56) @compileError("Hix2FitqSplitKReduceUnrotArgs size mismatch");
    if (@sizeOf(abi.Hix2FitqSwigluDualQuantA8Args) != 72) @compileError("Hix2FitqSwigluDualQuantA8Args size mismatch");
}

pub const q_pipe = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
pub const q_par = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };
pub const q_sys = hal.DispatchOpts{ .barrier = true, .acquire = .system, .release = .system, .flush_doorbell = false };

pub const GRAPH_MAX_BATCH: usize = 32;
pub const GRAPH_CACHE_CAP: usize = 32;
pub const GRAPH_KA_CAPACITY: usize = 2 * 1024 * 1024;
pub const SPLIT_GRAPH_CACHE_CAP: usize = 4;
pub const SPLIT_GRAPH_KA_CAP: usize = 96 * 1024;

pub const Qwen4GraphKey = struct {
    n_seqs: u16 = 0,
    m_tokens: u16 = 1,
    is_verify: u8 = 0,
    ple_mode: u8 = 0, // 0=none, 1=async (ple_e_va patched), 3=sync
    need_full_logits: u8 = 0,
    verify_num_banks: u8 = 0,
    io_slot: u8 = 0,
    sample_mask: u32 = 0,
    sampling_mask: u32 = 0,
    sparse_mask: u32 = 0,
    steer_enabled: bool = false,
    slots: [GRAPH_MAX_BATCH]u8 = @splat(0xFF),
    tok_lens: [GRAPH_MAX_BATCH]u8 = @splat(0),
    split_cnts: [GRAPH_MAX_BATCH]u8 = @splat(0),
};

pub const Qwen4GraphCache = aql_graph.AqlGraphCache(Qwen4GraphKey, GRAPH_CACHE_CAP, GRAPH_KA_CAPACITY);
pub const Qwen4GraphEntry = Qwen4GraphCache.Entry;
pub const Qwen4SplitGraphCache = aql_graph.SplitGraphCache(Qwen4GraphKey, SPLIT_GRAPH_CACHE_CAP, SPLIT_GRAPH_KA_CAP);

/// Maps a maximum per-batch verify/commit sequence length (1..8) to a small
/// fixed bucket schedule (`1, 4, 5, 8`) so batched verify & draft graphs stay
/// within <= 4 graph keys instead of thrashing GRAPH_CACHE_CAP = 32.
pub fn verifyBucketLen(max_ver_n: usize) usize {
    if (max_ver_n <= 1) return 1;
    if (max_ver_n <= 4) return 4;
    if (max_ver_n == 5) return 5;
    return 8;
}

pub const PleStorageMode = ngram.PleStorageMode;

pub const Qwen4EngineConfig = struct {
    max_seq_len: u32 = 8192,
    max_chunk: u32 = 256,
    max_active_seqs: usize = 2,
    served_model_name: []const u8 = "qwen4-35b-a3b",
    ple_storage: PleStorageMode = .auto,
    kv_mode: KvPagerMod.KvCacheMode = .fp16,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    moe_offload_vram_slots_per_layer: usize = 0,
    moe_offload_ram_slots_per_layer: usize = 0,
    moe_offload_disk_path: ?[]const u8 = null,
    moe_ssd_cache_dir: ?[]const u8 = null,
    moe_ssd_offload: ?bool = null,
    moe_non_inclusive: ?bool = null,
    moe_lookahead: bool = true,
    moe_cpu_cold: bool = true,
    moe_cpu_promote_hits: u8 = 2,
    moe_adaptive_skip: moe_adaptive_skip.MoeAdaptiveSkipMode = .off,
    no_vision: bool = false,
    spotlight_head_path: ?[]const u8 = null,
    host_embed: bool = false,
    hc_sharded_opt: ?bool = null,
    /// Optional read-only PLE RAM views borrowed from another in-process engine
    /// (must outlive this engine; skips re-reading/allocating `ple_static`).
    shared_ple: ?[]const PleShardBacking = null,
    enable_megakernel: bool = true,
    kv_blocks_per_layer: usize = 0,
    max_snapshots: usize = 16,
    max_vram_snapshots: ?usize = null,
    kv_offload_ram_mb: usize = 0,
    kv_offload_ram_slots: usize = 0,
    kv_offload_disk_path: ?[]const u8 = null,
    kv_resident_tokens: u32 = 0,
    kv_host_tokens: usize = 0,
    qsa_ws_vram_slots: u32 = 0,
    qsa_ws_indexer_budget_override: u32 = 0,
    decode_snapshot_interval: usize = 512,
    enable_graphs: bool = true,
    enforce_zero_eager_decode: bool = false,
    mixed_prefill_chunk: u32 = 0, // 0=auto (64 on simd>=160, else 32)
    speculator_mode: spec.SpeculatorMode = .auto,
    mtp_model_path: ?[]const u8 = null,
    dflash2_model_path: ?[]const u8 = null,
    solospec_adapter_path: ?[]const u8 = null,
    solospec_mask_token_id: ?u32 = null,
    solospec_lossy_topk: u32 = 0,
    solospec_litetree: spec.LiteTreeMode = .auto,
    solospec_block_mode: spec.SoloSpecBlockMode = .auto,
    // weightle.ss GLP (spec_version = 3) steering configuration
    steer_file: ?[]const u8 = null,
    steer_alpha: ?f32 = null,
    steer_layers: ?[]const u8 = null,
    steer_allow_hook_mismatch: bool = false,
    // Test-time MoE Top-k Scaling + Token-Alpha Norm Rescaling (Ebing & Glavas, arXiv:2612.13386)
    moe_topk_override: ?u32 = null,
    moe_token_alpha: model_config.MoeTokenAlphaMode = .auto,
    // Optional Pipeline Parallel stage slice (null = full model, PP=1).
    stage: ?pp_plan.StageSlice = null,
    // Allocate banked GDN verify snapshot pools on non-head PP stages for speculative verify.
    pp_alloc_verify_banks: bool = false,

    pub fn moeOffloadEnabled(self: Qwen4EngineConfig) bool {
        return self.moe_offload_vram_mb > 0 or self.moe_offload_vram_slots_per_layer > 0;
    }

    pub fn kvOffloadEnabled(self: Qwen4EngineConfig) bool {
        return self.kv_offload_ram_mb > 0 or self.kv_offload_ram_slots > 0;
    }
};

pub const Qwen4Kernels = struct {
    // HyperConnections
    hc_expand: hal.KernelDesc,
    hc_norm: hal.KernelDesc,
    hc_expand_chain: ?hal.KernelDesc = null,
    hc_norm_chain: ?hal.KernelDesc = null,
    hc_silu_div: hal.KernelDesc,
    hc_gate_mix: hal.KernelDesc,
    hc_combine: hal.KernelDesc,
    hc_combine_norm: hal.KernelDesc,
    hc_combine_norm_quant_inj: hal.KernelDesc,
    hc_cn_down_fused: ?hal.KernelDesc = null,
    hc_cn_down_i8_fused: ?hal.KernelDesc = null,
    moe_combine_hc_cn_down_fused: ?hal.KernelDesc = null,
    moe_combine_hc_cn_down_i8_fused: ?hal.KernelDesc = null,
    hc_up_copy_s: ?hal.KernelDesc = null,
    hc_up_copy_s_quant_a8: ?hal.KernelDesc = null,
    hc_up_copy_s_i8_quant_a8: ?hal.KernelDesc = null,
    hc_up_gate_mix_quant_a8_m: ?hal.KernelDesc = null,
    hc_up_gate_mix_1cw_m: ?hal.KernelDesc = null,
    hc_up_i8_1cw_m: ?hal.KernelDesc = null,
    hc_up_i8_32c_quant_a8_m: ?hal.KernelDesc = null,
    hc_down_i8_m: ?hal.KernelDesc = null,
    hc_quant_rows_i8_metal: ?hal.KernelDesc = null,
    hc_down_nax_64x128_i8: ?hal.KernelDesc = null,
    hc_up_nax_64x128_i8: ?hal.KernelDesc = null,
    fitq2_quant_a8_wave: ?hal.KernelDesc = null,
    hc_up_gate_mix_quant_v5_m: ?hal.KernelDesc = null,
    hc_down_silu_inj: hal.KernelDesc,
    hc_down_silu_inj_m: ?hal.KernelDesc = null,
    hc_up_gate_mix: hal.KernelDesc,
    hc_inj: hal.KernelDesc,
    hc_up_gate_mix_32x64: hal.KernelDesc,
    hc_up_gate_mix_64x64: hal.KernelDesc,
    hc_quant_rows_i8: hal.KernelDesc,
    hc_up_gate_mix_64x64_i8: hal.KernelDesc,
    hc_up_gate_mix_64x128_i8: hal.KernelDesc,
    hc_up_gate_mix_64x128_i8_shat8: hal.KernelDesc,
    hc_down_silu_inj_64x64_i8: hal.KernelDesc,
    hc_down_silu_inj_64x64_4w_i8: hal.KernelDesc,
    hc_down_silu_inj_64x80_i8: hal.KernelDesc,
    hc_down_silu_inj_gemv_i8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    hc_up_gate_mix_gemv_i8_m1: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    hc_up_gate_mix_gemv_i8_m4: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    hc_up_gate_mix_gemv_i8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    hc_down_splitk_64x128_i8: hal.KernelDesc,
    hc_down_splitk_64x80_i8: hal.KernelDesc,
    hc_down_splitk_reduce_f16: hal.KernelDesc,
    hc_inj_i8: hal.KernelDesc,
    // PLE
    ple_gate: hal.KernelDesc,
    ple_conv_add: hal.KernelDesc,
    ple_conv_update_state: hal.KernelDesc,
    ple_conv_add_banked: hal.KernelDesc,
    ple_kv_proj: hal.KernelDesc,
    // GDN
    gdn_conv_silu: hal.KernelDesc,
    gdn_conv_silu_batch: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gdn_conv_silu_banked: hal.KernelDesc,
    gdn_conv_silu_2d: hal.KernelDesc,
    gdn_conv_state_commit: hal.KernelDesc,
    gdn_step: hal.KernelDesc,
    gdn_rec_reg: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gdn_recurrence: hal.KernelDesc,
    gdn_recurrence_nt: hal.KernelDesc,
    gdn_recurrence_batched: hal.KernelDesc,
    gdn_recurrence_batched_nt: hal.KernelDesc,
    gdn_recurrence_banked: hal.KernelDesc,
    gdn_recurrence_banked_nt: hal.KernelDesc,
    gdn_norm_gate: hal.KernelDesc,
    gdn_norm_gate_fwht: hal.KernelDesc,
    gdn_rec_norm_gate_fwht: hal.KernelDesc,
    gdn_rec_norm_gate_fwht_nt: hal.KernelDesc,
    gdn_rec_norm_gate_fwht_banked: hal.KernelDesc,
    gdn_rec_norm_gate_fwht_banked_nt: hal.KernelDesc,
    gdn_chunk_prep_16: hal.KernelDesc,
    gdn_chunk_prep_32: hal.KernelDesc,
    gdn_chunk_scan_16: hal.KernelDesc,
    gdn_chunk_scan_16_nt: hal.KernelDesc,
    gdn_chunk_scan_32: hal.KernelDesc,
    gdn_chunk_scan_32_nt: hal.KernelDesc,
    // QSA
    qsa_prep: hal.KernelDesc,
    qsa_idx_prep: hal.KernelDesc,
    qsa_idx_prep_commit: ?hal.KernelDesc = null,
    qsa_idx_prep_prefill: hal.KernelDesc,
    qsa_idx_ring_commit: hal.KernelDesc,
    qsa_idx_ring_commit_banked: hal.KernelDesc,
    qsa_idx_topk: hal.KernelDesc,
    qsa_idx_score_gemm: hal.KernelDesc,
    qsa_idx_score_decode: ?hal.KernelDesc = null,
    qsa_idx_topk_select: hal.KernelDesc,
    qsa_attn: hal.KernelDesc,
    qsa_attn_batch: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    qsa_attn_split: hal.KernelDesc,
    qsa_attn_prefill: hal.KernelDesc,
    qsa_union_2tok: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    qsa_attn_2tok: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    qsa_attn_prefill_split: hal.KernelDesc,
    qsa_attn_prefill_br1_wmma: ?hal.KernelDesc = null,
    qsa_attn_prefill_bm16: hal.KernelDesc,
    qsa_attn_prefill_bm16_split: hal.KernelDesc,
    qsa_attn_prefill_bm16_p1: hal.KernelDesc,
    qsa_attn_prefill_bm16_p1_br4_128t: ?hal.KernelDesc = null,
    qsa_attn_prefill_bm16_p1_split: hal.KernelDesc,
    qsa_attn_reduce: hal.KernelDesc,
    qsa_attn_tree: ?hal.KernelDesc = null,
    qsa_prep_rkv: ?hal.KernelDesc = null,
    qsa_attn_rkv_8b: ?hal.KernelDesc = null,
    qsa_attn_split_rkv_8b: ?hal.KernelDesc = null,
    qsa_attn_rkv_6b: ?hal.KernelDesc = null,
    qsa_attn_split_rkv_6b: ?hal.KernelDesc = null,
    qsa_attn_rkv_5b: ?hal.KernelDesc = null,
    qsa_attn_split_rkv_5b: ?hal.KernelDesc = null,
    qsa_attn_rkv_4b: ?hal.KernelDesc = null,
    qsa_attn_split_rkv_4b: ?hal.KernelDesc = null,
    qsa_attn_rkv_hi4: ?hal.KernelDesc = null,
    qsa_attn_split_rkv_hi4: ?hal.KernelDesc = null,
    qsa_attn_prefill_rkv_8b: ?hal.KernelDesc = null,
    qsa_attn_prefill_split_rkv_8b: ?hal.KernelDesc = null,
    qsa_attn_prefill_rkv_6b: ?hal.KernelDesc = null,
    qsa_attn_prefill_split_rkv_6b: ?hal.KernelDesc = null,
    qsa_attn_prefill_rkv_5b: ?hal.KernelDesc = null,
    qsa_attn_prefill_split_rkv_5b: ?hal.KernelDesc = null,
    qsa_attn_prefill_rkv_4b: ?hal.KernelDesc = null,
    qsa_attn_prefill_split_rkv_4b: ?hal.KernelDesc = null,
    qsa_attn_prefill_rkv_hi4: ?hal.KernelDesc = null,
    qsa_attn_prefill_split_rkv_hi4: ?hal.KernelDesc = null,
    qsa_attn_2tok_rkv_8b: ?hal.KernelDesc = null,
    qsa_attn_2tok_rkv_6b: ?hal.KernelDesc = null,
    qsa_attn_2tok_rkv_5b: ?hal.KernelDesc = null,
    qsa_attn_2tok_rkv_4b: ?hal.KernelDesc = null,
    qsa_tail_warmup: hal.KernelDesc,
    qsa_miss_plan: hal.KernelDesc,
    qsa_kv_resolve_meta: hal.KernelDesc,
    qsa_kv_copy_misses: hal.KernelDesc,
    qsa_kv_stage_copy: hal.KernelDesc,
    qsa_kv_reset_ring: hal.KernelDesc,
    qsa_spotlight_lse: ?hal.KernelDesc = null,
    qsa_spotlight_accum: ?hal.KernelDesc = null,
    // MoE + Embed
    router_topk8: hal.KernelDesc,
    router_topk8_chain: ?hal.KernelDesc = null,
    router_logits: hal.KernelDesc,
    router_logits_m8: ?hal.KernelDesc = null,
    router_logits_nax_sk32: ?hal.KernelDesc = null,
    router_select: hal.KernelDesc,
    router_select_batch: hal.KernelDesc,
    router_select_batch_sk32: ?hal.KernelDesc = null,
    moe_combine: hal.KernelDesc,
    moe_combine_ep: hal.KernelDesc,
    moe_combine_chain: ?hal.KernelDesc = null,
    moe_combine_ep_chain: ?hal.KernelDesc = null,
    moe_unrot_combine_ep: hal.KernelDesc,
    moe_unrot_combine_ep_v5: hal.KernelDesc,
    moe_hc_combine: hal.KernelDesc,
    moe_hc_combine_norm: hal.KernelDesc,
    moe_hc_combine_norm_prefill: hal.KernelDesc,
    embed_int8: hal.KernelDesc,
    embed_int8_chain: ?hal.KernelDesc = null,
    embed_inject: hal.KernelDesc,
    // Common ops
    dense_gemv: hal.KernelDesc,
    dense_gemv_m8: hal.KernelDesc,
    dense_gemv_m8_r2: ?hal.KernelDesc = null,
    dense_gemv_pair: ?hal.KernelDesc = null,
    dense_gemm: dense_gemm.Kernels,
    softcap_argmax: hal.KernelDesc,
    softcap_argmax_val: hal.KernelDesc,
    softcap_argmax_part: hal.KernelDesc,
    softcap_argmax_final: hal.KernelDesc,
    sample_logits: hal.KernelDesc,
    softcap_argmax_chain: ?hal.KernelDesc = null,
    softcap_argmax_part_chain: ?hal.KernelDesc = null,
    softcap_argmax_final_chain: ?hal.KernelDesc = null,
    sample_logits_chain: ?hal.KernelDesc = null,
    copy_bytes_u32: hal.KernelDesc,
    batch_copy_u32: hal.KernelDesc,
    // HI2 v5.0 & MoE sort
    v5_fwht_quant: hal.KernelDesc,
    v5_fwht_quant_multirow: hal.KernelDesc,
    v5_unrot_out128: hal.KernelDesc,
    v5_gemv_a8: hal.KernelDesc,
    v5_gemv_a8_splitk: hal.KernelDesc,
    v5_gemv_a8_cta_sk2: hal.KernelDesc,
    v5_gemv_a8_cta_sk4: hal.KernelDesc,
    v5_gemv_a8_cta_sk4_conv_silu: hal.KernelDesc,
    v5_gemv_a8_grouped: hal.KernelDesc,
    v5_gemv_a8_cta_sk2_grouped: hal.KernelDesc,
    v5_gemv_a8_cta_sk4_grouped: hal.KernelDesc,
    v5_gemv_a8_cta_sk4_m8: hal.KernelDesc,
    v5_gemv_a8_cta_sk4_conv_silu_m8: hal.KernelDesc,
    moe_group_small_m: hal.KernelDesc,
    v5_gemm_a8: hal.KernelDesc,
    v5_gemm_a8_splitk: hal.KernelDesc,
    v5_gemm_a8_bm16: hal.KernelDesc,
    v5_gemm_a8_bm16_splitk: hal.KernelDesc,
    v5_splitk_reduce: hal.KernelDesc,
    moe_sort_tiles: hal.KernelDesc,
    // HI2 v6.0 kernels
    v6_gemv_a8: hal.KernelDesc,
    v6_gemv_a8_cta_sk4: hal.KernelDesc,
    v6_gemv_a8_smallk: hal.KernelDesc,
    v6_gemv_a8_m4: hal.KernelDesc,
    v6_gemv_a8_m6: hal.KernelDesc,
    v6_gemv_a8_m8: hal.KernelDesc,
    v6_gemv_a8_grouped: hal.KernelDesc,
    v6_gemm_a8: hal.KernelDesc,
    v6_gemm_a8_bm16: hal.KernelDesc,
    v6_gemm_a8_bm64: hal.KernelDesc,
    v6_gemm_a8_bm32_bn128: hal.KernelDesc,
    v6_gemm_a8_bm32_bn128_plain8: hal.KernelDesc,
    v6_gemm_a8_bm32_bn128_cid9: hal.KernelDesc,
    v6_gemm_a8_bm64_bn128: hal.KernelDesc,
    v6_gemm_a8_bm64_bn128_plain8: hal.KernelDesc,
    v6_gemm_a8_bm64_bn128_cid9: hal.KernelDesc,
    v6_gemm_a8_splitk: hal.KernelDesc,
    v6_gemm_a8_bm16_splitk: hal.KernelDesc,
    v6_gemm_a8_bm64_splitk: hal.KernelDesc,
    v6_splitk_reduce: hal.KernelDesc,
    v6_decode_to_i8_nosoa: hal.KernelDesc,
    v6_decode_to_i8_soa: hal.KernelDesc,
    v6_pf_dot4_64x128x64: hal.KernelDesc,
    v6_pf_dot4_64x128x64_blk: hal.KernelDesc,
    v6_pf_dot4_64x128x64_splitk: hal.KernelDesc,
    v6_pf_dot4_64x128x64_blk_splitk: hal.KernelDesc,
    v6_mul_row_scale: hal.KernelDesc,
    v6_mul_row_scale_moe: hal.KernelDesc,
    v6_unrot_out_128: hal.KernelDesc,
    v6_unrot_out_128_moe: hal.KernelDesc,
    // Persistent decode megakernel
    decode_megakernel: hal.KernelDesc,
    decode_megakernel_prof: hal.KernelDesc,
    decode_megakernel_v6: hal.KernelDesc,
    decode_megakernel_tp: hal.KernelDesc,
    decode_megakernel_v6_tp: hal.KernelDesc,
    decode_megakernel_v6_tp_prof: hal.KernelDesc,
    decode_megakernel_fitq2: hal.KernelDesc,
    decode_megakernel_fitq2_tp: hal.KernelDesc,
    verify_megakernel: hal.KernelDesc,
    verify_megakernel_v6: hal.KernelDesc,
    verify_megakernel_tp: hal.KernelDesc,
    verify_megakernel_v6_tp: hal.KernelDesc,
    verify_megakernel_v6_tp_prof: hal.KernelDesc,
    verify_attn_slice_v6: hal.KernelDesc,
    verify_attn_slice_v6_tp: hal.KernelDesc,
    verify_gdn_slice_v6: hal.KernelDesc,
    verify_gdn_slice_v6_tp: hal.KernelDesc,
    verify_gdn_slice_v6_prof: hal.KernelDesc,
    verify_gdn_slice_v6_tp_prof: hal.KernelDesc,
    verify_qsa_slice_v6: hal.KernelDesc,
    verify_qsa_slice_v6_tp: hal.KernelDesc,
    verify_qsa_slice_v6_prof: hal.KernelDesc,
    verify_qsa_slice_v6_tp_prof: hal.KernelDesc,
    verify_lm_slice_v6: hal.KernelDesc,
    verify_lm_slice_v6_tp: hal.KernelDesc,
    verify_lm_slice_v6_prof: hal.KernelDesc,
    verify_lm_slice_v6_tp_prof: hal.KernelDesc,
    verify_moe_layer_v6: hal.KernelDesc,
    verify_moe_layer_v6_tp: hal.KernelDesc,
    verify_moe_layer_v6_prof: hal.KernelDesc,
    verify_moe_layer_v6_tp_prof: hal.KernelDesc,
    verify_megakernel_v6_m8: hal.KernelDesc,
    verify_megakernel_v6_tp_m8: hal.KernelDesc,
    verify_megakernel_v6_tp_prof_m8: hal.KernelDesc,
    verify_attn_slice_v6_m8: hal.KernelDesc,
    verify_attn_slice_v6_tp_m8: hal.KernelDesc,
    verify_gdn_slice_v6_m8: hal.KernelDesc,
    verify_gdn_slice_v6_tp_m8: hal.KernelDesc,
    verify_gdn_slice_v6_prof_m8: hal.KernelDesc,
    verify_gdn_slice_v6_tp_prof_m8: hal.KernelDesc,
    verify_qsa_slice_v6_m8: hal.KernelDesc,
    verify_qsa_slice_v6_tp_m8: hal.KernelDesc,
    verify_qsa_slice_v6_prof_m8: hal.KernelDesc,
    verify_qsa_slice_v6_tp_prof_m8: hal.KernelDesc,
    verify_lm_slice_v6_m8: hal.KernelDesc,
    verify_lm_slice_v6_tp_m8: hal.KernelDesc,
    verify_lm_slice_v6_prof_m8: hal.KernelDesc,
    verify_lm_slice_v6_tp_prof_m8: hal.KernelDesc,
    verify_moe_layer_v6_m8: hal.KernelDesc,
    verify_moe_layer_v6_tp_m8: hal.KernelDesc,
    verify_moe_layer_v6_prof_m8: hal.KernelDesc,
    verify_moe_layer_v6_tp_prof_m8: hal.KernelDesc,
    verify_gdn_slice_fitq2: hal.KernelDesc,
    verify_gdn_slice_fitq2_tp: hal.KernelDesc,
    verify_gdn_slice_fitq2_m8: hal.KernelDesc,
    verify_gdn_slice_fitq2_tp_m8: hal.KernelDesc,
    verify_qsa_slice_fitq2: hal.KernelDesc,
    verify_qsa_slice_fitq2_tp: hal.KernelDesc,
    verify_qsa_slice_fitq2_m8: hal.KernelDesc,
    verify_qsa_slice_fitq2_tp_m8: hal.KernelDesc,
    verify_lm_slice_fitq2: hal.KernelDesc,
    verify_lm_slice_fitq2_tp: hal.KernelDesc,
    verify_lm_slice_fitq2_m8: hal.KernelDesc,
    verify_lm_slice_fitq2_tp_m8: hal.KernelDesc,
    verify_moe_layer_fitq2: hal.KernelDesc,
    verify_moe_layer_fitq2_tp: hal.KernelDesc,
    verify_moe_layer_fitq2_m8: hal.KernelDesc,
    verify_moe_layer_fitq2_tp_m8: hal.KernelDesc,
    verify_gdn_slice_hi2v7: hal.KernelDesc,
    verify_gdn_slice_hi2v7_tp: hal.KernelDesc,
    verify_gdn_slice_hi2v7_m8: hal.KernelDesc,
    verify_gdn_slice_hi2v7_tp_m8: hal.KernelDesc,
    verify_qsa_slice_hi2v7: hal.KernelDesc,
    verify_qsa_slice_hi2v7_tp: hal.KernelDesc,
    verify_qsa_slice_hi2v7_m8: hal.KernelDesc,
    verify_qsa_slice_hi2v7_tp_m8: hal.KernelDesc,
    verify_lm_slice_hi2v7: hal.KernelDesc,
    verify_lm_slice_hi2v7_tp: hal.KernelDesc,
    verify_lm_slice_hi2v7_m8: hal.KernelDesc,
    verify_lm_slice_hi2v7_tp_m8: hal.KernelDesc,
    verify_moe_layer_hi2v7: hal.KernelDesc,
    verify_moe_layer_hi2v7_tp: hal.KernelDesc,
    verify_moe_layer_hi2v7_m8: hal.KernelDesc,
    verify_moe_layer_hi2v7_tp_m8: hal.KernelDesc,
    // Wave 2 HI2v5 & MoE sort additions
    moe_sort_hist: hal.KernelDesc,
    moe_sort_scatter: hal.KernelDesc,
    moe_sort_tiles_1cta: hal.KernelDesc,
    v5_gemm_a8_bm64: hal.KernelDesc,
    v5_gemm_a8_bm64_splitk: hal.KernelDesc,
    v5_gemm_a8_bm64_bn128: hal.KernelDesc,
    v5_gemm_a8_bm64_bn128_splitk: hal.KernelDesc,
    moe_unrot_swiglu_fwht_i8: hal.KernelDesc,
    moe_unrot_swiglu_fwht_v6_i8: hal.KernelDesc,
    cpu_tail_merge: hal.KernelDesc,
    cpu_tail_fallback_quant: hal.KernelDesc,
    cpu_tail_fallback_swiglu: hal.KernelDesc,
    cpu_tail_fallback_post: hal.KernelDesc,
    // MTP speculative drafter kernels
    mtp_gemma_rmsnorm: hal.KernelDesc,
    mtp_broadcast_add: hal.KernelDesc,
    mtp_swiglu: hal.KernelDesc,
    mtp_moe_gate_up: hal.KernelDesc,
    mtp_moe_down: hal.KernelDesc,
    mtp_dense_w8a16: hal.KernelDesc,
    mtp_dense_w8a16_prefill: hal.KernelDesc,
    mtp_moe_gate_up_w8a16: hal.KernelDesc,
    mtp_moe_gate_up_w8a16_r2w4: ?hal.KernelDesc = null,
    mtp_moe_down_w8a16: hal.KernelDesc,
    mtp_q4_lm_argmax_part: hal.KernelDesc,
    mtp_q4_lm_argmax_part_h8k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    mtp_embed_gemma_norm: hal.KernelDesc,
    mtp_dense_gate_up_swiglu_w8a16: hal.KernelDesc,
    mtp_draft_mega: hal.KernelDesc,
    mtp_draft_mega_tp: hal.KernelDesc,
    // DFlash2 speculative drafter kernels
    dflash2: DFlash2Kernels,
    // NVIDIA SoloSpec speculative decoding kernels (HIX2-KIR)
    solospec: SoloSpecKernels,
    // weightle.ss GLP activation steering kernels (shared glp_common.hsaco)
    glp: glp_runtime.GlpKernels,
    // Unified GGML quantized kernels (ggml_quant.hsaco)
    ggml: GgmlKernels,
    // Native FITQ 1.x + 2.0 quantized kernels (fitq2_quant.hsaco / fitq2_metal.metallib)
    fitq: FitqKernels,
    fitq2: Fitq2Kernels,
    // Vocab-weighted variable-bitwidth LM head kernels (vocab_head.hsaco)
    vocab_head: VocabHeadKernels,
    // HI2 v7.0 (`HI2BLOB7`) kernels (`hi2_v7.hsaco` / `hi2_v7.metallib`, optional)
    hi2_v7: ?hi2_v7_loader.Hi2V7Kernels = null,
    moe_adaptive_skip: ?hal.KernelDesc = null,
    /// True when loaded via `loadQwen4KernelsMetal` (subset of kernels populated;
    /// full PLE/GDN/QSA/MoE forward fails closed until remaining Metal kernels land).
    is_metal: bool = false,
};

pub const FitqCodeKernels = fitq_loader_common.Fitq2CodeKernels;
pub const Fitq2Kernels = fitq_loader_common.Fitq2Kernels;

pub const FitqKernels = struct {
    loaded: bool = false,
    quant_a8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    swiglu_quant_a8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    unrot_out: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    moe_unrot_reduce: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    splitk_reduce: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    by_code: [8]FitqCodeKernels = std.mem.zeroes([8]FitqCodeKernels),

    pub fn forCode(self: *const FitqKernels, code_id: u32) FitqCodeKernels {
        return self.by_code[@min(code_id, 7)];
    }

    pub fn loadFromModule(device: hal.DeviceHAL, fitq_mod: hal.ModuleHandle) !FitqKernels {
        var fk: FitqKernels = .{
            .loaded = true,
            .quant_a8 = try device.getKernel(fitq_mod, "hix2_fitq_quant_a8"),
            .swiglu_quant_a8 = try device.getKernel(fitq_mod, "hix2_fitq_swiglu_quant_a8"),
            .unrot_out = try device.getKernel(fitq_mod, "hix2_fitq_unrot_out"),
            .moe_unrot_reduce = try device.getKernel(fitq_mod, "hix2_fitq_moe_unrot_reduce"),
            .splitk_reduce = try device.getKernel(fitq_mod, "hix2_fitq_splitk_reduce"),
            .by_code = undefined,
        };
        inline for (.{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8" }, 0..) |sfx, ci| {
            fk.by_code[ci] = .{
                .gemv_a8 = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemv_a8"),
                .gemv_a8_cta_sk4 = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemv_a8_cta_sk4"),
                .gemv_a8_grouped = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemv_a8_grouped"),
                .gemv_a8_cta_sk4_grouped = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemv_a8_cta_sk4_grouped"),
                .gemm_a8 = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemm_a8"),
                .gemm_a8_splitk = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemm_a8_splitk"),
                .gemm_a8_bm16 = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemm_a8_bm16"),
                .gemm_a8_bm16_splitk = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemm_a8_bm16_splitk"),
                .gemm_a8_bm64 = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemm_a8_bm64"),
                .gemm_a8_bm64_splitk = try device.getKernel(fitq_mod, "hix2_fitq_" ++ sfx ++ "_gemm_a8_bm64_splitk"),
            };
        }
        return fk;
    }

    /// Loads unified `fitq2_quant.hsaco` and resolves all FITQ 1.x kernel entrypoints for `dev_idx`.
    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !FitqKernels {
        const fitq_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "fitq2_quant.hsaco");
        return try loadFromModule(device, fitq_mod);
    }
};

pub const VocabHeadKernels = struct {
    loaded: bool = false,
    quant_a16: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    nt1_stage: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    nt2_stage: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    nt3_scatter: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    nt4_scatter: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gather: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
};

pub const VocabHeadWeight = struct {
    n_classes: u32,
    total_padded: u32,
    vocab_local: u32,
    k_cols: u32,
    rot_in: u16,
    col_seed: u32,
    col_off: u32,
    classes_desc: arena_mod.VramSlice,
    row_map: arena_mod.VramSlice,
    vrow_to_stage: arena_mod.VramSlice,
    x_hi: arena_mod.VramSlice,
    x_lo: arena_mod.VramSlice,
    x_scale: arena_mod.VramSlice,
    stage: arena_mod.VramSlice,
    fallback_v6: [vocab_head.MAX_CLASSES]?V5WeightHandle = @splat(null),
    fallback_stage_offs: [vocab_head.MAX_CLASSES]u32 = @splat(0),
    has_dense_fallback: bool = false,
};

pub const GgmlKindKernels = struct {
    gemv_a8: hal.KernelDesc,
    gemv_a8_cta_sk4: hal.KernelDesc,
    gemv_a8_grouped: hal.KernelDesc,
    gemv_a8_cta_sk4_grouped: hal.KernelDesc,
    gemm_a8: hal.KernelDesc,
    gemm_a8_splitk: hal.KernelDesc,
    gemm_a8_bm16: hal.KernelDesc,
    gemm_a8_bm16_splitk: hal.KernelDesc,
    gemm_a8_bm64: hal.KernelDesc,
    gemm_a8_bm64_splitk: hal.KernelDesc,
};

pub const GgmlKernels = struct {
    loaded: bool = false,
    quant_a8: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    splitk_reduce: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    by_kind: [6]GgmlKindKernels = std.mem.zeroes([6]GgmlKindKernels),

    pub fn forKind(self: *const GgmlKernels, kind: ggml_quant.GgmlKind) GgmlKindKernels {
        return self.by_kind[@backingInt(kind)];
    }
};

pub const DFlash2Kernels = struct {
    hc_mean: hal.KernelDesc,
    embed_rmsnorm: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    add_rmsnorm: hal.KernelDesc,
    w8_gemm: hal.KernelDesc,
    f16_gemm: hal.KernelDesc,
    grouped_conv: hal.KernelDesc,
    conv_add_rmsnorm: hal.KernelDesc,
    conv_w8_gemm: hal.KernelDesc,
    conv_f16_gemm: hal.KernelDesc,
    ctx_kv_prep: hal.KernelDesc,
    qk_prep: hal.KernelDesc,
    attn: hal.KernelDesc,
    swiglu: hal.KernelDesc,
    topk16_part: hal.KernelDesc,
    topk16_final: hal.KernelDesc,
    score_edges: hal.KernelDesc,
    selector_walk: hal.KernelDesc,
    tp_bcast: hal.KernelDesc,
    tp_topk16_merge: hal.KernelDesc,
    hc_mean_chain: ?hal.KernelDesc = null,
    embed_rmsnorm_chain: ?hal.KernelDesc = null,
    rmsnorm_chain: ?hal.KernelDesc = null,
    add_rmsnorm_chain: ?hal.KernelDesc = null,
    w8_gemm_chain: ?hal.KernelDesc = null,
    f16_gemm_chain: ?hal.KernelDesc = null,
    grouped_conv_chain: ?hal.KernelDesc = null,
    ctx_kv_prep_chain: ?hal.KernelDesc = null,
    qk_prep_chain: ?hal.KernelDesc = null,
    attn_chain: ?hal.KernelDesc = null,
    swiglu_chain: ?hal.KernelDesc = null,
    topk16_part_chain: ?hal.KernelDesc = null,
    topk16_final_chain: ?hal.KernelDesc = null,
    score_edges_chain: ?hal.KernelDesc = null,
    selector_walk_chain: ?hal.KernelDesc = null,
};

pub const SoloSpecKernels = struct {
    soft_embed: hal.KernelDesc,
    lora_down: hal.KernelDesc,
    lora_up_add: hal.KernelDesc,
    carry_part: hal.KernelDesc,
    carry_final: hal.KernelDesc,
    carry_tp_merge: hal.KernelDesc,
    router_shared_topk: hal.KernelDesc,
    litetree_cand_part: hal.KernelDesc,
    litetree_cand_final: hal.KernelDesc,
    litetree_proj: hal.KernelDesc,
    litetree_score: hal.KernelDesc,
};

pub fn loadQwen4KernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
) !Qwen4Kernels {
    return loadQwen4KernelsForDevEx(allocator, io, device, hsaco_dir, dev_idx, false, false);
}

const QsaIdxKernels = struct {
    qsa_idx_prep: hal.KernelDesc,
    qsa_idx_ring_commit: hal.KernelDesc,
    qsa_idx_topk: hal.KernelDesc,
};

fn loadQsaIdxBundle(device: hal.DeviceHAL, q4m_mod: hal.ModuleHandle) !QsaIdxKernels {
    const meta = qsa_idx_abi.Qwen4OpsBundle;
    comptime {
        if (@sizeOf(qsa_idx_abi.Hix2Qwen4QsaIdxPrepArgs) != @sizeOf(abi.Hix2Qwen4QsaIdxPrepArgs)) {
            @compileError("qsa_idx_abi.Hix2Qwen4QsaIdxPrepArgs size diverged from abi");
        }
        if (@sizeOf(qsa_idx_abi.Hix2Qwen4QsaIdxTopkArgs) != @sizeOf(abi.Hix2Qwen4QsaIdxTopkArgs)) {
            @compileError("qsa_idx_abi.Hix2Qwen4QsaIdxTopkArgs size diverged from abi");
        }
        if (meta.kernels.len != 3) @compileError("expected 3 kernels in Qwen4OpsBundle");
    }
    return try kb.loadRequired(QsaIdxKernels, device, q4m_mod, .{
        .qsa_idx_prep = meta.kernels[0].symbol ++ "",
        .qsa_idx_ring_commit = meta.kernels[1].symbol ++ "",
        .qsa_idx_topk = meta.kernels[2].symbol ++ "",
    });
}

fn loadQwen4KernelsMetal(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
    load_steer: bool,
    load_solospec: bool,
) !Qwen4Kernels {
    const q4m_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_ops.hsaco");
    const common_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "common_ops.hsaco");
    const dgemm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco");
    const v6_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v6.hsaco");
    var k = std.mem.zeroes(Qwen4Kernels);
    k.hc_expand = try device.getKernel(q4m_mod, "hix2_qwen4_hc_expand_f16");
    k.hc_norm = try device.getKernel(q4m_mod, "hix2_qwen4_hc_norm_f16");
    k.hc_silu_div = try device.getKernel(q4m_mod, "hix2_qwen4_hc_silu_div_f16");
    k.hc_gate_mix = try device.getKernel(q4m_mod, "hix2_qwen4_hc_gate_mix_f16");
    k.hc_combine = try device.getKernel(q4m_mod, "hix2_qwen4_hc_combine_f16");
    k.hc_combine_norm = try device.getKernel(q4m_mod, "hix2_qwen4_hc_combine_norm_f16");
    k.hc_combine_norm_quant_inj = device.getKernel(q4m_mod, "hix2_qwen4_hc_combine_norm_quant_inj_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.hc_cn_down_fused = device.getKernel(q4m_mod, "hix2_qwen4_hc_combine_norm_down_silu_inj_f16") catch null;
    k.hc_cn_down_i8_fused = device.getKernel(q4m_mod, "hix2_qwen4_hc_combine_norm_down_silu_inj_i8_f16") catch null;
    k.moe_combine_hc_cn_down_fused = device.getKernel(q4m_mod, "hix2_qwen4_moe_combine_hc_cn_down_silu_inj_f16") catch null;
    k.moe_combine_hc_cn_down_i8_fused = device.getKernel(q4m_mod, "hix2_qwen4_moe_combine_hc_cn_down_silu_inj_i8_f16") catch null;
    k.hc_up_copy_s = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_copy_s_f16") catch null;
    k.hc_up_copy_s_quant_a8 = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_copy_s_quant_a8_blk128_f16") catch null;
    k.hc_up_copy_s_i8_quant_a8 = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_copy_s_i8_quant_a8_blk128_f16") catch null;
    k.hc_up_gate_mix_quant_a8_m = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_quant_a8_blk128_m_f16") catch null;
    k.hc_up_gate_mix_1cw_m = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_1cw_m_f16") catch null;
    k.hc_up_i8_1cw_m = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_i8_1cw_m_f16") catch null;
    k.hc_up_i8_32c_quant_a8_m = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_i8_32c_quant_a8_blk128_m_f16") catch null;
    k.hc_down_i8_m = device.getKernel(q4m_mod, "hix2_qwen4_hc_down_silu_inj_i8_m_f16") catch null;
    k.hc_quant_rows_i8_metal = device.getKernel(q4m_mod, "hix2_qwen4_hc_quant_rows_i8_f16") catch null;
    k.hc_down_nax_64x128_i8 = device.getKernel(q4m_mod, "hix2_qwen4_hc_down_nax_64x128_i8") catch null;
    k.hc_up_nax_64x128_i8 = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_nax_64x128_i8") catch null;
    k.fitq2_quant_a8_wave = device.getKernel(q4m_mod, "hix2_qwen4_fitq2_quant_a8_blk128_wave_f16") catch null;
    k.hc_up_gate_mix_quant_v5_m = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_quant_v5_m_f16") catch null;
    k.hc_down_silu_inj = device.getKernel(q4m_mod, "hix2_qwen4_hc_down_silu_inj_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.hc_down_silu_inj_m = device.getKernel(q4m_mod, "hix2_qwen4_hc_down_silu_inj_m_f16") catch null;
    k.hc_up_gate_mix = device.getKernel(q4m_mod, "hix2_qwen4_hc_up_gate_mix_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.ple_gate = try device.getKernel(q4m_mod, "hix2_qwen4_ple_gate_f16");
    k.ple_conv_add = try device.getKernel(q4m_mod, "hix2_qwen4_ple_conv_add_f16");
    k.ple_conv_update_state = device.getKernel(q4m_mod, "hix2_qwen4_ple_conv_update_state_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.ple_conv_add_banked = device.getKernel(q4m_mod, "hix2_qwen4_ple_conv_add_banked_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_conv_silu = try device.getKernel(q4m_mod, "hix2_qwen4_gdn_conv_silu_f16");
    k.gdn_conv_silu_batch = device.getKernel(q4m_mod, "hix2_qwen4_gdn_conv_silu_batch_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_conv_silu_banked = device.getKernel(q4m_mod, "hix2_qwen4_gdn_conv_silu_banked_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_conv_silu_2d = device.getKernel(q4m_mod, "hix2_qwen4_gdn_conv_silu_2d_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_conv_state_commit = device.getKernel(q4m_mod, "hix2_qwen4_gdn_conv_state_commit_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_step = try device.getKernel(q4m_mod, "hix2_qwen4_gdn_step_f32");
    k.gdn_rec_reg = device.getKernel(q4m_mod, "hix2_qwen4_gdn_rec_reg_f32") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_recurrence_batched = device.getKernel(q4m_mod, "hix2_qwen4_gdn_rec_reg_batched_f32") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_recurrence_banked = device.getKernel(q4m_mod, "hix2_qwen4_gdn_rec_banked_f32") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_chunk_prep_32 = device.getKernel(q4m_mod, "hix2_qwen4_gdn_chunk_prep_nax_32_f32") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_chunk_scan_32 = device.getKernel(q4m_mod, "hix2_qwen4_gdn_chunk_scan_nax_32_f32") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_norm_gate = try device.getKernel(q4m_mod, "hix2_qwen4_gdn_norm_gate_f16");
    k.gdn_norm_gate_fwht = device.getKernel(q4m_mod, "hix2_qwen4_gdn_norm_gate_fwht_i8") catch std.mem.zeroes(hal.KernelDesc);
    k.gdn_rec_norm_gate_fwht = device.getKernel(q4m_mod, "hix2_qwen4_gdn_rec_norm_fwht_i8_blk128_m1") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_prep = try device.getKernel(q4m_mod, "hix2_qwen4_qsa_prep_f16");
    const qsa_idx_k = try loadQsaIdxBundle(device, q4m_mod);
    k.qsa_idx_prep = qsa_idx_k.qsa_idx_prep;
    k.qsa_idx_prep_commit = device.getKernel(q4m_mod, "hix2_qwen4_qsa_idx_prep_commit_f16") catch null;
    k.qsa_idx_ring_commit = qsa_idx_k.qsa_idx_ring_commit;
    k.qsa_idx_ring_commit_banked = device.getKernel(q4m_mod, "hix2_qwen4_qsa_idx_ring_commit_banked_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_idx_topk = qsa_idx_k.qsa_idx_topk;
    k.qsa_idx_score_gemm = device.getKernel(q4m_mod, "hix2_qwen4_qsa_idx_score_gemm_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_idx_topk_select = device.getKernel(q4m_mod, "hix2_qwen4_qsa_idx_topk_select_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_attn = try device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_f16");
    k.qsa_attn_batch = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_batch_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_attn_split = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_split_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_attn_prefill = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_nax_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_union_2tok = device.getKernel(q4m_mod, "hix2_qwen4_qsa_union_2tok") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_attn_2tok = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_2tok_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_attn_reduce = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_reduce_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.qsa_prep_rkv = device.getKernel(q4m_mod, "hix2_qwen4_qsa_prep_rkv") catch null;
    k.qsa_attn_rkv_8b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_rkv_8b") catch null;
    k.qsa_attn_split_rkv_8b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_split_rkv_8b") catch null;
    k.qsa_attn_rkv_6b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_rkv_6b") catch null;
    k.qsa_attn_split_rkv_6b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_split_rkv_6b") catch null;
    k.qsa_attn_rkv_5b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_rkv_5b") catch null;
    k.qsa_attn_split_rkv_5b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_split_rkv_5b") catch null;
    k.qsa_attn_rkv_4b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_rkv_4b") catch null;
    k.qsa_attn_split_rkv_4b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_split_rkv_4b") catch null;
    k.qsa_attn_rkv_hi4 = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_rkv_hi4") catch null;
    k.qsa_attn_split_rkv_hi4 = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_split_rkv_hi4") catch null;
    k.qsa_attn_prefill_rkv_8b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_rkv_8b") catch null;
    k.qsa_attn_prefill_split_rkv_8b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_split_rkv_8b") catch null;
    k.qsa_attn_prefill_rkv_6b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_rkv_6b") catch null;
    k.qsa_attn_prefill_split_rkv_6b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_split_rkv_6b") catch null;
    k.qsa_attn_prefill_rkv_5b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_rkv_5b") catch null;
    k.qsa_attn_prefill_split_rkv_5b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_split_rkv_5b") catch null;
    k.qsa_attn_prefill_rkv_4b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_rkv_4b") catch null;
    k.qsa_attn_prefill_split_rkv_4b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_split_rkv_4b") catch null;
    k.qsa_attn_prefill_rkv_hi4 = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_rkv_hi4") catch null;
    k.qsa_attn_prefill_split_rkv_hi4 = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_prefill_split_rkv_hi4") catch null;
    k.qsa_attn_2tok_rkv_8b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_2tok_rkv_8b") catch null;
    k.qsa_attn_2tok_rkv_6b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_2tok_rkv_6b") catch null;
    k.qsa_attn_2tok_rkv_5b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_2tok_rkv_5b") catch null;
    k.qsa_attn_2tok_rkv_4b = device.getKernel(q4m_mod, "hix2_qwen4_qsa_attn_2tok_rkv_4b") catch null;
    k.router_topk8 = try device.getKernel(q4m_mod, "hix2_qwen4_router_topk8_f32");
    k.router_logits = device.getKernel(q4m_mod, "hix2_qwen4_router_logits_f32") catch std.mem.zeroes(hal.KernelDesc);
    k.router_logits_m8 = device.getKernel(q4m_mod, "hix2_qwen4_router_logits_m8_f32") catch null;
    k.router_logits_nax_sk32 = device.getKernel(q4m_mod, "hix2_qwen4_router_logits_nax_sk32_f32") catch null;
    k.router_select = device.getKernel(q4m_mod, "hix2_qwen4_router_select_f32") catch std.mem.zeroes(hal.KernelDesc);
    k.router_select_batch = device.getKernel(q4m_mod, "hix2_qwen4_router_select_batch_f32") catch std.mem.zeroes(hal.KernelDesc);
    k.router_select_batch_sk32 = device.getKernel(q4m_mod, "hix2_qwen4_router_select_batch_sk32_f32") catch null;
    k.moe_combine = try device.getKernel(q4m_mod, "hix2_qwen4_moe_combine_f16");
    k.moe_group_small_m = try device.getKernel(q4m_mod, "hix2_qwen4_moe_group_small_m");
    k.moe_sort_tiles_1cta = try device.getKernel(q4m_mod, "hix2_qwen4_moe_sort_tiles_1cta");
    k.embed_int8 = try device.getKernel(q4m_mod, "hix2_qwen4_embed_int8_f16");
    k.moe_hc_combine_norm = device.getKernel(q4m_mod, "hix2_qwen4_moe_hc_combine_norm_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_gemma_rmsnorm = device.getKernel(q4m_mod, "hix2_qwen4_mtp_gemma_rmsnorm_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_broadcast_add = device.getKernel(q4m_mod, "hix2_qwen4_mtp_broadcast_add_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_swiglu = try device.getKernel(q4m_mod, "hix2_qwen4_mtp_swiglu_f16");
    k.mtp_dense_w8a16 = device.getKernel(q4m_mod, "hix2_qwen4_mtp_dense_w8a16") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_dense_w8a16_prefill = device.getKernel(q4m_mod, "hix2_qwen4_mtp_dense_w8a16_prefill") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_moe_gate_up_w8a16 = device.getKernel(q4m_mod, "hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_moe_gate_up_w8a16_r2w4 = device.getKernel(q4m_mod, "hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16_r2w4") catch null;
    k.mtp_moe_down_w8a16 = device.getKernel(q4m_mod, "hix2_qwen4_mtp_moe_down_w8a16") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_q4_lm_argmax_part = device.getKernel(q4m_mod, "hix2_qwen4_mtp_q4_lm_argmax_part") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_q4_lm_argmax_part_h8k = device.getKernel(q4m_mod, "hix2_qwen4_mtp_q4_lm_argmax_part_h8k") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_embed_gemma_norm = device.getKernel(q4m_mod, "hix2_qwen4_mtp_embed_gemma_norm_f16") catch std.mem.zeroes(hal.KernelDesc);
    k.mtp_dense_gate_up_swiglu_w8a16 = device.getKernel(q4m_mod, "hix2_qwen4_mtp_dense_gate_up_swiglu_w8a16") catch std.mem.zeroes(hal.KernelDesc);
    k.dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16");
    k.dense_gemv_m8 = try device.getKernel(common_mod, "hix2_dense_gemv_f16_m8");
    k.dense_gemv_m8_r2 = device.getKernel(common_mod, "hix2_dense_gemv_f16_m8_r2") catch null;
    k.dense_gemv_pair = device.getKernel(common_mod, "hix2_dense_gemv_pair_f16") catch null;
    k.dense_gemm = try dense_gemm.Kernels.load(device, dgemm_mod);
    k.softcap_argmax = try device.getKernel(common_mod, "hix2_softcap_argmax_f32");
    k.softcap_argmax_val = try device.getKernel(common_mod, "hix2_softcap_argmax_val_f32");
    k.softcap_argmax_part = try device.getKernel(common_mod, "hix2_softcap_argmax_part_f32");
    k.softcap_argmax_final = try device.getKernel(common_mod, "hix2_softcap_argmax_final_f32");
    k.sample_logits = try device.getKernel(common_mod, "hix2_sample_logits_f32");
    k.copy_bytes_u32 = try device.getKernel(common_mod, "hix2_copy_bytes_u32");
    k.batch_copy_u32 = try device.getKernel(common_mod, "hix2_batch_copy_u32");
    k.v5_fwht_quant = try device.getKernel(v6_mod, "hix2_v5_fwht_quant_i8");
    k.v6_unrot_out_128 = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128");
    k.fitq2 = Fitq2Kernels.load(allocator, io, device, dev_idx, hsaco_dir) catch .{};
    k.hi2_v7 = hi2_v7_loader.loadOptionalKernelsOnDevice(allocator, io, device, dev_idx, hsaco_dir);
    if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dflash2.hsaco")) |df2_mod| {
        k.dflash2.hc_mean = device.getKernel(df2_mod, "hix2_dflash2_hc_mean_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.embed_rmsnorm = device.getKernel(df2_mod, "hix2_dflash2_embed_rmsnorm_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.rmsnorm = device.getKernel(df2_mod, "hix2_dflash2_rmsnorm_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.add_rmsnorm = device.getKernel(df2_mod, "hix2_dflash2_add_rmsnorm_f32_to_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.w8_gemm = device.getKernel(df2_mod, "hix2_dflash2_w8_gemm") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.f16_gemm = device.getKernel(df2_mod, "hix2_dflash2_f16_gemm") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.grouped_conv = device.getKernel(df2_mod, "hix2_dflash2_grouped_conv_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.conv_add_rmsnorm = device.getKernel(df2_mod, "hix2_dflash2_conv_add_rmsnorm_f32_to_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.conv_w8_gemm = device.getKernel(df2_mod, "hix2_dflash2_conv_w8_gemm") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.conv_f16_gemm = device.getKernel(df2_mod, "hix2_dflash2_conv_f16_gemm") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.ctx_kv_prep = device.getKernel(df2_mod, "hix2_dflash2_ctx_kv_prep_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.qk_prep = device.getKernel(df2_mod, "hix2_dflash2_qk_prep_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.attn = device.getKernel(df2_mod, "hix2_dflash2_attn_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.swiglu = device.getKernel(df2_mod, "hix2_dflash2_swiglu_f16") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.topk16_part = device.getKernel(df2_mod, "hix2_dflash2_topk16_part_f32") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.topk16_final = device.getKernel(df2_mod, "hix2_dflash2_topk16_final_f32") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.score_edges = device.getKernel(df2_mod, "hix2_dflash2_score_edges_f32") catch std.mem.zeroes(hal.KernelDesc);
        k.dflash2.selector_walk = device.getKernel(df2_mod, "hix2_dflash2_selector_walk") catch std.mem.zeroes(hal.KernelDesc);
    } else |_| {}
    if (load_solospec) {
        const sm = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "solospec_ops.hsaco");
        k.solospec.soft_embed = try device.getKernel(sm, "hix2_solospec_soft_embed_f16");
        k.solospec.lora_down = try device.getKernel(sm, "hix2_solospec_lora_down_f16");
        k.solospec.lora_up_add = try device.getKernel(sm, "hix2_solospec_lora_up_add_f16");
        k.solospec.carry_part = try device.getKernel(sm, "hix2_solospec_carry_part_f32");
        k.solospec.carry_final = try device.getKernel(sm, "hix2_solospec_carry_final_f32");
    }
    k.glp = if (load_steer)
        try glp_runtime.GlpKernels.load(device, allocator, io, dev_idx, hsaco_dir)
    else
        std.mem.zeroes(glp_runtime.GlpKernels);
    k.is_metal = true;
    return k;
}

pub fn loadQwen4KernelsForDevEx(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
    load_steer: bool,
    load_solospec: bool,
) !Qwen4Kernels {
    // Keep Metal's compact loader out of the large ROCm Debug stack frame (macOS 8 MiB stack).
    if (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET) {
        return loadQwen4KernelsMetal(allocator, io, device, hsaco_dir, dev_idx, load_steer, load_solospec);
    }
    return loadQwen4KernelsRocm(allocator, io, device, hsaco_dir, dev_idx, load_steer, load_solospec);
}

fn loadQwen4KernelsRocm(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
    load_steer: bool,
    load_solospec: bool,
) !Qwen4Kernels {
    const hc_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_hc.hsaco");
    const ple_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_ple.hsaco");
    const gdn_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_gdn.hsaco");
    const qsa_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_qsa.hsaco");
    const qsa_rkv_mod_opt: ?hal.ModuleHandle = device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_rkv_qsa.hsaco") catch null;
    const qsa_ws_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_qsa_ws.hsaco");
    const qsa_kvstream_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_qsa_kvstream.hsaco");
    const moe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_moe.hsaco");
    const common_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "common_ops.hsaco");
    const dgemm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco");
    const v5_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v5.hsaco");
    const v6_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v6.hsaco");
    const pa8_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_prefill_a8.hsaco");
    const mega_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_megakernel.hsaco");
    const verify_mega_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_verify_megakernel.hsaco");
    const verify_moe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_verify_moe.hsaco");
    const qvis_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_vision.hsaco");
    const mtp_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_mtp.hsaco");
    const mtp_mega_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_mtp_megakernel.hsaco");
    const df2_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dflash2.hsaco");
    const verify_attn_slice_v6 = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_attn_slice_v6");
    const verify_attn_slice_v6_tp = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_attn_slice_v6_tp");
    const verify_moe_layer_v6 = try device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6");
    const verify_moe_layer_v6_tp = try device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_tp");
    const zero_kern = std.mem.zeroes(hal.KernelDesc);
    const verify_gdn_slice_v6 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6") catch zero_kern;
    const verify_gdn_slice_v6_tp = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_tp") catch zero_kern;
    const verify_gdn_slice_v6_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_prof") catch zero_kern;
    const verify_gdn_slice_v6_tp_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_tp_prof") catch zero_kern;
    const verify_qsa_slice_v6 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6") catch zero_kern;
    const verify_qsa_slice_v6_tp = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_tp") catch zero_kern;
    const verify_qsa_slice_v6_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_prof") catch zero_kern;
    const verify_qsa_slice_v6_tp_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_tp_prof") catch zero_kern;
    const verify_lm_slice_v6 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6") catch zero_kern;
    const verify_lm_slice_v6_tp = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_tp") catch zero_kern;
    const verify_lm_slice_v6_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_prof") catch zero_kern;
    const verify_lm_slice_v6_tp_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_tp_prof") catch zero_kern;
    const verify_moe_layer_v6_prof = device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_prof") catch verify_moe_layer_v6;
    const verify_moe_layer_v6_tp_prof = device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_tp_prof") catch verify_moe_layer_v6_tp;
    const verify_megakernel_v6_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_v6_m8") catch zero_kern;
    const verify_megakernel_v6_tp_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_v6_tp_m8") catch zero_kern;
    const verify_megakernel_v6_tp_prof_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_v6_tp_prof_m8") catch zero_kern;
    const verify_attn_slice_v6_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_attn_slice_v6_m8") catch zero_kern;
    const verify_attn_slice_v6_tp_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_attn_slice_v6_tp_m8") catch zero_kern;
    const verify_gdn_slice_v6_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_m8") catch zero_kern;
    const verify_gdn_slice_v6_tp_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_tp_m8") catch zero_kern;
    const verify_gdn_slice_v6_prof_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_prof_m8") catch zero_kern;
    const verify_gdn_slice_v6_tp_prof_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_tp_prof_m8") catch zero_kern;
    const verify_qsa_slice_v6_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_m8") catch zero_kern;
    const verify_qsa_slice_v6_tp_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_tp_m8") catch zero_kern;
    const verify_qsa_slice_v6_prof_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_prof_m8") catch zero_kern;
    const verify_qsa_slice_v6_tp_prof_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_tp_prof_m8") catch zero_kern;
    const verify_lm_slice_v6_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_m8") catch zero_kern;
    const verify_lm_slice_v6_tp_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_tp_m8") catch zero_kern;
    const verify_lm_slice_v6_prof_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_prof_m8") catch zero_kern;
    const verify_lm_slice_v6_tp_prof_m8 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_tp_prof_m8") catch zero_kern;
    const verify_moe_layer_v6_m8 = device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_m8") catch zero_kern;
    const verify_moe_layer_v6_tp_m8 = device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_tp_m8") catch zero_kern;
    const verify_moe_layer_v6_prof_m8 = device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_prof_m8") catch verify_moe_layer_v6_m8;
    const verify_moe_layer_v6_tp_prof_m8 = device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_tp_prof_m8") catch verify_moe_layer_v6_tp_m8;
    const fitq2_slice_mod = device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_fitq2_slice.hsaco") catch null;
    const fitq2_vmoe_mod = device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_fitq2_verify_moe.hsaco") catch null;
    const verify_gdn_slice_fitq2 = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_gdn_slice_fitq2") catch zero_kern) else zero_kern;
    const verify_gdn_slice_fitq2_tp = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_gdn_slice_fitq2_tp") catch zero_kern) else zero_kern;
    const verify_gdn_slice_fitq2_m8 = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_gdn_slice_fitq2_m8") catch zero_kern) else zero_kern;
    const verify_gdn_slice_fitq2_tp_m8 = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_gdn_slice_fitq2_tp_m8") catch zero_kern) else zero_kern;
    const verify_qsa_slice_fitq2 = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_qsa_slice_fitq2") catch zero_kern) else zero_kern;
    const verify_qsa_slice_fitq2_tp = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_qsa_slice_fitq2_tp") catch zero_kern) else zero_kern;
    const verify_qsa_slice_fitq2_m8 = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_qsa_slice_fitq2_m8") catch zero_kern) else zero_kern;
    const verify_qsa_slice_fitq2_tp_m8 = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_qsa_slice_fitq2_tp_m8") catch zero_kern) else zero_kern;
    const verify_lm_slice_fitq2 = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_lm_slice_fitq2") catch zero_kern) else zero_kern;
    const verify_lm_slice_fitq2_tp = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_lm_slice_fitq2_tp") catch zero_kern) else zero_kern;
    const verify_lm_slice_fitq2_m8 = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_lm_slice_fitq2_m8") catch zero_kern) else zero_kern;
    const verify_lm_slice_fitq2_tp_m8 = if (fitq2_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_lm_slice_fitq2_tp_m8") catch zero_kern) else zero_kern;
    const verify_moe_layer_fitq2 = if (fitq2_vmoe_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_moe_layer_fitq2") catch zero_kern) else zero_kern;
    const verify_moe_layer_fitq2_tp = if (fitq2_vmoe_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_moe_layer_fitq2_tp") catch zero_kern) else zero_kern;
    const verify_moe_layer_fitq2_m8 = if (fitq2_vmoe_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_moe_layer_fitq2_m8") catch zero_kern) else zero_kern;
    const verify_moe_layer_fitq2_tp_m8 = if (fitq2_vmoe_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_moe_layer_fitq2_tp_m8") catch zero_kern) else zero_kern;
    const hi2v7_slice_mod = device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_hi2v7_slice.hsaco") catch null;
    const hi2v7_vmoe_mod = device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_hi2v7_verify_moe.hsaco") catch null;
    const verify_gdn_slice_hi2v7 = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_gdn_slice_hi2v7") catch zero_kern) else zero_kern;
    const verify_gdn_slice_hi2v7_tp = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_gdn_slice_hi2v7_tp") catch zero_kern) else zero_kern;
    const verify_gdn_slice_hi2v7_m8 = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_gdn_slice_hi2v7_m8") catch zero_kern) else zero_kern;
    const verify_gdn_slice_hi2v7_tp_m8 = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_gdn_slice_hi2v7_tp_m8") catch zero_kern) else zero_kern;
    const verify_qsa_slice_hi2v7 = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_qsa_slice_hi2v7") catch zero_kern) else zero_kern;
    const verify_qsa_slice_hi2v7_tp = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_qsa_slice_hi2v7_tp") catch zero_kern) else zero_kern;
    const verify_qsa_slice_hi2v7_m8 = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_qsa_slice_hi2v7_m8") catch zero_kern) else zero_kern;
    const verify_qsa_slice_hi2v7_tp_m8 = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_qsa_slice_hi2v7_tp_m8") catch zero_kern) else zero_kern;
    const verify_lm_slice_hi2v7 = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_lm_slice_hi2v7") catch zero_kern) else zero_kern;
    const verify_lm_slice_hi2v7_tp = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_lm_slice_hi2v7_tp") catch zero_kern) else zero_kern;
    const verify_lm_slice_hi2v7_m8 = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_lm_slice_hi2v7_m8") catch zero_kern) else zero_kern;
    const verify_lm_slice_hi2v7_tp_m8 = if (hi2v7_slice_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_lm_slice_hi2v7_tp_m8") catch zero_kern) else zero_kern;
    const verify_moe_layer_hi2v7 = if (hi2v7_vmoe_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_moe_layer_hi2v7") catch zero_kern) else zero_kern;
    const verify_moe_layer_hi2v7_tp = if (hi2v7_vmoe_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_moe_layer_hi2v7_tp") catch zero_kern) else zero_kern;
    const verify_moe_layer_hi2v7_m8 = if (hi2v7_vmoe_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_moe_layer_hi2v7_m8") catch zero_kern) else zero_kern;
    const verify_moe_layer_hi2v7_tp_m8 = if (hi2v7_vmoe_mod) |m| (device.getKernel(m, "hix2_qwen4_verify_moe_layer_hi2v7_tp_m8") catch zero_kern) else zero_kern;
    const glp_kernels: glp_runtime.GlpKernels = if (load_steer)
        try glp_runtime.GlpKernels.load(device, allocator, io, dev_idx, hsaco_dir)
    else
        std.mem.zeroes(glp_runtime.GlpKernels);
    const solospec_mod: ?hal.ModuleHandle = if (load_solospec)
        try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "solospec_kir.hsaco")
    else
        null;
    const ggml_kernels: GgmlKernels = if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "ggml_quant.hsaco")) |ggml_mod| blk: {
        var gk: GgmlKernels = .{
            .loaded = true,
            .quant_a8 = try device.getKernel(ggml_mod, "hix2_ggml_quant_a8"),
            .splitk_reduce = try device.getKernel(ggml_mod, "hix2_ggml_splitk_reduce"),
            .by_kind = undefined,
        };
        inline for (.{ "iq4_nl", "iq4_xs", "q4_k", "q5_k", "q6_k", "q8_0" }, 0..) |sfx, ki| {
            gk.by_kind[ki] = .{
                .gemv_a8 = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemv_a8"),
                .gemv_a8_cta_sk4 = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemv_a8_cta_sk4"),
                .gemv_a8_grouped = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemv_a8_grouped"),
                .gemv_a8_cta_sk4_grouped = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemv_a8_cta_sk4_grouped"),
                .gemm_a8 = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemm_a8"),
                .gemm_a8_splitk = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemm_a8_splitk"),
                .gemm_a8_bm16 = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm16"),
                .gemm_a8_bm16_splitk = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm16_splitk"),
                .gemm_a8_bm64 = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm64"),
                .gemm_a8_bm64_splitk = try device.getKernel(ggml_mod, "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm64_splitk"),
            };
        }
        break :blk gk;
    } else |_| .{};
    const vocab_head_kernels: VocabHeadKernels = if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "vocab_head.hsaco")) |vh_mod| .{
        .loaded = true,
        .quant_a16 = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_quant_a16"),
        .nt1_stage = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_nt1_stage"),
        .nt2_stage = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_nt2_stage"),
        .nt3_scatter = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_nt3_scatter"),
        .nt4_scatter = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_nt4_scatter"),
        .gather = try device.getKernel(vh_mod, "hix2_kir_vocab_lm_head_gather"),
    } else |_| .{};

    var fitq_kernels: FitqKernels = .{};
    var fitq2_kernels: Fitq2Kernels = .{};
    if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "fitq2_quant.hsaco")) |fitq_mod| {
        fitq_kernels = FitqKernels.loadFromModule(device, fitq_mod) catch .{};
        fitq2_kernels = Fitq2Kernels.loadFromModule(device, fitq_mod) catch .{};
        const fitq_env = @import("util").env;
        if (fitq2_kernels.loaded and device.gfxTarget(dev_idx) == hal.parseGfxTarget("gfx1030") and
            fitq_env.parseBoolTrue(fitq_env.getSlice(fitq_env.Names.fitq2_grouped_wave32) orelse "0"))
        {
            fitq2_kernels.grouped_wave32 = Fitq2Kernels.loadGroupedWave32(allocator, io, device, dev_idx, hsaco_dir) catch null;
        }
        if (fitq2_kernels.loaded and device.gfxTarget(dev_idx) == hal.parseGfxTarget("gfx1030") and
            fitq_env.parseBoolTrue(fitq_env.getSlice(fitq_env.Names.fitq2_plain8_wave32) orelse "0"))
        {
            fitq2_kernels.plain8_wave32 = Fitq2Kernels.loadPlain8Wave32(allocator, io, device, dev_idx, hsaco_dir) catch null;
        }
        if (fitq2_kernels.loaded and device.gfxTarget(dev_idx) == hal.parseGfxTarget("gfx1030") and
            fitq_env.parseBoolTrue(fitq_env.getSlice(fitq_env.Names.fitq2_bm16_wave32) orelse "0"))
        {
            fitq2_kernels.bm16_wave32 = Fitq2Kernels.loadBm16Wave32(allocator, io, device, dev_idx, hsaco_dir) catch null;
        }
    } else |_| {}

    return .{
        .hc_expand = try device.getKernel(hc_mod, "hix2_qwen4_hc_expand_f16"),
        .hc_norm = try device.getKernel(hc_mod, "hix2_qwen4_hc_norm_f16"),
        .hc_expand_chain = device.getKernel(hc_mod, "hix2_qwen4_hc_expand_f16_chain") catch null,
        .hc_norm_chain = device.getKernel(hc_mod, "hix2_qwen4_hc_norm_f16_chain") catch null,
        .hc_silu_div = try device.getKernel(hc_mod, "hix2_qwen4_hc_silu_div_f16"),
        .hc_gate_mix = try device.getKernel(hc_mod, "hix2_qwen4_hc_gate_mix_f16"),
        .hc_combine = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_f16"),
        .hc_combine_norm = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_norm_f16"),
        .hc_combine_norm_quant_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_norm_quant_inj_f16"),
        .hc_down_silu_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_f16"),
        .hc_up_gate_mix = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_f16"),
        .hc_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_inj_f16"),
        .hc_up_gate_mix_32x64 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_32x64_f16"),
        .hc_up_gate_mix_64x64 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x64_f16"),
        .hc_quant_rows_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_quant_rows_i8"),
        .hc_up_gate_mix_64x64_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x64_i8"),
        .hc_up_gate_mix_64x128_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x128_i8"),
        .hc_up_gate_mix_64x128_i8_shat8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x128_i8_shat8"),
        .hc_down_silu_inj_64x64_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_64x64_i8"),
        .hc_down_silu_inj_64x64_4w_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_64x64_4w_i8"),
        .hc_down_silu_inj_64x80_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_64x80_i8"),
        .hc_down_silu_inj_gemv_i8 = device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_gemv_i8") catch std.mem.zeroes(hal.KernelDesc),
        .hc_up_gate_mix_gemv_i8_m1 = device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_gemv_i8_m1") catch std.mem.zeroes(hal.KernelDesc),
        .hc_up_gate_mix_gemv_i8_m4 = device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_gemv_i8_m4") catch std.mem.zeroes(hal.KernelDesc),
        .hc_up_gate_mix_gemv_i8 = device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_gemv_i8") catch std.mem.zeroes(hal.KernelDesc),
        .hc_down_splitk_64x128_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_64x128_i8"),
        .hc_down_splitk_64x80_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_64x80_i8"),
        .hc_down_splitk_reduce_f16 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_reduce_f16"),
        .hc_inj_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_inj_i8"),
        .ple_gate = try device.getKernel(ple_mod, "hix2_qwen4_ple_gate_f16"),
        .ple_conv_add = try device.getKernel(ple_mod, "hix2_qwen4_ple_conv_add_f16"),
        .ple_conv_update_state = try device.getKernel(ple_mod, "hix2_qwen4_ple_conv_update_state_f16"),
        .ple_conv_add_banked = try device.getKernel(ple_mod, "hix2_qwen4_ple_conv_add_banked_f16"),
        .ple_kv_proj = try device.getKernel(ple_mod, "hix2_qwen4_ple_kv_proj_f16"),
        .gdn_conv_silu = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_silu_f16"),
        .gdn_conv_silu_banked = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_silu_banked_f16"),
        .gdn_conv_silu_2d = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_silu_2d_f16"),
        .gdn_conv_state_commit = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_state_commit_f16"),
        .gdn_step = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_step_f32"),
        .gdn_recurrence = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_f32"),
        .gdn_recurrence_nt = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_nt_f32"),
        .gdn_recurrence_batched = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_batched_f32"),
        .gdn_recurrence_batched_nt = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_batched_nt_f32"),
        .gdn_recurrence_banked = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_banked_f32"),
        .gdn_recurrence_banked_nt = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_banked_nt_f32"),
        .gdn_norm_gate = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_norm_gate_f16"),
        .gdn_norm_gate_fwht = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_norm_gate_fwht_i8"),
        .gdn_rec_norm_gate_fwht = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_rec_norm_gate_fwht_i8"),
        .gdn_rec_norm_gate_fwht_nt = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_rec_norm_gate_fwht_nt_i8"),
        .gdn_rec_norm_gate_fwht_banked = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_rec_norm_gate_fwht_banked_i8"),
        .gdn_rec_norm_gate_fwht_banked_nt = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_rec_norm_gate_fwht_banked_nt_i8"),
        .gdn_chunk_prep_16 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_prep_16_f32"),
        .gdn_chunk_prep_32 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_prep_32_f32"),
        .gdn_chunk_scan_16 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_scan_16_f32"),
        .gdn_chunk_scan_16_nt = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_scan_16_nt_f32"),
        .gdn_chunk_scan_32 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_scan_32_f32"),
        .gdn_chunk_scan_32_nt = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_scan_32_nt_f32"),
        .qsa_prep = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_prep_f16"),
        .qsa_idx_prep = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_prep_f16"),
        .qsa_idx_prep_commit = device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_prep_commit_f16") catch null,
        .qsa_idx_prep_prefill = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_prep_prefill_f16"),
        .qsa_idx_ring_commit = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_ring_commit_f16"),
        .qsa_idx_ring_commit_banked = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_ring_commit_banked_f16"),
        .qsa_idx_topk = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_topk"),
        .qsa_idx_score_gemm = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_score_gemm"),
        .qsa_idx_score_decode = device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_score_decode_f16") catch null,
        .qsa_idx_topk_select = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_topk_select"),
        .qsa_attn = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_f16"),
        .qsa_attn_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_split_f16"),
        .qsa_attn_prefill = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_f16"),
        .qsa_attn_prefill_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_split_f16"),
        .qsa_attn_prefill_br1_wmma = device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_br1_wmma_f16") catch null,
        .qsa_attn_prefill_bm16 = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_f16"),
        .qsa_attn_prefill_bm16_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_split_f16"),
        .qsa_attn_prefill_bm16_p1 = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_p1_f16"),
        .qsa_attn_prefill_bm16_p1_br4_128t = device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_p1_br4_128t_f16") catch null,
        .qsa_attn_prefill_bm16_p1_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_p1_split_f16"),
        .qsa_attn_reduce = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_reduce_f16"),
        .qsa_attn_tree = device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_tree_f16") catch null,
        .qsa_prep_rkv = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_prep_rkv") catch null) else null,
        .qsa_attn_rkv_8b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_rkv_8b") catch null) else null,
        .qsa_attn_split_rkv_8b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_split_rkv_8b") catch null) else null,
        .qsa_attn_rkv_6b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_rkv_6b") catch null) else null,
        .qsa_attn_split_rkv_6b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_split_rkv_6b") catch null) else null,
        .qsa_attn_rkv_5b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_rkv_5b") catch null) else null,
        .qsa_attn_split_rkv_5b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_split_rkv_5b") catch null) else null,
        .qsa_attn_rkv_4b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_rkv_4b") catch null) else null,
        .qsa_attn_split_rkv_4b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_split_rkv_4b") catch null) else null,
        .qsa_attn_rkv_hi4 = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_rkv_hi4") catch null) else null,
        .qsa_attn_split_rkv_hi4 = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_split_rkv_hi4") catch null) else null,
        .qsa_attn_prefill_rkv_8b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_rkv_8b") catch null) else null,
        .qsa_attn_prefill_split_rkv_8b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_split_rkv_8b") catch null) else null,
        .qsa_attn_prefill_rkv_6b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_rkv_6b") catch null) else null,
        .qsa_attn_prefill_split_rkv_6b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_split_rkv_6b") catch null) else null,
        .qsa_attn_prefill_rkv_5b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_rkv_5b") catch null) else null,
        .qsa_attn_prefill_split_rkv_5b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_split_rkv_5b") catch null) else null,
        .qsa_attn_prefill_rkv_4b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_rkv_4b") catch null) else null,
        .qsa_attn_prefill_split_rkv_4b = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_split_rkv_4b") catch null) else null,
        .qsa_attn_prefill_rkv_hi4 = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_rkv_hi4") catch null) else null,
        .qsa_attn_prefill_split_rkv_hi4 = if (qsa_rkv_mod_opt) |m| (device.getKernel(m, "hix2_qwen4_qsa_attn_prefill_split_rkv_hi4") catch null) else null,
        .qsa_spotlight_lse = device.getKernel(qsa_mod, "hix2_qwen4_spotlight_lse_f16") catch null,
        .qsa_spotlight_accum = device.getKernel(qsa_mod, "hix2_qwen4_spotlight_accum_f16") catch null,
        .qsa_tail_warmup = try device.getKernel(qsa_ws_mod, "hix2_qwen4_qsa_tail_union_warmup"),
        .qsa_miss_plan = try device.getKernel(qsa_ws_mod, "hix2_qwen4_qsa_miss_plan"),
        .qsa_kv_resolve_meta = try device.getKernel(qsa_kvstream_mod, "hix2_qwen4_qsa_kv_resolve_meta"),
        .qsa_kv_copy_misses = try device.getKernel(qsa_kvstream_mod, "hix2_qwen4_qsa_kv_copy_misses"),
        .qsa_kv_stage_copy = try device.getKernel(qsa_kvstream_mod, "hix2_qwen4_qsa_kv_stage_copy"),
        .qsa_kv_reset_ring = try device.getKernel(qsa_kvstream_mod, "hix2_qwen4_qsa_kv_reset_ring"),
        .router_topk8 = try device.getKernel(moe_mod, "hix2_qwen4_router_topk8_f32"),
        .router_topk8_chain = device.getKernel(moe_mod, "hix2_qwen4_router_topk8_f32_chain") catch null,
        .router_logits = try device.getKernel(moe_mod, "hix2_qwen4_router_logits_f32"),
        .router_select = try device.getKernel(moe_mod, "hix2_qwen4_router_select_f32"),
        .router_select_batch = try device.getKernel(moe_mod, "hix2_qwen4_router_select_batch_f32"),
        .moe_combine = try device.getKernel(moe_mod, "hix2_qwen4_moe_combine_f16"),
        .moe_combine_ep = try device.getKernel(moe_mod, "hix2_qwen4_moe_combine_ep_f16"),
        .moe_combine_chain = device.getKernel(moe_mod, "hix2_qwen4_moe_combine_f16_chain") catch null,
        .moe_combine_ep_chain = device.getKernel(moe_mod, "hix2_qwen4_moe_combine_ep_f16_chain") catch null,
        .moe_unrot_combine_ep = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_combine_ep_f16"),
        .moe_unrot_combine_ep_v5 = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_combine_ep_v5_f16"),
        .moe_hc_combine = try device.getKernel(moe_mod, "hix2_qwen4_moe_hc_combine_f16"),
        .moe_hc_combine_norm = try device.getKernel(moe_mod, "hix2_qwen4_moe_hc_combine_norm_f16"),
        .moe_hc_combine_norm_prefill = try device.getKernel(moe_mod, "hix2_qwen4_moe_hc_combine_norm_prefill_f16"),
        .embed_int8 = try device.getKernel(moe_mod, "hix2_qwen4_embed_int8_f16"),
        .embed_int8_chain = device.getKernel(moe_mod, "hix2_qwen4_embed_int8_f16_chain") catch null,
        .embed_inject = try device.getKernel(qvis_mod, "hix2_qwen4_embed_inject_f16"),
        .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
        .dense_gemv_m8 = try device.getKernel(common_mod, "hix2_dense_gemv_f16_m8"),
        .dense_gemv_pair = device.getKernel(common_mod, "hix2_dense_gemv_pair_f16") catch null,
        .dense_gemm = try dense_gemm.Kernels.load(device, dgemm_mod),
        .softcap_argmax = try device.getKernel(common_mod, "hix2_softcap_argmax_f32"),
        .softcap_argmax_val = try device.getKernel(common_mod, "hix2_softcap_argmax_val_f32"),
        .softcap_argmax_part = try device.getKernel(common_mod, "hix2_softcap_argmax_part_f32"),
        .softcap_argmax_final = try device.getKernel(common_mod, "hix2_softcap_argmax_final_f32"),
        .sample_logits = try device.getKernel(common_mod, "hix2_sample_logits_f32"),
        .softcap_argmax_chain = device.getKernel(common_mod, "hix2_softcap_argmax_f32_chain") catch null,
        .softcap_argmax_part_chain = device.getKernel(common_mod, "hix2_softcap_argmax_part_f32_chain") catch null,
        .softcap_argmax_final_chain = device.getKernel(common_mod, "hix2_softcap_argmax_final_f32_chain") catch null,
        .sample_logits_chain = device.getKernel(common_mod, "hix2_sample_logits_f32_chain") catch null,
        .copy_bytes_u32 = try device.getKernel(common_mod, "hix2_copy_bytes_u32"),
        .batch_copy_u32 = try device.getKernel(common_mod, "hix2_batch_copy_u32"),
        .v5_fwht_quant = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8"),
        .v5_fwht_quant_multirow = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8_multirow"),
        .v5_unrot_out128 = try device.getKernel(v5_mod, "hix2_v5_unrot_out_128"),
        .v5_gemv_a8 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8"),
        .v5_gemv_a8_splitk = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_splitk"),
        .v5_gemv_a8_cta_sk2 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk2"),
        .v5_gemv_a8_cta_sk4 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4"),
        .v5_gemv_a8_cta_sk4_conv_silu = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4_conv_silu"),
        .v5_gemv_a8_grouped = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_grouped"),
        .v5_gemv_a8_cta_sk2_grouped = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk2_grouped"),
        .v5_gemv_a8_cta_sk4_grouped = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4_grouped"),
        .v5_gemv_a8_cta_sk4_m8 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4_m8"),
        .v5_gemv_a8_cta_sk4_conv_silu_m8 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4_conv_silu_m8"),
        .moe_group_small_m = try device.getKernel(moe_mod, "hix2_qwen4_moe_group_small_m"),
        .v5_gemm_a8 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8"),
        .v5_gemm_a8_splitk = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_splitk"),
        .v5_gemm_a8_bm16 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm16"),
        .v5_gemm_a8_bm16_splitk = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm16_splitk"),
        .v5_splitk_reduce = try device.getKernel(v5_mod, "hix2_v5_splitk_reduce"),
        .moe_sort_tiles = try device.getKernel(pa8_mod, "hix2_moe_sort_tiles_prefill"),
        .v6_gemv_a8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8"),
        .v6_gemv_a8_cta_sk4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cta_sk4"),
        .v6_gemv_a8_smallk = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_smallk"),
        .v6_gemv_a8_m4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m4"),
        .v6_gemv_a8_m6 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m6"),
        .v6_gemv_a8_m8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m8"),
        .v6_gemv_a8_grouped = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_grouped"),
        .v6_gemm_a8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8"),
        .v6_gemm_a8_bm16 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm16"),
        .v6_gemm_a8_bm64 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64"),
        .v6_gemm_a8_bm32_bn128 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm32_bn128"),
        .v6_gemm_a8_bm32_bn128_plain8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm32_bn128_plain8"),
        .v6_gemm_a8_bm32_bn128_cid9 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm32_bn128_cid9"),
        .v6_gemm_a8_bm64_bn128 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128"),
        .v6_gemm_a8_bm64_bn128_plain8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_plain8"),
        .v6_gemm_a8_bm64_bn128_cid9 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_cid9"),
        .v6_gemm_a8_splitk = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_splitk"),
        .v6_gemm_a8_bm16_splitk = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm16_splitk"),
        .v6_gemm_a8_bm64_splitk = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_splitk"),
        .v6_splitk_reduce = try device.getKernel(v6_mod, "hix2_v6_splitk_reduce"),
        .v6_decode_to_i8_nosoa = try device.getKernel(v6_mod, "hix2_v6_decode_to_i8_nosoa"),
        .v6_decode_to_i8_soa = try device.getKernel(v6_mod, "hix2_v6_decode_to_i8_soa"),
        .v6_pf_dot4_64x128x64 = try device.getKernel(v6_mod, "hix2_v6_pf_dot4_64x128x64"),
        .v6_pf_dot4_64x128x64_blk = try device.getKernel(v6_mod, "hix2_v6_pf_dot4_64x128x64_blk"),
        .v6_pf_dot4_64x128x64_splitk = try device.getKernel(v6_mod, "hix2_v6_pf_dot4_64x128x64_splitk"),
        .v6_pf_dot4_64x128x64_blk_splitk = try device.getKernel(v6_mod, "hix2_v6_pf_dot4_64x128x64_blk_splitk"),
        .v6_mul_row_scale = try device.getKernel(v6_mod, "hix2_v6_mul_row_scale"),
        .v6_mul_row_scale_moe = try device.getKernel(v6_mod, "hix2_v6_mul_row_scale_moe"),
        .v6_unrot_out_128 = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128"),
        .v6_unrot_out_128_moe = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128_moe"),
        .decode_megakernel = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel"),
        .decode_megakernel_prof = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_prof"),
        .decode_megakernel_v6 = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_v6"),
        .decode_megakernel_tp = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_tp"),
        .decode_megakernel_v6_tp = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_v6_tp"),
        .decode_megakernel_v6_tp_prof = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_v6_tp_prof"),
        .decode_megakernel_fitq2 = device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_fitq2") catch zero_kern,
        .decode_megakernel_fitq2_tp = device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_fitq2_tp") catch zero_kern,
        .verify_megakernel = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel"),
        .verify_megakernel_v6 = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_v6"),
        .verify_megakernel_tp = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_tp"),
        .verify_megakernel_v6_tp = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_v6_tp"),
        .verify_megakernel_v6_tp_prof = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_v6_tp_prof"),
        .verify_attn_slice_v6 = verify_attn_slice_v6,
        .verify_attn_slice_v6_tp = verify_attn_slice_v6_tp,
        .verify_gdn_slice_v6 = verify_gdn_slice_v6,
        .verify_gdn_slice_v6_tp = verify_gdn_slice_v6_tp,
        .verify_gdn_slice_v6_prof = verify_gdn_slice_v6_prof,
        .verify_gdn_slice_v6_tp_prof = verify_gdn_slice_v6_tp_prof,
        .verify_qsa_slice_v6 = verify_qsa_slice_v6,
        .verify_qsa_slice_v6_tp = verify_qsa_slice_v6_tp,
        .verify_qsa_slice_v6_prof = verify_qsa_slice_v6_prof,
        .verify_qsa_slice_v6_tp_prof = verify_qsa_slice_v6_tp_prof,
        .verify_lm_slice_v6 = verify_lm_slice_v6,
        .verify_lm_slice_v6_tp = verify_lm_slice_v6_tp,
        .verify_lm_slice_v6_prof = verify_lm_slice_v6_prof,
        .verify_lm_slice_v6_tp_prof = verify_lm_slice_v6_tp_prof,
        .verify_moe_layer_v6 = verify_moe_layer_v6,
        .verify_moe_layer_v6_tp = verify_moe_layer_v6_tp,
        .verify_moe_layer_v6_prof = verify_moe_layer_v6_prof,
        .verify_moe_layer_v6_tp_prof = verify_moe_layer_v6_tp_prof,
        .verify_megakernel_v6_m8 = verify_megakernel_v6_m8,
        .verify_megakernel_v6_tp_m8 = verify_megakernel_v6_tp_m8,
        .verify_megakernel_v6_tp_prof_m8 = verify_megakernel_v6_tp_prof_m8,
        .verify_attn_slice_v6_m8 = verify_attn_slice_v6_m8,
        .verify_attn_slice_v6_tp_m8 = verify_attn_slice_v6_tp_m8,
        .verify_gdn_slice_v6_m8 = verify_gdn_slice_v6_m8,
        .verify_gdn_slice_v6_tp_m8 = verify_gdn_slice_v6_tp_m8,
        .verify_gdn_slice_v6_prof_m8 = verify_gdn_slice_v6_prof_m8,
        .verify_gdn_slice_v6_tp_prof_m8 = verify_gdn_slice_v6_tp_prof_m8,
        .verify_qsa_slice_v6_m8 = verify_qsa_slice_v6_m8,
        .verify_qsa_slice_v6_tp_m8 = verify_qsa_slice_v6_tp_m8,
        .verify_qsa_slice_v6_prof_m8 = verify_qsa_slice_v6_prof_m8,
        .verify_qsa_slice_v6_tp_prof_m8 = verify_qsa_slice_v6_tp_prof_m8,
        .verify_lm_slice_v6_m8 = verify_lm_slice_v6_m8,
        .verify_lm_slice_v6_tp_m8 = verify_lm_slice_v6_tp_m8,
        .verify_lm_slice_v6_prof_m8 = verify_lm_slice_v6_prof_m8,
        .verify_lm_slice_v6_tp_prof_m8 = verify_lm_slice_v6_tp_prof_m8,
        .verify_moe_layer_v6_m8 = verify_moe_layer_v6_m8,
        .verify_moe_layer_v6_tp_m8 = verify_moe_layer_v6_tp_m8,
        .verify_moe_layer_v6_prof_m8 = verify_moe_layer_v6_prof_m8,
        .verify_moe_layer_v6_tp_prof_m8 = verify_moe_layer_v6_tp_prof_m8,
        .verify_gdn_slice_fitq2 = verify_gdn_slice_fitq2,
        .verify_gdn_slice_fitq2_tp = verify_gdn_slice_fitq2_tp,
        .verify_gdn_slice_fitq2_m8 = verify_gdn_slice_fitq2_m8,
        .verify_gdn_slice_fitq2_tp_m8 = verify_gdn_slice_fitq2_tp_m8,
        .verify_qsa_slice_fitq2 = verify_qsa_slice_fitq2,
        .verify_qsa_slice_fitq2_tp = verify_qsa_slice_fitq2_tp,
        .verify_qsa_slice_fitq2_m8 = verify_qsa_slice_fitq2_m8,
        .verify_qsa_slice_fitq2_tp_m8 = verify_qsa_slice_fitq2_tp_m8,
        .verify_lm_slice_fitq2 = verify_lm_slice_fitq2,
        .verify_lm_slice_fitq2_tp = verify_lm_slice_fitq2_tp,
        .verify_lm_slice_fitq2_m8 = verify_lm_slice_fitq2_m8,
        .verify_lm_slice_fitq2_tp_m8 = verify_lm_slice_fitq2_tp_m8,
        .verify_moe_layer_fitq2 = verify_moe_layer_fitq2,
        .verify_moe_layer_fitq2_tp = verify_moe_layer_fitq2_tp,
        .verify_moe_layer_fitq2_m8 = verify_moe_layer_fitq2_m8,
        .verify_moe_layer_fitq2_tp_m8 = verify_moe_layer_fitq2_tp_m8,
        .verify_gdn_slice_hi2v7 = verify_gdn_slice_hi2v7,
        .verify_gdn_slice_hi2v7_tp = verify_gdn_slice_hi2v7_tp,
        .verify_gdn_slice_hi2v7_m8 = verify_gdn_slice_hi2v7_m8,
        .verify_gdn_slice_hi2v7_tp_m8 = verify_gdn_slice_hi2v7_tp_m8,
        .verify_qsa_slice_hi2v7 = verify_qsa_slice_hi2v7,
        .verify_qsa_slice_hi2v7_tp = verify_qsa_slice_hi2v7_tp,
        .verify_qsa_slice_hi2v7_m8 = verify_qsa_slice_hi2v7_m8,
        .verify_qsa_slice_hi2v7_tp_m8 = verify_qsa_slice_hi2v7_tp_m8,
        .verify_lm_slice_hi2v7 = verify_lm_slice_hi2v7,
        .verify_lm_slice_hi2v7_tp = verify_lm_slice_hi2v7_tp,
        .verify_lm_slice_hi2v7_m8 = verify_lm_slice_hi2v7_m8,
        .verify_lm_slice_hi2v7_tp_m8 = verify_lm_slice_hi2v7_tp_m8,
        .verify_moe_layer_hi2v7 = verify_moe_layer_hi2v7,
        .verify_moe_layer_hi2v7_tp = verify_moe_layer_hi2v7_tp,
        .verify_moe_layer_hi2v7_m8 = verify_moe_layer_hi2v7_m8,
        .verify_moe_layer_hi2v7_tp_m8 = verify_moe_layer_hi2v7_tp_m8,
        .moe_sort_hist = try device.getKernel(moe_mod, "hix2_qwen4_moe_sort_hist"),
        .moe_sort_scatter = try device.getKernel(moe_mod, "hix2_qwen4_moe_sort_scatter"),
        .moe_sort_tiles_1cta = try device.getKernel(moe_mod, "hix2_qwen4_moe_sort_tiles_1cta"),
        .v5_gemm_a8_bm64 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm64"),
        .v5_gemm_a8_bm64_splitk = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm64_splitk"),
        .v5_gemm_a8_bm64_bn128 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm64_bn128"),
        .v5_gemm_a8_bm64_bn128_splitk = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm64_bn128_splitk"),
        .moe_unrot_swiglu_fwht_i8 = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_swiglu_fwht_i8"),
        .moe_unrot_swiglu_fwht_v6_i8 = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_swiglu_fwht_v6_i8"),
        .cpu_tail_merge = try device.getKernel(moe_mod, "hix2_qwen4_cpu_tail_merge_f16"),
        .cpu_tail_fallback_quant = try device.getKernel(moe_mod, "hix2_qwen4_cpu_tail_fallback_quant"),
        .cpu_tail_fallback_swiglu = try device.getKernel(moe_mod, "hix2_qwen4_cpu_tail_fallback_swiglu"),
        .cpu_tail_fallback_post = try device.getKernel(moe_mod, "hix2_qwen4_cpu_tail_fallback_post"),
        .mtp_gemma_rmsnorm = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_gemma_rmsnorm_f16"),
        .mtp_broadcast_add = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_broadcast_add_f16"),
        .mtp_swiglu = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_swiglu_f16"),
        .mtp_moe_gate_up = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_gate_up_swiglu_f16"),
        .mtp_moe_down = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_down_f16"),
        .mtp_dense_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_dense_w8a16"),
        .mtp_dense_w8a16_prefill = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_dense_w8a16_prefill"),
        .mtp_moe_gate_up_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16"),
        .mtp_moe_down_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_down_w8a16"),
        .mtp_q4_lm_argmax_part = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_q4_lm_argmax_part"),
        .mtp_q4_lm_argmax_part_h8k = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_q4_lm_argmax_part_h8k"),
        .mtp_embed_gemma_norm = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_embed_gemma_norm_f16"),
        .mtp_dense_gate_up_swiglu_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_dense_gate_up_swiglu_w8a16"),
        .mtp_draft_mega = try device.getKernel(mtp_mega_mod, "hix2_qwen4_mtp_draft_mega"),
        .mtp_draft_mega_tp = try device.getKernel(mtp_mega_mod, "hix2_qwen4_mtp_draft_mega_tp"),
        .dflash2 = .{
            .hc_mean = try device.getKernel(df2_mod, "hix2_dflash2_hc_mean_f16"),
            .embed_rmsnorm = try device.getKernel(df2_mod, "hix2_dflash2_embed_rmsnorm_f16"),
            .rmsnorm = try device.getKernel(df2_mod, "hix2_dflash2_rmsnorm_f16"),
            .add_rmsnorm = try device.getKernel(df2_mod, "hix2_dflash2_add_rmsnorm_f32_to_f16"),
            .w8_gemm = try device.getKernel(df2_mod, "hix2_dflash2_w8_gemm"),
            .f16_gemm = try device.getKernel(df2_mod, "hix2_dflash2_f16_gemm"),
            .grouped_conv = try device.getKernel(df2_mod, "hix2_dflash2_grouped_conv_f16"),
            .conv_add_rmsnorm = try device.getKernel(df2_mod, "hix2_dflash2_conv_add_rmsnorm_f32_to_f16"),
            .conv_w8_gemm = try device.getKernel(df2_mod, "hix2_dflash2_conv_w8_gemm"),
            .conv_f16_gemm = try device.getKernel(df2_mod, "hix2_dflash2_conv_f16_gemm"),
            .ctx_kv_prep = try device.getKernel(df2_mod, "hix2_dflash2_ctx_kv_prep_f16"),
            .qk_prep = try device.getKernel(df2_mod, "hix2_dflash2_qk_prep_f16"),
            .attn = try device.getKernel(df2_mod, "hix2_dflash2_attn_f16"),
            .swiglu = try device.getKernel(df2_mod, "hix2_dflash2_swiglu_f16"),
            .topk16_part = try device.getKernel(df2_mod, "hix2_dflash2_topk16_part_f32"),
            .topk16_final = try device.getKernel(df2_mod, "hix2_dflash2_topk16_final_f32"),
            .score_edges = try device.getKernel(df2_mod, "hix2_dflash2_score_edges_f32"),
            .selector_walk = try device.getKernel(df2_mod, "hix2_dflash2_selector_walk"),
            .tp_bcast = try device.getKernel(df2_mod, "hix2_dflash2_tp_bcast_f16"),
            .tp_topk16_merge = try device.getKernel(df2_mod, "hix2_dflash2_tp_topk16_merge_f32"),
            .hc_mean_chain = device.getKernel(df2_mod, "hix2_dflash2_hc_mean_f16_chain") catch null,
            .embed_rmsnorm_chain = device.getKernel(df2_mod, "hix2_dflash2_embed_rmsnorm_f16_chain") catch null,
            .rmsnorm_chain = device.getKernel(df2_mod, "hix2_dflash2_rmsnorm_f16_chain") catch null,
            .add_rmsnorm_chain = device.getKernel(df2_mod, "hix2_dflash2_add_rmsnorm_f32_to_f16_chain") catch null,
            .w8_gemm_chain = device.getKernel(df2_mod, "hix2_dflash2_w8_gemm_chain") catch null,
            .f16_gemm_chain = device.getKernel(df2_mod, "hix2_dflash2_f16_gemm_chain") catch null,
            .grouped_conv_chain = device.getKernel(df2_mod, "hix2_dflash2_grouped_conv_f16_chain") catch null,
            .ctx_kv_prep_chain = device.getKernel(df2_mod, "hix2_dflash2_ctx_kv_prep_f16_chain") catch null,
            .qk_prep_chain = device.getKernel(df2_mod, "hix2_dflash2_qk_prep_f16_chain") catch null,
            .attn_chain = device.getKernel(df2_mod, "hix2_dflash2_attn_f16_chain") catch null,
            .swiglu_chain = device.getKernel(df2_mod, "hix2_dflash2_swiglu_f16_chain") catch null,
            .topk16_part_chain = device.getKernel(df2_mod, "hix2_dflash2_topk16_part_f32_chain") catch null,
            .topk16_final_chain = device.getKernel(df2_mod, "hix2_dflash2_topk16_final_f32_chain") catch null,
            .score_edges_chain = device.getKernel(df2_mod, "hix2_dflash2_score_edges_f32_chain") catch null,
            .selector_walk_chain = device.getKernel(df2_mod, "hix2_dflash2_selector_walk_chain") catch null,
        },
        .solospec = .{
            .soft_embed = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_soft_embed_f16") else zero_kern,
            .lora_down = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_lora_down_f16") else zero_kern,
            .lora_up_add = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_lora_up_add_f16") else zero_kern,
            .carry_part = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_carry_part_f32") else zero_kern,
            .carry_final = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_carry_final_f32") else zero_kern,
            .carry_tp_merge = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_carry_tp_merge_f32") else zero_kern,
            .router_shared_topk = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_router_shared_topk_f32") else zero_kern,
            .litetree_cand_part = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_litetree_cand_part_f32") else zero_kern,
            .litetree_cand_final = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_litetree_cand_final_f32") else zero_kern,
            .litetree_proj = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_litetree_proj_f32") else zero_kern,
            .litetree_score = if (solospec_mod) |sm| try device.getKernel(sm, "hix2_solospec_litetree_score_f32") else zero_kern,
        },
        .glp = glp_kernels,
        .ggml = ggml_kernels,
        .fitq = fitq_kernels,
        .fitq2 = fitq2_kernels,
        .vocab_head = vocab_head_kernels,
        .hi2_v7 = hi2_v7_loader.loadOptionalKernelsOnDevice(allocator, io, device, dev_idx, hsaco_dir),
        .moe_adaptive_skip = if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "moe_adaptive_kir.hsaco")) |am|
            (device.getKernel(am, "hix2_moe_adaptive_skip_f32") catch null)
        else |_|
            null,
    };
}

pub fn glpHookTable(mc: *const model_config.ModelConfig) glp_runtime.GlpHookTable {
    const is_hc = (mc.hc_count > 1);
    return .{
        .model_name = "qwen4",
        .supported_hooks_mask = glp.HookPoint.residual_stream_post_layer.bit() |
            glp.HookPoint.ffn_out_pre_residual.bit() |
            glp.HookPoint.attn_out_pre_residual.bit() |
            (if (is_hc) glp.HookPoint.hc_fold_pre_engram.bit() else 0),
        .default_hook = if (is_hc) .hc_fold_pre_engram else .residual_stream_post_layer,
        .hidden_size = mc.hidden_size,
        .hc_count = mc.hc_count,
        .is_hc_model = is_hc,
        .supports_companion_attn_writer = true,
        .companion_writer_name = "o_proj",
        .suppresses_next_layer_norm_fuse = true,
    };
}

/// Runtime state for weightle.ss GLP v1-v4 activation steering (Matt Suiche @msuiche).
pub const Qwen4SteerRuntime = struct {
    allocator: std.mem.Allocator,
    plan: glp.SteeringPlan,
    default_alpha: f32,
    host_tok_alphas: []f32,
    ranks: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpRuntime = undefined,
    allocated_ranks: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false),
    tp_world: u32,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        mc: *const model_config.ModelConfig,
        cfg: Qwen4EngineConfig,
        rank_glp_kernels: []const glp_runtime.GlpKernels,
        mem_kind: hal.MemKind,
    ) !Qwen4SteerRuntime {
        const steer_path = cfg.steer_file orelse return error.InvalidArgs;
        const tp_world: u32 = @intCast(rank_glp_kernels.len);
        const filter_opt: ?[]bool = if (cfg.steer_layers) |ls|
            try glp.parseLayerFilter(allocator, ls, mc.num_hidden_layers)
        else
            null;
        defer if (filter_opt) |lf| allocator.free(lf);

        const table = glpHookTable(mc);
        var owned_by_rt = false;
        var plan = try glp.loadFromFile(allocator, io, steer_path, table.loadOptions(
            mc.num_hidden_layers,
            cfg.steer_allow_hook_mismatch,
            filter_opt,
        ));
        errdefer if (!owned_by_rt) plan.deinit();
        try table.validatePlan(&plan);

        const default_alpha: f32 = cfg.steer_alpha orelse plan.alpha_default;
        plan.alpha_default = default_alpha;
        const max_m: usize = @max(@as(usize, @intCast(cfg.max_chunk)), 64);
        const host_tok_alphas = try allocator.alloc(f32, max_m);
        errdefer if (!owned_by_rt) allocator.free(host_tok_alphas);
        @memset(host_tok_alphas, default_alpha);

        var rt = Qwen4SteerRuntime{
            .allocator = allocator,
            .plan = plan,
            .default_alpha = default_alpha,
            .host_tok_alphas = host_tok_alphas,
            .tp_world = tp_world,
        };
        owned_by_rt = true;
        errdefer rt.deinit(device, true);

        const layer_start: u32 = if (cfg.stage) |st| st.layer_start else 0;
        const layer_end: u32 = if (cfg.stage) |st| st.layer_end else mc.num_hidden_layers;
        const w: usize = @intCast(tp_world);
        for (0..w) |r| {
            rt.ranks[r] = try glp_runtime.GlpRuntime.initSliceEx(
                allocator,
                device,
                @intCast(r),
                rank_glp_kernels[r],
                &rt.plan,
                layer_start,
                layer_end,
                @intCast(max_m),
                mem_kind,
            );
            rt.allocated_ranks[r] = true;
        }
        return rt;
    }

    pub fn deinit(self: *Qwen4SteerRuntime, device: hal.DeviceHAL, gpu_idle: bool) void {
        _ = device;
        if (gpu_idle) {
            const w: usize = @intCast(self.tp_world);
            for (0..w) |r| {
                if (self.allocated_ranks[r]) {
                    self.ranks[r].deinit();
                    self.allocated_ranks[r] = false;
                }
            }
        }
        self.allocator.free(self.host_tok_alphas);
        self.plan.deinit();
    }

    pub fn cacheSalt(self: *const Qwen4SteerRuntime, req_alpha: ?f32, req_layer_mask: ?[2]u64) u128 {
        return self.ranks[0].cacheSalt(req_alpha, req_layer_mask);
    }

    pub fn prepareStepSlices(
        self: *Qwen4SteerRuntime,
        tok_alphas: []const f32,
        tok_layer_masks: ?[]const [2]u64,
        out_alphas_vas: *[abi.HIX2_TP_MAX_WORLD]u64,
        out_masks_vas: *[abi.HIX2_TP_MAX_WORLD]u64,
    ) !u1 {
        const w: usize = @intCast(self.tp_world);
        var slot: u1 = 0;
        for (0..w) |r| {
            const ctx = try self.ranks[r].prepareStepSlices(tok_alphas, tok_layer_masks);
            if (r == 0) slot = ctx.io_slot;
            out_alphas_vas[r] = ctx.alphas_va;
            out_masks_vas[r] = ctx.masks_va;
        }
        return slot;
    }
};

pub const QuantVersion = enum { v5, v6, v7, ggml, fitq };

pub const V5WeightHandle = struct {
    version: QuantVersion = .v5,
    blob: arena_mod.VramSlice,
    descs: arena_mod.VramSlice,
    desc0: abi.Hix2Hi2V5Desc,
    v6_desc0: abi.Hix2Hi2V6Desc = std.mem.zeroes(abi.Hix2Hi2V6Desc),
    v7_desc0: abi.Hix2Hi2V7Desc = std.mem.zeroes(abi.Hix2Hi2V7Desc),
    v7_mat0: ?hi2_v7_loader.Hi2V7Mat = null,
    ggml_desc0: abi.Hix2GgmlDesc = std.mem.zeroes(abi.Hix2GgmlDesc),
    fitq_desc0: abi.Hix2FitqDesc = std.mem.zeroes(abi.Hix2FitqDesc),
    fitq_code_mask: u32 = 0,
    fitq_has_out_rot: bool = false,
    fitq_out_signs_resident: bool = false,
    fitq_max_rot_in: u32 = 0,
    fitq_uniform_rot_out: bool = true,
    ggml_kind: ggml_quant.GgmlKind = .iq4_nl,
    num_slices: u32,
    needs_pair_quant: bool,

    pub fn isV6(self: V5WeightHandle) bool {
        return self.version == .v6;
    }

    pub fn isV7(self: V5WeightHandle) bool {
        return self.version == .v7;
    }

    pub fn isGgml(self: V5WeightHandle) bool {
        return self.version == .ggml;
    }

    pub fn isFitq(self: V5WeightHandle) bool {
        return self.version == .fitq;
    }

    pub fn isFitq2(self: V5WeightHandle) bool {
        return self.version == .fitq and (self.fitq_desc0.flags & abi.HIX2_FITQ_FLAG_V2) != 0;
    }

    pub fn rTotal(self: V5WeightHandle) u32 {
        return switch (self.version) {
            .v7 => self.v7_desc0.r_total,
            .ggml => self.ggml_desc0.r_total,
            .fitq => self.fitq_desc0.r_total,
            else => self.desc0.r_total,
        };
    }

    pub fn kCols(self: V5WeightHandle) u32 {
        return switch (self.version) {
            .v7 => self.v7_desc0.k_cols,
            .ggml => self.ggml_desc0.k_cols,
            .fitq => self.fitq_desc0.k_cols,
            else => self.desc0.k_cols,
        };
    }

    pub fn needsPostUnrotRowScale(self: V5WeightHandle) bool {
        return self.version == .v6 and
            self.v6_desc0.rot_out > 1 and
            (self.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) == 0;
    }
};

pub const PleShardBacking = union(enum) {
    ram: struct {
        views: []ngram.ShardInt8View,
        i8_allocs: [][]align(64) u8,
        scale_allocs: [][]align(64) u8,
        owns_allocs: bool = true,
    },
    disk: []ngram.ShardDiskDesc,
};

pub const LayerPleWeights = struct {
    key_proj: arena_mod.VramSlice,
    value_proj: arena_mod.VramSlice,
    norm_key: arena_mod.VramSlice,
    norm_query: arena_mod.VramSlice,
    norm_conv: arena_mod.VramSlice,
    conv1d: arena_mod.VramSlice,
    layer_multipliers: []i64,
    ngram_offsets: []i64,
    ngram_vocab_sizes: []i64,
    ngram_spec: ngram.NgramTableSpec,
    ngram_backing: PleShardBacking,
};

pub const LayerGdnWeights = struct {
    qkv: V5WeightHandle,
    z: V5WeightHandle,
    out: V5WeightHandle,
    in_proj_a: arena_mod.VramSlice,
    in_proj_b: arena_mod.VramSlice,
    conv1d: arena_mod.VramSlice,
    a_log: arena_mod.VramSlice,
    dt_bias: arena_mod.VramSlice,
    norm: arena_mod.VramSlice,
};

pub const LayerQsaWeights = struct {
    q: V5WeightHandle,
    k: V5WeightHandle,
    v: V5WeightHandle,
    o: V5WeightHandle,
    q_norm: arena_mod.VramSlice,
    k_norm: arena_mod.VramSlice,
    idx_qk: arena_mod.VramSlice,
    idx_q_ln: arena_mod.VramSlice,
    idx_k_ln: arena_mod.VramSlice,
};

pub const LayerAttentionWeights = union(enum) {
    gdn: LayerGdnWeights,
    qsa: LayerQsaWeights,
};

pub const LayerHcWeights = struct {
    norm: arena_mod.VramSlice,
    down: arena_mod.VramSlice,
    down_i8: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    down_sc: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    up: arena_mod.VramSlice,
    up_i8: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    up_sc: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    inj: arena_mod.VramSlice,
};

pub const V7PagedGroupedInfo = struct {
    n_exp: u32,
    sorted_ok: bool,
    bm128_codecs_ok: bool,
    p3tri_w13_ok: bool,
    p3tri_w2_ok: bool,
    uniform_w13_fwht: bool,
    w13_rot_in: u16,
    w13_col_seed: u32,
    w13_col_off: u32,
    has_w2_col_off: bool = false,
    has_w13_k_out: bool = false,
};

pub const LayerMoeWeights = struct {
    gate: arena_mod.VramSlice,
    sh_gate_w: arena_mod.VramSlice,
    w13: V5WeightHandle,
    w2: V5WeightHandle,
    /// Per-expert canonical `HI2BLOB7` mats when loaded from a `qad_qwen4_run_v1` pack.
    /// Null for v5/v6/ggml/fitq checkpoints.
    v7_w13: ?[]hi2_v7_loader.Hi2V7Mat = null,
    v7_w2: ?[]hi2_v7_loader.Hi2V7Mat = null,
    /// GPU-resident `Hix2Hi2V7MoeExpertEntry[n_experts]` tables for batched/grouped HI2 v7 MoE.
    v7_w13_tbl: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    v7_w2_tbl: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    /// Precomputed eligibility metadata when `v7_w13 == null` (i.e. `expert_pager`-backed HI2 v7).
    v7_paged_grouped: ?V7PagedGroupedInfo = null,
    sh_gate: V5WeightHandle,
    sh_up: V5WeightHandle,
    sh_down: V5WeightHandle,
    inter_local: u32 = 0,
    w13_part_off: u32 = 0,
    sh_inter_local: u32 = 0,
};

pub const LayerWeights = struct {
    ple: ?LayerPleWeights = null,
    ple_idx: usize = 0,
    attn_hc: LayerHcWeights,
    mlp_hc: LayerHcWeights,
    attn: LayerAttentionWeights,
    sub_idx: usize = 0, // GDN layer index or QSA layer index
    moe: LayerMoeWeights,
};

pub const MtpTensorEntry = struct {
    hf_name: []const u8,
    pack_name: []const u8,
    shape_kind: enum {
        h,
        hch,
        h_h,
        r_hch,
        hch_r,
        hc_hch,
        q_proj,
        kv_proj,
        o_proj,
        d,
        idx_qk,
        i_d,
        gate,
        sh_inter_h,
        h_sh_inter,
        experts_w13,
        experts_w2,
    },
};

pub const QWEN4_MTP_TENSOR_MAP = [_]MtpTensorEntry{
    .{ .hf_name = "mtp.pre_fc_norm_embedding.weight", .pack_name = "mtp.pre_fc_norm_embedding", .shape_kind = .h },
    .{ .hf_name = "mtp.pre_fc_norm_hidden.weight", .pack_name = "mtp.pre_fc_norm_hidden", .shape_kind = .hch },
    .{ .hf_name = "mtp.fc_embedding.weight", .pack_name = "mtp.fc_embedding", .shape_kind = .h_h },
    .{ .hf_name = "mtp.fc_hidden.weight", .pack_name = "mtp.fc_hidden", .shape_kind = .h_h },
    .{ .hf_name = "mtp.hyper_connection_mixer.hc_norm.weight", .pack_name = "mtp.final_hc.norm", .shape_kind = .hch },
    .{ .hf_name = "mtp.hyper_connection_mixer.input_mix_weight_down.weight", .pack_name = "mtp.final_hc.down", .shape_kind = .r_hch },
    .{ .hf_name = "mtp.hyper_connection_mixer.input_mix_weight_up.weight", .pack_name = "mtp.final_hc.up", .shape_kind = .hch_r },
    .{ .hf_name = "mtp.layers.0.attn_hyper_connection.hc_norm.weight", .pack_name = "mtp.L0.attn_hc.norm", .shape_kind = .hch },
    .{ .hf_name = "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", .pack_name = "mtp.L0.attn_hc.down", .shape_kind = .r_hch },
    .{ .hf_name = "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", .pack_name = "mtp.L0.attn_hc.up", .shape_kind = .hch_r },
    .{ .hf_name = "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", .pack_name = "mtp.L0.attn_hc.inj", .shape_kind = .hc_hch },
    .{ .hf_name = "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", .pack_name = "mtp.L0.mlp_hc.norm", .shape_kind = .hch },
    .{ .hf_name = "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", .pack_name = "mtp.L0.mlp_hc.down", .shape_kind = .r_hch },
    .{ .hf_name = "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", .pack_name = "mtp.L0.mlp_hc.up", .shape_kind = .hch_r },
    .{ .hf_name = "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", .pack_name = "mtp.L0.mlp_hc.inj", .shape_kind = .hc_hch },
    .{ .hf_name = "mtp.layers.0.self_attn.q_proj.weight", .pack_name = "mtp.L0.qsa.q", .shape_kind = .q_proj },
    .{ .hf_name = "mtp.layers.0.self_attn.k_proj.weight", .pack_name = "mtp.L0.qsa.k", .shape_kind = .kv_proj },
    .{ .hf_name = "mtp.layers.0.self_attn.v_proj.weight", .pack_name = "mtp.L0.qsa.v", .shape_kind = .kv_proj },
    .{ .hf_name = "mtp.layers.0.self_attn.o_proj.weight", .pack_name = "mtp.L0.qsa.o", .shape_kind = .o_proj },
    .{ .hf_name = "mtp.layers.0.self_attn.q_norm.weight", .pack_name = "mtp.L0.qsa.q_norm", .shape_kind = .d },
    .{ .hf_name = "mtp.layers.0.self_attn.k_norm.weight", .pack_name = "mtp.L0.qsa.k_norm", .shape_kind = .d },
    .{ .hf_name = "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", .pack_name = "mtp.L0.qsa.idx_qk", .shape_kind = .idx_qk },
    .{ .hf_name = "mtp.layers.0.self_attn.indexer.q_layernorm.weight", .pack_name = "mtp.L0.qsa.idx_q_ln", .shape_kind = .i_d },
    .{ .hf_name = "mtp.layers.0.self_attn.indexer.k_layernorm.weight", .pack_name = "mtp.L0.qsa.idx_k_ln", .shape_kind = .i_d },
    .{ .hf_name = "mtp.layers.0.mlp.gate.weight", .pack_name = "mtp.L0.moe.gate", .shape_kind = .gate },
    .{ .hf_name = "mtp.layers.0.mlp.shared_expert_gate.weight", .pack_name = "mtp.L0.moe.sh_gate_w", .shape_kind = .h },
    .{ .hf_name = "mtp.layers.0.mlp.shared_expert.gate_proj.weight", .pack_name = "mtp.L0.moe.sh_gate", .shape_kind = .sh_inter_h },
    .{ .hf_name = "mtp.layers.0.mlp.shared_expert.up_proj.weight", .pack_name = "mtp.L0.moe.sh_up", .shape_kind = .sh_inter_h },
    .{ .hf_name = "mtp.layers.0.mlp.shared_expert.down_proj.weight", .pack_name = "mtp.L0.moe.sh_down", .shape_kind = .h_sh_inter },
    .{ .hf_name = "mtp.layers.0.mlp.experts.gate_up_proj", .pack_name = "mtp.L0.moe.w13", .shape_kind = .experts_w13 },
    .{ .hf_name = "mtp.layers.0.mlp.experts.down_proj", .pack_name = "mtp.L0.moe.w2", .shape_kind = .experts_w2 },
};

pub fn mtpExpectedDims(mc: *const model_config.ModelConfig, kind: anytype, out_buf: *[4]usize) []const usize {
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const h_q: usize = @intCast(mc.num_attention_heads);
    const h_kv: usize = @intCast(mc.num_key_value_heads);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(mc.intermediate_size);
    const sh_inter: usize = @intCast(mc.shared_expert_intermediate_size);
    switch (kind) {
        .h => {
            out_buf[0] = H;
            return out_buf[0..1];
        },
        .hch => {
            out_buf[0] = HCH;
            return out_buf[0..1];
        },
        .h_h => {
            out_buf[0] = H;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .r_hch => {
            out_buf[0] = R_hc;
            out_buf[1] = HCH;
            return out_buf[0..2];
        },
        .hch_r => {
            out_buf[0] = HCH;
            out_buf[1] = R_hc;
            return out_buf[0..2];
        },
        .hc_hch => {
            out_buf[0] = HC;
            out_buf[1] = HCH;
            return out_buf[0..2];
        },
        .q_proj => {
            out_buf[0] = 2 * h_q * D;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .kv_proj => {
            out_buf[0] = h_kv * D;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .o_proj => {
            out_buf[0] = H;
            out_buf[1] = h_q * D;
            return out_buf[0..2];
        },
        .d => {
            out_buf[0] = D;
            return out_buf[0..1];
        },
        .idx_qk => {
            out_buf[0] = (i_h + 1) * i_d;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .i_d => {
            out_buf[0] = i_d;
            return out_buf[0..1];
        },
        .gate => {
            out_buf[0] = n_exp;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .sh_inter_h => {
            out_buf[0] = sh_inter;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .h_sh_inter => {
            out_buf[0] = H;
            out_buf[1] = sh_inter;
            return out_buf[0..2];
        },
        .experts_w13 => {
            out_buf[0] = n_exp;
            out_buf[1] = 2 * inter;
            out_buf[2] = H;
            return out_buf[0..3];
        },
        .experts_w2 => {
            out_buf[0] = n_exp;
            out_buf[1] = H;
            out_buf[2] = inter;
            return out_buf[0..3];
        },
    }
}

pub const MtpW8Weight = struct {
    q_u8: arena_mod.VramSlice, // [rows, cols] uint8 = i8 + 128
    row_scale: arena_mod.VramSlice, // [rows] f32
    rows: u32,
    cols: u32,
};

pub const MtpQ4Weight = struct {
    w_q4: arena_mod.VramSlice, // [vocab_local, H / 2] u8 packed nibbles
    w_scale: arena_mod.VramSlice, // [vocab_local, H / 128] u16 fp16
    vocab_local: u32,
    hidden_size: u32,
    col_off: u32,
    rot_in: u32,
};

pub const Qwen4MtpWeights = struct {
    pre_fc_norm_embedding: arena_mod.VramSlice,
    pre_fc_norm_hidden: arena_mod.VramSlice,
    fc_embedding: MtpW8Weight,
    fc_hidden: MtpW8Weight,
    final_hc: LayerHcWeights,
    attn_hc: LayerHcWeights,
    mlp_hc: LayerHcWeights,
    q_proj: MtpW8Weight,
    k_proj: MtpW8Weight,
    v_proj: MtpW8Weight,
    o_proj: MtpW8Weight,
    q_norm: arena_mod.VramSlice,
    k_norm: arena_mod.VramSlice,
    idx_qk: MtpW8Weight,
    idx_q_ln: arena_mod.VramSlice,
    idx_k_ln: arena_mod.VramSlice,
    moe_gate: arena_mod.VramSlice,
    sh_gate_w: arena_mod.VramSlice,
    sh_gate: MtpW8Weight,
    sh_up: MtpW8Weight,
    sh_down: MtpW8Weight,
    experts_w13: MtpW8Weight,
    experts_w2: MtpW8Weight,
    lm_head_q4: ?MtpQ4Weight = null,

    fn w8Bytes(rows: u64, cols: u64) u64 {
        return std.mem.alignForward(u64, rows * cols, 256) + 256 +
            std.mem.alignForward(u64, rows * 4, 256) + 256;
    }

    pub fn computeWeightVramBytes(mc: *const model_config.ModelConfig, tp_world: u32) u64 {
        const w_eff: u32 = @max(@as(u32, 1), tp_world);
        const sh = Qwen4ShardingPlan.init(mc, w_eff, 0) catch Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
        const H: u64 = @intCast(mc.hidden_size);
        const HC: u64 = @intCast(mc.hc_count);
        const HCH: u64 = HC * H;
        const R_hc: u64 = @intCast(mc.hc_lowrank);
        const h_q_loc: u64 = @intCast(sh.h_q_local);
        const h_kv_loc: u64 = @intCast(sh.h_kv_local);
        const D: u64 = @intCast(mc.head_dim);
        const i_h: u64 = @intCast(mc.indexer_n_heads);
        const i_d: u64 = @intCast(mc.indexer_head_dim);
        const n_exp: u64 = @intCast(mc.n_routed_experts);
        const inter_loc: u64 = @intCast(sh.inter_local);
        const sh_inter_loc: u64 = @intCast(sh.sh_inter_local);
        const v_loc: u64 = @intCast(sh.vocab_local);

        var total: u64 = 0;
        // FP16 norms, HC adapters, router gate & shared gate weight
        const f16_elems = [_]u64{
            H, // pre_fc_norm_embedding
            HCH, // pre_fc_norm_hidden
            HCH, R_hc * HCH, HCH * R_hc, // final_hc
            HCH, R_hc * HCH, HCH * R_hc, HC * HCH, // attn_hc
            HCH, R_hc * HCH, HCH * R_hc, HC * HCH, // mlp_hc
            D, D, // q_norm, k_norm
            i_d, i_d, // idx_q_ln, idx_k_ln
            n_exp * H, // moe_gate
            H, // sh_gate_w
        };
        for (f16_elems) |n| {
            total += std.mem.alignForward(u64, n * 2, 256) + 256;
        }
        // W8A16 matrix weights (per-row f32 scale)
        total += w8Bytes(H, H); // fc_embedding
        total += w8Bytes(H, H); // fc_hidden
        total += w8Bytes(2 * h_q_loc * D, H); // q_proj
        total += w8Bytes(h_kv_loc * D, H); // k_proj
        total += w8Bytes(h_kv_loc * D, H); // v_proj
        total += w8Bytes(H, h_q_loc * D); // o_proj
        total += w8Bytes((i_h + 1) * i_d, H); // idx_qk
        total += w8Bytes(sh_inter_loc, H); // sh_gate
        total += w8Bytes(sh_inter_loc, H); // sh_up
        total += w8Bytes(H, sh_inter_loc); // sh_down
        total += w8Bytes(n_exp * 2 * inter_loc, H); // experts_w13
        total += w8Bytes(n_exp * H, inter_loc); // experts_w2
        // Draft-only Q4 shadow lm_head
        if ((H & 127) == 0 and H <= 4096) {
            total += std.mem.alignForward(u64, v_loc * (H / 2), 256) + 256;
            total += std.mem.alignForward(u64, v_loc * (H / 128) * 2, 256) + 256;
        }
        return total;
    }
};

pub const Qwen4ShardingPlan = struct {
    tp_world: u32,
    tp_rank: u32,
    // GDN
    h_k_local: u32,
    h_v_local: u32,
    d_k: u32,
    d_v: u32,
    k_dim_local: u32,
    v_dim_local: u32,
    c_gdn_local: u32,
    gdn_q_row_off: u32,
    gdn_k_row_off: u32,
    gdn_v_row_off: u32,
    gdn_z_row_off: u32,
    gdn_out_k_lo: u32,
    gdn_hv_lo: u32,
    // QSA
    h_q_local: u32,
    h_kv_local: u32,
    d_qsa: u32,
    shard_qsa_kv: bool,
    qsa_q_rows_local: u32,
    qsa_q_row_off: u32,
    qsa_kv_rows_local: u32,
    qsa_kv_row_off: u32,
    qsa_o_k_lo: u32,
    qsa_o_k_slice: u32,
    // MoE
    inter_k_align: u32,
    sh_k_align: u32 = 0,
    inter_local: u32,
    max_inter_local: u32,
    moe_w13_part_off: u32,
    moe_w2_k_lo: u32,
    moe_ep: bool,
    moe_ep_world: u32,
    moe_ep_rank: u32,
    n_routed_experts_local: u32,
    tp_inter_local: u32,
    tp_moe_off: u32,
    sh_inter_local: u32,
    max_sh_inter_local: u32,
    moe_sh_off: u32,
    // LM head
    vocab_start: u32,
    vocab_local: u32,
    lm_block_lo: u32,
    lm_block_hi: u32,
    // HyperConnections
    hc_sharded: bool,
    hc_hybrid: bool,
    hc_r_local: u32,
    hc_r_off: u32,
    hc_h_local: u32,
    hc_h_off: u32,
    hc_r_shard: u32,
    hc_r_shard_off: u32,
    hc_h_shard: u32,
    hc_h_shard_off: u32,

    pub const InterShard = struct {
        off: u32,
        len: u32,
    };

    pub fn computeInterShard(total: u32, tp_world: u32, tp_rank: u32, k_align: u32, rotate_shift: u32) !InterShard {
        try tp_policy.validateTpWorld(tp_world);
        if (tp_rank >= tp_world or total == 0) return error.InvalidTpRank;
        if (tp_world == 1) {
            return .{ .off = 0, .len = total };
        }
        if (k_align < 64) return error.InvalidTpWorld;
        const sp = tp_policy.computeBalancedShard(total, tp_world, tp_rank, k_align, rotate_shift) catch {
            return error.InvalidTpWorld;
        };
        return .{ .off = sp.off, .len = sp.len };
    }

    pub fn maxInterShardLen(total: u32, tp_world: u32, k_align: u32) u32 {
        if (tp_world <= 1) return total;
        const n_blocks = total / k_align;
        const max_blocks = (n_blocks + tp_world - 1) / tp_world;
        return max_blocks * k_align;
    }

    pub const MoeShardBudget = struct {
        inter_size: u32,
        k_align: u32,
        moe_ep: bool,
    };

    pub fn moeShardBudget(self: Qwen4ShardingPlan, mc: *const model_config.ModelConfig) MoeShardBudget {
        return .{
            .inter_size = mc.intermediate_size,
            .k_align = self.inter_k_align,
            .moe_ep = self.moe_ep,
        };
    }

    pub fn moeShardForLayer(self: Qwen4ShardingPlan, mc: *const model_config.ModelConfig, layer_idx: usize) InterShard {
        if (self.moe_ep) return .{ .off = 0, .len = mc.intermediate_size };
        return computeInterShard(mc.intermediate_size, self.tp_world, self.tp_rank, self.inter_k_align, @intCast(layer_idx)) catch unreachable;
    }

    pub fn shShardForLayer(self: Qwen4ShardingPlan, mc: *const model_config.ModelConfig, layer_idx: usize) InterShard {
        const align_k: u32 = if (self.sh_k_align != 0) self.sh_k_align else self.inter_k_align;
        return computeInterShard(mc.shared_expert_intermediate_size, self.tp_world, self.tp_rank, align_k, @intCast(layer_idx)) catch unreachable;
    }

    pub fn computeVocabShard(vocab_size: u32, tp_world: u32, tp_rank: u32, rot_out: u16) !struct {
        vocab_start: u32,
        vocab_local: u32,
        block_lo: u32,
        block_hi: u32,
    } {
        try tp_policy.validateTpWorld(tp_world);
        if (tp_rank >= tp_world or vocab_size == 0) return error.InvalidTpRank;
        if (tp_world == 1) {
            return .{
                .vocab_start = 0,
                .vocab_local = vocab_size,
                .block_lo = 0,
                .block_hi = (vocab_size + 63) / 64,
            };
        }
        const row_align: u32 = @max(@as(u32, 64), @as(u32, rot_out));
        const raw_chunk: u32 = (vocab_size + tp_world - 1) / tp_world;
        const vocab_chunk: u32 = std.mem.alignForward(u32, raw_chunk, row_align);
        const v_start: u32 = @min(vocab_size, tp_rank * vocab_chunk);
        const v_local: u32 = @min(vocab_chunk, vocab_size - v_start);
        if (v_local == 0) return error.InvalidTpWorld;
        if (rot_out > 1 and ((v_start % rot_out) != 0 or (v_local % rot_out) != 0)) {
            return error.InvalidRowSlice;
        }
        return .{
            .vocab_start = v_start,
            .vocab_local = v_local,
            .block_lo = v_start / 64,
            .block_hi = (v_start + v_local + 63) / 64,
        };
    }

    pub const ShardingOptions = struct {
        allow_hc_shard: bool = true,
        allow_moe_ep: bool = false,
    };

    pub fn resolveAllowMoeEp(mc: *const model_config.ModelConfig, tp_world: u32) bool {
        if (tp_world <= 1) return false;
        if (!mc.quant_format.isHi2V6() and !mc.quant_format.isHi2V7() and !mc.quant_format.isFitq()) return false;
        if (mc.n_routed_experts == 0 or (mc.n_routed_experts % tp_world) != 0) return false;
        if (std.c.getenv("HIX2_QWEN4_MOE_EP")) |raw| {
            if (std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")) return false;
        }
        return true;
    }

    pub fn init(mc: *const model_config.ModelConfig, tp_world: u32, tp_rank: u32) !Qwen4ShardingPlan {
        return initWithOptions(mc, tp_world, tp_rank, .{});
    }

    pub fn initWithOptions(mc: *const model_config.ModelConfig, tp_world: u32, tp_rank: u32, opts: ShardingOptions) !Qwen4ShardingPlan {
        try tp_policy.validateTpWorld(tp_world);
        if (tp_rank >= tp_world) return error.InvalidTpRank;

        const h_k: u32 = mc.linear_num_key_heads;
        const d_k: u32 = mc.linear_key_head_dim;
        const h_v: u32 = mc.linear_num_value_heads;
        const d_v: u32 = mc.linear_value_head_dim;
        const h_q: u32 = mc.num_attention_heads;
        const h_kv: u32 = mc.num_key_value_heads;
        const d_qsa: u32 = mc.head_dim;
        const inter: u32 = mc.intermediate_size;
        const sh_inter: u32 = mc.shared_expert_intermediate_size;

        if ((h_k % tp_world) != 0 or (h_v % tp_world) != 0 or (h_q % tp_world) != 0) {
            return error.InvalidTpWorld;
        }

        const h_k_loc = h_k / tp_world;
        const h_v_loc = h_v / tp_world;
        const k_dim_loc = h_k_loc * d_k;
        const v_dim_loc = h_v_loc * d_v;
        const c_gdn_loc = 2 * k_dim_loc + v_dim_loc;

        const h_q_loc = h_q / tp_world;
        const kv_sh = try tp_policy.computeKvHeadShard(h_kv, tp_world, tp_rank);
        const shard_qsa_kv = kv_sh.sharded;
        const h_kv_loc: u32 = kv_sh.local_heads;
        const kv_group_idx: u32 = kv_sh.group_idx;
        const qsa_q_rows_loc = h_q_loc * 2 * d_qsa;
        const qsa_kv_rows_loc = h_kv_loc * d_qsa;
        const qsa_o_k_slice = h_q_loc * d_qsa;

        const hi2_k_align: u32 = if (tp_world == 1) 1 else @max(@as(u32, 64), @max(@as(u32, mc.hi2_rot_in), mc.hi2_blk_k));
        const k_align: u32 = if (tp_world == 1)
            1
        else if (mc.quant_format.isGgml())
            256
        else
            hi2_k_align;
        const sh_k_align: u32 = k_align;
        const moe0 = try computeInterShard(inter, tp_world, tp_rank, k_align, 0);
        const sh0 = try computeInterShard(sh_inter, tp_world, tp_rank, sh_k_align, 0);
        const max_inter_loc = maxInterShardLen(inter, tp_world, k_align);
        const max_sh_inter_loc = maxInterShardLen(sh_inter, tp_world, sh_k_align);

        if (tp_world > 1) {
            if ((k_dim_loc % 64) != 0 or (v_dim_loc % 64) != 0 or (c_gdn_loc % 256) != 0 or
                (qsa_q_rows_loc % 64) != 0 or (qsa_kv_rows_loc % 64) != 0 or
                moe0.len == 0 or sh0.len == 0 or
                (moe0.len % 64) != 0 or (sh0.len % 64) != 0)
            {
                return error.InvalidTpWorld;
            }
            if (mc.quant_format.isGgml()) {
                // K-quants & IQ4_XS use 256-element K superblocks; enforce 256-alignment on all K-sharded tensors.
                if ((v_dim_loc % 256) != 0 or (qsa_o_k_slice % 256) != 0 or
                    (moe0.len % 256) != 0 or (sh0.len % 256) != 0)
                {
                    return error.InvalidTpWorld;
                }
            }
        }

        const moe_ep = opts.allow_moe_ep and (tp_world > 1) and
            (mc.quant_format.isHi2V6() or mc.quant_format.isHi2V7() or mc.quant_format.isFitq()) and
            (mc.n_routed_experts > 0) and ((mc.n_routed_experts % tp_world) == 0);
        const moe_ep_world: u32 = if (moe_ep) tp_world else 1;
        const moe_ep_rank: u32 = if (moe_ep) tp_rank else 0;
        const n_routed_experts_local: u32 = if (moe_ep) mc.n_routed_experts / tp_world else mc.n_routed_experts;

        const lm = try computeVocabShard(mc.vocab_size, tp_world, tp_rank, mc.hi2_rot_out);
        const hc_shard_eligible = (tp_world > 1) and
            (mc.hc_lowrank <= 512) and (mc.hc_count <= 8) and
            (mc.hc_lowrank >= tp_world) and ((mc.hc_lowrank % tp_world) == 0) and
            (mc.hidden_size >= tp_world) and ((mc.hidden_size % tp_world) == 0) and
            (((mc.hc_lowrank / tp_world) & 7) == 0) and (((mc.hidden_size / tp_world) & 7) == 0);
        const hc_sharded = opts.allow_hc_shard and hc_shard_eligible;
        const hc_hybrid = (!hc_sharded) and hc_shard_eligible;
        const hc_r_shard: u32 = if (hc_shard_eligible) mc.hc_lowrank / tp_world else mc.hc_lowrank;
        const hc_h_shard: u32 = if (hc_shard_eligible) mc.hidden_size / tp_world else mc.hidden_size;
        const hc_r_loc: u32 = if (hc_sharded) hc_r_shard else mc.hc_lowrank;
        const hc_h_loc: u32 = if (hc_sharded) hc_h_shard else mc.hidden_size;
        return .{
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .h_k_local = h_k_loc,
            .h_v_local = h_v_loc,
            .d_k = d_k,
            .d_v = d_v,
            .k_dim_local = k_dim_loc,
            .v_dim_local = v_dim_loc,
            .c_gdn_local = c_gdn_loc,
            .gdn_q_row_off = tp_rank * k_dim_loc,
            .gdn_k_row_off = h_k * d_k + tp_rank * k_dim_loc,
            .gdn_v_row_off = 2 * h_k * d_k + tp_rank * v_dim_loc,
            .gdn_z_row_off = tp_rank * v_dim_loc,
            .gdn_out_k_lo = tp_rank * v_dim_loc,
            .gdn_hv_lo = tp_rank * h_v_loc,
            .h_q_local = h_q_loc,
            .h_kv_local = h_kv_loc,
            .d_qsa = d_qsa,
            .shard_qsa_kv = shard_qsa_kv,
            .qsa_q_rows_local = qsa_q_rows_loc,
            .qsa_q_row_off = tp_rank * qsa_q_rows_loc,
            .qsa_kv_rows_local = qsa_kv_rows_loc,
            .qsa_kv_row_off = kv_group_idx * qsa_kv_rows_loc,
            .qsa_o_k_lo = tp_rank * qsa_o_k_slice,
            .qsa_o_k_slice = qsa_o_k_slice,
            .inter_k_align = k_align,
            .sh_k_align = sh_k_align,
            .inter_local = if (moe_ep) inter else moe0.len,
            .max_inter_local = if (moe_ep) inter else max_inter_loc,
            .moe_w13_part_off = if (moe_ep) 0 else moe0.off,
            .moe_w2_k_lo = if (moe_ep) 0 else moe0.off,
            .moe_ep = moe_ep,
            .moe_ep_world = moe_ep_world,
            .moe_ep_rank = moe_ep_rank,
            .n_routed_experts_local = n_routed_experts_local,
            .tp_inter_local = moe0.len,
            .tp_moe_off = moe0.off,
            .sh_inter_local = sh0.len,
            .max_sh_inter_local = max_sh_inter_loc,
            .moe_sh_off = sh0.off,
            .vocab_start = lm.vocab_start,
            .vocab_local = lm.vocab_local,
            .lm_block_lo = lm.block_lo,
            .lm_block_hi = lm.block_hi,
            .hc_sharded = hc_sharded,
            .hc_hybrid = hc_hybrid,
            .hc_r_local = hc_r_loc,
            .hc_r_off = if (hc_sharded) tp_rank * hc_r_loc else 0,
            .hc_h_local = hc_h_loc,
            .hc_h_off = if (hc_sharded) tp_rank * hc_h_loc else 0,
            .hc_r_shard = hc_r_shard,
            .hc_r_shard_off = if (hc_shard_eligible) tp_rank * hc_r_shard else 0,
            .hc_h_shard = hc_h_shard,
            .hc_h_shard_off = if (hc_shard_eligible) tp_rank * hc_h_shard else 0,
        };
    }
};

fn endsWithQuantBlob(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".hi2v5blob") or std.mem.endsWith(u8, name, ".hi2v6blob") or std.mem.endsWith(u8, name, ".hi2v7blob") or std.mem.endsWith(u8, name, ".vocab_v6blob") or std.mem.endsWith(u8, name, ".ggmlblob");
}

fn matchQuantBlobName(name: []const u8, stem: []const u8) bool {
    if (!std.mem.startsWith(u8, name, stem)) return false;
    return std.mem.eql(u8, name[stem.len..], ".hi2v5blob") or std.mem.eql(u8, name[stem.len..], ".hi2v6blob") or std.mem.eql(u8, name[stem.len..], ".hi2v7blob") or std.mem.eql(u8, name[stem.len..], ".vocab_v6blob") or std.mem.eql(u8, name[stem.len..], ".ggmlblob");
}

fn endsWithQuantBlobSub(name: []const u8, sub: []const u8) bool {
    const ext: []const u8 = if (std.mem.endsWith(u8, name, ".hi2v5blob"))
        ".hi2v5blob"
    else if (std.mem.endsWith(u8, name, ".hi2v6blob"))
        ".hi2v6blob"
    else if (std.mem.endsWith(u8, name, ".hi2v7blob"))
        ".hi2v7blob"
    else if (std.mem.endsWith(u8, name, ".ggmlblob"))
        ".ggmlblob"
    else
        return false;
    const prefix = name[0 .. name.len - ext.len];
    return std.mem.endsWith(u8, prefix, sub);
}

fn isV7ExpertBlobEntry(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".moe.e") != null and
        (std.mem.endsWith(u8, name, ".w13.hi2v7blob") or std.mem.endsWith(u8, name, ".w2.hi2v7blob"));
}

fn parseV7ExpertIdx(name: []const u8) ?usize {
    const marker = ".moe.e";
    const pos = std.mem.indexOf(u8, name, marker) orelse return null;
    const rest = name[pos + marker.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    if (dot == 0) return null;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

fn isV7ExpertSidecarEntry(name: []const u8) bool {
    if (std.mem.indexOf(u8, name, ".moe.e") == null) return false;
    return std.mem.endsWith(u8, name, ".hi2v7_scale_mult") or
        std.mem.endsWith(u8, name, ".hi2v7_inv_col_scale") or
        std.mem.endsWith(u8, name, ".hi2v7_draft_scale") or
        std.mem.endsWith(u8, name, ".hi2v7_draft_zp");
}

fn isHcDownUpEntry(name: []const u8) bool {
    return std.mem.eql(u8, name, "final_hc.down") or
        std.mem.eql(u8, name, "final_hc.up") or
        std.mem.endsWith(u8, name, ".attn_hc.down") or
        std.mem.endsWith(u8, name, ".attn_hc.up") or
        std.mem.endsWith(u8, name, ".mlp_hc.down") or
        std.mem.endsWith(u8, name, ".mlp_hc.up");
}

pub fn isEntryShardedForTpEx(name: []const u8, shard_qsa_kv: bool, hc_sharded: bool) bool {
    if (hc_sharded and isHcDownUpEntry(name)) return true;
    if (matchQuantBlobName(name, "lm_head")) return true;
    if (std.mem.indexOf(u8, name, ".gdn.") != null and !std.mem.endsWith(u8, name, ".gdn.norm")) return true;
    if (endsWithQuantBlobSub(name, ".qsa.q") or endsWithQuantBlobSub(name, ".qsa.o")) return true;
    if (shard_qsa_kv and (endsWithQuantBlobSub(name, ".qsa.k") or endsWithQuantBlobSub(name, ".qsa.v"))) return true;
    if (endsWithQuantBlobSub(name, ".moe.w13") or
        endsWithQuantBlobSub(name, ".moe.w2") or
        endsWithQuantBlobSub(name, ".moe.sh_gate") or
        endsWithQuantBlobSub(name, ".moe.sh_up") or
        endsWithQuantBlobSub(name, ".moe.sh_down") or
        isV7ExpertBlobEntry(name))
    {
        return true;
    }
    return false;
}

pub fn isEntryShardedForTp(name: []const u8, shard_qsa_kv: bool) bool {
    return isEntryShardedForTpEx(name, shard_qsa_kv, true);
}

pub fn computeEmbedVramBytes(entries: []const hix2pack.Hix2PackEntry) u64 {
    var embed_bytes: u64 = 0;
    for (entries) |ent| {
        if (std.mem.eql(u8, ent.name, "embed.row_i8") or std.mem.eql(u8, ent.name, "embed.row_scale")) {
            const raw_len: usize = @intCast(ent.byte_len);
            embed_bytes += std.mem.alignForward(usize, @max(raw_len, 64), 128) + 256;
        }
    }
    return embed_bytes;
}

pub fn computePleNgramBytes(entries: []const hix2pack.Hix2PackEntry) u64 {
    var ple_bytes: u64 = 0;
    for (entries) |ent| {
        if (std.mem.indexOf(u8, ent.name, ".ple.ngram.") != null) {
            ple_bytes += ent.byte_len;
        }
    }
    return ple_bytes;
}

pub fn computeWeightVramBytesTp(
    entries: []const hix2pack.Hix2PackEntry,
    n_routed_experts: u32,
    offload_moe: bool,
    tp_world: u32,
    shard_qsa_kv: bool,
) usize {
    return computeWeightVramBytesTpEx(entries, n_routed_experts, offload_moe, tp_world, shard_qsa_kv, true);
}

pub const STAGE_ENTRY_SPEC = pp_plan.StageEntrySpec{
    .embed_prefixes = &.{"embed."},
    .head_prefixes = &.{ "final_hc.", "lm_head." },
    .layer_prefixes = &.{"L"},
};

pub fn entryBelongsToStage(name: []const u8, stage: pp_plan.StageSlice) bool {
    return pp_plan.entryBelongsToStage(name, stage, STAGE_ENTRY_SPEC);
}

pub fn computeWeightVramBytesTpEx(
    entries: []const hix2pack.Hix2PackEntry,
    n_routed_experts: u32,
    offload_moe: bool,
    tp_world: u32,
    shard_qsa_kv: bool,
    hc_sharded: bool,
) usize {
    return computeWeightVramBytesTpExStage(entries, n_routed_experts, offload_moe, tp_world, shard_qsa_kv, hc_sharded, null);
}

pub fn computeWeightVramBytesTpExStage(
    entries: []const hix2pack.Hix2PackEntry,
    n_routed_experts: u32,
    offload_moe: bool,
    tp_world: u32,
    shard_qsa_kv: bool,
    hc_sharded: bool,
    stage_opt: ?pp_plan.StageSlice,
) usize {
    return computeWeightVramBytesTpExStageWithMoeBudget(entries, n_routed_experts, offload_moe, tp_world, shard_qsa_kv, hc_sharded, stage_opt, null);
}

pub fn computeWeightVramBytesTpExStageWithMoeBudget(
    entries: []const hix2pack.Hix2PackEntry,
    n_routed_experts: u32,
    offload_moe: bool,
    tp_world: u32,
    shard_qsa_kv: bool,
    hc_sharded: bool,
    stage_opt: ?pp_plan.StageSlice,
    v7_moe_budget: ?Qwen4ShardingPlan.MoeShardBudget,
) usize {
    const w: usize = @max(@as(usize, 1), @as(usize, tp_world));
    const v7_ep_active = (w > 1) and !offload_moe and (if (v7_moe_budget) |mb| mb.moe_ep else false);
    var ep_rank_blob_bytes: [abi.HIX2_TP_MAX_WORLD]usize = @splat(0);
    var vram_bytes: usize = 64 * 1024;
    for (entries) |ent| {
        if (std.mem.startsWith(u8, ent.name, "meta.") or std.mem.startsWith(u8, ent.name, "vis.") or std.mem.startsWith(u8, ent.name, "mtp.")) continue;
        if (stage_opt) |st| {
            if (!entryBelongsToStage(ent.name, st)) continue;
        }
        if (std.mem.indexOf(u8, ent.name, ".ple.ngram.") != null) continue;
        if (std.mem.endsWith(u8, ent.name, ".ple.layer_multipliers") or
            std.mem.endsWith(u8, ent.name, ".ple.ngram_offsets") or
            std.mem.endsWith(u8, ent.name, ".ple.ngram_vocab_sizes"))
        {
            continue;
        }
        const is_routed_moe = offload_moe and
            (endsWithQuantBlobSub(ent.name, ".moe.w13") or
                endsWithQuantBlobSub(ent.name, ".moe.w2") or
                isV7ExpertBlobEntry(ent.name) or
                isV7ExpertSidecarEntry(ent.name));
        if (!is_routed_moe) {
            const raw_len: usize = @intCast(ent.byte_len);
            // Under OUTER_SVH + rot_out == 128, uploadHi2V7Blob allocates a derived
            // `rows * sizeof(f32)` post-unrotation scale buffer alongside w2.hi2v7_scale_mult.
            const post_unrot_extra: usize = if (std.mem.endsWith(u8, ent.name, ".w2.hi2v7_scale_mult"))
                std.mem.alignForward(usize, @max(raw_len, 64), 256) + 256
            else
                0;
            if (v7_ep_active and (isV7ExpertBlobEntry(ent.name) or isV7ExpertSidecarEntry(ent.name))) {
                const entry_bytes = std.mem.alignForward(usize, @max(raw_len, 64), 128) + 256 + post_unrot_extra;
                if (w <= ep_rank_blob_bytes.len) {
                    if (parseV7ExpertIdx(ent.name)) |eid| {
                        ep_rank_blob_bytes[eid % w] += entry_bytes;
                    } else {
                        vram_bytes += entry_bytes;
                    }
                } else {
                    vram_bytes += entry_bytes;
                }
            } else {
                const eff_len: usize = if (w > 1 and isEntryShardedForTpEx(ent.name, shard_qsa_kv, hc_sharded)) blk: {
                    const is_qsa_kv = shard_qsa_kv and
                        (endsWithQuantBlobSub(ent.name, ".qsa.k") or endsWithQuantBlobSub(ent.name, ".qsa.v"));
                    const shard_overhead: usize = if (isHcDownUpEntry(ent.name))
                        0
                    else if (isV7ExpertBlobEntry(ent.name))
                        if (std.mem.endsWith(u8, ent.name, ".w2.hi2v7blob")) 16384 else 2048
                    else if (endsWithQuantBlobSub(ent.name, ".moe.w2"))
                        @as(usize, n_routed_experts) * 16384 + 65536
                    else if (endsWithQuantBlobSub(ent.name, ".moe.w13"))
                        @as(usize, n_routed_experts) * 2048 + 65536
                    else
                        131072;
                    const base_shard: usize = if (isV7ExpertBlobEntry(ent.name)) blk_v7: {
                        if (v7_moe_budget) |mb| {
                            if (mb.inter_size > 0 and mb.k_align > 0 and (mb.inter_size % mb.k_align) == 0) {
                                const max_len: u128 = Qwen4ShardingPlan.maxInterShardLen(mb.inter_size, @intCast(w), mb.k_align);
                                const inter_u: u128 = mb.inter_size;
                                break :blk_v7 @intCast((@as(u128, raw_len) * max_len + inter_u - 1) / inter_u);
                            }
                        }
                        // Without explicit inter_size/k_align/moe_ep, reserve full blob to avoid
                        // underestimating uneven aligned TP shards (e.g. TP=3, inter=640, align=64).
                        break :blk_v7 raw_len;
                    } else if (is_qsa_kv and w > 2)
                        (raw_len + 1) / 2
                    else
                        (raw_len + w - 1) / w;
                    const v6_margin: usize = if (std.mem.endsWith(u8, ent.name, ".hi2v6blob"))
                        base_shard / 16
                    else
                        0;
                    if (std.mem.endsWith(u8, ent.name, ".vocab_v6blob")) {
                        // Uneven frequency-bucketed class density across TP shards can place
                        // high-bpw classes disproportionately in one rank; reserve worst-case.
                        break :blk raw_len + shard_overhead;
                    }
                    break :blk base_shard + v6_margin + shard_overhead;
                } else raw_len;
                vram_bytes += std.mem.alignForward(usize, @max(eff_len, 64), 128) + 256 + post_unrot_extra;
            }
        }
        if (endsWithQuantBlob(ent.name)) {
            if (std.mem.endsWith(u8, ent.name, ".vocab_v6blob")) {
                const desc_stage_bytes = vocab_head.MAX_CLASSES * @sizeOf(abi.Hix2VocabHeadClassDesc) +
                    vocab_head.MAX_CLASSES * @sizeOf(abi.Hix2Hi2V6Desc) +
                    (32 * 1024 * 1024) / w + 1024 * 1024;
                vram_bytes += std.mem.alignForward(usize, desc_stage_bytes, 128) + 256;
            } else {
                const desc_sz: usize = if (std.mem.endsWith(u8, ent.name, ".hi2v7blob"))
                    @sizeOf(abi.Hix2Hi2V7Desc)
                else if (std.mem.endsWith(u8, ent.name, ".hi2v6blob"))
                    @sizeOf(abi.Hix2Hi2V6Desc)
                else if (std.mem.endsWith(u8, ent.name, ".ggmlblob"))
                    @sizeOf(abi.Hix2GgmlDesc)
                else
                    @sizeOf(abi.Hix2Hi2V5Desc);
                const desc_bytes = (if (isV7ExpertBlobEntry(ent.name)) @as(usize, 1) else @as(usize, n_routed_experts)) * desc_sz;
                vram_bytes += std.mem.alignForward(usize, @max(desc_bytes, 64), 128) + 256;
                if (!offload_moe and isV7ExpertBlobEntry(ent.name)) {
                    vram_bytes += @sizeOf(hi2v7_moe_abi.Hix2Hi2V7MoeExpertEntry);
                    if (std.mem.endsWith(u8, ent.name, ".e0.w13.hi2v7blob") or
                        std.mem.endsWith(u8, ent.name, ".e0.w2.hi2v7blob"))
                    {
                        vram_bytes += 256;
                    }
                }
            }
        }
    }
    if (v7_ep_active and w <= ep_rank_blob_bytes.len) {
        var max_ep_rank_bytes: usize = 0;
        for (ep_rank_blob_bytes[0..w]) |rb| max_ep_rank_bytes = @max(max_ep_rank_bytes, rb);
        vram_bytes += max_ep_rank_bytes;
    }
    return vram_bytes;
}

pub fn computePerSlotStateBytes(
    mc: *const model_config.ModelConfig,
    num_ple: usize,
    num_gdn: usize,
    num_qsa: usize,
    max_seq: usize,
    kv_mode: KvPagerMod.KvCacheMode,
) usize {
    return computePerSlotStateBytesTp(mc, num_ple, num_gdn, num_qsa, max_seq, kv_mode, 1);
}

pub fn computePerSlotStateBytesTp(
    mc: *const model_config.ModelConfig,
    num_ple: usize,
    num_gdn: usize,
    num_qsa: usize,
    max_seq: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) usize {
    const sh = Qwen4ShardingPlan.initWithOptions(mc, tp_world, 0, .{
        .allow_hc_shard = true,
        .allow_moe_ep = Qwen4ShardingPlan.resolveAllowMoeEp(mc, tp_world),
    }) catch Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const h_v: usize = @intCast(sh.h_v_local);
    const d_k: usize = @intCast(sh.d_k);
    const d_v: usize = @intCast(sh.d_v);
    const h_kv: usize = @intCast(sh.h_kv_local);
    const D: usize = @intCast(mc.head_dim);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) -| 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
    const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) -| 1);
    const num_blocks: usize = (max_seq + 15) / 16;
    const num_comp_blocks: usize = (max_seq + i_comp - 1) / i_comp;

    const ple_st_sz = HCH * ple_k_m1_dil * 2;
    const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
    const gdn_rec_sz = h_v * d_v * d_k * 4;
    const qsa_kv_sz = num_blocks * KvPagerMod.bytesPerBlock(kv_mode, h_kv, D, 16);
    const qsa_ring_sz = i_comp * i_d * 2;
    const qsa_comp_sz = num_comp_blocks * i_d * 2;
    const qsa_rkv_side_sz = if (KvPagerMod.isHi2Kv(kv_mode)) qsaRkvSideSlotBytes(@intCast(h_kv), @intCast(D), 4, 32) else 0;

    return num_ple * (std.mem.alignForward(usize, ple_st_sz, 256) + 256) +
        num_gdn * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256) + 512) +
        num_qsa * (std.mem.alignForward(usize, qsa_kv_sz, 256) + std.mem.alignForward(usize, qsa_ring_sz, 256) + std.mem.alignForward(usize, qsa_comp_sz, 256) + qsa_rkv_side_sz + 768);
}

pub const QSA_RKV_SINK_ROWS: u32 = 4;
pub const QSA_RKV_WIN_CAP: u32 = 32;

/// Self-verifying exact-FP16 [S4+W32] side-slot + per-head u32 tags bytes per (layer, seq).
pub fn qsaRkvSideSlotBytes(h_kv: u32, head_dim: u32, sink_rows: u32, win_cap: u32) usize {
    const n_slots: usize = @intCast(sink_rows + win_cap);
    const kv_bytes: usize = @as(usize, h_kv) * 2 * n_slots * @as(usize, head_dim) * 2;
    const tag_bytes: usize = @as(usize, h_kv) * n_slots * @sizeOf(u32);
    return std.mem.alignForward(usize, kv_bytes + tag_bytes, 256);
}

pub fn countPleLayers(mc: *const model_config.ModelConfig) usize {
    var n: usize = 0;
    for (0..@as(usize, @intCast(mc.num_hidden_layers))) |l| {
        if (mc.isPleLayer(@intCast(l))) n += 1;
    }
    return n;
}

/// Byte stride between per-PLE-layer `ple_e` slices for a chunk of `m` tokens. Every PLE
/// layer of a chunk owns its own slice, so all layers are uploaded once before the first
/// kernel of the chunk is queued and no host write ever lands on a buffer the GPU may still read.
pub fn pleEStrideBytes(m: usize, ple_emb_dim: usize) usize {
    return std.mem.alignForward(usize, m * ple_emb_dim * 2, 256);
}

/// Upper bound on `hix2_moe_sort_tiles_prefill`'s `num_ctas` for `pairs` routed pairs:
/// sum_e ceil(c_e / bm) <= (pairs + (bm - 1) * nonempty) / bm, nonempty <= min(pairs, n_exp).
/// Launching this fixed grid lets `hix2_v5_gemm_a8` read the device-side count itself
/// (CTAs with `bx >= *num_ctas` exit before touching LDS), with no host readback.
pub fn moeMaxCtas(pairs: u32, n_exp: u32, bm: u32) u32 {
    const nonempty: u64 = @min(pairs, n_exp);
    return @intCast((@as(u64, pairs) + (@as(u64, bm) - 1) * nonempty) / bm);
}

pub const qsa_max_splits: usize = 64;
pub const v5_splitk_slots: usize = 3;
// Slots 0..v5_splitk_slots-1 hold split-K/HC counters; trailing 8192 B holds disjoint grouped w2 unrot128 counters (up to M=8, pairs=64);
// trailing af32 tail holds zeroed per-slot FP32 atomic_float accumulators (M<=8, R<=8192) for Metal 4 nax8_gsk_128db.
pub const fitq2_af32_acc_offset: usize = v5_splitk_slots * 4096 + 8192;
pub const fitq2_af32_acc_slot_bytes: usize = 8 * 8192 * 4;
pub const fitq2_unrot_ctr_bytes: usize = fitq2_af32_acc_offset + v5_splitk_slots * fitq2_af32_acc_slot_bytes;

pub const qsa_score_tile_rows: usize = 128;
pub const qsa_u16_score_tile_rows: usize = 256;

pub fn qsaScoresScratchBytes(max_m: usize, qsa_score_stride: usize, qsa_ws_enabled: bool) usize {
    // qsa_ws (runQsaLayerWorkingSet) still scores the full item length without 128-row tiling.
    const rows: usize = if (qsa_ws_enabled) max_m else @min(max_m, qsa_score_tile_rows);
    const u16_rows: usize = if (qsa_ws_enabled) max_m else @min(max_m, qsa_u16_score_tile_rows);
    return @max(rows * qsa_score_stride * 4, u16_rows * (qsa_score_stride + 72) * 2);
}

pub const QsaScoreDispatch = struct {
    scores_va: u64,
    use_pipe: bool,
    used_base: bool,
};

pub fn planQsaScoresDispatch(
    base_va: u64,
    buf_bytes: u64,
    max_seq_len: u32,
    compress_ratio: u32,
    row_off: u64,
    pad_len: u32,
    force_base: bool,
    prev_used_base: bool,
) QsaScoreDispatch {
    const i_comp: u64 = @max(@as(u32, 1), compress_ratio);
    const stride_bytes: u64 = (@as(u64, max_seq_len) / i_comp + 1) * 4;
    const end_row: u64 = row_off +| pad_len;
    const fits_slice = !force_base and !prev_used_base and
        (end_row <= qsa_score_tile_rows) and
        (end_row <= std.math.maxInt(u64) / stride_bytes) and
        (end_row * stride_bytes <= buf_bytes);
    if (fits_slice) {
        return .{
            .scores_va = base_va + row_off * stride_bytes,
            .use_pipe = false,
            .used_base = false,
        };
    }
    return .{
        .scores_va = base_va,
        .use_pipe = true,
        .used_base = true,
    };
}

test "planQsaScoresDispatch isolates concurrent slices and serializes shared base" {
    const base_va: u64 = 0x1000_0000;
    const max_seq: u32 = 262_144;
    const i_comp: u32 = 4;
    const stride_bytes: u64 = (@as(u64, max_seq) / i_comp + 1) * 4;
    const buf_bytes: u64 = qsaScoresScratchBytes(2048, max_seq / i_comp + 1, false);

    // c=4 decode/verify fits within 128 rows: strictly disjoint byte ranges, keep q_par.
    const d0 = planQsaScoresDispatch(base_va, buf_bytes, max_seq, i_comp, 0, 6, false, false);
    const d1 = planQsaScoresDispatch(base_va, buf_bytes, max_seq, i_comp, 6, 6, false, d0.used_base);
    const d2 = planQsaScoresDispatch(base_va, buf_bytes, max_seq, i_comp, 12, 6, false, d1.used_base);
    try std.testing.expect(!d0.use_pipe and !d1.use_pipe and !d2.use_pipe);
    try std.testing.expectEqual(base_va, d0.scores_va);
    try std.testing.expectEqual(base_va + 6 * stride_bytes, d1.scores_va);
    try std.testing.expectEqual(base_va + 12 * stride_bytes, d2.scores_va);
    try std.testing.expect(d0.scores_va + 6 * stride_bytes <= d1.scores_va);
    try std.testing.expect(d1.scores_va + 6 * stride_bytes <= d2.scores_va);

    // Overflow past 128 rows or force_base falls back to base with q_pipe and poisons subsequent items.
    const dt = planQsaScoresDispatch(base_va, buf_bytes, max_seq, i_comp, 125, 6, false, false);
    try std.testing.expectEqual(base_va, dt.scores_va);
    try std.testing.expect(dt.use_pipe and dt.used_base);
    const df = planQsaScoresDispatch(base_va, buf_bytes, max_seq, i_comp, 0, 1, false, dt.used_base);
    try std.testing.expectEqual(base_va, df.scores_va);
    try std.testing.expect(df.use_pipe and df.used_base);
    const dg = planQsaScoresDispatch(base_va, buf_bytes, max_seq, i_comp, 0, 1, true, false);
    try std.testing.expectEqual(base_va, dg.scores_va);
    try std.testing.expect(dg.use_pipe and dg.used_base);

    // Smaller scratch allocation (max_m < 128) also enforces buf_bytes bound.
    const small_buf: u64 = qsaScoresScratchBytes(16, max_seq / i_comp + 1, false);
    const ds = planQsaScoresDispatch(base_va, small_buf, max_seq, i_comp, 14, 4, false, false);
    try std.testing.expectEqual(base_va, ds.scores_va);
    try std.testing.expect(ds.use_pipe and ds.used_base);
}

pub fn xI8ScratchBytes(
    max_m: usize,
    max_pairs: usize,
    H: usize,
    c_gdn: usize,
    h_q: usize,
    D: usize,
    inter: usize,
    sh_inter: usize,
) usize {
    const dense_cols = hi2_v7_loader.paddedFwhtStride(@intCast(@max(H, @max(c_gdn, @max(h_q * 2 * D, @max(h_q * D, sh_inter))))));
    const moe_cols = @max(H, inter);
    return @max(max_pairs * moe_cols, max_m * @as(usize, dense_cols));
}

pub fn computeScratchSizesTpForPle(
    mc: *const model_config.ModelConfig,
    max_seq: usize,
    max_m: usize,
    max_active_seqs: usize,
    tp_world: u32,
    qsa_ws_enabled: bool,
    num_ple_layers_override: ?usize,
) [70 + v5_splitk_slots]usize {
    const sh = Qwen4ShardingPlan.initWithOptions(mc, tp_world, 0, .{
        .allow_hc_shard = true,
        .allow_moe_ep = Qwen4ShardingPlan.resolveAllowMoeEp(mc, tp_world),
    }) catch Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
    const max_s: usize = @max(max_active_seqs, 1);
    const max_split_toks: usize = @max(@min(max_m, @max(max_s * 4, 32)), 4);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const h_v: usize = @intCast(sh.h_v_local);
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const vdim: usize = @intCast(sh.v_dim_local);
    const h_q: usize = @intCast(sh.h_q_local);
    const h_kv: usize = @intCast(sh.h_kv_local);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    // Size scratch buffers for max(r, k_trained) so test-time expansion (e.g. 8 -> 16)
    // cannot overflow and reduction (e.g. 8 -> 4) keeps scratch-reuse assumptions intact.
    const top_k: usize = @intCast(mc.allocMoeTopk());
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(sh.max_inter_local);
    const sh_inter: usize = @intCast(sh.max_sh_inter_local);
    const vocab_local: usize = @intCast(sh.vocab_local);
    const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
    const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
    const max_pairs: usize = max_m * top_k;
    const max_ctas: usize = moeMaxCtas(@intCast(max_pairs), @intCast(n_exp), 16);
    const cta_group_elems: usize = if (max_pairs > 128) 128 else max_pairs;
    const cta_scratch_bytes: usize = @max(
        max_ctas * @sizeOf(abi.Hix2MoeCtaInfo),
        cta_group_elems * @sizeOf(abi.Hix2MoeUniqueGroup),
    );
    const qsa_score_stride = max_seq / i_comp + 1;
    const x_i8_max_cols = @max(H, @max(c_gdn, @max(h_q * 2 * D, @max(h_q * D, @max(inter, sh_inter)))));
    const is_ggml = mc.quant_format.isGgml();
    const is_fitq = mc.quant_format.isFitq();
    const is_fitq2 = is_fitq and mc.quant_version == 2;
    const x_sc_cols: usize = if (is_ggml) @max(@as(usize, 1), x_i8_max_cols / 32) else if (is_fitq2) @max(@as(usize, 1), (x_i8_max_cols + 127) / 128) else 1;
    const h_sc_cols: usize = if (is_ggml) @max(@as(usize, 1), H / 32) else if (is_fitq2) @max(@as(usize, 1), (H + 127) / 128) else 1;
    const sh_sc_cols: usize = if (is_ggml) @max(@as(usize, 1), @max(H, sh_inter) / 32) else if (is_fitq2) @max(@as(usize, 1), (@max(H, sh_inter) + 127) / 128) else 1;
    const num_ple = @max(@as(usize, 1), num_ple_layers_override orelse countPleLayers(mc));
    const max_mrope: usize = @min(max_seq, @as(usize, 65536));

    return .{
        max_m * 4,
        max_m * H * 2,
        max_m * H * 2, // vis_emb
        max_m * 4, // vis_dst_pos
        max_mrope * 3 * 4, // mrope_pos
        max_m * HCH * 2,
        max_m * HCH * 2,
        max_m * R_hc * 2,
        if (sh.hc_sharded or sh.hc_hybrid) max_m * @as(usize, sh.hc_r_shard) * 2 else 64, // hc_u_shard
        if (sh.hc_sharded or sh.hc_hybrid) max_m * @as(usize, sh.hc_h_shard) * 2 else 64, // hc_out_shard
        max_m * HC * 2,
        max_m * H * 2,
        max_m * H * 2,
        num_ple * pleEStrideBytes(max_m, ple_emb_dim),
        max_m * HCH * 2,
        max_m * H * 2,
        max_m * HCH * 2,
        max_m * HCH * 2,
        max_m * c_gdn * 2,
        max_m * vdim * 2,
        max_m * h_v * 2,
        max_m * h_v * 2,
        max_m * vdim * 2,
        max_m * vdim * 4, // gdn_y_raw
        64, // gdn_arrive_ctr
        max_m * h_q * 2 * D * 2,
        max_m * h_kv * D * 2,
        max_m * h_kv * D * 2,
        max_m * h_q * D * 2,
        max_m * h_q * D * 2,
        max_m * (i_h + 1) * i_d * 2,
        max_m * i_h * i_d * 2,
        qsaScoresScratchBytes(max_m, qsa_score_stride, qsa_ws_enabled),
        max_m * max_sel * 4,
        max_m * 4,
        max_m * h_q * D * 2,
        max_split_toks * h_q * qsa_max_splits * 2 * 4, // qsa_split_ml
        max_split_toks * h_q * qsa_max_splits * D * 4, // qsa_split_acc
        max_pairs * 4,
        max_pairs * 4,
        max_pairs * 4,
        cta_scratch_bytes,
        64,
        xI8ScratchBytes(max_m, max_pairs, H, c_gdn, h_q, D, inter, sh_inter),
        max_pairs * x_sc_cols * 4,
        max_m * @as(usize, hi2_v7_loader.paddedFwhtStride(@intCast(H))), // aux_x_i8_0
        max_m * @as(usize, hi2_v7_loader.paddedFwhtStride(@intCast(H))), // aux_x_i8_1
        max_m * h_sc_cols * 4, // aux_x_sc_0
        max_m * h_sc_cols * 4, // aux_x_sc_1
        max_m * @as(usize, hi2_v7_loader.paddedFwhtStride(@intCast(@max(H, sh_inter)))), // sh_x_i8
        max_m * sh_sc_cols * 4, // sh_x_sc
        max_pairs * 2 * inter * 2,
        max_pairs * H * 2,
        max_m * 2 * sh_inter * 2,
        max_m * H * 2,
        max_s * H * 2,
        max_s * vocab_local * 4 + (if (is_ggml) @as(usize, 256) else 0),
        @max(max_s * 4, 64),
        max_s * 64 * 4, // argmax_part_val
        max_s * 64 * 4, // argmax_part_idx
        max_s * 4, // argmax_tp_val
        max_s * 4, // argmax_tp_idx
        hi2_v5.V5_SPLITK_MAX_ELEMS * 4,
        hi2_v5.V5_SPLITK_MAX_ELEMS * 4,
        hi2_v5.V5_SPLITK_MAX_ELEMS * 4,
        16 * 1024 * 1024, // dense_sk_partial
        @max(top_k, 8) * 4,
        @max(top_k, 8) * 4,
        if (is_ggml or is_fitq2) max_pairs * x_sc_cols * 4 else if (is_fitq) max_pairs * 4 else 64, // x_sum
        if (is_ggml or is_fitq2) max_m * h_sc_cols * 4 else if (is_fitq) max_m * 4 else 64, // aux_x_sum_0
        if (is_ggml or is_fitq2) max_m * h_sc_cols * 4 else if (is_fitq) max_m * 4 else 64, // aux_x_sum_1
        if (is_ggml or is_fitq2) max_m * sh_sc_cols * 4 else if (is_fitq) max_m * 4 else 64, // sh_x_sum
        fitq2_unrot_ctr_bytes, // fitq2_unrot_ctr
    };
}

pub fn computeScratchSizesTp(
    mc: *const model_config.ModelConfig,
    max_seq: usize,
    max_m: usize,
    max_active_seqs: usize,
    tp_world: u32,
    qsa_ws_enabled: bool,
) [70 + v5_splitk_slots]usize {
    return computeScratchSizesTpForPle(mc, max_seq, max_m, max_active_seqs, tp_world, qsa_ws_enabled, null);
}

pub fn computeScratchVramBytesTpForPle(
    mc: *const model_config.ModelConfig,
    max_seq: usize,
    max_m: usize,
    max_active_seqs: usize,
    tp_world: u32,
    qsa_ws_enabled: bool,
    num_ple_layers_override: ?usize,
) usize {
    const scratch_sizes = computeScratchSizesTpForPle(mc, max_seq, max_m, max_active_seqs, tp_world, qsa_ws_enabled, num_ple_layers_override);
    var scratch_bytes: usize = 64 * 1024;
    for (scratch_sizes) |sz| scratch_bytes += std.mem.alignForward(usize, @max(sz, 64), 256) + 256;
    return scratch_bytes;
}

pub fn computeScratchVramBytesTp(
    mc: *const model_config.ModelConfig,
    max_seq: usize,
    max_m: usize,
    max_active_seqs: usize,
    tp_world: u32,
    qsa_ws_enabled: bool,
) usize {
    return computeScratchVramBytesTpForPle(mc, max_seq, max_m, max_active_seqs, tp_world, qsa_ws_enabled, null);
}

pub const Qwen4VramEstimate = struct {
    weights_bytes: u64,
    per_slot_bytes: u64,
    scratch_bytes: u64,
    snapshot_slot_bytes: u64 = 0,
};

pub const Qwen4SeqSlot = struct {
    slot_idx: usize = 0,
    in_use: bool = false,
    is_spotlight: bool = false,
    pending_cancel: bool = false,
    req_id: u64 = 0,
    arrival_seq: u64 = 0,
    enqueued_ns: u64 = 0,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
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

    ple_conv_state: []arena_mod.VramSlice,
    gdn_conv_state: []arena_mod.VramSlice,
    gdn_rec_state: []arena_mod.VramSlice,
    qsa_idx_k_ring: []arena_mod.VramSlice,
    qsa_idx_k_comp: []arena_mod.VramSlice,
    qsa_rkv_side_slot: []arena_mod.VramSlice = &.{},

    pub fn freeVisionHostState(self: *Qwen4SeqSlot, allocator: std.mem.Allocator) void {
        if (self.mrope_pos.len > 0) allocator.free(self.mrope_pos);
        if (self.vis_emb.len > 0) allocator.free(self.vis_emb);
        if (self.vis_dst_pos.len > 0) allocator.free(self.vis_dst_pos);
        self.mrope_pos = &.{};
        self.vis_emb = &.{};
        self.vis_dst_pos = &.{};
        self.rope_delta = 0;
    }
};

pub const Qwen4Scratch = struct {
    tok_ids: arena_mod.VramSlice,
    x: arena_mod.VramSlice,
    vis_emb: arena_mod.VramSlice,
    vis_dst_pos: arena_mod.VramSlice,
    mrope_pos: arena_mod.VramSlice,
    s: arena_mod.VramSlice,
    s_hat: arena_mod.VramSlice,
    hc_u: arena_mod.VramSlice,
    hc_u_shard: arena_mod.VramSlice,
    hc_out_shard: arena_mod.VramSlice,
    hc_inj: arena_mod.VramSlice,
    blk_in: arena_mod.VramSlice,
    sub_out: arena_mod.VramSlice,

    ple_e: arena_mod.VramSlice,
    ple_key: arena_mod.VramSlice,
    ple_val: arena_mod.VramSlice,
    ple_gated: arena_mod.VramSlice,
    ple_conv_in: arena_mod.VramSlice,

    gdn_qkv: arena_mod.VramSlice,
    gdn_z: arena_mod.VramSlice,
    gdn_a: arena_mod.VramSlice,
    gdn_b: arena_mod.VramSlice,
    gdn_out: arena_mod.VramSlice,
    gdn_y_raw: arena_mod.VramSlice,
    gdn_arrive_ctr: arena_mod.VramSlice,
    fitq2_unrot_ctr: arena_mod.VramSlice,

    qsa_q_gate: arena_mod.VramSlice,
    qsa_k: arena_mod.VramSlice,
    qsa_v: arena_mod.VramSlice,
    qsa_q: arena_mod.VramSlice,
    qsa_gate: arena_mod.VramSlice,
    qsa_idx_qk: arena_mod.VramSlice,
    qsa_idx_q: arena_mod.VramSlice,
    qsa_scores: arena_mod.VramSlice,
    qsa_sel_blocks: arena_mod.VramSlice,
    qsa_sel_counts: arena_mod.VramSlice,
    qsa_attn_out: arena_mod.VramSlice,
    qsa_split_ml: arena_mod.VramSlice,
    qsa_split_acc: arena_mod.VramSlice,

    rids: arena_mod.VramSlice,
    rwts: arena_mod.VramSlice,
    srt: arena_mod.VramSlice,
    cta: arena_mod.VramSlice,
    ncta: arena_mod.VramSlice,
    x_i8: arena_mod.VramSlice,
    x_sc: arena_mod.VramSlice,
    x_sum: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    aux_x_i8_0: arena_mod.VramSlice,
    aux_x_i8_1: arena_mod.VramSlice,
    aux_x_sc_0: arena_mod.VramSlice,
    aux_x_sc_1: arena_mod.VramSlice,
    aux_x_sum_0: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    aux_x_sum_1: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    sh_x_i8: arena_mod.VramSlice,
    sh_x_sc: arena_mod.VramSlice,
    sh_x_sum: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    gu: arena_mod.VramSlice,
    r_out: arena_mod.VramSlice,
    sh_gu: arena_mod.VramSlice,
    sh_out: arena_mod.VramSlice,
    final_h: arena_mod.VramSlice,
    logits: arena_mod.VramSlice,
    out_tok: arena_mod.VramSlice,
    argmax_part_val: arena_mod.VramSlice,
    argmax_part_idx: arena_mod.VramSlice,
    argmax_tp_val: arena_mod.VramSlice,
    argmax_tp_idx: arena_mod.VramSlice,
    v5_splitk_partials: [v5_splitk_slots]arena_mod.VramSlice,
    dense_sk_partial: arena_mod.VramSlice,
    pred_rids: arena_mod.VramSlice,
    pred_rwts: arena_mod.VramSlice,
};

pub const Qwen4SpotlightCapture = struct {
    ctx_start: u32,
    ctx_len: u32,
    query_start: u32,
    query_end: u32,
    inv_q_total: f32,
    per_head: bool,
    rank_lse_va: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    rank_out_va: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    head_w_vas: []const u64,
    head_inv_temp_vas: []const u64 = &.{},
    sub_active: []const bool,
    num_qsa_layers: usize,
    target_slot_idx: ?usize = null,
};

pub const BatchSeqItem = struct {
    sl: *const Qwen4SeqSlot,
    tokens: []const u32,
    pos_start: u32,
    do_sample: bool,
    is_decode: bool = false,
    sampling: api.SamplingParams = .{},
};

pub const PleSeqSlice = struct {
    history_ptr: [*]const u32,
    history_len: usize,
    pos_start: u32,
    tok_off: u32,
    len: u32,
};

pub const StepCandidate = struct {
    slot_idx: usize,
    req_id: u64,
    pos_start: u32,
    len: u32,
    is_decode: bool,
    is_last: bool,
    do_sample: bool,
    sampling: api.SamplingParams,
};

pub const SharedStage = enum {
    fwht_in,
    gate_up_mm,
    gate_up_mm_main,
    gate_up_unrot,
    fwht_down,
    down_mm,
    down_unrot,
    done,
};

pub fn writeHostBuf(device: hal.DeviceHAL, buf: hal.GpuBuf, bytes: []const u8) !void {
    if (bytes.len == 0) return;
    if (buf.host_ptr) |hp| {
        @memcpy(hp[0..bytes.len], bytes);
    } else {
        try device.copyH2D(buf, 0, bytes);
    }
}

pub fn readHostBufAt(device: hal.DeviceHAL, dst: []u8, buf: hal.GpuBuf, offset: usize) !void {
    if (dst.len == 0) return;
    if (buf.host_ptr) |hp| {
        @memcpy(dst, hp[offset .. offset + dst.len]);
    } else {
        try device.copyD2H(dst, buf, offset);
    }
}

pub fn readHostBuf(device: hal.DeviceHAL, dst: []u8, buf: hal.GpuBuf) !void {
    return readHostBufAt(device, dst, buf, 0);
}

pub const dedupU32Into = @import("../../mem/expert_pager.zig").dedupU32Into;

test "computeWeightVramBytesTp reserves per-expert metadata for TP MoE shards" {
    var w2_name = "L0.moe.w2.hi2v5blob".*;
    var w13_name = "L0.moe.w13.hi2v5blob".*;
    const entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &w2_name, .dtype = .u8, .ndim = 1, .shape = @splat(0), .data_offset = 0, .byte_len = 8 * 1024 * 1024 },
        .{ .name = &w13_name, .dtype = .u8, .ndim = 1, .shape = @splat(0), .data_offset = 0, .byte_len = 16 * 1024 * 1024 },
    };
    const tp2 = computeWeightVramBytesTp(&entries, 256, false, 2, true);
    const naive_tp2 = 64 * 1024 + (4 * 1024 * 1024 + 65536 + 256 + 256 * @sizeOf(abi.Hix2Hi2V5Desc) + 256) +
        (8 * 1024 * 1024 + 65536 + 256 + 256 * @sizeOf(abi.Hix2Hi2V5Desc) + 256);
    try std.testing.expect(tp2 > naive_tp2);
    try std.testing.expect(tp2 >= naive_tp2 + 256 * (16384 + 2048));

    var w2_v6 = "L0.moe.w2.hi2v6blob".*;
    var w13_v6 = "L0.moe.w13.hi2v6blob".*;
    const entries_v6 = [_]hix2pack.Hix2PackEntry{
        .{ .name = &w2_v6, .dtype = .u8, .ndim = 1, .shape = @splat(0), .data_offset = 0, .byte_len = 8 * 1024 * 1024 },
        .{ .name = &w13_v6, .dtype = .u8, .ndim = 1, .shape = @splat(0), .data_offset = 0, .byte_len = 16 * 1024 * 1024 },
    };
    const tp2_v6 = computeWeightVramBytesTp(&entries_v6, 256, false, 2, true);
    const naive_tp2_v6 = 64 * 1024 + (4 * 1024 * 1024 + 65536 + 256 + 256 * @sizeOf(abi.Hix2Hi2V6Desc) + 256) +
        (8 * 1024 * 1024 + 65536 + 256 + 256 * @sizeOf(abi.Hix2Hi2V6Desc) + 256);
    try std.testing.expect(tp2_v6 >= naive_tp2_v6 + 256 * (16384 + 2048));
    try std.testing.expect(isEntryShardedForTp(&w2_v6, false));
    try std.testing.expect(isEntryShardedForTp("lm_head.hi2v6blob", false));
    try std.testing.expect(isEntryShardedForTp("lm_head.vocab_v6blob", false));

    var vh_name = "lm_head.vocab_v6blob".*;
    const vh_entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &vh_name, .dtype = .u8, .ndim = 1, .shape = @splat(0), .data_offset = 0, .byte_len = 300 * 1024 * 1024 },
    };
    const vh_tp4 = computeWeightVramBytesTp(&vh_entries, 256, false, 4, false);
    try std.testing.expect(vh_tp4 >= 300 * 1024 * 1024);
    try std.testing.expect(isEntryShardedForTp("final_hc.down", false));
    try std.testing.expect(isEntryShardedForTp("L0.attn_hc.up", false));
    try std.testing.expect(isEntryShardedForTp("L47.mlp_hc.down", false));
    try std.testing.expect(!isEntryShardedForTp("L0.attn_hc.norm", false));
    try std.testing.expect(!isEntryShardedForTp("L0.attn_hc.inj", false));

    var hc_dn_name = "L0.attn_hc.down".*;
    var hc_up_name = "L0.attn_hc.up".*;
    const hc_entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &hc_dn_name, .dtype = .f16, .ndim = 2, .shape = .{ 320, 10240, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 320 * 10240 * 2 },
        .{ .name = &hc_up_name, .dtype = .f16, .ndim = 2, .shape = .{ 10240, 320, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 10240 * 320 * 2 },
    };
    const hc_tp1 = computeWeightVramBytesTp(&hc_entries, 512, false, 1, false);
    const hc_tp4 = computeWeightVramBytesTp(&hc_entries, 512, false, 4, false);
    try std.testing.expect(hc_tp4 < hc_tp1 / 3);
    const hc_tp4_noshard = computeWeightVramBytesTpEx(&hc_entries, 512, false, 4, false, false);
    try std.testing.expectEqual(hc_tp1, hc_tp4_noshard);
    try std.testing.expect(hc_tp4_noshard > hc_tp4 + (hc_entries[0].byte_len + hc_entries[1].byte_len) / 2);
}

test "Qwen4ShardingPlan enforces 256-element K-block alignment for GGML TP>1" {
    var mc_bad = model_config.ModelConfig{
        .quant_format = .ggml,
        .linear_num_key_heads = 16,
        .linear_key_head_dim = 128,
        .linear_num_value_heads = 32,
        .linear_value_head_dim = 128,
        .num_attention_heads = 16,
        .num_key_value_heads = 4,
        .head_dim = 256,
        .intermediate_size = 768,
        .shared_expert_intermediate_size = 1024,
        .vocab_size = 248320,
    };
    try std.testing.expectError(error.InvalidTpWorld, Qwen4ShardingPlan.init(&mc_bad, 4, 0));

    var mc_ok = mc_bad;
    mc_ok.intermediate_size = 1024;
    const plan = try Qwen4ShardingPlan.init(&mc_ok, 4, 3);
    try std.testing.expectEqual(@as(u32, 256), plan.inter_k_align);
    try std.testing.expectEqual(@as(u32, 256), plan.inter_local);
    try std.testing.expectEqual(@as(u32, 768), plan.moe_w2_k_lo);
    try std.testing.expectEqual(@as(u32, 256), plan.sh_inter_local);
}

test "computeEmbedVramBytes matches embed contribution in computeWeightVramBytesTpEx" {
    var emb_i8_name = "embed.row_i8".*;
    var emb_sc_name = "embed.row_scale".*;
    var norm_name = "final_hc.norm".*;
    const entries_with_emb = [_]hix2pack.Hix2PackEntry{
        .{ .name = &emb_i8_name, .dtype = .i8, .ndim = 2, .shape = .{ 248320, 2048, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 248320 * 2048 },
        .{ .name = &emb_sc_name, .dtype = .f16, .ndim = 1, .shape = .{ 248320, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 248320 * 2 },
        .{ .name = &norm_name, .dtype = .f16, .ndim = 1, .shape = .{ 2048, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 2048 * 2 },
    };
    const entries_no_emb = [_]hix2pack.Hix2PackEntry{entries_with_emb[2]};
    const emb_b = computeEmbedVramBytes(&entries_with_emb);
    const full_b = computeWeightVramBytesTpEx(&entries_with_emb, 256, false, 4, true, false);
    const no_emb_b = computeWeightVramBytesTpEx(&entries_no_emb, 256, false, 4, true, false);
    try std.testing.expect(emb_b > 480 * 1024 * 1024);
    try std.testing.expectEqual(no_emb_b + emb_b, full_b);
}

test "entryBelongsToStage and computeWeightVramBytesTpExStage partition PP=3 cleanly" {
    const t = std.testing;
    const plan = try pp_plan.planStages(40, 1, 3, 3, .{}, null);
    const s0 = plan.stages[0];
    const s1 = plan.stages[1];
    const s2 = plan.stages[2];

    try t.expect(entryBelongsToStage("embed.row_i8", s0));
    try t.expect(!entryBelongsToStage("embed.row_i8", s1));
    try t.expect(!entryBelongsToStage("embed.row_i8", s2));

    try t.expect(entryBelongsToStage("L0.attn_hc.norm", s0));
    try t.expect(entryBelongsToStage("L13.moe.gate", s0));
    try t.expect(!entryBelongsToStage("L14.attn_hc.norm", s0));
    try t.expect(entryBelongsToStage("L14.attn_hc.norm", s1));
    try t.expect(entryBelongsToStage("L26.moe.gate", s1));
    try t.expect(!entryBelongsToStage("L27.attn_hc.norm", s1));
    try t.expect(entryBelongsToStage("L27.attn_hc.norm", s2));
    try t.expect(entryBelongsToStage("L39.moe.gate", s2));

    try t.expect(!entryBelongsToStage("final_hc.norm", s0));
    try t.expect(!entryBelongsToStage("lm_head.hi2v6blob", s1));
    try t.expect(entryBelongsToStage("final_hc.norm", s2));
    try t.expect(entryBelongsToStage("lm_head.hi2v6blob", s2));

    var n_emb = "embed.row_i8".*;
    var n_l0 = "L0.attn_hc.norm".*;
    var n_l14 = "L14.attn_hc.norm".*;
    var n_l27 = "L27.attn_hc.norm".*;
    var n_head = "lm_head.hi2v6blob".*;
    const entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &n_emb, .dtype = .i8, .ndim = 2, .shape = .{ 1024, 2048, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 2 * 1024 * 1024 },
        .{ .name = &n_l0, .dtype = .f16, .ndim = 1, .shape = .{ 2048, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 1024 * 1024 },
        .{ .name = &n_l14, .dtype = .f16, .ndim = 1, .shape = .{ 2048, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 1024 * 1024 },
        .{ .name = &n_l27, .dtype = .f16, .ndim = 1, .shape = .{ 2048, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 1024 * 1024 },
        .{ .name = &n_head, .dtype = .u8, .ndim = 1, .shape = .{ 3 * 1024 * 1024, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 3 * 1024 * 1024 },
    };
    const overhead: usize = 64 * 1024;
    const full = computeWeightVramBytesTpEx(&entries, 256, false, 1, false, false);
    const b0 = computeWeightVramBytesTpExStage(&entries, 256, false, 1, false, false, s0);
    const b1 = computeWeightVramBytesTpExStage(&entries, 256, false, 1, false, false, s1);
    const b2 = computeWeightVramBytesTpExStage(&entries, 256, false, 1, false, false, s2);
    try t.expectEqual(full - overhead, (b0 - overhead) + (b1 - overhead) + (b2 - overhead));
    try t.expect(b0 < full and b1 < full and b2 < full);
}

test "isEntryShardedForTpEx and computeWeightVramBytesTpExStage shard hi2v7 experts" {
    const t = std.testing;
    try t.expect(isEntryShardedForTpEx("L0.moe.e0.w13.hi2v7blob", false, false));
    try t.expect(isEntryShardedForTpEx("L0.moe.e7.w2.hi2v7blob", false, false));
    try t.expect(!isEntryShardedForTpEx("L0.moe.e0.w13.hi2v7_scale_mult", false, false));

    var n_w13 = "L0.moe.e0.w13.hi2v7blob".*;
    var n_w2 = "L0.moe.e0.w2.hi2v7blob".*;
    const sz: u64 = 1024 * 1024;
    const entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &n_w13, .dtype = .u8, .ndim = 1, .shape = .{ sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = sz },
        .{ .name = &n_w2, .dtype = .u8, .ndim = 1, .shape = .{ sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = sz },
    };
    const b_tp1 = computeWeightVramBytesTpExStageWithMoeBudget(&entries, 256, false, 1, false, false, null, null);
    const b_tp2 = computeWeightVramBytesTpExStageWithMoeBudget(&entries, 256, false, 2, false, false, null, .{ .inter_size = 512, .k_align = 64, .moe_ep = false });
    const b_tp4 = computeWeightVramBytesTpExStageWithMoeBudget(&entries, 256, false, 4, false, false, null, .{ .inter_size = 512, .k_align = 64, .moe_ep = false });
    // Must shard by tp_world without charging the generic 128 KiB dense-proj overhead per expert.
    try t.expect(b_tp2 < b_tp1 - 900 * 1024);
    try t.expect(b_tp4 < b_tp2 - 450 * 1024);
    try t.expect(b_tp4 < 650 * 1024);

    // Uneven aligned TP=3 without EP (inter=640, align=64 -> max shard = 256/640 = 40%, not 33.3%).
    var n_e1_w13 = "L0.moe.e1.w13.hi2v7blob".*;
    var n_e1_w2 = "L0.moe.e1.w2.hi2v7blob".*;
    var n_e2_w13 = "L0.moe.e2.w13.hi2v7blob".*;
    var n_e2_w2 = "L0.moe.e2.w2.hi2v7blob".*;
    const ep3_entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &n_w13, .dtype = .u8, .ndim = 1, .shape = .{ sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = sz },
        .{ .name = &n_w2, .dtype = .u8, .ndim = 1, .shape = .{ sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = sz },
        .{ .name = &n_e1_w13, .dtype = .u8, .ndim = 1, .shape = .{ sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = sz },
        .{ .name = &n_e1_w2, .dtype = .u8, .ndim = 1, .shape = .{ sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = sz },
        .{ .name = &n_e2_w13, .dtype = .u8, .ndim = 1, .shape = .{ sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = sz },
        .{ .name = &n_e2_w2, .dtype = .u8, .ndim = 1, .shape = .{ sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = sz },
    };
    const b_tp3_uneven = computeWeightVramBytesTpExStageWithMoeBudget(&ep3_entries, 256, false, 3, false, false, null, .{ .inter_size = 640, .k_align = 64, .moe_ep = false });
    const b_tp3_ep = computeWeightVramBytesTpExStageWithMoeBudget(&ep3_entries, 256, false, 3, false, false, null, .{ .inter_size = 640, .k_align = 64, .moe_ep = true });
    const min_uneven_payload = 6 * ((@as(usize, sz) * 256 + 639) / 640);
    try t.expect(b_tp3_uneven >= min_uneven_payload);
    try t.expect(b_tp3_uneven > b_tp3_ep + 300 * 1024);

    // Variable-size EP blobs and sidecars: under TP=2 EP, rank 0 holds e=0 (2 MiB blob + 512 KiB sidecar)
    // while rank 1 holds e=1 (256 KiB blob + 64 KiB sidecar). Sidecars must be bucketed by eid % w
    // under EP (not replicated across all ranks) and cover the max-rank aggregate.
    const big_sz: u64 = 2 * 1024 * 1024;
    const small_sz: u64 = 256 * 1024;
    const big_sc: u64 = 512 * 1024;
    const small_sc: u64 = 64 * 1024;
    var n_e0_sc = "L0.moe.e0.w13.hi2v7_scale_mult".*;
    var n_e1_sc = "L0.moe.e1.w13.hi2v7_scale_mult".*;
    const var_ep_entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &n_w13, .dtype = .u8, .ndim = 1, .shape = .{ big_sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = big_sz },
        .{ .name = &n_e1_w13, .dtype = .u8, .ndim = 1, .shape = .{ small_sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = small_sz },
    };
    const var_ep_with_sc = [_]hix2pack.Hix2PackEntry{
        .{ .name = &n_w13, .dtype = .u8, .ndim = 1, .shape = .{ big_sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = big_sz },
        .{ .name = &n_e0_sc, .dtype = .f32, .ndim = 1, .shape = .{ big_sc / 4, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = big_sc },
        .{ .name = &n_e1_w13, .dtype = .u8, .ndim = 1, .shape = .{ small_sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = small_sz },
        .{ .name = &n_e1_sc, .dtype = .f32, .ndim = 1, .shape = .{ small_sc / 4, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = small_sc },
    };
    const b_var_ep = computeWeightVramBytesTpExStageWithMoeBudget(&var_ep_entries, 256, false, 2, false, false, null, .{ .inter_size = 512, .k_align = 64, .moe_ep = true });
    const b_var_ep_sc = computeWeightVramBytesTpExStageWithMoeBudget(&var_ep_with_sc, 256, false, 2, false, false, null, .{ .inter_size = 512, .k_align = 64, .moe_ep = true });
    try t.expect(b_var_ep >= big_sz + 64 * 1024);
    try t.expectEqual(b_var_ep + big_sc + 256, b_var_ep_sc);

    // w2.hi2v7_scale_mult also reserves the derived OUTER_SVH post_unrot_scale buffer (rows * sizeof(f32)).
    var n_e0_w2_sc = "L0.moe.e0.w2.hi2v7_scale_mult".*;
    const big_w2_sc: u64 = 8192 * @sizeOf(f32); // 32 KiB (hidden_size > 4096)
    const var_ep_with_w2_sc = [_]hix2pack.Hix2PackEntry{
        .{ .name = &n_w13, .dtype = .u8, .ndim = 1, .shape = .{ big_sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = big_sz },
        .{ .name = &n_e0_w2_sc, .dtype = .f32, .ndim = 1, .shape = .{ big_w2_sc / 4, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = big_w2_sc },
        .{ .name = &n_e1_w13, .dtype = .u8, .ndim = 1, .shape = .{ small_sz, 0, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = small_sz },
    };
    const b_var_ep_w2_sc = computeWeightVramBytesTpExStageWithMoeBudget(&var_ep_with_w2_sc, 256, false, 2, false, false, null, .{ .inter_size = 512, .k_align = 64, .moe_ep = true });
    try t.expectEqual(b_var_ep + 2 * (big_w2_sc + 256), b_var_ep_w2_sc);

    // Null budget stays conservative (full raw_len) to prevent accidental OOM in legacy callers.
    const b_tp3_null = computeWeightVramBytesTpExStage(&entries, 256, false, 3, false, false, null);
    try t.expect(b_tp3_null >= 2 * sz);
}

test "computeScratchSizesTp sizes MoE buffers for max(r, k_trained)" {
    var mc_base = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .quant_format = .hi2_v6_1,
        .hidden_size = 2048,
        .intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .hc_count = 4,
        .hc_lowrank = 256,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .linear_num_key_heads = 16,
        .linear_key_head_dim = 128,
        .linear_num_value_heads = 32,
        .linear_value_head_dim = 128,
    };
    const base_sz = computeScratchSizesTp(&mc_base, 8192, 64, 4, 1, false);

    // Reduction (8 -> 4): keeps k_trained=8 allocation floor.
    var mc_red = mc_base;
    mc_red.moe_topk_override = 4;
    const red_sz = computeScratchSizesTp(&mc_red, 8192, 64, 4, 1, false);
    try std.testing.expectEqualSlices(usize, &base_sz, &red_sz);

    // Expansion (8 -> 16): scales rids/rwts/gu/r_out/x_i8/x_sc for 16 active experts.
    var mc_exp = mc_base;
    mc_exp.moe_topk_override = 16;
    const exp_sz = computeScratchSizesTp(&mc_exp, 8192, 64, 4, 1, false);
    const exp_total = computeScratchVramBytesTp(&mc_exp, 8192, 64, 4, 1, false);
    const base_total = computeScratchVramBytesTp(&mc_base, 8192, 64, 4, 1, false);
    try std.testing.expect(exp_total > base_total);
    const rids_idx = comptime std.meta.fieldIndex(Qwen4Scratch, "rids").?;
    const rwts_idx = comptime std.meta.fieldIndex(Qwen4Scratch, "rwts").?;
    try std.testing.expectEqual(@as(usize, 64 * 16 * 4), exp_sz[rids_idx]); // rids
    try std.testing.expectEqual(@as(usize, 64 * 16 * 4), exp_sz[rwts_idx]); // rwts
}

test "qsaScoresScratchBytes preserves full capacity when qsa_ws is enabled" {
    const stride: usize = 2048; // multiple of 64 -> 256-byte aligned rows
    try std.testing.expectEqual(@as(usize, qsa_u16_score_tile_rows * (stride + 72) * 2), qsaScoresScratchBytes(2048, stride, false));
    try std.testing.expectEqual(@as(usize, 2048 * stride * 4), qsaScoresScratchBytes(2048, stride, true));
    try std.testing.expectEqual(@as(usize, 64 * stride * 4), qsaScoresScratchBytes(64, stride, false));
    try std.testing.expectEqual(@as(usize, 64 * stride * 4), qsaScoresScratchBytes(64, stride, true));

    const mc = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .quant_format = .hi2_v6_1,
        .hidden_size = 2048,
        .intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .hc_count = 4,
        .hc_lowrank = 256,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .linear_num_key_heads = 16,
        .linear_key_head_dim = 128,
        .linear_num_value_heads = 32,
        .linear_value_head_dim = 128,
    };
    const max_seq: usize = 8192;
    const max_m: usize = 2048;
    const score_stride: usize = max_seq / 4 + 1;
    const tiled_sz = computeScratchSizesTp(&mc, max_seq, max_m, 4, 1, false);
    const full_sz = computeScratchSizesTp(&mc, max_seq, max_m, 4, 1, true);
    const qsa_scores_idx: usize = 32;
    try std.testing.expectEqual(qsaScoresScratchBytes(max_m, score_stride, false), tiled_sz[qsa_scores_idx]);
    try std.testing.expectEqual(qsaScoresScratchBytes(max_m, score_stride, true), full_sz[qsa_scores_idx]);

    const tiled_total = computeScratchVramBytesTp(&mc, max_seq, max_m, 4, 1, false);
    const full_total = computeScratchVramBytesTp(&mc, max_seq, max_m, 4, 1, true);
    const expected_diff = std.mem.alignForward(usize, full_sz[qsa_scores_idx], 256) -
        std.mem.alignForward(usize, tiled_sz[qsa_scores_idx], 256);
    try std.testing.expectEqual(expected_diff, full_total - tiled_total);
    // Exact unaligned row delta when qsa_score_stride is 64-element aligned (max_seq = 8188 -> stride = 2048).
    const aligned_seq: usize = 8188;
    const aligned_diff = computeScratchVramBytesTp(&mc, aligned_seq, max_m, 4, 1, true) -
        computeScratchVramBytesTp(&mc, aligned_seq, max_m, 4, 1, false);
    const aligned_expected = std.mem.alignForward(usize, qsaScoresScratchBytes(max_m, stride, true), 256) -
        std.mem.alignForward(usize, qsaScoresScratchBytes(max_m, stride, false), 256);
    try std.testing.expectEqual(aligned_expected, aligned_diff);
}

test "computeScratchSizesTpForPle sizes ple_e from stage-local PLE layer count" {
    const mc = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .quant_format = .hi2_v6_1,
        .num_hidden_layers = 8,
        .ple_layer_id = 2,
        .ple_embed_dim = 2048,
        .hidden_size = 2048,
        .intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .hc_count = 4,
        .hc_lowrank = 256,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .linear_num_key_heads = 16,
        .linear_key_head_dim = 128,
        .linear_num_value_heads = 32,
        .linear_value_head_dim = 128,
    };
    const full_ple = countPleLayers(&mc);
    try std.testing.expectEqual(@as(usize, 1), full_ple);

    const full_sz = computeScratchSizesTp(&mc, 8192, 64, 4, 1, false);
    const ovr3_sz = computeScratchSizesTpForPle(&mc, 8192, 64, 4, 1, false, 3);
    const zero_sz = computeScratchSizesTpForPle(&mc, 8192, 64, 4, 1, false, 0);
    const ple_emb_dim: usize = @max(@as(usize, @intCast(mc.hidden_size)), @as(usize, @intCast(mc.ple_embed_dim)));
    const stride = pleEStrideBytes(64, ple_emb_dim);

    try std.testing.expectEqual(stride, full_sz[13]);
    try std.testing.expectEqual(3 * stride, ovr3_sz[13]);
    try std.testing.expectEqual(stride, zero_sz[13]);
    try std.testing.expectEqual(
        2 * stride,
        computeScratchVramBytesTpForPle(&mc, 8192, 64, 4, 1, false, 3) -
            computeScratchVramBytesTp(&mc, 8192, 64, 4, 1, false),
    );
}

test "verifyBucketLen uses <= 4 buckets and keeps Qwen4GraphKey bounded" {
    try std.testing.expectEqual(@as(usize, 1), verifyBucketLen(0));
    try std.testing.expectEqual(@as(usize, 1), verifyBucketLen(1));
    try std.testing.expectEqual(@as(usize, 4), verifyBucketLen(2));
    try std.testing.expectEqual(@as(usize, 4), verifyBucketLen(3));
    try std.testing.expectEqual(@as(usize, 4), verifyBucketLen(4));
    try std.testing.expectEqual(@as(usize, 5), verifyBucketLen(5));
    try std.testing.expectEqual(@as(usize, 8), verifyBucketLen(6));
    try std.testing.expectEqual(@as(usize, 8), verifyBucketLen(7));
    try std.testing.expectEqual(@as(usize, 8), verifyBucketLen(8));

    // Across arbitrary per-slot k_i in 0..4 (ver_n in 1..5) on a fixed c=4 cohort,
    // padding every slot to verifyBucketLen(max_ver_n) produces at most 3 distinct keys (<= 4).
    var unique_keys: [8]Qwen4GraphKey = undefined;
    var n_unique: usize = 0;
    for ([_]usize{ 1, 2, 3, 4, 5 }) |ver_a| {
        for ([_]usize{ 1, 2, 3, 4, 5 }) |ver_b| {
            const max_ver = @max(ver_a, ver_b);
            const bucket: u8 = @intCast(verifyBucketLen(max_ver));
            var k = Qwen4GraphKey{
                .n_seqs = 4,
                .m_tokens = @as(u16, bucket) * 4,
                .is_verify = 1,
                .verify_num_banks = if (bucket > 1) bucket else 0,
            };
            for (0..4) |bi| {
                k.slots[bi] = @intCast(bi);
                k.tok_lens[bi] = bucket;
                k.split_cnts[bi] = 1;
            }
            var seen = false;
            for (unique_keys[0..n_unique]) |prev| {
                if (std.meta.eql(prev, k)) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                unique_keys[n_unique] = k;
                n_unique += 1;
            }
        }
    }
    try std.testing.expect(n_unique <= 4);
}

test {
    _ = dense_gemm;
}

test "FitqCodeKernels.selectGroupedKernel keeps FITQ1 on resolved grouped kernels" {
    const k_g = hal.KernelDesc{ .module_idx = 0, .symbol_ptr = 0x101, .kernarg_size = 64, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null };
    const k_sk = hal.KernelDesc{ .module_idx = 0, .symbol_ptr = 0x102, .kernarg_size = 64, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null };
    const k_g_m4 = hal.KernelDesc{ .module_idx = 0, .symbol_ptr = 0x201, .kernarg_size = 64, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null };
    const k_sk_m4 = hal.KernelDesc{ .module_idx = 0, .symbol_ptr = 0x202, .kernarg_size = 64, .group_segment_size = 0, .private_segment_size = 0, .hidden_offset = null };

    const fitq1 = FitqCodeKernels{
        .gemv_a8_grouped = k_g,
        .gemv_a8_cta_sk4_grouped = k_sk,
    };
    try std.testing.expectEqual(@as(u64, 0x101), fitq1.selectGroupedKernel(false, false, 1).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x102), fitq1.selectGroupedKernel(false, true, 4).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x102), fitq1.selectGroupedKernel(true, true, 4).symbol_ptr);

    const fitq2 = FitqCodeKernels{
        .gemv_a8_grouped = k_g,
        .gemv_a8_cta_sk4_grouped = k_sk,
        .gemv_a8_grouped_m4 = k_g_m4,
        .gemv_a8_cta_sk4_grouped_m4 = k_sk_m4,
        .has_m4_m8 = true,
    };
    try std.testing.expectEqual(@as(u64, 0x102), fitq2.selectGroupedKernel(false, true, 4).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x201), fitq2.selectGroupedKernel(true, false, 4).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x202), fitq2.selectGroupedKernel(true, true, 4).symbol_ptr);
    try std.testing.expectEqual(@as(u64, 0x101), fitq2.selectGroupedKernel(true, false, 5).symbol_ptr);
}

test "Qwen4 Metal 4 kernel loader initializes qwen4_ops, common_ops, dense_gemm, hi2_v6, and hi2_v7" {
    const FakeCtx = struct {
        loaded_count: usize = 0,
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return hal.METAL_GFX_TARGET;
        }
        fn loadHsaco(ctx: *anyopaque, _: u32, bytes: []const u8) hal.Error!hal.ModuleHandle {
            if (bytes.len == 0) return error.InvalidElf;
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx = self.loaded_count;
            self.loaded_count += 1;
            return .{ .dev_idx = 0, .idx = idx };
        }
        fn getKernel(_: *anyopaque, mod: hal.ModuleHandle, name: [:0]const u8) hal.Error!hal.KernelDesc {
            return .{
                .module_idx = mod.idx,
                .symbol_ptr = @intFromPtr(name.ptr),
                .kernarg_size = 64,
                .group_segment_size = 0,
                .private_segment_size = 0,
                .hidden_offset = null,
            };
        }
    };
    const vt = hal.DeviceHAL.VTable{
        .initDevices = undefined,
        .deinit = undefined,
        .allocMem = undefined,
        .importDmabuf = undefined,
        .freeMem = undefined,
        .enablePeerAccess = undefined,
        .loadHsaco = FakeCtx.loadHsaco,
        .getKernel = FakeCtx.getKernel,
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
        .gfxTarget = FakeCtx.gfxTarget,
        .beginGraphCapture = undefined,
        .endGraphCapture = undefined,
        .replayGraph = undefined,
    };
    var fake = FakeCtx{};
    const dev = hal.DeviceHAL{
        .ctx = @ptrCast(&fake),
        .vtable = &vt,
    };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const stubs = [_][]const u8{
        "qwen4_ops.metallib",
        "common_ops.metallib",
        "dense_gemm.metallib",
        "hi2_v6.metallib",
        "hi2_v7.metallib",
        "fitq2_metal.metallib",
    };
    for (stubs) |fname| {
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = fname, .data = "MTLB" });
    }
    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    const k = try loadQwen4KernelsForDev(std.testing.allocator, std.testing.io, dev, dir_path, 0);
    try std.testing.expect(k.is_metal);
    try std.testing.expect(k.hi2_v7 != null);
    try std.testing.expect(k.hi2_v7.?.is_metal);
    try std.testing.expect(k.hi2_v7.?.unrot_out_128 != null);
    try std.testing.expect(k.hi2_v7.?.moe_fwht_i8 != null);
    try std.testing.expect(k.hi2_v7.?.moe_gemv_pair != null);
    try std.testing.expect(k.hi2_v7.?.moe_gemv_pair_unrot128 != null);
    try std.testing.expectEqual(@as(usize, 10), hi2v7_moe_abi.Hi2V7Bundle.kernels.len);
    try std.testing.expect(k.hc_norm.symbol_ptr != 0);
    try std.testing.expect(k.ple_gate.symbol_ptr != 0);
    try std.testing.expect(k.gdn_step.symbol_ptr != 0);
    try std.testing.expect(k.qsa_prep.symbol_ptr != 0);
    try std.testing.expect(k.qsa_idx_prep.symbol_ptr != 0);
    try std.testing.expect(k.qsa_idx_ring_commit.symbol_ptr != 0);
    try std.testing.expect(k.qsa_idx_topk.symbol_ptr != 0);
    try std.testing.expect(k.qsa_attn.symbol_ptr != 0);
    try std.testing.expect(k.router_topk8.symbol_ptr != 0);
    try std.testing.expect(k.moe_combine.symbol_ptr != 0);
    try std.testing.expect(k.moe_group_small_m.symbol_ptr != 0);
    try std.testing.expect(k.moe_sort_tiles_1cta.symbol_ptr != 0);
    try std.testing.expect(k.fitq2.loaded);
    try std.testing.expect(k.fitq2.has_v4_split);
    try std.testing.expect(k.embed_int8.symbol_ptr != 0);
    try std.testing.expect(k.mtp_swiglu.symbol_ptr != 0);
}

fn q4MetalTestLaunch(
    dev: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    kd: hal.KernelDesc,
    grid: [3]u32,
    block: [3]u32,
    args: anytype,
) !void {
    try dev.submitKernel(q, kd, grid, block, 0, std.mem.asBytes(&args), sig);
    try dev.waitSignal(q, sig, 10_000_000_000);
}

fn q4MetalTestDetF32(seed: u64, idx: usize, amp: f32) f32 {
    var x = seed ^ (@as(u64, idx) *% 0x9e3779b97f4a7c15);
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;
    const u: f32 = @as(f32, @floatFromInt(x & 0xFFFF)) / 32767.5 - 1.0;
    return u * amp;
}

fn q4MetalTestF32ToH(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

test "Metal 4 GPU parity: Qwen4 FITQ 2.0 dense, split_k, shared dual, and routed MoE" {
    const builtin = @import("builtin");
    const build_options = @import("build_options");
    if (comptime !(builtin.os.tag == .macos and build_options.build_metal)) return error.SkipZigTest;

    const io = std.testing.io;
    const metallib_dir = "zig-out/metallib";
    std.Io.Dir.cwd().access(io, metallib_dir ++ "/qwen4_ops.metallib", .{}) catch return error.SkipZigTest;
    std.Io.Dir.cwd().access(io, metallib_dir ++ "/fitq2_metal.metallib", .{}) catch return error.SkipZigTest;

    const a = std.testing.allocator;
    const util = @import("util");
    const metal_hal = @import("../../hal/metal_hal.zig");
    const mctx = try metal_hal.MetalHal.create(a);
    const dev = mctx.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    const k = try loadQwen4KernelsForDev(a, io, dev, metallib_dir, 0);
    try std.testing.expect(k.is_metal);
    try std.testing.expect(k.fitq2.loaded);
    try std.testing.expect(k.fitq2.has_v4_split);
    try std.testing.expect(k.moe_group_small_m.symbol_ptr != 0);
    try std.testing.expect(k.moe_sort_tiles_1cta.symbol_ptr != 0);

    var arena = try arena_mod.VramArena.init(dev, 0, 64 * 1024 * 1024, .device_cached);
    defer arena.deinit(dev);

    // 1) hix2_qwen4_moe_group_small_m (pairs=36 > 32, exercises bitonic merge + cross-block runs + skip eid)
    {
        const n_pairs: u32 = 36;
        const top_k: u32 = 4;
        const emod: u32 = 8;
        var rids: [n_pairs]u32 = undefined;
        for (0..n_pairs) |i| {
            rids[i] = if (i == 5 or i == 19) abi.HIX2_MOE_SKIP_EID else @intCast((i * 3 + 1) % emod);
        }
        const rids_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&rids), 256);
        const grp_sl = try arena.alloc(128 * @sizeOf(abi.Hix2MoeUniqueGroup), 256);
        const nuniq_sl = try arena.alloc(16, 256);

        try q4MetalTestLaunch(dev, q, &sig, k.moe_group_small_m, .{ 1, 1, 1 }, .{ 32, 1, 1 }, abi.Hix2Qwen4MoeGroupSmallMArgs{
            .router_ids_va = rids_sl.va,
            .groups_va = grp_sl.va,
            .num_uniq_va = nuniq_sl.va,
            .pairs = n_pairs,
            .top_k = top_k,
            .expert_mod = emod,
            .pad = 0, // max_cnt = 8
        });
        var n_uniq: u32 = 0;
        try dev.copyD2H(std.mem.asBytes(&n_uniq), arena.buf, nuniq_sl.offset);
        try std.testing.expect(n_uniq > 0 and n_uniq <= n_pairs);
        const grps = try a.alloc(abi.Hix2MoeUniqueGroup, n_uniq);
        defer a.free(grps);
        try dev.copyD2H(std.mem.sliceAsBytes(grps), arena.buf, grp_sl.offset);

        var seen: [n_pairs]bool = @splat(false);
        var covered: usize = 0;
        for (grps) |g| {
            try std.testing.expect(g.eid < emod);
            try std.testing.expect(g.count >= 1 and g.count <= 8);
            for (0..g.count) |ci| {
                const pid = g.out_pid[ci];
                try std.testing.expect(pid < n_pairs);
                try std.testing.expect(!seen[pid]);
                seen[pid] = true;
                try std.testing.expectEqual(rids[pid], g.eid);
                try std.testing.expectEqual(@as(u8, @intCast(pid / top_k)), g.xrow[ci]);
                covered += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, n_pairs - 2), covered);
    }

    // 2) hix2_qwen4_moe_sort_tiles_1cta (both pairs<=256 and pairs>256)
    inline for (.{ @as(u32, 8), @as(u32, 80) }) |m_tok| {
        const top_k: u32 = 4;
        const emod: u32 = 8;
        const bm: u32 = 16;
        const pairs: u32 = m_tok * top_k;
        const rids = try a.alloc(u32, pairs);
        defer a.free(rids);
        var exp_counts: [emod]u32 = @splat(0);
        for (0..pairs) |i| {
            if (i == 3) {
                rids[i] = abi.HIX2_MOE_SKIP_EID;
            } else {
                const e: u32 = @intCast((i * 5 + 2) % emod);
                rids[i] = e;
                exp_counts[e] += 1;
            }
        }
        const rids_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(rids), 256);
        const srt_sl = try arena.alloc(pairs * 4, 256);
        const cta_sl = try arena.alloc((pairs + emod) * @sizeOf(abi.Hix2MoeCtaInfo), 256);
        const ncta_sl = try arena.alloc(16, 256);

        try q4MetalTestLaunch(dev, q, &sig, k.moe_sort_tiles_1cta, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2MoeSortTilesArgs{
            .router_ids_va = rids_sl.va,
            .sorted_ids_va = srt_sl.va,
            .cta_info_va = cta_sl.va,
            .num_ctas_va = ncta_sl.va,
            .m_tokens = m_tok,
            .top_k = top_k,
            .expert_mod = emod,
            .tile_bm = bm,
        });
        var ncta: [2]u32 = undefined;
        try dev.copyD2H(std.mem.asBytes(&ncta), arena.buf, ncta_sl.offset);
        try std.testing.expectEqual(pairs, ncta[1]);
        var exp_tiles: u32 = 0;
        for (exp_counts) |c| exp_tiles += (c + bm - 1) / bm;
        try std.testing.expectEqual(exp_tiles, ncta[0]);

        const ctas = try a.alloc(abi.Hix2MoeCtaInfo, ncta[0]);
        defer a.free(ctas);
        try dev.copyD2H(std.mem.sliceAsBytes(ctas), arena.buf, cta_sl.offset);
        const srt = try a.alloc(i32, pairs);
        defer a.free(srt);
        try dev.copyD2H(std.mem.sliceAsBytes(srt), arena.buf, srt_sl.offset);
        const seen = try a.alloc(bool, pairs);
        defer a.free(seen);
        @memset(seen, false);
        for (ctas) |ci| {
            try std.testing.expect(ci.eid >= 0 and ci.eid < emod);
            try std.testing.expect(ci.count >= 1 and ci.count <= bm);
            const st: usize = @intCast(ci.start);
            const cnt: usize = @intCast(ci.count);
            for (0..cnt) |j| {
                const pid: usize = @intCast(srt[st + j]);
                try std.testing.expect(pid < pairs and !seen[pid]);
                seen[pid] = true;
                try std.testing.expectEqual(@as(u32, @intCast(ci.eid)), rids[pid]);
            }
        }
        for (0..pairs) |p| {
            try std.testing.expectEqual(rids[p] != abi.HIX2_MOE_SKIP_EID, seen[p]);
        }
    }

    // 3) Dense FITQ 2.0 + split_k + splitk_reduce_unrot + shared dual + routed MoE (routed_gemv, grouped_gemv, sorted_gemm_bm16, moe_unrot_reduce)
    {
        const M: u32 = 64;
        const R: u32 = 128;
        const K: u32 = 256;
        const n_exp: u32 = 4;
        const k_blk: u32 = K / 128;

        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        for (0..M * K) |i| x_h[i] = q4MetalTestF32ToH(q4MetalTestDetF32(0x411, i, 1.0));
        var sign_words: [K / 32]u32 = @splat(0xA55A_3CC3);
        var out_signs_w: [R / 32]u32 = @splat(0x5AA5_C33C);

        const x_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(x_h), 256);
        const sg_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&sign_words), 256);
        const osig_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&out_signs_w), 256);
        const xi8_sl = try arena.alloc(M * K, 256);
        const xsc_sl = try arena.alloc(M * k_blk * 4, 256);
        const xsum_sl = try arena.alloc(M * k_blk * 4, 256);

        // Quantize activations with lds_bytes=0 (Metal static threadgroup tg_buf[4096])
        try q4MetalTestLaunch(dev, q, &sig, k.fitq2.quant_a8_blk128, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_sl.va,
            .sign_in_va = sg_sl.va,
            .out_i8_va = xi8_sl.va,
            .out_sc_va = xsc_sl.va,
            .out_sum_va = xsum_sl.va,
            .n_rows = M,
            .k_cols = K,
            .rot_in = 128,
            .x_stride = 0,
            .blk_size = 128,
            ._pad = 0,
        });
        const xi8_h = try a.alloc(i8, M * K);
        defer a.free(xi8_h);
        const xsc_h = try a.alloc(f32, M * k_blk);
        defer a.free(xsc_h);
        try dev.copyD2H(std.mem.sliceAsBytes(xi8_h), arena.buf, xi8_sl.offset);
        try dev.copyD2H(std.mem.sliceAsBytes(xsc_h), arena.buf, xsc_sl.offset);

        // Build n_exp distinct v2_plain8 expert weights (expert 0 reused as dense weight)
        const w_all = try a.alloc(u8, n_exp * R * K);
        defer a.free(w_all);
        const wsc_all = try a.alloc(f32, n_exp * R);
        defer a.free(wsc_all);
        var w_sls: [n_exp]arena_mod.VramSlice = undefined;
        var wsc_sls: [n_exp]arena_mod.VramSlice = undefined;
        var descs: [n_exp]abi.Hix2FitqDesc = undefined;
        for (0..n_exp) |e| {
            const w_e = w_all[e * R * K ..][0 .. R * K];
            const sc_e = wsc_all[e * R ..][0..R];
            for (0..R * K) |i| {
                const qi: i32 = @as(i32, @intCast((@as(usize, e) * 19 + i * 7 + 3) % 201)) - 100;
                w_e[i] = @as(u8, @bitCast(@as(i8, @intCast(qi)))) ^ 0x80;
            }
            for (0..R) |r| sc_e[r] = 0.01 + 0.0005 * @as(f32, @floatFromInt(r)) + 0.002 * @as(f32, @floatFromInt(e));
            w_sls[e] = try arena.allocUpload(dev, w_e, 256);
            wsc_sls[e] = try arena.allocUpload(dev, std.mem.sliceAsBytes(sc_e), 256);
            descs[e] = .{
                .qdata_va = w_sls[e].va,
                .eff_scale_va = wsc_sls[e].va,
                .sign_in_va = sg_sl.va,
                .out_signs_va = 0,
                .r_total = R,
                .k_cols = K,
                .code = abi.HIX2_FITQ_CODE_V2_PLAIN8,
                .rot_in = 128,
                .rot_out = 1,
                .flags = abi.HIX2_FITQ_FLAG_V2,
                .pad = .{ 0, 0 },
            };
        }
        const desc_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&descs), 256);
        var ur_desc = descs[0];
        ur_desc.out_signs_va = osig_sl.va;
        ur_desc.rot_out = 128;
        const ur_desc_sl = try arena.allocUpload(dev, std.mem.asBytes(&ur_desc), 256);

        const out_sl = try arena.alloc(M * R * 4, 256);
        const part_sl = try arena.alloc(2 * M * R * 4, 256);
        const ref_unrot_sl = try arena.alloc(M * R * 4, 256);
        const fk = k.fitq2.forCode(abi.HIX2_FITQ_CODE_V2_PLAIN8);

        // Helper oracle: dot(xi8[tok], w[e]) * sc
        const ref = try a.alloc(f32, M * R);
        defer a.free(ref);
        for (0..M) |m| {
            for (0..R) |r| {
                var acc: f32 = 0.0;
                for (0..k_blk) |b| {
                    var dot: i32 = 0;
                    for (0..128) |ci| {
                        const col = b * 128 + ci;
                        const wq: i32 = @as(i32, w_all[r * K + col]) - 128;
                        dot += @as(i32, xi8_h[m * K + col]) * wq;
                    }
                    acc += @as(f32, @floatFromInt(dot)) * xsc_h[m * k_blk + b];
                }
                ref[m * R + r] = acc * wsc_all[r];
            }
        }
        const got = try a.alloc(f32, M * R);
        defer a.free(got);
        const ref_unrot = try a.alloc(f32, M * R);
        defer a.free(ref_unrot);

        // Dense: bm16_splitk + splitk_reduce + splitk_reduce_unrot + bm64_bn128_splitk
        const mm16_sk = abi.Hix2FitqGemmA8Args{
            .x_i8_va = xi8_sl.va,
            .x_sc_va = xsc_sl.va,
            .x_sum_va = xsum_sl.va,
            .sorted_ids_va = 0,
            .cta_info_va = 0,
            .num_ctas_va = 0,
            .descs_va = desc_sl.va,
            .out_va = part_sl.va,
            .pairs = 16,
            .x_src_div = 1,
            .out_stride = R,
            .expert_mod = 1,
            .out_f32 = 1,
            .split_k = 2,
        };
        try q4MetalTestLaunch(dev, q, &sig, fk.gemm_a8_bm16_splitk, .{ 1, (R + 127) / 128, 2 }, .{ 128, 1, 1 }, mm16_sk);
        try q4MetalTestLaunch(dev, q, &sig, k.fitq2.splitk_reduce, .{ (R + 255) / 256, 16, 1 }, .{ 256, 1, 1 }, dense_gemm.makeV5SplitKReduceArgs(part_sl.va, wsc_sls[0].va, 0, out_sl.va, 16, R, R, 2, true));
        try dev.copyD2H(std.mem.sliceAsBytes(got[0 .. 16 * R]), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0 .. 16 * R], ref[0 .. 16 * R]).exceedsRel(1.0e-4));

        // bm64_bn128_splitk + splitk_reduce_unrot vs inline HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT
        var mm64_inline = mm16_sk;
        mm64_inline.descs_va = ur_desc_sl.va;
        mm64_inline.out_va = ref_unrot_sl.va;
        mm64_inline.pairs = M;
        mm64_inline.split_k = abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT;
        try q4MetalTestLaunch(dev, q, &sig, fk.gemm_a8_bm64_bn128, .{ M / 64, R / 128, 1 }, .{ 256, 1, 1 }, mm64_inline);
        try dev.copyD2H(std.mem.sliceAsBytes(ref_unrot), arena.buf, ref_unrot_sl.offset);

        var mm64_sk = mm64_inline;
        mm64_sk.out_va = part_sl.va;
        mm64_sk.split_k = 2;
        try q4MetalTestLaunch(dev, q, &sig, fk.gemm_a8_bm64_bn128_splitk, .{ M / 64, R / 128, 2 }, .{ 256, 1, 1 }, mm64_sk);
        try q4MetalTestLaunch(dev, q, &sig, k.fitq2.splitk_reduce_unrot, .{ (R + 511) / 512, M, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqSplitKReduceUnrotArgs{
            .partial_va = part_sl.va,
            .eff_scale_va = wsc_sls[0].va,
            .out_signs_va = osig_sl.va,
            .out_va = out_sl.va,
            .m_tokens = M,
            .r_total = R,
            .out_stride = R,
            .split_k = 2,
            .rot_out = 128,
            .out_f32 = 1,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(got), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got, ref_unrot).exceedsRel(1.0e-4));

        // Routed MoE: m=4, top_k=2 -> pairs=8 across 4 experts (routed_gemv, grouped_gemv, sorted_gemm_bm16)
        const m_moe: u32 = 4;
        const tk: u32 = 2;
        const pairs: u32 = m_moe * tk;
        const rids_m = [_]u32{ 0, 2, 1, 3, 2, 0, 3, 1 };
        const rids_m_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&rids_m), 256);
        const moe_ref = try a.alloc(f32, pairs * R);
        defer a.free(moe_ref);
        for (0..pairs) |p| {
            const tok = p / tk;
            const e = rids_m[p];
            for (0..R) |r| {
                var acc: f32 = 0.0;
                for (0..k_blk) |b| {
                    var dot: i32 = 0;
                    for (0..128) |ci| {
                        const col = b * 128 + ci;
                        const wq: i32 = @as(i32, w_all[e * R * K + r * K + col]) - 128;
                        dot += @as(i32, xi8_h[tok * K + col]) * wq;
                    }
                    acc += @as(f32, @floatFromInt(dot)) * xsc_h[tok * k_blk + b];
                }
                moe_ref[p * R + r] = acc * wsc_all[e * R + r];
            }
        }

        // a) routed_gemv (gemv_a8_cta_sk4)
        try q4MetalTestLaunch(dev, q, &sig, fk.gemv_a8_cta_sk4, .{ (R + 63) / 64, pairs, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqGemvA8Args{
            .x_i8_va = xi8_sl.va,
            .x_sc_va = xsc_sl.va,
            .x_sum_va = xsum_sl.va,
            .desc_va = desc_sl.va,
            .router_ids_va = rids_m_sl.va,
            .out_va = out_sl.va,
            .m_tokens = pairs,
            .out_stride = R,
            .expert_mod = n_exp,
            .x_src_div = tk,
            .out_f32 = 1,
            .use_slc = 0,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(got[0 .. pairs * R]), arena.buf, out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0 .. pairs * R], moe_ref).exceedsRel(1.0e-4));

        // b) grouped_gemv (moe_group_small_m -> gemv_a8_cta_sk4_grouped_m4)
        const grp_sl = try arena.alloc(128 * @sizeOf(abi.Hix2MoeUniqueGroup), 256);
        const nuniq_sl = try arena.alloc(16, 256);
        try q4MetalTestLaunch(dev, q, &sig, k.moe_group_small_m, .{ 1, 1, 1 }, .{ 32, 1, 1 }, abi.Hix2Qwen4MoeGroupSmallMArgs{
            .router_ids_va = rids_m_sl.va,
            .groups_va = grp_sl.va,
            .num_uniq_va = nuniq_sl.va,
            .pairs = pairs,
            .top_k = tk,
            .expert_mod = n_exp,
            .pad = 1, // mode=1 -> max_cnt=4 (matches _m4 kernel)
        });
        const grp_out_sl = try arena.alloc(pairs * R * 4, 256);
        try q4MetalTestLaunch(dev, q, &sig, fk.selectGroupedKernel(true, true, m_moe), .{ (R + 63) / 64, pairs, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqGemvA8GroupedArgs{
            .x_i8_va = xi8_sl.va,
            .x_sc_va = xsc_sl.va,
            .x_sum_va = xsum_sl.va,
            .desc_va = desc_sl.va,
            .groups_va = grp_sl.va,
            .num_uniq_va = nuniq_sl.va,
            .out_va = grp_out_sl.va,
            .out_stride = R,
            .out_f32 = 1,
            .use_slc = 0,
            .x_is_pid = 0,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(got[0 .. pairs * R]), arena.buf, grp_out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0 .. pairs * R], moe_ref).exceedsRel(1.0e-4));

        // c) sorted_gemm_bm16 (moe_sort_tiles_1cta -> gemm_a8_bm16)
        const srt_sl = try arena.alloc(pairs * 4, 256);
        const cta_sl = try arena.alloc((pairs + n_exp) * @sizeOf(abi.Hix2MoeCtaInfo), 256);
        const ncta_sl = try arena.alloc(16, 256);
        try q4MetalTestLaunch(dev, q, &sig, k.moe_sort_tiles_1cta, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2MoeSortTilesArgs{
            .router_ids_va = rids_m_sl.va,
            .sorted_ids_va = srt_sl.va,
            .cta_info_va = cta_sl.va,
            .num_ctas_va = ncta_sl.va,
            .m_tokens = m_moe,
            .top_k = tk,
            .expert_mod = n_exp,
            .tile_bm = 16,
        });
        const srt_out_sl = try arena.alloc(pairs * R * 4, 256);
        try q4MetalTestLaunch(dev, q, &sig, fk.gemm_a8_bm16, .{ moeMaxCtas(pairs, n_exp, 16), (R + 127) / 128, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqGemmA8Args{
            .x_i8_va = xi8_sl.va,
            .x_sc_va = xsc_sl.va,
            .x_sum_va = xsum_sl.va,
            .sorted_ids_va = srt_sl.va,
            .cta_info_va = cta_sl.va,
            .num_ctas_va = ncta_sl.va,
            .descs_va = desc_sl.va,
            .out_va = srt_out_sl.va,
            .pairs = pairs,
            .x_src_div = tk,
            .out_stride = R,
            .expert_mod = n_exp,
            .out_f32 = 1,
            .split_k = 0,
        });
        try dev.copyD2H(std.mem.sliceAsBytes(got[0 .. pairs * R]), arena.buf, srt_out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0 .. pairs * R], moe_ref).exceedsRel(1.0e-4));

        // d) moe_unrot_reduce (rot_out=1 -> weighted sum parity vs CPU FP32 oracle)
        const rwts = [_]f32{ 0.7, 0.3, 0.6, 0.4, 0.55, 0.45, 0.8, 0.2 };
        const rwts_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&rwts), 256);
        const red_out_sl = try arena.alloc(m_moe * R * 4, 256);
        try q4MetalTestLaunch(dev, q, &sig, k.fitq2.moe_unrot_reduce, .{ (R + 511) / 512, m_moe, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqMoeUnrotReduceArgs{
            .y_pairs_va = srt_out_sl.va,
            .sorted_ids_va = 0,
            .eids_va = rids_m_sl.va,
            .weights_va = rwts_sl.va,
            .descs_va = desc_sl.va,
            .out_va = red_out_sl.va,
            .n_tokens = m_moe,
            .top_k = tk,
            .n_cols = R,
            .y_stride = R,
            .out_stride = R,
            .expert_mod = n_exp,
            .y_f32 = 1,
            .out_f32 = 1,
            .accum = 0,
        });
        const red_ref = try a.alloc(f32, m_moe * R);
        defer a.free(red_ref);
        for (0..m_moe) |t| {
            for (0..R) |r| {
                var acc: f32 = 0.0;
                for (0..tk) |j| {
                    acc += rwts[t * tk + j] * moe_ref[(t * tk + j) * R + r];
                }
                red_ref[t * R + r] = acc;
            }
        }
        try dev.copyD2H(std.mem.sliceAsBytes(got[0 .. m_moe * R]), arena.buf, red_out_sl.offset);
        try std.testing.expect(!util.common.compareF32(got[0 .. m_moe * R], red_ref).exceedsRel(1.0e-4));

        // e) Shared-expert swiglu_quant_a8_blk128_dual with lds_bytes=0 and rot_in=2048
        const gu_h = try a.alloc(u16, 4 * 2 * 2048);
        defer a.free(gu_h);
        for (gu_h, 0..) |*v, i| v.* = q4MetalTestF32ToH(q4MetalTestDetF32(0x777, i, 1.0));
        const gu_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(gu_h), 256);
        const d_i8 = try arena.alloc(4 * 2048, 256);
        const d_sc = try arena.alloc(4 * 16 * 4, 256);
        const d_sm = try arena.alloc(4 * 16 * 4, 256);
        var d2_desc = descs[0];
        d2_desc.k_cols = 2048;
        d2_desc.rot_in = 2048;
        d2_desc.sign_in_va = 0;
        const d2_sl = try arena.allocUpload(dev, std.mem.asBytes(&d2_desc), 256);
        try q4MetalTestLaunch(dev, q, &sig, k.fitq2.swiglu_quant_a8_blk128_dual, .{ 4, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqSwigluDualQuantA8Args{
            .gate_up_va = gu_sl.va,
            .gate_desc_va = 0,
            .up_desc_va = 0,
            .w2_desc_va = d2_sl.va,
            .out_i8_va = d_i8.va,
            .out_sc_va = d_sc.va,
            .out_sum_va = d_sm.va,
            .n_pairs = 4,
            .k_cols = 2048,
            .gate_up_stride = 4096,
            ._pad = 0,
        });
        var d_sc_got: [4 * 16]f32 = undefined;
        try dev.copyD2H(std.mem.sliceAsBytes(&d_sc_got), arena.buf, d_sc.offset);
        for (d_sc_got) |s| try std.testing.expect(s > 0.0 and std.math.isFinite(s));
    }
}

test "Metal 4 GPU parity: Qwen4 QSA idx_prep, idx_ring_commit, and idx_topk" {
    const builtin = @import("builtin");
    const build_options = @import("build_options");
    if (comptime !(builtin.os.tag == .macos and build_options.build_metal)) return error.SkipZigTest;

    const io = std.testing.io;
    const metallib_dir = "zig-out/metallib";
    std.Io.Dir.cwd().access(io, metallib_dir ++ "/qwen4_ops.metallib", .{}) catch return error.SkipZigTest;

    const a = std.testing.allocator;
    const metal_hal = @import("../../hal/metal_hal.zig");
    const mctx = try metal_hal.MetalHal.create(a);
    const dev = mctx.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    const k = try loadQwen4KernelsForDev(a, io, dev, metallib_dir, 0);
    var arena = try arena_mod.VramArena.init(dev, 0, 16 * 1024 * 1024, .device_cached);
    defer arena.deinit(dev);

    const i_h: u32 = 4;
    const i_d: u32 = 128;
    const R: u32 = 4;
    const rot_dim: u32 = 64;
    const row_stride: usize = (i_h + 1) * i_d;
    const eps: f32 = 1.0e-6;
    const rope_theta: f32 = 10_000_000.0;

    // 1) Ring commit of 2 tokens (pos 0,1) + idx_prep of 2 tokens (pos 2,3) completing compressed block 0.
    var qk_p1: [2 * row_stride]u16 = undefined;
    var qk_p2: [2 * row_stride]u16 = undefined;
    var q_ln: [i_d]u16 = undefined;
    var k_ln: [i_d]u16 = undefined;
    for (&qk_p1, 0..) |*v, idx| v.* = q4MetalTestF32ToH(q4MetalTestDetF32(0x101, idx, 1.0));
    for (&qk_p2, 0..) |*v, idx| v.* = q4MetalTestF32ToH(q4MetalTestDetF32(0x202, idx, 1.0));
    for (&q_ln, 0..) |*v, idx| v.* = q4MetalTestF32ToH(q4MetalTestDetF32(0x303, idx, 0.25));
    for (&k_ln, 0..) |*v, idx| v.* = q4MetalTestF32ToH(q4MetalTestDetF32(0x404, idx, 0.25));

    const qk1_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&qk_p1), 256);
    const qk2_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&qk_p2), 256);
    const qln_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&q_ln), 256);
    const kln_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&k_ln), 256);
    const ring_sl = try arena.alloc(R * i_d * 2, 256);
    const qout_sl = try arena.alloc(2 * i_h * i_d * 2, 256);
    const kcomp_sl = try arena.alloc(64 * i_d * 2, 256);

    try q4MetalTestLaunch(dev, q, &sig, k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Qwen4QsaIdxPrepArgs{
        .qk_idx_va = qk1_sl.va,
        .q_ln_w_va = qln_sl.va,
        .k_ln_w_va = kln_sl.va,
        .q_out_va = qout_sl.va,
        .k_raw_ring_va = ring_sl.va,
        .k_comp_va = kcomp_sl.va,
        .m_tokens = 2,
        .pos_start = 0,
        .idx_n_heads = i_h,
        .idx_head_dim = i_d,
        .compress_ratio = R,
        .rotary_dim = rot_dim,
        .rope_theta = rope_theta,
        .eps = eps,
        .mrope_pos_va = 0,
        .mrope_len = 0,
        .rope_delta = 0,
    });
    var ring_got: [R * i_d]u16 = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&ring_got), arena.buf, ring_sl.offset);
    for (0..2) |u| {
        for (0..i_d) |d| {
            try std.testing.expectEqual(qk_p1[u * row_stride + i_h * i_d + d], ring_got[u * i_d + d]);
        }
    }

    try q4MetalTestLaunch(dev, q, &sig, k.qsa_idx_prep, .{ 2, i_h + 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Qwen4QsaIdxPrepArgs{
        .qk_idx_va = qk2_sl.va,
        .q_ln_w_va = qln_sl.va,
        .k_ln_w_va = kln_sl.va,
        .q_out_va = qout_sl.va,
        .k_raw_ring_va = ring_sl.va,
        .k_comp_va = kcomp_sl.va,
        .m_tokens = 2,
        .pos_start = 2,
        .idx_n_heads = i_h,
        .idx_head_dim = i_d,
        .compress_ratio = R,
        .rotary_dim = rot_dim,
        .rope_theta = rope_theta,
        .eps = eps,
        .mrope_pos_va = 0,
        .mrope_len = 0,
        .rope_delta = 0,
    });
    var kcomp_got: [i_d]u16 = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&kcomp_got), arena.buf, kcomp_sl.offset);
    var kmean: [i_d]f32 = undefined;
    var ksq: f32 = 0.0;
    for (0..i_d) |d| {
        var s: f32 = 0.0;
        for (0..2) |u| s += @as(f32, @floatCast(@as(f16, @bitCast(qk_p1[u * row_stride + i_h * i_d + d]))));
        for (0..2) |u| s += @as(f32, @floatCast(@as(f16, @bitCast(qk_p2[u * row_stride + i_h * i_d + d]))));
        const kr: f32 = @floatCast(@as(f16, @floatCast(s / @as(f32, R))));
        kmean[d] = kr;
        ksq += kr * kr;
    }
    const k_inv_rms: f32 = 1.0 / @sqrt(ksq / @as(f32, i_d) + eps);
    var max_err: f32 = 0.0;
    // Block 0 starts at pos=0, so RoPE(0) is identity.
    for (0..i_d) |d| {
        const w_d: f32 = @floatCast(@as(f16, @bitCast(k_ln[d])));
        const exp_v: f32 = (kmean[d] * k_inv_rms) * (1.0 + w_d);
        const got_v: f32 = @floatCast(@as(f16, @bitCast(kcomp_got[d])));
        max_err = @max(max_err, @abs(got_v - exp_v));
    }
    try std.testing.expect(max_err < 2.0e-3);

    // 2) qsa_idx_topk with n_vis=24 > max_sel=6 (radix selection parity).
    const n_vis: u32 = 24;
    const max_sel: u32 = 6;
    const seq_len_tot: u32 = n_vis * R;
    const idx_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, i_d)));
    var q_tk: [i_h * i_d]u16 = undefined;
    var k_tk: [n_vis * i_d]u16 = undefined;
    for (&q_tk, 0..) |*v, idx| v.* = q4MetalTestF32ToH(q4MetalTestDetF32(0x505, idx, 0.5));
    for (&k_tk, 0..) |*v, idx| v.* = q4MetalTestF32ToH(q4MetalTestDetF32(0x606, idx, 0.5));
    // Plant 6 unmistakably dominant blocks.
    const planted = [_]usize{ 2, 7, 11, 14, 19, 23 };
    for (planted, 0..) |b, pi| {
        for (0..i_d) |d| {
            const q0: f32 = @floatCast(@as(f16, @bitCast(q_tk[d])));
            k_tk[b * i_d + d] = q4MetalTestF32ToH(q0 * (4.0 + @as(f32, @floatFromInt(pi))));
        }
    }
    const qtk_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&q_tk), 256);
    const ktk_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&k_tk), 256);
    const sc_sl = try arena.alloc((n_vis + 1) * 4, 256);
    const sb_sl = try arena.alloc(max_sel * 4, 256);
    const cnt_sl = try arena.alloc(4, 256);

    try q4MetalTestLaunch(dev, q, &sig, k.qsa_idx_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Qwen4QsaIdxTopkArgs{
        .q_idx_va = qtk_sl.va,
        .k_comp_va = ktk_sl.va,
        .scores_scratch_va = sc_sl.va,
        .sel_blocks_va = sb_sl.va,
        .sel_counts_va = cnt_sl.va,
        .m_tokens = 1,
        .pos_start = seq_len_tot - 1,
        .seq_len_total = seq_len_tot,
        .idx_n_heads = i_h,
        .idx_head_dim = i_d,
        .compress_ratio = R,
        .max_sel_blocks = max_sel,
        .idx_scale = idx_scale,
    });
    var cnt_got: [1]u32 = undefined;
    var sb_got: [max_sel]u32 = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&cnt_got), arena.buf, cnt_sl.offset);
    try dev.copyD2H(std.mem.sliceAsBytes(&sb_got), arena.buf, sb_sl.offset);
    try std.testing.expectEqual(max_sel, cnt_got[0]);
    for (planted) |p_blk| {
        var found = false;
        for (sb_got) |g| {
            if (g == p_blk) found = true;
        }
        try std.testing.expect(found);
    }
}
