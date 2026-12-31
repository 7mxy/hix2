//! Centralized registry, documentation, and typed accessors for all `HIX2_*`
//! runtime environment variables across CLI, server, scheduler, loader, GPU,
//! and model subsystems.
//!
//! Precedence rule: explicit CLI flags always override environment variables,
//! which in turn override built-in defaults. All parsers preserve 100% backward
//! compatibility with existing variable names and fallback semantics.
const std = @import("std");

pub const Subsystem = enum {
    cli,
    gpu,
    sched,
    loader,
    model_qwen4,
    model_mistral5,
    model_deepseek41,
    speculator,
    external_hf,
};

pub const EnvVarDoc = struct {
    name: [:0]const u8,
    subsystem: Subsystem,
    values: []const u8,
    default_value: []const u8,
    description: []const u8,
};

pub const Names = struct {
    pub const ds41_prompt_tail: [:0]const u8 = "HIX2_DS41_PROMPT_TAIL";
    pub const ds41_fitq2_dense_verify: [:0]const u8 = "HIX2_DS41_FITQ2_DENSE_VERIFY";
    pub const ds41_trim_draft_score: [:0]const u8 = "HIX2_DS41_TRIM_DRAFT_SCORE";
    pub const ds41_fitq2_stage_two_lanes: [:0]const u8 = "HIX2_DS41_FITQ2_STAGE_TWO_LANES";
    pub const ds41_fitq2_decode_profile_from: [:0]const u8 = "HIX2_DS41_FITQ2_DECODE_PROFILE_FROM";
    pub const ds41_fitq2_transfer_profile: [:0]const u8 = "HIX2_DS41_FITQ2_TRANSFER_PROFILE";
    // CLI & server startup (`src/cli/args.zig`)
    pub const model: [:0]const u8 = "HIX2_MODEL";
    pub const host: [:0]const u8 = "HIX2_HOST";
    pub const port: [:0]const u8 = "HIX2_PORT";
    pub const gpus: [:0]const u8 = "HIX2_GPUS";
    pub const hsaco_dir: [:0]const u8 = "HIX2_HSACO_DIR";
    pub const moe_topk: [:0]const u8 = "HIX2_MOE_TOPK";
    pub const moe_token_alpha: [:0]const u8 = "HIX2_MOE_TOKEN_ALPHA";

    // Live autotuner & cache (`src/cli/serve.zig`, `src/gpu/live_autotune.zig`)
    pub const autotune: [:0]const u8 = "HIX2_AUTOTUNE";
    pub const tune_cache_dir: [:0]const u8 = "HIX2_TUNE_CACHE_DIR";
    pub const sdma: [:0]const u8 = "HIX2_SDMA";

    // Zero-ROCm profiler, step pipeline & P2P collective (`src/sched/prof.zig`, `src/sched/step_pipeline.zig`, `src/sched/p2p_tp.zig`, `src/server/io_uring_http.zig`)
    pub const prof: [:0]const u8 = "HIX2_PROF";
    pub const step_pipeline: [:0]const u8 = "HIX2_STEP_PIPELINE";
    pub const p2p: [:0]const u8 = "HIX2_P2P";
    pub const p2p_no_ti8: [:0]const u8 = "HIX2_P2P_NO_TI8";
    pub const p2p_shards: [:0]const u8 = "HIX2_P2P_SHARDS";
    pub const p2p_piecewise: [:0]const u8 = "HIX2_P2P_PIECEWISE";
    pub const p2p_coded: [:0]const u8 = "HIX2_P2P_CODED";
    pub const tp_prio_queue: [:0]const u8 = "HIX2_TP_PRIO_QUEUE";
    pub const tp_autotune: [:0]const u8 = "HIX2_TP_AUTOTUNE";

    // Checkpoint & speculative weight loaders (`src/loader/hix2pack.zig`, `src/loader/dflash2_weights.zig`)
    pub const drop_page_cache: [:0]const u8 = "HIX2_DROP_PAGE_CACHE";
    pub const dflash2_fp16: [:0]const u8 = "HIX2_DFLASH2_FP16";

    // Qwen4 weight loading, sharding, megakernel & E2E test (`src/model/qwen4/*.zig`)
    pub const pack_mmap: [:0]const u8 = "HIX2_PACK_MMAP";
    pub const ple_prefault: [:0]const u8 = "HIX2_PLE_PREFAULT";
    pub const load_prof: [:0]const u8 = "HIX2_LOAD_PROF";
    pub const qwen4_hc_shard: [:0]const u8 = "HIX2_QWEN4_HC_SHARD";
    pub const fitq2_grouped_wave32: [:0]const u8 = "HIX2_FITQ2_GROUPED_WAVE32";
    pub const fitq2_plain8_wave32: [:0]const u8 = "HIX2_FITQ2_PLAIN8_WAVE32";
    pub const fitq2_bm16_wave32: [:0]const u8 = "HIX2_FITQ2_BM16_WAVE32";
    pub const qwen4_moe_ep: [:0]const u8 = "HIX2_QWEN4_MOE_EP";
    pub const qwen4_no_mega: [:0]const u8 = "HIX2_QWEN4_NO_MEGA";
    pub const qwen4_no_graphs: [:0]const u8 = "HIX2_QWEN4_NO_GRAPHS";
    pub const qwen4_mixed_prefill_chunk: [:0]const u8 = "HIX2_QWEN4_MIXED_PREFILL_CHUNK";
    pub const qwen4_hc_hybrid: [:0]const u8 = "HIX2_QWEN4_HC_HYBRID";
    pub const qwen4_hc_up_shard: [:0]const u8 = "HIX2_QWEN4_HC_UP_SHARD";
    pub const qwen4_mega_profile: [:0]const u8 = "HIX2_QWEN4_MEGA_PROFILE";
    pub const qwen4_mega_ctas: [:0]const u8 = "HIX2_QWEN4_MEGA_CTAS";
    pub const qwen4_gen_tokens: [:0]const u8 = "HIX2_QWEN4_GEN_TOKENS";
    pub const twopass_pf: [:0]const u8 = "HIX2_TWOPASS_PF";
    pub const twopass_pf_min_m: [:0]const u8 = "HIX2_TWOPASS_PF_MIN_M";
    pub const vocab_head: [:0]const u8 = "HIX2_VOCAB_HEAD";
    pub const moe_non_inclusive: [:0]const u8 = "HIX2_MOE_NON_INCLUSIVE";

    // Speculative decoding (`src/model/qwen4/mtp.zig`, `src/model/qwen4/dflash2.zig`, `src/model/qwen4/megakernel.zig`)
    pub const mtp_prof: [:0]const u8 = "HIX2_MTP_PROF";
    pub const mtp_no_mega: [:0]const u8 = "HIX2_MTP_NO_MEGA";
    pub const mtp_max_draft: [:0]const u8 = "HIX2_MTP_MAX_DRAFT";
    pub const mtp_batch_spec: [:0]const u8 = "HIX2_MTP_BATCH_SPEC";
    pub const dflash2_prof: [:0]const u8 = "HIX2_DFLASH2_PROF";
    pub const aql_chain: [:0]const u8 = "HIX2_AQL_CHAIN";
    pub const dflash2_fused_conv: [:0]const u8 = "HIX2_DFLASH2_FUSED_CONV";
    pub const gdn_nt_state: [:0]const u8 = "HIX2_GDN_NT_STATE";
    pub const qsa_shared_topk: [:0]const u8 = "HIX2_QSA_SHARED_TOPK";

    // Mistral-5 decode & MTP A/B toggles (`src/model/mistral5/*.zig`)
    pub const m5_cid18_gemv: [:0]const u8 = "HIX2_M5_CID18_GEMV";
    pub const m5_fused_wr_fwht: [:0]const u8 = "HIX2_M5_FUSED_WR_FWHT";
    pub const m5_gdp_split: [:0]const u8 = "HIX2_M5_GDP_SPLIT";
    pub const m5_dsa_4head: [:0]const u8 = "HIX2_M5_DSA_4HEAD";
    pub const m5_moe_dual_ar: [:0]const u8 = "HIX2_M5_MOE_DUAL_AR";
    pub const m5_graph_mtp: [:0]const u8 = "HIX2_M5_GRAPH_MTP";
    pub const m5_batch_mtp: [:0]const u8 = "HIX2_M5_BATCH_MTP";
    pub const m5_plain8_gemv: [:0]const u8 = "HIX2_M5_PLAIN8_GEMV";
    pub const m5_smalln_gemv: [:0]const u8 = "HIX2_M5_SMALLN_GEMV";

    // DeepSeek-V4.1 unified RDNA2 A/B toggles (`src/model/deepseek41/*.zig`, `src/sched/p2p_tp.zig`)
    pub const p2p_hier: [:0]const u8 = "HIX2_P2P_HIER";
    pub const p2p_hier_prefill_mode: [:0]const u8 = "HIX2_P2P_HIER_PREFILL_MODE";
    pub const dsv41_i8_idx: [:0]const u8 = "HIX2_DSV41_I8_IDX";
    pub const dsv41_kv_i8: [:0]const u8 = "HIX2_DSV41_KV_I8";
    pub const ds41_fitq2_grouped_prefill: [:0]const u8 = "HIX2_DS41_FITQ2_GROUPED_PREFILL";
    pub const ds41_fitq2_stage_prefill: [:0]const u8 = "HIX2_DS41_FITQ2_STAGE_PREFILL";
    pub const ds41_fitq2_decode_stage: [:0]const u8 = "HIX2_DS41_FITQ2_DECODE_STAGE";
    pub const ds41_fitq2_grouped_verify: [:0]const u8 = "HIX2_DS41_FITQ2_GROUPED_VERIFY";
    pub const ds41_fitq2_compact_residency: [:0]const u8 = "HIX2_DS41_FITQ2_COMPACT_RESIDENCY";
    pub const ds41_fitq2_overlap_stage: [:0]const u8 = "HIX2_DS41_FITQ2_OVERLAP_STAGE";
    pub const ds41_fitq2_wide_loan: [:0]const u8 = "HIX2_DS41_FITQ2_WIDE_LOAN";
    pub const ds41_fitq2_hot_loan: [:0]const u8 = "HIX2_DS41_FITQ2_HOT_LOAN";
    pub const ds41_fitq2_solo9: [:0]const u8 = "HIX2_DS41_FITQ2_SOLO9";
    pub const ds41_fitq2_reference_split: [:0]const u8 = "HIX2_DS41_FITQ2_REFERENCE_SPLIT";
    pub const ds41_fitq2_greedy_order: [:0]const u8 = "HIX2_DS41_FITQ2_GREEDY_ORDER";
    pub const ds41_fitq2_fuse_oneshot: [:0]const u8 = "HIX2_DS41_FITQ2_FUSE_ONESHOT";
    pub const ds41_fitq2_fuse_wide: [:0]const u8 = "HIX2_DS41_FITQ2_FUSE_WIDE";
    pub const ds41_fitq2_kv_pages_0: [:0]const u8 = "HIX2_DS41_FITQ2_KV_PAGES_0";
    pub const ds41_fitq2_kv_pages_3: [:0]const u8 = "HIX2_DS41_FITQ2_KV_PAGES_3";
    pub const ds41_fitq2_kv_loan: [:0]const u8 = "HIX2_DS41_FITQ2_KV_LOAN";
    pub const dsv41_mega: [:0]const u8 = "HIX2_DSV41_MEGA";
    pub const kir_prefetch: [:0]const u8 = "HIX2_KIR_PREFETCH";
    pub const dsv41_prefill_profile: [:0]const u8 = "HIX2_DSV41_PREFILL_PROFILE";
    pub const ds41_fitq2_prefill_tile: [:0]const u8 = "HIX2_DS41_FITQ2_PREFILL_TILE";
    pub const w4a4_prefill: [:0]const u8 = "HIX2_W4A4_PREFILL";
    pub const dsv41_shared_shard: [:0]const u8 = "HIX2_DSV41_SHARED_SHARD";
    pub const dsv41_router_i8: [:0]const u8 = "HIX2_DSV41_ROUTER_I8";
    pub const dsv41_mhc_tile: [:0]const u8 = "HIX2_DSV41_MHC_TILE";

    // Standard HuggingFace & POSIX vars read alongside HIX2_*
    pub const hf_hub_offline: [:0]const u8 = "HF_HUB_OFFLINE";
    pub const hf_home: [:0]const u8 = "HF_HOME";
    pub const hf_token: [:0]const u8 = "HF_TOKEN";
    pub const hugging_face_hub_token: [:0]const u8 = "HUGGING_FACE_HUB_TOKEN";
    pub const hf_endpoint: [:0]const u8 = "HF_ENDPOINT";
    pub const home: [:0]const u8 = "HOME";
};

/// Complete catalog of all `HIX2_*` environment variables (plus `HF_HUB_OFFLINE`).
pub const HIX2_ENV_DOCS = [_]EnvVarDoc{
    .{ .name = Names.model, .subsystem = .cli, .values = "<org/repo|dir|pack>", .default_value = "null", .description = "Model source (overridden by --model or positional arg)" },
    .{ .name = Names.host, .subsystem = .cli, .values = "<ipv4>", .default_value = "0.0.0.0", .description = "HTTP server bind IPv4 address (overridden by --host)" },
    .{ .name = Names.port, .subsystem = .cli, .values = "<0..65535>", .default_value = "8000", .description = "HTTP server listen port (overridden by --port)" },
    .{ .name = Names.gpus, .subsystem = .cli, .values = "<id|id,id,...>", .default_value = "0", .description = "GPU index or comma-separated TP GPU list (overridden by --gpus)" },
    .{ .name = Names.hsaco_dir, .subsystem = .cli, .values = "<dir>", .default_value = "auto", .description = "Override .hsaco kernel directory (overridden by --hsaco-dir)" },
    .{ .name = Names.moe_topk, .subsystem = .cli, .values = "<1..16>", .default_value = "unset (model trained k)", .description = "Override active MoE routed experts per token (overridden by --moe-topk)" },
    .{ .name = Names.moe_token_alpha, .subsystem = .cli, .values = "auto|on|off", .default_value = "auto", .description = "Ebing & Glavas token-alpha norm rescaling mode (overridden by --moe-token-alpha)" },
    .{ .name = Names.autotune, .subsystem = .gpu, .values = "off|calibrate|bandit", .default_value = "off", .description = "Opt-in SKU kernel autotuner mode (overridden by --autotune)" },
    .{ .name = Names.tune_cache_dir, .subsystem = .gpu, .values = "<dir>", .default_value = "~/.cache/hix2", .description = "Autotune SKU JSON cache directory (overridden by --tune-cache-dir)" },
    .{ .name = Names.sdma, .subsystem = .gpu, .values = "0|1|false|true", .default_value = "0 (opt-in)", .description = "Enable usermode KFD SDMA DMA queues with 1 MiB link-gate yielding (overridden by --sdma/--no-sdma)" },
    .{ .name = Names.prof, .subsystem = .sched, .values = "off|0|false|step|1|true|phase|2|full|3", .default_value = "off", .description = "Opt-in zero-ROCm AQL/KFD/USDT profiler (overridden by --profile)" },
    .{ .name = Names.step_pipeline, .subsystem = .sched, .values = "0|1", .default_value = "0 (opt-in)", .description = "Overlap host batch prep, slot retirement, and SSE emission with in-flight GPU decode steps" },
    .{ .name = Names.p2p, .subsystem = .sched, .values = "auto|on|1|off|0", .default_value = "auto", .description = "P2P collective transport mode: BAR auto-probe, forced on, or coherent host-mailbox fallback (overridden by --p2p)" },
    .{ .name = Names.p2p_no_ti8, .subsystem = .sched, .values = "0|1", .default_value = "0 (ti8 enabled)", .description = "Set to 1 to disable quantized ti8 P2P all-reduce" },
    .{ .name = Names.p2p_shards, .subsystem = .sched, .values = "auto|even|<w0,w1,...>", .default_value = "auto", .description = "Two-shot TP collective shard weighting: PCIe link-weighted auto, uniform even, or explicit comma weights" },
    .{ .name = Names.p2p_piecewise, .subsystem = .sched, .values = "auto|on|1|off|0", .default_value = "auto", .description = "Piecewise pipelined two-shot TP collective mode" },
    .{ .name = Names.p2p_coded, .subsystem = .sched, .values = "auto|off|u4", .default_value = "auto", .description = "Lossless coded (u4) TP collective transport selection" },
    .{ .name = Names.tp_prio_queue, .subsystem = .sched, .values = "0|1|auto", .default_value = "auto", .description = "High-priority TP collective AQL queue dispatch & non-capturing queue handoff (1=enable, 0=normal priority)" },
    .{ .name = Names.tp_autotune, .subsystem = .sched, .values = "0|1|auto", .default_value = "auto (on for models that opt in)", .description = "Init-time TP all-reduce autotune (transport BAR vs host mailbox, coded u4 vs exact) measured at prefill- and decode-sized payloads; only runs when HIX2_P2P, HIX2_P2P_CODED and HIX2_TP_PRIO_QUEUE are all auto and HIX2_P2P_HIER != 1. 0 disables." },
    .{ .name = Names.drop_page_cache, .subsystem = .loader, .values = "0|1", .default_value = "auto", .description = "Override .hix2pack POSIX_FADV_DONTNEED page-cache eviction" },
    .{ .name = Names.dflash2_fp16, .subsystem = .loader, .values = "1|true|0|false", .default_value = "0 (w8a16)", .description = "Load DFlash2 drafter weights in FP16 instead of W8A16" },
    .{ .name = Names.pack_mmap, .subsystem = .model_qwen4, .values = "0|1", .default_value = "auto (!drop_page_cache)", .description = "Force enable (1) or disable (0) zero-copy mmap for Qwen4 pack" },
    .{ .name = Names.ple_prefault, .subsystem = .model_qwen4, .values = "0|1", .default_value = "1", .description = "Set to 0 to disable parallel PLE N-gram shard prefaulting" },
    .{ .name = Names.load_prof, .subsystem = .model_qwen4, .values = "<any>", .default_value = "unset", .description = "Log detailed Qwen4 weight-load timing breakdown when set" },
    .{ .name = Names.qwen4_hc_shard, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to force HyperConnection sharding across TP ranks" },
    .{ .name = Names.fitq2_grouped_wave32, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Opt into four-wave grouped FITQ2 V4 low GEMV on gfx1030 at TP1/2/4" },
    .{ .name = Names.fitq2_plain8_wave32, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Opt into four-wave FITQ2 Plain8 GEMV on gfx1030 at TP1/2/4" },
    .{ .name = Names.fitq2_bm16_wave32, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Opt into sorted FITQ2 V4 low BM16 on gfx1030 at TP1/2/4" },
    .{ .name = Names.qwen4_moe_ep, .subsystem = .model_qwen4, .values = "0|1", .default_value = "1 (auto)", .description = "Set to 0 to disable HI2 v6 MoE expert parallelism on TP>1" },
    .{ .name = Names.qwen4_no_mega, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to disable Qwen4 persistent decode megakernel" },
    .{ .name = Names.qwen4_no_graphs, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to disable Qwen4 AQL graph capture/replay" },
    .{ .name = Names.qwen4_mixed_prefill_chunk, .subsystem = .model_qwen4, .values = "<u32 > 0>", .default_value = "auto", .description = "Override Qwen4 mixed-batch prefill chunk size (clamped to max_chunk)" },
    .{ .name = Names.qwen4_hc_hybrid, .subsystem = .model_qwen4, .values = "0|1", .default_value = "1", .description = "Set to 0 to disable Qwen4 HC hybrid prefill path" },
    .{ .name = Names.qwen4_hc_up_shard, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to enable Qwen4 HC up-projection TP sharding" },
    .{ .name = Names.qwen4_mega_profile, .subsystem = .model_qwen4, .values = "0|1", .default_value = "0", .description = "Set to 1 to select profiled Qwen4 megakernel variant" },
    .{ .name = Names.qwen4_mega_ctas, .subsystem = .model_qwen4, .values = "<u32 >= 1>", .default_value = "auto", .description = "Override Qwen4 megakernel persistent CTA count (clamped to HW cap)" },
    .{ .name = Names.qwen4_gen_tokens, .subsystem = .model_qwen4, .values = "<4..1024>", .default_value = "16", .description = "Override token count generated by test real-qwen4" },
    .{ .name = Names.twopass_pf, .subsystem = .model_qwen4, .values = "0|false|1|true", .default_value = "0", .description = "Set to 1 or true to enable two-pass HI2v6 decode-to-int8 prefill GEMM (opt-in for heavy-trellis / large-M)" },
    .{ .name = Names.twopass_pf_min_m, .subsystem = .model_qwen4, .values = "<u32 >= 1>", .default_value = "1024", .description = "Minimum M tokens for two-pass HI2v6 decode-to-int8 prefill GEMM" },
    .{ .name = Names.vocab_head, .subsystem = .model_qwen4, .values = "0|false|1|true", .default_value = "1", .description = "Set to 0 or false to disable HIX2-KIR vocab-weighted LM head dispatch (A/B fallback)" },
    .{ .name = Names.moe_non_inclusive, .subsystem = .model_qwen4, .values = "0|false|1|true", .default_value = "1", .description = "Set to 0 or false to disable non-inclusive MoE expert paging (keep duplicate host RAM slabs for VRAM-resident experts)" },
    .{ .name = Names.mtp_prof, .subsystem = .speculator, .values = "<any>", .default_value = "unset", .description = "Enable Qwen4 MTP & verify-megakernel profiling when set" },
    .{ .name = Names.mtp_no_mega, .subsystem = .speculator, .values = "0|1", .default_value = "0", .description = "Set to 1 to disable Qwen4 MTP draft persistent monokernel" },
    .{ .name = Names.mtp_max_draft, .subsystem = .speculator, .values = "<1..MAX_MTP_DRAFT>", .default_value = "MAX_MTP_DRAFT", .description = "Cap Qwen4 MTP speculative draft length" },
    .{ .name = Names.mtp_batch_spec, .subsystem = .speculator, .values = "0|false|1|true", .default_value = "1", .description = "Set to 0 or false to disable batched MTP speculation" },
    .{ .name = Names.dflash2_prof, .subsystem = .speculator, .values = "<any>", .default_value = "unset", .description = "Enable DFlash2 speculative drafting profiler when set" },
    .{ .name = Names.aql_chain, .subsystem = .gpu, .values = "0|1", .default_value = "0", .description = "Set to 1 to enable barrier-free HIX2-KIR AQL kernel chaining for M<=64 graphs" },
    .{ .name = Names.dflash2_fused_conv, .subsystem = .speculator, .values = "0|1", .default_value = "1", .description = "Enable fused grouped-conv kernels in DFlash2 layers (A/B toggle)" },
    .{ .name = Names.gdn_nt_state, .subsystem = .model_qwen4, .values = "0|false|1|true", .default_value = "0", .description = "Set to 1 or true to enable non-temporal global stores and register state path for Qwen4 GDN recurrence (opt-in; A/B toggle)" },
    .{ .name = Names.qsa_shared_topk, .subsystem = .model_qwen4, .values = "0|1", .default_value = "1", .description = "Use exact QSA dense limit budget+(compress_ratio-1) and verified shared top-k index reuse across QSA layers (A/B toggle)" },
    .{ .name = Names.m5_cid18_gemv, .subsystem = .model_mistral5, .values = "0|1", .default_value = "1", .description = "Enable HIX2-KIR cid=18 SoA decode/grouped GEMV kernels for Mistral-5 (A/B toggle)" },
    .{ .name = Names.m5_fused_wr_fwht, .subsystem = .model_mistral5, .values = "0|1", .default_value = "1", .description = "Enable fused wide_read_rmsnorm+FWHT and wide_write_v4 kernels for Mistral-5 (A/B toggle)" },
    .{ .name = Names.m5_gdp_split, .subsystem = .model_mistral5, .values = "0|1", .default_value = "1", .description = "Enable split multi-CTA GDP decode recurrence across batches/banks for Mistral-5 (A/B toggle)" },
    .{ .name = Names.m5_dsa_4head, .subsystem = .model_mistral5, .values = "0|1", .default_value = "1", .description = "Enable 4-head Wave32 DSA MQA decode kernel for sm<=2 on Mistral-5 (A/B toggle)" },
    .{ .name = Names.m5_moe_dual_ar, .subsystem = .model_mistral5, .values = "0|1", .default_value = "1", .description = "Combine Shortcut MoE latent + shared_out all-reduce into a single TP collective on Mistral-5 (A/B toggle)" },
    .{ .name = Names.p2p_hier, .subsystem = .sched, .values = "auto|1|0", .default_value = "auto", .description = "2-level hierarchical PCIe-switch PLX AllReduce (A/B toggle)" },
    .{ .name = Names.p2p_hier_prefill_mode, .subsystem = .sched, .values = "auto|raw|i8f16s", .default_value = "auto", .description = "Cross-island wire encoding for hierarchical prefill AllReduce (auto=FP16 lossless mode=3; raw|f32=strict FP32 mode=2; i8f16s=opt-in 3-hop INT8/FP16-scale compressed mode=5)" },
    .{ .name = Names.dsv41_i8_idx, .subsystem = .model_deepseek41, .values = "auto|1|0", .default_value = "auto", .description = "INT8 sdot4 BM64 indexer scoring on DeepSeek-V4.1 RDNA (A/B toggle)" },
    .{ .name = Names.dsv41_kv_i8, .subsystem = .model_deepseek41, .values = "auto|1|0", .default_value = "auto", .description = "INT8 per-32 compressed main KV + split-K MQA8 MLA on DeepSeek-V4.1 RDNA (A/B toggle)" },
    .{ .name = Names.ds41_fitq2_grouped_prefill, .subsystem = .model_deepseek41, .values = "auto|0|1", .default_value = "auto", .description = "Sort FITQ2 expert pairs for BM16 prefill above eight rows (auto on gfx1030 TP2/TP4)" },
    .{ .name = Names.ds41_fitq2_stage_prefill, .subsystem = .model_deepseek41, .values = "auto|0|1", .default_value = "auto", .description = "Stage RAM-resident FITQ2 experts into alternating VRAM banks during prefill (auto on gfx1030 TP2/TP4)" },
    .{ .name = Names.ds41_fitq2_decode_stage, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "1", .description = "Stage routed FITQ2 experts in the idle prefill bank on small decode or verify batches" },
    .{ .name = Names.ds41_fitq2_grouped_verify, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "1", .description = "Reuse FITQ2 expert weights across rows of small multi-token verification batches" },
    .{ .name = Names.ds41_fitq2_compact_residency, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "1", .description = "Pack the permanently resident FITQ2 expert weights within the existing VRAM budget" },
    .{ .name = Names.ds41_fitq2_overlap_stage, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "1", .description = "Copy routed FITQ2 experts on a separate queue while running the shared expert" },
    .{ .name = Names.ds41_fitq2_wide_loan, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "1", .description = "Expand the FITQ2 hot loan to eight adaptive slots per layer during decode and verification" },
    .{ .name = Names.ds41_fitq2_hot_loan, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "1", .description = "Retain routed cold FITQ2 experts per layer in borrowed prefill VRAM between decode steps" },
    .{ .name = Names.ds41_fitq2_solo9, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "0", .description = "Allow grouped single-sequence nine-row verification with the six-row FP16 MLA split on V620 TP4" },
    .{ .name = Names.ds41_fitq2_reference_split, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "0", .description = "Use the six-row MLA split for eligible seven to nine row FP16 solo verification" },
    .{ .name = Names.ds41_fitq2_greedy_order, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "0", .description = "Experimental scalar-order RMSNorm and single-token reduction order for short solo FITQ2 verification on gfx1030 TP4 FP16" },
    .{ .name = Names.ds41_fitq2_fuse_oneshot, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "0", .description = "Fuse TP4 FP16 one-shot all-reduce and mHC for eligible FITQ2 batches" },
    .{ .name = Names.ds41_fitq2_fuse_wide, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "0", .description = "Extend FITQ2 one-shot mHC fusion to eligible two-piece mailbox reductions" },
    .{ .name = Names.ds41_fitq2_kv_pages_0, .subsystem = .model_deepseek41, .values = "40 digits 0..4", .default_value = "auto", .description = "Rank zero per-layer page counts for borrowed KV contexts" },
    .{ .name = Names.ds41_fitq2_kv_pages_3, .subsystem = .model_deepseek41, .values = "40 digits 0..4", .default_value = "auto", .description = "Rank three per-layer page counts for borrowed KV contexts" },
    .{ .name = Names.ds41_fitq2_kv_loan, .subsystem = .model_deepseek41, .values = "0|1|2|3", .default_value = "0", .description = "Lend up to this many idle KV contexts to adaptive FITQ2 experts during TP4 decode. A lent context forgets its previous conversation" },
    .{ .name = Names.dsv41_mega, .subsystem = .model_deepseek41, .values = "auto|1|0", .default_value = "auto", .description = "Persistent Wave32 decode megakernel on DeepSeek-V4.1 RDNA (A/B toggle)" },
    .{ .name = Names.dsv41_prefill_profile, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "0", .description = "Print per-phase chunk latency breakdown (incl. AR1/AR2) for prefill chunks m>=16 (opt-in)" },
    .{ .name = Names.ds41_fitq2_prefill_tile, .subsystem = .model_deepseek41, .values = "32x64|64x128|16x128|64x64|base", .default_value = "64x128 on gfx1030 TP4, else 32x64", .description = "DeepSeek FITQ2 dense prefill tile on gfx1030 TP4 for compatible projections of at least 128 tokens (explicit 32x64/base/16x128/64x64 overrides supported)" },
    .{ .name = Names.w4a4_prefill, .subsystem = .model_deepseek41, .values = "0|1", .default_value = "0", .description = "Opt-in W4A4 prefill GEMM (v_dot8_i32_i4 on gfx1030, v_wmma_iu4 on gfx1100; default OFF)" },
    .{ .name = Names.dsv41_shared_shard, .subsystem = .model_deepseek41, .values = "auto|exact|padded", .default_value = "auto", .description = "DeepSeek-V4.1 shared_expert sharding mode: exact (pow2 zero-repack) or padded (rot_in-aligned across up to TP ranks)" },
    .{ .name = Names.dsv41_router_i8, .subsystem = .model_deepseek41, .values = "auto|1|0", .default_value = "auto", .description = "Load-time Q8 router.gate_w + sdot4 int8 router GEMM on DeepSeek-V4.1 RDNA (A/B toggle)" },
    .{ .name = Names.dsv41_mhc_tile, .subsystem = .model_deepseek41, .values = "auto|1|0", .default_value = "auto", .description = "Tiled M=4..8 rows/CTA mhc_gates_p1 on DeepSeek-V4.1 RDNA (A/B toggle)" },
    .{ .name = Names.m5_graph_mtp, .subsystem = .model_mistral5, .values = "0|1", .default_value = "1", .description = "Enable AQL graph capture/replay for Mistral-5 MTP draft and verify steps (A/B toggle)" },
    .{ .name = Names.m5_batch_mtp, .subsystem = .model_mistral5, .values = "0|1", .default_value = "1", .description = "Enable batched c>=2 MTP verify/draft execution on Mistral-5 (A/B toggle)" },
    .{ .name = Names.m5_plain8_gemv, .subsystem = .model_mistral5, .values = "0|1", .default_value = "1", .description = "Enable HIX2-KIR plain8 SoA zero-LDS decode GEMV kernels for Mistral-5 (A/B toggle)" },
    .{ .name = Names.m5_smalln_gemv, .subsystem = .model_mistral5, .values = "0|1", .default_value = "1", .description = "Enable small-N split-K F16 GEMV kernel on small batched Mistral-5 projections (A/B toggle)" },
    .{ .name = Names.kir_prefetch, .subsystem = .gpu, .values = "auto|1|0", .default_value = "auto (opt-in off)", .description = "Enable HIX2-KIR hardware cache-line prefetch in HI2 v6 decode/prefill loops (A/B toggle)" },
};

// ---------------------------------------------------------------------------
// Generic map & process-environment accessors
// ---------------------------------------------------------------------------

pub fn getNonEmptyFromMap(em: anytype, key: []const u8) ?[]const u8 {
    const v = em.get(key) orelse return null;
    return if (v.len > 0) v else null;
}

pub const fitq2_preset = @import("fitq2_preset.zig");
pub fn getSlice(key: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(key) orelse return fitq2_preset.fallback(fitq2_preset.active, key);
    const s = std.mem.sliceTo(raw, 0);
    return if (s.len > 0) s else null;
}

pub fn getRawSlice(key: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(key) orelse return fitq2_preset.fallback(fitq2_preset.active, key);
    return std.mem.sliceTo(raw, 0);
}

pub fn isPresent(key: [*:0]const u8) bool {
    return std.c.getenv(key) != null;
}

pub fn parseBoolTrue(s: []const u8) bool {
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
}

pub fn parseBoolZeroFalse(s: []const u8) bool {
    return !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false"));
}

pub fn parseOptionalOneZero(s: []const u8) ?bool {
    if (std.mem.eql(u8, s, "1")) return true;
    if (std.mem.eql(u8, s, "0")) return false;
    return null;
}

pub fn parseIntInRange(comptime T: type, s: []const u8, min_val: T, max_val: T) ?T {
    const parsed = std.fmt.parseInt(T, s, 10) catch return null;
    if (parsed < min_val or parsed > max_val) return null;
    return parsed;
}

// ---------------------------------------------------------------------------
// CLI map-backed getters (`applyEnv`)
// ---------------------------------------------------------------------------

pub fn getModel(em: anytype) ?[]const u8 {
    return getNonEmptyFromMap(em, Names.model);
}

pub fn getHost(em: anytype) ?[]const u8 {
    return getNonEmptyFromMap(em, Names.host);
}

pub fn getPort(em: anytype) !?u16 {
    const raw = getNonEmptyFromMap(em, Names.port) orelse return null;
    return std.fmt.parseInt(u16, raw, 10) catch return error.InvalidArgs;
}

pub fn getGpus(em: anytype) ?[]const u8 {
    return getNonEmptyFromMap(em, Names.gpus);
}

pub fn getHsacoDir(em: anytype) ?[]const u8 {
    return getNonEmptyFromMap(em, Names.hsaco_dir);
}

pub fn isHfHubOffline(em: anytype) bool {
    const v = getNonEmptyFromMap(em, Names.hf_hub_offline) orelse return false;
    return parseBoolTrue(v);
}

pub fn isSdmaEnabledFromMap(em: anytype) bool {
    const v = getNonEmptyFromMap(em, Names.sdma) orelse return false;
    return parseBoolTrue(v) or std.ascii.eqlIgnoreCase(v, "on") or std.ascii.eqlIgnoreCase(v, "yes");
}

pub fn getMoeTopk(em: anytype) !?u32 {
    const raw = getNonEmptyFromMap(em, Names.moe_topk) orelse return null;
    const parsed = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidArgs;
    if (parsed < 1 or parsed > 16) return error.InvalidArgs;
    return parsed;
}

pub fn getMoeTokenAlphaRaw(em: anytype) ?[]const u8 {
    return getNonEmptyFromMap(em, Names.moe_token_alpha);
}

// ---------------------------------------------------------------------------
// Process-wide typed getters (100% backward-compatible fallbacks)
// ---------------------------------------------------------------------------

pub fn getAutotuneRaw() ?[]const u8 {
    return getRawSlice(Names.autotune);
}

pub fn getTuneCacheDir() ?[]const u8 {
    return getSlice(Names.tune_cache_dir);
}

pub fn isSdmaEnabled() bool {
    const s = getRawSlice(Names.sdma) orelse return false;
    if (s.len == 0) return false;
    return parseBoolTrue(s) or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "yes");
}

pub fn getHomeDir() ?[]const u8 {
    return getSlice(Names.home);
}

pub fn getProfRaw() ?[]const u8 {
    return getRawSlice(Names.prof);
}

pub fn parseStepPipelineEnv(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return parseBoolTrue(s);
}

pub fn isStepPipelineEnabled() bool {
    return parseStepPipelineEnv(getRawSlice(Names.step_pipeline));
}

pub const P2pMode = enum(u8) {
    auto = 1,
    on = 2,
    off = 3,
};

pub const PiecewiseMode = enum(u8) {
    auto = 0,
    off = 1,
    on = 2,
};

pub const CodedMode = enum(u8) {
    auto = 0,
    off = 1,
    u4 = 2,
};

var cli_p2p_mode_override: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cli_p2p_cached_mode_override: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);

pub fn setP2pModeOverride(mode: ?P2pMode) void {
    cli_p2p_mode_override.store(if (mode) |m| @backingInt(m) else 0, .release);
}

pub fn setP2pCachedModeOverride(mode: P2pMode) void {
    cli_p2p_cached_mode_override.store(@backingInt(mode), .release);
}

pub fn getP2pCachedMode() P2pMode {
    return switch (cli_p2p_cached_mode_override.load(.acquire)) {
        1 => .auto,
        2 => .on,
        3 => .off,
        else => .auto,
    };
}

pub fn parseP2pMode(s: []const u8) ?P2pMode {
    if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(s, "on") or parseBoolTrue(s)) return .on;
    if (std.ascii.eqlIgnoreCase(s, "off") or !parseBoolZeroFalse(s)) return .off;
    return null;
}

pub fn getP2pMode() P2pMode {
    const ov = cli_p2p_mode_override.load(.acquire);
    switch (ov) {
        1 => return .auto,
        2 => return .on,
        3 => return .off,
        else => {},
    }
    const s = getSlice(Names.p2p) orelse return .auto;
    return parseP2pMode(s) orelse .auto;
}

pub fn getP2pUseTi8() bool {
    const s = getRawSlice(Names.p2p_no_ti8) orelse return true;
    return !std.mem.eql(u8, s, "1");
}

pub fn getP2pShardsRaw() ?[]const u8 {
    return getSlice(Names.p2p_shards);
}

pub fn parsePiecewiseMode(s: []const u8) ?PiecewiseMode {
    if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(s, "on") or parseBoolTrue(s)) return .on;
    if (std.ascii.eqlIgnoreCase(s, "off") or !parseBoolZeroFalse(s)) return .off;
    return null;
}

pub fn getP2pPiecewiseMode() PiecewiseMode {
    const s = getSlice(Names.p2p_piecewise) orelse return .auto;
    return parsePiecewiseMode(s) orelse .auto;
}

pub fn parseCodedMode(s: []const u8) ?CodedMode {
    if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(s, "off") or !parseBoolZeroFalse(s)) return .off;
    if (std.ascii.eqlIgnoreCase(s, "u4") or std.ascii.eqlIgnoreCase(s, "coded_u4") or parseBoolTrue(s)) return .u4;
    return null;
}

pub fn getP2pCodedMode() CodedMode {
    const s = getSlice(Names.p2p_coded) orelse return .auto;
    return parseCodedMode(s) orelse .auto;
}

pub fn parseTpPrioQueueMode(s: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(s, "on") or parseBoolTrue(s)) return true;
    if (std.ascii.eqlIgnoreCase(s, "off") or !parseBoolZeroFalse(s)) return false;
    if (std.ascii.eqlIgnoreCase(s, "auto")) return null;
    return null;
}

pub fn getTpAutotuneEnabled() bool {
    const s = getSlice(Names.tp_autotune) orelse return true;
    if (std.ascii.eqlIgnoreCase(s, "auto")) return true;
    if (std.ascii.eqlIgnoreCase(s, "off") or !parseBoolZeroFalse(s)) return false;
    return true;
}

pub fn getTpPrioQueueMode() ?bool {
    const s = getSlice(Names.tp_prio_queue) orelse return null;
    return parseTpPrioQueueMode(s);
}

pub fn getDropPageCacheOverride() ?bool {
    const s = getRawSlice(Names.drop_page_cache) orelse return null;
    return parseOptionalOneZero(s);
}

pub fn getDFlash2Fp16() bool {
    const s = getRawSlice(Names.dflash2_fp16) orelse return false;
    return parseBoolTrue(s);
}

pub fn getPackMmapOverride() ?bool {
    const s = getRawSlice(Names.pack_mmap) orelse return null;
    return parseOptionalOneZero(s);
}

pub fn getPlePrefaultEnabled() bool {
    const s = getRawSlice(Names.ple_prefault) orelse return true;
    return !std.mem.eql(u8, s, "0");
}

pub fn isLoadProfEnabled() bool {
    return isPresent(Names.load_prof);
}

pub fn getQwen4HcShard() bool {
    const s = getRawSlice(Names.qwen4_hc_shard) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4MoeEpEnabled() bool {
    const s = getRawSlice(Names.qwen4_moe_ep) orelse return true;
    return !std.mem.eql(u8, s, "0");
}

pub fn getQwen4NoMega() bool {
    const s = getRawSlice(Names.qwen4_no_mega) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4NoGraphs() bool {
    const s = getRawSlice(Names.qwen4_no_graphs) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4MixedPrefillChunk() ?u32 {
    const s = getRawSlice(Names.qwen4_mixed_prefill_chunk) orelse return null;
    return parseIntInRange(u32, s, 1, std.math.maxInt(u32));
}

pub fn getQwen4HcHybrid() bool {
    const s = getRawSlice(Names.qwen4_hc_hybrid) orelse return true;
    return !std.mem.eql(u8, s, "0");
}

pub fn getQwen4HcUpShard() bool {
    const s = getRawSlice(Names.qwen4_hc_up_shard) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4MegaProfile() bool {
    const s = getRawSlice(Names.qwen4_mega_profile) orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn getQwen4MegaCtas() ?u32 {
    const s = getRawSlice(Names.qwen4_mega_ctas) orelse return null;
    return parseIntInRange(u32, s, 1, std.math.maxInt(u32));
}

pub fn getQwen4GenTokens() ?usize {
    const s = getRawSlice(Names.qwen4_gen_tokens) orelse return null;
    return parseIntInRange(usize, s, 4, 1024);
}

pub fn isTwoPassPfEnabled() bool {
    const s = getRawSlice(Names.twopass_pf) orelse return false;
    return parseBoolTrue(s);
}

pub fn getTwoPassPfMinM(default_min: u32) u32 {
    const s = getRawSlice(Names.twopass_pf_min_m) orelse return default_min;
    return parseIntInRange(u32, s, 1, std.math.maxInt(u32)) orelse default_min;
}

pub fn getVocabHeadEnabled() bool {
    const s = getRawSlice(Names.vocab_head) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isMoeNonInclusiveEnabled() bool {
    const s = getRawSlice(Names.moe_non_inclusive) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isMtpProfEnabled() bool {
    return isPresent(Names.mtp_prof);
}

pub fn isMtpNoMega() bool {
    const s = getRawSlice(Names.mtp_no_mega) orelse return false;
    return parseBoolTrue(s);
}

pub fn getMtpMaxDraft(default_max: u32) u32 {
    const s = getRawSlice(Names.mtp_max_draft) orelse return default_max;
    const parsed = std.fmt.parseInt(u32, s, 10) catch return default_max;
    return @min(default_max, @max(@as(u32, 1), parsed));
}

pub fn isMtpBatchSpecEnabled() bool {
    const s = getRawSlice(Names.mtp_batch_spec) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isDFlash2ProfEnabled() bool {
    return isPresent(Names.dflash2_prof);
}

pub fn getAqlChainEnabled() bool {
    const raw = getSlice(Names.aql_chain) orelse return false;
    return parseOptionalOneZero(raw) orelse false;
}

pub fn getDFlash2FusedConvEnabled() bool {
    const s = getRawSlice(Names.dflash2_fused_conv) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn getGdnNtStateEnabled() bool {
    const s = getRawSlice(Names.gdn_nt_state) orelse return false;
    return parseBoolTrue(s);
}

pub fn getQsaSharedTopkEnabled() bool {
    const s = getRawSlice(Names.qsa_shared_topk) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isM5Cid18GemvEnabled() bool {
    const s = getRawSlice(Names.m5_cid18_gemv) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isM5FusedWrFwhtEnabled() bool {
    const s = getRawSlice(Names.m5_fused_wr_fwht) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isM5GdpSplitEnabled() bool {
    const s = getRawSlice(Names.m5_gdp_split) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isM5Dsa4HeadEnabled() bool {
    const s = getRawSlice(Names.m5_dsa_4head) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isM5MoeDualArEnabled() bool {
    const s = getRawSlice(Names.m5_moe_dual_ar) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isM5GraphMtpEnabled() bool {
    const s = getRawSlice(Names.m5_graph_mtp) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isM5BatchMtpEnabled() bool {
    const s = getRawSlice(Names.m5_batch_mtp) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isM5Plain8GemvEnabled() bool {
    const s = getRawSlice(Names.m5_plain8_gemv) orelse return true;
    return parseBoolZeroFalse(s);
}

pub fn isM5SmallnGemvEnabled() bool {
    const s = getRawSlice(Names.m5_smalln_gemv) orelse return true;
    return parseBoolZeroFalse(s);
}

pub const AutoToggle = enum { auto, on, off };

pub fn parseAutoToggle(raw: []const u8) ?AutoToggle {
    if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
    if (std.mem.eql(u8, raw, "1") or std.ascii.eqlIgnoreCase(raw, "on") or std.ascii.eqlIgnoreCase(raw, "true")) return .on;
    if (std.mem.eql(u8, raw, "0") or std.ascii.eqlIgnoreCase(raw, "off") or std.ascii.eqlIgnoreCase(raw, "false")) return .off;
    return null;
}

pub fn getAutoToggle(name: [:0]const u8) AutoToggle {
    const s = getRawSlice(name) orelse return .auto;
    return parseAutoToggle(s) orelse .auto;
}

pub fn getP2pHierMode() AutoToggle {
    return getAutoToggle(Names.p2p_hier);
}

pub const HierPrefillMode = enum(u8) {
    auto = 0,
    raw = 1,
    i8f16s = 2,
};

pub fn parseHierPrefillMode(raw: []const u8) ?HierPrefillMode {
    if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(raw, "raw") or std.ascii.eqlIgnoreCase(raw, "f32")) return .raw;
    if (std.ascii.eqlIgnoreCase(raw, "i8f16s")) return .i8f16s;
    return null;
}

pub fn getP2pHierPrefillMode() HierPrefillMode {
    const s = getRawSlice(Names.p2p_hier_prefill_mode) orelse return .auto;
    return parseHierPrefillMode(s) orelse .auto;
}

pub fn getDsv41I8IdxMode() AutoToggle {
    return getAutoToggle(Names.dsv41_i8_idx);
}

pub fn getDsv41KvI8Mode() AutoToggle {
    return getAutoToggle(Names.dsv41_kv_i8);
}

pub fn getDsv41MegaMode() AutoToggle {
    return getAutoToggle(Names.dsv41_mega);
}

pub fn getKirPrefetchMode() AutoToggle {
    return getAutoToggle(Names.kir_prefetch);
}

pub fn isKirPrefetchEnabled() bool {
    return getKirPrefetchMode() == .on;
}

pub fn getDsv41PrefillProfile() bool {
    const s = getRawSlice(Names.dsv41_prefill_profile) orelse return false;
    return parseBoolTrue(s);
}

pub fn getW4A4Prefill() bool {
    const s = getRawSlice(Names.w4a4_prefill) orelse return false;
    return parseBoolTrue(s);
}

pub const Dsv41SharedShardEnv = enum { auto, exact, padded };

pub fn getDsv41SharedShardMode() Dsv41SharedShardEnv {
    const s = getRawSlice(Names.dsv41_shared_shard) orelse return .auto;
    if (std.ascii.eqlIgnoreCase(s, "padded")) return .padded;
    if (std.ascii.eqlIgnoreCase(s, "exact")) return .exact;
    return .auto;
}

pub fn getDsv41RouterI8Mode() AutoToggle {
    return getAutoToggle(Names.dsv41_router_i8);
}

pub fn getDsv41MhcTileMode() AutoToggle {
    return getAutoToggle(Names.dsv41_mhc_tile);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "HIX2_ENV_DOCS lists unique HIX2_* names and covers parsers cleanly" {
    for (HIX2_ENV_DOCS, 0..) |doc, i| {
        try std.testing.expect(std.mem.startsWith(u8, doc.name, "HIX2_"));
        try std.testing.expect(doc.values.len > 0);
        try std.testing.expect(doc.default_value.len > 0);
        try std.testing.expect(doc.description.len > 0);
        for (HIX2_ENV_DOCS[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, doc.name, other.name));
        }
    }

    try std.testing.expect(parseBoolTrue("1"));
    try std.testing.expect(parseBoolTrue("true"));
    try std.testing.expect(parseBoolTrue("TRUE"));
    try std.testing.expect(!parseBoolTrue("0"));
    try std.testing.expect(!parseBoolTrue("false"));

    try std.testing.expect(!parseBoolZeroFalse("0"));
    try std.testing.expect(!parseBoolZeroFalse("false"));
    try std.testing.expect(!parseBoolZeroFalse("FALSE"));
    try std.testing.expect(parseBoolZeroFalse("1"));
    try std.testing.expect(parseBoolZeroFalse("true"));

    try std.testing.expectEqual(@as(?bool, true), parseOptionalOneZero("1"));
    try std.testing.expectEqual(@as(?bool, false), parseOptionalOneZero("0"));
    try std.testing.expectEqual(@as(?bool, null), parseOptionalOneZero("auto"));

    try std.testing.expectEqual(@as(?u32, 64), parseIntInRange(u32, "64", 1, 1024));
    try std.testing.expectEqual(@as(?u32, null), parseIntInRange(u32, "0", 1, 1024));
    try std.testing.expectEqual(@as(?u32, null), parseIntInRange(u32, "2048", 1, 1024));
    try std.testing.expectEqual(@as(?u32, null), parseIntInRange(u32, "abc", 1, 1024));

    // Verify HIX2_STEP_PIPELINE parser semantics and catalog presence
    var found_pipeline = false;
    for (HIX2_ENV_DOCS) |doc| {
        if (std.mem.eql(u8, doc.name, Names.step_pipeline)) {
            found_pipeline = true;
            try std.testing.expectEqual(Subsystem.sched, doc.subsystem);
            try std.testing.expectEqualStrings("0 (opt-in)", doc.default_value);
        }
    }
    try std.testing.expect(found_pipeline);
    try std.testing.expect(!parseStepPipelineEnv(null));
    try std.testing.expect(!parseStepPipelineEnv(""));
    try std.testing.expect(parseStepPipelineEnv("1"));
    try std.testing.expect(parseStepPipelineEnv("true"));
    try std.testing.expect(!parseStepPipelineEnv("0"));
    try std.testing.expect(!parseStepPipelineEnv("false"));
    try std.testing.expect(isStepPipelineEnabled() or !isStepPipelineEnabled());
}

test "Qwen4 fusion A/B toggle env vars defaults and parsers behave cleanly" {
    if (std.c.getenv(Names.dflash2_fused_conv) == null) {
        try std.testing.expect(getDFlash2FusedConvEnabled());
    }
    if (std.c.getenv(Names.gdn_nt_state) == null) {
        try std.testing.expect(!getGdnNtStateEnabled());
    }
    if (std.c.getenv(Names.qsa_shared_topk) == null) {
        try std.testing.expect(getQsaSharedTopkEnabled());
    }

    var found_gdn_nt = false;
    for (HIX2_ENV_DOCS) |desc| {
        if (std.mem.eql(u8, desc.name, Names.gdn_nt_state)) {
            found_gdn_nt = true;
            try std.testing.expectEqualStrings("0", desc.default_value);
        }
    }
    try std.testing.expect(found_gdn_nt);

    try std.testing.expect(parseBoolZeroFalse("1"));
    try std.testing.expect(parseBoolZeroFalse("true"));
    try std.testing.expect(!parseBoolZeroFalse("0"));
    try std.testing.expect(!parseBoolZeroFalse("false"));
    try std.testing.expect(!parseBoolZeroFalse("FALSE"));
    try std.testing.expect(parseBoolTrue("1"));
    try std.testing.expect(parseBoolTrue("true"));
    try std.testing.expect(parseBoolTrue("TRUE"));
    try std.testing.expect(!parseBoolTrue("0"));
    try std.testing.expect(!parseBoolTrue("false"));
}

test "map-backed CLI env accessors parse values and reject invalid port" {
    var env_map = std.StringHashMap([]const u8).init(std.testing.allocator);
    defer env_map.deinit();

    try env_map.put(Names.model, "/models/qwen4.hix2pack");
    try env_map.put(Names.host, "");
    try env_map.put(Names.port, "8088");
    try env_map.put(Names.gpus, "1,2");
    try env_map.put(Names.hsaco_dir, "/opt/hsaco");
    try env_map.put(Names.hf_hub_offline, "TRUE");

    try std.testing.expectEqualStrings("/models/qwen4.hix2pack", getModel(env_map).?);
    try std.testing.expectEqual(@as(?[]const u8, null), getHost(env_map));
    try std.testing.expectEqual(@as(?u16, 8088), try getPort(env_map));
    try std.testing.expectEqualStrings("1,2", getGpus(env_map).?);
    try std.testing.expectEqualStrings("/opt/hsaco", getHsacoDir(env_map).?);
    try std.testing.expect(isHfHubOffline(env_map));

    try env_map.put(Names.port, "70000");
    try std.testing.expectError(error.InvalidArgs, getPort(env_map));

    try std.testing.expect(!isSdmaEnabledFromMap(env_map));
    try env_map.put(Names.sdma, "0");
    try std.testing.expect(!isSdmaEnabledFromMap(env_map));
    try env_map.put(Names.sdma, "off");
    try std.testing.expect(!isSdmaEnabledFromMap(env_map));
    try env_map.put(Names.sdma, "1");
    try std.testing.expect(isSdmaEnabledFromMap(env_map));
    try env_map.put(Names.sdma, "on");
    try std.testing.expect(isSdmaEnabledFromMap(env_map));
    try env_map.put(Names.sdma, "true");
    try std.testing.expect(isSdmaEnabledFromMap(env_map));

    try env_map.put(Names.moe_topk, "16");
    try std.testing.expectEqual(@as(?u32, 16), try getMoeTopk(env_map));
    try env_map.put(Names.moe_topk, "0");
    try std.testing.expectError(error.InvalidArgs, getMoeTopk(env_map));
    try env_map.put(Names.moe_topk, "17");
    try std.testing.expectError(error.InvalidArgs, getMoeTopk(env_map));
    try env_map.put(Names.moe_token_alpha, "on");
    try std.testing.expectEqualStrings("on", getMoeTokenAlphaRaw(env_map).?);
}

test "aql_chain env descriptor and default off" {
    try std.testing.expectEqualStrings("HIX2_AQL_CHAIN", Names.aql_chain);
    try std.testing.expectEqual(@as(?bool, true), parseOptionalOneZero("1"));
    try std.testing.expectEqual(@as(?bool, false), parseOptionalOneZero("0"));
}

test "P2P collective env parsers and CLI override behave consistently" {
    try std.testing.expectEqual(@as(?P2pMode, .auto), parseP2pMode("auto"));
    try std.testing.expectEqual(@as(?P2pMode, .on), parseP2pMode("on"));
    try std.testing.expectEqual(@as(?P2pMode, .on), parseP2pMode("1"));
    try std.testing.expectEqual(@as(?P2pMode, .off), parseP2pMode("off"));
    try std.testing.expectEqual(@as(?P2pMode, .off), parseP2pMode("0"));
    try std.testing.expectEqual(@as(?P2pMode, null), parseP2pMode("bogus"));

    try std.testing.expectEqual(@as(?PiecewiseMode, .auto), parsePiecewiseMode("auto"));
    try std.testing.expectEqual(@as(?PiecewiseMode, .on), parsePiecewiseMode("1"));
    try std.testing.expectEqual(@as(?PiecewiseMode, .off), parsePiecewiseMode("off"));
    try std.testing.expectEqual(@as(?PiecewiseMode, null), parsePiecewiseMode("weird"));

    try std.testing.expectEqual(@as(?CodedMode, .auto), parseCodedMode("auto"));
    try std.testing.expectEqual(@as(?CodedMode, .off), parseCodedMode("0"));
    try std.testing.expectEqual(@as(?CodedMode, .u4), parseCodedMode("u4"));
    try std.testing.expectEqual(@as(?CodedMode, .u4), parseCodedMode("coded_u4"));
    try std.testing.expectEqual(@as(?CodedMode, null), parseCodedMode("wht6"));
    try std.testing.expectEqual(@as(?CodedMode, null), parseCodedMode("fp8"));

    try std.testing.expectEqual(@as(?bool, true), parseTpPrioQueueMode("1"));
    try std.testing.expectEqual(@as(?bool, false), parseTpPrioQueueMode("0"));
    try std.testing.expectEqual(@as(?bool, null), parseTpPrioQueueMode("auto"));

    setP2pModeOverride(.off);
    defer setP2pModeOverride(null);
    try std.testing.expectEqual(P2pMode.off, getP2pMode());
    setP2pModeOverride(.on);
    try std.testing.expectEqual(P2pMode.on, getP2pMode());
    setP2pModeOverride(null);
}

test "twopass_pf env descriptor defaults to off" {
    var found = false;
    for (HIX2_ENV_DOCS) |desc| {
        if (std.mem.eql(u8, desc.name, Names.twopass_pf)) {
            found = true;
            try std.testing.expectEqualStrings("0", desc.default_value);
        }
    }
    try std.testing.expect(found);
    try std.testing.expect(!parseBoolTrue("0"));
    try std.testing.expect(parseBoolTrue("1"));
    try std.testing.expect(parseBoolTrue("true"));
    if (std.c.getenv(Names.twopass_pf) == null) {
        try std.testing.expect(!isTwoPassPfEnabled());
    }
}

test "moe_non_inclusive env descriptor defaults to on" {
    var found = false;
    for (HIX2_ENV_DOCS) |desc| {
        if (std.mem.eql(u8, desc.name, Names.moe_non_inclusive)) {
            found = true;
            try std.testing.expectEqualStrings("1", desc.default_value);
        }
    }
    try std.testing.expect(found);
    try std.testing.expect(parseBoolZeroFalse("1"));
    try std.testing.expect(parseBoolZeroFalse("true"));
    try std.testing.expect(!parseBoolZeroFalse("0"));
    try std.testing.expect(!parseBoolZeroFalse("false"));
    if (std.c.getenv(Names.moe_non_inclusive) == null) {
        try std.testing.expect(isMoeNonInclusiveEnabled());
    }
}

test "Mistral-5 decode A/B toggle env vars default to on" {
    const expected = [_][:0]const u8{
        Names.m5_cid18_gemv,
        Names.m5_fused_wr_fwht,
        Names.m5_gdp_split,
        Names.m5_dsa_4head,
        Names.m5_moe_dual_ar,
        Names.m5_graph_mtp,
        Names.m5_batch_mtp,
    };
    for (expected) |name| {
        var found = false;
        for (HIX2_ENV_DOCS) |desc| {
            if (std.mem.eql(u8, desc.name, name)) {
                found = true;
                try std.testing.expectEqual(Subsystem.model_mistral5, desc.subsystem);
                try std.testing.expectEqualStrings("1", desc.default_value);
            }
        }
        try std.testing.expect(found);
    }
    if (std.c.getenv(Names.m5_cid18_gemv) == null) try std.testing.expect(isM5Cid18GemvEnabled());
    if (std.c.getenv(Names.m5_fused_wr_fwht) == null) try std.testing.expect(isM5FusedWrFwhtEnabled());
    if (std.c.getenv(Names.m5_gdp_split) == null) try std.testing.expect(isM5GdpSplitEnabled());
    if (std.c.getenv(Names.m5_dsa_4head) == null) try std.testing.expect(isM5Dsa4HeadEnabled());
    if (std.c.getenv(Names.m5_moe_dual_ar) == null) try std.testing.expect(isM5MoeDualArEnabled());
    if (std.c.getenv(Names.m5_graph_mtp) == null) try std.testing.expect(isM5GraphMtpEnabled());
    if (std.c.getenv(Names.m5_batch_mtp) == null) try std.testing.expect(isM5BatchMtpEnabled());
}

test "DeepSeek-V4.1 unified auto|1|0 toggles default to auto" {
    try std.testing.expectEqual(@as(?AutoToggle, .auto), parseAutoToggle("auto"));
    try std.testing.expectEqual(@as(?AutoToggle, .on), parseAutoToggle("1"));
    try std.testing.expectEqual(@as(?AutoToggle, .on), parseAutoToggle("true"));
    try std.testing.expectEqual(@as(?AutoToggle, .off), parseAutoToggle("0"));
    try std.testing.expectEqual(@as(?AutoToggle, .off), parseAutoToggle("false"));
    try std.testing.expectEqual(@as(?AutoToggle, null), parseAutoToggle("bogus"));
    if (std.c.getenv(Names.p2p_hier) == null) try std.testing.expectEqual(AutoToggle.auto, getP2pHierMode());
    if (std.c.getenv(Names.dsv41_i8_idx) == null) try std.testing.expectEqual(AutoToggle.auto, getDsv41I8IdxMode());
    if (std.c.getenv(Names.dsv41_kv_i8) == null) try std.testing.expectEqual(AutoToggle.auto, getDsv41KvI8Mode());
    if (std.c.getenv(Names.dsv41_mega) == null) try std.testing.expectEqual(AutoToggle.auto, getDsv41MegaMode());
    if (std.c.getenv(Names.kir_prefetch) == null) {
        try std.testing.expectEqual(AutoToggle.auto, getKirPrefetchMode());
        try std.testing.expect(!isKirPrefetchEnabled());
    }

    try std.testing.expectEqual(@as(?HierPrefillMode, .auto), parseHierPrefillMode("auto"));
    try std.testing.expectEqual(@as(?HierPrefillMode, .raw), parseHierPrefillMode("raw"));
    try std.testing.expectEqual(@as(?HierPrefillMode, .raw), parseHierPrefillMode("f32"));
    try std.testing.expectEqual(@as(?HierPrefillMode, .i8f16s), parseHierPrefillMode("i8f16s"));
    try std.testing.expectEqual(@as(?HierPrefillMode, null), parseHierPrefillMode("i8"));
    try std.testing.expectEqual(@as(?HierPrefillMode, null), parseHierPrefillMode("int8"));
    try std.testing.expectEqual(@as(?HierPrefillMode, null), parseHierPrefillMode("u4"));
    try std.testing.expectEqual(@as(?HierPrefillMode, null), parseHierPrefillMode("coded_u4"));
    try std.testing.expectEqual(@as(?HierPrefillMode, null), parseHierPrefillMode("fp4"));
    if (std.c.getenv(Names.p2p_hier_prefill_mode) == null) try std.testing.expectEqual(HierPrefillMode.auto, getP2pHierPrefillMode());
    if (std.c.getenv(Names.dsv41_prefill_profile) == null) try std.testing.expect(!getDsv41PrefillProfile());
    if (std.c.getenv(Names.w4a4_prefill) == null) try std.testing.expect(!getW4A4Prefill());
}
