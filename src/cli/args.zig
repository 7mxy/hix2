const std = @import("std");
const util_mod = @import("util");
const hal = @import("../hal/hal.zig");
const cpu_isa = @import("../cpu/isa.zig");
const model_config = @import("../loader/model_config.zig");
const moe_adaptive_skip = @import("../model/moe_adaptive_skip.zig");
const kv_conv_pager = @import("../model/inkling2/kv_conv_pager.zig");
const kv_o1 = @import("../mem/kv_o1.zig");
const continuous_batch = @import("../model/inkling2/engine.zig");
const spec = @import("../spec/spec.zig");
const prof_mod = @import("../sched/prof.zig");
const tp_policy = @import("../sched/tp_policy.zig");
const pp_plan = @import("../sched/pp_plan.zig");
const live_autotune = @import("../gpu/live_autotune.zig");
const ppl = @import("../model/lfm3/ppl.zig");
const cli_quality = @import("quality.zig");
const cli_init_config = @import("init_config.zig");
const pd_transport = @import("../pd/transport.zig");
const pd_transport_common = @import("../pd/transport_common.zig");

pub const MAX_ROUTER_WORKERS: usize = 64;

pub const Command = enum {
    help,
    serve,
    router,
    pack,
    @"test",
    bench,
    quality,
    @"tune-experts",
    @"init-config",
    music,
    video,
};

pub const DecodeQosMode = enum {
    auto,
    on,
    off,
};

pub fn parseDecodeQosMode(raw: []const u8) ?DecodeQosMode {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "auto")) return .auto;
    if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "on") or std.ascii.eqlIgnoreCase(t, "true")) return .on;
    if (std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "off") or std.ascii.eqlIgnoreCase(t, "false")) return .off;
    return null;
}

pub const CliConfig = struct {
    fitq2_preset: util_mod.env.fitq2_preset.Mode = .off,
    command: Command = .help,
    show_help: bool = false,

    // Hardware / runtime
    backend_kind: hal.BackendKind = switch (@import("builtin").os.tag) {
        .macos => .metal,
        .windows => .cpu,
        else => .kfd_aql,
    },
    cpu_isa_opt: ?cpu_isa.CpuIsa = null,
    cpu_threads: usize = 0,
    gpu_arch_opt: ?[]const u8 = null,
    gpus_csv: ?[]const u8 = null,
    gpu_idx: u32 = 0,
    tp_world: u32 = 1,
    tp_world_opt: ?u32 = null,
    pp_world: u32 = 1,
    pp_splits_csv: ?[]const u8 = null,
    pd_local: bool = false,
    pd_transport: pd_transport.PdTransportKind = .auto,
    pd_threshold_tokens: ?u64 = null,
    hsaco_dir_opt: ?[]const u8 = null,
    sdma_enabled: bool = false,
    sdma_explicit: bool = false,
    decode_qos_mode: DecodeQosMode = .off,
    p2p_mode_opt: ?util_mod.env.P2pMode = null,
    p2p_cached_mode: util_mod.env.P2pMode = .auto,
    wmma_mode: util_mod.common.WmmaMode = .auto,

    // Unified model & HF Hub
    model_spec: ?[]const u8 = null,
    revision_opt: ?[]const u8 = null,
    cache_dir_opt: ?[]const u8 = null,
    hf_token_opt: ?[]const u8 = null,
    offline_mode: bool = false,
    prune_safetensors: bool = false,
    served_model_name_opt: ?[]const u8 = null,
    tokenizer_path: ?[]const u8 = null,

    // Pack
    pack_model_dir: ?[]const u8 = null,
    pack_out_path: ?[]const u8 = null,

    // Quality gate
    quality_base_path: ?[]const u8 = null,
    quality_quant_path: ?[]const u8 = null,
    quality_text_path: ?[]const u8 = null,
    quality_max_tokens_opt: ?usize = null,
    quality_out_path: ?[]const u8 = null,
    quality_target_bpw: ppl.TargetBpw = .bpw_3_0,
    quality_activation: ppl.Activation = .a16,
    quality_gate_tier: ppl.GateTier = .production,
    quality_bootstrap: usize = 1000,
    quality_min_tokens: usize = 50000,

    // init-config
    init_config_target: ?cli_init_config.Target = null,
    init_config_url: []const u8 = cli_init_config.DEFAULT_URL,
    init_config_model: []const u8 = cli_init_config.DEFAULT_MODEL,
    init_config_spotlight_url: ?[]const u8 = null,
    init_config_model_profile: ?cli_init_config.ModelProfile = null,
    init_config_write: bool = false,
    init_config_force: bool = false,

    // router
    router_workers: [MAX_ROUTER_WORKERS][]const u8 = @splat(""),
    router_worker_count: usize = 0,
    router_pd_threshold_tokens: u64 = 32_768,

    // Media generation (music)
    music_model_dir: ?[]const u8 = null,
    music_prompt: ?[]const u8 = null,
    music_out_path: ?[]const u8 = null,
    music_duration_sec: f32 = 1.0,
    music_steps_opt: ?u32 = null,
    music_guidance_opt: ?f32 = null,
    music_seed: u64 = 0,
    music_scheduler: []const u8 = "euler",
    music_format: []const u8 = "pcm16",

    // Media generation (video)
    video_model_dir: ?[]const u8 = null,
    video_prompt: ?[]const u8 = null,
    video_out_path: ?[]const u8 = null,
    video_steps_opt: ?u32 = null,
    video_guidance_opt: ?f32 = null,
    video_seed: u64 = 0,
    video_scheduler: []const u8 = "euler",
    video_codec: []const u8 = "y4m",
    video_encode_backend: []const u8 = "auto",

    // Serve & memory budget
    serve_host: []const u8 = "0.0.0.0",
    serve_port: u16 = 8000,
    max_seq_len_opt: ?usize = null,
    max_active_seqs: usize = continuous_batch.DEFAULT_MAX_ACTIVE_SEQS,
    kv_cache_mode_opt: ?kv_conv_pager.KvCacheMode = null,
    moe_prefill_act: ?continuous_batch.MoePrefillAct = null,
    gpu_mem_util: f64 = 0.94,
    ram_budget_mb: usize = 0,
    moe_offload_pct: ?u8 = null,
    moe_offload_pct_explicit: bool = false,
    kv_resident_tokens: u32 = 0,
    kv_host_tokens: usize = 0,
    kv_o1_mode: kv_o1.KvO1Mode = .off,
    kv_o1_budget_tokens: u32 = 4096,
    host_embed_opt: ?bool = null,
    host_vision_opt: ?bool = null,
    cpu_tail_opt: ?bool = null,
    spill_dir: ?[]const u8 = null,
    moe_ssd_cache: ?[]const u8 = null,
    nvme_offload_dir: ?[]const u8 = null,
    speculator_mode: spec.SpeculatorMode = .auto,
    suffix_spec_mode: spec.SuffixSpecMode = .off,
    mtp_steps: spec.MtpStepsMode = .auto,
    mtp_steps_explicit: bool = false,
    no_vision: bool = false,
    lm_head_i8: bool = false,
    spotlight: bool = false,
    spotlight_head_path: ?[]const u8 = null,
    allow_no_engram: bool = false,
    mtp_model_spec: ?[]const u8 = null,
    dflash2_model_spec: ?[]const u8 = null,
    draft_model_spec: ?[]const u8 = null,
    solospec_adapter_spec: ?[]const u8 = null,
    solospec_lossy_topk: u32 = 0,
    solospec_litetree: spec.LiteTreeMode = .auto,
    solospec_block: spec.SoloSpecBlockMode = .auto,
    prof_mode: prof_mod.ProfMode = .off,
    // Opt-in default (.off) guarantees zero allocation, disk I/O, or probe overhead
    // unless enabled via --autotune <calibrate|bandit> or HIX2_AUTOTUNE.
    autotune_mode: live_autotune.AutotuneMode = .off,
    tune_cache_dir: ?[]const u8 = null,
    // weightle.ss GLP v1-v5 & ASP steering
    steer_file: ?[]const u8 = null,
    steer_alpha: ?f32 = null,
    steer_layers: ?[]const u8 = null,
    steer_allow_hook_mismatch: bool = false,
    capture_resid_dir: ?[]const u8 = null,
    // Persistent per-checkpoint MoE expert-activation profile (`hix2-expert-profile/1`)
    expert_profile: ?[]const u8 = null,
    expert_profile_save: ?[]const u8 = null,
    no_expert_profile_save: bool = false,
    // Offline `hix2 tune-experts` options
    tune_corpus_path: ?[]const u8 = null,
    tune_out_path: ?[]const u8 = null,
    tune_max_tokens: u32 = 64,
    // Test-time MoE Top-k Scaling + Token-Alpha Norm Rescaling (Ebing & Glavas, arXiv:2612.13386)
    moe_topk: ?u32 = null,
    moe_token_alpha: model_config.MoeTokenAlphaMode = .auto,
    moe_token_alpha_explicit: bool = false,
    moe_adaptive_skip: moe_adaptive_skip.MoeAdaptiveSkipMode = .off,

    // Test & bench suites
    run_smoke: bool = false,
    run_test_layer0: bool = false,
    run_test_decode: bool = false,
    run_contract: bool = false,
    run_test_prefill: bool = false,
    run_concurrency: bool = false,
    test_spec: bool = false,
    run_vision: bool = false,
    run_test_loader: bool = false,
    run_test_hf: bool = false,
    test_hf_repo: ?[]const u8 = null,
    run_test_server: bool = false,
    run_test_graphs: bool = false,
    run_test_p2p: bool = false,
    run_test_tp: bool = false,
    run_test_ebpf: bool = false,
    run_test_vpage: bool = false,
    run_test_kv_offload: bool = false,
    run_test_moe_offload: bool = false,
    run_test_hi2v5: bool = false,
    run_test_hi2v7: bool = false,
    run_test_deepseek_mxfp: bool = false,
    run_test_deepseek_mxfp_moe: bool = false,
    run_test_deepseek41: bool = false,
    run_test_deepseek41_trellismx: bool = false,
    run_test_deepseek_engram_mtp: bool = false,
    run_test_iq4: bool = false,
    run_test_fitq: bool = false,
    run_test_fitq2: bool = false,
    run_test_real_inkling2: bool = false,
    run_test_real_qwen4: bool = false,
    run_test_qwen4: bool = false,
    run_test_qwen4_e2e: bool = false,
    run_test_qwen4_vision: bool = false,
    run_test_qwen4_megakernel: bool = false,
    run_test_qwen4_tp: bool = false,
    run_test_lfm3: bool = false,
    run_test_mistral5: bool = false,
    run_test_mistral5_vision: bool = false,
    run_test_glimmer: bool = false,
    run_test_lean_attn: bool = false,
    run_test_vektor1: bool = false,

    run_bench_attn: bool = false,
    run_bench_decode_l3: bool = false,
    run_bench_sched: bool = false,
    run_bench_16k1k: bool = false,
    run_bench_lfm3: bool = false,
    run_bench_hi4: bool = false,
    run_bench_qwen4_kernels: bool = false,
    run_bench_mistral5_kernels: bool = false,
    run_bench_glimmer_kernels: bool = false,
    run_bench_deepseek41: bool = false,
    run_bench_deepseek41_kernels: bool = false,
    run_bench_deepseek41_mega: bool = false,
    run_bench_metal_media: bool = false,
    bench_profile: bool = false,

    // Test / bench parameters
    iters: u32 = 200,
    ref_path: ?[]const u8 = null,
    prefill_len: usize = 16384,
    prefill_chunk_opt: ?usize = null,
    prefill_chunk_explicit: bool = false,
    prefill_span_opt: ?usize = null,
    approx_prefill: bool = false,
    golden_dir: ?[]const u8 = null,
    lfm3_vision_dir: ?[]const u8 = null,
    lfm3_video_dir: ?[]const u8 = null,
    lfm3_audio_dir: ?[]const u8 = null,
    lfm3_speech_dir: ?[]const u8 = null,

    pub fn isServe(self: *const CliConfig) bool {
        return self.command == .serve;
    }

    pub fn validateServePrefillChunk(self: *const CliConfig, arch: model_config.ModelArch, out: anytype) !void {
        if (!self.isServe() or self.prefill_chunk_opt == null) return;
        if (arch == .deepseek41 or arch == .hy41 or arch == .qwen4_moe) return;
        try out.print("Error: --prefill-chunk is unsupported for {s} serving (supported on deepseek41, hy41, and qwen4_moe)\n", .{@tagName(arch)});
        return error.InvalidArgs;
    }

    pub fn validateServePrefillSpan(self: *const CliConfig, arch: model_config.ModelArch, out: anytype) !void {
        if (!self.isServe() or self.prefill_span_opt == null) return;
        if (arch == .deepseek41) return;
        try out.print("Error: --prefill-span is unsupported for {s} serving (supported on deepseek41)\n", .{@tagName(arch)});
        return error.InvalidArgs;
    }

    pub fn validateServeApproxPrefill(self: *const CliConfig, arch: model_config.ModelArch, out: anytype) !void {
        if (!self.isServe() or !self.approx_prefill) return;
        if (arch == .deepseek41) return;
        try out.print("Error: --approx-prefill is unsupported for {s} serving (supported on deepseek41)\n", .{@tagName(arch)});
        return error.InvalidArgs;
    }

    pub fn qualityOptions(self: *const CliConfig) ppl.Options {
        return .{
            .target_bpw = self.quality_target_bpw,
            .activation = self.quality_activation,
            .gate_tier = self.quality_gate_tier,
            .bootstrap_samples = self.quality_bootstrap,
            .min_tokens = self.quality_min_tokens,
        };
    }

    pub fn hasAnyTestSuite(self: *const CliConfig) bool {
        return self.run_smoke or self.run_test_layer0 or self.run_test_decode or
            self.run_contract or self.run_test_prefill or self.run_concurrency or
            self.test_spec or self.run_vision or self.run_test_loader or
            self.run_test_hf or self.run_test_server or self.run_test_graphs or
            self.run_test_p2p or self.run_test_tp or self.run_test_ebpf or
            self.run_test_vpage or self.run_test_kv_offload or self.run_test_moe_offload or
            self.run_test_hi2v5 or self.run_test_hi2v7 or self.run_test_deepseek_mxfp or self.run_test_deepseek_mxfp_moe or self.run_test_deepseek41 or self.run_test_deepseek41_trellismx or self.run_test_deepseek_engram_mtp or self.run_test_iq4 or self.run_test_fitq or self.run_test_fitq2 or self.run_test_real_inkling2 or self.run_test_real_qwen4 or
            self.run_test_qwen4 or self.run_test_qwen4_e2e or self.run_test_qwen4_vision or
            self.run_test_qwen4_megakernel or self.run_test_qwen4_tp or
            self.run_test_lfm3 or self.run_test_mistral5 or self.run_test_mistral5_vision or self.run_test_glimmer or self.run_test_lean_attn or self.run_test_vektor1;
    }

    pub fn hasAnyBenchSuite(self: *const CliConfig) bool {
        return self.run_bench_attn or self.run_bench_decode_l3 or
            self.run_bench_sched or self.run_bench_16k1k or self.run_bench_lfm3 or self.run_bench_hi4 or
            self.run_bench_qwen4_kernels or self.run_bench_mistral5_kernels or self.run_bench_glimmer_kernels or self.run_bench_deepseek41 or self.run_bench_deepseek41_kernels or self.run_bench_deepseek41_mega or self.run_bench_metal_media;
    }

    pub fn hasGpuAction(self: *const CliConfig) bool {
        return self.command == .serve or self.command == .quality or self.command == .@"tune-experts" or self.run_smoke or self.run_test_layer0 or
            self.run_test_decode or self.run_contract or self.run_test_prefill or
            self.run_concurrency or self.test_spec or self.run_vision or
            self.run_test_server or self.run_test_graphs or self.run_test_p2p or
            self.run_test_tp or self.run_test_ebpf or self.run_test_vpage or
            self.run_test_kv_offload or self.run_test_moe_offload or
            self.run_test_hi2v5 or self.run_test_hi2v7 or self.run_test_deepseek_mxfp or self.run_test_deepseek_mxfp_moe or self.run_test_deepseek41 or self.run_test_deepseek41_trellismx or self.run_test_deepseek_engram_mtp or self.run_test_iq4 or self.run_test_fitq or self.run_test_fitq2 or self.run_test_real_inkling2 or self.run_test_real_qwen4 or
            self.run_test_qwen4 or self.run_test_qwen4_e2e or self.run_test_qwen4_vision or
            self.run_test_qwen4_megakernel or self.run_test_qwen4_tp or
            self.run_test_lfm3 or self.run_test_mistral5 or self.run_test_mistral5_vision or self.run_test_glimmer or self.run_test_lean_attn or self.hasAnyBenchSuite();
    }

    pub fn shouldResolveModel(self: *const CliConfig) bool {
        if (self.model_spec == null) return false;
        return self.command == .serve or self.command == .@"tune-experts" or self.run_test_server or
            self.run_test_real_inkling2 or self.run_test_real_qwen4 or
            self.run_test_tp or self.run_test_lfm3 or self.run_test_mistral5 or self.run_test_deepseek_engram_mtp or self.run_bench_lfm3 or self.run_bench_deepseek41;
    }
};

fn parseBackendKind(s: []const u8) !hal.BackendKind {
    if (std.mem.eql(u8, s, "kfd")) return .kfd_aql;
    if (std.mem.eql(u8, s, "hip")) return .hip_thin;
    if (std.mem.eql(u8, s, "metal")) return .metal;
    if (std.mem.eql(u8, s, "vulkan")) return .vulkan;
    if (std.mem.eql(u8, s, "cpu")) return .cpu;
    return error.InvalidArgs;
}

pub fn parseKvO1Mode(raw: []const u8) ?kv_o1.KvO1Mode {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "off")) return .off;
    if (std.ascii.eqlIgnoreCase(t, "shadow")) return .shadow_observe;
    if (std.ascii.eqlIgnoreCase(t, "on")) return .active_fuse;
    return null;
}

fn parseKvCacheMode(s: []const u8) !?kv_conv_pager.KvCacheMode {
    if (std.mem.eql(u8, s, "auto")) return null;
    if (std.mem.eql(u8, s, "fp16")) return .fp16;
    if (std.mem.eql(u8, s, "int8")) return .int8_per32;
    if (std.mem.eql(u8, s, "hi2-8b")) return .hi2_8b;
    if (std.mem.eql(u8, s, "hi2-6b")) return .hi2_6b;
    if (std.mem.eql(u8, s, "hi2-5b")) return .hi2_5b;
    if (std.mem.eql(u8, s, "hi2-4b")) return .hi2_4b;
    if (std.mem.eql(u8, s, "hi4-kv")) return .hi4_kv;
    if (std.mem.eql(u8, s, "fp8-e4m3")) return .fp8_e4m3;
    if (std.mem.eql(u8, s, "fp8-e5m2")) return .fp8_e5m2;
    return error.InvalidArgs;
}

fn parseMoeAct(s: []const u8) !continuous_batch.MoePrefillAct {
    if (std.mem.eql(u8, s, "a8") or std.mem.eql(u8, s, "int8")) return .int8;
    if (std.mem.eql(u8, s, "a16") or std.mem.eql(u8, s, "fp16")) return .fp16;
    return error.InvalidArgs;
}

fn parseIntRange(comptime T: type, s: []const u8, min_v: T, max_v: T) !T {
    const parsed = std.fmt.parseInt(T, s, 10) catch return error.InvalidArgs;
    if (parsed < min_v or parsed > max_v) return error.InvalidArgs;
    return parsed;
}

fn parseFloatRange(s: []const u8, min_v: f64, max_v: f64) !f64 {
    const parsed = std.fmt.parseFloat(f64, s) catch return error.InvalidArgs;
    if (!std.math.isFinite(parsed) or parsed < min_v or parsed > max_v) return error.InvalidArgs;
    return parsed;
}

pub const FlagEq = struct {
    flag: []const u8,
    eq_val: ?[]const u8,
};

pub fn splitFlagEq(arg: []const u8) FlagEq {
    if (std.mem.startsWith(u8, arg, "--")) {
        if (std.mem.indexOfScalar(u8, arg, '=')) |idx| {
            return .{ .flag = arg[0..idx], .eq_val = arg[idx + 1 ..] };
        }
    }
    return .{ .flag = arg, .eq_val = null };
}

pub const AutotuneCliOpts = struct {
    // Opt-in default (.off) guarantees zero allocation, disk I/O, or probe overhead
    // unless enabled via --autotune <calibrate|bandit> or HIX2_AUTOTUNE.
    autotune_mode: live_autotune.AutotuneMode = .off,
    tune_cache_dir: ?[]const u8 = null,
};

pub const AUTOTUNE_HELP_LINES: []const u8 =
    \\  --autotune <off|calibrate|bandit> Opt-in pre-compiled variant autotuner (env: HIX2_AUTOTUNE, default: off)
    \\  --tune-cache-dir <path>           Autotune SKU JSON cache directory (env: HIX2_TUNE_CACHE_DIR, default: ~/.cache/hix2)
    \\
;

fn isKnownOption(s: []const u8) bool {
    const sp = splitFlagEq(s);
    if (std.mem.eql(u8, sp.flag, "--preset")) return true;
    const known = [_][]const u8{
        "-h",                          "--help",                   "--model",
        "--revision",                  "--cache-dir",              "--hf-token",
        "--offline",                   "--tokenizer",              "--gpus",
        "--tp",                        "--pp",                     "--pp-splits",
        "--pd-local",                  "--pd-threshold-tokens",    "--arch",
        "--pd-transport",              "--backend",                "--cpu-isa",
        "--cpu-threads",               "--hsaco-dir",              "--sdma",
        "--no-sdma",                   "--decode-qos",             "--p2p",
        "--p2p-cached",                "--wmma",                   "--no-wmma",
        "--host",                      "--port",                   "--served-model-name",
        "--max-seq-len",               "--max-active-seqs",        "--kv-cache",
        "--moe-act",                   "--kv-resident",            "--kv-host-tokens",
        "--kv-o1",                     "--kv-o1-budget",           "--gpu-memory-utilization",
        "--ram-budget-mb",             "--moe-offload-pct",        "--spill-dir",
        "--moe-ssd-cache",             "--nvme-offload",           "--speculator",
        "--spec-suffix",               "--mtp-steps",              "--no-vision",
        "--lm-head-i8",                "--spotlight",              "--spotlight-head",
        "--allow-no-engram",           "--mtp-model",              "--dflash2-model",
        "--draft-model",               "--solospec-adapter",       "--solospec-lossy-topk",
        "--solospec-litetree",         "--solospec-block",         "--prune-safetensors",
        "--iters",                     "--ref",                    "--prefill-len",
        "--prefill-chunk",             "--prefill-span",           "--approx-prefill",
        "--golden-dir",                "--vision-golden-dir",      "--video-golden-dir",
        "--audio-golden-dir",          "--speech-golden-dir",      "--profile",
        "--autotune",                  "--tune-cache-dir",         "--base",
        "--quant",                     "--text",                   "--max-tokens",
        "--out",                       "--target-bpw",             "--activation",
        "--gate-tier",                 "--bootstrap",              "--min-tokens",
        "--steer-file",                "--steer-alpha",            "--steer-layers",
        "--steer-allow-hook-mismatch", "--capture-resid-dir",      "--host-embed",
        "--no-host-embed",             "--host-vision",            "--no-host-vision",
        "--cpu-tail",                  "--no-cpu-tail",            "--expert-profile",
        "--expert-profile-save",       "--no-expert-profile-save", "--corpus",
        "--moe-topk",                  "--moe-token-alpha",        "--moe-adaptive-skip",
        "--url",                       "--spotlight-url",          "--write",
        "--force",                     "--prompt",                 "--duration",
        "--steps",                     "--guidance",               "--seed",
        "--scheduler",                 "--format",                 "--codec",
        "--encode-backend",
    };
    for (known) |opt| {
        if (std.mem.eql(u8, sp.flag, opt)) return true;
    }
    return false;
}

pub fn takeOptionValue(opt: []const u8, eq_val: ?[]const u8, arg_it: anytype, out: anytype) ![]const u8 {
    if (eq_val) |v| return v;
    const val = arg_it.next() orelse {
        try out.print("Error: missing value for {s}\n", .{opt});
        return error.InvalidArgs;
    };
    if (isKnownOption(val)) {
        try out.print("Error: missing value for {s} (got option '{s}'; use {s}=<value> for dash-prefixed values)\n", .{ opt, splitFlagEq(val).flag, opt });
        return error.InvalidArgs;
    }
    return val;
}

pub fn parseAutotuneServeFlag(opts: *AutotuneCliOpts, arg: []const u8, arg_it: anytype, out: anytype) !bool {
    const sp = splitFlagEq(arg);
    if (std.mem.eql(u8, sp.flag, "--autotune")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        opts.autotune_mode = live_autotune.parseMode(raw) orelse {
            try out.print("Error: unknown --autotune '{s}' (expected off, calibrate, or bandit)\n", .{raw});
            return error.InvalidArgs;
        };
        return true;
    }
    if (std.mem.eql(u8, sp.flag, "--tune-cache-dir")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (raw.len == 0) {
            try out.print("Error: --tune-cache-dir requires a non-empty path\n", .{});
            return error.InvalidArgs;
        }
        opts.tune_cache_dir = raw;
        return true;
    }
    return false;
}

pub fn parseAutotuneServeArgs(argv: []const []const u8, out: anytype) !AutotuneCliOpts {
    var opts = AutotuneCliOpts{};
    var it = SliceArgIter{ .items = argv };
    while (it.next()) |arg| {
        if (try parseAutotuneServeFlag(&opts, arg, &it, out)) continue;
    }
    return opts;
}

/// Apply the 6 minimal runtime env vars (`CLI flags override env`).
/// HuggingFace Hub standard vars (`HF_HOME`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`,
/// `HF_ENDPOINT`) are read by `hf_hub.zig`.
pub fn applyEnv(c: *CliConfig, em: anytype) !void {
    if (util_mod.env.getModel(em)) |v| c.model_spec = v;
    if (util_mod.env.getHost(em)) |v| c.serve_host = v;
    if (try util_mod.env.getPort(em)) |v| c.serve_port = v;
    if (util_mod.env.getGpus(em)) |v| c.gpus_csv = v;
    if (util_mod.env.getHsacoDir(em)) |v| c.hsaco_dir_opt = v;
    if (util_mod.env.isHfHubOffline(em)) c.offline_mode = true;
    c.sdma_enabled = util_mod.env.isSdmaEnabledFromMap(em);
    if (em.get(util_mod.env.Names.sdma) != null) c.sdma_explicit = true;
    if (try util_mod.env.getMoeTopk(em)) |v| c.moe_topk = v;
    if (util_mod.env.getMoeTokenAlphaRaw(em)) |raw| {
        c.moe_token_alpha = model_config.parseMoeTokenAlphaMode(raw) orelse return error.InvalidArgs;
        c.moe_token_alpha_explicit = true;
    }
}

fn isTestSuiteName(s: []const u8) bool {
    const suites = [_][]const u8{
        "smoke",               "layer0",            "decode",     "contract",
        "prefill",             "concurrency",       "spec",       "vision",
        "loader",              "hf",                "server",     "graphs",
        "p2p",                 "tp",                "ebpf",       "vpage",
        "kv-offload",          "moe-offload",       "hi2v5",      "hi2-v7",
        "deepseek-mxfp",       "iq4",               "fitq",       "fitq2",
        "real-inkling2",       "real-qwen4",        "qwen4",      "qwen4-e2e",
        "qwen4-vision",        "qwen4-megakernel",  "qwen4-tp",   "lfm3",
        "mistral5",            "mistral5-vision",   "glimmer",    "lean-attn",
        "vektor1",             "deepseek-mxfp-moe", "deepseek41", "deepseek41-trellismx",
        "deepseek-engram-mtp",
    };
    for (suites) |name| {
        if (std.mem.eql(u8, s, name)) return true;
    }
    return false;
}

fn applyTestSuite(c: *CliConfig, name: []const u8) bool {
    if (std.mem.eql(u8, name, "smoke")) {
        c.run_smoke = true;
    } else if (std.mem.eql(u8, name, "layer0")) {
        c.run_test_layer0 = true;
    } else if (std.mem.eql(u8, name, "decode")) {
        c.run_test_decode = true;
    } else if (std.mem.eql(u8, name, "contract")) {
        c.run_contract = true;
    } else if (std.mem.eql(u8, name, "prefill")) {
        c.run_test_prefill = true;
    } else if (std.mem.eql(u8, name, "concurrency")) {
        c.run_concurrency = true;
    } else if (std.mem.eql(u8, name, "spec")) {
        c.test_spec = true;
    } else if (std.mem.eql(u8, name, "vision")) {
        c.run_vision = true;
    } else if (std.mem.eql(u8, name, "loader")) {
        c.run_test_loader = true;
    } else if (std.mem.eql(u8, name, "hf")) {
        c.run_test_hf = true;
    } else if (std.mem.eql(u8, name, "server")) {
        c.run_test_server = true;
    } else if (std.mem.eql(u8, name, "graphs")) {
        c.run_test_graphs = true;
    } else if (std.mem.eql(u8, name, "p2p")) {
        c.run_test_p2p = true;
    } else if (std.mem.eql(u8, name, "tp")) {
        c.run_test_tp = true;
    } else if (std.mem.eql(u8, name, "ebpf")) {
        c.run_test_ebpf = true;
    } else if (std.mem.eql(u8, name, "vpage")) {
        c.run_test_vpage = true;
    } else if (std.mem.eql(u8, name, "kv-offload")) {
        c.run_test_kv_offload = true;
    } else if (std.mem.eql(u8, name, "moe-offload")) {
        c.run_test_moe_offload = true;
    } else if (std.mem.eql(u8, name, "hi2v5")) {
        c.run_test_hi2v5 = true;
    } else if (std.mem.eql(u8, name, "hi2-v7")) {
        c.run_test_hi2v7 = true;
    } else if (std.mem.eql(u8, name, "deepseek-mxfp")) {
        c.run_test_deepseek_mxfp = true;
    } else if (std.mem.eql(u8, name, "deepseek-mxfp-moe")) {
        c.run_test_deepseek_mxfp_moe = true;
    } else if (std.mem.eql(u8, name, "deepseek41")) {
        c.run_test_deepseek41 = true;
    } else if (std.mem.eql(u8, name, "deepseek41-trellismx")) {
        c.run_test_deepseek41_trellismx = true;
    } else if (std.mem.eql(u8, name, "deepseek-engram-mtp")) {
        c.run_test_deepseek_engram_mtp = true;
    } else if (std.mem.eql(u8, name, "iq4")) {
        c.run_test_iq4 = true;
    } else if (std.mem.eql(u8, name, "fitq")) {
        c.run_test_fitq = true;
    } else if (std.mem.eql(u8, name, "fitq2")) {
        c.run_test_fitq2 = true;
    } else if (std.mem.eql(u8, name, "real-inkling2")) {
        c.run_test_real_inkling2 = true;
    } else if (std.mem.eql(u8, name, "real-qwen4")) {
        c.run_test_real_qwen4 = true;
    } else if (std.mem.eql(u8, name, "qwen4")) {
        c.run_test_qwen4 = true;
    } else if (std.mem.eql(u8, name, "qwen4-e2e")) {
        c.run_test_qwen4_e2e = true;
    } else if (std.mem.eql(u8, name, "qwen4-vision")) {
        c.run_test_qwen4_vision = true;
    } else if (std.mem.eql(u8, name, "qwen4-megakernel")) {
        c.run_test_qwen4_megakernel = true;
    } else if (std.mem.eql(u8, name, "qwen4-tp")) {
        c.run_test_qwen4_tp = true;
    } else if (std.mem.eql(u8, name, "lfm3")) {
        c.run_test_lfm3 = true;
    } else if (std.mem.eql(u8, name, "mistral5")) {
        c.run_test_mistral5 = true;
    } else if (std.mem.eql(u8, name, "mistral5-vision")) {
        c.run_test_mistral5_vision = true;
    } else if (std.mem.eql(u8, name, "glimmer")) {
        c.run_test_glimmer = true;
    } else if (std.mem.eql(u8, name, "lean-attn")) {
        c.run_test_lean_attn = true;
    } else if (std.mem.eql(u8, name, "vektor1")) {
        c.run_test_vektor1 = true;
    } else {
        return false;
    }
    return true;
}

fn applyBenchSuite(c: *CliConfig, name: []const u8) bool {
    if (std.mem.eql(u8, name, "attn")) {
        c.run_bench_attn = true;
    } else if (std.mem.eql(u8, name, "decode-l3")) {
        c.run_bench_decode_l3 = true;
    } else if (std.mem.eql(u8, name, "sched")) {
        c.run_bench_sched = true;
    } else if (std.mem.eql(u8, name, "16k1k")) {
        c.run_bench_16k1k = true;
    } else if (std.mem.eql(u8, name, "lfm3")) {
        c.run_bench_lfm3 = true;
    } else if (std.mem.eql(u8, name, "hi4") or std.mem.eql(u8, name, "hi4-v2")) {
        c.run_bench_hi4 = true;
    } else if (std.mem.eql(u8, name, "qwen4-kernels")) {
        c.run_bench_qwen4_kernels = true;
    } else if (std.mem.eql(u8, name, "mistral5-kernels")) {
        c.run_bench_mistral5_kernels = true;
    } else if (std.mem.eql(u8, name, "glimmer-kernels")) {
        c.run_bench_glimmer_kernels = true;
    } else if (std.mem.eql(u8, name, "deepseek41")) {
        c.run_bench_deepseek41 = true;
    } else if (std.mem.eql(u8, name, "deepseek41-kernels")) {
        c.run_bench_deepseek41_kernels = true;
    } else if (std.mem.eql(u8, name, "deepseek41-mega")) {
        c.run_bench_deepseek41_mega = true;
    } else if (std.mem.eql(u8, name, "metal-media")) {
        c.run_bench_metal_media = true;
    } else {
        return false;
    }
    return true;
}

fn parseCommandToken(s: []const u8) ?Command {
    if (std.mem.eql(u8, s, "serve")) return .serve;
    if (std.mem.eql(u8, s, "router")) return .router;
    if (std.mem.eql(u8, s, "pack")) return .pack;
    if (std.mem.eql(u8, s, "test")) return .@"test";
    if (std.mem.eql(u8, s, "bench")) return .bench;
    if (std.mem.eql(u8, s, "quality")) return .quality;
    if (std.mem.eql(u8, s, "tune-experts")) return .@"tune-experts";
    if (std.mem.eql(u8, s, "init-config")) return .@"init-config";
    if (std.mem.eql(u8, s, "music")) return .music;
    if (std.mem.eql(u8, s, "video")) return .video;
    return null;
}

fn parseCommonOption(c: *CliConfig, arg: []const u8, arg_it: anytype, cli_model_seen: *bool, out: anytype) !bool {
    const sp = splitFlagEq(arg);
    if (std.mem.eql(u8, sp.flag, "--model")) {
        c.model_spec = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        cli_model_seen.* = true;
    } else if (std.mem.eql(u8, sp.flag, "--revision")) {
        c.revision_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--cache-dir")) {
        c.cache_dir_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--hf-token")) {
        c.hf_token_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--offline")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.offline_mode = true;
    } else if (std.mem.eql(u8, sp.flag, "--tokenizer")) {
        c.tokenizer_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--gpus")) {
        c.gpus_csv = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--tp")) {
        const raw_tp = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const tp = std.fmt.parseInt(u32, raw_tp, 10) catch {
            try out.print("Error: invalid --tp value '{s}' (expected 1..{d})\n", .{ raw_tp, tp_policy.MAX_TP_WORLD });
            return error.InvalidArgs;
        };
        tp_policy.validateTpWorld(tp) catch {
            try out.print("Error: --tp must be in 1..{d} (got {d})\n", .{ tp_policy.MAX_TP_WORLD, tp });
            return error.InvalidArgs;
        };
        c.tp_world_opt = tp;
    } else if (std.mem.eql(u8, sp.flag, "--pp")) {
        const raw_pp = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const pp = std.fmt.parseInt(u32, raw_pp, 10) catch {
            try out.print("Error: invalid --pp value '{s}' (expected 1..{d})\n", .{ raw_pp, pp_plan.MAX_PP_WORLD });
            return error.InvalidArgs;
        };
        if (pp == 0 or pp > pp_plan.MAX_PP_WORLD) {
            try out.print("Error: --pp must be in 1..{d} (got {d})\n", .{ pp_plan.MAX_PP_WORLD, pp });
            return error.InvalidArgs;
        }
        c.pp_world = pp;
    } else if (std.mem.eql(u8, sp.flag, "--pp-splits")) {
        const raw_sp = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (std.mem.trim(u8, raw_sp, " \t").len == 0) {
            try out.print("Error: --pp-splits requires a non-empty comma-separated list of layer counts\n", .{});
            return error.InvalidArgs;
        }
        c.pp_splits_csv = raw_sp;
    } else if (std.mem.eql(u8, sp.flag, "--pd-local")) {
        c.pd_local = true;
    } else if (std.mem.eql(u8, sp.flag, "--pd-transport")) {
        const raw_tr = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.pd_transport = pd_transport.PdTransportKind.parse(raw_tr) catch {
            try out.print(
                "Error: unknown --pd-transport '{s}' (expected auto, local-sdma, rdma-dmabuf, zcrx-dmabuf, homa, or tcp-uring)\n",
                .{raw_tr},
            );
            return error.InvalidArgs;
        };
        if (c.pd_transport.isNetwork()) {
            try pd_transport_common.warnExperimental(out, c.pd_transport);
            const caps = pd_transport.probeCapabilities();
            if (!c.pd_transport.isAvailableOnHost(caps)) {
                try out.print(
                    "Error: --pd-transport {s} is unsupported on this host (no silent fallback)\n",
                    .{c.pd_transport.cliName()},
                );
            } else {
                try out.print(
                    "Error: --pd-transport {s} requires multi-node peer handshake (not yet wired into serve; no silent fallback)\n",
                    .{c.pd_transport.cliName()},
                );
            }
            return error.InvalidArgs;
        }
    } else if (std.mem.eql(u8, sp.flag, "--pd-threshold-tokens")) {
        const raw_thr = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.pd_threshold_tokens = std.fmt.parseInt(u64, raw_thr, 10) catch {
            try out.print("Error: --pd-threshold-tokens must be a non-negative integer (got '{s}')\n", .{raw_thr});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--arch")) {
        c.gpu_arch_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--backend")) {
        c.backend_kind = try parseBackendKind(try takeOptionValue(sp.flag, sp.eq_val, arg_it, out));
    } else if (std.mem.eql(u8, sp.flag, "--cpu-isa")) {
        const raw_isa = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.cpu_isa_opt = cpu_isa.parseCpuIsa(raw_isa) catch {
            try out.print("Error: unknown --cpu-isa '{s}' (expected auto, scalar, avx2, or avx512)\n", .{raw_isa});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--cpu-threads")) {
        const raw_thr = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.cpu_threads = std.fmt.parseInt(usize, raw_thr, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--hsaco-dir")) {
        c.hsaco_dir_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--sdma")) {
        c.sdma_explicit = true;
        if (sp.eq_val) |v| {
            if (std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "no")) {
                c.sdma_enabled = false;
            } else if (std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true") or std.ascii.eqlIgnoreCase(v, "on") or std.ascii.eqlIgnoreCase(v, "yes")) {
                c.sdma_enabled = true;
            } else {
                try out.print("Error: invalid --sdma value '{s}' (expected 0|1|true|false)\n", .{v});
                return error.InvalidArgs;
            }
        } else {
            c.sdma_enabled = true;
        }
    } else if (std.mem.eql(u8, sp.flag, "--no-sdma")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.sdma_enabled = false;
        c.sdma_explicit = true;
    } else if (std.mem.eql(u8, sp.flag, "--decode-qos")) {
        const raw_qos = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const parsed_qos = parseDecodeQosMode(raw_qos) orelse {
            try out.print("Error: unknown --decode-qos '{s}' (expected auto, on, or off)\n", .{raw_qos});
            return error.InvalidArgs;
        };
        if (parsed_qos != .off) {
            try out.print("Error: --decode-qos {s} requires dedicated decode/prefill queues (serve wiring pending; omit or pass --decode-qos off)\n", .{raw_qos});
            return error.InvalidArgs;
        }
        c.decode_qos_mode = parsed_qos;
    } else if (std.mem.eql(u8, sp.flag, "--p2p")) {
        const raw_p2p = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.p2p_mode_opt = util_mod.env.parseP2pMode(raw_p2p) orelse {
            try out.print("Error: unknown --p2p '{s}' (expected auto, on, or off)\n", .{raw_p2p});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--p2p-cached")) {
        const raw_p2p_cached = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (std.ascii.eqlIgnoreCase(raw_p2p_cached, "auto")) {
            c.p2p_cached_mode = .auto;
        } else if (std.ascii.eqlIgnoreCase(raw_p2p_cached, "on")) {
            c.p2p_cached_mode = .on;
        } else if (std.ascii.eqlIgnoreCase(raw_p2p_cached, "off")) {
            c.p2p_cached_mode = .off;
        } else {
            try out.print("Error: unknown --p2p-cached '{s}' (expected auto, on, or off)\n", .{raw_p2p_cached});
            return error.InvalidArgs;
        }
    } else if (std.mem.eql(u8, sp.flag, "--wmma")) {
        const raw_wmma = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.wmma_mode = util_mod.common.parseWmmaMode(raw_wmma) orelse {
            try out.print("Error: unknown --wmma '{s}' (expected auto, on, or off)\n", .{raw_wmma});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--no-wmma")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.wmma_mode = .off;
    } else if (std.mem.eql(u8, sp.flag, "--host-embed")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.host_embed_opt = true;
    } else if (std.mem.eql(u8, sp.flag, "--no-host-embed")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.host_embed_opt = false;
    } else if (std.mem.eql(u8, sp.flag, "--host-vision")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.host_vision_opt = true;
    } else if (std.mem.eql(u8, sp.flag, "--no-host-vision")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.host_vision_opt = false;
    } else if (std.mem.eql(u8, sp.flag, "--cpu-tail")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.cpu_tail_opt = true;
    } else if (std.mem.eql(u8, sp.flag, "--no-cpu-tail")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.cpu_tail_opt = false;
    } else {
        return false;
    }
    return true;
}

fn parseServeOption(c: *CliConfig, arg: []const u8, arg_it: anytype, out: anytype) !bool {
    const sp = splitFlagEq(arg);
    if (std.mem.eql(u8, sp.flag, "--host")) {
        c.serve_host = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--port")) {
        const raw_port = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.serve_port = std.fmt.parseInt(u16, raw_port, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--served-model-name")) {
        c.served_model_name_opt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--max-seq-len")) {
        c.max_seq_len_opt = try parseIntRange(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 128, std.math.maxInt(usize));
    } else if (std.mem.eql(u8, sp.flag, "--prefill-chunk")) {
        c.prefill_chunk_opt = try parseIntRange(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 32, 4096);
        c.prefill_chunk_explicit = true;
    } else if (std.mem.eql(u8, sp.flag, "--prefill-span")) {
        c.prefill_span_opt = try parseIntRange(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 0, 16);
    } else if (std.mem.eql(u8, sp.flag, "--approx-prefill")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.approx_prefill = true;
    } else if (std.mem.eql(u8, sp.flag, "--max-active-seqs")) {
        c.max_active_seqs = try parseIntRange(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 1, continuous_batch.MAX_ACTIVE_SEQS_LIMIT);
    } else if (std.mem.eql(u8, sp.flag, "--kv-cache")) {
        const kv = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const parsed = parseKvCacheMode(kv) catch {
            try out.print("Error: unknown --kv-cache '{s}' (expected auto, fp16, int8, fp8-e4m3, fp8-e5m2, hi2-8b, hi2-6b, hi2-5b, hi2-4b, or hi4-kv)\n", .{kv});
            return error.InvalidArgs;
        };
        c.kv_cache_mode_opt = parsed;
    } else if (std.mem.eql(u8, sp.flag, "--moe-act")) {
        const ma = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.moe_prefill_act = parseMoeAct(ma) catch {
            try out.print("Error: unknown --moe-act '{s}' (expected a8 or a16)\n", .{ma});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--gpu-memory-utilization")) {
        c.gpu_mem_util = try parseFloatRange(try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 0.10, 0.98);
    } else if (std.mem.eql(u8, sp.flag, "--kv-resident")) {
        const raw_kr = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.kv_resident_tokens = std.fmt.parseInt(u32, raw_kr, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--kv-host-tokens")) {
        const raw_kh = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.kv_host_tokens = std.fmt.parseInt(usize, raw_kh, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--kv-o1")) {
        const raw_ko = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.kv_o1_mode = parseKvO1Mode(raw_ko) orelse {
            try out.print("Error: unknown --kv-o1 '{s}' (expected off, shadow, or on)\n", .{raw_ko});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--kv-o1-budget")) {
        const raw_kb = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.kv_o1_budget_tokens = parseIntRange(u32, raw_kb, kv_o1.KvO1EngineOptions.MIN_TIER0_BUDGET_TOKENS, 1_048_576) catch {
            try out.print("Error: invalid --kv-o1-budget '{s}' (expected integer {d}..1048576)\n", .{
                raw_kb,
                kv_o1.KvO1EngineOptions.MIN_TIER0_BUDGET_TOKENS,
            });
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--ram-budget-mb")) {
        const raw_ram = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.ram_budget_mb = std.fmt.parseInt(usize, raw_ram, 10) catch return error.InvalidArgs;
    } else if (std.mem.eql(u8, sp.flag, "--moe-offload-pct")) {
        c.moe_offload_pct = try parseIntRange(u8, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 0, 100);
        c.moe_offload_pct_explicit = true;
    } else if (std.mem.eql(u8, sp.flag, "--spill-dir")) {
        c.spill_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--moe-ssd-cache")) {
        c.moe_ssd_cache = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--nvme-offload")) {
        c.nvme_offload_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--speculator")) {
        const sm_s = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.speculator_mode = spec.parseSpeculatorMode(sm_s) catch {
            try out.print("Error: unknown --speculator '{s}' (expected auto, mtp, dflash2, dspark, solospec, dspine, dspine2, or none)\n", .{sm_s});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--spec-suffix")) {
        const ss_s = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.suffix_spec_mode = spec.parseSuffixSpecMode(ss_s) catch {
            try out.print("Error: unknown --spec-suffix '{s}' (expected auto, on, or off)\n", .{ss_s});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--mtp-steps")) {
        const ms_s = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.mtp_steps = if (c.command == .serve and std.mem.eql(u8, ms_s, "4"))
            .k4
        else if (c.command == .serve and std.mem.eql(u8, ms_s, "5"))
            .k5
        else
            spec.parseMtpStepsMode(ms_s) catch {
                try out.print("Error: unknown --mtp-steps '{s}' (expected auto, 1, 2, 3, 4, or 5 with the V620 preset)\n", .{ms_s});
                return error.InvalidArgs;
            };
        c.mtp_steps_explicit = true;
    } else if (std.mem.eql(u8, sp.flag, "--no-vision")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.no_vision = true;
    } else if (std.mem.eql(u8, sp.flag, "--lm-head-i8")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.lm_head_i8 = true;
    } else if (std.mem.eql(u8, sp.flag, "--spotlight")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.spotlight = true;
    } else if (std.mem.eql(u8, sp.flag, "--spotlight-head")) {
        const raw_sh = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (raw_sh.len == 0) {
            try out.print("Error: --spotlight-head requires a non-empty safetensors path\n", .{});
            return error.InvalidArgs;
        }
        c.spotlight_head_path = raw_sh;
    } else if (std.mem.eql(u8, sp.flag, "--allow-no-engram")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.allow_no_engram = true;
    } else if (std.mem.eql(u8, sp.flag, "--mtp-model")) {
        c.mtp_model_spec = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--dflash2-model")) {
        c.dflash2_model_spec = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--draft-model")) {
        c.draft_model_spec = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--solospec-adapter")) {
        c.solospec_adapter_spec = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--solospec-lossy-topk")) {
        c.solospec_lossy_topk = try parseIntRange(u32, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 0, 64);
    } else if (std.mem.eql(u8, sp.flag, "--solospec-litetree")) {
        const lt_s = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.solospec_litetree = spec.parseLiteTreeMode(lt_s) orelse {
            try out.print("Error: unknown --solospec-litetree '{s}' (expected auto, on, or off)\n", .{lt_s});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--solospec-block")) {
        const bk_s = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.solospec_block = spec.parseSoloSpecBlockMode(bk_s) orelse {
            try out.print("Error: unknown --solospec-block '{s}' (expected auto, 4, 6, 8, 16, or 32)\n", .{bk_s});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--profile")) {
        const pm_s = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.prof_mode = prof_mod.parseProfModeStr(pm_s) orelse {
            try out.print("Error: unknown --profile '{s}' (expected off, step, phase, or full)\n", .{pm_s});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--prune-safetensors")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.prune_safetensors = true;
    } else if (std.mem.eql(u8, sp.flag, "--steer-file")) {
        const raw_sf = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (raw_sf.len == 0) {
            try out.print("Error: --steer-file requires a non-empty GGUF path\n", .{});
            return error.InvalidArgs;
        }
        c.steer_file = raw_sf;
    } else if (std.mem.eql(u8, sp.flag, "--capture-resid-dir")) {
        const raw_cd = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (raw_cd.len == 0) {
            try out.print("Error: --capture-resid-dir requires a non-empty directory path\n", .{});
            return error.InvalidArgs;
        }
        c.capture_resid_dir = raw_cd;
    } else if (std.mem.eql(u8, sp.flag, "--expert-profile")) {
        const raw_ep = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (raw_ep.len == 0) {
            try out.print("Error: --expert-profile requires a non-empty JSON path\n", .{});
            return error.InvalidArgs;
        }
        c.expert_profile = raw_ep;
    } else if (std.mem.eql(u8, sp.flag, "--expert-profile-save")) {
        const raw_eps = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (raw_eps.len == 0) {
            try out.print("Error: --expert-profile-save requires a non-empty JSON path\n", .{});
            return error.InvalidArgs;
        }
        c.expert_profile_save = raw_eps;
    } else if (std.mem.eql(u8, sp.flag, "--no-expert-profile-save")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.no_expert_profile_save = true;
    } else if (std.mem.eql(u8, sp.flag, "--steer-alpha")) {
        const raw_sa = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const parsed_f = std.fmt.parseFloat(f32, raw_sa) catch {
            try out.print("Error: invalid --steer-alpha '{s}' (expected finite float)\n", .{raw_sa});
            return error.InvalidArgs;
        };
        if (!std.math.isFinite(parsed_f)) {
            try out.print("Error: --steer-alpha must be finite (got '{s}')\n", .{raw_sa});
            return error.InvalidArgs;
        }
        c.steer_alpha = parsed_f;
    } else if (std.mem.eql(u8, sp.flag, "--steer-layers")) {
        const raw_sl = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (std.mem.trim(u8, raw_sl, " \t\r\n").len == 0) {
            try out.print("Error: --steer-layers requires a non-empty layer spec (e.g. 12-24 or 10,12,14)\n", .{});
            return error.InvalidArgs;
        }
        c.steer_layers = raw_sl;
    } else if (std.mem.eql(u8, sp.flag, "--steer-allow-hook-mismatch")) {
        if (sp.eq_val != null) return error.InvalidArgs;
        c.steer_allow_hook_mismatch = true;
    } else if (std.mem.eql(u8, sp.flag, "--moe-topk")) {
        const raw_mt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.moe_topk = parseIntRange(u32, raw_mt, 1, model_config.MAX_MOE_TOPK_SUPPORTED) catch {
            try out.print("Error: invalid --moe-topk '{s}' (expected integer 1..{d})\n", .{ raw_mt, model_config.MAX_MOE_TOPK_SUPPORTED });
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--moe-token-alpha")) {
        const raw_ta = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.moe_token_alpha = model_config.parseMoeTokenAlphaMode(raw_ta) orelse {
            try out.print("Error: unknown --moe-token-alpha '{s}' (expected auto, on, or off)\n", .{raw_ta});
            return error.InvalidArgs;
        };
        c.moe_token_alpha_explicit = true;
    } else if (std.mem.eql(u8, sp.flag, "--moe-adaptive-skip")) {
        const raw_as = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.moe_adaptive_skip = moe_adaptive_skip.parseMode(raw_as) orelse {
            try out.print("Error: unknown --moe-adaptive-skip '{s}' (expected off or auto)\n", .{raw_as});
            return error.InvalidArgs;
        };
    } else {
        var at_opts = AutotuneCliOpts{
            .autotune_mode = c.autotune_mode,
            .tune_cache_dir = c.tune_cache_dir,
        };
        if (try parseAutotuneServeFlag(&at_opts, arg, arg_it, out)) {
            c.autotune_mode = at_opts.autotune_mode;
            c.tune_cache_dir = at_opts.tune_cache_dir;
            return true;
        }
        return false;
    }
    return true;
}

fn parseQualityOption(c: *CliConfig, arg: []const u8, arg_it: anytype, out: anytype) !bool {
    const sp = splitFlagEq(arg);
    if (std.mem.eql(u8, sp.flag, "--base")) {
        c.quality_base_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--quant")) {
        c.quality_quant_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--text")) {
        c.quality_text_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
    } else if (std.mem.eql(u8, sp.flag, "--max-tokens")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const parsed = std.fmt.parseInt(usize, raw, 10) catch {
            try out.print("Error: invalid --max-tokens '{s}' (expected integer >= 2)\n", .{raw});
            return error.InvalidArgs;
        };
        if (parsed < 2) {
            try out.print("Error: --max-tokens must be >= 2 (got {d})\n", .{parsed});
            return error.InvalidArgs;
        }
        c.quality_max_tokens_opt = parsed;
    } else if (std.mem.eql(u8, sp.flag, "--out")) {
        const path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        if (path.len == 0) {
            try out.print("Error: --out requires a non-empty path\n", .{});
            return error.InvalidArgs;
        }
        c.quality_out_path = path;
    } else if (std.mem.eql(u8, sp.flag, "--target-bpw")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.quality_target_bpw = ppl.TargetBpw.parse(raw) catch {
            try out.print("Error: unknown --target-bpw '{s}' (expected 2.75 or 3.0)\n", .{raw});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--activation")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.quality_activation = ppl.Activation.parse(raw) catch {
            try out.print("Error: unknown --activation '{s}' (expected a16 or a8)\n", .{raw});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--gate-tier")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        c.quality_gate_tier = ppl.GateTier.parse(raw) catch {
            try out.print("Error: unknown --gate-tier '{s}' (expected production or near)\n", .{raw});
            return error.InvalidArgs;
        };
    } else if (std.mem.eql(u8, sp.flag, "--bootstrap")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const parsed = std.fmt.parseInt(usize, raw, 10) catch {
            try out.print("Error: invalid --bootstrap '{s}' (expected integer 1..1000000)\n", .{raw});
            return error.InvalidArgs;
        };
        if (parsed < 1 or parsed > 1_000_000) {
            try out.print("Error: --bootstrap must be in 1..1000000 (got {d})\n", .{parsed});
            return error.InvalidArgs;
        }
        c.quality_bootstrap = parsed;
    } else if (std.mem.eql(u8, sp.flag, "--min-tokens")) {
        const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
        const parsed = std.fmt.parseInt(usize, raw, 10) catch {
            try out.print("Error: invalid --min-tokens '{s}' (expected integer >= 1)\n", .{raw});
            return error.InvalidArgs;
        };
        if (parsed < 1) {
            try out.print("Error: --min-tokens must be >= 1 (got {d})\n", .{parsed});
            return error.InvalidArgs;
        }
        c.quality_min_tokens = parsed;
    } else {
        return false;
    }
    return true;
}

pub fn applyArgs(c: *CliConfig, arg_it: anytype, out: anytype) !void {
    const first = arg_it.next() orelse {
        c.command = .help;
        c.show_help = true;
        return;
    };

    if (std.mem.eql(u8, first, "--help") or std.mem.eql(u8, first, "-h") or std.mem.eql(u8, first, "help")) {
        if (arg_it.next()) |sub| {
            c.command = parseCommandToken(sub) orelse .help;
        } else {
            c.command = .help;
        }
        c.show_help = true;
        return;
    }

    c.command = parseCommandToken(first) orelse {
        try out.print("Unknown command: '{s}' (expected serve, router, pack, test, bench, quality, init-config, music, or video; use --help)\n", .{first});
        return error.InvalidArgs;
    };

    var preset_overrides: util_mod.env.fitq2_preset.Overrides = .{ .sdma = c.sdma_explicit };
    var cli_model_seen = false;
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            c.show_help = true;
            return;
        }

        switch (c.command) {
            .help => unreachable,
            .pack => {
                if (std.mem.eql(u8, arg, "--prune-safetensors")) {
                    c.prune_safetensors = true;
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown pack option: {s} (use hix2 pack --help)\n", .{arg});
                    return error.InvalidArgs;
                } else if (c.pack_model_dir == null) {
                    c.pack_model_dir = arg;
                } else if (c.pack_out_path == null) {
                    c.pack_out_path = arg;
                } else {
                    try out.print("Unexpected pack argument: {s}\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .router => {
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--host")) {
                    c.serve_host = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--port")) {
                    const raw_port = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    c.serve_port = std.fmt.parseInt(u16, raw_port, 10) catch return error.InvalidArgs;
                } else if (std.mem.eql(u8, sp.flag, "--worker")) {
                    if (c.router_worker_count >= MAX_ROUTER_WORKERS) {
                        try out.print("Error: too many --worker entries (max {d})\n", .{MAX_ROUTER_WORKERS});
                        return error.InvalidArgs;
                    }
                    c.router_workers[c.router_worker_count] = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    c.router_worker_count += 1;
                } else if (std.mem.eql(u8, sp.flag, "--pd-threshold-tokens")) {
                    const raw_thr = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    c.router_pd_threshold_tokens = std.fmt.parseInt(u64, raw_thr, 10) catch return error.InvalidArgs;
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown router option: {s} (use hix2 router --help)\n", .{arg});
                    return error.InvalidArgs;
                } else {
                    try out.print("Unexpected positional argument for router: {s}\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .serve => {
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--preset")) {
                    const value = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    if (c.fitq2_preset != .off) {
                        try out.print("Specify --preset only once.\n", .{});
                        return error.InvalidArgs;
                    }
                    c.fitq2_preset = util_mod.env.fitq2_preset.parse(value) orelse {
                        try out.print("Unknown serve preset '{s}'. See hix2 serve --help.\n", .{value});
                        return error.InvalidArgs;
                    };
                    continue;
                }
                preset_overrides.remember(sp.flag);
                if (try parseCommonOption(c, arg, arg_it, &cli_model_seen, out)) continue;
                if (try parseServeOption(c, arg, arg_it, out)) continue;
                if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown serve option: {s} (use hix2 serve --help)\n", .{arg});
                    return error.InvalidArgs;
                }
                if (!cli_model_seen) {
                    c.model_spec = arg;
                    cli_model_seen = true;
                } else {
                    try out.print("Unexpected positional argument for serve: {s}\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .@"tune-experts" => {
                if (try parseCommonOption(c, arg, arg_it, &cli_model_seen, out)) continue;
                if (try parseServeOption(c, arg, arg_it, out)) continue;
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--corpus")) {
                    const cp = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    if (cp.len == 0) {
                        try out.print("Error: --corpus requires a non-empty path\n", .{});
                        return error.InvalidArgs;
                    }
                    c.tune_corpus_path = cp;
                } else if (std.mem.eql(u8, sp.flag, "--out")) {
                    const op = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    if (op.len == 0) {
                        try out.print("Error: --out requires a non-empty path\n", .{});
                        return error.InvalidArgs;
                    }
                    c.tune_out_path = op;
                } else if (std.mem.eql(u8, sp.flag, "--max-tokens")) {
                    const raw_mt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    const parsed_mt = std.fmt.parseInt(u32, raw_mt, 10) catch {
                        try out.print("Error: invalid --max-tokens '{s}' (expected integer >= 1)\n", .{raw_mt});
                        return error.InvalidArgs;
                    };
                    if (parsed_mt < 1) {
                        try out.print("Error: --max-tokens must be >= 1 (got {d})\n", .{parsed_mt});
                        return error.InvalidArgs;
                    }
                    c.tune_max_tokens = parsed_mt;
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown tune-experts option: {s} (use hix2 tune-experts --help)\n", .{arg});
                    return error.InvalidArgs;
                } else if (!cli_model_seen) {
                    c.model_spec = arg;
                    cli_model_seen = true;
                } else {
                    try out.print("Unexpected positional argument for tune-experts: {s}\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .@"test" => {
                if (try parseCommonOption(c, arg, arg_it, &cli_model_seen, out)) continue;
                if (try parseServeOption(c, arg, arg_it, out)) continue;
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--iters")) {
                    c.iters = std.fmt.parseInt(u32, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 10) catch return error.InvalidArgs;
                } else if (std.mem.eql(u8, sp.flag, "--ref")) {
                    c.ref_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--prefill-len")) {
                    c.prefill_len = std.fmt.parseInt(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 10) catch return error.InvalidArgs;
                } else if (std.mem.eql(u8, sp.flag, "--golden-dir")) {
                    c.golden_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--vision-golden-dir")) {
                    c.lfm3_vision_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--video-golden-dir")) {
                    c.lfm3_video_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--audio-golden-dir")) {
                    c.lfm3_audio_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--speech-golden-dir")) {
                    c.lfm3_speech_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown test option: {s} (use hix2 test --help)\n", .{arg});
                    return error.InvalidArgs;
                } else if (applyTestSuite(c, arg)) {
                    if (std.mem.eql(u8, arg, "hf")) {
                        var look = arg_it.*;
                        if (look.next()) |peek| {
                            if (!std.mem.startsWith(u8, peek, "-") and !isTestSuiteName(peek)) {
                                _ = arg_it.next();
                                c.test_hf_repo = peek;
                            }
                        }
                    }
                } else {
                    try out.print("Unknown test suite: '{s}' (use hix2 test --help)\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .bench => {
                if (try parseCommonOption(c, arg, arg_it, &cli_model_seen, out)) continue;
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--iters")) {
                    c.iters = std.fmt.parseInt(u32, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 10) catch return error.InvalidArgs;
                } else if (std.mem.eql(u8, sp.flag, "--prefill-len")) {
                    c.prefill_len = std.fmt.parseInt(usize, try takeOptionValue(sp.flag, sp.eq_val, arg_it, out), 10) catch return error.InvalidArgs;
                } else if (std.mem.eql(u8, sp.flag, "--profile")) {
                    if (sp.eq_val != null) return error.InvalidArgs;
                    c.bench_profile = true;
                } else if (std.mem.eql(u8, sp.flag, "--allow-no-engram")) {
                    if (sp.eq_val != null) return error.InvalidArgs;
                    c.allow_no_engram = true;
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown bench option: {s} (use hix2 bench --help)\n", .{arg});
                    return error.InvalidArgs;
                } else if (!applyBenchSuite(c, arg)) {
                    try out.print("Unknown bench suite: '{s}' (use hix2 bench --help)\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .quality => {
                if (try parseCommonOption(c, arg, arg_it, &cli_model_seen, out)) continue;
                if (try parseQualityOption(c, arg, arg_it, out)) continue;
                if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown quality option: {s} (use hix2 quality --help)\n", .{arg});
                    return error.InvalidArgs;
                }
                try out.print("Unexpected positional argument for quality: {s}\n", .{arg});
                return error.InvalidArgs;
            },
            .@"init-config" => {
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--url")) {
                    c.init_config_url = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--model")) {
                    c.init_config_model = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--spotlight-url")) {
                    c.init_config_spotlight_url = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--model-profile")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    c.init_config_model_profile = cli_init_config.ModelProfile.parse(raw) orelse {
                        try out.print("Error: unknown --model-profile '{s}' (expected qwen4 or hy41)\n", .{raw});
                        return error.InvalidArgs;
                    };
                } else if (std.mem.eql(u8, sp.flag, "--write")) {
                    if (sp.eq_val != null) return error.InvalidArgs;
                    c.init_config_write = true;
                } else if (std.mem.eql(u8, sp.flag, "--force")) {
                    if (sp.eq_val != null) return error.InvalidArgs;
                    c.init_config_force = true;
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown init-config option: {s} (use hix2 init-config --help)\n", .{arg});
                    return error.InvalidArgs;
                } else if (c.init_config_target == null) {
                    c.init_config_target = cli_init_config.Target.parse(arg) orelse {
                        try out.print("Error: unknown init-config target '{s}' (expected omp, freehand, pi, or opencode)\n", .{arg});
                        return error.InvalidArgs;
                    };
                } else {
                    try out.print("Unexpected init-config argument: {s}\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .music => {
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--model")) {
                    c.music_model_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--prompt")) {
                    c.music_prompt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--out")) {
                    c.music_out_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--duration")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    const d = std.fmt.parseFloat(f32, raw) catch {
                        try out.print("Error: invalid --duration value '{s}'\n", .{raw});
                        return error.InvalidArgs;
                    };
                    if (!std.math.isFinite(d) or !(d > 0.0)) {
                        try out.print("Error: --duration must be finite and > 0\n", .{});
                        return error.InvalidArgs;
                    }
                    c.music_duration_sec = d;
                } else if (std.mem.eql(u8, sp.flag, "--steps")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    const s = std.fmt.parseInt(u32, raw, 10) catch {
                        try out.print("Error: invalid --steps value '{s}'\n", .{raw});
                        return error.InvalidArgs;
                    };
                    if (s == 0) return error.InvalidArgs;
                    c.music_steps_opt = s;
                } else if (std.mem.eql(u8, sp.flag, "--guidance")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    const g = std.fmt.parseFloat(f32, raw) catch {
                        try out.print("Error: invalid --guidance value '{s}'\n", .{raw});
                        return error.InvalidArgs;
                    };
                    if (!std.math.isFinite(g) or g < 0.0) return error.InvalidArgs;
                    c.music_guidance_opt = g;
                } else if (std.mem.eql(u8, sp.flag, "--seed")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    c.music_seed = std.fmt.parseInt(u64, raw, 10) catch {
                        try out.print("Error: invalid --seed value '{s}'\n", .{raw});
                        return error.InvalidArgs;
                    };
                } else if (std.mem.eql(u8, sp.flag, "--scheduler")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    if (!std.ascii.eqlIgnoreCase(raw, "euler") and !std.ascii.eqlIgnoreCase(raw, "heun")) {
                        try out.print("Error: --scheduler must be euler or heun (got '{s}')\n", .{raw});
                        return error.InvalidArgs;
                    }
                    c.music_scheduler = raw;
                } else if (std.mem.eql(u8, sp.flag, "--format")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    if (!std.ascii.eqlIgnoreCase(raw, "pcm16") and !std.ascii.eqlIgnoreCase(raw, "f32")) {
                        try out.print("Error: --format must be pcm16 or f32 (got '{s}')\n", .{raw});
                        return error.InvalidArgs;
                    }
                    c.music_format = raw;
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown music option: {s} (use hix2 music --help)\n", .{arg});
                    return error.InvalidArgs;
                } else {
                    try out.print("Unexpected music argument: {s}\n", .{arg});
                    return error.InvalidArgs;
                }
            },
            .video => {
                const sp = splitFlagEq(arg);
                if (std.mem.eql(u8, sp.flag, "--model")) {
                    c.video_model_dir = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--prompt")) {
                    c.video_prompt = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--out")) {
                    c.video_out_path = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                } else if (std.mem.eql(u8, sp.flag, "--steps")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    const s = std.fmt.parseInt(u32, raw, 10) catch {
                        try out.print("Error: invalid --steps value '{s}'\n", .{raw});
                        return error.InvalidArgs;
                    };
                    if (s == 0) return error.InvalidArgs;
                    c.video_steps_opt = s;
                } else if (std.mem.eql(u8, sp.flag, "--guidance")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    const g = std.fmt.parseFloat(f32, raw) catch {
                        try out.print("Error: invalid --guidance value '{s}'\n", .{raw});
                        return error.InvalidArgs;
                    };
                    if (!std.math.isFinite(g) or g < 0.0) return error.InvalidArgs;
                    c.video_guidance_opt = g;
                } else if (std.mem.eql(u8, sp.flag, "--seed")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    c.video_seed = std.fmt.parseInt(u64, raw, 10) catch {
                        try out.print("Error: invalid --seed value '{s}'\n", .{raw});
                        return error.InvalidArgs;
                    };
                } else if (std.mem.eql(u8, sp.flag, "--scheduler")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    if (!std.ascii.eqlIgnoreCase(raw, "euler") and !std.ascii.eqlIgnoreCase(raw, "heun")) {
                        try out.print("Error: --scheduler must be euler or heun (got '{s}')\n", .{raw});
                        return error.InvalidArgs;
                    }
                    c.video_scheduler = raw;
                } else if (std.mem.eql(u8, sp.flag, "--codec")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    const ok = std.ascii.eqlIgnoreCase(raw, "y4m") or
                        std.ascii.eqlIgnoreCase(raw, "h264") or
                        std.ascii.eqlIgnoreCase(raw, "hevc") or
                        std.ascii.eqlIgnoreCase(raw, "av1") or
                        std.ascii.eqlIgnoreCase(raw, "prores");
                    if (!ok) {
                        try out.print("Error: --codec must be y4m|h264|hevc|av1|prores (got '{s}')\n", .{raw});
                        return error.InvalidArgs;
                    }
                    c.video_codec = raw;
                } else if (std.mem.eql(u8, sp.flag, "--encode-backend")) {
                    const raw = try takeOptionValue(sp.flag, sp.eq_val, arg_it, out);
                    const ok = std.ascii.eqlIgnoreCase(raw, "auto") or
                        std.ascii.eqlIgnoreCase(raw, "vcn_enc") or
                        std.ascii.eqlIgnoreCase(raw, "videotoolbox") or
                        std.ascii.eqlIgnoreCase(raw, "builtin_y4m_wav");
                    if (!ok) {
                        try out.print("Error: --encode-backend must be auto|vcn_enc|videotoolbox|builtin_y4m_wav (got '{s}')\n", .{raw});
                        return error.InvalidArgs;
                    }
                    c.video_encode_backend = raw;
                } else if (std.mem.startsWith(u8, arg, "-")) {
                    try out.print("Unknown video option: {s} (use hix2 video --help)\n", .{arg});
                    return error.InvalidArgs;
                } else {
                    try out.print("Unexpected video argument: {s}\n", .{arg});
                    return error.InvalidArgs;
                }
            },
        }
    }

    switch (c.command) {
        .help => {},
        .serve => {
            if (c.mtp_steps == .k5 and c.fitq2_preset == .off) {
                try out.print("Depth 5 requires --preset ds41-fitq2-v620-tp4.\n", .{});
                return error.InvalidArgs;
            }
            try preset_overrides.apply(c, out);
        },
        .@"tune-experts" => {
            if (c.model_spec == null or c.model_spec.?.len == 0) {
                try out.print("Error: 'hix2 tune-experts' requires --model <dir> (use hix2 tune-experts --help)\n", .{});
                return error.InvalidArgs;
            }
        },
        .router => {
            if (c.router_worker_count == 0) {
                try out.print("Error: 'hix2 router' requires at least one --worker <both|prefill|decode>=<url> (use hix2 router --help)\n", .{});
                return error.InvalidArgs;
            }
            const router_wire = @import("../router/http_wire.zig");
            for (c.router_workers[0..c.router_worker_count]) |raw_w| {
                _ = router_wire.parseWorkerSpec(raw_w) catch {
                    try out.print("Error: invalid --worker '{s}' (expected <both|prefill|decode>=http://<host>:<port>)\n", .{raw_w});
                    return error.InvalidArgs;
                };
            }
        },
        .@"init-config" => {
            const tgt = c.init_config_target orelse {
                try out.print("Error: 'hix2 init-config' requires <omp|freehand|pi|opencode> (use hix2 init-config --help)\n", .{});
                return error.InvalidArgs;
            };
            try cli_init_config.validateOptions(.{
                .target = tgt,
                .url = c.init_config_url,
                .model = c.init_config_model,
                .spotlight_url = c.init_config_spotlight_url,
                .model_profile = c.init_config_model_profile,
                .write = c.init_config_write,
                .force = c.init_config_force,
            }, out);
        },
        .music => {
            if (c.music_model_dir == null or c.music_model_dir.?.len == 0) {
                try out.print("Error: 'hix2 music' requires --model <model-dir> (use hix2 music --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.music_prompt == null or std.mem.trim(u8, c.music_prompt.?, " \t\r\n").len == 0) {
                try out.print("Error: 'hix2 music' requires --prompt <text> (use hix2 music --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.music_out_path == null or c.music_out_path.?.len == 0) {
                try out.print("Error: 'hix2 music' requires --out <output.wav> (use hix2 music --help)\n", .{});
                return error.InvalidArgs;
            }
        },
        .video => {
            if (c.video_model_dir == null or c.video_model_dir.?.len == 0) {
                try out.print("Error: 'hix2 video' requires --model <model-dir> (use hix2 video --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.video_prompt == null or std.mem.trim(u8, c.video_prompt.?, " \t\r\n").len == 0) {
                try out.print("Error: 'hix2 video' requires --prompt <text> (use hix2 video --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.video_out_path == null or c.video_out_path.?.len == 0) {
                try out.print("Error: 'hix2 video' requires --out <output.y4m> (use hix2 video --help)\n", .{});
                return error.InvalidArgs;
            }
        },
        .pack => {
            if (c.pack_model_dir == null) {
                try out.print("Error: 'hix2 pack' requires <model-dir> (use hix2 pack --help)\n", .{});
                return error.InvalidArgs;
            }
        },
        .quality => {
            if (c.quality_base_path == null or c.quality_base_path.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --base <base.hix2pack> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.quality_quant_path == null or c.quality_quant_path.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --quant <quant.hix2pack> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.tokenizer_path == null or c.tokenizer_path.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --tokenizer <tokenizer.json> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.quality_text_path == null or c.quality_text_path.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --text <corpus.txt> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            if (c.gpus_csv == null or c.gpus_csv.?.len == 0) {
                try out.print("Error: 'hix2 quality' requires --gpus <N> (use hix2 quality --help)\n", .{});
                return error.InvalidArgs;
            }
            cli_quality.setOptions(c.qualityOptions());
        },
        .@"test" => {
            if (!c.hasAnyTestSuite()) {
                try out.print("Error: 'hix2 test' requires at least one suite (use hix2 test --help)\n", .{});
                return error.InvalidArgs;
            }
        },
        .bench => {
            if (!c.hasAnyBenchSuite()) {
                try out.print("Error: 'hix2 bench' requires at least one suite (use hix2 bench --help)\n", .{});
                return error.InvalidArgs;
            }
        },
    }
}

pub fn printUsage(cmd: Command, out: anytype) !void {
    switch (cmd) {
        .help => try out.print(
            \\hix2 — Zero-ROCm Bare-Metal RDNA2/RDNA3 Inference Engine
            \\
            \\Usage:
            \\  hix2 serve [<model>] [options]       Start OpenAI + Anthropic io_uring HTTP/SSE server
            \\  hix2 router [options]                Start cache-aware + selective PD HTTP/SSE router
            \\  hix2 pack <model-dir> [out.hix2pack] Repack safetensors dir into 128 B-aligned .hix2pack
            \\  hix2 test <suite...> [options]       Run validation & parity suites
            \\  hix2 bench <suite...> [options]      Run throughput & latency benchmarks
            \\  hix2 quality --base B --quant Q --tokenizer T --text C --gpus N
            \\                                       Run LFM3 PPL/KL/top-1 quality gate
            \\  hix2 tune-experts --model D --gpus N [--corpus F] [--out P] [--max-tokens N]
            \\                                       Offline DeepSeek-V4.1 MoE expert profile tuner
            \\  hix2 init-config <omp|freehand|pi|opencode> Generate local harness client config
            \\  hix2 music --model D --prompt P --out W
            \\                                       Generate music audio WAV via ACE-Music-V1-Flash
            \\  hix2 video --model D --prompt P --out V
            \\                                       Generate video output via MiniMax-H3 DiT
            \\
            \\Run 'hix2 <command> --help' for command-specific options.
            \\Environment variables: HIX2_MODEL, HIX2_HOST, HIX2_PORT, HIX2_GPUS, HIX2_HSACO_DIR, HF_HUB_OFFLINE, HF_HOME, HF_TOKEN, HF_ENDPOINT.
            \\
        , .{}),
        .router => try out.print(
            \\Usage: hix2 router --worker <role>=<url> [--worker ...] [options]
            \\
            \\Options:
            \\  --host <ip>                       Listen IP (default: 0.0.0.0)
            \\  --port <port>                     Listen port (default: 8000)
            \\  --worker <both|prefill|decode>=http://<host>:<port>
            \\                                    Register an upstream worker (repeatable; max 64)
            \\  --pd-threshold-tokens <N>         Cold prompt threshold for PD offload (default: 32768)
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .serve => try out.print(
            \\Usage: hix2 serve [<model>] [options]
            \\
            \\Model & Hub:
            \\  --model <org/repo|dir|pack>       HF repo, local dir, or .hix2pack (env: HIX2_MODEL)
            \\  --revision <rev>                  HF branch/tag/commit (default: main)
            \\  --cache-dir <dir>                 HF cache root (env: HF_HOME, default: ~/.cache/huggingface)
            \\  --hf-token <token>                HF auth token (env: HF_TOKEN / HUGGING_FACE_HUB_TOKEN)
            \\  --offline                         Use only cached HF snapshot (env: HF_HUB_OFFLINE=1)
            \\  --prune-safetensors               Delete *.safetensors after verified pack
            \\  --served-model-name <name>        Override model id in /v1/models
            \\  --tokenizer <path>                Override tokenizer.json path
            \\
            \\Hardware & Server:
            \\  --host <ip>                       Listen IP (env: HIX2_HOST, default: 0.0.0.0)
            \\  --port <port>                     Listen port (env: HIX2_PORT, default: 8000)
            \\  --gpus <id|id,id,...>             GPU index or comma-separated GPUs (env: HIX2_GPUS, default: 0)
            \\  --tp <1..8>                       Explicit Tensor Parallel world size (must match --gpus / --pp)
            \\  --pp <n>                          Pipeline parallel stages (TP = num_gpus / PP, default: 1)
            \\  --pp-splits <csv>                 Explicit per-stage layer counts (e.g. 14,13,13; default: auto-balanced)
            \\  --pd-local                        Single-instance SDMA PCIe PD (splits --gpus into 2x TP pairs; default: off)
            \\  --pd-transport <mode>             PD transport: auto|local-sdma (qualified), rdma-dmabuf|zcrx-dmabuf|homa|tcp-uring (test-later)
            \\  --pd-threshold-tokens <N>         Cold prompt token threshold for --pd-local offload (default: 1024)
            \\  --arch <gfx...>                   Restrict runtime GPU arch selection
            \\  --backend <kfd|hip|metal|vulkan|cpu> HAL backend (default: metal on macOS, cpu on Windows, kfd on Linux)
            \\  --cpu-isa <auto|scalar|avx2|avx512> CPU SIMD ISA (default: auto)
            \\  --cpu-threads <n>                 CPU worker threads, 0=auto (default: 0)
            \\  --hsaco-dir <dir>                 Override .hsaco directory (env: HIX2_HSACO_DIR)
            \\  --sdma | --no-sdma                Enable/disable KFD SDMA DMA queues (env: HIX2_SDMA=1|0, default: off)
            \\  --decode-qos <auto|on|off>        Multi-ACE realtime decode QoS & auto CU mask (default: off; serve queue split pending)
            \\  --p2p <auto|on|off>               P2P transport or host-mailbox fallback (env: HIX2_P2P, default: auto)
            \\  --p2p-cached <auto|on|off>        3-kernel cached ti8_f16 TP=4 all-reduce (auto: RDNA1 only, default: auto)
            \\  --wmma <auto|on|off> | --no-wmma  Toggle RDNA3 WMMA kernels vs Wave32 dot2/sdot4 fallback (default: auto)
            \\
            \\Memory & Capacity (all optimization paths auto-selected):
            \\  --max-seq-len <n>                 Max KV context (default: model max auto-fit to VRAM)
            \\  --max-active-seqs <1..64>         Max concurrent scheduler slots (default: 8)
            \\  --preset ds41-fitq2-v620-tp4[-c1|-c2|-c4]    Experimental approximate prefill, --mtp-model required, depth 5 by default
            \\  --prefill-chunk <32..4096>        Override prefill chunk size for DeepSeek V4.1, Hy4.1, and Qwen4 MoE
            \\  --prefill-span <0..16>            Layer-batched prefill span sub-chunks for offloaded DeepSeek V4.1 FITQ2 (0=auto, 1=off)
            \\  --approx-prefill                  [LOSSY, opt-in] Skip upper layers on early DeepSeek V4.1 prompt prefix (disables prefix cache checkpoints)
            \\                                    DSpine2 requires ordered TP4 V620 preset, FP16 KV, chunk 4096 and span 1
            \\  --kv-cache <auto|fp16|int8|fp8-e4m3|fp8-e5m2|hi2-8b|hi2-6b|hi2-5b|hi2-4b|hi4-kv>
            \\                                    KV cache precision (default: auto; lossless fp16 on DSv4.1, int8 on Inkling2). DSv4.1 MLA 512/64 bytes:
            \\                                    fp16=1024B (lossless), fp8-e5m2=512B (fastest, 0 sc), fp8-e4m3=528B (FWHT-32, 1 sc,
            \\                                    outlier-safe), int8=576B (legacy), hi2-8b=608B (near-lossless), hi2-6b/5b/4b=496/448/384B,
            \\                                    hi4-kv=384B (RDNA2 2x dot8). fp8-* DSv4.1 MLA only; hi2-*/hi4-kv across all 6 families.
            \\  --moe-act <a8|a16>                MoE prefill activation precision for Inkling2 (default: a8)
            \\  --gpu-memory-utilization <f>      Fraction of GPU VRAM for auto-sizing (default: 0.94)
            \\  --ram-budget-mb <n>               Host RAM offload MiB (Inkling2/Qwen4; required >0 with --spill-dir for KV disk spill, default: 0)
            \\  --moe-offload-pct <0..100>        Percentage of routed MoE experts to offload from VRAM (default: auto)
            \\  --kv-resident <tokens>            VRAM KV ring tokens/layer for Qwen4 QSA / Mistral-5 DSA (0=all-VRAM, host-authoritative streaming when >0)
            \\  --kv-host-tokens <tokens>         Host pinned KV mirror token capacity for Qwen4 QSA / Mistral-5 DSA (0=auto, default: 0)
            \\  --kv-o1 <off|shadow|on>           KirKvO1 O(1) global KV tiering (Muse-Glimmer/Mistral-5, default: off)
            \\  --kv-o1-budget <tokens>           Tier-0 exact VRAM KV token budget per seq when --kv-o1 != off (min: 256, default: 4096)
            \\  --spill-dir <dir>                 Disk spill directory (Inkling2/Qwen4; unsupported on lfm3_omni)
            \\  --moe-ssd-cache <dir>             NVMe/SSD cold MoE expert cache dir (auto-enables 4KiB O_DIRECT + io_uring + P2PDMA probe; default: off)
            \\  --nvme-offload <dir>              Enable 3-tier VRAM -> RAM -> NVMe cold-expert pager backed by <dir> (default: off)
            \\  --speculator <auto|mtp|dflash2|dspark|solospec|dspine|dspine2|none>
            \\                                    Speculative decoding mode (default: auto)
            \\  --spec-suffix <auto|on|off>       Zero-VRAM suffix automaton + token recycling cascade (default: off; serve wiring pending)
            \\  --mtp-steps <auto|1|2|3>          MTP draft depth on mistral5 / deepseek41 (auto = concurrency-adaptive K=1..3; 1/2/3 = fixed max K, default: auto)
            \\  --no-vision                       Skip loading vision encoder weights and vision scratch arena (text-only serve)
            \\  --lm-head-i8                      Use load-time per-row symmetric INT8 lm_head shadow copy in LFM3 HI4 decode megakernel
            \\  --spotlight                       Spotlight-only mode on LFM3-Omni (skips vision/audio/speech towers for minimal VRAM)
            \\  --spotlight-head <path|dir>       Load trained Spotlight sidecar head (file or adapter dir with spotlight_head.safetensors) for LFM3/Qwen4 POST /v1/spotlight (auto-detected if sibling)
            \\  --allow-no-engram                 Allow DeepSeek-V4.1 body-only execution when config sets engram_layer_ids
            \\  --mtp-model <dir|file>            Override/companion MTP weights (safetensors file or dir)
            \\  --dflash2-model <dir|file>        Companion DFlash2 draft model (safetensors file or dir)
            \\  --draft-model <dir|file>          Companion draft model (e.g. DSpine2 HF safetensors dir)
            \\  --host-embed / --no-host-embed    Keep embeddings in host RAM vs VRAM (auto: VRAM if resident, RAM if offloaded on DeepSeek-V4.1)
            \\  --host-vision / --no-host-vision  Log resolved vision placement policy (DeepSeek-V4.1 only; vision loader wiring pending)
            \\  --cpu-tail / --no-cpu-tail        Opt-in lossless CPU cold-expert tail for DeepSeek-V4.1 FITQ 2.0 (default: off; overrides HIX2_CPU_TAIL)
            \\  --solospec-adapter <dir>          NVIDIA SoloSpec LoRA adapter bundle dir (NVlabs/SoloSpec)
            \\  --solospec-lossy-topk <u32>       Cap active MoE experts during SoloSpec Pass 1 draft (0 = full top_k; Pass 2 always exact)
            \\  --solospec-litetree <auto|on|off> Enable LiteTree head re-scoring & tree verification (default: auto)
            \\  --solospec-block <auto|4|6|8|16|32> SoloSpec draft block size override (auto clamps to banked 2-pass <=8 when eligible)
            \\  --profile <off|step|phase|full>   Opt-in eBPF/AQL profiler + /debug/profile (default: off)
        ++ "\n" ++ AUTOTUNE_HELP_LINES ++
            \\
            \\Activation Steering (GLP v1-v5 & ASP by Matt Suiche @msuiche — github.com/msuiche/weightless / weightle.ss):
            \\  --steer-file <path.gguf>          Load GLP v1-v5 & ASP GGUF steering directions (auto-disables megakernel)
            \\  --capture-resid-dir <dir>         Dump per-layer last-prompt-token [hc, H] f32 residuals (DeepSeek-V4.1)
            \\  --expert-profile <path.json>      Load per-checkpoint MoE expert profile (hix2-expert-profile/1 or legacy [[u32]])
            \\  --expert-profile-save <path.json> Atomically record & merge live MoE routing counts (per checkpoint)
            \\  --no-expert-profile-save          Disable automatic sidecar load/save when MoE offload is active
            \\  --steer-alpha <f32>               Override GLP alpha_default (0.0 = no-op for proj/add, midpoint for set/basis; default: file metadata or 1.0)
            \\  --steer-layers <spec>             Filter active layers (e.g. 12-24 or 10,12,14)
            \\  --steer-allow-hook-mismatch       Opt-in to override glp.hook_point / direction.0 checks
            \\
            \\Test-Time MoE Top-k Scaling (Ebing & Glavas, arXiv:2612.13386, EMNLP 2026 Eq. 4):
            \\  --moe-topk <1..16>                Override active routed experts/token on qwen4_moe (env: HIX2_MOE_TOPK)
            \\  --moe-token-alpha <auto|on|off>   Token-alpha norm rescaling: auto enables when r != k_trained (env: HIX2_MOE_TOKEN_ALPHA, default: auto)
            \\  --moe-adaptive-skip <off|auto>    ACE/ASET entropy-weighted expert skipping via HIX2_MOE_SKIP_EID (default: off)
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .pack => try out.print(
            \\Usage: hix2 pack <model-dir> [out.hix2pack] [options]
            \\
            \\Arguments:
            \\  <model-dir>                       HuggingFace safetensors directory to repack
            \\  [out.hix2pack]                    Output path (default: <model-dir>/model.hix2pack)
            \\
            \\Options:
            \\  --prune-safetensors               Delete *.safetensors after verified pack
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .@"test" => try out.print(
            \\Usage: hix2 test <suite...> [options]
            \\
            \\Suites (pass one or more):
            \\  smoke | layer0 | decode | contract | prefill | concurrency | spec | vision
            \\  loader | hf [<org/repo>] | server | graphs | p2p | tp | ebpf | vpage
            \\  kv-offload | moe-offload | hi2v5 | hi2-v7 | deepseek-mxfp | deepseek-mxfp-moe | deepseek41 | deepseek41-trellismx | deepseek-engram-mtp | iq4 | fitq | fitq2 | real-inkling2 | real-qwen4
            \\  qwen4 | qwen4-e2e | qwen4-vision | qwen4-megakernel | qwen4-tp | lfm3 | mistral5 | mistral5-vision | glimmer | lean-attn | vektor1
            \\
            \\Test Options (plus hardware/model flags from 'serve'):
            \\  --iters <n>                       Iterations for microbenchmarks (default: 200)
            \\  --ref <path>                      Reference tensor/binary path
            \\  --prefill-len <n>                 Prefill test length (default: 16384)
            \\  --prefill-chunk <32..4096>        Prefill chunk size
            \\  --golden-dir <dir>                Golden dir (lfm3, DS4.1 FITQ2 expert fixture for fitq2; qwen4-vision requires --model <local-hf-checkpoint-dir> with config.json)
            \\  --vision-golden-dir <dir>         LFM3 vision golden directory
            \\  --video-golden-dir <dir>          LFM3 video golden directory
            \\  --audio-golden-dir <dir>          LFM3 audio golden directory
            \\  --speech-golden-dir <dir>         LFM3 speech golden directory
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .bench => try out.print(
            \\Usage: hix2 bench <suite...> [options]
            \\
            \\Suites (pass one or more; microbenchmarks are non-qualification, see BENCHMARKING.md):
            \\  attn | decode-l3 | sched | 16k1k | lfm3 | hi4 | hi4-v2 | qwen4-kernels | mistral5-kernels | glimmer-kernels | deepseek41 | deepseek41-kernels | deepseek41-mega | metal-media
            \\
            \\Bench Options (plus hardware/model flags from 'serve'):
            \\  --iters <n>                       Timed iterations (default: 200)
            \\  --prefill-len <n>                 Context / prefill length (default: 16384)
            \\  --profile                         Print per-op decode breakdown (bench lfm3)
            \\  --allow-no-engram                 Allow DeepSeek-V4.1 body-only execution when config sets engram_layer_ids
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .quality => try out.print(
            \\Usage: hix2 quality --base <base.hix2pack> --quant <quant.hix2pack> --tokenizer <tokenizer.json> --text <corpus.txt> --gpus <N> [options]
            \\
            \\Required:
            \\  --base <base.hix2pack>            Baseline/base LFM3 .hix2pack
            \\  --quant <quant.hix2pack>          Quantized LFM3 .hix2pack to compare
            \\  --tokenizer <tokenizer.json>      HuggingFace tokenizer.json path
            \\  --text <corpus.txt>               UTF-8 evaluation corpus path
            \\  --gpus <N>                        GPU index to run on (single GPU)
            \\
            \\Options:
            \\  --max-tokens <n>                  Truncate encoded corpus to at most n tokens (n >= 2)
            \\  --target-bpw <2.75|3.0>           Gate profile bitrate (default: 3.0)
            \\  --activation <a16|a8>             Activation precision profile; a8 sets HIX2_A8_SIM=1 (default: a16)
            \\  --gate-tier <production|near>     Gate strictness tier (default: production)
            \\  --bootstrap <n>                   Deterministic 64-token block bootstrap samples for 95% CIs (default: 1000)
            \\  --min-tokens <n>                  Minimum scored corpus tokens required before scoring (default: 50000)
            \\  --out <report.json>               Write JSON quality report to path
            \\  --hsaco-dir <dir>                 Override .hsaco directory (env: HIX2_HSACO_DIR)
            \\  --sdma | --no-sdma                Enable/disable KFD SDMA DMA queues (env: HIX2_SDMA=1|0, default: off)
            \\  --arch <gfx...>                   Restrict runtime GPU arch selection
            \\  --backend <kfd|hip|metal|vulkan|cpu> HAL backend (default: metal on macOS, cpu on Windows, kfd on Linux)
            \\  --cpu-isa <auto|scalar|avx2|avx512> CPU SIMD ISA (default: auto)
            \\  --cpu-threads <n>                 CPU worker threads, 0=auto (default: 0)
            \\  -h, --help                        Show this help message
            \\
            \\Gate profiles (ppl_ratio / mean_kl / top1_agree):
            \\  3.0 a16  production 1.06/0.08/0.90 | near 1.03/0.03/0.94
            \\  2.75 a16 production 1.10/0.12/0.85 | near 1.06/0.06/0.90
            \\  3.0 a8   production 1.08/0.10/0.88 | near 1.05/0.05/0.92
            \\  2.75 a8  production 1.15/0.18/0.80 | near 1.10/0.10/0.86
            \\
        , .{}),
        .@"tune-experts" => try out.print(
            \\Usage: hix2 tune-experts --model <dir> --gpus <ids> [options]
            \\
            \\Runs a balanced built-in 5-domain prompt set (code, math/reasoning, structured JSON,
            \\chat, long-context prefill) or --corpus <txt|jsonl> directly through DeepSeek41Engine
            \\(no HTTP server) and atomically writes a checkpoint-fingerprinted hix2-expert-profile/1 JSON.
            \\
            \\Required:
            \\  --model <dir>                     Model checkpoint directory
            \\
            \\Options:
            \\  --corpus <file.txt|file.jsonl>    Optional prompt corpus (blank-line .txt or JSONL)
            \\  --out <path.json>                 Output profile path (default: auto-resolved sidecar)
            \\  --max-tokens <N>                  Max generated tokens per prompt (default: 64)
            \\  --gpus <csv>                      GPU indices for TP/EP (e.g. 0,1,2,3)
            \\  --kv-cache <fp16|int8|fp8-e4m3|fp8-e5m2|hi2-8b|hi2-6b|hi2-5b|hi2-4b|hi4-kv>  KV cache dtype (fp8-* DSv4.1 MLA only)
            \\  --host-embed / --no-host-embed    Keep embeddings in host RAM vs VRAM
            \\  --host-vision / --no-host-vision  Keep vision encoder in host RAM vs VRAM
            \\  --ram-budget-mb <N>               Host RAM budget for offloaded experts
            \\  --moe-offload-pct <0..100>        Explicit MoE offload percentage
            \\  --gpu-mem-util <f>                Fraction of GPU VRAM budget to use
            \\  --tokenizer <path>                Override tokenizer.json path
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .@"init-config" => try out.print(
            \\Usage: hix2 init-config <omp|freehand|pi|opencode> [options]
            \\
            \\Arguments:
            \\  omp | freehand | pi | opencode    Client configuration target
            \\
            \\Options:
            \\  --url <url>                       Server base URL (default: http://127.0.0.1:8000)
            \\  --model <id>                      Model ID exposed by /v1/models (default: qwen4-35b-a3b)
            \\  --model-profile <qwen4|hy41>      Optional model profile guard (omp/pi/opencode; hy41 forces temperature: 0)
            \\  --spotlight-url <url>             Optional Spotlight server URL (omp/pi/opencode)
            \\  --write                           Atomically write config file(s) under $HOME (refuses to overwrite without --force)
            \\  --force                           Overwrite existing config file(s) when used with --write
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .music => try out.print(
            \\Usage: hix2 music --model <dir> --prompt <text> --out <output.wav> [options]
            \\
            \\Required:
            \\  --model <dir>                     Directory containing config.json + model.safetensors
            \\  --prompt <text>                   Text prompt for music generation
            \\  --out <output.wav>                Output WAV file path
            \\
            \\Options:
            \\  --duration <sec>                  Duration in seconds (default: 1.0)
            \\  --steps <n>                       Denoising steps override
            \\  --guidance <f>                    Classifier-free guidance scale override
            \\  --seed <u64>                      RNG seed (default: 0)
            \\  --scheduler <euler|heun>          ODE scheduler (default: euler)
            \\  --format <pcm16|f32>              WAV sample format (default: pcm16)
            \\  -h, --help                        Show this help message
            \\
        , .{}),
        .video => try out.print(
            \\Usage: hix2 video --model <dir> --prompt <text> --out <output.y4m> [options]
            \\
            \\Required:
            \\  --model <dir>                     Directory containing config.json + model.safetensors
            \\  --prompt <text>                   Text prompt for video generation
            \\  --out <output.y4m>                Output video file path
            \\
            \\Options:
            \\  --steps <n>                       Denoising steps override
            \\  --guidance <f>                    Classifier-free guidance scale override
            \\  --seed <u64>                      RNG seed (default: 0)
            \\  --scheduler <euler|heun>          ODE scheduler (default: euler)
            \\  --codec <y4m|h264|hevc|av1|prores> Output codec (default: y4m)
            \\  --encode-backend <auto|vcn_enc|videotoolbox|builtin_y4m_wav>
            \\                                    Encode backend (default: auto; fails closed if unavailable)
            \\  -h, --help                        Show this help message
            \\
        , .{}),
    }
}

pub fn resolveGpuList(c: *CliConfig, allocator: std.mem.Allocator, out: anytype) ![]u32 {
    var gpu_list = std.ArrayList(u32).empty;
    errdefer gpu_list.deinit(allocator);
    if (c.gpus_csv) |csv| {
        var it_g = std.mem.splitScalar(u8, csv, ',');
        while (it_g.next()) |tok| {
            const trimmed = std.mem.trim(u8, tok, " \t");
            if (trimmed.len == 0) continue;
            const idx = std.fmt.parseInt(u32, trimmed, 10) catch {
                try out.print("Error: invalid GPU index '{s}' in --gpus '{s}'\n", .{ trimmed, csv });
                return error.InvalidArgs;
            };
            try gpu_list.append(allocator, idx);
        }
        if (gpu_list.items.len == 0 or gpu_list.items.len > 8) {
            try out.print("Error: --gpus must specify 1..8 GPU indices (got '{s}')\n", .{csv});
            return error.InvalidArgs;
        }
        if (c.pd_local) {
            if (c.pp_world > 1) {
                try out.print("Error: --pd-local cannot be combined with --pp {d}\n", .{c.pp_world});
                return error.InvalidArgs;
            }
            if (gpu_list.items.len < 2 or (gpu_list.items.len % 2) != 0) {
                try out.print("Error: --pd-local requires an even number of GPUs >= 2 (got {d})\n", .{gpu_list.items.len});
                return error.InvalidArgs;
            }
        }
        const effective_groups: u32 = if (c.pd_local) 2 else c.pp_world;
        const inferred_tp = pp_plan.resolveTpWorld(effective_groups, gpu_list.items.len) catch {
            if (c.pd_local) {
                try out.print("Error: --pd-local requires an even number of GPUs (got {d})\n", .{gpu_list.items.len});
            } else {
                try out.print("Error: --pp {d} does not evenly divide {d} GPU(s) (require TP * PP == gpus.len)\n", .{ c.pp_world, gpu_list.items.len });
            }
            return error.InvalidArgs;
        };
        if (c.tp_world_opt) |req_tp| {
            if (req_tp != inferred_tp) {
                if (c.pd_local) {
                    try out.print("Error: --tp {d} does not match --gpus count {d} for --pd-local (expected 2 * TP == {d})\n", .{ req_tp, gpu_list.items.len, gpu_list.items.len });
                } else {
                    try out.print("Error: --tp {d} does not match --gpus count {d} for --pp {d}\n", .{ req_tp, gpu_list.items.len, c.pp_world });
                }
                return error.InvalidArgs;
            }
        }
        if (c.pp_splits_csv) |sp_csv| {
            var tmp_counts: [pp_plan.MAX_PP_WORLD]u32 = @splat(0);
            pp_plan.parseSplitsCsv(sp_csv, c.pp_world, &tmp_counts) catch |err| {
                try out.print("Error: invalid --pp-splits '{s}' for --pp {d} ({s})\n", .{ sp_csv, c.pp_world, @errorName(err) });
                return error.InvalidArgs;
            };
        }
        c.tp_world = inferred_tp;
        c.gpu_idx = gpu_list.items[0];
        if (c.pd_local and c.sdma_explicit and !c.sdma_enabled) {
            try out.print("Error: --pd-local requires SDMA and cannot be combined with --no-sdma\n", .{});
            return error.InvalidArgs;
        }
        if (c.pd_local and !c.sdma_explicit) {
            c.sdma_enabled = true;
        }
        if (!c.pd_local and c.pd_transport == .local_sdma) {
            try out.print("Error: --pd-transport local-sdma requires --pd-local\n", .{});
            return error.InvalidArgs;
        }
    } else {
        if (c.tp_world_opt) |req_tp| {
            if (req_tp > 1) {
                try out.print("Error: --tp {d} requires explicit --gpus <id,id,...> (or HIX2_GPUS)\n", .{req_tp});
                return error.InvalidArgs;
            }
        }
        if (c.pp_world > 1) {
            try out.print("Error: --pp {d} requires explicit --gpus <id,id,...> (or HIX2_GPUS)\n", .{c.pp_world});
            return error.InvalidArgs;
        }
        if (c.pd_local) {
            try out.print("Error: --pd-local requires explicit --gpus <id,id,...> (e.g. --gpus 0,1,2,3)\n", .{});
            return error.InvalidArgs;
        }
        if (c.pd_transport == .local_sdma) {
            try out.print("Error: --pd-transport local-sdma requires --pd-local and explicit --gpus <id,id,...>\n", .{});
            return error.InvalidArgs;
        }
        if (c.run_test_qwen4_tp or c.run_test_tp or c.run_test_p2p) {
            try out.print("Error: multi-GPU suites (tp, p2p, qwen4-tp) require explicit --gpus <id,id,...> (or HIX2_GPUS)\n", .{});
            return error.InvalidArgs;
        }
        try gpu_list.append(allocator, 0);
        c.tp_world = 1;
        c.gpu_idx = 0;
    }
    return gpu_list.toOwnedSlice(allocator);
}

test "applyArgs parses subcommands, positional args, and rejects removed flags" {
    var discard_buf: [512]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    // Empty invocation -> top-level help
    {
        var c = CliConfig{};
        const argv = [_][]const u8{};
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.help, c.command);
        try std.testing.expect(c.show_help);
    }

    // router parses host, port, repeated workers, and PD threshold
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "router",
            "--host",
            "127.0.0.1",
            "--port",
            "8090",
            "--worker",
            "prefill=http://127.0.0.1:8001",
            "--worker",
            "decode=http://127.0.0.1:8002",
            "--pd-threshold-tokens",
            "65536",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.router, c.command);
        try std.testing.expectEqualStrings("127.0.0.1", c.serve_host);
        try std.testing.expectEqual(@as(u16, 8090), c.serve_port);
        try std.testing.expectEqual(@as(usize, 2), c.router_worker_count);
        try std.testing.expectEqualStrings("prefill=http://127.0.0.1:8001", c.router_workers[0]);
        try std.testing.expectEqualStrings("decode=http://127.0.0.1:8002", c.router_workers[1]);
        try std.testing.expectEqual(@as(u64, 65_536), c.router_pd_threshold_tokens);
    }

    // router rejects missing workers and invalid worker URLs
    {
        var c1 = CliConfig{};
        const argv1 = [_][]const u8{"router"};
        var it1 = SliceArgIter{ .items = &argv1 };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c1, &it1, &dw));

        var c2 = CliConfig{};
        const argv2 = [_][]const u8{ "router", "--worker", "bad=ftp://127.0.0.1:8001" };
        var it2 = SliceArgIter{ .items = &argv2 };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c2, &it2, &dw));
    }

    // serve with positional model + minimal flags
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "serve",             "BlivionIaG/Qwen3.8",
            "--gpus",            "4,5",
            "--host",            "127.0.0.1",
            "--port",            "9000",
            "--kv-cache",        "auto",
            "--ram-budget-mb",   "4096",
            "--moe-offload-pct", "20",
            "--kv-resident",     "16384",
            "--kv-host-tokens",  "1048576",
            "--spill-dir",       "/tmp/hix2-spill",
            "--moe-ssd-cache",   "/tmp/hix2-ssd",
            "--nvme-offload",    "/tmp/hix2-nvme",
            "--max-active-seqs", "16",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.serve, c.command);
        try std.testing.expectEqualStrings("BlivionIaG/Qwen3.8", c.model_spec.?);
        try std.testing.expectEqualStrings("4,5", c.gpus_csv.?);
        try std.testing.expectEqualStrings("127.0.0.1", c.serve_host);
        try std.testing.expectEqual(@as(u16, 9000), c.serve_port);
        try std.testing.expect(c.kv_cache_mode_opt == null);
        try std.testing.expectEqual(@as(usize, 4096), c.ram_budget_mb);
        try std.testing.expectEqual(@as(?u8, 20), c.moe_offload_pct);
        try std.testing.expectEqual(@as(u32, 16384), c.kv_resident_tokens);
        try std.testing.expectEqual(@as(usize, 1048576), c.kv_host_tokens);
        try std.testing.expectEqualStrings("/tmp/hix2-spill", c.spill_dir.?);
        try std.testing.expectEqualStrings("/tmp/hix2-ssd", c.moe_ssd_cache.?);
        try std.testing.expectEqualStrings("/tmp/hix2-nvme", c.nvme_offload_dir.?);
        try std.testing.expectEqual(@as(usize, 16), c.max_active_seqs);
        try std.testing.expect(c.shouldResolveModel());
    }

    // HI2-KV hi2-*/hi4-kv flags parse cleanly (wired for DeepSeek-V4.1 MLA; GQA models land in PR 3b).
    for ([_][]const u8{ "hi2-8b", "hi2-6b", "hi2-5b", "hi2-4b", "hi4-kv" }) |kv| {
        const mode = (try parseKvCacheMode(kv)).?;
        try std.testing.expect(kv_conv_pager.isHi2Kv(mode));
        var c_hi2 = CliConfig{};
        var hi2_buf: [256]u8 = undefined;
        var hi2_dw: std.Io.Writer = .fixed(&hi2_buf);
        const argv_hi2 = [_][]const u8{ "serve", "BlivionIaG/DSv4.1", "--kv-cache", kv };
        var it_hi2 = SliceArgIter{ .items = &argv_hi2 };
        try applyArgs(&c_hi2, &it_hi2, &hi2_dw);
        try std.testing.expectEqual(mode, c_hi2.kv_cache_mode_opt.?);
    }
    for ([_][]const u8{ "fp8-e4m3", "fp8-e5m2" }) |kv| {
        const mode = (try parseKvCacheMode(kv)).?;
        try std.testing.expect(kv_conv_pager.isFp8Kv(mode));
        var c_fp8 = CliConfig{};
        var fp8_buf: [256]u8 = undefined;
        var fp8_dw: std.Io.Writer = .fixed(&fp8_buf);
        const argv_fp8 = [_][]const u8{ "serve", "BlivionIaG/DSv4.1", "--kv-cache", kv };
        var it_fp8 = SliceArgIter{ .items = &argv_fp8 };
        try applyArgs(&c_fp8, &it_fp8, &fp8_dw);
        try std.testing.expectEqual(mode, c_fp8.kv_cache_mode_opt.?);
    }

    // pack <dir> [out]
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "pack", "/weights/dir", "/tmp/out.hix2pack", "--prune-safetensors" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.pack, c.command);
        try std.testing.expectEqualStrings("/weights/dir", c.pack_model_dir.?);
        try std.testing.expectEqualStrings("/tmp/out.hix2pack", c.pack_out_path.?);
        try std.testing.expect(c.prune_safetensors);
    }

    // test multiple suites + hf positional repo
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "smoke", "vektor1", "lfm3", "--backend", "cpu", "--cpu-isa", "avx2", "--cpu-threads", "4" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.@"test", c.command);
        try std.testing.expect(c.run_smoke);
        try std.testing.expect(c.run_test_vektor1);
        try std.testing.expect(c.run_test_lfm3);
        try std.testing.expectEqual(hal.BackendKind.cpu, c.backend_kind);
        try std.testing.expectEqual(@as(usize, 4), c.cpu_threads);
    }

    // Standalone dense MXFP qualification uses the GPU test path without a model.
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "deepseek-mxfp", "--backend", "kfd", "--gpus", "1" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.@"test", c.command);
        try std.testing.expect(c.run_test_deepseek_mxfp);
        try std.testing.expect(c.hasAnyTestSuite());
        try std.testing.expect(c.hasGpuAction());
        try std.testing.expect(!c.shouldResolveModel());
    }

    // Standalone routed-expert qualification also needs no checkpoint.
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "deepseek-mxfp-moe", "--backend", "kfd", "--gpus", "1" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.@"test", c.command);
        try std.testing.expect(c.run_test_deepseek_mxfp_moe);
        try std.testing.expect(!c.run_test_deepseek_mxfp);
        try std.testing.expect(c.hasAnyTestSuite());
        try std.testing.expect(c.hasGpuAction());
        try std.testing.expect(!c.shouldResolveModel());
    }

    // bench glimmer-kernels --gpus 0 --wmma on --iters 12
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "glimmer-kernels", "--gpus", "0", "--wmma", "on", "--iters", "12" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.bench, c.command);
        try std.testing.expect(c.run_bench_glimmer_kernels);
        try std.testing.expect(c.hasAnyBenchSuite());
        try std.testing.expect(c.hasGpuAction());
        try std.testing.expectEqual(util_mod.common.WmmaMode.on, c.wmma_mode);
        try std.testing.expectEqual(@as(u32, 12), c.iters);
        try std.testing.expect(!c.shouldResolveModel());
    }

    // test hf <org/repo>
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "hf", "org/repo", "--offline" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expect(c.run_test_hf);
        try std.testing.expectEqualStrings("org/repo", c.test_hf_repo.?);
        try std.testing.expect(c.offline_mode);
        try std.testing.expect(!c.hasGpuAction());
    }

    // test qwen4-vision keeps model_spec without resolving/packing
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "qwen4-vision", "--golden-dir", "/tmp/g", "--model", "/tmp/m" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expect(c.run_test_qwen4_vision);
        try std.testing.expectEqualStrings("/tmp/g", c.golden_dir.?);
        try std.testing.expectEqualStrings("/tmp/m", c.model_spec.?);
        try std.testing.expect(!c.shouldResolveModel());
    }

    // bench lfm3 --profile
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "lfm3", "--model", "/tmp/lfm3.hix2pack", "--profile", "--iters", "10" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.bench, c.command);
        try std.testing.expect(c.run_bench_lfm3);
        try std.testing.expect(c.bench_profile);
        try std.testing.expectEqual(@as(u32, 10), c.iters);
        try std.testing.expect(c.shouldResolveModel());
    }

    // bench qwen4-kernels --gpus 0,1,2,3 --iters 30
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "qwen4-kernels", "--gpus", "0,1,2,3", "--iters", "30" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.bench, c.command);
        try std.testing.expect(c.run_bench_qwen4_kernels);
        try std.testing.expect(c.hasAnyBenchSuite());
        try std.testing.expect(c.hasGpuAction());
        try std.testing.expectEqualStrings("0,1,2,3", c.gpus_csv.?);
        try std.testing.expectEqual(@as(u32, 30), c.iters);
        try std.testing.expect(!c.shouldResolveModel());
    }

    // Reject removed internal flags on serve
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "--megakernel", "off" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
    // Reject test-only flags on serve
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "--iters", "5" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyEnv reads only minimal HIX2_* and HF_HUB_OFFLINE, and resolveGpuList infers tp" {
    var env_map = std.StringHashMap([]const u8).init(std.testing.allocator);
    defer env_map.deinit();
    try env_map.put("HIX2_MODEL", "/models/m.hix2pack");
    try env_map.put("HIX2_HOST", "127.0.0.1");
    try env_map.put("HIX2_PORT", "8123");
    try env_map.put("HIX2_GPUS", "4, 6");
    try env_map.put("HIX2_HSACO_DIR", "/custom/hsaco");
    try env_map.put("HF_HUB_OFFLINE", "1");
    // Removed env vars must have zero effect
    try env_map.put("HIX2_TP", "4");
    try env_map.put("HIX2_MAX_ACTIVE_SEQS", "64");

    var c = CliConfig{};
    try applyEnv(&c, env_map);
    try std.testing.expectEqualStrings("/models/m.hix2pack", c.model_spec.?);
    try std.testing.expectEqualStrings("127.0.0.1", c.serve_host);
    try std.testing.expectEqual(@as(u16, 8123), c.serve_port);
    try std.testing.expectEqualStrings("/custom/hsaco", c.hsaco_dir_opt.?);
    try std.testing.expect(c.offline_mode);
    try std.testing.expectEqual(continuous_batch.DEFAULT_MAX_ACTIVE_SEQS, c.max_active_seqs);

    var discard_buf: [256]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);
    const gpus = try resolveGpuList(&c, std.testing.allocator, &dw);
    defer std.testing.allocator.free(gpus);
    try std.testing.expectEqualSlices(u32, &.{ 4, 6 }, gpus);
    try std.testing.expectEqual(@as(u32, 2), c.tp_world);
    try std.testing.expectEqual(@as(u32, 4), c.gpu_idx);
    try std.testing.expect(!c.sdma_enabled);

    try env_map.put("HIX2_SDMA", "1");
    var c_sdma = CliConfig{};
    try applyEnv(&c_sdma, env_map);
    try std.testing.expect(c_sdma.sdma_enabled);

    try env_map.put("HIX2_SDMA", "0");
    var c_no_sdma = CliConfig{};
    try applyEnv(&c_no_sdma, env_map);
    try std.testing.expect(!c_no_sdma.sdma_enabled);

    const sdma_cli = [_][]const u8{ "serve", "org/repo", "--sdma=1" };
    var sdma_it = SliceArgIter{ .items = &sdma_cli };
    try applyArgs(&c_no_sdma, &sdma_it, &dw);
    try std.testing.expect(c_no_sdma.sdma_enabled);

    const no_sdma_cli = [_][]const u8{ "serve", "org/repo", "--no-sdma" };
    var no_sdma_it = SliceArgIter{ .items = &no_sdma_cli };
    try applyArgs(&c_no_sdma, &no_sdma_it, &dw);
    try std.testing.expect(!c_no_sdma.sdma_enabled);

    try std.testing.expectEqual(DecodeQosMode.off, c_no_sdma.decode_qos_mode);
    const qos_auto = [_][]const u8{ "serve", "org/repo", "--decode-qos", "auto" };
    var qos_auto_it = SliceArgIter{ .items = &qos_auto };
    dw = std.Io.Writer.fixed(&discard_buf);
    try std.testing.expectError(error.InvalidArgs, applyArgs(&c_no_sdma, &qos_auto_it, &dw));
    const qos_on = [_][]const u8{ "serve", "org/repo", "--decode-qos", "on" };
    var qos_on_it = SliceArgIter{ .items = &qos_on };
    dw = std.Io.Writer.fixed(&discard_buf);
    try std.testing.expectError(error.InvalidArgs, applyArgs(&c_no_sdma, &qos_on_it, &dw));
    const qos_off = [_][]const u8{ "serve", "org/repo", "--decode-qos=off" };
    var qos_off_it = SliceArgIter{ .items = &qos_off };
    try applyArgs(&c_no_sdma, &qos_off_it, &dw);
    try std.testing.expectEqual(DecodeQosMode.off, c_no_sdma.decode_qos_mode);
    const qos_bad = [_][]const u8{ "serve", "org/repo", "--decode-qos", "maybe" };
    var qos_bad_it = SliceArgIter{ .items = &qos_bad };
    dw = std.Io.Writer.fixed(&discard_buf);
    try std.testing.expectError(error.InvalidArgs, applyArgs(&c_no_sdma, &qos_bad_it, &dw));
}

test "applyArgs review hardening: nan utilization, missing operand, HIX2_MODEL override, explicit TP gpus" {
    var discard_buf: [512]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    // Reject non-finite --gpu-memory-utilization
    for ([_][]const u8{ "nan", "NaN", "inf", "-inf" }) |bad_util| {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--gpu-memory-utilization", bad_util };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }

    // Reject missing operand before recognized option, while accepting --spill-dir=-dashdir
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--spill-dir", "--offline" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
    // Missing operand before --hf-token=hf_secret must not print secret in diagnostics
    {
        var err_buf: [256]u8 = undefined;
        var ew = std.Io.Writer.fixed(&err_buf);
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--spill-dir", "--hf-token=hf_secret" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &ew));
        const written = err_buf[0..ew.end];
        try std.testing.expect(std.mem.indexOf(u8, written, "--hf-token") != null);
        try std.testing.expect(std.mem.indexOf(u8, written, "hf_secret") == null);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--spill-dir=-dashdir", "--offline" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqualStrings("-dashdir", c.spill_dir.?);
        try std.testing.expect(c.offline_mode);
    }
    // test/bench support --opt=val and dash-prefixed =val, and reject --profile=1
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "prefill", "--iters=7", "--golden-dir=-fixtures" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(@as(u32, 7), c.iters);
        try std.testing.expectEqualStrings("-fixtures", c.golden_dir.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "attn", "--prefill-len=2048", "--iters=4" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(@as(usize, 2048), c.prefill_len);
        try std.testing.expectEqual(@as(u32, 4), c.iters);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "lfm3", "--model", "/tmp/lfm3.hix2pack", "--profile=1" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }

    // Positional model overrides HIX2_MODEL, while a second positional model is still rejected
    {
        var env_map = std.StringHashMap([]const u8).init(std.testing.allocator);
        defer env_map.deinit();
        try env_map.put("HIX2_MODEL", "/models/a");
        var c = CliConfig{};
        try applyEnv(&c, env_map);
        const argv = [_][]const u8{ "serve", "/models/b" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqualStrings("/models/b", c.model_spec.?);
    }
    {
        var env_map = std.StringHashMap([]const u8).init(std.testing.allocator);
        defer env_map.deinit();
        try env_map.put("HIX2_MODEL", "/models/a");
        var c = CliConfig{};
        try applyEnv(&c, env_map);
        const argv = [_][]const u8{ "serve", "/models/b", "/models/c" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }

    // Multi-GPU suites require explicit --gpus
    for ([_][]const u8{ "tp", "p2p", "qwen4-tp" }) |suite| {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", suite };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, std.testing.allocator, &dw));

        const argv_ok = [_][]const u8{ "test", suite, "--gpus", "2,3" };
        var it_ok = SliceArgIter{ .items = &argv_ok };
        var c_ok = CliConfig{};
        try applyArgs(&c_ok, &it_ok, &dw);
        const gpus = try resolveGpuList(&c_ok, std.testing.allocator, &dw);
        defer std.testing.allocator.free(gpus);
        try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, gpus);
    }

    // --moe-act accepts a8/a16 and rejects unknown values
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--moe-act", "a16" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(continuous_batch.MoePrefillAct.fp16, c.moe_prefill_act.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--moe-act=a8" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(continuous_batch.MoePrefillAct.int8, c.moe_prefill_act.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--moe-act", "fp8" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyArgs supports --profile <mode> on serve/test and rejects invalid values" {
    var discard_buf: [256]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--profile", "full" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(prof_mod.ProfMode.full, c.prof_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "real-qwen4", "--profile=phase" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(prof_mod.ProfMode.phase, c.prof_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "org/repo", "--profile", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyArgs parses quality subcommand and validates required flags" {
    var discard_buf: [512]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality",
            "--base",
            "/models/base.hix2pack",
            "--quant",
            "/models/quant.hix2pack",
            "--tokenizer",
            "/models/tokenizer.json",
            "--text",
            "/tmp/corpus.txt",
            "--gpus",
            "3",
            "--max-tokens",
            "128",
            "--out",
            "/tmp/report.json",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.quality, c.command);
        try std.testing.expectEqualStrings("/models/base.hix2pack", c.quality_base_path.?);
        try std.testing.expectEqualStrings("/models/quant.hix2pack", c.quality_quant_path.?);
        try std.testing.expectEqualStrings("/models/tokenizer.json", c.tokenizer_path.?);
        try std.testing.expectEqualStrings("/tmp/corpus.txt", c.quality_text_path.?);
        try std.testing.expectEqualStrings("3", c.gpus_csv.?);
        try std.testing.expectEqual(@as(usize, 128), c.quality_max_tokens_opt.?);
        try std.testing.expectEqualStrings("/tmp/report.json", c.quality_out_path.?);
        try std.testing.expect(c.hasGpuAction());
        try std.testing.expect(!c.shouldResolveModel());
    }

    // --help must short-circuit required-flag validation.
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "quality", "--help" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.quality, c.command);
        try std.testing.expect(c.show_help);
    }

    // Missing --base is reported by name.
    {
        var err_buf: [256]u8 = undefined;
        var ew = std.Io.Writer.fixed(&err_buf);
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus", "0",
        };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &ew));
        try std.testing.expect(std.mem.indexOf(u8, err_buf[0..ew.end], "--base") != null);
    }

    // Missing --gpus is reported by name.
    {
        var err_buf: [256]u8 = undefined;
        var ew = std.Io.Writer.fixed(&err_buf);
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c",
        };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &ew));
        try std.testing.expect(std.mem.indexOf(u8, err_buf[0..ew.end], "--gpus") != null);
    }

    // --max-tokens rejects values below 2.
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus", "0", "--max-tokens", "1",
        };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyArgs parses quality gate profiles and validates flags" {
    var discard_buf: [8192]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);
    defer cli_quality.resetOptions();

    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality",
            "--base",
            "/b",
            "--quant",
            "/q",
            "--tokenizer",
            "/t",
            "--text",
            "/c",
            "--gpus",
            "0",
            "--target-bpw",
            "2.75",
            "--activation",
            "a8",
            "--gate-tier",
            "near",
            "--bootstrap",
            "128",
            "--min-tokens",
            "4096",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.quality, c.command);
        try std.testing.expectEqual(ppl.TargetBpw.bpw_2_75, c.quality_target_bpw);
        try std.testing.expectEqual(ppl.Activation.a8, c.quality_activation);
        try std.testing.expectEqual(ppl.GateTier.near, c.quality_gate_tier);
        try std.testing.expectEqual(@as(usize, 128), c.quality_bootstrap);
        try std.testing.expectEqual(@as(usize, 4096), c.quality_min_tokens);
        const opts = cli_quality.getOptions();
        try std.testing.expectEqual(ppl.TargetBpw.bpw_2_75, opts.target_bpw);
        try std.testing.expectEqual(ppl.Activation.a8, opts.activation);
        try std.testing.expectEqual(ppl.GateTier.near, opts.gate_tier);
        try std.testing.expectEqual(@as(usize, 128), opts.bootstrap_samples);
        try std.testing.expectEqual(@as(usize, 4096), opts.min_tokens);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus=0",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(ppl.TargetBpw.bpw_3_0, c.quality_target_bpw);
        try std.testing.expectEqual(ppl.Activation.a16, c.quality_activation);
        try std.testing.expectEqual(ppl.GateTier.production, c.quality_gate_tier);
        try std.testing.expectEqual(@as(usize, 1000), c.quality_bootstrap);
        try std.testing.expectEqual(@as(usize, 50000), c.quality_min_tokens);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "quality",          "--base=/b",        "--quant=/q",             "--tokenizer=/t", "--text=/c",      "--gpus=0",
            "--target-bpw=3.0", "--activation=a16", "--gate-tier=production", "--bootstrap=7",  "--min-tokens=2",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(ppl.TargetBpw.bpw_3_0, c.quality_target_bpw);
        try std.testing.expectEqual(@as(usize, 7), c.quality_bootstrap);
        try std.testing.expectEqual(@as(usize, 2), c.quality_min_tokens);
    }

    const base_argv = [_][]const u8{ "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus", "0" };
    const bad = [_]struct { flag: []const u8, val: []const u8 }{
        .{ .flag = "--target-bpw", .val = "2.5" },
        .{ .flag = "--activation", .val = "a4" },
        .{ .flag = "--gate-tier", .val = "strict" },
        .{ .flag = "--bootstrap", .val = "0" },
        .{ .flag = "--bootstrap", .val = "1000001" },
        .{ .flag = "--min-tokens", .val = "0" },
        .{ .flag = "--bootstrap", .val = "abc" },
        .{ .flag = "--min-tokens", .val = "abc" },
    };
    for (bad) |b| {
        var c = CliConfig{};
        var argv_buf: [24][]const u8 = undefined;
        var len: usize = 0;
        for (base_argv) |a| {
            argv_buf[len] = a;
            len += 1;
        }
        argv_buf[len] = b.flag;
        len += 1;
        argv_buf[len] = b.val;
        len += 1;
        var it = SliceArgIter{ .items = argv_buf[0..len] };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "quality", "--base", "/b", "--quant", "/q", "--tokenizer", "/t", "--text", "/c", "--gpus", "0", "--activation", "--min-tokens", "10" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "quality help lists gate profile flags" {
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try printUsage(.quality, &w);
    const text = buf[0..w.end];
    for ([_][]const u8{ "--target-bpw", "--activation", "--gate-tier", "--bootstrap", "--min-tokens" }) |flag| {
        try std.testing.expect(std.mem.indexOf(u8, text, flag) != null);
    }
}

test "applyArgs supports --speculator and --mtp-model and rejects invalid values" {
    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--speculator=mtp", "--mtp-model", "/tmp/mtp.safetensors" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.SpeculatorMode.mtp, c.speculator_mode);
        try std.testing.expectEqualStrings("/tmp/mtp.safetensors", c.mtp_model_spec.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--speculator=solospec", "--solospec-adapter", "/tmp/solospec_dir", "--solospec-lossy-topk", "4", "--solospec-litetree", "on", "--solospec-block", "16" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.SpeculatorMode.solospec, c.speculator_mode);
        try std.testing.expectEqualStrings("/tmp/solospec_dir", c.solospec_adapter_spec.?);
        try std.testing.expectEqual(@as(u32, 4), c.solospec_lossy_topk);
        try std.testing.expectEqual(spec.LiteTreeMode.on, c.solospec_litetree);
        try std.testing.expectEqual(spec.SoloSpecBlockMode.b16, c.solospec_block);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--speculator=solospec", "--solospec-adapter", "/tmp/solospec_dir", "--solospec-block", "6" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.SoloSpecBlockMode.b6, c.solospec_block);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--speculator=solospec", "--solospec-adapter", "/tmp/solospec_dir", "--solospec-block=4" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.SoloSpecBlockMode.b4, c.solospec_block);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--speculator=dspine2" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.SpeculatorMode.dspine2, c.speculator_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--speculator", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    {
        var c = CliConfig{};
        try std.testing.expectEqual(spec.MtpStepsMode.auto, c.mtp_steps);
        try std.testing.expect(!c.mtp_steps_explicit);
        const argv = [_][]const u8{ "serve", "/tmp/m5.hix2pack", "--mtp-steps=2" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.MtpStepsMode.k2, c.mtp_steps);
        try std.testing.expect(c.mtp_steps_explicit);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/m5.hix2pack", "--mtp-steps", "auto" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.MtpStepsMode.auto, c.mtp_steps);
        try std.testing.expect(c.mtp_steps_explicit);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/m5.hix2pack", "--mtp-steps", "3" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.MtpStepsMode.k3, c.mtp_steps);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/m5.hix2pack", "--mtp-steps", "4" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(spec.MtpStepsMode.k4, c.mtp_steps);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/m5.hix2pack", "--mtp-steps", "6" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    {
        var c = CliConfig{};
        try std.testing.expect(!c.no_vision);
        const argv = [_][]const u8{ "serve", "/tmp/m5.hix2pack", "--no-vision" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expect(c.no_vision);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/m5.hix2pack", "--no-vision=1" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    {
        var c = CliConfig{};
        try std.testing.expect(!c.allow_no_engram);
        const argv = [_][]const u8{ "serve", "/tmp/ds41", "--allow-no-engram" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expect(c.allow_no_engram);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/ds41", "--allow-no-engram=1" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "deepseek41", "--model", "/tmp/ds41", "--allow-no-engram" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expect(c.run_bench_deepseek41);
        try std.testing.expect(c.allow_no_engram);
    }
}

test "applyArgs shares autotune flag parser with serve and preserves .off default" {
    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(live_autotune.AutotuneMode.off, c.autotune_mode);
        try std.testing.expectEqual(@as(?[]const u8, null), c.tune_cache_dir);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--autotune=bandit", "--tune-cache-dir", "/tmp/hix2_tune" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(live_autotune.AutotuneMode.bandit, c.autotune_mode);
        try std.testing.expectEqualStrings("/tmp/hix2_tune", c.tune_cache_dir.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--autotune", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
}

test "applyArgs parses --steer-* GLP options and rejects invalid values" {
    var discard_buf: [512]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "serve",
            "/tmp/q4.hix2pack",
            "--steer-file",
            "/tmp/steer.gguf",
            "--steer-alpha",
            "0.75",
            "--steer-layers=12-24,28",
            "--steer-allow-hook-mismatch",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqualStrings("/tmp/steer.gguf", c.steer_file.?);
        try std.testing.expectApproxEqAbs(@as(f32, 0.75), c.steer_alpha.?, 1e-6);
        try std.testing.expectEqualStrings("12-24,28", c.steer_layers.?);
        try std.testing.expect(c.steer_allow_hook_mismatch);
    }
    // Negative and zero alphas are valid
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--steer-file=/tmp/s.gguf", "--steer-alpha=-1.25" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectApproxEqAbs(@as(f32, -1.25), c.steer_alpha.?, 1e-6);
    }
    // Reject non-finite alpha
    for ([_][]const u8{ "nan", "inf", "-inf", "abc" }) |bad_alpha| {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--steer-alpha", bad_alpha };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    // Reject --steer-allow-hook-mismatch=1 and empty --steer-layers
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--steer-allow-hook-mismatch=1" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--steer-layers", "  " };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    // Help text includes mandatory Matt Suiche / weightle.ss attribution
    {
        var hbuf: [16384]u8 = undefined;
        var hw = std.Io.Writer.fixed(&hbuf);
        try printUsage(.serve, &hw);
        const help_s = hbuf[0..hw.end];
        try std.testing.expect(std.mem.indexOf(u8, help_s, "@msuiche") != null);
        try std.testing.expect(std.mem.indexOf(u8, help_s, "github.com/msuiche/weightless") != null);
        try std.testing.expect(std.mem.indexOf(u8, help_s, "GLP v1-v5 & ASP") != null);
        try std.testing.expect(std.mem.indexOf(u8, help_s, "--moe-topk") != null);
        try std.testing.expect(std.mem.indexOf(u8, help_s, "--moe-token-alpha") != null);
        try std.testing.expect(std.mem.indexOf(u8, help_s, "2612.13386") != null);
    }
}

test "applyArgs and applyEnv parse --moe-topk and --moe-token-alpha with CLI override" {
    var discard_buf: [512]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);

    {
        var env_map = std.StringHashMap([]const u8).init(std.testing.allocator);
        defer env_map.deinit();
        try env_map.put("HIX2_MOE_TOPK", "4");
        try env_map.put("HIX2_MOE_TOKEN_ALPHA", "off");

        var c = CliConfig{};
        try applyEnv(&c, env_map);
        try std.testing.expectEqual(@as(?u32, 4), c.moe_topk);
        try std.testing.expectEqual(model_config.MoeTokenAlphaMode.off, c.moe_token_alpha);
        try std.testing.expect(c.moe_token_alpha_explicit);

        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--moe-topk=16", "--moe-token-alpha", "on" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(@as(?u32, 16), c.moe_topk);
        try std.testing.expectEqual(model_config.MoeTokenAlphaMode.on, c.moe_token_alpha);
        try std.testing.expectEqual(moe_adaptive_skip.MoeAdaptiveSkipMode.off, c.moe_adaptive_skip);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--moe-adaptive-skip=auto" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(moe_adaptive_skip.MoeAdaptiveSkipMode.auto, c.moe_adaptive_skip);
        const argv_off = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--moe-adaptive-skip", "off" };
        var it_off = SliceArgIter{ .items = &argv_off };
        try applyArgs(&c, &it_off, &disc.writer);
        try std.testing.expectEqual(moe_adaptive_skip.MoeAdaptiveSkipMode.off, c.moe_adaptive_skip);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--moe-adaptive-skip", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    // --spec-suffix CLI flag parsing (default: off)
    {
        var c = CliConfig{};
        try std.testing.expectEqual(spec.SuffixSpecMode.off, c.suffix_spec_mode);
        const on_argv = [_][]const u8{ "serve", "/models/m", "--spec-suffix", "on" };
        var on_it = SliceArgIter{ .items = &on_argv };
        try applyArgs(&c, &on_it, &disc.writer);
        try std.testing.expectEqual(spec.SuffixSpecMode.on, c.suffix_spec_mode);
        const auto_argv = [_][]const u8{ "serve", "/models/m", "--spec-suffix", "auto" };
        var auto_it = SliceArgIter{ .items = &auto_argv };
        try applyArgs(&c, &auto_it, &disc.writer);
        try std.testing.expectEqual(spec.SuffixSpecMode.auto, c.suffix_spec_mode);
        const off_argv = [_][]const u8{ "serve", "/models/m", "--spec-suffix=off" };
        var off_it = SliceArgIter{ .items = &off_argv };
        try applyArgs(&c, &off_it, &disc.writer);
        try std.testing.expectEqual(spec.SuffixSpecMode.off, c.suffix_spec_mode);
        const bad_argv = [_][]const u8{ "serve", "/models/m", "--spec-suffix", "bogus" };
        var bad_it = SliceArgIter{ .items = &bad_argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &bad_it, &disc.writer));
    }
    for ([_][]const u8{ "0", "17", "abc" }) |bad_k| {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--moe-topk", bad_k };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--moe-token-alpha", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    // --p2p flag parses auto|on|off across serve and test commands and rejects invalid values
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--p2p", "off" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(@as(?util_mod.env.P2pMode, .off), c.p2p_mode_opt);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "p2p", "--gpus", "0,1", "--p2p=on" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(@as(?util_mod.env.P2pMode, .on), c.p2p_mode_opt);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--p2p", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    // --p2p-cached flag defaults to auto, parses auto|on|off (including =form), and rejects invalid values
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(util_mod.env.P2pMode.auto, c.p2p_cached_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--p2p-cached", "on" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(util_mod.env.P2pMode.on, c.p2p_cached_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--p2p-cached", "off" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(util_mod.env.P2pMode.off, c.p2p_cached_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "p2p", "--gpus", "0,1,2,3", "--p2p-cached=on" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(util_mod.env.P2pMode.on, c.p2p_cached_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--p2p-cached", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
    // --wmma <auto|on|off|1|0> / --no-wmma, --host-embed/--no-host-embed, and --host-vision/--no-host-vision work across serve, test, and bench
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--wmma", "on", "--host-embed", "--host-vision", "--cpu-tail" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(util_mod.common.WmmaMode.on, c.wmma_mode);
        try std.testing.expectEqual(@as(?bool, true), c.host_embed_opt);
        try std.testing.expectEqual(@as(?bool, true), c.host_vision_opt);
        try std.testing.expectEqual(@as(?bool, true), c.cpu_tail_opt);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "test", "glimmer", "--wmma=0", "--no-host-embed", "--no-host-vision", "--no-cpu-tail", "--gpus", "0" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(util_mod.common.WmmaMode.off, c.wmma_mode);
        try std.testing.expectEqual(@as(?bool, false), c.host_embed_opt);
        try std.testing.expectEqual(@as(?bool, false), c.host_vision_opt);
        try std.testing.expectEqual(@as(?bool, false), c.cpu_tail_opt);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/ds41" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(@as(?bool, null), c.host_embed_opt);
        try std.testing.expectEqual(@as(?bool, null), c.host_vision_opt);
        try std.testing.expectEqual(@as(?bool, null), c.cpu_tail_opt);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/lfm3.hix2pack", "--spotlight", "--spotlight-head", "/tmp/spotlight_head.safetensors" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expect(c.spotlight);
        try std.testing.expectEqualStrings("/tmp/spotlight_head.safetensors", c.spotlight_head_path.?);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "bench", "attn", "--no-wmma" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &disc.writer);
        try std.testing.expectEqual(util_mod.common.WmmaMode.off, c.wmma_mode);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q4.hix2pack", "--wmma", "bogus" };
        var it = SliceArgIter{ .items = &argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &disc.writer));
    }
}

pub fn resolveEffectiveBackendKind(
    requested: hal.BackendKind,
    is_modernbert_serve: bool,
    run_smoke: bool,
) hal.BackendKind {
    // ModernBERT inference executes on CPU SIMD on all platforms (including macOS where
    // `CliConfig.backend_kind` defaults to `.metal`, and Linux where it defaults to `.kfd_aql`).
    if (is_modernbert_serve and !run_smoke) return .cpu;
    return requested;
}

test "resolveEffectiveBackendKind selects cpu for ModernBERT serve across platform defaults" {
    try std.testing.expectEqual(hal.BackendKind.cpu, resolveEffectiveBackendKind(.metal, true, false));
    try std.testing.expectEqual(hal.BackendKind.cpu, resolveEffectiveBackendKind(.kfd_aql, true, false));
    try std.testing.expectEqual(hal.BackendKind.cpu, resolveEffectiveBackendKind(.hip_thin, true, false));
    try std.testing.expectEqual(hal.BackendKind.cpu, resolveEffectiveBackendKind(.cpu, true, false));
    try std.testing.expectEqual(hal.BackendKind.metal, resolveEffectiveBackendKind(.metal, true, true));
    try std.testing.expectEqual(hal.BackendKind.metal, resolveEffectiveBackendKind(.metal, false, false));
    try std.testing.expectEqual(hal.BackendKind.kfd_aql, resolveEffectiveBackendKind(.kfd_aql, false, false));
}

pub const SliceArgIter = struct {
    items: []const []const u8,
    idx: usize = 0,

    pub fn next(self: *SliceArgIter) ?[]const u8 {
        if (self.idx >= self.items.len) return null;
        const v = self.items[self.idx];
        self.idx += 1;
        return v;
    }
};

test "applyArgs parses init-config subcommand, defaults, flags, and error cases" {
    var discard_buf: [1024]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "init-config", "omp" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.@"init-config", c.command);
        try std.testing.expectEqual(@as(?cli_init_config.Target, .omp), c.init_config_target);
        try std.testing.expectEqualStrings(cli_init_config.DEFAULT_URL, c.init_config_url);
        try std.testing.expectEqualStrings(cli_init_config.DEFAULT_MODEL, c.init_config_model);
        try std.testing.expect(c.init_config_spotlight_url == null);
        try std.testing.expect(c.init_config_model_profile == null);
        try std.testing.expect(!c.init_config_write);
        try std.testing.expect(!c.init_config_force);
        try std.testing.expect(!c.hasGpuAction());
        try std.testing.expect(!c.shouldResolveModel());
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "init-config",
            "omp",
            "--url",
            "http://127.0.0.1:9000",
            "--model=Mistral-5",
            "--model-profile",
            "qwen4",
            "--spotlight-url",
            "http://127.0.0.1:8001",
            "--write",
            "--force",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqualStrings("http://127.0.0.1:9000", c.init_config_url);
        try std.testing.expectEqualStrings("Mistral-5", c.init_config_model);
        try std.testing.expectEqual(@as(?cli_init_config.ModelProfile, .qwen4), c.init_config_model_profile);
        try std.testing.expectEqualStrings("http://127.0.0.1:8001", c.init_config_spotlight_url.?);
        try std.testing.expect(c.init_config_write);
        try std.testing.expect(c.init_config_force);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "init-config", "pi", "--model-profile=hy41", "--model", "hy41-flash", "--spotlight-url", "http://127.0.0.1:8001" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(@as(?cli_init_config.Target, .pi), c.init_config_target);
        try std.testing.expectEqual(@as(?cli_init_config.ModelProfile, .hy41), c.init_config_model_profile);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "init-config", "opencode", "--model-profile", "qwen4" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(@as(?cli_init_config.Target, .opencode), c.init_config_target);
        try std.testing.expectEqual(@as(?cli_init_config.ModelProfile, .qwen4), c.init_config_model_profile);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "init-config", "freehand", "--url", "http://127.0.0.1:8000", "--model", "qwen4-35b-a3b" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(@as(?cli_init_config.Target, .freehand), c.init_config_target);
    }
    // Missing target, unknown target, invalid --model-profile, --model-profile/--spotlight-url with freehand, --force without --write, non-loopback http for freehand
    const bad_cases = [_][]const []const u8{
        &.{"init-config"},
        &.{ "init-config", "cursor" },
        &.{ "init-config", "omp", "--model-profile", "mistral" },
        &.{ "init-config", "omp", "--model-profile" },
        &.{ "init-config", "freehand", "--model-profile", "qwen4" },
        &.{ "init-config", "freehand", "--spotlight-url", "http://127.0.0.1:8001" },
        &.{ "init-config", "omp", "--force" },
        &.{ "init-config", "freehand", "--url", "http://192.168.1.84:8000" },
        &.{ "init-config", "omp", "--write=1" },
        &.{ "init-config", "omp", "freehand" },
    };
    for (bad_cases) |argv| {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = argv };
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
    // Help output lists key options
    {
        var hbuf: [2048]u8 = undefined;
        var hw = std.Io.Writer.fixed(&hbuf);
        try printUsage(.@"init-config", &hw);
        const text = hbuf[0..hw.end];
        for ([_][]const u8{ "omp", "freehand", "pi", "opencode", "--url", "--model", "--model-profile", "--spotlight-url", "--write", "--force" }) |tok| {
            try std.testing.expect(std.mem.indexOf(u8, text, tok) != null);
        }
    }
}

test "applyArgs parses --kv-o1 and --kv-o1-budget and rejects invalid values" {
    var discard_buf: [1024]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        const c = CliConfig{};
        try std.testing.expectEqual(kv_o1.KvO1Mode.off, c.kv_o1_mode);
        try std.testing.expectEqual(@as(u32, 4096), c.kv_o1_budget_tokens);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/g.hix2pack", "--kv-o1", "on", "--kv-o1-budget", "8192" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(kv_o1.KvO1Mode.active_fuse, c.kv_o1_mode);
        try std.testing.expectEqual(@as(u32, 8192), c.kv_o1_budget_tokens);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/g.hix2pack", "--kv-o1=shadow", "--kv-o1-budget=256" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(kv_o1.KvO1Mode.shadow_observe, c.kv_o1_mode);
        try std.testing.expectEqual(@as(u32, 256), c.kv_o1_budget_tokens);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/g.hix2pack", "--kv-o1", "off" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(kv_o1.KvO1Mode.off, c.kv_o1_mode);
    }
    const bad_cases = [_][]const []const u8{
        &.{ "serve", "/tmp/g.hix2pack", "--kv-o1", "bogus" },
        &.{ "serve", "/tmp/g.hix2pack", "--kv-o1=" },
        &.{ "serve", "/tmp/g.hix2pack", "--kv-o1" },
        &.{ "serve", "/tmp/g.hix2pack", "--kv-o1-budget", "0" },
        &.{ "serve", "/tmp/g.hix2pack", "--kv-o1-budget", "128" },
        &.{ "serve", "/tmp/g.hix2pack", "--kv-o1-budget", "abc" },
        &.{ "serve", "/tmp/g.hix2pack", "--kv-o1-budget", "2000000" },
        &.{ "serve", "/tmp/g.hix2pack", "--kv-o1-budget=" },
    };
    for (bad_cases) |argv| {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = argv };
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyArgs parses --tp including non-power-of-2 TP=3 and rejects mismatches" {
    var discard_buf: [512]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q.hix2pack", "--gpus", "1,2,3", "--tp", "3" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        const gpus = try resolveGpuList(&c, std.testing.allocator, &dw);
        defer std.testing.allocator.free(gpus);
        try std.testing.expectEqual(@as(u32, 3), c.tp_world);
        try std.testing.expectEqual(@as(usize, 3), gpus.len);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q.hix2pack", "--gpus", "1,2,3,4", "--tp=3" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, std.testing.allocator, &dw));
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q.hix2pack", "--tp", "3" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, std.testing.allocator, &dw));
    }
    const bad_tp = [_][]const []const u8{
        &.{ "serve", "/tmp/q.hix2pack", "--tp", "0" },
        &.{ "serve", "/tmp/q.hix2pack", "--tp", "9" },
        &.{ "serve", "/tmp/q.hix2pack", "--tp", "abc" },
    };
    for (bad_tp) |argv| {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = argv };
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyArgs parses --pp and --pp-splits and enforces TP * PP == gpus.len" {
    var discard_buf: [512]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q.hix2pack", "--gpus", "1,2,3", "--pp", "3", "--pp-splits", "14,13,13" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(@as(u32, 3), c.pp_world);
        try std.testing.expectEqualStrings("14,13,13", c.pp_splits_csv.?);
        const gpus = try resolveGpuList(&c, std.testing.allocator, &dw);
        defer std.testing.allocator.free(gpus);
        try std.testing.expectEqual(@as(usize, 3), gpus.len);
        try std.testing.expectEqual(@as(u32, 1), c.tp_world);
    }
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q.hix2pack", "--gpus", "1,2,3,4", "--pp=2" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        const gpus = try resolveGpuList(&c, std.testing.allocator, &dw);
        defer std.testing.allocator.free(gpus);
        try std.testing.expectEqual(@as(u32, 2), c.tp_world);
        try std.testing.expectEqual(@as(u32, 2), c.pp_world);
    }
    // Non-divisible TP * PP != gpus.len rejected.
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q.hix2pack", "--gpus", "1,2,3,4", "--pp", "3" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, std.testing.allocator, &dw));
    }
    // Wrong --pp-splits count rejected at resolve time.
    {
        var c = CliConfig{};
        const argv = [_][]const u8{ "serve", "/tmp/q.hix2pack", "--gpus", "1,2,3", "--pp", "3", "--pp-splits", "20,20" };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, std.testing.allocator, &dw));
    }
    // Out-of-range --pp rejected.
    const bad_pp = [_][]const []const u8{
        &.{ "serve", "/tmp/q.hix2pack", "--pp", "0" },
        &.{ "serve", "/tmp/q.hix2pack", "--pp", "99" },
        &.{ "serve", "/tmp/q.hix2pack", "--pp", "abc" },
        &.{ "serve", "/tmp/q.hix2pack", "--pp-splits", "   " },
    };
    for (bad_pp) |argv| {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = argv };
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "prefill chunk override uses the same range in serve and test" {
    var buf: [256]u8 = undefined;
    const commands = [_][]const []const u8{
        &.{ "serve", "org/repo", "--prefill-chunk", "4096" },
        &.{ "test", "real-qwen4", "--prefill-chunk", "4096" },
    };
    for (commands) |argv| {
        var it = SliceArgIter{ .items = argv };
        var cli = CliConfig{};
        var out = std.Io.Writer.fixed(&buf);
        try applyArgs(&cli, &it, &out);
        try std.testing.expectEqual(@as(?usize, 4096), cli.prefill_chunk_opt);
    }
}

test "prefill chunk serving rejects architectures without an override" {
    const supported = [_]model_config.ModelArch{ .deepseek41, .hy41, .qwen4_moe };
    const unsupported = [_]model_config.ModelArch{.inkling2_loop};
    var cli: CliConfig = .{ .command = .serve, .prefill_chunk_opt = 32 };
    var buf: [160]u8 = undefined;
    var out = std.Io.Writer.fixed(&buf);
    for (supported) |arch| try cli.validateServePrefillChunk(arch, &out);
    for (unsupported) |arch| {
        out = std.Io.Writer.fixed(&buf);
        try std.testing.expectError(error.InvalidArgs, cli.validateServePrefillChunk(arch, &out));
        try std.testing.expect(std.mem.indexOf(u8, out.buffered(), @tagName(arch)) != null);
    }
    cli.prefill_chunk_opt = null;
    try cli.validateServePrefillChunk(.inkling2_loop, &out);
    cli.command = .@"test";
    cli.prefill_chunk_opt = 32;
    try cli.validateServePrefillChunk(.inkling2_loop, &out);
}

test "parse --prefill-span validates range and deepseek41-only serve guard" {
    var out_buf: [256]u8 = undefined;
    var out = std.Io.Writer.fixed(&out_buf);
    var cli = CliConfig{};
    const argv_ok = [_][]const u8{ "serve", "org/repo", "--prefill-span", "8", "--no-sdma" };
    var it_ok = SliceArgIter{ .items = &argv_ok };
    try applyArgs(&cli, &it_ok, &out);
    try std.testing.expectEqual(@as(?usize, 8), cli.prefill_span_opt);
    try std.testing.expect(cli.sdma_explicit);
    try std.testing.expect(!cli.sdma_enabled);
    try cli.validateServePrefillSpan(.deepseek41, &out);
    try std.testing.expectError(error.InvalidArgs, cli.validateServePrefillSpan(.qwen4_moe, &out));
    var cli_bad = CliConfig{};
    const argv_bad = [_][]const u8{ "serve", "org/repo", "--prefill-span", "17" };
    var it_bad = SliceArgIter{ .items = &argv_bad };
    try std.testing.expectError(error.InvalidArgs, applyArgs(&cli_bad, &it_bad, &out));
}

test "parse --approx-prefill is default-off and deepseek41-only" {
    var out_buf: [256]u8 = undefined;
    var out = std.Io.Writer.fixed(&out_buf);
    const cli_def = CliConfig{};
    try std.testing.expect(!cli_def.approx_prefill);
    var cli = CliConfig{};
    const argv_ok = [_][]const u8{ "serve", "org/repo", "--approx-prefill", "--no-sdma" };
    var it_ok = SliceArgIter{ .items = &argv_ok };
    try applyArgs(&cli, &it_ok, &out);
    try std.testing.expect(cli.approx_prefill);
    try cli.validateServeApproxPrefill(.deepseek41, &out);
    try std.testing.expectError(error.InvalidArgs, cli.validateServeApproxPrefill(.qwen4_moe, &out));
}

test "hix2 music CLI parsing and validation" {
    var discard_buf: [1024]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "music",      "--model",     "/tmp/ace", "--prompt", "lo-fi synth", "--out", "/tmp/out.wav",
            "--duration", "0.5",         "--steps",  "4",        "--guidance",  "2.5",   "--seed",
            "123",        "--scheduler", "heun",     "--format", "f32",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.music, c.command);
        try std.testing.expectEqualStrings("/tmp/ace", c.music_model_dir.?);
        try std.testing.expectEqualStrings("lo-fi synth", c.music_prompt.?);
        try std.testing.expectEqualStrings("/tmp/out.wav", c.music_out_path.?);
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), c.music_duration_sec, 1e-6);
        try std.testing.expectEqual(@as(?u32, 4), c.music_steps_opt);
        try std.testing.expectEqual(@as(u64, 123), c.music_seed);
        try std.testing.expectEqualStrings("heun", c.music_scheduler);
        try std.testing.expectEqualStrings("f32", c.music_format);
    }
    const bad = [_][]const []const u8{
        &.{ "music", "--prompt", "x", "--out", "o.wav" },
        &.{ "music", "--model", "m", "--out", "o.wav" },
        &.{ "music", "--model", "m", "--prompt", "x" },
        &.{ "music", "--model", "m", "--prompt", "x", "--out", "o.wav", "--scheduler", "ddim" },
        &.{ "music", "--model", "m", "--prompt", "x", "--out", "o.wav", "--duration", "-1" },
    };
    for (bad) |argv| {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = argv };
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "hix2 video CLI parsing and validation" {
    var discard_buf: [1024]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);
    {
        var c = CliConfig{};
        const argv = [_][]const u8{
            "video",   "--model", "/tmp/h3",    "--prompt",         "drone over fjord", "--out", "/tmp/out.y4m",
            "--steps", "4",       "--guidance", "3.0",              "--seed",           "77",    "--scheduler",
            "heun",    "--codec", "hevc",       "--encode-backend", "vcn_enc",
        };
        var it = SliceArgIter{ .items = &argv };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.video, c.command);
        try std.testing.expectEqualStrings("/tmp/h3", c.video_model_dir.?);
        try std.testing.expectEqualStrings("drone over fjord", c.video_prompt.?);
        try std.testing.expectEqualStrings("/tmp/out.y4m", c.video_out_path.?);
        try std.testing.expectEqualStrings("hevc", c.video_codec);
        try std.testing.expectEqualStrings("vcn_enc", c.video_encode_backend);
    }
    const bad = [_][]const []const u8{
        &.{ "video", "--prompt", "x", "--out", "o.y4m" },
        &.{ "video", "--model", "m", "--out", "o.y4m" },
        &.{ "video", "--model", "m", "--prompt", "x" },
        &.{ "video", "--model", "m", "--prompt", "x", "--out", "o.y4m", "--codec", "vp9" },
        &.{ "video", "--model", "m", "--prompt", "x", "--out", "o.y4m", "--encode-backend", "nvenc" },
    };
    for (bad) |argv| {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = argv };
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "help text lists all commands, speculators, test suites, and bench suites" {
    var buf: [16384]u8 = undefined;

    var w = std.Io.Writer.fixed(&buf);
    try printUsage(.help, &w);
    for ([_][]const u8{ "hix2 serve", "hix2 pack", "hix2 test", "hix2 bench", "hix2 quality", "hix2 tune-experts", "hix2 init-config", "hix2 music", "hix2 video" }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, buf[0..w.end], tok) != null);
    }

    w = std.Io.Writer.fixed(&buf);
    try printUsage(.serve, &w);
    for ([_][]const u8{ "dspine", "dspine2", "--mtp-steps", "--lm-head-i8", "--host-embed", "--decode-qos", "--no-expert-profile-save" }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, buf[0..w.end], tok) != null);
    }

    w = std.Io.Writer.fixed(&buf);
    try printUsage(.@"test", &w);
    for ([_][]const u8{ "mistral5", "mistral5-vision", "glimmer", "deepseek-engram-mtp" }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, buf[0..w.end], tok) != null);
    }

    w = std.Io.Writer.fixed(&buf);
    try printUsage(.bench, &w);
    for ([_][]const u8{ "hi4", "hi4-v2", "metal-media" }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, buf[0..w.end], tok) != null);
    }
}

test "V620 preset applies only to serve and preserves explicit options in either order" {
    var buf: [1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    const argv = [_][]const u8{ "serve", "model", "--max-active-seqs", "2", "--no-sdma", "--preset", "ds41-fitq2-v620-tp4", "--mtp-model", "draft", "--prefill-chunk", "2048" };
    var it = SliceArgIter{ .items = &argv };
    var c = CliConfig{ .backend_kind = .kfd_aql };
    try applyArgs(&c, &it, &w);
    try std.testing.expectEqual(@as(u32, 4), c.tp_world_opt.?);
    try std.testing.expectEqualStrings("0,1,2,3", c.gpus_csv.?);
    const devices = try resolveGpuList(&c, std.testing.allocator, &w);
    defer std.testing.allocator.free(devices);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, devices);
    try std.testing.expectEqual(@as(u32, 4), c.tp_world);
    try std.testing.expect(!c.sdma_enabled and c.max_active_seqs == 2 and c.prefill_chunk_opt.? == 2048);
    try std.testing.expect(c.speculator_mode == .dspark and c.mtp_steps == .k5);
    try std.testing.expect(c.max_seq_len_opt.? == 262144 and c.moe_offload_pct.? == 79);
    const preset = util_mod.env.fitq2_preset;
    try std.testing.expectEqualStrings("1", preset.fallback(c.fitq2_preset, "HIX2_DS41_FITQ2_GROUPED_VERIFY").?);
    try std.testing.expect(preset.fallback(.off, "HIX2_DS41_FITQ2_GROUPED_VERIFY") == null);
    try std.testing.expect(preset.active == .off);
}

test "V620 preset rejects unknown, repeated and conflicting options" {
    const key = "--preset=ds41-fitq2-v620-tp4";
    const cases = [_][]const []const u8{
        &.{ "serve", "model", "--preset", "unknown" },
        &.{ "serve", "model", "--mtp-steps=5" },
        &.{ "serve", "model", key },
        &.{ "serve", "model", key, key, "--mtp-model", "draft" },
        &.{ "serve", "model", key, "--tp", "2", "--mtp-model", "draft" },
        &.{ "serve", "model", "--backend", "cpu", key, "--mtp-model", "draft" },
    };
    for (cases) |argv| {
        var buf: [512]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        var c = CliConfig{};
        var it = SliceArgIter{ .items = argv };
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &w));
    }
}

test "V620 preset keeps ordinary serve unchanged and works with --profile" {
    var buf: [1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    const args = [_][]const u8{ "serve", "model" };
    var plain = SliceArgIter{ .items = &args };
    var c = CliConfig{};
    try applyArgs(&c, &plain, &w);
    try std.testing.expect(c.fitq2_preset == .off and c.tp_world_opt == null);
    const opts = [_][]const u8{ "serve", "model", "--preset=ds41-fitq2-v620-tp4", "--mtp-model=draft", "--profile", "full", "--gpus=4,5,6,7", "--mtp-steps=2" };
    var it = SliceArgIter{ .items = &opts };
    var cfg = CliConfig{ .backend_kind = .kfd_aql };
    try applyArgs(&cfg, &it, &w);
    try std.testing.expect(cfg.fitq2_preset != .off and cfg.prof_mode != .off and cfg.mtp_steps == .k2);
    try std.testing.expectEqualStrings("4,5,6,7", cfg.gpus_csv.?);
    try std.testing.expect(cfg.sdma_enabled and cfg.max_active_seqs == 4 and cfg.prefill_chunk_opt.? == 4096);
    try std.testing.expect(cfg.gpu_mem_util == 0.98 and cfg.host_embed_opt.?);
}

test "V620 preset accepts D5 and explicit D3 in either order" {
    const opt = "--preset=ds41-fitq2-v620-tp4";
    const sets = [_][]const []const u8{
        &.{ "serve", "model", "--mtp-steps=3", opt, "--mtp-model=draft" },
        &.{ "serve", "model", opt, "--mtp-model=draft", "--mtp-steps=3" },
        &.{ "serve", "model", "--mtp-steps=5", opt, "--mtp-model=draft" },
    };
    for (sets, 0..) |args, idx| {
        var buf: [512]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        var it = SliceArgIter{ .items = args };
        var c = CliConfig{ .backend_kind = .kfd_aql };
        try applyArgs(&c, &it, &w);
        try std.testing.expectEqual(if (idx == 2) spec.MtpStepsMode.k5 else spec.MtpStepsMode.k3, c.mtp_steps);
    }
}

test "tune-experts CLI parsing and --no-expert-profile-save flag" {
    var discard_buf: [1024]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    // 1. serve --no-expert-profile-save
    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "serve", "/tmp/ds41", "--gpus", "0,1,2,3", "--no-expert-profile-save" } };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.serve, c.command);
        try std.testing.expect(c.no_expert_profile_save);
    }

    // 2. tune-experts reuses serve flags + corpus/out/max-tokens
    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{
            "tune-experts", "--model",      "/tmp/ds41",  "--gpus",      "4,5,6,7",
            "--corpus",     "/tmp/c.jsonl", "--out",      "/tmp/p.json", "--max-tokens",
            "96",           "--host-embed", "--kv-cache", "int8",
        } };
        try applyArgs(&c, &it, &dw);
        try std.testing.expectEqual(Command.@"tune-experts", c.command);
        try std.testing.expect(c.shouldResolveModel());
        try std.testing.expect(c.hasGpuAction());
        try std.testing.expectEqualStrings("/tmp/ds41", c.model_spec.?);
        try std.testing.expectEqualStrings("/tmp/c.jsonl", c.tune_corpus_path.?);
        try std.testing.expectEqualStrings("/tmp/p.json", c.tune_out_path.?);
        try std.testing.expectEqual(@as(u32, 96), c.tune_max_tokens);
        try std.testing.expectEqual(@as(?bool, true), c.host_embed_opt);
        try std.testing.expectEqual(kv_conv_pager.KvCacheMode.int8_per32, c.kv_cache_mode_opt.?);
    }

    // 3. tune-experts missing --model fails cleanly; --max-tokens 0 fails cleanly
    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{"tune-experts"} };
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "tune-experts", "--model", "/tmp/m", "--max-tokens", "0" } };
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}

test "applyArgs parses --pd-local and --pd-threshold-tokens and validates topology" {
    const alloc = std.testing.allocator;
    var discard_buf: [1024]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "serve", "/tmp/q4", "--gpus", "0,1,2,3", "--pd-local" } };
        try applyArgs(&c, &it, &dw);
        const ids = try resolveGpuList(&c, alloc, &dw);
        defer alloc.free(ids);
        try std.testing.expect(c.pd_local);
        try std.testing.expect(c.sdma_enabled);
        try std.testing.expectEqual(@as(u32, 2), c.tp_world);
        try std.testing.expectEqual(@as(u32, 1), c.pp_world);
        try std.testing.expect(c.pd_threshold_tokens == null);
    }
    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "serve", "/tmp/q4", "--gpus", "0,1,2,3", "--pd-local", "--pd-threshold-tokens=512" } };
        try applyArgs(&c, &it, &dw);
        const ids = try resolveGpuList(&c, alloc, &dw);
        defer alloc.free(ids);
        try std.testing.expect(c.pd_local);
        try std.testing.expectEqual(@as(?u64, 512), c.pd_threshold_tokens);
    }
    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "serve", "/tmp/q4", "--gpus", "0,1,2,3", "--pd-local", "--pp", "2" } };
        try applyArgs(&c, &it, &dw);
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, alloc, &dw));
    }
    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "serve", "/tmp/q4", "--gpus", "0,1,2", "--pd-local" } };
        try applyArgs(&c, &it, &dw);
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, alloc, &dw));
    }
    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "serve", "/tmp/q4", "--gpus", "0,1,2,3", "--pd-local", "--tp", "4" } };
        try applyArgs(&c, &it, &dw);
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, alloc, &dw));
    }
}

test "applyArgs parses --pd-transport and fails loudly on test-later network modes" {
    const alloc = std.testing.allocator;
    var discard_buf: [1024]u8 = undefined;
    var dw = std.Io.Writer.fixed(&discard_buf);

    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "serve", "/tmp/q4", "--gpus", "0,1,2,3", "--pd-local", "--pd-transport", "local-sdma" } };
        try applyArgs(&c, &it, &dw);
        const ids = try resolveGpuList(&c, alloc, &dw);
        defer alloc.free(ids);
        try std.testing.expectEqual(pd_transport.PdTransportKind.local_sdma, c.pd_transport);
    }
    {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "serve", "/tmp/q4", "--gpus", "0,1,2,3", "--pd-transport=local-sdma" } };
        try applyArgs(&c, &it, &dw);
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, resolveGpuList(&c, alloc, &dw));
    }
    for (&[_][]const u8{ "rdma-dmabuf", "zcrx-dmabuf", "homa", "tcp-uring", "nixl" }) |mode| {
        var c = CliConfig{};
        var it = SliceArgIter{ .items = &.{ "serve", "/tmp/q4", "--gpus", "0,1,2,3", "--pd-local", "--pd-transport", mode } };
        dw = std.Io.Writer.fixed(&discard_buf);
        try std.testing.expectError(error.InvalidArgs, applyArgs(&c, &it, &dw));
    }
}
