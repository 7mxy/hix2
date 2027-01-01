const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi");
const build_options = @import("build_options");
const util_mod = @import("util");
pub const hix2_has_cpu_simd_objs = true;
const cpu_isa = @import("cpu/isa.zig");
const cpu_pool = @import("cpu/pool.zig");
const cpu_tail = @import("cpu/cpu_tail.zig");
const moe_expert = @import("cpu/moe_expert.zig");
const hal = @import("hal/hal.zig");
const kfd_aql = @import("hal/kfd_aql.zig");
const hip_thin = @import("hal/hip_thin.zig");
const metal_hal = @import("hal/metal_hal.zig");
const vulkan_hal = @import("hal/vulkan_hal.zig");
const metal_media = @import("hal/metal_media.zig");
const metal_arch = @import("gpu/metal_arch.zig");
const telemetry = @import("gpu/telemetry.zig");
const lean_attn_sched = @import("gpu/lean_attn_sched.zig");
const cpu_hal = @import("hal/cpu_hal.zig");
const elf_hsaco = @import("hal/elf_hsaco.zig");
const safetensors = @import("loader/safetensors.zig");
const hi2 = @import("loader/hi2_repack.zig");
const hix2pack = @import("loader/hix2pack.zig");
const model_pack = @import("model/pack.zig");
const pack_inkling2 = @import("model/inkling2/pack.zig");
const pack_inkling2_test = @import("model/inkling2/pack_test.zig");
const hf_hub = @import("loader/hf_hub.zig");
const model_config = @import("loader/model_config.zig");
const model_resolver = @import("cli/model_resolver.zig");
const tokenizer = @import("loader/tokenizer.zig");
const arena = @import("mem/arena.zig");
const hazards = @import("mem/hazards.zig");
const vpage = @import("mem/vpage.zig");
const vpage_test = @import("mem/vpage_test.zig");
const kv_offload = @import("mem/kv_offload.zig");
const kv_o1_mod = @import("mem/kv_o1.zig");
const kv_offload_test = @import("mem/kv_offload_test.zig");
const expert_pager = @import("mem/expert_pager.zig");
const ssd_expert_store = @import("mem/ssd_expert_store.zig");
const nvme_pager = @import("mem/nvme_pager.zig");
const inkling2_expert_pager = @import("model/inkling2/expert_pager.zig");
const moe_offload_test = @import("mem/moe_offload_test.zig");
const kv_conv_pager = @import("model/inkling2/kv_conv_pager.zig");
const radix_tree = @import("mem/radix_tree.zig");
const backend_mod = @import("model/backend.zig");
const layer0 = @import("model/inkling2/layer0.zig");
const hi2_v5_test = @import("model/hi2_v5_test.zig");
const hi2_v7_test = @import("model/hi2_v7_test.zig");
const deepseek_mxfp_test = @import("model/deepseek41/mxfp_test.zig");
const deepseek_mxfp_moe_test = @import("model/deepseek41/mxfp_moe_test.zig");
const deepseek41_test = @import("model/deepseek41/test_ops.zig");
const deepseek_engram_mtp_test = @import("model/deepseek41/engram_mtp_test.zig");
const deepseek41_bench = @import("model/deepseek41/bench.zig");
const iq4_test = @import("model/iq4_test.zig");
const fitq_test = @import("model/fitq_test.zig");
const ds41_fitq2_dense_gpu = @import("model/deepseek41/fitq2_dense_gpu.zig");
const fitq2_test = @import("model/fitq2_test.zig");
const qwen4_test = @import("model/qwen4/test_ops.zig");
const qwen4_runner = @import("model/qwen4/runner.zig");
const qwen4_e2e_test = @import("model/qwen4/e2e_test.zig");
const qwen4_vision_test = @import("model/qwen4/vision_test.zig");
const qwen4_tp_test = @import("model/qwen4/tp_test.zig");
const qwen4_kernel_bench = @import("model/qwen4/kernel_bench.zig");
const lfm3_test = @import("model/lfm3/test_ops.zig");
const lfm3_golden = @import("model/lfm3/golden_test.zig");
const lfm3_vision_test = @import("model/lfm3/vision_test.zig");
const lfm3_audio_test = @import("model/lfm3/audio_test.zig");
const lfm3_speech_test = @import("model/lfm3/speech_test.zig");
const lfm3_bench = @import("model/lfm3/bench.zig");
const hi4_bench = @import("model/lfm3/bench_hi4.zig");
const lfm3_engine = @import("model/lfm3/engine.zig");
const mistral5_test = @import("model/mistral5/test_ops.zig");
const mistral5_vision_test = @import("model/mistral5/vision_test.zig");
const mistral5_kernel_bench = @import("model/mistral5/kernel_bench.zig");
const mistral5_engine = @import("model/mistral5/engine.zig");
const glimmer_test = @import("model/glimmer/test_ops.zig");
const glimmer_kernel_bench = @import("model/glimmer/kernel_bench.zig");
const glimmer_engine = @import("model/glimmer/engine.zig");
const vektor1_config = @import("model/vektor1/config.zig");
const vektor1_runner = @import("model/vektor1/runner.zig");
const vektor1_test = @import("model/vektor1/test_ops.zig");
const decode = @import("model/inkling2/decode.zig");
const decode_test = @import("model/inkling2/decode_test.zig");
const prefill = @import("model/inkling2/prefill.zig");
const prefill_test = @import("model/inkling2/prefill_test.zig");
const batched_decode = @import("model/inkling2/batched_decode.zig");
const batched_decode_test = @import("model/inkling2/batched_decode_test.zig");
const dspark = @import("model/inkling2/dspark.zig");
const dspark_test = @import("model/inkling2/dspark_test.zig");
const multimodal_decode = @import("server/multimodal_decode.zig");
const openai_anthropic = @import("server/openai_anthropic.zig");
const io_uring_http = @import("server/io_uring_http.zig");
const continuous_batch = @import("model/inkling2/engine.zig");
const continuous_batch_bench = @import("model/inkling2/engine_bench.zig");
const p2p_tp = @import("sched/p2p_tp.zig");
const pp_coord = @import("sched/pp_coord.zig");
const ebpf_monitor = @import("sched/ebpf_monitor.zig");
const vcn = @import("hal/vcn.zig");
const vision = @import("model/inkling2/vision.zig");
const vision_test = @import("model/inkling2/vision_test.zig");
const cli_args = @import("cli/args.zig");
const cli_suites = @import("cli/suites.zig");
const cli_serve = @import("cli/serve.zig");
const cli_graphs_bench = @import("cli/graphs_bench.zig");
const cli_quality = @import("cli/quality.zig");
const cli_init_config = @import("cli/init_config.zig");

fn selectFitq2GoldenDir(run_lfm3: bool, run_qwen4_vision: bool, golden_dir: ?[]const u8) ?[]const u8 {
    if (run_lfm3 or run_qwen4_vision) return null;
    return golden_dir;
}

fn allowDeepSeek41OnBackend(cli: cli_args.CliConfig) bool {
    return cli.backend_kind == .metal or
        cli.backend_kind == .kfd_aql or
        cli.backend_kind == .hip_thin;
}

const nowNs = util_mod.common.nowNs;

comptime {
    if (@sizeOf(abi.Hix2PingArgs) != 16) @compileError("Hix2PingArgs size mismatch");
    if (@sizeOf(abi.Hix2Fwht128Args) != 32) @compileError("Hix2Fwht128Args size mismatch");
    if (@sizeOf(abi.Hix2FwhtScaleArgs) != 48) @compileError("Hix2FwhtScaleArgs size mismatch");
    if (@sizeOf(abi.Hix2GemvArgs) != 112) @compileError("Hix2GemvArgs size mismatch");
    if (@sizeOf(abi.Hix2MetalVisionPrepArgs) != 64) @compileError("Hix2MetalVisionPrepArgs size mismatch");
}

fn resolveAssetDir(io: std.Io, override: ?[]const u8, local_rel: []const u8, local_probe: []const u8, opt_dir: []const u8, opt_probe: []const u8) []const u8 {
    if (override) |d| return d;
    if (std.Io.Dir.cwd().statFile(io, local_probe, .{})) |_| return local_rel else |_| {}
    if (std.Io.Dir.cwd().statFile(io, opt_probe, .{})) |_| return opt_dir else |_| {}
    return local_rel;
}

fn probeHsacoRoot(io: std.Io, root_dir: []const u8, backend_kind: hal.BackendKind) bool {
    var buf: [160]u8 = undefined;
    if (backend_kind == .metal) {
        const m_flat = std.fmt.bufPrint(&buf, "{s}/doorbell_ping.metallib", .{root_dir}) catch return false;
        if (std.Io.Dir.cwd().statFile(io, m_flat, .{})) |_| return true else |_| {}
        const m_arch = std.fmt.bufPrint(&buf, "{s}/metal/doorbell_ping.metallib", .{root_dir}) catch return false;
        if (std.Io.Dir.cwd().statFile(io, m_arch, .{})) |_| return true else |_| {}
        return false;
    }
    if (backend_kind == .vulkan) {
        const v_flat = std.fmt.bufPrint(&buf, "{s}/doorbell_ping.spv", .{root_dir}) catch return false;
        if (std.Io.Dir.cwd().statFile(io, v_flat, .{})) |_| return true else |_| {}
        const v_arch = std.fmt.bufPrint(&buf, "{s}/vulkan/doorbell_ping.spv", .{root_dir}) catch return false;
        if (std.Io.Dir.cwd().statFile(io, v_arch, .{})) |_| return true else |_| {}
        return false;
    }
    const flat_probe = std.fmt.bufPrint(&buf, "{s}/doorbell_ping.hsaco", .{root_dir}) catch return false;
    if (std.Io.Dir.cwd().statFile(io, flat_probe, .{})) |_| return true else |_| {}
    for (build_options.gpu_arches) |arch| {
        const arch_probe = std.fmt.bufPrint(&buf, "{s}/{s}/doorbell_ping.hsaco", .{ root_dir, arch }) catch continue;
        if (std.Io.Dir.cwd().statFile(io, arch_probe, .{})) |_| return true else |_| {}
    }
    return false;
}

const EMBEDDED_HSACO_BUNDLE: []const u8 = @embedFile("embedded_hsaco_bundle");

fn resolveHsacoDir(io: std.Io, override: ?[]const u8, backend_kind: hal.BackendKind) []const u8 {
    if (override) |d| return d;
    if (backend_kind == .metal) {
        if (probeHsacoRoot(io, "zig-out/metallib", .metal)) return "zig-out/metallib";
        if (probeHsacoRoot(io, "zig-out/hsaco", .metal)) return "zig-out/hsaco";
        return "zig-out/metallib";
    }
    if (backend_kind == .vulkan) {
        if (probeHsacoRoot(io, "zig-out/spv", .vulkan)) return "zig-out/spv";
        if (probeHsacoRoot(io, "zig-out/hsaco", .vulkan)) return "zig-out/hsaco";
        return "zig-out/spv";
    }
    if (backend_kind != .cpu and hal.hsaco_bundle.hasEmbedded()) {
        return hal.hsaco_bundle.EMBEDDED_SENTINEL;
    }
    if (probeHsacoRoot(io, "zig-out/hsaco", backend_kind)) return "zig-out/hsaco";
    if (probeHsacoRoot(io, "/opt/hix2/hsaco", backend_kind)) return "/opt/hix2/hsaco";
    return "zig-out/hsaco";
}

fn isCompiledArch(arch: []const u8) bool {
    for (build_options.gpu_arches) |compiled| {
        if (std.mem.eql(u8, compiled, arch)) return true;
    }
    return false;
}

fn makeCommonServeOpts(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    pack_file_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
    served_model_name: []const u8,
    active_model_cfg: model_config.ModelConfig,
    default_eos_id: ?u32,
    gpu_list: []const u32,
    cli: cli_args.CliConfig,
) cli_serve.CommonServeOpts {
    return .{
        .allocator = allocator,
        .io = io,
        .device = device,
        .q = q,
        .hsaco_dir = hsaco_dir,
        .topo = topo,
        .mem_kind = mem_kind,
        .backend_kind = cli.backend_kind,
        .pack_file_path = pack_file_path,
        .tokenizer_path = tokenizer_path,
        .served_model_name = served_model_name,
        .active_model_cfg = active_model_cfg,
        .default_eos_id = default_eos_id,
        .tp_world = cli.tp_world,
        .pp_world = cli.pp_world,
        .pp_splits_csv = cli.pp_splits_csv,
        .pd_local = cli.pd_local,
        .pd_transport = cli.pd_transport,
        .pd_threshold_tokens = cli.pd_threshold_tokens,
        .gpu_ids = gpu_list,
        .gpu_mem_util = cli.gpu_mem_util,
        .max_seq_len_opt = cli.max_seq_len_opt,
        .max_active_seqs = cli.max_active_seqs,
        .ram_budget_mb = cli.ram_budget_mb,
        .moe_offload_pct = cli.moe_offload_pct,
        .moe_offload_pct_explicit = cli.moe_offload_pct_explicit,
        .kv_resident_tokens = cli.kv_resident_tokens,
        .kv_host_tokens = cli.kv_host_tokens,
        .host_embed_opt = cli.host_embed_opt,
        .host_vision_opt = cli.host_vision_opt,
        .cpu_tail_opt = cli.cpu_tail_opt,
        .wmma_mode = cli.wmma_mode,
        .spill_dir = cli.spill_dir,
        .moe_ssd_cache = cli.moe_ssd_cache,
        .nvme_offload_dir = cli.nvme_offload_dir,
        .speculator_mode = cli.speculator_mode,
        .mtp_steps = cli.mtp_steps,
        .mtp_steps_explicit = cli.mtp_steps_explicit,
        .no_vision = cli.no_vision,
        .lm_head_i8 = cli.lm_head_i8,
        .spotlight = cli.spotlight,
        .spotlight_head_path = cli.spotlight_head_path,
        .allow_no_engram = cli.allow_no_engram,
        .mtp_model_spec = cli.mtp_model_spec,
        .dflash2_model_spec = cli.dflash2_model_spec,
        .draft_model_spec = cli.draft_model_spec,
        .solospec_adapter_spec = cli.solospec_adapter_spec,
        .solospec_lossy_topk = cli.solospec_lossy_topk,
        .solospec_litetree = cli.solospec_litetree,
        .solospec_block = cli.solospec_block,
        .serve_host = cli.serve_host,
        .serve_port = cli.serve_port,
        .run_test_server = cli.run_test_server,
        .run_serve = cli.isServe(),
        .autotune_mode = cli.autotune_mode,
        .tune_cache_dir = cli.tune_cache_dir,
        .steer_file = cli.steer_file,
        .steer_alpha = cli.steer_alpha,
        .steer_layers = cli.steer_layers,
        .steer_allow_hook_mismatch = cli.steer_allow_hook_mismatch,
        .capture_resid_dir = cli.capture_resid_dir,
        .expert_profile = cli.expert_profile,
        .expert_profile_save = cli.expert_profile_save,
        .no_expert_profile_save = cli.no_expert_profile_save,
        .tune_experts_mode = cli.command == .@"tune-experts",
        .tune_corpus_path = cli.tune_corpus_path,
        .tune_out_path = cli.tune_out_path,
        .tune_max_tokens = cli.tune_max_tokens,
        .moe_topk = cli.moe_topk,
        .moe_token_alpha = cli.moe_token_alpha,
        .moe_token_alpha_explicit = cli.moe_token_alpha_explicit,
        .moe_adaptive_skip = cli.moe_adaptive_skip,
        .cpu_threads = cli.cpu_threads,
        .prefill_chunk_opt = cli.prefill_chunk_opt,
        .prefill_chunk_explicit = cli.prefill_chunk_explicit,
        .prefill_span_opt = cli.prefill_span_opt,
        .approx_prefill = cli.approx_prefill,
        .sdma_explicit = cli.sdma_explicit,
    };
}

fn makeModernBertServeOpts(
    allocator: std.mem.Allocator,
    io: std.Io,
    pack_file_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
    served_model_name: []const u8,
    active_model_cfg: model_config.ModelConfig,
    default_eos_id: ?u32,
    cli: cli_args.CliConfig,
) cli_serve.ModernBertServeOpts {
    return .{
        .allocator = allocator,
        .io = io,
        .pack_file_path = pack_file_path,
        .tokenizer_path = tokenizer_path,
        .served_model_name = served_model_name,
        .active_model_cfg = active_model_cfg,
        .default_eos_id = default_eos_id,
        .no_vision = cli.no_vision,
        .lm_head_i8 = cli.lm_head_i8,
        .mtp_steps_explicit = cli.mtp_steps_explicit,
        .steer_file = cli.steer_file,
        .moe_topk = cli.moe_topk,
        .moe_token_alpha_explicit = cli.moe_token_alpha_explicit,
        .moe_adaptive_skip = cli.moe_adaptive_skip,
        .moe_ssd_cache = cli.moe_ssd_cache,
        .nvme_offload_dir = cli.nvme_offload_dir,
        .cpu_threads = cli.cpu_threads,
        .serve_host = cli.serve_host,
        .serve_port = cli.serve_port,
        .run_test_server = cli.run_test_server,
        .run_serve = cli.isServe(),
        .autotune_mode = cli.autotune_mode,
        .tune_cache_dir = cli.tune_cache_dir,
    };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    var cli = cli_args.CliConfig{};
    const em = init.environ_map;
    try cli_args.applyEnv(&cli, em);

    var arg_it = try std.process.Args.iterateAllocator(init.minimal.args, allocator);
    defer arg_it.deinit();
    _ = arg_it.next(); // argv[0]
    try cli_args.applyArgs(&cli, &arg_it, out);
    util_mod.env.setP2pModeOverride(cli.p2p_mode_opt);
    util_mod.env.setP2pCachedModeOverride(cli.p2p_cached_mode);
    if (cli.prof_mode != .off) {
        @import("sched/prof.zig").setCliProfMode(cli.prof_mode);
    }
    if (cli.show_help) {
        try cli_args.printUsage(cli.command, out);
        return;
    }

    if (cli.command == .@"init-config") {
        const home_opt = em.get("HOME") orelse if (comptime builtin.os.tag == .windows) em.get("USERPROFILE") else null;
        try cli_init_config.run(allocator, io, home_opt, .{
            .target = cli.init_config_target.?,
            .url = cli.init_config_url,
            .model = cli.init_config_model,
            .spotlight_url = cli.init_config_spotlight_url,
            .model_profile = cli.init_config_model_profile,
            .write = cli.init_config_write,
            .force = cli.init_config_force,
        }, out);
        return;
    }

    if (cli.command == .router) {
        const router_wire = @import("router/http_wire.zig");
        const router_server = @import("router/server.zig");
        var specs: [cli_args.MAX_ROUTER_WORKERS]router_wire.WorkerSpec = undefined;
        for (cli.router_workers[0..cli.router_worker_count], 0..) |raw_w, i| {
            specs[i] = try router_wire.parseWorkerSpec(raw_w);
        }
        var srv = try router_server.RouterServer.init(allocator, io, .{
            .host = cli.serve_host,
            .port = cli.serve_port,
            .workers = specs[0..cli.router_worker_count],
            .pd_threshold_tokens = cli.router_pd_threshold_tokens,
        });
        defer srv.deinit();
        try out.print(
            "[hix2-router] listening on http://{s}:{d} workers={d} pd_threshold_tokens={d}\n",
            .{ cli.serve_host, srv.bound_port, cli.router_worker_count, cli.router_pd_threshold_tokens },
        );
        try out.flush();
        var stop_flag = std.atomic.Value(bool).init(false);
        var watcher_done = std.atomic.Value(bool).init(false);
        const StopWatcher = struct {
            srv: *router_server.RouterServer,
            stop_flag: *std.atomic.Value(bool),
            done: *std.atomic.Value(bool),
            io: std.Io,

            fn run(ctx: *@This()) void {
                while (!ctx.done.load(.acquire)) {
                    if (ctx.stop_flag.load(.acquire)) {
                        ctx.srv.wakeStop(ctx.stop_flag);
                        return;
                    }
                    std.Io.sleep(ctx.io, .fromMilliseconds(25), .awake) catch return;
                }
            }
        };
        if (comptime @import("builtin").os.tag == .windows) {
            const WinCtrl = struct {
                var flag: ?*std.atomic.Value(bool) = null;
                extern "kernel32" fn SetConsoleCtrlHandler(
                    HandlerRoutine: ?*const fn (ctrl_type: u32) callconv(.winapi) i32,
                    Add: i32,
                ) callconv(.winapi) i32;
                fn handle(_: u32) callconv(.winapi) i32 {
                    if (flag) |f| f.store(true, .release);
                    return 1;
                }
            };
            WinCtrl.flag = &stop_flag;
            defer WinCtrl.flag = null;
            _ = WinCtrl.SetConsoleCtrlHandler(WinCtrl.handle, 1);
            defer _ = WinCtrl.SetConsoleCtrlHandler(WinCtrl.handle, 0);
            var wctx = StopWatcher{ .srv = &srv, .stop_flag = &stop_flag, .done = &watcher_done, .io = io };
            const wthr = try std.Thread.spawn(.{}, StopWatcher.run, .{&wctx});
            defer {
                watcher_done.store(true, .release);
                wthr.join();
            }
            try srv.run(&stop_flag);
            return;
        }
        const StopSig = struct {
            var flag: ?*std.atomic.Value(bool) = null;
            fn handle(_: std.posix.SIG) callconv(.c) void {
                if (flag) |f| f.store(true, .release);
            }
        };
        StopSig.flag = &stop_flag;
        defer StopSig.flag = null;
        const sa = std.posix.Sigaction{
            .handler = .{ .handler = StopSig.handle },
            .mask = std.posix.sigemptyset(),
            .flags = 0,
        };
        const sa_dfl = std.posix.Sigaction{
            .handler = .{ .handler = std.posix.SIG.DFL },
            .mask = std.posix.sigemptyset(),
            .flags = 0,
        };
        std.posix.sigaction(std.posix.SIG.INT, &sa, null);
        std.posix.sigaction(std.posix.SIG.TERM, &sa, null);
        defer {
            std.posix.sigaction(std.posix.SIG.INT, &sa_dfl, null);
            std.posix.sigaction(std.posix.SIG.TERM, &sa_dfl, null);
        }
        var wctx = StopWatcher{ .srv = &srv, .stop_flag = &stop_flag, .done = &watcher_done, .io = io };
        const wthr = try std.Thread.spawn(.{}, StopWatcher.run, .{&wctx});
        defer {
            watcher_done.store(true, .release);
            wthr.join();
        }
        try srv.run(&stop_flag);
        return;
    }

    if (cli.command == .music) {
        const ace_music = @import("model/ace_music/mod.zig");
        const dit = @import("model/dit/mod.zig");
        var bundle = try ace_music.loader.loadConfigAndWeights(allocator, io, cli.music_model_dir.?);
        defer bundle.deinit();
        const pipe = try bundle.pipelineView();
        const text_emb = try ace_music.loader.textToEmbedAlloc(allocator, cli.music_prompt.?, bundle.cfg.text_embed_dim);
        defer allocator.free(text_emb);
        const sched: dit.scheduler.SchedulerKind = if (std.ascii.eqlIgnoreCase(cli.music_scheduler, "heun")) .heun else .euler;
        const fmt: ace_music.wav.SampleFormat = if (std.ascii.eqlIgnoreCase(cli.music_format, "f32")) .f32 else .pcm16;
        const wav_bytes = try pipe.generateWav(allocator, .{
            .text_embeds = text_emb,
            .duration_sec = cli.music_duration_sec,
            .guidance_scale = cli.music_guidance_opt,
            .num_steps = cli.music_steps_opt,
            .scheduler = sched,
            .seed = cli.music_seed,
            .wav_format = fmt,
        });
        defer allocator.free(wav_bytes);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cli.music_out_path.?, .data = wav_bytes });
        try out.print(
            "ace_music: wrote {s} ({d} bytes, {d} Hz, {d} ch, {s}, {s})\n",
            .{ cli.music_out_path.?, wav_bytes.len, bundle.cfg.sample_rate, bundle.cfg.audio_channels, cli.music_format, cli.music_scheduler },
        );
        return;
    }

    if (cli.command == .video) {
        const minimax_h3 = @import("model/minimax_h3/mod.zig");
        const dit = @import("model/dit/mod.zig");
        const hw_encode = @import("media/hw_encode.zig");
        var bundle = try minimax_h3.loader.loadConfigAndWeights(allocator, io, cli.video_model_dir.?);
        defer bundle.deinit();
        const pipe = try bundle.pipelineView();
        const text_emb = try minimax_h3.loader.textToEmbedAlloc(allocator, cli.video_prompt.?, bundle.cfg.text_embed_dim);
        defer allocator.free(text_emb);
        const sched: dit.scheduler.SchedulerKind = if (std.ascii.eqlIgnoreCase(cli.video_scheduler, "heun")) .heun else .euler;
        const codec: hw_encode.VideoCodec = if (std.ascii.eqlIgnoreCase(cli.video_codec, "h264"))
            .h264
        else if (std.ascii.eqlIgnoreCase(cli.video_codec, "hevc"))
            .hevc
        else if (std.ascii.eqlIgnoreCase(cli.video_codec, "av1"))
            .av1
        else if (std.ascii.eqlIgnoreCase(cli.video_codec, "prores"))
            .prores
        else
            .raw_y4m;
        const req_backend: ?hw_encode.EncodeBackend = if (std.ascii.eqlIgnoreCase(cli.video_encode_backend, "auto"))
            null
        else if (std.ascii.eqlIgnoreCase(cli.video_encode_backend, "vcn_enc"))
            .vcn_enc
        else if (std.ascii.eqlIgnoreCase(cli.video_encode_backend, "videotoolbox"))
            .videotoolbox
        else
            .builtin_y4m_wav;
        var res = try pipe.generateVideo(allocator, .{
            .text_embeds = text_emb,
            .guidance_scale = cli.video_guidance_opt,
            .num_steps = cli.video_steps_opt,
            .scheduler = sched,
            .seed = cli.video_seed,
            .codec = codec,
            .requested_backend = req_backend,
        });
        defer res.deinit(allocator);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cli.video_out_path.?, .data = res.bytes });
        try out.print(
            "minimax_h3: wrote {s} ({d} bytes, {d}x{d}x{d}, backend={s}, codec={s})\n",
            .{ cli.video_out_path.?, res.bytes.len, res.width, res.height, res.frame_count, res.backend.name(), cli.video_codec },
        );
        return;
    }

    // Quality input validation (tokenizer/corpus/empty text) must fail before any GPU init.
    var quality_inputs: ?cli_quality.Inputs = null;
    defer if (quality_inputs) |*qi| qi.deinit(allocator);
    if (cli.command == .quality) {
        quality_inputs = try cli_quality.loadInputs(
            allocator,
            io,
            cli.tokenizer_path.?,
            cli.quality_text_path.?,
            cli.quality_max_tokens_opt,
            out,
        );
    }

    const run_smoke = cli.run_smoke;
    const has_gpu_action = cli.hasGpuAction();

    if (cli.run_test_lfm3 and cli.run_test_qwen4_vision and (cli.golden_dir != null or cli.model_spec != null)) {
        try out.print("Error: 'lfm3' and 'qwen4-vision' use different --model/--golden-dir formats; run them separately when passing fixtures\n", .{});
        return error.InvalidArgs;
    }

    if (cli.run_test_qwen4_vision and cli.golden_dir != null) {
        const mdir = cli.model_spec orelse {
            try out.print("Error: 'hix2 test qwen4-vision' with --golden-dir requires --model <local-hf-checkpoint-dir> containing config.json\n", .{});
            return error.InvalidArgs;
        };
        const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{std.mem.trimEnd(u8, mdir, "/")});
        defer allocator.free(cfg_path);
        _ = std.Io.Dir.cwd().statFile(io, cfg_path, .{}) catch {
            try out.print("Error: 'hix2 test qwen4-vision' with --golden-dir requires --model <local-hf-checkpoint-dir> containing config.json (missing '{s}')\n", .{cfg_path});
            return error.InvalidArgs;
        };
    }

    if (cli.run_test_hf) {
        const hf_repo = cli.test_hf_repo orelse cli.model_spec orelse {
            try out.print("Error: 'hix2 test hf' requires <org/repo> or --model <org/repo>\n", .{});
            return error.InvalidArgs;
        };
        try model_resolver.runHfSelfTest(allocator, io, em, hf_repo, cli.revision_opt, cli.hf_token_opt, cli.cache_dir_opt, cli.offline_mode, out);
        if (!has_gpu_action and !cli.run_test_loader and cli.pack_model_dir == null) return;
    }

    if (cli.pack_model_dir) |pmd| {
        const owned_pack_out: ?[]u8 = if (cli.pack_out_path == null)
            (if (std.mem.endsWith(u8, pmd, ".gguf"))
                try model_resolver.defaultGgufPackPath(allocator, pmd)
            else
                try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{std.mem.trimEnd(u8, pmd, "/")}))
        else
            null;
        defer if (owned_pack_out) |p| allocator.free(p);
        const pout = cli.pack_out_path orelse owned_pack_out.?;
        const hdr = try model_pack.packCheckpointAtomic(allocator, pmd, pout, out);
        try out.print("[PASS] pack_model ({s} -> {s}): entries={d} payload_bytes={d} flags=0x{x} layout=single-copy\n", .{
            pmd, pout, hdr.num_entries, hdr.payload_bytes, hdr.meta.flags,
        });
        if (cli.prune_safetensors) {
            if ((hdr.meta.flags & hix2pack.PACK_FLAG_GGML) == 0) {
                const st = try model_resolver.pruneSafetensorsInDir(allocator, io, pmd, pout);
                try out.print("[prune] removed {d} safetensors file(s), freed {d} MiB\n", .{ st.files_removed, st.bytes_freed / (1024 * 1024) });
            } else {
                try out.print("[prune] skipped safetensors prune for GGML/GGUF pack\n", .{});
            }
        }
        try out.flush();
        return;
    }

    if (cli.run_test_loader) {
        if (comptime build_options.enable_inkling2) {
            try pack_inkling2_test.runLoaderSelfTest(allocator, cli.model_spec, out);
        } else {
            return cli_serve.rejectExcludedModel("inkling2", out);
        }
        if (cli.tokenizer_path) |tp| {
            try tokenizer.runTokenizerSelfTest(allocator, tp, out);
        }
        if (!has_gpu_action) return;
    }

    // Resolve model config early so Qwen4-only runs skip loading Inkling2 HSACOs.
    var resolved_model_opt: ?model_resolver.ResolvedModel = null;
    defer if (resolved_model_opt) |*rm| rm.deinit();
    var served_model_name: []const u8 = cli.served_model_name_opt orelse "inkling-2-mini";
    var active_model_cfg: model_config.ModelConfig = .{};
    var pack_file_path: ?[]const u8 = null;
    var tokenizer_path = cli.tokenizer_path;

    if (cli.command == .serve and cli.model_spec != null) {
        if (cli_serve.isAceMusicModelDir(allocator, io, cli.model_spec.?)) {
            if (cli.kv_cache_mode_opt) |kvm| if (kv_conv_pager.isFp8Kv(kvm)) {
                try out.print("Error: --kv-cache '{s}' is currently supported on DeepSeek-V4.1 MLA only\n", .{@tagName(kvm)});
                return error.InvalidArgs;
            };
            try cli_serve.runAceMusicServe(allocator, io, cli.model_spec.?, cli.serve_host, cli.serve_port, cli.served_model_name_opt, out);
            return;
        }
    }

    if (cli.shouldResolveModel()) {
        resolved_model_opt = try model_resolver.resolveAndPrepareModel(
            allocator,
            io,
            em,
            .{
                .model_spec = cli.model_spec,
                .pack_file_override = null,
                .model_dir_override = null,
                .tokenizer_override = tokenizer_path,
                .served_model_name_override = cli.served_model_name_opt,
                .revision = cli.revision_opt,
                .cache_dir = cli.cache_dir_opt,
                .hf_token = cli.hf_token_opt,
                .offline = cli.offline_mode,
                .prune_safetensors = cli.prune_safetensors,
            },
            out,
        );
        const rm = &resolved_model_opt.?;
        pack_file_path = rm.pack_path;
        if (tokenizer_path == null) tokenizer_path = rm.tokenizer_path;
        served_model_name = rm.served_model_name;
        active_model_cfg = rm.config;
        if (active_model_cfg.arch == .deepseek41 and !allowDeepSeek41OnBackend(cli)) return error.UnsupportedModelArchitecture;
    }
    var resolved_df2_path: ?[]u8 = null;
    defer if (resolved_df2_path) |p| allocator.free(p);
    if (cli.dflash2_model_spec) |df2_raw| {
        if (cli.speculator_mode != .none and (cli.isServe() or cli.run_test_server or cli.run_test_real_qwen4)) {
            resolved_df2_path = try model_resolver.resolveCompanionSpec(
                allocator,
                io,
                em,
                df2_raw,
                .{
                    .revision = cli.revision_opt,
                    .cache_dir = cli.cache_dir_opt,
                    .hf_token = cli.hf_token_opt,
                    .offline = cli.offline_mode,
                },
                out,
            );
            cli.dflash2_model_spec = resolved_df2_path.?;
        }
    }
    if (cli.max_seq_len_opt) |ms| {
        if (ms > active_model_cfg.max_position_embeddings) return error.InvalidArgs;
    }
    try rejectUnwiredPp(
        cli.pp_world,
        cli.pp_splits_csv,
        active_model_cfg.arch,
        cli.run_test_server or cli.isServe(),
        cli.command == .@"test" or cli.command == .bench or cli.command == .quality,
        out,
    );
    try cli.validateServePrefillChunk(active_model_cfg.arch, out);
    try cli.validateServePrefillSpan(active_model_cfg.arch, out);
    try cli.validateServeApproxPrefill(active_model_cfg.arch, out);
    const default_eos_id: ?u32 = active_model_cfg.eos_token_id;
    const is_qwen4_serve = (cli.run_test_server or cli.isServe()) and active_model_cfg.arch == .qwen4_moe;
    const is_lfm3_serve = cli.isServe() and (active_model_cfg.arch == .lfm3_omni or active_model_cfg.arch == .lfm3_vl or active_model_cfg.arch == .lfm3);
    const is_mistral5_serve = (cli.run_test_server or cli.isServe()) and active_model_cfg.arch == .mistral5;
    const is_glimmer_serve = (cli.run_test_server or cli.isServe()) and active_model_cfg.arch == .muse_glimmer;
    const is_deepseek41_serve = (cli.run_test_server or cli.isServe() or cli.command == .@"tune-experts") and active_model_cfg.arch == .deepseek41;
    if (cli.command == .@"tune-experts" and active_model_cfg.arch != .deepseek41) {
        try out.print("Error: 'hix2 tune-experts' currently supports deepseek41 (got {s})\n", .{@tagName(active_model_cfg.arch)});
        return error.UnsupportedModelArchitecture;
    }
    if (cli.fitq2_preset != .off) {
        if (!is_deepseek41_serve or active_model_cfg.quant_format != .fitq or active_model_cfg.quant_version != 2) {
            try out.print("The V620 TP4 preset requires a DeepSeek V4.1 FITQ2 checkpoint.\n", .{});
            return error.InvalidArgs;
        }
        util_mod.env.fitq2_preset.active = cli.fitq2_preset;
    }
    const is_modernbert_serve = (cli.run_test_server or cli.isServe()) and active_model_cfg.arch == .modernbert;
    const is_hy41_serve = (cli.run_test_server or cli.isServe()) and active_model_cfg.arch == .hy41;
    const need_inkling2_serve = (cli.run_test_server or cli.isServe()) and !is_qwen4_serve and !is_lfm3_serve and !is_mistral5_serve and !is_glimmer_serve and !is_deepseek41_serve and !is_modernbert_serve and !is_hy41_serve;
    if ((cli.run_test_server or cli.isServe()) and !is_mistral5_serve) {
        const reject_no_vision = cli.no_vision and is_glimmer_serve;
        const reject_mtp_steps = cli.mtp_steps_explicit and !is_deepseek41_serve;
        try cli_serve.rejectMistral5OnlyServeOpts(reject_no_vision, reject_mtp_steps, out);
    }
    if (cli.allow_no_engram and (cli.run_test_server or cli.isServe()) and !is_deepseek41_serve) {
        try out.print("Error: --allow-no-engram is only supported on deepseek41\n", .{});
        return error.InvalidArgs;
    }
    if (cli.kv_cache_mode_opt) |kvm| if (kv_conv_pager.isFp8Kv(kvm) and !is_deepseek41_serve) {
        try out.print("Error: --kv-cache '{s}' is currently supported on DeepSeek-V4.1 MLA only\n", .{@tagName(kvm)});
        return error.InvalidArgs;
    };
    if (cli.suffix_spec_mode != .off and (cli.run_test_server or cli.isServe())) {
        try out.print("Error: --spec-suffix {s} is not yet wired into model serve loops (use off)\n", .{@import("spec/spec.zig").suffixSpecModeName(cli.suffix_spec_mode)});
        return error.InvalidArgs;
    }
    if ((cli.run_test_server or cli.isServe()) and !(is_deepseek41_serve and cli.speculator_mode == .dspine2)) {
        try cli_serve.rejectUnsupportedDSpineServe(cli.speculator_mode, out);
    }
    cli.backend_kind = cli_args.resolveEffectiveBackendKind(cli.backend_kind, is_modernbert_serve, cli.run_smoke);
    if (active_model_cfg.quant_format == .fitq and active_model_cfg.quant_version == 2 and (cli.run_test_server or cli.isServe())) {
        if (!isFitq2ServeSupported(active_model_cfg.arch, cli.backend_kind)) {
            try out.print("Error: FITQ 2.0 (fitq_manifest.json) serving supports qwen4_moe, muse_glimmer, and the lfm3 family on KFD/Metal, and deepseek41 on KFD\n", .{});
            return error.UnsupportedPackFormat;
        }
    }

    if (is_modernbert_serve and !cli.run_smoke) {
        if (cli.moe_prefill_act != null) {
            try out.print("Error: --moe-act is only supported on Inkling-2-Mini serving\n", .{});
            return error.InvalidArgs;
        }
        const zero_rocm = try cli_suites.checkNoRocmLoaded(io, allocator);
        try out.print("[hix2-smoke] backend=cpu zero_rocm_maps={}\n", .{zero_rocm});
        if (!zero_rocm) return error.RocmLeak;
        try cli_serve.runModernBertServe(
            makeModernBertServeOpts(allocator, io, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, cli),
            out,
        );
        return;
    }

    if (!has_gpu_action and cli.run_test_vektor1) {
        const zero_rocm = try cli_suites.checkNoRocmLoaded(io, allocator);
        try out.print("[hix2-smoke] zero_rocm_maps={}\n", .{zero_rocm});
        if (!zero_rocm) return error.RocmLeak;
        try vektor1_test.runSelfTests(allocator, cli.cpu_isa_opt, cli.cpu_threads, out);
        return;
    }

    if (cli.gpu_arch_opt) |req_arch| {
        if (cli.backend_kind != .cpu and cli.backend_kind != .metal and !isCompiledArch(req_arch)) {
            try out.print("Error: --arch '{s}' is not compiled into this binary (available:", .{req_arch});
            for (build_options.gpu_arches) |a| {
                try out.print(" {s}", .{a});
            }
            try out.print(")\n", .{});
            return error.InvalidArgs;
        }
    }

    hal.hsaco_bundle.setEmbeddedBundle(EMBEDDED_HSACO_BUNDLE);
    const hsaco_dir = resolveHsacoDir(io, cli.hsaco_dir_opt, cli.backend_kind);
    if (cli.backend_kind == .vulkan and !probeHsacoRoot(io, hsaco_dir, .vulkan)) {
        try out.print("Error: --backend vulkan requires prebuilt SPIR-V modules containing doorbell_ping.spv in '{s}' (pass --hsaco-dir <spv-dir>)\n", .{hsaco_dir});
        return error.InvalidArgs;
    }
    const gpu_list = try cli_args.resolveGpuList(&cli, allocator, out);
    defer allocator.free(gpu_list);
    if (cli.fitq2_preset != .off) {
        try out.print("[hix2-serve] preset={s} mode={s} tp={d} mtp={s} slots={d} context={d} prefill={d} offload_pct={d} sdma={}\n", .{
            util_mod.env.fitq2_preset.name, @tagName(cli.fitq2_preset), cli.tp_world,            @tagName(cli.mtp_steps),
            cli.max_active_seqs,            cli.max_seq_len_opt.?,      cli.prefill_chunk_opt.?, cli.moe_offload_pct.?,
            cli.sdma_enabled,
        });
    }
    if (cli.command == .quality and gpu_list.len != 1) {
        try out.print("Error: 'hix2 quality' supports exactly one GPU via --gpus <N> (got '{s}')\n", .{cli.gpus_csv orelse ""});
        return error.InvalidArgs;
    }

    var cpu_dev_opt: ?*cpu_hal.CpuHal = null;
    var metal_dev_opt: ?*metal_hal.MetalHal = null;
    var vulkan_dev_opt: ?*vulkan_hal.VulkanHal = null;
    const device = switch (cli.backend_kind) {
        .kfd_aql => blk_kfd: {
            if (comptime builtin.os.tag != .linux) return error.UnsupportedBackend;
            const kd = try kfd_aql.KfdAql.createWithArch(allocator, cli.gpu_arch_opt);
            errdefer kd.halHandle().deinit();
            try kd.setHsacoDir(hsaco_dir);
            kd.setSdmaEnabled(cli.sdma_enabled);
            kd.setDecodeQosMode(switch (cli.decode_qos_mode) {
                .auto => .auto,
                .on => .on,
                .off => .off,
            });
            break :blk_kfd kd.halHandle();
        },
        .hip_thin => blk_hip: {
            if (comptime builtin.os.tag != .linux) return error.UnsupportedBackend;
            break :blk_hip (try hip_thin.HipThin.createWithArch(allocator, cli.gpu_arch_opt)).halHandle();
        },
        .metal => blk_metal: {
            if (comptime builtin.os.tag != .macos or !build_options.build_metal) return error.UnsupportedBackend;
            const md = try metal_hal.MetalHal.create(allocator);
            metal_dev_opt = md;
            break :blk_metal md.halHandle();
        },
        .vulkan => blk_vk: {
            const vd = try vulkan_hal.VulkanHal.create(allocator);
            vulkan_dev_opt = vd;
            break :blk_vk vd.halHandle();
        },
        .cpu => blk_cpu: {
            const cd = try cpu_hal.CpuHal.create(allocator, cli.cpu_isa_opt, cli.cpu_threads);
            cpu_dev_opt = cd;
            break :blk_cpu cd.halHandle();
        },
    };
    defer device.deinit();

    const topo = try device.initDevices(gpu_list);
    if (cpu_dev_opt) |cd| {
        try out.print("[hix2-smoke] backend=cpu isa={s} threads={d}\n", .{
            @tagName(cd.isa),
            cd.active_threads,
        });
    } else {
        var arch_buf: [16]u8 = undefined;
        const active_arch = hal.formatGfxArch(topo.gpus[0].gfx_target, &arch_buf);
        if (topo.num_gpus == 1) {
            if (metal_dev_opt) |md| {
                try out.print("[hix2-smoke] backend={s} arch={s} name=\"{s}\" plugin=\"{s}\" cores={d} family={s} metal4={} tensor_ops={} nax={} vram={d:.1}GiB\n", .{
                    @tagName(cli.backend_kind),
                    active_arch,
                    md.deviceName(),
                    md.archName(),
                    md.caps.gpu_cores,
                    @tagName(md.caps.family),
                    md.caps.has_metal4,
                    md.caps.has_tensor_ops,
                    md.caps.has_nax,
                    @as(f64, @floatFromInt(topo.gpus[0].vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                });
            } else if (vulkan_dev_opt) |vd| {
                const vc = vd.deviceCaps(0);
                try out.print("[hix2-smoke] backend={s} arch={s} name=\"{s}\" vendor=0x{x:0>4} device=0x{x:0>4} api={d}.{d} wave32_forced={} bda={} f16={} i8={} dot4={} coopmat={} transfer_q={} vram={d:.1}GiB\n", .{
                    @tagName(cli.backend_kind),
                    active_arch,
                    vc.deviceName(),
                    vc.vendor_id,
                    vc.device_id,
                    vulkan_hal.vkVersionMajor(vc.api_version),
                    vulkan_hal.vkVersionMinor(vc.api_version),
                    vc.force_wave32,
                    vc.has_buffer_device_address,
                    vc.has_float16,
                    vc.has_int8,
                    vc.has_integer_dot_product,
                    vc.has_cooperative_matrix,
                    vc.has_dedicated_transfer_queue,
                    @as(f64, @floatFromInt(topo.gpus[0].vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                });
            } else {
                const ecc_suffix: []const u8 = switch (telemetry.queryDrmEccEnabled(topo.gpus[0].drm_render_minor) orelse 2) {
                    1 => " ecc=on",
                    0 => " ecc=off",
                    else => "",
                };
                const vcn_suffix: []const u8 = switch (telemetry.queryDrmVcnEnabled(topo.gpus[0].drm_render_minor) orelse 2) {
                    1 => " vcn=on",
                    0 => " vcn=off",
                    else => "",
                };
                try out.print("[hix2-smoke] backend={s} arch={s} gpu={d} gpu_id={d} drm=renderD{d} simd={d}{s}{s}\n", .{
                    @tagName(cli.backend_kind),
                    active_arch,
                    cli.gpu_idx,
                    topo.gpus[0].gpu_id,
                    topo.gpus[0].drm_render_minor,
                    topo.gpus[0].simd_count,
                    ecc_suffix,
                    vcn_suffix,
                });
            }
        } else {
            try out.print("[hix2-smoke] backend={s} arch={s} tp={d} gpus=", .{ @tagName(cli.backend_kind), active_arch, topo.num_gpus });
            var ecc_known: usize = 0;
            var ecc_on: usize = 0;
            var vcn_known: usize = 0;
            var vcn_on: usize = 0;
            for (0..topo.num_gpus) |r| {
                if (telemetry.queryDrmEccEnabled(topo.gpus[r].drm_render_minor)) |e| {
                    ecc_known += 1;
                    if (e != 0) ecc_on += 1;
                }
                if (telemetry.queryDrmVcnEnabled(topo.gpus[r].drm_render_minor)) |v| {
                    vcn_known += 1;
                    if (v != 0) vcn_on += 1;
                }
                try out.print("{d}(id={d},bus=0x{x}){s}", .{
                    gpu_list[r],
                    topo.gpus[r].gpu_id,
                    (topo.gpus[r].location_id >> 8) & 0xFF,
                    if (r + 1 < topo.num_gpus) "," else "",
                });
            }
            if (ecc_known > 0) {
                if (ecc_known == topo.num_gpus and ecc_on == ecc_known) {
                    try out.print(" ecc=on", .{});
                } else if (ecc_known == topo.num_gpus and ecc_on == 0) {
                    try out.print(" ecc=off", .{});
                } else if (ecc_known < topo.num_gpus) {
                    try out.print(" ecc={d}/{d}({d}?)", .{ ecc_on, ecc_known, topo.num_gpus - ecc_known });
                } else {
                    try out.print(" ecc={d}/{d}", .{ ecc_on, ecc_known });
                }
            }
            if (vcn_known > 0) {
                if (vcn_known == topo.num_gpus and vcn_on == vcn_known) {
                    try out.print(" vcn=on", .{});
                } else if (vcn_known == topo.num_gpus and vcn_on == 0) {
                    try out.print(" vcn=off", .{});
                } else if (vcn_known < topo.num_gpus) {
                    try out.print(" vcn={d}/{d}({d}?)", .{ vcn_on, vcn_known, topo.num_gpus - vcn_known });
                } else {
                    try out.print(" vcn={d}/{d}", .{ vcn_on, vcn_known });
                }
            }
            try out.print("\n", .{});
        }
    }

    if (cli.backend_kind == .kfd_aql or cli.backend_kind == .cpu) {
        const zero_rocm = try cli_suites.checkNoRocmLoaded(io, allocator);
        try out.print("[hix2-smoke] zero_rocm_maps={}\n", .{zero_rocm});
        if (!zero_rocm) return error.RocmLeak;
    }

    const ev_before = cli_suites.readEvictedMs(io, allocator);

    const q = try device.createQueue(0, .high);
    defer device.destroyQueue(q);

    const mem_kind: hal.MemKind = if (cli.backend_kind == .kfd_aql) .host_vram_bar else .device_cached;
    var sig = try device.allocSignal(0);
    defer device.freeSignal(0, sig);

    try device.submitBarrier(q, &.{}, &sig);
    try device.waitSignal(q, &sig, 5_000_000_000);

    var fwht_scale_k_opt: ?hal.KernelDesc = null;
    var gemv_k_opt: ?hal.KernelDesc = null;

    const need_inkling2_p3 = cli.run_test_prefill or cli.test_spec or cli.run_concurrency or
        cli.run_bench_decode_l3 or cli.run_bench_sched or cli.run_test_graphs or
        cli.run_bench_16k1k or cli.run_test_kv_offload or need_inkling2_serve or cli.run_test_real_inkling2;
    const need_p1b_only = cli.run_test_layer0 or cli.run_test_decode or cli.run_contract;
    const need_p1b_or_later = need_p1b_only or need_inkling2_p3;

    if (run_smoke or need_p1b_or_later) {
        const is_metal = cli.backend_kind == .metal;
        if (!is_metal or need_p1b_only) {
            const fwht_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "fwht128_dpp.hsaco");
            const fwht_k = try device.getKernel(fwht_mod, "hix2_fwht128_f16");
            const fwht_scale_k = try device.getKernel(fwht_mod, "hix2_fwht128_scale_f16");

            const gemv_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_gemv.hsaco");
            const gemv_k = try device.getKernel(gemv_mod, "hix2_hi2_gemv_f16");

            fwht_scale_k_opt = fwht_scale_k;
            gemv_k_opt = gemv_k;

            if (run_smoke) {
                const ping_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "doorbell_ping.hsaco");
                const ping_k = try device.getKernel(ping_mod, "hix2_doorbell_ping");

                const ping_buf = try device.allocMem(0, 4096, mem_kind);
                defer device.freeMem(ping_buf);

                for (0..10) |w| {
                    const val: u64 = 0xCAFE_0000 + w;
                    const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = val };
                    try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                    try device.waitSignal(q, &sig, 5_000_000_000);
                    var got: u64 = 0;
                    try device.copyD2H(std.mem.asBytes(&got), ping_buf, 0);
                    if (got != val + 1) {
                        try out.print("FAIL doorbell_ping: expected {x}, got {x}\n", .{ val + 1, got });
                        return error.VerificationFailed;
                    }
                }

                const lat_ns = try allocator.alloc(i64, cli.iters);
                defer allocator.free(lat_ns);
                for (0..cli.iters) |it| {
                    const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = it };
                    const t0 = nowNs();
                    try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                    try device.waitSignal(q, &sig, 5_000_000_000);
                    lat_ns[it] = @intCast(nowNs() - t0);
                }
                var got_last: u64 = 0;
                try device.copyD2H(std.mem.asBytes(&got_last), ping_buf, 0);
                if (got_last != cli.iters) return error.VerificationFailed;

                std.mem.sort(i64, lat_ns, {}, std.sort.asc(i64));
                try out.print("[PASS] doorbell_ping ({d} iters): min={d:.2} us  p50={d:.2} us  p99={d:.2} us\n", .{
                    cli.iters,
                    @as(f64, @floatFromInt(lat_ns[0])) / 1000.0,
                    @as(f64, @floatFromInt(lat_ns[cli.iters / 2])) / 1000.0,
                    @as(f64, @floatFromInt(lat_ns[(cli.iters * 99) / 100])) / 1000.0,
                });

                const num_tiles: u32 = 64;
                const n_elems: usize = @as(usize, num_tiles) * 128;
                const col_off: u32 = 384;
                const buf_bytes = n_elems * @sizeOf(u16);

                const x_host = try allocator.alloc(u16, n_elems);
                defer allocator.free(x_host);
                const y_gpu = try allocator.alloc(u16, n_elems);
                defer allocator.free(y_gpu);
                const y_ref = try allocator.alloc(u16, n_elems);
                defer allocator.free(y_ref);

                for (0..n_elems) |i| {
                    const f: f64 = @sin(@as(f64, @floatFromInt(i)) * 0.137) * 1.75 + @cos(@as(f64, @floatFromInt(i)) * 0.031) * 0.5;
                    x_host[i] = @bitCast(@as(f16, @floatCast(f)));
                }

                const x_dev = try cli_suites.uploadSlice(device, mem_kind, std.mem.sliceAsBytes(x_host));
                defer device.freeMem(x_dev);
                const y_dev = try device.allocMem(0, buf_bytes, mem_kind);
                defer device.freeMem(y_dev);

                const fargs = abi.Hix2Fwht128Args{
                    .x_va = x_dev.va,
                    .y_va = y_dev.va,
                    .num_tiles = num_tiles,
                    .col_off = col_off,
                    .seed = abi.HIX2_SEED_COL,
                    .pad = 0,
                };
                try device.submitKernel(q, fwht_k, .{ (num_tiles + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&fargs), &sig);
                try device.waitSignal(q, &sig, 5_000_000_000);
                try device.copyD2H(std.mem.sliceAsBytes(y_gpu), y_dev, 0);

                cli_suites.fwht128CpuF64(x_host, y_ref, num_tiles, col_off, abi.HIX2_SEED_COL);

                var max_err: f64 = 0.0;
                var diff_bits: usize = 0;
                for (0..n_elems) |i| {
                    const err = @abs(@as(f64, @floatCast(@as(f16, @bitCast(y_gpu[i])))) - @as(f64, @floatCast(@as(f16, @bitCast(y_ref[i])))));
                    if (err > max_err) max_err = err;
                    if (y_gpu[i] != y_ref[i]) diff_bits += 1;
                }
                try out.print("[PASS] fwht128_dpp ({d} elems, col_off={d}): max_abs_err_vs_f64={e:.3} (fp16_ulp_diff_elems={d}/{d})\n", .{
                    n_elems, col_off, max_err, diff_bits, n_elems,
                });
                if (max_err > 2.0e-3) return error.VerificationFailed;

                var hi2_dump_acc = std.ArrayList(u8).empty;
                defer hi2_dump_acc.deinit(allocator);
                try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "gate_up_m1", 2304, 1, 2304, 1, 0, cli.iters, &hi2_dump_acc);
                try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "gate_up_m8", 2304, 8, 2304, 1, 0, @min(cli.iters, 50), &hi2_dump_acc);
                try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "down_tp2_r1", 2304, 1, 1152, 2, 1, 0, &hi2_dump_acc);
                try cli_suites.runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "down_tp4_r3", 2304, 1, 1152, 4, 3, 0, &hi2_dump_acc);
            }
        } else if (run_smoke) {
            const ping_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "doorbell_ping.hsaco");
            const ping_k = try device.getKernel(ping_mod, "hix2_doorbell_ping");

            const ping_buf = try device.allocMem(0, 4096, mem_kind);
            defer device.freeMem(ping_buf);

            for (0..10) |w| {
                const val: u64 = 0xCAFE_0000 + w;
                const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = val };
                try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                try device.waitSignal(q, &sig, 5_000_000_000);
                var got: u64 = 0;
                try device.copyD2H(std.mem.asBytes(&got), ping_buf, 0);
                if (got != val + 1) {
                    try out.print("FAIL doorbell_ping: expected {x}, got {x}\n", .{ val + 1, got });
                    return error.VerificationFailed;
                }
            }
            const lat_ns = try allocator.alloc(i64, cli.iters);
            defer allocator.free(lat_ns);
            for (0..cli.iters) |it| {
                const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = it };
                const t0 = nowNs();
                try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                try device.waitSignal(q, &sig, 5_000_000_000);
                lat_ns[it] = @intCast(nowNs() - t0);
            }
            var got_last: u64 = 0;
            try device.copyD2H(std.mem.asBytes(&got_last), ping_buf, 0);
            if (got_last != cli.iters) return error.VerificationFailed;
            std.mem.sort(i64, lat_ns, {}, std.sort.asc(i64));
            try out.print("[PASS] metal doorbell_ping ({d} iters): min={d:.2} us  p50={d:.2} us  p99={d:.2} us\n", .{
                cli.iters,
                @as(f64, @floatFromInt(lat_ns[0])) / 1000.0,
                @as(f64, @floatFromInt(lat_ns[cli.iters / 2])) / 1000.0,
                @as(f64, @floatFromInt(lat_ns[(cli.iters * 99) / 100])) / 1000.0,
            });
        }
    }

    if (need_p1b_only or (cli.backend_kind != .metal and need_p1b_or_later)) {
        if (comptime !build_options.enable_inkling2) {
            return cli_serve.rejectExcludedModel("inkling2", out);
        } else {
        const common_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "common_ops.hsaco");
        const glue_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_glue.hsaco");
        const attn_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_attn.hsaco");
        const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_moe_ops.hsaco");

        const p1b_k = layer0.Phase1BKernels{
            .fwht_scale = fwht_scale_k_opt.?,
            .hi2_gemv = gemv_k_opt.?,
            .rms_norm = try device.getKernel(common_mod, "hix2_rms_norm_f32_to_f16"),
            .attn_res = try device.getKernel(glue_mod, "hix2_attn_res_f32"),
            .msg_gate_down = try device.getKernel(glue_mod, "hix2_msg_gate_down_f32"),
            .msg_gate_mix = try device.getKernel(glue_mod, "hix2_msg_gate_mix_f32"),
            .sconv = try device.getKernel(glue_mod, "hix2_sconv_f32"),
            .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
            .kv_prep = try device.getKernel(attn_mod, "hix2_kv_prep_f16"),
            .rel_attn = try device.getKernel(attn_mod, "hix2_rel_attn_decode_f16"),
            .router = try device.getKernel(moe_mod, "hix2_moe_router_topk8_f32"),
            .swiglu = try device.getKernel(moe_mod, "hix2_softcapped_swiglu_f16"),
            .moe_accum = try device.getKernel(common_mod, "hix2_moe_weighted_accum_f32"),
        };

        if (cli.run_test_layer0) {
            var layer0_dump_acc = std.ArrayList(u8).empty;
            defer layer0_dump_acc.deinit(allocator);
            try layer0.runPhase1BSuite(allocator, io, device, q, &sig, p1b_k, mem_kind, out, &layer0_dump_acc, cli.ref_path);
        }

        if (cli.run_test_decode or cli.run_contract) {
            const pa_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_paged_attn.hsaco");
            const mega_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_megakernel.hsaco");

            const p2_k = decode.Phase2Kernels{
                .kv_prep_paged = try device.getKernel(pa_mod, "hix2_kv_prep_paged_f16"),
                .rel_attn_split = try device.getKernel(pa_mod, "hix2_rel_attn_split_paged"),
                .rel_attn_reduce = try device.getKernel(pa_mod, "hix2_rel_attn_split_reduce"),
                .decode_megakernel = try device.getKernel(mega_mod, "hix2_decode_megakernel"),
                .fwht_scale = p1b_k.fwht_scale,
                .hi2_gemv = p1b_k.hi2_gemv,
                .rms_norm = p1b_k.rms_norm,
                .attn_res = p1b_k.attn_res,
                .msg_gate_down = p1b_k.msg_gate_down,
                .msg_gate_mix = p1b_k.msg_gate_mix,
                .sconv = p1b_k.sconv,
                .dense_gemv = p1b_k.dense_gemv,
                .router = p1b_k.router,
                .swiglu = p1b_k.swiglu,
                .moe_accum = p1b_k.moe_accum,
            };

            if (cli.run_test_decode) {
                var phase2_dump_acc = std.ArrayList(u8).empty;
                defer phase2_dump_acc.deinit(allocator);
                try decode_test.runPhase2Suite(allocator, io, device, q, &sig, p2_k, mem_kind, out, &phase2_dump_acc, cli.ref_path);
            }
            if (cli.run_contract) {
                try decode_test.runContractSuite(allocator, io, device, q, &sig, p2_k, mem_kind, out);
            }
        }
        }
    }

    if (need_inkling2_p3) {
        if (comptime !build_options.enable_inkling2) {
            return cli_serve.rejectExcludedModel("inkling2", out);
        } else {
            var p3_k = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, 0, false);

            if (cli.run_test_prefill) {
                var phase3_dump_acc = std.ArrayList(u8).empty;
                defer phase3_dump_acc.deinit(allocator);
                try prefill_test.runPhase3Suite(
                    allocator,
                    io,
                    device,
                    q,
                    &sig,
                    p3_k,
                    mem_kind,
                    out,
                    &phase3_dump_acc,
                    cli.ref_path,
                    cli.prefill_len,
                    cli.prefill_chunk_opt orelse 512,
                );
            }

            if (cli.test_spec) {
                const dk = try cli_suites.loadDsparkKernels(io, allocator, device, hsaco_dir);
                try dspark_test.runDsparkSuite(allocator, io, device, q, &sig, dk, p3_k, mem_kind, null, out);
            }

            const need_batched = cli.run_concurrency or cli.run_bench_decode_l3 or cli.run_bench_sched or
                cli.run_test_graphs or cli.run_bench_16k1k or cli.run_test_kv_offload or
                need_inkling2_serve or cli.run_test_real_inkling2;
            if (need_batched) {
                const bk_s = try batched_decode.loadBatchedDecodeKernelsForDev(allocator, io, device, hsaco_dir, 0, p3_k);

                if (cli.run_concurrency) {
                    try batched_decode_test.runConcurrencySuite(allocator, io, device, q, &sig, bk_s, mem_kind, out);
                }
                if (cli.run_bench_decode_l3) {
                    try batched_decode_test.benchDecodeL3MultiQuerySuite(allocator, device, q, &sig, bk_s, mem_kind, out);
                }

                const need_vis_and_engine = cli.run_bench_sched or cli.run_test_graphs or cli.run_bench_16k1k or
                    cli.run_test_kv_offload or need_inkling2_serve or cli.run_test_real_inkling2;
                if (need_vis_and_engine) {
                    const is_metal = (device.gfxTarget(0) == hal.METAL_GFX_TARGET);
                    const vk_s: ?vision.VisionKernels = if (is_metal) null else try vision.loadVisionKernelsForDev(allocator, io, device, hsaco_dir, 0);
                    if (vk_s) |vk| p3_k.vis_inject = vk.inject_embeds;
                    const dk_s: ?dspark.DsparkKernels = if (is_metal) null else try cli_suites.loadDsparkKernels(io, allocator, device, hsaco_dir);

                    if (cli.run_test_kv_offload) {
                        try kv_offload_test.runTestKvOffload(allocator, io, device, q, &sig, hsaco_dir, p3_k, bk_s, mem_kind, out);
                    }
                    if (cli.run_bench_sched) {
                        const vk_req = vk_s orelse return error.MissingKernelModule;
                        if (cli.tp_world > 1) {
                            try continuous_batch_bench.runSchedulerBenchSuiteTp(allocator, io, device, q, hsaco_dir, topo, gpu_list, p3_k, bk_s, vk_req, mem_kind, out);
                        } else {
                            try continuous_batch_bench.runSchedulerBenchSuite(allocator, device, q, p3_k, bk_s, vk_req, mem_kind, out);
                        }
                    }
                    if (cli.run_test_graphs) {
                        const vk_req = vk_s orelse return error.MissingKernelModule;
                        try cli_graphs_bench.runGraphsTestSuite(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, gpu_list, p3_k, bk_s, vk_req, out);
                    }
                    if (cli.run_bench_16k1k) {
                        const vk_req = vk_s orelse return error.MissingKernelModule;
                        try cli_graphs_bench.runBench16k1kSuite(allocator, io, device, q, &sig, hsaco_dir, mem_kind, p3_k, bk_s, vk_req, out);
                    }
                    if (cli.run_test_real_inkling2) {
                        const pfp = pack_file_path orelse {
                            try out.print("Error: 'hix2 test real-inkling2' requires --model <dir|repo|pack>\n", .{});
                            return error.InvalidArgs;
                        };
                        const vk_req = vk_s orelse return error.MissingKernelModule;
                        const dk_req = dk_s orelse return error.MissingKernelModule;
                        try cli_suites.runRealInkling2Suite(allocator, io, device, q, &sig, mem_kind, pfp, cli.ref_path, null, tokenizer_path, p3_k, bk_s, vk_req, dk_req, out);
                    }
                    if (need_inkling2_serve) {
                        try cli_serve.runInkling2ServeOrLoopback(.{
                            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
                            .kv_cache_mode = cli.kv_cache_mode_opt orelse if (is_metal) .fp16 else .int8_per32,
                            .moe_prefill_act = cli.moe_prefill_act orelse .int8,
                            .p3_k = p3_k,
                            .bk_s = bk_s,
                            .vk_s = vk_s,
                            .dk_s = dk_s,
                        }, out);
                    }
                }
            }
        }
        }
    if (cli.run_test_real_qwen4) {
        if (comptime !build_options.enable_qwen4) {
            return cli_serve.rejectExcludedModel("qwen4", out);
        } else {
        const pfp = pack_file_path orelse {
            try out.print("Error: 'hix2 test real-qwen4' requires --model <dir|repo|pack>\n", .{});
            return error.InvalidArgs;
        };
        if (active_model_cfg.arch != .qwen4_moe) {
            try out.print("Error: 'hix2 test real-qwen4' requires a qwen4_moe pack/checkpoint\n", .{});
            return error.InvalidArgs;
        }
        if (cli.tp_world == 0 or cli.tp_world > abi.HIX2_TP_MAX_WORLD) {
            try out.print("Error: qwen4_moe supports TP=1..{d} via --gpus/--tp (got {d})\n", .{ abi.HIX2_TP_MAX_WORLD, cli.tp_world });
            return error.InvalidArgs;
        }
        const q4_max_seq: u32 = @intCast(cli.max_seq_len_opt orelse @min(@as(usize, 8192), active_model_cfg.max_position_embeddings));
        const q4_chunk: u32 = @intCast(cli.prefill_chunk_opt orelse 256);
        const want_q4_solospec: bool = (cli.speculator_mode == .solospec) or (cli.speculator_mode == .auto and cli.solospec_adapter_spec != null);
        if (cli.speculator_mode == .solospec and cli.solospec_adapter_spec == null) {
            try out.print("Error: --speculator solospec requires --solospec-adapter <dir>\n", .{});
            return error.MissingSoloSpecAdapter;
        }
        const want_q4_df2: bool = (cli.speculator_mode == .dflash2);
        const df2_spec_path: ?[]const u8 = cli.dflash2_model_spec orelse cli.mtp_model_spec;
        if (want_q4_df2 and df2_spec_path == null) {
            try out.print("Error: --speculator dflash2 requires --dflash2-model <dir|file>\n", .{});
            return error.InvalidArgs;
        }
        const want_q4_mtp: bool = (!want_q4_solospec and !want_q4_df2) and (cli.speculator_mode == .auto or cli.speculator_mode == .mtp) and
            (cli.mtp_model_spec != null or try qwen4_runner.weights.packHasMtp(allocator, pfp));
        const q4_kv_mode = cli.kv_cache_mode_opt orelse try cli_serve.resolveQwen4TestKvMode(
            allocator,
            io,
            topo,
            cli.tp_world,
            cli.gpu_mem_util,
            pfp,
            q4_max_seq,
            q4_chunk,
            want_q4_mtp,
            want_q4_df2,
            df2_spec_path,
            want_q4_solospec,
            cli.solospec_adapter_spec,
            cli.solospec_litetree,
            cli.solospec_block,
        );
        var q4_est_t = try qwen4_runner.weights.estimateServingVramFromPackTpWithSpec(allocator, pfp, q4_max_seq, q4_chunk, 0, q4_kv_mode, cli.tp_world, want_q4_mtp);
        if (want_q4_df2) {
            try qwen4_runner.weights.addDFlash2VramEstimate(allocator, &q4_est_t, pfp, q4_max_seq, q4_chunk, cli.tp_world, df2_spec_path);
        }
        if (want_q4_solospec) {
            const pinfo_t = try qwen4_runner.weights.readPackVramInfo(allocator, pfp, cli.tp_world);
            try qwen4_runner.weights.addSoloSpecVramEstimate(allocator, io, &q4_est_t, &pinfo_t.mc, cli.tp_world, cli.solospec_adapter_spec, cli.solospec_litetree, cli.solospec_block);
        }
        _ = cli_serve.computeMinAvailVram(io, allocator, topo, @intCast(cli.tp_world), cli.gpu_mem_util, q4_est_t.weights_bytes + q4_est_t.scratch_bytes + q4_est_t.per_slot_bytes);
        try qwen4_e2e_test.runRealQwen4SuiteTpWithSpec(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pfp, tokenizer_path, q4_max_seq, q4_chunk, .auto, q4_kv_mode, cli.tp_world, topo, gpu_list, cli.speculator_mode, cli.mtp_model_spec, df2_spec_path, cli.solospec_adapter_spec, cli.solospec_litetree, cli.solospec_block, out);
        }
    }

    if (is_mistral5_serve) {
        if (cli.moe_prefill_act != null) {
            try out.print("Error: --moe-act is only supported on Inkling-2-Mini serving\n", .{});
            return error.InvalidArgs;
        }
        try cli_serve.runMistral5Serve(.{
            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
            .kv_cache_mode_opt = cli.kv_cache_mode_opt,
            .kv_o1_opts = if (cli.kv_o1_mode == .off) null else kv_o1_mod.KvO1EngineOptions.fromBudget(cli.kv_o1_mode, cli.kv_o1_budget_tokens),
        }, out);
    }

    if (is_lfm3_serve) {
        if (cli.moe_prefill_act != null) {
            try out.print("Error: --moe-act is only supported on Inkling-2-Mini serving\n", .{});
            return error.InvalidArgs;
        }
        try cli_serve.runLfm3Serve(.{
            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
            .sig = &sig,
            .kv_cache_mode_opt = cli.kv_cache_mode_opt,
        }, out);
    }

    if (is_glimmer_serve) {
        if (cli.moe_prefill_act != null) {
            try out.print("Error: --moe-act is only supported on Inkling-2-Mini serving\n", .{});
            return error.InvalidArgs;
        }
        try cli_serve.runGlimmerServe(.{
            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
            .sig = &sig,
            .kv_cache_mode_opt = cli.kv_cache_mode_opt,
            .kv_o1_opts = if (cli.kv_o1_mode == .off) null else kv_o1_mod.KvO1EngineOptions.fromBudget(cli.kv_o1_mode, cli.kv_o1_budget_tokens),
        }, out);
    }

    if (is_deepseek41_serve) {
        if (cli.moe_prefill_act != null) {
            try out.print("Error: --moe-act is only supported on Inkling-2-Mini serving\n", .{});
            return error.InvalidArgs;
        }
        try cli_serve.runDeepSeek41Serve(.{
            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
            .sig = &sig,
            .kv_cache_mode_opt = cli.kv_cache_mode_opt,
        }, out);
    }

    if (is_hy41_serve) {
        if (cli.kv_cache_mode_opt) |kvm| if (kv_conv_pager.isHi2Kv(kvm)) {
            try out.print("Error: --kv-cache '{s}' is currently wired for DeepSeek-V4.1 MLA, Qwen4 GQA, Mistral-5 DSA, Inkling-2 GQA, Glimmer GQA, and LFM3 GQA only\n", .{@tagName(kvm)});
            return error.InvalidArgs;
        };
        try cli_serve.runHy41Serve(.{
            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
            .kv_cache_mode = cli.kv_cache_mode_opt,
        }, out);
    }

    if (is_modernbert_serve) {
        if (cli.moe_prefill_act != null) {
            try out.print("Error: --moe-act is only supported on Inkling-2-Mini serving\n", .{});
            return error.InvalidArgs;
        }
        try cli_serve.runModernBertServe(
            makeModernBertServeOpts(allocator, io, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, cli),
            out,
        );
    }

    if (is_qwen4_serve) {
        if (cli.moe_prefill_act != null) {
            try out.print("Error: --moe-act is only supported on Inkling-2-Mini serving\n", .{});
            return error.InvalidArgs;
        }
        try cli_serve.runQwen4ServeOrLoopback(.{
            .common = makeCommonServeOpts(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_file_path, tokenizer_path, served_model_name, active_model_cfg, default_eos_id, gpu_list, cli),
            .sig = &sig,
            .kv_cache_mode = cli.kv_cache_mode_opt orelse .fp16,
            .auto_kv_mode = (cli.kv_cache_mode_opt == null),
        }, out);
    }

    if (cli.run_bench_attn) {
        if (comptime !build_options.enable_inkling2) {
            return cli_serve.rejectExcludedModel("inkling2", out);
        } else {
            const pattn_b_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_prefill_attn.hsaco");
            const abk = prefill_test.AttnBenchKernels{
                .attn_tiled_fp16 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_tiled_fp16"),
                .attn_tiled_i8 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_tiled_i8"),
                .attn_l3_split_fp16 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_split_fp16"),
                .attn_l3_split_i8 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_split_i8"),
                .attn_l3_combine = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_combine"),
            };
            try prefill_test.benchFlashAttnL3Suite(allocator, device, q, &sig, abk, mem_kind, out);
        }
    }

    if (cli.run_vision) {
        if (comptime !build_options.enable_inkling2) {
            return cli_serve.rejectExcludedModel("inkling2", out);
        } else {
            const vk = try vision.loadVisionKernelsForDev(allocator, io, device, hsaco_dir, 0);
            try vision_test.runVisionSuite(allocator, device, q, topo, vk, mem_kind, out);
        }
    }

    if (cli.run_test_p2p) {
        try p2p_tp.runP2pSelfTest(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, out);
    }
    if (cli.run_test_tp) {
        if (comptime !build_options.enable_inkling2) {
            return cli_serve.rejectExcludedModel("inkling2", out);
        } else {
            try cli_suites.runTpSuite(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, pack_file_path, out);
        }
    }
    if (cli.run_test_hi2v5) {
        try hi2_v5_test.runTestHi2V5(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_hi2v7) {
        try hi2_v7_test.runTestHi2V7(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_deepseek_mxfp) {
        if (comptime !build_options.enable_deepseek41) return cli_serve.rejectExcludedModel("deepseek41", out) else try deepseek_mxfp_test.runTestDeepSeekMxfp(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_deepseek_mxfp_moe) {
        if (comptime !build_options.enable_deepseek41) return cli_serve.rejectExcludedModel("deepseek41", out) else try deepseek_mxfp_moe_test.runTestDeepSeekMxfpMoe(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_deepseek41) {
        if (comptime !build_options.enable_deepseek41) return cli_serve.rejectExcludedModel("deepseek41", out) else try deepseek41_test.runTestDeepSeek41(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_deepseek41_trellismx) {
        if (comptime !build_options.enable_deepseek41) return cli_serve.rejectExcludedModel("deepseek41", out) else try deepseek41_test.runTestDeepSeek41TrellisMx(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_deepseek_engram_mtp) {
        if (comptime !build_options.enable_deepseek41) {
            return cli_serve.rejectExcludedModel("deepseek41", out);
        } else {
            var engram_devs: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
            const n_engram = @min(topo.num_gpus, abi.HIX2_TP_MAX_WORLD);
            for (0..n_engram) |i| engram_devs[i] = topo.gpus[i].dev_idx;
            try deepseek_engram_mtp_test.runTestDeepSeekEngramMtp(
                allocator,
                io,
                device,
                q,
                &sig,
                engram_devs[0..n_engram],
                hsaco_dir,
                mem_kind,
                pack_file_path,
                if (pack_file_path != null) active_model_cfg else null,
                tokenizer_path,
                out,
            );
        }
    }
    if (cli.run_bench_deepseek41) {
        if (comptime !build_options.enable_deepseek41) return cli_serve.rejectExcludedModel("deepseek41", out) else try deepseek41_bench.runBench(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path orelse return error.InvalidArgs, tokenizer_path, active_model_cfg, @intCast(cli.prefill_len), cli.iters, cli.allow_no_engram, out);
    }
    if (cli.run_bench_deepseek41_kernels) {
        if (comptime !build_options.enable_deepseek41) return cli_serve.rejectExcludedModel("deepseek41", out) else try deepseek41_test.runBenchDeepSeek41Kernels(allocator, io, device, q, &sig, hsaco_dir, mem_kind, cli.iters, out);
    }
    if (cli.run_bench_deepseek41_mega) {
        if (comptime !build_options.enable_deepseek41) return cli_serve.rejectExcludedModel("deepseek41", out) else try deepseek41_test.runBenchDeepSeek41Mega(allocator, io, device, topo, gpu_list, q, &sig, hsaco_dir, mem_kind, cli.iters, out);
    }
    if (cli.run_test_iq4) {
        try iq4_test.runTestIq4(allocator, io, device, q, &sig, hsaco_dir, mem_kind, cli.iters, out);
    }
    if (cli.run_test_fitq) {
        try fitq_test.runTestFitq(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_fitq2) {
        if (selectFitq2GoldenDir(cli.run_test_lfm3, cli.run_test_qwen4_vision, cli.golden_dir)) |dir| {
            if (comptime !build_options.enable_deepseek41) {
                return cli_serve.rejectExcludedModel("deepseek41", out);
            } else if (ds41_fitq2_dense_gpu.enabled()) {
                try ds41_fitq2_dense_gpu.run(allocator, io, device, q, &sig, hsaco_dir, mem_kind, dir, out);
            } else try fitq2_test.runTestDeepSeekFitq2Expert(allocator, io, device, q, &sig, hsaco_dir, mem_kind, dir, out);
        } else {
            try fitq2_test.runTestFitq2(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
        }
    }
    if (cli.run_test_vpage) {
        try vpage_test.runTestVPage(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_moe_offload) {
        if (comptime !build_options.enable_inkling2) {
            return cli_serve.rejectExcludedModel("inkling2", out);
        } else if (comptime !build_options.enable_qwen4) {
            return cli_serve.rejectExcludedModel("qwen4", out);
        } else {
            try moe_offload_test.runTestMoeOffload(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
        }
    }
    if (cli.run_test_qwen4) {
        if (comptime !build_options.enable_qwen4) return cli_serve.rejectExcludedModel("qwen4", out) else try qwen4_test.runTestQwen4(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_mistral5) {
        if (comptime !build_options.enable_mistral5) return cli_serve.rejectExcludedModel("mistral5", out) else try mistral5_test.runTestMistral5(allocator, io, device, q, &sig, hsaco_dir, topo, gpu_list, mem_kind, out);
    }
    if (cli.run_test_mistral5_vision) {
        if (comptime !build_options.enable_mistral5) return cli_serve.rejectExcludedModel("mistral5", out) else try mistral5_vision_test.runTestMistral5Vision(allocator, io, device, q, &sig, hsaco_dir, topo, gpu_list, mem_kind, out);
    }
    if (cli.run_test_glimmer) {
        if (comptime !build_options.enable_glimmer) return cli_serve.rejectExcludedModel("glimmer", out) else try glimmer_test.runTestGlimmer(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, cli.wmma_mode, out);
    }
    if (cli.run_test_lean_attn) {
        try lean_attn_sched.runLeanAttnParitySuite(allocator, io, device, q, &sig, hsaco_dir, mem_kind, cli.backend_kind, out);
    }
    if (cli.run_test_lfm3) {
        if (comptime !build_options.enable_lfm3) {
            return cli_serve.rejectExcludedModel("lfm3", out);
        } else {
            try lfm3_test.runTestLfm3Ops(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, out);
            if (pack_file_path != null and cli.lfm3_vision_dir != null) {
                try lfm3_vision_test.runVisionGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.lfm3_vision_dir.?, out);
            }
            if (pack_file_path != null and cli.lfm3_video_dir != null) {
                try lfm3_vision_test.runVideoGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.lfm3_video_dir.?, out);
            }
            if (pack_file_path != null and cli.lfm3_speech_dir != null) {
                try lfm3_speech_test.runSpeechGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.lfm3_speech_dir.?, out);
            }
            if (pack_file_path != null and cli.lfm3_audio_dir != null) {
                try lfm3_audio_test.runAudioGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.lfm3_audio_dir.?, out);
            }
            if (pack_file_path != null and cli.golden_dir != null) {
                try lfm3_golden.runGolden(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path.?, cli.golden_dir.?, out);
            }
        }
    }
    if (cli.run_bench_lfm3) {
        if (comptime !build_options.enable_lfm3) return cli_serve.rejectExcludedModel("lfm3", out) else try lfm3_bench.runBench(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pack_file_path orelse return error.InvalidArgs, @intCast(cli.prefill_len), cli.iters, cli.bench_profile, out);
    }
    if (cli.run_bench_hi4) {
        if (comptime !build_options.enable_lfm3) return cli_serve.rejectExcludedModel("lfm3", out) else try hi4_bench.runBench(allocator, io, device, q, &sig, hsaco_dir, mem_kind, cli.iters, out);
    }
    if (cli.command == .quality) {
        if (comptime !build_options.enable_lfm3) {
            return cli_serve.rejectExcludedModel("lfm3", out);
        } else {
            _ = try cli_quality.run(
                allocator,
                io,
                device,
                q,
                &sig,
                hsaco_dir,
                mem_kind,
                cli.quality_base_path.?,
                cli.quality_quant_path.?,
                quality_inputs.?.ids,
                cli.quality_out_path,
                out,
            );
        }
    }
    if (cli.run_bench_qwen4_kernels) {
        if (comptime !build_options.enable_qwen4) return cli_serve.rejectExcludedModel("qwen4", out) else try qwen4_kernel_bench.runBenchQwen4Kernels(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, gpu_list, cli.iters, out);
    }
    if (cli.run_bench_mistral5_kernels) {
        if (comptime !build_options.enable_mistral5) return cli_serve.rejectExcludedModel("mistral5", out) else try mistral5_kernel_bench.runBenchMistral5Kernels(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, gpu_list, cli.iters, out);
    }
    if (cli.run_bench_glimmer_kernels) {
        if (comptime !build_options.enable_glimmer) return cli_serve.rejectExcludedModel("glimmer", out) else try glimmer_kernel_bench.runBenchGlimmerKernels(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, cli.wmma_mode, cli.iters, out);
    }
    if (cli.run_bench_metal_media) {
        if (comptime !build_options.enable_lfm3) return cli_serve.rejectExcludedModel("lfm3", out) else try lfm3_vision_test.runBenchMetalMedia(allocator, io, device, q, &sig, hsaco_dir, mem_kind, cli.iters, out);
    }
    if (cli.run_test_vektor1) {
        try vektor1_test.runSelfTests(allocator, cli.cpu_isa_opt, cli.cpu_threads, out);
    }
    if (cli.run_test_qwen4_e2e) {
        if (comptime !build_options.enable_qwen4) return cli_serve.rejectExcludedModel("qwen4", out) else try qwen4_e2e_test.runTestQwen4E2E(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_qwen4_vision) {
        if (comptime !build_options.enable_qwen4) {
            return cli_serve.rejectExcludedModel("qwen4", out);
        } else {
            try qwen4_vision_test.runTestQwen4Vision(
                allocator,
                io,
                device,
                q,
                &sig,
                hsaco_dir,
                topo,
                mem_kind,
                cli.golden_dir,
                cli.model_spec,
                out,
            );
        }
    }
    if (cli.run_test_qwen4_megakernel) {
        if (comptime !build_options.enable_qwen4) return cli_serve.rejectExcludedModel("qwen4", out) else try qwen4_e2e_test.runTestQwen4Megakernel(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (cli.run_test_qwen4_tp) {
        if (comptime !build_options.enable_qwen4) return cli_serve.rejectExcludedModel("qwen4", out) else try qwen4_tp_test.runTestQwen4Tp(allocator, io, device, q, &sig, hsaco_dir, topo, mem_kind, gpu_list, out);
    }
    if (cli.run_test_ebpf) {
        const bpf_path = resolveAssetDir(io, null, "zig-out/ebpf/kfd_watch.bpf.o", "zig-out/ebpf/kfd_watch.bpf.o", "/opt/hix2/ebpf/kfd_watch.bpf.o", "/opt/hix2/ebpf/kfd_watch.bpf.o");
        try ebpf_monitor.runEbpfWatchdogTest(allocator, io, bpf_path, out);
    }

    const ev_after = cli_suites.readEvictedMs(io, allocator);
    const ev_delta = ev_after -| ev_before;
    if (cli.backend_kind == .cpu) {
        try out.print("[PASS] cpu_mode_complete\n", .{});
    } else if (cli.backend_kind == .metal) {
        try out.print("[PASS] metal_mode_complete\n", .{});
    } else if (cli.backend_kind == .kfd_aql) {
        try out.print("[{s}] kfd_evicted_ms_delta={d} ms\n", .{ if (ev_delta == 0) "PASS" else "FAIL", ev_delta });
        if (ev_delta != 0) return error.KfdEvictionDetected;
    } else {
        try out.print("[INFO] hip_runtime kfd_evicted_ms_delta={d} ms (ROCm CLR/HSA internal)\n", .{ev_delta});
    }

    _ = elf_hsaco;
}

fn rejectUnwiredPp(
    pp_world: u32,
    pp_splits_csv: ?[]const u8,
    arch: model_config.ModelArch,
    is_serve_cmd: bool,
    is_other_exec_cmd: bool,
    out: anytype,
) !void {
    if (!is_serve_cmd and !is_other_exec_cmd) return;
    if (pp_world <= 1 and pp_splits_csv == null) return;
    if (is_serve_cmd and pp_coord.archSupportsPipelineParallel(arch)) {
        if (pp_world <= 1 and pp_splits_csv != null) {
            try out.print("Error: --pp-splits requires --pp > 1 (got --pp {d})\n", .{pp_world});
            return error.InvalidArgs;
        }
        return;
    }
    if (is_serve_cmd) {
        try out.print(
            "Error: --pp {d} is not yet wired for architecture '{s}' (currently wired: qwen4_moe, mistral5, muse_glimmer)\n",
            .{ pp_world, @tagName(arch) },
        );
    } else {
        try out.print(
            "Error: --pp {d} is currently wired for serve/test-server only (omit --pp or use --pp 1 for this command)\n",
            .{pp_world},
        );
    }
    return error.InvalidArgs;
}

test "rejectUnwiredPp gates by architecture via pp_coord capability table" {
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try rejectUnwiredPp(1, null, .inkling2_loop, true, false, &w);
    try rejectUnwiredPp(3, "14,13,13", .inkling2_loop, false, false, &w);
    try rejectUnwiredPp(2, null, .qwen4_moe, true, false, &w);
    try std.testing.expectError(error.InvalidArgs, rejectUnwiredPp(1, "20,20", .qwen4_moe, true, false, &w));
    try rejectUnwiredPp(2, null, .mistral5, true, false, &w);
    try rejectUnwiredPp(4, "10,10,10,10", .qwen4_moe, true, false, &w);
    try std.testing.expectError(error.InvalidArgs, rejectUnwiredPp(2, null, .inkling2_loop, true, false, &w));
    w = std.Io.Writer.fixed(&buf);
    try rejectUnwiredPp(2, null, .muse_glimmer, true, false, &w);
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, rejectUnwiredPp(1, "40", .muse_glimmer, true, false, &w));
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, rejectUnwiredPp(2, null, .deepseek41, true, false, &w));
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.InvalidArgs, rejectUnwiredPp(2, null, .qwen4_moe, false, true, &w));
}

test {
    _ = cpu_isa;
    _ = cpu_pool;
    _ = cpu_tail;
    _ = @import("cpu/tmac_lut.zig");
    _ = moe_expert;
    _ = cpu_hal;
    _ = @import("loader/glp.zig");
    _ = @import("model/glp_runtime.zig");
    _ = vektor1_config;
    _ = vektor1_runner;
    _ = vektor1_test;
    _ = hal;
    _ = hal.aql_graph;
    _ = @import("hal/p2p_pp.zig");
    _ = hip_thin;
    _ = metal_hal;
    _ = vulkan_hal;
    _ = metal_media;
    _ = metal_arch;
    _ = lean_attn_sched;
    _ = arena;
    _ = hazards;
    _ = @import("sched/prof.zig");
    _ = @import("sched/expert_profile.zig");
    _ = @import("cli/tune_experts.zig");
    _ = vpage;
    _ = vpage_test;
    _ = kv_offload;
    _ = kv_offload_test;
    _ = expert_pager;
    _ = ssd_expert_store;
    _ = nvme_pager;
    _ = kv_conv_pager;
    _ = radix_tree;
    _ = safetensors;
    _ = hi2;
    _ = hix2pack;
    _ = @import("loader/safetensors_dir.zig");
    _ = @import("loader/hi2_blob.zig");
    _ = hf_hub;
    _ = model_config;
    _ = model_resolver;
    _ = tokenizer;
    _ = backend_mod;
    _ = vcn;
    _ = multimodal_decode;
    _ = openai_anthropic;
    _ = io_uring_http;
    _ = @import("server/grammar_mask.zig");
    _ = @import("server/reasoning.zig");
    _ = @import("model/mistral5/tools.zig");
    _ = @import("model/moe_adaptive_skip.zig");
    _ = @import("model/traits.zig");
    _ = @import("mem/moe_prefetch_policy.zig");
    _ = @import("mem/nvme_uring_ring.zig");
    _ = @import("sched/pcie_pacer.zig");
    _ = @import("sched/modality_lanes.zig");
    _ = p2p_tp;
    _ = @import("sched/pp_plan.zig");
    _ = @import("sched/pp_coord.zig");
    _ = ebpf_monitor;
    _ = model_pack;
    _ = @import("loader/fitq2.zig");
    _ = @import("model/fitq2_test.zig");
    _ = @import("sched/step_pipeline.zig");
    _ = @import("sched/wait_queue.zig");
    _ = @import("spec/spec.zig");
    _ = @import("loader/fq4_layout.zig");
    _ = @import("model/d1/calibration.zig");
    _ = @import("model/d1/json_spans.zig");
    _ = @import("model/d1/grid.zig");
    _ = @import("model/d1/box.zig");
    _ = @import("model/d1/parsing.zig");
    _ = @import("model/d1/pointer.zig");
    _ = @import("model/d1/prompt.zig");
    _ = @import("model/d1/engine.zig");
    _ = @import("model/dit/mod.zig");
    _ = @import("model/ace_music/mod.zig");
    _ = @import("model/minimax_h3/mod.zig");
    _ = @import("server/audio_api.zig");
    _ = @import("server/systemone_api.zig");
    _ = @import("media/aac.zig");
    _ = @import("media/h264.zig");
    _ = @import("media/hw_encode.zig");
    _ = @import("media/mp4.zig");
    _ = @import("server/video_container.zig");
    _ = @import("server/video_group.zig");
    _ = @import("quant/mxfp.zig");
    _ = @import("quant/hi2_v7.zig");
    _ = hi2_v7_test;
    _ = @import("mem/engram_prefetch.zig");
    _ = @import("mem/sparse_kv_ring.zig");
    _ = @import("model/modernbert/test.zig");
    _ = @import("model/exlr8_test.zig");
    _ = @import("spec/verify_core.zig");
    _ = @import("spec/rollback_core.zig");
    _ = @import("spec/depth_controller.zig");
    _ = @import("spec/mtp_core.zig");
    _ = @import("spec/dflash2_core.zig");
    _ = @import("spec/patch_table.zig");
    _ = @import("spec/driver.zig");
    _ = @import("spec/dspine.zig");
    _ = cli_args;
    _ = cli_suites;
    _ = cli_serve;
    _ = cli_init_config;

    if (comptime build_options.enable_inkling2) {
        _ = @import("model/inkling2/steer.zig");
        _ = inkling2_expert_pager;
        _ = layer0;
        _ = decode;
        _ = decode_test;
        _ = prefill;
        _ = prefill_test;
        _ = dspark;
        _ = dspark_test;
        _ = batched_decode;
        _ = batched_decode_test;
        _ = continuous_batch;
        _ = continuous_batch_bench;
        _ = vision;
        _ = vision_test;
        _ = pack_inkling2;
        _ = pack_inkling2_test;
        _ = @import("model/inkling2/solospec.zig");
    }

    if (comptime build_options.enable_qwen4) {
        _ = @import("model/qwen4/qsa_working_set.zig");
        _ = qwen4_runner;
        _ = qwen4_test;
        _ = qwen4_e2e_test;
        _ = qwen4_vision_test;
        _ = @import("model/qwen4/vision.zig");
        _ = @import("model/qwen4/megakernel.zig");
        _ = qwen4_tp_test;
        _ = qwen4_kernel_bench;
        _ = @import("model/qwen4/pack.zig");
        _ = @import("model/qwen4/pack_test.zig");
        _ = @import("model/qwen4/fitq_loader.zig");
        _ = @import("model/qwen4/fitq2_loader.zig");
        _ = @import("model/qwen4/ngram.zig");
        _ = @import("model/qwen4/engine.zig");
        _ = @import("model/qwen4/mtp.zig");
        _ = @import("model/qwen4/dflash2.zig");
    }

    if (comptime build_options.enable_inkling2 and build_options.enable_qwen4) {
        _ = moe_offload_test;
    }

    if (comptime build_options.enable_lfm3) {
        _ = lfm3_test;
        _ = lfm3_golden;
        _ = lfm3_vision_test;
        _ = lfm3_audio_test;
        _ = lfm3_speech_test;
        _ = @import("model/lfm3/codec.zig");
        _ = lfm3_bench;
        _ = hi4_bench;
        _ = lfm3_engine;
        _ = @import("model/lfm3/runner.zig");
        _ = @import("model/lfm3/config.zig");
        _ = @import("model/lfm3/pack.zig");
        _ = @import("model/lfm3/pack_test.zig");
    }

    if (comptime build_options.enable_mistral5) {
        _ = mistral5_test;
        _ = mistral5_vision_test;
        _ = mistral5_kernel_bench;
        _ = mistral5_engine;
        _ = @import("model/mistral5/config.zig");
        _ = @import("model/mistral5/dsa_kvstream.zig");
        _ = @import("model/mistral5/pack.zig");
        _ = @import("model/mistral5/types.zig");
        _ = @import("model/mistral5/vision.zig");
        _ = @import("model/mistral5/weights.zig");
        _ = @import("model/mistral5/runner.zig");
        _ = @import("model/mistral5/solospec.zig");
    }

    if (comptime build_options.enable_glimmer) {
        _ = glimmer_kernel_bench;
        _ = glimmer_test;
        _ = glimmer_engine;
        _ = @import("model/glimmer/config.zig");
        _ = @import("model/glimmer/types.zig");
        _ = @import("model/glimmer/weights.zig");
        _ = @import("model/glimmer/runner.zig");
        _ = @import("model/glimmer/dflash2.zig");
    }

    if (comptime build_options.enable_deepseek41) {
        _ = deepseek_mxfp_moe_test;
        _ = @import("model/deepseek41/config.zig");
        _ = @import("model/deepseek41/engram.zig");
        _ = @import("model/deepseek41/megakernel.zig");
        _ = @import("model/deepseek41/mla_kvstream.zig");
        _ = @import("model/deepseek41/mtp.zig");
        _ = @import("model/deepseek41/loader.zig");
        _ = @import("model/deepseek41/trellismx.zig");
        _ = @import("model/deepseek41/weights.zig");
        _ = @import("model/deepseek41/fitq2_dense_test.zig");
        _ = @import("model/deepseek41/fitq2_projection.zig");
        _ = @import("model/deepseek41/runner.zig");
        _ = @import("model/deepseek41/engine.zig");
        _ = @import("model/deepseek41/d7.zig");
        _ = @import("model/deepseek41/dspine_loader.zig");
        _ = @import("model/deepseek41/test_indexer_fast.zig");
        _ = @import("model/deepseek41/test_w4a4_prefill.zig");
        _ = deepseek_engram_mtp_test;
        _ = deepseek41_test;
    }

    if (comptime build_options.enable_hy41) {
        _ = @import("model/hy41/steer.zig");
        _ = @import("model/hy41/config.zig");
        _ = @import("model/hy41/loader.zig");
        _ = @import("model/hy41/engram_disk.zig");
        _ = @import("model/hy41/weights.zig");
        _ = @import("model/hy41/dfly21.zig");
        _ = @import("model/hy41/runner.zig");
        _ = @import("model/hy41/engine.zig");
    }
}

fn isFitq2ServeSupported(arch: model_config.ModelArch, backend_kind: hal.BackendKind) bool {
    if (arch == .deepseek41) return backend_kind == .kfd_aql;
    const supported_arch = (arch == .qwen4_moe or arch == .muse_glimmer or arch == .lfm3 or arch == .lfm3_omni or arch == .lfm3_vl);
    const supported_backend = switch (backend_kind) {
        .kfd_aql, .metal => true,
        else => false,
    };
    return supported_arch and supported_backend;
}

test "FITQ2 serving allows DeepSeek 4.1 on KFD and other supported models on KFD or Metal" {
    try std.testing.expect(isFitq2ServeSupported(.qwen4_moe, .kfd_aql));
    try std.testing.expect(isFitq2ServeSupported(.qwen4_moe, .metal));
    try std.testing.expect(isFitq2ServeSupported(.muse_glimmer, .kfd_aql));
    try std.testing.expect(isFitq2ServeSupported(.muse_glimmer, .metal));
    try std.testing.expect(isFitq2ServeSupported(.lfm3, .kfd_aql));
    try std.testing.expect(isFitq2ServeSupported(.lfm3, .metal));
    try std.testing.expect(isFitq2ServeSupported(.lfm3_omni, .kfd_aql));
    try std.testing.expect(isFitq2ServeSupported(.lfm3_omni, .metal));
    try std.testing.expect(isFitq2ServeSupported(.lfm3_vl, .kfd_aql));
    try std.testing.expect(isFitq2ServeSupported(.lfm3_vl, .metal));
    try std.testing.expect(!isFitq2ServeSupported(.muse_glimmer, .cpu));
    try std.testing.expect(!isFitq2ServeSupported(.muse_glimmer, .hip_thin));
    try std.testing.expect(!isFitq2ServeSupported(.lfm3, .cpu));
    try std.testing.expect(!isFitq2ServeSupported(.lfm3, .hip_thin));
    try std.testing.expect(isFitq2ServeSupported(.deepseek41, .kfd_aql));
    try std.testing.expect(!isFitq2ServeSupported(.deepseek41, .hip_thin));
    try std.testing.expect(!isFitq2ServeSupported(.deepseek41, .metal));
}

test "selectFitq2GoldenDir ignores golden_dir owned by other test suites" {
    try std.testing.expectEqualStrings("/ds41", selectFitq2GoldenDir(false, false, "/ds41").?);
    try std.testing.expectEqual(@as(?[]const u8, null), selectFitq2GoldenDir(false, false, null));
    try std.testing.expectEqual(@as(?[]const u8, null), selectFitq2GoldenDir(true, false, "/lfm3"));
    try std.testing.expectEqual(@as(?[]const u8, null), selectFitq2GoldenDir(false, true, "/qwen4v"));
    try std.testing.expectEqual(@as(?[]const u8, null), selectFitq2GoldenDir(true, true, "/both"));
}

test "allowDeepSeek41OnBackend permits Metal and RDNA serve/bench while rejecting CPU" {
    try std.testing.expect(allowDeepSeek41OnBackend(.{ .backend_kind = .metal, .command = .serve }));
    try std.testing.expect(allowDeepSeek41OnBackend(.{ .backend_kind = .kfd_aql, .command = .@"test", .run_test_deepseek_engram_mtp = true }));
    try std.testing.expect(allowDeepSeek41OnBackend(.{ .backend_kind = .kfd_aql, .command = .serve }));
    try std.testing.expect(allowDeepSeek41OnBackend(.{ .backend_kind = .kfd_aql, .command = .bench, .run_bench_deepseek41 = true }));
    try std.testing.expect(allowDeepSeek41OnBackend(.{ .backend_kind = .hip_thin, .command = .serve }));
    try std.testing.expect(!allowDeepSeek41OnBackend(.{ .backend_kind = .cpu, .command = .serve }));
}
